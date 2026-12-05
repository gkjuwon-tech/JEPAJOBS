"""Train the action-conditioned predictor, world heads and domain conditioning."""
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import uuid

from accelerate import Accelerator, FullyShardedDataParallelPlugin
from accelerate.utils import DistributedDataParallelKwargs, broadcast_object_list, set_seed
import torch
from torch.utils.data import DataLoader, Subset
from transformers import get_cosine_schedule_with_warmup
import yaml

from data.preprocess_traces import DOMAIN_PROMPTS, DOMAINS
from data.unified_dataset import UnifiedDataset, WeightedDomainSampler, collate_fn
from models.conditioner import Condition, FrozenLanguageModel
from models.energy_field import JEPAJobsWorldModel
from training_ops import budget_exit, phase_record, select_checkpoint, validate_world


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "mvp_gemma4_vjepa2.yaml"
LOG = logging.getLogger("jepa.train")


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    expected = {"seed", "llm", "world", "energy", "paths", "training", "translator", "distributed"}
    if not isinstance(cfg, dict) or not expected.issubset(cfg):
        raise ValueError(f"{path}: expected configuration sections {sorted(expected)}")
    return cfg


def model_contract(config, stage):
    keys = ("world", "llm", "energy") if stage == "world" else ("world", "llm", "energy", "translator")
    return {key: config[key] for key in keys}


def get_accelerator(cfg, accumulation, wrap_predictor=True):
    strategy = cfg["distributed"]["strategy"]
    precision = cfg["distributed"]["mixed_precision"]
    if strategy not in ("ddp", "fsdp") or precision not in ("no", "bf16", "fp16"):
        raise ValueError(f"Invalid distribution strategy or precision: {strategy}/{precision}")
    project = cfg["training"].get("wandb_project")
    dependencies = {"cpu": not torch.cuda.is_available(), "gradient_accumulation_steps": accumulation,
                    "mixed_precision": precision, "log_with": "wandb" if project else None}
    if strategy == "fsdp":
        if not torch.cuda.is_available():
            raise ValueError("FSDP2 requires a multi-GPU torchrun launch")
        dependencies["fsdp_plugin"] = FullyShardedDataParallelPlugin(
            fsdp_version=2, auto_wrap_policy="transformer_based_wrap" if wrap_predictor else "no_wrap",
            transformer_cls_names_to_wrap=["VJEPA2Layer"] if wrap_predictor else None,
            state_dict_type="SHARDED_STATE_DICT", reshard_after_forward=True,
        )
    else:
        dependencies["kwargs_handlers"] = [DistributedDataParallelKwargs(broadcast_buffers=False)]
    accelerator = Accelerator(**dependencies)
    if strategy == "fsdp" and accelerator.num_processes < 2:
        raise ValueError("Launch the FSDP2 config with torchrun and at least two GPUs")
    if accelerator.device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError(f"{accelerator.device}: bfloat16 is not supported by the selected GPU")
    if accelerator.device.type == "cuda" and cfg["distributed"].get("tf32", False):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    set_seed(int(cfg["seed"]))
    if project:
        accelerator.init_trackers(project, config=cfg)
    return accelerator


def llm_dtype(device, precision):
    if device.type != "cuda":
        return torch.float32
    return {"no": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def load_data(cfg, accelerator, batch_size, samples, validation_cap, cover_first_epoch=False):
    root, training = cfg["paths"]["cache"], cfg["training"]
    dim = int(cfg["world"]["jepa_dim"])
    train = UnifiedDataset(root, "train", expected_dim=dim, preload=training.get("preload_cache", False))
    validation = UnifiedDataset(root, "validation", expected_dim=dim)
    expected_model = cfg["world"]["model_id"]
    cache_revision = train.parameters.get("revision")
    if train.parameters["model_id"] != expected_model or cache_revision != cfg["world"].get("revision"):
        raise ValueError(f"Cache backbone {train.parameters['model_id']}@{cache_revision} differs from the expected {expected_model}@{cfg['world'].get('revision')}")
    if set(train.domain_ranges) != set(DOMAINS):
        raise ValueError(f"Training needs all five sources with train rows; found {sorted(train.domain_ranges)} in {root}")
    per_step = batch_size * accelerator.num_processes
    if samples < per_step or samples % per_step:
        raise ValueError(f"samples_per_epoch={samples} must be divisible by global microbatch {per_step}")
    sampler = WeightedDomainSampler(train, samples, cfg["seed"], training.get("domain_weights"), cover_first_epoch)
    options = {"batch_size": batch_size, "num_workers": int(training["workers"]), "collate_fn": collate_fn,
               "pin_memory": accelerator.device.type == "cuda", "persistent_workers": int(training["workers"]) > 0}
    if validation_cap < 1:
        raise ValueError("validation_samples must be positive")
    if len(validation) > validation_cap:
        generator = torch.Generator().manual_seed(cfg["seed"] + 381)
        selected = []
        domains = len(validation.domain_ranges)
        if validation_cap < domains:
            raise ValueError(f"validation_samples={validation_cap} is smaller than the number of validation domains {domains}")
        quota, remainder = divmod(validation_cap, domains)
        for index, (start, count) in enumerate(validation.domain_ranges.values()):
            choices = torch.randperm(count, generator=generator)[:quota + int(index < remainder)]
            selected.extend((choices + start).tolist())
        validation = Subset(validation, selected)
    return (DataLoader(train, sampler=sampler, drop_last=True, **options),
            DataLoader(validation, shuffle=False, **options), sampler, train.fingerprint)


def batch_condition(condition, batch):
    domain_ids = batch["domain_id"]
    return Condition(condition.hidden[domain_ids], condition.mask[domain_ids])


def world_batch(model, batch, condition):
    return model(batch["state_vec"], batch["action_vec"], batch["next_state_vec"], batch["friction_target"],
                 batch["friction_target_mask"], batch["retention_target"], batch["retention_target_mask"],
                 batch_condition(condition, batch), batch["domain_id"])


def make_optimizer(model, lr, weight_decay):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or lr <= 0 or weight_decay < 0:
        raise ValueError("Optimizer needs trainable parameters, positive LR and nonnegative weight decay")
    return torch.optim.AdamW(parameters, lr=float(lr), weight_decay=float(weight_decay))


def make_scheduler(accelerator, optimizer, local_batches, epochs, warmup):
    if epochs < 1 or not 0 <= warmup < 1:
        raise ValueError("Training epochs must be positive, and warmup_fraction must be in [0, 1)")
    updates = math.ceil(local_batches / accelerator.gradient_accumulation_steps) * epochs
    # The scheduler is driven manually after each successful optimizer update.
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(updates * warmup), updates)
    accelerator.register_for_checkpointing(scheduler)
    return scheduler


def progress_contract(cfg, stage, dataset, accelerator):
    serialized = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return {"config_sha256": hashlib.sha256(serialized.encode()).hexdigest(), "dataset": dataset,
            "processes": accelerator.num_processes, "stage": stage}


def resume_epoch(accelerator, resume, contract):
    if resume is None:
        return 0
    manifest = json.loads((resume / "progress.json").read_text(encoding="utf-8"))
    if manifest.get("contract") != contract:
        raise ValueError(f"{resume}: incompatible model, dataset, stage or distributed topology")
    epoch = manifest.get("epoch")
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"{resume}: invalid epoch {epoch!r}")
    accelerator.load_state(str(resume))
    return epoch


def write_torch_atomic(payload, path):
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.part")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_atomic(source, target):
    temporary = target.with_name(f".{target.name}-{uuid.uuid4().hex}.part")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_epoch(accelerator, model, output, cfg, stage, epoch, contract):
    checkpoint = output / f"state-{epoch}"
    unique = [uuid.uuid4().hex if accelerator.is_main_process else None]
    broadcast_object_list(unique)
    pending = output / f".state-{epoch}-{unique[0]}.partial"
    if accelerator.is_main_process:
        pending.mkdir(parents=True)
    accelerator.wait_for_everyone()
    accelerator.save_state(str(pending))
    weights = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        export = {"format": 1, "stage": stage, "epoch": epoch, "contract": model_contract(cfg, stage),
                  "world_checkpoint_sha256": contract.get("world_checkpoint_sha256"),
                  "state_dict": {key: value.detach().cpu() for key, value in weights.items()}}
        write_torch_atomic(export, pending / "model.pt")
        progress = {"epoch": epoch, "contract": contract}
        (pending / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
        try:
            os.rename(pending, checkpoint)
        except OSError:
            if not checkpoint.is_dir():
                raise
            completed = json.loads((checkpoint / "progress.json").read_text(encoding="utf-8"))
            if completed != progress:
                raise ValueError(f"{checkpoint}: refusing to overwrite an unrelated completed run")
            shutil.rmtree(pending)
        latest = output / "model.pt"
        newer_exists = any(
            folder.is_dir() and folder.name.removeprefix("state-").isdigit()
            and int(folder.name.removeprefix("state-")) > epoch
            for folder in output.glob("state-*")
        )
        if not newer_exists:
            copy_atomic(checkpoint / "model.pt", latest)
    accelerator.wait_for_everyone()


def restore_model(model, file, cfg, stage, device="cpu", world_digest=None):
    file = Path(file)
    if not file.is_file():
        raise FileNotFoundError(f"{file}: run Phase {'A' if stage == 'world' else 'B'} or supply the matching model.pt")
    payload = torch.load(file, map_location=device, weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format") != 1 or payload.get("stage") != stage
            or payload.get("contract") != model_contract(cfg, stage) or not isinstance(payload.get("state_dict"), dict)):
        raise ValueError(f"{file}: checkpoint stage or configuration mismatch for {stage}")
    if stage == "translator" and (not world_digest or payload.get("world_checkpoint_sha256") != world_digest):
        raise ValueError(f"{file}: translator was trained with a different Phase A checkpoint")
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"{file}: strict {stage} checkpoint key/shape mismatch: {error}") from error
    return model


def validate_metrics(accelerator, loader, run_batch):
    totals = {}
    count = 0
    for batch in loader:
        with torch.no_grad(), accelerator.autocast():
            metrics = run_batch(batch)
        size = int(batch["domain_id"].shape[0])
        gathered = accelerator.gather_for_metrics({key: value.detach().float().expand(size) for key, value in metrics.items()})
        count += next(iter(gathered.values())).numel()
        for key, values in gathered.items():
            totals[key] = totals.get(key, 0.0) + float(values.sum())
    if not count:
        raise ValueError("Validation loader was empty")
    return {f"validation/{key}": value / count for key, value in totals.items()}


def optimization_step(accelerator, model, optimizer, scheduler, metrics, clip):
    loss = metrics["loss"]
    if not torch.isfinite(loss):
        raise ValueError(f"Non-finite loss on {accelerator.device}: {loss.detach().item()}")
    accelerator.backward(loss)
    if accelerator.sync_gradients:
        norm = accelerator.clip_grad_norm_(model.parameters(), clip)
        if norm is not None and not torch.isfinite(norm) and accelerator.scaler is None:
            raise ValueError(f"Non-finite gradient norm on {accelerator.device}")
    optimizer.step()
    if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def train(args):
    cfg = read_config(args.config)
    train_cfg = cfg["training"]
    accelerator = get_accelerator(cfg, int(train_cfg["accumulation"]))
    accelerator.print(f"Phase A on {accelerator.num_processes} ranks ({accelerator.device}, {accelerator.distributed_type})")
    loaders = load_data(cfg, accelerator, int(train_cfg["batch_size"]), int(train_cfg["samples_per_epoch"]),
                        int(train_cfg.get("validation_samples", 512)), train_cfg.get("cover_first_epoch", False))
    train_loader, val_loader, sampler, fingerprint = loaders
    llm = FrozenLanguageModel.load(cfg["llm"], accelerator.device, llm_dtype(accelerator.device, accelerator.mixed_precision))
    condition = llm.encode(list(DOMAIN_PROMPTS.values()))
    width = llm.hidden_dim
    del llm
    if accelerator.device.type == "cuda":
        torch.cuda.empty_cache()
    model = JEPAJobsWorldModel.load(cfg["world"], width, cfg["energy"])
    optimizer = make_optimizer(model, train_cfg["lr"], train_cfg["weight_decay"])
    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)
    epochs = int(train_cfg["epochs"])
    scheduler = make_scheduler(accelerator, optimizer, len(train_loader), epochs, float(train_cfg["warmup_fraction"]))
    output = Path(cfg["paths"]["output"]) / "world"
    contract = progress_contract(cfg, "world", fingerprint, accelerator)
    start = resume_epoch(accelerator, args.resume, contract)
    live = bool(cfg.get("execution"))
    if live and not start:
        model.eval()
        baseline = validate_world(accelerator, model, val_loader, condition, cfg)
        if accelerator.is_main_process:
            phase_record(cfg, "a", {"epoch": 0, "train_steps": 0, **baseline})
    for epoch in range(start, epochs):
        sampler.set_epoch(epoch)
        train_loader.set_epoch(epoch)
        model.train()
        training_total = torch.zeros((), device=accelerator.device)
        updates = 0
        optimizer_updates = 0
        for batch in train_loader:
            with accelerator.accumulate(model), accelerator.autocast():
                metrics = world_batch(model, batch, condition)
                optimization_step(accelerator, model, optimizer, scheduler, metrics, float(train_cfg["clip"]))
            training_total += metrics["loss"].detach()
            updates += 1
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                optimizer_updates += 1
            if accelerator.sync_gradients and budget_exit(accelerator):
                break
        model.eval()
        val = validate_metrics(accelerator, val_loader, lambda batch: world_batch(model, batch, condition))
        if live:
            val.update(validate_world(accelerator, model, val_loader, condition, cfg))
        val["train/loss"] = float(accelerator.reduce(training_total / updates, reduction="mean"))
        val["train/lr"] = float(scheduler.get_last_lr()[0])
        accelerator.print(json.dumps({"epoch": epoch + 1, **val}))
        accelerator.log(val, step=epoch + 1)
        save_epoch(accelerator, model, output, cfg, "world", epoch + 1, contract)
        if live and accelerator.is_main_process:
            best = select_checkpoint(cfg, "a", output / f"state-{epoch + 1}" / "model.pt",
                                     val["validation/prediction"], {"epoch": epoch + 1}, minimize=True)
            phase_record(cfg, "a", {"epoch": epoch + 1, "train_steps": updates, "optimizer_updates": optimizer_updates, "best": best, **val})
        if budget_exit(accelerator):
            accelerator.print("Phase A reached its cooperative validation and checkpoint deadline")
            break
    accelerator.end_training()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train(args)


if __name__ == "__main__":
    main()
