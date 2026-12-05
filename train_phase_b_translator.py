"""Fit the embedding projector from real-string cycle consistency."""
import argparse
import json
import logging
from pathlib import Path

import torch

from data.preprocess_traces import DOMAIN_PROMPTS
from models.conditioner import FrozenLanguageModel
from models.energy_field import JEPAJobsWorldModel
from models.translator import FrozenTranslator, LatentToSoftPrompt, RoundTripConsistencyLoss
from training_ops import budget_exit, phase_record, select_checkpoint, text_metrics
from train_phase_a_world import (
    DEFAULT_CONFIG, batch_condition, checkpoint_digest, get_accelerator, llm_dtype, load_data, make_optimizer, make_scheduler,
    optimization_step, progress_contract, read_config, restore_model, resume_epoch, save_epoch, validate_metrics,
)


def translator_modules(llm, cfg):
    settings = cfg["translator"]
    projector = LatentToSoftPrompt(cfg["world"]["jepa_dim"], int(settings["hidden_dim"]), llm.embed_dim)
    decoder = FrozenTranslator(llm, int(settings["max_new_tokens"]), float(settings["temperature"]), int(settings["top_k"]))
    return projector, decoder


def translator_batch(model, world, decoder, criterion, language_conditions, batch, cfg, seed, training, detailed=False, kl_weight=None):
    condition = batch_condition(language_conditions, batch)
    with torch.autocast(device_type=condition.hidden.device.type, enabled=False):
        plan = world.roll_idea_ball(condition, state=batch["state_vec"], domains=batch["domain_id"], seed=seed,
                                    steps=cfg["translator"].get("planning_steps"))
    soft = model(plan.z)
    prefixes = [decoder.translation_prefix()] * int(soft.size(0))
    if training or detailed:
        generator = torch.Generator(device=condition.hidden.device).manual_seed(seed + 417)
        strength = float(cfg["translator"]["kl_weight"]) if kl_weight is None else kl_weight
        return criterion(decoder, prefixes, soft, plan.z, strength, generator, include_text=detailed)
    responses = [decoder.generate(prefix, soft[index:index + 1]).text for index, prefix in enumerate(prefixes)]
    similarities = criterion.similarities(responses, plan.z)
    return {"distance": (1 - similarities).mean(), "cosine": similarities.mean()}


def train(args):
    cfg = read_config(args.config)
    settings, base = cfg["translator"], cfg["training"]
    accelerator = get_accelerator(cfg, int(base["accumulation"]), wrap_predictor=False)
    accelerator.print(f"Phase B on {accelerator.num_processes} ranks ({accelerator.device}, {accelerator.distributed_type})")
    train_loader, val_loader, sampler, fingerprint = load_data(
        cfg, accelerator, int(settings["batch_size"]), int(settings["samples_per_epoch"]),
        int(settings.get("validation_samples", 16))
    )
    llm = FrozenLanguageModel.load(cfg["llm"], accelerator.device, llm_dtype(accelerator.device, accelerator.mixed_precision))
    language_conditions = llm.encode(list(DOMAIN_PROMPTS.values()))
    path = Path(cfg["paths"]["output"])
    world_checkpoint = args.world_checkpoint or path / "world" / "model.pt"
    world = JEPAJobsWorldModel.load(cfg["world"], llm.hidden_dim, cfg["energy"])
    restore_model(world, world_checkpoint, cfg, "world")
    world.eval().requires_grad_(False).to(accelerator.device)
    projector, decoder = translator_modules(llm, cfg)
    criterion = RoundTripConsistencyLoss(llm, world.condition_action)
    optimizer = make_optimizer(projector, float(settings["lr"]), float(base["weight_decay"]))
    projector, optimizer, train_loader, val_loader = accelerator.prepare(projector, optimizer, train_loader, val_loader)
    epochs = int(settings["epochs"])
    scheduler = make_scheduler(accelerator, optimizer, len(train_loader), epochs, float(base["warmup_fraction"]))
    contract = progress_contract(cfg, "translator", fingerprint, accelerator)
    contract["world_checkpoint_sha256"] = checkpoint_digest(world_checkpoint)
    start = resume_epoch(accelerator, args.resume, contract)
    live = bool(cfg.get("execution"))
    curriculum = settings.get("curriculum")
    token_cap = decoder.max_new_tokens

    def check_translation():
        if not live:
            return validate_metrics(accelerator, val_loader, lambda batch: translator_batch(
                projector, world, decoder, criterion, language_conditions, batch, cfg, cfg["seed"] + 923, training=False
            ))
        examples = []
        decoder.max_new_tokens = int(settings.get("validation_max_new_tokens", token_cap))

        def measure(batch):
            metrics = translator_batch(projector, world, decoder, criterion, language_conditions, batch, cfg,
                                       cfg["seed"] + 923, training=False, detailed=True,
                                       kl_weight=float(settings["kl_weight"]))
            examples.extend(metrics.pop("responses"))
            return metrics

        summary = validate_metrics(accelerator, val_loader, measure)
        summary["text"] = text_metrics(examples)
        return summary

    if live and not start:
        projector.eval()
        initial = check_translation()
        if accelerator.is_main_process:
            phase_record(cfg, "b", {"epoch": 0, "train_steps": 0, **initial})

    for epoch in range(start, epochs):
        sampler.set_epoch(epoch)
        train_loader.set_epoch(epoch)
        projector.train()
        distances = torch.zeros((), device=accelerator.device)
        updates = 0
        optimizer_updates = 0
        last_stage = None
        for step, batch in enumerate(train_loader):
            strength = None
            if curriculum:
                fraction = (epoch * len(train_loader) + step) / (epochs * len(train_loader))
                stage = 1 if fraction < 0.4 else 2
                settings_stage = curriculum[f"stage_{stage}"]
                decoder.max_new_tokens = int(settings_stage["max_new_tokens"])
                strength = float(settings_stage["kl_weight"])
                if stage != last_stage:
                    accelerator.print(f"Phase B curriculum stage {stage}: max_new_tokens={decoder.max_new_tokens}, kl_weight={strength}")
                    last_stage = stage
            seed = cfg["seed"] + (epoch * len(train_loader) + step) * accelerator.num_processes + accelerator.process_index
            with accelerator.accumulate(projector), accelerator.autocast():
                metrics = translator_batch(projector, world, decoder, criterion, language_conditions, batch, cfg, seed, training=True, kl_weight=strength)
                optimization_step(accelerator, projector, optimizer, scheduler, metrics, float(base["clip"]))
            distances += metrics["distance"].detach()
            updates += 1
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                optimizer_updates += 1
            if accelerator.sync_gradients and budget_exit(accelerator):
                break
        projector.eval()
        summary = check_translation()
        summary["train/distance"] = float(accelerator.reduce(distances / updates, reduction="mean"))
        summary["train/lr"] = float(scheduler.get_last_lr()[0])
        accelerator.print(json.dumps({"epoch": epoch + 1, **summary}))
        accelerator.log({key: value for key, value in summary.items() if isinstance(value, (float, int))}, step=epoch + 1)
        save_epoch(accelerator, projector, path / "translator", cfg, "translator", epoch + 1, contract)
        if live and accelerator.is_main_process:
            best = select_checkpoint(cfg, "b", path / "translator" / f"state-{epoch + 1}" / "model.pt",
                                     summary["validation/cosine"], {"epoch": epoch + 1}, minimize=False)
            phase_record(cfg, "b", {"epoch": epoch + 1, "train_steps": updates,
                                     "optimizer_updates": optimizer_updates, "curriculum_stage": last_stage, "best": best, **summary})
        if budget_exit(accelerator):
            accelerator.print("Phase B reached its cooperative validation and checkpoint deadline")
            break
    accelerator.end_training()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--world-checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train(args)


if __name__ == "__main__":
    main()
