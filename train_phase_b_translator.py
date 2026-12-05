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
from train_phase_a_world import (
    DEFAULT_CONFIG, batch_condition, checkpoint_digest, get_accelerator, llm_dtype, load_data, make_optimizer, make_scheduler,
    optimization_step, progress_contract, read_config, restore_model, resume_epoch, save_epoch, validate_metrics,
)


def translator_modules(llm, cfg):
    settings = cfg["translator"]
    projector = LatentToSoftPrompt(cfg["world"]["jepa_dim"], int(settings["hidden_dim"]), llm.embed_dim)
    decoder = FrozenTranslator(llm, int(settings["max_new_tokens"]), float(settings["temperature"]), int(settings["top_k"]))
    return projector, decoder


def translator_batch(model, world, decoder, criterion, language_conditions, batch, cfg, seed, training):
    condition = batch_condition(language_conditions, batch)
    with torch.autocast(device_type=condition.hidden.device.type, enabled=False):
        plan = world.roll_idea_ball(condition, state=batch["state_vec"], domains=batch["domain_id"], seed=seed)
    soft = model(plan.z)
    prefixes = [decoder.translation_prefix()] * int(soft.size(0))
    if training:
        generator = torch.Generator(device=condition.hidden.device).manual_seed(seed + 417)
        return criterion(decoder, prefixes, soft, plan.z, float(cfg["translator"]["kl_weight"]), generator)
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
    for epoch in range(start, epochs):
        sampler.set_epoch(epoch)
        train_loader.set_epoch(epoch)
        projector.train()
        distances = torch.zeros((), device=accelerator.device)
        for step, batch in enumerate(train_loader):
            seed = cfg["seed"] + (epoch * len(train_loader) + step) * accelerator.num_processes + accelerator.process_index
            with accelerator.accumulate(projector), accelerator.autocast():
                metrics = translator_batch(projector, world, decoder, criterion, language_conditions, batch, cfg, seed, training=True)
                optimization_step(accelerator, projector, optimizer, scheduler, metrics, float(base["clip"]))
            distances += metrics["distance"].detach()
        projector.eval()
        summary = validate_metrics(accelerator, val_loader, lambda batch: translator_batch(
            projector, world, decoder, criterion, language_conditions, batch, cfg, cfg["seed"] + 923, training=False
        ))
        summary["train/distance"] = float(accelerator.reduce(distances / len(train_loader), reduction="mean"))
        summary["train/lr"] = float(scheduler.get_last_lr()[0])
        accelerator.print(json.dumps({"epoch": epoch + 1, **summary}))
        accelerator.log(summary, step=epoch + 1)
        save_epoch(accelerator, projector, path / "translator", cfg, "translator", epoch + 1, contract)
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
