"""Live measurement, deadline signaling and selection of durable checkpoints."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

import torch
from torch.nn import functional as F

from data.preprocess_traces import DOMAINS


CLICHES = (
    re.compile(r"기존.{1,70}(?:집중한다면|집중하는 반면|중점을 둔다면)"),
    re.compile(r"패러다임(?:을)?\s*전환"),
    re.compile(r"혁신적인\s*(?:솔루션|접근)"),
    re.compile(r"game.changer|paradigm shift|unlike existing|revolutionary solution", re.IGNORECASE),
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path, row):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path, row):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.partial")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(row, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(target)


def budget_exit(accelerator):
    cutoff = os.environ.get("JEPA_STAGE_TRAIN_UNTIL")
    if not cutoff:
        return False
    local = torch.tensor([float(time.time() >= float(cutoff))], device=accelerator.device)
    return bool(accelerator.reduce(local, reduction="max").item())


def phase_record(settings, phase, values):
    destination = settings.get("execution", {}).get("logs")
    if destination:
        append_jsonl(Path(destination) / f"phase_{phase}_metrics.jsonl",
                     {"timestamp_utc": utc_now(), **values})


def select_checkpoint(settings, phase, candidate, score, fields, minimize):
    from train_phase_a_world import checkpoint_digest, copy_atomic

    directory = settings.get("execution", {}).get("checkpoints")
    if not directory:
        return False
    if not math.isfinite(score):
        raise ValueError(f"Phase {phase.upper()} selection metric is non-finite")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"phase_{phase}_best.pt"
    state = root / f"phase_{phase}_best.json"
    if target.is_file() != state.is_file():
        raise RuntimeError(f"Partial checkpoint selection at {target}; inspect the prior run before resuming")
    if state.is_file():
        previous = json.loads(state.read_text(encoding="utf-8"))
        if previous["sha256"] != checkpoint_digest(target):
            raise ValueError(f"Checkpoint digest mismatch at {target}")
        if (score >= previous["score"]) if minimize else (score <= previous["score"]):
            return False
    copy_atomic(candidate, target)
    atomic_json(state, {"timestamp_utc": utc_now(), "score": score, "sha256": checkpoint_digest(target), **fields})
    return True


def text_metrics(texts):
    sequences = [re.findall(r"\w+|[^\w\s]", text.lower()) for text in texts]
    unigrams = [token for sequence in sequences for token in sequence]
    bigrams = [pair for sequence in sequences for pair in zip(sequence, sequence[1:])]
    return {"responses": len(texts), "nonempty_responses": sum(bool(text.strip()) for text in texts),
            "distinct_1": len(set(unigrams)) / max(1, len(unigrams)),
            "distinct_2": len(set(bigrams)) / max(1, len(bigrams)),
            "cliche_hits": sum(len(pattern.findall(text)) for text in texts for pattern in CLICHES),
            "cliche_response_fraction": sum(any(pattern.search(text) for pattern in CLICHES)
                                            for text in texts) / max(1, len(texts))}


def validate_world(accelerator, model, loader, bank, cfg):
    from train_phase_a_world import batch_condition

    domain_ids, errors, frictions, observed, masks = [], [], [], [], []
    world = accelerator.unwrap_model(model)
    plan_inputs = {}
    with torch.no_grad(), accelerator.autocast():
        for batch in loader:
            condition = batch_condition(bank, batch)
            pred = world.predict(batch["state_vec"], batch["action_vec"].unsqueeze(1), condition, batch["domain_id"])
            future = pred.future[:, 0].float()
            target = batch["next_state_vec"]
            error = F.smooth_l1_loss(future, target, reduction="none").mean(-1)
            error += 0.30 * (1 - F.cosine_similarity(future, target, dim=-1))
            quant = (batch["domain_id"], error, pred.logits[:, 0, 0].float().sigmoid(),
                     batch["friction_target"], batch["friction_target_mask"])
            for dest, value in zip((domain_ids, errors, frictions, observed, masks),
                                   accelerator.gather_for_metrics(quant), strict=True):
                dest.append(value.cpu())
            for index, domain in enumerate(batch["domain_id"].tolist()):
                if domain not in plan_inputs:
                    plan_inputs[domain] = batch["state_vec"][index:index + 1].detach()
    domains, errors, frictions, observed, masks = map(torch.cat, (domain_ids, errors, frictions, observed, masks))
    by_domain = {}
    trajectories = []
    from models.conditioner import Condition

    for index, name in enumerate(DOMAINS):
        selected = domains == index
        valid = selected & masks
        count = int(valid.sum())
        if not selected.any():
            continue
        x = frictions[valid].double()
        y = observed[valid].double()
        centered_x = x - x.mean() if count else x
        centered_y = y - y.mean() if count else y
        denominator = centered_x.norm() * centered_y.norm()
        by_domain[name] = {
            "transitions": int(selected.sum()), "prediction_loss": float(errors[selected].mean()),
            "friction_observed": count, "friction_mse": float((x - y).square().mean()) if count else None,
            "friction_correlation": float((centered_x @ centered_y) / denominator) if count >= 2 and denominator > 0 else None,
        }
        if index in plan_inputs:
            cond = Condition(bank.hidden[index:index + 1], bank.mask[index:index + 1])
            plan = world.roll_idea_ball(cond, state=plan_inputs[index],
                                        domains=torch.tensor([index], device=plan_inputs[index].device),
                                        seed=cfg["seed"] + index)
            history = plan.history
            steps = len(history) - 1
            trajectories.append({
                "domain": name, "initial_energy": history[0]["energy"], "final_energy": history[-1]["energy"],
                "nonincreasing_fraction": sum(b["energy"] <= a["energy"] for a, b in zip(history, history[1:])) / steps,
                "accepted_fraction": sum(row["accepted"] for row in history[1:]) / steps,
                "z_rms": history[-1]["z_rms"], "clamped_fraction": history[-1]["clamped_fraction"],
            })
    return {"validation/prediction": float(errors.mean()), "domains": by_domain, "planner": trajectories}
