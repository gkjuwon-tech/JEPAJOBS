"""Compare fixed proposals in a trained Phase A field without decoding text.

Each candidate and the context-derived action share a state, condition, domain
and perturbations. The action projection was trained with domain prompts.
Free-form proposals use that projection experimentally. The output reports
field energy, which requires calibration against real outcomes for ranking.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from data.preprocess_traces import DOMAINS
from models.conditioner import FrozenLanguageModel
from models.energy_field import JEPAJobsWorldModel
from train_phase_a_world import checkpoint_digest, llm_dtype, read_config, restore_model


@torch.no_grad()
def compare_proposals(language, world, context, candidates, domain, seed):
    condition = language.encode([context])
    state, anchor, _ = world.priors(condition)
    domain_ids = torch.tensor([DOMAINS.index(domain)], device=anchor.device)
    reference = anchor.unsqueeze(1)
    perturbations = world.directions(reference, seed)
    baseline = world.energy(state, reference, condition, domain_ids, anchor, perturbations).values()
    if not all(math.isfinite(value) for value in baseline.values()):
        raise ValueError("Phase A produced nonfinite terms for the reference")
    actions = world.condition_action(language.encode(candidates))
    results = []
    for candidate, action in zip(candidates, actions, strict=True):
        # [D] -> [1, 1, D], with precisely the same state and disturbances as the reference.
        terms = world.energy(state, action.reshape(1, 1, -1), condition, domain_ids, anchor, perturbations).values()
        if not all(math.isfinite(value) for value in terms.values()):
            raise ValueError("Phase A produced nonfinite terms for a candidate")
        results.append({
            "proposal": candidate,
            "terms": terms,
            "delta_from_reference": {name: value - baseline[name] for name, value in terms.items()},
        })
    return {"reference_terms": baseline, "candidates": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--context", required=True, help="Shared context and scenario")
    parser.add_argument("--candidate", required=True, action="append", help="Repeat for each proposed intervention")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.context.strip() or any(not text.strip() for text in args.candidate):
        parser.error("Context and candidates must contain text")
    if not args.checkpoint.is_file():
        parser.error(f"Phase A checkpoint does not exist: {args.checkpoint}")
    config = read_config(args.config)
    device = torch.device(args.device)
    dtype = llm_dtype(device, config["distributed"]["mixed_precision"])
    language = FrozenLanguageModel.load(config["llm"], device, dtype)
    world = JEPAJobsWorldModel.load(config["world"], language.hidden_dim, config["energy"])
    restore_model(world, args.checkpoint, config, "world")
    world = world.eval().requires_grad_(False).to(device)
    seed = int(config["seed"])
    report = compare_proposals(language, world, args.context, args.candidate, args.domain, seed)
    print(json.dumps({
        "domain": args.domain,
        "context": args.context,
        "state_source": "context_prior",
        "reference": "context_action_prior",
        "proposal_encoding": "phase_a_condition_action",
        "encoder_max_tokens": int(config["llm"]["max_tokens"]),
        "seed": seed,
        "checkpoint_sha256": checkpoint_digest(args.checkpoint),
        **report,
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
