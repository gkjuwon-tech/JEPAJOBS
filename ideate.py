"""Plan in continuous latent space, then decode the plan into natural language."""
import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import random

import torch

from data.preprocess_traces import DOMAINS
from models.conditioner import FrozenLanguageModel
from models.energy_field import JEPAJobsWorldModel, Plan
from models.translator import RoundTripConsistencyLoss
from train_phase_a_world import DEFAULT_CONFIG, checkpoint_digest, llm_dtype, read_config, restore_model
from train_phase_b_translator import translator_modules


LOG = logging.getLogger("jepa.ideate")


@dataclass(frozen=True)
class IdeationResult:
    plan: Plan
    text: str
    cosine: float
    baseline: str | None


class IdeationEngine:
    def __init__(self, llm, world, projector, decoder):
        self.llm = llm
        self.world = world
        self.projector = projector
        self.decoder = decoder
        self.cycle = RoundTripConsistencyLoss(llm, world.condition_action)

    @classmethod
    def load(cls, cfg, device, world_checkpoint=None, translator_checkpoint=None, max_new_tokens=None):
        path = Path(cfg["paths"]["output"])
        world_checkpoint = world_checkpoint or path / "world" / "model.pt"
        translator_checkpoint = translator_checkpoint or path / "translator" / "model.pt"
        for checkpoint in (world_checkpoint, translator_checkpoint):
            if not Path(checkpoint).is_file():
                raise FileNotFoundError(f"{checkpoint}: train Phase A and Phase B before inference")
        language = FrozenLanguageModel.load(cfg["llm"], device, llm_dtype(device, cfg["distributed"]["mixed_precision"]))
        world = JEPAJobsWorldModel.load(cfg["world"], language.hidden_dim, cfg["energy"])
        restore_model(world, world_checkpoint, cfg, "world")
        world.eval().requires_grad_(False).to(device)
        projector, decoder = translator_modules(language, cfg)
        restore_model(projector, translator_checkpoint, cfg, "translator", world_digest=checkpoint_digest(world_checkpoint))
        projector.eval().requires_grad_(False).to(device)
        if max_new_tokens is not None:
            if max_new_tokens < 1:
                raise ValueError("max_new_tokens must be positive")
            decoder.max_new_tokens = max_new_tokens
        return cls(language, world, projector, decoder)

    def run(self, prompt, seed, compare_baseline=False, on_step=None):
        condition = self.llm.encode([prompt])
        result = self.world.roll_idea_ball(condition, seed=seed, on_step=on_step)
        with torch.no_grad():
            idea = self.decoder.generate(self.decoder.translation_prefix(), self.projector(result.z)).text
            if not idea:
                raise ValueError("Frozen translator returned no text. Inspect the translator checkpoint and decoding budget.")
            baseline = self.decoder.generate(self.llm.chat_ids(prompt)).text if compare_baseline else None
            similarity = float(self.cycle.similarities([idea], result.z)[0])
        return IdeationResult(result, idea, similarity, baseline)


def payload(result, seed, compare_baseline, reveal):
    metrics = {"initial": result.plan.history[0], "final": result.plan.history[-1], "history": result.plan.history,
               "domain": DOMAINS[int(result.plan.domain[0])], "round_trip_cosine": result.cosine}
    if not compare_baseline:
        return {"metrics": metrics, "idea": result.text}
    pairs = [("JEPA-JOBS", result.text), ("Baseline", result.baseline)]
    random.Random(seed).shuffle(pairs)
    candidates = {letter: text for letter, (_, text) in zip(("A", "B"), pairs, strict=True)}
    output = {"metrics": metrics, "responses": candidates}
    if reveal:
        output["assignments"] = {letter: name for letter, (name, _) in zip(("A", "B"), pairs, strict=True)}
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--world-checkpoint", type=Path)
    parser.add_argument("--translator-checkpoint", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--compare-baseline", action="store_true")
    parser.add_argument("--reveal-baseline", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if (args.prompt is None) == (args.prompt_file is None):
        parser.error("supply exactly one of --prompt or --prompt-file")
    if args.reveal_baseline and not args.compare_baseline:
        parser.error("--reveal-baseline requires --compare-baseline")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = read_config(args.config)
    seed = cfg["seed"] if args.seed is None else args.seed
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    engine = IdeationEngine.load(cfg, torch.device(args.device), args.world_checkpoint, args.translator_checkpoint,
                                 args.max_new_tokens)
    result = engine.run(prompt, seed, args.compare_baseline)
    output = payload(result, seed, args.compare_baseline, args.reveal_baseline)
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return
    for step in result.plan.history:
        picked = "accepted" if step["accepted"] else "rejected"
        print(f"step={step['step']:02d} {picked} energy={step['energy']:+.6f} "
              f"friction={step['friction']:.6f} empowerment={step['empowerment']:.6f} "
              f"compression={step['compression']:+.6f}")
    print(f"round_trip_cosine={result.cosine:+.6f}")
    if args.compare_baseline:
        for letter, response in output["responses"].items():
            print(f"\n## {letter}\n\n{response}")
        if args.reveal_baseline:
            print("\n" + json.dumps(output["assignments"], ensure_ascii=False))
    else:
        print(f"\n{result.text}")


if __name__ == "__main__":
    main()
