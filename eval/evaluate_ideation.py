"""Evaluate energy convergence and hard-text cycle similarity across four domains."""
import argparse
import json
import logging
from pathlib import Path
import statistics
import sys
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ideate import IdeationEngine
from train_phase_a_world import DEFAULT_CONFIG, read_config


PROMPTS = {
    "game": (
        "한 방과 두 버튼만으로 15분짜리 로컬 2인 협동 게임을 설계하라. 플레이 루프, 첫 60초, 관찰 가능한 실패 신호를 제시하라.",
        "Build a five-minute PC strategy game where players learn a rule by breaking it. Explain the mechanic and a playtest.",
    ),
    "music_video": (
        "3분짜리 드럼 앤 베이스 곡의 뮤직비디오를 한 장소와 출연자 한 명으로 기획하라. 후렴 전후 쇼트와 관객 반응을 관찰할 지점을 정하라.",
        "Plan a vertical indie music video shot on one phone at night. Include timecodes, recurring imagery, and a screening test.",
    ),
    "business": (
        "동네 식당의 점심 수요 변동을 줄이는 서비스를 설계하라. 2주 동안 실제 필요와 운영 마찰을 확인할 실험을 포함하라.",
        "Design a small B2B service that reduces inventory errors. Show who pays, the first intervention, and a measurable stop condition.",
    ),
    "research": (
        "작은 비디오 월드모델의 행동 조건화 효과를 1 GPU로 비교하는 연구를 기획하라. 가설, 대조군, 데이터 분할, 중단 기준을 제시하라.",
        "Design a controlled deep learning experiment to distinguish better representation compression from memorization. Give metrics and an ablation.",
    ),
}


def evaluate(engine, seed):
    records = []
    for domain, prompts in PROMPTS.items():
        for index, prompt in enumerate(prompts, 1):
            result = engine.run(prompt, seed + len(records))
            history = result.plan.history
            start, end = history[0], history[-1]
            records.append({
                "domain": domain, "case": index, "prompt": prompt, "text": result.text,
                "initial_energy": start["energy"], "final_energy": end["energy"],
                "energy_reduction": start["energy"] - end["energy"],
                "non_increasing": all(b["energy"] <= a["energy"] + 1e-8 for a, b in zip(history, history[1:])),
                "acceptance_rate": sum(step["accepted"] for step in history[1:]) / (len(history) - 1),
                "round_trip_cosine": result.cosine,
                "initial_terms": {key: start[key] for key in ("friction", "empowerment", "compression")},
                "final_terms": {key: end[key] for key in ("friction", "empowerment", "compression")},
                "history": history,
            })
    report = {}
    for domain in (*PROMPTS, "overall"):
        chosen = [record for record in records if record["domain"] == domain or domain == "overall"]
        report[domain] = {"cases": len(chosen), "all_non_increasing": all(item["non_increasing"] for item in chosen)}
        for key in ("initial_energy", "final_energy", "energy_reduction", "acceptance_rate", "round_trip_cosine"):
            report[domain][f"mean_{key}"] = statistics.mean(item[key] for item in chosen)
    return {"summary": report, "cases": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--world-checkpoint", type=Path)
    parser.add_argument("--translator-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = read_config(args.config)
    engine = IdeationEngine.load(cfg, torch.device(args.device), args.world_checkpoint, args.translator_checkpoint)
    report = evaluate(engine, cfg["seed"] if args.seed is None else args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = Path(file.name)
    temporary.replace(args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
