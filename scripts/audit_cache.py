"""Validate the complete Parquet cache, label masks and balanced sampling."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.preprocess_traces import DOMAINS, parquet_schema
from data.unified_dataset import UnifiedDataset, WeightedDomainSampler
from train_phase_a_world import read_config
from training_ops import atomic_json


def audit(cfg, minimum_rows):
    root = Path(cfg["paths"]["cache"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    dim = cfg["world"]["jepa_dim"]
    if (manifest["parameters"]["model_id"], manifest["parameters"]["revision"],
        manifest["parameters"]["jepa_dim"]) != (cfg["world"]["model_id"], cfg["world"]["revision"], dim):
        raise ValueError("Cache provenance differs from the selected pretrained world encoder")
    if set(manifest["domains"]) != set(DOMAINS):
        raise ValueError("The cache must contain all five requested domains")
    groups = defaultdict(set)
    total = 0
    report = {}
    for name in DOMAINS:
        entry = manifest["domains"][name]
        counts, missing = Counter(), Counter()
        malformed = 0
        for filename in entry["files"]:
            with pq.ParquetFile(root / entry["directory"] / filename) as parquet:
                if not parquet.schema_arrow.equals(parquet_schema(dim)):
                    raise ValueError(f"Unexpected schema in {filename}")
                for batch in parquet.iter_batches(batch_size=1024):
                    domains = batch["domain"].to_pylist()
                    splits = batch["split"].to_pylist()
                    if set(domains) != {name} or not set(splits).issubset({"train", "validation"}):
                        raise ValueError(f"Unknown domain or split in {filename}")
                    counts.update(splits)
                    for group, split in zip(batch["group"].to_pylist(), splits, strict=True):
                        if not group:
                            raise ValueError(f"Missing trajectory group in {filename}")
                        groups[(name, split)].add(group)
                    for key in ("state_vec", "action_vec", "next_state_vec"):
                        array = batch[key]
                        malformed += array.null_count + array.values.null_count
                        malformed += int((~np.isfinite(array.values.to_numpy(zero_copy_only=False))).sum())
                    for key in ("friction_target", "retention_target"):
                        array = batch[key]
                        missing[key] += array.null_count
                        values = array.drop_null().to_numpy(zero_copy_only=False)
                        malformed += int((~np.isfinite(values) | (values < 0) | (values > 1)).sum())
        overlap = len(groups[name, "train"] & groups[name, "validation"])
        if dict(counts) != entry["counts"] or overlap or malformed:
            raise ValueError(f"{name}: manifest counts={dict(counts)}, leaked trajectories={overlap}, invalid values={malformed}")
        total += counts.total()
        report[name] = {"transitions": counts.total(), "splits": dict(counts),
                        "group_overlap": overlap, "invalid_numeric_values": malformed,
                        "masked_unobserved_labels": dict(missing)}
    if total < minimum_rows:
        raise ValueError(f"Required at least {minimum_rows} real transitions, found {total}")
    dataset = UnifiedDataset(root, "train", expected_dim=dim)
    sampler = WeightedDomainSampler(dataset, 20000, cfg["seed"], cfg["training"].get("domain_weights"))
    selected = np.fromiter(iter(sampler), dtype=np.int64, count=len(sampler))
    sample_distribution = {}
    for domain, (start, count) in dataset.domain_ranges.items():
        fraction = float(((selected >= start) & (selected < start + count)).mean())
        if abs(fraction - 0.2) > 0.02:
            raise ValueError(f"WeightedDomainSampler is not balanced in {domain}: {fraction:.4f}")
        sample_distribution[domain] = fraction
    return {"manifest_sha256": dataset.fingerprint, "model_id": cfg["world"]["model_id"],
            "model_revision": cfg["world"]["revision"], "transitions": total,
            "domains": report, "weighted_sampler_fractions": sample_distribution}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, default=181239)
    args = parser.parse_args()
    if args.minimum_rows < 1:
        parser.error("--minimum-rows must be positive")
    result = audit(read_config(args.config), args.minimum_rows)
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
