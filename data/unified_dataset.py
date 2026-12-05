"""Memory-bounded Parquet dataset and deterministic domain-balanced sampler."""
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

from data.preprocess_traces import CACHE_VERSION, DOMAINS, parquet_schema


@dataclass(frozen=True)
class WorldTransitionSample:
    domain_prompt: str
    state_vec: torch.Tensor
    action_vec: torch.Tensor
    next_state_vec: torch.Tensor
    friction_target: float | None
    retention_target: float | None
    domain: str


class UnifiedDataset(Dataset):
    def __init__(self, root, split, expected_dim=None, cached_groups=8, preload=False):
        self.root = Path(root)
        if cached_groups < 1 or split not in ("train", "validation"):
            raise ValueError(f"Invalid cache capacity or split: {cached_groups}, {split!r}")
        source = self.root / "manifest.json"
        if not source.is_file():
            raise FileNotFoundError(f"{source} missing. Run data/preprocess_traces.py for the configured mode.")
        manifest = json.loads(source.read_text(encoding="utf-8"))
        self.parameters = manifest["parameters"]
        self.fingerprint = hashlib.sha256(json.dumps(self.parameters, sort_keys=True).encode()).hexdigest()
        self.dim = int(self.parameters["jepa_dim"])
        if self.parameters["version"] != CACHE_VERSION or (expected_dim is not None and expected_dim != self.dim):
            raise ValueError(f"{source}: incompatible version/dimension {self.parameters['version']}/{self.dim}, expected {CACHE_VERSION}/{expected_dim}")
        domain_info = manifest["domains"]
        if not domain_info or set(domain_info).difference(DOMAINS):
            raise ValueError(f"{source}: invalid domains {sorted(domain_info)}")
        self.groups = []
        self.ends = []
        self.domain_ranges = {}
        self.capacity = cached_groups
        self.cache = OrderedDict()
        total = 0
        for domain in DOMAINS:
            if domain not in domain_info:
                continue
            first = total
            entry = domain_info[domain]
            for filename in entry["files"]:
                path = self.root / entry["directory"] / filename
                with pq.ParquetFile(path) as source_file:
                    if not source_file.schema_arrow.equals(parquet_schema(self.dim)):
                        raise ValueError(f"{path}: unexpected Parquet schema {source_file.schema_arrow}")
                    for group in range(source_file.num_row_groups):
                        splits = source_file.read_row_group(group, columns=["split"])["split"].to_pylist()
                        if not set(splits).issubset({"train", "validation"}):
                            raise ValueError(f"{path}: invalid split name in row group {group}")
                        indices = np.flatnonzero(np.asarray(splits) == split).astype(np.int32)
                        if not len(indices):
                            continue
                        total += len(indices)
                        self.groups.append((path, group, indices, domain))
                        self.ends.append(total)
            actual = total - first
            if actual != int(entry["counts"][split]):
                raise ValueError(f"{domain}: cache count mismatch for {split}, got {actual}, manifest={entry['counts'][split]}")
            if actual:
                self.domain_ranges[domain] = (first, actual)
        if not total:
            raise ValueError(f"{self.root}: split {split!r} has no rows")

        if preload:
            self.capacity = len(self.groups)
            for group_id in range(len(self.groups)):
                self._read_group(group_id)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        group_id = bisect_right(self.ends, index)
        path, row_group, indices, domain = self.groups[group_id]
        from_index = self.ends[group_id - 1] if group_id else 0
        row_id = int(indices[index - from_index])
        columns = self._read_group(group_id)
        if columns["domain"][row_id] != domain:
            raise ValueError(f"{path}: manifest domain {domain} differs from row {row_id}")
        vectors = [torch.from_numpy(columns[key][row_id].copy())
                   for key in ("state_vec", "action_vec", "next_state_vec")]
        return WorldTransitionSample(columns["domain_prompt"][row_id], *vectors,
                                     columns["friction_target"][row_id], columns["retention_target"][row_id], domain)

    def _read_group(self, group_id):
        path, row_group, _, _ = self.groups[group_id]
        if group_id not in self.cache:
            with pq.ParquetFile(path) as source:
                table = source.read_row_group(row_group).combine_chunks()
            columns = {}
            for key in ("state_vec", "action_vec", "next_state_vec"):
                array = table[key].chunk(0)
                columns[key] = np.asarray(array.values).reshape(-1, self.dim)
            for key in ("domain", "domain_prompt", "friction_target", "retention_target"):
                columns[key] = table[key].to_pylist()
            self.cache[group_id] = columns
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        columns = self.cache[group_id]
        self.cache.move_to_end(group_id)
        return columns


class WeightedDomainSampler(Sampler[int]):
    """Generate one reproducible global stream for Accelerate to partition across ranks."""

    def __init__(self, dataset, samples, seed, weights=None, cover_first_epoch=False):
        if samples < 1:
            raise ValueError("samples must be positive")
        self.samples = samples
        self.seed = seed
        self.epoch = 0
        self.cover_first_epoch = cover_first_epoch
        self.dataset_size = len(dataset)
        if cover_first_epoch and samples < self.dataset_size:
            raise ValueError("First-epoch coverage needs at least one sample per training transition")
        self.domains = tuple(dataset.domain_ranges)
        self.ranges = tuple(dataset.domain_ranges[name] for name in self.domains)
        weights = weights if weights is not None else dict.fromkeys(self.domains, 1.0)
        if set(weights) != set(self.domains):
            raise ValueError(f"Sampler weights must name each active domain, got {sorted(weights)}")
        self.probabilities = torch.tensor([weights[name] for name in self.domains], dtype=torch.float64)
        if not torch.isfinite(self.probabilities).all() or (self.probabilities <= 0).any():
            raise ValueError("Domain weights must be finite and positive")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        coverage = self.dataset_size if self.epoch == 0 and self.cover_first_epoch else 0
        remaining = self.samples - coverage
        choices = torch.multinomial(self.probabilities, remaining, replacement=True, generator=generator) if remaining else torch.empty(0, dtype=torch.long)
        indices = torch.empty_like(choices)
        for domain, (start, count) in enumerate(self.ranges):
            mask = choices == domain
            indices[mask] = torch.randint(start, start + count, (int(mask.sum()),), generator=generator)
        if coverage:
            indices = torch.cat((torch.arange(coverage), indices))
            indices = indices[torch.randperm(self.samples, generator=generator)]
        return iter(indices.tolist())

    def __len__(self):
        return self.samples


def collate_fn(samples):
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    result = {
        "domain_prompt": [sample.domain_prompt for sample in samples],
        "domain_id": torch.tensor([DOMAINS.index(sample.domain) for sample in samples], dtype=torch.long),
    }
    for key in ("state_vec", "action_vec", "next_state_vec"):
        result[key] = torch.stack([getattr(sample, key) for sample in samples])
        if result[key].ndim != 2 or not torch.isfinite(result[key]).all():
            raise ValueError(f"{key}: expected finite [B, D]")
    for key in ("friction_target", "retention_target"):
        values = [getattr(sample, key) for sample in samples]
        mask = torch.tensor([value is not None for value in values], dtype=torch.bool)
        target = torch.tensor([0.0 if value is None else value for value in values], dtype=torch.float32)
        if not torch.isfinite(target).all() or ((target < 0) | (target > 1)).any():
            raise ValueError(f"{key}: expected values inside [0, 1]")
        result[key] = target
        result[key + "_mask"] = mask
    return result
