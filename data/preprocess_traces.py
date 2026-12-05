"""Transform downloaded trajectories into versioned Parquet shards."""
import argparse
import codecs
import csv
from contextlib import closing
from dataclasses import dataclass
import hashlib
import itertools
import json
import logging
import math
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import zipfile

import av
import ijson
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG = logging.getLogger("jepa.preprocess")
DOMAIN_PROMPTS = {
    "kuairand": "Design a short-form video or audience experience with strong viewing retention.",
    "holo4": "Design a product or interface that helps people complete tasks efficiently.",
    "gamefactory": "Design a game with responsive controls, consequential actions and readable feedback.",
    "swe": "Design a software implementation that can be built and verified with tests.",
    "lcbench": "Design a deep-learning experiment with measurable validation improvements.",
}
DOMAINS = tuple(DOMAIN_PROMPTS)
CACHE_VERSION = 1


@dataclass(frozen=True)
class Transition:
    group: str
    state: list[float] | np.ndarray
    action: list[float]
    future: list[float] | np.ndarray
    friction: float | None
    retention: float | None


def validate_keys(obj, keys, name):
    if not isinstance(obj, dict):
        raise ValueError(f"{name}: expected object, got {type(obj).__name__}")
    missing = set(keys).difference(obj)
    if missing:
        raise ValueError(f"{name}: missing {sorted(missing)}; available keys={sorted(obj)}")


class FeatureCache:
    """Stable numeric feature expansion and frozen visual encoding."""

    def __init__(self, model_id, dim, device="cpu", vision_batch=4, vision_encoder=None, revision=None):
        self.model_id = model_id
        self.revision = revision
        self.dim = dim
        self.device = torch.device(device)
        self.vision_batch = vision_batch
        self.vision_encoder = vision_encoder
        self.video_processor = None
        self.projections = {}

    def numeric(self, vector):
        values = np.asarray(vector, dtype=np.float32)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError(f"Non-finite or malformed numeric observation, shape={values.shape}")
        width = len(values)
        if width not in self.projections:
            generator = np.random.default_rng(5101 + width)
            matrix = generator.standard_normal((self.dim, width), dtype=np.float32) / math.sqrt(width)
            phase = generator.uniform(-np.pi, np.pi, size=self.dim).astype(np.float32)
            self.projections[width] = matrix, phase
        matrix, phase = self.projections[width]
        # [D, K] @ [K] -> [D]; centering makes the zero-feature vector exactly zero.
        encoded = (np.cos(np.einsum("dk,k->d", matrix, np.arcsinh(values)) + phase) - np.cos(phase)) * math.sqrt(2)
        return encoded.astype(np.float32, copy=False)

    def encode(self, items):
        if not items:
            return []
        result = []
        for start in range(0, len(items), self.vision_batch):
            chunk = items[start:start + self.vision_batch]
            if self.vision_encoder is None:
                from models.energy_field import load_vjepa
                from transformers import AutoVideoProcessor

                backbone = load_vjepa(self.model_id, self.dim, revision=self.revision)
                self.vision_encoder = backbone.encoder.eval().requires_grad_(False).to(self.device)
                self.video_processor = AutoVideoProcessor.from_pretrained(self.model_id, revision=self.revision)
                self.tubelet = int(backbone.config.tubelet_size)
                LOG.info("Loaded frozen visual encoder %s on %s", self.model_id, self.device)
            with torch.inference_mode():
                if self.video_processor is not None:
                    clips = [np.repeat(np.asarray(frame.convert("RGB"))[None, :, :, :], self.tubelet, axis=0)
                             for frame in chunk]
                    frames = self.video_processor(videos=clips, return_tensors="pt", do_sample_frames=False)
                    pixels = frames.get("pixel_values_videos")
                    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 5 or pixels.shape[:2] != (len(chunk), self.tubelet):
                        raise ValueError(f"{self.model_id}: unexpected processor shape {getattr(pixels, 'shape', None)}")
                    # [B, T, C, H, W] -> [B, N, D] -> [B, D]
                    tokens = self.vision_encoder(pixel_values_videos=pixels.to(self.device)).last_hidden_state
                    if tokens.ndim != 3 or tokens.size(-1) != self.dim:
                        raise ValueError(f"Frozen visual encoder expected [B, N, {self.dim}], got {tuple(tokens.shape)}")
                    pooled = tokens.float().mean(dim=1)
                else:
                    pooled = self.vision_encoder(chunk)
            if not isinstance(pooled, torch.Tensor) or pooled.shape != (len(chunk), self.dim):
                raise ValueError(f"Visual cache expected [{len(chunk)}, {self.dim}], got {getattr(pooled, 'shape', None)}")
            if not torch.isfinite(pooled).all():
                raise ValueError("Visual encoder produced a non-finite value")
            result.extend(pooled.cpu().float().numpy())
        return result

    def state(self, value):
        if isinstance(value, np.ndarray):
            if value.shape != (self.dim,) or not np.isfinite(value).all():
                raise ValueError(f"Cached visual state must be finite [{self.dim}], got {value.shape}")
            return value
        return self.numeric(value)


def kuai_transitions(root, info, cap):
    path = root / info["file"]
    fields = ("user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "is_click", "long_view")
    with tarfile.open(path, "r|gz") as archive:
        files = 0
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or not re.fullmatch(r"log_(standard|random)_[a-zA-Z0-9_]+\.csv", name):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"{path}: missing payload {member.name}")
            files += 1
            with stream, tempfile.TemporaryDirectory(prefix="kuairand-sort-") as temporary:
                reader = csv.DictReader(codecs.iterdecode(stream, "utf-8-sig"))
                if not set(fields).issubset(reader.fieldnames or []):
                    raise ValueError(f"{member.name}: expected {fields}, found {reader.fieldnames}")
                zero_duration = 0

                def observed_rows():
                    nonlocal zero_duration
                    for row in itertools.islice(reader, cap):
                        user, video, timestamp, watched, duration, click, long_view = (int(row[key]) for key in fields)
                        if duration < 0 or watched < 0 or click not in (0, 1) or long_view not in (0, 1):
                            raise ValueError(f"{member.name}:{reader.line_num}: invalid watch signals")
                        if duration == 0:
                            zero_duration += 1
                            continue
                        yield user, video, timestamp, watched, duration, click, long_view

                # Public standard logs contain timestamp reversals within a user. Sort on disk
                # so the 27K release does not require materializing the full log in memory.
                with closing(sqlite3.connect(Path(temporary) / "time-order.sqlite")) as database:
                    database.execute("PRAGMA journal_mode=OFF")
                    database.execute("PRAGMA temp_store=FILE")
                    database.execute("CREATE TABLE watch (user INTEGER, video INTEGER, ts INTEGER, watched INTEGER, duration INTEGER, click INTEGER, long INTEGER)")
                    database.executemany("INSERT INTO watch VALUES (?, ?, ?, ?, ?, ?, ?)", observed_rows())
                    if zero_duration:
                        LOG.warning("%s: excluded %d exposures with no recorded duration", member.name, zero_duration)
                    query = "SELECT * FROM watch ORDER BY user, ts, rowid"
                    previous_user, last_ts, previous = None, None, None
                    for user, video, timestamp, watched, duration, click, long_view in database.execute(query):
                        ratio = min(watched / duration, 1.0)
                        upcoming = [ratio, click, long_view, duration / 1000, (timestamp // 3600000) % 24]
                        if user == previous_user:
                            action = [duration / 1000, float("log_random_" in name),
                                      math.log1p((timestamp - last_ts) / 1000), (video % 8191) / 8191]
                            yield Transition(str(user), previous, action, upcoming,
                                             1 - (0.65 * ratio + 0.20 * click + 0.15 * long_view),
                                             0.50 * ratio + 0.50 * long_view)
                        previous_user, last_ts, previous = user, timestamp, upcoming
        if not files:
            raise ValueError(f"{path}: missing log_standard or log_random CSV files")


def tool_action(calls):
    if not isinstance(calls, list):
        raise ValueError(f"Expected a tool-call array, received {type(calls).__name__}")
    counts = [0.0] * 16
    numbers = []
    for call in calls:
        if isinstance(call, str):
            call = json.loads(call)
        if not isinstance(call, dict):
            raise ValueError(f"Unexpected tool call type {type(call).__name__}")
        entry = call.get("function", call)
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Tool call missing a name; keys={sorted(entry)}")
        index = int.from_bytes(hashlib.blake2s(name.encode(), digest_size=2).digest(), "little") % len(counts)
        counts[index] += 1
        arguments = entry.get("args", entry.get("arguments", {}))
        if isinstance(arguments, str):
            numbers.append(math.log1p(len(arguments)))
        elif isinstance(arguments, dict):
            numbers.extend(math.tanh(float(value) / 100.0) for value in arguments.values()
                           if isinstance(value, (int, float)) and math.isfinite(value))
        elif arguments is not None:
            raise ValueError(f"Unexpected arguments type for {name}: {type(arguments).__name__}")
    return counts + [len(calls), sum(numbers), len(numbers)]


def holo_transitions(root, info, features):
    for identifier in info["ids"]:
        path = root / "data" / "t" / f"{identifier}.json"
        trace = json.loads(path.read_text(encoding="utf-8"))
        validate_keys(trace, ("benchmark", "task", "duration_s", "success", "steps"), str(path))
        steps = list(itertools.islice((step for step in trace["steps"] if step.get("image") and not step["image"].endswith("/redacted.png")),
                                     info["screenshot_limit"]))
        if len(steps) < 2:
            LOG.debug("%s: no pair of observed screenshots", path)
            continue
        duration = float(trace["duration_s"])
        success = trace["success"]
        if not math.isfinite(duration) or duration < 0 or not isinstance(success, (bool, type(None))):
            raise ValueError(f"{path}: invalid duration or success")
        # Keep peak image memory bounded for long full trajectories.
        previous = None
        previous_step = None
        for start in range(0, len(steps), features.vision_batch):
            chunk = steps[start:start + features.vision_batch]
            images = []
            for step in chunk:
                filename = step["image"]
                if not re.fullmatch(r"img/[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+\.webp", filename):
                    raise ValueError(f"{path}: invalid image reference {filename!r}")
                with Image.open(root / filename) as image:
                    images.append(image.convert("RGB"))
            for step, state in zip(chunk, features.encode(images), strict=True):
                if previous_step is not None:
                    validate_keys(previous_step, ("calls",), str(path))
                    slowdown = 1 - math.exp(-duration / max(len(trace["steps"]), 1) / 30)
                    friction = (float(not success) + slowdown) / 2 if success is not None else slowdown
                    yield Transition(f"{trace['benchmark']}:{trace['task']}", previous, tool_action(previous_step["calls"]),
                                     state, friction, float(success) if success is not None else None)
                previous, previous_step = state, step


def game_archives(root, info):
    files = [root / name for name in info["files"]]
    for path in files:
        if path.suffix == ".zip":
            yield path
    parts = [path for path in files if path.name.startswith("part_")]
    if parts:
        with tempfile.TemporaryDirectory(prefix="game-parts-", dir=root) as directory:
            merged = Path(directory) / "merged.zip"
            with merged.open("wb") as out:
                for part in sorted(parts):
                    with part.open("rb") as stream:
                        shutil.copyfileobj(stream, out, 1024 * 1024)
            yield merged


def game_action(row, path):
    angles = ("pitch", "yaw") if "pitch" in row or "yaw" in row else ("pre_pitch", "pre_yaw")
    required = ("ws", "ad", "scs", *angles, "pitch_delta", "yaw_delta", "pos")
    validate_keys(row, required, path)
    ws, ad, special = (int(row[field]) for field in required[:3])
    if ws not in range(3) or ad not in range(3) or special not in range(4) or len(row["pos"]) != 3:
        raise ValueError(f"{path}: invalid game action category or position")
    encoded = [float(ws == value) for value in (1, 2)] + [float(ad == value) for value in (1, 2)]
    encoded += [float(special == value) for value in (1, 2, 3)]
    encoded += [float(row[field]) for field in required[3:7]]
    return encoded


def game_clip(video, actions, features, stride, label):
    ids = sorted(int(key) for key in actions)
    if not ids or ids[0] not in (0, 1) or ids != list(range(ids[0], ids[-1] + 1)) or ids[-1] < 2:
        raise ValueError(f"{label}: expected contiguous metadata frame indices starting at 0 or 1")
    requested = {}
    for target in range(max(ids[0] + 1, 2), ids[-1] + 1, stride):
        requested[target - 1] = True
        requested[target] = True
    final_frame = max(requested)
    ready = {}
    with av.open(video, mode="r") as container:
        batch = []
        batch_ids = []
        for index, frame in enumerate(container.decode(video=0)):
            if index > final_frame:
                break
            if index not in requested:
                continue
            batch.append(frame.to_image())
            batch_ids.append(index)
            if len(batch) < features.vision_batch and index != final_frame:
                continue
            for frame_id, state in zip(batch_ids, features.encode(batch), strict=True):
                if frame_id - 1 in ready and (frame_id - max(ids[0] + 1, 2)) % stride == 0:
                    previous = ready[frame_id - 1]
                    before = actions[str(frame_id - 1)]
                    after = actions[str(frame_id)]
                    action = game_action(after, f"{label}:{frame_id}")
                    if len(before.get("pos", ())) != 3:
                        raise ValueError(f"{label}:{frame_id - 1}: missing three-axis position")
                    displacement = math.dist(before["pos"], after["pos"])
                    movement_requested = int(after["ws"]) != 0 or int(after["ad"]) != 0
                    blocked = math.exp(-displacement / 0.12) if movement_requested else None
                    yield Transition(label, previous, action, state, blocked, None)
                ready = {frame_id: state}
            batch.clear()
            batch_ids.clear()
    if batch or not ready or max(ready) != max(requested):
        raise ValueError(f"{label}: video ended before its annotated frame {max(requested)}")


def game_transitions(root, info, features, stride):
    for path in game_archives(root, info):
        with zipfile.ZipFile(path) as source:
            names = set(source.namelist())
            metadata = sorted(name for name in names if re.search(r"(?:^|/)metadata/[^/]+\.json$", name))
            sample = not metadata and path.name == "sample-10.zip"
            if sample:
                metadata = sorted(name for name in names if re.fullmatch(r"sample-10/seed_\d+_part_\d+\.json", name))
            if not metadata:
                raise ValueError(f"{path}: no metadata JSON members")
            for name in tqdm(metadata, desc=path.name, leave=False):
                if sample:
                    movie = str(Path(name).with_suffix(".mp4"))
                else:
                    prefix, base = name.rsplit("metadata/", maxsplit=1)
                    movie = prefix + "video/" + Path(base).with_suffix(".mp4").name
                if movie not in names:
                    raise ValueError(f"{path}: no paired movie {movie} for {name}")
                data = json.loads(source.read(name))
                validate_keys(data, ("actions",), name)
                with tempfile.NamedTemporaryFile(prefix="game-video-", suffix=".mp4", dir=root) as video:
                    with source.open(movie) as stream:
                        shutil.copyfileobj(stream, video)
                    video.flush()
                    yield from game_clip(video.name, data["actions"], features, stride, name)


def tool_result(message):
    content = message.get("content", "")
    if isinstance(content, list):
        content = " ".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    if not isinstance(content, str):
        raise ValueError(f"Unexpected SWE tool payload {type(content).__name__}")
    status = message.get("exit_code", message.get("returncode"))
    if status is None:
        match = re.search(r"(?i)(?:exit\s*(?:status|code)|return\s*code)\s*[:=]?\s*(-?\d+)", content)
        if match:
            status = int(match.group(1))
    failed = float(int(status) != 0) if status is not None else None
    lowered = content.lower()
    if failed is None and re.search(r"(?:^|\n)\s*(?:error:|traceback|failed\b)|\b\d+ failed\b", lowered):
        failed = 1.0
    if failed is None and re.search(r"\b\d+ passed\b|(?:^|\n)\s*success\b", lowered):
        failed = 0.0
    return [math.log1p(len(content)), math.log1p(content.count("\n")), float(status is not None),
            float(failed is not None), failed or 0.0], failed


def swe_transitions(root, info):
    skipped = 0
    for name in info["files"]:
        with (root / name).open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                row = json.loads(line)
                label = f"{name}:{line_no}"
                validate_keys(row, ("messages", "resolved", "trajectory_id"), label)
                messages = row["messages"]
                messages = json.loads(messages) if isinstance(messages, str) else messages
                if not isinstance(messages, list):
                    raise ValueError(f"{label}: expected array for messages")
                resolved = int(row["resolved"]) if row["resolved"] is not None else -1
                if resolved not in (-1, 0, 1):
                    raise ValueError(f"{label}: resolved outside [-1, 0, 1]")
                calls = []
                state = [0.0] * 7
                index = 0
                for value in messages:
                    message = json.loads(value) if isinstance(value, str) else value
                    validate_keys(message, ("role",), label)
                    if message["role"] == "assistant":
                        calls = message.get("tool_calls") or []
                        calls = json.loads(calls) if isinstance(calls, str) else calls
                        index = 0
                    elif message["role"] in ("tool", "function"):
                        if index >= len(calls):
                            skipped += 1
                            continue
                        next_result, failed = tool_result(message)
                        index += 1
                        future = [state[0] + 1, state[1] + next_result[-1]] + next_result
                        friction = failed if failed is not None else (1.0 - resolved if resolved >= 0 else None)
                        yield Transition(row.get("instance_id") or row["trajectory_id"], state,
                                         tool_action([calls[index - 1]]), future, friction,
                                         float(resolved) if resolved >= 0 else None)
                        state = future
    if skipped:
        LOG.warning("Open-SWE contained %d tool messages without a matching recorded call", skipped)


def lcbench_runs(stream, cap):
    dataset = None
    config_id = None
    builder = None
    depth = 0
    used = 0
    for prefix, event, value in ijson.parse(stream, use_float=True):
        if builder is not None:
            builder.event(event, value)
            depth += int(event in ("start_map", "start_array")) - int(event in ("end_map", "end_array"))
            if depth == 0:
                yield dataset, config_id, builder.value
                builder = None
                used += 1
        elif prefix == "" and event == "map_key":
            dataset, used = value, 0
        elif dataset is not None and prefix == dataset and event == "map_key":
            config_id = value
        elif dataset is not None and prefix == f"{dataset}.{config_id}" and event == "start_map":
            if cap is None or used < cap:
                builder = ijson.common.ObjectBuilder()
                builder.event(event, value)
                depth = 1


def lcbench_transitions(root, info, cap):
    with zipfile.ZipFile(root / info["file"]) as archive:
        names = [name for name in archive.namelist() if name.endswith(".json") and not name.startswith("__MACOSX")]
        if len(names) != 1:
            raise ValueError(f"LCBench {info['file']}: expected one JSON payload, found {names}")
        name = names[0]
        with archive.open(name) as stream:
            for dataset, config_id, run in lcbench_runs(stream, cap):
                label = f"LCBench {dataset}/{config_id}"
                validate_keys(run, ("config", "log"), label)
                config, log = run["config"], run["log"]
                hparams = ("batch_size", "learning_rate", "momentum", "weight_decay", "num_layers", "max_units", "max_dropout")
                keys = ("epoch", "Train/loss", "Train/val_cross_entropy", "Train/lr", "time")
                validate_keys(config, hparams, label)
                validate_keys(log, keys, label)
                if len({len(log[key]) for key in keys}) != 1 or len(log["epoch"]) < 2:
                    raise ValueError(f"{label}: inconsistent epoch metrics")
                intervention = [float(config[key]) for key in hparams]
                previous = None
                for epoch, loss, val, lr, elapsed in zip(*(log[key] for key in keys), strict=True):
                    if any(not math.isfinite(float(x)) for x in (epoch, loss, val, lr, elapsed)):
                        raise ValueError(f"{label}: non-finite learning curve at epoch {epoch}")
                    state = [float(epoch) / 50, loss, val, lr, math.log1p(elapsed)]
                    if previous is not None:
                        gain = (previous[2] - val) / max(abs(previous[2]), 0.001)
                        friction = 0.65 * (0.5 - 0.5 * math.tanh(10 * gain)) + 0.35 * (1 - math.exp(-max(elapsed - last_time, 0) / 60))
                        yield Transition(f"{dataset}/{config_id}", previous, intervention + [previous[3]],
                                         state, friction, 0.5 + 0.5 * math.tanh(10 * gain))
                    previous, last_time = state, elapsed


def parquet_schema(dim):
    vector = pa.list_(pa.float32(), dim)
    return pa.schema([
        ("domain", pa.string()), ("domain_prompt", pa.string()), ("group", pa.string()), ("split", pa.string()),
        ("state_vec", vector), ("action_vec", vector), ("next_state_vec", vector),
        ("friction_target", pa.float32()), ("retention_target", pa.float32()),
    ])


def ensure_split_coverage(output, shards, groups, counts, shard_size, domain):
    if not counts["train"] or (not counts["validation"] and len(groups) > 1):
        target = "train" if not counts["train"] else "validation"
        source = "validation" if target == "train" else "train"
        chosen = min(groups, key=lambda identifier: hashlib.sha256(identifier.encode()).digest())
        for filename in shards:
            path = output / filename
            identifiers = pq.read_table(path, columns=["group"])["group"].to_pylist()
            if chosen not in identifiers:
                continue
            table = pq.read_table(path)
            split = [target if identifier == chosen else source for identifier in identifiers]
            table = table.set_column(table.schema.get_field_index("split"), "split", pa.array(split))
            pq.write_table(table, path, compression="zstd", row_group_size=min(shard_size, 1024))
        counts[source] -= groups[chosen]
        counts[target] += groups[chosen]
        LOG.info("%s: assigned a single entire group to %s for split coverage", domain, target)
    if len(groups) == 1:
        LOG.warning("%s: only one observed group, eligible for train only", domain)


def write_shards(output, domain, transitions, cache, shard_size):
    counts = {"train": 0, "validation": 0}
    pending = []
    shards = []
    groups = {}

    def flush():
        filename = f"{domain}-{len(shards):06d}.parquet"
        table = pa.Table.from_pylist(pending, schema=parquet_schema(cache.dim))
        pq.write_table(table, output / filename, compression="zstd", row_group_size=min(shard_size, 1024))
        shards.append(filename)
        pending.clear()

    for record in tqdm(transitions, desc=domain, unit=" pairs"):
        identifier = f"{domain}/{record.group}"
        bucket = int.from_bytes(hashlib.blake2s(identifier.encode(), digest_size=4).digest(), "little") % 10
        split = "validation" if bucket == 0 else "train"
        for target in (record.friction, record.retention):
            if target is not None and not (math.isfinite(target) and 0 <= target <= 1):
                raise ValueError(f"{identifier}: target outside [0, 1]: {target!r}")
        counts[split] += 1
        groups[identifier] = groups.get(identifier, 0) + 1
        pending.append({
            "domain": domain, "domain_prompt": DOMAIN_PROMPTS[domain], "group": identifier, "split": split,
            "state_vec": cache.state(record.state), "action_vec": cache.numeric(record.action),
            "next_state_vec": cache.state(record.future), "friction_target": record.friction,
            "retention_target": record.retention,
        })
        if len(pending) >= shard_size:
            flush()
    if pending:
        flush()
    if counts["train"] + counts["validation"] == 0:
        raise ValueError(f"{domain}: no measured transitions were produced")
    ensure_split_coverage(output, shards, groups, counts, shard_size, domain)
    LOG.info("%s: %s", domain, counts)
    return {"files": shards, "counts": counts}


def preprocess(raw, output, mode, features, domains, shard_size, kuai_cap, lc_cap, game_stride):
    sources = json.loads((raw / "sources.json").read_text(encoding="utf-8"))
    absent = set(domains).difference(sources)
    if absent:
        raise ValueError(f"{raw}/sources.json is missing sources {sorted(absent)}")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    params = {"version": CACHE_VERSION, "mode": mode, "model_id": features.model_id, "revision": features.revision,
              "jepa_dim": features.dim, "sources": {domain: sources[domain] for domain in domains},
              "kuai_cap": kuai_cap, "lc_cap": lc_cap, "game_stride": game_stride, "shard_size": shard_size}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("parameters") == params and all(
            (output / result["directory"] / name).is_file()
            for result in existing["domains"].values() for name in result["files"]
        ):
            LOG.info("Parquet cache is current at %s", output)
            return existing
    functions = {
        "kuairand": lambda root, info: kuai_transitions(root, info, kuai_cap),
        "holo4": lambda root, info: holo_transitions(root, info, features),
        "gamefactory": lambda root, info: game_transitions(root, info, features, game_stride),
        "swe": swe_transitions,
        "lcbench": lambda root, info: lcbench_transitions(root, info, lc_cap),
    }
    # Keep the old manifest readable until all new shard files are complete.
    staging = Path(tempfile.mkdtemp(prefix="shards-", dir=output))
    results = {}
    try:
        for domain in domains:
            rows = functions[domain](raw / domain, sources[domain])
            results[domain] = write_shards(staging, domain, rows, features, shard_size)
            results[domain]["directory"] = staging.name
        manifest = {"parameters": params, "domains": results}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as temp:
            json.dump(manifest, temp, indent=2)
            temp_name = Path(temp.name)
        temp_name.replace(manifest_path)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mvp", "full"), default="mvp")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--raw-root", type=Path, default=Path("corpora/raw"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--mvp-kuai-per-log", type=int, default=60000)
    parser.add_argument("--mvp-lc-per-dataset", type=int, default=32)
    parser.add_argument("--game-stride", type=int)
    parser.add_argument("--vision-batch", type=int, default=4)
    parser.add_argument("--sources", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if min(args.shard_size, args.mvp_kuai_per_log, args.mvp_lc_per_dataset, args.vision_batch) < 1 or (
        args.game_stride is not None and args.game_stride < 1
    ):
        parser.error("Caps, shard size, vision batch and stride must be positive")
    if len(set(args.sources)) != len(args.sources):
        parser.error("Duplicate sources")
    config_path = args.config or ROOT / "configs" / (
        "mvp_gemma4_vjepa2.yaml" if args.mode == "mvp" else "prod_qwen4_vjepa2.yaml"
    )
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    world = cfg["world"]
    cache = FeatureCache(world["model_id"], world["jepa_dim"], args.device, args.vision_batch,
                         revision=world.get("revision"))
    kwargs = (args.mvp_kuai_per_log, args.mvp_lc_per_dataset, args.game_stride or 200) if args.mode == "mvp" else (
        None, None, args.game_stride or 1
    )
    preprocess(args.raw_root / args.mode, args.output or Path(cfg["paths"]["cache"]), args.mode, cache,
               args.sources, args.shard_size, *kwargs)


if __name__ == "__main__":
    main()
