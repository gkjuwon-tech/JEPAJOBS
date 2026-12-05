"""Acquire public datasets at resolved revisions and verify downloaded content."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path
import re
import time
from urllib.parse import quote

from datasets import get_dataset_split_names, load_dataset
from huggingface_hub import HfApi, get_token
import requests
from tqdm.auto import tqdm


LOG = logging.getLogger("jepa.download")
KUAI = {
    "mvp": ("KuaiRand-Pure.tar.gz", "0820331067a3784d9691136f772b35a7"),
    "full": ("KuaiRand-27K.tar.gz", "3e3c799a24e2d23a4d2c757fbf9adf59"),
}
LC = {
    "mvp": (21001299, "8ce41ec210095b3e6e9d9aa4f5845a36"),
    "full": (21188607, "2f4eaea67b15605474087f70555271ab"),
}
HOLO = "Hcompany/trajectories"
GAME = "KlingTeam/GameFactory-Dataset"
SWE = "nvidia/Open-SWE-Traces"
HOLO_BENCHMARKS = {"OSWorld", "OSWorld 2", "AndroidWorld"}
DOMAINS = ("kuairand", "holo4", "gamefactory", "swe", "lcbench")


def retry(operation, label, attempts=4):
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt == attempts:
                raise RuntimeError(f"{label} failed after {attempts} attempts: {error}") from error
            LOG.warning("%s failed (%d/%d): %s", label, attempt, attempts, error)
            time.sleep(2 ** (attempt - 1))


def file_digest(path, algorithm):
    digest = hashlib.new("sha1" if algorithm == "git" else algorithm)
    with path.open("rb") as reader:
        if algorithm == "git":
            digest.update(f"blob {path.stat().st_size}\0".encode())
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path, algorithm, checksum, token=None):
    if path.is_file() and file_digest(path, algorithm) == checksum:
        LOG.info("Verified cached %s", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    def transfer():
        with requests.get(url, stream=True, timeout=(15, 90), headers=headers) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length", 0))
            with partial.open("wb") as writer, tqdm(
                total=total or None, unit="B", unit_scale=True, desc=path.name, leave=False
            ) as bar:
                for chunk in response.iter_content(1024 * 1024):
                    writer.write(chunk)
                    bar.update(len(chunk))
        actual = file_digest(partial, algorithm)
        if actual != checksum:
            raise ValueError(f"{path.name} {algorithm} expected {checksum}, got {actual}")
        partial.replace(path)

    try:
        retry(transfer, str(path))
    finally:
        partial.unlink(missing_ok=True)
    return path


def hub_manifest(api, repo, folders=()):
    revision = retry(lambda: api.dataset_info(repo).sha, f"{repo} revision")
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError(f"{repo}: missing immutable Hub revision: {revision!r}")
    files = {}
    for folder in folders or ("",):
        entries = retry(
            lambda: list(api.list_repo_tree(repo, repo_type="dataset", revision=revision,
                                           path_in_repo=folder or None, recursive=bool(folder))),
            f"{repo}@{revision}/{folder} tree",
        )
        files.update({entry.path: entry for entry in entries if hasattr(entry, "blob_id")})
    return revision, files


def hub_file(repo, revision, files, name, root):
    if name not in files:
        raise ValueError(f"{repo}@{revision}: required file {name!r} does not exist")
    entry = files[name]
    checksum = entry.lfs.sha256 if entry.lfs else entry.blob_id
    algorithm = "sha256" if entry.lfs else "git"
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(name, safe='/')}"
    return download(url, root / name, algorithm, checksum, token=get_token())


def get_holo(api, root, mode, limit):
    revision, root_files = hub_manifest(api, HOLO)
    del root_files
    index_entries = retry(
        lambda: api.get_paths_info(HOLO, ["data/index.json"], repo_type="dataset", revision=revision),
        f"{HOLO} index metadata",
    )
    index_file = hub_file(HOLO, revision, {entry.path: entry for entry in index_entries},
                          "data/index.json", root)
    data = json.loads(index_file.read_text(encoding="utf-8"))
    trajectories = data.get("trajectories")
    if not isinstance(trajectories, list):
        raise ValueError(f"{index_file}: expected trajectories array")
    selected = {key: [] for key in HOLO_BENCHMARKS}
    for item in trajectories:
        benchmark = item["benchmark"]
        if benchmark in selected and (mode == "full" or len(selected[benchmark]) < limit):
            identifier = item["id"]
            if not isinstance(identifier, str) or not re.fullmatch("[a-zA-Z0-9_-]+", identifier):
                raise ValueError(f"{index_file}: invalid identifier {identifier!r}")
            selected[benchmark].append(identifier)
    if not all(selected.values()):
        raise ValueError(f"{index_file}: missing UI benchmark; got {list(data['benchmarks'])}")

    def fetch_paths(names):
        if not names:
            return
        entries = retry(
            lambda: api.get_paths_info(HOLO, names, repo_type="dataset", revision=revision),
            f"{HOLO} metadata for {len(names)} files",
        )
        lookup = {entry.path: entry for entry in entries}
        for name in names:
            if name not in lookup:
                raise ValueError(f"{HOLO}@{revision}: referenced file is missing: {name}")
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda name: hub_file(HOLO, revision, lookup, name, root), names))

    identifiers = [identifier for key in sorted(selected) for identifier in selected[key]]
    for start in tqdm(range(0, len(identifiers), 24), desc="Holo4 trajectories"):
        ids = identifiers[start:start + 24]
        paths = [f"data/t/{identifier}.json" for identifier in ids]
        fetch_paths(paths)
        images = set()
        for path, identifier in zip(paths, ids, strict=True):
            current = json.loads((root / path).read_text(encoding="utf-8"))
            if current.get("id") != identifier or not isinstance(current.get("steps"), list):
                raise ValueError(f"Holo4 trajectory {path}: identity or steps mismatch")
            count = 0
            for step in current["steps"]:
                image = step.get("image")
                if not image or image.endswith("/redacted.png"):
                    continue
                if not re.fullmatch(r"img/[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+\.webp", image):
                    raise ValueError(f"{path}: invalid screenshot path {image!r}")
                images.add(image)
                count += 1
                if mode == "mvp" and count >= 4:
                    break
        images = sorted(images)
        for offset in range(0, len(images), 96):
            fetch_paths(images[offset:offset + 96])
    return {"revision": revision, "ids": identifiers, "screenshot_limit": 4 if mode == "mvp" else None}


def get_game(api, root, mode):
    revision, entries = hub_manifest(api, GAME, ("GF-Minecraft",))
    if mode == "mvp":
        names = ["GF-Minecraft/sample-10.zip"]
    else:
        names = sorted(name for name in entries if re.fullmatch(r"GF-Minecraft/data_2003/part_[a-z]+", name))
        if not names:
            raise ValueError(f"{GAME}@{revision}: expected GF-Minecraft/data_2003/part_*")
        names.insert(0, "GF-Minecraft/data_269.zip")
    for name in names:
        hub_file(GAME, revision, entries, name, root)
    return {"revision": revision, "files": names}


def get_swe(api, root, mode, limit, config):
    revision = retry(lambda: api.dataset_info(SWE).sha, f"{SWE} revision")
    splits = retry(lambda: get_dataset_split_names(SWE, config, revision=revision), f"{SWE}/{config} splits")
    selected = splits if mode == "full" else ["sweagent", "openhands"]
    if not set(selected).issubset(splits):
        raise ValueError(f"{SWE}/{config}: expected {selected}; available splits are {splits}")
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for split in selected:
        output = root / f"{split}.jsonl"
        integrity = output.with_suffix(".metadata.json")
        requested = limit if mode == "mvp" else None
        expected = {"revision": revision, "config": config, "split": split, "limit": requested}
        if integrity.is_file() and output.is_file():
            info = json.loads(integrity.read_text(encoding="utf-8"))
            if all(info.get(key) == value for key, value in expected.items()) and info.get("sha256") == file_digest(output, "sha256"):
                files.append(output.name)
                continue

        def stream():
            rows = load_dataset(SWE, config, split=split, streaming=True, revision=revision)
            if requested is not None:
                rows = rows.take(requested)
            partial = output.with_suffix(".part")
            count = 0
            with partial.open("w", encoding="utf-8") as writer:
                for row in tqdm(rows, total=requested, desc=f"Open-SWE {split}"):
                    identifier = row.get("trajectory_id", row.get("instance_id"))
                    if not identifier or "messages" not in row or "resolved" not in row:
                        raise ValueError(f"{SWE}/{split}: need trajectory_id, messages, resolved; keys={sorted(row)}")
                    filtered = {key: row[key] for key in ("messages", "resolved")}
                    filtered["trajectory_id"] = identifier
                    filtered["instance_id"] = row.get("instance_id") or identifier
                    writer.write(json.dumps(filtered, ensure_ascii=False) + "\n")
                    count += 1
            if count == 0:
                raise ValueError(f"{SWE}/{split}: stream yielded zero rows")
            partial.replace(output)
            return count

        count = retry(stream, f"{SWE}/{config}/{split}")
        integrity.write_text(json.dumps({**expected, "rows": count, "sha256": file_digest(output, "sha256")}),
                             encoding="utf-8")
        files.append(output.name)
    return {"revision": revision, "config": config, "files": files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mvp", "full"), default="mvp")
    parser.add_argument("--raw-root", type=Path, default=Path("corpora/raw"))
    parser.add_argument("--mvp-holo-per-benchmark", type=int, default=6)
    parser.add_argument("--mvp-swe-per-split", type=int, default=96)
    parser.add_argument("--swe-config", default="v2.0")
    parser.add_argument("--sources", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for logger in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(logger).setLevel(logging.WARNING)
    if min(args.mvp_holo_per_benchmark, args.mvp_swe_per_split) < 1:
        parser.error("MVP sample caps must be positive")
    root = args.raw_root / args.mode
    root.mkdir(parents=True, exist_ok=True)
    path = root / "sources.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    api = HfApi()
    for domain in args.sources:
        LOG.info("Acquiring %s in %s mode", domain, args.mode)
        if domain == "kuairand":
            name, md5 = KUAI[args.mode]
            download(f"https://zenodo.org/records/10439422/files/{name}", root / domain / name, "md5", md5)
            metadata = {"file": name, "md5": md5}
        elif domain == "lcbench":
            file_id, md5 = LC[args.mode]
            name = f"{file_id}.zip"
            download(f"https://ndownloader.figshare.com/files/{file_id}", root / domain / name, "md5", md5)
            metadata = {"file": name, "md5": md5}
        elif domain == "holo4":
            metadata = get_holo(api, root / domain, args.mode, args.mvp_holo_per_benchmark)
        elif domain == "gamefactory":
            metadata = get_game(api, root / domain, args.mode)
        else:
            metadata = get_swe(api, root / domain, args.mode, args.mvp_swe_per_split, args.swe_config)
        manifest[domain] = metadata
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        partial.replace(path)


if __name__ == "__main__":
    main()
