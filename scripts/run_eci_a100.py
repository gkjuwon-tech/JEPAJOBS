"""Execute the real A100 run inside a verified ECI allocation."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "artifacts" / "logs"
EXECUTION = ROOT / "EXECUTION_LOG.md"
CONFIG = "configs/eci_a100_gemma4_vjepa2.yaml"
TOTAL_SECONDS = 330 * 60
STORAGE_RATE = 0.16
PUBLIC_IP_RATE = 5.5
COMPUTE_RATE = 2500
RETURN_RESERVE = 480


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log_event(start, hourly, stage, status, **fields):
    elapsed = max(time.time() - start, 0.0)
    costs = {"compute_krw": elapsed * COMPUTE_RATE / 3600, "estimated_total_krw": elapsed * hourly / 3600}
    row = {"timestamp_utc": utc_now(), "stage": stage, "status": status, "elapsed_s": elapsed, **costs, **fields}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (LOGS / "execution.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    with EXECUTION.open("a", encoding="utf-8") as stream:
        stream.write(f"- {row['timestamp_utc']} · {stage} {status} · {elapsed / 60:.2f}분 · "
                     f"예상 ₩{row['estimated_total_krw']:,.0f}"
                     + (f" · {json.dumps(fields, ensure_ascii=False)}" if fields else "") + "\n")


def terminate(process, grace=8):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=3)


def command(args, deadline, stage, environment=None):
    duration = deadline - time.time()
    if duration <= 0:
        raise TimeoutError(f"{stage}: elapsed deadline before {args[0]} could start")
    target = LOGS / f"{stage}.log"
    with target.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{utc_now()}] {' '.join(map(str, args))}\n")
        stream.flush()
        print(f"{stage}: {args[0]} → {target.relative_to(ROOT)}", flush=True)
        proc = subprocess.Popen(args, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            status = proc.wait(timeout=duration)
        except BaseException:
            terminate(proc)
            raise
        if status:
            raise RuntimeError(f"{stage}: {args[0]} exited with status {status}; see {target}")


@contextmanager
def stage(name, minutes, start, hard_finish, hourly):
    before = time.time()
    deadline = min(before + minutes * 60, hard_finish)
    log_event(start, hourly, name, "started", available_seconds=max(0, deadline-before))
    try:
        yield deadline
    except BaseException as error:
        log_event(start, hourly, name, "failed", duration_s=time.time()-before,
                  failure=f"{type(error).__name__}: {error}")
        raise
    else:
        log_event(start, hourly, name, "completed", duration_s=time.time()-before)


def gpu_report():
    query = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
                            "--format=csv,noheader,nounits"], check=True, text=True, capture_output=True, timeout=15)
    rows = [row.split(",") for row in query.stdout.strip().splitlines() if row.strip()]
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError(f"Expected precisely one NVIDIA GPU, observed {query.stdout!r}")
    name, memory, capability, driver = (part.strip() for part in rows[0])
    if "A100" not in name.upper() or "PCIE" not in name.upper() or int(memory) < 79000 or capability != "8.0":
        raise ValueError(f"Expected A100 80GB PCIe sm_80; got {name}, {memory} MiB, sm {capability}")
    free = shutil.disk_usage(ROOT).free / 1024 ** 3
    if free < 150:
        raise ValueError(f"ECI workspace requires 150 GiB free before setup; got {free:.1f} GiB")
    report = {"name": name, "vram_mib": int(memory), "sm": capability, "driver": driver, "free_gib": free}
    (LOGS / "gpu_preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (LOGS / "nvidia-smi.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True, timeout=15), encoding="utf-8")
    return report


def validate_app(python, deadline, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (LOGS / "demo.log").open("a", encoding="utf-8") as stream:
        process = subprocess.Popen([python, "demo_app.py", "--config", CONFIG, "--port", str(port),
                                    "--max-new-tokens", "128"], cwd=ROOT, env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        origin = f"http://127.0.0.1:{port}"
        try:
            while time.time() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Demo app exited before readiness; see artifacts/logs/demo.log")
                try:
                    with urlopen(f"{origin}/health", timeout=4) as response:
                        ready = json.load(response)["checkpoint_loaded"]
                    if ready:
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("The demo app missed the health deadline")
            with urlopen(origin, timeout=4) as response:
                if b"<canvas" not in response.read():
                    raise RuntimeError("Demo frontend did not include the live graph")
            body = json.dumps({"prompt": "검증 가능한 인디 게임의 핵심 상호작용을 구체적으로 기획해줘."}).encode()
            request = Request(f"{origin}/api/run", data=body, headers={"Content-Type": "application/json"})
            rows = []
            with urlopen(request, timeout=max(1, min(60, deadline-time.time()))) as response:
                for line in response:
                    if time.time() >= deadline:
                        raise TimeoutError("Demo inference exceeded its deadline")
                    rows.append(json.loads(line))
            if not rows or rows[-1]["kind"] != "complete" or not rows[-1]["idea"] or not rows[-1]["baseline"]:
                raise RuntimeError("Demo stream did not return two measured responses")
            if sum(row["kind"] == "step" for row in rows) < 2:
                raise RuntimeError("Demo app did not stream an optimization trajectory")
            (LOGS / "demo_verified.json").write_text(json.dumps({"stream_events": len(rows), "result": rows[-1]},
                                                      ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            terminate(process)


def package(deadline):
    required = (
        "checkpoints/phase_a_best.pt", "checkpoints/phase_b_best.pt", "showcase/ab_results.json",
        "showcase/charts/phase_a_convergence.png", "showcase/charts/phase_b_roundtrip.png",
        "showcase/charts/energy_ball_trajectories.png", "showcase/jepa_jobs_showcase.html",
        "artifacts/logs/phase_a_metrics.jsonl", "artifacts/logs/phase_b_metrics.jsonl",
        "artifacts/logs/dataset_audit.json", "artifacts/logs/demo_verified.json", "demo_app.py", "EXECUTION_LOG.md",
    )
    for name in required:
        path = ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required artifact is missing or empty: {name}")
    roots = ("checkpoints", "showcase", "artifacts/logs", "configs", "data", "models", "scripts")
    files = {ROOT / name for name in required}
    for directory in roots:
        files.update(path for path in (ROOT / directory).rglob("*") if path.is_file()
                     and path.suffix != ".pyc" and "__pycache__" not in path.parts)
    files.update(ROOT / name for name in ("ideate.py", "training_ops.py", "train_phase_a_world.py",
                                          "train_phase_b_translator.py", "showcase_gen.py", "requirements.txt",
                                          "requirements-eci.txt", "README.md"))
    checksums = {str(path.relative_to(ROOT)): digest(path) for path in sorted(files)}
    manifest = ROOT / "artifacts" / "artifact_sha256.json"
    manifest.write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    result = ROOT / "JEPA-JOBS-trained-bundle.tar.gz"
    temporary = result.with_suffix(".part")
    with tarfile.open(temporary, "w:gz", compresslevel=3) as archive:
        for path in sorted(files | {manifest}):
            if time.time() >= deadline:
                raise TimeoutError("Bundle writing exceeded its deadline")
            archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
    seen = set()
    with tarfile.open(temporary, "r|gz") as archive:
        for member in archive:
            if time.time() >= deadline:
                raise TimeoutError("Bundle verification exceeded its deadline")
            if member.name in checksums:
                stream = archive.extractfile(member)
                if stream is None or hashlib.file_digest(stream, "sha256").hexdigest() != checksums[member.name]:
                    raise ValueError(f"Archive checksum mismatch for {member.name}")
                seen.add(member.name)
    if seen != set(checksums):
        raise ValueError("Archive is missing required checked members")
    temporary.replace(result)
    result.with_name(result.name + ".sha256").write_text(f"{digest(result)}  {result.name}\n", encoding="utf-8")
    return result


def run(args):
    os.chdir(ROOT)
    LOGS.mkdir(parents=True, exist_ok=True)
    if (LOGS / "execution.jsonl").is_file():
        raise RuntimeError("An execution log already exists; keep this run and launch from a separate clean worktree")
    hourly = COMPUTE_RATE + args.disk_gib * STORAGE_RATE + PUBLIC_IP_RATE
    start = args.allocation_start
    if start > time.time() + 15 or start < time.time() - TOTAL_SECONDS:
        raise ValueError("Allocation start must reflect a current ECI run")
    if (TOTAL_SECONDS / 3600) * hourly * 1.10 > 20000:
        raise ValueError("Estimated total charge with 10% tax allowance exceeds the authorized ceiling")
    hard_stop = min(start + TOTAL_SECONDS, float(os.environ.get("JEPA_ABSOLUTE_DEADLINE", start + TOTAL_SECONDS)))
    hard_finish = hard_stop - RETURN_RESERVE
    if time.time() + 60 >= hard_finish:
        raise TimeoutError("No time remains to finish and return the VM allocation")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", HF_HOME=str(ROOT / ".hf"), MPLCONFIGDIR=str(ROOT / ".matplotlib"))
    python = str(ROOT / ".venv" / "bin" / "python")
    accelerate = str(ROOT / ".venv" / "bin" / "accelerate")
    prior_log = EXECUTION.read_text(encoding="utf-8") if EXECUTION.is_file() else "# JEPA-JOBS ECI 실행 기록\n"
    EXECUTION.write_text(
        prior_log + "\n## 원격 A100 실행\n\n"
        "절대 상한 330분, 총액 ₩20,000. 비용 추정은 ECI 확인 단가와 할당 요청 시점으로 계산합니다.\n"
        "Phase A는 첫 에폭에 모든 훈련 전이를 포함하고 이후 균등 도메인 샘플링을 사용합니다.\n"
        "Phase B는 동결된 Phase A best와 128/256토큰 SCST 커리큘럼을 사용합니다.\n"
        "검증과 체크포인트 저장을 위해 각 학습 구간에서 옵티마이저 스텝 경계에 종료 여유를 둡니다.\n"
        "외부 런처가 파일 백업을 확인하고 ECI 할당을 중지합니다.\n\n", encoding="utf-8")
    with stage("stage_1", 35, start, min(hard_finish, start + 35 * 60, hard_finish - 70 * 60), hourly) as deadline:
        gpu_report()
        venv_package = subprocess.run(["dpkg-query", "-W", "-f", "${Status}", "python3.12-venv"],
                                      capture_output=True, text=True, timeout=12)
        if venv_package.returncode or "install ok installed" not in venv_package.stdout:
            command(["sudo", "-n", "apt-get", "update", "-qq"], deadline, "stage_1", env)
            command(["sudo", "-n", "apt-get", "install", "-y", "-qq", "--no-install-recommends",
                     "python3.12-venv"], deadline, "stage_1", env)
        command([sys.executable, "-m", "venv", ".venv"], deadline, "stage_1", env)
        command(["bash", "scripts/setup_env.sh"], deadline, "stage_1", dict(env, JEPA_PYTHON=python))
        command([python, "-m", "pip", "install", "-r", "requirements-eci.txt"], deadline, "stage_1", env)
        command([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_smoke_e2e.py"], deadline, "stage_1", env)
        if not (ROOT / "corpora" / "cache" / "mvp" / "manifest.json").is_file():
            command([python, "scripts/download_datasets.py", "--mode", "mvp"], deadline, "stage_1", env)
            command([python, "data/preprocess_traces.py", "--mode", "mvp", "--config", CONFIG,
                     "--device", "cuda", "--vision-batch", "16"], deadline, "stage_1", env)
        command([python, "scripts/audit_cache.py", "--config", CONFIG,
                 "--output", "artifacts/logs/dataset_audit.json"], deadline, "stage_1", env)
    for key, label, minutes, reserve in (("a", "world", 120, 300), ("b", "translator", 130, 420)):
        remaining = hard_finish - time.time()
        downstream = min(85 * 60, remaining * 0.66) if key == "a" else min(30 * 60, remaining * 0.24)
        with stage(f"phase_{key}", minutes, start, hard_finish - downstream, hourly) as deadline:
            stage_env = dict(env, JEPA_STAGE_TRAIN_UNTIL=str(deadline-reserve))
            cmd = [accelerate, "launch", "--num_processes", "1", "--num_machines", "1",
                   "--mixed_precision", "bf16", "--dynamo_backend", "no",
                   f"train_phase_{key}_{label}.py", "--config", CONFIG]
            if key == "b":
                cmd += ["--world-checkpoint", "checkpoints/phase_a_best.pt"]
            command(cmd, deadline, f"phase_{key}", stage_env)
            if not (ROOT / "checkpoints" / f"phase_{key}_best.pt").is_file():
                raise FileNotFoundError(f"Phase {key.upper()} returned without a trained best checkpoint")
    with stage("stage_4", 45, start, hard_finish, hourly) as deadline:
        command([python, "showcase_gen.py", "--config", CONFIG], deadline, "stage_4", env)
        validate_app(python, deadline, env)
        if time.time() >= deadline:
            raise TimeoutError("No time remains to verify the bundle")
        log_event(start, hourly, "stage_4", "measurements_verified")
        output = package(deadline)
        print(f"Bundle {output} sha256={digest(output)}", flush=True)
    print("BACKUP_READY", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation-start", required=True, type=float, help="Unix timestamp at allocation request")
    parser.add_argument("--disk-gib", required=True, type=int)
    args = parser.parse_args()
    if args.disk_gib < 160:
        parser.error("Provision a root disk with space for 150 GiB free after the image is expanded")
    run(args)


if __name__ == "__main__":
    main()
