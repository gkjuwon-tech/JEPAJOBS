"""Manage one A100 allocation from outside its training process."""
import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ALLOCATION_HARD_SECONDS = 330 * 60
STOP_RESERVE_SECONDS = 300


class Lease:
    def __init__(self, cli, vm_id, zone, directory, token):
        self.cli = str(Path(cli).resolve(strict=True))
        self.vm_id = vm_id
        self.directory = Path(directory).resolve()
        self.environment = dict(os.environ, ECI_API_ENDPOINT="https://portal.elice.cloud/api",
                                ECI_API_TOKEN=token, ECI_ZONE_ID=zone)
        self.token = token

    def event(self, action, **details):
        row = {"utc": datetime.now(timezone.utc).isoformat(), "action": action, "vm_id": self.vm_id, **details}
        entry = json.dumps(row, ensure_ascii=False)
        print(entry, flush=True)
        with (self.directory / "eci_lease.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(entry + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def call(self, *args, timeout=20):
        result = subprocess.run([self.cli, *args], text=True, capture_output=True,
                                timeout=timeout, env=self.environment)
        if result.returncode:
            diagnostic = result.stderr.replace(self.token, "[redacted]").strip()
            raise RuntimeError(f"ECI {args[0:3]} exited {result.returncode}: {diagnostic}")
        return result.stdout

    def fetch_vm(self):
        return json.loads(self.call("compute", "vm", "get", self.vm_id, "--format", "json"))

    def return_allocation(self, deadline):
        sent = False
        while time.time() < deadline:
            try:
                vm = self.fetch_vm()
                state = vm["status"]
                if state in ("idle", "stopped") and not vm.get("allocated"):
                    self.event("returned", state=state)
                    return
                if state not in ("terminating", "stopping") and not sent:
                    self.call("compute", "vm", "stop", self.vm_id)
                    self.event("stop_requested", previous_state=state)
                    sent = True
                self.event("return_check", state=state)
            except (OSError, RuntimeError, KeyError, ValueError, subprocess.TimeoutExpired) as error:
                self.event("return_retry", error=str(error).replace(self.token, "[redacted]"))
                sent = False
            time.sleep(7)
        self.event("return_not_verified")
        raise TimeoutError(f"Run 'eci compute vm stop {self.vm_id}' and verify the VM is idle")

    def run(self, disk_gib):
        self.directory.mkdir(parents=True, exist_ok=False)
        vm = self.fetch_vm()
        if vm["status"] != "idle" or vm.get("allocated"):
            raise RuntimeError("The selected VM must be idle before a new bounded allocation")
        if vm.get("devices") != ["nvidia_a100_80gb_pcie"] or vm.get("pricing_type") != "ondemand":
            raise ValueError("This lease requires one A100 80GB PCIe at on-demand pricing")
        if not vm.get("attached_public_ips"):
            raise ValueError("The selected VM needs its authorized public IP attached before boot")
        actual_disk = sum(int(disk["size_gib"]) for disk in vm["attached_block_storages"])
        if actual_disk != disk_gib or disk_gib < 160:
            raise ValueError("Provision at least 160 GiB of approved attached storage before starting")
        pricing = json.loads(self.call("pricing", "get", vm["pricing_id"], "--format", "json"))
        rate = float(pricing["price_per_hour"])
        if rate != 2500:
            raise ValueError(f"Expected the approved ECI ₩2,500/hour rate, observed {rate}")
        estimate = ALLOCATION_HARD_SECONDS / 3600 * (rate + 0.16 * disk_gib + 5.5) * 1.10
        if estimate > 20000:
            raise ValueError("Estimated allocation, storage, IP and tax exceed ₩20,000")
        started = time.time()
        hard = started + ALLOCATION_HARD_SECONDS
        cutoff = hard - STOP_RESERVE_SECONDS
        (self.directory / "allocation_start.txt").write_text(str(started), encoding="ascii")
        self.event("armed", max_seconds=ALLOCATION_HARD_SECONDS, estimated_max_krw=estimate)

        def stop_signal(signum, frame):
            raise KeyboardInterrupt(f"Lease supervisor interrupted by signal {signum}")

        signal.signal(signal.SIGTERM, stop_signal)
        try:
            self.call("compute", "vm", "start", self.vm_id, timeout=35)
            self.event("start_requested")
            while time.time() < cutoff:
                if (self.directory / "close-lease").exists():
                    self.event("operator_requested_return")
                    break
                time.sleep(4)
            else:
                self.event("reserve_entered")
        finally:
            self.return_allocation(hard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--vm-id", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--lease-directory", required=True, type=Path)
    parser.add_argument("--disk-gib", required=True, type=int)
    args = parser.parse_args()
    token = os.environ.get("ECI_API_TOKEN") or getpass.getpass("ECI access token: ")
    if not token:
        parser.error("An ECI token must be supplied through the process environment or the hidden prompt")
    Lease(args.cli, args.vm_id, args.zone, args.lease_directory, token).run(args.disk_gib)


if __name__ == "__main__":
    main()
