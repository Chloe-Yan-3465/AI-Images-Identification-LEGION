#!/usr/bin/env python3
"""Record frequent health checks for the first five minutes of full training."""

import json
import shutil
import subprocess
import time
from pathlib import Path


RUN_DIR = Path("/root/autodl-tmp/LEGION/training_runs/clip_head_progan_full_seed20261107")
PIPELINE = RUN_DIR / "pipeline.jsonl"
OUTPUT = RUN_DIR / "startup_monitor.jsonl"


def record(event, **fields):
    with OUTPUT.open("a") as handle:
        handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "event": event, **fields}) + "\n")


def main():
    offset = PIPELINE.stat().st_size
    record("waiting_for_training")
    pid = None
    while pid is None:
        with PIPELINE.open() as handle:
            handle.seek(offset)
            for line in handle:
                event = json.loads(line)
                if event["stage"] == "training_started":
                    pid = int(event["pid"])
                    record("training_detected", pid=pid, watchdog_pid=event["watchdog_pid"])
                elif event["stage"] == "training_pipeline_failed":
                    record("preparation_failed", error=event["error"])
                    return 1
            offset = handle.tell()
        if pid is None:
            time.sleep(15)

    deadline = time.monotonic() + 300
    while True:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
        )
        train_log = RUN_DIR / "train.log"
        age = time.time() - train_log.stat().st_mtime if train_log.exists() else None
        alive = Path(f"/proc/{pid}").exists()
        record("sample", pid=pid, alive=alive, gpu=gpu.stdout.strip() if gpu.returncode == 0 else "unavailable",
               train_log_age_seconds=round(age, 1) if age is not None else None,
               free_gib=round(shutil.disk_usage("/root/autodl-tmp").free / 2**30, 2))
        if not alive:
            record("training_exited_during_startup", pid=pid)
            return 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(15, remaining))
    record("startup_monitor_complete", pid=pid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
