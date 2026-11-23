#!/usr/bin/env python3
"""Low-frequency local watchdog for long detection-head training."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path


def gpu_status():
    command = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--stale-seconds", type=int, default=1200)
    parser.add_argument("--min-free-gib", type=float, default=8.0)
    parser.add_argument("--runner-start-offset", type=int, default=0)
    args = parser.parse_args()
    output = args.run_dir / "watchdog.jsonl"
    while True:
        alive = Path(f"/proc/{args.pid}").exists()
        train_log = args.run_dir / "train.log"
        age = time.time() - train_log.stat().st_mtime if train_log.exists() else None
        free = shutil.disk_usage("/root/autodl-tmp").free / 2**30
        runner = args.run_dir / "runner.log"
        errors = 0
        if runner.exists():
            with runner.open("rb") as handle:
                handle.seek(args.runner_start_offset)
                text = handle.read().decode("utf-8", errors="replace")
            errors = sum(token in text for token in ("Traceback", "OutOfMemory", "CUDA error"))
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": args.pid, "alive": alive,
                  "log_age_seconds": age, "free_gib": free, "gpu": gpu_status(), "error_types": errors}
        with output.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if not alive:
            break
        if errors or free < args.min_free_gib or (age is not None and age > args.stale_seconds):
            os.kill(args.pid, signal.SIGTERM)
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
