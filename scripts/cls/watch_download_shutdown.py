#!/usr/bin/env python3
"""Shut down this instance 10 minutes after the verified download marker appears."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


DEFAULT_PARTS = Path("/root/autodl-tmp/datasets/_archives/progan_train_parts")
DEFAULT_RUN = Path("/root/autodl-tmp/LEGION/training_runs/clip_head_progan_full_seed20261107")


def append_log(path, event, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
    with path.open("a") as handle:
        handle.write(json.dumps(item) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--marker", type=Path, default=DEFAULT_PARTS / "DOWNLOAD_VERIFIED.json")
    parser.add_argument("--failure-marker", type=Path, default=DEFAULT_PARTS / "DOWNLOAD_FAILED.json")
    parser.add_argument("--log", type=Path, default=DEFAULT_RUN / "download_shutdown.jsonl")
    parser.add_argument("--state", type=Path, default=DEFAULT_RUN / "download_shutdown_state.json")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--delay", type=int, default=600)
    parser.add_argument("--dry-run", action="store_true", help="log the action instead of powering off")
    args = parser.parse_args()

    append_log(args.log, "watcher_started", marker=str(args.marker), interval_seconds=args.interval,
               delay_seconds=args.delay, dry_run=args.dry_run)
    while not args.marker.is_file():
        if args.failure_marker.is_file():
            try:
                failure = json.loads(args.failure_marker.read_text())
            except Exception as error:
                failure = {"error": repr(error)}
            append_log(args.log, "pipeline_failed_no_shutdown", **failure)
            return 1
        time.sleep(args.interval)

    try:
        marker = json.loads(args.marker.read_text())
        files = marker["files"]
        if len(files) != 7 or any(not (args.marker.parent / name).is_file() for name in files):
            raise ValueError("verified marker does not list all seven existing archive parts")
    except Exception as error:
        append_log(args.log, "invalid_verified_marker", error=repr(error))
        raise

    if args.state.is_file():
        state = json.loads(args.state.read_text())
        deadline = float(state["deadline_epoch"])
        append_log(args.log, "countdown_resumed", deadline_epoch=deadline)
    else:
        started = time.time()
        deadline = started + args.delay
        atomic_json(args.state, {"started_epoch": started, "deadline_epoch": deadline})
        append_log(args.log, "verified_download_detected", verified_at=marker.get("verified_at"),
                   deadline_epoch=deadline, delay_seconds=args.delay)

    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        append_log(args.log, "countdown", remaining_seconds=max(0, int(remaining)))
        time.sleep(min(args.interval, remaining))

    # Recheck the verification marker and all parts immediately before shutdown.
    current = json.loads(args.marker.read_text())
    if current != marker or any(not (args.marker.parent / name).is_file() for name in marker["files"]):
        append_log(args.log, "shutdown_cancelled", reason="verified marker or archive parts changed")
        return 2

    free_gib = shutil.disk_usage("/root/autodl-tmp").free / 2**30
    if args.dry_run:
        append_log(args.log, "dry_run_would_poweroff", free_gib=round(free_gib, 2))
        return 0

    append_log(args.log, "poweroff_requested", free_gib=round(free_gib, 2), target="current instance")
    subprocess.run(["/usr/sbin/poweroff"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
