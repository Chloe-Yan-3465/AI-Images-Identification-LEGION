#!/usr/bin/env python3
"""Wait for official ProGAN parts, validate them, and stop before GPU work."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


ROOT = Path("/root/autodl-tmp/LEGION")
PYTHON = Path("/root/autodl-tmp/conda/envs/legion/bin/python")
PARTS = Path("/root/autodl-tmp/datasets/_archives/progan_train_parts")
ARCHIVE = Path("/root/autodl-tmp/datasets/_archives/progan_train.zip")
VAL_ARCHIVE = Path("/root/autodl-tmp/datasets/_archives/progan_val.zip")
MANIFESTS = Path("/root/autodl-tmp/datasets/ufd_progan_full/manifests")
RUN_DIR = ROOT / "training_runs/clip_head_progan_full_seed20261107"
STATUS = RUN_DIR / "pipeline.jsonl"
VERIFIED_MARKER = PARTS / "DOWNLOAD_VERIFIED.json"
FAILED_MARKER = PARTS / "DOWNLOAD_FAILED.json"
EXPECTED = {
    "001": "a1ab9af359a2c5dff788c03c05d7097bc27bb8ec1f522f25e11491c424669e8b",
    "002": "83502b14158c518f6752604079621b2a7e61c2e27013c18280b1b03d7015ab1f",
    "003": "191479739483da0c6b2c74863857e6e85a06b663dc365e12696d8fcc0615e4d8",
    "004": "a6cdd8b4515c1b94c7121c4ede262cca6e1b475404f78c0587c87b9cb3f873d7",
    "005": "f936e4a628833cb754cab1f08a25f546e7a1dd9572ed09b3c3b8b7f959358599",
    "006": "e4e9be4e96f7926bd0ac97b1eb4aad85c9783014c892cc2779b97e26b7496f47",
    "007": "719ef8faf221e34db2d65af8c98eba600d90711b1a979a7158c60c175d0a8191",
}


def record(stage, **values):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    item = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, **values}
    with STATUS.open("a") as handle:
        handle.write(json.dumps(item) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command, log=None):
    record("command", command=[str(value) for value in command])
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with Path(log).open("a") as handle:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    else:
        subprocess.run(command, cwd=ROOT, check=True)


def wait_for_download():
    while list(PARTS.glob("*.aria2")):
        allocated = int(subprocess.check_output(["du", "-s", "--block-size=1", str(PARTS)]).split()[0])
        free = shutil.disk_usage("/root/autodl-tmp").free
        record("download", allocated_bytes=allocated, free_bytes=free, active_parts=len(list(PARTS.glob("*.aria2"))))
        time.sleep(600)
    record("download_complete")


def validate_parts():
    for suffix, expected in EXPECTED.items():
        path = PARTS / f"progan_train.7z.{suffix}"
        if not path.is_file():
            raise RuntimeError(f"missing {path}")
        actual = sha256(path)
        record("part_checksum", file=path.name, sha256=actual, ok=actual == expected)
        if actual != expected:
            raise RuntimeError(f"checksum mismatch: {path}")


def make_inner_zip():
    if ARCHIVE.is_file():
        with zipfile.ZipFile(ARCHIVE) as archive:
            bad = archive.testzip()
            if bad:
                raise RuntimeError(f"corrupt inner ZIP member: {bad}")
        record("inner_zip_valid", bytes=ARCHIVE.stat().st_size)
        for path in PARTS.glob("progan_train.7z.???"):
            path.unlink()
        record("parts_removed")
        return
    listing = subprocess.check_output(["7z", "l", "-slt", str(PARTS / "progan_train.7z.001")], text=True)
    sizes = []
    current_path = None
    for line in listing.splitlines():
        if line.startswith("Path = "):
            current_path = line[7:]
        elif line.startswith("Size = ") and current_path and current_path.endswith(".zip"):
            sizes.append(int(line[7:]))
    if not sizes:
        raise RuntimeError("could not determine inner ZIP size")
    needed = max(sizes) + 8 * 2**30
    free = shutil.disk_usage("/root/autodl-tmp").free
    record("space_check", inner_zip_bytes=max(sizes), free_bytes=free, required_bytes=needed)
    if free < needed:
        raise RuntimeError("not enough space to create inner ZIP with 8 GiB reserve")
    run(["7z", "x", "-y", str(PARTS / "progan_train.7z.001"), f"-o{ARCHIVE.parent}"], RUN_DIR / "7z_extract.log")
    with zipfile.ZipFile(ARCHIVE) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"corrupt inner ZIP member: {bad}")
    record("inner_zip_valid", bytes=ARCHIVE.stat().st_size)
    for path in PARTS.glob("progan_train.7z.???"):
        path.unlink()
    for path in PARTS.glob("*.aria2"):
        path.unlink()
    record("parts_removed")


def prepare_manifests():
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    train_manifest = MANIFESTS / "train.json"
    val_manifest = MANIFESTS / "val.json"
    if not train_manifest.exists():
        run([str(PYTHON), "scripts/cls/prepare_ufd_archive_manifest.py", "--archive", str(ARCHIVE),
             "--output", str(train_manifest), "--seed", "20261107", "--decode-checks", "1000"], RUN_DIR / "manifest.log")
    if not val_manifest.exists():
        run([str(PYTHON), "scripts/cls/prepare_ufd_archive_manifest.py", "--archive", str(VAL_ARCHIVE),
             "--output", str(val_manifest), "--seed", "20261107", "--decode-checks", "1000"], RUN_DIR / "manifest.log")
    records = json.loads(train_manifest.read_text())
    validation = json.loads(val_manifest.read_text())
    for source, name in ((records, "train_smoke.json"), (validation, "val_smoke.json")):
        smoke = [item for label in (0, 1) for item in source if item["label"] == label][:0]
        smoke = []
        for label in (0, 1):
            smoke.extend([item for item in source if item["label"] == label][:128])
        (MANIFESTS / name).write_text(json.dumps(smoke, separators=(",", ":")))
    record("manifests_ready", train=len(records), val=len(validation))


def train():
    smoke_dir = ROOT / "training_runs/clip_head_progan_full_smoke"
    if not (smoke_dir / "best_head.pt").exists():
        run([str(PYTHON), "scripts/cls/train_clip_head.py", "--model-path", "/root/autodl-tmp/models/clip-vit-large-patch14-336",
             "--train-manifest", str(MANIFESTS / "train_smoke.json"), "--val-manifest", str(MANIFESTS / "val_smoke.json"),
             "--output-dir", str(smoke_dir), "--batch-size", "64", "--val-batch-size", "128", "--workers", "8",
             "--epochs", "1", "--seed", "20261107", "--log-every", "1"], smoke_dir / "runner.log")
    command = [str(PYTHON), "scripts/cls/train_clip_head.py", "--model-path", "/root/autodl-tmp/models/clip-vit-large-patch14-336",
               "--train-manifest", str(MANIFESTS / "train.json"), "--val-manifest", str(MANIFESTS / "val.json"),
               "--output-dir", str(RUN_DIR), "--batch-size", "64", "--val-batch-size", "128", "--workers", "8",
               "--epochs", "3", "--learning-rate", "1e-3", "--weight-decay", "1e-4", "--seed", "20261107",
               "--real-fpr-target", "0.05", "--log-every", "100"]
    latest = RUN_DIR / "latest_head.pt"
    if latest.exists():
        command.extend(["--resume", str(latest)])
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "8", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0"})
    runner_log = (RUN_DIR / "runner.log").open("a")
    runner_start_offset = runner_log.tell()
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = subprocess.Popen([str(PYTHON), "scripts/cls/watch_training.py", "--pid", str(process.pid),
                                 "--run-dir", str(RUN_DIR), "--runner-start-offset", str(runner_start_offset)], cwd=ROOT)
    record("training_started", pid=process.pid, watchdog_pid=watchdog.pid)
    for line in process.stdout:
        print(line, end="", flush=True)
        runner_log.write(line)
        runner_log.flush()
    code = process.wait()
    watchdog.wait()
    runner_log.close()
    record("training_finished", exit_code=code)
    if code:
        raise RuntimeError(f"training exited with {code}")


def main():
    try:
        VERIFIED_MARKER.unlink(missing_ok=True)
        FAILED_MARKER.unlink(missing_ok=True)
        wait_for_download()
        validate_parts()
        marker = {
            "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "files": {f"progan_train.7z.{suffix}": expected for suffix, expected in EXPECTED.items()},
        }
        temporary = VERIFIED_MARKER.with_suffix(".tmp")
        temporary.write_text(json.dumps(marker, indent=2) + "\n")
        temporary.replace(VERIFIED_MARKER)
        record("download_verified", marker=str(VERIFIED_MARKER))
        record("pipeline_stopped_before_gpu_work")
    except Exception as error:
        record("pipeline_failed", error=repr(error))
        temporary = FAILED_MARKER.with_suffix(".tmp")
        temporary.write_text(json.dumps({"failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                         "error": repr(error)}, indent=2) + "\n")
        temporary.replace(FAILED_MARKER)
        raise


if __name__ == "__main__":
    main()
