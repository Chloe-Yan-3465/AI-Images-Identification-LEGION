#!/usr/bin/env python3
"""Build leak-checked target-domain manifests from real/<source> and fake/<source>."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build(root: Path, output_dir: Path, val_per_class: int, test_per_class: int,
          min_train_per_class: int, seed: int, holdout_fake_source: str | None = None):
    by_label = {}
    seen_digest = {}
    holdout_fake = []
    for name, label in (("real", 1), ("fake", 0)):
        records = []
        for path in sorted((root / name).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS or "pilot" in path.relative_to(root / name).parts:
                continue
            with Image.open(path) as image:
                image.verify()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen_digest:
                raise ValueError(f"byte-identical duplicate: {path} and {seen_digest[digest]}")
            seen_digest[digest] = path
            parts = path.relative_to(root / name).parts
            source = parts[0] if len(parts) > 1 else "unspecified"
            group = "/".join(parts[:-1]) if len(parts) > 2 else digest
            records.append({"path": str(path.resolve()), "label": label, "category": source,
                            "source": f"target/{name}/{source}", "group": group,
                            "sha256": digest})
        if label == 0 and holdout_fake_source:
            holdout_fake = [r for r in records if r["category"] == holdout_fake_source]
            records = [r for r in records if r["category"] != holdout_fake_source]
            if not holdout_fake:
                raise ValueError(f"no fake images found for held-out source {holdout_fake_source}")
        required = val_per_class + test_per_class + min_train_per_class
        if len(records) < required:
            raise ValueError(f"{name}: {len(records)} images; need at least {required}")
        random.Random(seed + label).shuffle(records)
        by_label[label] = records
    splits = {"train": [], "val": [], "test": []}
    for records in by_label.values():
        groups = {}
        for record in records:
            groups.setdefault(record["group"], []).append(record)
        group_items = list(groups.values())
        random.Random(seed).shuffle(group_items)
        group_items.sort(key=len)
        counts = {"test": 0, "val": 0}
        for group_records in group_items:
            destination = "test" if counts["test"] < test_per_class else (
                "val" if counts["val"] < val_per_class else "train")
            splits[destination].extend(group_records)
            if destination in counts:
                counts[destination] += len(group_records)
        if sum(r["label"] == records[0]["label"] for r in splits["train"]) < min_train_per_class:
            raise ValueError("scene grouping leaves too few training images; add more independent scenes")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        random.Random(seed).shuffle(records)
        (output_dir / f"{name}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        print(f"{name}: {len(records)}", flush=True)
    if holdout_fake_source:
        holdout = [r for r in splits["test"] if r["label"] == 1] + holdout_fake
        (output_dir / "holdout.json").write_text(json.dumps(holdout, ensure_ascii=False, indent=2) + "\n")
        print(f"holdout: {len(holdout)} (fake source: {holdout_fake_source})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-per-class", type=int, default=500)
    parser.add_argument("--test-per-class", type=int, default=500)
    parser.add_argument("--min-train-per-class", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--holdout-fake-source", help="exclude one generator from training and validation")
    args = parser.parse_args()
    build(args.root, args.output_dir, args.val_per_class, args.test_per_class,
          args.min_train_per_class, args.seed, args.holdout_fake_source)


if __name__ == "__main__":
    main()
