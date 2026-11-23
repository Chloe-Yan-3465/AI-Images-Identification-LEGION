#!/usr/bin/env python3
"""Extract a deterministic, class-balanced subset from the official ProGAN ZIP."""

import argparse
import hashlib
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-per-class", type=int, default=20_000)
    parser.add_argument("--val-per-class", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20261107)
    return parser.parse_args()


def classify_member(name):
    path = PurePosixPath(name)
    parts = path.parts
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    for marker, label, label_name in (("0_real", 1, "real"), ("1_fake", 0, "fake")):
        if marker in parts:
            index = parts.index(marker)
            category = parts[index - 1] if index else "unknown"
            return category, label, label_name
    return None


def proportional_sample(groups, count, rng):
    available = sum(len(items) for items in groups.values())
    if available < count:
        raise RuntimeError(f"requested {count} files, but only {available} are available")
    selected = []
    categories = sorted(groups)
    base, remainder = divmod(count, len(categories))
    for index, category in enumerate(categories):
        quota = base + (index < remainder)
        items = list(groups[category])
        rng.shuffle(items)
        selected.extend(items[: min(quota, len(items))])
    if len(selected) < count:
        already = set(selected)
        remaining = [item for items in groups.values() for item in items if item not in already]
        rng.shuffle(remaining)
        selected.extend(remaining[: count - len(selected)])
    rng.shuffle(selected)
    return selected


def main():
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifests = args.output_root / "manifests"
    manifests.mkdir(exist_ok=True)
    rng = random.Random(args.seed)

    grouped = {0: defaultdict(list), 1: defaultdict(list)}
    member_info = {}
    with zipfile.ZipFile(args.archive) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"corrupt ZIP member: {bad}")
        for info in archive.infolist():
            parsed = classify_member(info.filename)
            if parsed and not info.is_dir():
                category, label, label_name = parsed
                grouped[label][category].append(info.filename)
                member_info[info.filename] = (category, label, label_name, info.file_size)

        records = []
        required = args.train_per_class + args.val_per_class
        for label in (0, 1):
            chosen = proportional_sample(grouped[label], required, rng)
            val_names = set(chosen[: args.val_per_class])
            for member in chosen:
                category, item_label, label_name, file_size = member_info[member]
                split = "val" if member in val_names else "train"
                source = PurePosixPath(member)
                digest = hashlib.sha1(member.encode()).hexdigest()[:12]
                output_name = f"{digest}_{source.name}"
                relative = Path(split) / label_name / category / output_name
                target = args.output_root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                records.append({
                    "path": str(target.resolve()),
                    "relative_path": relative.as_posix(),
                    "label": item_label,
                    "label_name": label_name,
                    "split": split,
                    "category": category,
                    "archive_member": member,
                    "bytes": file_size,
                })

    records.sort(key=lambda item: (item["split"], item["label"], item["category"], item["path"]))
    for split in ("train", "val"):
        rows = [item for item in records if item["split"] == split]
        with (manifests / f"{split}.json").open("w") as handle:
            json.dump(rows, handle, indent=2)
    metadata = {
        "archive": str(args.archive.resolve()),
        "seed": args.seed,
        "train_per_class": args.train_per_class,
        "val_per_class": args.val_per_class,
        "counts": {
            split: {
                name: sum(item["split"] == split and item["label_name"] == name for item in records)
                for name in ("real", "fake")
            }
            for split in ("train", "val")
        },
    }
    with (manifests / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
