#!/usr/bin/env python3
"""Create reproducible classification counterparts to the three prior test groups."""

import argparse
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path("/root/autodl-tmp/LEGION")
TRAIN = Path("/root/autodl-tmp/datasets/ufd_progan_full/manifests/train.json")
TEST = Path("/root/autodl-tmp/datasets/ufd_progan_full/manifests/test.json")
OLD = ROOT / "eval_runs/synthscars_medium_seed20261106"
TRAIN_ARCHIVE = Path("/root/autodl-tmp/datasets/_archives/progan_train.zip")
TEST_ARCHIVE = Path("/root/autodl-tmp/datasets/_archives/progan_testset.zip")


def balanced_sample(records, count_per_class, rng):
    selected = []
    for label in (0, 1):
        pool = [item for item in records if item["label"] == label]
        if len(pool) < count_per_class:
            raise RuntimeError(f"only {len(pool)} images for label {label}")
        selected.extend(rng.sample(pool, count_per_class))
    rng.shuffle(selected)
    return selected


def synthscars_manifest(path):
    rows = json.loads(path.read_text())
    records = []
    for row in rows:
        image = Path(row["source_path"])
        if not image.is_file():
            raise FileNotFoundError(image)
        records.append({"path": str(image), "label": 0, "label_name": "fake",
                        "category": f"synthscars_{row['source_split']}",
                        "source_split": row["source_split"],
                        "original_filename": row["original_filename"]})
    return records


def exclude_train_duplicates(test_records):
    """Remove byte-identical test images, even if their archive names differ."""
    with zipfile.ZipFile(TRAIN_ARCHIVE) as train_archive, zipfile.ZipFile(TEST_ARCHIVE) as test_archive:
        train_by_fingerprint = defaultdict(list)
        for info in train_archive.infolist():
            if not info.is_dir():
                train_by_fingerprint[(info.CRC, info.file_size)].append(info.filename)
        clean, duplicates = [], []
        for record in test_records:
            member = record["archive_member"]
            info = test_archive.getinfo(member)
            candidates = train_by_fingerprint.get((info.CRC, info.file_size), ())
            match = next((name for name in candidates
                          if test_archive.read(member) == train_archive.read(name)), None)
            if match is None:
                clean.append(record)
            else:
                duplicates.append({"test_member": member, "train_member": match})
    return clean, duplicates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    train = json.loads(TRAIN.read_text())
    test, duplicates = exclude_train_duplicates(json.loads(TEST.read_text()))
    train_200 = balanced_sample(train, 100, rng)
    test_500 = balanced_sample(test, 250, rng)
    mixed_200 = balanced_sample(train_200, 50, rng) + balanced_sample(test_500, 50, rng)
    rng.shuffle(mixed_200)
    groups = {
        "progan_train_200": train_200,
        "progan_test_500": test_500,
        "progan_mixed_200": mixed_200,
        "progan_test_full": test,
        "synthscars_train_200": synthscars_manifest(OLD / "train_200/manifest.json"),
        "synthscars_test_500": synthscars_manifest(OLD / "test_500/manifest.json"),
        "synthscars_mixed_200": synthscars_manifest(OLD / "mixed_200/manifest.json"),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "excluded_test_duplicates.json").write_text(json.dumps(duplicates, indent=2) + "\n")
    for name, rows in groups.items():
        (args.output_dir / f"{name}.json").write_text(json.dumps(rows, separators=(",", ":")))
    metadata = {"seed": args.seed, "official_test_duplicates_excluded": len(duplicates),
                "groups": {name: {"total": len(rows),
                    "fake": sum(row["label"] == 0 for row in rows),
                    "real": sum(row["label"] == 1 for row in rows)}
                    for name, rows in groups.items()}}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
