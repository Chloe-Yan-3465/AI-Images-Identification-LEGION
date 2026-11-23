#!/usr/bin/env python3
"""Create a deterministic manifest that reads the full ProGAN set from ZIP."""

import argparse
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image


SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--decode-checks", type=int, default=1000)
    args = parser.parse_args()
    records = []
    with zipfile.ZipFile(args.archive) as archive:
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or path.suffix.lower() not in SUFFIXES:
                continue
            parts = path.parts
            marker = "0_real" if "0_real" in parts else "1_fake" if "1_fake" in parts else None
            if marker is None:
                continue
            index = parts.index(marker)
            records.append({
                "archive_path": str(args.archive.resolve()),
                "archive_member": info.filename,
                "label": 1 if marker == "0_real" else 0,
                "label_name": "real" if marker == "0_real" else "fake",
                "category": parts[index - 1] if index else "unknown",
                "bytes": info.file_size,
            })
        if len({item["archive_member"] for item in records}) != len(records):
            raise RuntimeError("duplicate ZIP member names detected")
        rng = random.Random(args.seed)
        checks = rng.sample(records, min(args.decode_checks, len(records)))
        for record in checks:
            with Image.open(io.BytesIO(archive.read(record["archive_member"]))) as image:
                image.verify()
    rng = random.Random(args.seed)
    rng.shuffle(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        json.dump(records, handle, separators=(",", ":"))
    counts = Counter(item["label_name"] for item in records)
    metadata = {"archive": str(args.archive.resolve()), "seed": args.seed, "samples": len(records), "counts": counts}
    with args.output.with_suffix(".metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
