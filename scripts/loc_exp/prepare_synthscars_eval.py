import argparse
import csv
import json
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare deterministic SynthScars evaluation groups.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261106)
    return parser.parse_args()


def image_names(dataset_root: Path, split: str) -> list[str]:
    image_dir = dataset_root / split / "images"
    names = sorted(path.name for path in image_dir.iterdir() if path.is_file())
    if not names:
        raise RuntimeError(f"No images found in {image_dir}")
    return names


def make_rows(group: str, entries: list[tuple[str, str]], dataset_root: Path) -> list[dict]:
    rows = []
    for order, (split, original_name) in enumerate(entries):
        input_name = f"{split}__{original_name}"
        rows.append(
            {
                "order": order,
                "group": group,
                "source_split": split,
                "original_filename": original_name,
                "input_filename": input_name,
                "source_path": str(dataset_root / split / "images" / original_name),
            }
        )
    return rows


def write_group(run_root: Path, group: str, rows: list[dict]) -> None:
    group_root = run_root / group
    input_dir = group_root / "inputs"
    output_dir = group_root / "outputs"
    if group_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing group directory: {group_root}")
    input_dir.mkdir(parents=True)
    output_dir.mkdir()

    for row in rows:
        source = Path(row["source_path"])
        destination = input_dir / row["input_filename"]
        destination.symlink_to(source)

    manifest_json = group_root / "manifest.json"
    manifest_csv = group_root / "manifest.csv"
    manifest_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.run_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing run root: {args.run_root}")

    train_names = image_names(args.dataset_root, "train")
    test_names = image_names(args.dataset_root, "test")
    if len(train_names) != 11182 or len(test_names) != 1000:
        raise RuntimeError(f"Unexpected dataset size: train={len(train_names)}, test={len(test_names)}")

    rng = random.Random(args.seed)
    train_selected = rng.sample(train_names, 200)
    test_selected = rng.sample(test_names, 500)
    mixed_entries = (
        [("train", name) for name in rng.sample(train_selected, 100)]
        + [("test", name) for name in rng.sample(test_selected, 100)]
    )
    rng.shuffle(mixed_entries)

    groups = {
        "train_200": [("train", name) for name in train_selected],
        "test_500": [("test", name) for name in test_selected],
        "mixed_200": mixed_entries,
    }
    args.run_root.mkdir(parents=True)
    metadata = {
        "seed": args.seed,
        "dataset_root": str(args.dataset_root),
        "groups": {name: len(entries) for name, entries in groups.items()},
    }
    (args.run_root / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.run_root / "logs").mkdir()

    for group, entries in groups.items():
        write_group(args.run_root, group, make_rows(group, entries, args.dataset_root))

    for group, entries in groups.items():
        print(f"{group}: {len(entries)} samples")
    print(f"run_root: {args.run_root}")


if __name__ == "__main__":
    main()
