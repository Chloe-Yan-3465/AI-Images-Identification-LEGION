import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


GROUPS = ("train_200", "test_500", "mixed_200")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LEGION masks on SynthScars polygons.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def load_annotations(dataset_root: Path) -> dict[str, dict[str, list[dict]]]:
    annotations = {}
    for split in ("train", "test"):
        path = dataset_root / split / "annotations" / f"{split}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        by_name = defaultdict(list)
        for item in raw:
            record = next(iter(item.values()))
            by_name[record["img_file_name"]].append(record)
        annotations[split] = dict(by_name)
    return annotations


def ground_truth_mask(records: list[dict], height: int, width: int) -> np.ndarray:
    polygons = []
    for record in records:
        for ref in record["refs"]:
            polygons.extend(ref["segmentation"])
    rles = mask_utils.frPyObjects(polygons, height, width)
    decoded = mask_utils.decode(rles)
    if decoded.ndim == 2:
        return decoded.astype(bool)
    return np.any(decoded, axis=2)


def safe_div(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    iou_fg = safe_div(tp, tp + fp + fn)
    iou_bg = safe_div(tn, tn + fp + fn)
    return {
        "iou_fg": iou_fg,
        "iou_bg": iou_bg,
        "miou_fg_bg": (iou_fg + iou_bg) / 2,
        "f1_dice": safe_div(2 * tp, 2 * tp + fp + fn),
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
    }


def read_explanation(path: Path) -> str:
    if not path.is_file():
        return ""
    data = json.loads(path.read_text(encoding="utf-8"))
    return str(next(iter(data.values()), ""))


def evaluate_group(group: str, dataset_root: Path, run_root: Path, annotations: dict) -> tuple[dict, list[dict]]:
    group_root = run_root / group
    rows = json.loads((group_root / "manifest.json").read_text(encoding="utf-8"))
    per_image = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for row in rows:
        split = row["source_split"]
        original_name = row["original_filename"]
        source_path = dataset_root / split / "images" / original_name
        result_dir = group_root / "outputs" / row["input_filename"]
        mask_path = result_dir / "mask.png"
        explanation_path = result_dir / "explanation.json"
        if not mask_path.is_file() or not explanation_path.is_file():
            raise FileNotFoundError(f"Missing result for {group}/{row['input_filename']}")

        with Image.open(source_path) as image:
            width, height = image.size
        with Image.open(mask_path) as image:
            if image.size != (width, height):
                raise ValueError(
                    f"Mask size mismatch for {row['input_filename']}: {image.size} != {(width, height)}"
                )
            prediction = np.asarray(image.convert("L")) >= 128
        target = ground_truth_mask(annotations[split][original_name], height, width)

        tp = int(np.logical_and(prediction, target).sum())
        fp = int(np.logical_and(prediction, np.logical_not(target)).sum())
        fn = int(np.logical_and(np.logical_not(prediction), target).sum())
        tn = int(np.logical_and(np.logical_not(prediction), np.logical_not(target)).sum())
        for key, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
            totals[key] += value

        image_metrics = metrics_from_counts(tp, fp, fn, tn)
        pixels = width * height
        gt_coverage = safe_div(tp + fn, pixels)
        pred_coverage = safe_div(tp + fp, pixels)
        per_image.append(
            {
                **row,
                "width": width,
                "height": height,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                **image_metrics,
                "gt_coverage": gt_coverage,
                "pred_coverage": pred_coverage,
                "coverage_ratio": safe_div(pred_coverage, gt_coverage),
                "empty_prediction": int(not prediction.any()),
                "explanation_chars": len(read_explanation(explanation_path)),
            }
        )

    metric_names = ("iou_fg", "iou_bg", "miou_fg_bg", "f1_dice", "precision", "recall")
    macro = {name: float(np.mean([row[name] for row in per_image])) for name in metric_names}
    micro = metrics_from_counts(**totals)
    summary = {
        "group": group,
        "samples": len(per_image),
        "macro": macro,
        "micro": micro,
        "empty_predictions": sum(row["empty_prediction"] for row in per_image),
        "empty_prediction_rate": float(np.mean([row["empty_prediction"] for row in per_image])),
        "mean_gt_coverage": float(np.mean([row["gt_coverage"] for row in per_image])),
        "mean_pred_coverage": float(np.mean([row["pred_coverage"] for row in per_image])),
        "median_coverage_ratio": float(np.median([row["coverage_ratio"] for row in per_image])),
        "over_2x_gt_count": sum(row["coverage_ratio"] > 2 for row in per_image),
        "pixel_totals": totals,
    }
    (group_root / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (group_root / "metrics_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    return summary, per_image


def mask_iou(first_path: Path, second_path: Path) -> tuple[float, bool]:
    first = np.asarray(Image.open(first_path).convert("L")) >= 128
    second = np.asarray(Image.open(second_path).convert("L")) >= 128
    if first.shape != second.shape:
        return 0.0, False
    union = np.logical_or(first, second).sum()
    iou = safe_div(np.logical_and(first, second).sum(), union) if union else 1.0
    return iou, bool(np.array_equal(first, second))


def repeatability(run_root: Path) -> dict:
    mixed_rows = json.loads((run_root / "mixed_200" / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for row in mixed_rows:
        source_group = "train_200" if row["source_split"] == "train" else "test_500"
        name = row["input_filename"]
        first_dir = run_root / source_group / "outputs" / name
        mixed_dir = run_root / "mixed_200" / "outputs" / name
        iou, exact_mask = mask_iou(first_dir / "mask.png", mixed_dir / "mask.png")
        first_text = read_explanation(first_dir / "explanation.json")
        mixed_text = read_explanation(mixed_dir / "explanation.json")
        records.append(
            {
                "source_split": row["source_split"],
                "original_filename": row["original_filename"],
                "mask_iou": iou,
                "mask_exact": exact_mask,
                "text_exact": first_text == mixed_text,
            }
        )
    summary = {
        "samples": len(records),
        "mean_mask_iou": float(np.mean([row["mask_iou"] for row in records])),
        "exact_mask_rate": float(np.mean([row["mask_exact"] for row in records])),
        "exact_text_rate": float(np.mean([row["text_exact"] for row in records])),
    }
    (run_root / "mixed_200" / "repeatability.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def write_report(run_root: Path, summaries: dict, repeatability_summary: dict) -> None:
    lines = [
        "# SynthScars Evaluation Results",
        "",
        "| Group | N | Macro mIoU | Macro F1 | Macro Precision | Macro Recall | Empty masks | Mean pred coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        summary = summaries[group]
        macro = summary["macro"]
        lines.append(
            f"| {group} | {summary['samples']} | {macro['miou_fg_bg'] * 100:.2f} | "
            f"{macro['f1_dice'] * 100:.2f} | {macro['precision'] * 100:.2f} | "
            f"{macro['recall'] * 100:.2f} | {summary['empty_prediction_rate'] * 100:.2f}% | "
            f"{summary['mean_pred_coverage'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Mixed rerun repeatability",
            "",
            f"- Mean mask IoU: {repeatability_summary['mean_mask_iou'] * 100:.2f}",
            f"- Exact mask rate: {repeatability_summary['exact_mask_rate'] * 100:.2f}%",
            f"- Exact text rate: {repeatability_summary['exact_text_rate'] * 100:.2f}%",
            "",
        ]
    )
    (run_root / "results.md").write_text("\n".join(lines), encoding="utf-8")
    (run_root / "results.json").write_text(
        json.dumps({"groups": summaries, "repeatability": repeatability_summary}, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    args = parse_args()
    annotations = load_annotations(args.dataset_root)
    summaries = {}
    for group in GROUPS:
        summaries[group], _ = evaluate_group(group, args.dataset_root, args.run_root, annotations)
        print(f"evaluated {group}: {summaries[group]['samples']} samples")
    repeatability_summary = repeatability(args.run_root)
    write_report(args.run_root, summaries, repeatability_summary)
    print(json.dumps({"groups": summaries, "repeatability": repeatability_summary}, indent=2))


if __name__ == "__main__":
    main()
