#!/usr/bin/env python3
"""Evaluate a frozen LEGION CLIP detection head on fixed groups."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from transformers import CLIPImageProcessor, CLIPVisionModel, logging as transformers_logging

from train_clip_head import DetectionHead, ManifestDataset, make_loader


def item_id(record):
    if "archive_path" in record:
        return f"{record['archive_path']}::{record['archive_member']}"
    return record["path"]


def score(records, probabilities, threshold):
    labels = np.asarray([item["label"] for item in records], dtype=np.int64)
    p_fake = np.asarray(probabilities, dtype=np.float64)
    predicted_fake = p_fake >= threshold
    predicted = np.where(predicted_fake, 0, 1)
    real = labels == 1
    fake = labels == 0
    result = {
        "samples": int(len(records)), "real": int(real.sum()), "fake": int(fake.sum()),
        "threshold": float(threshold), "accuracy": float((predicted == labels).mean()),
        "fake_recall": float(predicted_fake[fake].mean()) if fake.any() else None,
        "real_fpr": float(predicted_fake[real].mean()) if real.any() else None,
        "confusion_matrix_labels_fake_real": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        "mean_p_fake_real": float(p_fake[real].mean()) if real.any() else None,
        "mean_p_fake_fake": float(p_fake[fake].mean()) if fake.any() else None,
    }
    if real.any() and fake.any():
        result["auroc"] = float(roc_auc_score(fake.astype(np.int64), p_fake))
        result["auprc"] = float(average_precision_score(fake.astype(np.int64), p_fake))
        result["balanced_accuracy"] = float((1 - result["real_fpr"] + result["fake_recall"]) / 2)
    else:
        result.update({"auroc": None, "auprc": None, "balanced_accuracy": None})
    by_category = defaultdict(list)
    for index, record in enumerate(records):
        by_category[record.get("category", "unknown")].append(index)
    result["by_category"] = {}
    for category, indices in sorted(by_category.items()):
        subset_labels = labels[indices]
        subset_fake = predicted_fake[indices]
        category_real = subset_labels == 1
        category_fake = subset_labels == 0
        result["by_category"][category] = {
            "samples": len(indices),
            "real_fpr": float(subset_fake[category_real].mean()) if category_real.any() else None,
            "fake_recall": float(subset_fake[category_fake].mean()) if category_fake.any() else None,
        }
    return result


def compare_repeatability(mixed, first, second, threshold):
    reference = {**first, **second}
    shared = set(mixed) & set(reference)
    differences = [abs(mixed[key] - reference[key]) for key in shared]
    return {"compared": len(shared), "max_abs_probability_difference": max(differences) if differences else None,
            "exact_probability_matches": sum(diff == 0 for diff in differences),
            "prediction_matches": sum((mixed[key] >= threshold) ==
                                      (reference[key] >= threshold) for key in shared)}


@torch.no_grad()
def evaluate_group(name, path, processor, vision, head, threshold, batch_size, workers, output_dir):
    dataset = ManifestDataset(path, processor, augment=False)
    loader = make_loader(dataset, batch_size, workers, False, 20261108)
    probabilities = []
    vision.eval()
    head.eval()
    for step, (pixels, _) in enumerate(loader, 1):
        pixels = pixels.to("cuda", dtype=torch.bfloat16, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = vision(pixel_values=pixels, output_hidden_states=True).hidden_states[-2][:, 0]
        logits = head(features.to(dtype=next(head.parameters()).dtype))
        probabilities.extend(logits.softmax(-1)[:, 0].float().cpu().tolist())
        if step == 1 or step % 5 == 0 or step == len(loader):
            print(f"{name} batch={step}/{len(loader)} samples={len(probabilities)}", flush=True)
    if len(probabilities) != len(dataset.records):
        raise RuntimeError(f"{name}: prediction count mismatch")
    metrics = score(dataset.records, probabilities, threshold)
    group_dir = output_dir / name
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (group_dir / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "label", "p_fake", "predicted_label", "category"])
        writer.writeheader()
        for record, probability in zip(dataset.records, probabilities):
            writer.writerow({"id": item_id(record), "label": record["label"], "p_fake": probability,
                             "predicted_label": 0 if probability >= threshold else 1,
                             "category": record.get("category", "unknown")})
    print(f"{name} metrics={json.dumps({key: value for key, value in metrics.items() if key != 'by_category'})}", flush=True)
    return {item_id(record): probability for record, probability in zip(dataset.records, probabilities)}, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--group", action="append", help="evaluate only the named group; may be repeated")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    threshold = float(checkpoint["metrics"]["threshold"])
    transformers_logging.set_verbosity_error()
    processor = CLIPImageProcessor.from_pretrained(args.model_path)
    vision = CLIPVisionModel.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to("cuda").eval()
    vision.requires_grad_(False)
    head_dtype = torch.float32 if checkpoint.get("head_dtype") == "float32" else torch.bfloat16
    head = DetectionHead(vision.config.hidden_size).to("cuda", dtype=head_dtype).eval()
    head.load_state_dict(checkpoint["head"])
    names = args.group or ["progan_train_200", "progan_test_500", "progan_mixed_200",
                           "synthscars_train_200", "synthscars_test_500", "synthscars_mixed_200"]
    predictions = {}
    metrics = {}
    for name in names:
        predictions[name], metrics[name] = evaluate_group(
            name, args.manifest_dir / f"{name}.json", processor, vision, head,
            threshold, args.batch_size, args.workers, args.output_dir,
        )
    repeats = {}
    if {"progan_mixed_200", "progan_train_200", "progan_test_500"} <= set(predictions):
        repeats["progan"] = compare_repeatability(predictions["progan_mixed_200"],
                                                   predictions["progan_train_200"],
                                                   predictions["progan_test_500"], threshold)
    if {"synthscars_mixed_200", "synthscars_train_200", "synthscars_test_500"} <= set(predictions):
        repeats["synthscars"] = compare_repeatability(predictions["synthscars_mixed_200"],
                                                       predictions["synthscars_train_200"],
                                                       predictions["synthscars_test_500"], threshold)
    summary = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest,
               "checkpoint_epoch": checkpoint["epoch"], "threshold_from_training_validation": threshold,
               "groups": metrics, "repeatability": repeats}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("all_groups_complete", flush=True)


if __name__ == "__main__":
    main()
