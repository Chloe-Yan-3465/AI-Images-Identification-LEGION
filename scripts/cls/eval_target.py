#!/usr/bin/env python3
"""Evaluate a detection head on a target-domain validation set, then optional held-out test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPImageProcessor, CLIPVisionModel

from eval_clip_head_groups import score
from train_clip_head import DetectionHead, ManifestDataset, make_loader


@torch.no_grad()
def predict(manifest, processor, vision, head, batch_size, workers):
    dataset = ManifestDataset(manifest, processor, augment=False)
    probabilities = []
    for pixels, _ in make_loader(dataset, batch_size, workers, False, 0):
        pixels = pixels.to("cuda", dtype=torch.bfloat16, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = vision(pixel_values=pixels, output_hidden_states=True).hidden_states[-2][:, 0]
            logits = head(hidden)
        probabilities.extend(logits.softmax(-1)[:, 0].float().cpu().tolist())
    return dataset.records, np.asarray(probabilities, dtype=np.float64)


def operating_points(records, probabilities, rates=(0.01, 0.05, 0.10)):
    real_scores = probabilities[np.asarray([r["label"] == 1 for r in records])]
    if not len(real_scores) or len(real_scores) == len(records):
        raise ValueError("validation manifest requires both real and synthetic images")
    result = {}
    for rate in rates:
        # Conservative threshold: scores strictly above the selected real quantile.
        boundary = float(np.quantile(real_scores, 1 - rate, method="higher"))
        threshold = float(np.nextafter(boundary, np.inf))
        result[str(rate)] = {"threshold": threshold, "validation": score(records, probabilities, threshold)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    processor = CLIPImageProcessor.from_pretrained(args.model_path)
    vision = CLIPVisionModel.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to("cuda").eval()
    head = DetectionHead(vision.config.hidden_size).to("cuda", dtype=torch.bfloat16).eval()
    head.load_state_dict(checkpoint["head"])
    val_records, val_scores = predict(args.val_manifest, processor, vision, head, args.batch_size, args.workers)
    points = operating_points(val_records, val_scores)
    if args.test_manifest:
        test_records, test_scores = predict(args.test_manifest, processor, vision, head, args.batch_size, args.workers)
        for item in points.values():
            item["test"] = score(test_records, test_scores, item["threshold"])
    result = {"checkpoint": str(args.checkpoint), "val_manifest": str(args.val_manifest),
              "test_manifest": str(args.test_manifest) if args.test_manifest else None,
              "operating_points": points}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
