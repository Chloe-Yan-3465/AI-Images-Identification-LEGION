#!/usr/bin/env python3
"""Classify uploaded images with the separately trained CLIP detection head."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModel

from train_clip_head import DetectionHead


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def classify(input_dir: Path, output_dir: Path, model_path: Path, checkpoint_path: Path,
             threshold: float | None = None, high_threshold: float = 0.9) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not images:
        raise ValueError(f"no images in {input_dir}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    threshold = float(checkpoint["metrics"]["threshold"] if threshold is None else threshold)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if not threshold <= high_threshold <= 1:
        raise ValueError("high threshold must be between the low threshold and 1")
    processor = CLIPImageProcessor.from_pretrained(model_path)
    vision = CLIPVisionModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).to("cuda").eval()
    head_dtype = torch.float32 if checkpoint.get("head_dtype") == "float32" else torch.bfloat16
    head = DetectionHead(vision.config.hidden_size).to("cuda", dtype=head_dtype).eval()
    head.load_state_dict(checkpoint["head"])
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    for path in images:
        with Image.open(path) as image:
            pixels = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"].to(
                "cuda", dtype=torch.bfloat16
            )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = vision(pixel_values=pixels, output_hidden_states=True).hidden_states[-2][:, 0]
        with torch.no_grad():
            logits = head(features.to(dtype=head_dtype))
        score = float(logits.softmax(-1)[0, 0].float().item())
        result = {
            "filename": path.name,
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "score_synthetic": score,
            "threshold": threshold,
            "label": "synthetic" if score >= high_threshold else ("real" if score < threshold else "uncertain"),
            "high_threshold": high_threshold,
            "checkpoint_sha256": digest,
            "checkpoint_epoch": checkpoint["epoch"],
            "score_note": "Model score; not a calibrated probability.",
        }
        destination = output_dir / path.name
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "classification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"{path.name}: {result['label']} score={score:.8g} threshold={threshold:.8g}", flush=True)
    return len(images)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--high-threshold", type=float, default=0.9)
    args = parser.parse_args()
    classify(args.input_dir, args.output_dir, args.model_path, args.checkpoint,
             args.threshold, args.high_threshold)


if __name__ == "__main__":
    main()
