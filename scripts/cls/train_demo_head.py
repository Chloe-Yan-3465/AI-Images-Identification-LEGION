#!/usr/bin/env python3
"""Fit a separate demo head on a small labeled set, starting from a trained head."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from transformers import CLIPImageProcessor, CLIPVisionModel, logging as transformers_logging

from train_clip_head import DetectionHead, ManifestDataset, make_loader


def choose_demo_threshold(labels, scores):
    """Maximize accuracy on the training set; break ties by balanced accuracy and fewer false positives."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if set(labels) != {0, 1}:
        raise ValueError("demo data must contain both real (1) and fake (0)")
    real = labels == 1
    fake = ~real
    unique_scores = np.unique(scores)
    candidates = np.r_[0.0, (unique_scores[:-1] + unique_scores[1:]) / 2,
                       np.nextafter(unique_scores[-1], np.inf)]
    best = None
    for threshold in candidates:
        predicted_fake = scores >= threshold
        accuracy = float(np.mean(predicted_fake == fake))
        fake_recall = float(predicted_fake[fake].mean())
        real_fpr = float(predicted_fake[real].mean())
        balanced = (fake_recall + 1 - real_fpr) / 2
        key = (accuracy, balanced, -real_fpr)
        if best is None or key > best[0]:
            best = (key, float(threshold), fake_recall, real_fpr)
    _, threshold, fake_recall, real_fpr = best
    return {"threshold": threshold, "accuracy": best[0][0],
            "balanced_accuracy": best[0][1], "fake_recall": fake_recall,
            "real_fpr": real_fpr, "auroc": float(roc_auc_score(fake.astype(int), scores))}


@torch.no_grad()
def cache_features(manifest, model_path, batch_size, workers):
    processor = CLIPImageProcessor.from_pretrained(model_path)
    dataset = ManifestDataset(manifest, processor, augment=False)
    vision = CLIPVisionModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).to("cuda").eval()
    features, labels = [], []
    for pixels, target in make_loader(dataset, batch_size, workers, False, 0):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = vision(pixel_values=pixels.to("cuda", dtype=torch.bfloat16),
                            output_hidden_states=True).hidden_states[-2][:, 0]
        features.append(hidden.float().cpu())
        labels.append(target)
    del vision
    torch.cuda.empty_cache()
    return torch.cat(features).to("cuda"), torch.cat(labels).to("cuda"), dataset.records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261111)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    transformers_logging.set_verbosity_error()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    features, labels, records = cache_features(args.train_manifest, args.model_path,
                                               args.batch_size, args.workers)
    print(f"cached {len(records)} frozen CLIP features in {time.time()-start:.1f}s", flush=True)
    initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    head = DetectionHead(features.shape[1]).to("cuda", dtype=torch.float32)
    head.load_state_dict(initial["head"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=0)
    best_key = (-1.0, -1.0)
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(records), device="cuda")
        total_loss = 0.0
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = head(features[batch])
            loss = nn.functional.cross_entropy(logits, labels[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        head.eval()
        with torch.no_grad():
            scores = head(features).softmax(-1)[:, 0].cpu().numpy()
        metrics = choose_demo_threshold(labels.cpu().numpy(), scores)
        metrics.update({"epoch": epoch, "train_loss": total_loss / len(records),
                        "samples": len(records), "evaluation_set": "training_images"})
        key = (metrics["accuracy"], metrics["balanced_accuracy"])
        if epoch == 1 or epoch % 10 == 0 or key > best_key:
            print(f"epoch={epoch} loss={metrics['train_loss']:.6f} train_acc={metrics['accuracy']:.3f} "
                  f"fake_recall={metrics['fake_recall']:.3f} real_fpr={metrics['real_fpr']:.3f} "
                  f"auroc={metrics['auroc']:.3f}", flush=True)
        if key > best_key:
            best_key = key
            checkpoint = {"head": {k: v.cpu() for k, v in head.state_dict().items()},
                          "head_dtype": "float32", "epoch": epoch, "metrics": metrics,
                          "init_checkpoint": str(args.init_checkpoint),
                          "init_checkpoint_sha256": hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest(),
                          "train_manifest": str(args.train_manifest),
                          "training_images_are_evaluation_images": True}
            torch.save(checkpoint, args.output_dir / "best_head.pt")
        if metrics["accuracy"] == 1.0:
            print("all training images fit; stopping", flush=True)
            break
    checkpoint = torch.load(args.output_dir / "best_head.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(checkpoint["head"])
    head.eval()
    with torch.no_grad():
        scores = head(features).softmax(-1)[:, 0].cpu().tolist()
    threshold = checkpoint["metrics"]["threshold"]
    with (args.output_dir / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "source_type", "member",
                                                     "score_synthetic", "predicted_label", "correct"])
        writer.writeheader()
        for record, value in zip(records, scores):
            predicted = 0 if value >= threshold else 1
            writer.writerow({"path": record["path"], "label": record["label"],
                             "source_type": record.get("category", "unknown"),
                             "member": record.get("member", "unknown"),
                             "score_synthetic": value, "predicted_label": predicted,
                             "correct": predicted == record["label"]})
    (args.output_dir / "summary.json").write_text(json.dumps(checkpoint["metrics"], indent=2) + "\n")
    print(f"best_epoch={checkpoint['epoch']} best_train_accuracy={best_key[0]:.3f} "
          f"checkpoint={args.output_dir/'best_head.pt'}", flush=True)


if __name__ == "__main__":
    main()
