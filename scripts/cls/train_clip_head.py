#!/usr/bin/env python3
"""Train LEGION's real-vs-synthetic head without loading unused LLM/SAM weights."""

import argparse
import io
import json
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import WeightedRandomSampler
from collections import Counter
from transformers import CLIPImageProcessor, CLIPVisionModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--extra-train-manifest", type=Path, action="append", default=[],
                        help="additional training data, such as target-domain images")
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--real-fpr-target", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--balance-source", action="store_true", help="sample classes and sources evenly")
    parser.add_argument("--samples-per-epoch", type=int, help="with --balance-source, cap sampled images per epoch")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class ManifestDataset(Dataset):
    def __init__(self, manifest, processor, augment=False):
        with Path(manifest).open() as handle:
            self.records = json.load(handle)
        if not self.records:
            raise ValueError(f"empty manifest: {manifest}")
        self.processor = processor
        self.augment = augment
        self._archives = {}

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archives"] = {}
        return state

    def _open_image(self, record):
        if "archive_path" in record:
            archive_path = record["archive_path"]
            archive = self._archives.get(archive_path)
            if archive is None:
                archive = zipfile.ZipFile(archive_path)
                self._archives[archive_path] = archive
            return Image.open(io.BytesIO(archive.read(record["archive_member"])))
        return Image.open(record["path"])

    def _augment(self, image):
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        if random.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.2)))
        if random.random() < 0.5:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=random.randint(40, 100))
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        return image

    def __getitem__(self, index):
        record = self.records[index]
        try:
            with self._open_image(record) as image:
                image = image.convert("RGB")
                if self.augment:
                    image = self._augment(image)
                pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        except Exception as error:
            source = record.get("path", f"{record.get('archive_path')}::{record.get('archive_member')}")
            raise RuntimeError(f"failed to decode {source}: {error}") from error
        return pixels, int(record["label"])


class DetectionHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size),
            nn.ReLU(),
            nn.Linear(2 * hidden_size, 2),
        )

    def forward(self, features):
        return self.layers(features)


def make_loader(dataset, batch_size, workers, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=generator,
        drop_last=False,
    )


def make_balanced_loader(dataset, batch_size, workers, seed, samples_per_epoch=None):
    groups = [(int(record["label"]), record.get("source", "progan")) for record in dataset.records]
    counts = Counter(groups)
    class_sources = Counter(label for label, _ in counts)
    weights = [1.0 / (2 * class_sources[label] * counts[(label, source)]) for label, source in groups]
    sampler = WeightedRandomSampler(weights, num_samples=samples_per_epoch or len(dataset), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0, drop_last=False)


@torch.no_grad()
def validate(vision, head, loader, device, real_fpr_target):
    vision.eval()
    head.eval()
    probabilities, labels, losses = [], [], []
    for pixels, target in loader:
        pixels = pixels.to(device, non_blocking=True, dtype=torch.bfloat16)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = vision(pixel_values=pixels, output_hidden_states=True).hidden_states[-2][:, 0]
            logits = head(hidden)
            loss = nn.functional.cross_entropy(logits, target)
        losses.append(loss.item() * target.numel())
        probabilities.extend(logits.softmax(-1)[:, 0].float().cpu().tolist())  # synthetic probability
        labels.extend(target.cpu().tolist())  # 0 synthetic, 1 real
    y_true = np.asarray(labels)
    p_fake = np.asarray(probabilities)
    fake_true = (y_true == 0).astype(np.int64)
    real_probs = p_fake[y_true == 1]
    boundary = float(np.quantile(real_probs, 1.0 - real_fpr_target, method="higher"))
    threshold = float(np.nextafter(boundary, np.inf))
    fake_pred = (p_fake >= threshold).astype(np.int64)
    real_pred = 1 - fake_pred
    matrix = confusion_matrix(y_true, real_pred, labels=[0, 1]).tolist()
    return {
        "loss": float(sum(losses) / len(y_true)),
        "auroc": float(roc_auc_score(fake_true, p_fake)),
        "auprc": float(average_precision_score(fake_true, p_fake)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, real_pred)),
        "threshold": threshold,
        "real_fpr": float(fake_pred[y_true == 1].mean()),
        "fake_recall": float(fake_pred[y_true == 0].mean()),
        "confusion_matrix_labels_fake_real": matrix,
        "samples": int(len(y_true)),
    }


def main():
    args = parse_args()
    if args.samples_per_epoch is not None and (not args.balance_source or args.samples_per_epoch < 1):
        raise ValueError("--samples-per-epoch requires --balance-source and a positive count")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train.log"

    def log(message):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}"
        print(line, flush=True)
        with log_path.open("a") as handle:
            handle.write(line + "\n")

    processor = CLIPImageProcessor.from_pretrained(args.model_path)
    train_set = ManifestDataset(args.train_manifest, processor, augment=not args.no_augment)
    for extra in args.extra_train_manifest:
        with extra.open() as handle:
            train_set.records.extend(json.load(handle))
    val_set = ManifestDataset(args.val_manifest, processor, augment=False)
    val_loader = make_loader(val_set, args.val_batch_size, args.workers, False, args.seed)

    device = torch.device("cuda")
    vision = CLIPVisionModel.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to(device)
    vision.requires_grad_(False).eval()
    hidden_size = vision.config.hidden_size
    head = DetectionHead(hidden_size).to(device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best_auroc = -1.0
    start_epoch = 1
    metadata = vars(args).copy()
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in metadata.items()}
    metadata.update({"hidden_size": hidden_size, "labels": {"0": "synthetic", "1": "real"}})
    with (args.output_dir / "config.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_auroc = float(checkpoint.get("best_auroc", checkpoint["metrics"]["auroc"]))
        log(f"resume checkpoint={args.resume} start_epoch={start_epoch} best_auroc={best_auroc:.6f}")
    log(f"start train={len(train_set)} val={len(val_set)} batch={args.batch_size} trainable={sum(p.numel() for p in head.parameters())}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loader = (make_balanced_loader(train_set, args.batch_size, args.workers, args.seed + epoch,
                                             args.samples_per_epoch)
                        if args.balance_source else make_loader(train_set, args.batch_size, args.workers, True, args.seed + epoch))
        head.train()
        running_loss = 0.0
        seen = 0
        epoch_start = time.time()
        for step, (pixels, target) in enumerate(train_loader, start=1):
            pixels = pixels.to(device, non_blocking=True, dtype=torch.bfloat16)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = vision(pixel_values=pixels, output_hidden_states=True).hidden_states[-2][:, 0]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = head(hidden)
                loss = nn.functional.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * target.numel()
            seen += target.numel()
            if step == 1 or step % args.log_every == 0:
                elapsed = max(time.time() - epoch_start, 1e-6)
                memory = torch.cuda.max_memory_allocated() / 2**30
                log(f"epoch={epoch} step={step}/{len(train_loader)} loss={running_loss/seen:.6f} images_per_s={seen/elapsed:.2f} peak_gpu_gib={memory:.2f}")
        metrics = validate(vision, head, val_loader, device, args.real_fpr_target)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running_loss / seen
        metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
        with (args.output_dir / f"metrics_epoch_{epoch}.json").open("w") as handle:
            json.dump(metrics, handle, indent=2)
        scheduler.step()
        checkpoint = {
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "config": metadata,
            "scheduler": scheduler.state_dict(),
            "best_auroc": max(best_auroc, metrics["auroc"]),
        }
        torch.save(checkpoint, args.output_dir / "latest_head.pt")
        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            torch.save(checkpoint, args.output_dir / "best_head.pt")
        log("validation " + json.dumps(metrics, sort_keys=True))
    log(f"done best_auroc={best_auroc:.6f}")


if __name__ == "__main__":
    main()
