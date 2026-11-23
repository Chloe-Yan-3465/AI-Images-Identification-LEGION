"""CPU-only geometry for coarse overlapping 2x2 localization."""

from math import ceil
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageChops


def tile_boxes(width: int, height: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    if width < 1 or height < 1 or not 0 <= overlap < 1:
        raise ValueError("invalid image size or overlap")

    def spans(length: int) -> list[tuple[int, int]]:
        size = min(length, max(1, ceil(length / (2 - overlap))))
        return list(dict.fromkeys(((0, size), (length - size, length))))

    return [(x0, y0, x1, y1) for y0, y1 in spans(height) for x0, x1 in spans(width)]


def merge_masks(size: tuple[int, int], tiles: list[tuple[tuple[int, int, int, int], Image.Image]]) -> Image.Image:
    merged = Image.new("L", size, 0)
    for (x0, y0, x1, y1), mask in tiles:
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError("tile outside image")
        binary = mask.convert("L")
        if binary.size != (x1 - x0, y1 - y0):
            binary = binary.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST)
        binary = binary.point(lambda value: 255 if value >= 128 else 0)
        canvas = Image.new("L", size, 0)
        canvas.paste(binary, (x0, y0))
        merged = ImageChops.lighter(merged, canvas)
    return merged


def select_tiled_inputs(image_dir: Path, output_dir: Path) -> list[str]:
    """Gate localization on fresh synthetic classifications and clear old masks."""
    eligible = []
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        result_dir = output_dir / path.name
        classification = json.loads((result_dir / "classification.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if classification.get("filename") != path.name or classification.get("image_sha256") != digest:
            raise ValueError(f"missing or stale classification: {path.name}")
        for name in ("mask.png", "explanation.json", "generation_meta.json"):
            (result_dir / name).unlink(missing_ok=True)
        if classification.get("label") == "synthetic":
            eligible.append(path.name)
        print(f"{path.name}: tiled localization {'queued' if classification.get('label') == 'synthetic' else 'skipped'}", flush=True)
    return eligible
