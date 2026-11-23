import hashlib
import json
from PIL import Image

from scripts.loc_exp.tiling import merge_masks, tile_boxes, select_tiled_inputs


def test_four_tiles_cover_odd_image_and_merge_overlap():
    boxes = tile_boxes(11, 7)
    assert len(boxes) == 4
    covered = {(x, y) for x0, y0, x1, y1 in boxes for x in range(x0, x1) for y in range(y0, y1)}
    assert len(covered) == 11 * 7
    top_left = Image.new("L", (boxes[0][2] - boxes[0][0], boxes[0][3] - boxes[0][1]), 255)
    blank = [(box, Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)) for box in boxes[1:]]
    merged = merge_masks((11, 7), [(boxes[0], top_left), *blank])
    assert merged.size == (11, 7)
    assert merged.getpixel((0, 0)) == 255
    assert merged.getpixel((10, 6)) == 0


def test_small_images_do_not_create_invalid_tiles():
    assert tile_boxes(1, 1) == [(0, 0, 1, 1)]
    assert len(tile_boxes(1, 5)) == 2


def test_gate_clears_old_masks_and_only_queues_synthetic(tmp_path):
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "outputs"
    inputs.mkdir()
    outputs.mkdir()
    for name, label in (("ai.png", "synthetic"), ("photo.png", "real"), ("maybe.png", "uncertain")):
        path = inputs / name
        path.write_bytes(name.encode())
        result = outputs / name
        result.mkdir()
        (result / "classification.json").write_text(json.dumps({
            "filename": name, "label": label,
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }))
        (result / "mask.png").write_bytes(b"old")
    assert select_tiled_inputs(inputs, outputs) == ["ai.png"]
    assert all(not (outputs / name / "mask.png").exists() for name in ("ai.png", "photo.png", "maybe.png"))
