import io
import os
import time
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from fastapi.testclient import TestClient


from app import Settings, create_app, default_gpu_checker  # noqa: E402


def png_bytes(size=(4, 2), color="white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def make_client(tmp_path: Path, *, max_bytes=1024 * 1024, gpu=False):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    legion_root = tmp_path / "LEGION"
    legion_env = tmp_path / "env"
    infer_script = legion_root / "infer.sh"
    static_dir = Path(__file__).resolve().parents[1] / "static"
    input_dir.mkdir()
    output_dir.mkdir()
    legion_root.mkdir()
    legion_env.mkdir()
    infer_script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    settings = Settings(
        legion_root=legion_root,
        input_dir=input_dir,
        output_dir=output_dir,
        infer_script=infer_script,
        legion_env=legion_env,
        static_dir=static_dir,
        inference_log=tmp_path / "infer.log",
        max_upload_bytes=max_bytes,
        max_upload_files=20,
        max_image_pixels=100,
    )
    app = create_app(settings, gpu_checker=lambda: (gpu, "test GPU" if gpu else "当前无 GPU"))
    return TestClient(app), app, settings


def test_autodl_no_devices_output_is_not_a_gpu():
    class Completed:
        returncode = 0
        stdout = "No devices were found\n"

    with patch("app.subprocess.run", return_value=Completed()):
        available, message = default_gpu_checker()
    assert available is False
    assert "GPU" in message


def test_static_and_health_without_login(tmp_path):
    client, _, _ = make_client(tmp_path)
    response = client.get("/")
    assert response.status_code == 200
    assert "www-authenticate" not in response.headers
    assert client.get("/style.css").status_code == 200
    assert client.get("/app.js").status_code == 200
    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert health["gpu_available"] is False
    assert health["inference_available"] is False


def test_upload_duplicate_invalid_traversal_size_and_delete(tmp_path):
    client, _, _ = make_client(tmp_path, max_bytes=100)
    image = png_bytes()
    response = client.post(
        "/api/upload",
        files=[("files", ("valid.png", image, "image/png"))],
    )
    assert response.status_code == 200
    assert response.json()["saved"] == ["valid.png"]
    assert client.get("/api/images").json()["images"] == ["valid.png"]

    duplicate = client.post(
        "/api/upload",
        files=[("files", ("valid.png", image, "image/png"))],
    )
    assert duplicate.status_code == 409

    invalid = client.post(
        "/api/upload",
        files=[("files", ("fake.png", b"not an image", "image/png"))],
    )
    assert invalid.status_code == 400

    traversal = client.post(
        "/api/upload",
        files=[("files", ("../escape.png", image, "image/png"))],
    )
    assert traversal.status_code == 400

    too_large = client.post(
        "/api/upload",
        files=[("files", ("large.png", b"x" * 101, "image/png"))],
    )
    assert too_large.status_code == 413

    assert client.delete("/api/images/valid.png").status_code == 200
    assert client.get("/api/images").json()["images"] == []


def test_no_gpu_and_inference_lock(tmp_path):
    client, app, settings = make_client(tmp_path)
    (settings.input_dir / "image.png").write_bytes(png_bytes())
    response = client.post("/api/infer")
    assert response.status_code == 503

    with app.state.infer_lock:
        app.state.infer_state["status"] = "running"
    assert client.post("/api/infer").status_code == 409
    assert client.delete("/api/images/image.png").status_code == 409
    upload = client.post(
        "/api/upload",
        files=[("files", ("new.png", png_bytes(), "image/png"))],
    )
    assert upload.status_code == 409


def test_result_coverage_explanation_and_staleness(tmp_path):
    client, _, settings = make_client(tmp_path)
    image_path = settings.input_dir / "sample.png"
    image_path.write_bytes(png_bytes())
    result_dir = settings.output_dir / "sample.png"
    result_dir.mkdir()

    mask = Image.new("L", (4, 2), 0)
    mask.putdata([255, 255, 255, 255, 0, 0, 0, 0])
    mask.save(result_dir / "mask.png")
    (result_dir / "explanation.json").write_text(
        '{"/any/path/sample.png": "疑似伪影位于图像上半部分"}', encoding="utf-8"
    )

    response = client.get("/api/results")
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["artifact_coverage"] == 50.0
    assert result["mask_status"] == "localized"
    assert result["has_mask"] is True
    assert "上半部分" in result["explanation"]
    assert "label" not in result
    assert "black_ratio" not in result

    future = time.time() + 5
    os.utime(image_path, (future, future))
    assert client.get("/api/results").json()["results"] == []


def test_classification_result_is_separate_from_mask_coverage(tmp_path):
    client, _, settings = make_client(tmp_path)
    image_path = settings.input_dir / "photo.png"
    image_path.write_bytes(png_bytes())
    result_dir = settings.output_dir / "photo.png"
    result_dir.mkdir()
    (result_dir / "classification.json").write_text(
        '{"filename":"photo.png","label":"real","score_synthetic":0.03,"threshold":0.1}',
        encoding="utf-8",
    )
    result = client.get("/api/results").json()["results"][0]
    assert result["classification"]["label"] == "real"
    assert result["classification"]["score_synthetic"] == 0.03
    assert result["artifact_coverage"] is None
    assert result["has_mask"] is False



def test_tiled_mode_runs_classifier_then_localizer_sequentially(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    client, _, base = make_client(tmp_path, gpu=True)
    classifier = base.legion_root / "classify.py"
    classifier.write_text("", encoding="utf-8")
    model = tmp_path / "clip"
    model.mkdir()
    localization_model = tmp_path / "legion_le"
    localization_model.mkdir()
    checkpoint = tmp_path / "head.pt"
    checkpoint.write_bytes(b"placeholder")
    settings = replace(base, infer_mode="tiled", classifier_script=classifier,
                       classifier_model=model, classifier_checkpoint=checkpoint,
                       localization_model=localization_model)
    app = create_app(settings, gpu_checker=lambda: (True, "test GPU"))
    client = TestClient(app)
    (settings.input_dir / "image.png").write_bytes(png_bytes())
    with patch("app.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="ok", stderr="")) as run:
        assert client.post("/api/infer").status_code == 202
        for _ in range(100):
            if client.get("/api/infer/status").json()["status"] == "done":
                break
            time.sleep(0.01)
        assert client.get("/api/infer/status").json()["status"] == "done"
        assert run.call_count == 2
        assert str(classifier) in run.call_args_list[0].args[0]
        assert "--tiled" in run.call_args_list[1].args[0]
