import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError


UI_ROOT = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}


@dataclass(frozen=True)
class Settings:
    legion_root: Path
    input_dir: Path
    output_dir: Path
    infer_script: Path
    legion_env: Path
    static_dir: Path
    inference_log: Path
    max_upload_bytes: int = 20 * 1024 * 1024
    max_upload_files: int = 20
    max_image_pixels: int = 50_000_000
    infer_mode: str = "classification"
    classifier_script: Optional[Path] = None
    classifier_model: Optional[Path] = None
    classifier_checkpoint: Optional[Path] = None
    classifier_low_threshold: Optional[float] = None
    classifier_high_threshold: float = 0.9
    localization_model: Path = Path("/root/autodl-tmp/models/legion_LE")

    @classmethod
    def from_env(cls) -> "Settings":
        legion_root = Path(os.getenv("LEGION_ROOT", "/root/autodl-tmp/LEGION"))
        return cls(
            legion_root=legion_root,
            input_dir=Path(os.getenv("LEGION_INPUT_DIR", str(legion_root / "inference_data"))),
            output_dir=Path(os.getenv("LEGION_OUTPUT_DIR", str(legion_root / "outputs" / "inference"))),
            infer_script=Path(os.getenv("LEGION_INFER_SCRIPT", str(legion_root / "scripts" / "loc_exp" / "infer.sh"))),
            legion_env=Path(os.getenv("LEGION_ENV_PREFIX", "/root/autodl-tmp/conda/envs/legion")),
            static_dir=Path(os.getenv("LEGION_UI_STATIC_DIR", str(UI_ROOT / "static"))),
            inference_log=Path(os.getenv("LEGION_UI_INFERENCE_LOG", "/root/autodl-tmp/logs/legion_ui_inference.log")),
            max_upload_bytes=int(os.getenv("LEGION_UI_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))),
            max_upload_files=int(os.getenv("LEGION_UI_MAX_UPLOAD_FILES", "20")),
            max_image_pixels=int(os.getenv("LEGION_UI_MAX_IMAGE_PIXELS", "50000000")),
            infer_mode=os.getenv("LEGION_INFER_MODE", "classification"),
            classifier_script=Path(os.getenv("LEGION_CLASSIFIER_SCRIPT", str(legion_root / "scripts" / "cls" / "classify_directory.py"))),
            classifier_model=Path(os.getenv("LEGION_CLASSIFIER_MODEL", "/root/autodl-tmp/models/clip-vit-large-patch14-336")),
            classifier_checkpoint=Path(os.getenv("LEGION_CLASSIFIER_CHECKPOINT", str(legion_root / "training_runs" / "clip_head_progan_full_seed20261107" / "latest_head.pt"))),
            classifier_low_threshold=float(os.environ["LEGION_CLASSIFIER_LOW_THRESHOLD"]) if os.getenv("LEGION_CLASSIFIER_LOW_THRESHOLD") else None,
            classifier_high_threshold=float(os.getenv("LEGION_CLASSIFIER_HIGH_THRESHOLD", "0.9")),
            localization_model=Path(os.getenv("LEGION_LOCALIZATION_MODEL", "/root/autodl-tmp/models/legion_LE")),
        )


def default_gpu_checker() -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False, "当前实例未检测到可用 GPU"
    output = proc.stdout.strip()
    normalized = output.lower()
    if proc.returncode == 0 and output and "no devices" not in normalized:
        return True, output.splitlines()[0]
    return False, "当前实例未检测到可用 GPU"


def safe_filename(filename: Optional[str]) -> str:
    if not filename or filename in {".", ".."}:
        raise HTTPException(400, "文件名为空或非法")
    if "/" in filename or "\\" in filename or Path(filename).name != filename:
        raise HTTPException(400, "文件名包含非法路径")
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"不支持的图片格式：{filename}")
    return filename


def create_app(
    settings: Optional[Settings] = None,
    gpu_checker: Callable[[], tuple[bool, str]] = default_gpu_checker,
) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.input_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.inference_log.parent.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title="LEGION 图像检测 UI",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    application.state.settings = settings
    application.state.operation_lock = threading.RLock()
    application.state.infer_lock = threading.Lock()
    application.state.infer_state = {"status": "idle", "message": "", "log": ""}

    def list_images() -> list[str]:
        return [
            path.name
            for path in sorted(settings.input_dir.iterdir())
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
        ]

    def inference_health() -> dict:
        gpu_ok, gpu_message = gpu_checker()
        missing = []
        if settings.infer_mode in {"classification", "tiled"}:
            if not settings.classifier_script or not settings.classifier_script.is_file():
                missing.append("分类脚本不存在")
            if not settings.classifier_model or not settings.classifier_model.is_dir():
                missing.append("CLIP 模型不存在")
            if not settings.classifier_checkpoint or not settings.classifier_checkpoint.is_file():
                missing.append("分类权重不存在")
        if settings.infer_mode in {"localization", "tiled"}:
            if not settings.infer_script.is_file():
                missing.append("定位脚本不存在")
            if not settings.localization_model.is_dir():
                missing.append("LEGION 定位权重不存在")
        if settings.infer_mode not in {"classification", "localization", "tiled"}:
            missing.append("推理模式非法")
        if not settings.legion_env.is_dir():
            missing.append("LEGION Conda 环境不存在")
        available = gpu_ok and not missing
        reason = "可执行推理" if available else "；".join(([gpu_message] if not gpu_ok else []) + missing)
        return {
            "ok": True,
            "gpu_available": gpu_ok,
            "inference_available": available,
            "mode": settings.infer_mode,
            "message": reason,
        }

    def append_inference_log(output: str) -> None:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with settings.inference_log.open("a", encoding="utf-8") as stream:
            stream.write(f"\n===== {timestamp} =====\n{output}\n")

    def run_inference() -> None:
        command = [
            "/root/miniconda3/bin/conda",
            "run",
            "-p",
            str(settings.legion_env),
            "--no-capture-output",
        ]
        if settings.infer_mode in {"classification", "tiled"}:
            command += [
                "python", str(settings.classifier_script),
                "--input-dir", str(settings.input_dir),
                "--output-dir", str(settings.output_dir),
                "--model-path", str(settings.classifier_model),
                "--checkpoint", str(settings.classifier_checkpoint),
                "--high-threshold", str(settings.classifier_high_threshold),
            ]
            if settings.classifier_low_threshold is not None:
                command += ["--threshold", str(settings.classifier_low_threshold)]
        else:
            command += ["bash", str(settings.infer_script)]
        try:
            proc = subprocess.run(
                command,
                cwd=settings.legion_root,
                capture_output=True,
                text=True,
                check=False,
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            if proc.returncode == 0 and settings.infer_mode == "tiled":
                tiled_command = [
                    "/root/miniconda3/bin/conda", "run", "-p", str(settings.legion_env),
                    "--no-capture-output", "bash", str(settings.infer_script), "--tiled",
                ]
                tiled_env = os.environ.copy()
                tiled_env.update(LEGION_INPUT_DIR=str(settings.input_dir), LEGION_OUTPUT_DIR=str(settings.output_dir), LEGION_LOCALIZATION_MODEL=str(settings.localization_model))
                tiled_proc = subprocess.run(
                    tiled_command, cwd=settings.legion_root, env=tiled_env,
                    capture_output=True, text=True, check=False,
                )
                output += "\n===== tiled localization =====\n" + (tiled_proc.stdout or "") + (tiled_proc.stderr or "")
                proc = tiled_proc
            append_inference_log(output)
            with application.state.infer_lock:
                if proc.returncode == 0:
                    application.state.infer_state.update(status="done", message="推理完成", log=output[-4000:])
                else:
                    application.state.infer_state.update(
                        status="failed",
                        message=f"推理失败，退出码 {proc.returncode}",
                        log=output[-4000:],
                    )
        except Exception as exc:
            message = f"执行异常：{exc}"
            append_inference_log(message)
            with application.state.infer_lock:
                application.state.infer_state.update(status="failed", message=message, log=message)

    def output_directory(filename: str) -> Optional[Path]:
        direct = settings.output_dir / filename
        stem = settings.output_dir / Path(filename).stem
        if direct.is_dir():
            return direct
        if stem.is_dir():
            return stem
        return None

    def artifact_coverage(mask_path: Path) -> tuple[Optional[float], str]:
        if not mask_path.is_file():
            return None, "missing"
        try:
            with Image.open(mask_path) as image:
                gray = image.convert("L")
                pixels = list(gray.getdata())
            if not pixels:
                return None, "invalid"
            white_ratio = sum(value >= 128 for value in pixels) / len(pixels)
            return round(white_ratio * 100, 1), "localized" if white_ratio > 0 else "empty"
        except (OSError, UnidentifiedImageError):
            return None, "invalid"

    def explanation_text(json_path: Path, image_path: Path) -> str:
        if not json_path.is_file():
            return ""
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return ""
        if not isinstance(data, dict):
            return str(data)
        if str(image_path) in data:
            return str(data[str(image_path)])
        for key, value in data.items():
            if Path(key).name == image_path.name:
                return str(value)
        return str(next(iter(data.values()), ""))

    @application.get("/api/health")
    def api_health():
        return inference_health()

    @application.get("/api/images")
    def api_images():
        return {"images": list_images()}

    @application.post("/api/upload")
    async def api_upload(files: list[UploadFile] = File(...)):
        if not files or len(files) > settings.max_upload_files:
            raise HTTPException(400, f"每次最多上传 {settings.max_upload_files} 张图片")

        with application.state.operation_lock:
            with application.state.infer_lock:
                if application.state.infer_state["status"] == "running":
                    raise HTTPException(409, "推理进行中，暂不能上传")

            names = [safe_filename(item.filename) for item in files]
            if len(names) != len(set(names)):
                raise HTTPException(409, "同一批次中存在重名文件")
            duplicates = [name for name in names if (settings.input_dir / name).exists()]
            if duplicates:
                raise HTTPException(409, f"文件已存在：{duplicates[0]}")

            staged: list[tuple[Path, Path]] = []
            try:
                for upload, name in zip(files, names):
                    suffix = Path(name).suffix.lower()
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=settings.input_dir,
                        prefix=".upload-",
                        suffix=suffix,
                        delete=False,
                    ) as stream:
                        temp_path = Path(stream.name)
                        size = 0
                        while chunk := await upload.read(1024 * 1024):
                            size += len(chunk)
                            if size > settings.max_upload_bytes:
                                raise HTTPException(413, f"文件超过 20MiB：{name}")
                            stream.write(chunk)

                    try:
                        with Image.open(temp_path) as image:
                            if image.format not in ALLOWED_FORMATS:
                                raise HTTPException(400, f"文件内容不是受支持的图片：{name}")
                            width, height = image.size
                            if width * height > settings.max_image_pixels:
                                raise HTTPException(413, f"图片像素超过限制：{name}")
                            image.verify()
                    except (UnidentifiedImageError, OSError):
                        raise HTTPException(400, f"无法解析图片：{name}")
                    staged.append((temp_path, settings.input_dir / name))

                for temp_path, destination in staged:
                    os.replace(temp_path, destination)
                return {"saved": names, "images": list_images()}
            finally:
                for temp_path, _ in staged:
                    temp_path.unlink(missing_ok=True)
                for temp_path in settings.input_dir.glob(".upload-*"):
                    temp_path.unlink(missing_ok=True)

    @application.delete("/api/images/{filename}")
    def api_delete_image(filename: str):
        name = safe_filename(filename)
        with application.state.operation_lock:
            with application.state.infer_lock:
                if application.state.infer_state["status"] == "running":
                    raise HTTPException(409, "推理进行中，暂不能删除")
            target = settings.input_dir / name
            if not target.is_file():
                raise HTTPException(404, "文件不存在")
            target.unlink()
            return {"ok": True, "images": list_images()}

    @application.post("/api/infer", status_code=202)
    def api_infer():
        with application.state.operation_lock:
            with application.state.infer_lock:
                if application.state.infer_state["status"] == "running":
                    raise HTTPException(409, "推理正在进行中")
                health = inference_health()
                if not health["inference_available"]:
                    raise HTTPException(503, health["message"])
                if not list_images():
                    raise HTTPException(400, "没有待推理图片")
                application.state.infer_state.update(status="running", message="推理中…", log="")
            threading.Thread(target=run_inference, daemon=True).start()
        return {"ok": True, "message": "已开始推理"}

    @application.get("/api/infer/status")
    def api_infer_status():
        with application.state.infer_lock:
            state = dict(application.state.infer_state)
        state["inference_available"] = inference_health()["inference_available"]
        return state

    @application.get("/api/results")
    def api_results():
        results = []
        for name in list_images():
            image_path = settings.input_dir / name
            result_dir = output_directory(name)
            if result_dir is None:
                continue
            mask_path = result_dir / "mask.png"
            json_path = result_dir / "explanation.json"
            classification_path = result_dir / "classification.json"
            if mask_path.is_file() and mask_path.stat().st_mtime < image_path.stat().st_mtime:
                mask_path = result_dir / ".stale-mask"
            if json_path.is_file() and json_path.stat().st_mtime < image_path.stat().st_mtime:
                json_path = result_dir / ".stale-explanation"
            result_files = [path for path in (mask_path, json_path, classification_path) if path.is_file()]
            if not result_files or max(path.stat().st_mtime for path in result_files) < image_path.stat().st_mtime:
                continue
            coverage, mask_status = artifact_coverage(mask_path)
            classification = None
            if classification_path.is_file() and classification_path.stat().st_mtime >= image_path.stat().st_mtime:
                try:
                    candidate = json.loads(classification_path.read_text(encoding="utf-8"))
                    if candidate.get("filename") == name and candidate.get("label") in {"real", "synthetic", "uncertain"}:
                        classification = candidate
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            encoded_name = quote(name)
            results.append(
                {
                    "filename": name,
                    "original_url": f"/data/original/{encoded_name}",
                    "mask_url": f"/data/mask/{encoded_name}" if mask_path.is_file() else None,
                    "explanation": explanation_text(json_path, image_path),
                    "artifact_coverage": coverage,
                    "mask_status": mask_status,
                    "has_mask": mask_path.is_file(),
                    "classification": classification,
                }
            )
        return {"results": results}

    @application.get("/data/original/{filename}")
    def serve_original(filename: str):
        path = settings.input_dir / safe_filename(filename)
        if not path.is_file():
            raise HTTPException(404, "文件不存在")
        return FileResponse(path)

    @application.get("/data/mask/{filename}")
    def serve_mask(filename: str):
        name = safe_filename(filename)
        result_dir = output_directory(name)
        path = result_dir / "mask.png" if result_dir else None
        if path is None or not path.is_file():
            raise HTTPException(404, "mask 不存在")
        return FileResponse(path)

    application.mount("/", StaticFiles(directory=str(settings.static_dir), html=True), name="static")
    return application


app = create_app()
