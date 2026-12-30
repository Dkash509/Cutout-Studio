import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from paths import app_dir, resource_dir
from processor import REMBG_MODES, RVM_MODEL_PATH, RVM_RESNET_PATH, get_ffmpeg_exe, process_video

BASE_DIR = app_dir()
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
STATIC_DIR = resource_dir() / "static"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Local Video Background Remover")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: dict[str, dict] = {}
CANCEL_EVENTS: dict[str, threading.Event] = {}
JOBS_LOCK = threading.Lock()


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    return FileResponse(str(html_path))


@app.get("/api/status")
def status():
    ffmpeg_ok = False
    try:
        ff = get_ffmpeg_exe()
        ffmpeg_ok = bool(ff)
    except Exception:
        ff = None
    return {
        "ready": True,
        "ffmpeg": ffmpeg_ok,
        "ffmpeg_path": ff,
        "rvm_downloaded": RVM_MODEL_PATH.exists(),
        "rvm_hq_downloaded": RVM_RESNET_PATH.exists(),
        "modes": [
            {"id": "chroma", "label": "Chroma Key (Green / Blue Screen)"},
            {"id": "people_hq", "label": "RVM ResNet50 (Video Matting HQ)"},
            {"id": "people", "label": "RVM MobileNetV3 (Fastest on CPU)"},
            *[
                {"id": k, "label": v}
                for k, v in REMBG_MODES.items()
            ],
        ],
    }


def _run_job(
    job_id: str,
    input_path: str,
    output_path: str,
    preview_png: str,
    params: dict,
):
    cancel_ev = CANCEL_EVENTS[job_id]

    def on_progress(info: dict):
        with JOBS_LOCK:
            JOBS[job_id].update(info)

    try:
        stats = process_video(
            input_path=input_path,
            output_path=output_path,
            preview_png_path=preview_png,
            cancel_event=cancel_ev,
            progress_cb=on_progress,
            **params,
        )
        with JOBS_LOCK:
            JOBS[job_id].update(
                {
                    "status": "done",
                    "progress": 100.0,
                    "message": "Done!",
                    "stats": stats,
                    "finished_at": time.time(),
                }
            )
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id].update(
                {
                    "status": "cancelled" if cancel_ev.is_set() else "error",
                    "message": str(exc),
                    "error": str(exc),
                }
            )
    finally:
        # Remove uploaded temp input to save disk space
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except OSError:
            pass


@app.post("/api/process")
async def start_process(
    file: UploadFile = File(...),
    mode: str = Form("people"),
    output_format: str = Form("mov"),
    bg_type: str = Form("color"),
    bg_color: str = Form("#00ff00"),
    blur_strength: int = Form(35),
    quality: str = Form("balanced"),
    smoothing: float = Form(0.25),
    edge_refine: float = Form(0.2),
    anti_glitch: bool = Form(True),
    chroma_color: str = Form("#00ff00"),
    chroma_similarity: float = Form(0.35),
    chroma_smoothness: float = Form(0.15),
    chroma_spill: float = Form(0.5),
):
    ext_in = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    out_fmt = output_format.lower().lstrip(".")
    if out_fmt not in ("mov", "webm", "mp4"):
        raise HTTPException(status_code=400, detail="output_format must be 'mov', 'webm', or 'mp4'")

    job_id = uuid.uuid4().hex[:10]
    stem = Path(file.filename or "video").stem
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:48] or "video"

    input_path = str(UPLOAD_DIR / f"{job_id}{ext_in}")
    output_filename = f"{safe_stem}_nobg_{job_id}.{out_fmt}"
    output_path = str(OUTPUT_DIR / output_filename)
    preview_png = str(OUTPUT_DIR / f"{job_id}_preview.png")

    with open(input_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Starting...",
            "filename": file.filename,
            "output_filename": output_filename,
            "output_format": out_fmt,
            "mode": mode,
            "frame": 0,
            "total_frames": 0,
            "fps": 0.0,
            "eta": None,
            "created_at": time.time(),
        }
        CANCEL_EVENTS[job_id] = threading.Event()

    params = {
        "mode": mode,
        "output_format": out_fmt,
        "bg_type": bg_type,
        "bg_color": bg_color,
        "blur_strength": blur_strength,
        "quality": quality,
        "smoothing": smoothing,
        "edge_refine": edge_refine,
        "anti_glitch": anti_glitch,
        "chroma_color": chroma_color,
        "chroma_similarity": chroma_similarity,
        "chroma_smoothness": chroma_smoothness,
        "chroma_spill": chroma_spill,
    }
    t = threading.Thread(
        target=_run_job,
        args=(job_id, input_path, output_path, preview_png, params),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    ev = CANCEL_EVENTS.get(job_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Job not found")
    ev.set()
    return {"ok": True}


@app.get("/api/preview-image/{job_id}")
def preview_image(job_id: str):
    preview_png = OUTPUT_DIR / f"{job_id}_preview.png"
    if not preview_png.exists():
        raise HTTPException(status_code=404, detail="Preview not ready")
    return FileResponse(str(preview_png), media_type="image/png")


def _media_type(fmt: str) -> str:
    if fmt == "mp4":
        return "video/mp4"
    if fmt == "webm":
        return "video/webm"
    return "video/quicktime"


@app.get("/api/video/{job_id}")
def stream_video(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Output not ready")
    path = OUTPUT_DIR / job["output_filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file missing")
    return FileResponse(str(path), media_type=_media_type(job["output_format"]))


@app.get("/api/download/{job_id}")
def download(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Output not ready")
    path = OUTPUT_DIR / job["output_filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file missing")
    return FileResponse(
        str(path),
        media_type=_media_type(job["output_format"]),
        filename=job["output_filename"],
    )
