import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import onnxruntime as ort
import requests

from paths import app_dir

BASE_DIR = app_dir()
MODELS_DIR = BASE_DIR / "models"
RVM_MODEL_NAME = "rvm_mobilenetv3_fp32.onnx"
RVM_MODEL_PATH = MODELS_DIR / RVM_MODEL_NAME
RVM_MODEL_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_mobilenetv3_fp32.onnx"
)
RVM_RESNET_NAME = "rvm_resnet50_fp32.onnx"
RVM_RESNET_PATH = MODELS_DIR / RVM_RESNET_NAME
RVM_RESNET_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_resnet50_fp32.onnx"
)

REMBG_MODES = {
    "birefnet-general-lite": "BiRefNet Lite (Hair, Fur, People & Products)",
    "birefnet-portrait": "BiRefNet Portrait (Studio Sharp, Slower)",
    "bria-rmbg": "BRIA RMBG (Very Clean Edges)",
    "isnet-general-use": "ISNet General (Fast Products & Animals)",
    "silueta": "Silueta (Crisp & Light)",
    "u2net": "U2Net (Classic Silhouette)",
}


def get_ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def ensure_rvm_model(
    variant: str = "mobilenetv3",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if variant == "resnet50":
        path, url, label = RVM_RESNET_PATH, RVM_RESNET_URL, "RVM ResNet50 (~108 MB)"
    else:
        path, url, label = RVM_MODEL_PATH, RVM_MODEL_URL, "RVM MobileNetV3 (~15 MB)"
    if path.exists() and path.stat().st_size > 10_000_000:
        return path
    if progress_cb:
        progress_cb(f"Downloading {label}...")
    tmp = path.with_suffix(".onnx.part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    tmp.replace(path)
    return path


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return (0, 255, 0)
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    return (b, g, r)


def has_audio_stream(ffmpeg_exe: str, video_path: str) -> bool:
    """Detect whether the input video has an audio track using ffmpeg -i."""
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-i", video_path, "-hide_banner"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return "Audio:" in (proc.stderr or "")
    except Exception:
        return False


def refine_alpha(alpha: np.ndarray, edge_refine: float = 0.0) -> np.ndarray:
    """Gently smooth and clean alpha edges while preserving hair/head detail."""
    if edge_refine <= 0:
        return alpha
    strength = float(np.clip(edge_refine, 0.0, 1.0))
    # Remove only faint background haze while leaving mid/soft hair edges intact
    low = 0.015 * strength
    high = 1.0 - 0.04 * strength
    out = np.clip((alpha - low) / max(high - low, 1e-4), 0.0, 1.0)
    # Anti-alias / smooth jagged mask contours cleanly
    if strength >= 0.15:
        sigma = 0.4 + 0.8 * strength
        k = 3 if strength < 0.65 else 5
        out = cv2.GaussianBlur(out, (k, k), sigma)
    return out


def apply_chroma_key(
    bgr_u8: np.ndarray,
    key_hex: str = "#00ff00",
    similarity: float = 0.35,
    smoothness: float = 0.15,
    spill: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast chroma key in YCrCb space with optional color spill suppression."""
    kb, kg, kr = hex_to_bgr(key_hex)
    key_px = np.uint8([[[kb, kg, kr]]])
    key_ycrcb = cv2.cvtColor(key_px, cv2.COLOR_BGR2YCrCb)[0, 0].astype(np.float32)

    img_ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    # Measure chroma distance (Cr, Cb) so shadows on the green screen still key cleanly
    d_cr = img_ycrcb[:, :, 1] - key_ycrcb[1]
    d_cb = img_ycrcb[:, :, 2] - key_ycrcb[2]
    dist = np.sqrt(d_cr * d_cr + d_cb * d_cb) / 255.0

    sim = float(np.clip(similarity, 0.05, 0.85)) * 0.65
    sm = max(float(np.clip(smoothness, 0.01, 0.6)) * 0.45, 0.01)
    alpha = np.clip((dist - sim) / sm, 0.0, 1.0).astype(np.float32)

    fgr = bgr_u8.astype(np.float32) / 255.0
    spill_amt = float(np.clip(spill, 0.0, 1.0))
    if spill_amt > 0:
        b, g, r = fgr[:, :, 0], fgr[:, :, 1], fgr[:, :, 2]
        if kg >= kr and kg >= kb:
            # Green spill suppression
            avg_rb = 0.5 * (r + b)
            excess = np.maximum(g - avg_rb, 0.0)
            g = g - excess * spill_amt
        elif kb >= kr and kb >= kg:
            # Blue spill suppression
            avg_rg = 0.5 * (r + g)
            excess = np.maximum(b - avg_rg, 0.0)
            b = b - excess * spill_amt
        fgr = np.stack([b, g, r], axis=-1)

    return np.clip(fgr, 0.0, 1.0), alpha


class RVMEngine:
    """Temporally consistent human video matting using Robust Video Matting ONNX."""

    def __init__(self, model_path: Path):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Use available CPU threads efficiently
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.rec = [np.zeros([1, 1, 1, 1], dtype=np.float32) for _ in range(4)]

    def reset(self):
        self.rec = [np.zeros([1, 1, 1, 1], dtype=np.float32) for _ in range(4)]

    def infer(self, rgb_u8: np.ndarray, downsample_ratio: float) -> tuple[np.ndarray, np.ndarray]:
        src = rgb_u8.astype(np.float32) / 255.0
        src = np.transpose(src, (2, 0, 1))[None, ...]  # (1, 3, H, W)
        ratio = np.array([downsample_ratio], dtype=np.float32)
        fgr, pha, *self.rec = self.session.run(
            None,
            {
                "src": src,
                "r1i": self.rec[0],
                "r2i": self.rec[1],
                "r3i": self.rec[2],
                "r4i": self.rec[3],
                "downsample_ratio": ratio,
            },
        )
        fgr_rgb = np.clip(np.transpose(fgr[0], (1, 2, 0)), 0.0, 1.0)
        alpha = np.clip(pha[0, 0], 0.0, 1.0)
        return fgr_rgb, alpha


_REMBG_SESSIONS: dict = {}
_REMBG_LOCK = threading.Lock()


def get_rembg_session(model_name: str):
    from rembg import new_session

    with _REMBG_LOCK:
        if model_name not in _REMBG_SESSIONS:
            _REMBG_SESSIONS[model_name] = new_session(
                model_name,
                providers=["CPUExecutionProvider"],
            )
        return _REMBG_SESSIONS[model_name]


def infer_rembg_alpha(session, bgr_u8: np.ndarray) -> np.ndarray:
    """Return float32 alpha in [0, 1] for a BGR uint8 frame."""
    from rembg import remove

    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    mask = remove(rgb, session=session, only_mask=True)
    alpha = np.asarray(mask, dtype=np.float32) / 255.0
    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]
    return np.clip(alpha, 0.0, 1.0)


def build_ffmpeg_cmd(
    ffmpeg_exe: str,
    width: int,
    height: int,
    fps: float,
    input_video: str,
    output_path: str,
    output_format: str,
    include_audio: bool,
) -> list[str]:
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-pix_fmt",
        "bgra" if output_format in ("mov", "webm") else "bgr24",
        "-i",
        "-",
    ]
    if include_audio:
        cmd.extend(["-i", input_video, "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        cmd.extend(["-map", "0:v:0"])

    if output_format == "mov":
        # Apple ProRes 4444 with 10-bit YUVA transparency (works in Premiere, Resolve, AE, FCP)
        cmd.extend(
            [
                "-c:v",
                "prores_ks",
                "-profile:v",
                "4444",
                "-pix_fmt",
                "yuva444p10le",
                "-alpha_bits",
                "16",
                "-vendor",
                "apl0",
            ]
        )
        if include_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    elif output_format == "webm":
        # VP9 WebM with true alpha transparency (small files, native in browsers, OBS, Discord)
        cmd.extend(
            [
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-auto-alt-ref",
                "0",
                "-b:v",
                "0",
                "-crf",
                "28",
                "-deadline",
                "good",
                "-cpu-used",
                "2",
                "-row-mt",
                "1",
            ]
        )
        if include_audio:
            cmd.extend(["-c:a", "libopus", "-b:a", "128k"])
    else:
        # High-quality H.264 MP4
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )
        if include_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])

    cmd.append(output_path)
    return cmd


def process_video(
    input_path: str,
    output_path: str,
    preview_png_path: Optional[str] = None,
    mode: str = "people",
    output_format: str = "mov",
    bg_type: str = "color",
    bg_color: str = "#00ff00",
    blur_strength: int = 35,
    quality: str = "balanced",
    smoothing: float = 0.25,
    edge_refine: float = 0.2,
    anti_glitch: bool = True,
    chroma_color: str = "#00ff00",
    chroma_similarity: float = 0.35,
    chroma_smoothness: float = 0.15,
    chroma_spill: float = 0.5,
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """
    Process a video and export either:
      - transparent .mov (ProRes 4444 with alpha)
      - transparent .webm (VP9 with alpha)
      - solid/green-screen/blurred .mp4 (H.264)
    """
    output_format = output_format.lower().lstrip(".")
    if output_format not in ("mov", "webm", "mp4"):
        raise ValueError(f"Unsupported output format: {output_format}")

    ffmpeg_exe = get_ffmpeg_exe()

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Ensure even dimensions for yuv420p MP4 / yuva420p WebM
    out_w = width - (width % 2) if output_format in ("mp4", "webm") else width
    out_h = height - (height % 2) if output_format in ("mp4", "webm") else height

    is_chroma = mode == "chroma"
    if progress_cb:
        progress_cb(
            {
                "status": "loading_model",
                "message": "Preparing Chroma Key..." if is_chroma else "Loading AI model...",
            }
        )

    rvm_engine = None
    rembg_session = None
    downsample_ratio = 0.5

    if is_chroma:
        pass
    elif mode in ("people", "people_hq"):
        variant = "resnet50" if mode == "people_hq" else "mobilenetv3"
        model_path = ensure_rvm_model(
            variant=variant,
            progress_cb=lambda msg: progress_cb({"status": "loading_model", "message": msg})
            if progress_cb
            else None,
        )
        rvm_engine = RVMEngine(model_path)
        max_dim = max(out_w, out_h, 1)
        if quality == "fast":
            downsample_ratio = max(0.25, min(480.0 / max_dim, 0.6))
        elif quality == "high":
            downsample_ratio = max(0.45, min(1024.0 / max_dim, 1.0))
        else:
            downsample_ratio = max(0.35, min(640.0 / max_dim, 0.85))
    else:
        rembg_model = mode if mode in REMBG_MODES else "isnet-general-use"
        rembg_session = get_rembg_session(rembg_model)

    include_audio = has_audio_stream(ffmpeg_exe, input_path)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = build_ffmpeg_cmd(
        ffmpeg_exe=ffmpeg_exe,
        width=out_w,
        height=out_h,
        fps=fps,
        input_video=input_path,
        output_path=output_path,
        output_format=output_format,
        include_audio=include_audio,
    )

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stderr_chunks: list[bytes] = []

    def _drain_stderr():
        if proc.stderr:
            for chunk in iter(lambda: proc.stderr.read(4096), b""):
                stderr_chunks.append(chunk)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    bg_bgr = np.array(hex_to_bgr(bg_color), dtype=np.float32).reshape(1, 1, 3)
    blur_k = max(3, int(blur_strength) | 1)
    prev_alpha: Optional[np.ndarray] = None
    alpha_buf: list[np.ndarray] = []
    frame_buf: list[np.ndarray] = []
    use_median = anti_glitch and rvm_engine is None and not is_chroma

    frame_idx = 0
    start_time = time.time()
    saved_preview = False
    smooth_val = float(np.clip(smoothing, 0.0, 0.8))
    pipe_closed = False

    def _emit_frame(out_bgr: np.ndarray, out_fgr: np.ndarray, out_alpha: np.ndarray):
        nonlocal frame_idx, saved_preview, pipe_closed
        out_alpha = refine_alpha(out_alpha, edge_refine)

        if output_format in ("mov", "webm"):
            bgra = np.empty((out_h, out_w, 4), dtype=np.uint8)
            bgra[:, :, :3] = np.clip(out_fgr * 255.0, 0, 255).astype(np.uint8)
            bgra[:, :, 3] = np.clip(out_alpha * 255.0, 0, 255).astype(np.uint8)
            if proc.stdin and not pipe_closed:
                try:
                    proc.stdin.write(bgra.tobytes())
                except (BrokenPipeError, OSError):
                    pipe_closed = True
                    return False
            if preview_png_path and not saved_preview and frame_idx >= min(5, max(0, total_frames - 1)):
                cv2.imwrite(preview_png_path, bgra)
                saved_preview = True
        else:
            a3 = out_alpha[:, :, None]
            if bg_type == "blur":
                bg_layer = cv2.GaussianBlur(out_bgr, (blur_k, blur_k), 0).astype(np.float32) / 255.0
            else:
                bg_layer = bg_bgr / 255.0
            comp = out_fgr * a3 + bg_layer * (1.0 - a3)
            comp_u8 = np.clip(comp * 255.0, 0, 255).astype(np.uint8)
            if proc.stdin and not pipe_closed:
                try:
                    proc.stdin.write(comp_u8.tobytes())
                except (BrokenPipeError, OSError):
                    pipe_closed = True
                    return False
            if preview_png_path and not saved_preview and frame_idx >= min(5, max(0, total_frames - 1)):
                cv2.imwrite(preview_png_path, comp_u8)
                saved_preview = True

        frame_idx += 1
        if progress_cb:
            elapsed = max(time.time() - start_time, 1e-3)
            cur_fps = frame_idx / elapsed
            pct = (frame_idx / total_frames * 100.0) if total_frames > 0 else 0.0
            eta = (
                (total_frames - frame_idx) / cur_fps
                if total_frames > 0 and cur_fps > 0
                else None
            )
            progress_cb(
                {
                    "status": "processing",
                    "frame": frame_idx,
                    "total_frames": total_frames,
                    "progress": round(min(pct, 99.5), 1),
                    "fps": round(cur_fps, 2),
                    "eta": round(eta, 1) if eta is not None else None,
                    "message": f"Processing frame {frame_idx} of {total_frames or '?'}",
                }
            )
        return True

    try:
        while True:
            if cancel_event and cancel_event.is_set():
                proc.kill()
                cap.release()
                if os.path.exists(output_path):
                    os.remove(output_path)
                raise RuntimeError("Cancelled by user.")

            ret, bgr = cap.read()
            if not ret:
                break

            if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
                bgr = bgr[:out_h, :out_w]

            if is_chroma:
                fgr_bgr, alpha = apply_chroma_key(
                    bgr,
                    key_hex=chroma_color,
                    similarity=chroma_similarity,
                    smoothness=chroma_smoothness,
                    spill=chroma_spill,
                )
                if not _emit_frame(bgr, fgr_bgr, alpha):
                    break
            elif rvm_engine is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                fgr_rgb, alpha = rvm_engine.infer(rgb, downsample_ratio)
                fgr_bgr = fgr_rgb[:, :, ::-1]
                if not _emit_frame(bgr, fgr_bgr, alpha):
                    break
            else:
                alpha = infer_rembg_alpha(rembg_session, bgr)
                if use_median:
                    alpha_buf.append(alpha)
                    frame_buf.append(bgr)
                    if len(alpha_buf) == 3:
                        # 3-frame temporal median removes single-frame dropout glitches
                        med = np.median(np.stack(alpha_buf, axis=0), axis=0).astype(np.float32)
                        cur_alpha = med
                        if prev_alpha is not None and smooth_val > 0:
                            diff = np.abs(cur_alpha - prev_alpha)
                            weight = smooth_val * np.clip(1.0 - diff * 3.0, 0.0, 1.0)
                            cur_alpha = cur_alpha * (1.0 - weight) + prev_alpha * weight
                        prev_alpha = cur_alpha.copy()
                        mid_bgr = frame_buf[1]
                        if not _emit_frame(mid_bgr, mid_bgr.astype(np.float32) / 255.0, cur_alpha):
                            break
                        alpha_buf.pop(0)
                        frame_buf.pop(0)
                else:
                    if prev_alpha is not None and smooth_val > 0:
                        diff = np.abs(alpha - prev_alpha)
                        weight = smooth_val * np.clip(1.0 - diff * 3.0, 0.0, 1.0)
                        alpha = alpha * (1.0 - weight) + prev_alpha * weight
                    prev_alpha = alpha.copy()
                    if not _emit_frame(bgr, bgr.astype(np.float32) / 255.0, alpha):
                        break

        # Flush remaining buffered frames for 3-frame median mode
        if use_median and not pipe_closed and alpha_buf:
            for i in range(len(alpha_buf)):
                if not _emit_frame(frame_buf[i], frame_buf[i].astype(np.float32) / 255.0, alpha_buf[i]):
                    break

        if proc.stdin and not pipe_closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        retcode = proc.wait()
        stderr_thread.join(timeout=5)
        stderr_out = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        if retcode != 0:
            raise RuntimeError(f"FFmpeg encoding failed (code {retcode}): {stderr_out}")

    finally:
        cap.release()
        if proc.poll() is None:
            proc.kill()

    elapsed_total = time.time() - start_time
    out_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    return {
        "frames": frame_idx,
        "width": out_w,
        "height": out_h,
        "fps": round(fps, 3),
        "elapsed": round(elapsed_total, 2),
        "output_size": out_size,
        "has_audio": include_audio,
    }
