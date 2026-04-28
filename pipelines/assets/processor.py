"""
FitPic — Pipeline 4: Asset Processor
──────────────────────────────────────
FFmpeg-powered media transcoder. Accepts a source URL + bounding box and
produces:
  • Video → 2-second WebM (VP9) seamless crop, base64-encoded
  • Image → AVIF macro-crop at maximum fidelity, base64-encoded

GPU  : None (CPU-only — FFmpeg handles everything)
POST : { source_url, bbox: [x1, y1, x2, y2], media_type: "video"|"image" }
OUT  : { media_b64, format, width, height, duration? }
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import tempfile
import urllib.request

import modal

# ── Image ──────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install([
        "ffmpeg",
        "libavif-dev",
        "libavif-gdk-pixbuf",
        "libgl1",
    ])
    .pip_install([
        "Pillow>=10.4.0",
        "pillow-avif-plugin>=1.4.6",
        "numpy>=1.26.0",
        "requests>=2.31.0",
        "fastapi[standard]>=0.115.0",
    ])
)

# ── App ────────────────────────────────────────────────────────────────────
app = modal.App("fitpic-assets-processor")


# ── Processor ─────────────────────────────────────────────────────────────
@app.cls(
    image=image,
    timeout=180,
    scaledown_window=60,
    cpu=4.0,
    memory=4096,
)
class AssetProcessor:

    @staticmethod
    def _fetch(url: str, dest: str):
        urllib.request.urlretrieve(url, dest)

    # ── Video ──────────────────────────────────────────────────────────────
    @staticmethod
    def _process_video(src: str, bbox: list[int]) -> dict:
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        out = src.replace(os.path.splitext(src)[1], "_out.webm")

        # Probe duration
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                src,
            ],
            capture_output=True, text=True, check=True,
        )
        total_dur = float(probe.stdout.strip() or "0")
        start = max(0.0, (total_dur - 2.0) / 2)  # centre-cut

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", src,
                "-t", "2",
                "-vf", f"crop={w}:{h}:{x1}:{y1},scale=iw:ih:flags=lanczos",
                "-c:v", "libvpx-vp9",
                "-b:v", "0",
                "-crf", "20",
                "-deadline", "good",
                "-cpu-used", "4",
                "-an",          # no audio
                out,
            ],
            check=True,
        )

        with open(out, "rb") as f:
            media_b64 = base64.b64encode(f.read()).decode()

        return {
            "media_b64": media_b64,
            "format":    "webm",
            "width":     w,
            "height":    h,
            "duration":  2.0,
        }

    # ── Image ──────────────────────────────────────────────────────────────
    @staticmethod
    def _process_image(src: str, bbox: list[int]) -> dict:
        import pillow_avif  # noqa: F401 — registers AVIF codec with Pillow
        from PIL import Image

        x1, y1, x2, y2 = bbox
        pil = Image.open(src).convert("RGB")
        cropped = pil.crop((x1, y1, x2, y2))

        buf = io.BytesIO()
        # AVIF at quality 85 — perceptually lossless at 2–3× smaller than JPEG
        cropped.save(buf, format="AVIF", quality=85)
        media_b64 = base64.b64encode(buf.getvalue()).decode()

        return {
            "media_b64": media_b64,
            "format":    "avif",
            "width":     cropped.width,
            "height":    cropped.height,
        }

    @modal.method()
    def process(self, source_url: str, bbox: list[int], media_type: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            ext  = os.path.splitext(source_url.split("?")[0])[-1] or ".tmp"
            src  = os.path.join(tmp, f"source{ext}")
            self._fetch(source_url, src)

            if media_type == "video":
                return self._process_video(src, bbox)
            else:
                return self._process_image(src, bbox)


# ── Web endpoint ───────────────────────────────────────────────────────────
from pydantic import BaseModel


class ProcessPayload(BaseModel):
    source_url: str
    bbox: list[int]                 # [x1, y1, x2, y2] — pixel coords
    media_type: str = "image"       # "image" | "video"


@app.function(image=image, timeout=180)
@modal.web_endpoint(method="POST")
def process_asset(payload: ProcessPayload) -> dict:
    """
    POST body : { "source_url": "...", "bbox": [x1,y1,x2,y2], "media_type": "image"|"video" }
    Returns   : { media_b64, format, width, height, duration? }

    frontend usage:
      <Image source={{ uri: `data:image/avif;base64,${result.media_b64}` }} />
    """
    processor = AssetProcessor()
    return processor.process.remote(payload.source_url, payload.bbox, payload.media_type)
