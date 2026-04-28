"""
FitPic — Pipeline 5: Interactive Gesture Tagging
──────────────────────────────────────────────────
Analyses video frames to detect "Focus Frames" — moments where a user's hand
interacts with a garment. Uses Qwen2.5-VL's spatial/temporal grounding to
return per-frame bounding boxes that drive the contextual UI tag overlay in
the React Native feed.

GPU  : A10G
POST : { video_b64: str, fps_sample?: float }
OUT  : { keyframes: [{ timestamp, item_label, confidence, box: [x1,y1,x2,y2] }] }
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import os

import modal

# ── Image ──────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["git", "libgl1", "libglib2.0-0", "ffmpeg"])
    .pip_install([
        "torch==2.3.1",
        "torchvision==0.18.1",
        "transformers>=4.49.0",
        "accelerate>=0.30.0",
        "qwen-vl-utils>=0.0.8",
        "Pillow>=10.4.0",
        "numpy>=1.26.0",
        "opencv-python-headless>=4.9.0",
        "huggingface_hub>=0.23.0",
        "fastapi[standard]>=0.115.0",
    ])
)

# ── App + Volume ───────────────────────────────────────────────────────────
app = modal.App("fitpic-interact-gestures")
weights_vol = modal.Volume.from_name("fitpic-model-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"

SYSTEM_PROMPT = """\
You are a fashion video analyst. Given a sequence of video frames, identify every
moment where a hand is interacting with a garment (e.g., adjusting a collar,
pulling a hem, tucking a shirt, zipping a jacket).

For each such moment return a JSON object in this exact array format:
[
  {
    "timestamp": <seconds as float>,
    "item_label": "<garment type, e.g. 'oversized bomber jacket'>",
    "confidence": <0.0–1.0>,
    "box": [x1, y1, x2, y2]
  }
]

Rules:
- Coordinates are normalised 0–1 relative to frame width/height.
- Only include frames with clear hand-garment contact (confidence >= 0.5).
- Maximum 10 keyframes per video.
- Return ONLY the JSON array — no markdown, no commentary.
- If no interactions are detected return an empty array: []
"""


# ── Gesture analyser ───────────────────────────────────────────────────────
@app.cls(
    gpu="A10G",
    image=image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=300,
    scaledown_window=300,
)
class GestureAnalyser:

    @modal.enter()
    def load(self):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        self.processor = AutoProcessor.from_pretrained(
            model_id, cache_dir=f"{WEIGHTS_DIR}/qwen"
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="cuda",
            cache_dir=f"{WEIGHTS_DIR}/qwen",
        ).eval()
        weights_vol.commit()

    # ── Frame extraction ────────────────────────────────────────────────────
    @staticmethod
    def _extract_frames(video_path: str, fps_sample: float = 2.0) -> list[tuple[float, object]]:
        """Return [(timestamp_sec, PIL.Image), ...] sampled at fps_sample."""
        import cv2
        from PIL import Image

        cap = cv2.VideoCapture(video_path)
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(native_fps / fps_sample))
        frames: list[tuple[float, object]] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                ts = frame_idx / native_fps
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append((ts, Image.fromarray(rgb)))
            frame_idx += 1

        cap.release()
        return frames

    # ── VLM inference ───────────────────────────────────────────────────────
    def _analyse_frames(self, frames: list[tuple[float, object]]) -> list[dict]:
        import torch
        from qwen_vl_utils import process_vision_info

        content: list[dict] = []

        for ts, pil in frames:
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode()
            content.append({
                "type": "image",
                "image": f"data:image/jpeg;base64,{b64}",
            })
            content.append({
                "type": "text",
                "text": f"[Frame at t={ts:.2f}s]",
            })

        content.append({"type": "text", "text": SYSTEM_PROMPT})

        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, padding=True, return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        raw = self.processor.batch_decode(
            out_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )[0].strip()

        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

        keyframes = json.loads(raw)

        # Validate and filter low-confidence detections
        return [
            kf for kf in keyframes
            if isinstance(kf, dict)
            and kf.get("confidence", 0) >= 0.5
            and len(kf.get("box", [])) == 4
        ]

    # ── Public method ───────────────────────────────────────────────────────
    @modal.method()
    def analyse(self, video_b64: str, fps_sample: float = 2.0) -> dict:
        video_bytes = base64.b64decode(video_b64)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        try:
            frames = self._extract_frames(tmp_path, fps_sample)
            if not frames:
                return {"keyframes": []}
            keyframes = self._analyse_frames(frames)
        finally:
            os.unlink(tmp_path)

        return {"keyframes": keyframes}


# ── Web endpoint ───────────────────────────────────────────────────────────
from pydantic import BaseModel


class GesturePayload(BaseModel):
    video_b64: str
    fps_sample: float = 2.0     # frames per second to sample


@app.function(image=image, timeout=300)
@modal.web_endpoint(method="POST")
def detect_gestures(payload: GesturePayload) -> dict:
    """
    POST body : { "video_b64": "<base64 mp4>", "fps_sample": 2.0 }
    Returns   : {
      "keyframes": [
        { "timestamp": 1.5, "item_label": "oversized bomber", "confidence": 0.92,
          "box": [0.12, 0.30, 0.88, 0.95] }
      ]
    }

    React Native usage:
      const tag = keyframes.find(kf => Math.abs(kf.timestamp - currentTime) < 0.5)
      if (tag) showOverlay(tag)
    """
    analyser = GestureAnalyser()
    return analyser.analyse.remote(payload.video_b64, payload.fps_sample)
