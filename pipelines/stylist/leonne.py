"""
FitPic — Pipeline 2: Leonne AI Stylist
────────────────────────────────────────
Accepts an occasion + wardrobe items array → returns a complete outfit
selection with professional styling rationale.

GPU  : A10G
POST : { occasion, wardrobe_items: [{id, category, color, style, image_b64}] }
OUT  : { selected_ids, styling_rationale, pro_tip, missing_piece }
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import modal

# ── Image ──────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["git", "libgl1", "libglib2.0-0"])
    .pip_install([
        "torch==2.3.1",
        "torchvision==0.18.1",
        "transformers>=4.49.0",
        "accelerate>=0.30.0",
        "qwen-vl-utils>=0.0.8",
        "Pillow>=10.4.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.23.0",
        "fastapi[standard]>=0.115.0",
    ])
)

# ── App + Volume ───────────────────────────────────────────────────────────
app = modal.App("fitpic-stylist-leonne")
weights_vol = modal.Volume.from_name("fitpic-model-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"

SYSTEM_PROMPT = """\
You are Leonne, FitPic's precision AI stylist. Your aesthetic is minimalist, Gen-Z,
and editorial — no fluff. Given an occasion and a wardrobe inventory with images,
select the optimal outfit and return ONLY a valid JSON object:

{
  "selected_ids": ["<item_id>", ...],
  "styling_rationale": "<1–2 sentences: colour harmony + silhouette logic>",
  "pro_tip": "<one sharp, actionable styling micro-tip (e.g. 'French-tuck the shirt')>",
  "missing_piece": {
    "category": "<category that would complete the look or null>",
    "suggestion": "<specific item description or null>"
  }
}

Rules:
- selected_ids must only contain IDs from the provided inventory.
- Never recommend more than 5 items.
- Prioritise colour harmony and proportional balance.
- Return ONLY the JSON — no markdown fences, no commentary.
"""


# ── Model class ────────────────────────────────────────────────────────────
@app.cls(
    gpu="A10G",
    image=image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=240,
    scaledown_window=300,
)
class Leonne:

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

    @modal.method()
    def style(self, occasion: str, wardrobe_items: list[dict]) -> dict:
        import torch
        from qwen_vl_utils import process_vision_info

        # Build multi-image message — one image block per item
        content: list[dict] = []
        item_index: list[str] = []

        for item in wardrobe_items:
            item_id = item["id"]
            item_index.append(item_id)

            img_b64 = item.get("image_b64", "")
            if img_b64:
                content.append({
                    "type": "image",
                    "image": f"data:image/jpeg;base64,{img_b64}",
                })

            meta = (
                f"[ID: {item_id}] "
                f"{item.get('category','')} / {item.get('subcategory','')} — "
                f"{item.get('color', {}).get('primary','?')} "
                f"{item.get('color', {}).get('pattern','solid')} — "
                f"style: {item.get('style','?')}, fit: {item.get('fit','?')}"
            )
            content.append({"type": "text", "text": meta})

        content.append({
            "type": "text",
            "text": (
                f"Occasion: {occasion}\n"
                f"Available item IDs: {json.dumps(item_index)}\n\n"
                f"{SYSTEM_PROMPT}"
            ),
        })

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
                max_new_tokens=512,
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

        return json.loads(raw)


# ── Web endpoint ───────────────────────────────────────────────────────────
from pydantic import BaseModel


class StylePayload(BaseModel):
    occasion: str
    wardrobe_items: list[dict[str, Any]]


@app.function(image=image, timeout=240)
@modal.web_endpoint(method="POST")
def style_outfit(payload: StylePayload) -> dict:
    """
    POST body : { "occasion": "rooftop party", "wardrobe_items": [...] }
    Returns   : { selected_ids, styling_rationale, pro_tip, missing_piece }
    """
    leonne = Leonne()
    return leonne.style.remote(payload.occasion, payload.wardrobe_items)
