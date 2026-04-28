"""
FitPic — Pipeline 3: Vector Embeddings Engine
───────────────────────────────────────────────
Extracts visual feature vectors from Qwen2.5-VL's vision tower for storage
in Supabase pgvector, powering the "For You" feed and "Shop Similar" search.

GPU  : A10G
POST : { image_b64: str }
OUT  : { embedding: [float], dimensions: int }
"""

from __future__ import annotations

import base64
import io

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
app = modal.App("fitpic-discovery-embeddings")
weights_vol = modal.Volume.from_name("fitpic-model-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"


# ── Embedding extractor ────────────────────────────────────────────────────
@app.cls(
    gpu="A10G",
    image=image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=120,
    scaledown_window=300,
)
class EmbeddingExtractor:

    @modal.enter()
    def load(self):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

        self.processor = AutoProcessor.from_pretrained(
            model_id, cache_dir=f"{WEIGHTS_DIR}/qwen"
        )
        # Load full model — we tap the vision tower's hidden states
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="cuda",
            cache_dir=f"{WEIGHTS_DIR}/qwen",
        ).eval()
        weights_vol.commit()

    @modal.method()
    def embed(self, image_b64: str) -> dict:
        """
        Returns a L2-normalised mean-pooled embedding from the VL vision tower.
        Dimension: 3584 (Qwen2.5-VL-7B hidden size).
        """
        import torch
        import torch.nn.functional as F
        from PIL import Image

        raw = base64.b64decode(image_b64)
        pil = Image.open(io.BytesIO(raw)).convert("RGB")

        # Process image-only inputs — no text needed for feature extraction
        image_inputs = self.processor.image_processor(
            images=pil, return_tensors="pt"
        )
        pixel_values = image_inputs["pixel_values"].to("cuda", dtype=torch.float16)
        image_grid_thw = image_inputs["image_grid_thw"].to("cuda")

        with torch.no_grad():
            # vision_tower → (num_patches, hidden_dim)
            patch_embeds = self.model.visual(pixel_values, grid_thw=image_grid_thw)

        # Mean-pool across spatial patches → (hidden_dim,)
        embedding = patch_embeds.mean(dim=0)

        # L2 normalise so cosine similarity == dot product in pgvector
        embedding = F.normalize(embedding.float(), p=2, dim=-1)

        vec = embedding.cpu().tolist()
        return {
            "embedding":  vec,
            "dimensions": len(vec),
        }


# ── Batch endpoint (for bulk product indexing) ─────────────────────────────
@app.cls(
    gpu="A10G",
    image=image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=600,
)
class BatchEmbedder:
    """Process up to 64 images in one call — used for catalogue indexing jobs."""

    @modal.enter()
    def load(self):
        EmbeddingExtractor.__dict__["load"](self)  # reuse load logic

    @modal.method()
    def embed_batch(self, images_b64: list[str]) -> list[dict]:
        return [
            EmbeddingExtractor.__dict__["embed"](self, b64)
            for b64 in images_b64
        ]


# ── Web endpoint ───────────────────────────────────────────────────────────
from pydantic import BaseModel


class EmbedPayload(BaseModel):
    image_b64: str


@app.function(image=image, timeout=120)
@modal.web_endpoint(method="POST")
def extract_embedding(payload: EmbedPayload) -> dict:
    """
    POST body : { "image_b64": "<base64>" }
    Returns   : { "embedding": [float, ...], "dimensions": 3584 }

    Store the embedding directly in Supabase:
        UPDATE fitpics SET embedding = $1::vector WHERE id = $2
    """
    extractor = EmbeddingExtractor()
    return extractor.embed.remote(payload.image_b64)
