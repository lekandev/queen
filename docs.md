# FitPic ML Pipelines — Engineering Reference

This document covers every ML pipeline in the `queen` backend: what it does inside the
FitPic product, how it works technically, its infrastructure footprint, and its contract
with the Supabase / React Native layer.

All pipelines run on Modal.com. They are independent apps — deploying one never triggers
a rebuild of another. Model weights are shared through a single Modal Volume
(`fitpic-model-weights`) mounted at `/weights` on each GPU container.

---

## Table of Contents

1. [Wardrobe Ingestion](#1-wardrobe-ingestion)
2. [Leonne — AI Stylist](#2-leonne--ai-stylist)
3. [Discovery — Embeddings Engine](#3-discovery--embeddings-engine)
4. [Assets — Media Processor](#4-assets--media-processor)
5. [Interact — Gesture Tagger](#5-interact--gesture-tagger)
6. [Shared Infrastructure](#shared-infrastructure)
7. [Deploy Reference](#deploy-reference)

---

## 1. Wardrobe Ingestion

**File:** `pipelines/wardrobe/ingestion.ipynb`
**Modal App:** `fitpic-wardrobe-ingestion`
**GPU:** A10G (24 GB VRAM)
**Endpoint:** `POST /ingest-item`

### What it does in the app

Every time a user photographs or uploads a piece of clothing from their physical wardrobe,
this pipeline runs. It is the entry point for all wardrobe data. Its two jobs are:

1. Strip the background so items render cleanly on the dark FitPic card UI.
2. Automatically tag the item so it can be filtered, styled, and compared without the
   user having to type anything.

The result is stored in Supabase with the clean PNG and the tag set. Every downstream
pipeline (Leonne, Embeddings) depends on data produced here.

### How it works

**Stage 1 — Background removal (RMBG-1.4)**

`briaai/RMBG-1.4` is a lightweight segmentation model fine-tuned specifically on
product/clothing imagery. The implementation follows the manual pre/post-process path
from the official model card rather than the `transformers` pipeline wrapper, which has
GPU placement bugs on some transformer versions.

Process:
- Resize and normalise the input image to `[1, 3, 1024, 1024]` with mean `[0.5, 0.5, 0.5]`
  and std `[1.0, 1.0, 1.0]`.
- Run inference → get a foreground probability mask at the same resolution.
- Upscale the mask back to the original image dimensions using bilinear interpolation.
- Apply the mask as an alpha channel on the original RGBA image.
- Return a lossless PNG with a transparent background.

**Stage 2 — Categorisation (Qwen2.5-VL-7B)**

The clean PNG (RGBA → JPEG for the VLM) is passed to `Qwen2_5_VLForConditionalGeneration`
with a strict JSON schema prompt. Greedy decoding (`do_sample=False`) ensures
deterministic, repeatable outputs. Any accidental markdown fences in the response are
stripped before JSON parsing.

### Input / Output contract

```
POST { "image_b64": "<base64 JPEG | PNG | WebP>" }

200 {
  "category":    "tops" | "bottoms" | "outerwear" | "footwear" |
                 "accessories" | "bags" | "dresses" | "activewear",
  "subcategory": "crewneck" | "cargo" | "bomber" | ...,
  "color": {
    "primary":   "black",
    "secondary": "white" | null,
    "pattern":   "solid" | "stripe" | "check" | "floral" |
                 "graphic" | "abstract" | "animal"
  },
  "style":       "casual" | "streetwear" | "formal" | "business" |
                 "athleisure" | "vintage" | "minimalist" | "maximalist",
  "fit":         "oversized" | "slim" | "regular" | "relaxed" | "cropped",
  "clean_image_b64": "<base64 PNG with transparent background>"
}
```

### Supabase integration note

The Edge Function should decode `clean_image_b64`, upload it to Supabase Storage, then
write the tag fields + storage URL to the `wardrobe_items` table. The raw `clean_image_b64`
should not be persisted in the database row.

---

## 2. Leonne — AI Stylist

**File:** `pipelines/stylist/leonne.py`
**Modal App:** `fitpic-stylist-leonne`
**GPU:** A10G (24 GB VRAM)
**Endpoint:** `POST /style-outfit`

### What it does in the app

Leonne is the personality at the core of FitPic. When a user asks "what should I wear
tonight?" with an occasion in mind, the app sends their entire wardrobe inventory to
Leonne. Leonne picks the best outfit, explains why it works, gives one sharp micro-tip
(e.g. "French-tuck the shirt"), and tells the user what single item would complete the
look if they were to shop for it.

This drives the "Style Me" feature and the occasion-based outfit builder in the app.

### How it works

Leonne receives a list of wardrobe items — each with its Ingestion-produced metadata
and the cleaned item image. It builds a single multi-image prompt for Qwen2.5-VL-7B:
one `image` block followed by one `text` metadata block per item, then a final text
block containing the occasion and the strict output schema.

The model sees all items visually and reads their structured tags simultaneously,
allowing it to reason about both colour harmony (visually) and fit/style compatibility
(from text metadata) in one pass. Maximum 5 items can be selected per outfit.

The system prompt encodes Leonne's persona: minimalist, editorial, Gen-Z — no filler
language in the rationale or tip.

### Input / Output contract

```
POST {
  "occasion": "rooftop party",
  "wardrobe_items": [
    {
      "id":         "<uuid>",
      "category":   "tops",
      "subcategory":"oversized tee",
      "color":      { "primary": "white", "secondary": null, "pattern": "solid" },
      "style":      "minimalist",
      "fit":        "oversized",
      "image_b64":  "<base64 JPEG of clean item>"
    },
    ...
  ]
}

200 {
  "selected_ids":      ["<uuid>", "<uuid>", "<uuid>"],
  "styling_rationale": "The white tee and slate cargo balance volume top-to-bottom;
                        the black sneaker grounds the neutral palette.",
  "pro_tip":           "Cuff the cargos once to expose the ankle — breaks the
                        silhouette and adds intentionality.",
  "missing_piece": {
    "category":   "outerwear",
    "suggestion": "A washed black denim jacket would seal the look."
  }
}
```

### Model behaviour note

`do_sample=False` + greedy decoding is deliberate. Leonne's output is displayed verbatim
in the app UI; determinism prevents users seeing wildly different rationale on re-runs
for the same wardrobe. If you want controlled variation later, set `do_sample=True` with
`temperature=0.7` and a fixed seed.

---

## 3. Discovery — Embeddings Engine

**File:** `pipelines/discovery/embeddings.py`
**Modal App:** `fitpic-discovery-embeddings`
**GPU:** A10G (24 GB VRAM)
**Endpoint:** `POST /extract-embedding`

### What it does in the app

This pipeline is the engine behind two features:

- **"For You" feed** — Supabase pgvector performs approximate nearest-neighbour search
  against every user's wardrobe embeddings to surface Fitpics from other users wearing
  similar styles.
- **"Shop Similar"** — When a user taps a tagged item in a Fitpic, the app queries the
  product catalogue by embedding distance to find visually similar purchasable items.

Every time a wardrobe item is ingested or a new Fitpic is published, an embedding is
generated and stored in the corresponding Supabase row.

### How it works

Rather than using Qwen2.5-VL for text generation, this pipeline taps the model's vision
tower directly (`model.visual()`), bypassing the language decoder entirely. This is
significantly faster and cheaper than a full generation pass.

The call path:
1. Run the image through `AutoProcessor.image_processor` to get `pixel_values` and
   `image_grid_thw` (tile layout metadata used by Qwen's dynamic resolution system).
2. Pass both tensors to `model.visual()` → get patch embeddings of shape
   `(num_patches, 3584)` where 3584 is the 7B model's hidden dimension.
3. Mean-pool across the spatial patch axis → `(3584,)`.
4. L2-normalise the result so that cosine similarity equals dot product. This is a
   hard requirement for pgvector's `<=>` operator.

The `BatchEmbedder` class handles bulk catalogue indexing (up to 64 images per call,
10-minute timeout) — use it from a one-off Modal job, not the web endpoint.

### Input / Output contract

**Single image:**
```
POST { "image_b64": "<base64>" }

200 {
  "embedding":  [0.012, -0.043, ..., 0.091],   // 3584 floats
  "dimensions": 3584
}
```

**Supabase write:**
```sql
UPDATE wardrobe_items
SET    embedding = $1::vector
WHERE  id = $2;
```

**pgvector similarity query (For You feed):**
```sql
SELECT id, user_id, image_url
FROM   fitpics
ORDER  BY embedding <=> $1::vector    -- cosine distance
LIMIT  20;
```

### Cost note

At 3584 dimensions, each vector is ~28 KB. For 100 k items that is ~2.8 GB in the
vector index. If Supabase storage becomes a concern, reduce dimensionality with a
learned projection layer or PCA before storing. The raw tower output is the right
baseline to start with.

---

## 4. Assets — Media Processor

**File:** `pipelines/assets/processor.py`
**Modal App:** `fitpic-assets-processor`
**GPU:** None (CPU-only, 4 vCPU / 4 GB RAM)
**Endpoint:** `POST /process-asset`

### What it does in the app

FitPic's feed is high-fidelity by design. Raw user photos and videos are too large and
in the wrong format for a performant mobile feed. This pipeline handles all media
transformation:

- **Fitpic video posts** — A user films themselves in an outfit. The pipeline extracts a
  2-second centre-cut from the video, crops to the bounding box of the outfit (provided
  by the gesture pipeline or set manually), and encodes it as a silent VP9 WebM loop.
  The frontend plays this on repeat in the feed card.
- **Product imagery** — Partner brands send full product shots. The pipeline crops to
  the garment bounding box and outputs AVIF at quality 85 — perceptually lossless at
  2–3× smaller than JPEG, which matters for catalogue scroll performance.

### How it works

**Video path:**
1. `ffprobe` measures the total duration of the source.
2. The 2-second clip is centre-cut (`start = (total_duration - 2) / 2`) to capture the
   most visually representative moment.
3. `ffmpeg` crops with `-vf crop=W:H:X:Y`, scales with Lanczos, and encodes with
   `libvpx-vp9` at CRF 20 (high quality, variable bitrate). Audio is stripped (`-an`).
4. Result is base64-encoded and returned directly in the response body.

**Image path:**
1. Pillow opens the source image and crops to the pixel bounding box.
2. `pillow-avif-plugin` registers the AVIF codec with Pillow at import time.
3. The crop is saved to an in-memory buffer as AVIF at quality 85.
4. Base64-encoded result is returned.

The `scaledown_window` is set to 60 seconds (vs 300 for GPU pipelines) because CPU
containers are cheap — they can scale to zero quickly without cold start cost being a
concern.

### Input / Output contract

```
POST {
  "source_url":  "https://storage.supabase.co/...",
  "bbox":        [120, 80, 960, 1720],    // [x1, y1, x2, y2] in pixels
  "media_type":  "video" | "image"        // default: "image"
}

200 {
  "media_b64":  "<base64>",
  "format":     "webm" | "avif",
  "width":      840,
  "height":     1640,
  "duration":   2.0           // only present for video
}
```

**React Native usage:**
```tsx
// Image
<Image source={{ uri: `data:image/avif;base64,${result.media_b64}` }} />

// Video (Expo AV)
<Video
  source={{ uri: `data:video/webm;base64,${result.media_b64}` }}
  isLooping
  shouldPlay
  isMuted
/>
```

---

## 5. Interact — Gesture Tagger

**File:** `pipelines/interact/gestures.py`
**Modal App:** `fitpic-interact-gestures`
**GPU:** A10G (24 GB VRAM)
**Endpoint:** `POST /detect-gestures`

### What it does in the app

This pipeline powers the interactive tag overlay in the video feed. When a Fitpic video
is published, this pipeline analyses it and returns a list of "Focus Frames" — precise
timestamps where the user's hand is visibly interacting with a garment (adjusting a
collar, zipping a jacket, tucking a shirt). The React Native feed uses these timestamps
to trigger animated UI tag bubbles that float over the garment at the right moment
during playback.

This turns passive video consumption into a shoppable, interactive moment without
requiring the content creator to do any manual tagging.

### How it works

**Stage 1 — Frame extraction (OpenCV)**

The source video (base64 MP4) is written to a temp file and decoded with OpenCV.
Frames are sampled at `fps_sample` (default 2.0 fps) — dense enough to catch
brief hand interactions, sparse enough to keep the prompt within Qwen's context window.
Each sampled frame is JPEG-encoded at quality 90 and base64-embedded.

**Stage 2 — Temporal grounding (Qwen2.5-VL-7B)**

All sampled frames are passed to the model in a single multi-image prompt. Each image
block is labelled with its timestamp (`[Frame at t=1.50s]`). Qwen2.5-VL's spatial
reasoning capability produces normalised bounding box coordinates `[x1, y1, x2, y2]`
in the 0–1 range relative to frame dimensions, alongside a confidence score.

**Stage 3 — Filtering**

The raw JSON array from the model is filtered: only detections with `confidence >= 0.5`
and a valid 4-element box are kept. Maximum 10 keyframes are returned per video.

### Input / Output contract

```
POST {
  "video_b64":  "<base64 MP4>",
  "fps_sample": 2.0              // optional, default 2.0
}

200 {
  "keyframes": [
    {
      "timestamp":  1.50,
      "item_label": "oversized bomber jacket",
      "confidence": 0.92,
      "box":        [0.12, 0.30, 0.88, 0.95]   // normalised 0–1
    },
    ...
  ]
}
```

**React Native usage:**
```tsx
const tag = keyframes.find(
  kf => Math.abs(kf.timestamp - currentTime) < 0.5
)
if (tag) showTagOverlay(tag)
```

To convert normalised coordinates to screen pixels:
```tsx
const x = tag.box[0] * videoWidth
const y = tag.box[1] * videoHeight
const w = (tag.box[2] - tag.box[0]) * videoWidth
const h = (tag.box[3] - tag.box[1]) * videoHeight
```

---

## Shared Infrastructure

### Model volume

All GPU pipelines share `fitpic-model-weights` (Modal Volume), mounted at `/weights`.

| Path | Contents | Approx. size |
|------|----------|-------------|
| `/weights/qwen` | Qwen2.5-VL-7B-Instruct weights + processor | ~14 GB |
| `/weights/rmbg` | briaai/RMBG-1.4 weights | ~180 MB |

The volume is written on first cold start via `weights_vol.commit()` inside each
`@modal.enter()` handler. Subsequent cold starts on any pipeline skip the download and
load directly from the volume. This brings cold start time from ~8 minutes (fresh
download) to ~90 seconds (volume load).

### GPU allocation

| Pipeline | GPU | Why |
|----------|-----|-----|
| Ingestion | A10G | Two models loaded simultaneously (RMBG + Qwen) |
| Leonne | A10G | Multi-image context fits in 24 GB at fp16 |
| Embeddings | A10G | Vision tower pass only; language head never runs |
| Assets | None | FFmpeg is CPU-bound; no model inference |
| Gestures | A10G | Large multi-frame context window |

Use A100 (40 GB) if you hit OOM on Leonne with large wardrobes (>20 items), or if you
add the LoRA fine-tuning notebook for the stylist model.

### Timeout / scaledown settings

| Pipeline | Timeout | Scaledown window |
|----------|---------|-----------------|
| Ingestion | 180 s | 300 s |
| Leonne | 240 s | 300 s |
| Embeddings | 120 s | 300 s |
| Assets | 180 s | 60 s |
| Gestures | 300 s | 300 s |

Scaledown window is the idle time before Modal terminates a warm container. GPU
containers are kept warm for 5 minutes to absorb bursty user activity. The CPU-only
Assets processor scales to zero after 1 minute.

---

## Deploy Reference

Deploy individually from the repo root:

```bash
modal deploy pipelines/wardrobe/ingestion.ipynb
modal deploy pipelines/stylist/leonne.py
modal deploy pipelines/discovery/embeddings.py
modal deploy pipelines/assets/processor.py
modal deploy pipelines/interact/gestures.py
```

Or deploy all at once:

```bash
bash pipelines/deploy_all.sh
```

After deployment, Modal prints the web endpoint URL for each pipeline. Paste these into
your Supabase Edge Function environment variables:

```
FITPIC_INGEST_URL=https://<workspace>--fitpic-wardrobe-ingestion-ingest-item.modal.run
FITPIC_STYLIST_URL=https://<workspace>--fitpic-stylist-leonne-style-outfit.modal.run
FITPIC_EMBED_URL=https://<workspace>--fitpic-discovery-embeddings-extract-embedding.modal.run
FITPIC_ASSETS_URL=https://<workspace>--fitpic-assets-processor-process-asset.modal.run
FITPIC_GESTURES_URL=https://<workspace>--fitpic-interact-gestures-detect-gestures.modal.run
```

Local dev setup:

```bash
pip install -r requirements.txt
modal token set --token-id <ID> --token-secret <SECRET>
```
