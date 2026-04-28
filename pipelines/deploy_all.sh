#!/usr/bin/env bash
# Deploy all FitPic pipelines independently.
# Run from the repo root: bash pipelines/deploy_all.sh

set -euo pipefail

echo "▸ [1/5] Wardrobe Ingestion"
modal deploy pipelines/wardrobe/ingestion.ipynb

echo "▸ [2/5] Stylist — Leonne"
modal deploy pipelines/stylist/leonne.py

echo "▸ [3/5] Discovery — Embeddings"
modal deploy pipelines/discovery/embeddings.py

echo "▸ [4/5] Assets — Processor"
modal deploy pipelines/assets/processor.py

echo "▸ [5/5] Interact — Gestures"
modal deploy pipelines/interact/gestures.py

echo "✓ All pipelines deployed."
