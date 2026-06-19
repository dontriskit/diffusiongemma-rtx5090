#!/usr/bin/env bash
# Download a DiffusionGemma GGUF quant from Hugging Face.
#   Usage: ./scripts/download-model.sh [QUANT]      (default Q4_K_M, ~16.8 GB)
# Quants available: Q4_K_M Q5_K_M Q6_K Q8_0 BF16
set -euo pipefail
QUANT="${1:-Q4_K_M}"
OUT="${OUT:-models/diffusiongemma-26B-A4B-it-GGUF}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

if ! command -v hf >/dev/null 2>&1; then
  echo ">> installing huggingface_hub CLI (tip: use 'uv pip install' or a venv)"
  pip install -U "huggingface_hub[cli]" hf_transfer
fi

hf download unsloth/diffusiongemma-26B-A4B-it-GGUF \
  --local-dir "$OUT" --include "*${QUANT}*"
echo ">> Downloaded ${QUANT} into $OUT"
ls -lh "$OUT"/*.gguf
