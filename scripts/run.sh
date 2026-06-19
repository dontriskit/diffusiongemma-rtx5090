#!/usr/bin/env bash
# Interactive chat with DiffusionGemma using the recommended fast+safe settings.
#   MAX_STEPS=10 -> ~250 tok/s, code-grade quality (recommended default)
#   MAX_STEPS=8  -> ~290 tok/s, prose/chat only (code degrades)
#   MAX_STEPS=0  -> model's adaptive default (~13-14 steps), cleanest, ~150-190 tok/s
set -euo pipefail
BIN="${BIN:-llama.cpp/build/bin/llama-diffusion-cli}"
MODEL="${MODEL:-models/diffusiongemma-26B-A4B-it-GGUF/diffusiongemma-26B-A4B-it-Q4_K_M.gguf}"
CUDA_ROOT="${CUDA_ROOT:-$(readlink -f /usr/local/cuda 2>/dev/null || echo /usr/local/cuda)}"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
MAX_STEPS="${MAX_STEPS:-10}"

args=(-m "$MODEL" -ngl 99 -cnv)
[[ "$MAX_STEPS" != "0" ]] && args+=(--diffusion-eb-max-steps "$MAX_STEPS")
exec "$BIN" "${args[@]}" "$@"
