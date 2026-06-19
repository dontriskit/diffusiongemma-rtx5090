#!/usr/bin/env bash
# Reproduce the throughput benchmarks.
#   ./scripts/benchmark.sh nsweep      # effective + in-step-parallel tok/s vs -n  (default sampler)
#   ./scripts/benchmark.sh steps       # tok/s vs --diffusion-eb-max-steps (the main speed lever)
#   ./scripts/benchmark.sh all         # both (default)
#
# Metrics printed by the model:
#   throughput        = EFFECTIVE new tokens/s (canvas_tokens / total wall time) -- what you actually get
#   in-step parallel  = canvas x steps / time  -- the "headline" parallel-decode number the guide quotes
set -euo pipefail
BIN="${BIN:-llama.cpp/build/bin/llama-diffusion-cli}"
MODEL="${MODEL:-models/diffusiongemma-26B-A4B-it-GGUF/diffusiongemma-26B-A4B-it-Q4_K_M.gguf}"
CUDA_ROOT="${CUDA_ROOT:-$(readlink -f /usr/local/cuda 2>/dev/null || echo /usr/local/cuda)}"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
PROMPT="${PROMPT:-Write a detailed, multi-paragraph technical explanation of how transformer neural networks work, covering self-attention, positional embeddings, feed-forward layers, and the training objective.}"
MODE="${1:-all}"

run(){ # n max_steps
  local n="$1" ms="$2" arg=""
  [[ "$ms" != "0" ]] && arg="--diffusion-eb-max-steps $ms"
  local tp
  tp=$("$BIN" -m "$MODEL" -ngl 99 -no-cnv -s 0 -n "$n" $arg -p "$PROMPT" 2>&1 \
       | grep -oE "throughput: [0-9.]+ tok/s.*steps/block\)" | head -1)
  printf "  n=%-4s max-steps=%-4s | %s\n" "$n" "$ms" "${tp:-<no output>}"
}

echo ">> warmup"; run 256 0 >/dev/null 2>&1 || true
if [[ "$MODE" == "nsweep" || "$MODE" == "all" ]]; then
  echo "== context-length sweep (default sampler) =="
  for n in 256 512 1024 2048; do run "$n" 0; done
fi
if [[ "$MODE" == "steps" || "$MODE" == "all" ]]; then
  echo "== max-steps sweep (n=512) =="
  for ms in 16 12 10 8 6; do run 512 "$ms"; done
fi
echo ">> tip: lock GPU clocks first (sudo ./scripts/lock-clocks.sh) for +15-17%"
