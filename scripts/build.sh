#!/usr/bin/env bash
# Build llama.cpp with DiffusionGemma support (PR #24423) for NVIDIA Blackwell consumer GPUs (sm_120:
# RTX 50-series desktop & laptop, RTX PRO 6000 Blackwell).
#
# CRITICAL FIX baked in below: pin BOTH the CUDA compiler AND the toolkit root to the same CUDA >= 13.0.
# Otherwise CMake's FindCUDAToolkit can silently link the *system* CUDA 12.x runtime (libcudart.so.12)
# against CUDA 13 headers. The cudaDeviceProp struct layout differs between 12 and 13, so
# `sharedMemPerBlockOptin` reads garbage -> cudaFuncSetAttribute gets a bogus shared-mem limit ->
# EVERY shared-memory kernel launch fails with `CUDA error: invalid argument`. See docs/CUDA-TOOLKIT-BUG.md
set -euo pipefail

LLAMACPP_DIR="${LLAMACPP_DIR:-llama.cpp}"
PR_COMMIT="${PR_COMMIT:-ef5e2dcce81881ffad262576d073f25ca6c1ad50}"   # llama.cpp PR #24423 (DiffusionGemma)
CUDA_ARCH="${CUDA_ARCH:-120}"                                       # sm_120 = Blackwell consumer

# --- locate a CUDA >= 13.0 toolkit (needed for sm_120, and for modern glibc which CUDA <=12.9 can't compile against) ---
CUDA_ROOT="${CUDA_ROOT:-}"
if [[ -z "$CUDA_ROOT" ]]; then
  for d in /usr/local/cuda-13.* /usr/local/cuda; do
    [[ -x "$d/bin/nvcc" ]] || continue
    v=$("$d/bin/nvcc" --version | grep -oE 'release [0-9]+' | grep -oE '[0-9]+' || echo 0)
    if [[ "${v:-0}" -ge 13 ]]; then CUDA_ROOT="$(readlink -f "$d")"; break; fi
  done
fi
[[ -n "$CUDA_ROOT" ]] || { echo "ERROR: no CUDA >= 13.0 toolkit found. Install one or set CUDA_ROOT=/path/to/cuda-13.x"; exit 1; }
echo ">> Using CUDA toolkit: $CUDA_ROOT  ($("$CUDA_ROOT/bin/nvcc" --version | grep -oE 'release [0-9.]+'))"

# --- clone + checkout the exact PR commit ---
if [[ ! -d "$LLAMACPP_DIR/.git" ]]; then
  git clone https://github.com/ggml-org/llama.cpp "$LLAMACPP_DIR"
fi
cd "$LLAMACPP_DIR"
git fetch origin "$PR_COMMIT" 2>/dev/null || git fetch origin pull/24423/head
git checkout -q "$PR_COMMIT"

export PATH="$CUDA_ROOT/bin:$PATH"
export CUDACXX="$CUDA_ROOT/bin/nvcc"

cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DLLAMA_CURL=OFF
cmake --build build -j"$(nproc)" --config Release --target llama-diffusion-cli

echo
echo ">> SANITY CHECK — the binary MUST link libcudart.so.13 (NOT .so.12):"
ldd build/bin/llama-diffusion-cli | grep -E 'cudart|cublas' || true
echo ">> If you see libcudart.so.12 above, the build is broken (toolkit mismatch). Re-run with a clean build/ dir."
echo ">> Built: $(pwd)/build/bin/llama-diffusion-cli"
