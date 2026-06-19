# DiffusionGemma on an RTX 5090 Laptop (Blackwell) — fix, benchmark & optimize

Running **DiffusionGemma 26B-A4B** (Google DeepMind's diffusion LLM, via [Unsloth](https://unsloth.ai/docs/models/diffusiongemma)
GGUFs and [llama.cpp PR #24423](https://github.com/ggml-org/llama.cpp/pull/24423)) on a **laptop RTX 5090**
— including the **one-line build fix** that makes it work on Blackwell consumer GPUs at all, and an
optimization pass that ~**doubles** effective throughput.

> **TL;DR**
> 1. Out of the box it **crashes before generating a token** on sm_120 (RTX 50-series). The cause is a CUDA
>    toolkit header/runtime mismatch, **not** an sm_120 kernel bug. Fix: pin `-DCUDAToolkit_ROOT` to a CUDA ≥ 13.x.
>    → [`docs/CUDA-TOOLKIT-BUG.md`](docs/CUDA-TOOLKIT-BUG.md)
> 2. Once fixed: **~150 tok/s** effective at default settings; **~250 tok/s** safe-tuned; **~290 tok/s** prose-only.
>    The parallel-decode "headline" rate is **~1800–2200 tok/s**, matching the guide's "2000+ on RTX 6000".
>    → [`results/RESULTS.md`](results/RESULTS.md)

## Results at a glance

| Setting | Effective tok/s | Notes |
|---|---:|---|
| CPU only (24 threads) | 4.5 | sanity baseline |
| GPU, default sampler | ~150 | cleanest quality |
| GPU + locked clocks + `max-steps=10` | **~250** | **recommended** — code & prose stay correct |
| GPU + locked clocks + `max-steps=8` | **~290** | prose/chat only (code degrades) |

*Test rig: RTX 5090 Laptop (sm_120, 24 GB), driver 595, CUDA 13.2, `Q4_K_M` (16.8 GB). Full numbers and the
nsys bottleneck analysis in [`results/RESULTS.md`](results/RESULTS.md).*

---

## Quick start

Requirements: NVIDIA Blackwell/Ada/Hopper GPU (this guide targets **sm_120** = RTX 50-series / RTX PRO 6000
Blackwell), a **CUDA ≥ 13.0** toolkit (see note below), CMake, gcc, git, and ~20 GB free VRAM (or RAM) for
`Q4_K_M`. Tested on Ubuntu.

```bash
git clone https://github.com/dontriskit/diffusiongemma-rtx5090.git
cd diffusiongemma-rtx5090

# 1. Build llama.cpp's DiffusionGemma CLI (applies the CUDA-toolkit fix automatically)
./scripts/build.sh

# 2. Download the model (~16.8 GB). Needs `hf` (huggingface_hub); a venv/uv is recommended.
./scripts/download-model.sh Q4_K_M

# 3. Chat (recommended fast+safe settings)
./scripts/run.sh
```

`build.sh` auto-detects a CUDA ≥ 13 toolkit; override with `CUDA_ROOT=/usr/local/cuda-13.2 ./scripts/build.sh`.
After building it prints an `ldd` check — the binary **must** link `libcudart.so.13`, not `.so.12`.

> **Why CUDA 13.x?** On recent glibc, CUDA ≤ 12.9 headers won't even compile (`cospi`/`sinpi` errors), and
> the 12-vs-13 `cudaDeviceProp` layout difference is exactly what breaks the naive build. Details in the
> [bug write-up](docs/CUDA-TOOLKIT-BUG.md).

---

## The build fix (why this repo exists)

A naive `cmake -B build -DGGML_CUDA=ON` on a typical Ubuntu box compiles against CUDA 13 headers but links the
**system CUDA 12.4 runtime** (`libcudart.so.12`). The `cudaDeviceProp` struct layout differs between CUDA 12
and 13, so `sharedMemPerBlockOptin` reads garbage (`4294967297` instead of `101376`). That bogus value
corrupts `cudaFuncSetAttribute(...MaxDynamicSharedMemorySize...)`, and **every** shared-memory kernel launch
then fails with `CUDA error: invalid argument` — the `SOFT_MAX failed` / `mm_ids_helper` crashes.

The fix is to force a consistent toolkit:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.2 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
  -DLLAMA_CURL=OFF
```

Full diagnosis (compute-sanitizer trace, the standalone repro proving the GPU is fine, the `smpbo` garbage
value) is in [`docs/CUDA-TOOLKIT-BUG.md`](docs/CUDA-TOOLKIT-BUG.md).

---

## Optimization guide

DiffusionGemma generates a **256-token "canvas"** and refines it over several denoising steps; each step is one
full forward pass of the 4B-active MoE. The workload is **latency-bound** (~60 % GPU duty cycle), so the levers are:

### 1. Fewer denoising steps — the big lever
`--diffusion-eb-max-steps N` caps the per-block step count (default adaptive ~13–14). Fewer steps = linear speedup.

| max-steps | effective tok/s | quality |
|---:|---:|---|
| default | ~150–190 | cleanest |
| **10** | **~250** | ✓ code-grade — **recommended floor** |
| 8 | ~290 | ⚠ prose only; code shows under-denoise artifacts |
| ≤ 6 | — | ✗ empty / garbled |

The cliff is task-dependent: prose tolerates 8, **code needs ≥ 10**.

### 2. Lock GPU clocks — flat +15–17 %
The bursty denoising loop never sustains load, so the GPU downclocks (observed **1875 of 3090 MHz**). Lock it:

```bash
sudo ./scripts/lock-clocks.sh      # lock SM clock high + persistence mode
# ... run inference ...
sudo nvidia-smi -rgc               # RESET afterwards (don't leave a laptop pinned high at idle!)
```

### 3. Keep flash-attention OFF
`-fa on` is ~40 % **slower** for this model (it auto-disables anyway). The default standalone-softmax path wins.

### Didn't help (measured, so you don't have to)
CUDA graphs (ggml skips capture for the 256-token batch), `--log-disable`, `--diffusion-eb-confidence`/`-stability`.

Reproduce all of this:
```bash
./scripts/benchmark.sh all          # context-length + max-steps sweeps
sudo ./scripts/lock-clocks.sh && ./scripts/benchmark.sh steps   # with clocks locked
```

---

## What's left on the table — and what isn't

We profiled the forward pass to see if a ggml **code** change could go faster. Detailed write-up:
[`docs/BOTTLENECK-ANALYSIS.md`](docs/BOTTLENECK-ANALYSIS.md). Summary:

- The entropy-bound **sampler is not the bottleneck** (~1.8 ms of an ~81 ms step — the PR author already made
  it GPU-resident).
- **CUDA graphs don't help** — force-enabled them for this model's no-sync MMQ path and got **0%** (the decode
  isn't launch-gap-bound).
- The wall is **MoE GEMM efficiency**: at a 256-token canvas the expert matmuls are many small grouped-GEMMs;
  `nvidia-smi dmon` shows SM ~61% / MEM ~22% — neither resource saturated.

So the real levers are **a more efficient batched-MoE GEMM kernel** or **lower-precision weights** — both
upstream-scale, correctness-sensitive work (and [llama.cpp does not accept predominantly AI-generated PRs](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md)).

---

## Repo layout

```
scripts/
  build.sh           # clone + build llama.cpp PR #24423 with the CUDA-toolkit fix
  download-model.sh  # fetch a GGUF quant from Hugging Face
  run.sh             # interactive chat with recommended settings
  benchmark.sh       # reproduce the throughput sweeps
  lock-clocks.sh     # GPU clock-lock helper (run with sudo; reset with nvidia-smi -rgc)
docs/
  CUDA-TOOLKIT-BUG.md    # deep dive on the crash + fix (the key finding)
  BOTTLENECK-ANALYSIS.md # profiling the forward pass: sampler, CUDA graphs, MoE GEMM wall
results/
  RESULTS.md           # full numbers, GPU operating point, nsys bottleneck analysis
```

## Credits & links

- Model: **DiffusionGemma 26B-A4B** (Google DeepMind) — GGUFs by [Unsloth](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF), [guide](https://unsloth.ai/docs/models/diffusiongemma)
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp) **PR [#24423](https://github.com/ggml-org/llama.cpp/pull/24423)** (DiffusionGemma) by [@danielhanchen](https://github.com/danielhanchen)

This repo documents independent build/benchmark/optimization work on consumer Blackwell hardware. Not affiliated with Google, Unsloth, or the llama.cpp project. MIT licensed.
