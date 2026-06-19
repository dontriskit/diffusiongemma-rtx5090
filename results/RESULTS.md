# Benchmark results — DiffusionGemma 26B-A4B (Q4_K_M) on RTX 5090 Laptop

## Test rig

| | |
|---|---|
| GPU | NVIDIA GeForce RTX **5090 Laptop** (Blackwell, **sm_120**, compute 12.0), 24 GB GDDR7 |
| Driver | 595.71.05 |
| CUDA | 13.2 (toolkit + runtime — see [the toolkit bug](../docs/CUDA-TOOLKIT-BUG.md)) |
| Host | 24-core CPU, 60 GB RAM, Linux |
| Model | `unsloth/diffusiongemma-26B-A4B-it-GGUF` → `Q4_K_M`, 16.81 GB |
| Runtime | llama.cpp PR #24423 (`llama-diffusion-cli`), commit `ef5e2dcce`, ggml 0.14.0 |
| Flags | `-ngl 99 -no-cnv -s 0`, entropy-bound sampler (default), flash-attn **off** (faster) |

Two throughput numbers are reported by the tool:
- **effective tok/s** = new tokens produced ÷ total wall time — *what you actually receive*.
- **in-step parallel tok/s** = canvas(256) × denoising-steps ÷ time — the parallel-decode "headline" number
  (this is the metric the Unsloth guide's "2000+ tok/s on RTX 6000" refers to).

Throughput is **prompt-dependent**: the entropy-bound sampler takes more denoising steps for harder/longer
generations, so effective tok/s varies with the prompt.

## 1. Context-length sweep (default sampler, unlocked clocks)

Prompt: long technical essay.

| `-n` | blocks | steps | wall | **effective tok/s** | in-step parallel |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 27 | 3.1 s | 82 | 2217 |
| 512 | 2 | 45 | 5.5 s | 93 | 2102 |
| 1024 | 4 | 80 | 10.1 s | 101 | 2022 |
| 2048 | 8 | 168 | 24.2 s | 85 | 1776 |

> The **in-step-parallel rate (1776–2217 tok/s) matches the guide's "2000+ tok/s on RTX 6000"** at n ≤ 1024.
> CPU-only (24 threads) for comparison: **4.5 tok/s**.

## 2. Optimization — effective tok/s (n=512, fixed prompt/seed)

Each lever is cumulative.

| Config | effective tok/s | vs baseline | quality |
|---|---:|---:|---|
| baseline (unlocked, adaptive ~13 steps) | 150 | — | reference |
| + lock GPU clocks | 176 | +17 % | ✓ |
| + `--diffusion-eb-max-steps 10` (locked) | **250** | **+67 %** | ✓ code & prose correct |
| + `--diffusion-eb-max-steps 8` (locked) | **290** | **+93 %** | ⚠ prose only — code degrades |
| `--diffusion-eb-max-steps ≤ 6` | 283–416 | — | ✗ empty / garbled output |

### Quality cliff (verified by reading output)

- **max-steps = 8**: prose fine, but code shows under-denoising artifacts — `lru_cache(max=None)` instead of
  `maxsize=None`, doubled tokens (`ArgsArgs`, `dictionary dictionary to to store`).
- **max-steps = 10**: smallest setting where generated code stays correct → **recommended fast+safe default**.
- **max-steps ≤ 6**: canvas fails to resolve → empty/garbled.

Levers that did **not** help: CUDA graphs (`GGML_CUDA_DISABLE_GRAPHS=1` == baseline; ggml doesn't capture
graphs for the 256-token canvas batch), `--log-disable`, `--diffusion-eb-confidence`/`-stability` (never bound),
`-fa on` (~40 % slower — keep flash-attn off).

## 3. GPU operating point (n=1024)

| | unlocked | clocks locked |
|---|---:|---:|
| SM clock (avg) | 1875 MHz | 2561 MHz (max 3090) |
| power (avg / peak) | 87 / 121 W | 81 / 180 W |
| peak VRAM | ~21.6 GB | ~21.6 GB |

> VRAM peaks at **~21.6 GB**, not the guide's "18 GB" — the model file is 16.8 GB but KV/compute buffers add
> ~5 GB at n=1024. Fits 24 GB, but long contexts get tight.

## 4. Where the time goes (nsys profile, n=256, 8 steps, 883 ms total)

- **~60 % GPU duty cycle** — the rest is host-side serialization.
- Dominated by **quantized MoE matmuls** `mul_mat_q` (~62 % of GPU time, Q4_K/Q5_0/Q8_0/Q6_K mix,
  memory-bandwidth-bound on expert weights; ~1,650 matmul launches over 8 steps).
- Per-step heavies: `cutlass h16816gemm` (2.33 ms), `soft_max_f32` (2.19 ms, the big non-causal canvas
  attention), `diffusion_dense_sample_kernel` (1.70 ms).
- The **~40 % gap** is the entropy-bound sampler's per-step GPU→CPU sync (read canvas entropy, choose which
  tokens to freeze, renoise the rest). Closing it (~1.6× more) needs ggml code changes, not flags.
