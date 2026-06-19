# Where the time goes — a profiling deep-dive (and a negative result on the easy wins)

After the [build fix](CUDA-TOOLKIT-BUG.md) and the [knob-level optimizations](../results/RESULTS.md)
(clock-locking + denoising-step tuning → ~250–290 tok/s), the natural question is: can a **code** change
to ggml/llama.cpp go faster? This documents the investigation. **Short answer: the easy levers (sampler,
CUDA graphs) yield nothing; the wall is MoE GEMM efficiency, which is an upstream-scale kernel problem.**

All numbers: RTX 5090 Laptop (sm_120), CUDA 13.2, `Q4_K_M`, llama.cpp PR #24423.

## How DiffusionGemma spends a step

It generates a fixed **256-token canvas** and refines it over N denoising steps (entropy-bound adaptive,
~8–14). **Each step is one full forward pass** of the 26B-A4B MoE over the 256-token canvas (the prompt
prefix is KV-cached, so only the canvas is re-decoded).

## Finding 1 — the sampler is NOT the bottleneck (~2%)

It's tempting (from the low average power draw) to blame the entropy-bound sampler's per-step host work.
Direct measurement says otherwise. Timing the two halves of each step inside `diffusion_generate_entropy_bound`:

```cpp
const auto t0 = std::chrono::steady_clock::now();
llama_decode(ctx, batch);                 // the forward pass
... (get logits or llama_synchronize) ...
const auto t1 = std::chrono::steady_clock::now();   // forward done
... on-device sample + entropy sort + renoise canvas ...
const auto t2 = std::chrono::steady_clock::now();   // step done
// decode = t1-t0 ; sampler+host = t2-t1
```
```
decode+sync = ~81 ms/step      (98%)
sample+host =  ~1.8 ms/step    (2%)
```

The PR author already made the sampler GPU-resident — device self-conditioning (the previous step's logits
are kept on-device, avoiding a ~268 MB host upload **per step**) and an on-device sample-reduce. There is
nothing left to win on the host side.

## Finding 2 — CUDA graphs don't help (tested, not assumed)

ggml disables CUDA graphs for MoE expert matmuls (`GGML_OP_MUL_MAT_ID`) above a small batch threshold
(`[TAG_MUL_MAT_ID_CUDA_GRAPHS]` in `ggml-cuda.cu`, ref [PR #18958](https://github.com/ggml-org/llama.cpp/pull/18958)),
because the *generic* mul_mat_id path synchronizes the stream. But DiffusionGemma's quantized weights take the
**MMQ path** (`ggml_cuda_mul_mat_q`), which has **no stream sync** — the graph-disable here is an overly
conservative proxy (`ne[2] > 8`).

So we force-enabled graphs for this case (env hook on the disable condition) and A/B'd, same prompt/seed:

| | effective tok/s | decode/step | output |
|---|---:|---:|---|
| graphs off (default) | 241.6 | ~81 ms | correct |
| graphs **forced on** | 244.0 | ~81 ms | correct, no errors |

**0% improvement.** The decode is not launch-gap-bound, so graphs have no slack to recover. (The change was
reverted — it's not worth carrying.)

## Finding 3 — the wall is MoE GEMM efficiency

`nvidia-smi dmon` during steady-state decode:

```
SM utilization  ~61%   (peak 99%)
MEM utilization ~22%   (peak 40%)
```

Neither compute nor memory bandwidth is saturated. The forward is dominated by the **MoE expert matmuls**
(`mul_mat_q` / `MUL_MAT_ID`, ~62% of GPU kernel time in the nsys trace). At a 256-token canvas the work is
**many small per-expert grouped-GEMMs** — low arithmetic intensity, poor occupancy, neither resource pegged.
That's a kernel-efficiency limitation, not something flags, CUDA graphs, or the sampler can move.

nsys kernel breakdown (n=256, 8 steps):

| kernel | share | note |
|---|---:|---|
| `mul_mat_q` (Q4_K/Q5_0/Q8_0/Q6_K) | ~62% | MoE expert matmuls — the wall |
| `cutlass h16816gemm` | ~3% | dense GEMM, 1/step |
| `soft_max_f32` | ~3% | non-causal canvas attention, 1/step |
| `diffusion_dense_sample_kernel` | ~3% | on-device sampler, 1/step |
| `rms_norm`, `cpy`, `quantize`, … | rest | hundreds of tiny kernels |

## Finding 4 — the MoE GEMM shape, and why no path/kernel switch helps

The model: **128 experts, top-8 per token**, 30 layers, embedding 2816, expert FFN 704, expert weights
stored Q8_0/Q5_0. At a 256-token canvas:

```
256 tokens × 8 experts = 2048 token-expert pairs ÷ 128 experts ≈ 16 tokens per expert
```

So every MoE matmul is a **grouped-GEMM with M≈16 rows per expert** (K=2816→N=704 and back), ×3 (gate/up/down)
×30 layers = ~90 tiny grouped-GEMMs per step. M≈16 is the small-batch regime where neither the integer MMQ
kernel nor a tensor-core GEMM reaches good occupancy — matching the SM ~61% / MEM ~22% measurement.

We A/B'd the matmul path (warmed up, 3 runs each, n=512/1024):

| path | tok/s |
|---|---:|
| default (auto heuristic) | ~243 |
| `GGML_CUDA_FORCE_MMQ=1` | ~244 |
| `GGML_CUDA_FORCE_CUBLAS=1` (dequant + tensor-core) | ~243 |

**No difference.** (An early un-warmed run showed the default ~20% slower — that was a cold-start artifact,
not a real effect. Always discard a warmup run.) The auto-selection is already optimal; the wall is the
M≈16 grouped-GEMM shape itself, not the path chosen to run it.

## What a real win would require

- **More efficient batched-MoE GEMM** at moderate batch (better expert grouping / tiling so the 256-token
  canvas keeps the SMs busy). This is the actual lever — and a deep, correctness-sensitive kernel project.
- **Lower-precision weights** (e.g. an IQ3/IQ2 requant) to cut the bytes the MoE matmuls read.

Both are upstream-scale. llama.cpp also [does not accept predominantly AI-generated PRs](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md),
so any kernel work here would need to be human-authored.

## Reproduce the measurements

- Per-step decode/sampler split: add the `std::chrono` timers shown above around `llama_decode` and the
  sampler in `examples/diffusion/diffusion.cpp`, gate the print on an env var, rebuild.
- Kernel breakdown: `nsys profile --trace=cuda -o prof <run>` then `nsys stats --report cuda_gpu_kern_sum prof.nsys-rep`.
- Utilization: `nvidia-smi dmon -s u` during a run; compare the `sm` and `mem` columns.
