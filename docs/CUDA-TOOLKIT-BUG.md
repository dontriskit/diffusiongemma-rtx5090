# The CUDA toolkit mismatch that breaks DiffusionGemma (and other CUDA apps) on Blackwell

If you build llama.cpp's DiffusionGemma PR on a Blackwell consumer GPU (sm_120: RTX 50-series,
RTX PRO 6000 Blackwell) and it **crashes before generating a single token** with:

```
ggml_cuda_compute_forward: SOFT_MAX failed
CUDA error: invalid argument
  in function ggml_cuda_compute_forward ... ggml-cuda.cu
```

…or the same `invalid argument` in `ggml_cuda_mul_mat_q` / `mm_ids_helper` (the MoE path, with `-fa on`),
this document is for you. **It is not an sm_120 kernel bug. It is a build/link mismatch, and it has a one-line fix.**

## TL;DR fix

Pin **both** the CUDA compiler and the toolkit root to the *same* CUDA ≥ 13.0 when configuring:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.2 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
  -DLLAMA_CURL=OFF
```

Then verify the binary links the matching runtime:

```bash
ldd build/bin/llama-diffusion-cli | grep cudart
# MUST be: libcudart.so.13   (NOT libcudart.so.12)
```

## What actually goes wrong

On a typical Ubuntu box you can easily have **two** CUDA installs:

- a modern toolkit you point `nvcc` at, e.g. `/usr/local/cuda-13.2` (headers + `libcudart.so.13`)
- the distro's older CUDA runtime in `/usr/lib/x86_64-linux-gnu` / `/usr/local/cuda-12` (`libcudart.so.12`, from CUDA 12.4)

CMake's `FindCUDAToolkit` resolves the *libraries* independently of `CMAKE_CUDA_COMPILER`. If it picks the
system path, you get a Frankenstein build: **compiled against CUDA 13 headers, linked against the CUDA 12 runtime.**

`cudaGetDeviceProperties()` fills a `cudaDeviceProp` struct whose **field layout differs between CUDA 12 and 13**.
The code reads `prop.sharedMemPerBlockOptin` at the CUDA-13 offset, but the CUDA-12 runtime wrote the struct in
the CUDA-12 layout → you read **garbage**. Concretely, on a 5090 Laptop we measured:

```
sharedMemPerBlockOptin = 4294967297   (= 0x1_0000_0001, i.e. 2^32 + 1)   # should be 101376
```

ggml then does, before each shared-memory kernel:

```c
cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smpbo); // smpbo = garbage
```

The attribute value is an `int`, so `4294967297` truncates to `1`. The kernel's dynamic-shared-memory limit is
now corrupt, and the subsequent launch is rejected with `cudaErrorInvalidValue` — surfaced as
`SOFT_MAX failed: invalid argument`. The MoE expert-routing matmul (`mm_ids_helper`) fails the same way.

## How it was diagnosed (so you can verify on your machine)

1. `compute-sanitizer` pinned the failure to the softmax launch's dynamic shared memory — but the request was
   only 256 bytes (well under any limit), which made no sense.
2. A standalone CUDA program built with the *same* nvcc read `sharedMemPerBlockOptin = 101376` correctly and
   launched shared-memory kernels fine → the GPU/driver are healthy; only the *app* misreads the property.
3. Instrumenting `soft_max_f32_cuda` to print `smpbo` showed `4294967297` — garbage.
4. `ldd` revealed `libcudart.so.12` (the smoking gun): 13.2 headers + 12.4 runtime.
5. Rebuilding with `-DCUDAToolkit_ROOT=/usr/local/cuda-13.2` → links `libcudart.so.13`, `smpbo = 101376`,
   all kernels launch, generation works.

## Why CUDA 13 specifically (you can't just use 12.x)

On a system with recent glibc, **CUDA ≤ 12.9 headers fail to compile at all** — `cospi`/`sinpi`/`rsqrt`
"exception specification is incompatible" errors from `bits/mathcalls.h`. CUDA 13.x fixed its headers for new
glibc. So on a modern distro the only consistent option is **CUDA 13.x for both headers and runtime**.
(CUDA 12.9 also caps the host compiler at gcc ≤ 14; CUDA 13.2 accepts gcc 15.)

## Generality

This is not DiffusionGemma-specific. Any CUDA app that (a) reads `cudaDeviceProp` fields added/moved in CUDA 13
and (b) is built with mismatched header/runtime versions can misbehave on Blackwell. Always confirm
`ldd <binary> | grep cudart` matches your nvcc's major version.
