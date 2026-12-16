# llama.cpp on an NVIDIA Kepler GPU under macOS (GT 750M, MacBook Pro 2013)

Experimental branch. It makes the llama.cpp Metal backend run on an old Mac with an
NVIDIA GeForce GT 750M (Kepler, 2 GB) under macOS 11 Big Sur, and documents what helps
and what does not. Upstream llama.cpp does not support this hardware (official Intel
builds ship with Metal disabled). None of this is meant for upstream.

Test machine: MacBook Pro Retina 15" late 2013, Intel Core i7-4960HQ (4 cores, AVX2),
16 GB RAM, Intel Iris Pro + NVIDIA GT 750M 2 GB GDDR5, macOS 11.7.11.
Model used for the numbers: Gemma 4 E4B instruct, Q4_K_M (4.6 GB).

## TL;DR

| What | Result |
|---|---|
| Metal backend, `-ngl 0`, `GGML_METAL_EMU_SIMD=1` | **prompt processing +20%** (pp512: 21.5 vs 17.9 tok/s), generation unchanged (~5 tok/s) |
| Layers offloaded to the GPU (`-ngl > 0`) | generation much slower (~1 tok/s): upstream mat-vec kernels reach 3-10 GB/s on Kepler |
| `ksplit`: CPU and GPU share each Q4_K mat-vec | 5.3-5.7 tok/s vs 6.5 tok/s CPU-only (tg64): **net loss** |

Use the Metal build with `-ngl 0` to get faster prompt processing. For generation, the CPU alone is best on this machine.

## Build

Use the macOS 11.3 SDK. The Command Line Tools for Big Sur ship clang 12 with a 12.1 SDK whose `NSBundle.h` does not compile with clang 12.

```sh
cmake -B build-metal -DCMAKE_OSX_SYSROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX11.3.sdk \
      -DGGML_METAL=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j8

GGML_METAL_EMU_SIMD=1 ./build-metal/bin/llama-server -m model.gguf -t 4 -ngl 0
```

## What was wrong, and the fixes (Metal backend)

1. **Crash `GGML_ASSERT(buf_src)`**: `newBufferWithBytesNoCopy` returns nil on a discrete GPU when the host pointer is not page aligned. Fix: fall back to a copying buffer (`newBufferWithBytes`), or a staging buffer for reads. Same crash as upstream issue #26949 (AMD GPU); upstream PR #29814 fixes the root cause for the get path.
2. **No SIMD-group reductions.** The GT 750M and the Iris Pro report `MTLGPUFamilyMac1` only. On this driver `simd_sum`, `simd_max`, `simd_min`, `quad_sum`, prefix sums, `simd_ballot` and `simd_all/any` fail at pipeline creation ("Unhandled constant"). `simd_shuffle`, `simd_shuffle_xor/up/down` and `simd_broadcast` work, and the SIMD width is 32. Fix: with `GGML_METAL_EMU_SIMD=1`, `simd_sum/max/min` are emulated with a 5-step `simd_shuffle_xor` butterfly, and kernels that need prefix sums or ballots (argsort, top-k, cumsum) stay on the CPU. See `probes/simd2.m`.
3. **Stale threadgroup memory (driver compiler bug).** The NVIDIA Metal compiler reuses a threadgroup-memory load from before a `threadgroup_barrier()` instead of reading the new value. Example: a two-pass reduction (norm) returned 147 instead of 274. Adding barriers or memory flags, or changing the Metal language version (2.0 to 2.3), does not help. Making the pointer `volatile` does. Fix: the `threadgroup` qualifier in the kernels became `GGML_TG`, which expands to `volatile threadgroup` under `GGML_METAL_EMU_SIMD`. Files that use simdgroup-matrix kernels (`mul_mm`, `fa_*`, `conv`, `ssm`, `fa_aux`) keep the plain qualifier, because the volatile builtins do not exist and Kepler cannot run those kernels anyway. See `probes/norm3.m`.

With these fixes, `test-backend-ops` passes on the GPU for SOFT_MAX, ROPE, GET_ROWS, SET_ROWS, SCALE, GELU and CONT (100%), and for MUL_MAT (2678/2680), ADD, MUL and CPY. RMS_NORM fails only for odd-size views. The few other failures use huge grids (65536+ rows), probably above Kepler grid limits. Flash attention is not supported. Greedy generation gives coherent text that diverges slightly from the CPU (different summation order).

## Why generation is not faster

- **Raw bandwidth is there**: a streaming read kernel reaches **66 GB/s** from VRAM (the CPU gets ~15 GB/s from DDR3).
- **Upstream Q4_K mat-vec kernels reach 3-10 GB/s** on Kepler. They are tuned for Apple GPUs: byte loads of block headers, divergent scale decoding, int-to-float conversions (slow on Kepler).
- **Custom Kepler kernels** (`probes/q4k_v3.m`, `probes/q4k_v4.m`) are verified against a CPU reference:
  - v2 decodes nibbles with a "magic float" (`as_type<float>(0x4B000000 | bits) - 2^23`) instead of an int-to-float conversion;
  - v3 decodes the scales cooperatively across lanes (one sub-block per lane, then a shuffle);
  - v4 uses a repacked layout: a continuous 4-bit stream, plus `half2 (d*scale, dmin*min)` per 32 weights.
  They reach 14-18 GB/s (v3) and 17-23 GB/s (v4) on a warm GPU. That is only about 1.5x the CPU, so moving layers to the GPU cannot win much, because llama.cpp runs layers one after the other.
- **GPU clocks**: the driver lowers the GT 750M clocks when the GPU is not 100% busy. Measured bandwidth depends heavily on what ran before. A kernel with 300 us idle gaps decays from 13.5 to 8.9 GB/s within 4 s. Always warm up the GPU before you measure (`probes/bw3.m`, `probes/q4k_filler.m`).

## ksplit (experimental): CPU + GPU on the same mat-vec

`ggml/src/ggml-cpu/ksplit.mm` is a CPU "extra buffer type", like `CPU_REPACK`. For Q4_K weights it keeps a host copy and uploads a share of the rows to the GPU in the v4 layout. On each single-token mat-vec, the CPU threads compute their rows while the GPU computes the rest. It needs no scheduler change, and it is built only with `-DGGML_METAL=OFF -DGGML_CPU_KSPLIT=ON`.

```sh
cmake -B build-ksplit -DCMAKE_OSX_SYSROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX11.3.sdk \
      -DGGML_METAL=OFF -DGGML_BLAS=ON -DGGML_NATIVE=ON -DGGML_CPU_KSPLIT=ON -DCMAKE_BUILD_TYPE=Release
GGML_KSPLIT=1 ./build-ksplit/bin/llama-bench -m model.gguf -t 4 -p 0 -n 64
```

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `GGML_KSPLIT_FRAC` | 0.4 | Share of the rows computed by the GPU |
| `GGML_KSPLIT_MIN_MB` | 8 | Minimum tensor size for GPU work |
| `GGML_KSPLIT_VRAM_MB` | 1500 | GPU memory budget |
| `GGML_KSPLIT_FILLER` | 200 | Size of the keep-busy filler kernel (0 disables it) |
| `GGML_KSPLIT_FILLER_QUEUE` | 3 | Filler kernels in flight |
| `GGML_KSPLIT_PROF` | off | Print per-call timing |
| `GGML_KSPLIT_SELFTEST` | off | Run a kernel benchmark at startup |

The output matches the CPU-only build token for token. It is still slower:

| Configuration | tg64 |
|---|---|
| CPU only (CPU_REPACK) | 6.5 tok/s |
| ksplit, GPU share 0.6, no filler | 3.6 tok/s (GPU at ~7 GB/s because of low clocks) |
| ksplit + pipelined keep-busy filler, GPU share 0.4, tensors >= 8 MB (defaults) | 5.3-5.7 tok/s (varies with GPU clock state between runs) |

The causes, measured in-process:
1. Even with a filler queue, in-situ GPU throughput stays at ~10.5 GB/s, below the CPU's ~14.7 GB/s.
2. Each GPU call has a fixed cost of ~0.1-0.15 ms (x upload, launch, completion).
3. Locking the GPU at its maximum clocks would need edits to the AppleGraphicsPowerManagement kext, which means disabling SIP. Not tried.

## Probes

`kepler/probes/*.m` are standalone Objective-C++ tests. Build one with:

```sh
clang++ -std=c++17 -x objective-c++ -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX11.3.sdk \
        -framework Metal -framework Foundation probes/q4k_v4.m -o q4k_v4 && ./q4k_v4
```

- `simd2.m`: which SIMD-group functions work on the GPU, and a check of the shuffle-based emulation
- `norm3.m`: reproduces the stale threadgroup load and the workarounds (`volatile` works, barriers do not)
- `bw3.m`: VRAM bandwidth after warm-up, single and batched
- `q4k_v3.m`, `q4k_v4.m`: Kepler-tuned Q4_K mat-vec kernels, checked against a CPU reference
- `q4k_filler.m`: GPU clock decay with idle gaps, and the keep-busy filler that prevents it
