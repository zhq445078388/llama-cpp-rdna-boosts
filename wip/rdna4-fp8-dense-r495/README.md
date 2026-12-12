# RDNA4 Opt-In FP8 E4M3 WMMA Dense GEMM & Fused SwiGLU (`r495`)

Opt-in (default OFF) RDNA4-only FP8 E4M3 WMMA prefill path for quantized dense weights (`Q4_K`, `Q6_K`, `Q8_0`), delivered as a `git format-patch` cut cleanly against **`v19-8e821c729-r495`** (`tree 4ad82641053fd6501d25865e4a1606364facaf7c`) with zero offset and zero fuzz.

> **Opt-in only — cannot be enabled by default.** E4M3 quantization of weights and activations introduces ~`0.005–0.008` mean KLD (`~94.5–95.8%` same top-p), exceeding the repository's default prefill-logit gate (`0.005` / `98.0%`). All default (env-unset) code paths, decode/verify bands, non-HIP builds, and non-RDNA4 architectures remain untouched.

> **Architecture scope: RDNA4 (`gfx1200`/`gfx1201`) only.** FP8 WMMA also exists on CDNA4 with different intrinsics; this patch targets RDNA4 only (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`). On `gfx1100`, `gfx1151`, and other non-RDNA4 targets the translation units compile cleanly and the host predicate refuses dispatch on the calling context's device.

## Patch

- **`0001-rdna4-fp8-wmma-dense-and-swiglu.patch`** (`ggml/src/ggml-cuda/mmb.cuh`, `mmb.cu`, `ggml-cuda-try-fuse.cu`, `ggml-cuda.cu`)
  - Format: `git format-patch` (applies cleanly with `git am` on `r495` `tree 4ad826410`).
  - **Environment controls**:
    - `GGML_CUDA_MMB_FP8=1`: opt-in master switch (default **`0`** = OFF).
    - `GGML_CUDA_MMB_FP8_GLU=1`: fused dense `gate+up+SwiGLU` tile when `GGML_CUDA_MMB_FP8=1` (default **`1`** = ON; set `0` to run standalone `gate`/`up` FP8 GEMMs).
    - `GGML_CUDA_MMB_FP8_MIN_T=128`: minimum token rows `T` to admit FP8 dense GEMMs (default **`128`**; keeps decode/verify bands `T <= 8` completely untouched).
    - Honours master kill switch `GGML_CUDA_MMB=0` (`mmb_enabled_for_device()` is tested before FP8 admission in both `ggml_cuda_mmb_supported_mm()` and `ggml_cuda_mmb_supported_dense_glu()`).
  - **Device & mixed-arch safety**:
    - Admission resolves the target device from the calling context (`ctx.device`, following `mmb_cfg_for_device()`), refusing non-RDNA4 devices on the host before dispatch, with defense-in-depth `GGML_ASSERT(GGML_CUDA_CC_IS_RDNA4(...))` in both launchers so the empty non-RDNA4 kernel branch can never execute.
  - **Per-row static weight scaling & buffer lifetime**:
    - `sw[M] = 448 / amax`, `inv_sw[M] = amax / 448` computed once per static weight tensor and pre-multiplied into block `d`/`dmin`. This prevents overflow/clipping of the row maximum; values below the E4M3 subnormal floor flush to zero.
    - `g_mmb_fp8_wscale` is keyed on `(device, buffer, data, data_bytes, M, K, type)` and invalidated/freed immediately on buffer destruction (`ggml_backend_cuda_*_free_buffer`) and in-place tensor writes (`set_tensor` / `memset_tensor`), preventing stale scale reuse across sequential model loads in the same process. When `g_mmb_fp8_wscale` is empty (default), the hooks short-circuit on a single relaxed atomic load.
  - **Activation quantization & kernels**:
    - Single-pass zero-scratch per-token dynamic activation quantization (`mmb_cvt_f32_fp8_row_1pass_kernel`, 512 threads, unrolled VGPR buffer for `K <= 20480`) with mandatory `[-448, 448]` clamp before `__builtin_amdgcn_cvt_pk_fp8_f32` (silicon-verified on `gfx1201`: unclamped `|x| > 448` produces `0x7F`/`0xFF` NaN).
    - 20 KiB LDS (`BK=64`) dense tile (`128x128`, 4 wave32s, 3 WGs/CU) + fused dense `gate+up+SwiGLU` tile (`64x128`, 4 wave32s, 3 WGs/CU), overlapped `Q4_K`/`Q8_0` prefetch, aligned `uint32_t` `Q6_K` loader. All 6 kernels compile with **0 VGPR spills and 0 scratch**.
  - **`-lv 4` / `GGML_LOG_INFO` census**:
    - Emits one summary line per device at context teardown when `GGML_CUDA_MMB_FP8=1` (silent when unset):
      ```text
      mmb_fp8: dev=0 mmb=1 glu=1 min_t=128 gemms=1588 dense=1084 (q4k=832 q6k=252 q80=0) glu_pairs=252 (q4k=252 q6k=0 q80=0) wscale=397 act_cvt=1016 act_hit=320 declined_type=0
      ```
    - If a quantized dense weight at `T >= min_t` is declined because its type is not `Q4_K`/`Q6_K`/`Q8_0` (e.g., `Q5_K` or `IQ4_XS` in mixed dynamic quants), `declined_type` reports both the count and the declined type names.

*(Note: Patch `0002` from PR #488 v1 — the unrotated FP8 wire on the internal AllReduce chain — was dropped per review: on Linux the copy-engine chain already carries large tensors and `GGML_CUDA_ALLREDUCE=q8ce` with Hadamard rotation achieves 2.4x lower KLD.)*

## Benchmarks (`v19-8e821c729-r495`, clean single-variable A/B)

- **Host**: Windows 11 26300, 2x AMD Radeon AI PRO R9700 (`gfx1201`), ROCm 10.0 / Adrenalin 26.11.2.
- **Command**: `llama-bench -fa 1 -b 2048 -ub 2048 -p 2048 -n 0 -r 3 -ngl 99` (1-GPU: `HIP_VISIBLE_DEVICES=0`; 2-GPU: `-sm tensor`).
- **Full GPU/ROCm environment**: no `GGML_*`, `LLAMA_*`, `HSA_*`, or `AMD_*` vars set except the single tested knob (`GGML_CUDA_MMB_FP8`, `GGML_CUDA_ALLREDUCE`) and explicit `ROCBLAS_USE_HIPBLASLT` (`1` vs `0`) noted below.
- **Model tensor composition (2D `blk.*` weights)**:
  - `Qwen3.8-27B-Q4_K_M.gguf` (`15.65 GiB`, standard llama.cpp `Q4_K_M`): `438 x Q4_K` + `66 x Q6_K` (`100%` covered by `Q4_K/Q6_K/Q8_0`; `declined_type=0`).
  - `Qwen3.8-27B-Q6_K.gguf` (`20.88 GiB`): `504 x Q6_K` (`declined_type=0`).
  - `Qwen3.8-27B-Q8_0.gguf` (`27.04 GiB`): `504 x Q8_0` (`declined_type=0`).

### 1-GPU Dense (`Qwen3.8-27B`, `pp2048`, `r=3`)

| Model | `ROCBLAS_USE_HIPBLASLT` | Default (`FP8=0`) | `GGML_CUDA_MMB_FP8=1` | Delta | Census (`r=3`, 4 passes) |
| --- | :---: | ---: | ---: | ---: | --- |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`) | `1` | `1,683.52 ± 37.90` | **`2,272.72 ± 77.02`** | **`+35.0%`** | `gemms=1588 (q4k=832+2*252, q6k=252) declined=0` |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`) | `0` | `1,420.08 ± 27.96` | **`2,200.51 ± 16.76`** | **`+55.0%`** | `gemms=1588 declined=0` |
| `Qwen3.8-27B-Q6_K` (`20.88 GiB`) | `1` | `1,658.89 ± 22.32` | **`2,034.04 ± 27.67`** | **`+22.6%`** | `gemms=1588 (q6k=1084+2*252) declined=0` |
| `Qwen3.8-27B-Q6_K` (`20.88 GiB`) | `0` | `1,146.98 ± 25.31` | — | — | (MMQ baseline without r483 hipBLASLt route) |
| `Qwen3.8-27B-Q8_0` (`27.04 GiB`) | `1` | `1,667.32 ± 56.03` | **`2,268.35 ± 46.12`** | **`+36.0%`** | `gemms=1588 (q80=1084+2*252) declined=0` |

- **Decode (`tg128`, `27B-Q4_K_M`)**: `34.41 ± 0.01` (`FP8=0`) vs `34.18 ± 0.03` (`MMB_FP8=1`, census `gemms=0 wscale=0` — FP8 path completely inert during decode).
- **Fused GLU ablation (`27B-Q4_K_M`, `r=1`)**: `GLU=1` `2,267.57 t/s` (`glu_pairs=126`) vs `GLU=0` `2,173.95 t/s` (`glu_pairs=0`, **`+4.3%`** from fusion).
- **Kill switch (`GGML_CUDA_MMB=0 GGML_CUDA_MMB_FP8=1`)**: census confirms `mmb=0 gemms=0 dense=0 glu_pairs=0 wscale=0`.
- **Sequential multi-model reload in one process (`llama-bench -m Q4_K_M -m Q6_K`)**: both models build fresh `wscale=397` after buffer-free invalidation with no crash or stale scales.

### 2-GPU Tensor Parallel (`Qwen3.8-27B-Q4_K_M`, `-sm tensor`, `pp2048`, `r=3`, Windows WDDM)

| AllReduce mode | Default (`FP8=0`) | `GGML_CUDA_MMB_FP8=1` | Delta |
| --- | ---: | ---: | ---: |
| Default (`auto`, CE BF16 wire) | `1,506.40 ± 7.86` | `1,603.74 ± 12.56` | `+6.5%` |
| `GGML_CUDA_ALLREDUCE=q8ce` | `1,592.92 ± 3.48` | **`1,830.13 ± 36.06`** | **`+14.9%`** (`+21.5%` vs default) |

*(On Linux ROCm 10.2 with P2P copy-engine, `@stew675` measured `q8ce + MMB_FP8=1` at `2,599 t/s`, `+10.5%` over default.)*

## Quality / KLD Parity

- Reference box (`@stew675`, `gate-prefill-logits.sh`, 27B ctx 512, 10 chunks, 1 device):
  - `Q8_0`: mean KLD `0.007256`, same top-p `94.47%`
  - `Q4_K_M`: mean KLD `0.005306`, same top-p `95.77%`
- Local `llama-perplexity --kl-divergence` (4 x 2048 = 8,192 tokens, 1 device):
  - `Q4_K_M`: PPL `6.7500 -> 6.7810` (`+0.46%`), mean KLD `0.007639 ± 0.000296`, same top-p `95.31%`, Cor(ln PPL) `99.88%`
  - `Q8_0`: PPL `6.6718 -> 6.7184` (`+0.70%`), mean KLD `0.007644 ± 0.000262`, same top-p `95.11%`, Cor(ln PPL) `99.85%`
- 2K needle-in-haystack (`ZETA-9482-OMEGA`, greedy): 100% recalled; multi-step arithmetic (`347 * 289`): identical (`100283`).
