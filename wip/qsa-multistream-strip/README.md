# QSA Multistream Prefill Query Stripping (`wip/qsa-multistream-strip-r635`)

## Target Base
- **Base commit**: `v20-9c6a37dab-r635` (`870e8def`, `llama.cpp` `9c6a37dab`, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`).
- **Companion PR**: `#648` (`wip/kq-mask-derived-multistream`, which covers standard `FLASH_ATTN_EXT`).

## Summary
Enables QSA prefill query stripping (`qwen4exp_query_strip`) when `n_stream > 1` (for example, `-np 2` / `-np 3` without `--kv-unified`), while fixing pre-existing non-contiguous view stride bugs in both `ggml/src/ggml-cuda/indexer-topk.cu` and `ggml/src/ggml-cpu/ops.cpp`:
- Derives `q_pos_s`, `q_col_s`, `blk_idx_s`, `blk_tail_s`, `add_s1`, and `add_ss` from real byte strides (`nb[1]/nb[2]/nb[3]`) instead of assuming contiguous `s * n_tps`.
- Keeps causal block trimming (`qwen4exp_score_key_limits`) explicitly disabled for `n_stream != 1`, so per-strip scoring is **0-ULP bit-identical** to unstripped scoring.
- Passes per-strip `n_query` to `lightning_indexer_op_supported`.

## Kill Switch & Isolation
- Default **ON**.
- Kill switch: **`LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0`** restores exact pre-patch behavior (`n_stream > 1 -> n_tokens`).
- Also obeys `LLAMA_QSA_SCORE_STRIP=0`.
- Zero hub headers touched; zero `gate-*.sh` collisions; decode/verify band (`n_tps <= 8`) untouched.

## Files in Patch (`5 files, +645/-37`)
- Patch file: `0001-qsa-multistream-strip-r635.patch` (`45405` bytes, SHA-256 `60b5eb3838e5b90dfe2c17ab8212f2221790aa56b89a8674acd76cd371ea1d15`)
- Modified/added files:
  - `src/models/qwen4exp.cpp`
  - `ggml/src/ggml-cuda/indexer-topk.cu`
  - `ggml/src/ggml-cpu/ops.cpp`
  - `tests/test-qsa-multistream-strip.cpp`
  - `tests/CMakeLists.txt`

## CPU, 3-Arch Compile & `gfx1201` ISA Verification
- 3-arch ROCm `clang++` (`gfx1100`, `gfx1151`, `gfx1201`) on `indexer-topk.cu`: `RC=0`, `+0` new warnings.
- `gfx1201` `.s` audit: all 14 kernel entries `0 B` scratch, `0` VGPR spills, `0` SGPR spills.
- MSVC 2022 (`/utf-8`) on `qwen4exp.cpp` & `ops.cpp`: `RC=0`, `0` warnings on edited lines.
- Host CTest UT `test-qsa-multistream-strip.cpp` (Clang `-Wall -Wextra -Werror` & MSVC `/W4 /WX`): PASS `RC=0`, `--falsify RC=1`.

## Dual-R9700 (`gfx1201`) Real-Silicon Verification (`Qwen3.8-Flash-Next IQ3_S` + MTP-4, same binary)
- `test-backend-ops -b ROCm0`: `INDEXER_TOPK` **`14/14` PASS**, `LIGHTNING_INDEXER` **`374/374` PASS**.
- **`131K -np 2 -b 6144 -ub 6144` (without `--kv-unified`, ON vs OFF)**:
  - `CompBuf`: **`-281.74 MiB`** (`5891.19 -> 5609.45 MiB`, within `0.04 MiB` of `--kv-unified` `5609.41 MiB`)
  - `L1` resident: **`+279.6 MiB`** (`47039.9 -> 47319.5 MiB`, exact match to `--kv-unified`)
  - Donor L1 slots `min`: **`286 -> 341`** (**`+55` slots**)
  - Sizing `loss`: **`0.0462 -> 0.0145 pp`** (**`-69%`**)
  - `evict`: **`714 -> 456`** (**`-36%`**); `h2d`: **`1.6 -> 0.9 MiB/tok`** (**`-44%`**)
- **True Concurrent Multi-Stream Multi-Strip (`32K -np 2` & `-np 3`, non-divisible `1300-1550` tok prompts)**:
  - `32K -np 2`: `CompBuf` **`-70.47 MiB`** (`5589.27 -> 5518.80 MiB`).
  - `32K -np 3`: `CompBuf` **`-35.53 MiB`** (`5554.76 -> 5519.23 MiB`); all 3 concurrent streams faster (`120.83 / 80.88 / 83.67` vs `68.43 / 68.42 / 71.36 t/s`), `seq_a == conc_a` and `seq_b == conc_b`.
- **Exact `0-ULP` SHA-256 Parity**: **`12/12` (100%)** (`Q1==Q2==Q3`, `Q4==Q5`, `Q6==Q7`), `0` errors, `0` asserts, `0` `ALLOC_FAILED`, frozen prior unchanged.
