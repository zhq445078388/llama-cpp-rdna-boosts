# TODO #496 Step 3: RDNA4 Routed MXFP4 Exact INT8-WMMA Kernel (`r635`)

## Summary

Extends the RDNA4 (`gfx1201`) exact INT8-WMMA routed `MUL_MAT_ID` kernel (`mkqi_iq128_kernel<9, J>`, `J=32` / `J=64`) to `GGML_TYPE_MXFP4` in `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (`+66/-21` LOC in kernel TU, `0` hub headers touched).

- **Base commit**: `870e8def27f0d1615bac991dd2bdfbaef09c8547` (`v20-9c6a37dab-r635`)
- **Patch**: `0001-todo496-routed-mxfp4-rdna4-r635.patch` (`30465` bytes, SHA-256 `EC7F3A59E468D801511DC88C37FC45630240B91D4A695ED7065B9E50066472A6`)
- **Kill switch**: `GGML_CUDA_MOE_KQ_I8_MXFP4=0` restores exact legacy MMQ routing (default `1` on RDNA4)
- **Scope guard**: `ne10 % 128 == 0` (`mkqf_type_uses_128`); non-RDNA4 (`gfx1100`, `gfx1151`) and `k % 128 != 0` cleanly decline to stock MMQ

## CPU-Only & Cross-Family L3 Review

- Review verdict: **PASS** (`P0=0, P1=0, P2=0, P3=4`)
- 3-arch ROCm `clang++` (`gfx1100`, `gfx1151`, `gfx1201`): `RC=0`, `+0` new warnings
- `gfx1201` ISA audit:
  - `J=32`: `97` VGPR / `0 B` scratch / `0` spills
  - `J=64`: `142` VGPR / `0 B` scratch / `0` spills
- Standalone host UT `tests/test-moe-kq-i8-mxfp4.cpp` (registered in `tests/CMakeLists.txt`): Clang + MSVC `/W4 /WX` PASS, `--falsify` `RC=1`

## Real-Silicon R9700 (`gfx1201`) Verification

- Host UT (`test-moe-kq-i8-mxfp4.exe`): `PASS` (`RC=0`), `--falsify` `RC=1`
- `test-backend-ops test -b ROCm0 -o MUL_MAT_ID` (`GGML_CUDA_MOE_KQ_CENSUS=1`):
  - Full suite: `1799/1799 PASS` (`ON`: `f16=131, f16_declined=405` vs `OFF`: `f16=92, f16_declined=444`, exact `+39/-39` conservation)
  - Targeted `-p "type_a=mxfp4"`: `140/140 PASS` (`ON`: `f16=39, f16_declined=21` vs `OFF`: `f16=0, f16_declined=60`)
- Isolated `k % 128 == 0` R9700 perf A/B (`type_a=mxfp4, type_b=f32, b=0`, `f16=66495 ON` vs `0 OFF`):
  - `n_mats=32, n_used=4, m=1792, k=2048`: `n=32` `1.099x`, `n=64` `1.204x`, `n=128` **`1.453x`** (`122.98` vs `178.65 us`), `n=256` **`1.231x`**, `n=512` `1.070x` (`44.62` vs `41.70 TFLOPS`)
  - `n_mats=128, n_used=8, m=768, k=2048`: `n=32` `0.920x`, `n=64` `1.053x`, `n=128` `1.034x`, `n=256` **`1.199x`**, `n=512` **`1.178x`**
  - `n_mats=512, n_used=10, m=512, k=2560`: `n=32` `0.845x`, `n=64` `1.006x`, `n=128` `1.037x`, `n=256` `0.983x`, `n=512` `1.027x`
  - Built-in control `n_mats=32, n_used=4, m=2880, k=2880` (`2880 % 128 == 64`, both decline): `0.998x-1.015x` (noise floor)

## Caveats & Notes

- `k % 128 == 0` excludes `k=2880` (GPT-OSS).
- Very low tokens/expert (`n=32` at `n_mats=128, n_used=8` or `n_mats=512, n_used=10`) trails stock MMQ (`0.845x-0.920x`). Noted transparently for maintainer review and optional min-tokens-per-expert tuning.
