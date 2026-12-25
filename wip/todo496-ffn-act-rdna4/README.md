# TODO #496 Step 4: RDNA4 FFN Activation F32 & MMB Q8_1 Fusion (`v20-9c6a37dab-r635`)

## Target Base
- **Branch / Base**: `v20-9c6a37dab-r635` (`870e8def`, `llama.cpp` `9c6a37dab`, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`)
- **Scope**: Upstream `TODO #496` Step 4 for RDNA4 (`gfx1200`/`gfx1201`)
- **Patch**: `0001-todo496-ffn-act-rdna4-r635.patch` (`30729` bytes, SHA-256 `a902d1f7d6e7deea5694150696145aa2b0c09e230dc9c60a3b3d80a03a5bdcef`)

## Summary
Ports `ggml_cuda_ffn_act_f32_try_fuse` (`SCALE -> TANH -> SCALE -> RELU -> SQR` 5-op F32 fusion) and `mmb_ffn_act_q8_1_impl` (fused `MMB Q8_1` activation cache with `need_dst = false` F32 output elision when `mm` is sole consumer) to RDNA4 while keeping existing RDNA4 decode MMVQ fusion (`ggml_cuda_ffn_act_q8_1_try_fuse`, `GGML_CUDA_FFN_ACT_Q8_1`) untouched and strictly prioritized first.

Also adds two safety guards:
- `!(sq->flags & GGML_TENSOR_FLAG_OUTPUT)` before `need_dst = false` output elision.
- `ctx.capturing || !ctx.stream_context().concurrent_events.empty()` early return in `mmb_ffn_act_q8_1_impl`.

## Kill Switches & Isolation
- **Default ON on RDNA4**:
  - `GGML_CUDA_FFN_ACT_F32_RDNA4=0` disables the RDNA4 F32 activation fusion path.
  - `GGML_CUDA_MMB_FFN_ACT_Q8_1_RDNA4=0` disables the RDNA4 MMB `Q8_1` activation cache fusion path.
  - Also honors global `GGML_CUDA_FFN_ACT_F32=0` and `GGML_CUDA_MMB_FFN_ACT_Q8_1=0`.
- **Architecture isolation**: RDNA3.5 unchanged for normal execution (gains capture/concurrent guard), RDNA3.0 inert, `0` hub headers, `0` `gate-*.sh` collisions.

## Files in Patch (`5 files, +594/-13`)
- `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`
- `ggml/src/ggml-cuda/mmb.cu`
- `tests/test-backend-ops/fusion.cpp` (`test_ffn_act_mm`)
- `tests/test-mmb-ffn-act-rdna4.cpp`
- `tests/CMakeLists.txt`

## Verification

### CPU, 3-Arch Compile & `gfx1201` ISA
- **Cross-family L3 Review R1 (`DeepSeek Flash max`)**: **PASS (`0 P0 / 0 P1 / 0 P2 / 3 advisory`)**.
- **3-arch ROCm `clang++` (`gfx1100`, `gfx1151`, `gfx1201`)**: `RC=0`, `+0` new warnings.
- **`gfx1201` `.s` ISA**: `mmb_ffn_act_q8_1_kernel<true/false>` (`23/18` VGPR) and `ffn_act_f32_kernel` (`7` VGPR) all `0 B` scratch, `0` spills, `0 B` LDS.
- **Host CTest UT `test-mmb-ffn-act-rdna4.cpp`** (Clang `-Wall -Wextra -Werror` & MSVC `/W4 /WX`): PASS `RC=0`, `--falsify RC=1`.

### R9700 (`gfx1201`) Real-Silicon Verification
- `test-mmb-ffn-act-rdna4.exe`: PASS `RC=0`, `--falsify RC=1`.
- `test-backend-ops -b ROCm0 -o FFN_ACT_MM` (`{Q8_0, Q5_0, IQ4_NL} x m={1, 4, 128, 256}`): **`12/12` PASS across all 5 switch regimes** with `GGML_CUDA_MMB_LOG=1` proving exact cache handoff:
  - Default ON & Decode-OFF (`GGML_CUDA_FFN_ACT_Q8_1=0`): **`act_cvt=0, act_hit=6`** (6/6 prefill MMB shapes hit fused cache, 0 extra quantize calls).
  - `MMB_FFN_ACT_Q8_1_RDNA4=0`, `FFN_ACT_F32_RDNA4=0`, and All-OFF: **`act_cvt=6, act_hit=0`**.
- Full `test-backend-ops -b ROCm0 -o MUL_MAT_FUSION` regression: **`2105/2105` PASS (`3/3` backends)**.
