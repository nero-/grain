# grain

Native MSL 4.1 (`MTLLanguageVersion4_1`) + `MetalPerformancePrimitives` GPU kernel library for `superalloy` (1:1 role of `flashinfer` / `b12x` in Hyperflare). `grain` is the leaf repository in the 3-repo DAG and must never import `superalloy` or `alloys`.

## Non-Negotiable Kernel Gate (4 Artifacts Required Before Reporting Done)

1. **Reference parity** against an FP64 or verified PyTorch reference at rows `1, 8, 64, 512, 2048`.
2. **Boundary shape sweep** covering `tile ± 1`, `N % 32 ± 1`, and `K % 256 ± 64`.
3. **Poisoned-buffer replay** zeroing/poisoning every disposable scratch region before replay to expose uninitialized-state reads.
4. **Measured roofline report** against the local machine's measured streaming bandwidth and `matmul2d` compute ceilings (never spec-sheet peaks).

## Hardware & SDK Rules

- Target macOS 27.2+ Metal 4 with **`MTLCompileOptions.languageVersion = MTLLanguageVersion4_1`** (`MTLLanguageVersion4_0` lacks `metal_fp4`/`fp8`/`UE8M0`/`tensor_blockwise`). `MTL4Compiler` + `MTL4PipelineDataSetSerializer` (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries` only; never OR `CaptureDescriptors` when flushing an archive) → fat `[air64 + applegpu]` `MTL4Archive` (loaded via `newLibraryWithURL:` + `newArchiveWithURL:`) works under Command Line Tools without Xcode.
- Honor silicon-verified macOS 27.2.1 SDK constraints:
  - Multi-plane `MTLTensor` and inline `tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>` auxiliary scales support `UE8M0` at block factor `(32, 1)` only (OCP MXFP4/MXFP8), and `MPPTensorOpsMatMul2d` requires `transpose_left == false` and **`transpose_right == true` (NT `[N, K]` layout)** whenever an operand carries scale planes.
  - `metal_fp4_e2m1_format` and `metal_fp8_e4m3_format` pair with `half` (or same-type FP4/FP8) in `matmul2d`, not `bfloat`; to preserve BF16 dynamic range on `half × metal_fp4_e2m1_format`, always apply a per-row power-of-two `bfloat → half` exponent pre-scale and rescale in the `cooperative_tensor<float>` epilogue (`cT.is_valid_element(i)` with `#pragma clang loop unroll(full)`, setting `requiredThreadsPerThreadgroup`). `int4b_format` pairs with `int8_t` (`int32_t` accum; unsigned `q` flipped via `q ^ 0x8` requires bias shift `B' = B + 8·S`), `bfloat`, and `half`.
  - Sub-byte and 1-byte `MTLTensor` / `tensor_inline` rows require innermost dim `K` multiple of 32, plane buffer offsets aligned to 128 bytes, and outer `strides[1]` aligned to 128 bytes (`S_elems = align_up(K, 256)` for 4-bit, `align_up(K, 128)` for 8-bit); when `S_elems > K` (e.g., `K = 2880 → 3072`), the `UE8M0` scale plane's physical row stride must equal `S_elems / 32` bytes (`96 B`), not `K / 32`.
  - Every kernel indexing `ContinuationPool` must take an explicit 64-bit `row_stride` (`ulong(row) * ulong(row_stride) + col`) and guard writes on `active && slot > 0` to keep null row `0` immutable.
- Never extrapolate a kernel win from one chip (e.g., M5 Pro 20-core) to another (M5 Ultra 80-core) without a per-chip tuning table.
- No environment-variable behavior toggles.
