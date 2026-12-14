# grain

Native MSL 4 + `MetalPerformancePrimitives` GPU kernel library for `superalloy` (1:1 role of `flashinfer` / `b12x` in Hyperflare).

## Non-Negotiable Kernel Gate (4 Artifacts Required Before Reporting Done)

1. **Reference parity** against an FP64 or verified PyTorch reference at rows `1, 8, 64, 512, 2048`.
2. **Boundary shape sweep** covering `tile ± 1`, `N % 32 ± 1`, and `K % 256 ± 64`.
3. **Poisoned-buffer replay** zeroing/poisoning every disposable scratch region before replay to expose uninitialized-state reads.
4. **Measured roofline report** against the local machine's measured streaming bandwidth and `matmul2d` compute ceilings (never spec-sheet peaks).

## Hardware & SDK Rules

- Target macOS 27.2+ Metal 4 (`MTL4Compiler` + `MTL4PipelineDataSetSerializer` → `MTL4Archive` works under Command Line Tools without Xcode).
- Honor verified macOS 27.2.1 SDK constraints:
  - Multi-plane `MTLTensor` auxiliary scales support `UE8M0` at block factor 32 only (OCP MXFP4/MXFP8).
  - `metal_fp4_e2m1_format` and `metal_fp8_e4m3_format` pair with `half` in `matmul2d`, not `bfloat`; `int4b_format` pairs with `int8_t`, `bfloat`, and `half`.
  - Sub-byte `MTLTensor` rows require innermost dim multiple of 32 and outer strides/offsets aligned to 128 bytes.
- Never extrapolate a kernel win from one chip (e.g., M5 Pro 20-core) to another (M5 Ultra 80-core) without a per-chip tuning table.
- No environment-variable behavior toggles.
