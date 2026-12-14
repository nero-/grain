# grain

Native **Metal Shading Language 4 (MSL 4) + `MetalPerformancePrimitives`** GPU kernel library and 4-artifact verification harness for **[`superalloy`](https://github.com/nero-/superalloy)**.

Mirrors `flashinfer` / `b12x`'s role in Hyperflare, purpose-built for Apple silicon (macOS 27+ Metal 4, M5+ neural accelerators, with simdgroup fallbacks for M1–M4):
- **Linear & MoE kernels:** OCP `MXFP4` / `MXFP8` (`UE8M0` block-32 multi-plane `MTLTensor` + `matmul2d`), signed `INT4` affine `QA8` (`int8 × int4b_format → int32`), `qmv4`/`qmv8` decode matvecs, native `NVFP4` (`E2M1` g16 `E4M3` + CSF) compatibility kernels, fused MoE scatter-add & `SiTU` tiling.
- **Attention & KV kernels:** Paged ragged GQA/MLA/QSA attention (row decode, 4-page-grouped `attn_mpp`, `attn_shared` chunk tiles, fused NAX prefill), zero-copy 10-entry rotated ring verify, native **`4o6kv` 4-bit K/V cache** (`E2M1+E4M3` block-16 L1-MAE), FP8/INT8 KV.
- **Speculation & Fusion kernels:** Sparse top-k verification, exact chain rejection sampling, fused QK-Norm+RoPE, `sconv`/GDN/KDA commit, hyperconnections/mHC.

## Kernel Verification Gate

Every kernel in `grain` must pass the 4-artifact gate before merge:
1. Reference comparison (FP64/PyTorch across rows `1, 8, 64, 512, 2048`).
2. Boundary shape sweep (`tile ± 1`, `N % 32 ± 1`, `K % 256 ± 64`).
3. Poisoned-buffer replay (zero/poison all disposable scratch before execution).
4. Measured roofline report against the target Mac's measured bandwidth and compute ceilings.
