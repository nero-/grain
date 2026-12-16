"""Kernel and C-ABI metadata catalog for `grain`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def repo_root() -> Path:
    """Return the root directory of the `grain` repository."""
    return Path(__file__).resolve().parents[2]


def include_dir() -> Path:
    """Return the path to `include/` containing `grain/*.h` headers."""
    src = repo_root() / "include"
    if src.is_dir():
        return src
    packaged = Path(__file__).resolve().parent / "_include"
    if packaged.is_dir():
        return packaged
    return src


def kernels_dir() -> Path:
    """Return the path to `kernels/` containing MSL 4.1 `.metal` sources."""
    src = repo_root() / "kernels"
    if src.is_dir():
        return src
    packaged = Path(__file__).resolve().parent / "_kernels"
    if packaged.is_dir():
        return packaged
    return src


@dataclass(frozen=True)
class AbiStructSpec:
    """Shared C / MSL 4.1 #[repr(C)] parameter struct metadata."""

    name: str
    header: str
    struct_format: str
    size_bytes: int
    alignment: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class KernelSpec:
    """Metadata describing an MSL 4.1 kernel module and its entry points."""

    name: str
    family: str
    rel_path: str
    entry_points: tuple[str, ...]
    abi_struct: str
    required_threads_per_threadgroup: int
    msl_version: str = "4.1"
    transpose_left: bool = False
    transpose_right: bool = True
    requires_scale_plane: bool = False
    prepass_kernel: str | None = None


ABI_STRUCTS: dict[str, AbiStructSpec] = {
    "GrainGemmParams": AbiStructSpec(
        name="GrainGemmParams",
        header="grain/abi/linear.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "M",
            "N",
            "K",
            "A_stride",
            "B_stride",
            "C_stride",
            "A_scale_stride",
            "B_scale_stride",
        ),
    ),
    "GrainQa8Params": AbiStructSpec(
        name="GrainQa8Params",
        header="grain/abi/linear.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "M",
            "N",
            "K",
            "A_stride",
            "B_stride",
            "C_stride",
            "group_size",
            "num_groups",
        ),
    ),
    "GrainPqa8Params": AbiStructSpec(
        name="GrainPqa8Params",
        header="grain/abi/linear.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "M",
            "N",
            "K",
            "A_stride",
            "B_stride",
            "C_stride",
            "group_size",
            "num_groups",
        ),
    ),
    "GrainActPrepParams": AbiStructSpec(
        name="GrainActPrepParams",
        header="grain/abi/linear.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "M",
            "K",
            "in_stride",
            "out_stride",
            "scale_stride",
            "group_size",
            "_pad0",
            "_pad1",
        ),
    ),
    "GrainQmvParams": AbiStructSpec(
        name="GrainQmvParams",
        header="grain/abi/linear.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "M",
            "N",
            "K",
            "A_stride",
            "B_stride",
            "C_stride",
            "B_scale_stride",
            "group_size",
        ),
    ),
    "GrainBandwidthParams": AbiStructSpec(
        name="GrainBandwidthParams",
        header="grain/abi/linear.h",
        struct_format="<Q2I",
        size_bytes=16,
        alignment=8,
        fields=("num_vec4", "iters_per_thread", "_pad0"),
    ),
    "GrainRmsNormParams": AbiStructSpec(
        name="GrainRmsNormParams",
        header="grain/abi/norm_rope.h",
        struct_format="<5If2I",
        size_bytes=32,
        alignment=4,
        fields=("M", "H", "in_stride", "out_stride", "res_stride", "eps", "_pad0", "_pad1"),
    ),
    "GrainQkNormRopeParams": AbiStructSpec(
        name="GrainQkNormRopeParams",
        header="grain/abi/norm_rope.h",
        struct_format="<6I2f4I",
        size_bytes=48,
        alignment=4,
        fields=(
            "M",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "q_stride",
            "k_stride",
            "eps",
            "rope_theta",
            "rotary_dim",
            "_pad0",
            "_pad1",
            "_pad2",
        ),
    ),
    "GrainSwigluParams": AbiStructSpec(
        name="GrainSwigluParams",
        header="grain/abi/norm_rope.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=("M", "I", "gate_stride", "up_stride", "out_stride", "layout", "_pad0", "_pad1"),
    ),
    "GrainKvWriteParams": AbiStructSpec(
        name="GrainKvWriteParams",
        header="grain/abi/attention.h",
        struct_format="<8I2f2I",
        size_bytes=48,
        alignment=4,
        fields=(
            "M",
            "num_kv_heads",
            "head_dim",
            "k_stride",
            "v_stride",
            "page_tokens",
            "num_pages",
            "_pad0",
            "k_scale",
            "v_scale",
            "_pad1",
            "_pad2",
        ),
    ),
    "GrainPagedDecodeParams": AbiStructSpec(
        name="GrainPagedDecodeParams",
        header="grain/abi/attention.h",
        struct_format="<10I3f3I",
        size_bytes=64,
        alignment=4,
        fields=(
            "B",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "q_stride",
            "o_stride",
            "page_tokens",
            "max_pages_per_seq",
            "num_splits",
            "num_pages",
            "sm_scale",
            "k_scale",
            "v_scale",
            "_pad0",
            "_pad1",
            "_pad2",
        ),
    ),
    "GrainPagedExtendParams": AbiStructSpec(
        name="GrainPagedExtendParams",
        header="grain/abi/attention.h",
        struct_format="<10I3f3I",
        size_bytes=64,
        alignment=4,
        fields=(
            "M",
            "B",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "q_stride",
            "o_stride",
            "page_tokens",
            "max_pages_per_seq",
            "num_pages",
            "sm_scale",
            "k_scale",
            "v_scale",
            "_pad0",
            "_pad1",
            "_pad2",
        ),
    ),
    "GrainFlashPrefillParams": AbiStructSpec(
        name="GrainFlashPrefillParams",
        header="grain/abi/attention.h",
        struct_format="<12I3fI",
        size_bytes=64,
        alignment=4,
        fields=(
            "M",
            "kv_len",
            "q_offset",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "q_stride",
            "k_stride",
            "v_stride",
            "o_stride",
            "page_tokens",
            "is_paged",
            "sm_scale",
            "k_scale",
            "v_scale",
            "num_pages",
        ),
    ),
    "GrainStateCopyParams": AbiStructSpec(
        name="GrainStateCopyParams",
        header="grain/abi/state.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=("B", "total_rows", "row_bytes", "row_stride", "mode", "region_off", "_pad0", "_pad1"),
    ),
    "GrainSaveHiddenParams": AbiStructSpec(
        name="GrainSaveHiddenParams",
        header="grain/abi/state.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "B",
            "M",
            "H",
            "hidden_stride",
            "total_rows",
            "row_stride",
            "region_off",
            "_pad0",
        ),
    ),
    "GrainGatherRowsParams": AbiStructSpec(
        name="GrainGatherRowsParams",
        header="grain/abi/state.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=("count", "num_src_rows", "num_dst_rows", "H", "src_stride", "dst_stride", "_pad0", "_pad1"),
    ),
    "GrainPenaltyHistParams": AbiStructSpec(
        name="GrainPenaltyHistParams",
        header="grain/abi/sampling.h",
        struct_format="<4I",
        size_bytes=16,
        alignment=4,
        fields=("B", "C", "vocab_size", "hist_stride"),
    ),
    "GrainLaneSamplingConfig": AbiStructSpec(
        name="GrainLaneSamplingConfig",
        header="grain/abi/sampling.h",
        struct_format="<6f6I",
        size_bytes=48,
        alignment=4,
        fields=(
            "temperature",
            "top_p",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "top_k",
            "slot_id",
            "active",
            "use_grammar_mask",
            "_pad0",
            "_pad1",
        ),
    ),
    "GrainPhiloxSampleParams": AbiStructSpec(
        name="GrainPhiloxSampleParams",
        header="grain/abi/sampling.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "B",
            "C",
            "vocab_size",
            "logits_stride",
            "hist_stride",
            "mask_stride_words",
            "_pad0",
            "_pad1",
        ),
    ),
    "GrainLogprobsParams": AbiStructSpec(
        name="GrainLogprobsParams",
        header="grain/abi/sampling.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=("B", "C", "T", "step_t", "vocab_size", "logits_stride", "top_k", "_pad0"),
    ),
    "GrainLaneCompletionInput": AbiStructSpec(
        name="GrainLaneCompletionInput",
        header="grain/abi/sampling.h",
        struct_format="<3q3i3I",
        size_bytes=48,
        alignment=8,
        fields=(
            "generation",
            "prev_consumed_tokens",
            "prev_generated_tokens",
            "step_consumed_tokens",
            "max_generated_tokens",
            "eos_token_id",
            "slot_id",
            "active",
            "_pad0",
        ),
    ),
    "GrainCompletionFinalizeParams": AbiStructSpec(
        name="GrainCompletionFinalizeParams",
        header="grain/abi/sampling.h",
        struct_format="<4Iq",
        size_bytes=24,
        alignment=8,
        fields=("B", "C", "T", "verification_width", "draft_cache_consumed"),
    ),
    "GrainRouterTopkParams": AbiStructSpec(
        name="GrainRouterTopkParams",
        header="grain/abi/moe.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=(
            "M",
            "num_experts",
            "top_k",
            "logits_stride",
            "softmax_before_topk",
            "normalize_weights",
            "has_bias",
            "_pad0",
        ),
    ),
    "GrainMoeGemmParams": AbiStructSpec(
        name="GrainMoeGemmParams",
        header="grain/abi/moe.h",
        struct_format="<12I",
        size_bytes=48,
        alignment=4,
        fields=(
            "M",
            "N",
            "K",
            "A_stride",
            "B_stride",
            "B_scale_stride",
            "C_stride",
            "num_experts",
            "top_k",
            "group_size",
            "num_groups",
            "has_bias",
        ),
    ),
    "GrainFc2ScatterParams": AbiStructSpec(
        name="GrainFc2ScatterParams",
        header="grain/abi/moe.h",
        struct_format="<8I",
        size_bytes=32,
        alignment=4,
        fields=("M", "H", "top_k", "in_stride", "out_stride", "has_bias", "_pad0", "_pad1"),
    ),
    "GrainGptOssSwigluParams": AbiStructSpec(
        name="GrainGptOssSwigluParams",
        header="grain/abi/moe.h",
        struct_format="<6I2f",
        size_bytes=32,
        alignment=4,
        fields=("M", "I", "gate_stride", "up_stride", "out_stride", "interleaved", "alpha", "limit"),
    ),
    "GrainNvfp4Params": AbiStructSpec(
        name="GrainNvfp4Params",
        header="grain/abi/moe.h",
        struct_format="<7If",
        size_bytes=32,
        alignment=4,
        fields=("M", "N", "K", "A_stride", "B_stride", "B_scale_stride", "C_stride", "global_scale"),
    ),
    "GrainSlidingSinkAttnParams": AbiStructSpec(
        name="GrainSlidingSinkAttnParams",
        header="grain/abi/moe.h",
        struct_format="<12I3fI",
        size_bytes=64,
        alignment=4,
        fields=(
            "M",
            "B",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "q_stride",
            "o_stride",
            "page_tokens",
            "max_pages_per_seq",
            "num_pages",
            "window_size",
            "has_sinks",
            "sm_scale",
            "k_scale",
            "v_scale",
            "_pad0",
        ),
    ),
}

_TILES = ("32x32", "64x32", "64x64", "128x64")


def _tile_names(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}_{t}" for t in _TILES)


KERNEL_CATALOG: dict[str, KernelSpec] = {
    "gemm_bf16": KernelSpec(
        name="gemm_bf16",
        family="linear",
        rel_path="kernels/linear/gemm_bf16.metal",
        entry_points=_tile_names("gemm_bf16"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
    ),
    "gemm_fp16": KernelSpec(
        name="gemm_fp16",
        family="linear",
        rel_path="kernels/linear/gemm_fp16.metal",
        entry_points=_tile_names("gemm_fp16"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
    ),
    "gemm_int8": KernelSpec(
        name="gemm_int8",
        family="linear",
        rel_path="kernels/linear/gemm_int8.metal",
        entry_points=_tile_names("gemm_int8"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
    ),
    "act_quant_int8_per_row": KernelSpec(
        name="act_quant_int8_per_row",
        family="act_prep",
        rel_path="kernels/linear/act_quant_int8_per_row.metal",
        entry_points=("act_quant_int8_per_row",),
        abi_struct="GrainActPrepParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "gemm_w8a8_int8": KernelSpec(
        name="gemm_w8a8_int8",
        family="linear",
        rel_path="kernels/linear/gemm_w8a8_int8.metal",
        entry_points=_tile_names("gemm_w8a8_int8"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
        prepass_kernel="act_quant_int8_per_row",
    ),
    "act_quant_int8_g64": KernelSpec(
        name="act_quant_int8_g64",
        family="act_prep",
        rel_path="kernels/linear/act_quant_int8_g64.metal",
        entry_points=("act_quant_int8_g64",),
        abi_struct="GrainActPrepParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "gemm_qa8": KernelSpec(
        name="gemm_qa8",
        family="linear",
        rel_path="kernels/linear/gemm_qa8.metal",
        entry_points=_tile_names("gemm_qa8"),
        abi_struct="GrainQa8Params",
        required_threads_per_threadgroup=128,
        prepass_kernel="act_quant_int8_g64",
    ),
    "gemm_qa8_tgi8": KernelSpec(
        name="gemm_qa8_tgi8",
        family="linear",
        rel_path="kernels/linear/gemm_qa8_tgi8.metal",
        entry_points=_tile_names("gemm_qa8_tgi8"),
        abi_struct="GrainQa8Params",
        required_threads_per_threadgroup=128,
        prepass_kernel="act_quant_int8_g64",
    ),
    "gemm_w4a8_longk": KernelSpec(
        name="gemm_w4a8_longk",
        family="linear",
        rel_path="kernels/linear/gemm_w4a8_longk.metal",
        entry_points=_tile_names("gemm_w4a8_longk")
        + ("gemm_w4a8_longk_64x64_bk128", "gemm_w4a8_longk_128x64_bk128"),
        abi_struct="GrainPqa8Params",
        required_threads_per_threadgroup=128,
        prepass_kernel="act_quant_int8_per_row",
    ),
    "gemm_bf16_int4": KernelSpec(
        name="gemm_bf16_int4",
        family="linear",
        rel_path="kernels/linear/gemm_bf16_int4.metal",
        entry_points=_tile_names("gemm_bf16_int4_direct")
        + _tile_names("gemm_bf16_int4_tgdequant"),
        abi_struct="GrainQa8Params",
        required_threads_per_threadgroup=128,
    ),
    "act_prescale_half": KernelSpec(
        name="act_prescale_half",
        family="act_prep",
        rel_path="kernels/linear/act_prescale_half.metal",
        entry_points=("act_prescale_half",),
        abi_struct="GrainActPrepParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "gemm_mxfp4_a16": KernelSpec(
        name="gemm_mxfp4_a16",
        family="linear",
        rel_path="kernels/linear/gemm_mxfp4_a16.metal",
        entry_points=_tile_names("gemm_mxfp4_a16_handle")
        + _tile_names("gemm_mxfp4_a16_inline"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
        transpose_left=False,
        transpose_right=True,
        requires_scale_plane=True,
        prepass_kernel="act_prescale_half",
    ),
    "act_pack_mxfp4": KernelSpec(
        name="act_pack_mxfp4",
        family="act_prep",
        rel_path="kernels/linear/act_pack_mxfp4.metal",
        entry_points=("act_pack_mxfp4",),
        abi_struct="GrainActPrepParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "gemm_mxfp4_a4": KernelSpec(
        name="gemm_mxfp4_a4",
        family="linear",
        rel_path="kernels/linear/gemm_mxfp4_a4.metal",
        entry_points=_tile_names("gemm_mxfp4_a4"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
        transpose_left=False,
        transpose_right=True,
        requires_scale_plane=True,
        prepass_kernel="act_pack_mxfp4",
    ),
    "act_pack_mxfp8": KernelSpec(
        name="act_pack_mxfp8",
        family="act_prep",
        rel_path="kernels/linear/act_pack_mxfp8.metal",
        entry_points=("act_pack_mxfp8",),
        abi_struct="GrainActPrepParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "gemm_mxfp8_a8": KernelSpec(
        name="gemm_mxfp8_a8",
        family="linear",
        rel_path="kernels/linear/gemm_mxfp8_a8.metal",
        entry_points=_tile_names("gemm_mxfp8_a8"),
        abi_struct="GrainGemmParams",
        required_threads_per_threadgroup=128,
        transpose_left=False,
        transpose_right=True,
        requires_scale_plane=True,
        prepass_kernel="act_pack_mxfp8",
    ),
    "qmv4_mxfp4": KernelSpec(
        name="qmv4_mxfp4",
        family="qmv",
        rel_path="kernels/linear/qmv4_mxfp4.metal",
        entry_points=("qmv4_mxfp4_bm1", "qmv4_mxfp4_bm2", "qmv4_mxfp4_bm4", "qmv4_mxfp4_bm8"),
        abi_struct="GrainQmvParams",
        required_threads_per_threadgroup=128,
        requires_scale_plane=True,
    ),
    "qmv4_qa8": KernelSpec(
        name="qmv4_qa8",
        family="qmv",
        rel_path="kernels/linear/qmv4_qa8.metal",
        entry_points=("qmv4_qa8_bm1", "qmv4_qa8_bm2", "qmv4_qa8_bm4", "qmv4_qa8_bm8"),
        abi_struct="GrainQmvParams",
        required_threads_per_threadgroup=128,
    ),
    "qmv4_pqa8": KernelSpec(
        name="qmv4_pqa8",
        family="qmv",
        rel_path="kernels/linear/qmv4_pqa8.metal",
        entry_points=("qmv4_pqa8_bm1", "qmv4_pqa8_bm2", "qmv4_pqa8_bm4", "qmv4_pqa8_bm8"),
        abi_struct="GrainPqa8Params",
        required_threads_per_threadgroup=128,
    ),
    "qmv8_int8": KernelSpec(
        name="qmv8_int8",
        family="qmv",
        rel_path="kernels/linear/qmv8_int8.metal",
        entry_points=("qmv8_int8_bm1", "qmv8_int8_bm2", "qmv8_int8_bm4", "qmv8_int8_bm8"),
        abi_struct="GrainQmvParams",
        required_threads_per_threadgroup=128,
    ),
    "bandwidth": KernelSpec(
        name="bandwidth",
        family="bench",
        rel_path="kernels/bench/bandwidth.metal",
        entry_points=("bw_read_uint4", "bw_write_uint4", "bw_copy_uint4"),
        abi_struct="GrainBandwidthParams",
        required_threads_per_threadgroup=0,
        transpose_right=False,
    ),
    "rmsnorm": KernelSpec(
        name="rmsnorm",
        family="norm_rope",
        rel_path="kernels/norm_rope/rmsnorm.metal",
        entry_points=("rmsnorm_bf16",),
        abi_struct="GrainRmsNormParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "residual_rmsnorm": KernelSpec(
        name="residual_rmsnorm",
        family="norm_rope",
        rel_path="kernels/norm_rope/residual_rmsnorm.metal",
        entry_points=("residual_rmsnorm_bf16",),
        abi_struct="GrainRmsNormParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "qk_rmsnorm_rope": KernelSpec(
        name="qk_rmsnorm_rope",
        family="norm_rope",
        rel_path="kernels/norm_rope/qk_rmsnorm_rope.metal",
        entry_points=("qk_rmsnorm_rope_bf16",),
        abi_struct="GrainQkNormRopeParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "swiglu": KernelSpec(
        name="swiglu",
        family="norm_rope",
        rel_path="kernels/norm_rope/swiglu.metal",
        entry_points=("swiglu_bf16",),
        abi_struct="GrainSwigluParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "paged_kv_write": KernelSpec(
        name="paged_kv_write",
        family="attention",
        rel_path="kernels/attention/paged_kv_write.metal",
        entry_points=("paged_kv_write_bf16", "paged_kv_write_fp8", "paged_kv_write_4o6"),
        abi_struct="GrainKvWriteParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "paged_decode": KernelSpec(
        name="paged_decode",
        family="attention",
        rel_path="kernels/attention/paged_decode.metal",
        entry_points=("paged_decode_bf16", "paged_decode_fp8", "paged_decode_4o6", "paged_decode_combine"),
        abi_struct="GrainPagedDecodeParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "paged_extend": KernelSpec(
        name="paged_extend",
        family="attention",
        rel_path="kernels/attention/paged_extend.metal",
        entry_points=("paged_extend_bf16", "paged_extend_fp8", "paged_extend_4o6"),
        abi_struct="GrainPagedExtendParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "flash_prefill_nax": KernelSpec(
        name="flash_prefill_nax",
        family="attention",
        rel_path="kernels/attention/flash_prefill_nax.metal",
        entry_points=("flash_prefill_nax_bf16", "flash_prefill_nax_fp8", "flash_prefill_nax_4o6"),
        abi_struct="GrainFlashPrefillParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "state_copy": KernelSpec(
        name="state_copy",
        family="state",
        rel_path="kernels/state/state_copy.metal",
        entry_points=("state_copy_bytes",),
        abi_struct="GrainStateCopyParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "save_hidden": KernelSpec(
        name="save_hidden",
        family="state",
        rel_path="kernels/state/save_hidden.metal",
        entry_points=("save_hidden_bf16",),
        abi_struct="GrainSaveHiddenParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "gather_rows": KernelSpec(
        name="gather_rows",
        family="state",
        rel_path="kernels/state/gather_rows.metal",
        entry_points=("gather_rows_bf16", "scatter_rows_bf16"),
        abi_struct="GrainGatherRowsParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "penalty_hist": KernelSpec(
        name="penalty_hist",
        family="sampling",
        rel_path="kernels/sampling/penalty_hist.metal",
        entry_points=("penalty_hist_init", "penalty_hist_increment"),
        abi_struct="GrainPenaltyHistParams",
        required_threads_per_threadgroup=0,
        transpose_right=False,
    ),
    "philox_sample": KernelSpec(
        name="philox_sample",
        family="sampling",
        rel_path="kernels/sampling/philox_sample.metal",
        entry_points=("philox_sample_f32",),
        abi_struct="GrainPhiloxSampleParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "logprobs_topk": KernelSpec(
        name="logprobs_topk",
        family="sampling",
        rel_path="kernels/sampling/logprobs_topk.metal",
        entry_points=("logprobs_topk_f32",),
        abi_struct="GrainLogprobsParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "completion_finalize": KernelSpec(
        name="completion_finalize",
        family="sampling",
        rel_path="kernels/sampling/completion_finalize.metal",
        entry_points=("completion_finalize_abi6",),
        abi_struct="GrainCompletionFinalizeParams",
        required_threads_per_threadgroup=32,
        transpose_right=False,
    ),
    "router_topk": KernelSpec(
        name="router_topk",
        family="moe",
        rel_path="kernels/moe/router_topk.metal",
        entry_points=("router_topk_f32",),
        abi_struct="GrainRouterTopkParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
    "moe_mxfp4": KernelSpec(
        name="moe_mxfp4",
        family="moe",
        rel_path="kernels/moe/moe_mxfp4.metal",
        entry_points=("moe_mxfp4_decode_bm1", "moe_mxfp4_prefill"),
        abi_struct="GrainMoeGemmParams",
        required_threads_per_threadgroup=128,
        transpose_left=False,
        transpose_right=True,
        requires_scale_plane=True,
    ),
    "moe_w4a8_longk": KernelSpec(
        name="moe_w4a8_longk",
        family="moe",
        rel_path="kernels/moe/moe_w4a8_longk.metal",
        entry_points=("moe_w4a8_longk_decode", "moe_w4a8_longk_prefill"),
        abi_struct="GrainMoeGemmParams",
        required_threads_per_threadgroup=128,
        prepass_kernel="act_quant_int8_per_row",
    ),
    "fc2_scatter": KernelSpec(
        name="fc2_scatter",
        family="moe",
        rel_path="kernels/moe/fc2_scatter.metal",
        entry_points=("fc2_scatter_add_bf16", "gpt_oss_swiglu_clamp"),
        abi_struct="GrainFc2ScatterParams",
        required_threads_per_threadgroup=256,
        transpose_right=False,
    ),
    "nvfp4_w4a16": KernelSpec(
        name="nvfp4_w4a16",
        family="linear",
        rel_path="kernels/linear/nvfp4_w4a16.metal",
        entry_points=(
            "qmv4_nvfp4_bm1",
            "qmv4_nvfp4_bm2",
            "qmv4_nvfp4_bm4",
            "gemm_nvfp4_w4a16_64x64",
            "gemm_nvfp4_w4a16_128x64",
        ),
        abi_struct="GrainNvfp4Params",
        required_threads_per_threadgroup=128,
        transpose_left=False,
        transpose_right=True,
        requires_scale_plane=True,
    ),
    "sliding_sink_attn": KernelSpec(
        name="sliding_sink_attn",
        family="attention",
        rel_path="kernels/attention/sliding_sink_attn.metal",
        entry_points=(
            "sliding_sink_decode_bf16",
            "sliding_sink_decode_fp8",
            "sliding_sink_decode_4o6",
            "sliding_sink_extend_bf16",
            "sliding_sink_extend_fp8",
            "sliding_sink_extend_4o6",
        ),
        abi_struct="GrainSlidingSinkAttnParams",
        required_threads_per_threadgroup=128,
        transpose_right=False,
    ),
}


def get_abi_struct(name: str) -> AbiStructSpec:
    """Lookup a C/MSL ABI parameter struct specification by name."""
    return ABI_STRUCTS[name]


def get_kernel(name: str) -> KernelSpec:
    """Lookup a kernel module specification by name."""
    return KERNEL_CATALOG[name]


def list_kernels(family: str | None = None) -> list[KernelSpec]:
    """List registered kernel specs, optionally filtered by family."""
    specs = list(KERNEL_CATALOG.values())
    if family is not None:
        specs = [s for s in specs if s.family == family]
    return specs


def kernel_path(name: str) -> Path:
    """Return the absolute filesystem path to a registered kernel's `.metal` file."""
    rel = KERNEL_CATALOG[name].rel_path.removeprefix("kernels/")
    return kernels_dir() / rel


def list_entry_points() -> list[str]:
    """Return all registered MSL compute entry point names."""
    out: list[str] = []
    for spec in KERNEL_CATALOG.values():
        out.extend(spec.entry_points)
    return out
