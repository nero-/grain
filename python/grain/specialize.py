"""Stride/alignment validation, ABI struct packing, and MSL 4.1 include inlining."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

from grain.catalog import ABI_STRUCTS, include_dir, repo_root

GRAIN_TENSOR_STRIDE_ALIGN_BYTES = 128
GRAIN_TENSOR_OFFSET_ALIGN_BYTES = 128
GRAIN_TENSOR_INNER_MULT_ELEMS = 32
GRAIN_MX_BLOCK_SIZE = 32
GRAIN_QA8_GROUP_SIZE = 64

_INCLUDE_RE = re.compile(r'^\s*#include\s+"(grain/[^"]+)"\s*$')


def align_up(value: int, align: int) -> int:
    """Round non-negative `value` up to a multiple of power-of-two `align`."""
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of two, got {align}")
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")
    return (value + align - 1) & ~(align - 1)


def div_ceil(num: int, den: int) -> int:
    """Integer ceiling division for non-negative `num` and positive `den`."""
    if den <= 0:
        raise ValueError(f"den must be positive, got {den}")
    if num < 0:
        raise ValueError(f"num must be non-negative, got {num}")
    return (num + den - 1) // den


def s_elems_for_bits(k: int, bits: int) -> int:
    """Compute silicon-verified 128-byte-aligned outer row stride `S_elems` in elements.

    - 4-bit (MXFP4, INT4): align_up(K, 256)
    - 8-bit (MXFP8, INT8): align_up(K, 128)
    - 2-bit (INT2):        align_up(K, 512)
    - 16-bit (BF16, FP16): K (no sub-byte 128 B restriction)
    """
    if k <= 0:
        raise ValueError(f"K must be positive, got {k}")
    if bits == 4:
        return align_up(k, 256)
    if bits == 8:
        return align_up(k, 128)
    if bits == 2:
        return align_up(k, 512)
    if bits == 16:
        return k
    raise ValueError(f"Unsupported element bitwidth: {bits}")


def scale_stride_ue8m0(s_elems: int) -> int:
    """Compute physical UE8M0 scale row stride in bytes (`S_elems / 32`).

    When `S_elems > K` (e.g. `K = 2880 -> S_elems = 3072`), Metal 4 hardware
    derives scale row stride from `S_elems / 32` (`96 B`), NOT `K / 32` (`90 B`).
    """
    if s_elems <= 0 or (s_elems % GRAIN_MX_BLOCK_SIZE) != 0:
        raise ValueError(f"S_elems must be a positive multiple of 32, got {s_elems}")
    return s_elems // GRAIN_MX_BLOCK_SIZE


@dataclass(frozen=True)
class MxTensorLayout:
    """Validated macOS 27.2+ multi-plane OCP MX tensor layout (NT `[N, K]`)."""

    k: int
    rows: int
    bits: int
    s_elems: int
    data_row_bytes: int
    scale_row_bytes: int
    data_total_bytes: int
    scale_total_bytes: int


def validate_mx_tensor_layout(
    k: int,
    rows: int,
    bits: int,
    *,
    data_offset: int = 0,
    scale_offset: int = 0,
) -> MxTensorLayout:
    """Validate OCP MXFP4/MXFP8 tensor geometry and offsets against macOS 27.2.1 rules."""
    if bits not in (4, 8):
        raise ValueError(f"OCP MX tensors support bits in (4, 8), got {bits}")
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if k <= 0 or (k % GRAIN_TENSOR_INNER_MULT_ELEMS) != 0:
        raise ValueError(
            f"Inner dimension K must be a positive multiple of {GRAIN_TENSOR_INNER_MULT_ELEMS}, got {k}"
        )
    if (data_offset % GRAIN_TENSOR_OFFSET_ALIGN_BYTES) != 0:
        raise ValueError(f"data_offset must be 128-byte aligned, got {data_offset}")
    if (scale_offset % GRAIN_TENSOR_OFFSET_ALIGN_BYTES) != 0:
        raise ValueError(f"scale_offset must be 128-byte aligned, got {scale_offset}")

    s_elems = s_elems_for_bits(k, bits)
    data_row_bytes = (s_elems * bits) // 8
    assert (data_row_bytes % GRAIN_TENSOR_STRIDE_ALIGN_BYTES) == 0
    scale_row_bytes = scale_stride_ue8m0(s_elems)
    return MxTensorLayout(
        k=k,
        rows=rows,
        bits=bits,
        s_elems=s_elems,
        data_row_bytes=data_row_bytes,
        scale_row_bytes=scale_row_bytes,
        data_total_bytes=rows * data_row_bytes,
        scale_total_bytes=rows * scale_row_bytes,
    )


@dataclass(frozen=True)
class Qa8Layout:
    """Validated signed INT4 g64 affine (QA8) layout."""

    k: int
    rows: int
    group_size: int
    num_groups: int
    a_stride_elems: int
    b_stride_elems: int
    b_row_bytes: int


def validate_qa8_layout(k: int, rows: int, group_size: int = GRAIN_QA8_GROUP_SIZE) -> Qa8Layout:
    """Validate QA8 (`int8 x int4b -> int32`) geometry."""
    if group_size != 64:
        raise ValueError(f"QA8 group_size must be 64, got {group_size}")
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if k <= 0 or (k % group_size) != 0:
        raise ValueError(f"K must be a positive multiple of {group_size}, got {k}")
    a_stride = s_elems_for_bits(k, 8)
    b_stride = s_elems_for_bits(k, 4)
    return Qa8Layout(
        k=k,
        rows=rows,
        group_size=group_size,
        num_groups=k // group_size,
        a_stride_elems=a_stride,
        b_stride_elems=b_stride,
        b_row_bytes=b_stride // 2,
    )


def validate_pqa8_layout(k: int, rows: int, group_size: int = GRAIN_QA8_GROUP_SIZE) -> Qa8Layout:
    """Validate PQA8 (two-level progressive UINT4 -> INT8) geometry (`group_size` 64 or 128)."""
    if group_size not in (64, 128):
        raise ValueError(f"PQA8 group_size must be 64 or 128, got {group_size}")
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if k <= 0 or (k % group_size) != 0:
        raise ValueError(f"K must be a positive multiple of {group_size}, got {k}")
    a_stride = s_elems_for_bits(k, 8)
    b_stride = s_elems_for_bits(k, 4)
    return Qa8Layout(
        k=k,
        rows=rows,
        group_size=group_size,
        num_groups=k // group_size,
        a_stride_elems=a_stride,
        b_stride_elems=b_stride,
        b_row_bytes=b_stride // 2,
    )


def preprocess_msl(rel_or_abs_path: str | Path) -> str:
    """Recursively inline `#include "grain/..."` headers into a standalone MSL 4.1 string."""
    p = Path(rel_or_abs_path)
    if not p.is_absolute():
        p = repo_root() / p
    inc_root = include_dir()
    seen: set[Path] = set()
    lines_out: list[str] = []

    def _visit(file_path: Path) -> None:
        text = file_path.read_text(encoding="utf-8")
        lines_out.append(f'#line 1 "{file_path}"')
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = _INCLUDE_RE.match(line)
            if m:
                hdr = (inc_root / m.group(1)).resolve()
                if hdr not in seen:
                    seen.add(hdr)
                    _visit(hdr)
                    lines_out.append(f'#line {lineno + 1} "{file_path}"')
                continue
            lines_out.append(line)

    _visit(p.resolve())
    return "\n".join(lines_out) + "\n"


def pack_gemm_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    a_scale_stride: int = 0,
    b_scale_stride: int = 0,
) -> bytes:
    """Pack `GrainGemmParams` matching `include/grain/abi/linear.h`."""
    spec = ABI_STRUCTS["GrainGemmParams"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        a_stride,
        b_stride,
        c_stride,
        a_scale_stride,
        b_scale_stride,
    )


def pack_qa8_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    group_size: int = GRAIN_QA8_GROUP_SIZE,
) -> bytes:
    """Pack `GrainQa8Params` matching `include/grain/abi/linear.h`."""
    if k % group_size != 0:
        raise ValueError(f"K ({k}) must be divisible by group_size ({group_size})")
    spec = ABI_STRUCTS["GrainQa8Params"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        a_stride,
        b_stride,
        c_stride,
        group_size,
        k // group_size,
    )


def pack_pqa8_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    group_size: int = GRAIN_QA8_GROUP_SIZE,
) -> bytes:
    """Pack `GrainPqa8Params` matching `include/grain/abi/linear.h`."""
    if group_size not in (64, 128):
        raise ValueError(f"PQA8 group_size must be 64 or 128, got {group_size}")
    if k % group_size != 0:
        raise ValueError(f"K ({k}) must be divisible by group_size ({group_size})")
    spec = ABI_STRUCTS["GrainPqa8Params"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        a_stride,
        b_stride,
        c_stride,
        group_size,
        k // group_size,
    )


def pack_act_prep_params(
    m: int,
    k: int,
    in_stride: int,
    out_stride: int,
    scale_stride: int,
    group_size: int,
) -> bytes:
    """Pack `GrainActPrepParams` matching `include/grain/abi/linear.h`."""
    spec = ABI_STRUCTS["GrainActPrepParams"]
    return struct.pack(
        spec.struct_format,
        m,
        k,
        in_stride,
        out_stride,
        scale_stride,
        group_size,
        0,
        0,
    )


def pack_qmv_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    c_stride: int,
    b_scale_stride: int,
    group_size: int,
) -> bytes:
    """Pack `GrainQmvParams` matching `include/grain/abi/linear.h`."""
    spec = ABI_STRUCTS["GrainQmvParams"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        a_stride,
        b_stride,
        c_stride,
        b_scale_stride,
        group_size,
    )


def pack_bandwidth_params(num_vec4: int, iters_per_thread: int = 1) -> bytes:
    """Pack `GrainBandwidthParams` matching `include/grain/abi/linear.h`."""
    spec = ABI_STRUCTS["GrainBandwidthParams"]
    return struct.pack(spec.struct_format, num_vec4, iters_per_thread, 0)


def pack_rmsnorm_params(
    m: int,
    h: int,
    in_stride: int,
    out_stride: int,
    eps: float = 1e-6,
    res_stride: int = 0,
) -> bytes:
    """Pack `GrainRmsNormParams` matching `include/grain/abi/norm_rope.h`."""
    spec = ABI_STRUCTS["GrainRmsNormParams"]
    return struct.pack(spec.struct_format, m, h, in_stride, out_stride, res_stride, eps, 0, 0)


def pack_qk_norm_rope_params(
    m: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_stride: int,
    k_stride: int,
    eps: float = 1e-6,
    rope_theta: float = 1_000_000.0,
    rotary_dim: int = 0,
) -> bytes:
    """Pack `GrainQkNormRopeParams` matching `include/grain/abi/norm_rope.h`."""
    spec = ABI_STRUCTS["GrainQkNormRopeParams"]
    return struct.pack(
        spec.struct_format,
        m,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_stride,
        k_stride,
        eps,
        rope_theta,
        rotary_dim,
        0,
        0,
        0,
    )


def pack_swiglu_params(
    m: int,
    intermediate: int,
    gate_stride: int,
    up_stride: int,
    out_stride: int,
    layout: int = 0,
) -> bytes:
    """Pack `GrainSwigluParams` matching `include/grain/abi/norm_rope.h`."""
    spec = ABI_STRUCTS["GrainSwigluParams"]
    return struct.pack(
        spec.struct_format, m, intermediate, gate_stride, up_stride, out_stride, layout, 0, 0
    )


def pack_kv_write_params(
    m: int,
    num_kv_heads: int,
    head_dim: int,
    k_stride: int,
    v_stride: int,
    page_tokens: int,
    num_pages: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bytes:
    """Pack `GrainKvWriteParams` matching `include/grain/abi/attention.h`."""
    spec = ABI_STRUCTS["GrainKvWriteParams"]
    return struct.pack(
        spec.struct_format,
        m,
        num_kv_heads,
        head_dim,
        k_stride,
        v_stride,
        page_tokens,
        num_pages,
        0,
        k_scale,
        v_scale,
        0,
        0,
    )


def pack_paged_decode_params(
    b: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_stride: int,
    o_stride: int,
    page_tokens: int,
    max_pages_per_seq: int,
    num_splits: int,
    num_pages: int,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bytes:
    """Pack `GrainPagedDecodeParams` matching `include/grain/abi/attention.h`."""
    spec = ABI_STRUCTS["GrainPagedDecodeParams"]
    return struct.pack(
        spec.struct_format,
        b,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_stride,
        o_stride,
        page_tokens,
        max_pages_per_seq,
        num_splits,
        num_pages,
        sm_scale,
        k_scale,
        v_scale,
        0,
        0,
        0,
    )


def pack_paged_extend_params(
    m: int,
    b: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_stride: int,
    o_stride: int,
    page_tokens: int,
    max_pages_per_seq: int,
    num_pages: int,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bytes:
    """Pack `GrainPagedExtendParams` matching `include/grain/abi/attention.h`."""
    spec = ABI_STRUCTS["GrainPagedExtendParams"]
    return struct.pack(
        spec.struct_format,
        m,
        b,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_stride,
        o_stride,
        page_tokens,
        max_pages_per_seq,
        num_pages,
        sm_scale,
        k_scale,
        v_scale,
        0,
        0,
        0,
    )


def pack_flash_prefill_params(
    m: int,
    kv_len: int,
    q_offset: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_stride: int,
    k_stride: int,
    v_stride: int,
    o_stride: int,
    page_tokens: int,
    is_paged: int,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    num_pages: int = 0,
) -> bytes:
    """Pack `GrainFlashPrefillParams` matching `include/grain/abi/attention.h`."""
    spec = ABI_STRUCTS["GrainFlashPrefillParams"]
    return struct.pack(
        spec.struct_format,
        m,
        kv_len,
        q_offset,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_stride,
        k_stride,
        v_stride,
        o_stride,
        page_tokens,
        is_paged,
        sm_scale,
        k_scale,
        v_scale,
        num_pages,
    )


def pack_state_copy_params(
    b: int,
    total_rows: int,
    row_bytes: int,
    row_stride: int,
    mode: int,
    region_off: int = 0,
) -> bytes:
    """Pack `GrainStateCopyParams` matching `include/grain/abi/state.h`."""
    spec = ABI_STRUCTS["GrainStateCopyParams"]
    return struct.pack(
        spec.struct_format, b, total_rows, row_bytes, row_stride, mode, region_off, 0, 0
    )


def pack_save_hidden_params(
    b: int,
    m: int,
    h: int,
    hidden_stride: int,
    total_rows: int,
    row_stride: int,
    region_off: int,
) -> bytes:
    """Pack `GrainSaveHiddenParams` matching `include/grain/abi/state.h`."""
    spec = ABI_STRUCTS["GrainSaveHiddenParams"]
    return struct.pack(
        spec.struct_format, b, m, h, hidden_stride, total_rows, row_stride, region_off, 0
    )


def pack_gather_rows_params(
    count: int,
    num_src_rows: int,
    num_dst_rows: int,
    h: int,
    src_stride: int,
    dst_stride: int,
) -> bytes:
    """Pack `GrainGatherRowsParams` matching `include/grain/abi/state.h`."""
    spec = ABI_STRUCTS["GrainGatherRowsParams"]
    return struct.pack(
        spec.struct_format, count, num_src_rows, num_dst_rows, h, src_stride, dst_stride, 0, 0
    )


def pack_penalty_hist_params(b: int, c: int, vocab_size: int, hist_stride: int) -> bytes:
    """Pack `GrainPenaltyHistParams` matching `include/grain/abi/sampling.h`."""
    spec = ABI_STRUCTS["GrainPenaltyHistParams"]
    return struct.pack(spec.struct_format, b, c, vocab_size, hist_stride)


def pack_philox_sample_params(
    b: int,
    c: int,
    vocab_size: int,
    logits_stride: int,
    hist_stride: int = 0,
    mask_stride_words: int = 0,
) -> bytes:
    """Pack `GrainPhiloxSampleParams` matching `include/grain/abi/sampling.h`."""
    spec = ABI_STRUCTS["GrainPhiloxSampleParams"]
    return struct.pack(
        spec.struct_format, b, c, vocab_size, logits_stride, hist_stride, mask_stride_words, 0, 0
    )


def pack_logprobs_params(
    b: int,
    c: int,
    t: int,
    step_t: int,
    vocab_size: int,
    logits_stride: int,
    top_k: int = 20,
) -> bytes:
    """Pack `GrainLogprobsParams` matching `include/grain/abi/sampling.h`."""
    spec = ABI_STRUCTS["GrainLogprobsParams"]
    return struct.pack(spec.struct_format, b, c, t, step_t, vocab_size, logits_stride, top_k, 0)


def pack_completion_finalize_params(
    b: int,
    c: int,
    t: int = 8,
    verification_width: int = 1,
    draft_cache_consumed: int = -1,
) -> bytes:
    """Pack `GrainCompletionFinalizeParams` matching `include/grain/abi/sampling.h`."""
    spec = ABI_STRUCTS["GrainCompletionFinalizeParams"]
    return struct.pack(spec.struct_format, b, c, t, verification_width, draft_cache_consumed)


def pack_router_topk_params(
    m: int,
    num_experts: int,
    top_k: int,
    logits_stride: int,
    softmax_before_topk: int = 0,
    normalize_weights: int = 1,
    has_bias: int = 0,
) -> bytes:
    """Pack `GrainRouterTopkParams` matching `include/grain/abi/moe.h`."""
    spec = ABI_STRUCTS["GrainRouterTopkParams"]
    return struct.pack(
        spec.struct_format,
        m,
        num_experts,
        top_k,
        logits_stride,
        softmax_before_topk,
        normalize_weights,
        has_bias,
        0,
    )


def pack_moe_gemm_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    b_scale_stride: int,
    c_stride: int,
    num_experts: int,
    top_k: int,
    group_size: int = 32,
    num_groups: int | None = None,
    has_bias: int = 0,
) -> bytes:
    """Pack `GrainMoeGemmParams` matching `include/grain/abi/moe.h`."""
    if group_size <= 0 or (k % group_size) != 0:
        raise ValueError(f"K ({k}) must be divisible by positive group_size ({group_size})")
    groups = (k // group_size) if num_groups is None else num_groups
    spec = ABI_STRUCTS["GrainMoeGemmParams"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        a_stride,
        b_stride,
        b_scale_stride,
        c_stride,
        num_experts,
        top_k,
        group_size,
        groups,
        has_bias,
    )


def pack_fc2_scatter_params(
    m: int,
    h: int,
    top_k: int,
    in_stride: int,
    out_stride: int,
    has_bias: int = 0,
) -> bytes:
    """Pack `GrainFc2ScatterParams` matching `include/grain/abi/moe.h`."""
    spec = ABI_STRUCTS["GrainFc2ScatterParams"]
    return struct.pack(spec.struct_format, m, h, top_k, in_stride, out_stride, has_bias, 0, 0)


def pack_gpt_oss_swiglu_params(
    m: int,
    intermediate: int,
    gate_stride: int,
    up_stride: int,
    out_stride: int,
    interleaved: int = 0,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> bytes:
    """Pack `GrainGptOssSwigluParams` matching `include/grain/abi/moe.h`."""
    spec = ABI_STRUCTS["GrainGptOssSwigluParams"]
    return struct.pack(
        spec.struct_format,
        m,
        intermediate,
        gate_stride,
        up_stride,
        out_stride,
        interleaved,
        alpha,
        limit,
    )


def pack_nvfp4_params(
    m: int,
    n: int,
    k: int,
    a_stride: int,
    b_stride: int,
    b_scale_stride: int,
    c_stride: int,
    global_scale: float = 1.0,
) -> bytes:
    """Pack `GrainNvfp4Params` matching `include/grain/abi/moe.h`."""
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"NVFP4 K must be a positive multiple of 32, got {k}")
    spec = ABI_STRUCTS["GrainNvfp4Params"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        a_stride,
        b_stride,
        b_scale_stride,
        c_stride,
        global_scale,
    )


def pack_sliding_sink_attn_params(
    m: int,
    b: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_stride: int,
    o_stride: int,
    page_tokens: int,
    max_pages_per_seq: int,
    num_pages: int,
    window_size: int,
    has_sinks: int,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bytes:
    """Pack `GrainSlidingSinkAttnParams` matching `include/grain/abi/moe.h`."""
    spec = ABI_STRUCTS["GrainSlidingSinkAttnParams"]
    return struct.pack(
        spec.struct_format,
        m,
        b,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_stride,
        o_stride,
        page_tokens,
        max_pages_per_seq,
        num_pages,
        window_size,
        has_sinks,
        sm_scale,
        k_scale,
        v_scale,
        0,
    )


def pack_gdn_step_params(
    b: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    qkv_stride: int,
    out_stride: int,
    state_row_stride: int,
    state_offset_f32: int,
    num_state_rows: int,
    is_prefill: int = 0,
) -> bytes:
    """Pack `GrainGdnStepParams` matching `include/grain/abi/hybrid_sidecar.h`."""
    spec = ABI_STRUCTS["GrainGdnStepParams"]
    return struct.pack(
        spec.struct_format,
        b,
        num_heads,
        head_k_dim,
        head_v_dim,
        qkv_stride,
        out_stride,
        state_row_stride,
        state_offset_f32,
        num_state_rows,
        is_prefill,
        0,
        0,
    )


def pack_qsa_attn_params(
    m: int,
    b: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_stride: int,
    o_stride: int,
    page_tokens: int,
    max_pages_per_seq: int,
    num_pages: int,
    top_k_pages: int,
    has_output_gate: int,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bytes:
    """Pack `GrainQsaAttnParams` matching `include/grain/abi/hybrid_sidecar.h`."""
    spec = ABI_STRUCTS["GrainQsaAttnParams"]
    return struct.pack(
        spec.struct_format,
        m,
        b,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_stride,
        o_stride,
        page_tokens,
        max_pages_per_seq,
        num_pages,
        top_k_pages,
        has_output_gate,
        sm_scale,
        k_scale,
        v_scale,
        0,
    )


def pack_hc_mix_params(
    m: int,
    h: int,
    num_streams: int,
    stream_stride: int,
    out_stride: int,
) -> bytes:
    """Pack `GrainHcMixParams` matching `include/grain/abi/hybrid_sidecar.h`."""
    spec = ABI_STRUCTS["GrainHcMixParams"]
    return struct.pack(
        spec.struct_format,
        m,
        h,
        num_streams,
        stream_stride,
        out_stride,
        0,
        0,
        0,
    )


def pack_ple_gather_params(
    m: int,
    h: int,
    vocab_size: int,
    table_stride: int,
    scale_stride: int,
    out_stride: int,
    scale: float = 1.0,
    add_to_out: int = 0,
) -> bytes:
    """Pack `GrainPleGatherParams` matching `include/grain/abi/hybrid_sidecar.h`."""
    spec = ABI_STRUCTS["GrainPleGatherParams"]
    return struct.pack(
        spec.struct_format,
        m,
        h,
        vocab_size,
        table_stride,
        scale_stride,
        out_stride,
        scale,
        add_to_out,
    )


def pack_subspace_steer_params(
    m: int,
    h: int,
    d_read: int,
    rank: int,
    in_stride: int,
    out_stride: int,
    read_stride: int = 0,
    has_read_basis: int = 0,
    has_row_gain: int = 0,
    per_rank_strength: int = 0,
    rms_eps: float = 0.0,
    res_stride: int = 0,
) -> bytes:
    """Pack `GrainSubspaceSteerParams` matching `include/grain/abi/hybrid_sidecar.h`."""
    spec = ABI_STRUCTS["GrainSubspaceSteerParams"]
    return struct.pack(
        spec.struct_format,
        m,
        h,
        d_read,
        rank,
        in_stride,
        out_stride,
        read_stride,
        has_read_basis,
        has_row_gain,
        per_rank_strength,
        rms_eps,
        res_stride,
    )


def pack_attn_res_params(
    m: int,
    h: int,
    num_sources: int,
    eps: float = 1e-6,
    query_stride: int | None = None,
    src_stride: int | None = None,
    out_stride: int | None = None,
) -> bytes:
    """Pack `GrainAttnResParams` matching `include/grain/abi/m3_spec_loop.h`."""
    spec = ABI_STRUCTS["GrainAttnResParams"]
    return struct.pack(
        spec.struct_format,
        m,
        h,
        num_sources,
        eps,
        h if query_stride is None else query_stride,
        h if src_stride is None else src_stride,
        h if out_stride is None else out_stride,
        0,
    )


def pack_sconv_params(
    b: int,
    t: int,
    d: int,
    kernel_size: int = 4,
    is_dynamic: int = 0,
    state_stride_rows: int = 3,
    null_row_index: int = 0,
    num_state_rows: int = 16,
    in_stride: int | None = None,
    out_stride: int | None = None,
) -> bytes:
    """Pack `GrainSconvParams` matching `include/grain/abi/m3_spec_loop.h`."""
    spec = ABI_STRUCTS["GrainSconvParams"]
    return struct.pack(
        spec.struct_format,
        b,
        t,
        d,
        kernel_size,
        is_dynamic,
        state_stride_rows,
        null_row_index,
        num_state_rows,
        d if in_stride is None else in_stride,
        d if out_stride is None else out_stride,
        0,
        0,
    )


def pack_loop_controller_params(
    m: int,
    h: int,
    pass_idx: int = 0,
    rank: int = 64,
    eps: float = 1e-6,
    qk_clip_threshold: float = 0.0,
    rel_clip_threshold: float = 0.0,
    softcap: float = 30.0,
    num_q_heads: int = 0,
    num_kv_heads: int = 0,
    head_dim: int = 0,
    vocab_size: int = 0,
    valid_vocab_size: int = 0,
    in_stride: int | None = None,
    out_stride: int | None = None,
    flags: int = 0,
) -> bytes:
    """Pack `GrainLoopControllerParams` matching `include/grain/abi/m3_spec_loop.h`."""
    spec = ABI_STRUCTS["GrainLoopControllerParams"]
    default_stride = vocab_size if vocab_size > 0 else h
    return struct.pack(
        spec.struct_format,
        m,
        h,
        pass_idx,
        rank,
        eps,
        qk_clip_threshold,
        rel_clip_threshold,
        softcap,
        num_q_heads,
        num_kv_heads,
        head_dim,
        vocab_size,
        valid_vocab_size,
        default_stride if in_stride is None else in_stride,
        default_stride if out_stride is None else out_stride,
        flags,
    )


def pack_situ_moe_params(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    top_k: int,
    has_router_bias: int = 0,
    scale_group_size: int = 16,
    k_padded: int | None = None,
    a_stride: int | None = None,
    b_scale_stride: int | None = None,
    c_stride: int | None = None,
    use_sigmoid: int = 1,
    normalize_weights: int = 1,
    has_expert_bias: int = 0,
    fused_w13: int = 0,
) -> bytes:
    """Pack `GrainSituMoeParams` matching `include/grain/abi/m3_spec_loop.h`."""
    if scale_group_size not in (16, 32):
        raise ValueError(f"scale_group_size must be 16 or 32, got {scale_group_size}")
    kp = s_elems_for_bits(k, 4) if k_padded is None else k_padded
    bs = (kp // scale_group_size) if b_scale_stride is None else b_scale_stride
    spec = ABI_STRUCTS["GrainSituMoeParams"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        num_experts,
        top_k,
        has_router_bias,
        scale_group_size,
        kp,
        k if a_stride is None else a_stride,
        bs,
        n if c_stride is None else c_stride,
        use_sigmoid,
        normalize_weights,
        has_expert_bias,
        fused_w13,
        0,
    )


def pack_ring_verify_params(
    b: int,
    max_draft_tokens: int = 7,
    ring_capacity: int = 10,
    vocab_size: int = 200192,
    valid_vocab_size: int = 200058,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    null_row_index: int = 0,
    logits_stride: int | None = None,
    num_state_rows: int = 16,
) -> bytes:
    """Pack `GrainRingVerifyParams` matching `include/grain/abi/m3_spec_loop.h`."""
    spec = ABI_STRUCTS["GrainRingVerifyParams"]
    return struct.pack(
        spec.struct_format,
        b,
        max_draft_tokens,
        ring_capacity,
        vocab_size,
        valid_vocab_size,
        temperature,
        top_k,
        top_p,
        null_row_index,
        vocab_size if logits_stride is None else logits_stride,
        num_state_rows,
        0,
    )


def pack_dflash2_params(
    b: int,
    block_size: int = 8,
    h: int = 2304,
    num_target_layers: int = 4,
    vocab_size: int = 200192,
    valid_vocab_size: int = 200058,
    selector_rank: int = 256,
    selector_top_k: int = 16,
    final_logit_softcapping: float = 30.0,
    softcap_after_correction: int = 1,
    mask_token_id: int = 200057,
    eps: float = 1e-6,
    in_stride: int | None = None,
    out_stride: int | None = None,
    logits_stride: int | None = None,
) -> bytes:
    """Pack `GrainDflash2Params` matching `include/grain/abi/m3_spec_loop.h`."""
    spec = ABI_STRUCTS["GrainDflash2Params"]
    return struct.pack(
        spec.struct_format,
        b,
        block_size,
        h,
        num_target_layers,
        vocab_size,
        valid_vocab_size,
        selector_rank,
        selector_top_k,
        final_logit_softcapping,
        softcap_after_correction,
        mask_token_id,
        eps,
        h if in_stride is None else in_stride,
        h if out_stride is None else out_stride,
        selector_rank if logits_stride is None else logits_stride,
        0,
    )


def pack_mtp_dspark_params(
    b: int,
    block_size: int = 8,
    h: int = 2048,
    markov_rank: int = 256,
    vocab_size: int = 200192,
    valid_vocab_size: int = 200058,
    eps: float = 1e-6,
    final_logit_softcapping: float = 30.0,
    in_stride: int | None = None,
    out_stride: int | None = None,
    num_state_rows: int = 16,
    null_row_index: int = 0,
) -> bytes:
    """Pack `GrainMtpDsparkParams` matching `include/grain/abi/m3_spec_loop.h`."""
    spec = ABI_STRUCTS["GrainMtpDsparkParams"]
    return struct.pack(
        spec.struct_format,
        b,
        block_size,
        h,
        markov_rank,
        vocab_size,
        valid_vocab_size,
        eps,
        final_logit_softcapping,
        h if in_stride is None else in_stride,
        h if out_stride is None else out_stride,
        num_state_rows,
        null_row_index,
    )


def pack_moe_grouped_nax_params(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    top_k: int,
    tile_m: int = 64,
    max_tiles: int | None = None,
    a_stride: int | None = None,
    b_stride: int | None = None,
    b_scale_stride: int | None = None,
    c_stride: int | None = None,
    a_indexed_by_token: int = 1,
    s2_per_half: int = 0,
    act_mode: int = 0,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    bits: int = 4,
) -> bytes:
    """Pack `GrainMoeGroupedNaxParams` matching `include/grain/abi/moe.h`."""
    if tile_m <= 0 or tile_m > 64:
        raise ValueError(f"tile_m must be in [1, 64], got {tile_m}")
    bs_elems = s_elems_for_bits(k, bits) if b_stride is None else b_stride
    group_sz = 16 if bits == 4 else 32
    sc_stride = (bs_elems // group_sz) if b_scale_stride is None else b_scale_stride
    mt = (div_ceil(m * top_k, tile_m) + num_experts) if max_tiles is None else max_tiles
    spec = ABI_STRUCTS["GrainMoeGroupedNaxParams"]
    return struct.pack(
        spec.struct_format,
        m,
        n,
        k,
        num_experts,
        top_k,
        tile_m,
        mt,
        k if a_stride is None else a_stride,
        bs_elems,
        sc_stride,
        (n // 2 if act_mode != 0 else n) if c_stride is None else c_stride,
        a_indexed_by_token,
        s2_per_half,
        act_mode,
        gate_softcap,
        up_softcap,
    )


def pack_gdn_prefill_params(
    m: int,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    conv_channels: int | None = None,
    qk_stride: int | None = None,
    v_stride: int | None = None,
    state_row_stride_f32: int = 0,
    s_offset_f32: int = 0,
    conv_offset_bf16: int = 0,
    num_state_rows: int = 16,
    decay_is_log: int = 0,
    has_gated_rmsnorm: int = 0,
    gate_mode: int = 0,
    rms_eps: float = 1e-6,
) -> bytes:
    """Pack `GrainGdnPrefillParams` matching `include/grain/abi/hybrid_sidecar.h`."""
    cc = (2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim) if conv_channels is None else conv_channels
    spec = ABI_STRUCTS["GrainGdnPrefillParams"]
    return struct.pack(
        spec.struct_format,
        m,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        cc,
        (num_k_heads * head_k_dim) if qk_stride is None else qk_stride,
        (num_v_heads * head_v_dim) if v_stride is None else v_stride,
        state_row_stride_f32,
        s_offset_f32,
        conv_offset_bf16,
        num_state_rows,
        decay_is_log,
        has_gated_rmsnorm,
        gate_mode,
        rms_eps,
    )


def pack_flash_prefill_qsa_params(
    m: int,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    q_stride: int | None = None,
    gate_stride: int | None = None,
    o_stride: int | None = None,
    page_tokens: int = 64,
    max_pages_per_seq: int = 512,
    num_pages: int = 512,
    is_paged: int = 1,
    has_output_gate: int = 1,
    sm_scale: float | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    k_heads_stride: int = 0,
) -> bytes:
    """Pack `GrainFlashPrefillQsaParams` matching `include/grain/abi/attention.h`."""
    qs = (num_q_heads * head_dim) if q_stride is None else q_stride
    gs = qs if gate_stride is None else gate_stride
    os_ = qs if o_stride is None else o_stride
    sc = (head_dim**-0.5) if sm_scale is None else sm_scale
    spec = ABI_STRUCTS["GrainFlashPrefillQsaParams"]
    return struct.pack(
        spec.struct_format,
        m,
        num_q_heads,
        num_kv_heads,
        head_dim,
        qs,
        gs,
        os_,
        page_tokens,
        max_pages_per_seq,
        num_pages,
        is_paged,
        has_output_gate,
        sc,
        k_scale,
        v_scale,
        k_heads_stride,
    )


def pack_flash_prefill_rel_sink_params(
    m: int,
    num_q_heads: int = 24,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    d_rel: int = 16,
    rel_extent: int = 1024,
    is_local: int = 1,
    window_size: int = 1024,
    kv_cap: int = 1024,
    page_tokens: int = 128,
    max_pages_per_seq: int = 512,
    num_pages: int = 512,
    sm_scale: float | None = None,
    log_alpha: float = 0.0,
    log_floor: int = 128,
    flags: int = 5,
) -> bytes:
    """Pack `GrainFlashPrefillRelSinkParams` matching `include/grain/abi/attention.h`."""
    sc = (head_dim**-0.5) if sm_scale is None else sm_scale
    spec = ABI_STRUCTS["GrainFlashPrefillRelSinkParams"]
    return struct.pack(
        spec.struct_format,
        m,
        num_q_heads,
        num_kv_heads,
        head_dim,
        d_rel,
        rel_extent,
        is_local,
        window_size,
        kv_cap,
        page_tokens,
        max_pages_per_seq,
        num_pages,
        sc,
        log_alpha,
        log_floor,
        flags,
    )
