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
