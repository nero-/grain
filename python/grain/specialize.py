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
