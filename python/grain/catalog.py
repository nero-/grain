"""Kernel and C-ABI metadata catalog for `grain`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def repo_root() -> Path:
    """Return the root directory of the `grain` repository."""
    return Path(__file__).resolve().parents[2]


def include_dir() -> Path:
    """Return the path to `include/` containing `grain/*.h` headers."""
    return repo_root() / "include"


def kernels_dir() -> Path:
    """Return the path to `kernels/` containing MSL 4.1 `.metal` sources."""
    return repo_root() / "kernels"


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
    "bandwidth": KernelSpec(
        name="bandwidth",
        family="bench",
        rel_path="kernels/bench/bandwidth.metal",
        entry_points=("bw_read_uint4", "bw_write_uint4", "bw_copy_uint4"),
        abi_struct="GrainBandwidthParams",
        required_threads_per_threadgroup=0,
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
    return repo_root() / KERNEL_CATALOG[name].rel_path


def list_entry_points() -> list[str]:
    """Return all registered MSL compute entry point names."""
    out: list[str] = []
    for spec in KERNEL_CATALOG.values():
        out.extend(spec.entry_points)
    return out
