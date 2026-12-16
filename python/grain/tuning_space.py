"""Valid tile, BM, and M0 roofline search spaces for `grain` kernels."""

from __future__ import annotations

from dataclasses import dataclass

from grain.specialize import div_ceil


@dataclass(frozen=True)
class TileConfig:
    """2D output tile configuration for `matmul2d` cooperative-tensor kernels."""

    tm: int
    tn: int
    simdgroups: int = 4

    @property
    def suffix(self) -> str:
        return f"{self.tm}x{self.tn}"

    @property
    def required_threads_per_threadgroup(self) -> int:
        return 32 * self.simdgroups


VALID_MATMUL_TILES: tuple[TileConfig, ...] = (
    TileConfig(32, 32, 4),
    TileConfig(64, 32, 4),
    TileConfig(64, 64, 4),
    TileConfig(128, 64, 4),
)

VALID_QMV_BM: tuple[int, ...] = (1, 2, 4, 8)

# Authoritative PLAN.md §7.3 M0.1 & M0.2 benchmark sweeps
M0_1_SIZES_MIB: tuple[int, ...] = (64, 256, 1024, 4096)
M0_2_M_VALUES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048, 4096)
M0_2_NK_SHAPES: tuple[tuple[int, int], ...] = (
    (4096, 4096),
    (5120, 5120),
    (11008, 4096),
    (4096, 2880),
)


@dataclass(frozen=True)
class DispatchConfig:
    """Concrete GPU dispatch geometry for a `grain` kernel entry point."""

    entry_point: str
    grid: tuple[int, int, int]
    threads_per_threadgroup: tuple[int, int, int]
    required_threads_per_threadgroup: int


def select_qmv_bm(m: int) -> int:
    """Select the canonical `BM` row-blocking specialization for `qmv4_*` at row count `m`."""
    if m <= 0:
        raise ValueError(f"M must be positive, got {m}")
    if m == 1:
        return 1
    if m == 2:
        return 2
    if m <= 4:
        return 4
    return 8


def candidate_configs(kernel_prefix: str, m: int, n: int, k: int) -> list[DispatchConfig]:
    """Enumerate valid dispatch configurations for a linear or `qmv4` kernel prefix."""
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Shape (M={m}, N={n}, K={k}) must be positive")

    if kernel_prefix in ("qmv4_mxfp4", "qmv4_qa8", "qmv4_pqa8", "qmv8_int8"):
        return [
            DispatchConfig(
                entry_point=f"{kernel_prefix}_bm{bm}",
                grid=(div_ceil(n, 4), div_ceil(m, bm), 1),
                threads_per_threadgroup=(128, 1, 1),
                required_threads_per_threadgroup=128,
            )
            for bm in VALID_QMV_BM
        ]

    return [
        DispatchConfig(
            entry_point=f"{kernel_prefix}_{tile.suffix}",
            grid=(div_ceil(n, tile.tn), div_ceil(m, tile.tm), 1),
            threads_per_threadgroup=(tile.required_threads_per_threadgroup, 1, 1),
            required_threads_per_threadgroup=tile.required_threads_per_threadgroup,
        )
        for tile in VALID_MATMUL_TILES
    ]
