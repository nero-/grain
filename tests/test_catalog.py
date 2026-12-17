"""Unit tests for the `grain` Python catalog, layout rules, and leaf boundary."""

from __future__ import annotations

import ast
import re
import struct

import pytest

import grain
from grain.catalog import ABI_STRUCTS, KERNEL_CATALOG, kernel_path, list_entry_points, repo_root
from grain.specialize import (
    align_up,
    pack_act_prep_params,
    pack_attn_res_params,
    pack_bandwidth_params,
    pack_completion_finalize_params,
    pack_dflash2_params,
    pack_fc2_scatter_params,
    pack_flash_prefill_params,
    pack_flash_prefill_qsa_params,
    pack_flash_prefill_rel_sink_params,
    pack_gather_rows_params,
    pack_gdn_prefill_params,
    pack_gdn_step_params,
    pack_gemm_params,
    pack_gpt_oss_swiglu_params,
    pack_hc_mix_params,
    pack_kv_write_params,
    pack_logprobs_params,
    pack_loop_controller_params,
    pack_moe_gemm_params,
    pack_moe_grouped_nax_params,
    pack_mtp_dspark_params,
    pack_nvfp4_params,
    pack_paged_decode_params,
    pack_paged_extend_params,
    pack_penalty_hist_params,
    pack_philox_sample_params,
    pack_ple_gather_params,
    pack_pqa8_params,
    pack_qa8_params,
    pack_qk_norm_rope_params,
    pack_qmv_params,
    pack_qsa_attn_params,
    pack_ring_verify_params,
    pack_rmsnorm_params,
    pack_router_topk_params,
    pack_save_hidden_params,
    pack_sconv_params,
    pack_situ_moe_params,
    pack_sliding_sink_attn_params,
    pack_state_copy_params,
    pack_subspace_steer_params,
    pack_swiglu_params,
    preprocess_msl,
    s_elems_for_bits,
    scale_stride_ue8m0,
    validate_mx_tensor_layout,
    validate_pqa8_layout,
    validate_qa8_layout,
)
from grain.tuning_space import (
    M0_1_SIZES_MIB,
    M0_2_M_VALUES,
    M0_2_NK_SHAPES,
    VALID_MATMUL_TILES,
    candidate_configs,
    select_qmv_bm,
)

FORBIDDEN_IMPORTS = {"superalloy", "alloys", "smelt", "quench", "crucible", "forge", "ingot"}


def test_leaf_repo_zero_forbidden_imports() -> None:
    """Enforce the 3-repo acyclic DAG: `grain` must never import `superalloy` or `alloys`."""
    py_root = repo_root() / "python" / "grain"
    py_files = sorted(py_root.rglob("*.py"))
    assert py_files, "Expected Python modules under python/grain/"

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"{path} imports forbidden module {top!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"{path} imports forbidden module {top!r}"


def test_all_catalog_kernels_and_entry_points_exist() -> None:
    """Every catalog entry maps to an existing `.metal` file containing every entry point."""
    assert len(KERNEL_CATALOG) == 56
    assert len(list_entry_points()) == 175
    assert len(ABI_STRUCTS) == 44

    all_eps = set(list_entry_points())
    for ep in (
        "paged_kv_write_4o6",
        "paged_decode_4o6",
        "paged_extend_4o6",
        "flash_prefill_nax_4o6",
        "router_topk_f32",
        "moe_mxfp4_decode_bm1",
        "moe_mxfp4_prefill",
        "moe_w4a8_longk_decode",
        "moe_w4a8_longk_prefill",
        "fc2_scatter_add_bf16",
        "gpt_oss_swiglu_clamp",
        "qmv4_nvfp4_bm1",
        "qmv4_nvfp4_bm2",
        "qmv4_nvfp4_bm4",
        "gemm_nvfp4_w4a16_64x64",
        "gemm_nvfp4_w4a16_128x64",
        "sliding_sink_decode_bf16",
        "sliding_sink_decode_fp8",
        "sliding_sink_decode_4o6",
        "sliding_sink_extend_bf16",
        "sliding_sink_extend_fp8",
        "sliding_sink_extend_4o6",
        "gdn_decode_step_fp32",
        "gdn_prefill_chunk_fp32",
        "qsa_decode_bf16_d256",
        "qsa_decode_fp8_d256",
        "qsa_decode_4o6_d256",
        "qsa_extend_bf16_d256",
        "qsa_extend_4o6_d256",
        "hc_4stream_pre_bf16",
        "hc_4stream_post_bf16",
        "ple_gather_bf16",
        "ple_gather_mxfp4",
        "subspace_steer_bf16",
        "subspace_steer_residual_rmsnorm_bf16",
        "attn_res_mix_bf16",
        "sconv_step_bf16",
        "sconv_prefill_bf16",
        "loop_controller_gate_bf16",
        "qk_l2_clip_value_norm_bf16",
        "logit_softcap_bf16_to_f32",
        "router_topk_bias_bf16",
        "situ_activation_bf16",
        "moe_nvfp4_w4a16_decode_bm1",
        "moe_nvfp4_w4a16_prefill",
        "ring_verify_accept",
        "ring_commit_advance",
        "ring_rollback_discard",
        "dflash2_context_fuse_bf16",
        "dflash2_embed_norm_mask_bf16",
        "dflash2_shortlist_select_f32",
        "mtp_fuse_embed_hidden_bf16",
        "dspark_markov_step_bf16",
        "gemm_bf16_out_64x64",
        "gemm_bf16_out_128x64",
        "gemm_mxfp8_w8a16_nax_64x64_bf16",
        "gemm_mxfp8_w8a16_nax_128x64_bf16",
        "gemm_mxfp8_w8a16_nax_64x64_f32",
        "moe_sort_tokens_by_expert",
        "moe_gather_sorted_a_bf16",
        "moe_nvfp4_w4a16_grouped_nax_bf16",
        "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16",
        "moe_mxfp8_w8a16_grouped_nax_bf16",
        "moe_weighted_scatter_reduce_bf16",
        "gdn_conv1d_prefill_bf16",
        "gdn_prefill_chunk_wy_nax_fp32",
        "flash_prefill_nax_4o6_d256_qsa",
        "flash_prefill_nax_rel_sink_bf16",
    ):
        assert ep in all_eps, f"Expected Week 2/3/4 entry point {ep!r} in catalog"

    for name, spec in KERNEL_CATALOG.items():
        path = kernel_path(name)
        assert path.is_file(), f"Missing kernel file for {name}: {path}"
        src = path.read_text(encoding="utf-8")
        for ep in spec.entry_points:
            assert ep in src, f"Entry point {ep!r} not found in {path}"
        assert spec.abi_struct in ABI_STRUCTS
        assert spec.msl_version == "4.1"
        if spec.requires_scale_plane:
            assert spec.transpose_left is False
            assert spec.transpose_right is True


def test_k2880_padded_stride_and_scale_stride_laws() -> None:
    """Verify silicon-verified K=2880 -> S_elems=3072 (4-bit) / 2944 (8-bit) stride rules."""
    mxfp4 = validate_mx_tensor_layout(k=2880, rows=4096, bits=4)
    assert mxfp4.s_elems == 3072
    assert mxfp4.data_row_bytes == 1536
    assert mxfp4.data_row_bytes % 128 == 0
    assert mxfp4.scale_row_bytes == 96  # S_elems / 32, NOT K / 32 (90)!
    assert mxfp4.data_total_bytes == 4096 * 1536
    assert mxfp4.scale_total_bytes == 4096 * 96

    mxfp8 = validate_mx_tensor_layout(k=2880, rows=4096, bits=8)
    assert mxfp8.s_elems == 2944
    assert mxfp8.data_row_bytes == 2944
    assert mxfp8.data_row_bytes % 128 == 0
    assert mxfp8.scale_row_bytes == 92  # 2944 / 32

    assert s_elems_for_bits(4096, 4) == 4096
    assert s_elems_for_bits(2880, 4) == 3072
    assert s_elems_for_bits(2880, 8) == 2944
    assert s_elems_for_bits(2880, 2) == 3072
    assert scale_stride_ue8m0(3072) == 96


def test_mx_and_qa8_validation_rejects_bad_geometry() -> None:
    with pytest.raises(ValueError, match="multiple of 32"):
        validate_mx_tensor_layout(k=2888, rows=64, bits=4)
    with pytest.raises(ValueError, match="128-byte aligned"):
        validate_mx_tensor_layout(k=2880, rows=64, bits=4, data_offset=64)
    with pytest.raises(ValueError, match="128-byte aligned"):
        validate_mx_tensor_layout(k=2880, rows=64, bits=4, scale_offset=32)

    qa8 = validate_qa8_layout(k=2880, rows=4096)
    assert qa8.num_groups == 45  # non-multiple of 4 (VERDICT.md B2)
    assert qa8.a_stride_elems == 2944
    assert qa8.b_stride_elems == 3072
    assert qa8.b_row_bytes == 1536

    with pytest.raises(ValueError, match="multiple of 64"):
        validate_qa8_layout(k=2848, rows=64)

    pqa8_g64 = validate_pqa8_layout(k=2880, rows=4096, group_size=64)
    assert pqa8_g64.num_groups == 45
    assert pqa8_g64.a_stride_elems == 2944
    assert pqa8_g64.b_stride_elems == 3072
    assert pqa8_g64.b_row_bytes == 1536

    pqa8_g128 = validate_pqa8_layout(k=4096, rows=4096, group_size=128)
    assert pqa8_g128.num_groups == 32
    assert pqa8_g128.a_stride_elems == 4096
    assert pqa8_g128.b_stride_elems == 4096
    assert pqa8_g128.b_row_bytes == 2048

    with pytest.raises(ValueError, match="64 or 128"):
        validate_pqa8_layout(k=256, rows=64, group_size=32)
    with pytest.raises(ValueError, match="multiple of 128"):
        validate_pqa8_layout(k=2880, rows=64, group_size=128)


def test_abi_struct_packing_matches_c_headers() -> None:
    """Verify exact packed byte sizes and field layouts against all `include/grain/abi/*.h` headers."""
    header_cache: dict[str, str] = {}
    for name, spec in ABI_STRUCTS.items():
        if spec.header not in header_cache:
            hdr_path = repo_root() / "include" / spec.header
            assert hdr_path.is_file(), f"Missing ABI header for {name}: {hdr_path}"
            header_cache[spec.header] = hdr_path.read_text(encoding="utf-8")
        header_text = header_cache[spec.header]
        assert f"struct {name}" in header_text
        assert struct.calcsize(spec.struct_format) == spec.size_bytes
        assert f"sizeof({name}) == {spec.size_bytes}" in header_text
        assert f"alignof({name}) == {spec.alignment}" in header_text

    b_gemm = pack_gemm_params(64, 4096, 2880, 2880, 3072, 4096, 0, 96)
    assert len(b_gemm) == 32
    assert struct.unpack("<8I", b_gemm) == (64, 4096, 2880, 2880, 3072, 4096, 0, 96)

    b_qa8 = pack_qa8_params(64, 4096, 2880, 2944, 3072, 4096, 64)
    assert len(b_qa8) == 32
    assert struct.unpack("<8I", b_qa8) == (64, 4096, 2880, 2944, 3072, 4096, 64, 45)

    b_pqa8 = pack_pqa8_params(64, 4096, 2880, 2944, 3072, 4096, 64)
    assert len(b_pqa8) == 32
    assert struct.unpack("<8I", b_pqa8) == (64, 4096, 2880, 2944, 3072, 4096, 64, 45)

    b_pqa8_128 = pack_pqa8_params(64, 4096, 4096, 4096, 4096, 4096, 128)
    assert len(b_pqa8_128) == 32
    assert struct.unpack("<8I", b_pqa8_128) == (64, 4096, 4096, 4096, 4096, 4096, 128, 32)

    b_prep = pack_act_prep_params(64, 2880, 2880, 3072, 96, 32)
    assert len(b_prep) == 32
    assert struct.unpack("<8I", b_prep) == (64, 2880, 2880, 3072, 96, 32, 0, 0)

    b_qmv = pack_qmv_params(8, 4096, 2880, 2880, 3072, 4096, 96, 32)
    assert len(b_qmv) == 32
    assert struct.unpack("<8I", b_qmv) == (8, 4096, 2880, 2880, 3072, 4096, 96, 32)

    b_bw = pack_bandwidth_params(1 << 24, 1)
    assert len(b_bw) == 16
    assert struct.unpack("<Q2I", b_bw) == (1 << 24, 1, 0)

    assert len(pack_rmsnorm_params(64, 2560, 2560, 2560, 1e-6)) == 32
    assert len(pack_qk_norm_rope_params(64, 32, 8, 128, 4096, 1024, 1e-6, 1e6)) == 48
    assert len(pack_swiglu_params(64, 9728, 9728, 9728, 9728, 0)) == 32
    assert len(pack_kv_write_params(64, 8, 128, 1024, 1024, 64, 128)) == 48
    assert len(pack_paged_decode_params(4, 32, 8, 128, 4096, 4096, 64, 512, 4, 512, 0.08838835)) == 64
    assert len(pack_paged_extend_params(64, 4, 32, 8, 128, 4096, 4096, 64, 512, 512, 0.08838835)) == 64
    assert len(pack_flash_prefill_params(512, 512, 0, 32, 8, 128, 4096, 1024, 1024, 4096, 64, 0, 0.08838835)) == 64
    assert len(pack_state_copy_params(4, 16, 4096, 4096, 0)) == 32
    assert len(pack_save_hidden_params(4, 64, 2560, 2560, 16, 8192, 256)) == 32
    assert len(pack_gather_rows_params(64, 151936, 64, 2560, 2560, 2560)) == 32
    assert len(pack_penalty_hist_params(4, 4, 151936, 151936)) == 16
    assert len(pack_philox_sample_params(4, 4, 151936, 151936, 151936, 4748)) == 32
    assert len(pack_logprobs_params(4, 4, 8, 0, 151936, 151936, 20)) == 32
    assert len(pack_completion_finalize_params(4, 4, 8, 1, -1)) == 24

    b_router = pack_router_topk_params(8, 32, 4, 32, 0, 1, 1)
    assert len(b_router) == 32
    assert struct.unpack("<8I", b_router) == (8, 32, 4, 32, 0, 1, 1, 0)

    b_moe = pack_moe_gemm_params(1, 5760, 2880, 2880, 3072, 96, 5760, 32, 4, 32, 90, 1)
    assert len(b_moe) == 48
    assert struct.unpack("<12I", b_moe) == (1, 5760, 2880, 2880, 3072, 96, 5760, 32, 4, 32, 90, 1)

    b_scatter = pack_fc2_scatter_params(8, 2880, 4, 2880, 2880, 1)
    assert len(b_scatter) == 32
    assert struct.unpack("<8I", b_scatter) == (8, 2880, 4, 2880, 2880, 1, 0, 0)

    b_oss_swiglu = pack_gpt_oss_swiglu_params(16, 2880, 5760, 2880, 2880, 1, 1.702, 7.0)
    assert len(b_oss_swiglu) == 32
    u_oss = struct.unpack("<6I2f", b_oss_swiglu)
    assert u_oss[:6] == (16, 2880, 5760, 2880, 2880, 1)
    assert u_oss[6] == pytest.approx(1.702, rel=1e-6)
    assert u_oss[7] == pytest.approx(7.0, rel=1e-6)

    b_nvfp4 = pack_nvfp4_params(64, 4096, 2880, 2880, 3072, 192, 4096, 0.25)
    assert len(b_nvfp4) == 32
    u_nv = struct.unpack("<7If", b_nvfp4)
    assert u_nv[:7] == (64, 4096, 2880, 2880, 3072, 192, 4096)
    assert u_nv[7] == pytest.approx(0.25, rel=1e-6)

    b_sink = pack_sliding_sink_attn_params(16, 4, 64, 8, 64, 4096, 4096, 64, 16, 64, 128, 1, 0.125, 1.0, 1.0)
    assert len(b_sink) == 64
    u_sink = struct.unpack("<12I3fI", b_sink)
    assert u_sink[:12] == (16, 4, 64, 8, 64, 4096, 4096, 64, 16, 64, 128, 1)
    assert u_sink[12] == pytest.approx(0.125, rel=1e-6)
    assert u_sink[15] == 0

    b_gdn = pack_gdn_step_params(4, 16, 128, 128, 2048, 2048, 262144, 0, 8, 0)
    assert len(b_gdn) == 48
    assert struct.unpack("<12I", b_gdn) == (4, 16, 128, 128, 2048, 2048, 262144, 0, 8, 0, 0, 0)

    b_qsa = pack_qsa_attn_params(16, 4, 16, 2, 256, 4096, 4096, 64, 32, 128, 8, 1, 0.0625, 1.0, 1.0)
    assert len(b_qsa) == 64
    u_qsa = struct.unpack("<12I3fI", b_qsa)
    assert u_qsa[:12] == (16, 4, 16, 2, 256, 4096, 4096, 64, 32, 128, 8, 1)
    assert u_qsa[12] == pytest.approx(0.0625, rel=1e-6)
    assert u_qsa[15] == 0

    b_hc = pack_hc_mix_params(8, 2048, 4, 2048, 2048)
    assert len(b_hc) == 32
    assert struct.unpack("<8I", b_hc) == (8, 2048, 4, 2048, 2048, 0, 0, 0)

    b_ple = pack_ple_gather_params(8, 2048, 65536, 2048, 64, 2048, 1.5, 1)
    assert len(b_ple) == 32
    u_ple = struct.unpack("<6IfI", b_ple)
    assert u_ple[:6] == (8, 2048, 65536, 2048, 64, 2048)
    assert u_ple[6] == pytest.approx(1.5, rel=1e-6)
    assert u_ple[7] == 1

    b_steer = pack_subspace_steer_params(4, 2048, 2048, 2, 2048, 2048, 2048, 0, 0, 0, 1e-6, 2048)
    assert len(b_steer) == 48
    u_steer = struct.unpack("<10IfI", b_steer)
    assert u_steer[:10] == (4, 2048, 2048, 2, 2048, 2048, 2048, 0, 0, 0)
    assert u_steer[10] == pytest.approx(1e-6, rel=1e-6)
    assert u_steer[11] == 2048

    b_attn_res = pack_attn_res_params(8, 2304, 12, 1e-6, 2304, 2304, 2304)
    assert len(b_attn_res) == 32
    u_ar = struct.unpack("<3If4I", b_attn_res)
    assert u_ar[:3] == (8, 2304, 12)
    assert u_ar[3] == pytest.approx(1e-6, rel=1e-6)
    assert u_ar[4:] == (2304, 2304, 2304, 0)

    b_sconv = pack_sconv_params(4, 8, 2304, 4, 1, 3, 0, 16, 2304, 2304)
    assert len(b_sconv) == 48
    assert struct.unpack("<12I", b_sconv) == (4, 8, 2304, 4, 1, 3, 0, 16, 2304, 2304, 0, 0)

    b_lc = pack_loop_controller_params(
        8, 2304, 2, 128, 1e-6, 10.0, 8.0, 30.0, 16, 2, 128, 200192, 200058, 2304, 2304, 1
    )
    assert len(b_lc) == 64
    u_lc = struct.unpack("<4I4f8I", b_lc)
    assert u_lc[:4] == (8, 2304, 2, 128)
    assert u_lc[7] == pytest.approx(30.0, rel=1e-6)
    assert u_lc[8:] == (16, 2, 128, 200192, 200058, 2304, 2304, 1)

    b_situ = pack_situ_moe_params(4, 2048, 2304, 64, 6, 1, 16, 2304, 2304, 144, 2048, 1, 1, 0, 1)
    assert len(b_situ) == 64
    assert struct.unpack("<16I", b_situ) == (
        4, 2048, 2304, 64, 6, 1, 16, 2304, 2304, 144, 2048, 1, 1, 0, 1, 0
    )

    b_rv = pack_ring_verify_params(4, 7, 10, 200192, 200058, 0.7, 32, 0.9, 0, 200192, 16)
    assert len(b_rv) == 48
    u_rv = struct.unpack("<5IfIf4I", b_rv)
    assert u_rv[:5] == (4, 7, 10, 200192, 200058)
    assert u_rv[5] == pytest.approx(0.7, rel=1e-6)
    assert u_rv[6] == 32
    assert u_rv[7] == pytest.approx(0.9, rel=1e-6)
    assert u_rv[8:] == (0, 200192, 16, 0)

    b_df2 = pack_dflash2_params(4, 8, 2304, 4, 200192, 200058, 256, 16, 30.0, 1, 200057, 1e-6, 2304, 9216, 256)
    assert len(b_df2) == 64
    u_df2 = struct.unpack("<8If2If4I", b_df2)
    assert u_df2[:8] == (4, 8, 2304, 4, 200192, 200058, 256, 16)
    assert u_df2[8] == pytest.approx(30.0, rel=1e-6)
    assert u_df2[9:11] == (1, 200057)
    assert u_df2[11] == pytest.approx(1e-6, rel=1e-6)
    assert u_df2[12:] == (2304, 9216, 256, 0)

    b_mtp = pack_mtp_dspark_params(4, 8, 2048, 256, 200192, 200058, 1e-6, 30.0, 2048, 2048, 16, 0)
    assert len(b_mtp) == 48
    u_mtp = struct.unpack("<6I2f4I", b_mtp)
    assert u_mtp[:6] == (4, 8, 2048, 256, 200192, 200058)
    assert u_mtp[6] == pytest.approx(1e-6, rel=1e-6)
    assert u_mtp[7] == pytest.approx(30.0, rel=1e-6)
    assert u_mtp[8:] == (2048, 2048, 16, 0)

    b_mgn = pack_moe_grouped_nax_params(512, 1024, 2048, 256, 8, 64, None, 2048, 2048, 128, 512, 1, 1, 1, 0.0, 0.0)
    assert len(b_mgn) == 64
    u_mgn = struct.unpack("<14I2f", b_mgn)
    assert u_mgn[:6] == (512, 1024, 2048, 256, 8, 64)
    assert u_mgn[11:14] == (1, 1, 1)

    b_gdnp = pack_gdn_prefill_params(512, 16, 32, 128, 128, 8192, 2048, 4096, 524288, 0, 0, 16, 0, 1, 0, 1e-6)
    assert len(b_gdnp) == 64
    u_gdnp = struct.unpack("<15If", b_gdnp)
    assert u_gdnp[:6] == (512, 16, 32, 128, 128, 8192)
    assert u_gdnp[15] == pytest.approx(1e-6, rel=1e-6)

    b_qsa_fp = pack_flash_prefill_qsa_params(512, 16, 2, 256, 4096, 4096, 4096, 64, 512, 512, 1, 1, 0.0625)
    assert len(b_qsa_fp) == 64
    u_qsa_fp = struct.unpack("<12I3fI", b_qsa_fp)
    assert u_qsa_fp[:4] == (512, 16, 2, 256)
    assert u_qsa_fp[12] == pytest.approx(0.0625, rel=1e-6)

    b_rs = pack_flash_prefill_rel_sink_params(512, 24, 8, 128, 16, 1024, 1, 1024, 1024, 128, 512, 512, None, 0.1, 128, 7)
    assert len(b_rs) == 64
    u_rs = struct.unpack("<12I2f2I", b_rs)
    assert u_rs[:6] == (512, 24, 8, 128, 16, 1024)
    assert u_rs[13] == pytest.approx(0.1, rel=1e-6)
    assert u_rs[14:] == (128, 7)


def test_preprocess_msl_inlines_all_grain_headers() -> None:
    """Inlining `#include "grain/..."` produces self-contained MSL 4.1 with no leftover grain includes."""
    dangling = re.compile(r'^\s*#include\s+"grain/', re.MULTILINE)
    for name, spec in KERNEL_CATALOG.items():
        src = preprocess_msl(kernel_path(name))
        assert not dangling.search(src), f"Dangling grain include left in preprocessed {name}"
        assert "GRAIN_COMMON_H" in src
        abi_header = ABI_STRUCTS[spec.abi_struct].header
        guard = abi_header.replace("/", "_").replace(".", "_").upper()
        assert guard in src, f"Expected ABI guard {guard} in preprocessed {name}"


def test_tuning_space_and_dispatch_geometry() -> None:
    assert M0_1_SIZES_MIB == (64, 256, 1024, 4096)
    assert M0_2_M_VALUES[0] == 1 and M0_2_M_VALUES[-1] == 4096
    assert (4096, 2880) in M0_2_NK_SHAPES
    assert [(t.tm, t.tn) for t in VALID_MATMUL_TILES] == [(32, 32), (64, 32), (64, 64), (128, 64)]

    gemm_cfgs = candidate_configs("gemm_mxfp4_a16_inline", m=65, n=129, k=2880)
    assert len(gemm_cfgs) == 4
    by_ep = {c.entry_point: c for c in gemm_cfgs}
    assert by_ep["gemm_mxfp4_a16_inline_64x64"].grid == (3, 2, 1)
    assert by_ep["gemm_mxfp4_a16_inline_128x64"].required_threads_per_threadgroup == 128

    qmv_cfgs = candidate_configs("qmv4_mxfp4", m=17, n=129, k=2880)
    assert len(qmv_cfgs) == 4
    assert len(candidate_configs("qmv4_pqa8", m=17, n=129, k=2880)) == 4
    assert len(candidate_configs("qmv8_int8", m=17, n=129, k=2880)) == 4
    assert select_qmv_bm(1) == 1
    assert select_qmv_bm(2) == 2
    assert select_qmv_bm(4) == 4
    assert select_qmv_bm(16) == 8
    assert align_up(2880, 256) == 3072
    assert hasattr(grain, "KERNEL_CATALOG")
