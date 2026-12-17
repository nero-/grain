#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain_m1_gate.h"
#include "grain_m2_gate.h"
#include "grain_m2_w4_gate.h"
#include "grain_m3_gate.h"
#include "grain_w2a_gate.h"
#include "grain/abi/linear.h"
#include "grain/abi/moe.h"
#include "grain/abi/hybrid_sidecar.h"
#include "grain/abi/m3_spec_loop.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace grain;
using namespace grain::ref;

namespace {

struct TileCfg {
    const char* suffix;
    uint32_t tm;
    uint32_t tn;
};

constexpr TileCfg kTiles[4] = {
    {"32x32",  32, 32},
    {"64x32",  64, 32},
    {"64x64",  64, 64},
    {"128x64", 128, 64},
};

struct KernelSuite {
    std::map<std::string, id<MTLComputePipelineState>> psos;

    bool compile_all(Metal4Context& ctx, std::string& err) {
        struct FileEntry {
            const char* path;
            std::vector<std::pair<std::string, uint32_t>> kernels; // (name, req_tg_x)
        };

        auto tile_kernels = [](const std::string& prefix) {
            std::vector<std::pair<std::string, uint32_t>> out;
            for (const auto& t : kTiles) {
                out.push_back({prefix + "_" + t.suffix, 128u});
            }
            return out;
        };

        std::vector<FileEntry> files = {
            {"kernels/linear/gemm_bf16.metal", [&]() {
                auto v = tile_kernels("gemm_bf16");
                v.push_back({"gemm_bf16_out_64x64", 128u});
                v.push_back({"gemm_bf16_out_128x64", 128u});
                return v;
            }()},
            {"kernels/linear/gemm_fp16.metal", tile_kernels("gemm_fp16")},
            {"kernels/linear/gemm_int8.metal", tile_kernels("gemm_int8")},
            {"kernels/linear/act_quant_int8_per_row.metal", {{"act_quant_int8_per_row", 256u}}},
            {"kernels/linear/gemm_w8a8_int8.metal", tile_kernels("gemm_w8a8_int8")},
            {"kernels/linear/act_quant_int8_g64.metal", {{"act_quant_int8_g64", 128u}}},
            {"kernels/linear/gemm_qa8.metal", tile_kernels("gemm_qa8")},
            {"kernels/linear/gemm_qa8_tgi8.metal", tile_kernels("gemm_qa8_tgi8")},
            {"kernels/linear/gemm_w4a8_longk.metal", [&]() {
                auto v = tile_kernels("gemm_w4a8_longk");
                v.push_back({"gemm_w4a8_longk_64x64_bk128", 128u});
                v.push_back({"gemm_w4a8_longk_128x64_bk128", 128u});
                return v;
            }()},
            {"kernels/linear/gemm_bf16_int4.metal", [&]() {
                auto v = tile_kernels("gemm_bf16_int4_direct");
                auto v2 = tile_kernels("gemm_bf16_int4_tgdequant");
                v.insert(v.end(), v2.begin(), v2.end());
                return v;
            }()},
            {"kernels/linear/act_prescale_half.metal", {{"act_prescale_half", 256u}}},
            {"kernels/linear/gemm_mxfp4_a16.metal", [&]() {
                auto v = tile_kernels("gemm_mxfp4_a16_handle");
                auto v2 = tile_kernels("gemm_mxfp4_a16_inline");
                v.insert(v.end(), v2.begin(), v2.end());
                return v;
            }()},
            {"kernels/linear/act_pack_mxfp4.metal", {{"act_pack_mxfp4", 128u}}},
            {"kernels/linear/gemm_mxfp4_a4.metal", tile_kernels("gemm_mxfp4_a4")},
            {"kernels/linear/act_pack_mxfp8.metal", {{"act_pack_mxfp8", 128u}}},
            {"kernels/linear/gemm_mxfp8_a8.metal", tile_kernels("gemm_mxfp8_a8")},
            {"kernels/linear/gemm_mxfp8_w8a16_nax.metal", {
                {"gemm_mxfp8_w8a16_nax_64x64_bf16", 128u},
                {"gemm_mxfp8_w8a16_nax_128x64_bf16", 128u},
                {"gemm_mxfp8_w8a16_nax_64x64_f32", 128u},
            }},
            {"kernels/linear/qmv4_mxfp4.metal", {
                {"qmv4_mxfp4_bm1", 128u}, {"qmv4_mxfp4_bm2", 128u},
                {"qmv4_mxfp4_bm4", 128u}, {"qmv4_mxfp4_bm8", 128u},
            }},
            {"kernels/linear/qmv4_qa8.metal", {
                {"qmv4_qa8_bm1", 128u}, {"qmv4_qa8_bm2", 128u},
                {"qmv4_qa8_bm4", 128u}, {"qmv4_qa8_bm8", 128u},
            }},
            {"kernels/linear/qmv4_pqa8.metal", {
                {"qmv4_pqa8_bm1", 128u}, {"qmv4_pqa8_bm2", 128u},
                {"qmv4_pqa8_bm4", 128u}, {"qmv4_pqa8_bm8", 128u},
            }},
            {"kernels/linear/qmv8_int8.metal", {
                {"qmv8_int8_bm1", 128u}, {"qmv8_int8_bm2", 128u},
                {"qmv8_int8_bm4", 128u}, {"qmv8_int8_bm8", 128u},
            }},
            {"kernels/bench/bandwidth.metal", {
                {"bw_read_uint4", 0u}, {"bw_write_uint4", 0u}, {"bw_copy_uint4", 0u},
            }},
            // M1 Norm, RoPE & Activation kernels
            {"kernels/norm_rope/rmsnorm.metal", {{"rmsnorm_bf16", 256u}}},
            {"kernels/norm_rope/residual_rmsnorm.metal", {{"residual_rmsnorm_bf16", 256u}}},
            {"kernels/norm_rope/qk_rmsnorm_rope.metal", {{"qk_rmsnorm_rope_bf16", 128u}}},
            {"kernels/norm_rope/swiglu.metal", {{"swiglu_bf16", 256u}}},
            // M1/M2 Paged GQA Attention & KV-Write kernels (BF16, FP8, 4o6kv)
            {"kernels/attention/paged_kv_write.metal", {
                {"paged_kv_write_bf16", 128u}, {"paged_kv_write_fp8", 128u},
                {"paged_kv_write_4o6", 128u},
            }},
            {"kernels/attention/paged_decode.metal", {
                {"paged_decode_bf16", 128u}, {"paged_decode_fp8", 128u},
                {"paged_decode_4o6", 128u}, {"paged_decode_combine", 128u},
            }},
            {"kernels/attention/paged_extend.metal", {
                {"paged_extend_bf16", 128u}, {"paged_extend_fp8", 128u},
                {"paged_extend_4o6", 128u},
            }},
            {"kernels/attention/flash_prefill_nax.metal", {
                {"flash_prefill_nax_bf16", 128u}, {"flash_prefill_nax_fp8", 128u},
                {"flash_prefill_nax_4o6", 128u},
                {"flash_prefill_nax_4o6_d256_qsa", 128u},
                {"flash_prefill_nax_rel_sink_bf16", 128u},
            }},
            // M1 Continuation State & Row kernels
            {"kernels/state/state_copy.metal", {{"state_copy_bytes", 256u}}},
            {"kernels/state/save_hidden.metal", {{"save_hidden_bf16", 256u}}},
            {"kernels/state/gather_rows.metal", {
                {"gather_rows_bf16", 256u}, {"scatter_rows_bf16", 256u},
            }},
            // M1 GPU Sampling, Penalty Hist, Logprobs & ABI 6 Completion Finalize kernels
            {"kernels/sampling/penalty_hist.metal", {
                {"penalty_hist_init", 256u}, {"penalty_hist_increment", 32u},
            }},
            {"kernels/sampling/philox_sample.metal", {{"philox_sample_f32", 256u}}},
            {"kernels/sampling/logprobs_topk.metal", {{"logprobs_topk_f32", 256u}}},
            {"kernels/sampling/completion_finalize.metal", {{"completion_finalize_abi6", 32u}}},
            // M2 Week 3 MoE, NVFP4 W4A16 & Sliding-Window + Attention-Sink kernels
            {"kernels/moe/router_topk.metal", {{"router_topk_f32", 128u}}},
            {"kernels/moe/moe_mxfp4.metal", {
                {"moe_mxfp4_decode_bm1", 128u}, {"moe_mxfp4_prefill", 128u},
            }},
            {"kernels/moe/moe_w4a8_longk.metal", {
                {"moe_w4a8_longk_decode", 128u}, {"moe_w4a8_longk_prefill", 128u},
            }},
            {"kernels/moe/fc2_scatter.metal", {
                {"fc2_scatter_add_bf16", 256u}, {"gpt_oss_swiglu_clamp", 256u},
            }},
            {"kernels/linear/nvfp4_w4a16.metal", {
                {"qmv4_nvfp4_bm1", 128u}, {"qmv4_nvfp4_bm2", 128u}, {"qmv4_nvfp4_bm4", 128u},
                {"gemm_nvfp4_w4a16_64x64", 128u}, {"gemm_nvfp4_w4a16_128x64", 128u},
            }},
            {"kernels/attention/sliding_sink_attn.metal", {
                {"sliding_sink_decode_bf16", 128u}, {"sliding_sink_decode_fp8", 128u},
                {"sliding_sink_decode_4o6", 128u}, {"sliding_sink_extend_bf16", 128u},
                {"sliding_sink_extend_fp8", 128u}, {"sliding_sink_extend_4o6", 128u},
            }},
            // M2 Week 4 Hybrid (GDN FP32, QSA D=256, 4-stream HC, PLE) & DUO Sidecar kernels
            {"kernels/hybrid/gdn_recurrence.metal", {
                {"gdn_decode_step_fp32", 128u}, {"gdn_prefill_chunk_fp32", 128u},
                {"gdn_conv1d_prefill_bf16", 128u}, {"gdn_wy_intra_chunk_fp32", 128u},
                {"gdn_prefill_chunk_wy_nax_fp32", 128u}, {"gdn_gated_rmsnorm_bf16", 128u},
            }},
            {"kernels/hybrid/qsa_attention.metal", {
                {"qsa_decode_bf16_d256", 128u}, {"qsa_decode_fp8_d256", 128u},
                {"qsa_decode_4o6_d256", 128u}, {"qsa_extend_bf16_d256", 128u},
                {"qsa_extend_4o6_d256", 128u},
            }},
            {"kernels/hybrid/hc_mixer.metal", {
                {"hc_4stream_pre_bf16", 256u}, {"hc_4stream_post_bf16", 256u},
            }},
            {"kernels/hybrid/ple_gather.metal", {
                {"ple_gather_bf16", 256u}, {"ple_gather_mxfp4", 256u},
            }},
            {"kernels/sidecar/subspace_steer.metal", {
                {"subspace_steer_bf16", 256u}, {"subspace_steer_residual_rmsnorm_bf16", 256u},
            }},
            // M3 Looped-Core Inkling-2-Mini + SiTU NVFP4 MoE + Ring Verify #120 + DFlash2 + MTP/DSpark
            {"kernels/loop/attn_res.metal", {{"attn_res_mix_bf16", 256u}}},
            {"kernels/loop/sconv.metal", {
                {"sconv_step_bf16", 256u}, {"sconv_prefill_bf16", 256u},
            }},
            {"kernels/loop/loop_controller.metal", {
                {"loop_controller_gate_bf16", 256u},
                {"qk_l2_clip_value_norm_bf16", 128u},
                {"logit_softcap_bf16_to_f32", 256u},
            }},
            {"kernels/moe/situ_moe.metal", {
                {"router_topk_bias_bf16", 128u},
                {"situ_activation_bf16", 256u},
                {"moe_nvfp4_w4a16_decode_bm1", 128u},
                {"moe_nvfp4_w4a16_prefill", 128u},
            }},
            {"kernels/spec/ring_verify.metal", {
                {"ring_verify_accept", 256u},
                {"ring_commit_advance", 32u},
                {"ring_rollback_discard", 32u},
            }},
            {"kernels/spec/dflash2_draft.metal", {
                {"dflash2_context_fuse_bf16", 256u},
                {"dflash2_embed_norm_mask_bf16", 256u},
                {"dflash2_shortlist_select_f32", 256u},
            }},
            {"kernels/spec/mtp_dspark.metal", {
                {"mtp_fuse_embed_hidden_bf16", 128u},
                {"dspark_markov_step_bf16", 256u},
            }},
            // Wave 2A Sorted Expert-Grouped NAX NVFP4 & MXFP8 MoE Prefill
            {"kernels/moe/moe_grouped_nax.metal", {
                {"moe_sort_tokens_by_expert", 256u},
                {"moe_gather_sorted_a_bf16", 256u},
                {"moe_nvfp4_w4a16_grouped_nax_bf16", 128u},
                {"moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16", 128u},
                {"moe_nvfp4_w4a16_grouped_nax_tm32_bf16", 128u},
                {"moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16", 128u},
                {"moe_nvfp4_w4a16_grouped_nax_tm16_bf16", 128u},
                {"moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16", 128u},
                {"moe_mxfp8_w8a16_grouped_nax_bf16", 128u},
                {"moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16", 128u},
                {"moe_weighted_scatter_reduce_bf16", 256u},
            }},
        };

        for (const auto& f : files) {
            id<MTLLibrary> lib = ctx.compile_file(f.path, err);
            if (!lib) {
                return false;
            }
            for (const auto& [name, req_tg] : f.kernels) {
                id<MTLComputePipelineState> pso = ctx.build_pso(lib, name, req_tg, err);
                if (!pso) {
                    return false;
                }
                psos[name] = pso;
            }
        }
        return true;
    }
};

struct GateStats {
    int passed = 0;
    int failed = 0;
};

static constexpr size_t kGuardElems = 1024; // 4 KiB guard tail

// Helper to verify float output + guard tail
bool check_result(const std::string& label,
                  const float* got,
                  const double* expected,
                  uint32_t M,
                  uint32_t N,
                  uint32_t C_stride,
                  double max_norm_err_tol,
                  double max_nrmse_tol,
                  GateStats& stats) {
    const size_t active_elems = static_cast<size_t>(M) * C_stride;
    if (!verify_guard_f32(got, active_elems, kGuardElems)) {
        std::printf("[FAIL] %s: GUARD TAIL CORRUPTED!\n", label.c_str());
        ++stats.failed;
        return false;
    }
    ErrorMetrics em = compare_f32_vs_f64(got, expected, M, N, C_stride);
    const double scale_ref = std::max(1.0, em.ref_rms);
    const double nrmse = em.rmse / scale_ref;
    const double norm_max_err = em.max_abs_err / scale_ref;
    bool ok = (em.nan_or_inf_count == 0) &&
              (norm_max_err <= max_norm_err_tol) &&
              (nrmse <= max_nrmse_tol);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g norm_max=%.6g (tol %.3g) nrmse=%.6g (tol %.3g)\n",
                    label.c_str(), em.nan_or_inf_count, em.max_abs_err, norm_max_err,
                    max_norm_err_tol, nrmse, max_nrmse_tol);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

// ---------------------------------------------------------------------------
// Per-path test runners (always poison scratch + output + guard before dispatch)
// ---------------------------------------------------------------------------

bool test_path1_bf16(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                     const TileCfg& tile, GateStats& stats, bool outlier_1e5 = false) {
    @autoreleasepool {
        Rng rng(1001ull + M * 31 + N * 17 + K);
        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        std::vector<double> B_ref(static_cast<size_t>(N) * K);

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(N) * K * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pA = static_cast<uint16_t*>(bufA.contents);
        auto* pB = static_cast<uint16_t*>(bufB.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            float v = rng.uniform_pm1() * (outlier_1e5 && (i % 97 == 0) ? 1e5f : 1.0f);
            pA[i] = float_to_bf16(v);
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }
        for (size_t i = 0; i < B_ref.size(); ++i) {
            pB[i] = float_to_bf16(rng.uniform_pm1());
            B_ref[i] = static_cast<double>(bf16_to_float(pB[i]));
        }
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainGemmParams params{M, N, K, K, K, N, 0, 0};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[std::string("gemm_bf16_") + tile.suffix]];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path1 bf16 (%u,%u,%u) %s: %s\n", M, N, K, tile.suffix, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path1_bf16_" + std::string(tile.suffix) +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_path2_fp16(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                     const TileCfg& tile, GateStats& stats) {
    @autoreleasepool {
        Rng rng(2001ull + M * 31 + N * 17 + K);
        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        std::vector<double> B_ref(static_cast<size_t>(N) * K);

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(N) * K * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pA = static_cast<uint16_t*>(bufA.contents);
        auto* pB = static_cast<uint16_t*>(bufB.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            pA[i] = float_to_fp16(rng.uniform_pm1());
            A_ref[i] = static_cast<double>(fp16_to_float(pA[i]));
        }
        for (size_t i = 0; i < B_ref.size(); ++i) {
            pB[i] = float_to_fp16(rng.uniform_pm1());
            B_ref[i] = static_cast<double>(fp16_to_float(pB[i]));
        }
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainGemmParams params{M, N, K, K, K, N, 0, 0};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[std::string("gemm_fp16_") + tile.suffix]];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path2 fp16 (%u,%u,%u) %s: %s\n", M, N, K, tile.suffix, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path2_fp16_" + std::string(tile.suffix) +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_path3_int8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                     const TileCfg& tile, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_8bit(K);
        Rng rng(3001ull + M * 31 + N * 17 + K);

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * S_elems);
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(N) * S_elems);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(int32_t));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        std::memset(bufA.contents, 0, static_cast<size_t>(M) * S_elems);
        std::memset(bufB.contents, 0, static_cast<size_t>(N) * S_elems);
        auto* pA = static_cast<int8_t*>(bufA.contents);
        auto* pB = static_cast<int8_t*>(bufB.contents);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                pA[static_cast<size_t>(m) * S_elems + k] = static_cast<int8_t>(rng.uniform_int(-127, 127));
            }
        }
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) {
                pB[static_cast<size_t>(n) * S_elems + k] = static_cast<int8_t>(rng.uniform_int(-127, 127));
            }
        }
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainGemmParams params{M, N, K, S_elems, S_elems, N, 0, 0};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[std::string("gemm_int8_") + tile.suffix]];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path3 int8 (%u,%u,%u) %s: %s\n", M, N, K, tile.suffix, err.c_str());
            ++stats.failed;
            return false;
        }

        if (!verify_guard_f32(bufC.contents, static_cast<size_t>(M) * N, kGuardElems)) {
            std::printf("[FAIL] Path3 int8 (%u,%u,%u) %s: GUARD CORRUPTED!\n", M, N, K, tile.suffix);
            ++stats.failed;
            return false;
        }
        const auto* got = static_cast<const int32_t*>(bufC.contents);
        int64_t max_err = 0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                int64_t acc = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<int64_t>(pA[static_cast<size_t>(m) * S_elems + k]) *
                           static_cast<int64_t>(pB[static_cast<size_t>(n) * S_elems + k]);
                }
                int64_t diff = std::llabs(static_cast<int64_t>(got[static_cast<size_t>(m) * N + n]) - acc);
                if (diff > max_err) max_err = diff;
            }
        }
        if (max_err != 0) {
            std::printf("[FAIL] Path3 int8_%s(%u,%u,%u): max_int_err=%lld (expected 0)\n",
                        tile.suffix, M, N, K, static_cast<long long>(max_err));
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

bool test_path4_qa8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                    const TileCfg& tile, GateStats& stats) {
    @autoreleasepool {
        const uint32_t A_stride = grain_s_elems_8bit(K);
        const uint32_t B_stride = grain_s_elems_4bit(K);
        const uint32_t num_groups = K / 64u;
        Rng rng(4001ull + M * 31 + N * 17 + K);

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> W_unsigned_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufXq = ctx.alloc_buffer(static_cast<size_t>(M) * A_stride);
        id<MTLBuffer> bufXs = ctx.alloc_buffer(static_cast<size_t>(M) * num_groups * sizeof(float));
        id<MTLBuffer> bufXsum = ctx.alloc_buffer(static_cast<size_t>(M) * num_groups * sizeof(float));
        id<MTLBuffer> bufWq = ctx.alloc_buffer(static_cast<size_t>(N) * (B_stride / 2u));
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufWb = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainQa8Params));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1());
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        generate_qa8_weights(rng, N, K,
                             static_cast<uint8_t*>(bufWq.contents),
                             static_cast<uint16_t*>(bufWs.contents),
                             static_cast<uint16_t*>(bufWb.contents),
                             &W_unsigned_ref);

        // Poison ALL intermediate scratch & output buffers!
        poison_bytes(bufXq.contents, static_cast<size_t>(M) * A_stride);
        poison_f32(bufXs.contents, static_cast<size_t>(M) * num_groups);
        poison_f32(bufXsum.contents, static_cast<size_t>(M) * num_groups);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, A_stride, num_groups, 64u, 0, 0};
        GrainQa8Params gemm_p{M, N, K, A_stride, B_stride, N, 64u, num_groups};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        // 1) Activation quantizer pre-pass
        [enc setComputePipelineState:suite.psos["act_quant_int8_g64"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(A_stride / 64u, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // 2) QA8 MMA
        [enc setComputePipelineState:suite.psos[std::string("gemm_qa8_") + tile.suffix]];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path4 qa8 (%u,%u,%u) %s: %s\n", M, N, K, tile.suffix, err.c_str());
            ++stats.failed;
            return false;
        }

        // 1) Exact arithmetic parity against quantized (X_q, X_scales, X_sums) + signed weights (q_s, S, B')
        const auto* pXq = static_cast<const int8_t*>(bufXq.contents);
        const auto* pXs = static_cast<const float*>(bufXs.contents);
        const auto* pXsum = static_cast<const float*>(bufXsum.contents);
        const auto* pWq = static_cast<const uint8_t*>(bufWq.contents);
        const auto* pWs = static_cast<const uint16_t*>(bufWs.contents);
        const auto* pWb = static_cast<const uint16_t*>(bufWb.contents);
        const uint32_t w_row_bytes = B_stride / 2u;

        std::vector<double> C_quant_ref(static_cast<size_t>(M) * N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t g = 0; g < num_groups; ++g) {
                    int64_t dot = 0;
                    const int8_t* x_grp = pXq + static_cast<size_t>(m) * A_stride + g * 64u;
                    const uint8_t* w_grp = pWq + static_cast<size_t>(n) * w_row_bytes + g * 32u;
                    for (uint32_t j = 0; j < 64u; j += 2u) {
                        uint8_t byte = w_grp[j / 2u];
                        dot += static_cast<int64_t>(x_grp[j]) * static_cast<int64_t>(int4_signed_decode(byte & 0x0Fu));
                        dot += static_cast<int64_t>(x_grp[j + 1u]) * static_cast<int64_t>(int4_signed_decode((byte >> 4u) & 0x0Fu));
                    }
                    double xs = static_cast<double>(pXs[static_cast<size_t>(m) * num_groups + g]);
                    double xsum = static_cast<double>(pXsum[static_cast<size_t>(m) * num_groups + g]);
                    double ws = static_cast<double>(fp16_to_float(pWs[static_cast<size_t>(n) * num_groups + g]));
                    double wb = static_cast<double>(fp16_to_float(pWb[static_cast<size_t>(n) * num_groups + g]));
                    acc += static_cast<double>(dot) * (xs * ws) + xsum * wb;
                }
                C_quant_ref[static_cast<size_t>(m) * N + n] = acc;
            }
        }
        std::string lbl_q = "Path4_qa8_exact_" + std::string(tile.suffix) +
                            "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        bool ok_q = check_result(lbl_q, static_cast<const float*>(bufC.contents), C_quant_ref.data(),
                                 M, N, N, 1e-3, 1e-4, stats);

        // 2) End-to-end reference against original bfloat X and unsigned affine weights S*q + B!
        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), W_unsigned_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path4_qa8_e2e_" + std::string(tile.suffix) +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        bool ok_e2e = check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                                   M, N, N, 3e-2, 1e-2, stats);
        return ok_q && ok_e2e;
    }
}

bool test_path5_bf16_int4(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                          const TileCfg& tile, bool tgdequant, GateStats& stats) {
    @autoreleasepool {
        const uint32_t B_stride = grain_s_elems_4bit(K);
        const uint32_t num_groups = K / 64u;
        Rng rng(5001ull + M * 31 + N * 17 + K + (tgdequant ? 7 : 0));

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> W_unsigned_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufWq = ctx.alloc_buffer(static_cast<size_t>(N) * (B_stride / 2u));
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufWb = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQa8Params));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1());
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        generate_qa8_weights(rng, N, K,
                             static_cast<uint8_t*>(bufWq.contents),
                             static_cast<uint16_t*>(bufWs.contents),
                             static_cast<uint16_t*>(bufWb.contents),
                             &W_unsigned_ref);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainQa8Params params{M, N, K, K, B_stride, N, 64u, num_groups};
        std::memcpy(bufP.contents, &params, sizeof(params));

        std::string kname = std::string(tgdequant ? "gemm_bf16_int4_tgdequant_" : "gemm_bf16_int4_direct_") + tile.suffix;
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), W_unsigned_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path5_" + kname + "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        // tgdequant casts dequantized weights to bfloat16 (7-bit mantissa), so tolerance is slightly wider
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, tgdequant ? 2e-2 : 5e-3, tgdequant ? 5e-3 : 1e-3, stats);
    }
}

bool test_path6_mxfp4_a16(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                          const TileCfg& tile, bool use_handle, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
        Rng rng(6001ull + M * 31 + N * 17 + K + (use_handle ? 13 : 0) + (outlier_1e5 ? 99 : 0));

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufXhalf = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufRowScales = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufBdata = ctx.alloc_buffer(static_cast<size_t>(N) * (S_elems / 2u));
        id<MTLBuffer> bufBscales = ctx.alloc_buffer(static_cast<size_t>(N) * scale_stride);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainGemmParams));

        id<MTLTensor> tA = nil;
        id<MTLTensor> tB = nil;
        std::string err;
        if (use_handle) {
            tA = ctx.create_tensor_2d(bufXhalf, 0, MTLTensorDataTypeFloat16, K, M, K, err);
            if (!tA) {
                std::printf("[FAIL] Path6 handle create tA (%u,%u,%u): %s\n", M, N, K, err.c_str());
                ++stats.failed;
                return false;
            }
            tB = ctx.create_mx_tensor_2d(bufBdata, 0, bufBscales, 0,
                                         MTLTensorDataTypeMetalFloat4E2M1, K, N, S_elems, err);
            if (!tB) {
                std::printf("[FAIL] Path6 handle create tB (%u,%u,%u): %s\n", M, N, K, err.c_str());
                ++stats.failed;
                return false;
            }
        }
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && ((m + k) % 61u == 0u)) {
                    v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                }
                pX[static_cast<size_t>(m) * K + k] = float_to_bf16(v);
                X_ref[static_cast<size_t>(m) * K + k] = static_cast<double>(bf16_to_float(pX[static_cast<size_t>(m) * K + k]));
            }
        }
        for (size_t i = 0; i < B_raw.size(); ++i) {
            B_raw[i] = rng.uniform_pm1() * 2.0f;
        }
        pack_mxfp4_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufBdata.contents),
                          static_cast<uint8_t*>(bufBscales.contents),
                          &B_ref);

        // Poison scratch (X_half, row_scales) and output (C + guard)
        poison_bytes(bufXhalf.contents, static_cast<size_t>(M) * K * sizeof(uint16_t));
        poison_f32(bufRowScales.contents, M);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, K, 1u, 0u, 0, 0};
        GrainGemmParams gemm_p{M, N, K, K, S_elems, N, 0u, scale_stride};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        // 1) Per-row 2^e bfloat -> half pre-scale
        [enc setComputePipelineState:suite.psos["act_prescale_half"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufXhalf.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufRowScales.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // 2) half x MXFP4 MMA + cooperative_tensor<float> rescale epilogue
        std::string kname = std::string(use_handle ? "gemm_mxfp4_a16_handle_" : "gemm_mxfp4_a16_inline_") + tile.suffix;
        [enc setComputePipelineState:suite.psos[kname]];
        if (use_handle) {
            [ctx.arg_table setResource:tA.gpuResourceID atBufferIndex:0];
            [ctx.arg_table setResource:tB.gpuResourceID atBufferIndex:1];
            [ctx.arg_table setAddress:bufRowScales.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:4];
        } else {
            [ctx.arg_table setAddress:bufXhalf.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufRowScales.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
        }
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path6 %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path6_" + kname + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_path7_mxfp4_a4(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                         const TileCfg& tile, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
        Rng rng(7001ull + M * 31 + N * 17 + K + (outlier_1e5 ? 99 : 0));

        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufAdata = ctx.alloc_buffer(static_cast<size_t>(M) * (S_elems / 2u));
        id<MTLBuffer> bufAscales = ctx.alloc_buffer(static_cast<size_t>(M) * scale_stride);
        id<MTLBuffer> bufBdata = ctx.alloc_buffer(static_cast<size_t>(N) * (S_elems / 2u));
        id<MTLBuffer> bufBscales = ctx.alloc_buffer(static_cast<size_t>(N) * scale_stride);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && ((m + k) % 61u == 0u)) {
                    v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                }
                pX[static_cast<size_t>(m) * K + k] = float_to_bf16(v);
            }
        }
        for (size_t i = 0; i < B_raw.size(); ++i) {
            B_raw[i] = rng.uniform_pm1() * 2.0f;
        }
        pack_mxfp4_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufBdata.contents),
                          static_cast<uint8_t*>(bufBscales.contents),
                          &B_ref);

        poison_bytes(bufAdata.contents, static_cast<size_t>(M) * (S_elems / 2u));
        poison_bytes(bufAscales.contents, static_cast<size_t>(M) * scale_stride);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, S_elems, scale_stride, 32u, 0, 0};
        GrainGemmParams gemm_p{M, N, K, S_elems, S_elems, N, scale_stride, scale_stride};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:suite.psos["act_pack_mxfp4"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufAdata.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufAscales.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(scale_stride, 128u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        std::string kname = std::string("gemm_mxfp4_a4_") + tile.suffix;
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufAdata.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufAscales.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path7 %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        // Decode GPU-packed MXFP4 activations to FP64 and verify exact MMA parity
        std::vector<double> A_packed_ref;
        decode_mxfp4_buffer(static_cast<const uint8_t*>(bufAdata.contents),
                            static_cast<const uint8_t*>(bufAscales.contents),
                            M, K, A_packed_ref);
        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_packed_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path7_" + kname + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_path8_mxfp8_a8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                         const TileCfg& tile, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_8bit(K);
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
        Rng rng(8001ull + M * 31 + N * 17 + K + (outlier_1e5 ? 99 : 0));

        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufAdata = ctx.alloc_buffer(static_cast<size_t>(M) * S_elems);
        id<MTLBuffer> bufAscales = ctx.alloc_buffer(static_cast<size_t>(M) * scale_stride);
        id<MTLBuffer> bufBdata = ctx.alloc_buffer(static_cast<size_t>(N) * S_elems);
        id<MTLBuffer> bufBscales = ctx.alloc_buffer(static_cast<size_t>(N) * scale_stride);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && ((m + k) % 61u == 0u)) {
                    v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                }
                pX[static_cast<size_t>(m) * K + k] = float_to_bf16(v);
            }
        }
        for (size_t i = 0; i < B_raw.size(); ++i) {
            B_raw[i] = rng.uniform_pm1() * 2.0f;
        }
        pack_mxfp8_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufBdata.contents),
                          static_cast<uint8_t*>(bufBscales.contents),
                          &B_ref);

        poison_bytes(bufAdata.contents, static_cast<size_t>(M) * S_elems);
        poison_bytes(bufAscales.contents, static_cast<size_t>(M) * scale_stride);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, S_elems, scale_stride, 32u, 0, 0};
        GrainGemmParams gemm_p{M, N, K, S_elems, S_elems, N, scale_stride, scale_stride};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:suite.psos["act_pack_mxfp8"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufAdata.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufAscales.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(scale_stride, 128u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        std::string kname = std::string("gemm_mxfp8_a8_") + tile.suffix;
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufAdata.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufAscales.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Path8 %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> A_packed_ref;
        decode_mxfp8_buffer(static_cast<const uint8_t*>(bufAdata.contents),
                            static_cast<const uint8_t*>(bufAscales.contents),
                            M, K, A_packed_ref);
        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_packed_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "Path8_" + kname + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_qmv4_mxfp4(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                     uint32_t bm, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
        Rng rng(9001ull + M * 31 + N * 17 + K + bm);

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufBdata = ctx.alloc_buffer(static_cast<size_t>(N) * (S_elems / 2u));
        id<MTLBuffer> bufBscales = ctx.alloc_buffer(static_cast<size_t>(N) * scale_stride);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQmvParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            float v = rng.uniform_pm1();
            if (outlier_1e5 && (i % 61u == 0u)) v *= 1e5f;
            pX[i] = float_to_bf16(v);
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        for (size_t i = 0; i < B_raw.size(); ++i) {
            B_raw[i] = rng.uniform_pm1() * 2.0f;
        }
        pack_mxfp4_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufBdata.contents),
                          static_cast<uint8_t*>(bufBscales.contents),
                          &B_ref);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainQmvParams params{M, N, K, K, S_elems, N, scale_stride, 32u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        std::string kname = "qmv4_mxfp4_bm" + std::to_string(bm);
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = kname + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_qmv4_qa8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                   uint32_t bm, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t num_groups = K / 64u;
        Rng rng(9501ull + M * 31 + N * 17 + K + bm);

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> W_unsigned_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufWq = ctx.alloc_buffer(static_cast<size_t>(N) * (S_elems / 2u));
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufWb = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQmvParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1());
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        generate_qa8_weights(rng, N, K,
                             static_cast<uint8_t*>(bufWq.contents),
                             static_cast<uint16_t*>(bufWs.contents),
                             static_cast<uint16_t*>(bufWb.contents),
                             &W_unsigned_ref);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainQmvParams params{M, N, K, K, S_elems, N, num_groups, 64u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        std::string kname = "qmv4_qa8_bm" + std::to_string(bm);
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), W_unsigned_ref.data(), M, N, K, C_ref);
        std::string lbl = kname + "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_w8a8_int8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                    const TileCfg& tile, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S8 = grain_s_elems_8bit(K);
        Rng rng(11001ull + M * 31 + N * 17 + K + (outlier_1e5 ? 99 : 0));

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufXq = ctx.alloc_buffer(static_cast<size_t>(M) * S8);
        id<MTLBuffer> bufXs = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufBq = ctx.alloc_buffer(static_cast<size_t>(N) * S8);
        id<MTLBuffer> bufBs = ctx.alloc_buffer(static_cast<size_t>(N) * sizeof(float));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (uint32_t m = 0; m < M; ++m) {
            const bool zero_row = (!outlier_1e5 && M >= 8 && m == M - 1);
            for (uint32_t k = 0; k < K; ++k) {
                float v = zero_row ? 0.0f : rng.uniform_pm1();
                if (outlier_1e5 && ((m + k) % 61u == 0u)) {
                    v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                }
                pX[static_cast<size_t>(m) * K + k] = float_to_bf16(v);
                X_ref[static_cast<size_t>(m) * K + k] =
                    static_cast<double>(bf16_to_float(pX[static_cast<size_t>(m) * K + k]));
            }
        }
        generate_w8a8_weights(rng, N, K,
                              static_cast<int8_t*>(bufBq.contents),
                              static_cast<float*>(bufBs.contents),
                              &B_ref);

        poison_bytes(bufXq.contents, static_cast<size_t>(M) * S8);
        poison_f32(bufXs.contents, M);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, S8, 1u, 0u, 0, 0};
        GrainGemmParams gemm_p{M, N, K, S8, S8, N, 0u, 0u};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:suite.psos["act_quant_int8_per_row"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        std::string kname = std::string("gemm_w8a8_int8_") + tile.suffix;
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBs.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] W8A8 %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        // Verify zero-padding [K..S8) in X_q and all-zero row scale == 1.0f
        const auto* pXq = static_cast<const int8_t*>(bufXq.contents);
        const auto* pXs = static_cast<const float*>(bufXs.contents);
        const auto* pBq = static_cast<const int8_t*>(bufBq.contents);
        const auto* pBs = static_cast<const float*>(bufBs.contents);
        for (uint32_t m = 0; m < M; ++m) {
            if (!std::isfinite(pXs[m]) || pXs[m] <= 0.0f) {
                std::printf("[FAIL] W8A8 %s(%u,%u,%u): bad X_scale[%u]=%g\n", kname.c_str(), M, N, K, m, pXs[m]);
                ++stats.failed;
                return false;
            }
            for (uint32_t k = K; k < S8; ++k) {
                if (pXq[static_cast<size_t>(m) * S8 + k] != 0) {
                    std::printf("[FAIL] W8A8 %s(%u,%u,%u): non-zero X_q pad at (%u,%u)\n",
                                kname.c_str(), M, N, K, m, k);
                    ++stats.failed;
                    return false;
                }
            }
        }
        if (!outlier_1e5 && M >= 8 && pXs[M - 1] != 1.0f) {
            std::printf("[FAIL] W8A8 %s: zero-row X_scale=%g (expected 1.0)\n", kname.c_str(), pXs[M - 1]);
            ++stats.failed;
            return false;
        }

        // Exact integer+scale arithmetic parity against GPU's quantized X_q/X_scale
        std::vector<double> C_exact_ref(static_cast<size_t>(M) * N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            const int8_t* a_row = pXq + static_cast<size_t>(m) * S8;
            const double as = static_cast<double>(pXs[m]);
            for (uint32_t n = 0; n < N; ++n) {
                const int8_t* b_row = pBq + static_cast<size_t>(n) * S8;
                int64_t dot = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    dot += static_cast<int64_t>(a_row[k]) * static_cast<int64_t>(b_row[k]);
                }
                C_exact_ref[static_cast<size_t>(m) * N + n] =
                    static_cast<double>(dot) * as * static_cast<double>(pBs[n]);
            }
        }
        std::string lbl_ex = "W8A8_exact_" + std::string(tile.suffix) + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                             "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        bool ok = check_result(lbl_ex, static_cast<const float*>(bufC.contents), C_exact_ref.data(),
                               M, N, N, 1e-4, 1e-5, stats);
        if (!outlier_1e5) {
            std::vector<double> C_ref;
            ref_gemm_nt_f64(X_ref.data(), B_ref.data(), M, N, K, C_ref);
            std::string lbl_e2e = "W8A8_e2e_" + std::string(tile.suffix) +
                                  "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
            ok = check_result(lbl_e2e, static_cast<const float*>(bufC.contents), C_ref.data(),
                              M, N, N, 3e-2, 1e-2, stats) && ok;
        }
        return ok;
    }
}

bool test_qmv8_int8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                    uint32_t bm, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S8 = grain_s_elems_8bit(K);
        Rng rng(12001ull + M * 31 + N * 17 + K + bm + (outlier_1e5 ? 99 : 0));

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufBq = ctx.alloc_buffer(static_cast<size_t>(N) * S8);
        id<MTLBuffer> bufBs = ctx.alloc_buffer(static_cast<size_t>(N) * sizeof(float));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQmvParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            float v = rng.uniform_pm1();
            if (outlier_1e5 && (i % 61u == 0u)) v *= 1e5f;
            pX[i] = float_to_bf16(v);
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        generate_w8a8_weights(rng, N, K,
                              static_cast<int8_t*>(bufBq.contents),
                              static_cast<float*>(bufBs.contents),
                              &B_ref);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainQmvParams params{M, N, K, K, S8, N, 1u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        std::string kname = "qmv8_int8_bm" + std::to_string(bm);
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = kname + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_qa8_tgi8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                   const TileCfg& tile, GateStats& stats) {
    @autoreleasepool {
        const uint32_t A_stride = grain_s_elems_8bit(K);
        const uint32_t B_stride = grain_s_elems_4bit(K);
        const uint32_t num_groups = K / 64u;
        Rng rng(13001ull + M * 31 + N * 17 + K);

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> W_unsigned_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufXq = ctx.alloc_buffer(static_cast<size_t>(M) * A_stride);
        id<MTLBuffer> bufXs = ctx.alloc_buffer(static_cast<size_t>(M) * num_groups * sizeof(float));
        id<MTLBuffer> bufXsum = ctx.alloc_buffer(static_cast<size_t>(M) * num_groups * sizeof(float));
        id<MTLBuffer> bufWq = ctx.alloc_buffer(static_cast<size_t>(N) * (B_stride / 2u));
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufWb = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainQa8Params));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1());
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        generate_qa8_weights(rng, N, K,
                             static_cast<uint8_t*>(bufWq.contents),
                             static_cast<uint16_t*>(bufWs.contents),
                             static_cast<uint16_t*>(bufWb.contents),
                             &W_unsigned_ref);

        poison_bytes(bufXq.contents, static_cast<size_t>(M) * A_stride);
        poison_f32(bufXs.contents, static_cast<size_t>(M) * num_groups);
        poison_f32(bufXsum.contents, static_cast<size_t>(M) * num_groups);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, A_stride, num_groups, 64u, 0, 0};
        GrainQa8Params gemm_p{M, N, K, A_stride, B_stride, N, 64u, num_groups};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:suite.psos["act_quant_int8_g64"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(A_stride / 64u, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        std::string kname = std::string("gemm_qa8_tgi8_") + tile.suffix;
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tile.tn), grain_div_ceil_u32(M, tile.tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] QA8_tgi8 %s (%u,%u,%u): %s\n", kname.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* pXq = static_cast<const int8_t*>(bufXq.contents);
        const auto* pXs = static_cast<const float*>(bufXs.contents);
        const auto* pXsum = static_cast<const float*>(bufXsum.contents);
        const auto* pWq = static_cast<const uint8_t*>(bufWq.contents);
        const auto* pWs = static_cast<const uint16_t*>(bufWs.contents);
        const auto* pWb = static_cast<const uint16_t*>(bufWb.contents);
        const uint32_t w_row_bytes = B_stride / 2u;

        std::vector<double> C_quant_ref(static_cast<size_t>(M) * N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t g = 0; g < num_groups; ++g) {
                    int64_t dot = 0;
                    const int8_t* x_grp = pXq + static_cast<size_t>(m) * A_stride + g * 64u;
                    const uint8_t* w_grp = pWq + static_cast<size_t>(n) * w_row_bytes + g * 32u;
                    for (uint32_t j = 0; j < 64u; j += 2u) {
                        uint8_t byte = w_grp[j / 2u];
                        dot += static_cast<int64_t>(x_grp[j]) * static_cast<int64_t>(int4_signed_decode(byte & 0x0Fu));
                        dot += static_cast<int64_t>(x_grp[j + 1u]) * static_cast<int64_t>(int4_signed_decode((byte >> 4u) & 0x0Fu));
                    }
                    double xs = static_cast<double>(pXs[static_cast<size_t>(m) * num_groups + g]);
                    double xsum = static_cast<double>(pXsum[static_cast<size_t>(m) * num_groups + g]);
                    double ws = static_cast<double>(fp16_to_float(pWs[static_cast<size_t>(n) * num_groups + g]));
                    double wb = static_cast<double>(fp16_to_float(pWb[static_cast<size_t>(n) * num_groups + g]));
                    acc += static_cast<double>(dot) * (xs * ws) + xsum * wb;
                }
                C_quant_ref[static_cast<size_t>(m) * N + n] = acc;
            }
        }
        std::string lbl_q = "QA8_tgi8_exact_" + std::string(tile.suffix) +
                            "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        bool ok_q = check_result(lbl_q, static_cast<const float*>(bufC.contents), C_quant_ref.data(),
                                 M, N, N, 1e-3, 1e-4, stats);

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), W_unsigned_ref.data(), M, N, K, C_ref);
        std::string lbl = "QA8_tgi8_e2e_" + std::string(tile.suffix) +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        bool ok_e2e = check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                                   M, N, N, 3e-2, 1e-2, stats);
        return ok_q && ok_e2e;
    }
}

bool test_pqa8_longk(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                     uint32_t group_size, const std::string& suffix, uint32_t tm, uint32_t tn,
                     bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t A_stride = grain_s_elems_8bit(K);
        const uint32_t B_stride = grain_s_elems_4bit(K);
        const uint32_t num_groups = K / group_size;
        Rng rng(14001ull + M * 31 + N * 17 + K + group_size * 7 + (outlier_1e5 ? 99 : 0));

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<int8_t> W_i8_ref;
        std::vector<double> W_f64_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufXq = ctx.alloc_buffer(static_cast<size_t>(M) * A_stride);
        id<MTLBuffer> bufXs = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufBq = ctx.alloc_buffer(static_cast<size_t>(N) * (B_stride / 2u));
        id<MTLBuffer> bufBs1 = ctx.alloc_buffer(static_cast<size_t>(N) * sizeof(float));
        id<MTLBuffer> bufBs2 = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups);
        id<MTLBuffer> bufBz2 = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainPqa8Params));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && ((m + k) % 61u == 0u)) {
                    v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                }
                pX[static_cast<size_t>(m) * K + k] = float_to_bf16(v);
                X_ref[static_cast<size_t>(m) * K + k] =
                    static_cast<double>(bf16_to_float(pX[static_cast<size_t>(m) * K + k]));
            }
        }
        generate_pqa8_weights(rng, N, K, group_size,
                              static_cast<uint8_t*>(bufBq.contents),
                              static_cast<float*>(bufBs1.contents),
                              static_cast<uint8_t*>(bufBs2.contents),
                              static_cast<uint8_t*>(bufBz2.contents),
                              &W_i8_ref,
                              &W_f64_ref);

        poison_bytes(bufXq.contents, static_cast<size_t>(M) * A_stride);
        poison_f32(bufXs.contents, M);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainActPrepParams prep_p{M, K, K, A_stride, 1u, 0u, 0, 0};
        GrainPqa8Params gemm_p{M, N, K, A_stride, B_stride, N, group_size, num_groups};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:suite.psos["act_quant_int8_per_row"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        std::string kname = "gemm_w4a8_longk_" + suffix;
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufXq.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBs1.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufBs2.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufBz2.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tn), grain_div_ceil_u32(M, tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] PQA8 %s g%u (%u,%u,%u): %s\n", kname.c_str(), group_size, M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        // Exact integer+scale parity proving bit-exact [-119, 119] progressive unpack & long-K int32 accum
        const auto* pXq = static_cast<const int8_t*>(bufXq.contents);
        const auto* pXs = static_cast<const float*>(bufXs.contents);
        const auto* pBs1 = static_cast<const float*>(bufBs1.contents);
        std::vector<double> C_exact_ref(static_cast<size_t>(M) * N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            const int8_t* a_row = pXq + static_cast<size_t>(m) * A_stride;
            const double as = static_cast<double>(pXs[m]);
            for (uint32_t n = 0; n < N; ++n) {
                const int8_t* w_row = W_i8_ref.data() + static_cast<size_t>(n) * K;
                int64_t dot = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    dot += static_cast<int64_t>(a_row[k]) * static_cast<int64_t>(w_row[k]);
                }
                C_exact_ref[static_cast<size_t>(m) * N + n] =
                    static_cast<double>(dot) * as * static_cast<double>(pBs1[n]);
            }
        }
        std::string lbl_ex = "PQA8_exact_" + suffix + "_g" + std::to_string(group_size) +
                             (outlier_1e5 ? "_OUTLIER1e5" : "") +
                             "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        bool ok = check_result(lbl_ex, static_cast<const float*>(bufC.contents), C_exact_ref.data(),
                               M, N, N, 1e-4, 1e-5, stats);
        if (!outlier_1e5) {
            std::vector<double> C_ref;
            ref_gemm_nt_f64(X_ref.data(), W_f64_ref.data(), M, N, K, C_ref);
            std::string lbl_e2e = "PQA8_e2e_" + suffix + "_g" + std::to_string(group_size) +
                                  "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
            ok = check_result(lbl_e2e, static_cast<const float*>(bufC.contents), C_ref.data(),
                              M, N, N, 3e-2, 1e-2, stats) && ok;
        }
        return ok;
    }
}

bool test_qmv4_pqa8(Metal4Context& ctx, KernelSuite& suite, uint32_t M, uint32_t N, uint32_t K,
                    uint32_t group_size, uint32_t bm, bool outlier_1e5, GateStats& stats) {
    @autoreleasepool {
        const uint32_t S4 = grain_s_elems_4bit(K);
        const uint32_t num_groups = K / group_size;
        Rng rng(15001ull + M * 31 + N * 17 + K + group_size * 7 + bm + (outlier_1e5 ? 99 : 0));

        std::vector<double> X_ref(static_cast<size_t>(M) * K);
        std::vector<double> W_f64_ref;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufBq = ctx.alloc_buffer(static_cast<size_t>(N) * (S4 / 2u));
        id<MTLBuffer> bufBs1 = ctx.alloc_buffer(static_cast<size_t>(N) * sizeof(float));
        id<MTLBuffer> bufBs2 = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups);
        id<MTLBuffer> bufBz2 = ctx.alloc_buffer(static_cast<size_t>(N) * num_groups);
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPqa8Params));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < X_ref.size(); ++i) {
            float v = rng.uniform_pm1();
            if (outlier_1e5 && (i % 61u == 0u)) v *= 1e5f;
            pX[i] = float_to_bf16(v);
            X_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        generate_pqa8_weights(rng, N, K, group_size,
                              static_cast<uint8_t*>(bufBq.contents),
                              static_cast<float*>(bufBs1.contents),
                              static_cast<uint8_t*>(bufBs2.contents),
                              static_cast<uint8_t*>(bufBz2.contents),
                              nullptr,
                              &W_f64_ref);
        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainPqa8Params params{M, N, K, K, S4, N, group_size, num_groups};
        std::memcpy(bufP.contents, &params, sizeof(params));

        std::string kname = "qmv4_pqa8_bm" + std::to_string(bm);
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:suite.psos[kname]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBq.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBs1.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBs2.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufBz2.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s g%u (%u,%u,%u): %s\n", kname.c_str(), group_size, M, N, K, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(X_ref.data(), W_f64_ref.data(), M, N, K, C_ref);
        std::string lbl = kname + "_g" + std::to_string(group_size) + (outlier_1e5 ? "_OUTLIER1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        return check_result(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                            M, N, N, 5e-3, 1e-3, stats);
    }
}

bool test_bandwidth_sanity(Metal4Context& ctx, KernelSuite& suite, GateStats& stats) {
    @autoreleasepool {
        const size_t bytes = 1024 * 1024; // 1 MiB
        const uint64_t num_vec4 = bytes / 16u;
        const uint32_t tgs = 128;

        id<MTLBuffer> bufA = ctx.alloc_buffer(bytes);
        id<MTLBuffer> bufB = ctx.alloc_buffer(bytes);
        id<MTLBuffer> bufSink = ctx.alloc_buffer(tgs * 16u);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainBandwidthParams));
        ctx.commit_residency();

        poison_bytes(bufA.contents, bytes);
        poison_bytes(bufB.contents, bytes);
        poison_bytes(bufSink.contents, tgs * 16u);

        GrainBandwidthParams params{num_vec4, 1u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        // 1) Write A, 2) Copy A->B, 3) Read B -> sink
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:suite.psos["bw_write_uint4"]];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:1];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:suite.psos["bw_copy_uint4"]];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:2];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:suite.psos["bw_read_uint4"]];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufSink.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:2];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Bandwidth sanity: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }
        if (std::memcmp(bufA.contents, bufB.contents, bytes) != 0) {
            std::printf("[FAIL] Bandwidth copy mismatch!\n");
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

// Artifact 4: Quick correctness-checked roofline entry hook (M=512, N=4096, K=4096)
bool run_roofline_hook(Metal4Context& ctx, KernelSuite& suite, GateStats& stats) {
    @autoreleasepool {
        std::printf("\n=== Artifact 4: Correctness-Checked Roofline Entry Hook ===\n");
        const uint32_t M = 512, N = 4096, K = 4096;
        const uint32_t S4 = grain_s_elems_4bit(K);
        const uint32_t sc4 = grain_scale_stride_ue8m0(S4);
        const double flops = 2.0 * M * N * K;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufXhalf = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufRowS = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufBdata = ctx.alloc_buffer(static_cast<size_t>(N) * (S4 / 2u));
        id<MTLBuffer> bufBscales = ctx.alloc_buffer(static_cast<size_t>(N) * sc4);
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(M) * N * sizeof(float));
        id<MTLBuffer> bufPrepP = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufGemmP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        Rng rng(424242ull);
        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1());
        }
        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < B_raw.size(); ++i) B_raw[i] = rng.uniform_pm1();
        pack_mxfp4_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufBdata.contents),
                          static_cast<uint8_t*>(bufBscales.contents), nullptr);

        GrainActPrepParams prep_p{M, K, K, K, 1u, 0u, 0, 0};
        GrainGemmParams gemm_p{M, N, K, K, S4, N, 0u, sc4};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
        std::memcpy(bufGemmP.contents, &gemm_p, sizeof(gemm_p));

        [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 4)];
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
        [enc setComputePipelineState:suite.psos["act_prescale_half"]];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufXhalf.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
        [enc setComputePipelineState:suite.psos["gemm_mxfp4_a16_inline_64x64"]];
        [ctx.arg_table setAddress:bufXhalf.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), grain_div_ceil_u32(M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:2];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] Roofline hook failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<uint64_t> ticks;
        if (!ctx.read_timestamps(0, 3, ticks) || ticks[2] <= ticks[1] || ticks[2] <= ticks[0]) {
            std::printf("[FAIL] Roofline hook timestamp resolution invalid: t0=%llu t1=%llu t2=%llu\n",
                        ticks.size() > 0 ? ticks[0] : 0ull,
                        ticks.size() > 1 ? ticks[1] : 0ull,
                        ticks.size() > 2 ? ticks[2] : 0ull);
            ++stats.failed;
            return false;
        }
        double kern_sec = ctx.ticks_to_sec(ticks[2] - ticks[1]);
        double net_sec = ctx.ticks_to_sec(ticks[2] - ticks[0]);
        double kern_tflops = (flops / kern_sec) * 1e-12;
        double net_tflops = (flops / net_sec) * 1e-12;

        // Spot check that outputs are finite and non-zero
        const auto* out = static_cast<const float*>(bufC.contents);
        size_t non_finite = 0;
        double abs_sum = 0.0;
        for (size_t i = 0; i < 4096; ++i) {
            if (!std::isfinite(out[i])) ++non_finite;
            else abs_sum += std::fabs(out[i]);
        }
        if (non_finite > 0 || abs_sum == 0.0) {
            std::printf("[FAIL] Roofline hook output sanity failed (non_finite=%zu, abs_sum=%.3g)\n",
                        non_finite, abs_sum);
            ++stats.failed;
            return false;
        }
        std::printf("[PASS] Roofline hook gemm_mxfp4_a16_inline_64x64 (512x4096x4096): "
                    "kernel=%.2f TFLOPS (%.3f ms), net_e2e=%.2f TFLOPS (%.3f ms)\n",
                    kern_tflops, kern_sec * 1e3, net_tflops, net_sec * 1e3);
        ++stats.passed;
        return true;
    }
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string root = resolve_grain_root(argc > 0 ? argv[0] : nullptr);
        Metal4Context ctx;
        std::string err;
        if (!ctx.init(root, 128, err)) {
            std::fprintf(stderr, "Metal4Context init failed: %s\n", err.c_str());
            return 1;
        }

        std::printf("grain_gate | Device: %s | Metal4=%d Apple10=%d | WorkingSet=%.2f GiB | TS_Hz=%llu\n",
                    ctx.info.name.c_str(),
                    ctx.info.supports_metal4 ? 1 : 0,
                    ctx.info.supports_apple10_nax ? 1 : 0,
                    static_cast<double>(ctx.info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(ctx.info.timestamp_frequency_hz));

        KernelSuite suite;
        if (!suite.compile_all(ctx, err)) {
            std::fprintf(stderr, "[FAIL] Compilation failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[PASS] Compiled all %zu MSL 4.1 compute PSOs cleanly.\n", suite.psos.size());

        GateStats stats;

        // -------------------------------------------------------------------
        // Artifact 1 + 3: FP64 Reference Parity at M in {1, 8, 64, 512}
        //                 (all scratch/output buffers poisoned before every dispatch)
        // -------------------------------------------------------------------
        std::printf("\n=== Artifact 1 & 3: FP64 Parity (M in {1, 8, 64, 512}) + Poisoned Replay ===\n");
        const uint32_t m_sweep[4] = {1, 8, 64, 512};
        for (uint32_t M : m_sweep) {
            const uint32_t N = 256, K = 512;
            const TileCfg& t = kTiles[2]; // 64x64
            test_path1_bf16(ctx, suite, M, N, K, t, stats);
            test_path2_fp16(ctx, suite, M, N, K, t, stats);
            test_path3_int8(ctx, suite, M, N, K, t, stats);
            test_w8a8_int8(ctx, suite, M, N, K, t, /*outlier=*/false, stats);
            test_path4_qa8(ctx, suite, M, N, K, t, stats);
            test_qa8_tgi8(ctx, suite, M, N, K, t, stats);
            test_pqa8_longk(ctx, suite, M, N, K, 64u, "64x64", 64u, 64u, /*outlier=*/false, stats);
            test_pqa8_longk(ctx, suite, M, N, K, 128u, "64x64_bk128", 64u, 64u, /*outlier=*/false, stats);
            test_path5_bf16_int4(ctx, suite, M, N, K, t, /*tgdequant=*/false, stats);
            test_path5_bf16_int4(ctx, suite, M, N, K, t, /*tgdequant=*/true, stats);
            test_path6_mxfp4_a16(ctx, suite, M, N, K, t, /*use_handle=*/true, /*outlier=*/false, stats);
            test_path6_mxfp4_a16(ctx, suite, M, N, K, t, /*use_handle=*/false, /*outlier=*/false, stats);
            test_path7_mxfp4_a4(ctx, suite, M, N, K, t, /*outlier=*/false, stats);
            test_path8_mxfp8_a8(ctx, suite, M, N, K, t, /*outlier=*/false, stats);
            if (M <= 64) {
                for (uint32_t bm : {1u, 2u, 4u, 8u}) {
                    test_qmv4_mxfp4(ctx, suite, M, N, K, bm, /*outlier=*/false, stats);
                    test_qmv4_qa8(ctx, suite, M, N, K, bm, stats);
                    test_qmv4_pqa8(ctx, suite, M, N, K, 64u, bm, /*outlier=*/false, stats);
                    test_qmv4_pqa8(ctx, suite, M, N, K, 128u, bm, /*outlier=*/false, stats);
                    test_qmv8_int8(ctx, suite, M, N, K, bm, /*outlier=*/false, stats);
                }
            }
        }

        // Explicit |x| = 1e5 BF16 outlier numerical safety test!
        std::printf("\n=== Artifact 1B: |x| = 1e5 BF16 Outlier Test (Zero NaN/Inf) ===\n");
        for (const auto& t : kTiles) {
            test_path6_mxfp4_a16(ctx, suite, 37, 97, 512, t, /*use_handle=*/true, /*outlier=*/true, stats);
            test_path6_mxfp4_a16(ctx, suite, 37, 97, 512, t, /*use_handle=*/false, /*outlier=*/true, stats);
        }
        test_path7_mxfp4_a4(ctx, suite, 37, 97, 512, kTiles[2], /*outlier=*/true, stats);
        test_path8_mxfp8_a8(ctx, suite, 37, 97, 512, kTiles[2], /*outlier=*/true, stats);
        test_qmv4_mxfp4(ctx, suite, 8, 97, 512, 4u, /*outlier=*/true, stats);
        test_w8a8_int8(ctx, suite, 37, 97, 512, kTiles[2], /*outlier=*/true, stats);
        test_pqa8_longk(ctx, suite, 37, 97, 512, 64u, "64x64", 64u, 64u, /*outlier=*/true, stats);
        test_pqa8_longk(ctx, suite, 37, 97, 512, 128u, "128x64_bk128", 128u, 64u, /*outlier=*/true, stats);
        test_qmv4_pqa8(ctx, suite, 8, 97, 512, 64u, 4u, /*outlier=*/true, stats);
        test_qmv8_int8(ctx, suite, 8, 97, 512, 4u, /*outlier=*/true, stats);

        // -------------------------------------------------------------------
        // Artifact 2: Boundary Shape Sweep (tile +/- 1, N % 32 +/- 1, K % 256 +/- 64,
        //             AND K = 2880 -> S_elems = 3072, scale_stride = 96 B!)
        // -------------------------------------------------------------------
        std::printf("\n=== Artifact 2: Boundary Sweep + Padded K=2880 -> S_elems=3072 ===\n");
        struct ShapeCase { uint32_t M, N, K; int tile_idx; };
        std::vector<ShapeCase> boundary_cases = {
            // tile +/- 1
            {31, 31, 256, 0}, {33, 33, 256, 0},
            {63, 31, 256, 1}, {65, 33, 256, 1},
            {63, 63, 256, 2}, {65, 65, 256, 2},
            {127, 63, 256, 3}, {129, 65, 256, 3},
            // N % 32 +/- 1
            {37, 95, 256, 2}, {37, 97, 256, 2},
            // K % 256 +/- 64 (exposes B2 remainder bugs!)
            {37, 97, 192, 2}, {37, 97, 320, 2},
        };
        for (const auto& sc : boundary_cases) {
            const TileCfg& t = kTiles[sc.tile_idx];
            test_path1_bf16(ctx, suite, sc.M, sc.N, sc.K, t, stats);
            test_path2_fp16(ctx, suite, sc.M, sc.N, sc.K, t, stats);
            test_path3_int8(ctx, suite, sc.M, sc.N, sc.K, t, stats);
            test_w8a8_int8(ctx, suite, sc.M, sc.N, sc.K, t, false, stats);
            test_path4_qa8(ctx, suite, sc.M, sc.N, sc.K, t, stats);
            test_qa8_tgi8(ctx, suite, sc.M, sc.N, sc.K, t, stats);
            test_pqa8_longk(ctx, suite, sc.M, sc.N, sc.K, 64u, t.suffix, t.tm, t.tn, false, stats);
            if ((sc.K % 128u) == 0u && sc.tile_idx >= 2) {
                test_pqa8_longk(ctx, suite, sc.M, sc.N, sc.K, 128u,
                                std::string(t.suffix) + "_bk128", t.tm, t.tn, false, stats);
            }
            if ((sc.K % 128u) != 0u && sc.tile_idx == 2) {
                // Exercises BK=128 partial-K tail handling (K=192, K=320) with g=64!
                test_pqa8_longk(ctx, suite, sc.M, sc.N, sc.K, 64u, "64x64_bk128", 64u, 64u, false, stats);
            }
            test_path5_bf16_int4(ctx, suite, sc.M, sc.N, sc.K, t, false, stats);
            test_path5_bf16_int4(ctx, suite, sc.M, sc.N, sc.K, t, true, stats);
            test_path6_mxfp4_a16(ctx, suite, sc.M, sc.N, sc.K, t, true, false, stats);
            test_path6_mxfp4_a16(ctx, suite, sc.M, sc.N, sc.K, t, false, false, stats);
            test_path7_mxfp4_a4(ctx, suite, sc.M, sc.N, sc.K, t, false, stats);
            test_path8_mxfp8_a8(ctx, suite, sc.M, sc.N, sc.K, t, false, stats);
        }

        // Dedicated K = 2880 -> S_elems = 3072 (scale_stride = 96 B) across ALL 4 tiles & ALL paths!
        std::printf("--- Testing K = 2880 -> S_elems = 3072 (scale_stride = 96 B) across all tiles ---\n");
        for (const auto& t : kTiles) {
            const uint32_t M = 65, N = 129, K = 2880;
            test_path1_bf16(ctx, suite, M, N, K, t, stats);
            test_path2_fp16(ctx, suite, M, N, K, t, stats);
            test_path3_int8(ctx, suite, M, N, K, t, stats);
            test_w8a8_int8(ctx, suite, M, N, K, t, false, stats);
            test_path4_qa8(ctx, suite, M, N, K, t, stats);
            test_qa8_tgi8(ctx, suite, M, N, K, t, stats);
            test_pqa8_longk(ctx, suite, M, N, K, 64u, t.suffix, t.tm, t.tn, false, stats);
            test_path5_bf16_int4(ctx, suite, M, N, K, t, false, stats);
            test_path5_bf16_int4(ctx, suite, M, N, K, t, true, stats);
            test_path6_mxfp4_a16(ctx, suite, M, N, K, t, true, false, stats);
            test_path6_mxfp4_a16(ctx, suite, M, N, K, t, false, false, stats);
            test_path6_mxfp4_a16(ctx, suite, M, N, K, t, false, /*outlier=*/true, stats);
            test_path7_mxfp4_a4(ctx, suite, M, N, K, t, false, stats);
            test_path8_mxfp8_a8(ctx, suite, M, N, K, t, false, stats);
        }
        for (uint32_t bm : {1u, 2u, 4u, 8u}) {
            test_qmv4_mxfp4(ctx, suite, 17, 129, 2880, bm, false, stats);
            test_qmv4_qa8(ctx, suite, 17, 129, 2880, bm, stats);
            test_qmv4_pqa8(ctx, suite, 17, 129, 2880, 64u, bm, false, stats);
            test_qmv8_int8(ctx, suite, 17, 129, 2880, bm, false, stats);
        }
        // Also test K = 2880 with BK=128 variants (partial K tail: 2880 = 22*128 + 64)
        test_pqa8_longk(ctx, suite, 65, 129, 2880, 64u, "64x64_bk128", 64u, 64u, false, stats);
        test_pqa8_longk(ctx, suite, 65, 129, 2880, 64u, "128x64_bk128", 128u, 64u, false, stats);
        test_bandwidth_sanity(ctx, suite, stats);

        // -------------------------------------------------------------------
        // Artifact 4: Roofline Entry Hook + Complete M1 Kernel Gate Suite
        // -------------------------------------------------------------------
        run_roofline_hook(ctx, suite, stats);
        grain::m1_gate::run_all_m1_gates(ctx, suite.psos, {stats.passed, stats.failed});
        grain::m2_gate::run_all_m2_gates(ctx, suite.psos, {stats.passed, stats.failed});
        grain::m2_w4_gate::run_all_m2_w4_gates(ctx, suite.psos, {stats.passed, stats.failed});
        grain::m3_gate::run_all_m3_gates(ctx, suite.psos, {stats.passed, stats.failed});
        grain::w2a_gate::run_all_w2a_gates(ctx, suite.psos, {stats.passed, stats.failed});

        std::printf("\n========================================\n");
        std::printf("GRAIN 4-ARTIFACT GATE SUMMARY: %d PASSED, %d FAILED\n",
                    stats.passed, stats.failed);
        std::printf("========================================\n");
        return (stats.failed == 0) ? 0 : 1;
    }
}
