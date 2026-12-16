#pragma once

#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/linear.h"
#include "grain/abi/attention.h"
#include "grain/abi/moe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace grain::m2_gate {

using namespace grain::ref;

struct GateStatsView {
    int& passed;
    int& failed;
};

static constexpr size_t kGuardElems = 1024;
static constexpr size_t kGuardBytes = 4096;

inline bool check_f32_vs_f64(const std::string& label,
                             const float* got,
                             const double* expected,
                             uint32_t M,
                             uint32_t N,
                             uint32_t stride,
                             double max_norm_tol,
                             double nrmse_tol,
                             GateStatsView stats) {
    const size_t active_elems = static_cast<size_t>(M) * stride;
    if (!verify_guard_f32(got, active_elems, kGuardElems)) {
        std::printf("[FAIL] %s: GUARD TAIL CORRUPTED!\n", label.c_str());
        ++stats.failed;
        return false;
    }
    ErrorMetrics em = compare_f32_vs_f64(got, expected, M, N, stride);
    const double scale_ref = std::max(1.0, em.ref_rms);
    const double nrmse = em.rmse / scale_ref;
    const double norm_max = em.max_abs_err / scale_ref;
    const bool ok = (em.nan_or_inf_count == 0) &&
                    (norm_max <= max_norm_tol) &&
                    (nrmse <= nrmse_tol);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g norm_max=%.6g (tol %.3g) nrmse=%.6g (tol %.3g)\n",
                    label.c_str(), em.nan_or_inf_count, em.max_abs_err, norm_max,
                    max_norm_tol, nrmse, nrmse_tol);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

inline bool check_bf16_vs_f64(const std::string& label,
                              const uint16_t* got_bf16,
                              const double* expected,
                              uint32_t M,
                              uint32_t N,
                              uint32_t stride,
                              double max_norm_tol,
                              double nrmse_tol,
                              GateStatsView stats) {
    const size_t active_bytes = static_cast<size_t>(M) * stride * sizeof(uint16_t);
    if (!verify_guard_bytes(got_bf16, active_bytes, kGuardBytes)) {
        std::printf("[FAIL] %s: GUARD TAIL CORRUPTED!\n", label.c_str());
        ++stats.failed;
        return false;
    }
    double max_abs = 0.0;
    double sq_err = 0.0;
    double ref_sq = 0.0;
    size_t bad = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const float gf = bf16_to_float(got_bf16[static_cast<size_t>(m) * stride + n]);
            const double e = expected[static_cast<size_t>(m) * N + n];
            if (!std::isfinite(gf)) {
                ++bad;
                continue;
            }
            const double d = std::fabs(static_cast<double>(gf) - e);
            if (d > max_abs) max_abs = d;
            sq_err += d * d;
            ref_sq += e * e;
        }
    }
    const size_t total = static_cast<size_t>(M) * N;
    const double ref_rms = (total > 0) ? std::sqrt(ref_sq / static_cast<double>(total)) : 1.0;
    const double rmse = (total > 0) ? std::sqrt(sq_err / static_cast<double>(total)) : 0.0;
    const double scale = std::max(1.0, ref_rms);
    const double norm_max = max_abs / scale;
    const double nrmse = rmse / scale;
    const bool ok = (bad == 0) && (norm_max <= max_norm_tol) && (nrmse <= nrmse_tol);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g norm_max=%.6g (tol %.3g) nrmse=%.6g (tol %.3g)\n",
                    label.c_str(), bad, max_abs, norm_max, max_norm_tol, nrmse, nrmse_tol);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

// Packs float matrix [N, K] into block-16 NVFP4 (E2M1 nibbles + E4M3 scales + global_scale).
inline void pack_nvfp4_matrix(const float* src,
                              uint32_t N,
                              uint32_t K,
                              float global_scale,
                              uint8_t* dst_packed,
                              uint8_t* dst_scales,
                              std::vector<double>* decoded_out = nullptr) {
    const uint32_t S_elems = grain_s_elems_4bit(K);
    const uint32_t row_bytes = S_elems / 2u;
    const uint32_t scale_stride = S_elems / 16u;
    std::memset(dst_packed, 0, static_cast<size_t>(N) * row_bytes);
    std::memset(dst_scales, 0, static_cast<size_t>(N) * scale_stride);
    if (decoded_out) {
        decoded_out->assign(static_cast<size_t>(N) * K, 0.0);
    }

    const uint32_t num_blocks = K / 16u;
    const float inv_gs = (global_scale != 0.0f) ? (1.0f / global_scale) : 1.0f;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) {
                amax = std::max(amax, std::fabs(src[static_cast<size_t>(n) * K + b * 16u + j] * inv_gs));
            }
            const float sc_raw = std::clamp(amax / GRAIN_FP4_E2M1_MAX, 0.0f, GRAIN_FP8_E4M3_MAX);
            const uint8_t sc_byte = fp8_e4m3_encode(sc_raw);
            const float sc = fp8_e4m3_decode(sc_byte);
            dst_scales[static_cast<size_t>(n) * scale_stride + b] = sc_byte;

            uint8_t* dst_row = dst_packed + static_cast<size_t>(n) * row_bytes + b * 8u;
            for (uint32_t j = 0; j < 16u; j += 2u) {
                const float v0 = (sc > 0.0f) ? (src[static_cast<size_t>(n) * K + b * 16u + j] * inv_gs / sc) : 0.0f;
                const float v1 = (sc > 0.0f) ? (src[static_cast<size_t>(n) * K + b * 16u + j + 1u] * inv_gs / sc) : 0.0f;
                const uint8_t lo = fp4_e2m1_encode(v0);
                const uint8_t hi = fp4_e2m1_encode(v1);
                dst_row[j / 2u] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4u));
                if (decoded_out) {
                    (*decoded_out)[static_cast<size_t>(n) * K + b * 16u + j] =
                        static_cast<double>(fp4_e2m1_decode(lo)) * static_cast<double>(sc) * static_cast<double>(global_scale);
                    (*decoded_out)[static_cast<size_t>(n) * K + b * 16u + j + 1u] =
                        static_cast<double>(fp4_e2m1_decode(hi)) * static_cast<double>(sc) * static_cast<double>(global_scale);
                }
            }
        }
    }
}

// ===========================================================================
// 1. Router Top-K Gate
// ===========================================================================

inline bool test_router_topk(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             uint32_t M,
                             uint32_t E,
                             uint32_t top_k,
                             uint32_t softmax_before_topk,
                             uint32_t normalize_weights,
                             uint32_t has_bias,
                             bool force_ties,
                             GateStatsView stats) {
    @autoreleasepool {
        Rng rng(31001ull + M * 41 + E * 17 + top_k * 7 + softmax_before_topk * 3 + has_bias);
        const uint32_t stride = E + 3u; // deliberately padded stride

        id<MTLBuffer> bufLogits = ctx.alloc_buffer(static_cast<size_t>(M) * stride * sizeof(float));
        id<MTLBuffer> bufBias   = ctx.alloc_buffer(static_cast<size_t>(E) * sizeof(float));
        id<MTLBuffer> bufIds    = ctx.alloc_buffer((static_cast<size_t>(M) * top_k + kGuardElems) * sizeof(int32_t));
        id<MTLBuffer> bufWts    = ctx.alloc_buffer((static_cast<size_t>(M) * top_k + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP      = ctx.alloc_buffer(sizeof(GrainRouterTopkParams));
        ctx.commit_residency();

        auto* pL = static_cast<float*>(bufLogits.contents);
        auto* pB = static_cast<float*>(bufBias.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * stride; ++i) {
            pL[i] = 3.0f * rng.uniform_pm1();
        }
        for (uint32_t e = 0; e < E; ++e) {
            pB[e] = 0.5f * rng.uniform_pm1();
        }
        if (force_ties && E >= 6u) {
            for (uint32_t m = 0; m < M; ++m) {
                const float base = 10.0f;
                for (uint32_t e : {1u, 3u, 5u, E - 1u}) {
                    pL[static_cast<size_t>(m) * stride + e] = has_bias ? (base - pB[e]) : base;
                }
            }
        }
        poison_f32(bufIds.contents, static_cast<size_t>(M) * top_k + kGuardElems);
        poison_f32(bufWts.contents, static_cast<size_t>(M) * top_k + kGuardElems);

        GrainRouterTopkParams params{M, E, top_k, stride, softmax_before_topk, normalize_weights, has_bias, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("router_topk_f32")];
        [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufWts.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] router_topk_f32: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        if (!verify_guard_f32(bufIds.contents, static_cast<size_t>(M) * top_k, kGuardElems) ||
            !verify_guard_f32(bufWts.contents, static_cast<size_t>(M) * top_k, kGuardElems)) {
            std::printf("[FAIL] router_topk_f32: GUARD TAIL CORRUPTED!\n");
            ++stats.failed;
            return false;
        }

        const auto* got_ids = static_cast<const int32_t*>(bufIds.contents);
        const auto* got_wts = static_cast<const float*>(bufWts.contents);

        std::vector<double> ref_wts(static_cast<size_t>(M) * top_k, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, int32_t>> scored(E);
            for (uint32_t e = 0; e < E; ++e) {
                float v = pL[static_cast<size_t>(m) * stride + e] + (has_bias ? pB[e] : 0.0f);
                scored[e] = {v, static_cast<int32_t>(e)};
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

            for (uint32_t k = 0; k < top_k; ++k) {
                const int32_t exp_id = (k < E) ? scored[k].second : -1;
                const int32_t gid = got_ids[static_cast<size_t>(m) * top_k + k];
                if (gid != exp_id) {
                    std::printf("[FAIL] router_topk_f32(M=%u,E=%u,k=%u,sb=%u,tie=%d) m=%u slot=%u: got id=%d expected %d\n",
                                M, E, top_k, softmax_before_topk, force_ties ? 1 : 0, m, k, gid, exp_id);
                    ++stats.failed;
                    return false;
                }
            }

            const double gmax = static_cast<double>(scored[0].first);
            if (softmax_before_topk != 0u) {
                double tot = 0.0;
                for (uint32_t e = 0; e < E; ++e) {
                    tot += std::exp(static_cast<double>(scored[e].first) - gmax);
                }
                double sel_sum = 0.0;
                for (uint32_t k = 0; k < top_k; ++k) {
                    const double w = (k < E) ? (std::exp(static_cast<double>(scored[k].first) - gmax) / tot) : 0.0;
                    ref_wts[static_cast<size_t>(m) * top_k + k] = w;
                    sel_sum += w;
                }
                if (normalize_weights != 0u && sel_sum > 0.0) {
                    for (uint32_t k = 0; k < top_k; ++k) {
                        ref_wts[static_cast<size_t>(m) * top_k + k] /= sel_sum;
                    }
                }
            } else {
                double sel_sum = 0.0;
                for (uint32_t k = 0; k < top_k; ++k) {
                    const double w = (k < E) ? std::exp(static_cast<double>(scored[k].first) - gmax) : 0.0;
                    ref_wts[static_cast<size_t>(m) * top_k + k] = w;
                    sel_sum += w;
                }
                for (uint32_t k = 0; k < top_k; ++k) {
                    ref_wts[static_cast<size_t>(m) * top_k + k] /= sel_sum;
                }
            }
        }

        const std::string lbl = "router_topk_f32(M=" + std::to_string(M) + ",E=" + std::to_string(E) +
                                ",k=" + std::to_string(top_k) + ",sb=" + std::to_string(softmax_before_topk) +
                                ",norm=" + std::to_string(normalize_weights) + ",bias=" + std::to_string(has_bias) +
                                (force_ties ? ",ties" : "") + ")";
        return check_f32_vs_f64(lbl, got_wts, ref_wts.data(), M, top_k, top_k, 1e-5, 1e-5, stats);
    }
}

// ===========================================================================
// 2. GPU-Indexed MXFP4 MoE Gate (decode_bm1 + prefill, K=2880 -> S=3072, 96B)
// ===========================================================================

inline bool test_moe_mxfp4(Metal4Context& ctx,
                           const std::map<std::string, id<MTLComputePipelineState>>& psos,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           uint32_t E,
                           uint32_t top_k,
                           bool is_prefill,
                           bool is_fc2,
                           bool has_bias,
                           bool outlier_1e5,
                           GateStatsView stats) {
    @autoreleasepool {
        Rng rng(32001ull + M * 43 + N * 19 + K * 7 + E * 5 + (is_prefill ? 100 : 0) + (is_fc2 ? 50 : 0));
        const uint32_t total_rows = M * top_k;
        const uint32_t a_rows = is_fc2 ? total_rows : M;
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t b_row_bytes = S_elems / 2u;
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);

        id<MTLBuffer> bufA      = ctx.alloc_buffer(static_cast<size_t>(a_rows) * K * sizeof(uint16_t));
        id<MTLBuffer> bufW      = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_row_bytes);
        id<MTLBuffer> bufSc     = ctx.alloc_buffer(static_cast<size_t>(E) * N * scale_stride);
        id<MTLBuffer> bufBias   = ctx.alloc_buffer(static_cast<size_t>(E) * N * sizeof(uint16_t));
        id<MTLBuffer> bufEids   = ctx.alloc_buffer(static_cast<size_t>(total_rows) * sizeof(int32_t));
        id<MTLBuffer> bufAmap   = ctx.alloc_buffer(static_cast<size_t>(total_rows) * sizeof(int32_t));
        id<MTLBuffer> bufC      = ctx.alloc_buffer((static_cast<size_t>(total_rows) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP      = ctx.alloc_buffer(sizeof(GrainMoeGemmParams));
        ctx.commit_residency();

        std::vector<double> A_ref(static_cast<size_t>(a_rows) * K);
        auto* pA = static_cast<uint16_t*>(bufA.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            float v = rng.uniform_pm1() * (outlier_1e5 && (i % 131 == 0) ? 1e5f : 1.0f);
            pA[i] = float_to_bf16(v);
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }

        std::vector<float> W_src(static_cast<size_t>(E) * N * K);
        for (float& v : W_src) v = rng.uniform_pm1();
        std::vector<double> W_ref;
        pack_mxfp4_matrix(W_src.data(), E * N, K,
                          static_cast<uint8_t*>(bufW.contents),
                          static_cast<uint8_t*>(bufSc.contents),
                          &W_ref);

        std::vector<double> bias_ref(static_cast<size_t>(E) * N, 0.0);
        auto* pBias = static_cast<uint16_t*>(bufBias.contents);
        for (size_t i = 0; i < bias_ref.size(); ++i) {
            pBias[i] = float_to_bf16(0.4f * rng.uniform_pm1());
            bias_ref[i] = static_cast<double>(bf16_to_float(pBias[i]));
        }

        auto* pEids = static_cast<int32_t*>(bufEids.contents);
        auto* pAmap = static_cast<int32_t*>(bufAmap.contents);
        for (uint32_t r = 0; r < total_rows; ++r) {
            // Exercise skipped row (-1) safely on the last pair when total_rows >= 4
            if (total_rows >= 4u && r == total_rows - 1u) {
                pEids[r] = -1;
            } else {
                pEids[r] = rng.uniform_int(0, static_cast<int32_t>(E - 1u));
            }
            pAmap[r] = is_fc2 ? static_cast<int32_t>(r) : static_cast<int32_t>(r / top_k);
        }

        poison_f32(bufC.contents, static_cast<size_t>(total_rows) * N + kGuardElems);

        GrainMoeGemmParams params{
            M, N, K, K, S_elems, scale_stride, N, E, top_k, 32u, K / 32u, has_bias ? 1u : 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string fn = is_prefill ? "moe_mxfp4_prefill" : "moe_mxfp4_decode_bm1";
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(fn)];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        if (is_prefill) {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), total_rows, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", fn.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref(static_cast<size_t>(total_rows) * N, 0.0);
        for (uint32_t r = 0; r < total_rows; ++r) {
            const int32_t eid = pEids[r];
            const int32_t ar = pAmap[r];
            if (eid < 0 || ar < 0) continue;
            const double* a_row = A_ref.data() + static_cast<size_t>(ar) * K;
            for (uint32_t n = 0; n < N; ++n) {
                const size_t erow = static_cast<size_t>(eid) * N + n;
                const double* w_row = W_ref.data() + erow * K;
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += a_row[k] * w_row[k];
                }
                if (has_bias) acc += bias_ref[erow];
                C_ref[static_cast<size_t>(r) * N + n] = acc;
            }
        }

        const std::string lbl = fn + "(M=" + std::to_string(M) + ",N=" + std::to_string(N) +
                                ",K=" + std::to_string(K) + ",E=" + std::to_string(E) +
                                (is_fc2 ? ",fc2" : ",fc1") + (has_bias ? ",bias" : "") +
                                (outlier_1e5 ? ",1e5" : "") + ")";
        const double max_tol = is_prefill ? 1.5e-2 : 5e-3;
        const double rms_tol = is_prefill ? 3e-3 : 1e-3;
        return check_f32_vs_f64(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                                total_rows, N, N, max_tol, rms_tol, stats);
    }
}

// ===========================================================================
// 3. GPU-Indexed PQA8 MoE Gate (decode + prefill, g=64 & g=128)
// ===========================================================================

inline bool test_moe_w4a8_longk(Metal4Context& ctx,
                                const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                uint32_t M,
                                uint32_t N,
                                uint32_t K,
                                uint32_t E,
                                uint32_t top_k,
                                uint32_t group_size,
                                bool is_prefill,
                                bool is_fc2,
                                bool has_bias,
                                bool outlier_1e5,
                                GateStatsView stats) {
    @autoreleasepool {
        Rng rng(33001ull + M * 47 + N * 23 + K * 11 + E * 7 + group_size + (is_prefill ? 200 : 0));
        const uint32_t total_rows = M * top_k;
        const uint32_t a_rows = is_fc2 ? total_rows : M;
        const uint32_t S_elems_w = grain_s_elems_4bit(K);
        const uint32_t S_elems_a = grain_s_elems_8bit(K);
        const uint32_t b_row_bytes = S_elems_w / 2u;
        const uint32_t num_groups = K / group_size;

        id<MTLBuffer> bufA_bf16 = ctx.alloc_buffer(static_cast<size_t>(a_rows) * K * sizeof(uint16_t));
        id<MTLBuffer> bufA_i8   = ctx.alloc_buffer(static_cast<size_t>(a_rows) * S_elems_a);
        id<MTLBuffer> bufA_sc   = ctx.alloc_buffer(static_cast<size_t>(a_rows) * sizeof(float));
        id<MTLBuffer> bufW      = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_row_bytes);
        id<MTLBuffer> bufS1     = ctx.alloc_buffer(static_cast<size_t>(E) * N * sizeof(float));
        id<MTLBuffer> bufS2     = ctx.alloc_buffer(static_cast<size_t>(E) * N * num_groups);
        id<MTLBuffer> bufZ2     = ctx.alloc_buffer(static_cast<size_t>(E) * N * num_groups);
        id<MTLBuffer> bufBias   = ctx.alloc_buffer(static_cast<size_t>(E) * N * sizeof(uint16_t));
        id<MTLBuffer> bufEids   = ctx.alloc_buffer(static_cast<size_t>(total_rows) * sizeof(int32_t));
        id<MTLBuffer> bufAmap   = ctx.alloc_buffer(static_cast<size_t>(total_rows) * sizeof(int32_t));
        id<MTLBuffer> bufC      = ctx.alloc_buffer((static_cast<size_t>(total_rows) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufPrepP  = ctx.alloc_buffer(sizeof(GrainActPrepParams));
        id<MTLBuffer> bufP      = ctx.alloc_buffer(sizeof(GrainMoeGemmParams));
        ctx.commit_residency();

        std::vector<double> A_bf16_ref(static_cast<size_t>(a_rows) * K);
        auto* pA = static_cast<uint16_t*>(bufA_bf16.contents);
        for (size_t i = 0; i < A_bf16_ref.size(); ++i) {
            float v = rng.uniform_pm1() * (outlier_1e5 && (i % 127 == 0) ? 1e5f : 1.0f);
            pA[i] = float_to_bf16(v);
            A_bf16_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }

        std::vector<int8_t> W_i8;
        std::vector<double> W_f64;
        generate_pqa8_weights(rng, E * N, K, group_size,
                              static_cast<uint8_t*>(bufW.contents),
                              static_cast<float*>(bufS1.contents),
                              static_cast<uint8_t*>(bufS2.contents),
                              static_cast<uint8_t*>(bufZ2.contents),
                              &W_i8, &W_f64);

        std::vector<double> bias_ref(static_cast<size_t>(E) * N, 0.0);
        auto* pBias = static_cast<uint16_t*>(bufBias.contents);
        for (size_t i = 0; i < bias_ref.size(); ++i) {
            pBias[i] = float_to_bf16(0.3f * rng.uniform_pm1());
            bias_ref[i] = static_cast<double>(bf16_to_float(pBias[i]));
        }

        auto* pEids = static_cast<int32_t*>(bufEids.contents);
        auto* pAmap = static_cast<int32_t*>(bufAmap.contents);
        for (uint32_t r = 0; r < total_rows; ++r) {
            if (total_rows >= 4u && r == total_rows - 1u) {
                pEids[r] = -1;
            } else {
                pEids[r] = rng.uniform_int(0, static_cast<int32_t>(E - 1u));
            }
            pAmap[r] = is_fc2 ? static_cast<int32_t>(r) : static_cast<int32_t>(r / top_k);
        }

        poison_bytes(bufA_i8.contents, static_cast<size_t>(a_rows) * S_elems_a);
        poison_f32(bufA_sc.contents, a_rows);
        poison_f32(bufC.contents, static_cast<size_t>(total_rows) * N + kGuardElems);

        GrainActPrepParams prep_p{a_rows, K, K, S_elems_a, 1u, 0u, 0u, 0u};
        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));

        GrainMoeGemmParams params{
            M, N, K, is_prefill ? S_elems_a : K, S_elems_w, num_groups, N,
            E, top_k, group_size, num_groups, has_bias ? 1u : 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string fn = is_prefill ? "moe_w4a8_longk_prefill" : "moe_w4a8_longk_decode";
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        if (is_prefill) {
            [enc setComputePipelineState:psos.at("act_quant_int8_per_row")];
            [ctx.arg_table setAddress:bufA_bf16.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufA_sc.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(a_rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }

        [enc setComputePipelineState:psos.at(fn)];
        [ctx.arg_table setAddress:(is_prefill ? bufA_i8.gpuAddress : bufA_bf16.gpuAddress) atIndex:0];
        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufS1.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufS2.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufZ2.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufA_sc.gpuAddress atIndex:8];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:9];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:10];
        [enc setArgumentTable:ctx.arg_table];
        if (is_prefill) {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), total_rows, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", fn.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* pAi8 = static_cast<const int8_t*>(bufA_i8.contents);
        const auto* pAsc = static_cast<const float*>(bufA_sc.contents);
        const auto* pS1  = static_cast<const float*>(bufS1.contents);
        std::vector<double> C_ref(static_cast<size_t>(total_rows) * N, 0.0);
        for (uint32_t r = 0; r < total_rows; ++r) {
            const int32_t eid = pEids[r];
            const int32_t ar = pAmap[r];
            if (eid < 0 || ar < 0) continue;
            if (is_prefill) {
                const int8_t* a_row = pAi8 + static_cast<size_t>(ar) * S_elems_a;
                const double asc = static_cast<double>(pAsc[ar]);
                for (uint32_t n = 0; n < N; ++n) {
                    const size_t erow = static_cast<size_t>(eid) * N + n;
                    const int8_t* w_row = W_i8.data() + erow * K;
                    int64_t acc = 0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<int64_t>(a_row[k]) * static_cast<int64_t>(w_row[k]);
                    }
                    double val = static_cast<double>(acc) * asc * static_cast<double>(pS1[erow]);
                    if (has_bias) val += bias_ref[erow];
                    C_ref[static_cast<size_t>(r) * N + n] = val;
                }
            } else {
                const double* a_row = A_bf16_ref.data() + static_cast<size_t>(ar) * K;
                for (uint32_t n = 0; n < N; ++n) {
                    const size_t erow = static_cast<size_t>(eid) * N + n;
                    const double* w_row = W_f64.data() + erow * K;
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += a_row[k] * w_row[k];
                    }
                    if (has_bias) acc += bias_ref[erow];
                    C_ref[static_cast<size_t>(r) * N + n] = acc;
                }
            }
        }

        const std::string lbl = fn + "(M=" + std::to_string(M) + ",N=" + std::to_string(N) +
                                ",K=" + std::to_string(K) + ",g=" + std::to_string(group_size) +
                                (is_fc2 ? ",fc2" : ",fc1") + (has_bias ? ",bias" : "") +
                                (outlier_1e5 ? ",1e5" : "") + ")";
        return check_f32_vs_f64(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                                total_rows, N, N, 5e-3, 1e-3, stats);
    }
}

// ===========================================================================
// 4. FC2 Scatter-Add + GPT-OSS Clamped SwiGLU Gates
// ===========================================================================

inline bool test_fc2_scatter(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             uint32_t M,
                             uint32_t H,
                             uint32_t E,
                             uint32_t top_k,
                             bool has_bias,
                             GateStatsView stats) {
    @autoreleasepool {
        Rng rng(34001ull + M * 31 + H * 17 + top_k * 5 + (has_bias ? 1 : 0));
        const uint32_t in_stride = H + 7u;
        const uint32_t out_stride = H + 5u;

        id<MTLBuffer> bufIn   = ctx.alloc_buffer(static_cast<size_t>(M) * top_k * in_stride * sizeof(float));
        id<MTLBuffer> bufWts  = ctx.alloc_buffer(static_cast<size_t>(M) * top_k * sizeof(float));
        id<MTLBuffer> bufIds  = ctx.alloc_buffer(static_cast<size_t>(M) * top_k * sizeof(int32_t));
        id<MTLBuffer> bufBias = ctx.alloc_buffer(static_cast<size_t>(E) * H * sizeof(uint16_t));
        id<MTLBuffer> bufOut  = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP    = ctx.alloc_buffer(sizeof(GrainFc2ScatterParams));
        ctx.commit_residency();

        auto* pIn = static_cast<float*>(bufIn.contents);
        auto* pW  = static_cast<float*>(bufWts.contents);
        auto* pId = static_cast<int32_t*>(bufIds.contents);
        auto* pB  = static_cast<uint16_t*>(bufBias.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * top_k * in_stride; ++i) pIn[i] = 2.0f * rng.uniform_pm1();
        for (uint32_t m = 0; m < M; ++m) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                float w = 0.1f + std::fabs(rng.uniform_pm1());
                pW[static_cast<size_t>(m) * top_k + k] = w;
                sum += w;
                pId[static_cast<size_t>(m) * top_k + k] =
                    (m == M - 1u && k == top_k - 1u && top_k >= 2u) ? -1 : rng.uniform_int(0, static_cast<int32_t>(E - 1u));
            }
            for (uint32_t k = 0; k < top_k; ++k) pW[static_cast<size_t>(m) * top_k + k] /= sum;
        }
        for (size_t i = 0; i < static_cast<size_t>(E) * H; ++i) pB[i] = float_to_bf16(0.5f * rng.uniform_pm1());

        poison_bytes(bufOut.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainFc2ScatterParams params{M, H, top_k, in_stride, out_stride, has_bias ? 1u : 0u, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("fc2_scatter_add_bf16")];
        [ctx.arg_table setAddress:bufIn.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWts.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] fc2_scatter_add_bf16: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                double acc = 0.0;
                for (uint32_t k = 0; k < top_k; ++k) {
                    const int32_t eid = pId[static_cast<size_t>(m) * top_k + k];
                    if (eid < 0) continue;
                    double v = static_cast<double>(pIn[static_cast<size_t>(m * top_k + k) * in_stride + h]);
                    if (has_bias) v += static_cast<double>(bf16_to_float(pB[static_cast<size_t>(eid) * H + h]));
                    acc += static_cast<double>(pW[static_cast<size_t>(m) * top_k + k]) * v;
                }
                ref[static_cast<size_t>(m) * H + h] = acc;
            }
        }

        const std::string lbl = "fc2_scatter_add_bf16(M=" + std::to_string(M) + ",H=" + std::to_string(H) +
                                ",k=" + std::to_string(top_k) + (has_bias ? ",bias" : "") + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents), ref.data(),
                                 M, H, out_stride, 1e-2, 4e-3, stats);
    }
}

inline bool test_gpt_oss_swiglu(Metal4Context& ctx,
                                const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                uint32_t M,
                                uint32_t I,
                                bool interleaved,
                                GateStatsView stats) {
    @autoreleasepool {
        Rng rng(35001ull + M * 29 + I * 13 + (interleaved ? 7 : 0));
        const uint32_t gate_stride = interleaved ? (2u * I + 4u) : (I + 3u);
        const uint32_t up_stride = I + 5u;
        const uint32_t out_stride = I + 3u;
        const float alpha = 1.702f;
        const float limit = 7.0f;

        id<MTLBuffer> bufGate = ctx.alloc_buffer(static_cast<size_t>(M) * gate_stride * sizeof(float));
        id<MTLBuffer> bufUp   = ctx.alloc_buffer(static_cast<size_t>(M) * up_stride * sizeof(float));
        id<MTLBuffer> bufOut  = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP    = ctx.alloc_buffer(sizeof(GrainGptOssSwigluParams));
        ctx.commit_residency();

        auto* pG = static_cast<float*>(bufGate.contents);
        auto* pU = static_cast<float*>(bufUp.contents);
        // Wide [-100, +100] range deliberately tests upper-only clamp on g, symmetric clamp on u, and -100 exp safety!
        for (size_t i = 0; i < static_cast<size_t>(M) * gate_stride; ++i) pG[i] = 100.0f * rng.uniform_pm1();
        for (size_t i = 0; i < static_cast<size_t>(M) * up_stride; ++i) pU[i] = 100.0f * rng.uniform_pm1();
        poison_bytes(bufOut.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainGptOssSwigluParams params{M, I, gate_stride, up_stride, out_stride, interleaved ? 1u : 0u, alpha, limit};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("gpt_oss_swiglu_clamp")];
        [ctx.arg_table setAddress:bufGate.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufUp.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(I, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] gpt_oss_swiglu_clamp: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> ref(static_cast<size_t>(M) * I, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < I; ++i) {
                const double gr = interleaved
                    ? static_cast<double>(pG[static_cast<size_t>(m) * gate_stride + 2u * i])
                    : static_cast<double>(pG[static_cast<size_t>(m) * gate_stride + i]);
                const double ur = interleaved
                    ? static_cast<double>(pG[static_cast<size_t>(m) * gate_stride + 2u * i + 1u])
                    : static_cast<double>(pU[static_cast<size_t>(m) * up_stride + i]);
                const double g = std::min(gr, static_cast<double>(limit));
                const double u = std::clamp(ur, -static_cast<double>(limit), static_cast<double>(limit));
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(alpha) * g));
                ref[static_cast<size_t>(m) * I + i] = g * sig * (u + 1.0);
            }
        }

        const std::string lbl = "gpt_oss_swiglu_clamp(M=" + std::to_string(M) + ",I=" + std::to_string(I) +
                                (interleaved ? ",interleaved" : ",separate") + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents), ref.data(),
                                 M, I, out_stride, 1.5e-2, 4e-3, stats);
    }
}

// ===========================================================================
// 5. NVFP4 W4A16 Gate (qmv4_nvfp4_bm{1,2,4} + gemm_nvfp4_w4a16_{64x64,128x64})
// ===========================================================================

inline bool test_nvfp4_w4a16(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             const std::string& entry_point,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             float global_scale,
                             bool outlier_1e5,
                             GateStatsView stats) {
    @autoreleasepool {
        Rng rng(36001ull + M * 37 + N * 19 + K * 13 + (outlier_1e5 ? 1000 : 0));
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t b_row_bytes = S_elems / 2u;
        const uint32_t scale_stride = S_elems / 16u;

        id<MTLBuffer> bufA  = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufB  = ctx.alloc_buffer(static_cast<size_t>(N) * b_row_bytes);
        id<MTLBuffer> bufSc = ctx.alloc_buffer(static_cast<size_t>(N) * scale_stride);
        id<MTLBuffer> bufC  = ctx.alloc_buffer((static_cast<size_t>(M) * N + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP  = ctx.alloc_buffer(sizeof(GrainNvfp4Params));
        ctx.commit_residency();

        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        auto* pA = static_cast<uint16_t*>(bufA.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            float v = rng.uniform_pm1() * (outlier_1e5 && (i % 97 == 0) ? 1e5f : 1.0f);
            pA[i] = float_to_bf16(v);
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }

        std::vector<float> B_src(static_cast<size_t>(N) * K);
        for (float& v : B_src) v = rng.uniform_pm1();
        std::vector<double> B_ref;
        pack_nvfp4_matrix(B_src.data(), N, K, global_scale,
                          static_cast<uint8_t*>(bufB.contents),
                          static_cast<uint8_t*>(bufSc.contents),
                          &B_ref);

        poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);

        GrainNvfp4Params params{M, N, K, K, S_elems, scale_stride, N, global_scale};
        std::memcpy(bufP.contents, &params, sizeof(params));

        MTLSize grid;
        if (entry_point == "qmv4_nvfp4_bm1") {
            grid = MTLSizeMake(grain_div_ceil_u32(N, 4u), M, 1);
        } else if (entry_point == "qmv4_nvfp4_bm2") {
            grid = MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, 2u), 1);
        } else if (entry_point == "qmv4_nvfp4_bm4") {
            grid = MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, 4u), 1);
        } else if (entry_point == "gemm_nvfp4_w4a16_64x64") {
            grid = MTLSizeMake(grain_div_ceil_u32(N, 64u), grain_div_ceil_u32(M, 64u), 1);
        } else {
            grid = MTLSizeMake(grain_div_ceil_u32(N, 64u), grain_div_ceil_u32(M, 128u), 1);
        }

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(entry_point)];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", entry_point.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_ref.data(), B_ref.data(), M, N, K, C_ref);
        const bool is_gemm = (entry_point.rfind("gemm_", 0) == 0);
        const std::string lbl = entry_point + "(" + std::to_string(M) + "," + std::to_string(N) +
                                "," + std::to_string(K) + (outlier_1e5 ? ",1e5" : "") + ")";
        return check_f32_vs_f64(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                                M, N, N, is_gemm ? 1.5e-2 : 5e-3, is_gemm ? 3e-3 : 1e-3, stats);
    }
}

// ===========================================================================
// 6. Sliding-Window + Learned Attention-Sink Gate (decode + extend; BF16/FP8/4o6)
// ===========================================================================

inline bool test_sliding_sink_attn(Metal4Context& ctx,
                                   const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                   const std::string& kv_fmt, // "bf16", "fp8", "4o6"
                                   bool is_extend,
                                   uint32_t B,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t D,
                                   uint32_t seq_len,
                                   uint32_t window_size,
                                   bool has_sinks,
                                   GateStatsView stats) {
    @autoreleasepool {
        Rng rng(37001ull + B * 53 + num_q_heads * 19 + D * 7 + seq_len * 3 + window_size +
                (is_extend ? 500 : 0) + (has_sinks ? 100 : 0) + (kv_fmt == "4o6" ? 30 : (kv_fmt == "fp8" ? 15 : 0)));
        const uint32_t page_tokens = 64u;
        const uint32_t pages_per_seq = std::max(1u, grain_div_ceil_u32(seq_len, page_tokens));
        const uint32_t max_pages_per_seq = pages_per_seq + 1u;
        const uint32_t num_pages = B * pages_per_seq + 4u;

        // For extend: 2 query rows per sequence (mid + end) + 1 inactive padded row (req_idx = -1)
        const uint32_t M = is_extend ? (B * 2u + 1u) : B;
        const uint32_t q_stride = num_q_heads * D;
        const uint32_t o_stride = num_q_heads * D;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float k_scale = (kv_fmt == "fp8") ? 0.05f : ((kv_fmt == "4o6") ? 0.5f : 1.0f);
        const float v_scale = (kv_fmt == "fp8") ? 0.05f : ((kv_fmt == "4o6") ? 0.5f : 1.0f);

        const size_t kv_bytes = (kv_fmt == "4o6")
            ? static_cast<size_t>(num_pages) * page_tokens * num_kv_heads * grain_4o6kv_head_bytes(D)
            : (kv_fmt == "fp8")
                ? static_cast<size_t>(num_pages) * page_tokens * num_kv_heads * D
                : static_cast<size_t>(num_pages) * page_tokens * num_kv_heads * D * sizeof(uint16_t);

        id<MTLBuffer> bufQ     = ctx.alloc_buffer(static_cast<size_t>(M) * q_stride * sizeof(uint16_t));
        id<MTLBuffer> bufK     = ctx.alloc_buffer(kv_bytes);
        id<MTLBuffer> bufV     = ctx.alloc_buffer(kv_bytes);
        id<MTLBuffer> bufBT    = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSL    = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufReq   = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufQpos  = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufSinks = ctx.alloc_buffer(static_cast<size_t>(num_q_heads) * sizeof(float));
        id<MTLBuffer> bufO     = ctx.alloc_buffer(static_cast<size_t>(M) * o_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP     = ctx.alloc_buffer(sizeof(GrainSlidingSinkAttnParams));
        ctx.commit_residency();

        std::memset(bufK.contents, 0, kv_bytes);
        std::memset(bufV.contents, 0, kv_bytes);

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        std::vector<double> Q_ref(static_cast<size_t>(M) * q_stride);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        auto* pSinks = static_cast<float*>(bufSinks.contents);
        for (uint32_t hq = 0; hq < num_q_heads; ++hq) {
            // Mix dominant positive sinks (+4.0) and mild/negative sinks (-2.0) to stress exp2 rescaling!
            pSinks[hq] = (hq % 3u == 0u) ? 4.0f : ((hq % 3u == 1u) ? -2.0f : 1.5f * rng.uniform_pm1());
        }

        // Permuted physical page mapping (non-contiguous pages!)
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        auto* pSL = static_cast<int32_t*>(bufSL.contents);
        std::fill(pBT, pBT + static_cast<size_t>(B) * max_pages_per_seq, -1);
        std::vector<uint32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0u);
        for (uint32_t i = num_pages; i > 1u; --i) {
            uint32_t j = static_cast<uint32_t>(rng.next_u64() % i);
            std::swap(perm[i - 1u], perm[j]);
        }

        uint32_t cursor = 0u;
        std::vector<std::vector<double>> K_dec(B, std::vector<double>(static_cast<size_t>(seq_len) * num_kv_heads * D, 0.0));
        std::vector<std::vector<double>> V_dec(B, std::vector<double>(static_cast<size_t>(seq_len) * num_kv_heads * D, 0.0));

        auto* pK_u8 = static_cast<uint8_t*>(bufK.contents);
        auto* pV_u8 = static_cast<uint8_t*>(bufV.contents);
        auto* pK_bf = static_cast<uint16_t*>(bufK.contents);
        auto* pV_bf = static_cast<uint16_t*>(bufV.contents);

        for (uint32_t b = 0; b < B; ++b) {
            pSL[b] = static_cast<int32_t>(seq_len);
            for (uint32_t p = 0; p < pages_per_seq; ++p) {
                pBT[static_cast<size_t>(b) * max_pages_per_seq + p] = static_cast<int32_t>(perm[cursor++]);
            }
            std::vector<uint16_t> tmpK(D), tmpV(D);
            for (uint32_t t = 0; t < seq_len; ++t) {
                const uint32_t phys = static_cast<uint32_t>(pBT[static_cast<size_t>(b) * max_pages_per_seq + t / page_tokens]);
                const uint32_t off = t % page_tokens;
                for (uint32_t hkv = 0; hkv < num_kv_heads; ++hkv) {
                    const size_t ref_off = (static_cast<size_t>(t) * num_kv_heads + hkv) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        tmpK[d] = float_to_bf16(0.8f * rng.uniform_pm1());
                        tmpV[d] = float_to_bf16(0.8f * rng.uniform_pm1());
                    }
                    if (kv_fmt == "4o6") {
                        const size_t hb = grain_4o6kv_head_bytes(D);
                        const size_t rec = ((static_cast<size_t>(phys) * page_tokens + off) * num_kv_heads + hkv) * hb;
                        pack_4o6kv_head(tmpK.data(), D, k_scale, pK_u8 + rec, K_dec[b].data() + ref_off);
                        pack_4o6kv_head(tmpV.data(), D, v_scale, pV_u8 + rec, V_dec[b].data() + ref_off);
                    } else if (kv_fmt == "fp8") {
                        const size_t base = ((static_cast<size_t>(phys) * page_tokens + off) * num_kv_heads + hkv) * D;
                        for (uint32_t d = 0; d < D; ++d) {
                            const uint8_t kc = fp8_e4m3_encode(bf16_to_float(tmpK[d]) / k_scale);
                            const uint8_t vc = fp8_e4m3_encode(bf16_to_float(tmpV[d]) / v_scale);
                            pK_u8[base + d] = kc;
                            pV_u8[base + d] = vc;
                            K_dec[b][ref_off + d] = static_cast<double>(fp8_e4m3_decode(kc)) * static_cast<double>(k_scale);
                            V_dec[b][ref_off + d] = static_cast<double>(fp8_e4m3_decode(vc)) * static_cast<double>(v_scale);
                        }
                    } else {
                        const size_t base = ((static_cast<size_t>(phys) * page_tokens + off) * num_kv_heads + hkv) * D;
                        for (uint32_t d = 0; d < D; ++d) {
                            pK_bf[base + d] = tmpK[d];
                            pV_bf[base + d] = tmpV[d];
                            K_dec[b][ref_off + d] = static_cast<double>(bf16_to_float(tmpK[d]));
                            V_dec[b][ref_off + d] = static_cast<double>(bf16_to_float(tmpV[d]));
                        }
                    }
                }
            }
        }

        auto* pReq  = static_cast<int32_t*>(bufReq.contents);
        auto* pQpos = static_cast<int32_t*>(bufQpos.contents);
        if (is_extend) {
            for (uint32_t b = 0; b < B; ++b) {
                pReq[2u * b]      = static_cast<int32_t>(b);
                pQpos[2u * b]     = static_cast<int32_t>(seq_len / 2u);
                pReq[2u * b + 1u] = static_cast<int32_t>(b);
                pQpos[2u * b + 1u] = static_cast<int32_t>(seq_len - 1u);
            }
            pReq[M - 1u] = -1; // inactive padded row -> must output 0.0f cleanly!
            pQpos[M - 1u] = -1;
        }

        poison_bytes(bufO.contents, static_cast<size_t>(M) * o_stride * sizeof(uint16_t) + kGuardBytes);

        GrainSlidingSinkAttnParams params{
            M, B, num_q_heads, num_kv_heads, D, q_stride, o_stride,
            page_tokens, max_pages_per_seq, num_pages, window_size, has_sinks ? 1u : 0u,
            sm_scale, k_scale, v_scale, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string fn = std::string(is_extend ? "sliding_sink_extend_" : "sliding_sink_decode_") + kv_fmt;
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(fn)];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
        if (is_extend) {
            [ctx.arg_table setAddress:bufReq.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufQpos.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufSinks.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufO.gpuAddress atIndex:8];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:9];
        } else {
            [ctx.arg_table setAddress:bufSinks.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufO.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        }
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(num_q_heads, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", fn.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        // Exact FP64 reference over [k_start .. k_end) + optional sink logit in denominator
        const uint32_t gqa = num_q_heads / num_kv_heads;
        std::vector<double> O_ref(static_cast<size_t>(M) * o_stride, 0.0);
        for (uint32_t row = 0; row < M; ++row) {
            uint32_t b = row;
            uint32_t k_end = seq_len;
            if (is_extend) {
                if (pReq[row] < 0 || pQpos[row] < 0) continue;
                b = static_cast<uint32_t>(pReq[row]);
                k_end = std::min(static_cast<uint32_t>(pQpos[row]) + 1u, seq_len);
            }
            const uint32_t k_start = (window_size > 0u && k_end > window_size) ? (k_end - window_size) : 0u;

            for (uint32_t hq = 0; hq < num_q_heads; ++hq) {
                const uint32_t hkv = hq / gqa;
                const double* qv = Q_ref.data() + static_cast<size_t>(row) * q_stride + hq * D;
                double max_s = has_sinks ? static_cast<double>(pSinks[hq]) : -INFINITY;
                std::vector<double> scores(k_end - k_start);
                for (uint32_t k = k_start; k < k_end; ++k) {
                    const double* kv = K_dec[b].data() + (static_cast<size_t>(k) * num_kv_heads + hkv) * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += qv[d] * kv[d];
                    const double s = dot * static_cast<double>(sm_scale);
                    scores[k - k_start] = s;
                    if (s > max_s) max_s = s;
                }
                double denom = has_sinks ? std::exp(static_cast<double>(pSinks[hq]) - max_s) : 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t k = k_start; k < k_end; ++k) {
                    const double w = std::exp(scores[k - k_start] - max_s);
                    denom += w;
                    const double* vv = V_dec[b].data() + (static_cast<size_t>(k) * num_kv_heads + hkv) * D;
                    for (uint32_t d = 0; d < D; ++d) acc[d] += w * vv[d];
                }
                double* ov = O_ref.data() + static_cast<size_t>(row) * o_stride + hq * D;
                for (uint32_t d = 0; d < D; ++d) ov[d] = (denom > 0.0) ? (acc[d] / denom) : 0.0;
            }
        }

        const std::string lbl = fn + "(D=" + std::to_string(D) + ",L=" + std::to_string(seq_len) +
                                ",W=" + std::to_string(window_size) + ",sink=" + std::to_string(has_sinks ? 1 : 0) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents), O_ref.data(),
                                 M, o_stride, o_stride, 1.5e-2, 4e-3, stats);
    }
}

// ===========================================================================
// 7. Artifact 4 Roofline Sanity Hook (GPT-OSS-20B moe_mxfp4_decode_bm1)
// ===========================================================================

inline bool test_moe_mxfp4_roofline_hook(Metal4Context& ctx,
                                         const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                         GateStatsView stats) {
    @autoreleasepool {
        // Exact GPT-OSS-20B FC1 geometry: E=32, top_k=4, M=1, N=5760, K=2880 -> S_elems=3072, scale_stride=96 B
        const uint32_t M = 1u, N = 5760u, K = 2880u, E = 32u, top_k = 4u;
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t b_row_bytes = S_elems / 2u;
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);

        id<MTLBuffer> bufA    = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufW    = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_row_bytes);
        id<MTLBuffer> bufSc   = ctx.alloc_buffer(static_cast<size_t>(E) * N * scale_stride);
        id<MTLBuffer> bufBias = ctx.alloc_buffer(static_cast<size_t>(E) * N * sizeof(uint16_t));
        id<MTLBuffer> bufEids = ctx.alloc_buffer(static_cast<size_t>(top_k) * sizeof(int32_t));
        id<MTLBuffer> bufAmap = ctx.alloc_buffer(static_cast<size_t>(top_k) * sizeof(int32_t));
        id<MTLBuffer> bufC    = ctx.alloc_buffer(static_cast<size_t>(top_k) * N * sizeof(float));
        id<MTLBuffer> bufP    = ctx.alloc_buffer(sizeof(GrainMoeGemmParams));
        ctx.commit_residency();

        std::memset(bufA.contents, 0x3F, static_cast<size_t>(M) * K * sizeof(uint16_t));
        std::memset(bufW.contents, 0x21, static_cast<size_t>(E) * N * b_row_bytes);
        std::memset(bufSc.contents, 127, static_cast<size_t>(E) * N * scale_stride);
        std::memset(bufBias.contents, 0, static_cast<size_t>(E) * N * sizeof(uint16_t));
        auto* pE = static_cast<int32_t*>(bufEids.contents);
        auto* pM = static_cast<int32_t*>(bufAmap.contents);
        for (uint32_t k = 0; k < top_k; ++k) {
            pE[k] = static_cast<int32_t>(k * 7u + 1u);
            pM[k] = 0;
        }
        GrainMoeGemmParams params{M, N, K, K, S_elems, scale_stride, N, E, top_k, 32u, K / 32u, 1u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        auto run_once = [&](bool record_ts, std::string& err) -> bool {
            if (record_ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
            }
            [enc setComputePipelineState:psos.at("moe_mxfp4_decode_bm1")];
            [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), top_k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            return ctx.submit_and_wait(err);
        };

        std::string err;
        for (int w = 0; w < 8; ++w) {
            if (!run_once(false, err)) {
                std::printf("[FAIL] moe_mxfp4 roofline hook warmup: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }
        }
        if (!run_once(true, err)) {
            std::printf("[FAIL] moe_mxfp4 roofline hook timed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }
        std::vector<uint64_t> ticks;
        if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) {
            std::printf("[FAIL] moe_mxfp4 roofline hook invalid timestamps\n");
            ++stats.failed;
            return false;
        }
        const double sec = ctx.ticks_to_sec(ticks[1] - ticks[0]);
        // Active bytes: top_k * N * (K/2 data + K/32 scales + 2 bias + 4 output) + K*2 activation
        const double bytes = static_cast<double>(top_k) * static_cast<double>(N) *
                             (static_cast<double>(K) / 2.0 + static_cast<double>(K) / 32.0 + 2.0 + 4.0) +
                             static_cast<double>(K) * 2.0;
        const double gbps = (bytes / sec) * 1e-9;
        std::printf("[PASS] Roofline hook moe_mxfp4_decode_bm1 (E=32,k=4,N=5760,K=2880->3072): %.1f GB/s (%.3f ms)\n",
                    gbps, sec * 1e3);
        ++stats.passed;
        return true;
    }
}

// ===========================================================================
// Master Week 3 M2 Gate Entrypoint
// ===========================================================================

inline void run_all_m2_gates(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             GateStatsView stats) {
    std::printf("\n=== M2 Week 3 Gate Suite (MoE + NVFP4 + Sliding-Window/Sink Attn) ===\n");

    // 1. router_topk_f32
    test_router_topk(ctx, psos, 1, 32, 4, 0, 1, 0, false, stats);
    test_router_topk(ctx, psos, 8, 32, 4, 0, 1, 1, false, stats);
    test_router_topk(ctx, psos, 8, 32, 4, 1, 1, 1, false, stats);
    test_router_topk(ctx, psos, 8, 32, 4, 1, 0, 0, false, stats);
    test_router_topk(ctx, psos, 65, 129, 8, 0, 1, 1, false, stats);
    test_router_topk(ctx, psos, 17, 256, 8, 1, 1, 0, false, stats);
    // Explicit deterministic tie-breaking test (smaller expert ID wins)
    test_router_topk(ctx, psos, 4, 32, 4, 0, 1, 0, true, stats);
    test_router_topk(ctx, psos, 4, 32, 4, 1, 1, 1, true, stats);

    // 2. moe_mxfp4 (decode_bm1 + prefill, including exact K=2880 -> S_elems=3072, scale_stride=96 B!)
    test_moe_mxfp4(ctx, psos, 1, 129, 2880, 8, 4, false, false, true, false, stats);
    test_moe_mxfp4(ctx, psos, 1, 129, 2880, 8, 4, false, true,  true, false, stats);
    test_moe_mxfp4(ctx, psos, 8, 97,  320,  8, 4, false, false, false, true, stats);
    test_moe_mxfp4(ctx, psos, 8, 97,  192,  8, 4, false, true,  true,  false, stats);
    test_moe_mxfp4(ctx, psos, 16, 129, 2880, 8, 4, true, false, true, false, stats);
    test_moe_mxfp4(ctx, psos, 37, 129, 2880, 8, 4, true, true,  true, false, stats);
    test_moe_mxfp4(ctx, psos, 17, 65,  320,  8, 4, true, false, false, true, stats);
    test_moe_mxfp4(ctx, psos, 24, 63,  96,   4, 2, true, false, true, false, stats); // K%64==32 tail!

    // 3. moe_w4a8_longk (decode + prefill, g=64 at K=2880 & g=128 at K=512)
    test_moe_w4a8_longk(ctx, psos, 1, 129, 2880, 8, 4, 64,  false, false, true,  false, stats);
    test_moe_w4a8_longk(ctx, psos, 1, 129, 2880, 8, 4, 64,  false, true,  false, false, stats);
    test_moe_w4a8_longk(ctx, psos, 8, 97,  512,  8, 4, 128, false, false, true,  true,  stats);
    test_moe_w4a8_longk(ctx, psos, 16, 129, 2880, 8, 4, 64, true,  false, true,  false, stats);
    test_moe_w4a8_longk(ctx, psos, 37, 129, 2880, 8, 4, 64, true,  true,  true,  false, stats);
    test_moe_w4a8_longk(ctx, psos, 17, 97,  512,  8, 4, 128, true, false, false, true,  stats);

    // 4. fc2_scatter_add_bf16 & gpt_oss_swiglu_clamp
    test_fc2_scatter(ctx, psos, 1, 2880, 32, 4, false, stats);
    test_fc2_scatter(ctx, psos, 8, 2880, 32, 4, true,  stats);
    test_fc2_scatter(ctx, psos, 65, 257, 16, 8, true,  stats);
    test_gpt_oss_swiglu(ctx, psos, 1,  2880, false, stats);
    test_gpt_oss_swiglu(ctx, psos, 8,  2880, true,  stats);
    test_gpt_oss_swiglu(ctx, psos, 65, 257,  false, stats);
    test_gpt_oss_swiglu(ctx, psos, 65, 257,  true,  stats);

    // 5. nvfp4_w4a16 (qmv4_nvfp4_bm{1,2,4} + gemm_nvfp4_w4a16_{64x64,128x64} at K=2880, K=96 tail, |x|=1e5!)
    for (const std::string& ep : {"qmv4_nvfp4_bm1", "qmv4_nvfp4_bm2", "qmv4_nvfp4_bm4"}) {
        test_nvfp4_w4a16(ctx, psos, ep, 1,  129, 2880, 1.0f,  false, stats);
        test_nvfp4_w4a16(ctx, psos, ep, 8,  97,  2880, 0.37f, false, stats);
        test_nvfp4_w4a16(ctx, psos, ep, 7,  65,  512,  0.5f,  true,  stats); // |x|=1e5 outlier!
    }
    for (const std::string& ep : {"gemm_nvfp4_w4a16_64x64", "gemm_nvfp4_w4a16_128x64"}) {
        test_nvfp4_w4a16(ctx, psos, ep, 65,  129, 2880, 1.0f,  false, stats);
        test_nvfp4_w4a16(ctx, psos, ep, 129, 129, 2880, 0.37f, true,  stats); // K=2880 + |x|=1e5!
        test_nvfp4_w4a16(ctx, psos, ep, 37,  63,  96,   0.75f, false, stats); // K%64==32 tail + boundary M/N!
        test_nvfp4_w4a16(ctx, psos, ep, 128, 128, 512,  1.25f, false, stats); // fast interior path!
    }

    // 6. sliding_sink_attn (D=64 GPT-OSS GQA=8, D=128 Qwen3, D=256 Qwen4; seq_len in {1, 64, 128, 129, 300})
    const uint32_t seq_lens[5] = {1u, 64u, 128u, 129u, 300u};
    for (const std::string& fmt : {"bf16", "fp8", "4o6"}) {
        for (uint32_t sl : seq_lens) {
            // GPT-OSS D=64, GQA=8 (16Q/2KV), window_size=128, has_sinks=1
            test_sliding_sink_attn(ctx, psos, fmt, false, 2, 16, 2, 64, sl, 128, true, stats);
            test_sliding_sink_attn(ctx, psos, fmt, true,  2, 16, 2, 64, sl, 128, true, stats);
        }
        // Full causal parity (window_size=0, has_sinks=0) across D=64, D=128, D=256
        test_sliding_sink_attn(ctx, psos, fmt, false, 2, 16, 2, 64,  150, 0,   false, stats);
        test_sliding_sink_attn(ctx, psos, fmt, true,  2, 16, 2, 64,  150, 0,   false, stats);
        test_sliding_sink_attn(ctx, psos, fmt, false, 2, 8,  2, 128, 193, 128, true,  stats);
        test_sliding_sink_attn(ctx, psos, fmt, true,  2, 8,  2, 128, 193, 0,   false, stats);
        test_sliding_sink_attn(ctx, psos, fmt, false, 1, 8,  1, 256, 130, 128, true,  stats);
        test_sliding_sink_attn(ctx, psos, fmt, true,  1, 8,  1, 256, 130, 0,   false, stats);
    }

    // 7. Artifact 4 Roofline Hook for moe_mxfp4_decode_bm1
    test_moe_mxfp4_roofline_hook(ctx, psos, stats);
}

} // namespace grain::m2_gate
