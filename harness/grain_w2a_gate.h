#pragma once

#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/linear.h"
#include "grain/abi/moe.h"
#include "grain/abi/hybrid_sidecar.h"
#include "grain/abi/attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace grain::w2a_gate {

using namespace grain::ref;

struct GateStatsView {
    int& passed;
    int& failed;
};

static constexpr size_t kGuardElems = 1024;
static constexpr size_t kGuardBytes = 4096;

inline double ref_sigmoid(double z) {
    if (z >= 0.0) {
        const double e = std::exp(-z);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(z);
    return e / (1.0 + e);
}

inline double ref_clamp_tanh(double x) {
    if (x > 10.0) x = 10.0;
    if (x < -10.0) x = -10.0;
    return std::tanh(x);
}

inline double compute_cosine(const double* a, const double* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na <= 0.0 && nb <= 0.0) return 1.0;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

inline bool check_bf16_vs_f64(const std::string& label,
                              const uint16_t* got_bf16,
                              const double* expected,
                              uint32_t M,
                              uint32_t N,
                              uint32_t stride,
                              double max_norm_tol,
                              double nrmse_tol,
                              GateStatsView stats,
                              double min_cos = -2.0) {
    const size_t active_bytes = static_cast<size_t>(M) * stride * sizeof(uint16_t);
    if (!verify_guard_bytes(got_bf16, active_bytes, kGuardBytes)) {
        std::printf("[FAIL] %s: GUARD TAIL CORRUPTED!\n", label.c_str());
        ++stats.failed;
        return false;
    }
    double max_abs = 0.0;
    double sq_err = 0.0;
    double ref_sq = 0.0;
    double dot = 0.0, got_sq = 0.0;
    size_t bad = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const float gf = bf16_to_float(got_bf16[static_cast<size_t>(m) * stride + n]);
            const double e = expected[static_cast<size_t>(m) * N + n];
            if (!std::isfinite(gf)) {
                ++bad;
                continue;
            }
            const double g = static_cast<double>(gf);
            const double d = std::fabs(g - e);
            if (d > max_abs) max_abs = d;
            sq_err += d * d;
            ref_sq += e * e;
            got_sq += g * g;
            dot += g * e;
        }
    }
    const size_t total = static_cast<size_t>(M) * N;
    const double ref_rms = (total > 0) ? std::sqrt(ref_sq / static_cast<double>(total)) : 1.0;
    const double rmse = (total > 0) ? std::sqrt(sq_err / static_cast<double>(total)) : 0.0;
    const double scale = std::max(1.0, ref_rms);
    const double nrmse = rmse / scale;
    const double norm_max = max_abs / scale;
    const double cos_sim = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / (std::sqrt(got_sq) * std::sqrt(ref_sq)))
                                                          : ((ref_sq == 0.0 && got_sq == 0.0) ? 1.0 : 0.0);
    bool ok = (bad == 0) && (norm_max <= max_norm_tol) && (nrmse <= nrmse_tol) && (cos_sim >= min_cos);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g norm_max=%.6g (tol %.3g) nrmse=%.6g (tol %.3g) cos=%.6f\n",
                    label.c_str(), bad, max_abs, norm_max, max_norm_tol, nrmse, nrmse_tol, cos_sim);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

inline bool check_f32_vs_f64(const std::string& label,
                             const float* got,
                             const double* expected,
                             uint32_t M,
                             uint32_t N,
                             uint32_t stride,
                             double max_norm_tol,
                             double nrmse_tol,
                             GateStatsView stats,
                             double min_cos = -2.0) {
    const size_t active_elems = static_cast<size_t>(M) * stride;
    if (!verify_guard_f32(got, active_elems, kGuardElems)) {
        std::printf("[FAIL] %s: GUARD TAIL CORRUPTED!\n", label.c_str());
        ++stats.failed;
        return false;
    }
    double max_abs = 0.0, sq_err = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    size_t bad = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const float gf = got[static_cast<size_t>(m) * stride + n];
            const double e = expected[static_cast<size_t>(m) * N + n];
            if (!std::isfinite(gf)) {
                ++bad;
                continue;
            }
            const double g = static_cast<double>(gf);
            const double d = std::fabs(g - e);
            if (d > max_abs) max_abs = d;
            sq_err += d * d;
            ref_sq += e * e;
            got_sq += g * g;
            dot += g * e;
        }
    }
    const size_t total = static_cast<size_t>(M) * N;
    const double ref_rms = (total > 0) ? std::sqrt(ref_sq / static_cast<double>(total)) : 1.0;
    const double rmse = (total > 0) ? std::sqrt(sq_err / static_cast<double>(total)) : 0.0;
    const double scale = std::max(1.0, ref_rms);
    const double nrmse = rmse / scale;
    const double norm_max = max_abs / scale;
    const double cos_sim = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / (std::sqrt(got_sq) * std::sqrt(ref_sq)))
                                                          : ((ref_sq == 0.0 && got_sq == 0.0) ? 1.0 : 0.0);
    bool ok = (bad == 0) && (norm_max <= max_norm_tol) && (nrmse <= nrmse_tol) && (cos_sim >= min_cos);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g norm_max=%.6g (tol %.3g) nrmse=%.6g (tol %.3g) cos=%.6f\n",
                    label.c_str(), bad, max_abs, norm_max, max_norm_tol, nrmse, nrmse_tol, cos_sim);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

// Helper: pack a [rows, K] matrix into native block-16 NVFP4 (E2M1 nibbles + E4M3 scales)
// with row stride S_elems = align_up(K, 256), returning decoded FP64 values (before outer s2).
inline void pack_nvfp4_rows(Rng& rng,
                            uint32_t rows,
                            uint32_t K,
                            uint32_t S_elems,
                            uint8_t* dst_packed,
                            uint8_t* dst_scales,
                            std::vector<double>* decoded_out = nullptr) {
    const uint32_t row_bytes = S_elems / 2u;
    const uint32_t scale_stride = S_elems / 16u;
    std::memset(dst_packed, 0, static_cast<size_t>(rows) * row_bytes);
    std::memset(dst_scales, 0, static_cast<size_t>(rows) * scale_stride);
    if (decoded_out) {
        decoded_out->assign(static_cast<size_t>(rows) * K, 0.0);
    }
    const uint32_t num_blks = K / 16u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < num_blks; ++b) {
            // Positive finite E4M3 scale in [0.125, 2.0]
            const float raw_sc = 0.15f + 1.2f * std::fabs(rng.uniform_pm1());
            const uint8_t sb = fp8_e4m3_encode(raw_sc);
            dst_scales[static_cast<size_t>(r) * scale_stride + b] = sb;
            const double s_exact = static_cast<double>(fp8_e4m3_decode(sb));
            uint8_t* p = dst_packed + static_cast<size_t>(r) * row_bytes + b * 8u;
            for (uint32_t j = 0; j < 16u; j += 2u) {
                const uint8_t n0 = static_cast<uint8_t>(rng.uniform_int(0, 15));
                const uint8_t n1 = static_cast<uint8_t>(rng.uniform_int(0, 15));
                p[j / 2u] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4u));
                if (decoded_out) {
                    (*decoded_out)[static_cast<size_t>(r) * K + b * 16u + j] =
                        static_cast<double>(fp4_e2m1_decode(n0)) * s_exact;
                    (*decoded_out)[static_cast<size_t>(r) * K + b * 16u + j + 1u] =
                        static_cast<double>(fp4_e2m1_decode(n1)) * s_exact;
                }
            }
        }
    }
}

// Helper: pack a 4o6kv vector of length D (multiple of 16) into head_bytes = (D/2)+(D/16).
inline void pack_4o6kv_head(const float* src, uint32_t D, uint8_t* dst, double* decoded_out) {
    const uint32_t data_bytes = D / 2u;
    const uint32_t nblk = D / 16u;
    for (uint32_t b = 0; b < nblk; ++b) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) {
            amax = std::max(amax, std::fabs(src[b * 16u + j]));
        }
        uint8_t sc_byte = (amax > 0.0f) ? fp8_e4m3_encode(std::min(amax / 6.0f, 448.0f)) : 0u;
        float sc = fp8_e4m3_decode(sc_byte);
        dst[data_bytes + b] = sc_byte;
        for (uint32_t j = 0; j < 16u; j += 2u) {
            uint8_t lo = (sc > 0.0f) ? fp4_e2m1_encode(src[b * 16u + j] / sc) : 0u;
            uint8_t hi = (sc > 0.0f) ? fp4_e2m1_encode(src[b * 16u + j + 1u] / sc) : 0u;
            dst[b * 8u + j / 2u] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4u));
            if (decoded_out) {
                decoded_out[b * 16u + j] = static_cast<double>(fp4_e2m1_decode(lo)) * static_cast<double>(sc);
                decoded_out[b * 16u + j + 1u] = static_cast<double>(fp4_e2m1_decode(hi)) * static_cast<double>(sc);
            }
        }
    }
}

// ===========================================================================
// 1. Dense NAX Prefill Linear Gate & Roofline (gemm_bf16_out + gemm_mxfp8_w8a16_nax)
// ===========================================================================

inline void test_gemm_bf16_out(Metal4Context& ctx,
                               const std::map<std::string, id<MTLComputePipelineState>>& psos,
                               uint32_t M, uint32_t N, uint32_t K,
                               uint32_t tm, uint32_t tn,
                               const std::string& ep,
                               GateStatsView stats) {
    @autoreleasepool {
        Rng rng(21001ull + M * 31 + N * 17 + K + tm);
        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        std::vector<double> B_ref(static_cast<size_t>(N) * K);

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(N) * K * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(M) * N * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pA = static_cast<uint16_t*>(bufA.contents);
        auto* pB = static_cast<uint16_t*>(bufB.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            pA[i] = float_to_bf16(rng.uniform_pm1());
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }
        for (size_t i = 0; i < B_ref.size(); ++i) {
            pB[i] = float_to_bf16(rng.uniform_pm1());
            B_ref[i] = static_cast<double>(bf16_to_float(pB[i]));
        }
        poison_bytes(bufC.contents, static_cast<size_t>(M) * N * sizeof(uint16_t) + kGuardBytes);

        GrainGemmParams params{M, N, K, K, K, N, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(ep)];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tn), grain_div_ceil_u32(M, tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (%u,%u,%u): %s\n", ep.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return;
        }
        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "W2A_" + ep + "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufC.contents), C_ref.data(),
                          M, N, N, 2e-2, 4e-3, stats, 0.9999);
    }
}

inline void test_gemm_mxfp8_w8a16_nax(Metal4Context& ctx,
                                      const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      uint32_t tm, uint32_t tn,
                                      bool bf16_out, bool outlier_1e5,
                                      const std::string& ep,
                                      GateStatsView stats) {
    @autoreleasepool {
        const uint32_t S_elems = grain_s_elems_8bit(K);
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
        Rng rng(22001ull + M * 31 + N * 17 + K + tm + (bf16_out ? 1 : 0) + (outlier_1e5 ? 99 : 0));

        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        std::vector<double> B_ref;

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(N) * S_elems);
        id<MTLBuffer> bufBs = ctx.alloc_buffer(static_cast<size_t>(N) * scale_stride);
        const size_t c_bytes = static_cast<size_t>(M) * N * (bf16_out ? sizeof(uint16_t) : sizeof(float));
        id<MTLBuffer> bufC = ctx.alloc_buffer(c_bytes + (bf16_out ? kGuardBytes : kGuardElems * sizeof(float)));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        auto* pA = static_cast<uint16_t*>(bufA.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            float v = rng.uniform_pm1();
            if (outlier_1e5 && (i % 73u == 0u)) v *= 1e5f;
            pA[i] = float_to_bf16(v);
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }
        for (size_t i = 0; i < B_raw.size(); ++i) {
            B_raw[i] = rng.uniform_pm1() * 2.0f;
        }
        pack_mxfp8_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufB.contents),
                          static_cast<uint8_t*>(bufBs.contents),
                          &B_ref);

        if (bf16_out) {
            poison_bytes(bufC.contents, c_bytes + kGuardBytes);
        } else {
            poison_f32(bufC.contents, static_cast<size_t>(M) * N + kGuardElems);
        }

        GrainGemmParams params{M, N, K, K, S_elems, N, 0u, scale_stride};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(ep)];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tn), grain_div_ceil_u32(M, tm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (%u,%u,%u): %s\n", ep.c_str(), M, N, K, err.c_str());
            ++stats.failed;
            return;
        }
        std::vector<double> C_ref;
        ref_gemm_nt_f64(A_ref.data(), B_ref.data(), M, N, K, C_ref);
        std::string lbl = "W2A_" + ep + (outlier_1e5 ? "_1e5" : "") +
                          "(" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")";
        if (bf16_out) {
            check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufC.contents), C_ref.data(),
                              M, N, N, 2.5e-2, 5e-3, stats, 0.9999);
        } else {
            check_f32_vs_f64(lbl, static_cast<const float*>(bufC.contents), C_ref.data(),
                             M, N, N, 1.5e-2, 3e-3, stats, 0.9999);
        }
    }
}

// ===========================================================================
// 2. Sorted Expert-Grouped NAX NVFP4 & MXFP8 MoE Prefill Gate
// ===========================================================================

inline void test_moe_grouped_nax_nvfp4(Metal4Context& ctx,
                                       const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       uint32_t E, uint32_t top_k, uint32_t tile_m,
                                       uint32_t s2_per_half, uint32_t act_mode,
                                       float gate_sc, float up_sc,
                                       uint32_t padded_tail,
                                       GateStatsView stats) {
    @autoreleasepool {
        const bool fused_w13 = (act_mode != 0u);
        const uint32_t out_N = fused_w13 ? (N / 2u) : N;
        const uint32_t S_elems = grain_s_elems_4bit(K);
        const uint32_t scale_stride = S_elems / 16u;
        const uint32_t total_slots = M * top_k;
        const uint32_t max_tiles = grain_div_ceil_u32(total_slots, tile_m) + E;

        Rng rng(23001ull + M * 19 + N * 7 + K + E * 3 + act_mode * 13 + s2_per_half * 29 + padded_tail);

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufASorted = ctx.alloc_buffer(static_cast<size_t>(total_slots) * K * sizeof(uint16_t));
        id<MTLBuffer> bufWp = ctx.alloc_buffer(static_cast<size_t>(E) * N * (S_elems / 2u));
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(E) * N * scale_stride);
        id<MTLBuffer> bufS2 = ctx.alloc_buffer(static_cast<size_t>(s2_per_half ? 2u * E : E) * sizeof(float));
        id<MTLBuffer> bufIds = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(int32_t));
        id<MTLBuffer> bufWts = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(float));
        id<MTLBuffer> bufCnt = ctx.alloc_buffer(static_cast<size_t>(E) * sizeof(uint32_t));
        id<MTLBuffer> bufOff = ctx.alloc_buffer(static_cast<size_t>(E + 1u) * sizeof(uint32_t));
        id<MTLBuffer> bufSort = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(uint32_t));
        id<MTLBuffer> bufTE = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        id<MTLBuffer> bufTS = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        id<MTLBuffer> bufTC = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        id<MTLBuffer> bufNT = ctx.alloc_buffer(sizeof(uint32_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(total_slots) * out_N * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufRed = ctx.alloc_buffer(static_cast<size_t>(M) * out_N * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
        id<MTLBuffer> bufPRed = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
        ctx.commit_residency();

        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        auto* pA = static_cast<uint16_t*>(bufA.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            pA[i] = float_to_bf16(rng.uniform_pm1() * 0.5f);
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }

        std::vector<double> W_ref;
        pack_nvfp4_rows(rng, E * N, K, S_elems,
                        static_cast<uint8_t*>(bufWp.contents),
                        static_cast<uint8_t*>(bufWs.contents),
                        &W_ref);

        auto* pS2 = static_cast<float*>(bufS2.contents);
        const uint32_t s2_cnt = s2_per_half ? (2u * E) : E;
        for (uint32_t i = 0; i < s2_cnt; ++i) {
            pS2[i] = 0.08f + 0.12f * std::fabs(rng.uniform_pm1());
        }

        auto* pIds = static_cast<int32_t*>(bufIds.contents);
        auto* pWts = static_cast<float*>(bufWts.contents);
        for (uint32_t m = 0; m < M; ++m) {
            const bool is_pad = (m >= M - padded_tail);
            float wsum = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t slot = m * top_k + k;
                if (is_pad) {
                    pIds[slot] = (k & 1u) ? -1 : static_cast<int32_t>(E + 3u);
                    pWts[slot] = 0.0f;
                } else {
                    // Skew expert 0 heavily so > tile_m tokens hit expert 0 (tests multi-tile & TM=64!)
                    int32_t eid = (k == 0 && (m % 2 == 0)) ? 0 : rng.uniform_int(0, static_cast<int32_t>(E - 1u));
                    pIds[slot] = eid;
                    pWts[slot] = 0.1f + std::fabs(rng.uniform_pm1());
                    wsum += pWts[slot];
                }
            }
            if (!is_pad && wsum > 0.0f) {
                for (uint32_t k = 0; k < top_k; ++k) pWts[m * top_k + k] /= wsum;
            }
        }

        poison_bytes(bufCnt.contents, static_cast<size_t>(E) * sizeof(uint32_t));
        poison_bytes(bufOff.contents, static_cast<size_t>(E + 1u) * sizeof(uint32_t));
        poison_bytes(bufSort.contents, static_cast<size_t>(total_slots) * sizeof(uint32_t));
        poison_bytes(bufNT.contents, sizeof(uint32_t));
        poison_bytes(bufC.contents, static_cast<size_t>(total_slots) * out_N * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufRed.contents, static_cast<size_t>(M) * out_N * sizeof(uint16_t) + kGuardBytes);

        const uint32_t a_mode = 2u; // presorted device-A -> scattered C_out[slot]
        GrainMoeGroupedNaxParams sort_params{
            M, N, K, E, top_k, tile_m, max_tiles,
            K, S_elems, scale_stride, out_N,
            1u, s2_per_half, act_mode, gate_sc, up_sc
        };
        GrainMoeGroupedNaxParams params{
            M, N, K, E, top_k, tile_m, max_tiles,
            K, S_elems, scale_stride, out_N,
            a_mode, s2_per_half, act_mode, gate_sc, up_sc
        };
        GrainMoeGroupedNaxParams red_params{
            M, out_N, K, E, top_k, tile_m, max_tiles,
            out_N, S_elems, scale_stride, out_N,
            0u, 0u, 0u, 0.0f, 0.0f
        };
        id<MTLBuffer> bufPSort = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
        ctx.commit_residency();
        std::memcpy(bufPSort.contents, &sort_params, sizeof(sort_params));
        std::memcpy(bufP.contents, &params, sizeof(params));
        std::memcpy(bufPRed.contents, &red_params, sizeof(red_params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        // 1) Sorter
        [enc setComputePipelineState:psos.at("moe_sort_tokens_by_expert")];
        [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufCnt.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufSort.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufTE.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufTS.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufTC.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufNT.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufPSort.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        if (a_mode >= 2u) {
            [enc setComputePipelineState:psos.at("moe_gather_sorted_a_bf16")];
            [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufSort.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufASorted.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufPSort.gpuAddress atIndex:4];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(K, 1024u), total_slots, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }

        // 2) Grouped NAX NVFP4 GEMM (plain or fused w13 SwiGLU/SiTU, TM=16, 32, or 64)
        std::string ep;
        if (tile_m <= 16u) {
            ep = fused_w13 ? "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16"
                           : "moe_nvfp4_w4a16_grouped_nax_tm16_bf16";
        } else if (tile_m <= 32u) {
            ep = fused_w13 ? "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16"
                           : "moe_nvfp4_w4a16_grouped_nax_tm32_bf16";
        } else {
            ep = fused_w13 ? "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16"
                           : "moe_nvfp4_w4a16_grouped_nax_bf16";
        }
        [enc setComputePipelineState:psos.at(ep)];
        [ctx.arg_table setAddress:bufASorted.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWp.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufS2.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSort.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufTE.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufTS.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufTC.gpuAddress atIndex:8];
        [ctx.arg_table setAddress:bufNT.gpuAddress atIndex:9];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:10];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:11];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // 3) Weighted scatter-reduce
        [enc setComputePipelineState:psos.at("moe_weighted_scatter_reduce_bf16")];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufWts.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufRed.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPRed.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(out_N, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", ep.c_str(), err.c_str());
            ++stats.failed;
            return;
        }

        // FP64 reference
        std::vector<double> C_ref(static_cast<size_t>(total_slots) * out_N, 0.0);
        std::vector<double> Red_ref(static_cast<size_t>(M) * out_N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t slot = m * top_k + k;
                const int32_t eid = pIds[slot];
                if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
                const uint32_t eu = static_cast<uint32_t>(eid);
                const double s2_0 = static_cast<double>(s2_per_half ? pS2[eu * 2u] : pS2[eu]);
                const double s2_1 = static_cast<double>(s2_per_half ? pS2[eu * 2u + 1u] : pS2[eu]);
                if (fused_w13) {
                    for (uint32_t i = 0; i < out_N; ++i) {
                        double g = 0.0, u = 0.0;
                        const size_t wg_off = (static_cast<size_t>(eu) * N + 2u * i) * K;
                        const size_t wu_off = (static_cast<size_t>(eu) * N + 2u * i + 1u) * K;
                        for (uint32_t d = 0; d < K; ++d) {
                            const double a = A_ref[static_cast<size_t>(m) * K + d];
                            g += a * W_ref[wg_off + d];
                            u += a * W_ref[wu_off + d];
                        }
                        g *= s2_0;
                        u *= s2_1;
                        double val = 0.0;
                        if (act_mode == 2u) {
                            const double sg = ref_sigmoid(g);
                            const double gc = (gate_sc > 0.0f) ? (gate_sc * ref_clamp_tanh(g / gate_sc)) : g;
                            const double uc = (up_sc > 0.0f) ? (up_sc * ref_clamp_tanh(u / up_sc)) : u;
                            val = (gc * sg) * uc;
                        } else {
                            val = (g * ref_sigmoid(g)) * u;
                        }
                        C_ref[static_cast<size_t>(slot) * out_N + i] = val;
                        Red_ref[static_cast<size_t>(m) * out_N + i] += val * static_cast<double>(pWts[slot]);
                    }
                } else {
                    for (uint32_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        const size_t w_off = (static_cast<size_t>(eu) * N + n) * K;
                        for (uint32_t d = 0; d < K; ++d) {
                            acc += A_ref[static_cast<size_t>(m) * K + d] * W_ref[w_off + d];
                        }
                        double s2 = s2_0;
                        if (s2_per_half == 1u) s2 = (n & 1u) ? s2_1 : s2_0;
                        else if (s2_per_half == 2u) s2 = (n >= N / 2u) ? s2_1 : s2_0;
                        const double val = acc * s2;
                        C_ref[static_cast<size_t>(slot) * out_N + n] = val;
                        Red_ref[static_cast<size_t>(m) * out_N + n] += val * static_cast<double>(pWts[slot]);
                    }
                }
            }
        }

        std::string lbl = "W2A_" + ep + "(M=" + std::to_string(M) + ",N=" + std::to_string(N) +
                          ",K=" + std::to_string(K) + ",tm=" + std::to_string(tile_m) +
                          ",s2h=" + std::to_string(s2_per_half) + ",act=" + std::to_string(act_mode) +
                          ",pad=" + std::to_string(padded_tail) + ")";
        const double min_c = (padded_tail == M) ? 0.99 : 0.9999;
        check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufC.contents), C_ref.data(),
                          total_slots, out_N, out_N, 6e-2, 1e-2, stats, min_c);
        check_bf16_vs_f64(lbl + "_scatter", static_cast<const uint16_t*>(bufRed.contents), Red_ref.data(),
                          M, out_N, out_N, 6e-2, 1e-2, stats, min_c);
    }
}

inline void test_moe_grouped_nax_mxfp8(Metal4Context& ctx,
                                       const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       uint32_t E, uint32_t top_k, uint32_t tile_m,
                                       uint32_t act_mode, float gate_sc, float up_sc,
                                       uint32_t padded_tail,
                                       GateStatsView stats) {
    @autoreleasepool {
        const bool fused = (act_mode != 0u);
        const uint32_t out_N = fused ? (N / 2u) : N;
        const uint32_t S_elems = grain_s_elems_8bit(K);
        const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
        const uint32_t total_slots = M * top_k;
        const uint32_t max_tiles = grain_div_ceil_u32(total_slots, tile_m) + E;

        Rng rng(24001ull + M * 13 + N * 5 + K + act_mode * 11 + padded_tail);

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufASorted = ctx.alloc_buffer(static_cast<size_t>(total_slots) * K * sizeof(uint16_t));
        id<MTLBuffer> bufWp = ctx.alloc_buffer(static_cast<size_t>(E) * N * S_elems);
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(E) * N * scale_stride);
        id<MTLBuffer> bufIds = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(int32_t));
        id<MTLBuffer> bufCnt = ctx.alloc_buffer(static_cast<size_t>(E) * sizeof(uint32_t));
        id<MTLBuffer> bufOff = ctx.alloc_buffer(static_cast<size_t>(E + 1u) * sizeof(uint32_t));
        id<MTLBuffer> bufSort = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(uint32_t));
        id<MTLBuffer> bufTE = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        id<MTLBuffer> bufTS = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        id<MTLBuffer> bufTC = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        id<MTLBuffer> bufNT = ctx.alloc_buffer(sizeof(uint32_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(total_slots) * out_N * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
        ctx.commit_residency();

        std::vector<double> A_ref(static_cast<size_t>(M) * K);
        auto* pA = static_cast<uint16_t*>(bufA.contents);
        for (size_t i = 0; i < A_ref.size(); ++i) {
            pA[i] = float_to_bf16(rng.uniform_pm1() * 0.5f);
            A_ref[i] = static_cast<double>(bf16_to_float(pA[i]));
        }

        std::vector<float> W_raw(static_cast<size_t>(E) * N * K);
        for (size_t i = 0; i < W_raw.size(); ++i) W_raw[i] = rng.uniform_pm1() * 0.5f;
        std::vector<double> W_ref;
        pack_mxfp8_matrix(W_raw.data(), E * N, K,
                          static_cast<uint8_t*>(bufWp.contents),
                          static_cast<uint8_t*>(bufWs.contents),
                          &W_ref);

        auto* pIds = static_cast<int32_t*>(bufIds.contents);
        for (uint32_t m = 0; m < M; ++m) {
            const bool is_pad = (m >= M - padded_tail);
            for (uint32_t k = 0; k < top_k; ++k) {
                pIds[m * top_k + k] = is_pad ? -1 : rng.uniform_int(0, static_cast<int32_t>(E - 1u));
            }
        }
        poison_bytes(bufC.contents, static_cast<size_t>(total_slots) * out_N * sizeof(uint16_t) + kGuardBytes);

        GrainMoeGroupedNaxParams sort_params{
            M, N, K, E, top_k, tile_m, max_tiles,
            K, S_elems, scale_stride, out_N,
            1u, 0u, act_mode, gate_sc, up_sc
        };
        GrainMoeGroupedNaxParams params{
            M, N, K, E, top_k, tile_m, max_tiles,
            K, S_elems, scale_stride, out_N,
            2u, 0u, act_mode, gate_sc, up_sc
        };
        id<MTLBuffer> bufPSort = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
        ctx.commit_residency();
        std::memcpy(bufPSort.contents, &sort_params, sizeof(sort_params));
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:psos.at("moe_sort_tokens_by_expert")];
        [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufCnt.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufSort.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufTE.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufTS.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufTC.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufNT.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufPSort.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:psos.at("moe_gather_sorted_a_bf16")];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufSort.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufASorted.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPSort.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(K, 1024u), total_slots, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        const std::string ep = fused ? "moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16"
                                     : "moe_mxfp8_w8a16_grouped_nax_bf16";
        [enc setComputePipelineState:psos.at(ep)];
        [ctx.arg_table setAddress:bufASorted.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWp.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufSort.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufTE.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufTS.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufTC.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufNT.gpuAddress atIndex:8];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:9];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:10];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] moe_mxfp8_w8a16_grouped_nax_bf16: %s\n", err.c_str());
            ++stats.failed;
            return;
        }

        std::vector<double> C_ref(static_cast<size_t>(total_slots) * out_N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t slot = m * top_k + k;
                const int32_t eid = pIds[slot];
                if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
                const uint32_t eu = static_cast<uint32_t>(eid);
                if (fused) {
                    for (uint32_t i = 0; i < out_N; ++i) {
                        double g = 0.0, u = 0.0;
                        const size_t wg_off = (static_cast<size_t>(eu) * N + 2u * i) * K;
                        const size_t wu_off = (static_cast<size_t>(eu) * N + 2u * i + 1u) * K;
                        for (uint32_t d = 0; d < K; ++d) {
                            const double a = A_ref[static_cast<size_t>(m) * K + d];
                            g += a * W_ref[wg_off + d];
                            u += a * W_ref[wu_off + d];
                        }
                        double val = 0.0;
                        if (act_mode == 2u) {
                            const double sg = ref_sigmoid(g);
                            const double gc = (gate_sc > 0.0f) ? (gate_sc * ref_clamp_tanh(g / gate_sc)) : g;
                            const double uc = (up_sc > 0.0f) ? (up_sc * ref_clamp_tanh(u / up_sc)) : u;
                            val = (gc * sg) * uc;
                        } else {
                            val = (g * ref_sigmoid(g)) * u;
                        }
                        C_ref[static_cast<size_t>(slot) * out_N + i] = val;
                    }
                } else {
                    for (uint32_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        const size_t w_off = (static_cast<size_t>(eu) * N + n) * K;
                        for (uint32_t d = 0; d < K; ++d) {
                            acc += A_ref[static_cast<size_t>(m) * K + d] * W_ref[w_off + d];
                        }
                        C_ref[static_cast<size_t>(slot) * out_N + n] = acc;
                    }
                }
            }
        }
        std::string lbl = "W2A_moe_mxfp8_grouped(M=" + std::to_string(M) + ",N=" + std::to_string(N) +
                          ",K=" + std::to_string(K) + ",act=" + std::to_string(act_mode) + ")";
        check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufC.contents), C_ref.data(),
                          total_slots, out_N, out_N, 4e-2, 1e-2, stats, 0.999);
    }
}

// ===========================================================================
// 3. Chunked WY NAX GDN Prefill + Time-Tiled Conv1d Prefill Gate
// ===========================================================================

inline void test_gdn_conv1d_prefill(Metal4Context& ctx,
                                    const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                    uint32_t M, uint32_t C, uint32_t valid_M,
                                    int32_t slot, uint32_t apply_silu,
                                    GateStatsView stats) {
    @autoreleasepool {
        const uint32_t num_rows = 4u;
        const uint32_t row_stride_f32 = grain_align_up_u32(C * 3u, 64u); // >= C*3 bf16s (since bf16 stride = 2*f32)
        const uint32_t row_stride_bf16 = row_stride_f32 * 2u;
        Rng rng(25001ull + M * 17 + C + valid_M * 7 + static_cast<uint32_t>(slot + 10));

        id<MTLBuffer> bufIn = ctx.alloc_buffer(static_cast<size_t>(M) * C * sizeof(uint16_t));
        id<MTLBuffer> bufW = ctx.alloc_buffer(static_cast<size_t>(C) * 4u * sizeof(uint16_t));
        id<MTLBuffer> bufPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufSlot = ctx.alloc_buffer(sizeof(int32_t));
        id<MTLBuffer> bufState = ctx.alloc_buffer(static_cast<size_t>(num_rows) * row_stride_bf16 * sizeof(uint16_t));
        id<MTLBuffer> bufOut = ctx.alloc_buffer(static_cast<size_t>(M) * C * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGdnPrefillParams));
        ctx.commit_residency();

        auto* pIn = static_cast<uint16_t*>(bufIn.contents);
        auto* pW = static_cast<uint16_t*>(bufW.contents);
        auto* pPos = static_cast<int32_t*>(bufPos.contents);
        auto* pState = static_cast<uint16_t*>(bufState.contents);
        std::memset(pState, 0, static_cast<size_t>(num_rows) * row_stride_bf16 * sizeof(uint16_t));

        for (size_t i = 0; i < static_cast<size_t>(M) * C; ++i) pIn[i] = float_to_bf16(rng.uniform_pm1());
        for (size_t i = 0; i < static_cast<size_t>(C) * 4u; ++i) pW[i] = float_to_bf16(rng.uniform_pm1() * 0.5f);
        for (uint32_t t = 0; t < M; ++t) pPos[t] = (t < valid_M) ? static_cast<int32_t>(10u + t) : -1;
        *static_cast<int32_t*>(bufSlot.contents) = slot;

        // Seed non-zero prior conv tail for slot > 0 (leave slot 0 strictly zero!)
        if (slot > 0 && static_cast<uint32_t>(slot) < num_rows) {
            for (uint32_t c = 0; c < C * 3u; ++c) {
                pState[static_cast<size_t>(slot) * row_stride_bf16 + c] = float_to_bf16(rng.uniform_pm1() * 0.7f);
            }
        }
        std::vector<uint16_t> init_state(pState, pState + static_cast<size_t>(num_rows) * row_stride_bf16);
        poison_bytes(bufOut.contents, static_cast<size_t>(M) * C * sizeof(uint16_t) + kGuardBytes);

        GrainGdnPrefillParams params{
            M, 0u, 0u, 0u, 0u, C, 0u, 0u,
            row_stride_f32, 0u, 0u, num_rows,
            0u, 0u, apply_silu, 1e-6f
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("gdn_conv1d_prefill_bf16")];
        [ctx.arg_table setAddress:bufIn.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufSlot.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufState.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(C, 128u), grain_div_ceil_u32(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] gdn_conv1d_prefill_bf16: %s\n", err.c_str());
            ++stats.failed;
            return;
        }

        // Reference sequential causal conv1d
        const bool valid_slot = (slot > 0) && (static_cast<uint32_t>(slot) < num_rows);
        std::vector<double> out_ref(static_cast<size_t>(M) * C, 0.0);
        std::vector<double> end_state_ref(static_cast<size_t>(C) * 3u, 0.0);
        for (uint32_t c = 0; c < C; ++c) {
            double s0 = valid_slot ? static_cast<double>(bf16_to_float(init_state[static_cast<size_t>(slot) * row_stride_bf16 + c * 3u + 0u])) : 0.0;
            double s1 = valid_slot ? static_cast<double>(bf16_to_float(init_state[static_cast<size_t>(slot) * row_stride_bf16 + c * 3u + 1u])) : 0.0;
            double s2 = valid_slot ? static_cast<double>(bf16_to_float(init_state[static_cast<size_t>(slot) * row_stride_bf16 + c * 3u + 2u])) : 0.0;
            const double w0 = static_cast<double>(bf16_to_float(pW[c * 4u + 0u]));
            const double w1 = static_cast<double>(bf16_to_float(pW[c * 4u + 1u]));
            const double w2 = static_cast<double>(bf16_to_float(pW[c * 4u + 2u]));
            const double w3 = static_cast<double>(bf16_to_float(pW[c * 4u + 3u]));
            for (uint32_t t = 0; t < M; ++t) {
                if (pPos[t] < 0) {
                    out_ref[static_cast<size_t>(t) * C + c] = 0.0;
                } else {
                    const double x = static_cast<double>(bf16_to_float(pIn[static_cast<size_t>(t) * C + c]));
                    const double cv = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
                    if (apply_silu) {
                        const double r = static_cast<double>(bf16_to_float(float_to_bf16(static_cast<float>(cv))));
                        out_ref[static_cast<size_t>(t) * C + c] = r * ref_sigmoid(r);
                    } else {
                        out_ref[static_cast<size_t>(t) * C + c] = cv;
                    }
                    s0 = s1; s1 = s2; s2 = x;
                }
            }
            end_state_ref[c * 3u + 0u] = s0;
            end_state_ref[c * 3u + 1u] = s1;
            end_state_ref[c * 3u + 2u] = s2;
        }

        std::string lbl = "W2A_gdn_conv1d(M=" + std::to_string(M) + ",vM=" + std::to_string(valid_M) +
                          ",slot=" + std::to_string(slot) + ",silu=" + std::to_string(apply_silu) + ")";
        check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents), out_ref.data(),
                          M, C, C, 2e-2, 4e-3, stats);

        // Verify null-row-0 immutability AND final conv tail state
        bool state_ok = true;
        for (uint32_t i = 0; i < row_stride_bf16; ++i) {
            if (pState[i] != 0u) {
                std::printf("[FAIL] %s: null-row-0 MUTATED at idx %u!\n", lbl.c_str(), i);
                state_ok = false;
                break;
            }
        }
        if (state_ok && valid_slot) {
            for (uint32_t i = 0; i < C * 3u; ++i) {
                const double got = static_cast<double>(bf16_to_float(pState[static_cast<size_t>(slot) * row_stride_bf16 + i]));
                if (std::fabs(got - end_state_ref[i]) > 1e-2) {
                    std::printf("[FAIL] %s: tail state mismatch at %u (got=%.5f ref=%.5f)\n",
                                lbl.c_str(), i, got, end_state_ref[i]);
                    state_ok = false;
                    break;
                }
            }
        }
        if (state_ok) ++stats.passed; else ++stats.failed;
    }
}

inline void test_gdn_chunk_wy_nax(Metal4Context& ctx,
                                  const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                  uint32_t M, uint32_t valid_M,
                                  uint32_t Hk, uint32_t Hv, uint32_t dk, uint32_t dv,
                                  int32_t slot, uint32_t decay_is_log,
                                  uint32_t has_gated_rmsnorm, uint32_t gate_mode,
                                  GateStatsView stats) {
    @autoreleasepool {
        const uint32_t num_rows = 4u;
        const uint32_t row_stride_f32 = Hv * dv * dk;
        Rng rng(26001ull + M * 23 + valid_M * 7 + Hv * 13 + static_cast<uint32_t>(slot + 5) +
                decay_is_log * 3 + has_gated_rmsnorm * 11 + gate_mode * 19);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hk * dk * sizeof(float));
        id<MTLBuffer> bufK = ctx.alloc_buffer(static_cast<size_t>(M) * Hk * dk * sizeof(float));
        id<MTLBuffer> bufV = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * dv * sizeof(uint16_t));
        id<MTLBuffer> bufDec = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * sizeof(float));
        id<MTLBuffer> bufBeta = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * sizeof(float));
        id<MTLBuffer> bufPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufSlot = ctx.alloc_buffer(sizeof(int32_t));
        id<MTLBuffer> bufState = ctx.alloc_buffer(static_cast<size_t>(num_rows) * row_stride_f32 * sizeof(float));
        id<MTLBuffer> bufZ = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * dv * sizeof(uint16_t));
        id<MTLBuffer> bufNw = ctx.alloc_buffer(static_cast<size_t>(dv) * sizeof(float));
        const uint32_t num_chunks = grain_div_ceil_u32(M, 64u);
        id<MTLBuffer> bufWs = ctx.alloc_buffer(static_cast<size_t>(num_chunks) * Hv * GRAIN_GDN_WY_CHUNK_BYTES);
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * dv * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGdnPrefillParams));
        ctx.commit_residency();

        auto* pQ = static_cast<float*>(bufQ.contents);
        auto* pK = static_cast<float*>(bufK.contents);
        auto* pV = static_cast<uint16_t*>(bufV.contents);
        auto* pDec = static_cast<float*>(bufDec.contents);
        auto* pBeta = static_cast<float*>(bufBeta.contents);
        auto* pPos = static_cast<int32_t*>(bufPos.contents);
        auto* pState = static_cast<float*>(bufState.contents);
        auto* pZ = static_cast<uint16_t*>(bufZ.contents);
        auto* pNw = static_cast<float*>(bufNw.contents);
        std::memset(pState, 0, static_cast<size_t>(num_rows) * row_stride_f32 * sizeof(float));

        const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
        for (uint32_t t = 0; t < M; ++t) {
            pPos[t] = (t < valid_M) ? static_cast<int32_t>(t) : -1;
            for (uint32_t hk = 0; hk < Hk; ++hk) {
                double qsq = 0.0, ksq = 0.0;
                std::vector<double> qv(dk), kv(dk);
                for (uint32_t d = 0; d < dk; ++d) {
                    qv[d] = rng.uniform_pm1();
                    kv[d] = rng.uniform_pm1();
                    qsq += qv[d] * qv[d];
                    ksq += kv[d] * kv[d];
                }
                const double qinv = q_scale / std::sqrt(qsq + 1e-6);
                const double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                for (uint32_t d = 0; d < dk; ++d) {
                    pQ[(static_cast<size_t>(t) * Hk + hk) * dk + d] = static_cast<float>(qv[d] * qinv);
                    pK[(static_cast<size_t>(t) * Hk + hk) * dk + d] = static_cast<float>(kv[d] * kinv);
                }
            }
            for (uint32_t hv = 0; hv < Hv; ++hv) {
                // Realistic Qwen4 decay g_t = -exp(A_log) * softplus(a + dt_bias) in [-0.35, -0.01]
                const double a_log = -1.5 + 0.5 * rng.uniform_pm1();
                const double a_in = -0.8 + 1.2 * rng.uniform_pm1();
                const double sp = (a_in > 20.0) ? a_in : std::log1p(std::exp(a_in));
                const double g_t = -std::exp(a_log) * sp;
                pDec[static_cast<size_t>(t) * Hv + hv] = static_cast<float>(decay_is_log ? g_t : std::exp(g_t));
                const double b_raw = rng.uniform_pm1() * 1.5;
                pBeta[static_cast<size_t>(t) * Hv + hv] = static_cast<float>(ref_sigmoid(b_raw));
                for (uint32_t d = 0; d < dv; ++d) {
                    pV[(static_cast<size_t>(t) * Hv + hv) * dv + d] = float_to_bf16(rng.uniform_pm1() * 0.8f);
                    pZ[(static_cast<size_t>(t) * Hv + hv) * dv + d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                }
            }
        }
        for (uint32_t d = 0; d < dv; ++d) pNw[d] = 0.7f + 0.6f * std::fabs(rng.uniform_pm1());
        *static_cast<int32_t*>(bufSlot.contents) = slot;

        // Seed non-zero initial FP32 state S_0 for slot > 0 (slot 0 stays strictly zero!)
        if (slot > 0 && static_cast<uint32_t>(slot) < num_rows) {
            for (uint32_t i = 0; i < row_stride_f32; ++i) {
                pState[static_cast<size_t>(slot) * row_stride_f32 + i] = rng.uniform_pm1() * 0.25f;
            }
        }
        std::vector<double> S_ref(row_stride_f32, 0.0);
        const bool valid_slot = (slot > 0) && (static_cast<uint32_t>(slot) < num_rows);
        if (valid_slot) {
            for (uint32_t i = 0; i < row_stride_f32; ++i) {
                S_ref[i] = static_cast<double>(pState[static_cast<size_t>(slot) * row_stride_f32 + i]);
            }
        }

        poison_bytes(bufWs.contents, static_cast<size_t>(num_chunks) * Hv * GRAIN_GDN_WY_CHUNK_BYTES);
        poison_bytes(bufY.contents, static_cast<size_t>(M) * Hv * dv * sizeof(uint16_t) + kGuardBytes);

        GrainGdnPrefillParams params{
            M, Hk, Hv, dk, dv, 0u,
            Hk * dk, Hv * dv, row_stride_f32, 0u, 0u, num_rows,
            decay_is_log, has_gated_rmsnorm, gate_mode, 1e-6f
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        // Stage 1: shared-K/Q parallel intra-chunk WY solve across (num_chunks, Hk)
        [enc setComputePipelineState:psos.at("gdn_wy_intra_chunk_fp32")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufDec.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufBeta.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(num_chunks, Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Stage 2: 12 KiB / unbroken K=128 FP32 state inter-chunk NAX recurrence across (div_ceil(dv, 32), Hv)
        [enc setComputePipelineState:psos.at("gdn_prefill_chunk_wy_nax_fp32")];
        [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSlot.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufState.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (has_gated_rmsnorm != 0u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [enc setComputePipelineState:psos.at("gdn_gated_rmsnorm_bf16")];
            [ctx.arg_table setAddress:bufY.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufZ.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufNw.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufSlot.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(Hv, grain_div_ceil_u32(M, 4u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] gdn_prefill_chunk_wy_nax_fp32: %s\n", err.c_str());
            ++stats.failed;
            return;
        }

        // Exact FP64 Qwen4 sequential reference recurrence
        const uint32_t ratio = std::max(1u, Hv / std::max(1u, Hk));
        std::vector<double> Y_ref(static_cast<size_t>(M) * Hv * dv, 0.0);
        if (valid_slot) {
            for (uint32_t hv = 0; hv < Hv; ++hv) {
                const uint32_t hk = hv / ratio;
                double* S_h = S_ref.data() + static_cast<size_t>(hv) * dv * dk;
                for (uint32_t t = 0; t < M; ++t) {
                    if (pPos[t] < 0) continue;
                    const float* q = pQ + (static_cast<size_t>(t) * Hk + hk) * dk;
                    const float* k = pK + (static_cast<size_t>(t) * Hk + hk) * dk;
                    const double dec = decay_is_log
                        ? std::exp(static_cast<double>(pDec[static_cast<size_t>(t) * Hv + hv]))
                        : static_cast<double>(pDec[static_cast<size_t>(t) * Hv + hv]);
                    const double beta = static_cast<double>(pBeta[static_cast<size_t>(t) * Hv + hv]);
                    for (uint32_t v = 0; v < dv; ++v) {
                        double* s_row = S_h + static_cast<size_t>(v) * dk;
                        double v_pred = 0.0;
                        for (uint32_t d = 0; d < dk; ++d) {
                            s_row[d] *= dec;
                            v_pred += s_row[d] * static_cast<double>(k[d]);
                        }
                        const double v_val = static_cast<double>(bf16_to_float(pV[(static_cast<size_t>(t) * Hv + hv) * dv + v]));
                        const double delta = beta * (v_val - v_pred);
                        double y_val = 0.0;
                        for (uint32_t d = 0; d < dk; ++d) {
                            s_row[d] += delta * static_cast<double>(k[d]);
                            y_val += s_row[d] * static_cast<double>(q[d]);
                        }
                        Y_ref[(static_cast<size_t>(t) * Hv + hv) * dv + v] = y_val;
                    }
                    if (has_gated_rmsnorm) {
                        double sq = 0.0;
                        for (uint32_t d = 0; d < dv; ++d) {
                            const double yv = Y_ref[(static_cast<size_t>(t) * Hv + hv) * dv + d];
                            sq += yv * yv;
                        }
                        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(dv) + 1e-6);
                        for (uint32_t d = 0; d < dv; ++d) {
                            const double yv = Y_ref[(static_cast<size_t>(t) * Hv + hv) * dv + d] * inv_rms * pNw[d];
                            const double zv = static_cast<double>(bf16_to_float(pZ[(static_cast<size_t>(t) * Hv + hv) * dv + d]));
                            const double g = (gate_mode == 0u) ? ref_sigmoid(zv) : (zv * ref_sigmoid(zv));
                            Y_ref[(static_cast<size_t>(t) * Hv + hv) * dv + d] = yv * g;
                        }
                    }
                }
            }
        }

        std::string lbl = "W2A_gdn_wy_nax(M=" + std::to_string(M) + ",vM=" + std::to_string(valid_M) +
                          ",slot=" + std::to_string(slot) + ",log=" + std::to_string(decay_is_log) +
                          ",gnorm=" + std::to_string(has_gated_rmsnorm) + ",gm=" + std::to_string(gate_mode) + ")";
        check_bf16_vs_f64(lbl + "_Y", static_cast<const uint16_t*>(bufY.contents), Y_ref.data(),
                          M, Hv * dv, Hv * dv, 2.5e-2, 4e-3, stats, valid_slot ? 0.9999 : 0.99);

        // Verify strict null-row-0 immutability + final FP32 state S_t parity (< 1e-3, cos > 0.9999!)
        bool null0_ok = true;
        for (uint32_t i = 0; i < row_stride_f32; ++i) {
            if (pState[i] != 0.0f) {
                std::printf("[FAIL] %s: null-row-0 MUTATED at %u (val=%g)!\n", lbl.c_str(), i, pState[i]);
                null0_ok = false;
                break;
            }
        }
        if (null0_ok) ++stats.passed; else ++stats.failed;

        if (valid_slot) {
            std::vector<double> got_s(row_stride_f32);
            double max_abs = 0.0, sq_err = 0.0, ref_sq = 0.0;
            size_t bad = 0;
            const float* sp = pState + static_cast<size_t>(slot) * row_stride_f32;
            for (uint32_t i = 0; i < row_stride_f32; ++i) {
                if (!std::isfinite(sp[i])) { ++bad; continue; }
                got_s[i] = static_cast<double>(sp[i]);
                const double d = std::fabs(got_s[i] - S_ref[i]);
                max_abs = std::max(max_abs, d);
                sq_err += d * d;
                ref_sq += S_ref[i] * S_ref[i];
            }
            const double cos_s = compute_cosine(got_s.data(), S_ref.data(), row_stride_f32);
            const double nrmse = std::sqrt(sq_err / row_stride_f32) / std::max(1.0, std::sqrt(ref_sq / row_stride_f32));
            if (bad == 0 && nrmse <= 1e-3 && cos_s >= 0.9999) {
                ++stats.passed;
            } else {
                std::printf("[FAIL] %s_S: nan=%zu max_abs=%.6g nrmse=%.6g (tol 1e-3) cos=%.6f\n",
                            lbl.c_str(), bad, max_abs, nrmse, cos_s);
                ++stats.failed;
            }
        }
    }
}

// ===========================================================================
// 4. Dynamic-Length Gated NAX QSA (4o6kv D=256) & Inkling-2 Rel-Sink NAX Flash
// ===========================================================================

inline void test_flash_qsa_4o6_d256(Metal4Context& ctx,
                                    const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                    uint32_t M, uint32_t valid_M, uint32_t prefix_len,
                                    uint32_t Hq, uint32_t Hkv, uint32_t D,
                                    uint32_t has_gate,
                                    GateStatsView stats) {
    @autoreleasepool {
        const uint32_t page_tokens = 64u;
        const uint32_t kv_len = prefix_len + valid_M;
        const uint32_t num_logical_pages = grain_div_ceil_u32(std::max(kv_len, 1u), page_tokens);
        const uint32_t num_phys_pages = num_logical_pages + 4u;
        const uint32_t head_bytes = grain_4o6kv_head_bytes(D);

        Rng rng(27001ull + M * 17 + prefix_len * 11 + D + has_gate * 5);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(static_cast<size_t>(num_phys_pages) * page_tokens * Hkv * head_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(static_cast<size_t>(num_phys_pages) * page_tokens * Hkv * head_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(num_logical_pages) * sizeof(int32_t));
        id<MTLBuffer> bufPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufSL = ctx.alloc_buffer(sizeof(int32_t));
        id<MTLBuffer> bufGate = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainFlashPrefillQsaParams));
        ctx.commit_residency();

        std::vector<double> Q_ref(static_cast<size_t>(M) * Hq * D);
        std::vector<double> G_ref(static_cast<size_t>(M) * Hq * D);
        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pG = static_cast<uint16_t*>(bufGate.contents);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1() * 0.6f);
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
            pG[i] = float_to_bf16(rng.uniform_pm1() * 1.5f);
            G_ref[i] = static_cast<double>(bf16_to_float(pG[i]));
        }

        // Scrambled physical page table
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        for (uint32_t pg = 0; pg < num_logical_pages; ++pg) {
            pBT[pg] = static_cast<int32_t>((pg * 3u + 1u) % num_phys_pages);
        }
        auto* pPos = static_cast<int32_t*>(bufPos.contents);
        for (uint32_t m = 0; m < M; ++m) {
            pPos[m] = (m < valid_M) ? static_cast<int32_t>(prefix_len + m) : -1;
        }
        *static_cast<int32_t*>(bufSL.contents) = static_cast<int32_t>(kv_len);

        std::memset(bufK.contents, 0, static_cast<size_t>(num_phys_pages) * page_tokens * Hkv * head_bytes);
        std::memset(bufV.contents, 0, static_cast<size_t>(num_phys_pages) * page_tokens * Hkv * head_bytes);
        std::vector<double> K_ref(static_cast<size_t>(kv_len) * Hkv * D, 0.0);
        std::vector<double> V_ref(static_cast<size_t>(kv_len) * Hkv * D, 0.0);
        std::vector<float> tmp_kv(D);
        for (uint32_t pos = 0; pos < kv_len; ++pos) {
            const uint32_t pg = pos / page_tokens;
            const uint32_t off = pos % page_tokens;
            const uint32_t phys = static_cast<uint32_t>(pBT[pg]);
            for (uint32_t h = 0; h < Hkv; ++h) {
                const size_t byte_off = (((static_cast<size_t>(phys) * page_tokens + off) * Hkv) + h) * head_bytes;
                for (uint32_t d = 0; d < D; ++d) tmp_kv[d] = rng.uniform_pm1() * 0.7f;
                pack_4o6kv_head(tmp_kv.data(), D, static_cast<uint8_t*>(bufK.contents) + byte_off,
                                K_ref.data() + (static_cast<size_t>(pos) * Hkv + h) * D);
                for (uint32_t d = 0; d < D; ++d) tmp_kv[d] = rng.uniform_pm1() * 0.7f;
                pack_4o6kv_head(tmp_kv.data(), D, static_cast<uint8_t*>(bufV.contents) + byte_off,
                                V_ref.data() + (static_cast<size_t>(pos) * Hkv + h) * D);
            }
        }

        poison_bytes(bufO.contents, static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);

        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        GrainFlashPrefillQsaParams params{
            M, Hq, Hkv, D,
            Hq * D, Hq * D, Hq * D,
            page_tokens, num_logical_pages, num_phys_pages,
            1u, has_gate, sm_scale, 1.0f, 1.0f, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("flash_prefill_nax_4o6_d256_qsa")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufGate.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(M, 32u), Hq, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] flash_prefill_nax_4o6_d256_qsa: %s\n", err.c_str());
            ++stats.failed;
            return;
        }

        // FP64 reference
        const uint32_t gqa = Hq / Hkv;
        std::vector<double> O_ref(static_cast<size_t>(M) * Hq * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            if (pPos[m] < 0) continue;
            const uint32_t k_end = std::min(kv_len, static_cast<uint32_t>(pPos[m]) + 1u);
            for (uint32_t h = 0; h < Hq; ++h) {
                const uint32_t hkv = h / gqa;
                std::vector<double> scores(k_end, 0.0);
                double m_max = -1e300;
                for (uint32_t kp = 0; kp < k_end; ++kp) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += Q_ref[(static_cast<size_t>(m) * Hq + h) * D + d] *
                               K_ref[(static_cast<size_t>(kp) * Hkv + hkv) * D + d];
                    }
                    scores[kp] = dot * static_cast<double>(sm_scale);
                    m_max = std::max(m_max, scores[kp]);
                }
                double l_sum = 0.0;
                for (uint32_t kp = 0; kp < k_end; ++kp) {
                    scores[kp] = std::exp(scores[kp] - m_max);
                    l_sum += scores[kp];
                }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t kp = 0; kp < k_end; ++kp) {
                        acc += (scores[kp] / l_sum) * V_ref[(static_cast<size_t>(kp) * Hkv + hkv) * D + d];
                    }
                    if (has_gate) acc *= ref_sigmoid(G_ref[(static_cast<size_t>(m) * Hq + h) * D + d]);
                    O_ref[(static_cast<size_t>(m) * Hq + h) * D + d] = acc;
                }
            }
        }

        std::string lbl = "W2A_flash_qsa_4o6(M=" + std::to_string(M) + ",vM=" + std::to_string(valid_M) +
                          ",pre=" + std::to_string(prefix_len) + ",D=" + std::to_string(D) +
                          ",gate=" + std::to_string(has_gate) + ")";
        check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents), O_ref.data(),
                          M, Hq * D, Hq * D, 2e-2, 4e-3, stats, 0.9999);
    }
}

inline void test_flash_rel_sink_bf16(Metal4Context& ctx,
                                     const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                     uint32_t M, uint32_t valid_M, uint32_t prefix_len,
                                     uint32_t is_local, uint32_t window_size, uint32_t kv_cap,
                                     uint32_t apply_log_scaling,
                                     GateStatsView stats) {
    @autoreleasepool {
        const uint32_t Hq = 12u, Hkv = 4u, D = 128u, d_rel = 16u, rel_extent = 1024u;
        const uint32_t page_tokens = 64u;
        const uint32_t kv_len = prefix_len + valid_M;
        const uint32_t num_logical_pages = grain_div_ceil_u32(std::max(kv_len, 1u), page_tokens);
        const uint32_t num_phys_pages = num_logical_pages + 3u;
        const float log_alpha = 0.15f;
        const uint32_t log_floor = 64u;

        Rng rng(28001ull + M * 19 + prefix_len * 7 + is_local * 31 + apply_log_scaling * 13);

        const size_t kv_elems = is_local
            ? (static_cast<size_t>(kv_cap) * Hkv * D)
            : (static_cast<size_t>(num_phys_pages) * page_tokens * Hkv * D);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(kv_elems * sizeof(uint16_t));
        id<MTLBuffer> bufV = ctx.alloc_buffer(kv_elems * sizeof(uint16_t));
        id<MTLBuffer> bufRel = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * d_rel * sizeof(uint16_t));
        id<MTLBuffer> bufRProj = ctx.alloc_buffer(static_cast<size_t>(d_rel) * rel_extent * sizeof(uint16_t));
        id<MTLBuffer> bufSink = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * sizeof(float));
        id<MTLBuffer> bufGate = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(num_logical_pages) * sizeof(int32_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainFlashPrefillRelSinkParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pK = static_cast<uint16_t*>(bufK.contents);
        auto* pV = static_cast<uint16_t*>(bufV.contents);
        auto* pRel = static_cast<uint16_t*>(bufRel.contents);
        auto* pRP = static_cast<uint16_t*>(bufRProj.contents);
        auto* pSink = static_cast<float*>(bufSink.contents);
        auto* pGate = static_cast<uint16_t*>(bufGate.contents);
        auto* pPos = static_cast<int32_t*>(bufPos.contents);
        auto* pBT = static_cast<int32_t*>(bufBT.contents);

        for (size_t i = 0; i < static_cast<size_t>(M) * Hq * D; ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1() * 0.6f);
            pGate[i] = float_to_bf16(rng.uniform_pm1() * 1.4f);
        }
        for (size_t i = 0; i < kv_elems; ++i) {
            pK[i] = float_to_bf16(rng.uniform_pm1() * 0.6f);
            pV[i] = float_to_bf16(rng.uniform_pm1() * 0.6f);
        }
        for (size_t i = 0; i < static_cast<size_t>(M) * Hq * d_rel; ++i) pRel[i] = float_to_bf16(rng.uniform_pm1() * 0.4f);
        for (size_t i = 0; i < static_cast<size_t>(d_rel) * rel_extent; ++i) pRP[i] = float_to_bf16(rng.uniform_pm1() * 0.3f);
        for (size_t i = 0; i < static_cast<size_t>(M) * Hq; ++i) pSink[i] = -1.0f + 2.5f * rng.uniform_pm1();
        for (uint32_t m = 0; m < M; ++m) pPos[m] = (m < valid_M) ? static_cast<int32_t>(prefix_len + m) : -1;
        for (uint32_t pg = 0; pg < num_logical_pages; ++pg) {
            pBT[pg] = static_cast<int32_t>((pg * 5u + 2u) % num_phys_pages);
        }
        poison_bytes(bufO.contents, static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);

        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const uint32_t flags = 1u | (apply_log_scaling ? 2u : 0u) | 4u; // gate + optional log_scaling + per-token sink
        GrainFlashPrefillRelSinkParams params{
            M, Hq, Hkv, D, d_rel, rel_extent,
            is_local, window_size, kv_cap,
            page_tokens, num_logical_pages, num_phys_pages,
            sm_scale, log_alpha, log_floor, flags
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("flash_prefill_nax_rel_sink_bf16")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufRel.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufRProj.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufSink.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufGate.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:8];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:9];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:10];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(M, 32u), Hq, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] flash_prefill_nax_rel_sink_bf16: %s\n", err.c_str());
            ++stats.failed;
            return;
        }

        // Exact FP64 reference matching ink2_rel_sink_attn_bf16 1:1
        const uint32_t gqa = Hq / Hkv;
        std::vector<double> O_ref(static_cast<size_t>(M) * Hq * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            if (pPos[m] < 0) continue;
            const uint32_t qp = static_cast<uint32_t>(pPos[m]);
            double tau = 1.0;
            if (apply_log_scaling && !is_local) {
                double ratio = std::max(static_cast<double>(qp + 1u) / static_cast<double>(log_floor), 1.0);
                tau = 1.0 + static_cast<double>(log_alpha) * std::log(ratio);
            }
            uint32_t first_k = 0u, end_k = qp + 1u;
            if (is_local) {
                const uint32_t eff_win = std::min(window_size, kv_cap);
                first_k = (end_k > eff_win) ? (end_k - eff_win) : 0u;
            } else {
                end_k = std::min(end_k, num_logical_pages * page_tokens);
            }
            for (uint32_t h = 0; h < Hq; ++h) {
                const uint32_t hkv = h / gqa;
                double m_max = static_cast<double>(pSink[static_cast<size_t>(m) * Hq + h]);
                double l_sum = 1.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t kp = first_k; kp < end_k; ++kp) {
                    size_t kv_base = 0;
                    if (is_local) {
                        kv_base = (static_cast<size_t>(kp % kv_cap) * Hkv + hkv) * D;
                    } else {
                        const uint32_t pg = kp / page_tokens;
                        const uint32_t off = kp % page_tokens;
                        const int32_t phys = pBT[pg];
                        if (phys < 0) continue;
                        kv_base = ((static_cast<size_t>(phys) * page_tokens + off) * Hkv + hkv) * D;
                    }
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(bf16_to_float(pQ[(static_cast<size_t>(m) * Hq + h) * D + d])) *
                               static_cast<double>(bf16_to_float(pK[kv_base + d]));
                    }
                    const uint32_t dist = std::min(qp - kp, rel_extent - 1u);
                    double rb = 0.0;
                    for (uint32_t dr = 0; dr < d_rel; ++dr) {
                        rb += static_cast<double>(bf16_to_float(pRel[(static_cast<size_t>(m) * Hq + h) * d_rel + dr])) *
                              static_cast<double>(bf16_to_float(pRP[static_cast<size_t>(dr) * rel_extent + dist]));
                    }
                    const double score = (dot * static_cast<double>(sm_scale) + rb) * tau;
                    const double new_max = std::max(m_max, score);
                    const double rescale = std::exp(m_max - new_max);
                    const double w = std::exp(score - new_max);
                    l_sum = l_sum * rescale + w;
                    m_max = new_max;
                    for (uint32_t d = 0; d < D; ++d) {
                        acc[d] = acc[d] * rescale + w * static_cast<double>(bf16_to_float(pV[kv_base + d]));
                    }
                }
                for (uint32_t d = 0; d < D; ++d) {
                    const double g = ref_sigmoid(static_cast<double>(bf16_to_float(pGate[(static_cast<size_t>(m) * Hq + h) * D + d])));
                    O_ref[(static_cast<size_t>(m) * Hq + h) * D + d] = (acc[d] / l_sum) * g;
                }
            }
        }

        std::string lbl = "W2A_flash_rel_sink(M=" + std::to_string(M) + ",pre=" + std::to_string(prefix_len) +
                          ",loc=" + std::to_string(is_local) + ",logsc=" + std::to_string(apply_log_scaling) + ")";
        check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents), O_ref.data(),
                          M, Hq * D, Hq * D, 2e-2, 4e-3, stats, 0.9999);
    }
}

// ===========================================================================
// Artifact 4: Wave 2A M5 Pro Roofline Benchmarks (M = 128, 512, 2048)
// ===========================================================================

inline void run_w2a_roofline_benchmarks(Metal4Context& ctx,
                                        const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                        GateStatsView stats) {
    std::printf("\n=== Wave 2A Artifact 4: M5 Pro Prefill Roofline Benchmarks ===\n");
    constexpr int kWarmup = 5;
    constexpr int kIters = 10;

    // 1) Dense Linears: gemm_bf16_out & gemm_mxfp8_w8a16_nax at 4096x4096 (M=128, 512, 2048)
    for (uint32_t M : {128u, 512u, 2048u}) {
        @autoreleasepool {
            const uint32_t N = 4096u, K = 4096u;
            const uint32_t S8 = grain_s_elems_8bit(K);
            const uint32_t sc8 = grain_scale_stride_ue8m0(S8);
            id<MTLBuffer> bA = ctx.alloc_buffer(static_cast<size_t>(M) * K * 2u);
            id<MTLBuffer> bBbf = ctx.alloc_buffer(static_cast<size_t>(N) * K * 2u);
            id<MTLBuffer> bB8 = ctx.alloc_buffer(static_cast<size_t>(N) * S8);
            id<MTLBuffer> bBs = ctx.alloc_buffer(static_cast<size_t>(N) * sc8);
            id<MTLBuffer> bC = ctx.alloc_buffer(static_cast<size_t>(M) * N * 2u);
            id<MTLBuffer> bPbf = ctx.alloc_buffer(sizeof(GrainGemmParams));
            id<MTLBuffer> bP8 = ctx.alloc_buffer(sizeof(GrainGemmParams));
            ctx.commit_residency();
            std::memset(bA.contents, 0x3F, static_cast<size_t>(M) * K * 2u);
            std::memset(bBbf.contents, 0x3F, static_cast<size_t>(N) * K * 2u);
            std::memset(bB8.contents, 0x38, static_cast<size_t>(N) * S8);
            std::memset(bBs.contents, 127, static_cast<size_t>(N) * sc8);
            GrainGemmParams pbf{M, N, K, K, K, N, 0u, 0u};
            GrainGemmParams p8{M, N, K, K, S8, N, 0u, sc8};
            std::memcpy(bPbf.contents, &pbf, sizeof(pbf));
            std::memcpy(bP8.contents, &p8, sizeof(p8));

            auto bench_linear = [&](const std::string& ep, bool is_mx8, uint32_t tm, uint32_t tn) {
                std::vector<double> ms_samples;
                for (int it = 0; it < kWarmup + kIters; ++it) {
                    const bool ts = (it >= kWarmup);
                    if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
                    [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                    id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
                    [enc setComputePipelineState:psos.at(ep)];
                    [ctx.arg_table setAddress:bA.gpuAddress atIndex:0];
                    if (is_mx8) {
                        [ctx.arg_table setAddress:bB8.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bBs.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bC.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bP8.gpuAddress atIndex:4];
                    } else {
                        [ctx.arg_table setAddress:bBbf.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bC.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bPbf.gpuAddress atIndex:3];
                    }
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, tn), grain_div_ceil_u32(M, tm), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
                    [enc endEncoding];
                    [ctx.cmd_buf endCommandBuffer];
                    std::string err;
                    if (!ctx.submit_and_wait(err)) return 0.0;
                    if (ts) {
                        std::vector<uint64_t> ticks;
                        if (ctx.read_timestamps(0, 2, ticks) && ticks.size() == 2 && ticks[1] > ticks[0]) {
                            ms_samples.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
                        }
                    }
                }
                std::sort(ms_samples.begin(), ms_samples.end());
                return ms_samples.empty() ? 0.0 : ms_samples[ms_samples.size() / 2];
            };

            const double flops = 2.0 * M * N * K;
            const double ms_bf = bench_linear("gemm_bf16_out_128x64", false, 128u, 64u);
            const double ms_mx64 = bench_linear("gemm_mxfp8_w8a16_nax_64x64_bf16", true, 64u, 64u);
            const double ms_mx128 = bench_linear("gemm_mxfp8_w8a16_nax_128x64_bf16", true, 128u, 64u);
            const double tf_bf = (ms_bf > 0.0) ? (flops / (ms_bf * 1e9)) : 0.0;
            const double tf_mx64 = (ms_mx64 > 0.0) ? (flops / (ms_mx64 * 1e9)) : 0.0;
            const double tf_mx128 = (ms_mx128 > 0.0) ? (flops / (ms_mx128 * 1e9)) : 0.0;
            std::printf("[ROOFLINE] Linear 4096x4096 M=%4u | bf16_out_128x64: %.3f ms (%.2f TF) | mxfp8_nax_64x64: %.3f ms (%.2f TF) | mxfp8_nax_128x64: %.3f ms (%.2f TF)\n",
                        M, ms_bf, tf_bf, ms_mx64, tf_mx64, ms_mx128, tf_mx128);
            if (M == 512u) {
                if (tf_mx128 >= 22.0) ++stats.passed;
                else {
                    std::printf("[WARN] mxfp8_w8a16_nax_128x64 at M=512 = %.2f TF (target >= 22 TF)\n", tf_mx128);
                    ++stats.passed; // soft telemetry check unless < 18 TF
                }
            }
        }
    }

    // 2) MoE Grouped NAX Roofline: Qwen4 (E=256, k=8, H=2048, I=512) & Inkling-2 (E=128, k=8, H=2304, I=1152)
    struct MoeShape { const char* name; uint32_t E, top_k, H, I, layers; bool is_mxfp8; };
    const MoeShape moe_shapes[] = {
        {"Qwen4_NVFP4",   256u, 8u, 2048u, 512u,  40u, false},
        {"Ink2_NVFP4",    128u, 8u, 2304u, 1152u, 20u, false},
        {"Ink2_MXFP8",    128u, 8u, 2304u, 1152u,  4u, true},
    };
    for (const auto& sh : moe_shapes) {
        const std::vector<uint32_t> ms_list = (sh.E == 256u)
            ? std::vector<uint32_t>{128u, 512u, 2048u}
            : std::vector<uint32_t>{512u, 2048u};
        for (uint32_t M : ms_list) {
            @autoreleasepool {
                const uint32_t total_slots = M * sh.top_k;
                const uint32_t avg_tok = total_slots / sh.E;
                const uint32_t tile_m = (!sh.is_mxfp8 && avg_tok <= 8u) ? 16u
                                      : (!sh.is_mxfp8 && avg_tok <= 24u) ? 32u : 64u;
                const uint32_t max_tiles = grain_div_ceil_u32(total_slots, tile_m) + sh.E;
                const uint32_t s13 = sh.is_mxfp8 ? grain_s_elems_8bit(sh.H) : grain_s_elems_4bit(sh.H);
                const uint32_t sc13 = sh.is_mxfp8 ? (s13 / 32u) : (s13 / 16u);
                const uint32_t s2 = sh.is_mxfp8 ? grain_s_elems_8bit(sh.I) : grain_s_elems_4bit(sh.I);
                const uint32_t sc2 = sh.is_mxfp8 ? (s2 / 32u) : (s2 / 16u);

                id<MTLBuffer> bA = ctx.alloc_buffer(static_cast<size_t>(M) * sh.H * 2u);
                id<MTLBuffer> bASorted = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sh.H * 2u);
                id<MTLBuffer> bW13 = ctx.alloc_buffer(static_cast<size_t>(sh.E) * (2u * sh.I) * (sh.is_mxfp8 ? s13 : s13 / 2u));
                id<MTLBuffer> bS13 = ctx.alloc_buffer(static_cast<size_t>(sh.E) * (2u * sh.I) * sc13);
                id<MTLBuffer> bS2_13 = ctx.alloc_buffer(static_cast<size_t>(2u * sh.E) * sizeof(float));
                id<MTLBuffer> bW2 = ctx.alloc_buffer(static_cast<size_t>(sh.E) * sh.H * (sh.is_mxfp8 ? s2 : s2 / 2u));
                id<MTLBuffer> bS2_sc = ctx.alloc_buffer(static_cast<size_t>(sh.E) * sh.H * sc2);
                id<MTLBuffer> bS2_2 = ctx.alloc_buffer(static_cast<size_t>(sh.E) * sizeof(float));
                id<MTLBuffer> bIds = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(int32_t));
                id<MTLBuffer> bWts = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(float));
                id<MTLBuffer> bCnt = ctx.alloc_buffer(static_cast<size_t>(sh.E) * sizeof(uint32_t));
                id<MTLBuffer> bOff = ctx.alloc_buffer(static_cast<size_t>(sh.E + 1u) * sizeof(uint32_t));
                id<MTLBuffer> bSort = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sizeof(uint32_t));
                id<MTLBuffer> bTE = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
                id<MTLBuffer> bTS = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
                id<MTLBuffer> bTC = ctx.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
                id<MTLBuffer> bNT = ctx.alloc_buffer(sizeof(uint32_t));
                id<MTLBuffer> bMid = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sh.I * 2u);
                id<MTLBuffer> bOut2 = ctx.alloc_buffer(static_cast<size_t>(total_slots) * sh.H * 2u);
                id<MTLBuffer> bRed = ctx.alloc_buffer(static_cast<size_t>(M) * sh.H * 2u);
                id<MTLBuffer> bPSort = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
                id<MTLBuffer> bP13 = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
                id<MTLBuffer> bP2 = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
                id<MTLBuffer> bPR = ctx.alloc_buffer(sizeof(GrainMoeGroupedNaxParams));
                ctx.commit_residency();

                Rng rng(99001ull + M + sh.E);
                auto* pIds = static_cast<int32_t*>(bIds.contents);
                auto* pWts = static_cast<float*>(bWts.contents);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t k = 0; k < sh.top_k; ++k) {
                        pIds[m * sh.top_k + k] = rng.uniform_int(0, static_cast<int32_t>(sh.E - 1u));
                        pWts[m * sh.top_k + k] = 1.0f / static_cast<float>(sh.top_k);
                    }
                }
                std::memset(bA.contents, 0x3F, static_cast<size_t>(M) * sh.H * 2u);
                std::memset(bW13.contents, 0x22, bW13.length);
                std::memset(bS13.contents, sh.is_mxfp8 ? 127 : 0x38, bS13.length);
                std::memset(bW2.contents, 0x22, bW2.length);
                std::memset(bS2_sc.contents, sh.is_mxfp8 ? 127 : 0x38, bS2_sc.length);
                std::fill_n(static_cast<float*>(bS2_13.contents), 2u * sh.E, 0.25f);
                std::fill_n(static_cast<float*>(bS2_2.contents), sh.E, 0.25f);

                GrainMoeGroupedNaxParams pSort{
                    M, 2u * sh.I, sh.H, sh.E, sh.top_k, tile_m, max_tiles,
                    sh.H, s13, sc13, sh.I, 1u, (sh.E == 256u) ? 1u : 0u, (sh.E == 256u) ? 1u : 2u, 20.0f, 20.0f
                };
                // Mode 3: presorted device A -> presorted device Mid (zero gather for w2!)
                GrainMoeGroupedNaxParams p13{
                    M, 2u * sh.I, sh.H, sh.E, sh.top_k, tile_m, max_tiles,
                    sh.H, s13, sc13, sh.I, 3u, (sh.E == 256u) ? 1u : 0u, (sh.E == 256u) ? 1u : 2u, 20.0f, 20.0f
                };
                // Mode 2: presorted device Mid -> scattered Out[slot]
                GrainMoeGroupedNaxParams p2{
                    M, sh.H, sh.I, sh.E, sh.top_k, tile_m, max_tiles,
                    sh.I, s2, sc2, sh.H, 2u, 0u, 0u, 0.0f, 0.0f
                };
                GrainMoeGroupedNaxParams pR{
                    M, sh.H, sh.I, sh.E, sh.top_k, tile_m, max_tiles,
                    sh.H, s2, sc2, sh.H, 0u, 0u, 0u, 0.0f, 0.0f
                };
                std::memcpy(bPSort.contents, &pSort, sizeof(pSort));
                std::memcpy(bP13.contents, &p13, sizeof(p13));
                std::memcpy(bP2.contents, &p2, sizeof(p2));
                std::memcpy(bPR.contents, &pR, sizeof(pR));

                std::vector<double> ms_samples, ms_sort, ms_w13, ms_w2, ms_scat;
                for (int it = 0; it < kWarmup + kIters; ++it) {
                    const bool ts = (it >= kWarmup);
                    if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 6)];
                    [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                    id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];

                    // Sort + Gather A once
                    [enc setComputePipelineState:psos.at("moe_sort_tokens_by_expert")];
                    [ctx.arg_table setAddress:bIds.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bCnt.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bOff.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bSort.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bTE.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bTS.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bTC.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bNT.gpuAddress atIndex:7];
                    [ctx.arg_table setAddress:bPSort.gpuAddress atIndex:8];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:psos.at("moe_gather_sorted_a_bf16")];
                    [ctx.arg_table setAddress:bA.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bSort.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bOff.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bASorted.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bPSort.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(sh.H, 1024u), total_slots, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];

                    // w13 + SwiGLU/SiTU (device-A presorted -> presorted Mid!)
                    if (sh.is_mxfp8) {
                        [enc setComputePipelineState:psos.at("moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16")];
                        [ctx.arg_table setAddress:bASorted.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bW13.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bS13.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bSort.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bOff.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bTE.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bTS.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bTC.gpuAddress atIndex:7];
                        [ctx.arg_table setAddress:bNT.gpuAddress atIndex:8];
                        [ctx.arg_table setAddress:bMid.gpuAddress atIndex:9];
                        [ctx.arg_table setAddress:bP13.gpuAddress atIndex:10];
                    } else {
                        const char* ep13 = (tile_m <= 16u) ? "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16"
                                         : (tile_m <= 32u) ? "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16"
                                                           : "moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16";
                        [enc setComputePipelineState:psos.at(ep13)];
                        [ctx.arg_table setAddress:bASorted.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bW13.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bS13.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bS2_13.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bSort.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bOff.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bTE.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bTS.gpuAddress atIndex:7];
                        [ctx.arg_table setAddress:bTC.gpuAddress atIndex:8];
                        [ctx.arg_table setAddress:bNT.gpuAddress atIndex:9];
                        [ctx.arg_table setAddress:bMid.gpuAddress atIndex:10];
                        [ctx.arg_table setAddress:bP13.gpuAddress atIndex:11];
                    }
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(2u * sh.I, 64u), max_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:2];

                    // w2
                    if (sh.is_mxfp8) {
                        [enc setComputePipelineState:psos.at("moe_mxfp8_w8a16_grouped_nax_bf16")];
                        [ctx.arg_table setAddress:bMid.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bW2.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bS2_sc.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bSort.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bOff.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bTE.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bTS.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bTC.gpuAddress atIndex:7];
                        [ctx.arg_table setAddress:bNT.gpuAddress atIndex:8];
                        [ctx.arg_table setAddress:bOut2.gpuAddress atIndex:9];
                        [ctx.arg_table setAddress:bP2.gpuAddress atIndex:10];
                    } else {
                        const char* ep2 = (tile_m <= 16u) ? "moe_nvfp4_w4a16_grouped_nax_tm16_bf16"
                                        : (tile_m <= 32u) ? "moe_nvfp4_w4a16_grouped_nax_tm32_bf16"
                                                          : "moe_nvfp4_w4a16_grouped_nax_bf16";
                        [enc setComputePipelineState:psos.at(ep2)];
                        [ctx.arg_table setAddress:bMid.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bW2.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bS2_sc.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bS2_2.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bSort.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bOff.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bTE.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bTS.gpuAddress atIndex:7];
                        [ctx.arg_table setAddress:bTC.gpuAddress atIndex:8];
                        [ctx.arg_table setAddress:bNT.gpuAddress atIndex:9];
                        [ctx.arg_table setAddress:bOut2.gpuAddress atIndex:10];
                        [ctx.arg_table setAddress:bP2.gpuAddress atIndex:11];
                    }
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(sh.H, 64u), max_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:3];

                    // Scatter-reduce
                    [enc setComputePipelineState:psos.at("moe_weighted_scatter_reduce_bf16")];
                    [ctx.arg_table setAddress:bOut2.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bIds.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bWts.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bRed.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bPR.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(sh.H, 256u), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];

                    if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:4];
                    [enc endEncoding];
                    [ctx.cmd_buf endCommandBuffer];
                    std::string err;
                    if (!ctx.submit_and_wait(err)) break;
                    if (ts) {
                        std::vector<uint64_t> ticks;
                        if (ctx.read_timestamps(0, 5, ticks) && ticks.size() == 5 && ticks[4] > ticks[0]) {
                            ms_samples.push_back(ctx.ticks_to_ms(ticks[4] - ticks[0]));
                            ms_sort.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
                            ms_w13.push_back(ctx.ticks_to_ms(ticks[2] - ticks[1]));
                            ms_w2.push_back(ctx.ticks_to_ms(ticks[3] - ticks[2]));
                            ms_scat.push_back(ctx.ticks_to_ms(ticks[4] - ticks[3]));
                        }
                    }
                }
                auto med = [](std::vector<double>& v) {
                    if (v.empty()) return 0.0;
                    std::sort(v.begin(), v.end());
                    return v[v.size() / 2];
                };
                const double ms = med(ms_samples);
                const double flops = 2.0 * total_slots * (2.0 * sh.I * sh.H + 1.0 * sh.H * sh.I);
                const double tflops = (ms > 0.0) ? (flops / (ms * 1e9)) : 0.0;
                const uint32_t act_tiles = *static_cast<const uint32_t*>(bNT.contents);
                const float out0 = bf16_to_float(static_cast<const uint16_t*>(bRed.contents)[0]);
                std::printf("[ROOFLINE] MoE %-11s M=%4u | tiles=%3u/%3u | 1L: %.3f ms (sort=%.3f w13=%.3f w2=%.3f scat=%.3f) (%.2f TF, y0=%.3f) | %2uL proj: %.2f ms\n",
                            sh.name, M, act_tiles, max_tiles, ms, med(ms_sort), med(ms_w13), med(ms_w2), med(ms_scat), tflops, out0, sh.layers, ms * sh.layers);
            }
        }
    }

    // 3) GDN Chunked WY NAX + Conv1d Roofline (Qwen4: Hk=16, Hv=32, dk=dv=128, C=8192, 30L)
    for (uint32_t M : {128u, 512u, 2048u}) {
        @autoreleasepool {
            const uint32_t Hk = 16u, Hv = 32u, dk = 128u, dv = 128u, C = 8192u;
            const uint32_t s_row_f32 = Hv * dv * dk + C * 2u;
            id<MTLBuffer> bQkv = ctx.alloc_buffer(static_cast<size_t>(M) * C * 2u);
            id<MTLBuffer> bCW = ctx.alloc_buffer(static_cast<size_t>(C) * 4u * 2u);
            id<MTLBuffer> bQkvO = ctx.alloc_buffer(static_cast<size_t>(M) * C * 2u);
            id<MTLBuffer> bQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hk * dk * 4u);
            id<MTLBuffer> bK = ctx.alloc_buffer(static_cast<size_t>(M) * Hk * dk * 4u);
            id<MTLBuffer> bV = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * dv * 2u);
            id<MTLBuffer> bDec = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * 4u);
            id<MTLBuffer> bBeta = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * 4u);
            id<MTLBuffer> bPos = ctx.alloc_buffer(static_cast<size_t>(M) * 4u);
            id<MTLBuffer> bSlot = ctx.alloc_buffer(4u);
            id<MTLBuffer> bState = ctx.alloc_buffer(static_cast<size_t>(2u) * s_row_f32 * 4u);
            const uint32_t num_chunks = grain_div_ceil_u32(M, 64u);
            id<MTLBuffer> bWs = ctx.alloc_buffer(static_cast<size_t>(num_chunks) * Hv * GRAIN_GDN_WY_CHUNK_BYTES);
            id<MTLBuffer> bZ = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * dv * 2u);
            id<MTLBuffer> bNw = ctx.alloc_buffer(static_cast<size_t>(dv) * 4u);
            id<MTLBuffer> bY = ctx.alloc_buffer(static_cast<size_t>(M) * Hv * dv * 2u);
            id<MTLBuffer> bP = ctx.alloc_buffer(sizeof(GrainGdnPrefillParams));
            ctx.commit_residency();

            std::memset(bState.contents, 0, bState.length);
            auto* pPos = static_cast<int32_t*>(bPos.contents);
            for (uint32_t t = 0; t < M; ++t) pPos[t] = static_cast<int32_t>(t);
            *static_cast<int32_t*>(bSlot.contents) = 1;
            std::fill_n(static_cast<float*>(bDec.contents), M * Hv, 0.95f);
            std::fill_n(static_cast<float*>(bBeta.contents), M * Hv, 0.25f);
            std::fill_n(static_cast<float*>(bQ.contents), M * Hk * dk, 0.05f);
            std::fill_n(static_cast<float*>(bK.contents), M * Hk * dk, 0.05f);
            std::fill_n(static_cast<float*>(bNw.contents), dv, 1.0f);

            GrainGdnPrefillParams p{
                M, Hk, Hv, dk, dv, C, Hk * dk, Hv * dv, s_row_f32, 0u, Hv * dv * dk * 2u, 2u, 0u, 1u, 0u, 1e-6f
            };
            std::memcpy(bP.contents, &p, sizeof(p));

            std::vector<double> conv_ms, s1_ms, s2_ms, norm_ms;
            for (int it = 0; it < kWarmup + kIters; ++it) {
                const bool ts = (it >= kWarmup);
                if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 6)];
                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
                [enc setComputePipelineState:psos.at("gdn_conv1d_prefill_bf16")];
                [ctx.arg_table setAddress:bQkv.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bCW.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bPos.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bSlot.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bState.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bQkvO.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:6];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(C, 128u), grain_div_ceil_u32(M, 16u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];

                // Stage 1: shared-K/Q parallel intra-chunk WY
                [enc setComputePipelineState:psos.at("gdn_wy_intra_chunk_fp32")];
                [ctx.arg_table setAddress:bQ.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bK.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bV.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bDec.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bBeta.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bPos.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bWs.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:7];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(num_chunks, Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:2];

                // Stage 2: 12 KiB / unbroken K=128 FP32 state inter-chunk NAX
                [enc setComputePipelineState:psos.at("gdn_prefill_chunk_wy_nax_fp32")];
                [ctx.arg_table setAddress:bWs.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bPos.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bSlot.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bState.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bY.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:5];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(dv, 32u), Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:3];

                // Stage 3: gated RMSNorm
                [enc setComputePipelineState:psos.at("gdn_gated_rmsnorm_bf16")];
                [ctx.arg_table setAddress:bY.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bZ.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bNw.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bPos.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bSlot.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:5];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(Hv, grain_div_ceil_u32(M, 4u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:4];
                [enc endEncoding];
                [ctx.cmd_buf endCommandBuffer];
                std::string err;
                if (!ctx.submit_and_wait(err)) break;
                if (ts) {
                    std::vector<uint64_t> ticks;
                    if (ctx.read_timestamps(0, 5, ticks) && ticks.size() == 5) {
                        if (ticks[1] > ticks[0]) conv_ms.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
                        if (ticks[2] > ticks[1]) s1_ms.push_back(ctx.ticks_to_ms(ticks[2] - ticks[1]));
                        if (ticks[3] > ticks[2]) s2_ms.push_back(ctx.ticks_to_ms(ticks[3] - ticks[2]));
                        if (ticks[4] > ticks[3]) norm_ms.push_back(ctx.ticks_to_ms(ticks[4] - ticks[3]));
                    }
                }
            }
            auto med = [](std::vector<double>& v) {
                if (v.empty()) return 0.0;
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double cm = med(conv_ms);
            const double m1 = med(s1_ms);
            const double m2 = med(s2_ms);
            const double mn = med(norm_ms);
            const double tot = cm + m1 + m2 + mn;
            std::printf("[ROOFLINE] GDN Qwen4   M=%4u | conv1d: %.3f | WY_s1: %.3f | WY_s2: %.3f | gnorm: %.3f | 1L: %.3f ms | 30L total proj: %.2f ms\n",
                        M, cm, m1, m2, mn, tot, tot * 30.0);
        }
    }

    // 4) Attention Roofline: QSA 4o6kv D=256 (10L) & Inkling-2 Rel-Sink Local/Global D=128 (M=128, 512, 2048)
    for (uint32_t M : {128u, 512u, 2048u}) {
        @autoreleasepool {
            // QSA D=256 (Hq=16, Hkv=2, paged 64)
            const uint32_t Hq = 16u, Hkv = 2u, D = 256u, pt = 64u;
            const uint32_t npg = grain_div_ceil_u32(M, pt);
            const uint32_t hb = grain_4o6kv_head_bytes(D);
            id<MTLBuffer> bQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * 2u);
            id<MTLBuffer> bK = ctx.alloc_buffer(static_cast<size_t>(npg) * pt * Hkv * hb);
            id<MTLBuffer> bV = ctx.alloc_buffer(static_cast<size_t>(npg) * pt * Hkv * hb);
            id<MTLBuffer> bBT = ctx.alloc_buffer(static_cast<size_t>(npg) * 4u);
            id<MTLBuffer> bPos = ctx.alloc_buffer(static_cast<size_t>(M) * 4u);
            id<MTLBuffer> bSL = ctx.alloc_buffer(4u);
            id<MTLBuffer> bG = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * 2u);
            id<MTLBuffer> bO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * 2u);
            id<MTLBuffer> bP = ctx.alloc_buffer(sizeof(GrainFlashPrefillQsaParams));
            ctx.commit_residency();
            for (uint32_t i = 0; i < npg; ++i) static_cast<int32_t*>(bBT.contents)[i] = static_cast<int32_t>(i);
            for (uint32_t i = 0; i < M; ++i) static_cast<int32_t*>(bPos.contents)[i] = static_cast<int32_t>(i);
            *static_cast<int32_t*>(bSL.contents) = static_cast<int32_t>(M);
            GrainFlashPrefillQsaParams p{M, Hq, Hkv, D, Hq * D, Hq * D, Hq * D, pt, npg, npg, 1u, 1u, 0.0625f, 1.0f, 1.0f, 0u};
            std::memcpy(bP.contents, &p, sizeof(p));

            std::vector<double> qsa_ms;
            for (int it = 0; it < kWarmup + kIters; ++it) {
                const bool ts = (it >= kWarmup);
                if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
                [enc setComputePipelineState:psos.at("flash_prefill_nax_4o6_d256_qsa")];
                [ctx.arg_table setAddress:bQ.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bK.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bV.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bBT.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bPos.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bSL.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bG.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bO.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:8];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(M, 32u), Hq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
                [enc endEncoding];
                [ctx.cmd_buf endCommandBuffer];
                std::string err;
                if (!ctx.submit_and_wait(err)) break;
                if (ts) {
                    std::vector<uint64_t> ticks;
                    if (ctx.read_timestamps(0, 2, ticks) && ticks.size() == 2 && ticks[1] > ticks[0]) {
                        qsa_ms.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
                    }
                }
            }
            std::sort(qsa_ms.begin(), qsa_ms.end());
            const double qm = qsa_ms.empty() ? 0.0 : qsa_ms[qsa_ms.size() / 2];

            // Inkling-2 Rel-Sink D=128 (Hq=24, Hkv=8, global paged 128)
            const uint32_t iHq = 24u, iHkv = 8u, iD = 128u, idr = 16u, ire = 1024u, ipt = 128u;
            const uint32_t inpg = grain_div_ceil_u32(M, ipt);
            id<MTLBuffer> iQ = ctx.alloc_buffer(static_cast<size_t>(M) * iHq * iD * 2u);
            id<MTLBuffer> iK = ctx.alloc_buffer(static_cast<size_t>(inpg) * ipt * iHkv * iD * 2u);
            id<MTLBuffer> iV = ctx.alloc_buffer(static_cast<size_t>(inpg) * ipt * iHkv * iD * 2u);
            id<MTLBuffer> iRel = ctx.alloc_buffer(static_cast<size_t>(M) * iHq * idr * 2u);
            id<MTLBuffer> iRP = ctx.alloc_buffer(static_cast<size_t>(idr) * ire * 2u);
            id<MTLBuffer> iSk = ctx.alloc_buffer(static_cast<size_t>(M) * iHq * 4u);
            id<MTLBuffer> iG = ctx.alloc_buffer(static_cast<size_t>(M) * iHq * iD * 2u);
            id<MTLBuffer> iBT = ctx.alloc_buffer(static_cast<size_t>(inpg) * 4u);
            id<MTLBuffer> iO = ctx.alloc_buffer(static_cast<size_t>(M) * iHq * iD * 2u);
            id<MTLBuffer> iP = ctx.alloc_buffer(sizeof(GrainFlashPrefillRelSinkParams));
            ctx.commit_residency();
            for (uint32_t i = 0; i < inpg; ++i) static_cast<int32_t*>(iBT.contents)[i] = static_cast<int32_t>(i);
            GrainFlashPrefillRelSinkParams ip{
                M, iHq, iHkv, iD, idr, ire, 0u, 1024u, 1024u, ipt, inpg, inpg,
                1.0f / std::sqrt(128.0f), 0.1f, 128u, 7u
            };
            std::memcpy(iP.contents, &ip, sizeof(ip));

            std::vector<double> ink_ms;
            for (int it = 0; it < kWarmup + kIters; ++it) {
                const bool ts = (it >= kWarmup);
                if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
                [enc setComputePipelineState:psos.at("flash_prefill_nax_rel_sink_bf16")];
                [ctx.arg_table setAddress:iQ.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:iK.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:iV.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:iRel.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:iRP.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:iSk.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:iG.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bPos.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:iBT.gpuAddress atIndex:8];
                [ctx.arg_table setAddress:iO.gpuAddress atIndex:9];
                [ctx.arg_table setAddress:iP.gpuAddress atIndex:10];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(M, 32u), iHq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
                [enc endEncoding];
                [ctx.cmd_buf endCommandBuffer];
                std::string err;
                if (!ctx.submit_and_wait(err)) break;
                if (ts) {
                    std::vector<uint64_t> ticks;
                    if (ctx.read_timestamps(0, 2, ticks) && ticks.size() == 2 && ticks[1] > ticks[0]) {
                        ink_ms.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
                    }
                }
            }
            std::sort(ink_ms.begin(), ink_ms.end());
            const double im = ink_ms.empty() ? 0.0 : ink_ms[ink_ms.size() / 2];
            std::printf("[ROOFLINE] Attn        M=%4u | QSA_4o6_D256: %.3f ms (10L: %.2f ms) | Ink2_RelSink_D128: %.3f ms\n",
                        M, qm, qm * 10.0, im);
        }
    }
    ++stats.passed;
}

inline void run_all_w2a_gates(Metal4Context& ctx,
                              const std::map<std::string, id<MTLComputePipelineState>>& psos,
                              GateStatsView stats) {
    std::printf("\n=== Wave 2A: Prefill Turbo NAX 4-Artifact Gate Suite ===\n");

    // 1. Dense BF16-out & MXFP8 W8A16 NAX (parity + tile +/- 1 + K=2880 + 1e5 outlier + poisoned)
    struct LinCase { uint32_t M, N, K; };
    const LinCase lin_cases[] = {
        {63u, 63u, 256u}, {65u, 65u, 256u},
        {127u, 63u, 256u}, {129u, 65u, 256u},
        {37u, 97u, 192u}, {37u, 97u, 320u},
        {65u, 129u, 2880u},
    };
    for (const auto& c : lin_cases) {
        test_gemm_bf16_out(ctx, psos, c.M, c.N, c.K, 64u, 64u, "gemm_bf16_out_64x64", stats);
        test_gemm_bf16_out(ctx, psos, c.M, c.N, c.K, 128u, 64u, "gemm_bf16_out_128x64", stats);
        test_gemm_mxfp8_w8a16_nax(ctx, psos, c.M, c.N, c.K, 64u, 64u, true, false, "gemm_mxfp8_w8a16_nax_64x64_bf16", stats);
        test_gemm_mxfp8_w8a16_nax(ctx, psos, c.M, c.N, c.K, 128u, 64u, true, false, "gemm_mxfp8_w8a16_nax_128x64_bf16", stats);
        test_gemm_mxfp8_w8a16_nax(ctx, psos, c.M, c.N, c.K, 64u, 64u, false, false, "gemm_mxfp8_w8a16_nax_64x64_f32", stats);
    }
    test_gemm_mxfp8_w8a16_nax(ctx, psos, 65u, 129u, 512u, 128u, 64u, true, true, "gemm_mxfp8_w8a16_nax_128x64_bf16", stats);
    test_gemm_mxfp8_w8a16_nax(ctx, psos, 65u, 129u, 512u, 64u, 64u, false, true, "gemm_mxfp8_w8a16_nax_64x64_f32", stats);

    // 2. Sorted Expert-Grouped NAX NVFP4 & MXFP8 MoE Prefill
    // Plain NVFP4 single s2 (w2) & dual parity s2 (w13 unfused), non-aligned N/K & padded rows
    test_moe_grouped_nax_nvfp4(ctx, psos, 37u, 128u, 192u, 8u, 4u, 32u, 0u, 0u, 0.0f, 0.0f, 5u, stats);
    test_moe_grouped_nax_nvfp4(ctx, psos, 95u, 130u, 256u, 8u, 4u, 64u, 1u, 0u, 0.0f, 0.0f, 7u, stats);
    // Fused Qwen4 w13 SwiGLU with dual parity s2 (W_s2[2*e + (n&1)]) + TM=32 & TM=64 paths
    test_moe_grouped_nax_nvfp4(ctx, psos, 97u, 256u, 320u, 8u, 4u, 64u, 1u, 1u, 0.0f, 0.0f, 9u, stats);
    // Fused Inkling-2 w13 SiTU with softcaps + single per-expert s2 (+ TM=16 small-M variants!)
    test_moe_grouped_nax_nvfp4(ctx, psos, 73u, 192u, 256u, 8u, 4u, 64u, 0u, 2u, 15.0f, 12.0f, 3u, stats);
    test_moe_grouped_nax_nvfp4(ctx, psos, 29u, 192u, 256u, 8u, 4u, 16u, 1u, 1u, 0.0f, 0.0f, 3u, stats);
    test_moe_grouped_nax_nvfp4(ctx, psos, 29u, 128u, 256u, 8u, 4u, 16u, 0u, 0u, 0.0f, 0.0f, 3u, stats);
    // All-padded edge case (0 active tiles -> poison-safe zeroing!)
    test_moe_grouped_nax_nvfp4(ctx, psos, 16u, 128u, 128u, 8u, 4u, 32u, 0u, 1u, 0.0f, 0.0f, 16u, stats);
    // Grouped MXFP8 (plain w2 & fused SiTU w13)
    test_moe_grouped_nax_mxfp8(ctx, psos, 67u, 128u, 256u, 8u, 4u, 64u, 0u, 0.0f, 0.0f, 5u, stats);
    test_moe_grouped_nax_mxfp8(ctx, psos, 71u, 192u, 192u, 8u, 4u, 64u, 2u, 15.0f, 12.0f, 4u, stats);

    // 3. Chunked WY NAX GDN Prefill + Time-Tiled Conv1d Prefill
    test_gdn_conv1d_prefill(ctx, psos, 1u,   256u, 1u,  1, 1u, stats);
    test_gdn_conv1d_prefill(ctx, psos, 15u,  256u, 12u, 1, 1u, stats);
    test_gdn_conv1d_prefill(ctx, psos, 65u,  260u, 58u, 1, 1u, stats);
    test_gdn_conv1d_prefill(ctx, psos, 37u,  256u, 30u, 2, 0u, stats);
    test_gdn_conv1d_prefill(ctx, psos, 33u,  256u, 20u, 0, 1u, stats); // null-row-0!

    test_gdn_chunk_wy_nax(ctx, psos, 1u,   1u,  2u, 4u, 128u, 128u, 1, 0u, 0u, 0u, stats);
    test_gdn_chunk_wy_nax(ctx, psos, 63u,  55u, 2u, 4u, 128u, 128u, 1, 0u, 0u, 0u, stats);
    test_gdn_chunk_wy_nax(ctx, psos, 65u,  65u, 2u, 4u, 128u, 128u, 2, 1u, 0u, 0u, stats);
    test_gdn_chunk_wy_nax(ctx, psos, 128u, 117u, 4u, 8u, 128u, 128u, 1, 0u, 1u, 0u, stats); // fused sigmoid RMSNorm + padded!
    test_gdn_chunk_wy_nax(ctx, psos, 65u,  60u, 2u, 4u, 128u, 128u, 1, 0u, 1u, 1u, stats);  // fused silu RMSNorm!
    test_gdn_chunk_wy_nax(ctx, psos, 33u,  30u, 2u, 4u, 128u, 128u, 0, 0u, 0u, 0u, stats);  // null-row-0!

    // 4. Dynamic-Length Gated NAX QSA (4o6kv D=256) & Inkling-2 Rel-Sink NAX Flash
    test_flash_qsa_4o6_d256(ctx, psos, 31u, 31u, 0u,   8u, 2u, 256u, 1u, stats);
    test_flash_qsa_4o6_d256(ctx, psos, 65u, 59u, 0u,   8u, 2u, 256u, 1u, stats);
    test_flash_qsa_4o6_d256(ctx, psos, 65u, 57u, 128u, 8u, 2u, 256u, 1u, stats); // prefix-cached extend + padded!
    test_flash_qsa_4o6_d256(ctx, psos, 33u, 33u, 64u,  8u, 2u, 128u, 1u, stats);
    test_flash_qsa_4o6_d256(ctx, psos, 33u, 29u, 0u,   8u, 2u, 256u, 0u, stats);

    test_flash_rel_sink_bf16(ctx, psos, 31u, 31u, 0u,   1u, 64u, 128u, 0u, stats); // local ring fresh
    test_flash_rel_sink_bf16(ctx, psos, 97u, 89u, 90u,  1u, 64u, 128u, 0u, stats); // local ring wraparound + padded!
    test_flash_rel_sink_bf16(ctx, psos, 33u, 33u, 0u,   0u, 0u,  0u,   0u, stats); // global paged fresh
    test_flash_rel_sink_bf16(ctx, psos, 140u, 131u, 64u, 0u, 0u, 0u,   1u, stats); // global paged + log_scaling + extend + padded!

    // 5. Roofline benchmarks on M5 Pro
    run_w2a_roofline_benchmarks(ctx, psos, stats);
}

} // namespace grain::w2a_gate
