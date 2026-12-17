#pragma once

#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/m3_spec_loop.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace grain::m3_gate {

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

inline double ref_safe_tanh(double z) {
    if (z >= 20.0) return 1.0;
    if (z <= -20.0) return -1.0;
    return std::tanh(z);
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
    double max_rel = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const float gf = bf16_to_float(got_bf16[static_cast<size_t>(m) * stride + n]);
            const double e = expected[static_cast<size_t>(m) * N + n];
            if (std::isfinite(gf)) {
                const double d = std::fabs(static_cast<double>(gf) - e);
                const double denom = std::max(scale, std::fabs(e));
                max_rel = std::max(max_rel, d / denom);
            }
        }
    }
    const double nrmse = rmse / scale;
    const bool ok = (bad == 0) && (max_rel <= max_norm_tol) && (nrmse <= nrmse_tol);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g max_rel=%.6g (tol %.3g) nrmse=%.6g (tol %.3g)\n",
                    label.c_str(), bad, max_abs, max_rel, max_norm_tol, nrmse, nrmse_tol);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

inline bool check_f32_vs_f64_mat(const std::string& label,
                                 const float* got,
                                 const double* expected,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t stride,
                                 double max_norm_tol,
                                 double nrmse_tol,
                                 GateStatsView stats) {
    if (!verify_guard_f32(got, static_cast<size_t>(M) * stride, kGuardElems)) {
        std::printf("[FAIL] %s: GUARD TAIL CORRUPTED!\n", label.c_str());
        ++stats.failed;
        return false;
    }
    ErrorMetrics em = compare_f32_vs_f64(got, expected, M, N, stride);
    const double scale = std::max(1.0, em.ref_rms);
    const double norm_max = em.max_abs_err / scale;
    const double nrmse = em.rmse / scale;
    const bool ok = (em.nan_or_inf_count == 0) && (norm_max <= max_norm_tol) && (nrmse <= nrmse_tol);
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

// Pack [N, K] into native ModelOpt NVFP4 (FP4 E2M1 + block-16 FP8 E4M3 + FP32 global_scale).
inline void pack_nvfp4_expert_matrix(const float* src,
                                     uint32_t N,
                                     uint32_t K,
                                     float global_scale,
                                     uint8_t* dst_packed,
                                     uint8_t* dst_scales,
                                     std::vector<double>* decoded_out = nullptr) {
    const uint32_t k_padded = grain_s_elems_4bit(K);
    const uint32_t row_bytes = k_padded / 2u;
    const uint32_t scale_stride = k_padded / 16u;
    std::memset(dst_packed, 0, static_cast<size_t>(N) * row_bytes);
    std::memset(dst_scales, 0, static_cast<size_t>(N) * scale_stride);
    if (decoded_out) {
        decoded_out->assign(static_cast<size_t>(N) * K, 0.0);
    }

    const uint32_t num_blocks = K / 16u;
    const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) {
                amax = std::max(amax, std::fabs(src[static_cast<size_t>(n) * K + b * 16u + j] * inv_gs));
            }
            const float sc_raw = std::clamp(amax / 6.0f, 0.0f, GRAIN_FP8_E4M3_MAX);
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
// 1. attn_res_mix_bf16 Gate (FP64 parity, |x|=1e5 outliers, broadcast & per-tok)
// ===========================================================================

inline bool test_attn_res(Metal4Context& ctx,
                          const std::map<std::string, id<MTLComputePipelineState>>& psos,
                          uint32_t M,
                          uint32_t H,
                          uint32_t num_sources,
                          bool broadcast_query,
                          bool outlier_1e5,
                          GateStatsView stats) {
    @autoreleasepool {
        Rng rng(51001ull + M * 37 + H * 19 + num_sources * 7 + (broadcast_query ? 3 : 0) + (outlier_1e5 ? 99 : 0));
        const uint32_t src_stride = H + 5u;
        const uint32_t q_stride = broadcast_query ? 0u : (H + 3u);
        const uint32_t out_stride = H + 7u;
        const float eps = 1e-6f;

        id<MTLBuffer> bufSrc = ctx.alloc_buffer(static_cast<size_t>(num_sources) * M * src_stride * sizeof(uint16_t));
        id<MTLBuffer> bufQ   = ctx.alloc_buffer(static_cast<size_t>(broadcast_query ? 1u : M) * (broadcast_query ? H : q_stride) * sizeof(uint16_t));
        id<MTLBuffer> bufW   = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufOut = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP   = ctx.alloc_buffer(sizeof(GrainAttnResParams));
        ctx.commit_residency();

        auto* pSrc = static_cast<uint16_t*>(bufSrc.contents);
        auto* pQ   = static_cast<uint16_t*>(bufQ.contents);
        auto* pW   = static_cast<float*>(bufW.contents);
        for (uint32_t s = 0; s < num_sources; ++s) {
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t h = 0; h < H; ++h) {
                    float v = rng.uniform_pm1();
                    if (outlier_1e5 && ((s + m + h) % 59u == 0u)) {
                        v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                    }
                    pSrc[(static_cast<size_t>(s) * M + m) * src_stride + h] = float_to_bf16(v);
                }
            }
        }
        const uint32_t q_rows = broadcast_query ? 1u : M;
        const uint32_t q_row_s = broadcast_query ? H : q_stride;
        for (uint32_t m = 0; m < q_rows; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                pQ[static_cast<size_t>(m) * q_row_s + h] = float_to_bf16(0.5f * rng.uniform_pm1());
            }
        }
        for (uint32_t h = 0; h < H; ++h) {
            pW[h] = 0.8f + 0.4f * std::fabs(rng.uniform_pm1());
        }
        poison_bytes(bufOut.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainAttnResParams params{M, H, num_sources, eps, q_stride, src_stride, out_stride, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        auto run_once = [&]() -> bool {
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc setComputePipelineState:psos.at("attn_res_mix_bf16")];
            [ctx.arg_table setAddress:bufSrc.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufW.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            std::string err;
            return ctx.submit_and_wait(err);
        };

        if (!run_once()) {
            std::printf("[FAIL] attn_res_mix_bf16 dispatch failed\n");
            ++stats.failed;
            return false;
        }

        // Poisoned-buffer replay diff check (clean zero vs 0x7FC0_DEAD poisoned -> 0.0 bit-exact diff on active [0..H))
        std::vector<uint16_t> first_out(static_cast<size_t>(M) * out_stride);
        std::memcpy(first_out.data(), bufOut.contents, first_out.size() * sizeof(uint16_t));
        std::memset(bufOut.contents, 0, first_out.size() * sizeof(uint16_t));
        if (!run_once()) {
            std::printf("[FAIL] attn_res_mix_bf16 replay dispatch failed!\n");
            ++stats.failed;
            return false;
        }
        const auto* second_out = static_cast<const uint16_t*>(bufOut.contents);
        for (uint32_t m = 0; m < M; ++m) {
            if (std::memcmp(first_out.data() + static_cast<size_t>(m) * out_stride,
                            second_out + static_cast<size_t>(m) * out_stride,
                            static_cast<size_t>(H) * sizeof(uint16_t)) != 0) {
                std::printf("[FAIL] attn_res_mix_bf16 poisoned replay mismatch at row %u!\n", m);
                ++stats.failed;
                return false;
            }
        }

        // FP64 reference
        std::vector<double> expected(static_cast<size_t>(M) * H, 0.0);
        const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(H));
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<double> scores(num_sources, 0.0);
            const uint32_t qm = broadcast_query ? 0u : m;
            for (uint32_t s = 0; s < num_sources; ++s) {
                double sq = 0.0;
                double dp = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    const double x = static_cast<double>(bf16_to_float(pSrc[(static_cast<size_t>(s) * M + m) * src_stride + h]));
                    const double qv = static_cast<double>(bf16_to_float(pQ[static_cast<size_t>(qm) * q_row_s + h]));
                    sq += x * x;
                    dp += x * static_cast<double>(pW[h]) * qv;
                }
                const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(H) + static_cast<double>(eps));
                scores[s] = dp * inv_rms * inv_sqrt_h;
            }
            double max_sc = scores[0];
            for (uint32_t s = 1; s < num_sources; ++s) max_sc = std::max(max_sc, scores[s]);
            std::vector<double> w(num_sources, 0.0);
            double sum_e = 0.0;
            for (uint32_t s = 0; s < num_sources; ++s) {
                w[s] = std::exp(scores[s] - max_sc);
                sum_e += w[s];
            }
            for (uint32_t s = 0; s < num_sources; ++s) w[s] /= sum_e;
            for (uint32_t h = 0; h < H; ++h) {
                double acc = 0.0;
                for (uint32_t s = 0; s < num_sources; ++s) {
                    acc += w[s] * static_cast<double>(bf16_to_float(pSrc[(static_cast<size_t>(s) * M + m) * src_stride + h]));
                }
                expected[static_cast<size_t>(m) * H + h] = acc;
            }
        }

        std::string lbl = "attn_res(M=" + std::to_string(M) + ",H=" + std::to_string(H) +
                          ",S=" + std::to_string(num_sources) + (outlier_1e5 ? ",1e5)" : ")");
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents),
                                 expected.data(), M, H, out_stride, 2.5e-2, 5e-3, stats);
    }
}

// ===========================================================================
// 2. sconv Gate (static & dynamic, prefill + step continuity, null-row-0 immutable)
// ===========================================================================

inline bool test_sconv(Metal4Context& ctx,
                       const std::map<std::string, id<MTLComputePipelineState>>& psos,
                       uint32_t B,
                       uint32_t T,
                       uint32_t D,
                       bool is_dynamic,
                       bool is_prefill,
                       bool include_null_slot0,
                       GateStatsView stats) {
    @autoreleasepool {
        Rng rng(52001ull + B * 41 + T * 19 + D * 7 + (is_dynamic ? 3 : 0) + (is_prefill ? 11 : 0));
        const uint32_t K = 4u;
        const uint32_t hist_len = K - 1u;
        const uint32_t state_stride_rows = 4u; // deliberately > 3 to test stride
        const uint32_t num_state_rows = B + 2u;
        const uint32_t in_stride = D + 5u;
        const uint32_t out_stride = D + 3u;
        const uint32_t total_rows = B * T;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(total_rows) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufSW = ctx.alloc_buffer(static_cast<size_t>(D) * K * sizeof(uint16_t));
        id<MTLBuffer> bufDW = ctx.alloc_buffer(static_cast<size_t>(total_rows) * D * K * sizeof(uint16_t));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufState = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * state_stride_rows * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufOut = ctx.alloc_buffer(static_cast<size_t>(total_rows) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSconvParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        auto* pSW = static_cast<uint16_t*>(bufSW.contents);
        auto* pDW = static_cast<uint16_t*>(bufDW.contents);
        auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
        auto* pState = static_cast<uint16_t*>(bufState.contents);

        for (size_t i = 0; i < static_cast<size_t>(total_rows) * in_stride; ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1());
        }
        for (size_t i = 0; i < static_cast<size_t>(D) * K; ++i) {
            pSW[i] = float_to_bf16(0.4f * rng.uniform_pm1());
        }
        for (size_t i = 0; i < static_cast<size_t>(total_rows) * D * K; ++i) {
            pDW[i] = float_to_bf16(0.2f * rng.uniform_pm1());
        }
        for (uint32_t b = 0; b < B; ++b) {
            pSlots[b] = (include_null_slot0 && b == 0u) ? 0 : static_cast<int32_t>(b + 1u);
        }

        // Fill slot 0 with sentinel pattern to verify STRICT null-row-0 immutability!
        const size_t slot_elems = static_cast<size_t>(state_stride_rows) * D;
        poison_bytes(bufState.contents, static_cast<size_t>(num_state_rows) * slot_elems * sizeof(uint16_t) + kGuardBytes);
        std::vector<uint16_t> null_sentinel(slot_elems);
        for (size_t i = 0; i < slot_elems; ++i) {
            null_sentinel[i] = static_cast<uint16_t>(0x3C00u ^ (i & 0xFFu));
            pState[i] = null_sentinel[i];
        }
        // Populate non-null slots with valid initial BF16 state for step mode
        std::vector<double> ref_state(static_cast<size_t>(num_state_rows) * hist_len * D, 0.0);
        for (uint32_t s = 1; s < num_state_rows; ++s) {
            for (uint32_t r = 0; r < hist_len; ++r) {
                for (uint32_t d = 0; d < D; ++d) {
                    const uint16_t v = float_to_bf16(0.5f * rng.uniform_pm1());
                    pState[(static_cast<size_t>(s) * state_stride_rows + r) * D + d] = v;
                    ref_state[(static_cast<size_t>(s) * hist_len + r) * D + d] = static_cast<double>(bf16_to_float(v));
                }
            }
        }
        poison_bytes(bufOut.contents, static_cast<size_t>(total_rows) * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainSconvParams params{B, T, D, K, is_dynamic ? 1u : 0u, state_stride_rows, 0u, num_state_rows, in_stride, out_stride, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(is_prefill ? "sconv_prefill_bf16" : "sconv_step_bf16")];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufSW.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufDW.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufState.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
        [enc setArgumentTable:ctx.arg_table];
        if (is_prefill) {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(D, 256u), grain_div_ceil_u32(T, 16u), B)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(D, 256u), B, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] sconv dispatch failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        // Verify STRICT null-row-0 immutability!
        if (std::memcmp(pState, null_sentinel.data(), slot_elems * sizeof(uint16_t)) != 0) {
            std::printf("[FAIL] sconv(%s): NULL ROW 0 WAS MODIFIED!\n", is_prefill ? "prefill" : "step");
            ++stats.failed;
            return false;
        }
        if (!verify_guard_bytes(bufState.contents, static_cast<size_t>(num_state_rows) * slot_elems * sizeof(uint16_t), kGuardBytes)) {
            std::printf("[FAIL] sconv state guard tail corrupted!\n");
            ++stats.failed;
            return false;
        }

        // FP64 reference
        std::vector<double> expected_out(static_cast<size_t>(total_rows) * D, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            const int32_t slot = pSlots[b];
            const bool valid_slot = (slot > 0 && static_cast<uint32_t>(slot) < num_state_rows);
            for (uint32_t d = 0; d < D; ++d) {
                double h[3] = {0.0, 0.0, 0.0};
                if (!is_prefill && valid_slot) {
                    for (uint32_t r = 0; r < hist_len; ++r) {
                        h[r] = ref_state[(static_cast<size_t>(slot) * hist_len + r) * D + d];
                    }
                }
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t row_idx = b * T + t;
                    const double xc = static_cast<double>(bf16_to_float(pX[static_cast<size_t>(row_idx) * in_stride + d]));
                    double acc = 0.0;
                    for (uint32_t k = 0; k < hist_len; ++k) {
                        double w = static_cast<double>(bf16_to_float(pSW[static_cast<size_t>(d) * K + k]));
                        if (is_dynamic) {
                            w += static_cast<double>(bf16_to_float(pDW[(static_cast<size_t>(row_idx) * D + d) * K + k]));
                        }
                        acc += h[k] * w;
                    }
                    double wc = static_cast<double>(bf16_to_float(pSW[static_cast<size_t>(d) * K + hist_len]));
                    if (is_dynamic) {
                        wc += static_cast<double>(bf16_to_float(pDW[(static_cast<size_t>(row_idx) * D + d) * K + hist_len]));
                    }
                    acc += xc * wc;
                    expected_out[static_cast<size_t>(row_idx) * D + d] = acc;
                    h[0] = h[1];
                    h[1] = h[2];
                    h[2] = xc;
                }
                if (valid_slot) {
                    for (uint32_t r = 0; r < hist_len; ++r) {
                        const uint16_t got_s = pState[(static_cast<size_t>(slot) * state_stride_rows + r) * D + d];
                        const double exp_s = h[r];
                        if (std::fabs(static_cast<double>(bf16_to_float(got_s)) - exp_s) > 1e-2) {
                            std::printf("[FAIL] sconv state mismatch at slot=%d r=%u d=%u\n", slot, r, d);
                            ++stats.failed;
                            return false;
                        }
                    }
                }
            }
        }

        std::string lbl = std::string(is_prefill ? "sconv_prefill" : "sconv_step") +
                          (is_dynamic ? "_dyn(" : "_static(") + std::to_string(B) + "," +
                          std::to_string(T) + "," + std::to_string(D) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents),
                                 expected_out.data(), total_rows, D, out_stride, 2e-2, 5e-3, stats);
    }
}

// ===========================================================================
// 3. loop_controller Gate (gate, qk_l2_clip_value_norm, logit_softcap)
// ===========================================================================

inline bool test_loop_controller_gate(Metal4Context& ctx,
                                      const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                      uint32_t M,
                                      uint32_t H,
                                      uint32_t pass_idx,
                                      uint32_t rank,
                                      bool outlier_1e5,
                                      GateStatsView stats) {
    @autoreleasepool {
        Rng rng(53001ull + M * 37 + H * 19 + pass_idx * 13 + rank * 7);
        const uint32_t num_passes = 3u;
        const uint32_t in_stride = H + 5u;
        const uint32_t out_stride = H + 7u;

        id<MTLBuffer> bufPrev = ctx.alloc_buffer(static_cast<size_t>(M) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufCur  = ctx.alloc_buffer(static_cast<size_t>(M) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufDown = ctx.alloc_buffer(static_cast<size_t>(M) * rank * sizeof(uint16_t));
        id<MTLBuffer> bufGW   = ctx.alloc_buffer(static_cast<size_t>(num_passes) * H * rank * sizeof(uint16_t));
        id<MTLBuffer> bufFW   = ctx.alloc_buffer(static_cast<size_t>(num_passes) * H * rank * sizeof(uint16_t));
        id<MTLBuffer> bufGB   = ctx.alloc_buffer(static_cast<size_t>(num_passes) * H * sizeof(float));
        id<MTLBuffer> bufFB   = ctx.alloc_buffer(static_cast<size_t>(num_passes) * H * sizeof(float));
        id<MTLBuffer> bufOut  = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP    = ctx.alloc_buffer(sizeof(GrainLoopControllerParams));
        ctx.commit_residency();

        auto* pPrev = static_cast<uint16_t*>(bufPrev.contents);
        auto* pCur  = static_cast<uint16_t*>(bufCur.contents);
        auto* pDown = static_cast<uint16_t*>(bufDown.contents);
        auto* pGW   = static_cast<uint16_t*>(bufGW.contents);
        auto* pFW   = static_cast<uint16_t*>(bufFW.contents);
        auto* pGB   = static_cast<float*>(bufGB.contents);
        auto* pFB   = static_cast<float*>(bufFB.contents);

        for (size_t i = 0; i < static_cast<size_t>(M) * in_stride; ++i) {
            float v1 = rng.uniform_pm1();
            float v2 = rng.uniform_pm1();
            if (outlier_1e5 && (i % 71u == 0u)) {
                v1 *= 1e5f;
                v2 *= 1e5f;
            }
            pPrev[i] = float_to_bf16(v1);
            pCur[i] = float_to_bf16(v2);
        }
        const float down_scale = 1.0f / std::sqrt(static_cast<float>(rank));
        for (size_t i = 0; i < static_cast<size_t>(M) * rank; ++i) {
            pDown[i] = float_to_bf16(rng.uniform_pm1() * (outlier_1e5 && (i % 29u == 0u) ? 50.0f : 1.0f));
        }
        for (size_t i = 0; i < static_cast<size_t>(num_passes) * H * rank; ++i) {
            pGW[i] = float_to_bf16(rng.uniform_pm1() * down_scale);
            pFW[i] = float_to_bf16(rng.uniform_pm1() * down_scale);
        }
        for (size_t i = 0; i < static_cast<size_t>(num_passes) * H; ++i) {
            pGB[i] = 0.25f * rng.uniform_pm1();
            pFB[i] = 0.25f * rng.uniform_pm1();
        }
        poison_bytes(bufOut.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainLoopControllerParams params{M, H, pass_idx, rank, 1e-6f, 0.0f, 0.0f, 30.0f, 0u, 0u, 0u, 0u, 0u, in_stride, out_stride, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("loop_controller_gate_bf16")];
        [ctx.arg_table setAddress:bufPrev.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufCur.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufDown.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufGW.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufFW.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGB.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufFB.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] loop_controller_gate_bf16 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> expected(static_cast<size_t>(M) * H, 0.0);
        const size_t pw_base = static_cast<size_t>(pass_idx) * H * rank;
        const size_t pb_base = static_cast<size_t>(pass_idx) * H;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                double gl = pGB[pb_base + h];
                double fl = pFB[pb_base + h];
                for (uint32_t r = 0; r < rank; ++r) {
                    const double dv = static_cast<double>(bf16_to_float(pDown[static_cast<size_t>(m) * rank + r]));
                    gl += static_cast<double>(bf16_to_float(pGW[pw_base + static_cast<size_t>(h) * rank + r])) * dv;
                    fl += static_cast<double>(bf16_to_float(pFW[pw_base + static_cast<size_t>(h) * rank + r])) * dv;
                }
                const double g = ref_sigmoid(gl);
                const double f = ref_sigmoid(fl);
                const double prev_v = static_cast<double>(bf16_to_float(pPrev[static_cast<size_t>(m) * in_stride + h]));
                const double cur_v  = static_cast<double>(bf16_to_float(pCur[static_cast<size_t>(m) * in_stride + h]));
                expected[static_cast<size_t>(m) * H + h] = f * prev_v + g * cur_v;
            }
        }

        std::string lbl = "loop_ctrl_gate(M=" + std::to_string(M) + ",H=" + std::to_string(H) +
                          ",p=" + std::to_string(pass_idx) + ",r=" + std::to_string(rank) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents),
                                 expected.data(), M, H, out_stride, 2.5e-2, 5e-3, stats);
    }
}

inline bool test_qk_l2_clip_value_norm(Metal4Context& ctx,
                                       const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                       uint32_t M,
                                       uint32_t Hq,
                                       uint32_t Hkv,
                                       uint32_t D,
                                       bool use_learned_scale,
                                       bool outlier_1e5,
                                       GateStatsView stats) {
    @autoreleasepool {
        Rng rng(53501ull + M * 31 + Hq * 13 + Hkv * 7 + D);
        const uint32_t q_stride = Hq * D + 4u;
        const uint32_t kv_stride = Hkv * D;
        const float eps = 1e-6f;
        const float qk_clip = 5.0f;
        const float rel_clip = 4.0f;

        id<MTLBuffer> bufQin  = ctx.alloc_buffer(static_cast<size_t>(M) * q_stride * sizeof(uint16_t));
        id<MTLBuffer> bufKin  = ctx.alloc_buffer(static_cast<size_t>(M) * kv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufVin  = ctx.alloc_buffer(static_cast<size_t>(M) * kv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufQS   = ctx.alloc_buffer(static_cast<size_t>(Hq) * D * sizeof(float));
        id<MTLBuffer> bufKS   = ctx.alloc_buffer(static_cast<size_t>(Hkv) * D * sizeof(float));
        id<MTLBuffer> bufQout = ctx.alloc_buffer(static_cast<size_t>(M) * q_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufKout = ctx.alloc_buffer(static_cast<size_t>(M) * kv_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufVout = ctx.alloc_buffer(static_cast<size_t>(M) * kv_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP    = ctx.alloc_buffer(sizeof(GrainLoopControllerParams));
        ctx.commit_residency();

        auto fill_bf16 = [&](uint16_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                float v = 2.0f * rng.uniform_pm1();
                if (outlier_1e5 && (i % 53u == 0u)) v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                dst[i] = float_to_bf16(v);
            }
        };
        auto* pQin = static_cast<uint16_t*>(bufQin.contents);
        auto* pKin = static_cast<uint16_t*>(bufKin.contents);
        auto* pVin = static_cast<uint16_t*>(bufVin.contents);
        auto* pQS  = static_cast<float*>(bufQS.contents);
        auto* pKS  = static_cast<float*>(bufKS.contents);
        fill_bf16(pQin, static_cast<size_t>(M) * q_stride);
        fill_bf16(pKin, static_cast<size_t>(M) * kv_stride);
        fill_bf16(pVin, static_cast<size_t>(M) * kv_stride);
        for (size_t i = 0; i < static_cast<size_t>(Hq) * D; ++i) pQS[i] = 0.7f + 0.6f * std::fabs(rng.uniform_pm1());
        for (size_t i = 0; i < static_cast<size_t>(Hkv) * D; ++i) pKS[i] = 0.7f + 0.6f * std::fabs(rng.uniform_pm1());

        poison_bytes(bufQout.contents, static_cast<size_t>(M) * q_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufKout.contents, static_cast<size_t>(M) * kv_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufVout.contents, static_cast<size_t>(M) * kv_stride * sizeof(uint16_t) + kGuardBytes);

        GrainLoopControllerParams params{
            M, 0u, 0u, 0u, eps, qk_clip, rel_clip, 0.0f,
            Hq, Hkv, D, 0u, 0u, q_stride, q_stride, use_learned_scale ? 1u : 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("qk_l2_clip_value_norm_bf16")];
        [ctx.arg_table setAddress:bufQin.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufKin.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufVin.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufQS.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufKS.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufQout.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufKout.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufVout.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + 2u * Hkv, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] qk_l2_clip_value_norm_bf16 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> expQ(static_cast<size_t>(M) * Hq * D, 0.0);
        std::vector<double> expK(static_cast<size_t>(M) * Hkv * D, 0.0);
        std::vector<double> expV(static_cast<size_t>(M) * Hkv * D, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < Hq; ++h) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const double x = static_cast<double>(bf16_to_float(pQin[static_cast<size_t>(m) * q_stride + h * D + d]));
                    sq += x * x;
                }
                const double norm = std::sqrt(sq + eps);
                const double mult = (norm > qk_clip) ? (qk_clip / norm) : 1.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const double x = static_cast<double>(bf16_to_float(pQin[static_cast<size_t>(m) * q_stride + h * D + d]));
                    expQ[(static_cast<size_t>(m) * Hq + h) * D + d] = x * mult * (use_learned_scale ? pQS[h * D + d] : 1.0);
                }
            }
            for (uint32_t h = 0; h < Hkv; ++h) {
                double sqK = 0.0, sqV = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    const double xk = static_cast<double>(bf16_to_float(pKin[static_cast<size_t>(m) * kv_stride + h * D + d]));
                    const double xv = static_cast<double>(bf16_to_float(pVin[static_cast<size_t>(m) * kv_stride + h * D + d]));
                    sqK += xk * xk;
                    sqV += xv * xv;
                }
                const double normK = std::sqrt(sqK + eps);
                const double multK = (normK > rel_clip) ? (rel_clip / normK) : 1.0;
                const double inv_rmsV = 1.0 / std::sqrt(sqV / static_cast<double>(D) + eps);
                for (uint32_t d = 0; d < D; ++d) {
                    const double xk = static_cast<double>(bf16_to_float(pKin[static_cast<size_t>(m) * kv_stride + h * D + d]));
                    const double xv = static_cast<double>(bf16_to_float(pVin[static_cast<size_t>(m) * kv_stride + h * D + d]));
                    expK[(static_cast<size_t>(m) * Hkv + h) * D + d] = xk * multK * (use_learned_scale ? pKS[h * D + d] : 1.0);
                    expV[(static_cast<size_t>(m) * Hkv + h) * D + d] = xv * inv_rmsV;
                }
            }
        }

        bool okQ = check_bf16_vs_f64("qk_l2_clip_Q", static_cast<const uint16_t*>(bufQout.contents),
                                     expQ.data(), M, Hq * D, q_stride, 2e-2, 5e-3, stats);
        bool okK = check_bf16_vs_f64("qk_l2_clip_K", static_cast<const uint16_t*>(bufKout.contents),
                                     expK.data(), M, Hkv * D, kv_stride, 2e-2, 5e-3, stats);
        bool okV = check_bf16_vs_f64("qk_l2_clip_V_nogamma", static_cast<const uint16_t*>(bufVout.contents),
                                     expV.data(), M, Hkv * D, kv_stride, 2e-2, 5e-3, stats);
        return okQ && okK && okV;
    }
}

inline bool test_logit_softcap(Metal4Context& ctx,
                               const std::map<std::string, id<MTLComputePipelineState>>& psos,
                               uint32_t M,
                               uint32_t vocab_size,
                               uint32_t valid_vocab_size,
                               float softcap,
                               GateStatsView stats) {
    @autoreleasepool {
        Rng rng(53801ull + M * 19 + vocab_size);
        const uint32_t in_stride = vocab_size + 3u;
        const uint32_t out_stride = vocab_size + 5u;

        id<MTLBuffer> bufIn  = ctx.alloc_buffer(static_cast<size_t>(M) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufOut = ctx.alloc_buffer((static_cast<size_t>(M) * out_stride + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP   = ctx.alloc_buffer(sizeof(GrainLoopControllerParams));
        ctx.commit_residency();

        auto* pIn = static_cast<uint16_t*>(bufIn.contents);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t v = 0; v < vocab_size; ++v) {
                float x = 25.0f * rng.uniform_pm1();
                if (v == 5u) x = -INFINITY; // Explicit -inf preservation check!
                if (v == 7u) x = 1e5f;      // Explicit +1e5 outlier -> +softcap!
                if (v == 9u) x = -1e5f;     // Explicit -1e5 outlier -> -softcap!
                if (v >= valid_vocab_size) x = 42.0f; // Padded vocab MUST become -inf!
                pIn[static_cast<size_t>(m) * in_stride + v] = float_to_bf16(x);
            }
        }
        poison_f32(bufOut.contents, static_cast<size_t>(M) * out_stride + kGuardElems);

        GrainLoopControllerParams params{
            M, 0u, 0u, 0u, 1e-6f, 0.0f, 0.0f, softcap,
            0u, 0u, 0u, vocab_size, valid_vocab_size, in_stride, out_stride, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("logit_softcap_bf16_to_f32")];
        [ctx.arg_table setAddress:bufIn.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:2];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(vocab_size, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] logit_softcap_bf16_to_f32 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }
        if (!verify_guard_f32(bufOut.contents, static_cast<size_t>(M) * out_stride, kGuardElems)) {
            std::printf("[FAIL] logit_softcap guard corrupted!\n");
            ++stats.failed;
            return false;
        }

        const auto* got = static_cast<const float*>(bufOut.contents);
        double max_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t v = 0; v < vocab_size; ++v) {
                const float g = got[static_cast<size_t>(m) * out_stride + v];
                const float x = bf16_to_float(pIn[static_cast<size_t>(m) * in_stride + v]);
                if (v >= valid_vocab_size || (std::isinf(x) && x < 0.0f)) {
                    if (!(std::isinf(g) && g < 0.0f)) {
                        std::printf("[FAIL] logit_softcap(m=%u,v=%u): expected -inf, got %.6g\n", m, v, g);
                        ++stats.failed;
                        return false;
                    }
                } else {
                    const double exp_v = (softcap > 0.0f)
                        ? (static_cast<double>(softcap) * ref_safe_tanh(static_cast<double>(x) / static_cast<double>(softcap)))
                        : static_cast<double>(x);
                    if (!std::isfinite(g)) {
                        std::printf("[FAIL] logit_softcap(m=%u,v=%u): non-finite output!\n", m, v);
                        ++stats.failed;
                        return false;
                    }
                    max_err = std::max(max_err, std::fabs(static_cast<double>(g) - exp_v));
                }
            }
        }
        if (max_err > 1e-4) {
            std::printf("[FAIL] logit_softcap max_err=%.6g\n", max_err);
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

// ===========================================================================
// 4. situ_moe Gate (router_topk_bias_bf16, situ_activation_bf16, moe_nvfp4_w4a16)
// ===========================================================================

inline bool test_situ_router(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             uint32_t M,
                             uint32_t E,
                             uint32_t top_k,
                             bool use_sigmoid,
                             bool has_bias,
                             bool force_ties,
                             GateStatsView stats) {
    @autoreleasepool {
        Rng rng(54001ull + M * 37 + E * 13 + top_k * 7 + (use_sigmoid ? 1 : 0));
        const uint32_t stride = E + 3u;
        id<MTLBuffer> bufL = ctx.alloc_buffer(static_cast<size_t>(M) * stride * sizeof(uint16_t));
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(E) * sizeof(float));
        id<MTLBuffer> bufIds = ctx.alloc_buffer((static_cast<size_t>(M) * top_k + kGuardElems) * sizeof(int32_t));
        id<MTLBuffer> bufWts = ctx.alloc_buffer((static_cast<size_t>(M) * top_k + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSituMoeParams));
        ctx.commit_residency();

        auto* pL = static_cast<uint16_t*>(bufL.contents);
        auto* pB = static_cast<float*>(bufB.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * stride; ++i) pL[i] = float_to_bf16(3.0f * rng.uniform_pm1());
        for (uint32_t e = 0; e < E; ++e) pB[e] = 0.5f * rng.uniform_pm1();
        if (force_ties && E >= 8u) {
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t e : {2u, 4u, 6u, E - 1u}) {
                    pL[static_cast<size_t>(m) * stride + e] = float_to_bf16(8.0f);
                    pB[e] = 0.25f;
                }
            }
        }
        poison_f32(bufIds.contents, static_cast<size_t>(M) * top_k + kGuardElems);
        poison_f32(bufWts.contents, static_cast<size_t>(M) * top_k + kGuardElems);

        GrainSituMoeParams params{
            M, 0u, 0u, E, top_k, has_bias ? 1u : 0u, 16u, 0u,
            stride, 0u, 0u, use_sigmoid ? 1u : 0u, 1u, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("router_topk_bias_bf16")];
        [ctx.arg_table setAddress:bufL.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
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
            std::printf("[FAIL] router_topk_bias_bf16 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }
        if (!verify_guard_f32(bufIds.contents, static_cast<size_t>(M) * top_k, kGuardElems) ||
            !verify_guard_f32(bufWts.contents, static_cast<size_t>(M) * top_k, kGuardElems)) {
            std::printf("[FAIL] router_topk_bias_bf16 guard corrupted!\n");
            ++stats.failed;
            return false;
        }

        const auto* got_ids = static_cast<const int32_t*>(bufIds.contents);
        const auto* got_wts = static_cast<const float*>(bufWts.contents);
        std::vector<double> ref_wts(static_cast<size_t>(M) * top_k, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, int32_t>> scored(E);
            for (uint32_t e = 0; e < E; ++e) {
                float v = bf16_to_float(pL[static_cast<size_t>(m) * stride + e]) + (has_bias ? pB[e] : 0.0f);
                scored[e] = {v, static_cast<int32_t>(e)};
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            double sum_w = 0.0;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (got_ids[static_cast<size_t>(m) * top_k + k] != scored[k].second) {
                    std::printf("[FAIL] router_topk_bias_bf16 id mismatch m=%u k=%u\n", m, k);
                    ++stats.failed;
                    return false;
                }
                const double w = use_sigmoid
                    ? ref_sigmoid(scored[k].first)
                    : std::exp(static_cast<double>(scored[k].first) - static_cast<double>(scored[0].first));
                ref_wts[static_cast<size_t>(m) * top_k + k] = w;
                sum_w += w;
            }
            for (uint32_t k = 0; k < top_k; ++k) ref_wts[static_cast<size_t>(m) * top_k + k] /= sum_w;
        }
        return check_f32_vs_f64_mat("router_topk_bias_bf16", got_wts, ref_wts.data(), M, top_k, top_k, 1e-4, 5e-5, stats);
    }
}

inline bool test_situ_activation(Metal4Context& ctx,
                                 const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                 uint32_t M,
                                 uint32_t N,
                                 bool fused_w13,
                                 bool outlier_1e5,
                                 GateStatsView stats) {
    @autoreleasepool {
        Rng rng(54201ull + M * 19 + N * 7 + (fused_w13 ? 1 : 0));
        const uint32_t a_stride = (fused_w13 ? 2u * N : N) + 5u;
        const uint32_t c_stride = N + 3u;

        id<MTLBuffer> bufG = ctx.alloc_buffer(static_cast<size_t>(M) * a_stride * sizeof(uint16_t));
        id<MTLBuffer> bufU = ctx.alloc_buffer(static_cast<size_t>(M) * a_stride * sizeof(uint16_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * c_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSituMoeParams));
        ctx.commit_residency();

        auto* pG = static_cast<uint16_t*>(bufG.contents);
        auto* pU = static_cast<uint16_t*>(bufU.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * a_stride; ++i) {
            float gv = 4.0f * rng.uniform_pm1();
            if (outlier_1e5 && (i % 47u == 0u)) gv = -1e5f;
            if (outlier_1e5 && (i % 61u == 0u)) gv = 1e5f;
            pG[i] = float_to_bf16(gv);
            pU[i] = float_to_bf16(2.0f * rng.uniform_pm1());
        }
        poison_bytes(bufO.contents, static_cast<size_t>(M) * c_stride * sizeof(uint16_t) + kGuardBytes);

        GrainSituMoeParams params{M, N, 0u, 0u, 1u, 0u, 16u, 0u, a_stride, 0u, c_stride, 0u, 0u, 0u, fused_w13 ? 1u : 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("situ_activation_bf16")];
        [ctx.arg_table setAddress:bufG.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufU.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] situ_activation_bf16 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> exp_o(static_cast<size_t>(M) * N, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < N; ++i) {
                const double g = static_cast<double>(bf16_to_float(pG[static_cast<size_t>(m) * a_stride + i]));
                const double u = fused_w13
                    ? static_cast<double>(bf16_to_float(pG[static_cast<size_t>(m) * a_stride + N + i]))
                    : static_cast<double>(bf16_to_float(pU[static_cast<size_t>(m) * a_stride + i]));
                exp_o[static_cast<size_t>(m) * N + i] = (g * ref_sigmoid(g)) * u;
            }
        }
        std::string lbl = std::string("situ_act_") + (fused_w13 ? "w13(" : "sep(") +
                          std::to_string(M) + "," + std::to_string(N) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 exp_o.data(), M, N, c_stride, 2e-2, 5e-3, stats);
    }
}

inline bool test_moe_nvfp4(Metal4Context& ctx,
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
        Rng rng(54501ull + M * 41 + N * 17 + K * 7 + E * 3 + (is_prefill ? 9 : 0) + (outlier_1e5 ? 99 : 0));
        const uint32_t total_rows = M * top_k;
        const uint32_t a_rows = is_fc2 ? total_rows : M;
        const uint32_t a_stride = K + 4u;
        const uint32_t k_padded = grain_s_elems_4bit(K);
        const uint32_t b_row_bytes = k_padded / 2u;
        const uint32_t b_scale_stride = k_padded / 16u;
        const uint32_t c_stride = N + 3u;

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(a_rows) * a_stride * sizeof(uint16_t));
        id<MTLBuffer> bufW = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_row_bytes);
        id<MTLBuffer> bufS = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_scale_stride);
        id<MTLBuffer> bufGS = ctx.alloc_buffer(static_cast<size_t>(E) * sizeof(float));
        id<MTLBuffer> bufBias = ctx.alloc_buffer(static_cast<size_t>(E) * N * sizeof(uint16_t));
        id<MTLBuffer> bufEids = ctx.alloc_buffer(static_cast<size_t>(total_rows) * sizeof(int32_t));
        id<MTLBuffer> bufAmap = ctx.alloc_buffer(static_cast<size_t>(total_rows) * sizeof(int32_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer((static_cast<size_t>(total_rows) * c_stride + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSituMoeParams));
        ctx.commit_residency();

        auto* pA = static_cast<uint16_t*>(bufA.contents);
        auto* pGS = static_cast<float*>(bufGS.contents);
        auto* pBias = static_cast<uint16_t*>(bufBias.contents);
        auto* pEids = static_cast<int32_t*>(bufEids.contents);
        auto* pAmap = static_cast<int32_t*>(bufAmap.contents);

        for (uint32_t r = 0; r < a_rows; ++r) {
            for (uint32_t k = 0; k < K; ++k) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && ((r + k) % 53u == 0u)) v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                pA[static_cast<size_t>(r) * a_stride + k] = float_to_bf16(v);
            }
        }

        std::vector<std::vector<double>> decoded_experts(E);
        std::vector<float> tmp_w(static_cast<size_t>(N) * K);
        for (uint32_t e = 0; e < E; ++e) {
            pGS[e] = 0.25f + 0.15f * static_cast<float>((e % 5u) + 1u); // Distinct per-expert weight_scale_2!
            for (size_t i = 0; i < tmp_w.size(); ++i) tmp_w[i] = 1.5f * rng.uniform_pm1();
            pack_nvfp4_expert_matrix(
                tmp_w.data(), N, K, pGS[e],
                static_cast<uint8_t*>(bufW.contents) + static_cast<size_t>(e) * N * b_row_bytes,
                static_cast<uint8_t*>(bufS.contents) + static_cast<size_t>(e) * N * b_scale_stride,
                &decoded_experts[e]);
            for (uint32_t n = 0; n < N; ++n) {
                pBias[static_cast<size_t>(e) * N + n] = float_to_bf16(0.3f * rng.uniform_pm1());
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t r = m * top_k + k;
                pEids[r] = static_cast<int32_t>((m * 3u + k * 5u) % E);
                pAmap[r] = is_fc2 ? static_cast<int32_t>(r) : static_cast<int32_t>(m);
            }
        }
        // Inject one skipped row when total_rows > 4 to verify poisoned-output zeroing
        if (total_rows > 4u) {
            pEids[total_rows - 1u] = -1;
        }
        poison_f32(bufC.contents, static_cast<size_t>(total_rows) * c_stride + kGuardElems);

        GrainSituMoeParams params{
            M, N, K, E, top_k, 0u, 16u, k_padded,
            a_stride, b_scale_stride, c_stride, 0u, 0u, has_bias ? 1u : 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(is_prefill ? "moe_nvfp4_w4a16_prefill" : "moe_nvfp4_w4a16_decode_bm1")];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufS.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufGS.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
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
            std::printf("[FAIL] moe_nvfp4 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> C_ref(static_cast<size_t>(total_rows) * N, 0.0);
        for (uint32_t r = 0; r < total_rows; ++r) {
            const int32_t eid = pEids[r];
            const int32_t ar = pAmap[r];
            if (eid < 0 || static_cast<uint32_t>(eid) >= E || ar < 0) continue;
            const auto& W_e = decoded_experts[static_cast<uint32_t>(eid)];
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(bf16_to_float(pA[static_cast<size_t>(ar) * a_stride + k])) *
                           W_e[static_cast<size_t>(n) * K + k];
                }
                if (has_bias) {
                    acc += static_cast<double>(bf16_to_float(pBias[static_cast<size_t>(eid) * N + n]));
                }
                C_ref[static_cast<size_t>(r) * N + n] = acc;
            }
        }

        std::string lbl = std::string(is_prefill ? "moe_nvfp4_prefill(" : "moe_nvfp4_decode(") +
                          std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) +
                          (outlier_1e5 ? ",1e5)" : ")");
        const double norm_tol = is_prefill ? 2e-2 : 5e-3;
        const double nrmse_tol = is_prefill ? 5e-3 : 1e-3;
        return check_f32_vs_f64_mat(lbl, static_cast<const float*>(bufC.contents),
                                    C_ref.data(), total_rows, N, c_stride, norm_tol, nrmse_tol, stats);
    }
}

// ===========================================================================
// 5. ring_verify 3-launch Gate (greedy + Philox B=1 vs B=4 + wraparound 8+4->2 + null-row-0)
// ===========================================================================

inline bool test_ring_verify_pipeline(Metal4Context& ctx,
                                      const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                      GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = 4u;
        const uint32_t K_max = 7u;
        const uint32_t cap = 10u;
        const uint32_t vocab_size = 200192u;
        const uint32_t valid_vocab_size = 200058u;
        const uint32_t logits_stride = vocab_size;
        const uint32_t num_state_rows = 8u;

        // Test A: Greedy verify + padded vocab masking + wraparound 8+4->2 mod 10 + null-row-0 immutability!
        {
            const uint32_t total_logit_rows = B * (K_max + 1u);
            id<MTLBuffer> bufLogits = ctx.alloc_buffer(static_cast<size_t>(total_logit_rows) * logits_stride * sizeof(float));
            id<MTLBuffer> bufDrafts = ctx.alloc_buffer(static_cast<size_t>(B) * K_max * sizeof(int32_t));
            id<MTLBuffer> bufDProbs = ctx.alloc_buffer(static_cast<size_t>(B) * K_max * sizeof(float));
            id<MTLBuffer> bufDCount = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(uint32_t));
            id<MTLBuffer> bufSlots  = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
            id<MTLBuffer> bufSeeds  = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint64_t));
            id<MTLBuffer> bufCtrs   = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint64_t));
            id<MTLBuffer> bufAcc    = ctx.alloc_buffer((static_cast<size_t>(B) + kGuardElems) * sizeof(uint32_t));
            id<MTLBuffer> bufEmit   = ctx.alloc_buffer((static_cast<size_t>(B) * (K_max + 1u) + kGuardElems) * sizeof(int32_t));
            id<MTLBuffer> bufPos    = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
            id<MTLBuffer> bufHead   = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint32_t));
            id<MTLBuffer> bufCount  = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint32_t));
            id<MTLBuffer> bufRPos   = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * cap * sizeof(int32_t));
            id<MTLBuffer> bufRIds   = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * cap * sizeof(int32_t));
            id<MTLBuffer> bufRVal   = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * cap * sizeof(uint32_t));
            id<MTLBuffer> bufP      = ctx.alloc_buffer(sizeof(GrainRingVerifyParams));
            ctx.commit_residency();

            auto* pL = static_cast<float*>(bufLogits.contents);
            std::fill(pL, pL + static_cast<size_t>(total_logit_rows) * logits_stride, -5.0f);
            auto* pD = static_cast<int32_t*>(bufDrafts.contents);
            auto* pDP = static_cast<float*>(bufDProbs.contents);
            auto* pDC = static_cast<uint32_t*>(bufDCount.contents);
            auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
            auto* pSeeds = static_cast<uint64_t*>(bufSeeds.contents);
            auto* pCtrs = static_cast<uint64_t*>(bufCtrs.contents);
            auto* pPos = static_cast<int32_t*>(bufPos.contents);
            auto* pHead = static_cast<uint32_t*>(bufHead.contents);
            auto* pCnt = static_cast<uint32_t*>(bufCount.contents);
            auto* pRPos = static_cast<int32_t*>(bufRPos.contents);
            auto* pRIds = static_cast<int32_t*>(bufRIds.contents);
            auto* pRVal = static_cast<uint32_t*>(bufRVal.contents);

            // Lane 0: slot=1, head=8, accept 3 drafts + 1 correction = 4 -> head=(8+4)%10=2!
            // Lane 1: slot=2, head=0, accept ALL 7 drafts + 1 bonus = 8!
            // Lane 2: slot=3, head=9, reject draft 0 -> accept_count=1 -> head=(9+1)%10=0!
            // Lane 3: slot=0 (NULL ROW 0!) -> verify slot 0 metadata is 100% IMMUTABLE!
            pSlots[0] = 1; pSlots[1] = 2; pSlots[2] = 3; pSlots[3] = 0;
            pDC[0] = 6u; pDC[1] = 7u; pDC[2] = 5u; pDC[3] = 4u;
            pPos[0] = 100; pPos[1] = 200; pPos[2] = 300; pPos[3] = 400;

            std::fill(pSeeds, pSeeds + num_state_rows, 0x123456789ABCDEF0ull);
            std::fill(pCtrs, pCtrs + num_state_rows, 77ull);
            std::fill(pHead, pHead + num_state_rows, 0u);
            std::fill(pCnt, pCnt + num_state_rows, 0u);
            std::fill(pRPos, pRPos + num_state_rows * cap, -99);
            std::fill(pRIds, pRIds + num_state_rows * cap, -99);
            std::fill(pRVal, pRVal + num_state_rows * cap, 2u); // pre-mark as candidate

            // Sentinels on slot 0 (null row 0)
            pHead[0] = 7u;
            pCnt[0] = 3u;
            pCtrs[0] = 0xDEADBEEFCAFEBABEull;
            for (uint32_t i = 0; i < cap; ++i) {
                pRPos[i] = 7770 + static_cast<int32_t>(i);
                pRIds[i] = 8880 + static_cast<int32_t>(i);
                pRVal[i] = 99u;
            }
            pHead[1] = 8u; pCnt[1] = 8u;
            pHead[2] = 0u; pCnt[2] = 2u;
            pHead[3] = 9u; pCnt[3] = 9u;

            // Set logits & drafts; inject huge logit 999.0f at padded token 200058 on EVERY row!
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t s = 0; s <= K_max; ++s) {
                    float* row = pL + static_cast<size_t>(b * (K_max + 1u) + s) * logits_stride;
                    row[valid_vocab_size] = 999.0f;         // MUST BE MASKED!
                    row[vocab_size - 1u]  = 1000.0f;        // MUST BE MASKED!
                    const int32_t target_tok = static_cast<int32_t>(1000 + b * 100 + s);
                    row[target_tok] = 12.0f;
                    if (s < K_max) {
                        pDP[b * K_max + s] = 0.5f;
                        pD[b * K_max + s] = target_tok;
                    }
                }
            }
            // Lane 0: mismatch at step 3 (so 3 drafts matched + 1 correction = 4 accepted!)
            pD[0 * K_max + 3] = 9999;
            // Lane 2: mismatch at step 0 (so 0 drafts matched + 1 correction = 1 accepted!)
            pD[2 * K_max + 0] = 8888;

            poison_f32(bufAcc.contents, B + kGuardElems);
            poison_f32(bufEmit.contents, B * (K_max + 1u) + kGuardElems);

            GrainRingVerifyParams params{
                B, K_max, cap, vocab_size, valid_vocab_size,
                0.0f, 0u, 1.0f, 0u, logits_stride, num_state_rows, 0u
            };
            std::memcpy(bufP.contents, &params, sizeof(params));

            // 3-launch batched verify commit inside one MTL4 command buffer!
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

            // Launch 1: ring_verify_accept
            [enc setComputePipelineState:psos.at("ring_verify_accept")];
            [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufDrafts.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufDProbs.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufDCount.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufSeeds.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufCtrs.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufAcc.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufEmit.gpuAddress atIndex:8];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:9];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];

            // Launch 2: ring_commit_advance
            [enc setComputePipelineState:psos.at("ring_commit_advance")];
            [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufAcc.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufEmit.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufHead.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufCount.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufRPos.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufRIds.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufRVal.gpuAddress atIndex:8];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:9];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];

            // Launch 3: ring_rollback_discard
            [enc setComputePipelineState:psos.at("ring_rollback_discard")];
            [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufAcc.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufDCount.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufHead.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufRPos.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufRIds.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufRVal.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];

            std::string err;
            if (!ctx.submit_and_wait(err)) {
                std::printf("[FAIL] ring_verify 3-launch failed: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }
            if (!verify_guard_f32(bufAcc.contents, B, kGuardElems) ||
                !verify_guard_f32(bufEmit.contents, B * (K_max + 1u), kGuardElems)) {
                std::printf("[FAIL] ring_verify guard corrupted!\n");
                ++stats.failed;
                return false;
            }

            const auto* got_acc = static_cast<const uint32_t*>(bufAcc.contents);
            const auto* got_emit = static_cast<const int32_t*>(bufEmit.contents);

            // Verify accepted counts & wraparound head = (8 + 4) % 10 == 2
            if (got_acc[0] != 4u || got_acc[1] != 8u || got_acc[2] != 1u || got_acc[3] != 5u) {
                std::printf("[FAIL] ring_verify greedy accepted_count mismatch: [%u,%u,%u,%u]\n",
                            got_acc[0], got_acc[1], got_acc[2], got_acc[3]);
                ++stats.failed;
                return false;
            }
            if (pHead[1] != 2u || pCnt[1] != 10u || pHead[2] != 8u || pCnt[2] != 10u || pHead[3] != 0u || pCnt[3] != 10u) {
                std::printf("[FAIL] ring_commit_advance wraparound mismatch: heads=[%u,%u,%u] cnts=[%u,%u,%u]\n",
                            pHead[1], pHead[2], pHead[3], pCnt[1], pCnt[2], pCnt[3]);
                ++stats.failed;
                return false;
            }
            // Verify slot 1 committed slots {8,9,0,1} and discarded slots {2,3,4} (total_cand=7, acc=4 -> 3 rejected)
            const uint32_t exp_committed[4] = {8u, 9u, 0u, 1u};
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t idx = exp_committed[j];
                if (pRVal[1 * cap + idx] != 1u ||
                    pRPos[1 * cap + idx] != 100 + static_cast<int32_t>(j) ||
                    pRIds[1 * cap + idx] != 1000 + static_cast<int32_t>(j)) {
                    std::printf("[FAIL] ring_commit slot 1 idx=%u corrupted!\n", idx);
                    ++stats.failed;
                    return false;
                }
            }
            for (uint32_t r = 0; r < 3u; ++r) {
                const uint32_t idx = (2u + r) % cap;
                if (pRVal[1 * cap + idx] != 0u || pRPos[1 * cap + idx] != -1 || pRIds[1 * cap + idx] != -1) {
                    std::printf("[FAIL] ring_rollback slot 1 rejected idx=%u not cleared!\n", idx);
                    ++stats.failed;
                    return false;
                }
            }
            // Verify emitted tokens never picked masked token >= 200058 and unused tail is -1
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t j = 0; j <= K_max; ++j) {
                    const int32_t tok = got_emit[b * (K_max + 1u) + j];
                    if (j < got_acc[b]) {
                        if (tok < 0 || static_cast<uint32_t>(tok) >= valid_vocab_size) {
                            std::printf("[FAIL] ring_verify emitted masked/invalid token %d!\n", tok);
                            ++stats.failed;
                            return false;
                        }
                    } else if (tok != -1) {
                        std::printf("[FAIL] ring_verify tail not -1!\n");
                        ++stats.failed;
                        return false;
                    }
                }
            }
            // Verify STRICT null-row-0 immutability!
            if (pHead[0] != 7u || pCnt[0] != 3u || pCtrs[0] != 0xDEADBEEFCAFEBABEull) {
                std::printf("[FAIL] ring_verify NULL ROW 0 head/count/counter modified!\n");
                ++stats.failed;
                return false;
            }
            for (uint32_t i = 0; i < cap; ++i) {
                if (pRPos[i] != 7770 + static_cast<int32_t>(i) ||
                    pRIds[i] != 8880 + static_cast<int32_t>(i) ||
                    pRVal[i] != 99u) {
                    std::printf("[FAIL] ring_verify NULL ROW 0 metadata slot %u modified!\n", i);
                    ++stats.failed;
                    return false;
                }
            }
            ++stats.passed;
        }

        // Test B: Philox-4x32-10 stochastic batch invariance (B=1 vs lane 2 of B=4 BIT-IDENTICAL!)
        {
            const uint32_t V_small = 4096u;
            const uint32_t V_valid = 4000u;
            Rng rng(55009ull);
            std::vector<float> logits_b4(static_cast<size_t>(B) * (K_max + 1u) * V_small);
            std::vector<int32_t> drafts_b4(static_cast<size_t>(B) * K_max);
            std::vector<float> dprobs_b4(static_cast<size_t>(B) * K_max);
            std::vector<uint32_t> dcounts_b4 = {5u, 7u, 6u, 4u};
            std::vector<int32_t> slots_b4 = {1, 2, 3, 4};

            for (size_t i = 0; i < logits_b4.size(); ++i) logits_b4[i] = 2.5f * rng.uniform_pm1();
            // Inject giant logits in masked tail [V_valid..V_small)
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t s = 0; s <= K_max; ++s) {
                    float* row = logits_b4.data() + static_cast<size_t>(b * (K_max + 1u) + s) * V_small;
                    for (uint32_t v = V_valid; v < V_small; ++v) row[v] = 500.0f;
                    if (s < K_max) {
                        const int32_t tok = rng.uniform_int(0, static_cast<int32_t>(V_valid - 1u));
                        row[tok] = 3.5f; // give decent acceptance probability
                        drafts_b4[b * K_max + s] = tok;
                        dprobs_b4[b * K_max + s] = 0.08f;
                    }
                }
            }

            auto run_stochastic = [&](uint32_t batch,
                                      const float* logits_ptr,
                                      const int32_t* drafts_ptr,
                                      const float* dprobs_ptr,
                                      const uint32_t* dcounts_ptr,
                                      const int32_t* slots_ptr,
                                      std::vector<uint32_t>& out_acc,
                                      std::vector<int32_t>& out_emit,
                                      std::vector<uint64_t>& out_ctrs) -> bool {
                id<MTLBuffer> bL = ctx.alloc_buffer(static_cast<size_t>(batch) * (K_max + 1u) * V_small * sizeof(float));
                id<MTLBuffer> bD = ctx.alloc_buffer(static_cast<size_t>(batch) * K_max * sizeof(int32_t));
                id<MTLBuffer> bDP = ctx.alloc_buffer(static_cast<size_t>(batch) * K_max * sizeof(float));
                id<MTLBuffer> bDC = ctx.alloc_buffer(static_cast<size_t>(batch) * sizeof(uint32_t));
                id<MTLBuffer> bSl = ctx.alloc_buffer(static_cast<size_t>(batch) * sizeof(int32_t));
                id<MTLBuffer> bSd = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint64_t));
                id<MTLBuffer> bCt = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint64_t));
                id<MTLBuffer> bAc = ctx.alloc_buffer((static_cast<size_t>(batch) + kGuardElems) * sizeof(uint32_t));
                id<MTLBuffer> bEm = ctx.alloc_buffer((static_cast<size_t>(batch) * (K_max + 1u) + kGuardElems) * sizeof(int32_t));
                id<MTLBuffer> bP  = ctx.alloc_buffer(sizeof(GrainRingVerifyParams));
                ctx.commit_residency();

                std::memcpy(bL.contents, logits_ptr, static_cast<size_t>(batch) * (K_max + 1u) * V_small * sizeof(float));
                std::memcpy(bD.contents, drafts_ptr, static_cast<size_t>(batch) * K_max * sizeof(int32_t));
                std::memcpy(bDP.contents, dprobs_ptr, static_cast<size_t>(batch) * K_max * sizeof(float));
                std::memcpy(bDC.contents, dcounts_ptr, static_cast<size_t>(batch) * sizeof(uint32_t));
                std::memcpy(bSl.contents, slots_ptr, static_cast<size_t>(batch) * sizeof(int32_t));
                auto* sd = static_cast<uint64_t*>(bSd.contents);
                auto* ct = static_cast<uint64_t*>(bCt.contents);
                for (uint32_t s = 0; s < num_state_rows; ++s) {
                    sd[s] = 0xA5A5000011223344ull ^ (static_cast<uint64_t>(s) * 0x9E3779B97F4A7C15ull);
                    ct[s] = 100ull + s * 7ull;
                }
                poison_f32(bAc.contents, batch + kGuardElems);
                poison_f32(bEm.contents, batch * (K_max + 1u) + kGuardElems);

                GrainRingVerifyParams p{batch, K_max, cap, V_small, V_valid, 0.8f, 32u, 0.9f, 0u, V_small, num_state_rows, 0u};
                std::memcpy(bP.contents, &p, sizeof(p));

                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                [enc setComputePipelineState:psos.at("ring_verify_accept")];
                [ctx.arg_table setAddress:bL.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bD.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bDP.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bDC.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bSl.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bSd.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bCt.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bAc.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bEm.gpuAddress atIndex:8];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:9];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [ctx.cmd_buf endCommandBuffer];

                std::string err;
                if (!ctx.submit_and_wait(err)) return false;
                out_acc.assign(static_cast<const uint32_t*>(bAc.contents),
                               static_cast<const uint32_t*>(bAc.contents) + batch);
                out_emit.assign(static_cast<const int32_t*>(bEm.contents),
                                static_cast<const int32_t*>(bEm.contents) + batch * (K_max + 1u));
                out_ctrs.assign(ct, ct + num_state_rows);
                return true;
            };

            std::vector<uint32_t> acc4, acc1;
            std::vector<int32_t> emit4, emit1;
            std::vector<uint64_t> ctr4, ctr1;
            const uint32_t target_lane = 2u;
            if (!run_stochastic(B, logits_b4.data(), drafts_b4.data(), dprobs_b4.data(),
                                dcounts_b4.data(), slots_b4.data(), acc4, emit4, ctr4) ||
                !run_stochastic(1u,
                                logits_b4.data() + static_cast<size_t>(target_lane) * (K_max + 1u) * V_small,
                                drafts_b4.data() + static_cast<size_t>(target_lane) * K_max,
                                dprobs_b4.data() + static_cast<size_t>(target_lane) * K_max,
                                &dcounts_b4[target_lane], &slots_b4[target_lane], acc1, emit1, ctr1)) {
                std::printf("[FAIL] ring_verify stochastic dispatch failed\n");
                ++stats.failed;
                return false;
            }
            bool match = (acc1[0] == acc4[target_lane]) &&
                         (ctr1[static_cast<uint32_t>(slots_b4[target_lane])] == ctr4[static_cast<uint32_t>(slots_b4[target_lane])]) &&
                         (acc1[0] >= 1u && acc1[0] <= dcounts_b4[target_lane] + 1u);
            for (uint32_t j = 0; j <= K_max && match; ++j) {
                const int32_t t1 = emit1[j];
                const int32_t t4 = emit4[target_lane * (K_max + 1u) + j];
                if (t1 != t4) match = false;
                if (j < acc1[0] && (t1 < 0 || static_cast<uint32_t>(t1) >= V_valid)) match = false;
            }
            if (!match) {
                std::printf("[FAIL] ring_verify Philox B=1 vs B=4 NOT bit-identical!\n");
                ++stats.failed;
                return false;
            }
            ++stats.passed;
        }

        // Test C: Realistic V = 248,320, K = 7 (8 rows), T = 0.2, top_k = 20, top_p = 0.95:
        // Exact CPU FP64 parity (all-accept 8-step, early-reject, and flat fallback) +
        // GPU median latency gate (< 500 us)!
        {
            struct RvRefResult {
                uint32_t accepted = 0;
                std::vector<int32_t> emitted;
            };
            auto ref_ring_verify_f64 = [](const std::vector<float>& logits,
                                          uint32_t V_valid,
                                          uint32_t logits_stride,
                                          const std::vector<int32_t>& drafts,
                                          const std::vector<float>& dprobs,
                                          uint32_t K_b,
                                          uint32_t K_max,
                                          float temp,
                                          uint32_t top_k,
                                          float top_p,
                                          uint64_t seed,
                                          uint64_t ctr) -> RvRefResult {
                RvRefResult res;
                res.emitted.assign(K_max + 1u, -1);
                const float inv_temp = 1.0f / temp;
                struct Item { float z; uint32_t id; };

                for (uint32_t step = 0; step <= K_b; ++step) {
                    const float* row = logits.data() + static_cast<size_t>(step) * logits_stride;
                    std::vector<Item> items;
                    items.reserve(V_valid);
                    float max_z = -INFINITY;
                    for (uint32_t v = 0; v < V_valid; ++v) {
                        if (std::isfinite(row[v])) {
                            const float z = row[v] * inv_temp;
                            if (std::isfinite(z)) {
                                items.push_back({z, v});
                                if (z > max_z) max_z = z;
                            }
                        }
                    }
                    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                        if (a.z != b.z) return a.z > b.z;
                        return a.id < b.id;
                    });
                    size_t active_n = items.size();
                    if (top_k > 0u && top_k < active_n) active_n = top_k;
                    double Z = 0.0;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        double pre_Z = 0.0;
                        for (size_t i = 0; i < active_n; ++i) {
                            pre_Z += std::exp(static_cast<double>(items[i].z) - static_cast<double>(max_z));
                        }
                        const double target_mass = static_cast<double>(top_p) * pre_Z;
                        double cum = 0.0;
                        for (size_t i = 0; i < active_n; ++i) {
                            cum += std::exp(static_cast<double>(items[i].z) - static_cast<double>(max_z));
                            if (cum >= target_mass) {
                                active_n = i + 1;
                                Z = cum;
                                break;
                            }
                        }
                        if (Z == 0.0) Z = pre_Z;
                    } else {
                        for (size_t i = 0; i < active_n; ++i) {
                            Z += std::exp(static_cast<double>(items[i].z) - static_cast<double>(max_z));
                        }
                    }
                    items.resize(active_n);

                    auto sample_cdf = [&](int32_t exclude_tok, float u_draw) -> int32_t {
                        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                            return a.id < b.id;
                        });
                        double running = 0.0;
                        for (const auto& it : items) {
                            if (static_cast<int32_t>(it.id) == exclude_tok) continue;
                            running += std::exp(static_cast<double>(it.z) - static_cast<double>(max_z));
                        }
                        if (!(running > 0.0)) {
                            return (exclude_tok >= 0 && static_cast<uint32_t>(exclude_tok) < V_valid) ? exclude_tok : 0;
                        }
                        const double target = static_cast<double>(u_draw) * running;
                        double cdf = 0.0;
                        int32_t picked = 0;
                        for (const auto& it : items) {
                            if (static_cast<int32_t>(it.id) == exclude_tok) continue;
                            const double p = std::exp(static_cast<double>(it.z) - static_cast<double>(max_z));
                            if (p > 0.0) {
                                picked = static_cast<int32_t>(it.id);
                                cdf += p;
                                if (cdf > target) break;
                            }
                        }
                        return picked;
                    };

                    if (step < K_b) {
                        const int32_t d = drafts[step];
                        double p_d = 0.0;
                        for (const auto& it : items) {
                            if (static_cast<int32_t>(it.id) == d) {
                                p_d = std::exp(static_cast<double>(it.z) - static_cast<double>(max_z)) / Z;
                                break;
                            }
                        }
                        const double q_d = static_cast<double>(dprobs[step]);
                        const double u_acc = static_cast<double>(m1_gate::ref_philox4x32_10_uniform(seed, ctr + step));
                        const bool accepted = (p_d > 0.0) && (q_d <= 0.0 || (u_acc * q_d <= p_d));
                        if (accepted) {
                            res.emitted[step] = d;
                        } else {
                            const float u_res = m1_gate::ref_philox4x32_10_uniform(seed, ctr + K_max);
                            res.emitted[step] = sample_cdf(d, u_res);
                            res.accepted = step + 1u;
                            return res;
                        }
                    } else {
                        const float u_bonus = m1_gate::ref_philox4x32_10_uniform(seed, ctr + K_max);
                        res.emitted[K_b] = sample_cdf(-1, u_bonus);
                        res.accepted = K_b + 1u;
                    }
                }
                return res;
            };

            const uint32_t V248 = 248320u;
            const uint32_t rows = K_max + 1u; // 8 rows
            const uint64_t seed = 0x778899AABBCCDDEEull;
            id<MTLBuffer> bL  = ctx.alloc_buffer(static_cast<size_t>(rows) * V248 * sizeof(float));
            id<MTLBuffer> bD  = ctx.alloc_buffer(static_cast<size_t>(K_max) * sizeof(int32_t));
            id<MTLBuffer> bDP = ctx.alloc_buffer(static_cast<size_t>(K_max) * sizeof(float));
            id<MTLBuffer> bDC = ctx.alloc_buffer(sizeof(uint32_t));
            id<MTLBuffer> bSl = ctx.alloc_buffer(sizeof(int32_t));
            id<MTLBuffer> bSd = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint64_t));
            id<MTLBuffer> bCt = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * sizeof(uint64_t));
            id<MTLBuffer> bAc = ctx.alloc_buffer((1u + kGuardElems) * sizeof(uint32_t));
            id<MTLBuffer> bEm = ctx.alloc_buffer((rows + kGuardElems) * sizeof(int32_t));
            id<MTLBuffer> bP  = ctx.alloc_buffer(sizeof(GrainRingVerifyParams));
            ctx.commit_residency();

            *static_cast<uint32_t*>(bDC.contents) = K_max;
            *static_cast<int32_t*>(bSl.contents) = 1;
            auto* sd = static_cast<uint64_t*>(bSd.contents);
            auto* ct = static_cast<uint64_t*>(bCt.contents);
            std::fill(sd, sd + num_state_rows, seed);
            std::fill(ct, ct + num_state_rows, 0ull);

            auto dispatch_rv = [&](bool ts, double& us_out) -> bool {
                if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                if (ts) {
                    [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                              intoHeap:ctx.counter_heap atIndex:0];
                }
                [enc setComputePipelineState:psos.at("ring_verify_accept")];
                [ctx.arg_table setAddress:bL.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bD.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bDP.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bDC.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bSl.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bSd.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bCt.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bAc.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bEm.gpuAddress atIndex:8];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:9];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
                if (ts) {
                    [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                              intoHeap:ctx.counter_heap atIndex:1];
                }
                [enc endEncoding];
                [ctx.cmd_buf endCommandBuffer];
                std::string err;
                if (!ctx.submit_and_wait(err)) return false;
                if (ts) {
                    std::vector<uint64_t> ticks;
                    if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) return false;
                    us_out = ctx.ticks_to_sec(ticks[1] - ticks[0]) * 1e6;
                }
                return true;
            };

            // Build realistic peaked 8-row logits (V = 248,320)
            Rng rng248(2483207ull);
            std::vector<float> logits_peaked(static_cast<size_t>(rows) * V248);
            std::vector<int32_t> drafts_all_acc(K_max);
            std::vector<float> dprobs_all_acc(K_max);
            for (uint32_t s = 0; s < rows; ++s) {
                float* row = logits_peaked.data() + static_cast<size_t>(s) * V248;
                for (uint32_t v = 0; v < V248; ++v) {
                    row[v] = rng248.uniform_pm1() * 3.0f - 2.0f;
                }
                for (uint32_t i = 0; i < 40u; ++i) {
                    row[(i * 4999u + s * 313u + 91u) % V248] = 8.0f + 0.08f * static_cast<float>(i);
                }
                if (s < K_max) {
                    // Highest peak token -> p_d > 0.25, q_d = 0.05 -> guaranteed accept
                    drafts_all_acc[s] = static_cast<int32_t>((39u * 4999u + s * 313u + 91u) % V248);
                    dprobs_all_acc[s] = 0.05f;
                }
            }
            std::memcpy(bL.contents, logits_peaked.data(), logits_peaked.size() * sizeof(float));

            GrainRingVerifyParams p248{1u, K_max, cap, V248, V248, 0.2f, 20u, 0.95f, 0u, V248, num_state_rows, 0u};
            std::memcpy(bP.contents, &p248, sizeof(p248));

            auto run_and_check_case = [&](const char* label,
                                          const std::vector<float>& host_logits,
                                          const std::vector<int32_t>& host_drafts,
                                          const std::vector<float>& host_dprobs,
                                          uint32_t expected_acc,
                                          bool measure_time,
                                          uint32_t top_k_case) -> bool {
                GrainRingVerifyParams pc = p248;
                pc.top_k = top_k_case;
                std::memcpy(bP.contents, &pc, sizeof(pc));
                std::memcpy(bD.contents, host_drafts.data(), K_max * sizeof(int32_t));
                std::memcpy(bDP.contents, host_dprobs.data(), K_max * sizeof(float));

                bool parity_ok = true;
                for (uint64_t run = 0; run < 4ull; ++run) {
                    const uint64_t c0 = 200ull + run * 16ull;
                    ct[1] = c0;
                    poison_f32(bAc.contents, 1u + kGuardElems);
                    poison_f32(bEm.contents, rows + kGuardElems);
                    double dummy = 0.0;
                    if (!dispatch_rv(false, dummy)) { parity_ok = false; break; }
                    if (!verify_guard_f32(bAc.contents, 1u, kGuardElems) ||
                        !verify_guard_f32(bEm.contents, rows, kGuardElems)) {
                        std::printf("[FAIL] ring_verify V=248320 %s guard corrupted!\n", label);
                        parity_ok = false;
                        break;
                    }
                    const uint32_t got_acc = *static_cast<const uint32_t*>(bAc.contents);
                    const auto* got_emit = static_cast<const int32_t*>(bEm.contents);
                    const RvRefResult exp = ref_ring_verify_f64(
                        host_logits, V248, V248, host_drafts, host_dprobs, K_max, K_max,
                        0.2f, top_k_case, 0.95f, seed, c0);
                    if (got_acc != exp.accepted || (expected_acc > 0u && got_acc != expected_acc)) {
                        std::printf("[FAIL] ring_verify V=248320 %s acc=%u exp=%u (target=%u)\n",
                                    label, got_acc, exp.accepted, expected_acc);
                        parity_ok = false;
                        break;
                    }
                    for (uint32_t j = 0; j < rows; ++j) {
                        if (got_emit[j] != exp.emitted[j]) {
                            std::printf("[FAIL] ring_verify V=248320 %s emit[%u]=%d exp=%d\n",
                                        label, j, got_emit[j], exp.emitted[j]);
                            parity_ok = false;
                            break;
                        }
                    }
                    if (!parity_ok) break;
                }

                if (!measure_time) {
                    if (parity_ok) ++stats.passed;
                    else ++stats.failed;
                    return parity_ok;
                }

                bool time_ok = parity_ok;
                if (time_ok) {
                    [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                    id<MTL4ComputeCommandEncoder> wenc = [ctx.cmd_buf computeCommandEncoder];
                    [wenc setComputePipelineState:psos.at("ring_verify_accept")];
                    [ctx.arg_table setAddress:bL.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bD.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bDP.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bDC.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bSl.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bSd.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bCt.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bAc.gpuAddress atIndex:7];
                    [ctx.arg_table setAddress:bEm.gpuAddress atIndex:8];
                    [ctx.arg_table setAddress:bP.gpuAddress atIndex:9];
                    [wenc setArgumentTable:ctx.arg_table];
                    for (int w = 0; w < 20; ++w) {
                        [wenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [wenc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                      visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                    [wenc endEncoding];
                    [ctx.cmd_buf endCommandBuffer];
                    std::string werr;
                    if (!ctx.submit_and_wait(werr)) time_ok = false;
                }
                std::vector<double> us_list;
                us_list.reserve(25);
                for (int it = 0; it < 25 && time_ok; ++it) {
                    double us = 0.0;
                    if (!dispatch_rv(true, us)) { time_ok = false; break; }
                    us_list.push_back(us);
                }
                double med_us = 0.0, min_us = 0.0;
                if (time_ok && !us_list.empty()) {
                    std::sort(us_list.begin(), us_list.end());
                    med_us = us_list[us_list.size() / 2];
                    min_us = us_list[0];
                    time_ok = (med_us < 500.0);
                }
                std::printf("[%s] ring_verify_accept %s (V=248320, K=7, T=0.2, top_k=20, top_p=0.95): parity=%s, med=%.2f us, min=%.2f us [gate < 500 us]\n",
                            (parity_ok && time_ok) ? "PASS" : "FAIL", label,
                            parity_ok ? "4/4" : "MISMATCH", med_us, min_us);
                if (parity_ok && time_ok) ++stats.passed;
                else ++stats.failed;
                return (parity_ok && time_ok);
            };

            // (1) All-accept 8-step case (7 drafts accepted + 1 bonus = 8)
            bool ok_c = run_and_check_case("all-accept-8step", logits_peaked, drafts_all_acc, dprobs_all_acc, 8u, true, 20u);

            // (2) Early-reject case (draft 0 accepted, draft 1 rejected -> residual sampled -> acc=2)
            std::vector<int32_t> drafts_early = drafts_all_acc;
            std::vector<float> dprobs_early = dprobs_all_acc;
            drafts_early[1] = 17; // background token outside top_k -> p_d = 0 -> guaranteed reject!
            dprobs_early[1] = 0.99f;
            ok_c &= run_and_check_case("early-reject-step1", logits_peaked, drafts_early, dprobs_early, 2u, true, 20u);

            // (3) Flat fallback case (overflows 1024 shortlist: verifies radix top_k=20 & top_k=0 fallbacks!)
            std::vector<float> logits_flat(static_cast<size_t>(rows) * V248);
            for (uint32_t s = 0; s < rows; ++s) {
                float* row = logits_flat.data() + static_cast<size_t>(s) * V248;
                for (uint32_t v = 0; v < V248; ++v) {
                    row[v] = 0.5f + 0.0005f * static_cast<float>((v * 37u + s * 13u) % 200u);
                }
            }
            std::memcpy(bL.contents, logits_flat.data(), logits_flat.size() * sizeof(float));
            std::vector<int32_t> drafts_flat(K_max, 0);
            std::vector<float> dprobs_flat(K_max, 0.99f);
            ok_c &= run_and_check_case("flat-fallback-topk20", logits_flat, drafts_flat, dprobs_flat, 0u, false, 20u);
            ok_c &= run_and_check_case("flat-fallback-topk0",  logits_flat, drafts_flat, dprobs_flat, 0u, false, 0u);
            if (!ok_c) return false;
        }
        return true;
    }
}

// ===========================================================================
// 6. dflash2 Gate (context_fuse, embed_norm_mask, shortlist_select + -inf guard)
// ===========================================================================

inline bool test_dflash2(Metal4Context& ctx,
                         const std::map<std::string, id<MTLComputePipelineState>>& psos,
                         uint32_t B,
                         uint32_t H,
                         uint32_t num_target_layers,
                         uint32_t selector_rank,
                         bool softcap_after_correction,
                         bool outlier_1e5,
                         GateStatsView stats) {
    @autoreleasepool {
        Rng rng(56001ull + B * 37 + H * 13 + num_target_layers * 7 + selector_rank + (softcap_after_correction ? 1 : 0));
        const uint32_t block_size = 8u;
        const uint32_t vocab_size = 200192u;
        const uint32_t valid_vocab_size = 200058u;
        const uint32_t mask_token_id = 200057u;
        const uint32_t selector_top_k = 16u;
        const float softcap = 30.0f;
        const float eps = 1e-6f;

        // 6A: dflash2_context_fuse_bf16
        {
            const uint32_t in_stride = H + 3u;
            const uint32_t total_dim = num_target_layers * H;
            const uint32_t out_stride = total_dim + 5u;

            id<MTLBuffer> bufH = ctx.alloc_buffer(static_cast<size_t>(num_target_layers) * B * in_stride * sizeof(uint16_t));
            id<MTLBuffer> bufW = ctx.alloc_buffer(static_cast<size_t>(total_dim) * sizeof(float));
            id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(B) * out_stride * sizeof(uint16_t) + kGuardBytes);
            id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainDflash2Params));
            ctx.commit_residency();

            auto* pH = static_cast<uint16_t*>(bufH.contents);
            auto* pW = static_cast<float*>(bufW.contents);
            for (size_t i = 0; i < static_cast<size_t>(num_target_layers) * B * in_stride; ++i) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && (i % 67u == 0u)) v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                pH[i] = float_to_bf16(v);
            }
            for (uint32_t i = 0; i < total_dim; ++i) pW[i] = 0.8f + 0.4f * std::fabs(rng.uniform_pm1());
            poison_bytes(bufO.contents, static_cast<size_t>(B) * out_stride * sizeof(uint16_t) + kGuardBytes);

            GrainDflash2Params p{
                B, block_size, H, num_target_layers, vocab_size, valid_vocab_size,
                selector_rank, selector_top_k, softcap, softcap_after_correction ? 1u : 0u,
                mask_token_id, eps, in_stride, out_stride, selector_rank, 0u
            };
            std::memcpy(bufP.contents, &p, sizeof(p));

            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc setComputePipelineState:psos.at("dflash2_context_fuse_bf16")];
            [ctx.arg_table setAddress:bufH.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];

            std::string err;
            if (!ctx.submit_and_wait(err)) {
                std::printf("[FAIL] dflash2_context_fuse_bf16 failed: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }

            std::vector<double> exp_o(static_cast<size_t>(B) * total_dim, 0.0);
            for (uint32_t b = 0; b < B; ++b) {
                double sq = 0.0;
                for (uint32_t l = 0; l < num_target_layers; ++l) {
                    for (uint32_t h = 0; h < H; ++h) {
                        const double x = static_cast<double>(bf16_to_float(pH[(static_cast<size_t>(l) * B + b) * in_stride + h]));
                        sq += x * x;
                    }
                }
                const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(total_dim) + eps);
                for (uint32_t l = 0; l < num_target_layers; ++l) {
                    for (uint32_t h = 0; h < H; ++h) {
                        const uint32_t idx = l * H + h;
                        const double x = static_cast<double>(bf16_to_float(pH[(static_cast<size_t>(l) * B + b) * in_stride + h]));
                        exp_o[static_cast<size_t>(b) * total_dim + idx] = x * inv_rms * pW[idx];
                    }
                }
            }
            if (!check_bf16_vs_f64("dflash2_context_fuse", static_cast<const uint16_t*>(bufO.contents),
                                   exp_o.data(), B, total_dim, out_stride, 2e-2, 5e-3, stats)) {
                return false;
            }
        }

        // 6B: dflash2_embed_norm_mask_bf16
        {
            const uint32_t small_vocab = 256u;
            const uint32_t small_mask = 255u;
            const uint32_t in_stride = H + 3u;
            const uint32_t out_stride = H + 5u;

            id<MTLBuffer> bufEmb = ctx.alloc_buffer(static_cast<size_t>(small_vocab) * in_stride * sizeof(uint16_t));
            id<MTLBuffer> bufAnc = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
            id<MTLBuffer> bufW   = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
            id<MTLBuffer> bufO   = ctx.alloc_buffer(static_cast<size_t>(B) * block_size * out_stride * sizeof(uint16_t) + kGuardBytes);
            id<MTLBuffer> bufP   = ctx.alloc_buffer(sizeof(GrainDflash2Params));
            ctx.commit_residency();

            auto* pEmb = static_cast<uint16_t*>(bufEmb.contents);
            auto* pAnc = static_cast<int32_t*>(bufAnc.contents);
            auto* pW   = static_cast<float*>(bufW.contents);
            for (size_t i = 0; i < static_cast<size_t>(small_vocab) * in_stride; ++i) {
                float v = rng.uniform_pm1();
                if (outlier_1e5 && (i % 73u == 0u)) v = (rng.uniform_pm1() >= 0.0f ? 1.0f : -1.0f) * 1e5f;
                pEmb[i] = float_to_bf16(v);
            }
            for (uint32_t b = 0; b < B; ++b) pAnc[b] = static_cast<int32_t>((b * 17u + 3u) % (small_vocab - 1u));
            for (uint32_t h = 0; h < H; ++h) pW[h] = 0.7f + 0.5f * std::fabs(rng.uniform_pm1());
            poison_bytes(bufO.contents, static_cast<size_t>(B) * block_size * out_stride * sizeof(uint16_t) + kGuardBytes);

            GrainDflash2Params p{
                B, block_size, H, num_target_layers, small_vocab, small_vocab,
                selector_rank, selector_top_k, softcap, softcap_after_correction ? 1u : 0u,
                small_mask, eps, in_stride, out_stride, selector_rank, 0u
            };
            std::memcpy(bufP.contents, &p, sizeof(p));

            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc setComputePipelineState:psos.at("dflash2_embed_norm_mask_bf16")];
            [ctx.arg_table setAddress:bufEmb.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufAnc.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufW.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufO.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(block_size, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];

            std::string err;
            if (!ctx.submit_and_wait(err)) {
                std::printf("[FAIL] dflash2_embed_norm_mask_bf16 failed: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }

            std::vector<double> exp_o(static_cast<size_t>(B) * block_size * H, 0.0);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t t = 0; t < block_size; ++t) {
                    const uint32_t tok = (t == 0u) ? static_cast<uint32_t>(pAnc[b]) : small_mask;
                    double sq = 0.0;
                    for (uint32_t h = 0; h < H; ++h) {
                        const double x = static_cast<double>(bf16_to_float(pEmb[static_cast<size_t>(tok) * in_stride + h]));
                        sq += x * x;
                    }
                    const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(H) + eps);
                    for (uint32_t h = 0; h < H; ++h) {
                        const double x = static_cast<double>(bf16_to_float(pEmb[static_cast<size_t>(tok) * in_stride + h]));
                        exp_o[static_cast<size_t>(b * block_size + t) * H + h] = x * inv_rms * pW[h];
                    }
                }
            }
            if (!check_bf16_vs_f64("dflash2_embed_norm_mask", static_cast<const uint16_t*>(bufO.contents),
                                   exp_o.data(), B * block_size, H, out_stride, 2e-2, 5e-3, stats)) {
                return false;
            }
        }

        // 6C: dflash2_shortlist_select_f32 (exact -inf preservation under post_softcap = 30.0 + valid_vocab_size = 200058!)
        {
            const uint32_t M_rows = B * block_size;
            const uint32_t l_stride = selector_rank + 3u;

            id<MTLBuffer> bufIds = ctx.alloc_buffer(static_cast<size_t>(M_rows) * selector_rank * sizeof(int32_t));
            id<MTLBuffer> bufLog = ctx.alloc_buffer(static_cast<size_t>(M_rows) * l_stride * sizeof(float));
            id<MTLBuffer> bufCor = ctx.alloc_buffer(static_cast<size_t>(M_rows) * selector_rank * sizeof(float));
            id<MTLBuffer> bufScr = ctx.alloc_buffer((static_cast<size_t>(M_rows) * selector_rank + kGuardElems) * sizeof(float));
            id<MTLBuffer> bufTId = ctx.alloc_buffer((static_cast<size_t>(M_rows) * selector_top_k + kGuardElems) * sizeof(int32_t));
            id<MTLBuffer> bufTSc = ctx.alloc_buffer((static_cast<size_t>(M_rows) * selector_top_k + kGuardElems) * sizeof(float));
            id<MTLBuffer> bufP   = ctx.alloc_buffer(sizeof(GrainDflash2Params));
            ctx.commit_residency();

            auto* pIds = static_cast<int32_t*>(bufIds.contents);
            auto* pLog = static_cast<float*>(bufLog.contents);
            auto* pCor = static_cast<float*>(bufCor.contents);
            for (uint32_t m = 0; m < M_rows; ++m) {
                for (uint32_t c = 0; c < selector_rank; ++c) {
                    int32_t tok = static_cast<int32_t>((m * 997u + c * 733u) % valid_vocab_size);
                    float lg = 20.0f * rng.uniform_pm1();
                    float cr = 5.0f * rng.uniform_pm1();
                    if (c == 0u) {
                        tok = static_cast<int32_t>(valid_vocab_size); // Padded vocab >= 200058 -> MUST be -inf!
                        lg = 999.0f;
                    } else if (c == 1u) {
                        tok = static_cast<int32_t>(vocab_size - 1u); // Padded vocab 200191 -> MUST be -inf!
                        lg = 1000.0f;
                    } else if (c == 2u) {
                        lg = -INFINITY; // Pre-masked -inf -> MUST stay -inf (NOT -30.0f!) under post_softcap!
                    } else if (c == 3u && outlier_1e5) {
                        lg = 1e5f; // Finite outlier -> +30.0f!
                    }
                    pIds[static_cast<size_t>(m) * selector_rank + c] = tok;
                    pLog[static_cast<size_t>(m) * l_stride + c] = lg;
                    pCor[static_cast<size_t>(m) * selector_rank + c] = cr;
                }
            }
            poison_f32(bufScr.contents, static_cast<size_t>(M_rows) * selector_rank + kGuardElems);
            poison_f32(bufTId.contents, static_cast<size_t>(M_rows) * selector_top_k + kGuardElems);
            poison_f32(bufTSc.contents, static_cast<size_t>(M_rows) * selector_top_k + kGuardElems);

            GrainDflash2Params p{
                B, block_size, H, num_target_layers, vocab_size, valid_vocab_size,
                selector_rank, selector_top_k, softcap, softcap_after_correction ? 1u : 0u,
                mask_token_id, eps, H, H, l_stride, 0u
            };
            std::memcpy(bufP.contents, &p, sizeof(p));

            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc setComputePipelineState:psos.at("dflash2_shortlist_select_f32")];
            [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufLog.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufCor.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufScr.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufTId.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufTSc.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(M_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];

            std::string err;
            if (!ctx.submit_and_wait(err)) {
                std::printf("[FAIL] dflash2_shortlist_select_f32 failed: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }
            if (!verify_guard_f32(bufScr.contents, static_cast<size_t>(M_rows) * selector_rank, kGuardElems) ||
                !verify_guard_f32(bufTId.contents, static_cast<size_t>(M_rows) * selector_top_k, kGuardElems) ||
                !verify_guard_f32(bufTSc.contents, static_cast<size_t>(M_rows) * selector_top_k, kGuardElems)) {
                std::printf("[FAIL] dflash2_shortlist_select_f32 guard corrupted!\n");
                ++stats.failed;
                return false;
            }

            const auto* got_scr = static_cast<const float*>(bufScr.contents);
            const auto* got_tid = static_cast<const int32_t*>(bufTId.contents);
            const auto* got_tsc = static_cast<const float*>(bufTSc.contents);

            for (uint32_t m = 0; m < M_rows; ++m) {
                struct Cand { double score; int32_t tok; uint32_t idx; };
                std::vector<Cand> cands(selector_rank);
                for (uint32_t c = 0; c < selector_rank; ++c) {
                    const int32_t tok = pIds[static_cast<size_t>(m) * selector_rank + c];
                    const float lg = pLog[static_cast<size_t>(m) * l_stride + c];
                    const float cr = pCor[static_cast<size_t>(m) * selector_rank + c];
                    const float gs = got_scr[static_cast<size_t>(m) * selector_rank + c];
                    double exp_s = -INFINITY;
                    if (tok >= 0 && static_cast<uint32_t>(tok) < valid_vocab_size) {
                        if (softcap_after_correction) {
                            const double s0 = std::isfinite(lg) ? (static_cast<double>(lg) + static_cast<double>(cr)) : static_cast<double>(lg);
                            exp_s = std::isfinite(s0) ? (static_cast<double>(softcap) * ref_safe_tanh(s0 / static_cast<double>(softcap))) : s0;
                        } else {
                            const double s0 = std::isfinite(lg) ? (static_cast<double>(softcap) * ref_safe_tanh(static_cast<double>(lg) / static_cast<double>(softcap))) : static_cast<double>(lg);
                            exp_s = std::isfinite(s0) ? (s0 + static_cast<double>(cr)) : s0;
                        }
                    }
                    if (std::isinf(exp_s) && exp_s < 0.0) {
                        if (!(std::isinf(gs) && gs < 0.0f)) {
                            std::printf("[FAIL] dflash2_shortlist(m=%u,c=%u): -inf NOT preserved! got %.6g\n", m, c, gs);
                            ++stats.failed;
                            return false;
                        }
                    } else if (!std::isfinite(gs) || std::fabs(static_cast<double>(gs) - exp_s) > 1e-4) {
                        std::printf("[FAIL] dflash2_shortlist(m=%u,c=%u): got %.6g expected %.6g\n", m, c, gs, exp_s);
                        ++stats.failed;
                        return false;
                    }
                    cands[c] = {static_cast<double>(gs), tok, c};
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                    if (a.score != b.score) return a.score > b.score;
                    const uint32_t ta = (a.tok >= 0) ? static_cast<uint32_t>(a.tok) : 0xFFFFFFFEu;
                    const uint32_t tb = (b.tok >= 0) ? static_cast<uint32_t>(b.tok) : 0xFFFFFFFEu;
                    if (ta != tb) return ta < tb;
                    return a.idx < b.idx;
                });
                for (uint32_t k = 0; k < selector_top_k; ++k) {
                    const int32_t exp_tok = (std::isfinite(cands[k].score) && cands[k].tok >= 0 && static_cast<uint32_t>(cands[k].tok) < valid_vocab_size)
                        ? cands[k].tok : -1;
                    const int32_t gt = got_tid[static_cast<size_t>(m) * selector_top_k + k];
                    const float gts = got_tsc[static_cast<size_t>(m) * selector_top_k + k];
                    if (gt != exp_tok || std::fabs(static_cast<double>(gts) - cands[k].score) > 1e-4) {
                        std::printf("[FAIL] dflash2_shortlist topk(m=%u,k=%u): got (%d,%.5g) exp (%d,%.5g)\n",
                                    m, k, gt, gts, exp_tok, cands[k].score);
                        ++stats.failed;
                        return false;
                    }
                }
            }
            ++stats.passed;
        }
        return true;
    }
}

// ===========================================================================
// 7. mtp_dspark Gate (mtp_fuse_embed_hidden_bf16 + dspark_markov_step_bf16)
// ===========================================================================

inline bool test_mtp_fuse(Metal4Context& ctx,
                          const std::map<std::string, id<MTLComputePipelineState>>& psos,
                          uint32_t B,
                          uint32_t H,
                          bool outlier_1e5,
                          GateStatsView stats) {
    @autoreleasepool {
        Rng rng(57001ull + B * 37 + H * 13 + (outlier_1e5 ? 99 : 0));
        const uint32_t in_stride = (H + 7u) & ~3u;
        const uint32_t out_stride = H + 5u;
        const float eps = 1e-6f;

        id<MTLBuffer> bufE = ctx.alloc_buffer(static_cast<size_t>(B) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufH = ctx.alloc_buffer(static_cast<size_t>(B) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufNE = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufNH = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufWE = ctx.alloc_buffer(static_cast<size_t>(H) * H * sizeof(uint16_t));
        id<MTLBuffer> bufWH = ctx.alloc_buffer(static_cast<size_t>(H) * H * sizeof(uint16_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(B) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainMtpDsparkParams));
        ctx.commit_residency();

        auto* pE = static_cast<uint16_t*>(bufE.contents);
        auto* pH = static_cast<uint16_t*>(bufH.contents);
        auto* pNE = static_cast<float*>(bufNE.contents);
        auto* pNH = static_cast<float*>(bufNH.contents);
        auto* pWE = static_cast<uint16_t*>(bufWE.contents);
        auto* pWH = static_cast<uint16_t*>(bufWH.contents);

        for (size_t i = 0; i < static_cast<size_t>(B) * in_stride; ++i) {
            float ve = rng.uniform_pm1();
            float vh = rng.uniform_pm1();
            if (outlier_1e5 && (i % 61u == 0u)) { ve *= 1e5f; vh *= -1e5f; }
            pE[i] = float_to_bf16(ve);
            pH[i] = float_to_bf16(vh);
        }
        for (uint32_t h = 0; h < H; ++h) {
            pNE[h] = 0.8f + 0.4f * std::fabs(rng.uniform_pm1());
            pNH[h] = 0.8f + 0.4f * std::fabs(rng.uniform_pm1());
        }
        const float ws = 1.0f / std::sqrt(static_cast<float>(H));
        for (size_t i = 0; i < static_cast<size_t>(H) * H; ++i) {
            pWE[i] = float_to_bf16(rng.uniform_pm1() * ws);
            pWH[i] = float_to_bf16(rng.uniform_pm1() * ws);
        }
        poison_bytes(bufO.contents, static_cast<size_t>(B) * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainMtpDsparkParams p{B, 8u, H, 256u, 200192u, 200058u, eps, 30.0f, in_stride, out_stride, 16u, 0u};
        std::memcpy(bufP.contents, &p, sizeof(p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("mtp_fuse_embed_hidden_bf16")];
        [ctx.arg_table setAddress:bufE.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufH.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufNE.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufNH.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufWE.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufWH.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 4u), B, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] mtp_fuse_embed_hidden_bf16 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> exp_o(static_cast<size_t>(B) * H, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<double> en(H), hn(H);
            double sqe = 0.0, sqh = 0.0;
            for (uint32_t k = 0; k < H; ++k) {
                const double ve = static_cast<double>(bf16_to_float(pE[static_cast<size_t>(b) * in_stride + k]));
                const double vh = static_cast<double>(bf16_to_float(pH[static_cast<size_t>(b) * in_stride + k]));
                sqe += ve * ve;
                sqh += vh * vh;
            }
            const double ire = 1.0 / std::sqrt(sqe / static_cast<double>(H) + eps);
            const double irh = 1.0 / std::sqrt(sqh / static_cast<double>(H) + eps);
            for (uint32_t k = 0; k < H; ++k) {
                en[k] = static_cast<double>(bf16_to_float(pE[static_cast<size_t>(b) * in_stride + k])) * ire * pNE[k];
                hn[k] = static_cast<double>(bf16_to_float(pH[static_cast<size_t>(b) * in_stride + k])) * irh * pNH[k];
            }
            for (uint32_t o = 0; o < H; ++o) {
                double acc = 0.0;
                for (uint32_t k = 0; k < H; ++k) {
                    acc += en[k] * static_cast<double>(bf16_to_float(pWE[static_cast<size_t>(o) * H + k]));
                    acc += hn[k] * static_cast<double>(bf16_to_float(pWH[static_cast<size_t>(o) * H + k]));
                }
                exp_o[static_cast<size_t>(b) * H + o] = acc;
            }
        }
        std::string lbl = "mtp_fuse(B=" + std::to_string(B) + ",H=" + std::to_string(H) + (outlier_1e5 ? ",1e5)" : ")");
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 exp_o.data(), B, H, out_stride, 2.5e-2, 5e-3, stats);
    }
}

inline bool test_dspark_markov(Metal4Context& ctx,
                               const std::map<std::string, id<MTLComputePipelineState>>& psos,
                               uint32_t B,
                               uint32_t H,
                               uint32_t R,
                               bool include_null_slot0,
                               bool outlier_1e5,
                               GateStatsView stats) {
    @autoreleasepool {
        Rng rng(57501ull + B * 31 + H * 13 + R * 7);
        const uint32_t block_size = 8u;
        const uint32_t in_stride = H + 5u;
        const uint32_t out_stride = R + 3u;
        const uint32_t num_state_rows = B + 2u;

        id<MTLBuffer> bufH  = ctx.alloc_buffer(static_cast<size_t>(B) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufWi = ctx.alloc_buffer(static_cast<size_t>(R) * H * sizeof(uint16_t));
        id<MTLBuffer> bufWr = ctx.alloc_buffer(static_cast<size_t>(R) * R * sizeof(uint16_t));
        id<MTLBuffer> bufGb = ctx.alloc_buffer(static_cast<size_t>(R) * sizeof(float));
        id<MTLBuffer> bufSp = ctx.alloc_buffer(static_cast<size_t>(block_size) * R * sizeof(uint16_t));
        id<MTLBuffer> bufSl = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufSt = ctx.alloc_buffer((static_cast<size_t>(num_state_rows) * R + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufDo = ctx.alloc_buffer(static_cast<size_t>(B) * block_size * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP  = ctx.alloc_buffer(sizeof(GrainMtpDsparkParams));
        ctx.commit_residency();

        auto* pH  = static_cast<uint16_t*>(bufH.contents);
        auto* pWi = static_cast<uint16_t*>(bufWi.contents);
        auto* pWr = static_cast<uint16_t*>(bufWr.contents);
        auto* pGb = static_cast<float*>(bufGb.contents);
        auto* pSp = static_cast<uint16_t*>(bufSp.contents);
        auto* pSl = static_cast<int32_t*>(bufSl.contents);
        auto* pSt = static_cast<float*>(bufSt.contents);

        for (size_t i = 0; i < static_cast<size_t>(B) * in_stride; ++i) {
            float v = rng.uniform_pm1();
            if (outlier_1e5 && (i % 59u == 0u)) v *= 1e5f;
            pH[i] = float_to_bf16(v);
        }
        const float swi = 1.0f / std::sqrt(static_cast<float>(H));
        const float swr = 1.0f / std::sqrt(static_cast<float>(R));
        for (size_t i = 0; i < static_cast<size_t>(R) * H; ++i) pWi[i] = float_to_bf16(rng.uniform_pm1() * swi);
        for (size_t i = 0; i < static_cast<size_t>(R) * R; ++i) pWr[i] = float_to_bf16(rng.uniform_pm1() * swr);
        for (uint32_t r = 0; r < R; ++r) pGb[r] = 0.25f * rng.uniform_pm1();
        for (size_t i = 0; i < static_cast<size_t>(block_size) * R; ++i) pSp[i] = float_to_bf16(0.5f * rng.uniform_pm1());

        poison_f32(bufSt.contents, static_cast<size_t>(num_state_rows) * R + kGuardElems);
        std::vector<float> null_sentinel(R);
        for (uint32_t r = 0; r < R; ++r) {
            null_sentinel[r] = 1234.5f + static_cast<float>(r);
            pSt[r] = null_sentinel[r];
        }
        std::vector<double> init_state(static_cast<size_t>(num_state_rows) * R, 0.0);
        for (uint32_t s = 1; s < num_state_rows; ++s) {
            for (uint32_t r = 0; r < R; ++r) {
                const float v = 0.5f * rng.uniform_pm1();
                pSt[static_cast<size_t>(s) * R + r] = v;
                init_state[static_cast<size_t>(s) * R + r] = static_cast<double>(v);
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            pSl[b] = (include_null_slot0 && b == 0u) ? 0 : static_cast<int32_t>(b + 1u);
        }
        poison_bytes(bufDo.contents, static_cast<size_t>(B) * block_size * out_stride * sizeof(uint16_t) + kGuardBytes);

        GrainMtpDsparkParams p{B, block_size, H, R, 200192u, 200058u, 1e-6f, 30.0f, in_stride, out_stride, num_state_rows, 0u};
        std::memcpy(bufP.contents, &p, sizeof(p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("dspark_markov_step_bf16")];
        [ctx.arg_table setAddress:bufH.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufWi.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufWr.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufGb.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSp.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufSl.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufSt.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufDo.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] dspark_markov_step_bf16 failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }
        if (!verify_guard_f32(bufSt.contents, static_cast<size_t>(num_state_rows) * R, kGuardElems)) {
            std::printf("[FAIL] dspark_markov state guard corrupted!\n");
            ++stats.failed;
            return false;
        }
        // STRICT null-row-0 immutability check!
        if (std::memcmp(pSt, null_sentinel.data(), R * sizeof(float)) != 0) {
            std::printf("[FAIL] dspark_markov_step_bf16 NULL ROW 0 WAS MODIFIED!\n");
            ++stats.failed;
            return false;
        }

        std::vector<double> exp_do(static_cast<size_t>(B) * block_size * R, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            const int32_t sl = pSl[b];
            const bool valid = (sl > 0 && static_cast<uint32_t>(sl) < num_state_rows);
            for (uint32_t r = 0; r < R; ++r) {
                double u = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    u += static_cast<double>(bf16_to_float(pWi[static_cast<size_t>(r) * H + h])) *
                         static_cast<double>(bf16_to_float(pH[static_cast<size_t>(b) * in_stride + h]));
                }
                double v = 0.0;
                if (valid) {
                    for (uint32_t j = 0; j < R; ++j) {
                        v += static_cast<double>(bf16_to_float(pWr[static_cast<size_t>(r) * R + j])) *
                             init_state[static_cast<size_t>(sl) * R + j];
                    }
                }
                const double sp = valid ? init_state[static_cast<size_t>(sl) * R + r] : 0.0;
                const double g = ref_sigmoid(u + v + pGb[r]);
                const double cand = ref_safe_tanh(u + v);
                const double s_new = (1.0 - g) * sp + g * cand;
                if (valid) {
                    const float got_s = pSt[static_cast<size_t>(sl) * R + r];
                    if (!std::isfinite(got_s) || std::fabs(static_cast<double>(got_s) - s_new) > 1e-3) {
                        std::printf("[FAIL] dspark_markov state mismatch slot=%d r=%u got=%.6g exp=%.6g\n",
                                    sl, r, got_s, s_new);
                        ++stats.failed;
                        return false;
                    }
                }
                for (uint32_t t = 0; t < block_size; ++t) {
                    const double xt = s_new + static_cast<double>(bf16_to_float(pSp[static_cast<size_t>(t) * R + r]));
                    exp_do[static_cast<size_t>(b * block_size + t) * R + r] = xt * ref_sigmoid(xt);
                }
            }
        }
        std::string lbl = "dspark_markov(B=" + std::to_string(B) + ",H=" + std::to_string(H) + ",R=" + std::to_string(R) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufDo.contents),
                                 exp_do.data(), B * block_size, R, out_stride, 2e-2, 5e-3, stats);
    }
}

// ===========================================================================
// 8. Artifact 4 Roofline Gate: moe_nvfp4_w4a16_decode_bm1 >= 240 GB/s on M5 Pro
// ===========================================================================

inline bool test_moe_nvfp4_roofline_gate(Metal4Context& ctx,
                                         const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                         GateStatsView stats) {
    @autoreleasepool {
        // Inkling-2-Mini fused w13 decode shape scaled to stream out of SLC:
        // E=32, top_k=6, N=4608 (2*I), K=2304 -> active weight+scale bytes = 6 * 4608 * (2304/2 + 2304/16) = 35.83 MB!
        const uint32_t M = 1u;
        const uint32_t E = 32u;
        const uint32_t top_k = 6u;
        const uint32_t N = 4608u;
        const uint32_t K = 2304u;
        const uint32_t k_padded = grain_s_elems_4bit(K); // 2304 is already multiple of 256!
        const uint32_t b_row_bytes = k_padded / 2u;
        const uint32_t b_scale_stride = k_padded / 16u;

        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufW = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_row_bytes);
        id<MTLBuffer> bufS = ctx.alloc_buffer(static_cast<size_t>(E) * N * b_scale_stride);
        id<MTLBuffer> bufGS = ctx.alloc_buffer(static_cast<size_t>(E) * sizeof(float));
        id<MTLBuffer> bufBias = ctx.alloc_buffer(static_cast<size_t>(E) * N * sizeof(uint16_t));
        id<MTLBuffer> bufEids = ctx.alloc_buffer(static_cast<size_t>(top_k) * sizeof(int32_t));
        id<MTLBuffer> bufAmap = ctx.alloc_buffer(static_cast<size_t>(top_k) * sizeof(int32_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(top_k) * N * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSituMoeParams));
        ctx.commit_residency();

        std::memset(bufA.contents, 0x3C, static_cast<size_t>(M) * K * sizeof(uint16_t));
        std::memset(bufW.contents, 0x22, static_cast<size_t>(E) * N * b_row_bytes);
        std::memset(bufS.contents, 0x38, static_cast<size_t>(E) * N * b_scale_stride);
        auto* pGS = static_cast<float*>(bufGS.contents);
        std::fill(pGS, pGS + E, 1.0f);
        std::memset(bufBias.contents, 0, static_cast<size_t>(E) * N * sizeof(uint16_t));
        auto* pEids = static_cast<int32_t*>(bufEids.contents);
        auto* pAmap = static_cast<int32_t*>(bufAmap.contents);
        for (uint32_t k = 0; k < top_k; ++k) {
            pEids[k] = static_cast<int32_t>((k * 5u + 1u) % E);
            pAmap[k] = 0;
        }

        GrainSituMoeParams params{M, N, K, E, top_k, 0u, 16u, k_padded, K, b_scale_stride, N, 0u, 0u, 0u, 1u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        auto run_once = [&](bool ts, double& sec_out) -> bool {
            if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            if (ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap atIndex:0];
            }
            [enc setComputePipelineState:psos.at("moe_nvfp4_w4a16_decode_bm1")];
            [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufS.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufGS.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), top_k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap atIndex:1];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            std::string err;
            if (!ctx.submit_and_wait(err)) return false;
            if (ts) {
                std::vector<uint64_t> ticks;
                if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) return false;
                sec_out = ctx.ticks_to_sec(ticks[1] - ticks[0]);
            }
            return true;
        };

        double dummy = 0.0;
        for (int w = 0; w < 5; ++w) {
            if (!run_once(false, dummy)) {
                std::printf("[FAIL] moe_nvfp4 roofline warmup failed\n");
                ++stats.failed;
                return false;
            }
        }
        std::vector<double> secs;
        for (int it = 0; it < 15; ++it) {
            double s = 0.0;
            if (!run_once(true, s)) {
                std::printf("[FAIL] moe_nvfp4 roofline timing failed\n");
                ++stats.failed;
                return false;
            }
            secs.push_back(s);
        }
        std::sort(secs.begin(), secs.end());
        const double med_sec = secs[secs.size() / 2];
        const double min_sec = secs[0];
        const double bytes = static_cast<double>(top_k) * static_cast<double>(N) *
                             (static_cast<double>(K) / 2.0 + static_cast<double>(K) / 16.0 + 4.0) +
                             static_cast<double>(K) * 2.0;
        const double med_gbps = (bytes / med_sec) * 1e-9;
        const double peak_gbps = (bytes / min_sec) * 1e-9;
        if (peak_gbps < 240.0) {
            std::printf("[FAIL] Roofline gate moe_nvfp4_w4a16_decode_bm1: med=%.1f GB/s, peak=%.1f GB/s < 240.0 GB/s (med=%.3f ms)\n",
                        med_gbps, peak_gbps, med_sec * 1e3);
            ++stats.failed;
            return false;
        }
        std::printf("[PASS] Roofline gate moe_nvfp4_w4a16_decode_bm1 (E=32,k=6,N=4608,K=2304): med=%.1f GB/s (%.3f ms), peak=%.1f GB/s (%.3f ms) [>= 240 GB/s]\n",
                    med_gbps, med_sec * 1e3, peak_gbps, min_sec * 1e3);
        ++stats.passed;
        return true;
    }
}

// ===========================================================================
// Master M3 Gate Entrypoint
// ===========================================================================

inline void run_all_m3_gates(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             GateStatsView stats) {
    std::printf("\n=== M3 Gate Suite (Looped-Core Inkling-2-Mini + Ring Verify #120 + DFlash2 + MTP/DSpark) ===\n");

    // 1. attn_res_mix_bf16 (M in {1, 4, 8, 17, 64}, tile +/- 1, num_sources up to 32, |x|=1e5)
    test_attn_res(ctx, psos, 1,  2304, 12, false, false, stats);
    test_attn_res(ctx, psos, 4,  257,  8,  true,  false, stats);
    test_attn_res(ctx, psos, 8,  63,   4,  false, true,  stats);
    test_attn_res(ctx, psos, 17, 65,   32, true,  false, stats);
    test_attn_res(ctx, psos, 64, 255,  6,  false, true,  stats);

    // 2. sconv_step_bf16 & sconv_prefill_bf16 (static & dynamic, boundary D/T, null-row-0 immutability!)
    test_sconv(ctx, psos, 4, 1,  2304, false, false, true, stats);
    test_sconv(ctx, psos, 4, 8,  257,  true,  false, true, stats);
    test_sconv(ctx, psos, 2, 4,  63,   false, false, true, stats);
    test_sconv(ctx, psos, 2, 17, 255,  false, true,  true, stats);
    test_sconv(ctx, psos, 2, 64, 257,  true,  true,  true, stats);
    test_sconv(ctx, psos, 1, 1,  65,   true,  true,  true, stats);

    // 3. loop_controller_gate_bf16, qk_l2_clip_value_norm_bf16, logit_softcap_bf16_to_f32
    test_loop_controller_gate(ctx, psos, 1,  2304, 0, 128, false, stats);
    test_loop_controller_gate(ctx, psos, 8,  257,  1, 63,  true,  stats);
    test_loop_controller_gate(ctx, psos, 17, 65,   2, 257, false, stats);
    test_loop_controller_gate(ctx, psos, 64, 255,  2, 64,  false, stats);
    test_qk_l2_clip_value_norm(ctx, psos, 1,  16, 2, 128, true,  false, stats);
    test_qk_l2_clip_value_norm(ctx, psos, 8,  8,  2, 129, false, true,  stats);
    test_qk_l2_clip_value_norm(ctx, psos, 17, 16, 4, 64,  true,  true,  stats);
    test_qk_l2_clip_value_norm(ctx, psos, 64, 8,  2, 63,  true,  false, stats);
    test_logit_softcap(ctx, psos, 1, 200192, 200058, 30.0f, stats);
    test_logit_softcap(ctx, psos, 8, 4097,   4001,   30.0f, stats);

    // 4. situ_moe (router_topk_bias_bf16, situ_activation_bf16, moe_nvfp4_w4a16 decode & prefill)
    test_situ_router(ctx, psos, 1,  64,  6, true,  true,  false, stats);
    test_situ_router(ctx, psos, 8,  64,  6, false, true,  true,  stats);
    test_situ_router(ctx, psos, 17, 129, 8, true,  false, true,  stats);
    test_situ_router(ctx, psos, 64, 32,  4, false, false, false, stats);
    test_situ_activation(ctx, psos, 1,  1024, true,  false, stats);
    test_situ_activation(ctx, psos, 8,  257,  false, true,  stats);
    test_situ_activation(ctx, psos, 17, 63,   true,  true,  stats);
    test_situ_activation(ctx, psos, 64, 65,   false, false, stats);
    // Inkling-2-Mini (H=2304, fused w13 & w2) + Qwen4 (H=2048) + K=2880 padded + K%32==16 + |x|=1e5
    test_moe_nvfp4(ctx, psos, 1,  129, 2304, 8, 6, false, false, false, false, stats);
    test_moe_nvfp4(ctx, psos, 1,  129, 1024, 8, 6, false, true,  true,  false, stats);
    test_moe_nvfp4(ctx, psos, 4,  97,  2048, 8, 4, false, false, false, true,  stats);
    test_moe_nvfp4(ctx, psos, 8,  63,  112,  4, 2, false, false, true,  false, stats); // K%32==16!
    test_moe_nvfp4(ctx, psos, 17, 129, 2304, 8, 4, true,  false, false, false, stats);
    test_moe_nvfp4(ctx, psos, 33, 65,  2048, 6, 4, true,  true,  true,  true,  stats);
    test_moe_nvfp4(ctx, psos, 16, 63,  112,  4, 2, true,  false, false, false, stats); // K%32==16 prefill!

    // 5. ring_verify 3-launch pipeline (greedy + Philox B=1 vs B=4 + wraparound 8+4->2 + null-row-0)
    test_ring_verify_pipeline(ctx, psos, stats);

    // 6. dflash2 (context_fuse L=4 & L=5, embed_norm_mask, shortlist_select + -inf guard)
    test_dflash2(ctx, psos, 1,  2304, 4, 256, true,  false, stats);
    test_dflash2(ctx, psos, 4,  257,  5, 257, true,  true,  stats);
    test_dflash2(ctx, psos, 8,  63,   4, 63,  false, true,  stats);

    // 7. mtp_dspark (mtp_fuse_embed_hidden_bf16 + dspark_markov_step_bf16 + null-row-0)
    test_mtp_fuse(ctx, psos, 1,  2048, false, stats);
    test_mtp_fuse(ctx, psos, 4,  257,  true,  stats);
    test_mtp_fuse(ctx, psos, 17, 63,   false, stats);
    test_dspark_markov(ctx, psos, 4, 2304, 256, true, false, stats);
    test_dspark_markov(ctx, psos, 2, 257,  63,  true, true,  stats);
    test_dspark_markov(ctx, psos, 2, 65,   257, true, false, stats);

    // 8. Artifact 4 Roofline Gate on moe_nvfp4_w4a16_decode_bm1 (>= 240 GB/s on M5 Pro)
    test_moe_nvfp4_roofline_gate(ctx, psos, stats);
}

} // namespace grain::m3_gate
