#pragma once

#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/linear.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/attention.h"
#include "grain/abi/state.h"
#include "grain/abi/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace grain::m1_gate {

using namespace grain::ref;

struct GateStatsView {
    int& passed;
    int& failed;
};

static constexpr size_t kGuardElems = 1024;
static constexpr size_t kGuardBytes = 4096;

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
            float gf = bf16_to_float(got_bf16[static_cast<size_t>(m) * stride + n]);
            double e = expected[static_cast<size_t>(m) * N + n];
            if (!std::isfinite(gf)) {
                ++bad;
                continue;
            }
            double d = std::fabs(static_cast<double>(gf) - e);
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
    bool ok = (bad == 0) && (norm_max <= max_norm_tol) && (nrmse <= nrmse_tol);
    if (!ok) {
        std::printf("[FAIL] %s: nan/inf=%zu max_abs=%.6g norm_max=%.6g (tol %.3g) nrmse=%.6g (tol %.3g)\n",
                    label.c_str(), bad, max_abs, norm_max, max_norm_tol, nrmse, nrmse_tol);
        ++stats.failed;
        return false;
    }
    ++stats.passed;
    return true;
}

// ===========================================================================
// 1. Norm, RoPE & SwiGLU Gates
// ===========================================================================

inline bool test_rmsnorm(Metal4Context& ctx,
                         const std::map<std::string, id<MTLComputePipelineState>>& psos,
                         uint32_t M,
                         uint32_t H,
                         GateStatsView stats) {
    @autoreleasepool {
        Rng rng(11001ull + M * 37 + H * 13);
        const float eps = 1e-6f;
        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufW = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainRmsNormParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        auto* pW = static_cast<float*>(bufW.contents);
        std::vector<double> x_ref(static_cast<size_t>(M) * H);
        std::vector<double> w_ref(H);
        for (size_t i = 0; i < x_ref.size(); ++i) {
            pX[i] = float_to_bf16(rng.uniform_pm1() * 3.0f);
            x_ref[i] = static_cast<double>(bf16_to_float(pX[i]));
        }
        for (uint32_t i = 0; i < H; ++i) {
            pW[i] = 0.5f + rng.uniform_pm1() * 0.5f;
            w_ref[i] = static_cast<double>(pW[i]);
        }
        poison_bytes(bufY.contents, static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);

        GrainRmsNormParams params{M, H, H, H, 0u, eps, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("rmsnorm_bf16")];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] rmsnorm_bf16(%u,%u): %s\n", M, H, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> y_ref(static_cast<size_t>(M) * H);
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
                double v = x_ref[static_cast<size_t>(m) * H + h];
                ss += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
            for (uint32_t h = 0; h < H; ++h) {
                y_ref[static_cast<size_t>(m) * H + h] = x_ref[static_cast<size_t>(m) * H + h] * inv_rms * w_ref[h];
            }
        }
        return check_bf16_vs_f64("rmsnorm_bf16(" + std::to_string(M) + "," + std::to_string(H) + ")",
                                 static_cast<const uint16_t*>(bufY.contents), y_ref.data(), M, H, H,
                                 2e-2, 5e-3, stats);
    }
}

inline bool test_residual_rmsnorm(Metal4Context& ctx,
                                  const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                  uint32_t M,
                                  uint32_t H,
                                  GateStatsView stats) {
    @autoreleasepool {
        Rng rng(12001ull + M * 37 + H * 13);
        const float eps = 1e-6f;
        id<MTLBuffer> bufH = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufW = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainRmsNormParams));
        ctx.commit_residency();

        poison_bytes(bufH.contents, static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufY.contents, static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);

        auto* pH = static_cast<uint16_t*>(bufH.contents);
        auto* pX = static_cast<uint16_t*>(bufX.contents);
        auto* pW = static_cast<float*>(bufW.contents);
        std::vector<double> h_ref(static_cast<size_t>(M) * H);
        std::vector<double> w_ref(H);
        for (size_t i = 0; i < h_ref.size(); ++i) {
            pH[i] = float_to_bf16(rng.uniform_pm1() * 2.0f);
            pX[i] = float_to_bf16(rng.uniform_pm1() * 2.0f);
            uint16_t sum_bf = float_to_bf16(bf16_to_float(pH[i]) + bf16_to_float(pX[i]));
            h_ref[i] = static_cast<double>(bf16_to_float(sum_bf));
        }
        for (uint32_t i = 0; i < H; ++i) {
            pW[i] = 0.5f + rng.uniform_pm1() * 0.5f;
            w_ref[i] = static_cast<double>(pW[i]);
        }

        GrainRmsNormParams params{M, H, H, H, H, eps, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("residual_rmsnorm_bf16")];
        [ctx.arg_table setAddress:bufH.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] residual_rmsnorm_bf16(%u,%u): %s\n", M, H, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> y_ref(static_cast<size_t>(M) * H);
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
                double v = h_ref[static_cast<size_t>(m) * H + h];
                ss += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
            for (uint32_t h = 0; h < H; ++h) {
                y_ref[static_cast<size_t>(m) * H + h] = h_ref[static_cast<size_t>(m) * H + h] * inv_rms * w_ref[h];
            }
        }
        bool ok_h = check_bf16_vs_f64("residual_rmsnorm_h(" + std::to_string(M) + "," + std::to_string(H) + ")",
                                      static_cast<const uint16_t*>(bufH.contents), h_ref.data(), M, H, H,
                                      1e-5, 1e-6, stats);
        bool ok_y = check_bf16_vs_f64("residual_rmsnorm_y(" + std::to_string(M) + "," + std::to_string(H) + ")",
                                      static_cast<const uint16_t*>(bufY.contents), y_ref.data(), M, H, H,
                                      2e-2, 5e-3, stats);
        return ok_h && ok_y;
    }
}

inline bool test_qk_rmsnorm_rope(Metal4Context& ctx,
                                 const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                 uint32_t M,
                                 uint32_t Hq,
                                 uint32_t Hkv,
                                 uint32_t D,
                                 bool include_neg_pos,
                                 GateStatsView stats) {
    @autoreleasepool {
        Rng rng(13001ull + M * 41 + Hq * 7 + D);
        const float eps = 1e-6f;
        const float theta = 1000000.0f;
        const uint32_t q_stride = Hq * D;
        const uint32_t k_stride = Hkv * D;

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * q_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufK = ctx.alloc_buffer(static_cast<size_t>(M) * k_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufQW = ctx.alloc_buffer(static_cast<size_t>(D) * sizeof(float));
        id<MTLBuffer> bufKW = ctx.alloc_buffer(static_cast<size_t>(D) * sizeof(float));
        id<MTLBuffer> bufPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQkNormRopeParams));
        ctx.commit_residency();

        poison_bytes(bufQ.contents, static_cast<size_t>(M) * q_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufK.contents, static_cast<size_t>(M) * k_stride * sizeof(uint16_t) + kGuardBytes);

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pK = static_cast<uint16_t*>(bufK.contents);
        auto* pQW = static_cast<float*>(bufQW.contents);
        auto* pKW = static_cast<float*>(bufKW.contents);
        auto* pPos = static_cast<int32_t*>(bufPos.contents);

        std::vector<double> q_ref(static_cast<size_t>(M) * q_stride);
        std::vector<double> k_ref(static_cast<size_t>(M) * k_stride);
        for (size_t i = 0; i < q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1() * 2.0f);
            q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }
        for (size_t i = 0; i < k_ref.size(); ++i) {
            pK[i] = float_to_bf16(rng.uniform_pm1() * 2.0f);
            k_ref[i] = static_cast<double>(bf16_to_float(pK[i]));
        }
        for (uint32_t d = 0; d < D; ++d) {
            pQW[d] = 0.7f + 0.4f * rng.uniform_pm1();
            pKW[d] = 0.7f + 0.4f * rng.uniform_pm1();
        }
        for (uint32_t m = 0; m < M; ++m) {
            if (include_neg_pos && (m == M - 1u)) {
                pPos[m] = -1;
            } else {
                pPos[m] = static_cast<int32_t>(m * 3u + 17u);
            }
        }

        GrainQkNormRopeParams params{M, Hq, Hkv, D, q_stride, k_stride, eps, theta, D, 0u, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("qk_rmsnorm_rope_bf16")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufQW.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufKW.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(Hq + Hkv, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] qk_rmsnorm_rope(%u,%u,%u,%u): %s\n", M, Hq, Hkv, D, err.c_str());
            ++stats.failed;
            return false;
        }

        auto apply_ref = [&](std::vector<double>& buf, uint32_t nheads, uint32_t stride, const float* w) {
            const uint32_t half_d = D / 2u;
            for (uint32_t m = 0; m < M; ++m) {
                if (pPos[m] < 0) continue; // untouched!
                double fpos = static_cast<double>(pPos[m]);
                for (uint32_t h = 0; h < nheads; ++h) {
                    double* row = buf.data() + static_cast<size_t>(m) * stride + h * D;
                    double ss = 0.0;
                    for (uint32_t d = 0; d < D; ++d) ss += row[d] * row[d];
                    double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
                    for (uint32_t d = 0; d < half_d; ++d) {
                        double x0 = row[d] * inv_rms * static_cast<double>(w[d]);
                        double x1 = row[d + half_d] * inv_rms * static_cast<double>(w[d + half_d]);
                        double inv_freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(d) / static_cast<double>(D));
                        double ang = fpos * inv_freq;
                        double c = std::cos(ang);
                        double s = std::sin(ang);
                        row[d] = x0 * c - x1 * s;
                        row[d + half_d] = x1 * c + x0 * s;
                    }
                }
            }
        };
        apply_ref(q_ref, Hq, q_stride, pQW);
        apply_ref(k_ref, Hkv, k_stride, pKW);

        bool ok_q = check_bf16_vs_f64("qk_rope_Q(" + std::to_string(M) + "," + std::to_string(D) + ")",
                                      static_cast<const uint16_t*>(bufQ.contents), q_ref.data(),
                                      M, q_stride, q_stride, 2e-2, 5e-3, stats);
        bool ok_k = check_bf16_vs_f64("qk_rope_K(" + std::to_string(M) + "," + std::to_string(D) + ")",
                                      static_cast<const uint16_t*>(bufK.contents), k_ref.data(),
                                      M, k_stride, k_stride, 2e-2, 5e-3, stats);
        return ok_q && ok_k;
    }
}

inline bool test_swiglu(Metal4Context& ctx,
                        const std::map<std::string, id<MTLComputePipelineState>>& psos,
                        uint32_t M,
                        uint32_t I,
                        uint32_t layout,
                        GateStatsView stats) {
    @autoreleasepool {
        Rng rng(14001ull + M * 29 + I * 11 + layout * 7);
        const uint32_t g_stride = (layout == 0u) ? I : (2u * I);
        id<MTLBuffer> bufG = ctx.alloc_buffer(static_cast<size_t>(M) * g_stride * sizeof(uint16_t));
        id<MTLBuffer> bufU = ctx.alloc_buffer(static_cast<size_t>(M) * I * sizeof(uint16_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * I * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSwigluParams));
        ctx.commit_residency();

        auto* pG = static_cast<uint16_t*>(bufG.contents);
        auto* pU = static_cast<uint16_t*>(bufU.contents);
        std::vector<double> o_ref(static_cast<size_t>(M) * I);

        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < I; ++i) {
                uint16_t gb = float_to_bf16(rng.uniform_pm1() * 4.0f);
                uint16_t ub = float_to_bf16(rng.uniform_pm1() * 2.0f);
                if (layout == 0u) {
                    pG[static_cast<size_t>(m) * I + i] = gb;
                    pU[static_cast<size_t>(m) * I + i] = ub;
                } else if (layout == 1u) {
                    pG[static_cast<size_t>(m) * g_stride + i] = gb;
                    pG[static_cast<size_t>(m) * g_stride + I + i] = ub;
                } else {
                    pG[static_cast<size_t>(m) * g_stride + 2u * i] = gb;
                    pG[static_cast<size_t>(m) * g_stride + 2u * i + 1u] = ub;
                }
                double gf = static_cast<double>(bf16_to_float(gb));
                double uf = static_cast<double>(bf16_to_float(ub));
                o_ref[static_cast<size_t>(m) * I + i] = (gf / (1.0 + std::exp(-gf))) * uf;
            }
        }
        poison_bytes(bufO.contents, static_cast<size_t>(M) * I * sizeof(uint16_t) + kGuardBytes);

        GrainSwigluParams params{M, I, g_stride, I, I, layout, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("swiglu_bf16")];
        [ctx.arg_table setAddress:bufG.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufU.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(I, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] swiglu_bf16(%u,%u,L%u): %s\n", M, I, layout, err.c_str());
            ++stats.failed;
            return false;
        }
        return check_bf16_vs_f64("swiglu_L" + std::to_string(layout) + "(" + std::to_string(M) + "," + std::to_string(I) + ")",
                                 static_cast<const uint16_t*>(bufO.contents), o_ref.data(), M, I, I,
                                 2e-2, 5e-3, stats);
    }
}

// ===========================================================================
// 2. Paged KV Write, Paged Decode + Combine, Paged Extend, Flash Prefill NAX
// ===========================================================================

inline void ref_causal_gqa_row(const std::vector<double>& q_row, // [Hq, D]
                               const std::vector<double>& K_pool, // [num_pages, page_tokens, Hkv, D]
                               const std::vector<double>& V_pool,
                               const int32_t* bt_row,
                               uint32_t kv_len,
                               uint32_t Hq,
                               uint32_t Hkv,
                               uint32_t D,
                               uint32_t page_tokens,
                               double sm_scale,
                               double* out_row) { // [Hq, D]
    const uint32_t gqa = Hq / Hkv;
    for (uint32_t hq = 0; hq < Hq; ++hq) {
        const uint32_t hkv = hq / gqa;
        if (kv_len == 0u) {
            for (uint32_t d = 0; d < D; ++d) out_row[hq * D + d] = 0.0;
            continue;
        }
        std::vector<double> scores(kv_len);
        double max_s = -1e300;
        for (uint32_t t = 0; t < kv_len; ++t) {
            uint32_t pidx = t / page_tokens;
            uint32_t poff = t % page_tokens;
            int32_t phys = bt_row[pidx];
            size_t base = ((static_cast<size_t>(phys) * page_tokens + poff) * Hkv + hkv) * D;
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                dot += q_row[hq * D + d] * K_pool[base + d];
            }
            scores[t] = dot * sm_scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < kv_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t t = 0; t < kv_len; ++t) {
                uint32_t pidx = t / page_tokens;
                uint32_t poff = t % page_tokens;
                int32_t phys = bt_row[pidx];
                size_t base = ((static_cast<size_t>(phys) * page_tokens + poff) * Hkv + hkv) * D;
                acc += scores[t] * V_pool[base + d];
            }
            out_row[hq * D + d] = acc / denom;
        }
    }
}

inline bool test_paged_kv_write(Metal4Context& ctx,
                                const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                bool is_fp8,
                                float k_scale,
                                float v_scale,
                                GateStatsView stats) {
    @autoreleasepool {
        const uint32_t M = 19, Hkv = 8, D = 128, page_tokens = 64, num_pages = 6;
        const size_t plane_elems = static_cast<size_t>(num_pages) * page_tokens * Hkv * D;
        const size_t elem_bytes = is_fp8 ? 1u : 2u;
        Rng rng(21001ull + (is_fp8 ? 77 : 0));

        id<MTLBuffer> bufKin = ctx.alloc_buffer(static_cast<size_t>(M) * Hkv * D * sizeof(uint16_t));
        id<MTLBuffer> bufVin = ctx.alloc_buffer(static_cast<size_t>(M) * Hkv * D * sizeof(uint16_t));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufKcache = ctx.alloc_buffer(plane_elems * elem_bytes + kGuardBytes);
        id<MTLBuffer> bufVcache = ctx.alloc_buffer(plane_elems * elem_bytes + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainKvWriteParams));
        ctx.commit_residency();

        auto* pKin = static_cast<uint16_t*>(bufKin.contents);
        auto* pVin = static_cast<uint16_t*>(bufVin.contents);
        auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * Hkv * D; ++i) {
            float kv = rng.uniform_pm1() * 2.0f;
            float vv = rng.uniform_pm1() * 2.0f;
            // Include outlier > 448 on row 0 to prove FP8 clamp produces finite +/-448, zero NaN!
            if (is_fp8 && i == 3u) kv = 900.0f;
            pKin[i] = float_to_bf16(kv);
            pVin[i] = float_to_bf16(vv);
        }
        // Mix positive shuffled slots AND negative slots (-1, -7) to verify suppression!
        std::vector<int32_t> slots = {
            130, -1, 63, 64, -7, 320, 195, 257, -1, 0,
            65, 191, -99, 128, 383, 5, 200, -1, 300
        };
        std::memcpy(pSlots, slots.data(), M * sizeof(int32_t));

        poison_bytes(bufKcache.contents, plane_elems * elem_bytes + kGuardBytes);
        poison_bytes(bufVcache.contents, plane_elems * elem_bytes + kGuardBytes);

        GrainKvWriteParams params{M, Hkv, D, Hkv * D, Hkv * D, page_tokens, num_pages, 0u, k_scale, v_scale, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string kname = is_fp8 ? "paged_kv_write_fp8" : "paged_kv_write_bf16";
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(kname)];
        [ctx.arg_table setAddress:bufKin.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufVin.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufKcache.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufVcache.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", kname.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        if (!verify_guard_bytes(bufKcache.contents, plane_elems * elem_bytes, kGuardBytes) ||
            !verify_guard_bytes(bufVcache.contents, plane_elems * elem_bytes, kGuardBytes)) {
            std::printf("[FAIL] %s: GUARD CORRUPTED!\n", kname.c_str());
            ++stats.failed;
            return false;
        }

        // Track which physical slots were written
        std::vector<int32_t> slot_owner(num_pages * page_tokens, -1);
        for (uint32_t m = 0; m < M; ++m) {
            if (slots[m] >= 0) slot_owner[static_cast<size_t>(slots[m])] = static_cast<int32_t>(m);
        }

        bool ok = true;
        for (uint32_t s = 0; s < num_pages * page_tokens && ok; ++s) {
            size_t base = static_cast<size_t>(s) * Hkv * D;
            if (slot_owner[s] < 0) {
                // Unwritten slot MUST remain 0xA5 poisoned!
                const auto* kb = static_cast<const uint8_t*>(bufKcache.contents) + base * elem_bytes;
                const auto* vb = static_cast<const uint8_t*>(bufVcache.contents) + base * elem_bytes;
                for (size_t i = 0; i < static_cast<size_t>(Hkv) * D * elem_bytes; ++i) {
                    if (kb[i] != POISON_BYTE || vb[i] != POISON_BYTE) {
                        std::printf("[FAIL] %s: unwritten slot %u was modified!\n", kname.c_str(), s);
                        ok = false;
                        break;
                    }
                }
            } else {
                uint32_t m = static_cast<uint32_t>(slot_owner[s]);
                for (uint32_t idx = 0; idx < Hkv * D; ++idx) {
                    float k_exp = bf16_to_float(pKin[static_cast<size_t>(m) * Hkv * D + idx]);
                    float v_exp = bf16_to_float(pVin[static_cast<size_t>(m) * Hkv * D + idx]);
                    if (!is_fp8) {
                        uint16_t kg = static_cast<const uint16_t*>(bufKcache.contents)[base + idx];
                        uint16_t vg = static_cast<const uint16_t*>(bufVcache.contents)[base + idx];
                        if (kg != pKin[static_cast<size_t>(m) * Hkv * D + idx] ||
                            vg != pVin[static_cast<size_t>(m) * Hkv * D + idx]) {
                            std::printf("[FAIL] %s: BF16 mismatch at slot %u idx %u\n", kname.c_str(), s, idx);
                            ok = false;
                            break;
                        }
                    } else {
                        uint8_t kg = static_cast<const uint8_t*>(bufKcache.contents)[base + idx];
                        uint8_t vg = static_cast<const uint8_t*>(bufVcache.contents)[base + idx];
                        float kd = fp8_e4m3_decode(kg) * k_scale;
                        float vd = fp8_e4m3_decode(vg) * v_scale;
                        float k_clamped = std::clamp(k_exp / k_scale, -448.0f, 448.0f) * k_scale;
                        float v_clamped = std::clamp(v_exp / v_scale, -448.0f, 448.0f) * v_scale;
                        if (!std::isfinite(kd) || !std::isfinite(vd) ||
                            std::fabs(kd - k_clamped) > std::max(0.05f, 0.15f * std::fabs(k_clamped)) ||
                            std::fabs(vd - v_clamped) > std::max(0.05f, 0.15f * std::fabs(v_clamped))) {
                            std::printf("[FAIL] %s: FP8 mismatch slot %u idx %u got=(%.4g,%.4g) exp=(%.4g,%.4g)\n",
                                        kname.c_str(), s, idx, kd, vd, k_clamped, v_clamped);
                            ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if (ok) ++stats.passed;
        else ++stats.failed;
        return ok;
    }
}

inline bool test_paged_decode(Metal4Context& ctx,
                              const std::map<std::string, id<MTLComputePipelineState>>& psos,
                              bool is_fp8,
                              uint32_t num_splits,
                              const std::vector<int32_t>& seq_lens,
                              GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = static_cast<uint32_t>(seq_lens.size());
        const uint32_t Hq = 32, Hkv = 8, D = 128, page_tokens = 64;
        const uint32_t max_pages_per_seq = 8;
        const uint32_t num_pages = B * max_pages_per_seq + 4;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float k_scale = is_fp8 ? 0.05f : 1.0f;
        const float v_scale = is_fp8 ? 0.05f : 1.0f;
        const size_t plane_elems = static_cast<size_t>(num_pages) * page_tokens * Hkv * D;
        const size_t elem_bytes = is_fp8 ? 1u : 2u;

        Rng rng(22001ull + (is_fp8 ? 500 : 0) + num_splits * 17 + B * 3);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(plane_elems * elem_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(plane_elems * elem_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSL = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufPO = ctx.alloc_buffer(static_cast<size_t>(B) * num_splits * Hq * D * sizeof(float));
        id<MTLBuffer> bufPLSE = ctx.alloc_buffer(static_cast<size_t>(B) * num_splits * Hq * sizeof(float));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPagedDecodeParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::memcpy(bufSL.contents, seq_lens.data(), B * sizeof(int32_t));

        std::vector<double> Q_ref(static_cast<size_t>(B) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        // Assign non-contiguous shuffled physical pages
        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t i = num_pages - 1u; i > 0u; --i) {
            uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1u));
            std::swap(perm[i], perm[j]);
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t p = 0; p < max_pages_per_seq; ++p) {
                pBT[b * max_pages_per_seq + p] = perm[b * max_pages_per_seq + p];
            }
        }

        // Populate only pages used by requests (and fill pool with decoded reference values)
        std::vector<double> K_ref(plane_elems, 0.0);
        std::vector<double> V_ref(plane_elems, 0.0);
        poison_bytes(bufK.contents, plane_elems * elem_bytes);
        poison_bytes(bufV.contents, plane_elems * elem_bytes);

        for (uint32_t b = 0; b < B; ++b) {
            int32_t sl = seq_lens[b];
            if (sl <= 0) continue;
            for (uint32_t t = 0; t < static_cast<uint32_t>(sl); ++t) {
                int32_t phys = pBT[b * max_pages_per_seq + (t / page_tokens)];
                uint32_t poff = t % page_tokens;
                size_t base = (static_cast<size_t>(phys) * page_tokens + poff) * Hkv * D;
                for (uint32_t i = 0; i < Hkv * D; ++i) {
                    float kf = rng.uniform_pm1();
                    float vf = rng.uniform_pm1();
                    if (!is_fp8) {
                        uint16_t kb = float_to_bf16(kf);
                        uint16_t vb = float_to_bf16(vf);
                        static_cast<uint16_t*>(bufK.contents)[base + i] = kb;
                        static_cast<uint16_t*>(bufV.contents)[base + i] = vb;
                        K_ref[base + i] = static_cast<double>(bf16_to_float(kb));
                        V_ref[base + i] = static_cast<double>(bf16_to_float(vb));
                    } else {
                        uint8_t ke = fp8_e4m3_encode(kf / k_scale);
                        uint8_t ve = fp8_e4m3_encode(vf / v_scale);
                        static_cast<uint8_t*>(bufK.contents)[base + i] = ke;
                        static_cast<uint8_t*>(bufV.contents)[base + i] = ve;
                        K_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ke) * k_scale);
                        V_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ve) * v_scale);
                    }
                }
            }
        }

        // Poison ALL scratch (partial_O, partial_lse) and final output + guard!
        poison_f32(bufPO.contents, static_cast<size_t>(B) * num_splits * Hq * D);
        poison_f32(bufPLSE.contents, static_cast<size_t>(B) * num_splits * Hq);
        poison_bytes(bufO.contents, static_cast<size_t>(B) * Hq * D * sizeof(uint16_t) + kGuardBytes);

        GrainPagedDecodeParams params{
            B, Hq, Hkv, D, Hq * D, Hq * D, page_tokens, max_pages_per_seq,
            num_splits, num_pages, sm_scale, k_scale, v_scale, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string kdec = is_fp8 ? "paged_decode_fp8" : "paged_decode_bf16";
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:psos.at(kdec)];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(Hq, 4u), num_splits, B)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:psos.at("paged_decode_combine")];
        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (splits=%u): %s\n", kdec.c_str(), num_splits, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> O_ref(static_cast<size_t>(B) * Hq * D, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(b) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(b + 1u) * Hq * D);
            uint32_t sl = (seq_lens[b] > 0) ? static_cast<uint32_t>(seq_lens[b]) : 0u;
            ref_causal_gqa_row(q_row, K_ref, V_ref, pBT + b * max_pages_per_seq,
                               sl, Hq, Hkv, D, page_tokens, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(b) * Hq * D);
        }
        std::string lbl = kdec + "_s" + std::to_string(num_splits) + "_B" + std::to_string(B);
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), B, Hq * D, Hq * D, 2e-2, 5e-3, stats);
    }
}

inline bool test_paged_extend_mixed(Metal4Context& ctx,
                                    const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                    bool is_fp8,
                                    uint32_t M_override,
                                    GateStatsView stats) {
    @autoreleasepool {
        // Mixed decode + prefill + inactive padded row batch!
        const uint32_t B = 4, Hq = 32, Hkv = 8, D = 128, page_tokens = 64;
        const uint32_t max_pages_per_seq = 6;
        const uint32_t num_pages = B * max_pages_per_seq + 2;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float k_scale = is_fp8 ? 0.05f : 1.0f;
        const float v_scale = is_fp8 ? 0.05f : 1.0f;
        const size_t plane_elems = static_cast<size_t>(num_pages) * page_tokens * Hkv * D;
        const size_t elem_bytes = is_fp8 ? 1u : 2u;

        std::vector<int32_t> seq_lens = {131, 73, 0, 260};
        std::vector<int32_t> req_idx;
        std::vector<int32_t> q_pos;
        if (M_override == 0u) {
            // Req 0 decode (1 row at pos 130), Req 1 prefill (13 rows 60..72),
            // 1 inactive padded row (-1), Req 3 prefill (65 rows 0..64) -> M = 80
            req_idx.push_back(0); q_pos.push_back(130);
            for (int i = 0; i < 13; ++i) { req_idx.push_back(1); q_pos.push_back(60 + i); }
            req_idx.push_back(-1); q_pos.push_back(-1);
            for (int i = 0; i < 65; ++i) { req_idx.push_back(3); q_pos.push_back(i); }
        } else {
            for (uint32_t i = 0; i < M_override; ++i) {
                req_idx.push_back(3);
                q_pos.push_back(static_cast<int32_t>(i));
            }
            seq_lens[3] = static_cast<int32_t>(M_override);
        }
        const uint32_t M = static_cast<uint32_t>(req_idx.size());

        Rng rng(23001ull + (is_fp8 ? 333 : 0) + M * 19);
        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(plane_elems * elem_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(plane_elems * elem_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSL = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufReq = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufQPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPagedExtendParams));
        ctx.commit_residency();

        std::memcpy(bufSL.contents, seq_lens.data(), B * sizeof(int32_t));
        std::memcpy(bufReq.contents, req_idx.data(), M * sizeof(int32_t));
        std::memcpy(bufQPos.contents, q_pos.data(), M * sizeof(int32_t));

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        std::vector<double> Q_ref(static_cast<size_t>(M) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t i = num_pages - 1u; i > 0u; --i) {
            uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1u));
            std::swap(perm[i], perm[j]);
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t p = 0; p < max_pages_per_seq; ++p) {
                pBT[b * max_pages_per_seq + p] = perm[b * max_pages_per_seq + p];
            }
        }

        std::vector<double> K_ref(plane_elems, 0.0);
        std::vector<double> V_ref(plane_elems, 0.0);
        poison_bytes(bufK.contents, plane_elems * elem_bytes);
        poison_bytes(bufV.contents, plane_elems * elem_bytes);
        for (uint32_t b = 0; b < B; ++b) {
            if (seq_lens[b] <= 0) continue;
            for (uint32_t t = 0; t < static_cast<uint32_t>(seq_lens[b]); ++t) {
                int32_t phys = pBT[b * max_pages_per_seq + (t / page_tokens)];
                uint32_t poff = t % page_tokens;
                size_t base = (static_cast<size_t>(phys) * page_tokens + poff) * Hkv * D;
                for (uint32_t i = 0; i < Hkv * D; ++i) {
                    float kf = rng.uniform_pm1();
                    float vf = rng.uniform_pm1();
                    if (!is_fp8) {
                        uint16_t kb = float_to_bf16(kf);
                        uint16_t vb = float_to_bf16(vf);
                        static_cast<uint16_t*>(bufK.contents)[base + i] = kb;
                        static_cast<uint16_t*>(bufV.contents)[base + i] = vb;
                        K_ref[base + i] = static_cast<double>(bf16_to_float(kb));
                        V_ref[base + i] = static_cast<double>(bf16_to_float(vb));
                    } else {
                        uint8_t ke = fp8_e4m3_encode(kf / k_scale);
                        uint8_t ve = fp8_e4m3_encode(vf / v_scale);
                        static_cast<uint8_t*>(bufK.contents)[base + i] = ke;
                        static_cast<uint8_t*>(bufV.contents)[base + i] = ve;
                        K_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ke) * k_scale);
                        V_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ve) * v_scale);
                    }
                }
            }
        }
        poison_bytes(bufO.contents, static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);

        GrainPagedExtendParams params{
            M, B, Hq, Hkv, D, Hq * D, Hq * D, page_tokens, max_pages_per_seq,
            num_pages, sm_scale, k_scale, v_scale, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string kname = is_fp8 ? "paged_extend_fp8" : "paged_extend_bf16";
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(kname)];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufReq.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufQPos.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(Hq, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (M=%u): %s\n", kname.c_str(), M, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> O_ref(static_cast<size_t>(M) * Hq * D, 0.0);
        for (uint32_t r = 0; r < M; ++r) {
            if (req_idx[r] < 0 || q_pos[r] < 0) continue;
            uint32_t b = static_cast<uint32_t>(req_idx[r]);
            uint32_t kvl = (seq_lens[b] > 0) ? std::min(static_cast<uint32_t>(q_pos[r] + 1), static_cast<uint32_t>(seq_lens[b])) : 0u;
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(r) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(r + 1u) * Hq * D);
            ref_causal_gqa_row(q_row, K_ref, V_ref, pBT + b * max_pages_per_seq,
                               kvl, Hq, Hkv, D, page_tokens, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(r) * Hq * D);
        }
        return check_bf16_vs_f64(kname + "(M=" + std::to_string(M) + ")",
                                 static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), M, Hq * D, Hq * D, 2e-2, 5e-3, stats);
    }
}

inline bool test_flash_prefill_nax(Metal4Context& ctx,
                                   const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                   uint32_t M,
                                   uint32_t q_offset,
                                   bool is_fp8,
                                   bool is_paged,
                                   uint32_t Hq,
                                   uint32_t Hkv,
                                   uint32_t D,
                                   GateStatsView stats) {
    @autoreleasepool {
        const uint32_t kv_len = q_offset + M;
        const uint32_t page_tokens = 64u;
        const uint32_t num_pages = grain_div_ceil_u32(kv_len, page_tokens) + 2u;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float k_scale = is_fp8 ? 0.05f : 1.0f;
        const float v_scale = is_fp8 ? 0.05f : 1.0f;
        const size_t elem_bytes = is_fp8 ? 1u : 2u;
        const size_t kv_slots = is_paged ? (static_cast<size_t>(num_pages) * page_tokens) : kv_len;

        Rng rng(24001ull + M * 43 + q_offset * 7 + (is_fp8 ? 1000 : 0) + (is_paged ? 500 : 0) + D);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(kv_slots * Hkv * D * elem_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(kv_slots * Hkv * D * elem_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(num_pages) * sizeof(int32_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainFlashPrefillParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        std::vector<double> Q_ref(static_cast<size_t>(M) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        if (is_paged) {
            for (uint32_t i = num_pages - 1u; i > 0u; --i) {
                uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1u));
                std::swap(perm[i], perm[j]);
            }
        }
        std::memcpy(pBT, perm.data(), num_pages * sizeof(int32_t));

        std::vector<double> K_ref(kv_slots * Hkv * D, 0.0);
        std::vector<double> V_ref(kv_slots * Hkv * D, 0.0);
        poison_bytes(bufK.contents, kv_slots * Hkv * D * elem_bytes);
        poison_bytes(bufV.contents, kv_slots * Hkv * D * elem_bytes);

        for (uint32_t t = 0; t < kv_len; ++t) {
            size_t slot = is_paged ? (static_cast<size_t>(pBT[t / page_tokens]) * page_tokens + (t % page_tokens)) : t;
            size_t base = slot * Hkv * D;
            for (uint32_t i = 0; i < Hkv * D; ++i) {
                float kf = rng.uniform_pm1();
                float vf = rng.uniform_pm1();
                if (!is_fp8) {
                    uint16_t kb = float_to_bf16(kf);
                    uint16_t vb = float_to_bf16(vf);
                    static_cast<uint16_t*>(bufK.contents)[base + i] = kb;
                    static_cast<uint16_t*>(bufV.contents)[base + i] = vb;
                    K_ref[base + i] = static_cast<double>(bf16_to_float(kb));
                    V_ref[base + i] = static_cast<double>(bf16_to_float(vb));
                } else {
                    uint8_t ke = fp8_e4m3_encode(kf / k_scale);
                    uint8_t ve = fp8_e4m3_encode(vf / v_scale);
                    static_cast<uint8_t*>(bufK.contents)[base + i] = ke;
                    static_cast<uint8_t*>(bufV.contents)[base + i] = ve;
                    K_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ke) * k_scale);
                    V_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ve) * v_scale);
                }
            }
        }
        poison_bytes(bufO.contents, static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);

        GrainFlashPrefillParams params{
            M, kv_len, q_offset, Hq, Hkv, D,
            Hq * D, Hkv * D, Hkv * D, Hq * D,
            page_tokens, is_paged ? 1u : 0u, sm_scale, k_scale, v_scale, num_pages
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        const std::string kname = is_fp8 ? "flash_prefill_nax_fp8" : "flash_prefill_nax_bf16";
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(kname)];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(M, 32u), Hq, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (M=%u,off=%u,paged=%d): %s\n", kname.c_str(), M, q_offset, is_paged ? 1 : 0, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<int32_t> ident_bt(num_pages);
        std::iota(ident_bt.begin(), ident_bt.end(), 0);
        const int32_t* ref_bt = is_paged ? pBT : ident_bt.data();
        const uint32_t ref_pt = is_paged ? page_tokens : kv_len;

        std::vector<double> O_ref(static_cast<size_t>(M) * Hq * D, 0.0);
        for (uint32_t r = 0; r < M; ++r) {
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(r) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(r + 1u) * Hq * D);
            ref_causal_gqa_row(q_row, K_ref, V_ref, ref_bt,
                               q_offset + r + 1u, Hq, Hkv, D, ref_pt, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(r) * Hq * D);
        }
        std::string lbl = kname + (is_paged ? "_paged" : "_contig") +
                          "(M=" + std::to_string(M) + ",off=" + std::to_string(q_offset) + ",D=" + std::to_string(D) + ")";
        // P*V stages bfloat P weights in NAX MMA, so BF16 precision tolerance is 3e-2 / 8e-3
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), M, Hq * D, Hq * D, 3e-2, 8e-3, stats);
    }
}

// ===========================================================================
// 2B. Native Block-16 4o6kv Gates (L1-MAE, Write, Decode, Extend, Flash Prefill)
// ===========================================================================

// Helper: poison active BF16 buffer with 0x7FC0_DEAD (NaN) and guard tail with 0xA5.
inline void poison_bf16_with_guard(void* ptr, size_t active_bf16_elems) {
    const size_t active_bytes = active_bf16_elems * sizeof(uint16_t);
    poison_f32(ptr, active_bytes / sizeof(uint32_t));
    if ((active_bytes % sizeof(uint32_t)) != 0u) {
        static_cast<uint16_t*>(ptr)[active_bf16_elems - 1u] = 0x7FC0u;
    }
    poison_bytes(static_cast<uint8_t*>(ptr) + active_bytes, kGuardBytes);
}

inline bool test_4o6kv_l1_mae_superiority(GateStatsView stats) {
    Rng rng(406001ull);
    auto next_u01 = [&]() -> double {
        uint64_t u = rng.next_u64() >> 11; // 53 bits
        return (static_cast<double>(u) + 0.5) / static_cast<double>(1ull << 53);
    };
    constexpr uint32_t kBlocks = 4096u;
    constexpr double kPi = 3.14159265358979323846;

    auto run_dist = [&](const char* name, bool laplacian) -> bool {
        double sum_mae_4o6 = 0.0;
        double sum_mae_div6 = 0.0;
        uint32_t count_four = 0u;
        uint32_t nan_scales = 0u;
        float x16[16];
        uint8_t d8[8];
        uint8_t sc = 0u;

        for (uint32_t b = 0; b < kBlocks; ++b) {
            for (uint32_t j = 0; j < 16u; j += 2u) {
                if (!laplacian) {
                    // Box-Muller N(0, 1)
                    double u1 = std::max(1e-12, next_u01());
                    double u2 = next_u01();
                    double r = std::sqrt(-2.0 * std::log(u1));
                    double theta = 2.0 * kPi * u2;
                    x16[j] = bf16_to_float(float_to_bf16(static_cast<float>(r * std::cos(theta))));
                    x16[j + 1u] = bf16_to_float(float_to_bf16(static_cast<float>(r * std::sin(theta))));
                } else {
                    // Laplace(0, 1) via inverse CDF
                    for (uint32_t k = 0; k < 2u; ++k) {
                        double u = next_u01() - 0.5;
                        double sgn = (u < 0.0) ? -1.0 : 1.0;
                        double v = -sgn * std::log(std::max(1e-12, 1.0 - 2.0 * std::fabs(u)));
                        x16[j + k] = bf16_to_float(float_to_bf16(static_cast<float>(v)));
                    }
                }
            }
            bool picked4 = false;
            sum_mae_4o6 += pack_4o6kv_block16(x16, d8, sc, nullptr, &picked4);
            if (picked4) ++count_four;
            if ((sc & 0x7Fu) == 0x7Fu) ++nan_scales;
            uint8_t sc6 = 0u;
            sum_mae_div6 += pack_fp4_div6_block16(x16, d8, sc6, nullptr);
        }

        const double mae_4o6 = sum_mae_4o6 / static_cast<double>(kBlocks * 16u);
        const double mae_div6 = sum_mae_div6 / static_cast<double>(kBlocks * 16u);
        const double red_pct = (mae_div6 > 0.0) ? (100.0 * (mae_div6 - mae_4o6) / mae_div6) : 0.0;
        const bool ok = (nan_scales == 0u) && (mae_4o6 < mae_div6) && (count_four > 0u);
        std::printf("[%s] 4o6kv L1-MAE (%s, %u blocks): 4o6=%.6f vs div6=%.6f (-%.2f%%, picked4=%u/%u)\n",
                    ok ? "PASS" : "FAIL", name, kBlocks, mae_4o6, mae_div6, red_pct, count_four, kBlocks);
        if (ok) ++stats.passed;
        else ++stats.failed;
        return ok;
    };

    bool ok1 = run_dist("Gaussian", false);
    bool ok2 = run_dist("Laplacian", true);
    return ok1 && ok2;
}

inline bool test_paged_kv_write_4o6(Metal4Context& ctx,
                                    const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                    uint32_t Hkv,
                                    uint32_t D,
                                    float k_scale,
                                    float v_scale,
                                    GateStatsView stats) {
    @autoreleasepool {
        const uint32_t M = 19, page_tokens = 64, num_pages = 6;
        const uint32_t head_bytes = grain_4o6kv_head_bytes(D);
        const uint32_t data_bytes = D >> 1u;
        const uint32_t num_blocks = D >> 4u;
        const size_t total_cache_bytes = static_cast<size_t>(num_pages) * page_tokens * Hkv * head_bytes;
        Rng rng(406100ull + D * 31u + static_cast<uint32_t>(k_scale * 1000.0f));

        id<MTLBuffer> bufKin = ctx.alloc_buffer(static_cast<size_t>(M) * Hkv * D * sizeof(uint16_t));
        id<MTLBuffer> bufVin = ctx.alloc_buffer(static_cast<size_t>(M) * Hkv * D * sizeof(uint16_t));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufKcache = ctx.alloc_buffer(total_cache_bytes + kGuardBytes);
        id<MTLBuffer> bufVcache = ctx.alloc_buffer(total_cache_bytes + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainKvWriteParams));
        ctx.commit_residency();

        auto* pKin = static_cast<uint16_t*>(bufKin.contents);
        auto* pVin = static_cast<uint16_t*>(bufVin.contents);
        auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * Hkv * D; ++i) {
            // Mix wide dynamic ranges so both Candidate 4 and Candidate 6 trigger across blocks
            const float mag = ((i & 31u) == 0u) ? 8.0f : 1.5f;
            pKin[i] = float_to_bf16(rng.uniform_pm1() * mag);
            pVin[i] = float_to_bf16(rng.uniform_pm1() * mag);
        }
        // Edge cases on active row 0:
        //   Block 0: exact all-zeros -> 8 zero bytes + 0x00 scale
        for (uint32_t j = 0; j < 16u; ++j) {
            pKin[j] = float_to_bf16(0.0f);
            pVin[j] = float_to_bf16(0.0f);
        }
        //   Block 1: tiny subnormal values -> clean underflow to zero, no NaN/Inf
        for (uint32_t j = 16u; j < 32u; ++j) {
            pKin[j] = float_to_bf16(1e-6f * ((j & 1u) ? -1.0f : 1.0f));
            pVin[j] = float_to_bf16(1e-6f);
        }
        //   Block 2: |x| = 1e5 BF16 outliers (positive & negative) -> clamped E4M3 <= 448, zero NaN!
        pKin[32u] = float_to_bf16(1e5f);
        pKin[33u] = float_to_bf16(-1e5f);
        pVin[32u] = float_to_bf16(-1e5f);
        pVin[33u] = float_to_bf16(1e5f);

        std::vector<int32_t> slots = {
            130, -1, 63, 64, -7, 320, 195, 257, -1, 0,
            65, 191, -99, 128, 383, 5, 200, -1, 300
        };
        std::memcpy(pSlots, slots.data(), M * sizeof(int32_t));

        poison_bytes(bufKcache.contents, total_cache_bytes + kGuardBytes);
        poison_bytes(bufVcache.contents, total_cache_bytes + kGuardBytes);

        GrainKvWriteParams params{M, Hkv, D, Hkv * D, Hkv * D, page_tokens, num_pages, 0u, k_scale, v_scale, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("paged_kv_write_4o6")];
        [ctx.arg_table setAddress:bufKin.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufVin.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufKcache.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufVcache.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] paged_kv_write_4o6 (D=%u): %s\n", D, err.c_str());
            ++stats.failed;
            return false;
        }

        if (!verify_guard_bytes(bufKcache.contents, total_cache_bytes, kGuardBytes) ||
            !verify_guard_bytes(bufVcache.contents, total_cache_bytes, kGuardBytes)) {
            std::printf("[FAIL] paged_kv_write_4o6 (D=%u): GUARD CORRUPTED!\n", D);
            ++stats.failed;
            return false;
        }

        std::vector<int32_t> slot_owner(num_pages * page_tokens, -1);
        for (uint32_t m = 0; m < M; ++m) {
            if (slots[m] >= 0) slot_owner[static_cast<size_t>(slots[m])] = static_cast<int32_t>(m);
        }

        const auto* gotK = static_cast<const uint8_t*>(bufKcache.contents);
        const auto* gotV = static_cast<const uint8_t*>(bufVcache.contents);
        std::vector<uint8_t> expK(head_bytes), expV(head_bytes);
        bool ok = true;

        for (uint32_t s = 0; s < num_pages * page_tokens && ok; ++s) {
            const size_t slot_byte_base = static_cast<size_t>(s) * Hkv * head_bytes;
            if (slot_owner[s] < 0) {
                for (size_t i = 0; i < static_cast<size_t>(Hkv) * head_bytes; ++i) {
                    if (gotK[slot_byte_base + i] != POISON_BYTE || gotV[slot_byte_base + i] != POISON_BYTE) {
                        std::printf("[FAIL] paged_kv_write_4o6 (D=%u): unwritten slot %u modified!\n", D, s);
                        ok = false;
                        break;
                    }
                }
            } else {
                const uint32_t m = static_cast<uint32_t>(slot_owner[s]);
                for (uint32_t h = 0; h < Hkv && ok; ++h) {
                    const size_t in_off = (static_cast<size_t>(m) * Hkv + h) * D;
                    const size_t rec_off = (static_cast<size_t>(s) * Hkv + h) * head_bytes;
                    pack_4o6kv_head(pKin + in_off, D, k_scale, expK.data(), nullptr);
                    pack_4o6kv_head(pVin + in_off, D, v_scale, expV.data(), nullptr);

                    // Verify zero E4M3 NaN (0x7F/0xFF) in any scale byte
                    for (uint32_t b = 0; b < num_blocks; ++b) {
                        const uint8_t ks = gotK[rec_off + data_bytes + b];
                        const uint8_t vs = gotV[rec_off + data_bytes + b];
                        if ((ks & 0x7Fu) == 0x7Fu || (vs & 0x7Fu) == 0x7Fu) {
                            std::printf("[FAIL] paged_kv_write_4o6 (D=%u): E4M3 NaN scale emitted!\n", D);
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;

                    if (std::memcmp(gotK + rec_off, expK.data(), head_bytes) != 0) {
                        for (uint32_t i = 0; i < head_bytes; ++i) {
                            if (gotK[rec_off + i] != expK[i]) {
                                std::printf("[FAIL] paged_kv_write_4o6 (D=%u,ks=%.3g): K bit mismatch slot=%u h=%u byte=%u got=0x%02X exp=0x%02X\n",
                                            D, k_scale, s, h, i, gotK[rec_off + i], expK[i]);
                                break;
                            }
                        }
                        ok = false;
                        break;
                    }
                    if (std::memcmp(gotV + rec_off, expV.data(), head_bytes) != 0) {
                        for (uint32_t i = 0; i < head_bytes; ++i) {
                            if (gotV[rec_off + i] != expV[i]) {
                                std::printf("[FAIL] paged_kv_write_4o6 (D=%u,vs=%.3g): V bit mismatch slot=%u h=%u byte=%u got=0x%02X exp=0x%02X\n",
                                            D, v_scale, s, h, i, gotV[rec_off + i], expV[i]);
                                break;
                            }
                        }
                        ok = false;
                        break;
                    }
                }
            }
        }
        if (ok) ++stats.passed;
        else ++stats.failed;
        return ok;
    }
}

inline bool test_paged_decode_4o6(Metal4Context& ctx,
                                  const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                  uint32_t Hq,
                                  uint32_t Hkv,
                                  uint32_t D,
                                  uint32_t num_splits,
                                  const std::vector<int32_t>& seq_lens,
                                  float k_scale,
                                  float v_scale,
                                  GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = static_cast<uint32_t>(seq_lens.size());
        const uint32_t page_tokens = 64u;
        uint32_t max_sl = 1u;
        for (int32_t sl : seq_lens) {
            if (sl > 0) max_sl = std::max(max_sl, static_cast<uint32_t>(sl));
        }
        const uint32_t max_pages_per_seq = grain_div_ceil_u32(max_sl, page_tokens) + 1u;
        const uint32_t num_pages = B * max_pages_per_seq + 4u;
        const uint32_t head_bytes = grain_4o6kv_head_bytes(D);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t total_slots = static_cast<size_t>(num_pages) * page_tokens;
        const size_t cache_bytes = total_slots * Hkv * head_bytes;

        Rng rng(406200ull + D * 17u + num_splits * 13u + max_sl * 7u + B * 3u);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(cache_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(cache_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSL = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufPO = ctx.alloc_buffer(static_cast<size_t>(B) * num_splits * Hq * D * sizeof(float));
        id<MTLBuffer> bufPLSE = ctx.alloc_buffer(static_cast<size_t>(B) * num_splits * Hq * sizeof(float));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPagedDecodeParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::memcpy(bufSL.contents, seq_lens.data(), B * sizeof(int32_t));

        std::vector<double> Q_ref(static_cast<size_t>(B) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t i = num_pages - 1u; i > 0u; --i) {
            uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1u));
            std::swap(perm[i], perm[j]);
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t p = 0; p < max_pages_per_seq; ++p) {
                pBT[b * max_pages_per_seq + p] = perm[b * max_pages_per_seq + p];
            }
        }

        std::vector<double> K_ref(total_slots * Hkv * D, 0.0);
        std::vector<double> V_ref(total_slots * Hkv * D, 0.0);
        poison_bytes(bufK.contents, cache_bytes);
        poison_bytes(bufV.contents, cache_bytes);

        auto* pK = static_cast<uint8_t*>(bufK.contents);
        auto* pV = static_cast<uint8_t*>(bufV.contents);
        std::vector<uint16_t> k_tmp(D), v_tmp(D);

        for (uint32_t b = 0; b < B; ++b) {
            const int32_t sl = seq_lens[b];
            if (sl <= 0) continue;
            for (uint32_t t = 0; t < static_cast<uint32_t>(sl); ++t) {
                const int32_t phys = pBT[b * max_pages_per_seq + (t / page_tokens)];
                const uint32_t poff = t % page_tokens;
                const size_t slot = static_cast<size_t>(phys) * page_tokens + poff;
                for (uint32_t h = 0; h < Hkv; ++h) {
                    for (uint32_t d = 0; d < D; ++d) {
                        k_tmp[d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                        v_tmp[d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                    }
                    const size_t rec_off = (slot * Hkv + h) * head_bytes;
                    const size_t ref_off = (slot * Hkv + h) * D;
                    pack_4o6kv_head(k_tmp.data(), D, k_scale, pK + rec_off, K_ref.data() + ref_off);
                    pack_4o6kv_head(v_tmp.data(), D, v_scale, pV + rec_off, V_ref.data() + ref_off);
                }
            }
        }

        // Poison ALL scratch (partial_O, partial_lse) and output with 0x7FC0_DEAD + 0xA5 guard!
        poison_f32(bufPO.contents, static_cast<size_t>(B) * num_splits * Hq * D);
        poison_f32(bufPLSE.contents, static_cast<size_t>(B) * num_splits * Hq);
        poison_bf16_with_guard(bufO.contents, static_cast<size_t>(B) * Hq * D);

        GrainPagedDecodeParams params{
            B, Hq, Hkv, D, Hq * D, Hq * D, page_tokens, max_pages_per_seq,
            num_splits, num_pages, sm_scale, k_scale, v_scale, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:psos.at("paged_decode_4o6")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(Hq, 4u), num_splits, B)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:psos.at("paged_decode_combine")];
        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] paged_decode_4o6 (D=%u,splits=%u): %s\n", D, num_splits, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> O_ref(static_cast<size_t>(B) * Hq * D, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(b) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(b + 1u) * Hq * D);
            uint32_t sl = (seq_lens[b] > 0) ? static_cast<uint32_t>(seq_lens[b]) : 0u;
            ref_causal_gqa_row(q_row, K_ref, V_ref, pBT + b * max_pages_per_seq,
                               sl, Hq, Hkv, D, page_tokens, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(b) * Hq * D);
        }
        std::string lbl = "paged_decode_4o6(D=" + std::to_string(D) + ",s=" + std::to_string(num_splits) +
                          ",maxSL=" + std::to_string(max_sl) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), B, Hq * D, Hq * D, 2e-2, 5e-3, stats);
    }
}

inline bool test_paged_decode_d256_baseline(Metal4Context& ctx,
                                            const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                            bool is_fp8,
                                            uint32_t num_splits,
                                            const std::vector<int32_t>& seq_lens,
                                            GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = static_cast<uint32_t>(seq_lens.size());
        const uint32_t Hq = 16, Hkv = 2, D = 256, page_tokens = 64;
        const uint32_t max_pages_per_seq = 6;
        const uint32_t num_pages = B * max_pages_per_seq + 4;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float k_scale = is_fp8 ? 0.05f : 1.0f;
        const float v_scale = is_fp8 ? 0.05f : 1.0f;
        const size_t plane_elems = static_cast<size_t>(num_pages) * page_tokens * Hkv * D;
        const size_t elem_bytes = is_fp8 ? 1u : 2u;

        Rng rng(22999ull + (is_fp8 ? 500 : 0) + num_splits * 17);
        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(plane_elems * elem_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(plane_elems * elem_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSL = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufPO = ctx.alloc_buffer(static_cast<size_t>(B) * num_splits * Hq * D * sizeof(float));
        id<MTLBuffer> bufPLSE = ctx.alloc_buffer(static_cast<size_t>(B) * num_splits * Hq * sizeof(float));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPagedDecodeParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::memcpy(bufSL.contents, seq_lens.data(), B * sizeof(int32_t));
        std::vector<double> Q_ref(static_cast<size_t>(B) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t p = 0; p < max_pages_per_seq; ++p) {
                pBT[b * max_pages_per_seq + p] = static_cast<int32_t>((b * max_pages_per_seq + p) % num_pages);
            }
        }
        std::vector<double> K_ref(plane_elems, 0.0), V_ref(plane_elems, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            if (seq_lens[b] <= 0) continue;
            for (uint32_t t = 0; t < static_cast<uint32_t>(seq_lens[b]); ++t) {
                int32_t phys = pBT[b * max_pages_per_seq + (t / page_tokens)];
                size_t base = (static_cast<size_t>(phys) * page_tokens + (t % page_tokens)) * Hkv * D;
                for (uint32_t i = 0; i < Hkv * D; ++i) {
                    float kf = rng.uniform_pm1(), vf = rng.uniform_pm1();
                    if (!is_fp8) {
                        uint16_t kb = float_to_bf16(kf), vb = float_to_bf16(vf);
                        static_cast<uint16_t*>(bufK.contents)[base + i] = kb;
                        static_cast<uint16_t*>(bufV.contents)[base + i] = vb;
                        K_ref[base + i] = static_cast<double>(bf16_to_float(kb));
                        V_ref[base + i] = static_cast<double>(bf16_to_float(vb));
                    } else {
                        uint8_t ke = fp8_e4m3_encode(kf / k_scale), ve = fp8_e4m3_encode(vf / v_scale);
                        static_cast<uint8_t*>(bufK.contents)[base + i] = ke;
                        static_cast<uint8_t*>(bufV.contents)[base + i] = ve;
                        K_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ke) * k_scale);
                        V_ref[base + i] = static_cast<double>(fp8_e4m3_decode(ve) * v_scale);
                    }
                }
            }
        }
        poison_f32(bufPO.contents, static_cast<size_t>(B) * num_splits * Hq * D);
        poison_f32(bufPLSE.contents, static_cast<size_t>(B) * num_splits * Hq);
        poison_bf16_with_guard(bufO.contents, static_cast<size_t>(B) * Hq * D);

        GrainPagedDecodeParams params{
            B, Hq, Hkv, D, Hq * D, Hq * D, page_tokens, max_pages_per_seq,
            num_splits, num_pages, sm_scale, k_scale, v_scale, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));
        const std::string kdec = is_fp8 ? "paged_decode_fp8" : "paged_decode_bf16";

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(kdec)];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(Hq, 4u), num_splits, B)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [enc setComputePipelineState:psos.at("paged_decode_combine")];
        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s (D=256): %s\n", kdec.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }
        std::vector<double> O_ref(static_cast<size_t>(B) * Hq * D, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(b) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(b + 1u) * Hq * D);
            uint32_t sl = (seq_lens[b] > 0) ? static_cast<uint32_t>(seq_lens[b]) : 0u;
            ref_causal_gqa_row(q_row, K_ref, V_ref, pBT + b * max_pages_per_seq,
                               sl, Hq, Hkv, D, page_tokens, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(b) * Hq * D);
        }
        return check_bf16_vs_f64(kdec + "_D256", static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), B, Hq * D, Hq * D, 2e-2, 5e-3, stats);
    }
}

inline bool test_paged_extend_4o6(Metal4Context& ctx,
                                  const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                  uint32_t Hq,
                                  uint32_t Hkv,
                                  uint32_t D,
                                  const std::vector<int32_t>& seq_lens,
                                  const std::vector<int32_t>& req_idx,
                                  const std::vector<int32_t>& q_pos,
                                  float k_scale,
                                  float v_scale,
                                  const std::string& tag,
                                  GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = static_cast<uint32_t>(seq_lens.size());
        const uint32_t M = static_cast<uint32_t>(req_idx.size());
        const uint32_t page_tokens = 64u;
        uint32_t max_sl = 1u;
        for (int32_t sl : seq_lens) {
            if (sl > 0) max_sl = std::max(max_sl, static_cast<uint32_t>(sl));
        }
        const uint32_t max_pages_per_seq = grain_div_ceil_u32(max_sl, page_tokens) + 1u;
        const uint32_t num_pages = B * max_pages_per_seq + 2u;
        const uint32_t head_bytes = grain_4o6kv_head_bytes(D);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t total_slots = static_cast<size_t>(num_pages) * page_tokens;
        const size_t cache_bytes = total_slots * Hkv * head_bytes;

        Rng rng(406300ull + Hq * 11u + Hkv * 5u + D * 19u + max_sl * 7u + M * 3u);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(cache_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(cache_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSL = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufReq = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufQPos = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPagedExtendParams));
        ctx.commit_residency();

        std::memcpy(bufSL.contents, seq_lens.data(), B * sizeof(int32_t));
        std::memcpy(bufReq.contents, req_idx.data(), M * sizeof(int32_t));
        std::memcpy(bufQPos.contents, q_pos.data(), M * sizeof(int32_t));

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        std::vector<double> Q_ref(static_cast<size_t>(M) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t i = num_pages - 1u; i > 0u; --i) {
            uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1u));
            std::swap(perm[i], perm[j]);
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t p = 0; p < max_pages_per_seq; ++p) {
                pBT[b * max_pages_per_seq + p] = perm[b * max_pages_per_seq + p];
            }
        }

        std::vector<double> K_ref(total_slots * Hkv * D, 0.0);
        std::vector<double> V_ref(total_slots * Hkv * D, 0.0);
        poison_bytes(bufK.contents, cache_bytes);
        poison_bytes(bufV.contents, cache_bytes);
        auto* pK = static_cast<uint8_t*>(bufK.contents);
        auto* pV = static_cast<uint8_t*>(bufV.contents);
        std::vector<uint16_t> k_tmp(D), v_tmp(D);

        for (uint32_t b = 0; b < B; ++b) {
            if (seq_lens[b] <= 0) continue;
            for (uint32_t t = 0; t < static_cast<uint32_t>(seq_lens[b]); ++t) {
                const int32_t phys = pBT[b * max_pages_per_seq + (t / page_tokens)];
                const size_t slot = static_cast<size_t>(phys) * page_tokens + (t % page_tokens);
                for (uint32_t h = 0; h < Hkv; ++h) {
                    for (uint32_t d = 0; d < D; ++d) {
                        k_tmp[d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                        v_tmp[d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                    }
                    const size_t rec_off = (slot * Hkv + h) * head_bytes;
                    const size_t ref_off = (slot * Hkv + h) * D;
                    pack_4o6kv_head(k_tmp.data(), D, k_scale, pK + rec_off, K_ref.data() + ref_off);
                    pack_4o6kv_head(v_tmp.data(), D, v_scale, pV + rec_off, V_ref.data() + ref_off);
                }
            }
        }
        poison_bf16_with_guard(bufO.contents, static_cast<size_t>(M) * Hq * D);

        GrainPagedExtendParams params{
            M, B, Hq, Hkv, D, Hq * D, Hq * D, page_tokens, max_pages_per_seq,
            num_pages, sm_scale, k_scale, v_scale, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("paged_extend_4o6")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufReq.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufQPos.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(Hq, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] paged_extend_4o6 (%s): %s\n", tag.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> O_ref(static_cast<size_t>(M) * Hq * D, 0.0);
        for (uint32_t r = 0; r < M; ++r) {
            if (req_idx[r] < 0 || q_pos[r] < 0) continue;
            const uint32_t b = static_cast<uint32_t>(req_idx[r]);
            const uint32_t kvl = (seq_lens[b] > 0)
                                     ? std::min(static_cast<uint32_t>(q_pos[r] + 1), static_cast<uint32_t>(seq_lens[b]))
                                     : 0u;
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(r) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(r + 1u) * Hq * D);
            ref_causal_gqa_row(q_row, K_ref, V_ref, pBT + b * max_pages_per_seq,
                               kvl, Hq, Hkv, D, page_tokens, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(r) * Hq * D);
        }
        return check_bf16_vs_f64("paged_extend_4o6_" + tag,
                                 static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), M, Hq * D, Hq * D, 2e-2, 5e-3, stats);
    }
}

inline bool test_flash_prefill_nax_4o6(Metal4Context& ctx,
                                       const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                       uint32_t M,
                                       uint32_t q_offset,
                                       bool is_paged,
                                       uint32_t Hq,
                                       uint32_t Hkv,
                                       uint32_t D,
                                       float k_scale,
                                       float v_scale,
                                       GateStatsView stats) {
    @autoreleasepool {
        const uint32_t kv_len = q_offset + M;
        const uint32_t page_tokens = 64u;
        const uint32_t num_pages = grain_div_ceil_u32(kv_len, page_tokens) + 2u;
        const uint32_t head_bytes = grain_4o6kv_head_bytes(D);
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t kv_slots = is_paged ? (static_cast<size_t>(num_pages) * page_tokens) : kv_len;
        const size_t cache_bytes = kv_slots * Hkv * head_bytes;

        Rng rng(406400ull + M * 43u + q_offset * 11u + (is_paged ? 500u : 0u) + D * 3u);

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(cache_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(cache_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(num_pages) * sizeof(int32_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * Hq * D * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainFlashPrefillParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        std::vector<double> Q_ref(static_cast<size_t>(M) * Hq * D);
        for (size_t i = 0; i < Q_ref.size(); ++i) {
            pQ[i] = float_to_bf16(rng.uniform_pm1());
            Q_ref[i] = static_cast<double>(bf16_to_float(pQ[i]));
        }

        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        std::vector<int32_t> perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        if (is_paged) {
            for (uint32_t i = num_pages - 1u; i > 0u; --i) {
                uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1u));
                std::swap(perm[i], perm[j]);
            }
        }
        std::memcpy(pBT, perm.data(), num_pages * sizeof(int32_t));

        std::vector<double> K_ref(kv_slots * Hkv * D, 0.0);
        std::vector<double> V_ref(kv_slots * Hkv * D, 0.0);
        poison_bytes(bufK.contents, cache_bytes);
        poison_bytes(bufV.contents, cache_bytes);
        auto* pK = static_cast<uint8_t*>(bufK.contents);
        auto* pV = static_cast<uint8_t*>(bufV.contents);
        std::vector<uint16_t> k_tmp(D), v_tmp(D);

        for (uint32_t t = 0; t < kv_len; ++t) {
            const size_t slot = is_paged
                                    ? (static_cast<size_t>(pBT[t / page_tokens]) * page_tokens + (t % page_tokens))
                                    : t;
            for (uint32_t h = 0; h < Hkv; ++h) {
                for (uint32_t d = 0; d < D; ++d) {
                    k_tmp[d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                    v_tmp[d] = float_to_bf16(rng.uniform_pm1() * 1.5f);
                }
                const size_t rec_off = (slot * Hkv + h) * head_bytes;
                const size_t ref_off = (slot * Hkv + h) * D;
                pack_4o6kv_head(k_tmp.data(), D, k_scale, pK + rec_off, K_ref.data() + ref_off);
                pack_4o6kv_head(v_tmp.data(), D, v_scale, pV + rec_off, V_ref.data() + ref_off);
            }
        }
        poison_bf16_with_guard(bufO.contents, static_cast<size_t>(M) * Hq * D);

        GrainFlashPrefillParams params{
            M, kv_len, q_offset, Hq, Hkv, D,
            Hq * D, Hkv * D, Hkv * D, Hq * D,
            page_tokens, is_paged ? 1u : 0u, sm_scale, k_scale, v_scale, num_pages
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("flash_prefill_nax_4o6")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(M, 32u), Hq, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] flash_prefill_nax_4o6 (M=%u,off=%u,D=%u,paged=%d): %s\n",
                        M, q_offset, D, is_paged ? 1 : 0, err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<int32_t> ident_bt(num_pages);
        std::iota(ident_bt.begin(), ident_bt.end(), 0);
        const int32_t* ref_bt = is_paged ? pBT : ident_bt.data();
        const uint32_t ref_pt = is_paged ? page_tokens : kv_len;

        std::vector<double> O_ref(static_cast<size_t>(M) * Hq * D, 0.0);
        for (uint32_t r = 0; r < M; ++r) {
            std::vector<double> q_row(Q_ref.begin() + static_cast<size_t>(r) * Hq * D,
                                      Q_ref.begin() + static_cast<size_t>(r + 1u) * Hq * D);
            ref_causal_gqa_row(q_row, K_ref, V_ref, ref_bt,
                               q_offset + r + 1u, Hq, Hkv, D, ref_pt, static_cast<double>(sm_scale),
                               O_ref.data() + static_cast<size_t>(r) * Hq * D);
        }
        std::string lbl = std::string("flash_prefill_nax_4o6") + (is_paged ? "_paged" : "_contig") +
                          "(M=" + std::to_string(M) + ",off=" + std::to_string(q_offset) + ",D=" + std::to_string(D) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), M, Hq * D, Hq * D, 3.5e-2, 1e-2, stats);
    }
}

// ===========================================================================
// 3. State Copy (Null Row 0 Immutability!), Save Hidden, Gather/Scatter Rows
// ===========================================================================

inline bool test_state_copy_and_null_row0(Metal4Context& ctx,
                                          const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                          uint32_t row_bytes,
                                          uint32_t row_stride,
                                          GateStatsView stats) {
    @autoreleasepool {
        const uint32_t total_rows = 8;
        const uint32_t B = 4;
        const size_t pool_bytes = static_cast<size_t>(total_rows) * row_stride;

        id<MTLBuffer> bufPool = ctx.alloc_buffer(pool_bytes + kGuardBytes);
        id<MTLBuffer> bufSrc = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufDst = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufAct = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainStateCopyParams));
        ctx.commit_residency();

        auto* pool = static_cast<uint8_t*>(bufPool.contents);
        poison_bytes(pool, pool_bytes + kGuardBytes);
        // Canonical immutable null row 0: all zeros
        std::memset(pool, 0x00, row_stride);
        // Distinct byte pattern per row 1..7
        for (uint32_t r = 1; r < total_rows; ++r) {
            for (uint32_t c = 0; c < row_bytes; ++c) {
                pool[static_cast<size_t>(r) * row_stride + c] = static_cast<uint8_t>((r * 37u + c * 13u) & 0xFFu);
            }
        }
        std::vector<uint8_t> row0_orig(pool, pool + row_stride);
        std::vector<uint8_t> row2_orig(pool + 2 * row_stride, pool + 3 * row_stride);
        std::vector<uint8_t> row3_orig(pool + 3 * row_stride, pool + 4 * row_stride);

        // Step A: Init (mode=0 -> src forced to null row 0) into dst={1, 2(inactive), 0(malicious!), 4}
        uint32_t srcA[B] = {3, 3, 3, 3};
        uint32_t dstA[B] = {1, 2, 0, 4};
        uint32_t actA[B] = {1, 0, 1, 1};
        std::memcpy(bufSrc.contents, srcA, sizeof(srcA));
        std::memcpy(bufDst.contents, dstA, sizeof(dstA));
        std::memcpy(bufAct.contents, actA, sizeof(actA));
        GrainStateCopyParams pA{B, total_rows, row_bytes, row_stride, 0u, 0u, 0u, 0u};
        std::memcpy(bufP.contents, &pA, sizeof(pA));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("state_copy_bytes")];
        [ctx.arg_table setAddress:bufPool.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufSrc.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufDst.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufAct.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(row_bytes, 256u * 16u), B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] state_copy Init: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        // Verify: row 1 and 4 are now zeroed; row 2 (inactive) untouched; row 0 immutable!
        bool ok = verify_guard_bytes(pool, pool_bytes, kGuardBytes);
        for (uint32_t c = 0; c < row_bytes && ok; ++c) {
            if (pool[1 * row_stride + c] != 0u || pool[4 * row_stride + c] != 0u) ok = false;
        }
        if (std::memcmp(pool, row0_orig.data(), row_stride) != 0) ok = false;
        if (std::memcmp(pool + 2 * row_stride, row2_orig.data(), row_stride) != 0) ok = false;
        if (!ok) {
            std::printf("[FAIL] state_copy Init (%u/%u): null-row/inactive/init check failed!\n", row_bytes, row_stride);
            ++stats.failed;
            return false;
        }
        ++stats.passed;

        // Step B: Snapshot/Restore (mode=1): copy row 3 -> row 5, AND malicious copy row 3 -> row 0 (active=1)!
        uint32_t srcB[B] = {3, 3, 2, 3};
        uint32_t dstB[B] = {5, 0, 6, 99}; // dst=0 malicious, dst=99 out-of-bounds!
        uint32_t actB[B] = {1, 1, 1, 1};
        std::memcpy(bufSrc.contents, srcB, sizeof(srcB));
        std::memcpy(bufDst.contents, dstB, sizeof(dstB));
        std::memcpy(bufAct.contents, actB, sizeof(actB));
        GrainStateCopyParams pB{B, total_rows, row_bytes, row_stride, 1u, 0u, 0u, 0u};
        std::memcpy(bufP.contents, &pB, sizeof(pB));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("state_copy_bytes")];
        [ctx.arg_table setAddress:bufPool.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufSrc.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufDst.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufAct.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(row_bytes, 256u * 16u), B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] state_copy Snapshot/Restore: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        ok = verify_guard_bytes(pool, pool_bytes, kGuardBytes) &&
             (std::memcmp(pool, row0_orig.data(), row_stride) == 0) &&
             (std::memcmp(pool + 5 * row_stride, row3_orig.data(), row_bytes) == 0) &&
             (std::memcmp(pool + 6 * row_stride, row2_orig.data(), row_bytes) == 0);
        if (!ok) {
            std::printf("[FAIL] state_copy Snapshot/Restore (%u/%u): null-row-0 immutability or copy failed!\n",
                        row_bytes, row_stride);
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

inline bool test_save_hidden_and_gather_scatter(Metal4Context& ctx,
                                                const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                                uint32_t M,
                                                uint32_t H,
                                                GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = 4;
        const uint32_t total_rows = 6;
        const uint32_t region_off = 256u;
        const uint32_t row_stride = grain_align_up_u32(region_off + H * 2u, 256u);
        Rng rng(31001ull + M * 19 + H);

        // 1) save_hidden_bf16 with malicious dst_row=0 and negative token_row=-1
        id<MTLBuffer> bufHid = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufTokRows = ctx.alloc_buffer(B * sizeof(int32_t));
        id<MTLBuffer> bufDstRows = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufAct = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufPool = ctx.alloc_buffer(static_cast<size_t>(total_rows) * row_stride + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSaveHiddenParams));
        ctx.commit_residency();

        auto* pHid = static_cast<uint16_t*>(bufHid.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * H; ++i) {
            pHid[i] = float_to_bf16(rng.uniform_pm1() * 3.0f);
        }
        auto* pool = static_cast<uint8_t*>(bufPool.contents);
        poison_bytes(pool, static_cast<size_t>(total_rows) * row_stride + kGuardBytes);
        std::memset(pool, 0x00, row_stride); // row 0 immutable zero

        int32_t tok_rows[B] = {0, static_cast<int32_t>(M - 1u), 0, -1};
        uint32_t dst_rows[B] = {0, 2, 3, 4}; // lane 0 attacks null row 0!
        uint32_t act[B] = {1, 1, 0, 1};      // lane 2 inactive, lane 3 negative tok_row
        std::memcpy(bufTokRows.contents, tok_rows, sizeof(tok_rows));
        std::memcpy(bufDstRows.contents, dst_rows, sizeof(dst_rows));
        std::memcpy(bufAct.contents, act, sizeof(act));

        GrainSaveHiddenParams sh_p{B, M, H, H, total_rows, row_stride, region_off, 0u};
        std::memcpy(bufP.contents, &sh_p, sizeof(sh_p));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("save_hidden_bf16")];
        [ctx.arg_table setAddress:bufHid.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufTokRows.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufDstRows.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufAct.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufPool.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] save_hidden_bf16: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        bool ok = verify_guard_bytes(pool, static_cast<size_t>(total_rows) * row_stride, kGuardBytes);
        for (uint32_t c = 0; c < row_stride && ok; ++c) {
            if (pool[c] != 0u) ok = false; // row 0 MUST stay zero!
        }
        // Row 2 got hidden[M-1]
        if (std::memcmp(pool + 2 * row_stride + region_off, pHid + static_cast<size_t>(M - 1u) * H, H * 2u) != 0) {
            ok = false;
        }
        // Row 3 (inactive) and Row 4 (neg tok_row) MUST stay poisoned!
        for (uint32_t c = 0; c < H * 2u && ok; ++c) {
            if (pool[3 * row_stride + region_off + c] != POISON_BYTE ||
                pool[4 * row_stride + region_off + c] != POISON_BYTE) ok = false;
        }
        if (!ok) {
            std::printf("[FAIL] save_hidden_bf16(%u,%u): null-row-0 / guard check failed!\n", M, H);
            ++stats.failed;
            return false;
        }
        ++stats.passed;

        // 2) gather_rows_bf16 & scatter_rows_bf16
        const uint32_t count = B;
        id<MTLBuffer> bufIdx = ctx.alloc_buffer(count * sizeof(int32_t));
        id<MTLBuffer> bufGath = ctx.alloc_buffer(static_cast<size_t>(count) * H * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufScat = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufGP = ctx.alloc_buffer(sizeof(GrainGatherRowsParams));
        id<MTLBuffer> bufSP = ctx.alloc_buffer(sizeof(GrainGatherRowsParams));
        ctx.commit_residency();

        int32_t g_idx[B] = {0, static_cast<int32_t>(M - 1u), -1, static_cast<int32_t>(M + 5u)};
        std::memcpy(bufIdx.contents, g_idx, sizeof(g_idx));
        poison_bytes(bufGath.contents, static_cast<size_t>(count) * H * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufScat.contents, static_cast<size_t>(M) * H * sizeof(uint16_t) + kGuardBytes);

        GrainGatherRowsParams gp{count, M, count, H, H, H, 0u, 0u};
        GrainGatherRowsParams sp{count, count, M, H, H, H, 0u, 0u};
        std::memcpy(bufGP.contents, &gp, sizeof(gp));
        std::memcpy(bufSP.contents, &sp, sizeof(sp));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("gather_rows_bf16")];
        [ctx.arg_table setAddress:bufHid.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufIdx.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufGath.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufGP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), count, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:psos.at("scatter_rows_bf16")];
        [ctx.arg_table setAddress:bufGath.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufIdx.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufScat.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufSP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), count, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] gather/scatter_rows_bf16: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* pGath = static_cast<const uint16_t*>(bufGath.contents);
        const auto* pScat = static_cast<const uint16_t*>(bufScat.contents);
        bool g_ok = verify_guard_bytes(pGath, static_cast<size_t>(count) * H * 2u, kGuardBytes) &&
                    verify_guard_bytes(pScat, static_cast<size_t>(M) * H * 2u, kGuardBytes);
        if (std::memcmp(pGath, pHid, H * 2u) != 0) g_ok = false;
        if (std::memcmp(pGath + H, pHid + static_cast<size_t>(M - 1u) * H, H * 2u) != 0) g_ok = false;
        for (uint32_t h = 0; h < H && g_ok; ++h) {
            if (pGath[2 * H + h] != 0u || pGath[3 * H + h] != 0u) g_ok = false; // neg/OOB -> 0.0
        }
        if (std::memcmp(pScat, pHid, H * 2u) != 0) g_ok = false;
        if (std::memcmp(pScat + static_cast<size_t>(M - 1u) * H, pHid + static_cast<size_t>(M - 1u) * H, H * 2u) != 0) {
            g_ok = false;
        }
        if (!g_ok) {
            std::printf("[FAIL] gather/scatter_rows_bf16(%u,%u): data/guard mismatch!\n", M, H);
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

// ===========================================================================
// 4. Penalty Hist, Philox-4x32-10 Batch-Invariance, Logprobs Top-K, ABI 6 Finalize
// ===========================================================================

inline float ref_philox4x32_10_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32ull);
    uint32_t c2 = 0u, c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32ull);
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(GRAIN_PHILOX_M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(GRAIN_PHILOX_M1) * c2;
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += GRAIN_PHILOX_W0;
        k1 += GRAIN_PHILOX_W1;
    }
    return (static_cast<float>(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

inline bool test_penalty_hist(Metal4Context& ctx,
                              const std::map<std::string, id<MTLComputePipelineState>>& psos,
                              GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = 4, C = 4, V = 151936;
        id<MTLBuffer> bufHist = ctx.alloc_buffer(static_cast<size_t>(C) * V * sizeof(uint32_t) + kGuardBytes);
        id<MTLBuffer> bufPrompt = ctx.alloc_buffer(16 * sizeof(int32_t));
        id<MTLBuffer> bufOff = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufLen = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufAct = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufToks = ctx.alloc_buffer(B * sizeof(int32_t));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPenaltyHistParams));
        ctx.commit_residency();

        poison_bytes(bufHist.contents, static_cast<size_t>(C) * V * sizeof(uint32_t) + kGuardBytes);
        int32_t prompt[16] = {10, 42, 10, 151935, 10, 0,  7, 7, 1000,  5, 5, 5,  -1, 200000, 3, 3};
        uint32_t offs[B] = {0, 6, 9, 12};
        uint32_t lens[B] = {6, 3, 3, 4};
        uint32_t slots[B] = {1, 3, 2, 99}; // slot 2 inactive, slot 99 OOB
        uint32_t act[B] = {1, 1, 0, 1};
        int32_t committed[B] = {42, 7, 5, 3};
        std::memcpy(bufPrompt.contents, prompt, sizeof(prompt));
        std::memcpy(bufOff.contents, offs, sizeof(offs));
        std::memcpy(bufLen.contents, lens, sizeof(lens));
        std::memcpy(bufSlots.contents, slots, sizeof(slots));
        std::memcpy(bufAct.contents, act, sizeof(act));
        std::memcpy(bufToks.contents, committed, sizeof(committed));

        GrainPenaltyHistParams params{B, C, V, V};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        [enc setComputePipelineState:psos.at("penalty_hist_init")];
        [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufPrompt.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufOff.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufLen.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufAct.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:psos.at("penalty_hist_increment")];
        [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufAct.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(B, 32u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] penalty_hist: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* h = static_cast<const uint32_t*>(bufHist.contents);
        bool ok = verify_guard_bytes(h, static_cast<size_t>(C) * V * sizeof(uint32_t), kGuardBytes);
        // Slot 1: 10->3, 42->1+1=2, 151935->1, 0->1, all others 0
        if (h[1 * V + 10] != 3u || h[1 * V + 42] != 2u || h[1 * V + 151935] != 1u ||
            h[1 * V + 0] != 1u || h[1 * V + 1] != 0u) ok = false;
        // Slot 3: 7->2+1=3, 1000->1, others 0
        if (h[3 * V + 7] != 3u || h[3 * V + 1000] != 1u || h[3 * V + 5] != 0u) ok = false;
        // Slot 2 (inactive) and Slot 0 (unused) MUST remain poisoned 0xA5A5A5A5!
        if (h[0 * V + 10] != 0xA5A5A5A5u || h[2 * V + 5] != 0xA5A5A5A5u) ok = false;

        if (!ok) {
            std::printf("[FAIL] penalty_hist: count or isolation mismatch!\n");
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

inline bool test_philox_sample_suite(Metal4Context& ctx,
                                     const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                     GateStatsView stats) {
    @autoreleasepool {
        const uint32_t V = 151936;
        const uint32_t C = 4;
        const uint32_t mask_words = grain_div_ceil_u32(V, 32u);
        const uint32_t target_slot = 2u;
        const uint64_t target_seed = 0xDEADBEEF12345678ull;

        // Build deterministic realistic target logits (Qwen3-4B V=151936) + penalty hist + grammar mask
        Rng rng(41001ull);
        std::vector<float> target_logits(V);
        for (uint32_t v = 0; v < V; ++v) {
            target_logits[v] = rng.uniform_pm1() * 3.0f - 2.0f;
        }
        // Boost a few candidate peaks so sampling exercises top_k/top_p/min_p/penalties cleanly
        for (uint32_t i = 0; i < 64u; ++i) {
            target_logits[(i * 2311u + 17u) % V] = 4.0f + 0.08f * static_cast<float>(i);
        }

        // Helper to run 8 consecutive sampling steps at batch size B with target request placed in lane `target_lane`
        auto run_trajectory = [&](uint32_t B, uint32_t target_lane, std::vector<int32_t>& out_seq) -> bool {
            out_seq.clear();
            id<MTLBuffer> bufLogits = ctx.alloc_buffer(static_cast<size_t>(B) * V * sizeof(float));
            id<MTLBuffer> bufHist = ctx.alloc_buffer(static_cast<size_t>(C) * V * sizeof(uint32_t));
            id<MTLBuffer> bufMask = ctx.alloc_buffer(static_cast<size_t>(B) * mask_words * sizeof(uint32_t));
            id<MTLBuffer> bufCfgs = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(GrainLaneSamplingConfig));
            id<MTLBuffer> bufSeeds = ctx.alloc_buffer(C * sizeof(uint64_t));
            id<MTLBuffer> bufCtrs = ctx.alloc_buffer(C * sizeof(uint64_t));
            id<MTLBuffer> bufToks = ctx.alloc_buffer(B * sizeof(int32_t) + kGuardBytes);
            id<MTLBuffer> bufErrs = ctx.alloc_buffer(B * sizeof(uint32_t) + kGuardBytes);
            id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPhiloxSampleParams));
            ctx.commit_residency();

            std::memset(bufHist.contents, 0, static_cast<size_t>(C) * V * sizeof(uint32_t));
            // Give target_slot a few seen tokens
            auto* pHist = static_cast<uint32_t*>(bufHist.contents);
            pHist[target_slot * V + ((63u * 2311u + 17u) % V)] = 2u;
            pHist[target_slot * V + ((62u * 2311u + 17u) % V)] = 1u;

            // Grammar mask: allow every other token (plus all boosted peaks)
            std::memset(bufMask.contents, 0xFF, static_cast<size_t>(B) * mask_words * sizeof(uint32_t));
            auto* pMask = static_cast<uint32_t*>(bufMask.contents);
            for (uint32_t w = 0; w < mask_words; ++w) {
                pMask[target_lane * mask_words + w] = 0x55555555u; // even token IDs allowed
            }
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t tid_v = (i * 2311u + 17u) % V;
                pMask[target_lane * mask_words + (tid_v >> 5u)] |= (1u << (tid_v & 31u));
            }

            // Fill noisy sibling lanes differently from target_lane!
            Rng noise_rng(99999ull + B * 13 + target_lane);
            auto* pLogits = static_cast<float*>(bufLogits.contents);
            for (uint32_t b = 0; b < B; ++b) {
                if (b == target_lane) {
                    std::memcpy(pLogits + static_cast<size_t>(b) * V, target_logits.data(), V * sizeof(float));
                } else {
                    for (uint32_t v = 0; v < V; ++v) {
                        pLogits[static_cast<size_t>(b) * V + v] = noise_rng.uniform_pm1() * 5.0f;
                    }
                }
            }

            auto* pSeeds = static_cast<uint64_t*>(bufSeeds.contents);
            auto* pCtrs = static_cast<uint64_t*>(bufCtrs.contents);
            for (uint32_t c = 0; c < C; ++c) {
                pSeeds[c] = (c == target_slot) ? target_seed : (0x11110000ull + c);
                pCtrs[c] = (c == target_slot) ? 0ull : (100ull + c);
            }

            auto* pCfgs = static_cast<GrainLaneSamplingConfig*>(bufCfgs.contents);
            uint32_t next_noise_slot = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                if (b == target_lane) {
                    pCfgs[b] = GrainLaneSamplingConfig{
                        0.75f, 0.90f, 0.05f, 1.15f, 0.2f, 0.1f, 40u, target_slot, 1u, 1u, 0u, 0u
                    };
                } else {
                    if (next_noise_slot == target_slot) ++next_noise_slot;
                    pCfgs[b] = GrainLaneSamplingConfig{
                        0.9f, 0.95f, 0.0f, 1.0f, 0.0f, 0.0f, 50u, next_noise_slot++, 1u, 0u, 0u, 0u
                    };
                }
            }

            GrainPhiloxSampleParams params{B, C, V, V, V, mask_words, 0u, 0u};
            std::memcpy(bufP.contents, &params, sizeof(params));

            for (int step = 0; step < 8; ++step) {
                poison_bytes(bufToks.contents, B * sizeof(int32_t) + kGuardBytes);
                poison_bytes(bufErrs.contents, B * sizeof(uint32_t) + kGuardBytes);

                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                [enc setComputePipelineState:psos.at("philox_sample_f32")];
                [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufMask.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bufCfgs.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bufSeeds.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bufCtrs.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bufErrs.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [ctx.cmd_buf endCommandBuffer];

                std::string err;
                if (!ctx.submit_and_wait(err)) {
                    std::printf("[FAIL] philox_sample_f32 B=%u lane=%u: %s\n", B, target_lane, err.c_str());
                    return false;
                }
                if (!verify_guard_bytes(bufToks.contents, B * sizeof(int32_t), kGuardBytes) ||
                    !verify_guard_bytes(bufErrs.contents, B * sizeof(uint32_t), kGuardBytes)) {
                    std::printf("[FAIL] philox_sample_f32 guard corrupted!\n");
                    return false;
                }
                const auto* toks = static_cast<const int32_t*>(bufToks.contents);
                const auto* errs = static_cast<const uint32_t*>(bufErrs.contents);
                if (errs[target_lane] != GRAIN_SAMPLE_OK || toks[target_lane] < 0) {
                    std::printf("[FAIL] philox_sample_f32 unexpected error=%u tok=%d\n",
                                errs[target_lane], toks[target_lane]);
                    return false;
                }
                out_seq.push_back(toks[target_lane]);
                // Verify counter incremented strictly by 1 per step
                if (pCtrs[target_slot] != static_cast<uint64_t>(step + 1)) {
                    std::printf("[FAIL] philox_sample counter=%llu expected=%d\n",
                                static_cast<unsigned long long>(pCtrs[target_slot]), step + 1);
                    return false;
                }
            }
            return true;
        };

        // Explicit B=1 vs B=4 (all 4 lanes!) BIT-EXACT invariance test!
        std::vector<int32_t> seq_b1;
        if (!run_trajectory(1u, 0u, seq_b1)) {
            ++stats.failed;
            return false;
        }
        bool inv_ok = true;
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            std::vector<int32_t> seq_b4;
            if (!run_trajectory(4u, lane, seq_b4) || seq_b4 != seq_b1) {
                std::printf("[FAIL] Philox B=1 vs B=4 (lane %u) BIT-EXACT invariance violated!\n", lane);
                inv_ok = false;
                ++stats.failed;
            } else {
                ++stats.passed;
            }
        }

        // Exact CPU reference parity on small controlled vocab (grammar + penalties + temperature + Philox)
        {
            const uint32_t Vs = 512u;
            const uint32_t mw = grain_div_ceil_u32(Vs, 32u);
            id<MTLBuffer> bufLogits = ctx.alloc_buffer(Vs * sizeof(float));
            id<MTLBuffer> bufHist = ctx.alloc_buffer(Vs * sizeof(uint32_t));
            id<MTLBuffer> bufMask = ctx.alloc_buffer(mw * sizeof(uint32_t));
            id<MTLBuffer> bufCfgs = ctx.alloc_buffer(sizeof(GrainLaneSamplingConfig));
            id<MTLBuffer> bufSeeds = ctx.alloc_buffer(sizeof(uint64_t));
            id<MTLBuffer> bufCtrs = ctx.alloc_buffer(sizeof(uint64_t));
            id<MTLBuffer> bufToks = ctx.alloc_buffer(sizeof(int32_t) + kGuardBytes);
            id<MTLBuffer> bufErrs = ctx.alloc_buffer(sizeof(uint32_t) + kGuardBytes);
            id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPhiloxSampleParams));
            ctx.commit_residency();

            auto* pL = static_cast<float*>(bufLogits.contents);
            for (uint32_t v = 0; v < Vs; ++v) pL[v] = -10.0f;
            // Allow ONLY 3 tokens via grammar mask: {13, 127, 400}
            pL[13] = 2.0f; pL[127] = 3.0f; pL[400] = 2.5f;
            std::memset(bufHist.contents, 0, Vs * sizeof(uint32_t));
            std::memset(bufMask.contents, 0, mw * sizeof(uint32_t));
            auto* pM = static_cast<uint32_t*>(bufMask.contents);
            for (uint32_t v : {13u, 127u, 400u}) pM[v >> 5u] |= (1u << (v & 31u));

            GrainLaneSamplingConfig cfg{0.8f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0u, 0u, 1u, 1u, 0u, 0u};
            std::memcpy(bufCfgs.contents, &cfg, sizeof(cfg));
            uint64_t seed = 0xCAFEBABE00000001ull, ctr = 7ull;
            std::memcpy(bufSeeds.contents, &seed, 8);
            std::memcpy(bufCtrs.contents, &ctr, 8);
            GrainPhiloxSampleParams pp{1u, 1u, Vs, Vs, Vs, mw, 0u, 0u};
            std::memcpy(bufP.contents, &pp, sizeof(pp));

            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc setComputePipelineState:psos.at("philox_sample_f32")];
            [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufMask.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufCfgs.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufSeeds.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufCtrs.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufErrs.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];

            std::string err;
            if (!ctx.submit_and_wait(err)) { ++stats.failed; return false; }

            // Compute exact CPU reference draw
            float u = ref_philox4x32_10_uniform(seed, ctr);
            double z13 = 2.0 / 0.8, z127 = 3.0 / 0.8, z400 = 2.5 / 0.8;
            double mz = z127;
            double w13 = std::exp(z13 - mz), w127 = std::exp(z127 - mz), w400 = std::exp(z400 - mz);
            double target = static_cast<double>(u) * (w13 + w127 + w400);
            int32_t expected_tok = (w13 > target) ? 13 : ((w13 + w127 > target) ? 127 : 400);
            int32_t got_tok = *static_cast<const int32_t*>(bufToks.contents);
            uint32_t got_err = *static_cast<const uint32_t*>(bufErrs.contents);
            if (got_err != GRAIN_SAMPLE_OK || got_tok != expected_tok) {
                std::printf("[FAIL] philox_sample CPU ref mismatch: got=%d (err=%u) expected=%d\n",
                            got_tok, got_err, expected_tok);
                ++stats.failed;
                inv_ok = false;
            } else {
                ++stats.passed;
            }
        }

        // Invalid-distribution guard checks (B=5: temp=0, temp=-1, NaN logit, +Inf logit, all-zero grammar mask)
        {
            const uint32_t Bg = 5u, Vg = 256u, mw = 8u;
            id<MTLBuffer> bufLogits = ctx.alloc_buffer(Bg * Vg * sizeof(float));
            id<MTLBuffer> bufHist = ctx.alloc_buffer(Bg * Vg * sizeof(uint32_t));
            id<MTLBuffer> bufMask = ctx.alloc_buffer(Bg * mw * sizeof(uint32_t));
            id<MTLBuffer> bufCfgs = ctx.alloc_buffer(Bg * sizeof(GrainLaneSamplingConfig));
            id<MTLBuffer> bufSeeds = ctx.alloc_buffer(Bg * sizeof(uint64_t));
            id<MTLBuffer> bufCtrs = ctx.alloc_buffer(Bg * sizeof(uint64_t));
            id<MTLBuffer> bufToks = ctx.alloc_buffer(Bg * sizeof(int32_t) + kGuardBytes);
            id<MTLBuffer> bufErrs = ctx.alloc_buffer(Bg * sizeof(uint32_t) + kGuardBytes);
            id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPhiloxSampleParams));
            ctx.commit_residency();

            auto* pL = static_cast<float*>(bufLogits.contents);
            std::fill(pL, pL + Bg * Vg, 0.5f);
            pL[2 * Vg + 17] = NAN;
            pL[3 * Vg + 99] = INFINITY;
            std::memset(bufHist.contents, 0, Bg * Vg * sizeof(uint32_t));
            std::memset(bufMask.contents, 0xFF, Bg * mw * sizeof(uint32_t));
            std::memset(static_cast<uint8_t*>(bufMask.contents) + 4 * mw * sizeof(uint32_t), 0x00, mw * sizeof(uint32_t));
            std::memset(bufSeeds.contents, 0, Bg * sizeof(uint64_t));
            std::memset(bufCtrs.contents, 0, Bg * sizeof(uint64_t));

            auto* pC = static_cast<GrainLaneSamplingConfig*>(bufCfgs.contents);
            pC[0] = {0.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0u, 0u, 1u, 0u, 0u, 0u}; // temp == 0
            pC[1] = {-0.5f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0u, 1u, 1u, 0u, 0u, 0u}; // temp < 0
            pC[2] = {1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0u, 2u, 1u, 0u, 0u, 0u}; // NaN logit
            pC[3] = {1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0u, 3u, 1u, 0u, 0u, 0u}; // +Inf logit
            pC[4] = {1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0u, 4u, 1u, 1u, 0u, 0u}; // all-zero grammar mask

            GrainPhiloxSampleParams pp{Bg, Bg, Vg, Vg, 0u, mw, 0u, 0u};
            std::memcpy(bufP.contents, &pp, sizeof(pp));
            poison_bytes(bufToks.contents, Bg * sizeof(int32_t) + kGuardBytes);
            poison_bytes(bufErrs.contents, Bg * sizeof(uint32_t) + kGuardBytes);

            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc setComputePipelineState:psos.at("philox_sample_f32")];
            [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufMask.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufCfgs.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufSeeds.gpuAddress atIndex:4];
            [ctx.arg_table setAddress:bufCtrs.gpuAddress atIndex:5];
            [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufErrs.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(Bg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];

            std::string err;
            if (!ctx.submit_and_wait(err)) { ++stats.failed; return false; }

            const auto* toks = static_cast<const int32_t*>(bufToks.contents);
            const auto* errs = static_cast<const uint32_t*>(bufErrs.contents);
            const uint32_t exp_errs[5] = {
                GRAIN_SAMPLE_ERR_INVALID_TEMP,
                GRAIN_SAMPLE_ERR_INVALID_TEMP,
                GRAIN_SAMPLE_ERR_NONFINITE_LOGIT,
                GRAIN_SAMPLE_ERR_NONFINITE_LOGIT,
                GRAIN_SAMPLE_ERR_ZERO_MASS,
            };
            bool guard_ok = true;
            for (uint32_t b = 0; b < Bg; ++b) {
                if (toks[b] != -1 || errs[b] != exp_errs[b]) {
                    std::printf("[FAIL] philox_sample invalid-dist guard lane %u: tok=%d err=%u (exp %u)\n",
                                b, toks[b], errs[b], exp_errs[b]);
                    guard_ok = false;
                }
            }
            if (guard_ok) ++stats.passed;
            else { ++stats.failed; inv_ok = false; }
        }

        // Realistic V = 248,320 (Qwen4 vocab), T = 0.2, top_k = 20, top_p = 0.95:
        // CPU FP64 parity (peaked SRAM fast-path + flat fallback paths) + GPU median latency gate (< 150 us)
        {
            auto ref_sample_f64 = [](const std::vector<float>& logits,
                                     float temp,
                                     uint32_t top_k,
                                     float top_p,
                                     uint64_t seed,
                                     uint64_t ctr) -> int32_t {
                const uint32_t Vn = static_cast<uint32_t>(logits.size());
                struct Item { float z; uint32_t id; };
                std::vector<Item> items(Vn);
                float max_z = -INFINITY;
                for (uint32_t v = 0; v < Vn; ++v) {
                    const float z = logits[v] / temp;
                    items[v] = {z, v};
                    if (z > max_z) max_z = z;
                }
                std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                    if (a.z != b.z) return a.z > b.z;
                    return a.id < b.id;
                });
                size_t active_n = Vn;
                if (top_k > 0u && top_k < active_n) active_n = top_k;
                if (top_p < 1.0f) {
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
                            break;
                        }
                    }
                }
                items.resize(active_n);
                std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                    return a.id < b.id;
                });
                double Z_final = 0.0;
                for (const auto& it : items) {
                    Z_final += std::exp(static_cast<double>(it.z) - static_cast<double>(max_z));
                }
                const double u = static_cast<double>(ref_philox4x32_10_uniform(seed, ctr));
                const double target = u * Z_final;
                double cdf = 0.0;
                int32_t picked = -1;
                for (const auto& it : items) {
                    const double p = std::exp(static_cast<double>(it.z) - static_cast<double>(max_z));
                    if (p > 0.0) {
                        picked = static_cast<int32_t>(it.id);
                        cdf += p;
                        if (cdf > target) break;
                    }
                }
                return picked;
            };

            const uint32_t V248 = 248320u;
            const uint64_t seed = 0x5A17C0FFEE123456ull;
            id<MTLBuffer> bufLogits = ctx.alloc_buffer(V248 * sizeof(float));
            id<MTLBuffer> bufHist   = ctx.alloc_buffer(sizeof(uint32_t));
            id<MTLBuffer> bufMask   = ctx.alloc_buffer(sizeof(uint32_t));
            id<MTLBuffer> bufCfgs   = ctx.alloc_buffer(sizeof(GrainLaneSamplingConfig));
            id<MTLBuffer> bufSeeds  = ctx.alloc_buffer(sizeof(uint64_t));
            id<MTLBuffer> bufCtrs   = ctx.alloc_buffer(sizeof(uint64_t));
            id<MTLBuffer> bufToks   = ctx.alloc_buffer(sizeof(int32_t) + kGuardBytes);
            id<MTLBuffer> bufErrs   = ctx.alloc_buffer(sizeof(uint32_t) + kGuardBytes);
            id<MTLBuffer> bufP      = ctx.alloc_buffer(sizeof(GrainPhiloxSampleParams));
            ctx.commit_residency();

            std::memset(bufHist.contents, 0, sizeof(uint32_t));
            std::memset(bufMask.contents, 0xFF, sizeof(uint32_t));
            std::memcpy(bufSeeds.contents, &seed, sizeof(seed));
            GrainPhiloxSampleParams pp{1u, 1u, V248, V248, 0u, 0u, 0u, 0u};
            std::memcpy(bufP.contents, &pp, sizeof(pp));

            auto dispatch_once = [&](bool ts, double& us_out) -> bool {
                if (ts) [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
                if (ts) {
                    [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                              intoHeap:ctx.counter_heap atIndex:0];
                }
                [enc setComputePipelineState:psos.at("philox_sample_f32")];
                [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufMask.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bufCfgs.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bufSeeds.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bufCtrs.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bufErrs.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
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

            // (1) Realistic peaked LLM logits (T=0.2, top_k=20, top_p=0.95) -> SRAM shortlist fast-path
            Rng rng248(2483201ull);
            std::vector<float> peaked(V248);
            for (uint32_t v = 0; v < V248; ++v) {
                peaked[v] = rng248.uniform_pm1() * 3.0f - 2.0f;
            }
            for (uint32_t i = 0; i < 48u; ++i) {
                peaked[(i * 5113u + 137u) % V248] = 8.0f + 0.08f * static_cast<float>(i);
            }
            std::memcpy(bufLogits.contents, peaked.data(), V248 * sizeof(float));
            GrainLaneSamplingConfig cfg_q4{0.2f, 0.95f, 0.0f, 1.0f, 0.0f, 0.0f, 20u, 0u, 1u, 0u, 0u, 0u};
            std::memcpy(bufCfgs.contents, &cfg_q4, sizeof(cfg_q4));

            bool peaked_parity_ok = true;
            uint64_t ctr0 = 0ull;
            std::memcpy(bufCtrs.contents, &ctr0, sizeof(ctr0));
            for (uint64_t step = 0; step < 16ull; ++step) {
                poison_bytes(bufToks.contents, sizeof(int32_t) + kGuardBytes);
                poison_bytes(bufErrs.contents, sizeof(uint32_t) + kGuardBytes);
                double dummy = 0.0;
                if (!dispatch_once(false, dummy)) { peaked_parity_ok = false; break; }
                const int32_t got_tok = *static_cast<const int32_t*>(bufToks.contents);
                const uint32_t got_err = *static_cast<const uint32_t*>(bufErrs.contents);
                const int32_t exp_tok = ref_sample_f64(peaked, 0.2f, 20u, 0.95f, seed, step);
                if (got_err != GRAIN_SAMPLE_OK || got_tok != exp_tok ||
                    !verify_guard_bytes(bufToks.contents, sizeof(int32_t), kGuardBytes) ||
                    !verify_guard_bytes(bufErrs.contents, sizeof(uint32_t), kGuardBytes)) {
                    std::printf("[FAIL] philox_sample V=248320 peaked step=%llu: got=%d (err=%u) exp=%d\n",
                                static_cast<unsigned long long>(step), got_tok, got_err, exp_tok);
                    peaked_parity_ok = false;
                    break;
                }
            }

            // Timed GPU latency check (20-dispatch burst warmup matching qmv4_mxfp4_bm1 + 25 timed dispatches)
            bool time_ok = peaked_parity_ok;
            if (time_ok) {
                [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
                id<MTL4ComputeCommandEncoder> wenc = [ctx.cmd_buf computeCommandEncoder];
                [wenc setComputePipelineState:psos.at("philox_sample_f32")];
                [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufHist.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufMask.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bufCfgs.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bufSeeds.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bufCtrs.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bufErrs.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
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
                if (!dispatch_once(true, us)) { time_ok = false; break; }
                us_list.push_back(us);
            }
            double med_us = 0.0, min_us = 0.0;
            if (time_ok && !us_list.empty()) {
                std::sort(us_list.begin(), us_list.end());
                med_us = us_list[us_list.size() / 2];
                min_us = us_list[0];
                time_ok = (med_us < 150.0);
            }
            std::printf("[%s] philox_sample_f32 (V=248320, T=0.2, top_k=20, top_p=0.95): parity=%s, med=%.2f us, min=%.2f us [gate < 150 us]\n",
                        (peaked_parity_ok && time_ok) ? "PASS" : "FAIL",
                        peaked_parity_ok ? "16/16" : "MISMATCH", med_us, min_us);
            if (peaked_parity_ok && time_ok) ++stats.passed;
            else { ++stats.failed; inv_ok = false; }

            // (2) Flat fallback logits (forces shortlist > 1024 overflow!):
            //     (a) top_k=20, top_p=0.95 (radix top_k -> SRAM)
            //     (b) top_k=0,  top_p=0.95 (full coalesced binary-search + 128-block CDF)
            std::vector<float> flat(V248);
            for (uint32_t v = 0; v < V248; ++v) {
                flat[v] = 0.5f + 0.0005f * static_cast<float>((v * 37u) % 200u);
            }
            std::memcpy(bufLogits.contents, flat.data(), V248 * sizeof(float));

            bool flat_ok = true;
            for (uint32_t tk : {20u, 0u}) {
                GrainLaneSamplingConfig cfg_flat{0.2f, 0.95f, 0.0f, 1.0f, 0.0f, 0.0f, tk, 0u, 1u, 0u, 0u, 0u};
                std::memcpy(bufCfgs.contents, &cfg_flat, sizeof(cfg_flat));
                uint64_t c0 = 1000ull + tk;
                std::memcpy(bufCtrs.contents, &c0, sizeof(c0));
                for (uint64_t step = 0; step < 4ull; ++step) {
                    double dummy = 0.0;
                    if (!dispatch_once(false, dummy)) { flat_ok = false; break; }
                    const int32_t got_tok = *static_cast<const int32_t*>(bufToks.contents);
                    const uint32_t got_err = *static_cast<const uint32_t*>(bufErrs.contents);
                    const int32_t exp_tok = ref_sample_f64(flat, 0.2f, tk, 0.95f, seed, c0 + step);
                    if (got_err != GRAIN_SAMPLE_OK || got_tok != exp_tok) {
                        std::printf("[FAIL] philox_sample V=248320 flat fallback (top_k=%u, step=%llu): got=%d (err=%u) exp=%d\n",
                                    tk, static_cast<unsigned long long>(step), got_tok, got_err, exp_tok);
                        flat_ok = false;
                        break;
                    }
                }
            }
            if (flat_ok) ++stats.passed;
            else { ++stats.failed; inv_ok = false; }
        }
        return inv_ok;
    }
}

inline bool test_logprobs_topk(Metal4Context& ctx,
                               const std::map<std::string, id<MTLComputePipelineState>>& psos,
                               uint32_t top_k,
                               int32_t frame_idx,
                               bool tie_stress,
                               GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = 2, C = 4, T = 8, step_t = 0, V = 151936;
        const uint32_t rec_ints = 2u + 2u * top_k; // 42 for K=20, 258 for K=128
        const size_t out_ints = static_cast<size_t>(2) * C * T * rec_ints;

        Rng rng(51001ull + top_k * 17 + frame_idx * 3 + (tie_stress ? 999 : 0));
        id<MTLBuffer> bufLogits = ctx.alloc_buffer(static_cast<size_t>(B) * V * sizeof(float));
        id<MTLBuffer> bufChosen = ctx.alloc_buffer(B * sizeof(int32_t));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufAct = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufFrame = ctx.alloc_buffer(sizeof(int32_t));
        id<MTLBuffer> bufOut = ctx.alloc_buffer(out_ints * sizeof(int32_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainLogprobsParams));
        ctx.commit_residency();

        auto* pL = static_cast<float*>(bufLogits.contents);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t v = 0; v < V; ++v) {
                pL[static_cast<size_t>(b) * V + v] = tie_stress ? 0.0f : (rng.uniform_pm1() * 5.0f);
            }
            if (tie_stress) {
                // 5 unique peaks + 151,931 ties at 0.0f!
                pL[static_cast<size_t>(b) * V + 100000] = 5.0f;
                pL[static_cast<size_t>(b) * V + 50000]  = 4.0f;
                pL[static_cast<size_t>(b) * V + 999]    = 3.0f;
            }
        }
        int32_t chosen[B] = {12345, 999};
        uint32_t slots[B] = {1, 3};
        uint32_t act[B] = {1, 1};
        std::memcpy(bufChosen.contents, chosen, sizeof(chosen));
        std::memcpy(bufSlots.contents, slots, sizeof(slots));
        std::memcpy(bufAct.contents, act, sizeof(act));
        std::memcpy(bufFrame.contents, &frame_idx, sizeof(frame_idx));
        poison_bytes(bufOut.contents, out_ints * sizeof(int32_t) + kGuardBytes);

        GrainLogprobsParams params{B, C, T, step_t, V, V, top_k, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("logprobs_topk_f32")];
        [ctx.arg_table setAddress:bufLogits.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufChosen.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufAct.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufFrame.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] logprobs_topk(K=%u): %s\n", top_k, err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* out = static_cast<const int32_t*>(bufOut.contents);
        bool ok = verify_guard_bytes(out, out_ints * sizeof(int32_t), kGuardBytes);

        for (uint32_t b = 0; b < B && ok; ++b) {
            const float* row = pL + static_cast<size_t>(b) * V;
            double max_z = -1e300;
            for (uint32_t v = 0; v < V; ++v) max_z = std::max(max_z, static_cast<double>(row[v]));
            double sum_exp = 0.0;
            for (uint32_t v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(row[v]) - max_z);
            double lse = max_z + std::log(sum_exp);

            std::vector<uint32_t> order(V);
            std::iota(order.begin(), order.end(), 0u);
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](uint32_t a, uint32_t bb) {
                if (row[a] != row[bb]) return row[a] > row[bb];
                return a < bb;
            });

            size_t base = ((static_cast<size_t>(frame_idx & 1) * C + slots[b]) * T + step_t) * rec_ints;
            float got_chosen_lp = 0.0f;
            std::memcpy(&got_chosen_lp, &out[base + 1], 4);
            double exp_chosen_lp = static_cast<double>(row[chosen[b]]) - lse;
            if (out[base + 0] != chosen[b] || std::fabs(got_chosen_lp - exp_chosen_lp) > 2e-4) {
                std::printf("[FAIL] logprobs_topk(K=%u) chosen mismatch: id=%d lp=%.6g exp=%.6g\n",
                            top_k, out[base + 0], got_chosen_lp, exp_chosen_lp);
                ok = false;
                break;
            }
            for (uint32_t k = 0; k < top_k; ++k) {
                int32_t gid_tok = out[base + 2 + 2 * k];
                float glp = 0.0f;
                std::memcpy(&glp, &out[base + 2 + 2 * k + 1], 4);
                double elp = static_cast<double>(row[order[k]]) - lse;
                if (gid_tok != static_cast<int32_t>(order[k]) || std::fabs(glp - elp) > 2e-4) {
                    std::printf("[FAIL] logprobs_topk(K=%u,tie=%d) rank %u: got=(%d,%.6g) exp=(%u,%.6g)\n",
                                top_k, tie_stress ? 1 : 0, k, gid_tok, glp, order[k], elp);
                    ok = false;
                    break;
                }
            }
        }
        if (ok) ++stats.passed;
        else ++stats.failed;
        return ok;
    }
}

inline bool test_completion_finalize(Metal4Context& ctx,
                                     const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                     int32_t frame_idx,
                                     GateStatsView stats) {
    @autoreleasepool {
        const uint32_t B = 4, C = 4, T = 8;
        const uint32_t rec_stride = GRAIN_CR_HEADER_FIELDS + T; // 24 int64s
        const size_t total_i64 = static_cast<size_t>(2) * C * rec_stride;

        id<MTLBuffer> bufIn = ctx.alloc_buffer(B * sizeof(GrainLaneCompletionInput));
        id<MTLBuffer> bufToks = ctx.alloc_buffer(B * sizeof(int32_t));
        id<MTLBuffer> bufErrs = ctx.alloc_buffer(B * sizeof(uint32_t));
        id<MTLBuffer> bufFrame = ctx.alloc_buffer(sizeof(int32_t));
        id<MTLBuffer> bufSubSeq = ctx.alloc_buffer(sizeof(int64_t));
        id<MTLBuffer> bufCR = ctx.alloc_buffer(total_i64 * sizeof(int64_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainCompletionFinalizeParams));
        ctx.commit_residency();

        auto* in = static_cast<GrainLaneCompletionInput*>(bufIn.contents);
        // Lane 0: active running; Lane 1: EOS finish; Lane 2: error; Lane 3: inactive
        in[0] = {101, 512, 10, 1, 100, 151645, 0u, 1u, 0u};
        in[1] = {102, 128, 20, 1, 100, 151645, 1u, 1u, 0u};
        in[2] = {103, 64,  5,  1, 100, 151645, 2u, 1u, 0u};
        in[3] = {0,   0,   0,  0, 0,   -1,     3u, 0u, 0u};

        int32_t toks[B] = {4242, 151645, -1, -1};
        uint32_t errs[B] = {0u, 0u, GRAIN_SAMPLE_ERR_NONFINITE_LOGIT, 0u};
        int64_t sub_seq = 987654321ll;

        std::memcpy(bufToks.contents, toks, sizeof(toks));
        std::memcpy(bufErrs.contents, errs, sizeof(errs));
        std::memcpy(bufFrame.contents, &frame_idx, sizeof(frame_idx));
        std::memcpy(bufSubSeq.contents, &sub_seq, sizeof(sub_seq));
        poison_bytes(bufCR.contents, total_i64 * sizeof(int64_t) + kGuardBytes);

        GrainCompletionFinalizeParams params{B, C, T, 1u, -1ll};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("completion_finalize_abi6")];
        [ctx.arg_table setAddress:bufIn.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufToks.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufErrs.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufFrame.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSubSeq.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufCR.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:6];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(B, 32u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] completion_finalize_abi6: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* cr = static_cast<const int64_t*>(bufCR.contents);
        bool ok = verify_guard_bytes(cr, total_i64 * sizeof(int64_t), kGuardBytes);
        auto rec_at = [&](uint32_t slot) {
            return cr + (static_cast<size_t>(frame_idx & 1) * C + slot) * rec_stride;
        };

        // Check Lane 0 (active)
        const int64_t* r0 = rec_at(0);
        if (r0[GRAIN_CR_GENERATION] != 101 || r0[GRAIN_CR_SUBMISSION_SEQ] != sub_seq ||
            r0[GRAIN_CR_CONSUMED_TOKENS] != 513 || r0[GRAIN_CR_GENERATED_TOKENS] != 11 ||
            r0[GRAIN_CR_TOKEN_ID] != 4242 || r0[GRAIN_CR_STATUS] != GRAIN_COMPLETION_STATUS_ACTIVE ||
            r0[GRAIN_CR_ERROR_CODE] != 0 || r0[GRAIN_CR_EMITTED_COUNT] != 1 ||
            r0[GRAIN_CR_CONTRACT_RESERVED] != -1 || r0[GRAIN_CR_DRAFT_CACHE_CONSUMED] != -1 ||
            r0[GRAIN_CR_VERIFICATION_WIDTH] != 1 || r0[16] != 4242 || r0[17] != -1) ok = false;

        // Check Lane 1 (EOS)
        const int64_t* r1 = rec_at(1);
        if (r1[GRAIN_CR_STATUS] != GRAIN_COMPLETION_STATUS_FINISHED_EOS ||
            r1[GRAIN_CR_TOKEN_ID] != 151645 || r1[GRAIN_CR_GENERATED_TOKENS] != 21 ||
            r1[16] != 151645) ok = false;

        // Check Lane 2 (Error)
        const int64_t* r2 = rec_at(2);
        if (r2[GRAIN_CR_STATUS] != GRAIN_COMPLETION_STATUS_ERROR ||
            r2[GRAIN_CR_ERROR_CODE] != static_cast<int64_t>(GRAIN_SAMPLE_ERR_NONFINITE_LOGIT) ||
            r2[GRAIN_CR_EMITTED_COUNT] != 0 || r2[GRAIN_CR_TOKEN_ID] != -1 || r2[16] != -1) ok = false;

        // Check Lane 3 (Inactive)
        const int64_t* r3 = rec_at(3);
        if (r3[GRAIN_CR_STATUS] != GRAIN_COMPLETION_STATUS_INACTIVE ||
            r3[GRAIN_CR_SUBMISSION_SEQ] != sub_seq || r3[GRAIN_CR_EMITTED_COUNT] != 0 ||
            r3[GRAIN_CR_TOKEN_ID] != -1 || r3[16] != -1) ok = false;

        if (!ok) {
            std::printf("[FAIL] completion_finalize_abi6(frame=%d): field verification failed!\n", frame_idx);
            ++stats.failed;
            return false;
        }
        ++stats.passed;
        return true;
    }
}

// ===========================================================================
// 5. Artifact 4: Upgraded qmv4_mxfp4 >= 240 GB/s Roofline Gate (M=1, 4096x4096)
// ===========================================================================

inline bool test_qmv4_mxfp4_bw_gate(Metal4Context& ctx,
                                    const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                    GateStatsView stats) {
    @autoreleasepool {
        const uint32_t M = 1, N = 4096, K = 4096;
        const uint32_t S4 = grain_s_elems_4bit(K);
        const uint32_t sc4 = grain_scale_stride_ue8m0(S4);
        const double bytes = static_cast<double>(M) * K * 2.0 +
                             static_cast<double>(N) * (S4 / 2.0 + sc4) +
                             static_cast<double>(M) * N * 4.0;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufBdata = ctx.alloc_buffer(static_cast<size_t>(N) * (S4 / 2u));
        id<MTLBuffer> bufBscales = ctx.alloc_buffer(static_cast<size_t>(N) * sc4);
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(M) * N * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQmvParams));
        ctx.commit_residency();

        Rng rng(777777ull);
        auto* pX = static_cast<uint16_t*>(bufX.contents);
        for (uint32_t k = 0; k < K; ++k) pX[k] = float_to_bf16(rng.uniform_pm1());
        std::vector<float> B_raw(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < B_raw.size(); ++i) B_raw[i] = rng.uniform_pm1();
        pack_mxfp4_matrix(B_raw.data(), N, K,
                          static_cast<uint8_t*>(bufBdata.contents),
                          static_cast<uint8_t*>(bufBscales.contents), nullptr);

        GrainQmvParams qp{M, N, K, K, S4, N, sc4, 32u};
        std::memcpy(bufP.contents, &qp, sizeof(qp));

        id<MTLComputePipelineState> pso = psos.at("qmv4_mxfp4_bm1");
        const MTLSize grid = MTLSizeMake(grain_div_ceil_u32(N, 4u), 1, 1);
        const MTLSize tg = MTLSizeMake(128, 1, 1);

        // Wake Apple Silicon GPU DVFS to steady-state peak clock via ~40 ms BF16 GEMM warmup
        // (matching M0.2's warmed-up state; tiny M=1 GEMVs alone stay in low-power P-state).
        std::string err;
        {
            const uint32_t wM = 512, wN = 4096, wK = 4096;
            id<MTLBuffer> wA = ctx.alloc_buffer(static_cast<size_t>(wM) * wK * sizeof(uint16_t));
            id<MTLBuffer> wB = ctx.alloc_buffer(static_cast<size_t>(wN) * wK * sizeof(uint16_t));
            id<MTLBuffer> wC = ctx.alloc_buffer(static_cast<size_t>(wM) * wN * sizeof(float));
            id<MTLBuffer> wP = ctx.alloc_buffer(sizeof(GrainGemmParams));
            ctx.commit_residency();
            GrainGemmParams gp{wM, wN, wK, wK, wK, wN, 0u, 0u};
            std::memcpy(wP.contents, &gp, sizeof(gp));
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> wenc = [ctx.cmd_buf computeCommandEncoder];
            [wenc setComputePipelineState:psos.at("gemm_bf16_64x64")];
            [ctx.arg_table setAddress:wA.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:wB.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:wC.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:wP.gpuAddress atIndex:3];
            [wenc setArgumentTable:ctx.arg_table];
            for (int i = 0; i < 60; ++i) {
                [wenc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(wN, 64u), grain_div_ceil_u32(wM, 64u), 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [wenc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionNone];
            }
            [wenc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            if (!ctx.submit_and_wait(err)) {
                std::printf("[FAIL] qmv4_mxfp4 DVFS warmup failed: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }
        }

        // Warm caches for qmv4_mxfp4_bm1 (20 dispatches)
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        for (int w = 0; w < 20; ++w) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] qmv4_mxfp4 warmup failed: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        // Measure 25 timed dispatches (1 dispatch per CB, matching M0.2 measure_dispatch protocol)
        const int iters = 25;
        std::vector<double> us_list;
        us_list.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            enc = [ctx.cmd_buf computeCommandEncoder];
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
            [enc setComputePipelineState:pso];
            [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufBdata.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufBscales.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            if (!ctx.submit_and_wait(err)) {
                std::printf("[FAIL] qmv4_mxfp4 timing failed: %s\n", err.c_str());
                ++stats.failed;
                return false;
            }
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) {
                std::printf("[FAIL] qmv4_mxfp4 timestamp read failed!\n");
                ++stats.failed;
                return false;
            }
            us_list.push_back(ctx.ticks_to_sec(ticks[1] - ticks[0]) * 1e6);
        }
        std::sort(us_list.begin(), us_list.end());
        double med_us = us_list[iters / 2];
        double min_us = us_list[0];
        double bw_gbps = (bytes / (med_us * 1e-6)) * 1e-9;
        double peak_gbps = (bytes / (min_us * 1e-6)) * 1e-9;

        const bool ok = (bw_gbps >= 240.0) && (med_us <= 38.0);
        std::printf("[%s] qmv4_mxfp4_bm1 (M=1, 4096x4096): med=%.2f us (%.1f GB/s), min=%.2f us (%.1f GB/s) [gate >= 240 GB/s, <= 38 us]\n",
                    ok ? "PASS" : "FAIL", med_us, bw_gbps, min_us, peak_gbps);
        if (ok) ++stats.passed;
        else ++stats.failed;
        return ok;
    }
}

// ===========================================================================
// Master M1 Gate Runner
// ===========================================================================

inline void run_all_m1_gates(Metal4Context& ctx,
                             const std::map<std::string, id<MTLComputePipelineState>>& psos,
                             GateStatsView stats) {
    std::printf("\n=== M1 Gate 1: Norm, RoPE & SwiGLU (Qwen3-4B H=2560, I=9728, 32Q/8KV, D=128 + Boundaries) ===\n");
    for (uint32_t M : {1u, 8u, 13u, 64u, 65u, 512u}) {
        test_rmsnorm(ctx, psos, M, 2560u, stats);
        test_residual_rmsnorm(ctx, psos, M, 2560u, stats);
        test_qk_rmsnorm_rope(ctx, psos, M, 32u, 8u, 128u, /*neg_pos=*/(M > 1u), stats);
    }
    // Non-power-of-2 & boundary H/D sweeps
    for (uint32_t H : {127u, 128u, 129u, 2559u, 2561u}) {
        test_rmsnorm(ctx, psos, 13u, H, stats);
        test_residual_rmsnorm(ctx, psos, 13u, H, stats);
    }
    test_qk_rmsnorm_rope(ctx, psos, 17u, 32u, 8u, 64u, true, stats);
    test_qk_rmsnorm_rope(ctx, psos, 17u, 16u, 4u, 96u, true, stats);

    // SwiGLU across M in {1, 8, 64, 512}, boundary I & all 3 layouts
    for (uint32_t layout : {0u, 1u, 2u}) {
        test_swiglu(ctx, psos, 1u, 9728u, layout, stats);
        test_swiglu(ctx, psos, 8u, 9728u, layout, stats);
        test_swiglu(ctx, psos, 64u, 9728u, layout, stats);
        test_swiglu(ctx, psos, 512u, 9728u, layout, stats);
        test_swiglu(ctx, psos, 13u, 257u, layout, stats);
    }

    std::printf("\n=== M1 Gate 2: Paged KV Write, Paged Decode (Split-KV), Paged Extend (Mixed), Flash Prefill NAX ===\n");
    test_paged_kv_write(ctx, psos, /*is_fp8=*/false, 1.0f, 1.0f, stats);
    test_paged_kv_write(ctx, psos, /*is_fp8=*/true, 1.0f, 1.0f, stats);
    test_paged_kv_write(ctx, psos, /*is_fp8=*/true, 0.05f, 0.08f, stats);

    // Paged decode BF16 & FP8 across split counts (including empty splits & inactive seq_len=0!)
    for (bool is_fp8 : {false, true}) {
        for (uint32_t splits : {1u, 4u, 8u}) {
            test_paged_decode(ctx, psos, is_fp8, splits, {1, 63, 65, 193}, stats);
            test_paged_decode(ctx, psos, is_fp8, splits, {0, 17, 129, 0}, stats);
        }
    }

    // Paged extend (Mixed decode+prefill+padded AND boundary M=13, 65, 257)
    for (bool is_fp8 : {false, true}) {
        test_paged_extend_mixed(ctx, psos, is_fp8, 0u, stats);
        test_paged_extend_mixed(ctx, psos, is_fp8, 13u, stats);
        test_paged_extend_mixed(ctx, psos, is_fp8, 65u, stats);
        test_paged_extend_mixed(ctx, psos, is_fp8, 257u, stats);
    }

    // Flash prefill NAX (BF16 & FP8, contiguous & paged, chunked q_offset, M in {1, 8, 13, 64, 65, 257, 512})
    for (bool is_fp8 : {false, true}) {
        for (bool is_paged : {false, true}) {
            test_flash_prefill_nax(ctx, psos, 1u,   0u,  is_fp8, is_paged, 32u, 8u, 128u, stats);
            test_flash_prefill_nax(ctx, psos, 8u,   0u,  is_fp8, is_paged, 32u, 8u, 128u, stats);
            test_flash_prefill_nax(ctx, psos, 13u,  31u, is_fp8, is_paged, 32u, 8u, 128u, stats);
            test_flash_prefill_nax(ctx, psos, 64u,  0u,  is_fp8, is_paged, 32u, 8u, 128u, stats);
            test_flash_prefill_nax(ctx, psos, 65u,  64u, is_fp8, is_paged, 32u, 8u, 128u, stats);
            test_flash_prefill_nax(ctx, psos, 257u, 0u,  is_fp8, is_paged, 32u, 8u, 128u, stats);
            test_flash_prefill_nax(ctx, psos, 512u, 0u,  is_fp8, is_paged, 32u, 8u, 128u, stats);
        }
    }
    test_flash_prefill_nax(ctx, psos, 65u, 0u, false, true, 16u, 4u, 64u, stats);
    test_flash_prefill_nax(ctx, psos, 65u, 0u, true,  true, 16u, 4u, 96u, stats);

    std::printf("\n=== M2 Gate 2B: Native Block-16 4o6kv (L1-MAE, Write, Decode, Extend, Flash Prefill, D=128 & D=256) ===\n");
    // 1) L1-MAE strictly lower than plain block-16 FP4 (divisor=6.0) on Gaussian & Laplacian KV tensors
    test_4o6kv_l1_mae_superiority(stats);

    // 2) Bit-exact paged_kv_write_4o6 at D=128, D=256, and boundary D=96 (with |x|=1e5 outliers & neg slots)
    test_paged_kv_write_4o6(ctx, psos, 8u, 128u, 1.0f,  1.0f,  stats);
    test_paged_kv_write_4o6(ctx, psos, 8u, 128u, 0.05f, 0.08f, stats);
    test_paged_kv_write_4o6(ctx, psos, 2u, 256u, 1.0f,  1.0f,  stats);
    test_paged_kv_write_4o6(ctx, psos, 2u, 256u, 0.05f, 0.08f, stats);
    test_paged_kv_write_4o6(ctx, psos, 4u, 96u,  1.0f,  1.0f,  stats);

    // 3) paged_decode_4o6 across seq_len in {1, 17, 63, 64, 65, 257, 1025}, D=128 & D=256, splits {1, 4, 8}
    for (uint32_t splits : {1u, 4u, 8u}) {
        test_paged_decode_4o6(ctx, psos, 32u, 8u, 128u, splits, {1, 17, 63, 64},      1.0f,  1.0f,  stats);
        test_paged_decode_4o6(ctx, psos, 32u, 8u, 128u, splits, {0, 65, 257, 1025},   1.0f,  1.0f,  stats);
        test_paged_decode_4o6(ctx, psos, 16u, 2u, 256u, splits, {1, 17, 63, 64},      1.0f,  1.0f,  stats);
        test_paged_decode_4o6(ctx, psos, 16u, 2u, 256u, splits, {0, 65, 257, 1025},   0.05f, 0.08f, stats);
    }
    test_paged_decode_4o6(ctx, psos, 16u, 4u, 96u,  4u, {17, 65}, 1.0f, 1.0f, stats);
    test_paged_decode_4o6(ctx, psos, 16u, 4u, 192u, 4u, {17, 65}, 1.0f, 1.0f, stats);
    // Also verify D=256 upgrade on BF16/FP8 decode baselines
    test_paged_decode_d256_baseline(ctx, psos, false, 4u, {1, 63, 65, 257}, stats);
    test_paged_decode_d256_baseline(ctx, psos, true,  4u, {0, 17, 64, 257}, stats);

    // 4) paged_extend_4o6: GQA=4 (D=128), GQA=2 (GQA<4!, D=128 & D=256), GQA=8 (D=256 Qwen4 QSA),
    //    spanning seq_len in {1, 17, 63, 64, 65, 257, 1025} + inactive padded rows
    {
        // Mixed ragged batch covering {1, 17, 63, 64, 65, 257, 1025} + inactive (-1)
        const std::vector<int32_t> sl_all = {1, 17, 63, 64, 65, 257, 1025, 0};
        std::vector<int32_t> req_mix = {0, 1, 2, 3, -1, 4, 5, 6, 7};
        std::vector<int32_t> pos_mix = {0, 16, 62, 63, -1, 64, 256, 1024, 0};
        for (int i = 0; i < 16; ++i) {
            req_mix.push_back(6);
            pos_mix.push_back(1008 + i);
        }
        test_paged_extend_4o6(ctx, psos, 32u, 8u, 128u, sl_all, req_mix, pos_mix, 1.0f,  1.0f,  "gqa4_D128_mixed", stats);
        test_paged_extend_4o6(ctx, psos, 8u,  4u, 128u, sl_all, req_mix, pos_mix, 0.05f, 0.08f, "gqa2_D128_mixed", stats);
        test_paged_extend_4o6(ctx, psos, 16u, 2u, 256u, sl_all, req_mix, pos_mix, 1.0f,  1.0f,  "gqa8_D256_mixed", stats);
        test_paged_extend_4o6(ctx, psos, 8u,  4u, 256u, sl_all, req_mix, pos_mix, 0.05f, 0.08f, "gqa2_D256_mixed", stats);
        test_paged_extend_4o6(ctx, psos, 16u, 4u, 96u,  sl_all, req_mix, pos_mix, 1.0f,  1.0f,  "gqa4_D96_mixed",  stats);
        test_paged_extend_4o6(ctx, psos, 16u, 4u, 192u, sl_all, req_mix, pos_mix, 1.0f,  1.0f,  "gqa4_D192_mixed", stats);
    }

    // 5) flash_prefill_nax_4o6: paged & contiguous, D=128 & D=256, seq_len in {1, 17, 63, 64, 65, 257, 1025}
    for (bool is_paged : {false, true}) {
        for (uint32_t M : {1u, 17u, 63u, 64u, 65u, 257u}) {
            test_flash_prefill_nax_4o6(ctx, psos, M, 0u, is_paged, 32u, 8u, 128u, 1.0f, 1.0f, stats);
            test_flash_prefill_nax_4o6(ctx, psos, M, 0u, is_paged, 16u, 2u, 256u, 1.0f, 1.0f, stats);
        }
        // seq_len = 1025 full causal prefill (q_offset=0) AND chunked (q_offset=896, M=129)
        test_flash_prefill_nax_4o6(ctx, psos, 1025u, 0u,   is_paged, 8u,  2u, 128u, 1.0f,  1.0f,  stats);
        test_flash_prefill_nax_4o6(ctx, psos, 1025u, 0u,   is_paged, 4u,  2u, 256u, 0.05f, 0.08f, stats);
        test_flash_prefill_nax_4o6(ctx, psos, 129u,  896u, is_paged, 32u, 8u, 128u, 0.05f, 0.08f, stats);
        test_flash_prefill_nax_4o6(ctx, psos, 129u,  896u, is_paged, 16u, 2u, 256u, 1.0f,  1.0f,  stats);
    }
    test_flash_prefill_nax_4o6(ctx, psos, 65u, 31u, true, 16u, 4u, 96u,  1.0f, 1.0f, stats);
    test_flash_prefill_nax_4o6(ctx, psos, 65u, 31u, true, 16u, 4u, 192u, 1.0f, 1.0f, stats);

    std::printf("\n=== M1 Gate 3: ContinuationPool State Copy (Null Row 0 Immutability!), Save Hidden, Gather/Scatter ===\n");
    test_state_copy_and_null_row0(ctx, psos, 4096u, 4096u, stats);
    test_state_copy_and_null_row0(ctx, psos, 257u, 512u, stats); // unaligned byte-tail boundary!
    for (uint32_t M : {1u, 8u, 13u, 64u, 512u}) {
        test_save_hidden_and_gather_scatter(ctx, psos, M, 2560u, stats);
    }
    test_save_hidden_and_gather_scatter(ctx, psos, 13u, 257u, stats);

    std::printf("\n=== M1 Gate 4: Penalty Hist, Philox B=1 vs B=4 Invariance, Logprobs Top-20/128, ABI 6 Finalize ===\n");
    test_penalty_hist(ctx, psos, stats);
    test_philox_sample_suite(ctx, psos, stats);
    test_logprobs_topk(ctx, psos, 20u,  0, /*tie_stress=*/false, stats);
    test_logprobs_topk(ctx, psos, 128u, 1, /*tie_stress=*/false, stats);
    test_logprobs_topk(ctx, psos, 20u,  1, /*tie_stress=*/true,  stats);
    test_logprobs_topk(ctx, psos, 128u, 0, /*tie_stress=*/true,  stats);
    test_completion_finalize(ctx, psos, 0, stats);
    test_completion_finalize(ctx, psos, 1, stats);

    std::printf("\n=== M1 Gate 5: Upgraded qmv4_mxfp4 Bandwidth Gate (M=1, 4096x4096 >= 240 GB/s) ===\n");
    test_qmv4_mxfp4_bw_gate(ctx, psos, stats);
}

} // namespace grain::m1_gate
