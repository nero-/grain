#pragma once

#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/hybrid_sidecar.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace grain::m2_w4_gate {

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

inline bool check_f32_vs_f64_flat(const std::string& label,
                                  const float* got,
                                  const double* expected,
                                  size_t count,
                                  double max_norm_tol,
                                  double nrmse_tol,
                                  GateStatsView stats) {
    ErrorMetrics em = compare_f32_vs_f64(got, expected, 1u, static_cast<uint32_t>(count),
                                         static_cast<uint32_t>(count));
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

// ===========================================================================
// 1. GDN FP32 Recurrence Gate (decode + prefill chunk + null-row-0 immutability)
// ===========================================================================

inline void ref_gdn_step_f64(const double* q,
                             const double* k,
                             const double* v,
                             double alpha,
                             double beta,
                             uint32_t d_k,
                             uint32_t d_v,
                             double* S_inout, // [d_v, d_k]
                             double* y_out) { // [d_v]
    for (uint32_t vi = 0; vi < d_v; ++vi) {
        double v_pred = 0.0;
        double* s_row = S_inout + static_cast<size_t>(vi) * d_k;
        for (uint32_t ki = 0; ki < d_k; ++ki) {
            v_pred += s_row[ki] * k[ki];
        }
        const double delta = beta * (v[vi] - v_pred);
        double y = 0.0;
        for (uint32_t ki = 0; ki < d_k; ++ki) {
            const double s_new = alpha * s_row[ki] + delta * k[ki];
            s_row[ki] = s_new;
            y += s_new * q[ki];
        }
        y_out[vi] = y;
    }
}

inline bool test_gdn_decode(Metal4Context& ctx,
                            const std::map<std::string, id<MTLComputePipelineState>>& psos,
                            uint32_t B,
                            uint32_t H_gdn,
                            uint32_t d_k,
                            uint32_t d_v,
                            uint32_t state_offset_f32,
                            bool include_null_slots,
                            GateStatsView stats) {
    @autoreleasepool {
        Rng rng(41001ull + B * 37 + H_gdn * 19 + d_k * 13 + d_v * 7 + state_offset_f32);
        const uint32_t qkv_stride = std::max(H_gdn * d_k, H_gdn * d_v) + 5u;
        const uint32_t out_stride = H_gdn * d_v + 3u;
        const uint32_t layer_floats = H_gdn * d_v * d_k;
        const uint32_t state_row_stride = state_offset_f32 + layer_floats + 64u;
        const uint32_t num_state_rows = B + 2u;

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufV = ctx.alloc_buffer(static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(B) * H_gdn * sizeof(float));
        id<MTLBuffer> bufBeta = ctx.alloc_buffer(static_cast<size_t>(B) * H_gdn * sizeof(float));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufState = ctx.alloc_buffer((static_cast<size_t>(num_state_rows) * state_row_stride + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(B) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGdnStepParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pK = static_cast<uint16_t*>(bufK.contents);
        auto* pV = static_cast<uint16_t*>(bufV.contents);
        auto* pA = static_cast<float*>(bufA.contents);
        auto* pBeta = static_cast<float*>(bufBeta.contents);
        auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
        auto* pState = static_cast<float*>(bufState.contents);

        poison_bytes(bufQ.contents, static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        poison_bytes(bufK.contents, static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        poison_bytes(bufV.contents, static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        poison_bytes(bufY.contents, static_cast<size_t>(B) * out_stride * sizeof(uint16_t) + kGuardBytes);
        poison_f32(bufState.contents, static_cast<size_t>(num_state_rows) * state_row_stride + kGuardElems);

        // Fill row 0 with a distinct sentinel pattern to prove NULL-ROW-0 IMMUTABILITY!
        std::vector<uint32_t> row0_sentinel(state_row_stride);
        for (uint32_t i = 0; i < state_row_stride; ++i) {
            row0_sentinel[i] = 0x3F800000u ^ (i * 0x9E3779B9u);
        }
        std::memcpy(pState, row0_sentinel.data(), state_row_stride * sizeof(uint32_t));

        // Initialize active state slots 1..num_state_rows-1
        std::vector<double> state_ref(static_cast<size_t>(num_state_rows) * layer_floats, 0.0);
        for (uint32_t r = 1; r < num_state_rows; ++r) {
            float* dst = pState + static_cast<size_t>(r) * state_row_stride + state_offset_f32;
            for (uint32_t i = 0; i < layer_floats; ++i) {
                const float val = 0.25f * rng.uniform_pm1();
                dst[i] = val;
                state_ref[static_cast<size_t>(r) * layer_floats + i] = static_cast<double>(val);
            }
        }

        const float inv_norm = 1.0f / std::sqrt(static_cast<float>(d_k));
        for (uint32_t b = 0; b < B; ++b) {
            if (include_null_slots && b == 0) {
                pSlots[b] = 0; // null row 0 (must remain immutable!)
            } else if (include_null_slots && b == B - 1 && B >= 3) {
                pSlots[b] = -1; // negative slot
            } else if (include_null_slots && b == B - 2 && B >= 4) {
                pSlots[b] = static_cast<int32_t>(num_state_rows); // OOB slot
            } else {
                pSlots[b] = static_cast<int32_t>(b + 1u);
            }
            for (uint32_t h = 0; h < H_gdn; ++h) {
                for (uint32_t ki = 0; ki < d_k; ++ki) {
                    pQ[static_cast<size_t>(b) * qkv_stride + h * d_k + ki] = float_to_bf16(rng.uniform_pm1() * inv_norm);
                    pK[static_cast<size_t>(b) * qkv_stride + h * d_k + ki] = float_to_bf16(rng.uniform_pm1() * inv_norm);
                }
                for (uint32_t vi = 0; vi < d_v; ++vi) {
                    pV[static_cast<size_t>(b) * qkv_stride + h * d_v + vi] = float_to_bf16(rng.uniform_pm1());
                }
                pA[static_cast<size_t>(b) * H_gdn + h] = 0.7f + 0.25f * std::fabs(rng.uniform_pm1());
                pBeta[static_cast<size_t>(b) * H_gdn + h] = 0.1f + 0.6f * std::fabs(rng.uniform_pm1());
            }
        }

        GrainGdnStepParams params{
            B, H_gdn, d_k, d_v, qkv_stride, out_stride,
            state_row_stride, state_offset_f32, num_state_rows, 0u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("gdn_decode_step_fp32")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufBeta.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufState.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(d_v, 4u), H_gdn, B)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] gdn_decode_step_fp32: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        // Verify null row 0 is BIT-EXACT immutable!
        if (std::memcmp(pState, row0_sentinel.data(), state_row_stride * sizeof(uint32_t)) != 0) {
            std::printf("[FAIL] gdn_decode_step_fp32: ContinuationPool ROW 0 CORRUPTED!\n");
            ++stats.failed;
            return false;
        }
        if (!verify_guard_f32(pState, static_cast<size_t>(num_state_rows) * state_row_stride, kGuardElems)) {
            std::printf("[FAIL] gdn_decode_step_fp32: STATE GUARD TAIL CORRUPTED!\n");
            ++stats.failed;
            return false;
        }

        std::vector<double> Y_ref(static_cast<size_t>(B) * H_gdn * d_v, 0.0);
        std::vector<double> q_f64(d_k), k_f64(d_k), v_f64(d_v), y_f64(d_v);
        bool state_ok = true;
        for (uint32_t b = 0; b < B; ++b) {
            const int32_t slot = pSlots[b];
            if (slot <= 0 || static_cast<uint32_t>(slot) >= num_state_rows) {
                // Y_ref stays 0.0 for null/invalid slots
                continue;
            }
            for (uint32_t h = 0; h < H_gdn; ++h) {
                for (uint32_t ki = 0; ki < d_k; ++ki) {
                    q_f64[ki] = static_cast<double>(bf16_to_float(pQ[static_cast<size_t>(b) * qkv_stride + h * d_k + ki]));
                    k_f64[ki] = static_cast<double>(bf16_to_float(pK[static_cast<size_t>(b) * qkv_stride + h * d_k + ki]));
                }
                for (uint32_t vi = 0; vi < d_v; ++vi) {
                    v_f64[vi] = static_cast<double>(bf16_to_float(pV[static_cast<size_t>(b) * qkv_stride + h * d_v + vi]));
                }
                double* s_ref_h = state_ref.data() + static_cast<size_t>(slot) * layer_floats + static_cast<size_t>(h) * d_v * d_k;
                ref_gdn_step_f64(q_f64.data(), k_f64.data(), v_f64.data(),
                                 static_cast<double>(pA[static_cast<size_t>(b) * H_gdn + h]),
                                 static_cast<double>(pBeta[static_cast<size_t>(b) * H_gdn + h]),
                                 d_k, d_v, s_ref_h, y_f64.data());
                for (uint32_t vi = 0; vi < d_v; ++vi) {
                    Y_ref[static_cast<size_t>(b) * (H_gdn * d_v) + h * d_v + vi] = y_f64[vi];
                }
            }
            const float* got_s = pState + static_cast<size_t>(slot) * state_row_stride + state_offset_f32;
            const std::string slbl = "gdn_decode_S(B=" + std::to_string(B) + ",H=" + std::to_string(H_gdn) +
                                     ",dk=" + std::to_string(d_k) + ",dv=" + std::to_string(d_v) +
                                     ",slot=" + std::to_string(slot) + ")";
            if (!check_f32_vs_f64_flat(slbl, got_s, state_ref.data() + static_cast<size_t>(slot) * layer_floats,
                                       layer_floats, 1e-4, 1e-5, stats)) {
                state_ok = false;
            }
        }

        const std::string ylbl = "gdn_decode_Y(B=" + std::to_string(B) + ",H=" + std::to_string(H_gdn) +
                                 ",dk=" + std::to_string(d_k) + ",dv=" + std::to_string(d_v) +
                                 (include_null_slots ? ",null_guard" : "") + ")";
        const bool y_ok = check_bf16_vs_f64(ylbl, static_cast<const uint16_t*>(bufY.contents),
                                            Y_ref.data(), B, H_gdn * d_v, out_stride, 1.5e-2, 5e-3, stats);
        return state_ok && y_ok;
    }
}

inline bool test_gdn_prefill_chunk(Metal4Context& ctx,
                                   const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                   uint32_t M,
                                   uint32_t H_gdn,
                                   uint32_t d_k,
                                   uint32_t d_v,
                                   int32_t slot,
                                   GateStatsView stats) {
    @autoreleasepool {
        Rng rng(42001ull + M * 41 + H_gdn * 17 + d_k * 11 + d_v * 5 + static_cast<uint32_t>(slot + 7));
        const uint32_t qkv_stride = std::max(H_gdn * d_k, H_gdn * d_v) + 4u;
        const uint32_t out_stride = H_gdn * d_v + 4u;
        const uint32_t layer_floats = H_gdn * d_v * d_k;
        const uint32_t state_offset_f32 = 32u;
        const uint32_t state_row_stride = state_offset_f32 + layer_floats + 32u;
        const uint32_t num_state_rows = 4u;

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(static_cast<size_t>(M) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufV = ctx.alloc_buffer(static_cast<size_t>(M) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * H_gdn * sizeof(float));
        id<MTLBuffer> bufBeta = ctx.alloc_buffer(static_cast<size_t>(M) * H_gdn * sizeof(float));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(sizeof(int32_t));
        id<MTLBuffer> bufState = ctx.alloc_buffer((static_cast<size_t>(num_state_rows) * state_row_stride + kGuardElems) * sizeof(float));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGdnStepParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pK = static_cast<uint16_t*>(bufK.contents);
        auto* pV = static_cast<uint16_t*>(bufV.contents);
        auto* pA = static_cast<float*>(bufA.contents);
        auto* pBeta = static_cast<float*>(bufBeta.contents);
        auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
        auto* pState = static_cast<float*>(bufState.contents);

        poison_bytes(bufY.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        poison_f32(bufState.contents, static_cast<size_t>(num_state_rows) * state_row_stride + kGuardElems);

        std::vector<uint32_t> row0_sentinel(state_row_stride);
        for (uint32_t i = 0; i < state_row_stride; ++i) {
            row0_sentinel[i] = 0x40400000u ^ (i * 0x85EBCA6Bu);
        }
        std::memcpy(pState, row0_sentinel.data(), state_row_stride * sizeof(uint32_t));

        std::vector<double> s_ref(layer_floats, 0.0);
        if (slot > 0 && static_cast<uint32_t>(slot) < num_state_rows) {
            float* dst = pState + static_cast<size_t>(slot) * state_row_stride + state_offset_f32;
            for (uint32_t i = 0; i < layer_floats; ++i) {
                const float val = 0.2f * rng.uniform_pm1();
                dst[i] = val;
                s_ref[i] = static_cast<double>(val);
            }
        }
        pSlots[0] = slot;

        const float inv_norm = 1.0f / std::sqrt(static_cast<float>(d_k));
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t h = 0; h < H_gdn; ++h) {
                for (uint32_t ki = 0; ki < d_k; ++ki) {
                    pQ[static_cast<size_t>(t) * qkv_stride + h * d_k + ki] = float_to_bf16(rng.uniform_pm1() * inv_norm);
                    pK[static_cast<size_t>(t) * qkv_stride + h * d_k + ki] = float_to_bf16(rng.uniform_pm1() * inv_norm);
                }
                for (uint32_t vi = 0; vi < d_v; ++vi) {
                    pV[static_cast<size_t>(t) * qkv_stride + h * d_v + vi] = float_to_bf16(rng.uniform_pm1());
                }
                pA[static_cast<size_t>(t) * H_gdn + h] = 0.8f + 0.18f * std::fabs(rng.uniform_pm1());
                pBeta[static_cast<size_t>(t) * H_gdn + h] = 0.1f + 0.5f * std::fabs(rng.uniform_pm1());
            }
        }

        GrainGdnStepParams params{
            M, H_gdn, d_k, d_v, qkv_stride, out_stride,
            state_row_stride, state_offset_f32, num_state_rows, 1u, 0u, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("gdn_prefill_chunk_fp32")];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufBeta.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufState.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(d_v, 4u), H_gdn, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] gdn_prefill_chunk_fp32: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        if (std::memcmp(pState, row0_sentinel.data(), state_row_stride * sizeof(uint32_t)) != 0) {
            std::printf("[FAIL] gdn_prefill_chunk_fp32(slot=%d): ROW 0 CORRUPTED!\n", slot);
            ++stats.failed;
            return false;
        }

        std::vector<double> Y_ref(static_cast<size_t>(M) * H_gdn * d_v, 0.0);
        bool state_ok = true;
        if (slot > 0 && static_cast<uint32_t>(slot) < num_state_rows) {
            std::vector<double> q_f64(d_k), k_f64(d_k), v_f64(d_v), y_f64(d_v);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t h = 0; h < H_gdn; ++h) {
                    for (uint32_t ki = 0; ki < d_k; ++ki) {
                        q_f64[ki] = static_cast<double>(bf16_to_float(pQ[static_cast<size_t>(t) * qkv_stride + h * d_k + ki]));
                        k_f64[ki] = static_cast<double>(bf16_to_float(pK[static_cast<size_t>(t) * qkv_stride + h * d_k + ki]));
                    }
                    for (uint32_t vi = 0; vi < d_v; ++vi) {
                        v_f64[vi] = static_cast<double>(bf16_to_float(pV[static_cast<size_t>(t) * qkv_stride + h * d_v + vi]));
                    }
                    ref_gdn_step_f64(q_f64.data(), k_f64.data(), v_f64.data(),
                                     static_cast<double>(pA[static_cast<size_t>(t) * H_gdn + h]),
                                     static_cast<double>(pBeta[static_cast<size_t>(t) * H_gdn + h]),
                                     d_k, d_v, s_ref.data() + static_cast<size_t>(h) * d_v * d_k, y_f64.data());
                    for (uint32_t vi = 0; vi < d_v; ++vi) {
                        Y_ref[static_cast<size_t>(t) * (H_gdn * d_v) + h * d_v + vi] = y_f64[vi];
                    }
                }
            }
            const float* got_s = pState + static_cast<size_t>(slot) * state_row_stride + state_offset_f32;
            const std::string slbl = "gdn_prefill_S(M=" + std::to_string(M) + ",dk=" + std::to_string(d_k) +
                                     ",dv=" + std::to_string(d_v) + ")";
            state_ok = check_f32_vs_f64_flat(slbl, got_s, s_ref.data(), layer_floats, 5e-4, 5e-5, stats);
        }

        const std::string ylbl = "gdn_prefill_Y(M=" + std::to_string(M) + ",dk=" + std::to_string(d_k) +
                                 ",dv=" + std::to_string(d_v) + ",slot=" + std::to_string(slot) + ")";
        const bool y_ok = check_bf16_vs_f64(ylbl, static_cast<const uint16_t*>(bufY.contents),
                                            Y_ref.data(), M, H_gdn * d_v, out_stride, 1.5e-2, 5e-3, stats);
        return state_ok && y_ok;
    }
}

// ===========================================================================
// 2. QSA D=256 (and D=128) Indexed Paged Attention Gate
// ===========================================================================

inline bool test_qsa_attention(Metal4Context& ctx,
                               const std::map<std::string, id<MTLComputePipelineState>>& psos,
                               int kv_mode, // 0=bf16, 1=fp8, 2=4o6
                               bool is_extend,
                               uint32_t B,
                               uint32_t H_q,
                               uint32_t H_kv,
                               uint32_t D,
                               uint32_t page_tokens,
                               uint32_t top_k_pages,
                               uint32_t has_output_gate,
                               GateStatsView stats) {
    @autoreleasepool {
        Rng rng(43001ull + kv_mode * 1009 + (is_extend ? 503 : 0) + B * 37 + D * 13 + top_k_pages * 7 + has_output_gate);
        const uint32_t max_pages_per_seq = 8u;
        const uint32_t num_pages = B * max_pages_per_seq + 4u;
        const uint32_t q_stride = H_q * D;
        const uint32_t o_stride = H_q * D;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float k_scale = (kv_mode == 1) ? 0.5f : 1.0f;
        const float v_scale = (kv_mode == 1) ? 0.5f : 1.0f;

        std::vector<int32_t> seq_lens(B, 0);
        for (uint32_t b = 0; b < B; ++b) {
            if (b == B - 1 && B >= 3) {
                seq_lens[b] = 0; // empty/inactive sequence guard
            } else {
                seq_lens[b] = static_cast<int32_t>(page_tokens * 2u + 7u + b * 19u);
            }
        }

        // Build ragged query rows for extend (including an inactive row), or B rows for decode
        uint32_t M = B;
        std::vector<int32_t> req_idx;
        std::vector<int32_t> q_pos;
        if (is_extend) {
            for (uint32_t b = 0; b < B; ++b) {
                if (seq_lens[b] > 0) {
                    req_idx.push_back(static_cast<int32_t>(b));
                    q_pos.push_back(0);
                    req_idx.push_back(static_cast<int32_t>(b));
                    q_pos.push_back(std::max(0, seq_lens[b] / 2));
                    req_idx.push_back(static_cast<int32_t>(b));
                    q_pos.push_back(seq_lens[b] - 1);
                }
            }
            // Add one inactive padded row
            req_idx.push_back(-1);
            q_pos.push_back(-1);
            M = static_cast<uint32_t>(req_idx.size());
        }

        const size_t kv_elem_bytes = (kv_mode == 0) ? sizeof(uint16_t) : sizeof(uint8_t);
        const size_t kv_head_bytes = (kv_mode == 2) ? static_cast<size_t>(grain_4o6kv_head_bytes(D))
                                                    : static_cast<size_t>(D) * kv_elem_bytes;
        const size_t kv_total_bytes = static_cast<size_t>(num_pages) * page_tokens * H_kv * kv_head_bytes;

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(M) * q_stride * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(kv_total_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(kv_total_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSel = ctx.alloc_buffer(std::max<size_t>(1, static_cast<size_t>(B) * std::max(1u, top_k_pages)) * sizeof(int32_t));
        id<MTLBuffer> bufLens = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufReq = ctx.alloc_buffer(std::max<size_t>(1, M) * sizeof(int32_t));
        id<MTLBuffer> bufPos = ctx.alloc_buffer(std::max<size_t>(1, M) * sizeof(int32_t));
        id<MTLBuffer> bufGate = ctx.alloc_buffer(static_cast<size_t>(M) * o_stride * sizeof(uint16_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(M) * o_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQsaAttnParams));
        ctx.commit_residency();

        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pGate = static_cast<uint16_t*>(bufGate.contents);
        auto* pKraw = static_cast<uint8_t*>(bufK.contents);
        auto* pVraw = static_cast<uint8_t*>(bufV.contents);
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        auto* pSel = static_cast<int32_t*>(bufSel.contents);
        std::memcpy(bufLens.contents, seq_lens.data(), B * sizeof(int32_t));
        if (is_extend) {
            std::memcpy(bufReq.contents, req_idx.data(), M * sizeof(int32_t));
            std::memcpy(bufPos.contents, q_pos.data(), M * sizeof(int32_t));
        }

        poison_bytes(bufO.contents, static_cast<size_t>(M) * o_stride * sizeof(uint16_t) + kGuardBytes);
        std::memset(pKraw, 0, kv_total_bytes);
        std::memset(pVraw, 0, kv_total_bytes);

        for (size_t i = 0; i < static_cast<size_t>(M) * q_stride; ++i) {
            pQ[i] = float_to_bf16(0.5f * rng.uniform_pm1());
        }
        for (size_t i = 0; i < static_cast<size_t>(M) * o_stride; ++i) {
            pGate[i] = float_to_bf16(2.0f * rng.uniform_pm1());
        }

        // Assign non-contiguous physical pages to verify block_tables indirection
        std::fill(pBT, pBT + static_cast<size_t>(B) * max_pages_per_seq, -1);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t lp = 0; lp < max_pages_per_seq; ++lp) {
                pBT[static_cast<size_t>(b) * max_pages_per_seq + lp] =
                    static_cast<int32_t>((b * max_pages_per_seq + (max_pages_per_seq - 1u - lp) + 2u) % num_pages);
            }
        }
        if (top_k_pages > 0u) {
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t n_valid_pages = (seq_lens[b] > 0)
                    ? grain_div_ceil_u32(static_cast<uint32_t>(seq_lens[b]), page_tokens) : 0u;
                for (uint32_t k = 0; k < top_k_pages; ++k) {
                    if (n_valid_pages == 0u || (k + 1u == top_k_pages && top_k_pages >= 3u)) {
                        pSel[static_cast<size_t>(b) * top_k_pages + k] = -1; // padded unused slot
                    } else if (k < n_valid_pages) {
                        // Select in reverse order to test unsorted sparse logical page selection
                        pSel[static_cast<size_t>(b) * top_k_pages + k] = static_cast<int32_t>(n_valid_pages - 1u - k);
                    } else {
                        // Deliberately include a page beyond seq_lens[b] to test causal bounds guard
                        pSel[static_cast<size_t>(b) * top_k_pages + k] = static_cast<int32_t>(n_valid_pages);
                    }
                }
            }
        }

        // Populate KV cache and keep exact FP64 decoded K/V for reference comparison
        const size_t total_kv_heads = static_cast<size_t>(num_pages) * page_tokens * H_kv;
        std::vector<double> K_ref(total_kv_heads * D, 0.0);
        std::vector<double> V_ref(total_kv_heads * D, 0.0);
        std::vector<uint16_t> tmp_bf16(D);
        for (size_t idx = 0; idx < total_kv_heads; ++idx) {
            for (uint32_t d = 0; d < D; ++d) {
                tmp_bf16[d] = float_to_bf16(0.5f * rng.uniform_pm1());
            }
            if (kv_mode == 0) {
                auto* dstK = reinterpret_cast<uint16_t*>(pKraw) + idx * D;
                auto* dstV = reinterpret_cast<uint16_t*>(pVraw) + idx * D;
                for (uint32_t d = 0; d < D; ++d) {
                    dstK[d] = tmp_bf16[d];
                    K_ref[idx * D + d] = static_cast<double>(bf16_to_float(tmp_bf16[d]));
                    const uint16_t vb = float_to_bf16(0.5f * rng.uniform_pm1());
                    dstV[d] = vb;
                    V_ref[idx * D + d] = static_cast<double>(bf16_to_float(vb));
                }
            } else if (kv_mode == 1) {
                uint8_t* dstK = pKraw + idx * D;
                uint8_t* dstV = pVraw + idx * D;
                for (uint32_t d = 0; d < D; ++d) {
                    const uint8_t kb = fp8_e4m3_encode(bf16_to_float(tmp_bf16[d]) / k_scale);
                    dstK[d] = kb;
                    K_ref[idx * D + d] = static_cast<double>(fp8_e4m3_decode(kb)) * static_cast<double>(k_scale);
                    const uint8_t vb = fp8_e4m3_encode(0.5f * rng.uniform_pm1() / v_scale);
                    dstV[d] = vb;
                    V_ref[idx * D + d] = static_cast<double>(fp8_e4m3_decode(vb)) * static_cast<double>(v_scale);
                }
            } else {
                uint8_t* dstK = pKraw + idx * kv_head_bytes;
                uint8_t* dstV = pVraw + idx * kv_head_bytes;
                pack_4o6kv_head(tmp_bf16.data(), D, k_scale, dstK, K_ref.data() + idx * D);
                for (uint32_t d = 0; d < D; ++d) {
                    tmp_bf16[d] = float_to_bf16(0.5f * rng.uniform_pm1());
                }
                pack_4o6kv_head(tmp_bf16.data(), D, v_scale, dstV, V_ref.data() + idx * D);
            }
        }

        GrainQsaAttnParams params{
            M, B, H_q, H_kv, D, q_stride, o_stride, page_tokens,
            max_pages_per_seq, num_pages, top_k_pages, has_output_gate,
            sm_scale, k_scale, v_scale, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        std::string kname;
        if (!is_extend) {
            kname = (kv_mode == 0) ? "qsa_decode_bf16_d256"
                  : (kv_mode == 1) ? "qsa_decode_fp8_d256"
                                   : "qsa_decode_4o6_d256";
        } else {
            kname = (kv_mode == 0) ? "qsa_extend_bf16_d256" : "qsa_extend_4o6_d256";
        }

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(kname)];
        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufSel.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufLens.gpuAddress atIndex:5];
        if (!is_extend) {
            [ctx.arg_table setAddress:bufGate.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufO.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        } else {
            [ctx.arg_table setAddress:bufReq.gpuAddress atIndex:6];
            [ctx.arg_table setAddress:bufPos.gpuAddress atIndex:7];
            [ctx.arg_table setAddress:bufGate.gpuAddress atIndex:8];
            [ctx.arg_table setAddress:bufO.gpuAddress atIndex:9];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:10];
        }
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] %s: %s\n", kname.c_str(), err.c_str());
            ++stats.failed;
            return false;
        }

        // Exact FP64 reference
        std::vector<double> O_ref(static_cast<size_t>(M) * H_q * D, 0.0);
        const uint32_t gqa = H_q / H_kv;
        for (uint32_t row = 0; row < M; ++row) {
            int32_t b_i = is_extend ? req_idx[row] : static_cast<int32_t>(row);
            int32_t pos_i = is_extend ? q_pos[row] : (seq_lens[row] - 1);
            if (b_i < 0 || static_cast<uint32_t>(b_i) >= B || pos_i < 0 || seq_lens[b_i] <= 0) {
                continue;
            }
            const uint32_t b = static_cast<uint32_t>(b_i);
            const uint32_t kv_limit = std::min(static_cast<uint32_t>(pos_i) + 1u,
                                               static_cast<uint32_t>(seq_lens[b]));
            // Collect attended (phys_page, off) pairs matching kernel semantics
            std::vector<std::pair<uint32_t, uint32_t>> toks;
            if (top_k_pages == 0u) {
                for (uint32_t t = 0; t < kv_limit; ++t) {
                    const uint32_t lp = t / page_tokens;
                    const uint32_t off = t % page_tokens;
                    const int32_t pp = pBT[static_cast<size_t>(b) * max_pages_per_seq + lp];
                    if (pp >= 0 && static_cast<uint32_t>(pp) < num_pages) {
                        toks.push_back({static_cast<uint32_t>(pp), off});
                    }
                }
            } else {
                for (uint32_t k = 0; k < top_k_pages; ++k) {
                    const int32_t lp = pSel[static_cast<size_t>(b) * top_k_pages + k];
                    if (lp < 0 || static_cast<uint32_t>(lp) >= max_pages_per_seq) continue;
                    const uint32_t tok_base = static_cast<uint32_t>(lp) * page_tokens;
                    if (tok_base >= kv_limit) continue;
                    const uint32_t off_end = std::min(page_tokens, kv_limit - tok_base);
                    const int32_t pp = pBT[static_cast<size_t>(b) * max_pages_per_seq + lp];
                    if (pp < 0 || static_cast<uint32_t>(pp) >= num_pages) continue;
                    for (uint32_t off = 0; off < off_end; ++off) {
                        toks.push_back({static_cast<uint32_t>(pp), off});
                    }
                }
            }
            if (toks.empty()) continue;

            for (uint32_t hq = 0; hq < H_q; ++hq) {
                const uint32_t hkv = hq / gqa;
                std::vector<double> scores(toks.size(), 0.0);
                double max_s = -INFINITY;
                for (size_t ti = 0; ti < toks.size(); ++ti) {
                    const size_t kv_idx = (static_cast<size_t>(toks[ti].first) * page_tokens + toks[ti].second) * H_kv + hkv;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(bf16_to_float(pQ[static_cast<size_t>(row) * q_stride + hq * D + d]))
                             * K_ref[kv_idx * D + d];
                    }
                    scores[ti] = dot * static_cast<double>(sm_scale);
                    if (scores[ti] > max_s) max_s = scores[ti];
                }
                double sum_e = 0.0;
                for (size_t ti = 0; ti < toks.size(); ++ti) {
                    scores[ti] = std::exp(scores[ti] - max_s);
                    sum_e += scores[ti];
                }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (size_t ti = 0; ti < toks.size(); ++ti) {
                        const size_t kv_idx = (static_cast<size_t>(toks[ti].first) * page_tokens + toks[ti].second) * H_kv + hkv;
                        acc += (scores[ti] / sum_e) * V_ref[kv_idx * D + d];
                    }
                    if (has_output_gate != 0u) {
                        const double g = static_cast<double>(bf16_to_float(pGate[static_cast<size_t>(row) * o_stride + hq * D + d]));
                        acc *= 1.0 / (1.0 + std::exp(-g));
                    }
                    O_ref[static_cast<size_t>(row) * (H_q * D) + hq * D + d] = acc;
                }
            }
        }

        const std::string lbl = kname + "(D=" + std::to_string(D) + ",topk=" + std::to_string(top_k_pages) +
                                ",gate=" + std::to_string(has_output_gate) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufO.contents),
                                 O_ref.data(), M, H_q * D, o_stride, 1.5e-2, 4e-3, stats);
    }
}

// ===========================================================================
// 3. 4-Stream Hyper-Connections (HC) Mixer Gate
// ===========================================================================

inline bool test_hc_mixer(Metal4Context& ctx,
                          const std::map<std::string, id<MTLComputePipelineState>>& psos,
                          uint32_t M,
                          uint32_t H,
                          bool in_place_post,
                          GateStatsView stats) {
    @autoreleasepool {
        Rng rng(44001ull + M * 29 + H * 13 + (in_place_post ? 7 : 0));
        const uint32_t S = 4u;
        const uint32_t stream_stride = H + 3u;
        const uint32_t out_stride = H + 5u;

        id<MTLBuffer> bufStreams = ctx.alloc_buffer(static_cast<size_t>(M) * S * stream_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufStreamsOut = in_place_post
            ? bufStreams
            : ctx.alloc_buffer(static_cast<size_t>(M) * S * stream_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufHpre = ctx.alloc_buffer(S * sizeof(float));
        id<MTLBuffer> bufHres = ctx.alloc_buffer(S * S * sizeof(float));
        id<MTLBuffer> bufHpost = ctx.alloc_buffer(S * sizeof(float));
        id<MTLBuffer> bufBranch = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainHcMixParams));
        ctx.commit_residency();

        auto* pS = static_cast<uint16_t*>(bufStreams.contents);
        auto* pHpre = static_cast<float*>(bufHpre.contents);
        auto* pHres = static_cast<float*>(bufHres.contents);
        auto* pHpost = static_cast<float*>(bufHpost.contents);
        poison_bytes(bufStreams.contents, static_cast<size_t>(M) * S * stream_stride * sizeof(uint16_t) + kGuardBytes);
        if (!in_place_post) {
            poison_bytes(bufStreamsOut.contents, static_cast<size_t>(M) * S * stream_stride * sizeof(uint16_t) + kGuardBytes);
        }
        poison_bytes(bufBranch.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        std::vector<double> S_init(static_cast<size_t>(M) * S * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < S; ++s) {
                for (uint32_t h = 0; h < H; ++h) {
                    const uint16_t b = float_to_bf16(rng.uniform_pm1());
                    pS[(static_cast<size_t>(m) * S + s) * stream_stride + h] = b;
                    S_init[(static_cast<size_t>(m) * S + s) * H + h] = static_cast<double>(bf16_to_float(b));
                }
            }
        }
        for (uint32_t s = 0; s < S; ++s) {
            pHpre[s] = 0.25f + 0.1f * rng.uniform_pm1();
            pHpost[s] = 0.5f + 0.2f * rng.uniform_pm1();
            for (uint32_t j = 0; j < S; ++j) {
                pHres[s * S + j] = (s == j ? 0.8f : 0.05f) + 0.05f * rng.uniform_pm1();
            }
        }

        GrainHcMixParams params{M, H, S, stream_stride, out_stride, 0u, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        // 1) hc_4stream_pre_bf16
        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("hc_4stream_pre_bf16")];
        [ctx.arg_table setAddress:bufStreams.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufHpre.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBranch.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] hc_4stream_pre_bf16: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> pre_ref(static_cast<size_t>(M) * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                double acc = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    acc += static_cast<double>(pHpre[s]) * S_init[(static_cast<size_t>(m) * S + s) * H + h];
                }
                pre_ref[static_cast<size_t>(m) * H + h] = acc;
            }
        }
        const std::string pre_lbl = "hc_4stream_pre_bf16(M=" + std::to_string(M) + ",H=" + std::to_string(H) + ")";
        bool ok_pre = check_bf16_vs_f64(pre_lbl, static_cast<const uint16_t*>(bufBranch.contents),
                                        pre_ref.data(), M, H, out_stride, 1e-2, 3e-3, stats);

        // 2) hc_4stream_post_bf16 using actual BF16 branch_out values
        const auto* pB = static_cast<const uint16_t*>(bufBranch.contents);
        std::vector<double> post_ref(static_cast<size_t>(M) * S * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                const double bv = static_cast<double>(bf16_to_float(pB[static_cast<size_t>(m) * out_stride + h]));
                for (uint32_t s = 0; s < S; ++s) {
                    double acc = static_cast<double>(pHpost[s]) * bv;
                    for (uint32_t j = 0; j < S; ++j) {
                        acc += static_cast<double>(pHres[s * S + j]) * S_init[(static_cast<size_t>(m) * S + j) * H + h];
                    }
                    post_ref[(static_cast<size_t>(m) * S + s) * H + h] = acc;
                }
            }
        }

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at("hc_4stream_post_bf16")];
        [ctx.arg_table setAddress:bufStreams.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufBranch.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufHres.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufHpost.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufStreamsOut.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] hc_4stream_post_bf16: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        const std::string post_lbl = "hc_4stream_post_bf16(M=" + std::to_string(M) + ",H=" + std::to_string(H) +
                                     (in_place_post ? ",inplace" : "") + ")";
        bool ok_post = check_bf16_vs_f64(post_lbl, static_cast<const uint16_t*>(bufStreamsOut.contents),
                                         post_ref.data(), M * S, H, stream_stride, 1e-2, 3e-3, stats);
        return ok_pre && ok_post;
    }
}

// ===========================================================================
// 4. PLE Gather Gate (BF16 + MXFP4 zero-LUT)
// ===========================================================================

inline bool test_ple_gather(Metal4Context& ctx,
                            const std::map<std::string, id<MTLComputePipelineState>>& psos,
                            bool is_mxfp4,
                            uint32_t M,
                            uint32_t H,
                            uint32_t V,
                            float scale,
                            uint32_t add_to_out,
                            GateStatsView stats) {
    @autoreleasepool {
        Rng rng(45001ull + (is_mxfp4 ? 701 : 0) + M * 31 + H * 17 + V * 3 + add_to_out);
        const uint32_t table_stride = is_mxfp4 ? grain_s_elems_4bit(H) : (H + 3u);
        const uint32_t scale_stride = is_mxfp4 ? grain_scale_stride_ue8m0(table_stride) : 0u;
        const uint32_t out_stride = H + 5u;
        const uint32_t K_pack = is_mxfp4 ? grain_align_up_u32(H, 32u) : H;

        id<MTLBuffer> bufIds = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(int32_t));
        id<MTLBuffer> bufTable = is_mxfp4
            ? ctx.alloc_buffer(static_cast<size_t>(V) * (table_stride / 2u))
            : ctx.alloc_buffer(static_cast<size_t>(V) * table_stride * sizeof(uint16_t));
        id<MTLBuffer> bufScales = is_mxfp4
            ? ctx.alloc_buffer(static_cast<size_t>(V) * scale_stride)
            : ctx.alloc_buffer(64);
        id<MTLBuffer> bufOut = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPleGatherParams));
        ctx.commit_residency();

        auto* pIds = static_cast<int32_t*>(bufIds.contents);
        for (uint32_t m = 0; m < M; ++m) {
            if (m == M - 1 && M >= 3) pIds[m] = -1; // negative OOB -> 0
            else if (m == M - 2 && M >= 4) pIds[m] = static_cast<int32_t>(V + 3u); // >= vocab_size -> 0
            else pIds[m] = rng.uniform_int(0, static_cast<int32_t>(V - 1u));
        }

        std::vector<double> table_ref(static_cast<size_t>(V) * H, 0.0);
        if (is_mxfp4) {
            std::vector<float> raw(static_cast<size_t>(V) * K_pack, 0.0f);
            for (uint32_t r = 0; r < V; ++r) {
                for (uint32_t h = 0; h < H; ++h) {
                    raw[static_cast<size_t>(r) * K_pack + h] = 2.0f * rng.uniform_pm1();
                }
            }
            std::vector<double> dec_full;
            pack_mxfp4_matrix(raw.data(), V, K_pack,
                              static_cast<uint8_t*>(bufTable.contents),
                              static_cast<uint8_t*>(bufScales.contents),
                              &dec_full);
            for (uint32_t r = 0; r < V; ++r) {
                for (uint32_t h = 0; h < H; ++h) {
                    table_ref[static_cast<size_t>(r) * H + h] = dec_full[static_cast<size_t>(r) * K_pack + h];
                }
            }
        } else {
            auto* pT = static_cast<uint16_t*>(bufTable.contents);
            for (uint32_t r = 0; r < V; ++r) {
                for (uint32_t h = 0; h < H; ++h) {
                    const uint16_t b = float_to_bf16(2.0f * rng.uniform_pm1());
                    pT[static_cast<size_t>(r) * table_stride + h] = b;
                    table_ref[static_cast<size_t>(r) * H + h] = static_cast<double>(bf16_to_float(b));
                }
            }
        }

        poison_bytes(bufOut.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        std::vector<double> out_init(static_cast<size_t>(M) * H, 0.0);
        if (add_to_out != 0u) {
            auto* pO = static_cast<uint16_t*>(bufOut.contents);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t h = 0; h < H; ++h) {
                    const uint16_t b = float_to_bf16(rng.uniform_pm1());
                    pO[static_cast<size_t>(m) * out_stride + h] = b;
                    out_init[static_cast<size_t>(m) * H + h] = static_cast<double>(bf16_to_float(b));
                }
            }
        }

        GrainPleGatherParams params{M, H, V, table_stride, scale_stride, out_stride, scale, add_to_out};
        std::memcpy(bufP.contents, &params, sizeof(params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:psos.at(is_mxfp4 ? "ple_gather_mxfp4" : "ple_gather_bf16")];
        if (is_mxfp4) {
            [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufTable.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufScales.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:3];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
        } else {
            [ctx.arg_table setAddress:bufIds.gpuAddress atIndex:0];
            [ctx.arg_table setAddress:bufTable.gpuAddress atIndex:1];
            [ctx.arg_table setAddress:bufOut.gpuAddress atIndex:2];
            [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        }
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] ple_gather: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        std::vector<double> out_ref(static_cast<size_t>(M) * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            const int32_t tok = pIds[m];
            for (uint32_t h = 0; h < H; ++h) {
                double g = 0.0;
                if (tok >= 0 && static_cast<uint32_t>(tok) < V) {
                    g = table_ref[static_cast<size_t>(tok) * H + h] * static_cast<double>(scale);
                }
                out_ref[static_cast<size_t>(m) * H + h] = (add_to_out != 0u) ? (out_init[static_cast<size_t>(m) * H + h] + g) : g;
            }
        }
        const std::string lbl = std::string(is_mxfp4 ? "ple_gather_mxfp4" : "ple_gather_bf16") +
                                "(M=" + std::to_string(M) + ",H=" + std::to_string(H) +
                                ",add=" + std::to_string(add_to_out) + ")";
        return check_bf16_vs_f64(lbl, static_cast<const uint16_t*>(bufOut.contents),
                                 out_ref.data(), M, H, out_stride, 1e-2, 3e-3, stats);
    }
}

// ===========================================================================
// 5. jmni-cortex / WARMIND DUO Subspace Steering Sidecar Gate
//    - Bit-exact s == 0.0 uint16 identity copy (`max_abs_delta == 0.0`!)
//    - Uncapped scalar strength = 4.6f overshoot (`orth4c` Qwen4 qwen_rank2)
//    - deepseek_rank1 row_gain post-multiply
//    - Hyperflare schema-v2 rank-3 oblique `read_basis` + per_rank_strength
//    - Fused `subspace_steer_residual_rmsnorm_bf16` vs unfused + FP64 reference!
// ===========================================================================

inline void orthonormalize_basis(std::vector<float>& B, uint32_t rank, uint32_t D) {
    for (uint32_t r = 0; r < rank; ++r) {
        float* vr = B.data() + static_cast<size_t>(r) * D;
        for (uint32_t p = 0; p < r; ++p) {
            const float* vp = B.data() + static_cast<size_t>(p) * D;
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(vr[d]) * static_cast<double>(vp[d]);
            for (uint32_t d = 0; d < D; ++d) vr[d] = static_cast<float>(static_cast<double>(vr[d]) - dot * static_cast<double>(vp[d]));
        }
        double n2 = 0.0;
        for (uint32_t d = 0; d < D; ++d) n2 += static_cast<double>(vr[d]) * static_cast<double>(vr[d]);
        const double inv = (n2 > 0.0) ? (1.0 / std::sqrt(n2)) : 0.0;
        for (uint32_t d = 0; d < D; ++d) vr[d] = static_cast<float>(static_cast<double>(vr[d]) * inv);
    }
}

inline bool test_subspace_steer(Metal4Context& ctx,
                                const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                uint32_t M,
                                uint32_t H,
                                uint32_t D_read,
                                uint32_t rank,
                                uint32_t has_read_basis,
                                uint32_t has_row_gain,
                                uint32_t per_rank_strength,
                                const std::vector<float>& strengths,
                                const std::vector<float>& lane_scales,
                                uint32_t stride_pad,
                                GateStatsView stats) {
    @autoreleasepool {
        Rng rng(46001ull + M * 41 + H * 19 + D_read * 11 + rank * 7 + has_read_basis * 3 + has_row_gain * 5 + stride_pad);
        const uint32_t in_stride = H + stride_pad;
        const uint32_t out_stride = H + stride_pad;
        const uint32_t read_stride = D_read + stride_pad;
        const uint32_t res_stride = H + stride_pad;
        const float rms_eps = 1e-6f;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * in_stride * sizeof(uint16_t));
        id<MTLBuffer> bufRead = ctx.alloc_buffer(std::max<size_t>(1, static_cast<size_t>(M) * read_stride) * sizeof(uint16_t));
        id<MTLBuffer> bufBasis = ctx.alloc_buffer(static_cast<size_t>(std::max(1u, rank)) * H * sizeof(float));
        id<MTLBuffer> bufReadBasis = ctx.alloc_buffer(static_cast<size_t>(std::max(1u, rank)) * std::max(1u, D_read) * sizeof(float));
        id<MTLBuffer> bufStrength = ctx.alloc_buffer(std::max<size_t>(1, strengths.size()) * sizeof(float));
        id<MTLBuffer> bufGain = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(uint16_t));
        id<MTLBuffer> bufScales = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        // Buffers for fused vs unfused equivalence test!
        id<MTLBuffer> bufResFused = ctx.alloc_buffer(static_cast<size_t>(M) * res_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufResUnfused = ctx.alloc_buffer(static_cast<size_t>(M) * res_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufNormW = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufNormFused = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufNormUnfused = ctx.alloc_buffer(static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainSubspaceSteerParams));
        id<MTLBuffer> bufRmsP = ctx.alloc_buffer(sizeof(GrainRmsNormParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        auto* pRead = static_cast<uint16_t*>(bufRead.contents);
        auto* pGain = static_cast<uint16_t*>(bufGain.contents);
        auto* pNormW = static_cast<float*>(bufNormW.contents);
        auto* pResFused = static_cast<uint16_t*>(bufResFused.contents);
        auto* pResUnfused = static_cast<uint16_t*>(bufResUnfused.contents);

        poison_bytes(bufY.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufResFused.contents, static_cast<size_t>(M) * res_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufResUnfused.contents, static_cast<size_t>(M) * res_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufNormFused.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);
        poison_bytes(bufNormUnfused.contents, static_cast<size_t>(M) * out_stride * sizeof(uint16_t) + kGuardBytes);

        std::vector<double> res_init(static_cast<size_t>(M) * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                uint16_t xb = float_to_bf16(2.0f * rng.uniform_pm1());
                // Inject -0.0 and tiny subnormal bit patterns on s==0 rows to prove raw uint16 copy!
                if (lane_scales[m] == 0.0f && h == 0u) xb = 0x8000u; // -0.0f
                if (lane_scales[m] == 0.0f && h == 1u) xb = 0x0001u; // smallest BF16 subnormal
                pX[static_cast<size_t>(m) * in_stride + h] = xb;

                const uint16_t rb = float_to_bf16(rng.uniform_pm1());
                pResFused[static_cast<size_t>(m) * res_stride + h] = rb;
                pResUnfused[static_cast<size_t>(m) * res_stride + h] = rb;
                res_init[static_cast<size_t>(m) * H + h] = static_cast<double>(bf16_to_float(rb));
            }
            for (uint32_t d = 0; d < D_read; ++d) {
                pRead[static_cast<size_t>(m) * read_stride + d] = float_to_bf16(2.0f * rng.uniform_pm1());
            }
        }

        std::vector<float> B_host(static_cast<size_t>(rank) * H);
        for (float& v : B_host) v = rng.uniform_pm1();
        orthonormalize_basis(B_host, rank, H);
        std::memcpy(bufBasis.contents, B_host.data(), B_host.size() * sizeof(float));

        std::vector<float> Br_host(static_cast<size_t>(rank) * D_read);
        for (float& v : Br_host) v = rng.uniform_pm1();
        orthonormalize_basis(Br_host, rank, D_read);
        std::memcpy(bufReadBasis.contents, Br_host.data(), Br_host.size() * sizeof(float));

        std::memcpy(bufStrength.contents, strengths.data(), strengths.size() * sizeof(float));
        std::memcpy(bufScales.contents, lane_scales.data(), M * sizeof(float));
        for (uint32_t h = 0; h < H; ++h) {
            pGain[h] = float_to_bf16(1.0f + 0.008f * rng.uniform_pm1()); // WARMIND [0.992, 1.008]
            pNormW[h] = 0.8f + 0.4f * std::fabs(rng.uniform_pm1());
        }

        GrainSubspaceSteerParams params{
            M, H, D_read, rank, in_stride, out_stride, read_stride,
            has_read_basis, has_row_gain, per_rank_strength, rms_eps, res_stride
        };
        GrainRmsNormParams rms_params{M, H, out_stride, out_stride, res_stride, rms_eps, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));
        std::memcpy(bufRmsP.contents, &rms_params, sizeof(rms_params));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

        // 1) Standalone subspace_steer_bf16
        [enc setComputePipelineState:psos.at("subspace_steer_bf16")];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufRead.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBasis.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufReadBasis.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufStrength.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGain.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufScales.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // 2) Unfused residual_rmsnorm_bf16 over bufY -> (bufResUnfused, bufNormUnfused)
        [enc setComputePipelineState:psos.at("residual_rmsnorm_bf16")];
        [ctx.arg_table setAddress:bufResUnfused.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufY.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufNormW.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufNormUnfused.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufRmsP.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3) Fused subspace_steer_residual_rmsnorm_bf16 -> (bufResFused, bufNormFused)
        [enc setComputePipelineState:psos.at("subspace_steer_residual_rmsnorm_bf16")];
        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufRead.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufBasis.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufReadBasis.gpuAddress atIndex:3];
        [ctx.arg_table setAddress:bufStrength.gpuAddress atIndex:4];
        [ctx.arg_table setAddress:bufGain.gpuAddress atIndex:5];
        [ctx.arg_table setAddress:bufScales.gpuAddress atIndex:6];
        [ctx.arg_table setAddress:bufResFused.gpuAddress atIndex:7];
        [ctx.arg_table setAddress:bufNormW.gpuAddress atIndex:8];
        [ctx.arg_table setAddress:bufNormFused.gpuAddress atIndex:9];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:10];
        [enc setArgumentTable:ctx.arg_table];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];

        std::string err;
        if (!ctx.submit_and_wait(err)) {
            std::printf("[FAIL] subspace_steer: %s\n", err.c_str());
            ++stats.failed;
            return false;
        }

        const auto* gotY = static_cast<const uint16_t*>(bufY.contents);
        const auto* gotResFused = static_cast<const uint16_t*>(bufResFused.contents);
        const auto* gotResUnfused = static_cast<const uint16_t*>(bufResUnfused.contents);
        const auto* gotNormFused = static_cast<const uint16_t*>(bufNormFused.contents);
        const auto* gotNormUnfused = static_cast<const uint16_t*>(bufNormUnfused.contents);

        // CRITICAL CHECK A: Bit-exact uint16 identity copy when s == 0.0f!
        bool zero_exact_ok = true;
        for (uint32_t m = 0; m < M; ++m) {
            if (lane_scales[m] == 0.0f) {
                for (uint32_t h = 0; h < H; ++h) {
                    const uint16_t x_bits = pX[static_cast<size_t>(m) * in_stride + h];
                    const uint16_t y_bits = gotY[static_cast<size_t>(m) * out_stride + h];
                    if (x_bits != y_bits) {
                        std::printf("[FAIL] subspace_steer_bf16 s==0 NOT BIT-EXACT at m=%u,h=%u: x=0x%04x y=0x%04x\n",
                                    m, h, x_bits, y_bits);
                        zero_exact_ok = false;
                        break;
                    }
                    // Fused s==0 must ALSO be bit-exact identical to unfused residual_rmsnorm_bf16!
                    if (gotResFused[static_cast<size_t>(m) * res_stride + h] !=
                            gotResUnfused[static_cast<size_t>(m) * res_stride + h] ||
                        gotNormFused[static_cast<size_t>(m) * out_stride + h] !=
                            gotNormUnfused[static_cast<size_t>(m) * out_stride + h]) {
                        std::printf("[FAIL] subspace_steer_residual_rmsnorm s==0 != residual_rmsnorm at m=%u,h=%u!\n",
                                    m, h);
                        zero_exact_ok = false;
                        break;
                    }
                }
            }
            if (!zero_exact_ok) break;
        }
        if (zero_exact_ok) {
            ++stats.passed;
        } else {
            ++stats.failed;
        }

        // Exact FP64 reference for standalone y_out, fused residual, and fused norm_out
        std::vector<double> Y_ref(static_cast<size_t>(M) * H, 0.0);
        std::vector<double> Res_ref(static_cast<size_t>(M) * H, 0.0);
        std::vector<double> Norm_ref(static_cast<size_t>(M) * H, 0.0);

        for (uint32_t m = 0; m < M; ++m) {
            const double s = static_cast<double>(lane_scales[m]);
            double coeff[3] = {0.0, 0.0, 0.0};
            if (s != 0.0) {
                const uint32_t D = has_read_basis ? D_read : H;
                for (uint32_t r = 0; r < rank; ++r) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        const double rv = has_read_basis
                            ? static_cast<double>(bf16_to_float(pRead[static_cast<size_t>(m) * read_stride + d]))
                            : static_cast<double>(bf16_to_float(pX[static_cast<size_t>(m) * in_stride + d]));
                        const double bv = has_read_basis
                            ? static_cast<double>(Br_host[static_cast<size_t>(r) * D_read + d])
                            : static_cast<double>(B_host[static_cast<size_t>(r) * H + d]);
                        dot += rv * bv;
                    }
                    const double st = static_cast<double>(per_rank_strength ? strengths[r] : strengths[0]);
                    coeff[r] = s * st * dot;
                }
            }

            double sum_sq = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
                double y = static_cast<double>(bf16_to_float(pX[static_cast<size_t>(m) * in_stride + h]));
                if (s != 0.0) {
                    for (uint32_t r = 0; r < rank; ++r) {
                        y -= coeff[r] * static_cast<double>(B_host[static_cast<size_t>(r) * H + h]);
                    }
                    if (has_row_gain != 0u) {
                        const double g = static_cast<double>(bf16_to_float(pGain[h]));
                        y *= (1.0 + s * (g - 1.0));
                    }
                }
                Y_ref[static_cast<size_t>(m) * H + h] = y;
                const double rf = res_init[static_cast<size_t>(m) * H + h] + y;
                Res_ref[static_cast<size_t>(m) * H + h] = rf;
                sum_sq += rf * rf;
            }
            const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(rms_eps));
            for (uint32_t h = 0; h < H; ++h) {
                Norm_ref[static_cast<size_t>(m) * H + h] =
                    Res_ref[static_cast<size_t>(m) * H + h] * inv_rms * static_cast<double>(pNormW[h]);
            }
        }

        // Also build exact FP64 vector of unfused norm output to verify fused == unfused directly
        std::vector<double> Norm_unfused_f64(static_cast<size_t>(M) * H, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                Norm_unfused_f64[static_cast<size_t>(m) * H + h] =
                    static_cast<double>(bf16_to_float(gotNormUnfused[static_cast<size_t>(m) * out_stride + h]));
            }
        }

        const std::string tag = "(M=" + std::to_string(M) + ",H=" + std::to_string(H) +
                                ",r=" + std::to_string(rank) + ",rb=" + std::to_string(has_read_basis) +
                                ",rg=" + std::to_string(has_row_gain) + ",prs=" + std::to_string(per_rank_strength) +
                                ",pad=" + std::to_string(stride_pad) + ")";
        bool ok_y = check_bf16_vs_f64("subspace_steer_bf16" + tag, gotY, Y_ref.data(),
                                      M, H, out_stride, 1.5e-2, 4e-3, stats);
        bool ok_res = check_bf16_vs_f64("subspace_steer_fused_res_f64" + tag, gotResFused, Res_ref.data(),
                                        M, H, res_stride, 1.5e-2, 4e-3, stats);
        bool ok_norm = check_bf16_vs_f64("subspace_steer_fused_norm_f64" + tag, gotNormFused, Norm_ref.data(),
                                         M, H, out_stride, 2.0e-2, 5e-3, stats);
        bool ok_eq = check_bf16_vs_f64("subspace_steer_fused_vs_unfused" + tag, gotNormFused, Norm_unfused_f64.data(),
                                       M, H, out_stride, 2.5e-2, 4e-3, stats);
        return zero_exact_ok && ok_y && ok_res && ok_norm && ok_eq;
    }
}

// ===========================================================================
// Master Week 4 Hybrid + Sidecar Gate Runner
// ===========================================================================

inline void run_all_m2_w4_gates(Metal4Context& ctx,
                                const std::map<std::string, id<MTLComputePipelineState>>& psos,
                                GateStatsView stats) {
    std::printf("\n=== M2 Week 4 Hybrid (GDN/QSA/HC/PLE) & DUO Sidecar Kernel Gates ===\n");

    // 1. GDN FP32 recurrence (decode + prefill chunk + null-row-0 immutability + boundary dims)
    test_gdn_decode(ctx, psos, 1, 4, 128, 128, 0, false, stats);
    test_gdn_decode(ctx, psos, 4, 4, 128, 128, 64, true, stats);  // row 0 + negative + OOB slots!
    test_gdn_decode(ctx, psos, 3, 2, 63, 31, 16, true, stats);   // non-aligned boundary d_k/d_v
    test_gdn_decode(ctx, psos, 2, 2, 130, 33, 0, false, stats);  // 128 < d_k <= 256 boundary
    test_gdn_prefill_chunk(ctx, psos, 1, 4, 128, 128, 1, stats);
    test_gdn_prefill_chunk(ctx, psos, 33, 4, 128, 128, 2, stats);
    test_gdn_prefill_chunk(ctx, psos, 16, 2, 65, 33, 1, stats);
    test_gdn_prefill_chunk(ctx, psos, 8, 2, 128, 128, 0, stats); // null-row-0 prefill guard!

    // 2. QSA D=256 (and D=128) dense + sparse top-k + fused output gate (#206)
    for (int kv_mode : {0, 1, 2}) {
        test_qsa_attention(ctx, psos, kv_mode, false, 3, 16, 2, 256, 64, 0, 0, stats); // dense D=256
        test_qsa_attention(ctx, psos, kv_mode, false, 3, 16, 2, 256, 64, 3, 1, stats); // sparse top-k + gate D=256
        test_qsa_attention(ctx, psos, kv_mode, false, 2, 8, 2, 128, 32, 2, 1, stats);  // sparse top-k + gate D=128
    }
    for (int kv_mode : {0, 2}) {
        test_qsa_attention(ctx, psos, kv_mode, true, 3, 16, 2, 256, 64, 0, 1, stats);  // extend dense + gate D=256
        test_qsa_attention(ctx, psos, kv_mode, true, 3, 16, 2, 256, 64, 3, 1, stats);  // extend sparse + gate D=256
        test_qsa_attention(ctx, psos, kv_mode, true, 2, 8, 2, 128, 32, 2, 0, stats);   // extend sparse D=128
    }

    // 3. 4-Stream HC Mixer (pre + post + in-place + boundary H)
    test_hc_mixer(ctx, psos, 1, 2048, false, stats);
    test_hc_mixer(ctx, psos, 8, 2048, true, stats);
    test_hc_mixer(ctx, psos, 17, 255, false, stats);
    test_hc_mixer(ctx, psos, 17, 257, true, stats);

    // 4. PLE Gather (BF16 + MXFP4 zero-LUT, add_to_out=0/1, OOB tokens, K=2880 padded stride)
    test_ple_gather(ctx, psos, false, 1, 2048, 64, 1.0f, 0, stats);
    test_ple_gather(ctx, psos, false, 8, 257, 32, 1.35f, 1, stats);
    test_ple_gather(ctx, psos, true, 1, 2048, 64, 1.0f, 0, stats);
    test_ple_gather(ctx, psos, true, 8, 2048, 64, 0.75f, 1, stats);
    test_ple_gather(ctx, psos, true, 5, 2880, 32, 1.25f, 0, stats); // K=2880 -> table_stride=3072, scale_stride=96!
    test_ple_gather(ctx, psos, true, 5, 255, 32, 1.0f, 1, stats);   // odd H boundary

    // 5. jmni-cortex / WARMIND DUO Subspace Steering Sidecar (standalone + fused residual_rmsnorm)
    // (a) Qwen4-35B-A3B qwen_rank2 with UNCAPPED orth4c overshoot strength = 4.6f + mixed s=0.0/1.0 batch!
    test_subspace_steer(ctx, psos, 5, 2048, 2048, 2, 0, 0, 0, {4.6f}, {0.0f, 1.0f, 0.0f, 0.5f, 1.0f}, 0, stats);
    // (b) deepseek_rank1 (H=5120, rank=1, attn_row_gain post-multiply, strength=3.45f, mixed s=0.0/1.0)
    test_subspace_steer(ctx, psos, 4, 5120, 5120, 1, 0, 1, 0, {3.45f}, {0.0f, 1.0f, 0.25f, 0.0f}, 0, stats);
    // (c) deepseek_rank1 on fast-path H=2048 (register-resident path with row_gain=1)
    test_subspace_steer(ctx, psos, 3, 2048, 2048, 1, 0, 1, 0, {3.8f}, {0.0f, 1.0f, 0.75f}, 0, stats);
    // (d) Hyperflare schema-v2 rank-3 oblique (`has_read_basis=1`, `D_read != H`, `per_rank_strength=1`)
    test_subspace_steer(ctx, psos, 4, 2048, 1536, 3, 1, 0, 1, {1.8f, 3.2f, 4.6f}, {0.0f, 1.0f, 0.6f, 0.0f}, 0, stats);
    // (e) Boundary odd H & unaligned padded strides (`H=257`, `D_read=193`, `stride_pad=3`)
    test_subspace_steer(ctx, psos, 4, 257, 193, 2, 1, 1, 1, {2.5f, 4.6f}, {0.0f, 1.0f, 0.4f, 0.0f}, 3, stats);
    test_subspace_steer(ctx, psos, 3, 255, 255, 2, 0, 0, 0, {4.6f}, {0.0f, 1.0f, 0.0f}, 1, stats);
}

} // namespace grain::m2_w4_gate
