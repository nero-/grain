#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/hybrid_sidecar.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace grain;
using namespace grain::ref;

namespace {

constexpr double kM5ProUmaRooflineGbps = 297.9; // M0.1 measured 256 MiB UMA streaming read ceiling
constexpr uint32_t kQwen4SteeredLayers = 37u;   // Qwen4-35B-A3B WARMIND / jmni-cortex DUO steered layers
constexpr double kQwen4TokenBudgetUs = 12345.0; // ~81 tok/s C1 decode reference step budget (report.md §1.3)

struct BenchRow {
    std::string kind;
    std::string kernel;
    std::string detail;
    uint32_t M = 0;
    uint32_t H = 0;
    uint32_t seq_len = 0;
    uint32_t top_k_pages = 0;
    uint32_t layers = 1;
    double median_us = 0.0;
    double per_layer_us = 0.0;
    double eff_gbps = 0.0;
    double pct_uma_roofline = 0.0;
    uint64_t bytes_moved = 0;
};

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

struct W4Pipelines {
    std::map<std::string, id<MTLComputePipelineState>> psos;

    bool compile(Metal4Context& ctx, std::string& err) {
        auto add_list = [&](const char* file, const std::vector<std::string>& fns, uint32_t req_tg) -> bool {
            id<MTLLibrary> lib = ctx.compile_file(file, err);
            if (!lib) return false;
            for (const auto& fn : fns) {
                id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, req_tg, err);
                if (!pso) return false;
                psos[fn] = pso;
            }
            return true;
        };

        if (!add_list("kernels/norm_rope/residual_rmsnorm.metal", {"residual_rmsnorm_bf16"}, 256u)) return false;
        if (!add_list("kernels/sidecar/subspace_steer.metal",
                      {"subspace_steer_bf16", "subspace_steer_residual_rmsnorm_bf16"}, 256u)) return false;
        if (!add_list("kernels/hybrid/gdn_recurrence.metal",
                      {"gdn_decode_step_fp32", "gdn_prefill_chunk_fp32"}, 128u)) return false;
        if (!add_list("kernels/hybrid/qsa_attention.metal",
                      {"qsa_decode_bf16_d256", "qsa_decode_4o6_d256"}, 128u)) return false;
        if (!add_list("kernels/hybrid/hc_mixer.metal",
                      {"hc_4stream_pre_bf16", "hc_4stream_post_bf16"}, 256u)) return false;
        if (!add_list("kernels/hybrid/ple_gather.metal",
                      {"ple_gather_bf16", "ple_gather_mxfp4"}, 256u)) return false;
        return true;
    }
};

template <typename EncodeFn>
bool measure_gpu_us(Metal4Context& ctx,
                    uint32_t warmup,
                    uint32_t iters,
                    EncodeFn&& encode,
                    double& out_median_us,
                    std::string& err) {
    @autoreleasepool {
        auto run_once = [&](bool record_ts) -> bool {
            if (record_ts) {
                [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
            }
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:0];
            }
            encode(enc);
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:1];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            return ctx.submit_and_wait(err);
        };

        for (uint32_t w = 0; w < warmup; ++w) {
            if (!run_once(false)) return false;
        }
        std::vector<double> us;
        us.reserve(iters);
        for (uint32_t it = 0; it < iters; ++it) {
            if (!run_once(true)) return false;
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) {
                err = "Invalid counter heap timestamps";
                return false;
            }
            us.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]) * 1e3);
        }
        out_median_us = median_val(us);
        return true;
    }
}

bool bench_sidecar_duo(Metal4Context& ctx,
                       W4Pipelines& pipes,
                       uint32_t M,
                       uint32_t H,
                       uint32_t layers,
                       uint32_t warmup,
                       uint32_t iters,
                       std::vector<BenchRow>& rows,
                       std::string& err) {
    @autoreleasepool {
        Rng rng(47001ull + M * 31 + H);
        const uint32_t rank = 2u;

        id<MTLBuffer> bufX = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufRes = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufNormOut = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
        id<MTLBuffer> bufNormW = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
        id<MTLBuffer> bufBasis = ctx.alloc_buffer(static_cast<size_t>(layers) * rank * H * sizeof(float));
        id<MTLBuffer> bufStrength = ctx.alloc_buffer(sizeof(float));
        id<MTLBuffer> bufGain = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(uint16_t));
        id<MTLBuffer> bufScales0 = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufScales1 = ctx.alloc_buffer(static_cast<size_t>(M) * sizeof(float));
        id<MTLBuffer> bufRmsP = ctx.alloc_buffer(sizeof(GrainRmsNormParams));
        id<MTLBuffer> bufSteerP = ctx.alloc_buffer(sizeof(GrainSubspaceSteerParams));
        ctx.commit_residency();

        auto* pX = static_cast<uint16_t*>(bufX.contents);
        auto* pRes = static_cast<uint16_t*>(bufRes.contents);
        auto* pW = static_cast<float*>(bufNormW.contents);
        auto* pB = static_cast<float*>(bufBasis.contents);
        for (size_t i = 0; i < static_cast<size_t>(M) * H; ++i) {
            pX[i] = float_to_bf16(0.5f * rng.uniform_pm1());
            pRes[i] = float_to_bf16(0.5f * rng.uniform_pm1());
        }
        for (uint32_t h = 0; h < H; ++h) pW[h] = 1.0f;
        for (size_t i = 0; i < static_cast<size_t>(layers) * rank * H; ++i) {
            pB[i] = rng.uniform_pm1() / std::sqrt(static_cast<float>(H));
        }
        *static_cast<float*>(bufStrength.contents) = 3.906f; // WARMIND Qwen4 peak strength
        std::fill(static_cast<float*>(bufScales0.contents), static_cast<float*>(bufScales0.contents) + M, 0.0f);
        std::fill(static_cast<float*>(bufScales1.contents), static_cast<float*>(bufScales1.contents) + M, 1.0f);

        GrainRmsNormParams rms_p{M, H, H, H, H, 1e-6f, 0u, 0u};
        GrainSubspaceSteerParams steer_p{M, H, H, rank, H, H, H, 0u, 0u, 0u, 1e-6f, H};
        std::memcpy(bufRmsP.contents, &rms_p, sizeof(rms_p));
        std::memcpy(bufSteerP.contents, &steer_p, sizeof(steer_p));

        const uint64_t layer_basis_bytes = static_cast<uint64_t>(rank) * H * sizeof(float);

        // 1) Baseline: 37x residual_rmsnorm_bf16 (no steering)
        double base_us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pipes.psos["residual_rmsnorm_bf16"]];
                [ctx.arg_table setAddress:bufRes.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufX.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufNormW.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bufNormOut.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bufRmsP.gpuAddress atIndex:4];
                [enc setArgumentTable:ctx.arg_table];
                for (uint32_t l = 0; l < layers; ++l) {
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }, base_us, err)) {
            return false;
        }
        const uint64_t rms_bytes = static_cast<uint64_t>(layers) *
            (static_cast<uint64_t>(M) * H * 2ull * 4ull + static_cast<uint64_t>(H) * 4ull);
        rows.push_back({
            "sidecar_baseline", "residual_rmsnorm_bf16", "37L_no_steering",
            M, H, 0, 0, layers, base_us, base_us / layers,
            (rms_bytes / (base_us * 1e-6)) / 1e9, 0.0, rms_bytes
        });

        // 2) Standalone 37x subspace_steer_bf16 (s = 1.0)
        double steer_only_us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pipes.psos["subspace_steer_bf16"]];
                for (uint32_t l = 0; l < layers; ++l) {
                    [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bufX.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bufBasis.gpuAddress + l * layer_basis_bytes atIndex:2];
                    [ctx.arg_table setAddress:bufBasis.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bufStrength.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bufGain.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bufScales1.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bufY.gpuAddress atIndex:7];
                    [ctx.arg_table setAddress:bufSteerP.gpuAddress atIndex:8];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }, steer_only_us, err)) {
            return false;
        }
        const uint64_t steer_bytes = static_cast<uint64_t>(layers) *
            (static_cast<uint64_t>(M) * H * 2ull * 2ull + layer_basis_bytes);
        rows.push_back({
            "sidecar_standalone", "subspace_steer_bf16", "37L_qwen_rank2_s1",
            M, H, 0, 0, layers, steer_only_us, steer_only_us / layers,
            (steer_bytes / (steer_only_us * 1e-6)) / 1e9, 0.0, steer_bytes
        });

        // 3) Unfused: 37x (subspace_steer_bf16 + barrier + residual_rmsnorm_bf16) (s = 1.0)
        double unfused_us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                for (uint32_t l = 0; l < layers; ++l) {
                    [enc setComputePipelineState:pipes.psos["subspace_steer_bf16"]];
                    [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bufX.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bufBasis.gpuAddress + l * layer_basis_bytes atIndex:2];
                    [ctx.arg_table setAddress:bufBasis.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bufStrength.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bufGain.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bufScales1.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bufY.gpuAddress atIndex:7];
                    [ctx.arg_table setAddress:bufSteerP.gpuAddress atIndex:8];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                    [enc setComputePipelineState:pipes.psos["residual_rmsnorm_bf16"]];
                    [ctx.arg_table setAddress:bufRes.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bufY.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bufNormW.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bufNormOut.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bufRmsP.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }, unfused_us, err)) {
            return false;
        }
        rows.push_back({
            "sidecar_unfused", "subspace_steer+residual_rmsnorm", "37L_qwen_rank2_s1",
            M, H, 0, 0, layers, unfused_us, unfused_us / layers,
            ((rms_bytes + steer_bytes) / (unfused_us * 1e-6)) / 1e9, 0.0, rms_bytes + steer_bytes
        });

        // 4) Fused: 37x subspace_steer_residual_rmsnorm_bf16 (s = 0.0 and s = 1.0)
        for (int s_mode : {0, 1}) {
            id<MTLBuffer> sc_buf = (s_mode == 0) ? bufScales0 : bufScales1;
            double fused_us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["subspace_steer_residual_rmsnorm_bf16"]];
                    for (uint32_t l = 0; l < layers; ++l) {
                        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bufX.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bufBasis.gpuAddress + l * layer_basis_bytes atIndex:2];
                        [ctx.arg_table setAddress:bufBasis.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bufStrength.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bufGain.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:sc_buf.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bufRes.gpuAddress atIndex:7];
                        [ctx.arg_table setAddress:bufNormW.gpuAddress atIndex:8];
                        [ctx.arg_table setAddress:bufNormOut.gpuAddress atIndex:9];
                        [ctx.arg_table setAddress:bufSteerP.gpuAddress atIndex:10];
                        [enc setArgumentTable:ctx.arg_table];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }, fused_us, err)) {
                return false;
            }
            const uint64_t fused_bytes = rms_bytes + (s_mode ? static_cast<uint64_t>(layers) * layer_basis_bytes : 0ull);
            rows.push_back({
                s_mode ? "sidecar_fused_s1" : "sidecar_fused_s0",
                "subspace_steer_residual_rmsnorm_bf16",
                s_mode ? "37L_qwen_rank2_s1" : "37L_qwen_rank2_s0",
                M, H, 0, 0, layers, fused_us, fused_us / layers,
                (fused_bytes / (fused_us * 1e-6)) / 1e9, 0.0, fused_bytes
            });
        }
        return true;
    }
}

bool bench_gdn(Metal4Context& ctx,
               W4Pipelines& pipes,
               uint32_t B,
               uint32_t H_gdn,
               uint32_t d_k,
               uint32_t d_v,
               uint32_t warmup,
               uint32_t iters,
               std::vector<BenchRow>& rows,
               std::string& err) {
    @autoreleasepool {
        Rng rng(48001ull + B * 17 + H_gdn);
        const uint32_t qkv_stride = H_gdn * d_k;
        const uint32_t out_stride = H_gdn * d_v;
        const uint32_t state_row_stride = H_gdn * d_v * d_k;
        const uint32_t num_state_rows = B + 1u;

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(static_cast<size_t>(B) * qkv_stride * sizeof(uint16_t));
        id<MTLBuffer> bufV = ctx.alloc_buffer(static_cast<size_t>(B) * out_stride * sizeof(uint16_t));
        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(B) * H_gdn * sizeof(float));
        id<MTLBuffer> bufBeta = ctx.alloc_buffer(static_cast<size_t>(B) * H_gdn * sizeof(float));
        id<MTLBuffer> bufSlots = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufState = ctx.alloc_buffer(static_cast<size_t>(num_state_rows) * state_row_stride * sizeof(float));
        id<MTLBuffer> bufY = ctx.alloc_buffer(static_cast<size_t>(B) * out_stride * sizeof(uint16_t));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGdnStepParams));
        ctx.commit_residency();

        std::memset(bufState.contents, 0, static_cast<size_t>(num_state_rows) * state_row_stride * sizeof(float));
        auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
        for (uint32_t b = 0; b < B; ++b) pSlots[b] = static_cast<int32_t>(b + 1u);
        auto* pA = static_cast<float*>(bufA.contents);
        auto* pBeta = static_cast<float*>(bufBeta.contents);
        for (size_t i = 0; i < static_cast<size_t>(B) * H_gdn; ++i) {
            pA[i] = 0.95f;
            pBeta[i] = 0.1f;
        }
        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pK = static_cast<uint16_t*>(bufK.contents);
        auto* pV = static_cast<uint16_t*>(bufV.contents);
        for (size_t i = 0; i < static_cast<size_t>(B) * qkv_stride; ++i) {
            pQ[i] = float_to_bf16(0.1f * rng.uniform_pm1());
            pK[i] = float_to_bf16(0.1f * rng.uniform_pm1());
        }
        for (size_t i = 0; i < static_cast<size_t>(B) * out_stride; ++i) {
            pV[i] = float_to_bf16(0.1f * rng.uniform_pm1());
        }

        GrainGdnStepParams params{B, H_gdn, d_k, d_v, qkv_stride, out_stride, state_row_stride, 0u, num_state_rows, 0u, 0u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        double us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pipes.psos["gdn_decode_step_fp32"]];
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
            }, us, err)) {
            return false;
        }
        // Traffic: read S + write S (FP32) + Q/K/V/Y (BF16)
        const uint64_t bytes = static_cast<uint64_t>(B) *
            (2ull * static_cast<uint64_t>(state_row_stride) * 4ull +
             static_cast<uint64_t>(H_gdn) * (2ull * d_k + 2ull * d_v) * 2ull);
        const double gbps = (bytes / (us * 1e-6)) / 1e9;
        rows.push_back({
            "gdn_decode", "gdn_decode_step_fp32",
            "H" + std::to_string(H_gdn) + "_dk" + std::to_string(d_k) + "_dv" + std::to_string(d_v),
            B, H_gdn * d_v, 0, 0, 1, us, us, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes
        });
        return true;
    }
}

bool bench_qsa_decode(Metal4Context& ctx,
                      W4Pipelines& pipes,
                      uint32_t B,
                      uint32_t seq_len,
                      uint32_t top_k_pages,
                      uint32_t warmup,
                      uint32_t iters,
                      std::vector<BenchRow>& rows,
                      std::string& err) {
    @autoreleasepool {
        Rng rng(49001ull + B * 37 + seq_len + top_k_pages * 13);
        const uint32_t H_q = 16u;
        const uint32_t H_kv = 2u;
        const uint32_t D = 256u;
        const uint32_t pt = 64u;
        const uint32_t pages_per_seq = grain_div_ceil_u32(seq_len, pt);
        const uint32_t num_pages = B * pages_per_seq;
        const uint32_t q_stride = H_q * D;
        const uint32_t o_stride = H_q * D;
        const size_t head_bytes = grain_4o6kv_head_bytes(D); // 144 B
        const size_t kv_bytes = static_cast<size_t>(num_pages) * pt * H_kv * head_bytes;

        id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(B) * q_stride * sizeof(uint16_t));
        id<MTLBuffer> bufK = ctx.alloc_buffer(kv_bytes);
        id<MTLBuffer> bufV = ctx.alloc_buffer(kv_bytes);
        id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(B) * pages_per_seq * sizeof(int32_t));
        id<MTLBuffer> bufSel = ctx.alloc_buffer(std::max<size_t>(1, static_cast<size_t>(B) * std::max(1u, top_k_pages)) * sizeof(int32_t));
        id<MTLBuffer> bufLens = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bufGate = ctx.alloc_buffer(static_cast<size_t>(B) * o_stride * sizeof(uint16_t));
        id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(B) * o_stride * sizeof(uint16_t));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainQsaAttnParams));
        ctx.commit_residency();

        std::memset(bufK.contents, 0x22, kv_bytes);
        std::memset(bufV.contents, 0x33, kv_bytes);
        auto* pQ = static_cast<uint16_t*>(bufQ.contents);
        auto* pG = static_cast<uint16_t*>(bufGate.contents);
        for (size_t i = 0; i < static_cast<size_t>(B) * q_stride; ++i) {
            pQ[i] = float_to_bf16(0.1f * rng.uniform_pm1());
            pG[i] = float_to_bf16(rng.uniform_pm1());
        }
        auto* pBT = static_cast<int32_t*>(bufBT.contents);
        auto* pLens = static_cast<int32_t*>(bufLens.contents);
        auto* pSel = static_cast<int32_t*>(bufSel.contents);
        for (uint32_t b = 0; b < B; ++b) {
            pLens[b] = static_cast<int32_t>(seq_len);
            for (uint32_t p = 0; p < pages_per_seq; ++p) {
                pBT[static_cast<size_t>(b) * pages_per_seq + p] = static_cast<int32_t>(b * pages_per_seq + p);
            }
            for (uint32_t k = 0; k < top_k_pages; ++k) {
                pSel[static_cast<size_t>(b) * top_k_pages + k] = static_cast<int32_t>(k % pages_per_seq);
            }
        }

        GrainQsaAttnParams params{
            B, B, H_q, H_kv, D, q_stride, o_stride, pt, pages_per_seq, num_pages,
            top_k_pages, 1u, 1.0f / std::sqrt(static_cast<float>(D)), 1.0f, 1.0f, 0u
        };
        std::memcpy(bufP.contents, &params, sizeof(params));

        double us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pipes.psos["qsa_decode_4o6_d256"]];
                [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bufSel.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bufLens.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bufGate.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bufO.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:8];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(H_q, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }, us, err)) {
            return false;
        }

        const uint64_t attended_toks = (top_k_pages > 0u)
            ? std::min<uint64_t>(seq_len, static_cast<uint64_t>(top_k_pages) * pt)
            : static_cast<uint64_t>(seq_len);
        // Unique KV bytes read from DRAM (K + V across H_kv heads) + Q + gate + O
        const uint64_t bytes = static_cast<uint64_t>(B) *
            (2ull * attended_toks * H_kv * head_bytes + 3ull * H_q * D * 2ull);
        const double gbps = (bytes / (us * 1e-6)) / 1e9;
        rows.push_back({
            "qsa_decode_4o6", "qsa_decode_4o6_d256",
            (top_k_pages > 0u ? "sparse_topk" + std::to_string(top_k_pages) : "dense") + "_gate1",
            B, H_q * D, seq_len, top_k_pages, 1, us, us, gbps,
            (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes
        });
        return true;
    }
}

std::string build_json(const DeviceSummary& info,
                       bool full_mode,
                       uint32_t warmup,
                       uint32_t iters,
                       const std::vector<BenchRow>& rows) {
    double base_37l_us = 0.0;
    double unfused_37l_us = 0.0;
    double fused_s0_37l_us = 0.0;
    double fused_s1_37l_us = 0.0;
    double peak_gdn_gbps = 0.0;
    double peak_qsa_4o6_gbps = 0.0;

    for (const auto& r : rows) {
        if (r.M == 1 && r.H == 2048) {
            if (r.kind == "sidecar_baseline") base_37l_us = r.median_us;
            else if (r.kind == "sidecar_unfused") unfused_37l_us = r.median_us;
            else if (r.kind == "sidecar_fused_s0") fused_s0_37l_us = r.median_us;
            else if (r.kind == "sidecar_fused_s1") fused_s1_37l_us = r.median_us;
        }
        if (r.kind == "gdn_decode") peak_gdn_gbps = std::max(peak_gdn_gbps, r.eff_gbps);
        if (r.kind == "qsa_decode_4o6") peak_qsa_4o6_gbps = std::max(peak_qsa_4o6_gbps, r.eff_gbps);
    }

    const double unfused_delta_us = unfused_37l_us - base_37l_us;
    const double fused_s1_delta_us = fused_s1_37l_us - base_37l_us;
    const double fused_s0_delta_us = fused_s0_37l_us - base_37l_us;
    const double fused_pct_decode = (fused_s1_delta_us / kQwen4TokenBudgetUs) * 100.0;

    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n";
    os << "  \"benchmark\": \"w4_hybrid_sidecar_bench\",\n";
    os << "  \"mode\": \"" << (full_mode ? "full" : "quick") << "\",\n";
    os << "  \"device\": {\n";
    os << "    \"name\": \"" << info.name << "\",\n";
    os << "    \"supports_metal4\": " << (info.supports_metal4 ? "true" : "false") << ",\n";
    os << "    \"supports_apple10_nax\": " << (info.supports_apple10_nax ? "true" : "false") << ",\n";
    os << "    \"recommended_max_working_set_bytes\": " << info.recommended_max_working_set_bytes << ",\n";
    os << "    \"timestamp_frequency_hz\": " << info.timestamp_frequency_hz << "\n";
    os << "  },\n";
    os << "  \"warmup\": " << warmup << ",\n";
    os << "  \"iters\": " << iters << ",\n";
    os << "  \"uma_roofline_gbps\": " << kM5ProUmaRooflineGbps << ",\n";
    os << "  \"qwen4_duo_sidecar_summary\": {\n";
    os << "    \"layers\": " << kQwen4SteeredLayers << ",\n";
    os << "    \"hidden_size\": 2048,\n";
    os << "    \"baseline_37l_us\": " << base_37l_us << ",\n";
    os << "    \"unfused_s1_37l_us\": " << unfused_37l_us << ",\n";
    os << "    \"fused_s0_37l_us\": " << fused_s0_37l_us << ",\n";
    os << "    \"fused_s1_37l_us\": " << fused_s1_37l_us << ",\n";
    os << "    \"unfused_overhead_us\": " << unfused_delta_us << ",\n";
    os << "    \"fused_s0_overhead_us\": " << fused_s0_delta_us << ",\n";
    os << "    \"fused_s1_overhead_us\": " << fused_s1_delta_us << ",\n";
    os << "    \"fused_s1_pct_of_81toks_step\": " << fused_pct_decode << ",\n";
    os << "    \"target_pct\": 0.500,\n";
    os << "    \"under_0_5_pct_target\": " << (fused_pct_decode < 0.5 ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"summary_peaks\": {\n";
    os << "    \"gdn_decode_fp32_gbps\": " << peak_gdn_gbps << ",\n";
    os << "    \"qsa_decode_4o6_d256_gbps\": " << peak_qsa_4o6_gbps << "\n";
    os << "  },\n";
    os << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {"
           << "\"kind\":\"" << r.kind << "\","
           << "\"kernel\":\"" << r.kernel << "\","
           << "\"detail\":\"" << r.detail << "\","
           << "\"M\":" << r.M << ","
           << "\"H\":" << r.H << ","
           << "\"seq_len\":" << r.seq_len << ","
           << "\"top_k_pages\":" << r.top_k_pages << ","
           << "\"layers\":" << r.layers << ","
           << "\"median_us\":" << r.median_us << ","
           << "\"per_layer_us\":" << r.per_layer_us << ","
           << "\"eff_gbps\":" << r.eff_gbps << ","
           << "\"pct_uma_roofline\":" << r.pct_uma_roofline << ","
           << "\"bytes_moved\":" << r.bytes_moved
           << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return os.str();
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool full_mode = false;
        uint32_t warmup = 0;
        uint32_t iters = 0;
        std::string json_out;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--full") {
                full_mode = true;
            } else if (arg == "--quick") {
                full_mode = false;
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--iters" && i + 1 < argc) {
                iters = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--json-out" && i + 1 < argc) {
                json_out = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                std::fprintf(stderr,
                             "Usage: w4_hybrid_sidecar_bench [--quick|--full] [--warmup N] [--iters N] [--json-out path]\n");
                return 0;
            }
        }
        if (warmup == 0) warmup = full_mode ? 5u : 2u;
        if (iters == 0) iters = full_mode ? 20u : 5u;

        Metal4Context ctx;
        std::string err;
        if (!ctx.init(resolve_grain_root(argv[0]), 64, err)) {
            std::fprintf(stderr, "Metal4Context init failed: %s\n", err.c_str());
            return 1;
        }

        W4Pipelines pipes;
        if (!pipes.compile(ctx, err)) {
            std::fprintf(stderr, "Pipeline compile failed: %s\n", err.c_str());
            return 1;
        }

        std::vector<BenchRow> rows;

        // 1. Qwen4-35B-A3B 37-layer H=2048 DUO sidecar (unfused vs fused)
        if (!bench_sidecar_duo(ctx, pipes, 1u, 2048u, kQwen4SteeredLayers, warmup, iters, rows, err)) {
            std::fprintf(stderr, "Sidecar bench (M=1) failed: %s\n", err.c_str());
            return 1;
        }
        if (full_mode) {
            if (!bench_sidecar_duo(ctx, pipes, 4u, 2048u, kQwen4SteeredLayers, warmup, iters, rows, err)) {
                std::fprintf(stderr, "Sidecar bench (M=4) failed: %s\n", err.c_str());
                return 1;
            }
        }

        // 2. GDN FP32 decode step (H_gdn=16, d_k=128, d_v=128)
        if (!bench_gdn(ctx, pipes, 1u, 16u, 128u, 128u, warmup, iters, rows, err)) {
            std::fprintf(stderr, "GDN bench (B=1) failed: %s\n", err.c_str());
            return 1;
        }
        if (full_mode) {
            if (!bench_gdn(ctx, pipes, 4u, 16u, 128u, 128u, warmup, iters, rows, err)) {
                std::fprintf(stderr, "GDN bench (B=4) failed: %s\n", err.c_str());
                return 1;
            }
        }

        // 3. QSA D=256 4o6kv decode (dense & sparse top-k with fused output sigmoid gate)
        if (!bench_qsa_decode(ctx, pipes, 1u, 2048u, 0u, warmup, iters, rows, err) ||
            !bench_qsa_decode(ctx, pipes, 1u, 8192u, 32u, warmup, iters, rows, err)) {
            std::fprintf(stderr, "QSA bench (B=1) failed: %s\n", err.c_str());
            return 1;
        }
        if (full_mode) {
            if (!bench_qsa_decode(ctx, pipes, 4u, 8192u, 0u, warmup, iters, rows, err) ||
                !bench_qsa_decode(ctx, pipes, 4u, 8192u, 32u, warmup, iters, rows, err)) {
                std::fprintf(stderr, "QSA bench (B=4) failed: %s\n", err.c_str());
                return 1;
            }
        }

        const std::string json = build_json(ctx.info, full_mode, warmup, iters, rows);
        std::cout << json;
        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            if (!ofs) {
                std::fprintf(stderr, "Failed to open --json-out path: %s\n", json_out.c_str());
                return 1;
            }
            ofs << json;
        }
        return 0;
    }
}
