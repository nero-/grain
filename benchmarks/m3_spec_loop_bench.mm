#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/m3_spec_loop.h"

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

struct BenchRow {
    std::string kind;
    std::string kernel;
    std::string detail;
    uint32_t B = 0;
    uint32_t N = 0;
    uint32_t K = 0;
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

struct M3Pipelines {
    std::map<std::string, id<MTLComputePipelineState>> psos;

    bool compile(Metal4Context& ctx, std::string& err) {
        auto add_list = [&](const char* file, const std::vector<std::pair<std::string, uint32_t>>& fns) -> bool {
            id<MTLLibrary> lib = ctx.compile_file(file, err);
            if (!lib) return false;
            for (const auto& [fn, req_tg] : fns) {
                id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, req_tg, err);
                if (!pso) return false;
                psos[fn] = pso;
            }
            return true;
        };

        if (!add_list("kernels/loop/attn_res.metal", {{"attn_res_mix_bf16", 256u}})) return false;
        if (!add_list("kernels/loop/sconv.metal", {{"sconv_step_bf16", 256u}, {"sconv_prefill_bf16", 256u}})) return false;
        if (!add_list("kernels/loop/loop_controller.metal", {
            {"loop_controller_gate_bf16", 256u},
            {"qk_l2_clip_value_norm_bf16", 128u},
            {"logit_softcap_bf16_to_f32", 256u},
        })) return false;
        if (!add_list("kernels/moe/situ_moe.metal", {
            {"router_topk_bias_bf16", 128u},
            {"situ_activation_bf16", 256u},
            {"moe_nvfp4_w4a16_decode_bm1", 128u},
            {"moe_nvfp4_w4a16_prefill", 128u},
        })) return false;
        if (!add_list("kernels/spec/ring_verify.metal", {
            {"ring_verify_accept", 256u},
            {"ring_commit_advance", 32u},
            {"ring_rollback_discard", 32u},
        })) return false;
        if (!add_list("kernels/spec/dflash2_draft.metal", {
            {"dflash2_context_fuse_bf16", 256u},
            {"dflash2_embed_norm_mask_bf16", 256u},
            {"dflash2_shortlist_select_f32", 256u},
        })) return false;
        if (!add_list("kernels/spec/mtp_dspark.metal", {
            {"mtp_fuse_embed_hidden_bf16", 128u},
            {"dspark_markov_step_bf16", 256u},
        })) return false;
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
        // Batch 8 back-to-back dispatches per CB so Apple GPU stays at active
        // inference clock without P-state drop between 100 us synchronous waits.
        constexpr uint32_t kBatch = 8u;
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
            for (uint32_t b = 0; b < kBatch; ++b) {
                encode(enc);
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:1];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            return ctx.submit_and_wait(err);
        };

        // Ramp GPU out of idle low-power P-state before precise timing
        {
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            const uint32_t ramp = std::max(warmup * 4u, 8u);
            for (uint32_t w = 0; w < ramp; ++w) {
                encode(enc);
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            if (!ctx.submit_and_wait(err)) return false;
        }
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
            us.push_back((ctx.ticks_to_ms(ticks[1] - ticks[0]) * 1e3) / static_cast<double>(kBatch));
        }
        out_median_us = median_val(us);
        return true;
    }
}

bool bench_moe_nvfp4(Metal4Context& ctx,
                     M3Pipelines& pipes,
                     const std::string& detail,
                     uint32_t E,
                     uint32_t top_k,
                     uint32_t N,
                     uint32_t K,
                     uint32_t warmup,
                     uint32_t iters,
                     std::vector<BenchRow>& rows,
                     std::string& err) {
    @autoreleasepool {
        const uint32_t M = 1u;
        const uint32_t k_padded = grain_s_elems_4bit(K);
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
        std::fill(static_cast<float*>(bufGS.contents), static_cast<float*>(bufGS.contents) + E, 1.0f);
        std::memset(bufBias.contents, 0, static_cast<size_t>(E) * N * sizeof(uint16_t));
        auto* pEids = static_cast<int32_t*>(bufEids.contents);
        auto* pAmap = static_cast<int32_t*>(bufAmap.contents);
        for (uint32_t k = 0; k < top_k; ++k) {
            pEids[k] = static_cast<int32_t>((k * 5u + 1u) % E);
            pAmap[k] = 0;
        }
        GrainSituMoeParams params{M, N, K, E, top_k, 0u, 16u, k_padded, K, b_scale_stride, N, 0u, 0u, 0u, 1u, 0u};
        std::memcpy(bufP.contents, &params, sizeof(params));

        double med_us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pipes.psos["moe_nvfp4_w4a16_decode_bm1"]];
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
            }, med_us, err)) {
            return false;
        }

        const uint64_t bytes = static_cast<uint64_t>(top_k) * static_cast<uint64_t>(N) *
                               (static_cast<uint64_t>(K) / 2ull + static_cast<uint64_t>(K) / 16ull + 4ull) +
                               static_cast<uint64_t>(K) * 2ull;
        const double gbps = (static_cast<double>(bytes) / (med_us * 1e-6)) * 1e-9;
        rows.push_back({
            "moe_nvfp4_decode", "moe_nvfp4_w4a16_decode_bm1", detail,
            M, N, K, 1u, med_us, med_us, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes
        });
        return true;
    }
}

bool bench_loop_ops(Metal4Context& ctx,
                    M3Pipelines& pipes,
                    uint32_t H,
                    uint32_t layers,
                    uint32_t warmup,
                    uint32_t iters,
                    std::vector<BenchRow>& rows,
                    std::string& err) {
    @autoreleasepool {
        // 1) attn_res_mix_bf16 (M=1, H=2304, num_sources=12, batched over `layers` dispatches)
        {
            const uint32_t M = 1u, S = 12u;
            id<MTLBuffer> bSrc = ctx.alloc_buffer(static_cast<size_t>(S) * M * H * sizeof(uint16_t));
            id<MTLBuffer> bQ   = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
            id<MTLBuffer> bW   = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
            id<MTLBuffer> bO   = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
            id<MTLBuffer> bP   = ctx.alloc_buffer(sizeof(GrainAttnResParams));
            ctx.commit_residency();
            std::memset(bSrc.contents, 0x3C, static_cast<size_t>(S) * M * H * sizeof(uint16_t));
            std::memset(bQ.contents, 0x3C, static_cast<size_t>(M) * H * sizeof(uint16_t));
            std::fill(static_cast<float*>(bW.contents), static_cast<float*>(bW.contents) + H, 1.0f);
            GrainAttnResParams p{M, H, S, 1e-6f, H, H, H, 0u};
            std::memcpy(bP.contents, &p, sizeof(p));

            double us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["attn_res_mix_bf16"]];
                    [ctx.arg_table setAddress:bSrc.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bQ.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bW.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bO.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bP.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    for (uint32_t l = 0; l < layers; ++l) {
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }, us, err)) {
                return false;
            }
            const uint64_t bytes = static_cast<uint64_t>(layers) * (static_cast<uint64_t>(S + 2u) * H * 2ull + H * 4ull);
            const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
            rows.push_back({"loop_op", "attn_res_mix_bf16", "M=1,S=12", M, H, S, layers, us, us / layers, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        }

        // 2) sconv_step_bf16 (B=1, T=8 verify step, D=H, dynamic)
        {
            const uint32_t B = 1u, T = 8u, K = 4u, nslots = 4u;
            id<MTLBuffer> bX  = ctx.alloc_buffer(static_cast<size_t>(B) * T * H * sizeof(uint16_t));
            id<MTLBuffer> bSW = ctx.alloc_buffer(static_cast<size_t>(H) * K * sizeof(uint16_t));
            id<MTLBuffer> bDW = ctx.alloc_buffer(static_cast<size_t>(B) * T * H * K * sizeof(uint16_t));
            id<MTLBuffer> bSl = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
            id<MTLBuffer> bSt = ctx.alloc_buffer(static_cast<size_t>(nslots) * 3u * H * sizeof(uint16_t));
            id<MTLBuffer> bO  = ctx.alloc_buffer(static_cast<size_t>(B) * T * H * sizeof(uint16_t));
            id<MTLBuffer> bP  = ctx.alloc_buffer(sizeof(GrainSconvParams));
            ctx.commit_residency();
            std::memset(bX.contents, 0x3C, static_cast<size_t>(B) * T * H * sizeof(uint16_t));
            std::memset(bSW.contents, 0x3C, static_cast<size_t>(H) * K * sizeof(uint16_t));
            std::memset(bDW.contents, 0x3C, static_cast<size_t>(B) * T * H * K * sizeof(uint16_t));
            *static_cast<int32_t*>(bSl.contents) = 1;
            std::memset(bSt.contents, 0, static_cast<size_t>(nslots) * 3u * H * sizeof(uint16_t));
            GrainSconvParams p{B, T, H, K, 1u, 3u, 0u, nslots, H, H, 0u, 0u};
            std::memcpy(bP.contents, &p, sizeof(p));

            double us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["sconv_step_bf16"]];
                    [ctx.arg_table setAddress:bX.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bSW.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bDW.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bSl.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bSt.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bO.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bP.gpuAddress atIndex:6];
                    [enc setArgumentTable:ctx.arg_table];
                    for (uint32_t l = 0; l < layers; ++l) {
                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), B, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }, us, err)) {
                return false;
            }
            const uint64_t bytes = static_cast<uint64_t>(layers) * (static_cast<uint64_t>(T) * H * (2ull + 2ull + K * 2ull) + 6ull * H * 2ull);
            const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
            rows.push_back({"loop_op", "sconv_step_bf16", "B=1,T=8,dyn", B, H, K, layers, us, us / layers, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        }

        // 3) loop_controller_gate_bf16 (M=1, H=2304, rank=128)
        {
            const uint32_t M = 1u, rank = 128u;
            id<MTLBuffer> bPrev = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
            id<MTLBuffer> bCur  = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
            id<MTLBuffer> bDown = ctx.alloc_buffer(static_cast<size_t>(M) * rank * sizeof(uint16_t));
            id<MTLBuffer> bGW   = ctx.alloc_buffer(static_cast<size_t>(3u) * H * rank * sizeof(uint16_t));
            id<MTLBuffer> bFW   = ctx.alloc_buffer(static_cast<size_t>(3u) * H * rank * sizeof(uint16_t));
            id<MTLBuffer> bGB   = ctx.alloc_buffer(static_cast<size_t>(3u) * H * sizeof(float));
            id<MTLBuffer> bFB   = ctx.alloc_buffer(static_cast<size_t>(3u) * H * sizeof(float));
            id<MTLBuffer> bOut  = ctx.alloc_buffer(static_cast<size_t>(M) * H * sizeof(uint16_t));
            id<MTLBuffer> bP    = ctx.alloc_buffer(sizeof(GrainLoopControllerParams));
            ctx.commit_residency();
            std::memset(bPrev.contents, 0x3C, static_cast<size_t>(M) * H * sizeof(uint16_t));
            std::memset(bCur.contents, 0x3C, static_cast<size_t>(M) * H * sizeof(uint16_t));
            std::memset(bDown.contents, 0x3C, static_cast<size_t>(M) * rank * sizeof(uint16_t));
            std::memset(bGW.contents, 0x3C, static_cast<size_t>(3u) * H * rank * sizeof(uint16_t));
            std::memset(bFW.contents, 0x3C, static_cast<size_t>(3u) * H * rank * sizeof(uint16_t));
            std::memset(bGB.contents, 0, static_cast<size_t>(3u) * H * sizeof(float));
            std::memset(bFB.contents, 0, static_cast<size_t>(3u) * H * sizeof(float));
            GrainLoopControllerParams p{M, H, 1u, rank, 1e-6f, 0.0f, 0.0f, 30.0f, 0u, 0u, 0u, 0u, 0u, H, H, 0u};
            std::memcpy(bP.contents, &p, sizeof(p));

            double us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["loop_controller_gate_bf16"]];
                    [ctx.arg_table setAddress:bPrev.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bCur.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bDown.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bGW.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bFW.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bGB.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bFB.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bOut.gpuAddress atIndex:7];
                    [ctx.arg_table setAddress:bP.gpuAddress atIndex:8];
                    [enc setArgumentTable:ctx.arg_table];
                    for (uint32_t l = 0; l < layers; ++l) {
                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 256u), M, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }, us, err)) {
                return false;
            }
            const uint64_t bytes = static_cast<uint64_t>(layers) * (2ull * H * rank * 2ull + 3ull * H * 2ull + 2ull * H * 4ull);
            const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
            rows.push_back({"loop_op", "loop_controller_gate_bf16", "M=1,rank=128", M, H, rank, layers, us, us / layers, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        }
        return true;
    }
}

bool bench_ring_verify(Metal4Context& ctx,
                       M3Pipelines& pipes,
                       uint32_t B,
                       uint32_t K_max,
                       uint32_t warmup,
                       uint32_t iters,
                       std::vector<BenchRow>& rows,
                       std::string& err) {
    @autoreleasepool {
        const uint32_t cap = 10u;
        const uint32_t V = 200192u;
        const uint32_t V_valid = 200058u;
        const uint32_t nslots = B + 2u;

        id<MTLBuffer> bL  = ctx.alloc_buffer(static_cast<size_t>(B) * (K_max + 1u) * V * sizeof(float));
        id<MTLBuffer> bD  = ctx.alloc_buffer(static_cast<size_t>(B) * K_max * sizeof(int32_t));
        id<MTLBuffer> bDP = ctx.alloc_buffer(static_cast<size_t>(B) * K_max * sizeof(float));
        id<MTLBuffer> bDC = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(uint32_t));
        id<MTLBuffer> bSl = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bSd = ctx.alloc_buffer(static_cast<size_t>(nslots) * sizeof(uint64_t));
        id<MTLBuffer> bCt = ctx.alloc_buffer(static_cast<size_t>(nslots) * sizeof(uint64_t));
        id<MTLBuffer> bAc = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(uint32_t));
        id<MTLBuffer> bEm = ctx.alloc_buffer(static_cast<size_t>(B) * (K_max + 1u) * sizeof(int32_t));
        id<MTLBuffer> bPs = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
        id<MTLBuffer> bHd = ctx.alloc_buffer(static_cast<size_t>(nslots) * sizeof(uint32_t));
        id<MTLBuffer> bCn = ctx.alloc_buffer(static_cast<size_t>(nslots) * sizeof(uint32_t));
        id<MTLBuffer> bRP = ctx.alloc_buffer(static_cast<size_t>(nslots) * cap * sizeof(int32_t));
        id<MTLBuffer> bRI = ctx.alloc_buffer(static_cast<size_t>(nslots) * cap * sizeof(int32_t));
        id<MTLBuffer> bRV = ctx.alloc_buffer(static_cast<size_t>(nslots) * cap * sizeof(uint32_t));
        id<MTLBuffer> bP  = ctx.alloc_buffer(sizeof(GrainRingVerifyParams));
        ctx.commit_residency();

        std::memset(bL.contents, 0, static_cast<size_t>(B) * (K_max + 1u) * V * sizeof(float));
        auto* pL = static_cast<float*>(bL.contents);
        auto* pD = static_cast<int32_t*>(bD.contents);
        auto* pDP = static_cast<float*>(bDP.contents);
        auto* pDC = static_cast<uint32_t*>(bDC.contents);
        auto* pSl = static_cast<int32_t*>(bSl.contents);
        auto* pPs = static_cast<int32_t*>(bPs.contents);
        for (uint32_t b = 0; b < B; ++b) {
            pDC[b] = K_max;
            pSl[b] = static_cast<int32_t>(b + 1u);
            pPs[b] = 128;
            for (uint32_t s = 0; s <= K_max; ++s) {
                pL[static_cast<size_t>(b * (K_max + 1u) + s) * V + (42u + s)] = 10.0f;
                if (s < K_max) {
                    pD[b * K_max + s] = (s < 4u) ? static_cast<int32_t>(42u + s) : 999;
                    pDP[b * K_max + s] = 0.5f;
                }
            }
        }
        std::memset(bSd.contents, 1, static_cast<size_t>(nslots) * sizeof(uint64_t));
        std::memset(bCt.contents, 0, static_cast<size_t>(nslots) * sizeof(uint64_t));
        std::memset(bHd.contents, 0, static_cast<size_t>(nslots) * sizeof(uint32_t));
        std::memset(bCn.contents, 0, static_cast<size_t>(nslots) * sizeof(uint32_t));
        GrainRingVerifyParams p{B, K_max, cap, V, V_valid, 0.0f, 0u, 1.0f, 0u, V, nslots, 0u};
        std::memcpy(bP.contents, &p, sizeof(p));

        double us = 0.0;
        if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pipes.psos["ring_verify_accept"]];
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
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];

                [enc setComputePipelineState:pipes.psos["ring_commit_advance"]];
                [ctx.arg_table setAddress:bSl.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bAc.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bEm.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bPs.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bHd.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bCn.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bRP.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bRI.gpuAddress atIndex:7];
                [ctx.arg_table setAddress:bRV.gpuAddress atIndex:8];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:9];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];

                [enc setComputePipelineState:pipes.psos["ring_rollback_discard"]];
                [ctx.arg_table setAddress:bSl.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bAc.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bDC.gpuAddress atIndex:2];
                [ctx.arg_table setAddress:bHd.gpuAddress atIndex:3];
                [ctx.arg_table setAddress:bRP.gpuAddress atIndex:4];
                [ctx.arg_table setAddress:bRI.gpuAddress atIndex:5];
                [ctx.arg_table setAddress:bRV.gpuAddress atIndex:6];
                [ctx.arg_table setAddress:bP.gpuAddress atIndex:7];
                [enc setArgumentTable:ctx.arg_table];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }, us, err)) {
            return false;
        }
        // 5 logit rows scanned (4 matched + 1 mismatch) per lane
        const uint64_t bytes = static_cast<uint64_t>(B) * 5ull * static_cast<uint64_t>(V_valid) * sizeof(float);
        const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
        rows.push_back({"ring_verify_3launch", "ring_verify_accept+commit+rollback",
                        "B=" + std::to_string(B) + ",K=" + std::to_string(K_max) + ",V=200058",
                        B, V_valid, K_max, 1u, us, us, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        return true;
    }
}

bool bench_dflash2_and_mtp(Metal4Context& ctx,
                           M3Pipelines& pipes,
                           uint32_t warmup,
                           uint32_t iters,
                           std::vector<BenchRow>& rows,
                           std::string& err) {
    @autoreleasepool {
        // 1) DFlash2 fused pipeline: context_fuse (L=4,H=2304) + embed_norm_mask (blk=8) + shortlist_select (R=256,k=16)
        {
            const uint32_t B = 1u, blk = 8u, H = 2304u, L = 4u, R = 256u, K_sel = 16u, V = 200192u, V_val = 200058u;
            id<MTLBuffer> bTH  = ctx.alloc_buffer(static_cast<size_t>(L) * B * H * sizeof(uint16_t));
            id<MTLBuffer> bCW  = ctx.alloc_buffer(static_cast<size_t>(L) * H * sizeof(float));
            id<MTLBuffer> bCO  = ctx.alloc_buffer(static_cast<size_t>(B) * L * H * sizeof(uint16_t));
            id<MTLBuffer> bEmb = ctx.alloc_buffer(static_cast<size_t>(1024u) * H * sizeof(uint16_t));
            id<MTLBuffer> bAnc = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
            id<MTLBuffer> bEW  = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
            id<MTLBuffer> bEO  = ctx.alloc_buffer(static_cast<size_t>(B) * blk * H * sizeof(uint16_t));
            id<MTLBuffer> bCId = ctx.alloc_buffer(static_cast<size_t>(B) * blk * R * sizeof(int32_t));
            id<MTLBuffer> bCLg = ctx.alloc_buffer(static_cast<size_t>(B) * blk * R * sizeof(float));
            id<MTLBuffer> bCCr = ctx.alloc_buffer(static_cast<size_t>(B) * blk * R * sizeof(float));
            id<MTLBuffer> bScr = ctx.alloc_buffer(static_cast<size_t>(B) * blk * R * sizeof(float));
            id<MTLBuffer> bTId = ctx.alloc_buffer(static_cast<size_t>(B) * blk * K_sel * sizeof(int32_t));
            id<MTLBuffer> bTSc = ctx.alloc_buffer(static_cast<size_t>(B) * blk * K_sel * sizeof(float));
            id<MTLBuffer> bPCtx = ctx.alloc_buffer(sizeof(GrainDflash2Params));
            id<MTLBuffer> bPEmb = ctx.alloc_buffer(sizeof(GrainDflash2Params));
            id<MTLBuffer> bPSel = ctx.alloc_buffer(sizeof(GrainDflash2Params));
            ctx.commit_residency();

            std::memset(bTH.contents, 0x3C, static_cast<size_t>(L) * B * H * sizeof(uint16_t));
            std::fill(static_cast<float*>(bCW.contents), static_cast<float*>(bCW.contents) + L * H, 1.0f);
            std::memset(bEmb.contents, 0x3C, static_cast<size_t>(1024u) * H * sizeof(uint16_t));
            *static_cast<int32_t*>(bAnc.contents) = 7;
            std::fill(static_cast<float*>(bEW.contents), static_cast<float*>(bEW.contents) + H, 1.0f);
            auto* pCId = static_cast<int32_t*>(bCId.contents);
            for (uint32_t i = 0; i < B * blk * R; ++i) pCId[i] = static_cast<int32_t>(i % 10000u);
            std::memset(bCLg.contents, 0, static_cast<size_t>(B) * blk * R * sizeof(float));
            std::memset(bCCr.contents, 0, static_cast<size_t>(B) * blk * R * sizeof(float));

            GrainDflash2Params pCtx{B, blk, H, L, V, V_val, R, K_sel, 30.0f, 1u, 1023u, 1e-6f, H, L * H, R, 0u};
            GrainDflash2Params pEmb{B, blk, H, L, 1024u, 1024u, R, K_sel, 30.0f, 1u, 1023u, 1e-6f, H, H, R, 0u};
            GrainDflash2Params pSel{B, blk, H, L, V, V_val, R, K_sel, 30.0f, 1u, 1023u, 1e-6f, H, H, R, 0u};
            std::memcpy(bPCtx.contents, &pCtx, sizeof(pCtx));
            std::memcpy(bPEmb.contents, &pEmb, sizeof(pEmb));
            std::memcpy(bPSel.contents, &pSel, sizeof(pSel));

            double us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["dflash2_context_fuse_bf16"]];
                    [ctx.arg_table setAddress:bTH.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bCW.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bCO.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bPCtx.gpuAddress atIndex:3];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pipes.psos["dflash2_embed_norm_mask_bf16"]];
                    [ctx.arg_table setAddress:bEmb.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bAnc.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bEW.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bEO.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bPEmb.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(blk, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pipes.psos["dflash2_shortlist_select_f32"]];
                    [ctx.arg_table setAddress:bCId.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bCLg.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bCCr.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bScr.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bTId.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bTSc.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bPSel.gpuAddress atIndex:6];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(B * blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }, us, err)) {
                return false;
            }
            const uint64_t bytes = (L * H * 2ull * 2ull + L * H * 4ull) + (blk * H * 2ull * 2ull) + (blk * R * 16ull);
            const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
            rows.push_back({"dflash2_draft", "dflash2_ctx+embed_norm+shortlist", "B=1,blk=8,L=4,H=2304,R=256",
                            B, H, R, 1u, us, us, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        }

        // 2) Qwen4 MTP fusion (B=1, H=2048)
        {
            const uint32_t B = 1u, H = 2048u;
            id<MTLBuffer> bE  = ctx.alloc_buffer(static_cast<size_t>(B) * H * sizeof(uint16_t));
            id<MTLBuffer> bH  = ctx.alloc_buffer(static_cast<size_t>(B) * H * sizeof(uint16_t));
            id<MTLBuffer> bNE = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
            id<MTLBuffer> bNH = ctx.alloc_buffer(static_cast<size_t>(H) * sizeof(float));
            id<MTLBuffer> bWE = ctx.alloc_buffer(static_cast<size_t>(H) * H * sizeof(uint16_t));
            id<MTLBuffer> bWH = ctx.alloc_buffer(static_cast<size_t>(H) * H * sizeof(uint16_t));
            id<MTLBuffer> bO  = ctx.alloc_buffer(static_cast<size_t>(B) * H * sizeof(uint16_t));
            id<MTLBuffer> bP  = ctx.alloc_buffer(sizeof(GrainMtpDsparkParams));
            ctx.commit_residency();
            std::memset(bE.contents, 0x3C, static_cast<size_t>(B) * H * sizeof(uint16_t));
            std::memset(bH.contents, 0x3C, static_cast<size_t>(B) * H * sizeof(uint16_t));
            std::fill(static_cast<float*>(bNE.contents), static_cast<float*>(bNE.contents) + H, 1.0f);
            std::fill(static_cast<float*>(bNH.contents), static_cast<float*>(bNH.contents) + H, 1.0f);
            std::memset(bWE.contents, 0x3C, static_cast<size_t>(H) * H * sizeof(uint16_t));
            std::memset(bWH.contents, 0x3C, static_cast<size_t>(H) * H * sizeof(uint16_t));
            GrainMtpDsparkParams p{B, 8u, H, 256u, 200192u, 200058u, 1e-6f, 30.0f, H, H, 4u, 0u};
            std::memcpy(bP.contents, &p, sizeof(p));

            double us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["mtp_fuse_embed_hidden_bf16"]];
                    [ctx.arg_table setAddress:bE.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bH.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bNE.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bNH.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bWE.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bWH.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bO.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bP.gpuAddress atIndex:7];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(H, 4u), B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }, us, err)) {
                return false;
            }
            const uint64_t bytes = 2ull * H * H * sizeof(uint16_t) + 3ull * H * sizeof(uint16_t) + 2ull * H * sizeof(float);
            const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
            rows.push_back({"mtp_dspark", "mtp_fuse_embed_hidden_bf16", "Qwen4,B=1,H=2048",
                            B, H, H, 1u, us, us, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        }

        // 3) Inkling-2-Mini DSpark Markov rnn_hidden step (B=1, H=2304, markov_rank=256, blk=8)
        {
            const uint32_t B = 1u, blk = 8u, H = 2304u, R = 256u, nslots = 4u;
            id<MTLBuffer> bH  = ctx.alloc_buffer(static_cast<size_t>(B) * H * sizeof(uint16_t));
            id<MTLBuffer> bWi = ctx.alloc_buffer(static_cast<size_t>(R) * H * sizeof(uint16_t));
            id<MTLBuffer> bWr = ctx.alloc_buffer(static_cast<size_t>(R) * R * sizeof(uint16_t));
            id<MTLBuffer> bGb = ctx.alloc_buffer(static_cast<size_t>(R) * sizeof(float));
            id<MTLBuffer> bSp = ctx.alloc_buffer(static_cast<size_t>(blk) * R * sizeof(uint16_t));
            id<MTLBuffer> bSl = ctx.alloc_buffer(static_cast<size_t>(B) * sizeof(int32_t));
            id<MTLBuffer> bSt = ctx.alloc_buffer(static_cast<size_t>(nslots) * R * sizeof(float));
            id<MTLBuffer> bDo = ctx.alloc_buffer(static_cast<size_t>(B) * blk * R * sizeof(uint16_t));
            id<MTLBuffer> bP  = ctx.alloc_buffer(sizeof(GrainMtpDsparkParams));
            ctx.commit_residency();
            std::memset(bH.contents, 0x3C, static_cast<size_t>(B) * H * sizeof(uint16_t));
            std::memset(bWi.contents, 0x3C, static_cast<size_t>(R) * H * sizeof(uint16_t));
            std::memset(bWr.contents, 0x3C, static_cast<size_t>(R) * R * sizeof(uint16_t));
            std::memset(bGb.contents, 0, static_cast<size_t>(R) * sizeof(float));
            std::memset(bSp.contents, 0x3C, static_cast<size_t>(blk) * R * sizeof(uint16_t));
            *static_cast<int32_t*>(bSl.contents) = 1;
            std::memset(bSt.contents, 0, static_cast<size_t>(nslots) * R * sizeof(float));
            GrainMtpDsparkParams p{B, blk, H, R, 200192u, 200058u, 1e-6f, 30.0f, H, R, nslots, 0u};
            std::memcpy(bP.contents, &p, sizeof(p));

            double us = 0.0;
            if (!measure_gpu_us(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos["dspark_markov_step_bf16"]];
                    [ctx.arg_table setAddress:bH.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bWi.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bWr.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bGb.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bSp.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bSl.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bSt.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bDo.gpuAddress atIndex:7];
                    [ctx.arg_table setAddress:bP.gpuAddress atIndex:8];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }, us, err)) {
                return false;
            }
            const uint64_t bytes = (R * H + R * R + H + 2ull * blk * R) * sizeof(uint16_t) + 3ull * R * sizeof(float);
            const double gbps = (static_cast<double>(bytes) / (us * 1e-6)) * 1e-9;
            rows.push_back({"mtp_dspark", "dspark_markov_step_bf16", "Inkling2,B=1,H=2304,R=256,blk=8",
                            B, R, H, 1u, us, us, gbps, (gbps / kM5ProUmaRooflineGbps) * 100.0, bytes});
        }
        return true;
    }
}

std::string build_json(const DeviceSummary& info,
                       bool full_mode,
                       uint32_t warmup,
                       uint32_t iters,
                       const std::vector<BenchRow>& rows) {
    double peak_moe_nvfp4_gbps = 0.0;
    for (const auto& r : rows) {
        if (r.kind == "moe_nvfp4_decode") {
            peak_moe_nvfp4_gbps = std::max(peak_moe_nvfp4_gbps, r.eff_gbps);
        }
    }

    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n";
    os << "  \"benchmark\": \"m3_spec_loop_bench\",\n";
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
    os << "  \"summary_peaks\": {\n";
    os << "    \"moe_nvfp4_w4a16_decode_gbps\": " << peak_moe_nvfp4_gbps << ",\n";
    os << "    \"meets_240_gbps_gate\": " << (peak_moe_nvfp4_gbps >= 240.0 ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {"
           << "\"kind\":\"" << r.kind << "\","
           << "\"kernel\":\"" << r.kernel << "\","
           << "\"detail\":\"" << r.detail << "\","
           << "\"B\":" << r.B << ","
           << "\"N\":" << r.N << ","
           << "\"K\":" << r.K << ","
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
                             "Usage: m3_spec_loop_bench [--quick|--full] [--warmup N] [--iters N] [--json-out path]\n");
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

        M3Pipelines pipes;
        if (!pipes.compile(ctx, err)) {
            std::fprintf(stderr, "Pipeline compile failed: %s\n", err.c_str());
            return 1;
        }

        std::vector<BenchRow> rows;

        // 1. moe_nvfp4_w4a16_decode_bm1 (Inkling-2-Mini H=2304 & Qwen4 H=2048 shapes)
        if (!bench_moe_nvfp4(ctx, pipes, "Inkling2_w13_E32_k6_N4608_K2304", 32u, 6u, 4608u, 2304u, warmup, iters, rows, err) ||
            !bench_moe_nvfp4(ctx, pipes, "Qwen4_NVFP4_E64_k8_N2048_K2048",  64u, 8u, 2048u, 2048u, warmup, iters, rows, err)) {
            std::fprintf(stderr, "NVFP4 MoE bench failed: %s\n", err.c_str());
            return 1;
        }
        if (full_mode) {
            if (!bench_moe_nvfp4(ctx, pipes, "Inkling2_w2_E32_k6_N2304_K2304",  32u, 6u, 2304u, 2304u, warmup, iters, rows, err) ||
                !bench_moe_nvfp4(ctx, pipes, "Qwen4_NVFP4_E64_k8_N4096_K2048",  64u, 8u, 4096u, 2048u, warmup, iters, rows, err)) {
                std::fprintf(stderr, "NVFP4 MoE full bench failed: %s\n", err.c_str());
                return 1;
            }
        }

        // 2. Looped-core per-layer ops (attn_res, sconv, loop_controller at H=2304)
        const uint32_t loop_layers = full_mode ? 12u : 4u;
        if (!bench_loop_ops(ctx, pipes, 2304u, loop_layers, warmup, iters, rows, err)) {
            std::fprintf(stderr, "Loop ops bench failed: %s\n", err.c_str());
            return 1;
        }

        // 3. 3-launch ring_verify commit (B=1 and B=4, K=7)
        if (!bench_ring_verify(ctx, pipes, 1u, 7u, warmup, iters, rows, err) ||
            !bench_ring_verify(ctx, pipes, 4u, 7u, warmup, iters, rows, err)) {
            std::fprintf(stderr, "Ring verify bench failed: %s\n", err.c_str());
            return 1;
        }

        // 4. DFlash2 draft ops & MTP/DSpark fusion
        if (!bench_dflash2_and_mtp(ctx, pipes, warmup, iters, rows, err)) {
            std::fprintf(stderr, "DFlash2/MTP/DSpark bench failed: %s\n", err.c_str());
            return 1;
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
