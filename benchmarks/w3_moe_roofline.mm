#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/linear.h"
#include "grain/abi/moe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace grain;
using namespace grain::ref;

namespace {

constexpr double kM5ProUmaRooflineGbps = 297.9; // M0.1 measured 256 MiB UMA streaming read ceiling

struct BenchRow {
    std::string kind;    // "moe_decode", "moe_prefill", "nvfp4_decode", "nvfp4_prefill", "sliding_sink_decode"
    std::string kernel;
    std::string detail;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t E = 0;
    uint32_t top_k = 0;
    uint32_t seq_len = 0;
    uint32_t window_size = 0;
    double median_ms = 0.0;
    double eff_gbps = 0.0;
    double pct_uma_roofline = 0.0;
    double tops = 0.0;
    uint64_t bytes_moved = 0;
};

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

struct W3Pipelines {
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

        if (!add_list("kernels/linear/act_quant_int8_per_row.metal", {"act_quant_int8_per_row"}, 256u)) return false;
        if (!add_list("kernels/moe/moe_mxfp4.metal",
                      {"moe_mxfp4_decode_bm1", "moe_mxfp4_prefill"}, 128u)) return false;
        if (!add_list("kernels/moe/moe_w4a8_longk.metal",
                      {"moe_w4a8_longk_decode", "moe_w4a8_longk_prefill"}, 128u)) return false;
        if (!add_list("kernels/linear/nvfp4_w4a16.metal",
                      {"qmv4_nvfp4_bm1", "qmv4_nvfp4_bm2", "qmv4_nvfp4_bm4",
                       "gemm_nvfp4_w4a16_64x64", "gemm_nvfp4_w4a16_128x64"}, 128u)) return false;
        if (!add_list("kernels/attention/sliding_sink_attn.metal",
                      {"sliding_sink_decode_bf16", "sliding_sink_decode_fp8", "sliding_sink_decode_4o6"}, 128u)) return false;
        return true;
    }
};

template <typename EncodeFn>
bool measure_gpu(Metal4Context& ctx,
                 uint32_t warmup,
                 uint32_t iters,
                 EncodeFn&& encode,
                 double& out_median_ms,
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
        std::vector<double> ms;
        ms.reserve(iters);
        for (uint32_t it = 0; it < iters; ++it) {
            if (!run_once(true)) return false;
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) {
                err = "Invalid counter heap timestamps";
                return false;
            }
            ms.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
        }
        out_median_ms = median_val(ms);
        return true;
    }
}

std::string build_json(const DeviceSummary& info,
                       bool full_mode,
                       uint32_t warmup,
                       uint32_t iters,
                       const std::vector<BenchRow>& rows) {
    double peak_moe_mxfp4_dec_gbps = 0.0;
    double peak_moe_pqa8_dec_gbps = 0.0;
    double peak_moe_mxfp4_prefill_tops = 0.0;
    double peak_moe_pqa8_prefill_tops = 0.0;
    double peak_nvfp4_dec_gbps = 0.0;
    double peak_nvfp4_prefill_tflops = 0.0;
    double peak_sink_bf16_gbps = 0.0;
    double peak_sink_fp8_gbps = 0.0;
    double peak_sink_4o6_gbps = 0.0;

    for (const auto& r : rows) {
        if (r.kernel == "moe_mxfp4_decode_bm1") peak_moe_mxfp4_dec_gbps = std::max(peak_moe_mxfp4_dec_gbps, r.eff_gbps);
        else if (r.kernel == "moe_w4a8_longk_decode") peak_moe_pqa8_dec_gbps = std::max(peak_moe_pqa8_dec_gbps, r.eff_gbps);
        else if (r.kernel == "moe_mxfp4_prefill") peak_moe_mxfp4_prefill_tops = std::max(peak_moe_mxfp4_prefill_tops, r.tops);
        else if (r.kernel == "moe_w4a8_longk_prefill") peak_moe_pqa8_prefill_tops = std::max(peak_moe_pqa8_prefill_tops, r.tops);
        else if (r.kind == "nvfp4_decode") peak_nvfp4_dec_gbps = std::max(peak_nvfp4_dec_gbps, r.eff_gbps);
        else if (r.kind == "nvfp4_prefill") peak_nvfp4_prefill_tflops = std::max(peak_nvfp4_prefill_tflops, r.tops);
        else if (r.kernel == "sliding_sink_decode_bf16") peak_sink_bf16_gbps = std::max(peak_sink_bf16_gbps, r.eff_gbps);
        else if (r.kernel == "sliding_sink_decode_fp8") peak_sink_fp8_gbps = std::max(peak_sink_fp8_gbps, r.eff_gbps);
        else if (r.kernel == "sliding_sink_decode_4o6") peak_sink_4o6_gbps = std::max(peak_sink_4o6_gbps, r.eff_gbps);
    }

    const double moe_mxfp4_pct = (peak_moe_mxfp4_dec_gbps / kM5ProUmaRooflineGbps) * 100.0;
    const bool meets_80pct_gate = (moe_mxfp4_pct >= 80.0);

    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n";
    os << "  \"benchmark\": \"w3_moe_roofline\",\n";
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
    os << "  \"gpt_oss_decode_gate\": {\n";
    os << "    \"peak_moe_mxfp4_decode_gbps\": " << peak_moe_mxfp4_dec_gbps << ",\n";
    os << "    \"pct_uma_roofline\": " << moe_mxfp4_pct << ",\n";
    os << "    \"threshold_pct\": 80.000,\n";
    os << "    \"pass\": " << (meets_80pct_gate ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"summary_peaks\": {\n";
    os << "    \"moe_mxfp4_decode_gbps\": " << peak_moe_mxfp4_dec_gbps << ",\n";
    os << "    \"moe_w4a8_longk_decode_gbps\": " << peak_moe_pqa8_dec_gbps << ",\n";
    os << "    \"moe_mxfp4_prefill_tflops\": " << peak_moe_mxfp4_prefill_tops << ",\n";
    os << "    \"moe_w4a8_longk_prefill_tops\": " << peak_moe_pqa8_prefill_tops << ",\n";
    os << "    \"nvfp4_decode_gbps\": " << peak_nvfp4_dec_gbps << ",\n";
    os << "    \"nvfp4_prefill_tflops\": " << peak_nvfp4_prefill_tflops << ",\n";
    os << "    \"sliding_sink_decode_bf16_gbps\": " << peak_sink_bf16_gbps << ",\n";
    os << "    \"sliding_sink_decode_fp8_gbps\": " << peak_sink_fp8_gbps << ",\n";
    os << "    \"sliding_sink_decode_4o6_gbps\": " << peak_sink_4o6_gbps << "\n";
    os << "  },\n";
    os << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {"
           << "\"kind\":\"" << r.kind << "\","
           << "\"kernel\":\"" << r.kernel << "\","
           << "\"detail\":\"" << r.detail << "\","
           << "\"M\":" << r.M << ","
           << "\"N\":" << r.N << ","
           << "\"K\":" << r.K << ","
           << "\"E\":" << r.E << ","
           << "\"top_k\":" << r.top_k << ","
           << "\"seq_len\":" << r.seq_len << ","
           << "\"window_size\":" << r.window_size << ","
           << "\"median_ms\":" << r.median_ms << ","
           << "\"eff_gbps\":" << r.eff_gbps << ","
           << "\"pct_uma_roofline\":" << r.pct_uma_roofline << ","
           << "\"tops\":" << r.tops << ","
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
                             "Usage: w3_moe_roofline [--quick|--full] [--warmup N] [--iters N] [--json-out path]\n");
                return 0;
            }
        }
        if (warmup == 0) warmup = full_mode ? 5u : 2u;
        if (iters == 0) iters = full_mode ? 20u : 5u;

        std::string root = resolve_grain_root(argc > 0 ? argv[0] : nullptr);
        Metal4Context ctx;
        std::string err;
        if (!ctx.init(root, 64, err)) {
            std::fprintf(stderr, "Metal4Context init failed: %s\n", err.c_str());
            return 1;
        }

        W3Pipelines pipes;
        if (!pipes.compile(ctx, err)) {
            std::fprintf(stderr, "Pipeline compile failed: %s\n", err.c_str());
            return 1;
        }

        std::vector<BenchRow> rows;
        Rng rng(20261216ull);

        // ===================================================================
        // 1. GPT-OSS-20B MoE Roofline: E=32, top_k=4, H=2880, I=2880 (FC1 N=5760, FC2 N=2880)
        // ===================================================================
        {
            const uint32_t E = 32u, top_k = 4u, H = 2880u;
            const uint32_t max_N = 5760u;
            const uint32_t max_M = full_mode ? 512u : 128u;
            const uint32_t S4 = grain_s_elems_4bit(H); // 3072
            const uint32_t S8 = grain_s_elems_8bit(H); // 2944
            const uint32_t b_row_bytes = S4 / 2u;      // 1536 B
            const uint32_t sc_mxfp4 = grain_scale_stride_ue8m0(S4); // 96 B
            const uint32_t g64 = H / 64u;              // 45 groups

            id<MTLBuffer> bufA_bf = ctx.alloc_buffer(static_cast<size_t>(max_M) * H * 2u, "moe_A_bf16");
            id<MTLBuffer> bufA_i8 = ctx.alloc_buffer(static_cast<size_t>(max_M) * S8, "moe_A_i8");
            id<MTLBuffer> bufA_sc = ctx.alloc_buffer(static_cast<size_t>(max_M) * 4u, "moe_A_sc");
            id<MTLBuffer> bufW    = ctx.alloc_buffer(static_cast<size_t>(E) * max_N * b_row_bytes, "moe_W_u4");
            id<MTLBuffer> bufSc   = ctx.alloc_buffer(static_cast<size_t>(E) * max_N * sc_mxfp4, "moe_W_ue8m0");
            id<MTLBuffer> bufS1   = ctx.alloc_buffer(static_cast<size_t>(E) * max_N * 4u, "moe_W_s1");
            id<MTLBuffer> bufS2   = ctx.alloc_buffer(static_cast<size_t>(E) * max_N * g64, "moe_W_s2");
            id<MTLBuffer> bufZ2   = ctx.alloc_buffer(static_cast<size_t>(E) * max_N * g64, "moe_W_z2");
            id<MTLBuffer> bufBias = ctx.alloc_buffer(static_cast<size_t>(E) * max_N * 2u, "moe_W_bias");
            id<MTLBuffer> bufEids = ctx.alloc_buffer(static_cast<size_t>(max_M) * top_k * 4u, "moe_eids");
            id<MTLBuffer> bufAmap = ctx.alloc_buffer(static_cast<size_t>(max_M) * top_k * 4u, "moe_amap");
            id<MTLBuffer> bufC    = ctx.alloc_buffer(static_cast<size_t>(max_M) * top_k * max_N * 4u, "moe_C");
            id<MTLBuffer> bufPrep = ctx.alloc_buffer(sizeof(GrainActPrepParams), "moe_prep_p");
            id<MTLBuffer> bufP    = ctx.alloc_buffer(sizeof(GrainMoeGemmParams), "moe_p");
            ctx.commit_residency();

            std::memset(bufA_bf.contents, 0x3F, static_cast<size_t>(max_M) * H * 2u);
            std::memset(bufA_i8.contents, 0x15, static_cast<size_t>(max_M) * S8);
            auto* pAsc = static_cast<float*>(bufA_sc.contents);
            std::fill(pAsc, pAsc + max_M, 0.01f);
            std::memset(bufW.contents, 0x23, static_cast<size_t>(E) * max_N * b_row_bytes);
            std::memset(bufSc.contents, 127, static_cast<size_t>(E) * max_N * sc_mxfp4);
            auto* pS1 = static_cast<float*>(bufS1.contents);
            std::fill(pS1, pS1 + static_cast<size_t>(E) * max_N, 0.01f);
            std::memset(bufS2.contents, 4, static_cast<size_t>(E) * max_N * g64);
            std::memset(bufZ2.contents, 8, static_cast<size_t>(E) * max_N * g64);
            std::memset(bufBias.contents, 0, static_cast<size_t>(E) * max_N * 2u);

            auto* pEids = static_cast<int32_t*>(bufEids.contents);
            auto* pAmap = static_cast<int32_t*>(bufAmap.contents);
            for (uint32_t m = 0; m < max_M; ++m) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t r = m * top_k + k;
                    pEids[r] = static_cast<int32_t>((m * top_k + k * 7u) % E);
                    pAmap[r] = static_cast<int32_t>(m);
                }
            }

            // Ramp Apple Silicon GPU DVFS out of idle P0 (~350 MHz) into P-max (~1.4 GHz)
            // before timing the first MoE decode row (~25-30 ms of compute work).
            {
                GrainMoeGemmParams p{128u, max_N, H, H, S4, sc_mxfp4, max_N, E, top_k, 32u, H / 32u, 1u};
                std::memcpy(bufP.contents, &p, sizeof(p));
                double ramp_ms = 0.0;
                if (!measure_gpu(ctx, 10u, 1u, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos.at("moe_mxfp4_prefill")];
                    [ctx.arg_table setAddress:bufA_bf.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:4];
                    [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:5];
                    [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
                    [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(max_N, 64u), E, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }, ramp_ms, err)) {
                    std::fprintf(stderr, "GPU clock ramp failed: %s\n", err.c_str());
                    return 1;
                }
            }

            // Decode M=1 (FC1 N=5760 and FC2 N=2880) for both MXFP4 and PQA8
            for (uint32_t N : {5760u, 2880u}) {
                const uint32_t M = 1u;
                // MXFP4 decode
                {
                    GrainMoeGemmParams p{M, N, H, H, S4, sc_mxfp4, N, E, top_k, 32u, H / 32u, 1u};
                    std::memcpy(bufP.contents, &p, sizeof(p));
                    double ms = 0.0;
                    if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pipes.psos.at("moe_mxfp4_decode_bm1")];
                        [ctx.arg_table setAddress:bufA_bf.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
                        [enc setArgumentTable:ctx.arg_table];
                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), M * top_k, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, ms, err)) {
                        std::fprintf(stderr, "moe_mxfp4_decode_bm1 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bytes = static_cast<uint64_t>(top_k) * N * (H / 2u + H / 32u + 2u + 4u) + H * 2u;
                    const double gbps = (static_cast<double>(bytes) / (ms * 1e-3)) * 1e-9;
                    BenchRow row;
                    row.kind = "moe_decode";
                    row.kernel = "moe_mxfp4_decode_bm1";
                    row.detail = (N == 5760u) ? "gpt_oss_fc1_K2880_S3072" : "gpt_oss_fc2_K2880_S3072";
                    row.M = M; row.N = N; row.K = H; row.E = E; row.top_k = top_k;
                    row.median_ms = ms; row.eff_gbps = gbps;
                    row.pct_uma_roofline = (gbps / kM5ProUmaRooflineGbps) * 100.0;
                    row.tops = (2.0 * M * top_k * N * H / (ms * 1e-3)) * 1e-12;
                    row.bytes_moved = bytes;
                    rows.push_back(row);
                }

                // PQA8 decode
                {
                    GrainMoeGemmParams p{M, N, H, H, S4, g64, N, E, top_k, 64u, g64, 1u};
                    std::memcpy(bufP.contents, &p, sizeof(p));
                    double ms = 0.0;
                    if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pipes.psos.at("moe_w4a8_longk_decode")];
                        [ctx.arg_table setAddress:bufA_bf.gpuAddress atIndex:0];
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
                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), M * top_k, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, ms, err)) {
                        std::fprintf(stderr, "moe_w4a8_longk_decode failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bytes = static_cast<uint64_t>(top_k) * N * (H / 2u + 2u * g64 + 4u + 2u + 4u) + H * 2u;
                    const double gbps = (static_cast<double>(bytes) / (ms * 1e-3)) * 1e-9;
                    BenchRow row;
                    row.kind = "moe_decode";
                    row.kernel = "moe_w4a8_longk_decode";
                    row.detail = (N == 5760u) ? "gpt_oss_fc1_g64" : "gpt_oss_fc2_g64";
                    row.M = M; row.N = N; row.K = H; row.E = E; row.top_k = top_k;
                    row.median_ms = ms; row.eff_gbps = gbps;
                    row.pct_uma_roofline = (gbps / kM5ProUmaRooflineGbps) * 100.0;
                    row.tops = (2.0 * M * top_k * N * H / (ms * 1e-3)) * 1e-12;
                    row.bytes_moved = bytes;
                    rows.push_back(row);
                }
            }

            // Prefill M in {128} (quick) or {128, 512} (full) at FC1 N=5760, K=2880
            const std::vector<uint32_t> prefill_ms = full_mode
                ? std::vector<uint32_t>{128u, 512u}
                : std::vector<uint32_t>{128u};
            for (uint32_t M : prefill_ms) {
                const uint32_t N = 5760u;
                // MXFP4 prefill
                {
                    GrainMoeGemmParams p{M, N, H, H, S4, sc_mxfp4, N, E, top_k, 32u, H / 32u, 1u};
                    std::memcpy(bufP.contents, &p, sizeof(p));
                    double ms = 0.0;
                    if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pipes.psos.at("moe_mxfp4_prefill")];
                        [ctx.arg_table setAddress:bufA_bf.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bufW.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bufBias.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bufEids.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bufAmap.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
                        [enc setArgumentTable:ctx.arg_table];
                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), E, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, ms, err)) {
                        std::fprintf(stderr, "moe_mxfp4_prefill failed: %s\n", err.c_str());
                        return 1;
                    }
                    const double flops = 2.0 * static_cast<double>(M) * top_k * N * H;
                    BenchRow row;
                    row.kind = "moe_prefill";
                    row.kernel = "moe_mxfp4_prefill";
                    row.detail = "gpt_oss_fc1_K2880_S3072";
                    row.M = M; row.N = N; row.K = H; row.E = E; row.top_k = top_k;
                    row.median_ms = ms;
                    row.tops = (flops / (ms * 1e-3)) * 1e-12;
                    rows.push_back(row);
                }

                // PQA8 prefill (net e2e including act_quant_int8_per_row)
                {
                    GrainActPrepParams prep_p{M, H, H, S8, 1u, 0u, 0u, 0u};
                    std::memcpy(bufPrep.contents, &prep_p, sizeof(prep_p));
                    GrainMoeGemmParams p{M, N, H, S8, S4, g64, N, E, top_k, 64u, g64, 1u};
                    std::memcpy(bufP.contents, &p, sizeof(p));
                    double ms = 0.0;
                    if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pipes.psos.at("act_quant_int8_per_row")];
                        [ctx.arg_table setAddress:bufA_bf.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bufA_sc.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bufPrep.gpuAddress atIndex:3];
                        [enc setArgumentTable:ctx.arg_table];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                     visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:pipes.psos.at("moe_w4a8_longk_prefill")];
                        [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:0];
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
                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), E, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, ms, err)) {
                        std::fprintf(stderr, "moe_w4a8_longk_prefill failed: %s\n", err.c_str());
                        return 1;
                    }
                    const double flops = 2.0 * static_cast<double>(M) * top_k * N * H;
                    BenchRow row;
                    row.kind = "moe_prefill";
                    row.kernel = "moe_w4a8_longk_prefill";
                    row.detail = "gpt_oss_fc1_g64_net";
                    row.M = M; row.N = N; row.K = H; row.E = E; row.top_k = top_k;
                    row.median_ms = ms;
                    row.tops = (flops / (ms * 1e-3)) * 1e-12;
                    rows.push_back(row);
                }
            }
        }

        // ===================================================================
        // 2. NVFP4 W4A16 Roofline (decode qmv4_nvfp4_bm{1,4} + prefill 64x64/128x64)
        // ===================================================================
        {
            const uint32_t max_M = full_mode ? 512u : 128u;
            const uint32_t N = 4096u, K = 4096u;
            const uint32_t S4 = grain_s_elems_4bit(K);
            const uint32_t sc_nv = S4 / 16u;

            id<MTLBuffer> bufA  = ctx.alloc_buffer(static_cast<size_t>(max_M) * K * 2u, "nvfp4_A");
            id<MTLBuffer> bufB  = ctx.alloc_buffer(static_cast<size_t>(N) * (S4 / 2u), "nvfp4_B");
            id<MTLBuffer> bufSc = ctx.alloc_buffer(static_cast<size_t>(N) * sc_nv, "nvfp4_Sc");
            id<MTLBuffer> bufC  = ctx.alloc_buffer(static_cast<size_t>(max_M) * N * 4u, "nvfp4_C");
            id<MTLBuffer> bufP  = ctx.alloc_buffer(sizeof(GrainNvfp4Params), "nvfp4_P");
            ctx.commit_residency();

            std::memset(bufA.contents, 0x3F, static_cast<size_t>(max_M) * K * 2u);
            std::memset(bufB.contents, 0x23, static_cast<size_t>(N) * (S4 / 2u));
            std::memset(bufSc.contents, 0x38, static_cast<size_t>(N) * sc_nv); // 1.0 in FP8 E4M3

            for (uint32_t bm : {1u, 4u}) {
                const uint32_t M = bm;
                const std::string fn = "qmv4_nvfp4_bm" + std::to_string(bm);
                GrainNvfp4Params p{M, N, K, K, S4, sc_nv, N, 1.0f};
                std::memcpy(bufP.contents, &p, sizeof(p));
                double ms = 0.0;
                if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos.at(fn)];
                    [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u), grain_div_ceil_u32(M, bm), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }, ms, err)) {
                    std::fprintf(stderr, "%s failed: %s\n", fn.c_str(), err.c_str());
                    return 1;
                }
                const uint64_t bytes = static_cast<uint64_t>(N) * (K / 2u + K / 16u) + static_cast<uint64_t>(M) * (K * 2u + N * 4u);
                const double gbps = (static_cast<double>(bytes) / (ms * 1e-3)) * 1e-9;
                BenchRow row;
                row.kind = "nvfp4_decode";
                row.kernel = fn;
                row.detail = "block16_e2m1_e4m3";
                row.M = M; row.N = N; row.K = K;
                row.median_ms = ms; row.eff_gbps = gbps;
                row.pct_uma_roofline = (gbps / kM5ProUmaRooflineGbps) * 100.0;
                row.tops = (2.0 * M * N * K / (ms * 1e-3)) * 1e-12;
                row.bytes_moved = bytes;
                rows.push_back(row);
            }

            for (const std::string& fn : {"gemm_nvfp4_w4a16_64x64", "gemm_nvfp4_w4a16_128x64"}) {
                const uint32_t tm = (fn == "gemm_nvfp4_w4a16_128x64") ? 128u : 64u;
                const uint32_t M = max_M;
                GrainNvfp4Params p{M, N, K, K, S4, sc_nv, N, 1.0f};
                std::memcpy(bufP.contents, &p, sizeof(p));
                double ms = 0.0;
                if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipes.psos.at(fn)];
                    [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
                    [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
                    [ctx.arg_table setAddress:bufSc.gpuAddress atIndex:2];
                    [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
                    [ctx.arg_table setAddress:bufP.gpuAddress atIndex:4];
                    [enc setArgumentTable:ctx.arg_table];
                    [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), grain_div_ceil_u32(M, tm), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }, ms, err)) {
                    std::fprintf(stderr, "%s failed: %s\n", fn.c_str(), err.c_str());
                    return 1;
                }
                BenchRow row;
                row.kind = "nvfp4_prefill";
                row.kernel = fn;
                row.detail = "tg_bf16_nax";
                row.M = M; row.N = N; row.K = K;
                row.median_ms = ms;
                row.tops = (2.0 * M * N * K / (ms * 1e-3)) * 1e-12;
                rows.push_back(row);
            }
        }

        // ===================================================================
        // 3. Sliding-Window + Sink Decode (GPT-OSS D=64, 64Q/8KV, BF16 vs FP8 vs 4o6)
        // ===================================================================
        {
            const uint32_t B = 4u, Hq = 64u, Hkv = 8u, D = 64u, pt = 64u;
            const uint32_t max_seq = full_mode ? 4096u : 1024u;
            const uint32_t max_pages_seq = grain_div_ceil_u32(max_seq, pt);
            const uint32_t num_pages = B * max_pages_seq;
            const size_t max_kv_bytes = static_cast<size_t>(num_pages) * pt * Hkv * D * 2u;

            id<MTLBuffer> bufQ     = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * 2u, "sink_Q");
            id<MTLBuffer> bufK     = ctx.alloc_buffer(max_kv_bytes, "sink_K");
            id<MTLBuffer> bufV     = ctx.alloc_buffer(max_kv_bytes, "sink_V");
            id<MTLBuffer> bufBT    = ctx.alloc_buffer(static_cast<size_t>(B) * max_pages_seq * 4u, "sink_BT");
            id<MTLBuffer> bufSL    = ctx.alloc_buffer(static_cast<size_t>(B) * 4u, "sink_SL");
            id<MTLBuffer> bufSinks = ctx.alloc_buffer(static_cast<size_t>(Hq) * 4u, "sink_S");
            id<MTLBuffer> bufO     = ctx.alloc_buffer(static_cast<size_t>(B) * Hq * D * 2u, "sink_O");
            id<MTLBuffer> bufP     = ctx.alloc_buffer(sizeof(GrainSlidingSinkAttnParams), "sink_P");
            ctx.commit_residency();

            std::memset(bufQ.contents, 0x3F, static_cast<size_t>(B) * Hq * D * 2u);
            std::memset(bufK.contents, 0x38, max_kv_bytes);
            std::memset(bufV.contents, 0x38, max_kv_bytes);
            auto* pBT = static_cast<int32_t*>(bufBT.contents);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t p = 0; p < max_pages_seq; ++p) {
                    pBT[b * max_pages_seq + p] = static_cast<int32_t>(b * max_pages_seq + p);
                }
            }
            auto* pS = static_cast<float*>(bufSinks.contents);
            for (uint32_t h = 0; h < Hq; ++h) pS[h] = 1.5f;

            struct AttnCase { uint32_t seq_len; uint32_t window; const char* tag; };
            const std::vector<AttnCase> cases = full_mode
                ? std::vector<AttnCase>{{4096u, 128u, "sliding_w128"}, {4096u, 0u, "full_4096"}}
                : std::vector<AttnCase>{{1024u, 128u, "sliding_w128"}, {1024u, 0u, "full_1024"}};

            for (const auto& ac : cases) {
                auto* pSL = static_cast<int32_t*>(bufSL.contents);
                for (uint32_t b = 0; b < B; ++b) pSL[b] = static_cast<int32_t>(ac.seq_len);
                const uint32_t active_kv_toks = (ac.window > 0u) ? std::min(ac.seq_len, ac.window) : ac.seq_len;

                for (const std::string& fmt : {"bf16", "fp8", "4o6"}) {
                    const std::string fn = "sliding_sink_decode_" + fmt;
                    GrainSlidingSinkAttnParams p{
                        B, B, Hq, Hkv, D, Hq * D, Hq * D, pt, max_pages_seq, num_pages,
                        ac.window, 1u, 1.0f / std::sqrt(static_cast<float>(D)), 1.0f, 1.0f, 0u
                    };
                    std::memcpy(bufP.contents, &p, sizeof(p));

                    double ms = 0.0;
                    if (!measure_gpu(ctx, warmup, iters, [&](id<MTL4ComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pipes.psos.at(fn)];
                        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
                        [ctx.arg_table setAddress:bufK.gpuAddress atIndex:1];
                        [ctx.arg_table setAddress:bufV.gpuAddress atIndex:2];
                        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
                        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
                        [ctx.arg_table setAddress:bufSinks.gpuAddress atIndex:5];
                        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:6];
                        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
                        [enc setArgumentTable:ctx.arg_table];
                        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, ms, err)) {
                        std::fprintf(stderr, "%s failed: %s\n", fn.c_str(), err.c_str());
                        return 1;
                    }
                    const uint64_t per_head_bytes = (fmt == "4o6") ? grain_4o6kv_head_bytes(D)
                                                  : (fmt == "fp8") ? D : (D * 2u);
                    // Unique KV bytes + Q/O bytes
                    const uint64_t bytes = 2ull * B * active_kv_toks * Hkv * per_head_bytes +
                                           2ull * B * Hq * D * 2u;
                    const double gbps = (static_cast<double>(bytes) / (ms * 1e-3)) * 1e-9;
                    BenchRow row;
                    row.kind = "sliding_sink_decode";
                    row.kernel = fn;
                    row.detail = std::string("D64_64Q8KV_") + ac.tag;
                    row.M = B; row.N = Hq; row.K = D;
                    row.seq_len = ac.seq_len; row.window_size = ac.window;
                    row.median_ms = ms; row.eff_gbps = gbps;
                    row.pct_uma_roofline = (gbps / kM5ProUmaRooflineGbps) * 100.0;
                    row.bytes_moved = bytes;
                    rows.push_back(row);
                }
            }
        }

        const std::string json = build_json(ctx.info, full_mode, warmup, iters, rows);
        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            ofs << json;
        }
        std::cout << json;
        return 0;
    }
}
