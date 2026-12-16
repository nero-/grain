#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/linear.h"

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

struct TileVariant {
    const char* name;
    uint32_t tm;
    uint32_t tn;
};

constexpr TileVariant kStdTiles[2] = {
    {"64x64",  64, 64},
    {"128x64", 128, 64},
};

constexpr TileVariant kQa8Tiles[4] = {
    {"32x32",  32, 32},
    {"64x32",  64, 32},
    {"64x64",  64, 64},
    {"128x64", 128, 64},
};

constexpr TileVariant kPqa8Tiles[4] = {
    {"64x64",        64, 64},
    {"128x64",       128, 64},
    {"64x64_bk128",  64, 64},
    {"128x64_bk128", 128, 64},
};

struct ShapeNK {
    uint32_t N;
    uint32_t K;
};

struct BenchRow {
    std::string kind; // "prefill" or "decode"
    std::string path;
    std::string variant;
    uint32_t group_size = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t S_elems = 0;
    double raw_median_ms = 0.0;
    double net_median_ms = 0.0;
    double raw_tops = 0.0;
    double net_tops = 0.0;
    double eff_gbps = 0.0;
    uint64_t bytes_moved = 0;
};

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

struct W1Pipelines {
    std::map<std::string, id<MTLComputePipelineState>> psos;

    bool compile(Metal4Context& ctx, std::string& err) {
        auto add_one = [&](const char* file, const std::string& fn, uint32_t req_tg) -> bool {
            id<MTLLibrary> lib = ctx.compile_file(file, err);
            if (!lib) return false;
            id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, req_tg, err);
            if (!pso) return false;
            psos[fn] = pso;
            return true;
        };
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

        if (!add_list("kernels/linear/gemm_bf16.metal",
                      {"gemm_bf16_64x64", "gemm_bf16_128x64"}, 128u)) return false;
        if (!add_one("kernels/linear/act_quant_int8_per_row.metal", "act_quant_int8_per_row", 256u)) return false;
        if (!add_list("kernels/linear/gemm_w8a8_int8.metal",
                      {"gemm_w8a8_int8_64x64", "gemm_w8a8_int8_128x64"}, 128u)) return false;
        if (!add_list("kernels/linear/gemm_bf16_int4.metal",
                      {"gemm_bf16_int4_tgdequant_64x64", "gemm_bf16_int4_tgdequant_128x64"}, 128u)) return false;
        if (!add_one("kernels/linear/act_quant_int8_g64.metal", "act_quant_int8_g64", 128u)) return false;
        if (!add_list("kernels/linear/gemm_qa8_tgi8.metal",
                      {"gemm_qa8_tgi8_32x32", "gemm_qa8_tgi8_64x32",
                       "gemm_qa8_tgi8_64x64", "gemm_qa8_tgi8_128x64"}, 128u)) return false;
        if (!add_one("kernels/linear/act_prescale_half.metal", "act_prescale_half", 256u)) return false;
        if (!add_list("kernels/linear/gemm_mxfp4_a16.metal",
                      {"gemm_mxfp4_a16_inline_64x64", "gemm_mxfp4_a16_inline_128x64"}, 128u)) return false;
        if (!add_list("kernels/linear/gemm_w4a8_longk.metal",
                      {"gemm_w4a8_longk_64x64", "gemm_w4a8_longk_128x64",
                       "gemm_w4a8_longk_64x64_bk128", "gemm_w4a8_longk_128x64_bk128"}, 128u)) return false;
        if (!add_list("kernels/linear/qmv4_mxfp4.metal",
                      {"qmv4_mxfp4_bm1", "qmv4_mxfp4_bm2", "qmv4_mxfp4_bm4", "qmv4_mxfp4_bm8"}, 128u)) return false;
        if (!add_list("kernels/linear/qmv4_qa8.metal",
                      {"qmv4_qa8_bm1", "qmv4_qa8_bm2", "qmv4_qa8_bm4", "qmv4_qa8_bm8"}, 128u)) return false;
        if (!add_list("kernels/linear/qmv4_pqa8.metal",
                      {"qmv4_pqa8_bm1", "qmv4_pqa8_bm2", "qmv4_pqa8_bm4", "qmv4_pqa8_bm8"}, 128u)) return false;
        if (!add_list("kernels/linear/qmv8_int8.metal",
                      {"qmv8_int8_bm1", "qmv8_int8_bm2", "qmv8_int8_bm4", "qmv8_int8_bm8"}, 128u)) return false;
        return true;
    }
};

template <typename EncodePre, typename EncodeKernel>
bool measure_dispatch(Metal4Context& ctx,
                      bool has_pre,
                      uint32_t warmup,
                      uint32_t iters,
                      EncodePre&& encode_pre,
                      EncodeKernel&& encode_kernel,
                      double& out_raw_ms,
                      double& out_net_ms,
                      std::string& err) {
    @autoreleasepool {
        auto run_once = [&](bool record_ts) -> bool {
            if (record_ts) {
                [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 3)];
            }
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];

            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:0];
            }
            if (has_pre) {
                encode_pre(enc);
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:1];
            }
            encode_kernel(enc);
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:2];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            return ctx.submit_and_wait(err);
        };

        for (uint32_t w = 0; w < warmup; ++w) {
            if (!run_once(false)) return false;
        }

        std::vector<double> raw_ms;
        std::vector<double> net_ms;
        raw_ms.reserve(iters);
        net_ms.reserve(iters);

        for (uint32_t it = 0; it < iters; ++it) {
            if (!run_once(true)) return false;
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 3, ticks) || ticks[2] <= ticks[1] || ticks[2] <= ticks[0]) {
                err = "Invalid counter heap timestamps";
                return false;
            }
            raw_ms.push_back(ctx.ticks_to_ms(ticks[2] - ticks[1]));
            net_ms.push_back(ctx.ticks_to_ms(ticks[2] - ticks[0]));
        }

        out_raw_ms = median_val(raw_ms);
        out_net_ms = has_pre ? median_val(net_ms) : out_raw_ms;
        return true;
    }
}

std::string build_json(const DeviceSummary& info,
                       bool full_mode,
                       uint32_t warmup,
                       uint32_t iters,
                       const std::vector<BenchRow>& rows) {
    constexpr double kKillSwitchThresholdTops = 35.0;

    double peak_pqa8_net = 0.0;
    double peak_pqa8_raw = 0.0;
    std::string best_pqa8_cfg;
    double peak_bf16 = 0.0;
    double peak_w8a8_net = 0.0;
    double peak_w8a8_raw = 0.0;
    double peak_qa8_tgi8_net = 0.0;
    double peak_qa8_tgi8_raw = 0.0;
    double peak_bf16_int4_tgd = 0.0;
    double peak_mxfp4_net = 0.0;
    double peak_qmv4_mxfp4_gbps = 0.0;
    double peak_qmv4_qa8_gbps = 0.0;
    double peak_qmv4_pqa8_gbps = 0.0;
    double peak_qmv8_int8_gbps = 0.0;

    for (const auto& r : rows) {
        if (r.kind == "prefill") {
            if (r.path == "pqa8_longk") {
                if (r.net_tops > peak_pqa8_net) {
                    peak_pqa8_net = r.net_tops;
                    std::ostringstream oss;
                    oss << r.variant << "_g" << r.group_size
                        << "_M" << r.M << "_N" << r.N << "_K" << r.K;
                    best_pqa8_cfg = oss.str();
                }
                peak_pqa8_raw = std::max(peak_pqa8_raw, r.raw_tops);
            } else if (r.path == "bf16") {
                peak_bf16 = std::max(peak_bf16, r.net_tops);
            } else if (r.path == "w8a8_int8") {
                peak_w8a8_net = std::max(peak_w8a8_net, r.net_tops);
                peak_w8a8_raw = std::max(peak_w8a8_raw, r.raw_tops);
            } else if (r.path == "qa8_tgi8") {
                peak_qa8_tgi8_net = std::max(peak_qa8_tgi8_net, r.net_tops);
                peak_qa8_tgi8_raw = std::max(peak_qa8_tgi8_raw, r.raw_tops);
            } else if (r.path == "bf16_int4_tgd") {
                peak_bf16_int4_tgd = std::max(peak_bf16_int4_tgd, r.net_tops);
            } else if (r.path == "mxfp4_a16_inline") {
                peak_mxfp4_net = std::max(peak_mxfp4_net, r.net_tops);
            }
        } else {
            if (r.path == "qmv4_mxfp4") peak_qmv4_mxfp4_gbps = std::max(peak_qmv4_mxfp4_gbps, r.eff_gbps);
            else if (r.path == "qmv4_qa8") peak_qmv4_qa8_gbps = std::max(peak_qmv4_qa8_gbps, r.eff_gbps);
            else if (r.path == "qmv4_pqa8") peak_qmv4_pqa8_gbps = std::max(peak_qmv4_pqa8_gbps, r.eff_gbps);
            else if (r.path == "qmv8_int8") peak_qmv8_int8_gbps = std::max(peak_qmv8_int8_gbps, r.eff_gbps);
        }
    }

    const char* verdict = (peak_pqa8_net >= kKillSwitchThresholdTops) ? "GO" : "NO-GO";

    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n";
    os << "  \"benchmark\": \"w1_pqa8_roofline\",\n";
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
    os << "  \"pqa8_kill_switch\": {\n";
    os << "    \"peak_pqa8_net_tops\": " << peak_pqa8_net << ",\n";
    os << "    \"peak_pqa8_raw_tops\": " << peak_pqa8_raw << ",\n";
    os << "    \"threshold_tops\": " << kKillSwitchThresholdTops << ",\n";
    os << "    \"verdict\": \"" << verdict << "\",\n";
    os << "    \"best_pqa8_config\": \"" << best_pqa8_cfg << "\"\n";
    os << "  },\n";
    os << "  \"summary_peaks\": {\n";
    os << "    \"bf16_tflops\": " << peak_bf16 << ",\n";
    os << "    \"w8a8_int8_raw_tops\": " << peak_w8a8_raw << ",\n";
    os << "    \"w8a8_int8_net_tops\": " << peak_w8a8_net << ",\n";
    os << "    \"bf16_int4_tgd_tflops\": " << peak_bf16_int4_tgd << ",\n";
    os << "    \"qa8_tgi8_raw_tops\": " << peak_qa8_tgi8_raw << ",\n";
    os << "    \"qa8_tgi8_net_tops\": " << peak_qa8_tgi8_net << ",\n";
    os << "    \"mxfp4_a16_inline_net_tflops\": " << peak_mxfp4_net << ",\n";
    os << "    \"pqa8_longk_raw_tops\": " << peak_pqa8_raw << ",\n";
    os << "    \"pqa8_longk_net_tops\": " << peak_pqa8_net << ",\n";
    os << "    \"qmv4_mxfp4_gbps\": " << peak_qmv4_mxfp4_gbps << ",\n";
    os << "    \"qmv4_qa8_gbps\": " << peak_qmv4_qa8_gbps << ",\n";
    os << "    \"qmv4_pqa8_gbps\": " << peak_qmv4_pqa8_gbps << ",\n";
    os << "    \"qmv8_int8_gbps\": " << peak_qmv8_int8_gbps << "\n";
    os << "  },\n";
    os << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {"
           << "\"kind\":\"" << r.kind << "\","
           << "\"path\":\"" << r.path << "\","
           << "\"variant\":\"" << r.variant << "\","
           << "\"group_size\":" << r.group_size << ","
           << "\"M\":" << r.M << ","
           << "\"N\":" << r.N << ","
           << "\"K\":" << r.K << ","
           << "\"S_elems\":" << r.S_elems << ","
           << "\"raw_median_ms\":" << r.raw_median_ms << ","
           << "\"net_median_ms\":" << r.net_median_ms << ","
           << "\"raw_tops\":" << r.raw_tops << ","
           << "\"net_tops\":" << r.net_tops << ","
           << "\"eff_gbps\":" << r.eff_gbps << ","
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
                             "Usage: w1_pqa8_roofline [--quick|--full] [--warmup N] [--iters N] [--json-out path]\n");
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

        W1Pipelines pipes;
        if (!pipes.compile(ctx, err)) {
            std::fprintf(stderr, "Pipeline compile failed: %s\n", err.c_str());
            return 1;
        }

        const std::vector<uint32_t> prefill_m = full_mode
            ? std::vector<uint32_t>{128, 512, 2048}
            : std::vector<uint32_t>{128, 512};
        const std::vector<uint32_t> decode_m = {1, 2, 4, 8};
        const std::vector<ShapeNK> nk_list = full_mode
            ? std::vector<ShapeNK>{{4096, 4096}, {11008, 4096}, {4096, 2880}}
            : std::vector<ShapeNK>{{4096, 4096}, {4096, 2880}};

        const uint32_t max_M = *std::max_element(prefill_m.begin(), prefill_m.end());
        uint32_t max_N = 0, max_K = 0;
        for (const auto& nk : nk_list) {
            max_N = std::max(max_N, nk.N);
            max_K = std::max(max_K, nk.K);
        }
        const uint32_t max_S4 = grain_s_elems_4bit(max_K);
        const uint32_t max_S8 = grain_s_elems_8bit(max_K);
        const uint32_t max_sc4 = grain_scale_stride_ue8m0(max_S4);
        const uint32_t max_g64 = max_K / 64u;

        // Allocate all buffers once (zero allocation inside timing loops)
        id<MTLBuffer> bufX_bf16 = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_K * 2u, "X_bf16");
        id<MTLBuffer> bufX_half = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_K * 2u, "X_half");
        id<MTLBuffer> bufRowS   = ctx.alloc_buffer(static_cast<size_t>(max_M) * 4u, "X_row_scale");
        id<MTLBuffer> bufA_i8   = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_S8, "A_i8");
        id<MTLBuffer> bufXs_g64 = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_g64 * 4u, "X_scales_g64");
        id<MTLBuffer> bufXsum   = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_g64 * 4u, "X_sums_g64");

        id<MTLBuffer> bufB_bf16 = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_K * 2u, "B_bf16");
        id<MTLBuffer> bufB_i8   = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_S8, "B_i8");
        id<MTLBuffer> bufB_s1   = ctx.alloc_buffer(static_cast<size_t>(max_N) * 4u, "B_s1");
        id<MTLBuffer> bufB_u4   = ctx.alloc_buffer(static_cast<size_t>(max_N) * (max_S4 / 2u), "B_u4");
        id<MTLBuffer> bufB_sc4  = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_sc4, "B_ue8m0");
        id<MTLBuffer> bufWs_h   = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_g64 * 2u, "W_scales_h");
        id<MTLBuffer> bufWb_h   = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_g64 * 2u, "W_biases_h");
        id<MTLBuffer> bufB_s2   = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_g64, "B_s2");
        id<MTLBuffer> bufB_z2   = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_g64, "B_z2");

        id<MTLBuffer> bufC      = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_N * 4u, "C");
        id<MTLBuffer> bufPrepP  = ctx.alloc_buffer(sizeof(GrainActPrepParams), "prep_params");
        id<MTLBuffer> bufGemmP  = ctx.alloc_buffer(sizeof(GrainGemmParams), "gemm_params");
        id<MTLBuffer> bufQa8P   = ctx.alloc_buffer(sizeof(GrainQa8Params), "qa8_params");
        id<MTLBuffer> bufPqa8P  = ctx.alloc_buffer(sizeof(GrainPqa8Params), "pqa8_params");
        id<MTLBuffer> bufQmvP   = ctx.alloc_buffer(sizeof(GrainQmvParams), "qmv_params");
        ctx.commit_residency();

        // Populate finite non-zero benchmark inputs
        {
            const uint16_t bf_val = float_to_bf16(0.5f);
            auto* px = static_cast<uint16_t*>(bufX_bf16.contents);
            for (size_t i = 0; i < static_cast<size_t>(max_M) * max_K; ++i) px[i] = bf_val;
            auto* pb = static_cast<uint16_t*>(bufB_bf16.contents);
            for (size_t i = 0; i < static_cast<size_t>(max_N) * max_K; ++i) pb[i] = bf_val;
            auto* ph = static_cast<uint16_t*>(bufX_half.contents);
            const uint16_t fp16_val = float_to_fp16(0.5f);
            for (size_t i = 0; i < static_cast<size_t>(max_M) * max_K; ++i) ph[i] = fp16_val;
            auto* prs = static_cast<float*>(bufRowS.contents);
            for (size_t i = 0; i < max_M; ++i) prs[i] = 0.01f;
            std::memset(bufA_i8.contents, 5, static_cast<size_t>(max_M) * max_S8);
            std::memset(bufB_i8.contents, 3, static_cast<size_t>(max_N) * max_S8);
            auto* ps1 = static_cast<float*>(bufB_s1.contents);
            for (size_t i = 0; i < max_N; ++i) ps1[i] = 0.01f;
            std::memset(bufB_u4.contents, 0x95, static_cast<size_t>(max_N) * (max_S4 / 2u));
            std::memset(bufB_sc4.contents, 127, static_cast<size_t>(max_N) * max_sc4);
            std::memset(bufB_s2.contents, 7, static_cast<size_t>(max_N) * max_g64);
            std::memset(bufB_z2.contents, 8, static_cast<size_t>(max_N) * max_g64);
            auto* pws = static_cast<uint16_t*>(bufWs_h.contents);
            auto* pwb = static_cast<uint16_t*>(bufWb_h.contents);
            for (size_t i = 0; i < static_cast<size_t>(max_N) * max_g64; ++i) {
                pws[i] = float_to_fp16(0.05f);
                pwb[i] = float_to_fp16(-0.02f);
            }
        }

        std::vector<BenchRow> rows;
        auto noop_pre = [](id<MTL4ComputeCommandEncoder>) {};

        // -------------------------------------------------------------------
        // 1) Prefill GEMM Roofline Sweep
        // -------------------------------------------------------------------
        for (const auto& nk : nk_list) {
            const uint32_t N = nk.N;
            const uint32_t K = nk.K;
            const uint32_t S4 = grain_s_elems_4bit(K);
            const uint32_t S8 = grain_s_elems_8bit(K);
            const uint32_t sc4 = grain_scale_stride_ue8m0(S4);
            const uint32_t g64 = K / 64u;

            for (uint32_t M : prefill_m) {
                const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

                auto record = [&](const std::string& path,
                                  const std::string& variant,
                                  uint32_t group_size,
                                  uint32_t s_elems,
                                  uint64_t bytes_moved,
                                  double raw_ms,
                                  double net_ms) {
                    BenchRow r;
                    r.kind = "prefill";
                    r.path = path;
                    r.variant = variant;
                    r.group_size = group_size;
                    r.M = M; r.N = N; r.K = K;
                    r.S_elems = s_elems;
                    r.raw_median_ms = raw_ms;
                    r.net_median_ms = net_ms;
                    r.raw_tops = (ops / (raw_ms * 1e-3)) * 1e-12;
                    r.net_tops = (ops / (net_ms * 1e-3)) * 1e-12;
                    r.eff_gbps = (static_cast<double>(bytes_moved) / (net_ms * 1e-3)) * 1e-9;
                    r.bytes_moved = bytes_moved;
                    rows.push_back(r);
                };

                // (a) BF16 reference baseline
                for (const auto& t : kStdTiles) {
                    GrainGemmParams gp{M, N, K, K, K, N, 0u, 0u};
                    std::memcpy(bufGemmP.contents, &gp, sizeof(gp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = std::string("gemm_bf16_") + t.name;
                    if (!measure_dispatch(ctx, false, warmup, iters, noop_pre,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_bf16.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:3];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                                  grain_div_ceil_u32(M, t.tm), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "bf16 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bm = static_cast<uint64_t>(M) * K * 2 +
                                        static_cast<uint64_t>(N) * K * 2 +
                                        static_cast<uint64_t>(M) * N * 4;
                    record("bf16", t.name, 0u, K, bm, raw_ms, net_ms);
                }

                // (b) W8A8 INT8 (raw + net with act_quant_int8_per_row)
                for (const auto& t : kStdTiles) {
                    GrainActPrepParams pp{M, K, K, S8, 1u, 0u, 0u, 0u};
                    GrainGemmParams gp{M, N, K, S8, S8, N, 0u, 0u};
                    std::memcpy(bufPrepP.contents, &pp, sizeof(pp));
                    std::memcpy(bufGemmP.contents, &gp, sizeof(gp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = std::string("gemm_w8a8_int8_") + t.name;
                    if (!measure_dispatch(ctx, true, warmup, iters,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos["act_quant_int8_per_row"]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        },
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_i8.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufB_s1.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                            [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                                  grain_div_ceil_u32(M, t.tm), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "w8a8_int8 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bm = static_cast<uint64_t>(M) * K * 2 +
                                        static_cast<uint64_t>(N) * S8 +
                                        static_cast<uint64_t>(N) * 4 +
                                        static_cast<uint64_t>(M) * N * 4;
                    record("w8a8_int8", t.name, 0u, S8, bm, raw_ms, net_ms);
                }

                // (c) BF16-INT4 TG-dequant baseline
                for (const auto& t : kStdTiles) {
                    GrainQa8Params qp{M, N, K, K, S4, N, 64u, g64};
                    std::memcpy(bufQa8P.contents, &qp, sizeof(qp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = std::string("gemm_bf16_int4_tgdequant_") + t.name;
                    if (!measure_dispatch(ctx, false, warmup, iters, noop_pre,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufWs_h.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufWb_h.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                            [ctx.arg_table setAddress:bufQa8P.gpuAddress atIndex:5];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                                  grain_div_ceil_u32(M, t.tm), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "bf16_int4_tgd failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bm = static_cast<uint64_t>(M) * K * 2 +
                                        static_cast<uint64_t>(N) * (S4 / 2) +
                                        static_cast<uint64_t>(N) * g64 * 4 +
                                        static_cast<uint64_t>(M) * N * 4;
                    record("bf16_int4_tgd", t.name, 64u, S4, bm, raw_ms, net_ms);
                }

                // (d) QA8 staged TG-int8 NAX (raw + net with act_quant_int8_g64)
                for (const auto& t : kQa8Tiles) {
                    GrainActPrepParams pp{M, K, K, S8, g64, 64u, 0u, 0u};
                    GrainQa8Params qp{M, N, K, S8, S4, N, 64u, g64};
                    std::memcpy(bufPrepP.contents, &pp, sizeof(pp));
                    std::memcpy(bufQa8P.contents, &qp, sizeof(qp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = std::string("gemm_qa8_tgi8_") + t.name;
                    if (!measure_dispatch(ctx, true, warmup, iters,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos["act_quant_int8_g64"]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufXs_g64.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:4];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(S8 / 64u, 4u), M, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        },
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufXs_g64.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufWs_h.gpuAddress atIndex:4];
                            [ctx.arg_table setAddress:bufWb_h.gpuAddress atIndex:5];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
                            [ctx.arg_table setAddress:bufQa8P.gpuAddress atIndex:7];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                                  grain_div_ceil_u32(M, t.tm), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "qa8_tgi8 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bm = static_cast<uint64_t>(M) * K * 2 +
                                        static_cast<uint64_t>(N) * (S4 / 2) +
                                        static_cast<uint64_t>(N) * g64 * 4 +
                                        static_cast<uint64_t>(M) * N * 4;
                    record("qa8_tgi8", t.name, 64u, S4, bm, raw_ms, net_ms);
                }

                // (e) MXFP4 W4A16 inline (raw + net with act_prescale_half)
                for (const auto& t : kStdTiles) {
                    GrainActPrepParams pp{M, K, K, K, 1u, 0u, 0u, 0u};
                    GrainGemmParams gp{M, N, K, K, S4, N, 0u, sc4};
                    std::memcpy(bufPrepP.contents, &pp, sizeof(pp));
                    std::memcpy(bufGemmP.contents, &gp, sizeof(gp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = std::string("gemm_mxfp4_a16_inline_") + t.name;
                    if (!measure_dispatch(ctx, true, warmup, iters,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos["act_prescale_half"]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufX_half.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        },
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_half.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufB_sc4.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                            [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                                  grain_div_ceil_u32(M, t.tm), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "mxfp4_a16_inline failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bm = static_cast<uint64_t>(M) * K * 2 +
                                        static_cast<uint64_t>(N) * (S4 / 2) +
                                        static_cast<uint64_t>(N) * sc4 +
                                        static_cast<uint64_t>(M) * N * 4;
                    record("mxfp4_a16_inline", t.name, 32u, S4, bm, raw_ms, net_ms);
                }

                // (f) PQA8 long-K W4A8 (raw + net with act_quant_int8_per_row, G=64 & G=128)
                std::vector<uint32_t> groups = {64u};
                if ((K % 128u) == 0u) groups.push_back(128u);
                for (uint32_t G : groups) {
                    const uint32_t ng = K / G;
                    for (const auto& t : kPqa8Tiles) {
                        GrainActPrepParams pp{M, K, K, S8, 1u, 0u, 0u, 0u};
                        GrainPqa8Params qp{M, N, K, S8, S4, N, G, ng};
                        std::memcpy(bufPrepP.contents, &pp, sizeof(pp));
                        std::memcpy(bufPqa8P.contents, &qp, sizeof(qp));
                        double raw_ms = 0.0, net_ms = 0.0;
                        const std::string fn = std::string("gemm_w4a8_longk_") + t.name;
                        if (!measure_dispatch(ctx, true, warmup, iters,
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pipes.psos["act_quant_int8_per_row"]];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            },
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pipes.psos[fn]];
                                [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufB_s1.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufB_s2.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufB_z2.gpuAddress atIndex:5];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
                                [ctx.arg_table setAddress:bufPqa8P.gpuAddress atIndex:7];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                                      grain_div_ceil_u32(M, t.tm), 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }, raw_ms, net_ms, err)) {
                            std::fprintf(stderr, "pqa8_longk failed: %s\n", err.c_str());
                            return 1;
                        }
                        const uint64_t bm = static_cast<uint64_t>(M) * K * 2 +
                                            static_cast<uint64_t>(N) * (S4 / 2) +
                                            static_cast<uint64_t>(N) * 4 +
                                            static_cast<uint64_t>(N) * ng * 2 +
                                            static_cast<uint64_t>(M) * N * 4;
                        record("pqa8_longk", t.name, G, S4, bm, raw_ms, net_ms);
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // 2) Decode QMV Effective Bandwidth Sweep (M in {1, 2, 4, 8})
        // -------------------------------------------------------------------
        for (const auto& nk : nk_list) {
            const uint32_t N = nk.N;
            const uint32_t K = nk.K;
            const uint32_t S4 = grain_s_elems_4bit(K);
            const uint32_t S8 = grain_s_elems_8bit(K);
            const uint32_t sc4 = grain_scale_stride_ue8m0(S4);
            const uint32_t g64 = K / 64u;

            for (uint32_t M : decode_m) {
                const uint32_t bm_sel = (M == 1) ? 1u : (M == 2) ? 2u : (M <= 4) ? 4u : 8u;
                const std::string bm_lbl = "bm" + std::to_string(bm_sel);
                const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

                auto record_dec = [&](const std::string& path,
                                      uint32_t group_size,
                                      uint32_t s_elems,
                                      uint64_t bytes_moved,
                                      double ms) {
                    BenchRow r;
                    r.kind = "decode";
                    r.path = path;
                    r.variant = bm_lbl;
                    r.group_size = group_size;
                    r.M = M; r.N = N; r.K = K;
                    r.S_elems = s_elems;
                    r.raw_median_ms = ms;
                    r.net_median_ms = ms;
                    r.raw_tops = (ops / (ms * 1e-3)) * 1e-12;
                    r.net_tops = r.raw_tops;
                    r.eff_gbps = (static_cast<double>(bytes_moved) / (ms * 1e-3)) * 1e-9;
                    r.bytes_moved = bytes_moved;
                    rows.push_back(r);
                };

                // qmv4_mxfp4
                {
                    GrainQmvParams qp{M, N, K, K, S4, N, sc4, 32u};
                    std::memcpy(bufQmvP.contents, &qp, sizeof(qp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = "qmv4_mxfp4_" + bm_lbl;
                    if (!measure_dispatch(ctx, false, warmup, iters, noop_pre,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufB_sc4.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufQmvP.gpuAddress atIndex:4];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u),
                                                                  grain_div_ceil_u32(M, bm_sel), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "qmv4_mxfp4 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bytes = static_cast<uint64_t>(M) * K * 2 +
                                           static_cast<uint64_t>(N) * (S4 / 2) +
                                           static_cast<uint64_t>(N) * sc4 +
                                           static_cast<uint64_t>(M) * N * 4;
                    record_dec("qmv4_mxfp4", 32u, S4, bytes, raw_ms);
                }

                // qmv4_qa8
                {
                    GrainQmvParams qp{M, N, K, K, S4, N, g64, 64u};
                    std::memcpy(bufQmvP.contents, &qp, sizeof(qp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = "qmv4_qa8_" + bm_lbl;
                    if (!measure_dispatch(ctx, false, warmup, iters, noop_pre,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufWs_h.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufWb_h.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                            [ctx.arg_table setAddress:bufQmvP.gpuAddress atIndex:5];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u),
                                                                  grain_div_ceil_u32(M, bm_sel), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "qmv4_qa8 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bytes = static_cast<uint64_t>(M) * K * 2 +
                                           static_cast<uint64_t>(N) * (S4 / 2) +
                                           static_cast<uint64_t>(N) * g64 * 4 +
                                           static_cast<uint64_t>(M) * N * 4;
                    record_dec("qmv4_qa8", 64u, S4, bytes, raw_ms);
                }

                // qmv4_pqa8 (G=64, plus G=128 if K%128==0)
                std::vector<uint32_t> groups = {64u};
                if ((K % 128u) == 0u) groups.push_back(128u);
                for (uint32_t G : groups) {
                    const uint32_t ng = K / G;
                    GrainPqa8Params qp{M, N, K, K, S4, N, G, ng};
                    std::memcpy(bufPqa8P.contents, &qp, sizeof(qp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = "qmv4_pqa8_" + bm_lbl;
                    if (!measure_dispatch(ctx, false, warmup, iters, noop_pre,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_u4.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufB_s1.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufB_s2.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufB_z2.gpuAddress atIndex:4];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:5];
                            [ctx.arg_table setAddress:bufPqa8P.gpuAddress atIndex:6];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u),
                                                                  grain_div_ceil_u32(M, bm_sel), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "qmv4_pqa8 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bytes = static_cast<uint64_t>(M) * K * 2 +
                                           static_cast<uint64_t>(N) * (S4 / 2) +
                                           static_cast<uint64_t>(N) * 4 +
                                           static_cast<uint64_t>(N) * ng * 2 +
                                           static_cast<uint64_t>(M) * N * 4;
                    record_dec("qmv4_pqa8", G, S4, bytes, raw_ms);
                }

                // qmv8_int8
                {
                    GrainQmvParams qp{M, N, K, K, S8, N, 1u, 0u};
                    std::memcpy(bufQmvP.contents, &qp, sizeof(qp));
                    double raw_ms = 0.0, net_ms = 0.0;
                    const std::string fn = "qmv8_int8_" + bm_lbl;
                    if (!measure_dispatch(ctx, false, warmup, iters, noop_pre,
                        [&](id<MTL4ComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pipes.psos[fn]];
                            [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                            [ctx.arg_table setAddress:bufB_i8.gpuAddress atIndex:1];
                            [ctx.arg_table setAddress:bufB_s1.gpuAddress atIndex:2];
                            [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
                            [ctx.arg_table setAddress:bufQmvP.gpuAddress atIndex:4];
                            [enc setArgumentTable:ctx.arg_table];
                            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 4u),
                                                                  grain_div_ceil_u32(M, bm_sel), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }, raw_ms, net_ms, err)) {
                        std::fprintf(stderr, "qmv8_int8 failed: %s\n", err.c_str());
                        return 1;
                    }
                    const uint64_t bytes = static_cast<uint64_t>(M) * K * 2 +
                                           static_cast<uint64_t>(N) * S8 +
                                           static_cast<uint64_t>(N) * 4 +
                                           static_cast<uint64_t>(M) * N * 4;
                    record_dec("qmv8_int8", 0u, S8, bytes, raw_ms);
                }
            }
        }

        const std::string json_str = build_json(ctx.info, full_mode, warmup, iters, rows);
        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            if (!ofs) {
                std::fprintf(stderr, "Failed to open --json-out: %s\n", json_out.c_str());
                return 1;
            }
            ofs << json_str;
        }
        std::cout << json_str;
        return 0;
    }
}
