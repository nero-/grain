#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/linear.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace grain;
using namespace grain::ref;

namespace {

struct TileCfg {
    const char* name;
    uint32_t tm;
    uint32_t tn;
};

constexpr TileCfg kTiles[4] = {
    {"32x32",  32, 32},
    {"64x32",  64, 32},
    {"64x64",  64, 64},
    {"128x64", 128, 64},
};

struct ShapeNK {
    uint32_t N;
    uint32_t K;
};

struct RooflineRow {
    std::string path;
    std::string tile;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t S_elems = 0;
    double kernel_median_ms = 0.0;
    double net_median_ms = 0.0;
    double kernel_tflops = 0.0;
    double net_tflops = 0.0;
    double eff_gbps = 0.0;
    uint64_t bytes_moved = 0;
};

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

struct AllPipelines {
    std::map<std::string, id<MTLComputePipelineState>> psos;

    bool compile(Metal4Context& ctx, std::string& err) {
        auto add_tiles = [&](const char* file, const std::string& prefix) -> bool {
            id<MTLLibrary> lib = ctx.compile_file(file, err);
            if (!lib) return false;
            for (const auto& t : kTiles) {
                std::string fn = prefix + "_" + t.name;
                id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, 128u, err);
                if (!pso) return false;
                psos[fn] = pso;
            }
            return true;
        };
        auto add_one = [&](const char* file, const std::string& fn, uint32_t req_tg) -> bool {
            id<MTLLibrary> lib = ctx.compile_file(file, err);
            if (!lib) return false;
            id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, req_tg, err);
            if (!pso) return false;
            psos[fn] = pso;
            return true;
        };

        if (!add_tiles("kernels/linear/gemm_bf16.metal", "gemm_bf16")) return false;
        if (!add_tiles("kernels/linear/gemm_fp16.metal", "gemm_fp16")) return false;
        if (!add_tiles("kernels/linear/gemm_int8.metal", "gemm_int8")) return false;
        if (!add_one("kernels/linear/act_quant_int8_g64.metal", "act_quant_int8_g64", 128u)) return false;
        if (!add_tiles("kernels/linear/gemm_qa8.metal", "gemm_qa8")) return false;

        {
            id<MTLLibrary> lib = ctx.compile_file("kernels/linear/gemm_bf16_int4.metal", err);
            if (!lib) return false;
            for (const auto& t : kTiles) {
                for (const char* pref : {"gemm_bf16_int4_direct_", "gemm_bf16_int4_tgdequant_"}) {
                    std::string fn = std::string(pref) + t.name;
                    id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, 128u, err);
                    if (!pso) return false;
                    psos[fn] = pso;
                }
            }
        }

        if (!add_one("kernels/linear/act_prescale_half.metal", "act_prescale_half", 256u)) return false;
        {
            id<MTLLibrary> lib = ctx.compile_file("kernels/linear/gemm_mxfp4_a16.metal", err);
            if (!lib) return false;
            for (const auto& t : kTiles) {
                for (const char* pref : {"gemm_mxfp4_a16_handle_", "gemm_mxfp4_a16_inline_"}) {
                    std::string fn = std::string(pref) + t.name;
                    id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, 128u, err);
                    if (!pso) return false;
                    psos[fn] = pso;
                }
            }
        }

        if (!add_one("kernels/linear/act_pack_mxfp4.metal", "act_pack_mxfp4", 128u)) return false;
        if (!add_tiles("kernels/linear/gemm_mxfp4_a4.metal", "gemm_mxfp4_a4")) return false;
        if (!add_one("kernels/linear/act_pack_mxfp8.metal", "act_pack_mxfp8", 128u)) return false;
        if (!add_tiles("kernels/linear/gemm_mxfp8_a8.metal", "gemm_mxfp8_a8")) return false;

        {
            id<MTLLibrary> lib = ctx.compile_file("kernels/linear/qmv4_mxfp4.metal", err);
            if (!lib) return false;
            for (uint32_t bm : {1u, 2u, 4u, 8u}) {
                std::string fn = "qmv4_mxfp4_bm" + std::to_string(bm);
                id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, 128u, err);
                if (!pso) return false;
                psos[fn] = pso;
            }
        }
        {
            id<MTLLibrary> lib = ctx.compile_file("kernels/linear/qmv4_qa8.metal", err);
            if (!lib) return false;
            for (uint32_t bm : {1u, 2u, 4u, 8u}) {
                std::string fn = "qmv4_qa8_bm" + std::to_string(bm);
                id<MTLComputePipelineState> pso = ctx.build_pso(lib, fn, 128u, err);
                if (!pso) return false;
                psos[fn] = pso;
            }
        }
        return true;
    }
};

// Reusable timing helper: runs warmup + timed iterations with optional pre-pass.
// Records timestamps at [0]=start_total, [1]=start_kernel, [2]=end_total.
template <typename EncodePre, typename EncodeKernel>
bool measure_dispatch(Metal4Context& ctx,
                      bool has_pre,
                      uint32_t warmup,
                      uint32_t iters,
                      EncodePre&& encode_pre,
                      EncodeKernel&& encode_kernel,
                      double& out_kern_ms,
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
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
            }
            if (has_pre) {
                encode_pre(enc);
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
            }
            encode_kernel(enc);
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:2];
            }
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            return ctx.submit_and_wait(err);
        };

        for (uint32_t w = 0; w < warmup; ++w) {
            if (!run_once(false)) return false;
        }

        std::vector<double> kern_ms;
        std::vector<double> net_ms;
        kern_ms.reserve(iters);
        net_ms.reserve(iters);

        for (uint32_t it = 0; it < iters; ++it) {
            if (!run_once(true)) return false;
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 3, ticks) || ticks[2] <= ticks[1] || ticks[2] <= ticks[0]) {
                err = "Invalid counter heap timestamps";
                return false;
            }
            kern_ms.push_back(ctx.ticks_to_ms(ticks[2] - ticks[1]));
            net_ms.push_back(ctx.ticks_to_ms(ticks[2] - ticks[0]));
        }

        out_kern_ms = median_val(kern_ms);
        out_net_ms = has_pre ? median_val(net_ms) : out_kern_ms;
        return true;
    }
}

struct CrossoverEntry {
    std::string family;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t m_cross = 0; // smallest M where matmul2d beats qmv4 (0 if not crossed in sweep)
    std::string winning_gemm_path;
    std::string winning_gemm_tile;
};

std::vector<CrossoverEntry> compute_crossovers(const std::vector<RooflineRow>& rows,
                                               const std::vector<ShapeNK>& nk_list,
                                               const std::vector<uint32_t>& m_list) {
    struct FamilySpec {
        const char* name;
        const char* qmv_path;
        std::vector<std::string> gemm_paths;
    };
    const FamilySpec families[2] = {
        {"mxfp4", "qmv4_mxfp4", {"p6b_mxfp4_a16_inl", "p6a_mxfp4_a16_hdl", "p7_mxfp4_a4"}},
        {"qa8",   "qmv4_qa8",   {"p4_qa8", "p5b_bf16_int4_tgd", "p5a_bf16_int4_dir"}},
    };
    std::vector<CrossoverEntry> out;
    for (const auto& nk : nk_list) {
        for (const auto& fam : families) {
            CrossoverEntry entry{fam.name, nk.N, nk.K, 0, "", ""};
            for (uint32_t M : m_list) {
                double best_qmv = 1e30;
                double best_gemm = 1e30;
                std::string best_gp, best_gt;
                for (const auto& r : rows) {
                    if (r.M != M || r.N != nk.N || r.K != nk.K) continue;
                    if (r.path == fam.qmv_path) {
                        best_qmv = std::min(best_qmv, r.net_median_ms);
                    } else {
                        for (const auto& gp : fam.gemm_paths) {
                            if (r.path == gp && r.net_median_ms < best_gemm) {
                                best_gemm = r.net_median_ms;
                                best_gp = r.path;
                                best_gt = r.tile;
                            }
                        }
                    }
                }
                if (best_qmv < 1e29 && best_gemm < 1e29 && best_gemm < best_qmv) {
                    entry.m_cross = M;
                    entry.winning_gemm_path = best_gp;
                    entry.winning_gemm_tile = best_gt;
                    break;
                }
            }
            out.push_back(entry);
        }
    }
    return out;
}

void write_json(const std::string& path,
                const DeviceSummary& info,
                bool full_mode,
                uint32_t warmup,
                uint32_t iters,
                const std::vector<RooflineRow>& rows,
                const std::vector<CrossoverEntry>& crossovers) {
    std::ofstream ofs(path);
    ofs << "{\n";
    ofs << "  \"benchmark\": \"m0_2_matmul_roofline\",\n";
    ofs << "  \"mode\": \"" << (full_mode ? "full" : "quick") << "\",\n";
    ofs << "  \"device\": {\n";
    ofs << "    \"name\": \"" << info.name << "\",\n";
    ofs << "    \"supports_metal4\": " << (info.supports_metal4 ? "true" : "false") << ",\n";
    ofs << "    \"supports_apple10_nax\": " << (info.supports_apple10_nax ? "true" : "false") << ",\n";
    ofs << "    \"recommended_max_working_set_bytes\": " << info.recommended_max_working_set_bytes << ",\n";
    ofs << "    \"timestamp_frequency_hz\": " << info.timestamp_frequency_hz << "\n";
    ofs << "  },\n";
    ofs << "  \"warmup\": " << warmup << ",\n";
    ofs << "  \"iters\": " << iters << ",\n";
    ofs << "  \"crossovers\": [\n";
    for (size_t i = 0; i < crossovers.size(); ++i) {
        const auto& c = crossovers[i];
        ofs << "    {"
            << "\"family\":\"" << c.family << "\","
            << "\"N\":" << c.N << ","
            << "\"K\":" << c.K << ","
            << "\"m_cross\":" << c.m_cross << ","
            << "\"winning_gemm_path\":\"" << c.winning_gemm_path << "\","
            << "\"winning_gemm_tile\":\"" << c.winning_gemm_tile << "\""
            << "}" << (i + 1 < crossovers.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {"
            << "\"path\":\"" << r.path << "\","
            << "\"tile\":\"" << r.tile << "\","
            << "\"M\":" << r.M << ","
            << "\"N\":" << r.N << ","
            << "\"K\":" << r.K << ","
            << "\"S_elems\":" << r.S_elems << ","
            << "\"kernel_median_ms\":" << r.kernel_median_ms << ","
            << "\"net_median_ms\":" << r.net_median_ms << ","
            << "\"kernel_tflops\":" << r.kernel_tflops << ","
            << "\"net_tflops\":" << r.net_tflops << ","
            << "\"eff_gbps\":" << r.eff_gbps << ","
            << "\"bytes_moved\":" << r.bytes_moved
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool full_mode = false;
        uint32_t warmup = 0;
        uint32_t iters = 0;
        std::string json_out;
        std::set<std::string> path_filter;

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
            } else if (arg == "--paths" && i + 1 < argc) {
                std::istringstream iss(argv[++i]);
                std::string tok;
                while (std::getline(iss, tok, ',')) {
                    if (!tok.empty()) path_filter.insert(tok);
                }
            } else if (arg == "--help" || arg == "-h") {
                std::printf("Usage: m0_matmul_roofline [--quick|--full] [--warmup N] [--iters N] [--paths p1,p2] [--json-out path]\n");
                return 0;
            }
        }
        if (warmup == 0) warmup = full_mode ? 5u : 2u;
        if (iters == 0) iters = full_mode ? 20u : 5u;

        auto want_path = [&](const std::string& p) {
            return path_filter.empty() || path_filter.count(p) > 0;
        };

        std::string root = resolve_grain_root(argc > 0 ? argv[0] : nullptr);
        Metal4Context ctx;
        std::string err;
        if (!ctx.init(root, 64, err)) {
            std::fprintf(stderr, "Metal4Context init failed: %s\n", err.c_str());
            return 1;
        }

        AllPipelines pipes;
        if (!pipes.compile(ctx, err)) {
            std::fprintf(stderr, "Pipeline compile failed: %s\n", err.c_str());
            return 1;
        }

        std::vector<uint32_t> m_list = full_mode
            ? std::vector<uint32_t>{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048, 4096}
            : std::vector<uint32_t>{1, 64, 512};
        std::vector<ShapeNK> nk_list = full_mode
            ? std::vector<ShapeNK>{{4096, 4096}, {5120, 5120}, {11008, 4096}, {4096, 2880}}
            : std::vector<ShapeNK>{{4096, 4096}, {4096, 2880}};
        std::vector<TileCfg> tile_list = full_mode
            ? std::vector<TileCfg>{kTiles[0], kTiles[1], kTiles[2], kTiles[3]}
            : std::vector<TileCfg>{kTiles[2]}; // 64x64 in quick smoke mode

        // Allocate reusable max-sized buffers once (zero allocation during timing!)
        const uint32_t max_M = *std::max_element(m_list.begin(), m_list.end());
        uint32_t max_N = 0, max_K = 0;
        for (const auto& nk : nk_list) {
            max_N = std::max(max_N, nk.N);
            max_K = std::max(max_K, nk.K);
        }
        const uint32_t max_S4 = grain_s_elems_4bit(max_K);
        const uint32_t max_S8 = grain_s_elems_8bit(max_K);
        const uint32_t max_sc4 = grain_scale_stride_ue8m0(max_S4);
        const uint32_t max_sc8 = grain_scale_stride_ue8m0(max_S8);
        const uint32_t max_g64 = max_K / 64u;

        id<MTLBuffer> bufX_bf16   = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_K * 2u, "X_bf16");
        id<MTLBuffer> bufX_half   = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_K * 2u, "X_half");
        id<MTLBuffer> bufRowS     = ctx.alloc_buffer(static_cast<size_t>(max_M) * 4u, "row_scales");
        id<MTLBuffer> bufA_i8     = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_S8, "A_i8");
        id<MTLBuffer> bufXs       = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_g64 * 4u, "X_scales");
        id<MTLBuffer> bufXsum     = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_g64 * 4u, "X_sums");
        id<MTLBuffer> bufA_fp4    = ctx.alloc_buffer(static_cast<size_t>(max_M) * (max_S4 / 2u), "A_fp4");
        id<MTLBuffer> bufA_fp4sc  = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_sc4, "A_fp4sc");
        id<MTLBuffer> bufA_fp8    = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_S8, "A_fp8");
        id<MTLBuffer> bufA_fp8sc  = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_sc8, "A_fp8sc");

        id<MTLBuffer> bufB_16     = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_K * 2u, "B_16");
        id<MTLBuffer> bufB_8      = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_S8, "B_8");
        id<MTLBuffer> bufB_8sc    = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_sc8, "B_8sc");
        id<MTLBuffer> bufB_4      = ctx.alloc_buffer(static_cast<size_t>(max_N) * (max_S4 / 2u), "B_4");
        id<MTLBuffer> bufB_4sc    = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_sc4, "B_4sc");
        id<MTLBuffer> bufWs       = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_g64 * 2u, "W_scales");
        id<MTLBuffer> bufWb       = ctx.alloc_buffer(static_cast<size_t>(max_N) * max_g64 * 2u, "W_biases");

        id<MTLBuffer> bufC        = ctx.alloc_buffer(static_cast<size_t>(max_M) * max_N * 4u, "C");
        id<MTLBuffer> bufPrepP    = ctx.alloc_buffer(sizeof(GrainActPrepParams), "prep_params");
        id<MTLBuffer> bufGemmP    = ctx.alloc_buffer(sizeof(GrainGemmParams), "gemm_params");
        id<MTLBuffer> bufQa8P     = ctx.alloc_buffer(sizeof(GrainQa8Params), "qa8_params");
        id<MTLBuffer> bufQmvP     = ctx.alloc_buffer(sizeof(GrainQmvParams), "qmv_params");
        ctx.commit_residency();

        // Populate finite non-zero data so benchmarks never hit subnormal/NaN slow paths
        {
            auto* p16 = static_cast<uint16_t*>(bufX_bf16.contents);
            uint16_t bf_one = float_to_bf16(0.5f);
            for (size_t i = 0; i < static_cast<size_t>(max_M) * max_K; ++i) p16[i] = bf_one;
            auto* ph = static_cast<uint16_t*>(bufX_half.contents);
            uint16_t fp16_one = float_to_fp16(0.5f);
            for (size_t i = 0; i < static_cast<size_t>(max_M) * max_K; ++i) ph[i] = fp16_one;
            auto* pb16 = static_cast<uint16_t*>(bufB_16.contents);
            for (size_t i = 0; i < static_cast<size_t>(max_N) * max_K; ++i) pb16[i] = bf_one;
            std::memset(bufA_i8.contents, 3, static_cast<size_t>(max_M) * max_S8);
            std::memset(bufB_8.contents, 3, static_cast<size_t>(max_N) * max_S8);
            std::memset(bufB_8sc.contents, 127, static_cast<size_t>(max_N) * max_sc8);
            std::memset(bufB_4.contents, 0x22, static_cast<size_t>(max_N) * (max_S4 / 2u));
            std::memset(bufB_4sc.contents, 127, static_cast<size_t>(max_N) * max_sc4);
            auto* pws = static_cast<uint16_t*>(bufWs.contents);
            auto* pwb = static_cast<uint16_t*>(bufWb.contents);
            for (size_t i = 0; i < static_cast<size_t>(max_N) * max_g64; ++i) {
                pws[i] = float_to_fp16(0.05f);
                pwb[i] = float_to_fp16(0.01f);
            }
        }

        std::printf("M0.2 MatMul & QMV Roofline (%s) | %s | warmup=%u iters=%u\n",
                    full_mode ? "FULL" : "QUICK", ctx.info.name.c_str(), warmup, iters);
        std::printf("%-24s %-7s %5s %5s %5s | %9s %9s | %9s %9s | %8s\n",
                    "Path", "Tile", "M", "N", "K", "Kern(ms)", "Net(ms)", "Kern(TF)", "Net(TF)", "Eff(GB/s)");

        std::vector<RooflineRow> all_rows;

        auto record = [&](const std::string& path, const std::string& tile,
                          uint32_t M, uint32_t N, uint32_t K, uint32_t S_elems,
                          uint64_t bytes_moved, double kms, double nms) {
            double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
            double ktf = (flops / (kms * 1e-3)) * 1e-12;
            double ntf = (flops / (nms * 1e-3)) * 1e-12;
            double gbps = (static_cast<double>(bytes_moved) / (nms * 1e-3)) * 1e-9;
            all_rows.push_back({path, tile, M, N, K, S_elems, kms, nms, ktf, ntf, gbps, bytes_moved});
            std::printf("%-24s %-7s %5u %5u %5u | %9.4f %9.4f | %9.2f %9.2f | %8.1f\n",
                        path.c_str(), tile.c_str(), M, N, K, kms, nms, ktf, ntf, gbps);
        };

        for (const auto& nk : nk_list) {
            const uint32_t N = nk.N;
            const uint32_t K = nk.K;
            const uint32_t S4 = grain_s_elems_4bit(K);
            const uint32_t S8 = grain_s_elems_8bit(K);
            const uint32_t sc4 = grain_scale_stride_ue8m0(S4);
            const uint32_t sc8 = grain_scale_stride_ue8m0(S8);
            const uint32_t g64 = K / 64u;

            // Create multi-plane MTLTensor handle once per (N, K) for Path 6A
            id<MTLTensor> tB_mxfp4 = ctx.create_mx_tensor_2d(
                bufB_4, 0, bufB_4sc, 0, MTLTensorDataTypeMetalFloat4E2M1, K, N, S4, err);
            if (!tB_mxfp4) {
                std::fprintf(stderr, "create_mx_tensor_2d failed: %s\n", err.c_str());
                return 1;
            }
            ctx.commit_residency();

            for (uint32_t M : m_list) {
                id<MTLTensor> tA_half = ctx.create_tensor_2d(
                    bufX_half, 0, MTLTensorDataTypeFloat16, K, M, K, err);
                if (!tA_half) {
                    std::fprintf(stderr, "create_tensor_2d failed: %s\n", err.c_str());
                    return 1;
                }
                ctx.commit_residency();

                for (const auto& t : tile_list) {
                    const MTLSize grid = MTLSizeMake(grain_div_ceil_u32(N, t.tn),
                                                     grain_div_ceil_u32(M, t.tm), 1);
                    const MTLSize tg = MTLSizeMake(128, 1, 1);
                    double kms = 0, nms = 0;

                    // Path 1: BF16
                    if (want_path("bf16")) {
                        GrainGemmParams p{M, N, K, K, K, N, 0, 0};
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_bf16_") + t.name];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_16.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = (uint64_t(M)*K + uint64_t(N)*K)*2ull + uint64_t(M)*N*4ull;
                        record("p1_bf16", t.name, M, N, K, K, bytes, kms, nms);
                    }

                    // Path 2: FP16
                    if (want_path("fp16")) {
                        GrainGemmParams p{M, N, K, K, K, N, 0, 0};
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_fp16_") + t.name];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_half.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_16.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = (uint64_t(M)*K + uint64_t(N)*K)*2ull + uint64_t(M)*N*4ull;
                        record("p2_fp16", t.name, M, N, K, K, bytes, kms, nms);
                    }

                    // Path 3: INT8
                    if (want_path("int8")) {
                        GrainGemmParams p{M, N, K, S8, S8, N, 0, 0};
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_int8_") + t.name];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_8.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*S8 + uint64_t(N)*S8 + uint64_t(M)*N*4ull;
                        record("p3_int8", t.name, M, N, K, S8, bytes, kms, nms);
                    }

                    // Path 4: QA8 (act_quant_int8_g64 + gemm_qa8)
                    if (want_path("qa8")) {
                        GrainActPrepParams prep_p{M, K, K, S8, g64, 64u, 0, 0};
                        GrainQa8Params qp{M, N, K, S8, S4, N, 64u, g64};
                        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
                        std::memcpy(bufQa8P.contents, &qp, sizeof(qp));
                        id<MTLComputePipelineState> pso_pre = pipes.psos["act_quant_int8_g64"];
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_qa8_") + t.name];
                        if (!measure_dispatch(ctx, true, warmup, iters,
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso_pre];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:4];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(S8 / 64u, 4u), M, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            },
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufA_i8.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufXs.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufXsum.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:5];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:6];
                                [ctx.arg_table setAddress:bufQa8P.gpuAddress atIndex:7];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u) + uint64_t(N)*g64*4ull + uint64_t(M)*N*4ull;
                        record("p4_qa8", t.name, M, N, K, S4, bytes, kms, nms);
                    }

                    // Path 5A: bf16 x int4b direct
                    if (want_path("bf16_int4_direct")) {
                        GrainQa8Params qp{M, N, K, K, S4, N, 64u, g64};
                        std::memcpy(bufQa8P.contents, &qp, sizeof(qp));
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_bf16_int4_direct_") + t.name];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufQa8P.gpuAddress atIndex:5];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u) + uint64_t(N)*g64*4ull + uint64_t(M)*N*4ull;
                        record("p5a_bf16_int4_dir", t.name, M, N, K, S4, bytes, kms, nms);
                    }

                    // Path 5B: bf16 x int4b tgdequant
                    if (want_path("bf16_int4_tgdequant")) {
                        GrainQa8Params qp{M, N, K, K, S4, N, 64u, g64};
                        std::memcpy(bufQa8P.contents, &qp, sizeof(qp));
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_bf16_int4_tgdequant_") + t.name];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufQa8P.gpuAddress atIndex:5];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u) + uint64_t(N)*g64*4ull + uint64_t(M)*N*4ull;
                        record("p5b_bf16_int4_tgd", t.name, M, N, K, S4, bytes, kms, nms);
                    }

                    // Path 6A: half x MXFP4 (tensor_handle)
                    if (want_path("mxfp4_a16_handle")) {
                        GrainActPrepParams prep_p{M, K, K, K, 1u, 0u, 0, 0};
                        GrainGemmParams p{M, N, K, K, S4, N, 0u, sc4};
                        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso_pre = pipes.psos["act_prescale_half"];
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_mxfp4_a16_handle_") + t.name];
                        if (!measure_dispatch(ctx, true, warmup, iters,
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso_pre];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufX_half.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            },
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setResource:tA_half.gpuResourceID atBufferIndex:0];
                                [ctx.arg_table setResource:tB_mxfp4.gpuResourceID atBufferIndex:1];
                                [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:4];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u + sc4) + uint64_t(M)*N*4ull;
                        record("p6a_mxfp4_a16_hdl", t.name, M, N, K, S4, bytes, kms, nms);
                    }

                    // Path 6B: half x MXFP4 (tensor_inline)
                    if (want_path("mxfp4_a16_inline")) {
                        GrainActPrepParams prep_p{M, K, K, K, 1u, 0u, 0, 0};
                        GrainGemmParams p{M, N, K, K, S4, N, 0u, sc4};
                        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso_pre = pipes.psos["act_prescale_half"];
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_mxfp4_a16_inline_") + t.name];
                        if (!measure_dispatch(ctx, true, warmup, iters,
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso_pre];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufX_half.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            },
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_half.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufB_4sc.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufRowS.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u + sc4) + uint64_t(M)*N*4ull;
                        record("p6b_mxfp4_a16_inl", t.name, M, N, K, S4, bytes, kms, nms);
                    }

                    // Path 7: MXFP4 x MXFP4
                    if (want_path("mxfp4_a4")) {
                        GrainActPrepParams prep_p{M, K, K, S4, sc4, 32u, 0, 0};
                        GrainGemmParams p{M, N, K, S4, S4, N, sc4, sc4};
                        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso_pre = pipes.psos["act_pack_mxfp4"];
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_mxfp4_a4_") + t.name];
                        if (!measure_dispatch(ctx, true, warmup, iters,
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso_pre];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufA_fp4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufA_fp4sc.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(sc4, 128u), M, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            },
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufA_fp4.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufA_fp4sc.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufB_4sc.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u + sc4) + uint64_t(M)*N*4ull;
                        record("p7_mxfp4_a4", t.name, M, N, K, S4, bytes, kms, nms);
                    }

                    // Path 8: MXFP8 x MXFP8
                    if (want_path("mxfp8_a8")) {
                        GrainActPrepParams prep_p{M, K, K, S8, sc8, 32u, 0, 0};
                        GrainGemmParams p{M, N, K, S8, S8, N, sc8, sc8};
                        std::memcpy(bufPrepP.contents, &prep_p, sizeof(prep_p));
                        std::memcpy(bufGemmP.contents, &p, sizeof(p));
                        id<MTLComputePipelineState> pso_pre = pipes.psos["act_pack_mxfp8"];
                        id<MTLComputePipelineState> pso = pipes.psos[std::string("gemm_mxfp8_a8_") + t.name];
                        if (!measure_dispatch(ctx, true, warmup, iters,
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso_pre];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufA_fp8.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufA_fp8sc.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufPrepP.gpuAddress atIndex:3];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(sc8, 128u), M, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            },
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufA_fp8.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufA_fp8sc.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufB_8.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufB_8sc.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufGemmP.gpuAddress atIndex:5];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S8 + sc8) + uint64_t(M)*N*4ull;
                        record("p8_mxfp8_a8", t.name, M, N, K, S8, bytes, kms, nms);
                    }
                }

                // Decode qmv4 paths for M <= 64
                if (M <= 64u) {
                    const uint32_t bm = (M == 1u) ? 1u : (M == 2u ? 2u : (M <= 4u ? 4u : 8u));
                    const std::string bm_str = "bm" + std::to_string(bm);
                    const MTLSize qgrid = MTLSizeMake(grain_div_ceil_u32(N, 4u),
                                                      grain_div_ceil_u32(M, bm), 1);
                    const MTLSize qtg = MTLSizeMake(128, 1, 1);
                    double kms = 0, nms = 0;

                    if (want_path("qmv4_mxfp4")) {
                        GrainQmvParams qp{M, N, K, K, S4, N, sc4, 32u};
                        std::memcpy(bufQmvP.contents, &qp, sizeof(qp));
                        id<MTLComputePipelineState> pso = pipes.psos["qmv4_mxfp4_" + bm_str];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufB_4sc.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufQmvP.gpuAddress atIndex:4];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:qgrid threadsPerThreadgroup:qtg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u + sc4) + uint64_t(M)*N*4ull;
                        record("qmv4_mxfp4", bm_str, M, N, K, S4, bytes, kms, nms);
                    }

                    if (want_path("qmv4_qa8")) {
                        GrainQmvParams qp{M, N, K, K, S4, N, g64, 64u};
                        std::memcpy(bufQmvP.contents, &qp, sizeof(qp));
                        id<MTLComputePipelineState> pso = pipes.psos["qmv4_qa8_" + bm_str];
                        if (!measure_dispatch(ctx, false, warmup, iters, [](id<MTL4ComputeCommandEncoder>){},
                            [&](id<MTL4ComputeCommandEncoder> enc) {
                                [enc setComputePipelineState:pso];
                                [ctx.arg_table setAddress:bufX_bf16.gpuAddress atIndex:0];
                                [ctx.arg_table setAddress:bufB_4.gpuAddress atIndex:1];
                                [ctx.arg_table setAddress:bufWs.gpuAddress atIndex:2];
                                [ctx.arg_table setAddress:bufWb.gpuAddress atIndex:3];
                                [ctx.arg_table setAddress:bufC.gpuAddress atIndex:4];
                                [ctx.arg_table setAddress:bufQmvP.gpuAddress atIndex:5];
                                [enc setArgumentTable:ctx.arg_table];
                                [enc dispatchThreadgroups:qgrid threadsPerThreadgroup:qtg];
                            }, kms, nms, err)) return 1;
                        uint64_t bytes = uint64_t(M)*K*2ull + uint64_t(N)*(S4/2u) + uint64_t(N)*g64*4ull + uint64_t(M)*N*4ull;
                        record("qmv4_qa8", bm_str, M, N, K, S4, bytes, kms, nms);
                    }
                }
            }
        }

        auto crossovers = compute_crossovers(all_rows, nk_list, m_list);
        std::printf("\n--- qmv4 -> matmul2d M_cross Summary ---\n");
        for (const auto& c : crossovers) {
            std::printf("  %-6s (%u x %u): M_cross=%u (winner=%s tile=%s)\n",
                        c.family.c_str(), c.N, c.K, c.m_cross,
                        c.winning_gemm_path.c_str(), c.winning_gemm_tile.c_str());
        }

        if (!json_out.empty()) {
            write_json(json_out, ctx.info, full_mode, warmup, iters, all_rows, crossovers);
            std::printf("Wrote JSON report: %s\n", json_out.c_str());
        }
        return 0;
    }
}
