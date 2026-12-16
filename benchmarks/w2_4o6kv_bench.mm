#include "grain_metal4.h"
#include "grain_ref.h"
#include "grain/abi/attention.h"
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
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace grain;
using namespace grain::ref;

namespace {

struct Geometry {
    const char* name;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t D;
};

constexpr Geometry kGeometries[2] = {
    {"qwen3_gqa_d128", 32u, 8u, 128u},
    {"qwen4_qsa_d256", 16u, 2u, 256u},
};

struct DecodeRow {
    std::string geometry;
    std::string format; // "bf16", "fp8", "4o6"
    uint32_t B = 1;
    uint32_t Hq = 0;
    uint32_t Hkv = 0;
    uint32_t D = 0;
    uint32_t kv_len = 0;
    uint32_t num_splits = 0;
    uint32_t kv_bytes_per_token = 0;
    uint64_t bytes_moved = 0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double eff_gbps = 0.0;
    double speedup_vs_bf16 = 1.0;
    double speedup_vs_fp8 = 1.0;
};

struct KvWriteRow {
    std::string geometry;
    std::string format; // "bf16", "fp8", "4o6"
    uint32_t M = 0;
    uint32_t Hkv = 0;
    uint32_t D = 0;
    uint64_t bytes_moved = 0;
    double median_ms = 0.0;
    double eff_gbps = 0.0;
};

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

struct W2Pipelines {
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

        if (!add_list("kernels/attention/paged_kv_write.metal",
                      {"paged_kv_write_bf16", "paged_kv_write_fp8", "paged_kv_write_4o6"}, 128u)) return false;
        if (!add_list("kernels/attention/paged_decode.metal",
                      {"paged_decode_bf16", "paged_decode_fp8", "paged_decode_4o6", "paged_decode_combine"}, 128u)) return false;
        if (!add_list("kernels/linear/gemm_bf16.metal", {"gemm_bf16_64x64"}, 128u)) return false;
        return true;
    }
};

bool wake_gpu_dvfs(Metal4Context& ctx, W2Pipelines& pipes, std::string& err) {
    @autoreleasepool {
        const uint32_t M = 512, N = 4096, K = 4096;
        id<MTLBuffer> bufA = ctx.alloc_buffer(static_cast<size_t>(M) * K * sizeof(uint16_t));
        id<MTLBuffer> bufB = ctx.alloc_buffer(static_cast<size_t>(N) * K * sizeof(uint16_t));
        id<MTLBuffer> bufC = ctx.alloc_buffer(static_cast<size_t>(M) * N * sizeof(float));
        id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainGemmParams));
        ctx.commit_residency();

        std::memset(bufA.contents, 0, static_cast<size_t>(M) * K * sizeof(uint16_t));
        std::memset(bufB.contents, 0, static_cast<size_t>(N) * K * sizeof(uint16_t));
        GrainGemmParams gp{M, N, K, K, K, N, 0u, 0u};
        std::memcpy(bufP.contents, &gp, sizeof(gp));

        [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
        [enc setComputePipelineState:pipes.psos.at("gemm_bf16_64x64")];
        [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
        [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
        [ctx.arg_table setAddress:bufC.gpuAddress atIndex:2];
        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
        [enc setArgumentTable:ctx.arg_table];
        for (int i = 0; i < 40; ++i) {
            [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(N, 64u), grain_div_ceil_u32(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionNone];
        }
        [enc endEncoding];
        [ctx.cmd_buf endCommandBuffer];
        return ctx.submit_and_wait(err);
    }
}

template <typename EncodeStage1, typename EncodeStage2>
bool measure_two_stage(Metal4Context& ctx,
                       uint32_t warmup,
                       uint32_t iters,
                       EncodeStage1&& enc1,
                       EncodeStage2&& enc2,
                       double& out_s1_ms,
                       double& out_tot_ms,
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
            enc1(enc);
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            if (record_ts) {
                [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                          intoHeap:ctx.counter_heap
                                           atIndex:1];
            }
            enc2(enc);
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
        std::vector<double> s1_list, tot_list;
        s1_list.reserve(iters);
        tot_list.reserve(iters);
        for (uint32_t it = 0; it < iters; ++it) {
            if (!run_once(true)) return false;
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 3, ticks) || ticks[1] <= ticks[0] || ticks[2] <= ticks[0]) {
                err = "Invalid counter heap timestamps";
                return false;
            }
            s1_list.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
            tot_list.push_back(ctx.ticks_to_ms(ticks[2] - ticks[0]));
        }
        out_s1_ms = median_val(s1_list);
        out_tot_ms = median_val(tot_list);
        return true;
    }
}

template <typename EncodeFn>
bool measure_one_stage(Metal4Context& ctx,
                       uint32_t warmup,
                       uint32_t iters,
                       EncodeFn&& fn,
                       double& out_ms,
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
            fn(enc);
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
        std::vector<double> ms_list;
        ms_list.reserve(iters);
        for (uint32_t it = 0; it < iters; ++it) {
            if (!run_once(true)) return false;
            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) {
                err = "Invalid counter heap timestamps";
                return false;
            }
            ms_list.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
        }
        out_ms = median_val(ms_list);
        return true;
    }
}

std::string build_json(const DeviceSummary& info,
                       bool full_mode,
                       uint32_t warmup,
                       uint32_t iters,
                       const std::vector<DecodeRow>& dec_rows,
                       const std::vector<KvWriteRow>& write_rows) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n";
    oss << "  \"benchmark\": \"w2_4o6kv_bench\",\n";
    oss << "  \"mode\": \"" << (full_mode ? "full" : "quick") << "\",\n";
    oss << "  \"warmup\": " << warmup << ",\n";
    oss << "  \"iters\": " << iters << ",\n";
    oss << "  \"device\": {\n";
    oss << "    \"name\": \"" << info.name << "\",\n";
    oss << "    \"supports_metal4\": " << (info.supports_metal4 ? "true" : "false") << ",\n";
    oss << "    \"supports_apple10_nax\": " << (info.supports_apple10_nax ? "true" : "false") << ",\n";
    oss << "    \"working_set_gib\": "
        << (static_cast<double>(info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0)) << "\n";
    oss << "  },\n";

    // Summary block highlighting 32k context speedups for D=128 and D=256
    oss << "  \"summary_32k\": {\n";
    bool first_sum = true;
    for (const auto& g : kGeometries) {
        double sp_bf16 = 0.0, sp_fp8 = 0.0, bw_4o6 = 0.0, ms_4o6 = 0.0, ms_fp8 = 0.0, ms_bf16 = 0.0;
        for (const auto& r : dec_rows) {
            if (r.geometry == g.name && r.B == 1u && r.kv_len == 32768u) {
                if (r.format == "4o6") {
                    sp_bf16 = r.speedup_vs_bf16;
                    sp_fp8 = r.speedup_vs_fp8;
                    bw_4o6 = r.eff_gbps;
                    ms_4o6 = r.total_ms;
                } else if (r.format == "fp8") {
                    ms_fp8 = r.total_ms;
                } else if (r.format == "bf16") {
                    ms_bf16 = r.total_ms;
                }
            }
        }
        if (!first_sum) oss << ",\n";
        first_sum = false;
        oss << "    \"" << g.name << "\": {\n";
        oss << "      \"bf16_ms\": " << ms_bf16 << ",\n";
        oss << "      \"fp8_ms\": " << ms_fp8 << ",\n";
        oss << "      \"4o6_ms\": " << ms_4o6 << ",\n";
        oss << "      \"4o6_eff_gbps\": " << bw_4o6 << ",\n";
        oss << "      \"speedup_4o6_vs_bf16\": " << sp_bf16 << ",\n";
        oss << "      \"speedup_4o6_vs_fp8\": " << sp_fp8 << "\n";
        oss << "    }";
    }
    oss << "\n  },\n";

    oss << "  \"decode_rows\": [\n";
    for (size_t i = 0; i < dec_rows.size(); ++i) {
        const auto& r = dec_rows[i];
        oss << "    {\"geometry\": \"" << r.geometry << "\", \"format\": \"" << r.format
            << "\", \"B\": " << r.B << ", \"Hq\": " << r.Hq << ", \"Hkv\": " << r.Hkv
            << ", \"D\": " << r.D << ", \"kv_len\": " << r.kv_len
            << ", \"num_splits\": " << r.num_splits
            << ", \"kv_bytes_per_token\": " << r.kv_bytes_per_token
            << ", \"bytes_moved\": " << r.bytes_moved
            << ", \"decode_ms\": " << r.decode_ms
            << ", \"total_ms\": " << r.total_ms
            << ", \"eff_gbps\": " << r.eff_gbps
            << ", \"speedup_vs_bf16\": " << r.speedup_vs_bf16
            << ", \"speedup_vs_fp8\": " << r.speedup_vs_fp8 << "}";
        if (i + 1 < dec_rows.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ],\n";

    oss << "  \"kv_write_rows\": [\n";
    for (size_t i = 0; i < write_rows.size(); ++i) {
        const auto& r = write_rows[i];
        oss << "    {\"geometry\": \"" << r.geometry << "\", \"format\": \"" << r.format
            << "\", \"M\": " << r.M << ", \"Hkv\": " << r.Hkv << ", \"D\": " << r.D
            << ", \"bytes_moved\": " << r.bytes_moved
            << ", \"median_ms\": " << r.median_ms
            << ", \"eff_gbps\": " << r.eff_gbps << "}";
        if (i + 1 < write_rows.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool full_mode = false;
        uint32_t warmup = 3u;
        uint32_t iters = 10u;
        bool warmup_set = false;
        bool iters_set = false;
        std::string json_out;

        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            if (arg == "--full") {
                full_mode = true;
            } else if (arg == "--quick") {
                full_mode = false;
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = static_cast<uint32_t>(std::stoul(argv[++i]));
                warmup_set = true;
            } else if (arg == "--iters" && i + 1 < argc) {
                iters = static_cast<uint32_t>(std::stoul(argv[++i]));
                iters_set = true;
            } else if (arg == "--json-out" && i + 1 < argc) {
                json_out = argv[++i];
            } else {
                std::fprintf(stderr, "Usage: %s [--quick|--full] [--warmup N] [--iters N] [--json-out PATH]\n", argv[0]);
                return 1;
            }
        }
        if (full_mode) {
            if (!warmup_set) warmup = 10u;
            if (!iters_set) iters = 50u;
        }

        const std::string root = resolve_grain_root(argc > 0 ? argv[0] : nullptr);
        Metal4Context ctx;
        std::string err;
        if (!ctx.init(root, 64, err)) {
            std::fprintf(stderr, "Metal4Context init failed: %s\n", err.c_str());
            return 1;
        }

        W2Pipelines pipes;
        if (!pipes.compile(ctx, err)) {
            std::fprintf(stderr, "Pipeline compile failed: %s\n", err.c_str());
            return 1;
        }

        if (!wake_gpu_dvfs(ctx, pipes, err)) {
            std::fprintf(stderr, "DVFS wakeup failed: %s\n", err.c_str());
            return 1;
        }

        const uint32_t page_tokens = 64u;
        const std::vector<uint32_t> kv_lens = {1024u, 8192u, 32768u};
        const std::vector<uint32_t> batches = full_mode ? std::vector<uint32_t>{1u, 4u} : std::vector<uint32_t>{1u};
        const std::vector<uint32_t> write_ms = full_mode ? std::vector<uint32_t>{1u, 16u, 64u, 512u, 2048u}
                                                         : std::vector<uint32_t>{1u, 64u, 512u};

        std::vector<DecodeRow> dec_rows;
        std::vector<KvWriteRow> write_rows;
        Rng rng(406999ull);

        // 1) Paged Decode benchmark: BF16 vs FP8 vs 4o6kv across kv_len in {1024, 8192, 32768}
        for (const auto& g : kGeometries) {
            const uint32_t max_B = batches.back();
            const uint32_t max_kv = kv_lens.back();
            const uint32_t max_pages_per_seq = grain_div_ceil_u32(max_kv, page_tokens);
            const uint32_t num_pages = max_B * max_pages_per_seq;
            const uint32_t max_splits = 32u;
            const size_t total_slots = static_cast<size_t>(num_pages) * page_tokens;

            const size_t head_bytes_bf16 = static_cast<size_t>(g.D) * 2u;
            const size_t head_bytes_fp8 = static_cast<size_t>(g.D);
            const size_t head_bytes_4o6 = static_cast<size_t>(grain_4o6kv_head_bytes(g.D));

            @autoreleasepool {
                id<MTLBuffer> bufQ = ctx.alloc_buffer(static_cast<size_t>(max_B) * g.Hq * g.D * sizeof(uint16_t));
                id<MTLBuffer> bufK_bf16 = ctx.alloc_buffer(total_slots * g.Hkv * head_bytes_bf16);
                id<MTLBuffer> bufV_bf16 = ctx.alloc_buffer(total_slots * g.Hkv * head_bytes_bf16);
                id<MTLBuffer> bufK_fp8 = ctx.alloc_buffer(total_slots * g.Hkv * head_bytes_fp8);
                id<MTLBuffer> bufV_fp8 = ctx.alloc_buffer(total_slots * g.Hkv * head_bytes_fp8);
                id<MTLBuffer> bufK_4o6 = ctx.alloc_buffer(total_slots * g.Hkv * head_bytes_4o6);
                id<MTLBuffer> bufV_4o6 = ctx.alloc_buffer(total_slots * g.Hkv * head_bytes_4o6);
                id<MTLBuffer> bufBT = ctx.alloc_buffer(static_cast<size_t>(max_B) * max_pages_per_seq * sizeof(int32_t));
                id<MTLBuffer> bufSL = ctx.alloc_buffer(static_cast<size_t>(max_B) * sizeof(int32_t));
                id<MTLBuffer> bufPO = ctx.alloc_buffer(static_cast<size_t>(max_B) * max_splits * g.Hq * g.D * sizeof(float));
                id<MTLBuffer> bufPLSE = ctx.alloc_buffer(static_cast<size_t>(max_B) * max_splits * g.Hq * sizeof(float));
                id<MTLBuffer> bufO = ctx.alloc_buffer(static_cast<size_t>(max_B) * g.Hq * g.D * sizeof(uint16_t));
                id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainPagedDecodeParams));
                ctx.commit_residency();

                // Populate Q and KV caches with realistic finite data (non-zero, non-NaN)
                auto* pQ = static_cast<uint16_t*>(bufQ.contents);
                for (size_t i = 0; i < static_cast<size_t>(max_B) * g.Hq * g.D; ++i) {
                    pQ[i] = float_to_bf16(rng.uniform_pm1());
                }
                // Fill KV buffers with realistic randomized finite values (tiled across pages for fast init)
                const size_t tile_toks = 256u;
                std::vector<uint16_t> tile_k_bf16(tile_toks * g.Hkv * g.D);
                std::vector<uint16_t> tile_v_bf16(tile_toks * g.Hkv * g.D);
                std::vector<uint8_t>  tile_k_fp8(tile_toks * g.Hkv * g.D);
                std::vector<uint8_t>  tile_v_fp8(tile_toks * g.Hkv * g.D);
                std::vector<uint8_t>  tile_k_4o6(tile_toks * g.Hkv * head_bytes_4o6);
                std::vector<uint8_t>  tile_v_4o6(tile_toks * g.Hkv * head_bytes_4o6);
                for (size_t i = 0; i < tile_toks * g.Hkv * g.D; ++i) {
                    const float kf = rng.uniform_pm1() * 1.5f;
                    const float vf = rng.uniform_pm1() * 1.5f;
                    tile_k_bf16[i] = float_to_bf16(kf);
                    tile_v_bf16[i] = float_to_bf16(vf);
                    tile_k_fp8[i] = fp8_e4m3_encode(kf);
                    tile_v_fp8[i] = fp8_e4m3_encode(vf);
                }
                for (size_t t = 0; t < tile_toks; ++t) {
                    for (uint32_t h = 0; h < g.Hkv; ++h) {
                        const size_t in_off = (t * g.Hkv + h) * g.D;
                        const size_t rec_off = (t * g.Hkv + h) * head_bytes_4o6;
                        pack_4o6kv_head(tile_k_bf16.data() + in_off, g.D, 1.0f, tile_k_4o6.data() + rec_off);
                        pack_4o6kv_head(tile_v_bf16.data() + in_off, g.D, 1.0f, tile_v_4o6.data() + rec_off);
                    }
                }
                auto tile_fill = [&](void* dst, const void* src, size_t tile_bytes, size_t total_bytes) {
                    auto* d = static_cast<uint8_t*>(dst);
                    for (size_t off = 0; off < total_bytes; off += tile_bytes) {
                        std::memcpy(d + off, src, std::min(tile_bytes, total_bytes - off));
                    }
                };
                tile_fill(bufK_bf16.contents, tile_k_bf16.data(), tile_k_bf16.size() * 2u, total_slots * g.Hkv * head_bytes_bf16);
                tile_fill(bufV_bf16.contents, tile_v_bf16.data(), tile_v_bf16.size() * 2u, total_slots * g.Hkv * head_bytes_bf16);
                tile_fill(bufK_fp8.contents,  tile_k_fp8.data(),  tile_k_fp8.size(),       total_slots * g.Hkv * head_bytes_fp8);
                tile_fill(bufV_fp8.contents,  tile_v_fp8.data(),  tile_v_fp8.size(),       total_slots * g.Hkv * head_bytes_fp8);
                tile_fill(bufK_4o6.contents,  tile_k_4o6.data(),  tile_k_4o6.size(),       total_slots * g.Hkv * head_bytes_4o6);
                tile_fill(bufV_4o6.contents,  tile_v_4o6.data(),  tile_v_4o6.size(),       total_slots * g.Hkv * head_bytes_4o6);

                // Shuffled 4-page-aligned contiguous runs matching superalloy's 4-page allocator
                std::vector<int32_t> perm(num_pages);
                std::iota(perm.begin(), perm.end(), 0);
                for (uint32_t i = num_pages / 4u; i > 1u; --i) {
                    uint32_t j = static_cast<uint32_t>(rng.next_u64() % i);
                    for (uint32_t k = 0; k < 4u; ++k) {
                        std::swap(perm[(i - 1u) * 4u + k], perm[j * 4u + k]);
                    }
                }
                std::memcpy(bufBT.contents, perm.data(), num_pages * sizeof(int32_t));

                if (!wake_gpu_dvfs(ctx, pipes, err)) {
                    std::fprintf(stderr, "DVFS wakeup failed: %s\n", err.c_str());
                    return 1;
                }

                const float sm_scale = 1.0f / std::sqrt(static_cast<float>(g.D));

                for (uint32_t B : batches) {
                    for (uint32_t kv_len : kv_lens) {
                        std::vector<int32_t> sls(B, static_cast<int32_t>(kv_len));
                        std::memcpy(bufSL.contents, sls.data(), B * sizeof(int32_t));
                        const uint32_t num_splits = (B == 1u)
                                                        ? ((g.Hq == 16u) ? 32u : 16u)
                                                        : ((g.Hq == 16u) ? 16u : 8u);

                        struct FmtCfg {
                            const char* name;
                            const char* pso;
                            id<MTLBuffer> bufK;
                            id<MTLBuffer> bufV;
                            size_t head_bytes;
                        };
                        const FmtCfg fmts[3] = {
                            {"bf16", "paged_decode_bf16", bufK_bf16, bufV_bf16, head_bytes_bf16},
                            {"fp8",  "paged_decode_fp8",  bufK_fp8,  bufV_fp8,  head_bytes_fp8},
                            {"4o6",  "paged_decode_4o6",  bufK_4o6,  bufV_4o6,  head_bytes_4o6},
                        };

                        double bf16_tot_ms = 0.0;
                        double fp8_tot_ms = 0.0;
                        size_t group_start = dec_rows.size();

                        for (const auto& f : fmts) {
                            GrainPagedDecodeParams params{
                                B, g.Hq, g.Hkv, g.D, g.Hq * g.D, g.Hq * g.D,
                                page_tokens, max_pages_per_seq, num_splits, num_pages,
                                sm_scale, 1.0f, 1.0f, 0u, 0u, 0u
                            };
                            std::memcpy(bufP.contents, &params, sizeof(params));

                            double dec_ms = 0.0, tot_ms = 0.0;
                            if (!measure_two_stage(
                                    ctx, warmup, iters,
                                    [&](id<MTL4ComputeCommandEncoder> enc) {
                                        [enc setComputePipelineState:pipes.psos.at(f.pso)];
                                        [ctx.arg_table setAddress:bufQ.gpuAddress atIndex:0];
                                        [ctx.arg_table setAddress:f.bufK.gpuAddress atIndex:1];
                                        [ctx.arg_table setAddress:f.bufV.gpuAddress atIndex:2];
                                        [ctx.arg_table setAddress:bufBT.gpuAddress atIndex:3];
                                        [ctx.arg_table setAddress:bufSL.gpuAddress atIndex:4];
                                        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:5];
                                        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:6];
                                        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:7];
                                        [enc setArgumentTable:ctx.arg_table];
                                        [enc dispatchThreadgroups:MTLSizeMake(grain_div_ceil_u32(g.Hq, 4u), num_splits, B)
                                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    },
                                    [&](id<MTL4ComputeCommandEncoder> enc) {
                                        [enc setComputePipelineState:pipes.psos.at("paged_decode_combine")];
                                        [ctx.arg_table setAddress:bufPO.gpuAddress atIndex:0];
                                        [ctx.arg_table setAddress:bufPLSE.gpuAddress atIndex:1];
                                        [ctx.arg_table setAddress:bufO.gpuAddress atIndex:2];
                                        [ctx.arg_table setAddress:bufP.gpuAddress atIndex:3];
                                        [enc setArgumentTable:ctx.arg_table];
                                        [enc dispatchThreadgroups:MTLSizeMake(g.Hq, B, 1)
                                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    },
                                    dec_ms, tot_ms, err)) {
                                std::fprintf(stderr, "%s failed: %s\n", f.pso, err.c_str());
                                return 1;
                            }

                            const uint32_t kv_bpt = static_cast<uint32_t>(2u * g.Hkv * f.head_bytes);
                            const uint64_t bytes = static_cast<uint64_t>(B) * kv_len * kv_bpt +
                                                   static_cast<uint64_t>(B) * g.Hq * g.D * 4ull;
                            const double eff_gbps = (tot_ms > 0.0) ? ((static_cast<double>(bytes) / (tot_ms * 1e-3)) * 1e-9) : 0.0;

                            if (std::strcmp(f.name, "bf16") == 0) bf16_tot_ms = tot_ms;
                            if (std::strcmp(f.name, "fp8") == 0) fp8_tot_ms = tot_ms;

                            DecodeRow row;
                            row.geometry = g.name;
                            row.format = f.name;
                            row.B = B;
                            row.Hq = g.Hq;
                            row.Hkv = g.Hkv;
                            row.D = g.D;
                            row.kv_len = kv_len;
                            row.num_splits = num_splits;
                            row.kv_bytes_per_token = kv_bpt;
                            row.bytes_moved = bytes;
                            row.decode_ms = dec_ms;
                            row.total_ms = tot_ms;
                            row.eff_gbps = eff_gbps;
                            dec_rows.push_back(row);
                        }

                        for (size_t idx = group_start; idx < dec_rows.size(); ++idx) {
                            dec_rows[idx].speedup_vs_bf16 = (dec_rows[idx].total_ms > 0.0) ? (bf16_tot_ms / dec_rows[idx].total_ms) : 0.0;
                            dec_rows[idx].speedup_vs_fp8  = (dec_rows[idx].total_ms > 0.0) ? (fp8_tot_ms  / dec_rows[idx].total_ms) : 0.0;
                        }
                    }
                }
            }
        }

        // 2) Paged KV Write benchmark: BF16 vs FP8 vs 4o6kv
        for (const auto& g : kGeometries) {
            const uint32_t max_M = write_ms.back();
            const uint32_t num_pages = grain_div_ceil_u32(max_M, page_tokens) + 2u;
            const size_t total_slots = static_cast<size_t>(num_pages) * page_tokens;

            @autoreleasepool {
                id<MTLBuffer> bufKin = ctx.alloc_buffer(static_cast<size_t>(max_M) * g.Hkv * g.D * sizeof(uint16_t));
                id<MTLBuffer> bufVin = ctx.alloc_buffer(static_cast<size_t>(max_M) * g.Hkv * g.D * sizeof(uint16_t));
                id<MTLBuffer> bufSlots = ctx.alloc_buffer(static_cast<size_t>(max_M) * sizeof(int32_t));
                id<MTLBuffer> bufK_bf16 = ctx.alloc_buffer(total_slots * g.Hkv * g.D * 2u);
                id<MTLBuffer> bufV_bf16 = ctx.alloc_buffer(total_slots * g.Hkv * g.D * 2u);
                id<MTLBuffer> bufK_fp8 = ctx.alloc_buffer(total_slots * g.Hkv * g.D);
                id<MTLBuffer> bufV_fp8 = ctx.alloc_buffer(total_slots * g.Hkv * g.D);
                id<MTLBuffer> bufK_4o6 = ctx.alloc_buffer(total_slots * g.Hkv * grain_4o6kv_head_bytes(g.D));
                id<MTLBuffer> bufV_4o6 = ctx.alloc_buffer(total_slots * g.Hkv * grain_4o6kv_head_bytes(g.D));
                id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainKvWriteParams));
                ctx.commit_residency();

                auto* pKin = static_cast<uint16_t*>(bufKin.contents);
                auto* pVin = static_cast<uint16_t*>(bufVin.contents);
                for (size_t i = 0; i < static_cast<size_t>(max_M) * g.Hkv * g.D; ++i) {
                    pKin[i] = float_to_bf16(rng.uniform_pm1() * 2.0f);
                    pVin[i] = float_to_bf16(rng.uniform_pm1() * 2.0f);
                }
                auto* pSlots = static_cast<int32_t*>(bufSlots.contents);
                for (uint32_t m = 0; m < max_M; ++m) {
                    pSlots[m] = static_cast<int32_t>(m);
                }

                struct WriteCfg {
                    const char* name;
                    const char* pso;
                    id<MTLBuffer> bufK;
                    id<MTLBuffer> bufV;
                    size_t head_bytes;
                };
                const WriteCfg cfgs[3] = {
                    {"bf16", "paged_kv_write_bf16", bufK_bf16, bufV_bf16, static_cast<size_t>(g.D) * 2u},
                    {"fp8",  "paged_kv_write_fp8",  bufK_fp8,  bufV_fp8,  static_cast<size_t>(g.D)},
                    {"4o6",  "paged_kv_write_4o6",  bufK_4o6,  bufV_4o6,  static_cast<size_t>(grain_4o6kv_head_bytes(g.D))},
                };

                for (uint32_t M : write_ms) {
                    GrainKvWriteParams params{
                        M, g.Hkv, g.D, g.Hkv * g.D, g.Hkv * g.D,
                        page_tokens, num_pages, 0u, 1.0f, 1.0f, 0u, 0u
                    };
                    std::memcpy(bufP.contents, &params, sizeof(params));

                    for (const auto& c : cfgs) {
                        double med_ms = 0.0;
                        if (!measure_one_stage(
                                ctx, warmup, iters,
                                [&](id<MTL4ComputeCommandEncoder> enc) {
                                    [enc setComputePipelineState:pipes.psos.at(c.pso)];
                                    [ctx.arg_table setAddress:bufKin.gpuAddress atIndex:0];
                                    [ctx.arg_table setAddress:bufVin.gpuAddress atIndex:1];
                                    [ctx.arg_table setAddress:bufSlots.gpuAddress atIndex:2];
                                    [ctx.arg_table setAddress:c.bufK.gpuAddress atIndex:3];
                                    [ctx.arg_table setAddress:c.bufV.gpuAddress atIndex:4];
                                    [ctx.arg_table setAddress:bufP.gpuAddress atIndex:5];
                                    [enc setArgumentTable:ctx.arg_table];
                                    [enc dispatchThreadgroups:MTLSizeMake(g.Hkv, M, 1)
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                },
                                med_ms, err)) {
                            std::fprintf(stderr, "%s failed: %s\n", c.pso, err.c_str());
                            return 1;
                        }
                        const uint64_t in_bytes = static_cast<uint64_t>(M) * g.Hkv * g.D * 4ull; // K+V BF16
                        const uint64_t out_bytes = static_cast<uint64_t>(M) * g.Hkv * 2ull * c.head_bytes;
                        const uint64_t total_bytes = in_bytes + out_bytes;
                        const double eff_gbps = (med_ms > 0.0) ? ((static_cast<double>(total_bytes) / (med_ms * 1e-3)) * 1e-9) : 0.0;

                        KvWriteRow wr;
                        wr.geometry = g.name;
                        wr.format = c.name;
                        wr.M = M;
                        wr.Hkv = g.Hkv;
                        wr.D = g.D;
                        wr.bytes_moved = total_bytes;
                        wr.median_ms = med_ms;
                        wr.eff_gbps = eff_gbps;
                        write_rows.push_back(wr);
                    }
                }
            }
        }

        const std::string json_str = build_json(ctx.info, full_mode, warmup, iters, dec_rows, write_rows);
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
