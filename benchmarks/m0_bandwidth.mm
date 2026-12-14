#include "grain_metal4.h"
#include "grain/abi/linear.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace grain;

namespace {

struct BenchResult {
    std::string op;
    uint64_t size_mib = 0;
    uint64_t traffic_bytes = 0;
    uint64_t residency_allocated_bytes = 0;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double min_ms = 0.0;
    double median_gbps = 0.0;
    double p95_gbps = 0.0;
    double max_gbps = 0.0;
};

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    double idx = p * static_cast<double>(vals.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::vector<uint64_t> parse_sizes_mib(const std::string& csv) {
    std::vector<uint64_t> out;
    std::istringstream iss(csv);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (!tok.empty()) {
            out.push_back(std::stoull(tok));
        }
    }
    return out;
}

bool run_op(Metal4Context& ctx,
            id<MTLComputePipelineState> pso,
            const std::string& op_name,
            uint64_t size_mib,
            id<MTLBuffer> bufA,
            id<MTLBuffer> bufB,
            id<MTLBuffer> bufSink,
            id<MTLBuffer> bufP,
            uint32_t num_tgs,
            uint32_t warmup,
            uint32_t iters,
            BenchResult& out_res,
            std::string& err) {
    @autoreleasepool {
        const uint64_t bytes = size_mib * 1024ull * 1024ull;
        const uint64_t traffic = (op_name == "copy") ? (2ull * bytes) : bytes;

        auto encode_one = [&](id<MTL4ComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            if (op_name == "read") {
                [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufSink.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:2];
            } else if (op_name == "write") {
                [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:1];
            } else {
                [ctx.arg_table setAddress:bufA.gpuAddress atIndex:0];
                [ctx.arg_table setAddress:bufB.gpuAddress atIndex:1];
                [ctx.arg_table setAddress:bufP.gpuAddress atIndex:2];
            }
            [enc setArgumentTable:ctx.arg_table];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        // Warmup
        for (uint32_t w = 0; w < warmup; ++w) {
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            encode_one(enc);
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            if (!ctx.submit_and_wait(err)) return false;
        }

        // Timed iterations (each iter bracketed by precise GPU counter heap timestamps)
        std::vector<double> ms_samples;
        ms_samples.reserve(iters);

        for (uint32_t it = 0; it < iters; ++it) {
            [ctx.counter_heap invalidateCounterRange:NSMakeRange(0, 2)];
            [ctx.cmd_buf beginCommandBufferWithAllocator:ctx.allocator];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cmd_buf computeCommandEncoder];
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:0];
            encode_one(enc);
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ctx.counter_heap atIndex:1];
            [enc endEncoding];
            [ctx.cmd_buf endCommandBuffer];
            if (!ctx.submit_and_wait(err)) return false;

            std::vector<uint64_t> ticks;
            if (!ctx.read_timestamps(0, 2, ticks) || ticks[1] <= ticks[0]) {
                err = "Invalid counter heap timestamps on " + op_name;
                return false;
            }
            ms_samples.push_back(ctx.ticks_to_ms(ticks[1] - ticks[0]));
        }

        out_res.op = op_name;
        out_res.size_mib = size_mib;
        out_res.traffic_bytes = traffic;
        out_res.residency_allocated_bytes = ctx.residency_set.allocatedSize;
        out_res.median_ms = percentile(ms_samples, 0.50);
        out_res.p95_ms = percentile(ms_samples, 0.95);
        out_res.min_ms = percentile(ms_samples, 0.0);
        out_res.median_gbps = (static_cast<double>(traffic) / (out_res.median_ms * 1e-3)) * 1e-9;
        out_res.p95_gbps = (static_cast<double>(traffic) / (out_res.p95_ms * 1e-3)) * 1e-9;
        out_res.max_gbps = (static_cast<double>(traffic) / (out_res.min_ms * 1e-3)) * 1e-9;
        return true;
    }
}

void write_json(const std::string& path,
                const DeviceSummary& info,
                uint32_t warmup,
                uint32_t iters,
                const std::vector<BenchResult>& results) {
    std::ofstream ofs(path);
    ofs << "{\n";
    ofs << "  \"benchmark\": \"m0_1_uma_bandwidth\",\n";
    ofs << "  \"device\": {\n";
    ofs << "    \"name\": \"" << info.name << "\",\n";
    ofs << "    \"supports_metal4\": " << (info.supports_metal4 ? "true" : "false") << ",\n";
    ofs << "    \"supports_apple10_nax\": " << (info.supports_apple10_nax ? "true" : "false") << ",\n";
    ofs << "    \"recommended_max_working_set_bytes\": " << info.recommended_max_working_set_bytes << ",\n";
    ofs << "    \"max_buffer_length\": " << info.max_buffer_length << ",\n";
    ofs << "    \"timestamp_frequency_hz\": " << info.timestamp_frequency_hz << "\n";
    ofs << "  },\n";
    ofs << "  \"warmup\": " << warmup << ",\n";
    ofs << "  \"iters\": " << iters << ",\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {\n";
        ofs << "      \"op\": \"" << r.op << "\",\n";
        ofs << "      \"size_mib\": " << r.size_mib << ",\n";
        ofs << "      \"traffic_bytes\": " << r.traffic_bytes << ",\n";
        ofs << "      \"residency_allocated_bytes\": " << r.residency_allocated_bytes << ",\n";
        ofs << "      \"median_ms\": " << r.median_ms << ",\n";
        ofs << "      \"p95_ms\": " << r.p95_ms << ",\n";
        ofs << "      \"min_ms\": " << r.min_ms << ",\n";
        ofs << "      \"median_gbps\": " << r.median_gbps << ",\n";
        ofs << "      \"p95_gbps\": " << r.p95_gbps << ",\n";
        ofs << "      \"max_gbps\": " << r.max_gbps << "\n";
        ofs << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string sizes_csv = "64,256,1024,4096";
        uint32_t warmup = 10;
        uint32_t iters = 100;
        std::string json_out;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--sizes" && i + 1 < argc) {
                sizes_csv = argv[++i];
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--iters" && i + 1 < argc) {
                iters = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--json-out" && i + 1 < argc) {
                json_out = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                std::printf("Usage: m0_bandwidth [--sizes 64,256,1024,4096] [--warmup 10] [--iters 100] [--json-out path]\n");
                return 0;
            }
        }

        std::string root = resolve_grain_root(argc > 0 ? argv[0] : nullptr);
        Metal4Context ctx;
        std::string err;
        if (!ctx.init(root, 64, err)) {
            std::fprintf(stderr, "Metal4Context init failed: %s\n", err.c_str());
            return 1;
        }

        id<MTLLibrary> lib = ctx.compile_file("kernels/bench/bandwidth.metal", err);
        if (!lib) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        id<MTLComputePipelineState> pso_read = ctx.build_pso(lib, "bw_read_uint4", 0, err);
        id<MTLComputePipelineState> pso_write = ctx.build_pso(lib, "bw_write_uint4", 0, err);
        id<MTLComputePipelineState> pso_copy = ctx.build_pso(lib, "bw_copy_uint4", 0, err);
        if (!pso_read || !pso_write || !pso_copy) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }

        std::printf("M0.1 Streaming UMA Bandwidth Probe | %s | WorkingSet=%.2f GiB | warmup=%u iters=%u\n",
                    ctx.info.name.c_str(),
                    static_cast<double>(ctx.info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    warmup, iters);
        std::printf("%-8s %-10s %-12s %-12s %-12s %-12s %-14s\n",
                    "Op", "Size(MiB)", "Med(ms)", "P95(ms)", "Med(GB/s)", "Max(GB/s)", "Residency(MiB)");

        std::vector<uint64_t> sizes = parse_sizes_mib(sizes_csv);
        std::vector<BenchResult> all_results;

        const uint32_t num_tgs = 2048; // 524,288 threads saturates M5 Pro / Ultra memory controllers
        for (uint64_t size_mib : sizes) {
            const uint64_t bytes = size_mib * 1024ull * 1024ull;
            if (bytes * 2ull > ctx.info.recommended_max_working_set_bytes) {
                std::fprintf(stderr, "Skipping %llu MiB (exceeds safe working set)\n",
                             static_cast<unsigned long long>(size_mib));
                continue;
            }

            [ctx.residency_set removeAllAllocations];
            id<MTLBuffer> bufA = ctx.alloc_buffer(bytes, "bw.A");
            id<MTLBuffer> bufB = ctx.alloc_buffer(bytes, "bw.B");
            id<MTLBuffer> bufSink = ctx.alloc_buffer(static_cast<size_t>(num_tgs) * 16u, "bw.sink");
            id<MTLBuffer> bufP = ctx.alloc_buffer(sizeof(GrainBandwidthParams), "bw.params");
            if (!bufA || !bufB || !bufSink || !bufP) {
                std::fprintf(stderr, "Buffer allocation failed at %llu MiB\n",
                             static_cast<unsigned long long>(size_mib));
                return 1;
            }
            ctx.commit_residency();

            // Pre-fault pages by touching buffers via GPU write first
            GrainBandwidthParams params{bytes / 16ull, 1u, 0u};
            std::memcpy(bufP.contents, &params, sizeof(params));

            struct OpCfg { const char* name; id<MTLComputePipelineState> pso; };
            OpCfg ops[3] = {{"write", pso_write}, {"read", pso_read}, {"copy", pso_copy}};

            for (const auto& op : ops) {
                BenchResult res;
                if (!run_op(ctx, op.pso, op.name, size_mib, bufA, bufB, bufSink, bufP,
                            num_tgs, warmup, iters, res, err)) {
                    std::fprintf(stderr, "Run failed: %s\n", err.c_str());
                    return 1;
                }
                all_results.push_back(res);
                std::printf("%-8s %-10llu %-12.4f %-12.4f %-12.2f %-12.2f %-14.2f\n",
                            res.op.c_str(),
                            static_cast<unsigned long long>(res.size_mib),
                            res.median_ms, res.p95_ms, res.median_gbps, res.max_gbps,
                            static_cast<double>(res.residency_allocated_bytes) / (1024.0 * 1024.0));
            }
        }

        if (!json_out.empty()) {
            write_json(json_out, ctx.info, warmup, iters, all_results);
            std::printf("Wrote JSON report: %s\n", json_out.c_str());
        }
        return 0;
    }
}
