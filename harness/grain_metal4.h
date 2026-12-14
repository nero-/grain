#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <string>
#include <vector>

namespace grain {

struct DeviceSummary {
    std::string name;
    bool supports_metal4 = false;
    bool supports_apple10_nax = false;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_buffer_length = 0;
    uint64_t timestamp_frequency_hz = 0;
};

struct Metal4Context {
    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue = nil;
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4CommandBuffer> cmd_buf = nil;
    id<MTL4ArgumentTable> arg_table = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLSharedEvent> event = nil;
    id<MTL4CounterHeap> counter_heap = nil;
    id<MTLResidencySet> residency_set = nil;
    uint64_t fence_seq = 0;
    DeviceSummary info;
    std::string repo_root;

    bool init(const std::string& root_dir, NSUInteger counter_capacity, std::string& err_out);

    // Allocates MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked buffer
    // and registers it on the queue-level MTLResidencySet.
    id<MTLBuffer> alloc_buffer(size_t bytes, const char* label = nullptr);

    // Creates a single-plane 2D MTLTensor (e.g. half [M, K], extents = (K, M), strides = (1, stride)).
    id<MTLTensor> create_tensor_2d(id<MTLBuffer> buf,
                                   size_t byte_offset,
                                   MTLTensorDataType dtype,
                                   uint32_t dim0_inner,
                                   uint32_t dim1_outer,
                                   uint32_t stride1_elems,
                                   std::string& err_out);

    // Creates a multi-plane UE8M0 block-32 MTLTensor (MXFP4 or MXFP8).
    // Validates K % 32 == 0, 128 B offsets, and 128 B outer data stride.
    id<MTLTensor> create_mx_tensor_2d(id<MTLBuffer> data_buf,
                                      size_t data_offset,
                                      id<MTLBuffer> scale_buf,
                                      size_t scale_offset,
                                      MTLTensorDataType data_dtype,
                                      uint32_t K,
                                      uint32_t rows,
                                      uint32_t S_elems,
                                      std::string& err_out);

    void commit_residency();

    // Compiles a .metal file (inlining #include "grain/..." relative to repo_root/include)
    // with MTLLanguageVersion4_1 via MTL4Compiler.
    id<MTLLibrary> compile_file(const std::string& rel_path, std::string& err_out);

    // Builds a compute PSO from a compiled library; sets requiredThreadsPerThreadgroup = (req_tg_x, 1, 1)
    // when req_tg_x > 0 (mandatory for cooperative-tensor matmul2d kernels).
    id<MTLComputePipelineState> build_pso(id<MTLLibrary> lib,
                                          const std::string& fn_name,
                                          uint32_t req_tg_x,
                                          std::string& err_out);

    // Commits cmd_buf, signals event, waits synchronously, resets allocator.
    bool submit_and_wait(std::string& err_out);

    // Resolves [start_idx, start_idx + count) timestamps from counter_heap into seconds-per-tick ticks.
    bool read_timestamps(NSUInteger start_idx, NSUInteger count, std::vector<uint64_t>& ticks_out);

    double ticks_to_ms(uint64_t dt_ticks) const {
        if (info.timestamp_frequency_hz == 0) return 0.0;
        return (static_cast<double>(dt_ticks) / static_cast<double>(info.timestamp_frequency_hz)) * 1e3;
    }

    double ticks_to_sec(uint64_t dt_ticks) const {
        if (info.timestamp_frequency_hz == 0) return 0.0;
        return static_cast<double>(dt_ticks) / static_cast<double>(info.timestamp_frequency_hz);
    }
};

// Recursively inlines #include "grain/..." directives from include_dir into MSL source,
// preserving #line markers and avoiding duplicate includes.
bool preprocess_msl_file(const std::string& file_path,
                         const std::string& include_dir,
                         std::string& out_source,
                         std::string& err_out);

// Resolve repo root (checks current working directory and executable parent directories).
std::string resolve_grain_root(const char* argv0);

} // namespace grain
