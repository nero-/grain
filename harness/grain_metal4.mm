#include "grain_metal4.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace grain {

namespace {

bool read_text_file(const std::string& path, std::string& out, std::string& err_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err_out = "Failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

bool inline_includes_recursive(const std::string& file_path,
                               const std::string& include_dir,
                               std::set<std::string>& seen_headers,
                               std::ostringstream& out,
                               std::string& err_out) {
    std::string text;
    if (!read_text_file(file_path, text, err_out)) {
        return false;
    }

    std::istringstream iss(text);
    std::string line;
    size_t line_no = 0;
    out << "#line 1 \"" << file_path << "\"\n";
    while (std::getline(iss, line)) {
        ++line_no;
        // Trim leading spaces to match `#include "grain/..."`
        size_t pos = line.find_first_not_of(" \t");
        if (pos != std::string::npos && line.compare(pos, 8, "#include") == 0) {
            size_t q1 = line.find('"', pos + 8);
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) {
                std::string inc = line.substr(q1 + 1, q2 - q1 - 1);
                if (inc.rfind("grain/", 0) == 0) {
                    std::string resolved = (fs::path(include_dir) / inc).lexically_normal().string();
                    if (seen_headers.insert(resolved).second) {
                        if (!inline_includes_recursive(resolved, include_dir, seen_headers, out, err_out)) {
                            return false;
                        }
                        out << "#line " << (line_no + 1) << " \"" << file_path << "\"\n";
                    }
                    continue;
                }
            }
        }
        out << line << "\n";
    }
    return true;
}

} // namespace

bool preprocess_msl_file(const std::string& file_path,
                         const std::string& include_dir,
                         std::string& out_source,
                         std::string& err_out) {
    std::set<std::string> seen;
    std::ostringstream oss;
    if (!inline_includes_recursive(file_path, include_dir, seen, oss, err_out)) {
        return false;
    }
    out_source = oss.str();
    return true;
}

std::string resolve_grain_root(const char* argv0) {
    auto looks_like_root = [](const fs::path& p) {
        return fs::exists(p / "include" / "grain" / "common.h") &&
               fs::exists(p / "kernels" / "linear" / "gemm_bf16.metal");
    };

    fs::path cwd = fs::current_path();
    if (looks_like_root(cwd)) {
        return cwd.string();
    }
    if (argv0 != nullptr) {
        std::error_code ec;
        fs::path exe = fs::weakly_canonical(fs::path(argv0), ec);
        if (!ec) {
            for (fs::path p = exe.parent_path(); !p.empty() && p != p.parent_path(); p = p.parent_path()) {
                if (looks_like_root(p)) {
                    return p.string();
                }
            }
        }
    }
    return cwd.string();
}

bool Metal4Context::init(const std::string& root_dir, NSUInteger counter_capacity, std::string& err_out) {
    @autoreleasepool {
        repo_root = root_dir;
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            err_out = "MTLCreateSystemDefaultDevice returned nil";
            return false;
        }

        info.name = device.name ? std::string([device.name UTF8String]) : "unknown";
        info.supports_metal4 = [device supportsFamily:MTLGPUFamilyMetal4];
        info.supports_apple10_nax = [device supportsFamily:MTLGPUFamilyApple10];
        info.recommended_max_working_set_bytes = device.recommendedMaxWorkingSetSize;
        info.max_buffer_length = device.maxBufferLength;
        info.timestamp_frequency_hz = [device queryTimestampFrequency];

        if (!info.supports_metal4) {
            err_out = "Metal device does not support MTLGPUFamilyMetal4: " + info.name;
            return false;
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qdesc = [[MTL4CommandQueueDescriptor alloc] init];
        qdesc.label = @"grain.queue";
        queue = [device newMTL4CommandQueueWithDescriptor:qdesc error:&err];
        if (!queue) {
            err_out = "newMTL4CommandQueueWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTL4CommandAllocatorDescriptor* adesc = [[MTL4CommandAllocatorDescriptor alloc] init];
        adesc.label = @"grain.allocator";
        allocator = [device newCommandAllocatorWithDescriptor:adesc error:&err];
        if (!allocator) {
            err_out = "newCommandAllocatorWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        cmd_buf = [device newCommandBuffer];
        if (!cmd_buf) {
            err_out = "newCommandBuffer returned nil";
            return false;
        }

        MTL4ArgumentTableDescriptor* tdesc = [[MTL4ArgumentTableDescriptor alloc] init];
        tdesc.maxBufferBindCount = 31;
        tdesc.initializeBindings = YES;
        tdesc.label = @"grain.argtable";
        arg_table = [device newArgumentTableWithDescriptor:tdesc error:&err];
        if (!arg_table) {
            err_out = "newArgumentTableWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTL4CompilerDescriptor* cdesc = [[MTL4CompilerDescriptor alloc] init];
        cdesc.label = @"grain.compiler";
        compiler = [device newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            err_out = "newCompilerWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        event = [device newSharedEvent];
        if (!event) {
            err_out = "newSharedEvent returned nil";
            return false;
        }
        fence_seq = 0;

        MTL4CounterHeapDescriptor* chdesc = [[MTL4CounterHeapDescriptor alloc] init];
        chdesc.type = MTL4CounterHeapTypeTimestamp;
        chdesc.count = counter_capacity;
        counter_heap = [device newCounterHeapWithDescriptor:chdesc error:&err];
        if (!counter_heap) {
            err_out = "newCounterHeapWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"grain.residency";
        rdesc.initialCapacity = 64;
        residency_set = [device newResidencySetWithDescriptor:rdesc error:&err];
        if (!residency_set) {
            err_out = "newResidencySetWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        [residency_set commit];
        [residency_set requestResidency];
        [queue addResidencySet:residency_set];

        return true;
    }
}

id<MTLBuffer> Metal4Context::alloc_buffer(size_t bytes, const char* label) {
    @autoreleasepool {
        size_t alloc_bytes = (bytes == 0) ? 256 : bytes;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [device newBufferWithLength:alloc_bytes options:opts];
        if (buf) {
            if (label) {
                buf.label = [NSString stringWithUTF8String:label];
            }
            [residency_set addAllocation:buf];
        }
        return buf;
    }
}

id<MTLTensor> Metal4Context::create_tensor_2d(id<MTLBuffer> buf,
                                              size_t byte_offset,
                                              MTLTensorDataType dtype,
                                              uint32_t dim0_inner,
                                              uint32_t dim1_outer,
                                              uint32_t stride1_elems,
                                              std::string& err_out) {
    @autoreleasepool {
        NSInteger dims_arr[2] = {static_cast<NSInteger>(dim0_inner), static_cast<NSInteger>(dim1_outer)};
        NSInteger strides_arr[2] = {1, static_cast<NSInteger>(stride1_elems)};

        MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
        desc.dataType = dtype;
        desc.usage = MTLTensorUsageCompute;
        desc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims_arr];
        desc.strides = [[MTLTensorExtents alloc] initWithRank:2 values:strides_arr];
        desc.storageMode = MTLStorageModeShared;
        desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;

        NSError* err = nil;
        id<MTLTensor> tensor = [buf newTensorWithDescriptor:desc offset:byte_offset error:&err];
        if (!tensor) {
            err_out = "newTensorWithDescriptor failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        [residency_set addAllocation:tensor];
        return tensor;
    }
}

id<MTLTensor> Metal4Context::create_mx_tensor_2d(id<MTLBuffer> data_buf,
                                                 size_t data_offset,
                                                 id<MTLBuffer> scale_buf,
                                                 size_t scale_offset,
                                                 MTLTensorDataType data_dtype,
                                                 uint32_t K,
                                                 uint32_t rows,
                                                 uint32_t S_elems,
                                                 std::string& err_out) {
    @autoreleasepool {
        if ((K % 32u) != 0u) {
            err_out = "MX tensor K must be a multiple of 32";
            return nil;
        }
        if ((data_offset % 128u) != 0u || (scale_offset % 128u) != 0u) {
            err_out = "MX tensor plane offsets must be 128-byte aligned";
            return nil;
        }

        NSInteger dims_arr[2] = {static_cast<NSInteger>(K), static_cast<NSInteger>(rows)};
        NSInteger strides_arr[2] = {1, static_cast<NSInteger>(S_elems)};
        NSInteger block_arr[2] = {32, 1};

        MTLTensorAuxiliaryPlaneDescriptor* aux = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
        aux.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
        aux.blockFactors = [[MTLTensorExtents alloc] initWithRank:2 values:block_arr];

        MTLTensorAuxiliaryPlaneDescriptorMap* aux_map = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
        [aux_map setDescriptor:aux forPlane:MTLTensorPlaneTypeScales];

        MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
        desc.dataType = data_dtype;
        desc.usage = MTLTensorUsageCompute;
        desc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims_arr];
        desc.strides = [[MTLTensorExtents alloc] initWithRank:2 values:strides_arr];
        desc.auxiliaryPlanes = aux_map;
        desc.storageMode = MTLStorageModeShared;
        desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;

        MTLTensorBufferAttachments* att = [[MTLTensorBufferAttachments alloc] init];
        [att setBuffer:data_buf offset:data_offset forPlane:MTLTensorPlaneTypeData];
        [att setBuffer:scale_buf offset:scale_offset forPlane:MTLTensorPlaneTypeScales];

        NSError* err = nil;
        id<MTLTensor> tensor = [device newTensorWithDescriptor:desc attachments:att error:&err];
        if (!tensor) {
            err_out = "newTensorWithDescriptor:attachments: failed: " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        [residency_set addAllocation:tensor];
        return tensor;
    }
}

void Metal4Context::commit_residency() {
    @autoreleasepool {
        [residency_set commit];
        [residency_set requestResidency];
    }
}

id<MTLLibrary> Metal4Context::compile_file(const std::string& rel_path, std::string& err_out) {
    @autoreleasepool {
        std::string full_path = (fs::path(repo_root) / rel_path).string();
        std::string inc_dir = (fs::path(repo_root) / "include").string();
        std::string src;
        if (!preprocess_msl_file(full_path, inc_dir, src, err_out)) {
            return nil;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [[MTL4LibraryDescriptor alloc] init];
        ldesc.source = [NSString stringWithUTF8String:src.c_str()];
        ldesc.options = opts;
        ldesc.name = [NSString stringWithUTF8String:rel_path.c_str()];

        NSError* err = nil;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            err_out = "MSL 4.1 compile failed for " + rel_path + ": " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        return lib;
    }
}

id<MTLComputePipelineState> Metal4Context::build_pso(id<MTLLibrary> lib,
                                                     const std::string& fn_name,
                                                     uint32_t req_tg_x,
                                                     std::string& err_out) {
    @autoreleasepool {
        MTL4LibraryFunctionDescriptor* fdesc = [[MTL4LibraryFunctionDescriptor alloc] init];
        fdesc.library = lib;
        fdesc.name = [NSString stringWithUTF8String:fn_name.c_str()];

        MTL4ComputePipelineDescriptor* pdesc = [[MTL4ComputePipelineDescriptor alloc] init];
        pdesc.computeFunctionDescriptor = fdesc;
        if (req_tg_x > 0) {
            pdesc.requiredThreadsPerThreadgroup = MTLSizeMake(req_tg_x, 1, 1);
            pdesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = ((req_tg_x % 32u) == 0u);
        }

        NSError* err = nil;
        id<MTLComputePipelineState> pso =
            [compiler newComputePipelineStateWithDescriptor:pdesc
                                        compilerTaskOptions:nil
                                                      error:&err];
        if (!pso) {
            err_out = "PSO build failed for " + fn_name + ": " +
                      std::string(err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        return pso;
    }
}

bool Metal4Context::submit_and_wait(std::string& err_out) {
    @autoreleasepool {
        const uint64_t seq = ++fence_seq;
        __block bool had_error = false;
        __block std::string cb_err;

        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            if (feedback.error) {
                had_error = true;
                cb_err = [[feedback.error localizedDescription] UTF8String];
            }
        }];

        id<MTL4CommandBuffer> cbs[1] = {cmd_buf};
        [queue commit:cbs count:1 options:opts];
        [queue signalEvent:event value:seq];

        BOOL ok = [event waitUntilSignaledValue:seq timeoutMS:60000];
        if (!ok) {
            err_out = "Timed out waiting for MTLSharedEvent value " + std::to_string(seq);
            return false;
        }
        [allocator reset];
        if (had_error) {
            err_out = "GPU commit feedback error: " + cb_err;
            return false;
        }
        return true;
    }
}

bool Metal4Context::read_timestamps(NSUInteger start_idx, NSUInteger count, std::vector<uint64_t>& ticks_out) {
    @autoreleasepool {
        NSData* data = [counter_heap resolveCounterRange:NSMakeRange(start_idx, count)];
        if (!data || data.length < count * sizeof(MTL4TimestampHeapEntry)) {
            return false;
        }
        ticks_out.resize(count);
        const auto* entries = static_cast<const MTL4TimestampHeapEntry*>(data.bytes);
        for (NSUInteger i = 0; i < count; ++i) {
            ticks_out[i] = entries[i].timestamp;
        }
        return true;
    }
}

} // namespace grain
