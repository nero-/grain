#ifndef GRAIN_ABI_STATE_H
#define GRAIN_ABI_STATE_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for ContinuationPool state copy
// (Init / Snapshot / Restore with immutable null row 0), terminal hidden save, and
// embedding lookup / row gather / row scatter kernels.
//
// All ContinuationPool kernels use explicit 64-bit ulong stride arithmetic:
//   ulong(row) * ulong(row_stride) + ulong(col)
// and guard every write on `active && dst_row > 0 && dst_row < total_rows`.

struct GrainStateCopyParams {
    uint32_t B;          // number of batch lanes
    uint32_t total_rows; // total rows in ContinuationPool (>= 2; row 0 is immutable null row)
    uint32_t row_bytes;  // bytes to copy per row
    uint32_t row_stride; // ContinuationPool row stride in bytes (>= region_off + row_bytes)
    uint32_t mode;       // 0 = Init (src forced to null row 0), 1 = Copy/Snapshot/Restore
    uint32_t region_off; // byte offset within each row (0 for full-row copy)
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainSaveHiddenParams {
    uint32_t B;             // number of batch lanes
    uint32_t M;             // total rows in hidden buffer (bounds guard on token_rows[b])
    uint32_t H;             // hidden dimension (bfloat elements)
    uint32_t hidden_stride; // elements per row in hidden buffer (>= H)
    uint32_t total_rows;    // total rows in ContinuationPool (>= 2)
    uint32_t row_stride;    // ContinuationPool row stride in bytes
    uint32_t region_off;    // byte offset of last_hidden region within row (must be 2-byte aligned; 256 B in serving)
    uint32_t _pad0;
};

struct GrainGatherRowsParams {
    uint32_t count;        // number of rows to gather/scatter
    uint32_t num_src_rows; // row bound on src table (vocab size V or token count M)
    uint32_t num_dst_rows; // row bound on dst table
    uint32_t H;            // elements per row (bfloat)
    uint32_t src_stride;   // src row stride in elements (>= H)
    uint32_t dst_stride;   // dst row stride in elements (>= H)
    uint32_t _pad0;
    uint32_t _pad1;
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainStateCopyParams) == 32, "GrainStateCopyParams must be 32 bytes");
static_assert(alignof(GrainStateCopyParams) == 4, "GrainStateCopyParams must be 4-byte aligned");
static_assert(sizeof(GrainSaveHiddenParams) == 32, "GrainSaveHiddenParams must be 32 bytes");
static_assert(alignof(GrainSaveHiddenParams) == 4, "GrainSaveHiddenParams must be 4-byte aligned");
static_assert(sizeof(GrainGatherRowsParams) == 32, "GrainGatherRowsParams must be 32 bytes");
static_assert(alignof(GrainGatherRowsParams) == 4, "GrainGatherRowsParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_STATE_H
