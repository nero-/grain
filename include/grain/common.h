#ifndef GRAIN_COMMON_H
#define GRAIN_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

static_assert(__METAL_VERSION__ >= 410,
              "grain requires MSL 4.1 (MTLLanguageVersion4_1)");

#define GRAIN_INLINE inline
#define GRAIN_UNROLL_FULL _Pragma("clang loop unroll(full)")
#define GRAIN_CONSTEXPR constexpr

// 64-bit stride arithmetic (mandatory for ContinuationPool & large >4 GiB buffers)
GRAIN_INLINE ulong grain_offset_2d(uint row, uint row_stride, uint col) {
    return ulong(row) * ulong(row_stride) + ulong(col);
}

GRAIN_INLINE ulong grain_offset_2d_u64(ulong row, ulong row_stride, ulong col) {
    return row * row_stride + col;
}

// ContinuationPool null-row immutability guard (row 0 is strictly read-only)
GRAIN_INLINE bool grain_state_row_writable(bool active, uint slot) {
    return active && (slot > 0u);
}

// Cooperative tensor validity check helper (MSL 4.1 uses is_valid_element, not get_mask)
template <typename CoopTensor>
GRAIN_INLINE bool grain_ct_valid(const thread CoopTensor& ct, uint16_t idx) {
    return ct.is_valid_element(idx);
}

#else // Host C / C++ / ObjC++

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
#define GRAIN_INLINE inline
#define GRAIN_CONSTEXPR constexpr
#else
#define GRAIN_INLINE static inline
#define GRAIN_CONSTEXPR
#endif

#endif // __METAL_VERSION__

// Base-2 softmax constants (used across attention & online softmax kernels)
#ifndef GRAIN_LOG2E
#define GRAIN_LOG2E 1.44269504088896340736f
#endif

#ifndef GRAIN_LN2
#define GRAIN_LN2 0.69314718055994530942f
#endif

// Metal 4 / Apple Silicon alignment constants (verified macOS 27.2.1 SDK)
#define GRAIN_TENSOR_STRIDE_ALIGN_BYTES 128u
#define GRAIN_TENSOR_OFFSET_ALIGN_BYTES 128u
#define GRAIN_TENSOR_INNER_MULT_ELEMS   32u
#define GRAIN_MX_BLOCK_SIZE             32u
#define GRAIN_QA8_GROUP_SIZE            64u
#define GRAIN_STATE_ALIGN_BYTES         256u
#define GRAIN_PAGE_ALIGN_BYTES          16384u

// Alignment & ceiling-division helpers
GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_align_up_u32(uint32_t value, uint32_t align) {
    return (value + (align - 1u)) & ~(align - 1u);
}

GRAIN_INLINE GRAIN_CONSTEXPR uint64_t grain_align_up_u64(uint64_t value, uint64_t align) {
    return (value + (align - 1ull)) & ~(align - 1ull);
}

GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

GRAIN_INLINE GRAIN_CONSTEXPR uint64_t grain_div_ceil_u64(uint64_t num, uint64_t den) {
    return (num + den - 1ull) / den;
}

// Silicon-verified sub-byte / 1-byte MTLTensor outer stride rules:
//   4-bit (MXFP4, INT4): 128 B = 256 elements -> S_elems = align_up(K, 256)
//   8-bit (MXFP8, INT8): 128 B = 128 elements -> S_elems = align_up(K, 128)
//   2-bit (INT2):        128 B = 512 elements -> S_elems = align_up(K, 512)
//   UE8M0 scale row stride (bytes) MUST equal S_elems / 32 (not K / 32!).
GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_s_elems_4bit(uint32_t K) {
    return grain_align_up_u32(K, 256u);
}

GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_s_elems_8bit(uint32_t K) {
    return grain_align_up_u32(K, 128u);
}

GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_s_elems_2bit(uint32_t K) {
    return grain_align_up_u32(K, 512u);
}

GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_scale_stride_ue8m0(uint32_t s_elems) {
    return s_elems / GRAIN_MX_BLOCK_SIZE;
}

#endif // GRAIN_COMMON_H
