#ifndef GRAIN_ABI_ATTENTION_H
#define GRAIN_ABI_ATTENTION_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for capture-safe paged KV write,
// split-KV paged GQA decode + combine, ragged paged extend (Mixed batches), and
// NAX-tiled causal flash prefill (contiguous or paged, BF16 or FP8 E4M3 KV planes).
//
// Physical paged KV plane layout: [num_pages, page_tokens, num_kv_heads, head_dim]
// Indexed with 64-bit ulong arithmetic:
//   (((ulong(phys_page) * ulong(page_tokens) + ulong(page_off)) * ulong(num_kv_heads))
//    + ulong(hkv)) * ulong(head_dim) + ulong(d)

struct GrainKvWriteParams {
    uint32_t M;            // number of input tokens
    uint32_t num_kv_heads; // H_kv (e.g. 8)
    uint32_t head_dim;     // D (e.g. 128)
    uint32_t k_stride;     // input K row stride in elements (>= H_kv * D)
    uint32_t v_stride;     // input V row stride in elements (>= H_kv * D)
    uint32_t page_tokens;  // tokens per physical page (e.g. 64)
    uint32_t num_pages;    // total physical pages allocated (bounds guard)
    uint32_t _pad0;
    float    k_scale;      // FP8 scale (K_fp8 = pack(K / k_scale)); 1.0f for BF16/unit
    float    v_scale;      // FP8 scale (V_fp8 = pack(V / v_scale)); 1.0f for BF16/unit
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GrainPagedDecodeParams {
    uint32_t B;                 // batch size (number of requests)
    uint32_t num_q_heads;       // H_q (e.g. 32)
    uint32_t num_kv_heads;      // H_kv (e.g. 8)
    uint32_t head_dim;          // D (e.g. 128)
    uint32_t q_stride;          // Q row stride in elements (>= H_q * D)
    uint32_t o_stride;          // O row stride in elements (>= H_q * D)
    uint32_t page_tokens;       // tokens per physical page (e.g. 64)
    uint32_t max_pages_per_seq; // stride of block_tables[B, max_pages_per_seq]
    uint32_t num_splits;        // split-KV partitions (>= 1)
    uint32_t num_pages;         // total physical pages (bounds guard)
    float    sm_scale;          // 1 / sqrt(D)
    float    k_scale;           // FP8 K dequant scale (1.0f for BF16/unit)
    float    v_scale;           // FP8 V dequant scale (1.0f for BF16/unit)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GrainPagedExtendParams {
    uint32_t M;                 // total ragged query tokens across batch
    uint32_t B;                 // number of block_table rows (request bound)
    uint32_t num_q_heads;       // H_q
    uint32_t num_kv_heads;      // H_kv
    uint32_t head_dim;          // D
    uint32_t q_stride;          // Q row stride in elements (>= H_q * D)
    uint32_t o_stride;          // O row stride in elements (>= H_q * D)
    uint32_t page_tokens;       // tokens per physical page (e.g. 64)
    uint32_t max_pages_per_seq; // stride of block_tables[B, max_pages_per_seq]
    uint32_t num_pages;         // total physical pages (bounds guard)
    float    sm_scale;          // 1 / sqrt(D)
    float    k_scale;           // FP8 K dequant scale (1.0f for BF16/unit)
    float    v_scale;           // FP8 V dequant scale (1.0f for BF16/unit)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GrainFlashPrefillParams {
    uint32_t M;            // query token count (chunk length)
    uint32_t kv_len;       // total visible KV tokens for this sequence
    uint32_t q_offset;     // starting KV position of query token 0 (0 for full prefill)
    uint32_t num_q_heads;  // H_q
    uint32_t num_kv_heads; // H_kv
    uint32_t head_dim;     // D (<= 128)
    uint32_t q_stride;     // Q row stride in elements (>= H_q * D)
    uint32_t k_stride;     // contiguous K stride in elements (ignored if is_paged == 1)
    uint32_t v_stride;     // contiguous V stride in elements (ignored if is_paged == 1)
    uint32_t o_stride;     // O row stride in elements (>= H_q * D)
    uint32_t page_tokens;  // tokens per physical page (used if is_paged == 1)
    uint32_t is_paged;     // 0 = contiguous K/V, 1 = paged via block_table[max_pages]
    float    sm_scale;     // 1 / sqrt(D)
    float    k_scale;      // FP8 K dequant scale (1.0f for BF16/unit)
    float    v_scale;      // FP8 V dequant scale (1.0f for BF16/unit)
    uint32_t num_pages;    // total physical pages (bounds guard when is_paged == 1)
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainKvWriteParams) == 48, "GrainKvWriteParams must be 48 bytes");
static_assert(alignof(GrainKvWriteParams) == 4, "GrainKvWriteParams must be 4-byte aligned");
static_assert(sizeof(GrainPagedDecodeParams) == 64, "GrainPagedDecodeParams must be 64 bytes");
static_assert(alignof(GrainPagedDecodeParams) == 4, "GrainPagedDecodeParams must be 4-byte aligned");
static_assert(sizeof(GrainPagedExtendParams) == 64, "GrainPagedExtendParams must be 64 bytes");
static_assert(alignof(GrainPagedExtendParams) == 4, "GrainPagedExtendParams must be 4-byte aligned");
static_assert(sizeof(GrainFlashPrefillParams) == 64, "GrainFlashPrefillParams must be 64 bytes");
static_assert(alignof(GrainFlashPrefillParams) == 4, "GrainFlashPrefillParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_ATTENTION_H
