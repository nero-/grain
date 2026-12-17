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

// Dynamic-length gated NAX QSA 4o6kv flash prefill (D <= 256, Wave 2A).
// Reads dynamic per-row positions[M] (positions[r] < 0 -> padded/zero output) and seq_lens[0].
struct GrainFlashPrefillQsaParams {
    uint32_t M;                 // query token chunk length
    uint32_t num_q_heads;       // H_q (e.g. 16 for Qwen4)
    uint32_t num_kv_heads;      // H_kv (e.g. 2 for Qwen4)
    uint32_t head_dim;          // D (256 or 128, multiple of 16)
    uint32_t q_stride;          // Q row stride in elements (>= H_q * D)
    uint32_t gate_stride;       // gate_in row stride in elements (>= H_q * D)
    uint32_t o_stride;          // O row stride in elements (>= H_q * D)
    uint32_t page_tokens;       // tokens per physical page (e.g. 64)
    uint32_t max_pages_per_seq; // bounds guard for block_table
    uint32_t num_pages;         // total physical pages allocated
    uint32_t is_paged;          // 1 = paged via block_table, 0 = contiguous K/V
    uint32_t has_output_gate;   // 1 = multiply O by sigmoid(gate_in) in epilogue
    float    sm_scale;          // 1 / sqrt(D)
    float    k_scale;           // global K scale (default 1.0f)
    float    v_scale;           // global V scale (default 1.0f)
    uint32_t k_heads_stride;    // contiguous KV heads stride when is_paged == 0 (0 = num_kv_heads)
};

// Inkling-2-Mini Rel-Bias + Sink + Gate NAX Flash Prefill (D <= 128, Wave 2A).
// Supports local sliding-window circular ring (is_local == 1) and global paged KV (is_local == 0).
struct GrainFlashPrefillRelSinkParams {
    uint32_t M;                 // query token chunk length
    uint32_t num_q_heads;       // H_q (e.g. 24)
    uint32_t num_kv_heads;      // H_kv (e.g. 8)
    uint32_t head_dim;          // D (128)
    uint32_t d_rel;             // relative position projection dim (16, <= 32)
    uint32_t rel_extent;        // relative distance table extent (1024)
    uint32_t is_local;          // 1 = circular ring [kv_cap, Hkv*D], 0 = paged [num_pages, page_tokens, Hkv*D]
    uint32_t window_size;       // local sliding window size (1024; ignored if is_local == 0)
    uint32_t kv_cap;            // local ring buffer capacity (used when is_local == 1)
    uint32_t page_tokens;       // tokens per physical page (128 when is_local == 0)
    uint32_t max_pages_per_seq; // bounds guard for block_table (when is_local == 0)
    uint32_t num_pages;         // total physical pages (bounds guard when is_local == 0)
    float    sm_scale;          // 1 / sqrt(D)
    float    log_alpha;         // log scaling alpha (used when apply_log_scaling != 0 && is_local == 0)
    uint32_t log_floor;         // log scaling n_floor (e.g. 128)
    uint32_t flags;             // bit 0: has_output_gate, bit 1: apply_log_scaling, bit 2: sink_per_token (1=[M,Hq], 0=[Hq])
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
static_assert(sizeof(GrainFlashPrefillQsaParams) == 64, "GrainFlashPrefillQsaParams must be 64 bytes");
static_assert(alignof(GrainFlashPrefillQsaParams) == 4, "GrainFlashPrefillQsaParams must be 4-byte aligned");
static_assert(sizeof(GrainFlashPrefillRelSinkParams) == 64, "GrainFlashPrefillRelSinkParams must be 64 bytes");
static_assert(alignof(GrainFlashPrefillRelSinkParams) == 4, "GrainFlashPrefillRelSinkParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_ATTENTION_H
