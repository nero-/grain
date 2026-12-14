#ifndef GRAIN_ABI_SAMPLING_H
#define GRAIN_ABI_SAMPLING_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs and ABI 6 constants for
// penalty histograms, Philox-4x32-10 batch-invariant GPU sampling, raw pre-filter
// FP32 logprobs top-K (20 / 128), and ABI 6 `(16 + T)` completion finalization.

// Sampling error codes (0 = OK, non-zero = invalid distribution / params)
#define GRAIN_SAMPLE_OK                  0u
#define GRAIN_SAMPLE_ERR_INVALID_TEMP    1u
#define GRAIN_SAMPLE_ERR_INVALID_PARAM   2u
#define GRAIN_SAMPLE_ERR_NONFINITE_LOGIT 3u
#define GRAIN_SAMPLE_ERR_ZERO_MASS       4u

// ABI 6 completion record metadata field indices (`int64[2, C, 16 + T]`)
#define GRAIN_CR_GENERATION           0u
#define GRAIN_CR_SUBMISSION_SEQ       1u
#define GRAIN_CR_CONSUMED_TOKENS      2u
#define GRAIN_CR_GENERATED_TOKENS     3u
#define GRAIN_CR_TOKEN_ID             4u
#define GRAIN_CR_STATUS               5u
#define GRAIN_CR_ERROR_CODE           6u
#define GRAIN_CR_RESERVED0            7u
#define GRAIN_CR_EMITTED_COUNT        8u
#define GRAIN_CR_OFFERED_DRAFTS       9u
#define GRAIN_CR_ACCEPTED_DRAFTS      10u
#define GRAIN_CR_COPY_OFFERED_MASK    11u
#define GRAIN_CR_CONTRACT_RESERVED    12u
#define GRAIN_CR_DRAFT_CACHE_CONSUMED 13u
#define GRAIN_CR_RESERVED1            14u
#define GRAIN_CR_VERIFICATION_WIDTH   15u
#define GRAIN_CR_HEADER_FIELDS        16u

// ABI 6 completion status codes
#define GRAIN_COMPLETION_STATUS_INACTIVE        ((int64_t)0)
#define GRAIN_COMPLETION_STATUS_ACTIVE          ((int64_t)1)
#define GRAIN_COMPLETION_STATUS_FINISHED_EOS    ((int64_t)2)
#define GRAIN_COMPLETION_STATUS_FINISHED_LENGTH ((int64_t)3)
#define GRAIN_COMPLETION_STATUS_ERROR           ((int64_t)4)

// Philox-4x32-10 constants (Salmon et al. 2011; subsequence 0, word offset 4*counter)
#define GRAIN_PHILOX_M0 0xD2511F53u
#define GRAIN_PHILOX_M1 0xCD9E8D57u
#define GRAIN_PHILOX_W0 0x9E3779B9u
#define GRAIN_PHILOX_W1 0xBB67AE85u

struct GrainPenaltyHistParams {
    uint32_t B;          // number of batch lanes
    uint32_t C;          // total request slots (bounds guard on slot_ids[b] < C)
    uint32_t vocab_size; // vocabulary size V (e.g. 151936)
    uint32_t hist_stride;// uint32 stride per slot (>= vocab_size)
};

// Per-lane sampling configuration (`GrainLaneSamplingConfig[B]`, 48 bytes each)
struct GrainLaneSamplingConfig {
    float    temperature;        // > 0.0f required
    float    top_p;              // (0.0f, 1.0f]; 1.0f disables nucleus filter
    float    min_p;              // [0.0f, 1.0f]; 0.0f disables min-p filter
    float    repetition_penalty; // > 0.0f; 1.0f disables
    float    presence_penalty;   // 0.0f disables
    float    frequency_penalty;  // 0.0f disables
    uint32_t top_k;              // 0 or >= vocab_size disables
    uint32_t slot_id;            // slot index in [0..C) for Philox RNG & penalty_hist
    uint32_t active;             // 0 = inactive lane, non-zero = active
    uint32_t use_grammar_mask;   // 0 = no mask, non-zero = apply grammar_mask[b, :]
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainPhiloxSampleParams {
    uint32_t B;                 // batch lanes
    uint32_t C;                 // total slots (bounds guard on slot_id < C)
    uint32_t vocab_size;        // vocabulary size V (e.g. 151936)
    uint32_t logits_stride;     // float stride per lane (>= vocab_size)
    uint32_t hist_stride;       // uint32 stride per slot in penalty_hist (0 disables penalties)
    uint32_t mask_stride_words; // uint32 words per lane in grammar_mask (>= ceil(V / 32))
    uint32_t _pad0;
    uint32_t _pad1;
};

// ABI 6 completion_logprobs layout: int32[2, C, T, 2 + 2*top_k]
//   [0]           = chosen_token_id
//   [1]           = float32 bits of raw pre-filter log_softmax[chosen_token_id]
//   [2 + 2*k]     = topk_token_id[k]   (k in 0..top_k-1, descending logit, ascending id tie-break)
//   [2 + 2*k + 1] = float32 bits of raw pre-filter log_softmax[topk_token_id[k]]
// For top_k = 20 -> 42 int32s; for top_k = 128 -> 258 int32s.
struct GrainLogprobsParams {
    uint32_t B;             // batch lanes
    uint32_t C;             // slot capacity
    uint32_t T;             // completion_token_capacity (default 8)
    uint32_t step_t;        // token index within [0..T) (0 for non-speculative)
    uint32_t vocab_size;    // vocabulary size V (e.g. 151936)
    uint32_t logits_stride; // float stride per lane (>= vocab_size)
    uint32_t top_k;         // 20 or 128 (<= 128)
    uint32_t _pad0;
};

// Per-lane completion metadata input (`GrainLaneCompletionInput[B]`, 48 bytes each)
struct GrainLaneCompletionInput {
    int64_t  generation;           // request generation id
    int64_t  prev_consumed_tokens; // consumed tokens before this step
    int64_t  prev_generated_tokens;// generated tokens before this step
    int32_t  step_consumed_tokens; // tokens consumed in this step
    int32_t  max_generated_tokens; // 0 = unlimited
    int32_t  eos_token_id;         // <0 = no EOS check
    uint32_t slot_id;              // destination slot in [0..C)
    uint32_t active;               // 0 = inactive, non-zero = active
    uint32_t _pad0;
};

struct GrainCompletionFinalizeParams {
    uint32_t B;                  // number of input lanes
    uint32_t C;                  // slot capacity (next power of two >= max_active)
    uint32_t T;                  // completion_token_capacity (default 8)
    uint32_t verification_width; // 1 for non-speculative
    int64_t  draft_cache_consumed; // -1 for non-speculative
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainPenaltyHistParams) == 16, "GrainPenaltyHistParams must be 16 bytes");
static_assert(alignof(GrainPenaltyHistParams) == 4, "GrainPenaltyHistParams must be 4-byte aligned");
static_assert(sizeof(GrainLaneSamplingConfig) == 48, "GrainLaneSamplingConfig must be 48 bytes");
static_assert(alignof(GrainLaneSamplingConfig) == 4, "GrainLaneSamplingConfig must be 4-byte aligned");
static_assert(sizeof(GrainPhiloxSampleParams) == 32, "GrainPhiloxSampleParams must be 32 bytes");
static_assert(alignof(GrainPhiloxSampleParams) == 4, "GrainPhiloxSampleParams must be 4-byte aligned");
static_assert(sizeof(GrainLogprobsParams) == 32, "GrainLogprobsParams must be 32 bytes");
static_assert(alignof(GrainLogprobsParams) == 4, "GrainLogprobsParams must be 4-byte aligned");
static_assert(sizeof(GrainLaneCompletionInput) == 48, "GrainLaneCompletionInput must be 48 bytes");
static_assert(alignof(GrainLaneCompletionInput) == 8, "GrainLaneCompletionInput must be 8-byte aligned");
static_assert(sizeof(GrainCompletionFinalizeParams) == 24, "GrainCompletionFinalizeParams must be 24 bytes");
static_assert(alignof(GrainCompletionFinalizeParams) == 8, "GrainCompletionFinalizeParams must be 8-byte aligned");
#endif

#endif // GRAIN_ABI_SAMPLING_H
