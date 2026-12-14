#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/sampling.h"

using namespace metal;

// Writes exact ABI 6 `(16 + T)` int64 completion records into
//   completion_records: int64[2, C, 16 + T]
// indexed by `frame_index[0] & 1` and `inputs[b].slot_id`, stamping `submission_sequence[0]`
// and all 16 metadata fields + `tokens[0..T-1]`.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(B, 32), 1, 1)
//   threadsPerThreadgroup = (32, 1, 1)
[[kernel]] void completion_finalize_abi6(
    device const GrainLaneCompletionInput* inputs [[buffer(0)]], // [B]
    device const int* sampled_tokens              [[buffer(1)]], // [B]
    device const uint* sampled_errors             [[buffer(2)]], // [B]
    device const int* frame_index                 [[buffer(3)]], // [1]
    device const long* submission_sequence        [[buffer(4)]], // [1]
    device long* completion_records               [[buffer(5)]], // [2, C, 16 + T]
    constant GrainCompletionFinalizeParams& p     [[buffer(6)]],
    uint gid                                      [[thread_position_in_grid]])
{
    if (gid >= p.B) {
        return;
    }

    const GrainLaneCompletionInput in = inputs[gid];
    if (in.slot_id >= p.C) {
        return;
    }

    const uint frame = uint(frame_index[0]) & 1u;
    const long sub_seq = submission_sequence[0];
    const uint stride = GRAIN_CR_HEADER_FIELDS + p.T;
    const ulong rec_base =
        (ulong(frame) * ulong(p.C) + ulong(in.slot_id)) * ulong(stride);

    device long* rec = completion_records + rec_base;

    if (in.active == 0u) {
        rec[GRAIN_CR_GENERATION]           = 0l;
        rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
        rec[GRAIN_CR_CONSUMED_TOKENS]      = 0l;
        rec[GRAIN_CR_GENERATED_TOKENS]     = 0l;
        rec[GRAIN_CR_TOKEN_ID]             = -1l;
        rec[GRAIN_CR_STATUS]               = GRAIN_COMPLETION_STATUS_INACTIVE;
        rec[GRAIN_CR_ERROR_CODE]           = 0l;
        rec[GRAIN_CR_RESERVED0]            = 0l;
        rec[GRAIN_CR_EMITTED_COUNT]        = 0l;
        rec[GRAIN_CR_OFFERED_DRAFTS]       = 0l;
        rec[GRAIN_CR_ACCEPTED_DRAFTS]      = 0l;
        rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
        rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
        rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = p.draft_cache_consumed;
        rec[GRAIN_CR_RESERVED1]            = 0l;
        rec[GRAIN_CR_VERIFICATION_WIDTH]   = long(p.verification_width);
        for (uint t = 0u; t < p.T; ++t) {
            rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
        }
        return;
    }

    const uint err_code = sampled_errors[gid];
    const int tok = sampled_tokens[gid];
    const long new_consumed = in.prev_consumed_tokens + long(in.step_consumed_tokens);

    if (err_code != GRAIN_SAMPLE_OK || tok < 0) {
        rec[GRAIN_CR_GENERATION]           = in.generation;
        rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
        rec[GRAIN_CR_CONSUMED_TOKENS]      = new_consumed;
        rec[GRAIN_CR_GENERATED_TOKENS]     = in.prev_generated_tokens;
        rec[GRAIN_CR_TOKEN_ID]             = -1l;
        rec[GRAIN_CR_STATUS]               = GRAIN_COMPLETION_STATUS_ERROR;
        rec[GRAIN_CR_ERROR_CODE]           = (err_code != GRAIN_SAMPLE_OK) ? long(err_code) : long(GRAIN_SAMPLE_ERR_ZERO_MASS);
        rec[GRAIN_CR_RESERVED0]            = 0l;
        rec[GRAIN_CR_EMITTED_COUNT]        = 0l;
        rec[GRAIN_CR_OFFERED_DRAFTS]       = 0l;
        rec[GRAIN_CR_ACCEPTED_DRAFTS]      = 0l;
        rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
        rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
        rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = p.draft_cache_consumed;
        rec[GRAIN_CR_RESERVED1]            = 0l;
        rec[GRAIN_CR_VERIFICATION_WIDTH]   = long(p.verification_width);
        for (uint t = 0u; t < p.T; ++t) {
            rec[GRAIN_CR_HEADER_FIELDS + t] = -1l;
        }
        return;
    }

    const long new_generated = in.prev_generated_tokens + 1l;
    long status = GRAIN_COMPLETION_STATUS_ACTIVE;
    if (in.eos_token_id >= 0 && tok == in.eos_token_id) {
        status = GRAIN_COMPLETION_STATUS_FINISHED_EOS;
    } else if (in.max_generated_tokens > 0 && new_generated >= long(in.max_generated_tokens)) {
        status = GRAIN_COMPLETION_STATUS_FINISHED_LENGTH;
    }

    rec[GRAIN_CR_GENERATION]           = in.generation;
    rec[GRAIN_CR_SUBMISSION_SEQ]       = sub_seq;
    rec[GRAIN_CR_CONSUMED_TOKENS]      = new_consumed;
    rec[GRAIN_CR_GENERATED_TOKENS]     = new_generated;
    rec[GRAIN_CR_TOKEN_ID]             = long(tok);
    rec[GRAIN_CR_STATUS]               = status;
    rec[GRAIN_CR_ERROR_CODE]           = 0l;
    rec[GRAIN_CR_RESERVED0]            = 0l;
    rec[GRAIN_CR_EMITTED_COUNT]        = 1l;
    rec[GRAIN_CR_OFFERED_DRAFTS]       = 0l;
    rec[GRAIN_CR_ACCEPTED_DRAFTS]      = 0l;
    rec[GRAIN_CR_COPY_OFFERED_MASK]    = 0l;
    rec[GRAIN_CR_CONTRACT_RESERVED]    = -1l;
    rec[GRAIN_CR_DRAFT_CACHE_CONSUMED] = p.draft_cache_consumed;
    rec[GRAIN_CR_RESERVED1]            = 0l;
    rec[GRAIN_CR_VERIFICATION_WIDTH]   = long(p.verification_width);

    for (uint t = 0u; t < p.T; ++t) {
        rec[GRAIN_CR_HEADER_FIELDS + t] = (t == 0u) ? long(tok) : -1l;
    }
}
