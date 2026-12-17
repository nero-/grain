#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

// Short Causal Depthwise 1D Convolution (Inkling-2-Mini sconv, kernel_size = 4):
//   - Static local layers  (`is_dynamic == 0`): w[d, k] = static_w[d, k]
//   - Dynamic global layers (`is_dynamic == 1`): w[m, d, k] = static_w[d, k] + dyn_w[m, d, k]
//   - Causal tap ordering: k = 0 is oldest (t - (K-1)), ..., k = K - 1 is current (t).
//   - Ring/tail state per ContinuationPool slot: [slot, state_stride_rows, D] (BF16),
//     holding the most recent (K - 1) = 3 input vectors in chronological order [t-3, t-2, t-1].
//
// STRICT NULL-ROW-0 IMMUTABILITY:
//   If `slot < 0 || uint(slot) == p.null_row_index || uint(slot) >= p.num_state_rows`,
//   the kernel NEVER writes to `state_pool` (and uses zeroed history for null slots).

GRAIN_INLINE ulong sconv_state_offset(uint slot,
                                      uint tap_row,
                                      uint d,
                                      uint state_rows_per_slot,
                                      uint D)
{
    const ulong slot_base = ulong(slot) * ulong(state_rows_per_slot) * ulong(D);
    return slot_base + ulong(tap_row) * ulong(D) + ulong(d);
}

// Decode / speculative verify step (T in 1..8) updating ContinuationPool conv state in-place.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(D, 256), B, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void sconv_step_bf16(
    device const bfloat* x           [[buffer(0)]], // [B * T, in_stride]
    device const bfloat* static_w    [[buffer(1)]], // [D, K]
    device const bfloat* dyn_w       [[buffer(2)]], // [B * T, D, K] (unused when is_dynamic == 0)
    device const int* slot_ids       [[buffer(3)]], // [B]
    device bfloat* state_pool        [[buffer(4)]], // [num_state_rows, state_stride_rows, D]
    device bfloat* out               [[buffer(5)]], // [B * T, out_stride]
    constant GrainSconvParams& p     [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint d = tgid.x * 256u + tid;
    const uint b = tgid.y;
    if (b >= p.B || d >= p.D || p.T == 0u) {
        return;
    }

    const uint K = clamp(p.kernel_size, 1u, 8u);
    const uint hist_len = K - 1u;
    const uint rows_per_slot = max(p.state_stride_rows, hist_len);

    const int slot_i = slot_ids[b];
    const bool valid_slot = (slot_i >= 0) &&
                            (uint(slot_i) != p.null_row_index) &&
                            (uint(slot_i) < p.num_state_rows);
    const uint slot = valid_slot ? uint(slot_i) : 0u;

    // Load per-channel static weights into registers.
    float sw[8];
    const ulong sw_base = ulong(d) * ulong(K);
    for (uint k = 0u; k < K; ++k) {
        sw[k] = float(static_w[sw_base + k]);
    }

    // Load prior (K - 1) history values into registers (zeroed for null/invalid slots).
    float h[7];
    for (uint r = 0u; r < hist_len; ++r) {
        if (valid_slot) {
            h[r] = float(state_pool[sconv_state_offset(slot, r, d, rows_per_slot, p.D)]);
        } else {
            h[r] = 0.0f;
        }
    }

    // Process T sequential tokens for lane b in FP32.
    for (uint t = 0u; t < p.T; ++t) {
        const uint row_idx = b * p.T + t;
        const float x_cur = float(x[grain_offset_2d(row_idx, p.in_stride, d)]);
        const ulong dw_base = (ulong(row_idx) * ulong(p.D) + ulong(d)) * ulong(K);

        float acc = 0.0f;
        for (uint k = 0u; k < hist_len; ++k) {
            float w = sw[k];
            if (p.is_dynamic != 0u) {
                w += float(dyn_w[dw_base + k]);
            }
            acc = fma(h[k], w, acc);
        }
        {
            float w_cur = sw[hist_len];
            if (p.is_dynamic != 0u) {
                w_cur += float(dyn_w[dw_base + hist_len]);
            }
            acc = fma(x_cur, w_cur, acc);
        }

        out[grain_offset_2d(row_idx, p.out_stride, d)] = bfloat(acc);

        // Shift causal history window in registers.
        if (hist_len > 0u) {
            for (uint r = 0u; r + 1u < hist_len; ++r) {
                h[r] = h[r + 1u];
            }
            h[hist_len - 1u] = x_cur;
        }
    }

    // STRICT null-row-0 immutability: skip state write when slot == null_row_index or invalid.
    if (valid_slot) {
        for (uint r = 0u; r < hist_len; ++r) {
            state_pool[sconv_state_offset(slot, r, d, rows_per_slot, p.D)] = bfloat(h[r]);
        }
    }
}

// Prefill causal depthwise conv over prompt sequences T >= 1 (starting from zero history),
// writing output [B * T, out_stride] and final tail state [slot, K-1, D] (skipping null-row-0).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(D, 256), div_ceil(T, 16), B)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void sconv_prefill_bf16(
    device const bfloat* x           [[buffer(0)]], // [B * T, in_stride]
    device const bfloat* static_w    [[buffer(1)]], // [D, K]
    device const bfloat* dyn_w       [[buffer(2)]], // [B * T, D, K] (unused when is_dynamic == 0)
    device const int* slot_ids       [[buffer(3)]], // [B]
    device bfloat* state_pool        [[buffer(4)]], // [num_state_rows, state_stride_rows, D]
    device bfloat* out               [[buffer(5)]], // [B * T, out_stride]
    constant GrainSconvParams& p     [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint d = tgid.x * 256u + tid;
    const uint t_start = tgid.y * 16u;
    const uint b = tgid.z;
    if (b >= p.B || d >= p.D || t_start >= p.T) {
        return;
    }

    const uint K = clamp(p.kernel_size, 1u, 8u);
    const uint hist_len = K - 1u;
    const uint rows_per_slot = max(p.state_stride_rows, hist_len);
    const uint t_end = min(t_start + 16u, p.T);

    float sw[8];
    const ulong sw_base = ulong(d) * ulong(K);
    for (uint k = 0u; k < K; ++k) {
        sw[k] = float(static_w[sw_base + k]);
    }

    // Seed sliding window from prompt tokens before t_start (zero-padded for t < 0).
    float h[7];
    for (uint r = 0u; r < hist_len; ++r) {
        const int prev_t = int(t_start) - int(hist_len) + int(r);
        if (prev_t >= 0) {
            const uint prev_row = b * p.T + uint(prev_t);
            h[r] = float(x[grain_offset_2d(prev_row, p.in_stride, d)]);
        } else {
            h[r] = 0.0f;
        }
    }

    for (uint t = t_start; t < t_end; ++t) {
        const uint row_idx = b * p.T + t;
        const float x_cur = float(x[grain_offset_2d(row_idx, p.in_stride, d)]);
        const ulong dw_base = (ulong(row_idx) * ulong(p.D) + ulong(d)) * ulong(K);

        float acc = 0.0f;
        for (uint k = 0u; k < hist_len; ++k) {
            float w = sw[k];
            if (p.is_dynamic != 0u) {
                w += float(dyn_w[dw_base + k]);
            }
            acc = fma(h[k], w, acc);
        }
        {
            float w_cur = sw[hist_len];
            if (p.is_dynamic != 0u) {
                w_cur += float(dyn_w[dw_base + hist_len]);
            }
            acc = fma(x_cur, w_cur, acc);
        }

        out[grain_offset_2d(row_idx, p.out_stride, d)] = bfloat(acc);

        if (hist_len > 0u) {
            for (uint r = 0u; r + 1u < hist_len; ++r) {
                h[r] = h[r + 1u];
            }
            h[hist_len - 1u] = x_cur;
        }
    }

    // Only the final time chunk (t_end == p.T) writes the tail state [K-1, D].
    if (t_end == p.T) {
        const int slot_i = slot_ids[b];
        const bool valid_slot = (slot_i >= 0) &&
                                (uint(slot_i) != p.null_row_index) &&
                                (uint(slot_i) < p.num_state_rows);
        if (valid_slot) {
            const uint slot = uint(slot_i);
            for (uint r = 0u; r < hist_len; ++r) {
                state_pool[sconv_state_offset(slot, r, d, rows_per_slot, p.D)] = bfloat(h[r]);
            }
        }
    }
}
