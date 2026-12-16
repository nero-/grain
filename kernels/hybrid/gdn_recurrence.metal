#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/hybrid_sidecar.h"

using namespace metal;

// Canonical FP32 Gated DeltaNet (GDN) Recurrence Kernels (report.md §1.2 / S35):
//
//   v_pred = S_{t-1} @ k_t
//   delta  = beta_t * (v_t - v_pred)
//   S_t    = alpha_t * S_{t-1} + outer(delta, k_t)
//   y_t    = S_t @ q_t
//
// CRITICAL GDN STATE PRECISION & NULL-ROW IMMUTABILITY LAWS:
// 1. Recurrent state S_t [H_gdn, d_v, d_k] MUST remain strictly FP32 in ContinuationPool
//    (never 4-bit or uncompensated 8-bit).
// 2. ContinuationPool row 0 is the immutable zeroed null row: whenever
//    `slot <= 0 || uint(slot) >= p.num_state_rows`, kernels NEVER read or write `state_pool`
//    and cleanly write `bfloat(0.0f)` to `Y_out` (overwriting poisoned outputs).
// 3. All state indexing uses 64-bit `ulong` stride arithmetic (`grain_offset_2d`).
//
// Both `gdn_decode_step_fp32` and `gdn_prefill_chunk_fp32` parallelize cleanly across
// independent `v` rows (1 simdgroup = 32 lanes per `v` row, 4 simdgroups / TG):
//   - `gdn_decode_step_fp32`   grid = (div_ceil(head_v_dim, 4), num_heads, B), TG = (128, 1, 1)
//   - `gdn_prefill_chunk_fp32` grid = (div_ceil(head_v_dim, 4), num_heads, 1), TG = (128, 1, 1)
//     (holds S[h, v, 0..d_k) in registers across the entire sequential chunk M = p.B,
//      reading S once before t=0 and writing S once after t=M-1!)

GRAIN_INLINE ulong gdn_head_state_base(uint slot,
                                       uint h,
                                       constant GrainGdnStepParams& p) {
    const ulong packed_stride = ulong(p.num_heads) * ulong(p.head_v_dim) * ulong(p.head_k_dim);
    const ulong row_stride = (p.state_row_stride > 0u) ? ulong(p.state_row_stride) : packed_stride;
    const ulong head_elems = ulong(p.head_v_dim) * ulong(p.head_k_dim);
    return grain_offset_2d_u64(ulong(slot), row_stride, ulong(p.state_offset_f32))
         + ulong(h) * head_elems;
}

// Batched single-token decode step (B slots, 1 token per slot).
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(head_v_dim, 4), num_heads, B)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void gdn_decode_step_fp32(
    device const bfloat* Q                [[buffer(0)]],
    device const bfloat* K                [[buffer(1)]],
    device const bfloat* V                [[buffer(2)]],
    device const float* alpha             [[buffer(3)]],
    device const float* beta              [[buffer(4)]],
    device const int* slot_ids            [[buffer(5)]],
    device float* state_pool              [[buffer(6)]],
    device bfloat* Y_out                  [[buffer(7)]],
    constant GrainGdnStepParams& p        [[buffer(8)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint v = tgid.x * 4u + simd_id;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || h >= p.num_heads || v >= p.head_v_dim) {
        return;
    }

    const uint d_k = p.head_k_dim;
    const uint d_v = p.head_v_dim;
    const ulong y_off = grain_offset_2d(b, p.out_stride, h * d_v + v);

    const int slot = slot_ids[b];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || d_k == 0u) {
        if (lane == 0u) {
            Y_out[y_off] = bfloat(0.0f);
        }
        return;
    }

    const ulong s_row_base = gdn_head_state_base(uint(slot), h, p) + ulong(v) * ulong(d_k);
    const ulong qk_base = grain_offset_2d(b, p.qkv_stride, h * d_k);
    const float v_val = float(V[grain_offset_2d(b, p.qkv_stride, h * d_v + v)]);
    const float a_val = alpha[grain_offset_2d(b, p.num_heads, h)];
    const float b_val = beta[grain_offset_2d(b, p.num_heads, h)];

    if (d_k <= 128u) {
        const uint k0 = lane * 4u;
        float4 s_reg = float4(0.0f);
        float4 k_reg = float4(0.0f);
        float4 q_reg = float4(0.0f);

        if (k0 + 3u < d_k && ((s_row_base & 3ull) == 0ull) && ((qk_base & 3ull) == 0ull)) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
            k_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
            q_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    s_reg[j] = state_pool[s_row_base + k0 + j];
                    k_reg[j] = float(K[qk_base + k0 + j]);
                    q_reg[j] = float(Q[qk_base + k0 + j]);
                }
            }
        }

        const float v_pred = simd_sum(dot(s_reg, k_reg));
        const float delta = b_val * (v_val - v_pred);
        const float4 s_new = fma(float4(a_val), s_reg, float4(delta) * k_reg);

        if (k0 + 3u < d_k && ((s_row_base & 3ull) == 0ull)) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s_new;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    state_pool[s_row_base + k0 + j] = s_new[j];
                }
            }
        }

        const float y_val = simd_sum(dot(s_new, q_reg));
        if (lane == 0u) {
            Y_out[y_off] = bfloat(y_val);
        }
    } else if (d_k <= 256u) {
        const uint k0 = lane * 8u;
        const uint k1 = k0 + 4u;
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        float4 k0_reg = float4(0.0f), k1_reg = float4(0.0f);
        float4 q0_reg = float4(0.0f), q1_reg = float4(0.0f);

        if (k1 + 3u < d_k && ((s_row_base & 3ull) == 0ull) && ((qk_base & 3ull) == 0ull)) {
            s0 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
            s1 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k1);
            k0_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
            k1_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k1));
            q0_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
            q1_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k1));
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    s0[j] = state_pool[s_row_base + k0 + j];
                    k0_reg[j] = float(K[qk_base + k0 + j]);
                    q0_reg[j] = float(Q[qk_base + k0 + j]);
                }
                if (k1 + j < d_k) {
                    s1[j] = state_pool[s_row_base + k1 + j];
                    k1_reg[j] = float(K[qk_base + k1 + j]);
                    q1_reg[j] = float(Q[qk_base + k1 + j]);
                }
            }
        }

        const float v_pred = simd_sum(dot(s0, k0_reg) + dot(s1, k1_reg));
        const float delta = b_val * (v_val - v_pred);
        const float4 s0_new = fma(float4(a_val), s0, float4(delta) * k0_reg);
        const float4 s1_new = fma(float4(a_val), s1, float4(delta) * k1_reg);

        if (k1 + 3u < d_k && ((s_row_base & 3ull) == 0ull)) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s0_new;
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k1) = s1_new;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) state_pool[s_row_base + k0 + j] = s0_new[j];
                if (k1 + j < d_k) state_pool[s_row_base + k1 + j] = s1_new[j];
            }
        }

        const float y_val = simd_sum(dot(s0_new, q0_reg) + dot(s1_new, q1_reg));
        if (lane == 0u) {
            Y_out[y_off] = bfloat(y_val);
        }
    } else {
        // General streaming fallback for d_k > 256
        float vp_part = 0.0f;
        for (uint k = lane; k < d_k; k += 32u) {
            vp_part = fma(state_pool[s_row_base + k], float(K[qk_base + k]), vp_part);
        }
        const float v_pred = simd_sum(vp_part);
        const float delta = b_val * (v_val - v_pred);

        float y_part = 0.0f;
        for (uint k = lane; k < d_k; k += 32u) {
            const float s_old = state_pool[s_row_base + k];
            const float kv = float(K[qk_base + k]);
            const float s_new = fma(a_val, s_old, delta * kv);
            state_pool[s_row_base + k] = s_new;
            y_part = fma(s_new, float(Q[qk_base + k]), y_part);
        }
        const float y_val = simd_sum(y_part);
        if (lane == 0u) {
            Y_out[y_off] = bfloat(y_val);
        }
    }
}

// Sequential chunk prefill step (M = p.B tokens on ContinuationPool slot = slot_ids[0]).
// Keeps FP32 recurrent state row S[h, v, 0..d_k) resident in registers for the entire chunk!
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(head_v_dim, 4), num_heads, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void gdn_prefill_chunk_fp32(
    device const bfloat* Q                [[buffer(0)]],
    device const bfloat* K                [[buffer(1)]],
    device const bfloat* V                [[buffer(2)]],
    device const float* alpha             [[buffer(3)]],
    device const float* beta              [[buffer(4)]],
    device const int* slot_ids            [[buffer(5)]],
    device float* state_pool              [[buffer(6)]],
    device bfloat* Y_out                  [[buffer(7)]],
    constant GrainGdnStepParams& p        [[buffer(8)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint v = tgid.x * 4u + simd_id;
    const uint h = tgid.y;
    const uint M = p.B;
    if (h >= p.num_heads || v >= p.head_v_dim || M == 0u) {
        return;
    }

    const uint d_k = p.head_k_dim;
    const uint d_v = p.head_v_dim;
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || d_k == 0u) {
        if (lane == 0u) {
            for (uint t = 0u; t < M; ++t) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(0.0f);
            }
        }
        return;
    }

    const ulong s_row_base = gdn_head_state_base(uint(slot), h, p) + ulong(v) * ulong(d_k);

    if (d_k <= 128u) {
        const uint k0 = lane * 4u;
        const bool s_vec = (k0 + 3u < d_k) && ((s_row_base & 3ull) == 0ull);
        float4 s_reg = float4(0.0f);
        if (s_vec) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    s_reg[j] = state_pool[s_row_base + k0 + j];
                }
            }
        }

        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            float4 k_reg = float4(0.0f);
            float4 q_reg = float4(0.0f);
            if (k0 + 3u < d_k && ((qk_base & 3ull) == 0ull)) {
                k_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
                q_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < d_k) {
                        k_reg[j] = float(K[qk_base + k0 + j]);
                        q_reg[j] = float(Q[qk_base + k0 + j]);
                    }
                }
            }

            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            const float v_pred = simd_sum(dot(s_reg, k_reg));
            const float delta = b_val * (v_val - v_pred);
            s_reg = fma(float4(a_val), s_reg, float4(delta) * k_reg);

            const float y_val = simd_sum(dot(s_reg, q_reg));
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }

        if (s_vec) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s_reg;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    state_pool[s_row_base + k0 + j] = s_reg[j];
                }
            }
        }
    } else if (d_k <= 256u) {
        const uint k0 = lane * 8u;
        const uint k1 = k0 + 4u;
        const bool s_vec = (k1 + 3u < d_k) && ((s_row_base & 3ull) == 0ull);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        if (s_vec) {
            s0 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
            s1 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k1);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) s0[j] = state_pool[s_row_base + k0 + j];
                if (k1 + j < d_k) s1[j] = state_pool[s_row_base + k1 + j];
            }
        }

        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            float4 k0_reg = float4(0.0f), k1_reg = float4(0.0f);
            float4 q0_reg = float4(0.0f), q1_reg = float4(0.0f);
            if (k1 + 3u < d_k && ((qk_base & 3ull) == 0ull)) {
                k0_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
                k1_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k1));
                q0_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
                q1_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k1));
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < d_k) {
                        k0_reg[j] = float(K[qk_base + k0 + j]);
                        q0_reg[j] = float(Q[qk_base + k0 + j]);
                    }
                    if (k1 + j < d_k) {
                        k1_reg[j] = float(K[qk_base + k1 + j]);
                        q1_reg[j] = float(Q[qk_base + k1 + j]);
                    }
                }
            }

            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            const float v_pred = simd_sum(dot(s0, k0_reg) + dot(s1, k1_reg));
            const float delta = b_val * (v_val - v_pred);
            s0 = fma(float4(a_val), s0, float4(delta) * k0_reg);
            s1 = fma(float4(a_val), s1, float4(delta) * k1_reg);

            const float y_val = simd_sum(dot(s0, q0_reg) + dot(s1, q1_reg));
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }

        if (s_vec) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s0;
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k1) = s1;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) state_pool[s_row_base + k0 + j] = s0[j];
                if (k1 + j < d_k) state_pool[s_row_base + k1 + j] = s1[j];
            }
        }
    } else {
        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            float vp_part = 0.0f;
            for (uint k = lane; k < d_k; k += 32u) {
                vp_part = fma(state_pool[s_row_base + k], float(K[qk_base + k]), vp_part);
            }
            const float v_pred = simd_sum(vp_part);
            const float delta = b_val * (v_val - v_pred);

            float y_part = 0.0f;
            for (uint k = lane; k < d_k; k += 32u) {
                const float s_old = state_pool[s_row_base + k];
                const float kv = float(K[qk_base + k]);
                const float s_new = fma(a_val, s_old, delta * kv);
                state_pool[s_row_base + k] = s_new;
                y_part = fma(s_new, float(Q[qk_base + k]), y_part);
            }
            const float y_val = simd_sum(y_part);
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }
    }
}
