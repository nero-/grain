#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

GRAIN_INLINE float grain_df2_safe_tanh_f32(float z) {
    if (z >= 20.0f) return 1.0f;
    if (z <= -20.0f) return -1.0f;
    return tanh(z);
}

// ===========================================================================
// 1. dflash2_context_fuse_bf16
// ===========================================================================
//
// Concatenates captured target hidden states from `num_target_layers` (4 for
// Inkling-2-Mini, 5 for Qwen4-35B-A3B) and applies overflow-safe FP32 RMSNorm
// into the draft conditioning tensor `[B, num_target_layers * H]`.
//
// Layout:
//   target_hiddens : [num_target_layers, B, in_stride] (BF16)
//   norm_weight    : [num_target_layers * H] (FP32)
//   out            : [B, out_stride] (BF16, out_stride >= num_target_layers * H)
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void dflash2_context_fuse_bf16(
    device const bfloat* target_hiddens [[buffer(0)]],
    device const float* norm_weight     [[buffer(1)]],
    device bfloat* out                  [[buffer(2)]],
    constant GrainDflash2Params& p      [[buffer(3)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint b = tgid;
    const uint L = p.num_target_layers;
    const uint H = p.H;
    const uint total_dim = L * H;
    if (b >= p.B || total_dim == 0u) {
        return;
    }

    const ulong layer_stride = ulong(p.B) * ulong(p.in_stride);
    const ulong out_base = grain_offset_2d(b, p.out_stride, 0u);

    threadgroup float tg_max[8];
    threadgroup float tg_sq[8];
    threadgroup float tg_inv_rms;

    // Max-abs pre-pass across all L layers (safe for |x| = 1e5..1e35)
    float local_max = 0.0f;
    for (uint idx = tid; idx < total_dim; idx += 256u) {
        const uint l = idx / H;
        const uint h = idx - l * H;
        const ulong src_off = ulong(l) * layer_stride + grain_offset_2d(b, p.in_stride, h);
        local_max = max(local_max, fabs(float(target_hiddens[src_off])));
    }
    const float sg_max = simd_max(local_max);
    if (lane == 0u) {
        tg_max[simd_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_max[lane] : 0.0f;
        const float all_max = simd_max(v);
        if (lane == 0u) {
            tg_max[0] = all_max;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = tg_max[0];
    const float inv_amax = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;

    float local_sq = 0.0f;
    for (uint idx = tid; idx < total_dim; idx += 256u) {
        const uint l = idx / H;
        const uint h = idx - l * H;
        const ulong src_off = ulong(l) * layer_stride + grain_offset_2d(b, p.in_stride, h);
        const float xs = float(target_hiddens[src_off]) * inv_amax;
        local_sq = fma(xs, xs, local_sq);
    }
    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        tg_sq[simd_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sq[lane] : 0.0f;
        const float total_sq = simd_sum(v);
        if (lane == 0u) {
            float inv_rms = 0.0f;
            if (amax > 0.0f && isfinite(amax)) {
                const float mean_sq_s = total_sq / float(total_dim);
                const float eps_s = p.eps * (inv_amax * inv_amax);
                inv_rms = inv_amax * rsqrt(mean_sq_s + eps_s);
            }
            tg_inv_rms = inv_rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_inv_rms;
    for (uint idx = tid; idx < total_dim; idx += 256u) {
        const uint l = idx / H;
        const uint h = idx - l * H;
        const ulong src_off = ulong(l) * layer_stride + grain_offset_2d(b, p.in_stride, h);
        const float x = float(target_hiddens[src_off]);
        out[out_base + idx] = bfloat(x * inv_rms * norm_weight[idx]);
    }
}

// ===========================================================================
// 2. dflash2_embed_norm_mask_bf16
// ===========================================================================
//
// Gathers anchor token embedding (slot 0) and `<|MASK|>` embedding (slots 1..block_size-1)
// and applies mandatory `embed_norm` RMSNorm (FP32) -> BF16 draft block tensor.
//
// Layout:
//   embed_table       : [vocab_size, in_stride] (BF16)
//   anchor_tokens     : [B] (int32)
//   embed_norm_weight : [H] (FP32)
//   out               : [B * block_size, out_stride] (BF16)
//
// Dispatch:
//   threadgroupsPerGrid   = (block_size, B, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void dflash2_embed_norm_mask_bf16(
    device const bfloat* embed_table       [[buffer(0)]],
    device const int* anchor_tokens        [[buffer(1)]],
    device const float* embed_norm_weight  [[buffer(2)]],
    device bfloat* out                     [[buffer(3)]],
    constant GrainDflash2Params& p         [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint slot_t = tgid.x;
    const uint b = tgid.y;
    const uint H = p.H;
    if (b >= p.B || slot_t >= p.block_size || H == 0u) {
        return;
    }

    const uint out_row = b * p.block_size + slot_t;
    const ulong out_base = grain_offset_2d(out_row, p.out_stride, 0u);
    const int tok_id = (slot_t == 0u) ? anchor_tokens[b] : int(p.mask_token_id);

    if (tok_id < 0 || uint(tok_id) >= p.vocab_size) {
        for (uint h = tid; h < H; h += 256u) {
            out[out_base + h] = bfloat(0.0f);
        }
        return;
    }

    const ulong emb_base = grain_offset_2d(uint(tok_id), p.in_stride, 0u);
    threadgroup float tg_max[8];
    threadgroup float tg_sq[8];
    threadgroup float tg_inv_rms;

    float local_max = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        local_max = max(local_max, fabs(float(embed_table[emb_base + h])));
    }
    const float sg_max = simd_max(local_max);
    if (lane == 0u) {
        tg_max[simd_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_max[lane] : 0.0f;
        const float all_max = simd_max(v);
        if (lane == 0u) {
            tg_max[0] = all_max;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = tg_max[0];
    const float inv_amax = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;

    float local_sq = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        const float xs = float(embed_table[emb_base + h]) * inv_amax;
        local_sq = fma(xs, xs, local_sq);
    }
    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        tg_sq[simd_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sq[lane] : 0.0f;
        const float total_sq = simd_sum(v);
        if (lane == 0u) {
            float inv_rms = 0.0f;
            if (amax > 0.0f && isfinite(amax)) {
                const float mean_sq_s = total_sq / float(H);
                const float eps_s = p.eps * (inv_amax * inv_amax);
                inv_rms = inv_amax * rsqrt(mean_sq_s + eps_s);
            }
            tg_inv_rms = inv_rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_inv_rms;
    for (uint h = tid; h < H; h += 256u) {
        const float x = float(embed_table[emb_base + h]);
        out[out_base + h] = bfloat(x * inv_rms * embed_norm_weight[h]);
    }
}

// ===========================================================================
// 3. dflash2_shortlist_select_f32
// ===========================================================================
//
// Scores candidate shortlist (`selector_rank = 256`, `selector_top_k = 16`):
//   1. Masks any padded candidate (`token_id < 0 || token_id >= valid_vocab_size`) -> -INFINITY.
//   2. Applies correction bias + softcapping (`final_logit_softcapping * tanh(x / cap)`):
//      - `softcap_after_correction == 1` (exact PR6_INKLING2_DFLASH2 fix!):
//        adds correction first, then applies post_softcap ONLY when `isfinite(x)`,
//        strictly preserving `-INFINITY` (never collapsing `-inf` to `-30.0f`!).
//      - `softcap_after_correction == 0`:
//        applies `isfinite`-guarded softcap to base logit, then adds correction if finite.
//   3. Writes all processed shortlist scores to `out_scores[M, selector_rank]` and
//      selects exact top-`selector_top_k` candidates with deterministic smaller-token-ID
//      tie-breaking into `out_topk_ids[M, selector_top_k]` & `out_topk_scores[M, selector_top_k]`.
//
// Here M = B * block_size.
//
// Dispatch:
//   threadgroupsPerGrid   = (B * block_size, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void dflash2_shortlist_select_f32(
    device const int* candidate_ids        [[buffer(0)]], // [M, selector_rank]
    device const float* candidate_logits   [[buffer(1)]], // [M, logits_stride]
    device const float* correction_bias    [[buffer(2)]], // [M, selector_rank]
    device float* out_scores               [[buffer(3)]], // [M, selector_rank]
    device int* out_topk_ids               [[buffer(4)]], // [M, selector_top_k]
    device float* out_topk_scores          [[buffer(5)]], // [M, selector_top_k]
    constant GrainDflash2Params& p         [[buffer(6)]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    const uint total_rows = p.B * p.block_size;
    const uint R = p.selector_rank;
    const uint K_sel = p.selector_top_k;
    if (m >= total_rows || R == 0u) {
        return;
    }

    const uint valid_v = (p.valid_vocab_size > 0u) ? min(p.valid_vocab_size, p.vocab_size) : p.vocab_size;
    const uint l_stride = max(p.logits_stride, R);
    const ulong r_base = ulong(m) * ulong(R);
    const ulong l_base = ulong(m) * ulong(l_stride);
    const ulong k_base = ulong(m) * ulong(K_sel);
    const float cap = p.final_logit_softcapping;

    // Pass 1: Score, mask >= valid_vocab_size, and apply isfinite-guarded softcap.
    for (uint c = tid; c < R; c += 256u) {
        const int tok_id = candidate_ids[r_base + c];
        float score = -INFINITY;
        if (tok_id >= 0 && uint(tok_id) < valid_v) {
            const float base = candidate_logits[l_base + c];
            const float corr = correction_bias[r_base + c];
            if (p.softcap_after_correction != 0u) {
                const float s0 = isfinite(base) ? (base + corr) : base;
                if (isfinite(s0) && cap > 0.0f) {
                    score = cap * grain_df2_safe_tanh_f32(s0 / cap);
                } else {
                    score = s0; // Preserves -INFINITY strictly!
                }
            } else {
                float s0 = base;
                if (isfinite(s0) && cap > 0.0f) {
                    s0 = cap * grain_df2_safe_tanh_f32(s0 / cap);
                }
                score = isfinite(s0) ? (s0 + corr) : s0;
            }
        }
        out_scores[r_base + c] = score;
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (K_sel == 0u) {
        return;
    }

    threadgroup float tg_sg_val[8];
    threadgroup uint  tg_sg_tok[8];
    threadgroup uint  tg_sg_idx[8];
    threadgroup uint  tg_picked_idx[64];

    // Pass 2: Iterative top-K_sel selection over shortlist with smaller-token-ID tie-breaking.
    for (uint k = 0u; k < K_sel; ++k) {
        float best_val = -INFINITY;
        uint best_tok = 0xFFFFFFFFu;
        uint best_c = 0xFFFFFFFFu;

        for (uint c = tid; c < R; c += 256u) {
            bool already = false;
            for (uint j = 0u; j < k; ++j) {
                if (j < 64u && c == tg_picked_idx[j]) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float v = out_scores[r_base + c];
            const int raw_tok = candidate_ids[r_base + c];
            const uint tok_u = (raw_tok >= 0) ? uint(raw_tok) : 0xFFFFFFFEu;
            if (!isnan(v)) {
                const bool better = (best_c == 0xFFFFFFFFu) ||
                                    (v > best_val) ||
                                    (v == best_val && (tok_u < best_tok || (tok_u == best_tok && c < best_c)));
                if (better) {
                    best_val = v;
                    best_tok = tok_u;
                    best_c = c;
                }
            }
        }

        const float sg_max = simd_max(best_val);
        const uint cand_tok = (best_c != 0xFFFFFFFFu && best_val == sg_max) ? best_tok : 0xFFFFFFFFu;
        const uint sg_min_tok = simd_min(cand_tok);
        const uint cand_c = (best_c != 0xFFFFFFFFu && best_val == sg_max && best_tok == sg_min_tok) ? best_c : 0xFFFFFFFFu;
        const uint sg_min_c = simd_min(cand_c);

        if (lane == 0u) {
            tg_sg_val[simd_id] = (sg_min_c != 0xFFFFFFFFu) ? sg_max : -INFINITY;
            tg_sg_tok[simd_id] = sg_min_tok;
            tg_sg_idx[simd_id] = sg_min_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float win_val = -INFINITY;
            uint win_tok = 0xFFFFFFFFu;
            uint win_c = 0xFFFFFFFFu;
            GRAIN_UNROLL_FULL
            for (uint s = 0u; s < 8u; ++s) {
                const uint sc = tg_sg_idx[s];
                const uint st = tg_sg_tok[s];
                const float sv = tg_sg_val[s];
                if (sc != 0xFFFFFFFFu) {
                    const bool better = (win_c == 0xFFFFFFFFu) ||
                                        (sv > win_val) ||
                                        (sv == win_val && (st < win_tok || (st == win_tok && sc < win_c)));
                    if (better) {
                        win_val = sv;
                        win_tok = st;
                        win_c = sc;
                    }
                }
            }
            if (win_c != 0xFFFFFFFFu) {
                if (k < 64u) {
                    tg_picked_idx[k] = win_c;
                }
                const int raw_win = candidate_ids[r_base + win_c];
                out_topk_ids[k_base + k] = (isfinite(win_val) && raw_win >= 0 && uint(raw_win) < valid_v) ? raw_win : -1;
                out_topk_scores[k_base + k] = win_val;
            } else {
                if (k < 64u) {
                    tg_picked_idx[k] = 0xFFFFFFFFu;
                }
                out_topk_ids[k_base + k] = -1;
                out_topk_scores[k_base + k] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
