#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/moe.h"

using namespace metal;

// Exact FP32 MoE router top-k selection with deterministic tie-breaking (smaller expert ID wins).
// Supports:
//   - softmax_before_topk == 0: select top_k largest logits first, then softmax over those top_k
//                               (GPT-OSS convention).
//   - softmax_before_topk == 1: softmax over all E experts, select top_k, and renormalize
//                               if normalize_weights != 0.
//   - has_bias == 1: adds router_bias[e] to logits[m, e] prior to selection & softmax.
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups)
[[kernel]] void router_topk_f32(
    device const float* logits              [[buffer(0)]],
    device const float* bias                [[buffer(1)]],
    device int* expert_ids                  [[buffer(2)]],
    device float* expert_weights            [[buffer(3)]],
    constant GrainRouterTopkParams& p       [[buffer(4)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M) {
        return;
    }

    const uint E = p.num_experts;
    const uint K_top = p.top_k;
    const ulong row_base = grain_offset_2d(m, p.logits_stride, 0u);
    const ulong out_base = ulong(m) * ulong(K_top);

    threadgroup float tg_sg_val[4];
    threadgroup uint  tg_sg_id[4];
    threadgroup float tg_sg_sum[4];
    threadgroup int   tg_sel_ids[64];
    threadgroup float tg_sel_vals[64];

    // Iteratively select K_top largest logits with deterministic smaller-ID tie-breaking.
    for (uint k = 0u; k < K_top; ++k) {
        float best_val = -INFINITY;
        uint best_id = 0xFFFFFFFFu;

        for (uint e = tid; e < E; e += 128u) {
            bool already_selected = false;
            for (uint j = 0u; j < k; ++j) {
                const int prev_id = (j < 64u) ? tg_sel_ids[j] : expert_ids[out_base + j];
                if (int(e) == prev_id) {
                    already_selected = true;
                    break;
                }
            }
            if (already_selected) {
                continue;
            }
            float v = logits[row_base + e];
            if (p.has_bias != 0u) {
                v += bias[e];
            }
            if (best_id == 0xFFFFFFFFu || v > best_val || (v == best_val && e < best_id)) {
                best_val = v;
                best_id = e;
            }
        }

        // Simdgroup reduction: max value, then min expert ID among lanes tied at sg_max.
        const float sg_max = simd_max(best_val);
        const uint cand_id = (best_id != 0xFFFFFFFFu && best_val == sg_max) ? best_id : 0xFFFFFFFFu;
        const uint sg_best_id = simd_min(cand_id);

        if (lane == 0u) {
            tg_sg_val[simd_id] = (sg_best_id != 0xFFFFFFFFu) ? sg_max : -INFINITY;
            tg_sg_id[simd_id] = sg_best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float win_val = -INFINITY;
            uint win_id = 0xFFFFFFFFu;
            GRAIN_UNROLL_FULL
            for (uint s = 0u; s < 4u; ++s) {
                const uint sid = tg_sg_id[s];
                const float sval = tg_sg_val[s];
                if (sid != 0xFFFFFFFFu) {
                    if (win_id == 0xFFFFFFFFu || sval > win_val || (sval == win_val && sid < win_id)) {
                        win_val = sval;
                        win_id = sid;
                    }
                }
            }
            const int chosen = (win_id != 0xFFFFFFFFu) ? int(win_id) : -1;
            expert_ids[out_base + k] = chosen;
            if (k < 64u) {
                tg_sel_ids[k] = chosen;
                tg_sel_vals[k] = win_val;
            } else {
                // Temporarily store selected logit in expert_weights when top_k > 64.
                expert_weights[out_base + k] = win_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (K_top == 0u) {
        return;
    }

    if (p.softmax_before_topk != 0u) {
        // Global max over all E experts is the top-1 selected value.
        const float global_max = (E > 0u) ? tg_sel_vals[0] : 0.0f;
        float local_sum = 0.0f;
        for (uint e = tid; e < E; e += 128u) {
            float v = logits[row_base + e];
            if (p.has_bias != 0u) {
                v += bias[e];
            }
            local_sum += exp(v - global_max);
        }
        const float sg_sum = simd_sum(local_sum);
        if (lane == 0u) {
            tg_sg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const float total_exp = (tg_sg_sum[0] + tg_sg_sum[1]) + (tg_sg_sum[2] + tg_sg_sum[3]);
            const float inv_total = (total_exp > 0.0f) ? (1.0f / total_exp) : 0.0f;
            float sel_sum = 0.0f;
            for (uint k = 0u; k < K_top; ++k) {
                const int chosen = (k < 64u) ? tg_sel_ids[k] : expert_ids[out_base + k];
                if (chosen < 0) {
                    expert_weights[out_base + k] = 0.0f;
                } else {
                    const float val = (k < 64u) ? tg_sel_vals[k] : expert_weights[out_base + k];
                    const float w = exp(val - global_max) * inv_total;
                    expert_weights[out_base + k] = w;
                    sel_sum += w;
                }
            }
            if (p.normalize_weights != 0u && sel_sum > 0.0f) {
                const float inv_sel = 1.0f / sel_sum;
                for (uint k = 0u; k < K_top; ++k) {
                    expert_weights[out_base + k] *= inv_sel;
                }
            }
        }
    } else {
        // Softmax over the selected top_k logits only (GPT-OSS convention).
        if (tid == 0u) {
            const float max_sel = (E > 0u) ? tg_sel_vals[0] : 0.0f;
            float sel_sum = 0.0f;
            for (uint k = 0u; k < K_top; ++k) {
                const int chosen = (k < 64u) ? tg_sel_ids[k] : expert_ids[out_base + k];
                if (chosen < 0) {
                    expert_weights[out_base + k] = 0.0f;
                } else {
                    const float val = (k < 64u) ? tg_sel_vals[k] : expert_weights[out_base + k];
                    const float w = exp(val - max_sel);
                    expert_weights[out_base + k] = w;
                    sel_sum += w;
                }
            }
            const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
            for (uint k = 0u; k < K_top; ++k) {
                expert_weights[out_base + k] *= inv_sel;
            }
        }
    }
}
