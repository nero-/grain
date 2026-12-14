#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/attention.h"

using namespace metal;

// Separate capture-safe paged KV-write dispatch (Metal has no grid barrier).
// Writes K, V [M, H_kv, D] (BF16) into physical paged planes [num_pages, page_tokens, H_kv, D]
// using slot_mapping[M] (`page = slot / page_tokens`, `offset = slot % page_tokens`).
// Negative slots (`slot < 0`) cleanly suppress all writes for inactive/padded rows.
//
// Dispatch:
//   threadgroupsPerGrid   = (num_kv_heads, M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void paged_kv_write_bf16(
    device const bfloat* K_in         [[buffer(0)]],
    device const bfloat* V_in         [[buffer(1)]],
    device const int* slot_mapping    [[buffer(2)]],
    device bfloat* K_cache            [[buffer(3)]],
    device bfloat* V_cache            [[buffer(4)]],
    constant GrainKvWriteParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    const uint hkv = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || hkv >= p.num_kv_heads || p.page_tokens == 0u) {
        return;
    }

    const int slot = slot_mapping[m];
    if (slot < 0) {
        return;
    }

    const uint uslot = uint(slot);
    const uint phys_page = uslot / p.page_tokens;
    const uint page_off = uslot % p.page_tokens;
    if (phys_page >= p.num_pages) {
        return;
    }

    const uint D = p.head_dim;
    const ulong k_src = grain_offset_2d(m, p.k_stride, hkv * D);
    const ulong v_src = grain_offset_2d(m, p.v_stride, hkv * D);
    const ulong dst_base =
        (((ulong(phys_page) * ulong(p.page_tokens) + ulong(page_off)) * ulong(p.num_kv_heads))
         + ulong(hkv)) * ulong(D);

    for (uint d = tid; d < D; d += 128u) {
        K_cache[dst_base + d] = K_in[k_src + d];
        V_cache[dst_base + d] = V_in[v_src + d];
    }
}

// FP8 E4M3 paged KV-write: quantizes BF16 K, V via hardware metal::pack<metal_fp8_e4m3_format>
// with configurable plane scale (k_scale, v_scale; 1.0f = unit scale) and clamps to [-448, 448]
// so finite inputs never encode E4M3fn NaN (0x7F/0xFF).
//
// Dispatch:
//   threadgroupsPerGrid   = (num_kv_heads, M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void paged_kv_write_fp8(
    device const bfloat* K_in         [[buffer(0)]],
    device const bfloat* V_in         [[buffer(1)]],
    device const int* slot_mapping    [[buffer(2)]],
    device uchar* K_cache             [[buffer(3)]],
    device uchar* V_cache             [[buffer(4)]],
    constant GrainKvWriteParams& p    [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    const uint hkv = tgid.x;
    const uint m = tgid.y;
    if (m >= p.M || hkv >= p.num_kv_heads || p.page_tokens == 0u) {
        return;
    }

    const int slot = slot_mapping[m];
    if (slot < 0) {
        return;
    }

    const uint uslot = uint(slot);
    const uint phys_page = uslot / p.page_tokens;
    const uint page_off = uslot % p.page_tokens;
    if (phys_page >= p.num_pages) {
        return;
    }

    const uint D = p.head_dim;
    const ulong k_src = grain_offset_2d(m, p.k_stride, hkv * D);
    const ulong v_src = grain_offset_2d(m, p.v_stride, hkv * D);
    const ulong dst_base =
        (((ulong(phys_page) * ulong(p.page_tokens) + ulong(page_off)) * ulong(p.num_kv_heads))
         + ulong(hkv)) * ulong(D);

    const float inv_ks = (p.k_scale > 0.0f) ? (1.0f / p.k_scale) : 1.0f;
    const float inv_vs = (p.v_scale > 0.0f) ? (1.0f / p.v_scale) : 1.0f;

    // Pack 8 elements per thread when D is multiple of 8 (e.g. D=128 -> 16 active threads)
    const uint vec8_end = D & ~7u;
    const uint nvec8 = vec8_end >> 3u;
    for (uint v = tid; v < nvec8; v += 128u) {
        const uint d0 = v * 8u;
        vec<float, 8> kv, vv;
        GRAIN_UNROLL_FULL
        for (uint j = 0; j < 8u; ++j) {
            kv[j] = clamp(float(K_in[k_src + d0 + j]) * inv_ks, -GRAIN_FP8_E4M3_MAX, GRAIN_FP8_E4M3_MAX);
            vv[j] = clamp(float(V_in[v_src + d0 + j]) * inv_vs, -GRAIN_FP8_E4M3_MAX, GRAIN_FP8_E4M3_MAX);
        }
        const packed_vec<uchar, 8> kp = grain_pack_fp8_e4m3_8(kv).as_storage_type();
        const packed_vec<uchar, 8> vp = grain_pack_fp8_e4m3_8(vv).as_storage_type();
        GRAIN_UNROLL_FULL
        for (uint j = 0; j < 8u; ++j) {
            K_cache[dst_base + d0 + j] = kp[j];
            V_cache[dst_base + d0 + j] = vp[j];
        }
    }

    // Scalar tail for non-multiple-of-8 D
    if (vec8_end < D && tid == 0u) {
        vec<float, 8> kv(0.0f), vv(0.0f);
        const uint rem = D - vec8_end;
        for (uint j = 0; j < rem; ++j) {
            kv[j] = clamp(float(K_in[k_src + vec8_end + j]) * inv_ks, -GRAIN_FP8_E4M3_MAX, GRAIN_FP8_E4M3_MAX);
            vv[j] = clamp(float(V_in[v_src + vec8_end + j]) * inv_vs, -GRAIN_FP8_E4M3_MAX, GRAIN_FP8_E4M3_MAX);
        }
        const packed_vec<uchar, 8> kp = grain_pack_fp8_e4m3_8(kv).as_storage_type();
        const packed_vec<uchar, 8> vp = grain_pack_fp8_e4m3_8(vv).as_storage_type();
        for (uint j = 0; j < rem; ++j) {
            K_cache[dst_base + vec8_end + j] = kp[j];
            V_cache[dst_base + vec8_end + j] = vp[j];
        }
    }
}
