#ifndef GRAIN_PACKED_NUMERIC_H
#define GRAIN_PACKED_NUMERIC_H

#include "grain/common.h"

// Target peak exponent for per-row power-of-two bfloat -> half pre-scaling.
// Peak row value maps into [2^4, 2^5) = [16, 32):
//   - 10+ bits headroom below FP16 max (65504), safe even with MXFP4 scales;
//   - 18+ bits of normal FP16 dynamic range below peak (plus 10 subnormal bits);
//   - Exact power-of-two exponent shift preserves all 7 BF16 mantissa bits with
//     ZERO rounding error on normal values and ZERO NaN/Inf on |x| = 1e5..1e35.
#define GRAIN_PRESCALE_TARGET_EXP 4
#define GRAIN_PRESCALE_MIN_EXP   -116
#define GRAIN_PRESCALE_MAX_EXP    117

// OCP MX format finite maxima
#define GRAIN_FP4_E2M1_MAX 6.0f
#define GRAIN_FP8_E4M3_MAX 448.0f

// Block-16 4o6kv KV-cache layout constants (E2M1 + E4M3 4-or-6 L1-MAE)
#define GRAIN_4O6KV_BLOCK_SIZE 16u

// Contiguous per-head byte size for 4o6kv: (D / 2) data bytes + (D / 16) E4M3 scale bytes = 9 * (D / 16).
//   D = 128 -> 72 B (8-byte aligned)
//   D = 256 -> 144 B (16-byte aligned)
GRAIN_INLINE GRAIN_CONSTEXPR uint32_t grain_4o6kv_head_bytes(uint32_t head_dim) {
    return (head_dim >> 1u) + (head_dim >> 4u);
}

#ifdef __METAL_VERSION__

#include <metal_packed_numeric>

// ---------------------------------------------------------------------------
// Power-of-two exponent pre-scale helpers (bfloat -> half -> float epilogue)
// ---------------------------------------------------------------------------

// Returns exact normal FP32 power-of-two 2^e for e in [-126, 127].
GRAIN_INLINE float grain_exp2_int(int e) {
    int biased = clamp(e + 127, 1, 254);
    return as_type<float>(uint(biased) << 23u);
}

// Given row max_abs (non-negative float), compute integer exponent e_i such that
// max_abs * 2^(-e_i) lies in [2^GRAIN_PRESCALE_TARGET_EXP, 2^(TARGET+1)).
// Returns 0 when max_abs == 0 or non-finite.
GRAIN_INLINE int grain_prescale_exp_bf16_to_half(float max_abs) {
    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
        return 0;
    }
    uint bits = as_type<uint>(max_abs);
    int raw_exp = int((bits >> 23u) & 0xFFu);
    if (raw_exp == 0) {
        // Subnormal float32 input -> shift up to normal half range
        return GRAIN_PRESCALE_MIN_EXP;
    }
    int unbiased_exp = raw_exp - 127;
    int e = unbiased_exp - GRAIN_PRESCALE_TARGET_EXP;
    return clamp(e, GRAIN_PRESCALE_MIN_EXP, GRAIN_PRESCALE_MAX_EXP);
}

// Compute forward rescale (2^e_i, stored per row for epilogue) and inverse
// pre-scale (2^(-e_i), multiplied into bfloat -> half) in one call.
GRAIN_INLINE void grain_prescale_factors(float max_abs,
                                         thread float& out_row_scale,
                                         thread float& out_inv_scale) {
    int e = grain_prescale_exp_bf16_to_half(max_abs);
    out_row_scale = grain_exp2_int(e);
    out_inv_scale = grain_exp2_int(-e);
}

// ---------------------------------------------------------------------------
// OCP MX UE8M0 scale conversion helpers (bias = 127)
// ---------------------------------------------------------------------------

// Decode UE8M0 byte e to FP32:
//   e == 255 -> NaN (OCP MX reserved)
//   e == 0   -> 2^-127 (IEEE-754 float32 subnormal 0x00400000)
//   1..254   -> 2^(e - 127)
GRAIN_INLINE float grain_ue8m0_to_float(uchar e) {
    if (e == 255u) {
        return NAN;
    }
    if (e == 0u) {
        return as_type<float>(0x00400000u);
    }
    return as_type<float>(uint(e) << 23u);
}

// Compute exact power-of-two UE8M0 scale byte `e` such that:
//   max_abs / 2^(e - 127) <= max_fmt
// Clamps `e` to [1, 254] (returns 127 = 1.0 when max_abs == 0).
GRAIN_INLINE uchar grain_float_to_ue8m0_ceil(float max_abs, float max_fmt) {
    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
        return uchar(127u);
    }
    float ratio = max_abs / max_fmt;
    uint bits = as_type<uint>(ratio);
    int raw_exp = int((bits >> 23u) & 0xFFu);
    uint mant = bits & 0x7FFFFFu;
    int biased = raw_exp + (mant != 0u ? 1 : 0);
    return uchar(clamp(biased, 1, 254));
}

// Inverse of UE8M0 byte e (2^(127 - e)) for scaling values prior to hardware pack.
GRAIN_INLINE float grain_ue8m0_inv_float(uchar e) {
    int inv_biased = clamp(254 - int(e), 1, 254);
    return as_type<float>(uint(inv_biased) << 23u);
}

// ---------------------------------------------------------------------------
// Hardware <metal_packed_numeric> pack / unpack wrappers
// ---------------------------------------------------------------------------

// Pack 8 float values into 4 bytes (packed_metal_fp4_e2m1<8>).
GRAIN_INLINE packed_metal_fp4_e2m1<8> grain_pack_fp4_8(vec<float, 8> v) {
    return metal::pack<metal_fp4_e2m1_format>(v);
}

// Pack 16 float values into 8 bytes (packed_metal_fp4_e2m1<16>).
GRAIN_INLINE packed_metal_fp4_e2m1<16> grain_pack_fp4_16(vec<float, 16> v) {
    return metal::pack<metal_fp4_e2m1_format>(v);
}

// Unpack 16 FP4 E2M1 values (8 bytes) into vec<T, 16> (T = float, half, or bfloat).
template <typename T>
GRAIN_INLINE vec<T, 16> grain_unpack_fp4_16(packed_vec<uchar, 8> raw_bytes) {
    packed_metal_fp4_e2m1<16> p(raw_bytes);
    return metal::unpack<T>(p);
}

// Unpack 8 FP4 E2M1 values (4 bytes) into vec<T, 8>.
template <typename T>
GRAIN_INLINE vec<T, 8> grain_unpack_fp4_8(packed_vec<uchar, 4> raw_bytes) {
    packed_metal_fp4_e2m1<8> p(raw_bytes);
    return metal::unpack<T>(p);
}

// Pack 8 float values into 8 bytes (packed_metal_fp8_e4m3<8>).
GRAIN_INLINE packed_metal_fp8_e4m3<8> grain_pack_fp8_e4m3_8(vec<float, 8> v) {
    return metal::pack<metal_fp8_e4m3_format>(v);
}

// Unpack 8 FP8 E4M3 values (8 bytes) into vec<T, 8>.
template <typename T>
GRAIN_INLINE vec<T, 8> grain_unpack_fp8_e4m3_8(packed_vec<uchar, 8> raw_bytes) {
    packed_metal_fp8_e4m3<8> p(raw_bytes);
    return metal::unpack<T>(p);
}

// Unpack 16 signed int4b values (8 bytes, two's complement [-8, 7]) into vec<T, 16>.
template <typename T>
GRAIN_INLINE vec<T, 16> grain_unpack_int4_16(packed_vec<uchar, 8> raw_bytes) {
    packed_int4b<16> p(raw_bytes);
    return metal::unpack<T>(p);
}

// Unpack 8 signed int4b values (4 bytes) into vec<T, 8>.
template <typename T>
GRAIN_INLINE vec<T, 8> grain_unpack_int4_8(packed_vec<uchar, 4> raw_bytes) {
    packed_int4b<8> p(raw_bytes);
    return metal::unpack<T>(p);
}

// ---------------------------------------------------------------------------
// Block-16 4o6kv KV-cache pack/unpack helpers (E2M1 + E4M3 4-or-6 L1-MAE)
// ---------------------------------------------------------------------------

// Exact zero-LUT, zero-branch FP4 E2M1 -> half2 bit-identity (same technique as qmv4_mxfp4):
// For EVERY nibble `nib = (s << 3) | mag` (mag in 0..7, including 0.0 and subnormal 0.5):
//   as_type<half>(ushort(((nib & 7u) << 9u) | ((nib & 8u) << 12u))) == fp4_e2m1(nib) * 2^-14
// Decodes 4 packed FP4 nibbles (low 16 bits of `packed4`) into float4 scaled by 2^-14.
GRAIN_INLINE float4 grain_fp4_4_scaled_f32(uint packed4) {
    const uint h01 = ((packed4 & 0x0007u) << 9u)  | ((packed4 & 0x0008u) << 12u)
                   | ((packed4 & 0x0070u) << 21u) | ((packed4 & 0x0080u) << 24u);
    const uint h23 = ((packed4 & 0x0700u) << 1u)  | ((packed4 & 0x0800u) << 4u)
                   | ((packed4 & 0x7000u) << 13u) | ((packed4 & 0x8000u) << 16u);
    const half2 v01 = as_type<half2>(h01);
    const half2 v23 = as_type<half2>(h23);
    return float4(float(v01.x), float(v01.y), float(v23.x), float(v23.y));
}

// Exact zero-LUT, zero-branch FP8 E4M3 -> half bit-identity for finite non-negative bytes
// `s_byte in [0x00, 0x7E]` (including 0.0 and all 7 subnormals 1/512..7/512):
//   as_type<half>(ushort(uint(s_byte) << 7u)) == fp8_e4m3(s_byte) * 2^-8
// Multiplying by 256.0f (2^8) yields exact FP32 E4M3 value; multiplying by 4194304.0f (2^22)
// folds in the 2^14 E2M1 rescale factor for single-multiply 4o6kv dequantization!
GRAIN_INLINE float grain_fp8_e4m3_nonneg_to_float(uchar s_byte) {
    return float(as_type<half>(ushort(uint(s_byte) << 7u))) * 256.0f;
}

GRAIN_INLINE float grain_fp8_e4m3_nonneg_to_float_x16384(uchar s_byte) {
    return float(as_type<half>(ushort(uint(s_byte) << 7u))) * 4194304.0f;
}

// General finite signed FP8 E4M3 decode (for bytes != 0x7F and != 0xFF).
GRAIN_INLINE float grain_fp8_e4m3_finite_to_float(uchar b) {
    const ushort h = ushort(((uint(b) & 0x7Fu) << 7u) | ((uint(b) & 0x80u) << 8u));
    return float(as_type<half>(h)) * 256.0f;
}

// Branch-free, zero-LUT 4o6kv decode of 4 contiguous elements sharing one E4M3 scale byte.
GRAIN_INLINE float4 grain_unpack_4o6_4(ushort packed4, uchar scale_byte) {
    return grain_fp4_4_scaled_f32(uint(packed4)) * grain_fp8_e4m3_nonneg_to_float_x16384(scale_byte);
}

// 64-bit physical byte offset of a [phys_page, page_off, hkv] 4o6kv head record.
GRAIN_INLINE ulong grain_4o6kv_record_base(uint phys_page,
                                           uint page_tokens,
                                           uint page_off,
                                           uint num_kv_heads,
                                           uint hkv,
                                           uint head_dim) {
    const ulong head_bytes = ulong(grain_4o6kv_head_bytes(head_dim));
    return (((ulong(phys_page) * ulong(page_tokens) + ulong(page_off)) * ulong(num_kv_heads))
            + ulong(hkv)) * head_bytes;
}

// Exact RNE ties-to-even OCP E2M1 scalar quantizer (3-level decision tree, zero register spill).
// Preserves sign bit (including -0.0) and outputs both 4-bit nibble and exact dequantized float.
GRAIN_INLINE uint grain_fp4_e2m1_encode_scalar(float v, thread float& out_dq) {
    const uint sign = (as_type<uint>(v) >> 28u) & 8u;
    const float a = fabs(v);
    uint mag;
    float dq;
    if (a < 1.75f) {
        if (a < 0.75f) {
            if (a <= 0.25f) { mag = 0u; dq = 0.0f; }
            else            { mag = 1u; dq = 0.5f; }
        } else {
            if (a <= 1.25f) { mag = 2u; dq = 1.0f; }
            else            { mag = 3u; dq = 1.5f; }
        }
    } else {
        if (a < 3.5f) {
            if (a <= 2.5f)  { mag = 4u; dq = 2.0f; }
            else            { mag = 5u; dq = 3.0f; }
        } else {
            if (a <= 5.0f)  { mag = 6u; dq = 4.0f; }
            else            { mag = 7u; dq = 6.0f; }
        }
    }
    out_dq = (sign != 0u) ? -dq : dq;
    return sign | mag;
}

// Block-16 4o6kv encoder (E2M1 + E4M3 4-or-6 L1-MAE selector).
// Uses hardware <metal_packed_numeric> E4M3 scale pack and zero-spill exact RNE E2M1 quantize,
// clamps scales to [0, 448] so E4M3 NaN (0x7F/0xFF) is NEVER emitted for finite inputs, and
// picks Candidate 4 iff err4 < err6.
GRAIN_INLINE void grain_pack_4o6_block16(const thread float (&x)[16],
                                         thread ulong& out_data_u64,
                                         thread uchar& out_scale) {
    float amax = 0.0f;
    GRAIN_UNROLL_FULL
    for (uint j = 0; j < 16u; ++j) {
        amax = max(amax, fabs(x[j]));
    }
    if (!(amax > 0.0f)) {
        out_data_u64 = 0ull;
        out_scale = uchar(0u);
        return;
    }

    // Pack both candidate E4M3 scales in one hardware pack call; clamp <= 448.0f (never NaN).
    vec<float, 8> sv(0.0f);
    sv[0] = clamp(amax / 6.0f, 0.0f, GRAIN_FP8_E4M3_MAX);
    sv[1] = clamp(amax / 4.0f, 0.0f, GRAIN_FP8_E4M3_MAX);
    const packed_vec<uchar, 8> sb = grain_pack_fp8_e4m3_8(sv).as_storage_type();
    const uchar s6_byte = sb[0];
    const uchar s4_byte = sb[1];
    const float s6 = grain_fp8_e4m3_nonneg_to_float(s6_byte);
    const float s4 = grain_fp8_e4m3_nonneg_to_float(s4_byte);

    ulong d6_u64 = 0ull;
    float err6 = INFINITY;
    if (s6 > 0.0f) {
        float e6 = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0; j < 16u; ++j) {
            float dq = 0.0f;
            const uint nib = grain_fp4_e2m1_encode_scalar(x[j] / s6, dq);
            d6_u64 |= (ulong(nib) << (j * 4u));
            e6 += fabs(x[j] - dq * s6);
        }
        err6 = e6;
    }

    ulong d4_u64 = 0ull;
    float err4 = INFINITY;
    if (s4 > 0.0f) {
        float e4 = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint j = 0; j < 16u; ++j) {
            float dq = 0.0f;
            const uint nib = grain_fp4_e2m1_encode_scalar(x[j] / s4, dq);
            d4_u64 |= (ulong(nib) << (j * 4u));
            e4 += fabs(x[j] - dq * s4);
        }
        err4 = e4;
    }

    if (err4 < err6) {
        out_data_u64 = d4_u64;
        out_scale = s4_byte;
    } else {
        out_data_u64 = d6_u64;
        out_scale = s6_byte;
    }
}

#else // Host C++20 reference equivalents (bit-exact with MSL 4.1 helpers)

#include <cmath>
#include <cstring>

#ifdef __cplusplus
namespace grain_host {

inline float exp2_int(int e) {
    int biased = e + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    uint32_t bits = static_cast<uint32_t>(biased) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline int prescale_exp_bf16_to_half(float max_abs) {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        return 0;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &max_abs, sizeof(bits));
    int raw_exp = static_cast<int>((bits >> 23u) & 0xFFu);
    if (raw_exp == 0) {
        return GRAIN_PRESCALE_MIN_EXP;
    }
    int e = (raw_exp - 127) - GRAIN_PRESCALE_TARGET_EXP;
    if (e < GRAIN_PRESCALE_MIN_EXP) e = GRAIN_PRESCALE_MIN_EXP;
    if (e > GRAIN_PRESCALE_MAX_EXP) e = GRAIN_PRESCALE_MAX_EXP;
    return e;
}

inline float ue8m0_to_float(uint8_t e) {
    if (e == 255u) return NAN;
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint8_t float_to_ue8m0_ceil(float max_abs, float max_fmt) {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        return 127u;
    }
    float ratio = max_abs / max_fmt;
    uint32_t bits = 0;
    std::memcpy(&bits, &ratio, sizeof(bits));
    int raw_exp = static_cast<int>((bits >> 23u) & 0xFFu);
    uint32_t mant = bits & 0x7FFFFFu;
    int biased = raw_exp + (mant != 0u ? 1 : 0);
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

} // namespace grain_host
#endif // __cplusplus

#endif // __METAL_VERSION__

#endif // GRAIN_PACKED_NUMERIC_H
