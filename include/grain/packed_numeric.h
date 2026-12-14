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
