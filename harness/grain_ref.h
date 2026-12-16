#pragma once

#include "grain/common.h"
#include "grain/packed_numeric.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace grain::ref {

// Deterministic SplitMix64 / XorShift64 PRNG
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed = 0x9E3779B97F4A7C15ull) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    // Uniform float in [-1, 1]
    float uniform_pm1() {
        uint32_t u = static_cast<uint32_t>(next_u64() >> 40);
        return (static_cast<float>(u) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
    }

    int32_t uniform_int(int32_t lo, int32_t hi) {
        uint64_t span = static_cast<uint64_t>(hi - lo + 1);
        return lo + static_cast<int32_t>(next_u64() % span);
    }
};

// ---------------------------------------------------------------------------
// Exact scalar format conversions
// ---------------------------------------------------------------------------

inline uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t float_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float fp16_to_float(uint16_t u) {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

// OCP FP4 E2M1 codebook (4-bit nibble -> float)
inline float fp4_e2m1_decode(uint8_t nibble) {
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[nibble & 0x0Fu];
}

// Nearest-even FP4 E2M1 quantize (saturate to [-6, 6])
inline uint8_t fp4_e2m1_encode(float v) {
    uint8_t sign = (std::signbit(v) ? 8u : 0u);
    float a = std::fabs(v);
    if (a > 6.0f) a = 6.0f;
    static constexpr float MAGS[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0;
    float best_err = std::fabs(a - MAGS[0]);
    for (uint8_t i = 1; i < 8; ++i) {
        float err = std::fabs(a - MAGS[i]);
        // Tie break to even index
        if (err < best_err || (err == best_err && (i & 1u) == 0u)) {
            best = i;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

// OCP FP8 E4M3fn decode (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF = NaN; max = 448.0)
inline float fp8_e4m3_decode(uint8_t byte) {
    uint8_t sign = (byte >> 7) & 1u;
    uint8_t exp = (byte >> 3) & 0x0Fu;
    uint8_t mant = byte & 0x07u;
    if (exp == 15u && mant == 7u) {
        return NAN;
    }
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t fp8_e4m3_encode(float v) {
    uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    float a = std::fabs(v);
    if (!std::isfinite(a)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (a >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    uint8_t best = 0;
    float best_err = a;
    for (uint32_t code = 1; code < 127; ++code) {
        float c = fp8_e4m3_decode(static_cast<uint8_t>(code));
        float err = std::fabs(a - c);
        if (err < best_err || (err == best_err && (code & 1u) == 0u)) {
            best = static_cast<uint8_t>(code);
            best_err = err;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

// Signed 4-bit two's complement decode: nibble in [0..15] -> [-8..7]
inline int8_t int4_signed_decode(uint8_t nibble) {
    nibble &= 0x0Fu;
    return (nibble & 0x08u) ? static_cast<int8_t>(static_cast<int>(nibble) - 16)
                            : static_cast<int8_t>(nibble);
}

// ---------------------------------------------------------------------------
// Buffer poison helpers (Artifact 3)
// ---------------------------------------------------------------------------

static constexpr uint32_t POISON_F32_BITS = 0x7FC0DEADu;
static constexpr uint8_t  POISON_BYTE     = 0xA5u;

inline void poison_f32(void* ptr, size_t count) {
    auto* p = static_cast<uint32_t*>(ptr);
    std::fill(p, p + count, POISON_F32_BITS);
}

inline void poison_bytes(void* ptr, size_t bytes) {
    std::memset(ptr, POISON_BYTE, bytes);
}

inline bool verify_guard_f32(const void* base_ptr, size_t active_elems, size_t guard_elems) {
    const auto* p = static_cast<const uint32_t*>(base_ptr) + active_elems;
    for (size_t i = 0; i < guard_elems; ++i) {
        if (p[i] != POISON_F32_BITS) {
            return false;
        }
    }
    return true;
}

inline bool verify_guard_bytes(const void* base_ptr, size_t active_bytes, size_t guard_bytes) {
    const auto* p = static_cast<const uint8_t*>(base_ptr) + active_bytes;
    for (size_t i = 0; i < guard_bytes; ++i) {
        if (p[i] != POISON_BYTE) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Matrix packing helpers (NT [N, K] layout with silicon-verified strides)
// ---------------------------------------------------------------------------

// Packs float matrix B_f32 [N, K] into OCP MXFP4 (E2M1 + UE8M0 g32) with
// B_stride = S_elems = align_up(K, 256), scale_stride = S_elems / 32,
// zero-filling padding [K..S_elems) and writing neutral scale 127 for padding blocks.
inline void pack_mxfp4_matrix(const float* src,
                              uint32_t rows,
                              uint32_t K,
                              uint8_t* dst_data,
                              uint8_t* dst_scales,
                              std::vector<double>* decoded_out = nullptr) {
    const uint32_t S_elems = grain_s_elems_4bit(K);
    const uint32_t data_row_bytes = S_elems / 2u;
    const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
    std::memset(dst_data, 0, static_cast<size_t>(rows) * data_row_bytes);
    std::memset(dst_scales, 127, static_cast<size_t>(rows) * scale_stride);
    if (decoded_out) {
        decoded_out->assign(static_cast<size_t>(rows) * K, 0.0);
    }

    const uint32_t num_blocks = K / 32u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            float max_abs = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                max_abs = std::max(max_abs, std::fabs(src[static_cast<size_t>(r) * K + b * 32u + j]));
            }
            uint8_t e = grain_host::float_to_ue8m0_ceil(max_abs, GRAIN_FP4_E2M1_MAX);
            dst_scales[static_cast<size_t>(r) * scale_stride + b] = e;
            float s = grain_host::ue8m0_to_float(e);
            float inv_s = 1.0f / s;

            uint8_t* row_bytes = dst_data + static_cast<size_t>(r) * data_row_bytes + b * 16u;
            for (uint32_t j = 0; j < 32u; j += 2u) {
                uint8_t lo = fp4_e2m1_encode(src[static_cast<size_t>(r) * K + b * 32u + j] * inv_s);
                uint8_t hi = fp4_e2m1_encode(src[static_cast<size_t>(r) * K + b * 32u + j + 1u] * inv_s);
                row_bytes[j / 2u] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4u));
                if (decoded_out) {
                    (*decoded_out)[static_cast<size_t>(r) * K + b * 32u + j] =
                        static_cast<double>(fp4_e2m1_decode(lo)) * static_cast<double>(s);
                    (*decoded_out)[static_cast<size_t>(r) * K + b * 32u + j + 1u] =
                        static_cast<double>(fp4_e2m1_decode(hi)) * static_cast<double>(s);
                }
            }
        }
    }
}

// Packs float matrix [rows, K] into OCP MXFP8 (E4M3 + UE8M0 g32) with
// S_elems = align_up(K, 128), scale_stride = S_elems / 32.
inline void pack_mxfp8_matrix(const float* src,
                              uint32_t rows,
                              uint32_t K,
                              uint8_t* dst_data,
                              uint8_t* dst_scales,
                              std::vector<double>* decoded_out = nullptr) {
    const uint32_t S_elems = grain_s_elems_8bit(K);
    const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
    std::memset(dst_data, 0, static_cast<size_t>(rows) * S_elems);
    std::memset(dst_scales, 127, static_cast<size_t>(rows) * scale_stride);
    if (decoded_out) {
        decoded_out->assign(static_cast<size_t>(rows) * K, 0.0);
    }

    const uint32_t num_blocks = K / 32u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            float max_abs = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                max_abs = std::max(max_abs, std::fabs(src[static_cast<size_t>(r) * K + b * 32u + j]));
            }
            uint8_t e = grain_host::float_to_ue8m0_ceil(max_abs, GRAIN_FP8_E4M3_MAX);
            dst_scales[static_cast<size_t>(r) * scale_stride + b] = e;
            float s = grain_host::ue8m0_to_float(e);
            float inv_s = 1.0f / s;

            uint8_t* row_bytes = dst_data + static_cast<size_t>(r) * S_elems + b * 32u;
            for (uint32_t j = 0; j < 32u; ++j) {
                uint8_t code = fp8_e4m3_encode(src[static_cast<size_t>(r) * K + b * 32u + j] * inv_s);
                row_bytes[j] = code;
                if (decoded_out) {
                    (*decoded_out)[static_cast<size_t>(r) * K + b * 32u + j] =
                        static_cast<double>(fp8_e4m3_decode(code)) * static_cast<double>(s);
                }
            }
        }
    }
}

// Packs unsigned 4-bit affine g64 weights w = S * q + B (q in [0..15]) into
// signed int4b_format q_s = q ^ 0x8 with exact bias shift B' = B + 8*S (VERDICT.md B1).
// Returns exact FP64 decoded weights computed from the original unsigned formula S * q + B
// so the reference verifies the signed-flip algebraic identity end-to-end!
inline void generate_qa8_weights(Rng& rng,
                                 uint32_t N,
                                 uint32_t K,
                                 uint8_t* dst_signed_q,
                                 uint16_t* dst_scales_fp16,
                                 uint16_t* dst_biases_shifted_fp16,
                                 std::vector<double>* unsigned_ref_w = nullptr) {
    const uint32_t S_elems = grain_s_elems_4bit(K);
    const uint32_t row_bytes = S_elems / 2u;
    const uint32_t num_groups = K / 64u;
    std::memset(dst_signed_q, 0, static_cast<size_t>(N) * row_bytes);
    if (unsigned_ref_w) {
        unsigned_ref_w->assign(static_cast<size_t>(N) * K, 0.0);
    }

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < num_groups; ++g) {
            // Deliberately non-zero asymmetric bias B to catch any B1 sign/offset bug immediately!
            float s_raw = 0.02f + 0.08f * std::fabs(rng.uniform_pm1());
            float b_raw = -0.7f * s_raw * 8.0f + 0.15f * rng.uniform_pm1();
            uint16_t s_h = float_to_fp16(s_raw);
            float s_exact = fp16_to_float(s_h);
            uint16_t b_shifted_h = float_to_fp16(b_raw + 8.0f * s_exact);
            float b_shifted_exact = fp16_to_float(b_shifted_h);
            // Effective unsigned bias corresponding to the stored fp16 shifted bias:
            double b_unsigned_exact = static_cast<double>(b_shifted_exact) - 8.0 * static_cast<double>(s_exact);

            dst_scales_fp16[static_cast<size_t>(n) * num_groups + g] = s_h;
            dst_biases_shifted_fp16[static_cast<size_t>(n) * num_groups + g] = b_shifted_h;

            uint8_t* dst_row = dst_signed_q + static_cast<size_t>(n) * row_bytes + g * 32u;
            for (uint32_t j = 0; j < 64u; j += 2u) {
                uint8_t q0_u = static_cast<uint8_t>(rng.uniform_int(0, 15));
                uint8_t q1_u = static_cast<uint8_t>(rng.uniform_int(0, 15));
                uint8_t q0_s = q0_u ^ 0x08u;
                uint8_t q1_s = q1_u ^ 0x08u;
                dst_row[j / 2u] = static_cast<uint8_t>((q0_s & 0x0Fu) | ((q1_s & 0x0Fu) << 4u));
                if (unsigned_ref_w) {
                    (*unsigned_ref_w)[static_cast<size_t>(n) * K + g * 64u + j] =
                        static_cast<double>(s_exact) * static_cast<double>(q0_u) + b_unsigned_exact;
                    (*unsigned_ref_w)[static_cast<size_t>(n) * K + g * 64u + j + 1u] =
                        static_cast<double>(s_exact) * static_cast<double>(q1_u) + b_unsigned_exact;
                }
            }
        }
    }
}

// Generates per-channel symmetric INT8 weights (NT [N, S_elems] with S_elems = align_up(K, 128)).
inline void generate_w8a8_weights(Rng& rng,
                                  uint32_t N,
                                  uint32_t K,
                                  int8_t* dst_q,
                                  float* dst_scale,
                                  std::vector<double>* ref_w_f64 = nullptr) {
    const uint32_t S_elems = grain_s_elems_8bit(K);
    std::memset(dst_q, 0, static_cast<size_t>(N) * S_elems);
    if (ref_w_f64) {
        ref_w_f64->assign(static_cast<size_t>(N) * K, 0.0);
    }
    for (uint32_t n = 0; n < N; ++n) {
        const float sc = 0.005f + 0.03f * std::fabs(rng.uniform_pm1());
        dst_scale[n] = sc;
        int8_t* row = dst_q + static_cast<size_t>(n) * S_elems;
        for (uint32_t k = 0; k < K; ++k) {
            const int8_t q = static_cast<int8_t>(rng.uniform_int(-127, 127));
            row[k] = q;
            if (ref_w_f64) {
                (*ref_w_f64)[static_cast<size_t>(n) * K + k] =
                    static_cast<double>(q) * static_cast<double>(sc);
            }
        }
    }
}

// Generates QServe two-level progressive PQA8 weights (UINT4 nibbles, per-channel FP32 s1,
// per-group UINT8 s2/z2) such that w_i8 = (q_u4 - z2) * s2 is strictly within [-119, 119].
// Deliberately exercises extreme [-119, +119] values and asymmetric z2 in [0..15] to test
// exact modular Z/256Z unpack arithmetic without overflow.
inline void generate_pqa8_weights(Rng& rng,
                                  uint32_t N,
                                  uint32_t K,
                                  uint32_t group_size,
                                  uint8_t* dst_u4,
                                  float* dst_s1,
                                  uint8_t* dst_s2,
                                  uint8_t* dst_z2,
                                  std::vector<int8_t>* ref_wi8 = nullptr,
                                  std::vector<double>* ref_w_f64 = nullptr) {
    const uint32_t S_elems = grain_s_elems_4bit(K);
    const uint32_t row_bytes = S_elems / 2u;
    const uint32_t num_groups = K / group_size;
    std::memset(dst_u4, 0, static_cast<size_t>(N) * row_bytes);
    if (ref_wi8) {
        ref_wi8->assign(static_cast<size_t>(N) * K, 0);
    }
    if (ref_w_f64) {
        ref_w_f64->assign(static_cast<size_t>(N) * K, 0.0);
    }

    for (uint32_t n = 0; n < N; ++n) {
        const float s1 = 0.004f + 0.025f * std::fabs(rng.uniform_pm1());
        dst_s1[n] = s1;
        for (uint32_t g = 0; g < num_groups; ++g) {
            int z2 = 0;
            int s2 = 1;
            if (g == 0u && (n & 1u) == 0u) {
                // Force exact +/-119 boundary test: (1 - 8) * 17 = -119, (15 - 8) * 17 = +119
                // Note: 15 * 17 = 255, 8 * 17 = 136 -> stresses Z/256Z modular wraparound!
                z2 = 8;
                s2 = 17;
            } else {
                z2 = rng.uniform_int(0, 15);
                s2 = rng.uniform_int(1, 16);
            }
            dst_s2[static_cast<size_t>(n) * num_groups + g] = static_cast<uint8_t>(s2);
            dst_z2[static_cast<size_t>(n) * num_groups + g] = static_cast<uint8_t>(z2);

            const int max_delta = 119 / s2;
            const int lo_q = std::max(0, z2 - max_delta);
            const int hi_q = std::min(15, z2 + max_delta);

            uint8_t* dst_row = dst_u4 + static_cast<size_t>(n) * row_bytes + (g * group_size) / 2u;
            for (uint32_t j = 0; j < group_size; j += 2u) {
                int q0 = rng.uniform_int(lo_q, hi_q);
                int q1 = rng.uniform_int(lo_q, hi_q);
                if (g == 0u && j == 0u && (n & 1u) == 0u) {
                    q0 = lo_q; // -119
                    q1 = hi_q; // +119
                }
                dst_row[j / 2u] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
                const int8_t w0 = static_cast<int8_t>((q0 - z2) * s2);
                const int8_t w1 = static_cast<int8_t>((q1 - z2) * s2);
                const size_t k0 = static_cast<size_t>(n) * K + g * group_size + j;
                if (ref_wi8) {
                    (*ref_wi8)[k0] = w0;
                    (*ref_wi8)[k0 + 1u] = w1;
                }
                if (ref_w_f64) {
                    (*ref_w_f64)[k0] = static_cast<double>(w0) * static_cast<double>(s1);
                    (*ref_w_f64)[k0 + 1u] = static_cast<double>(w1) * static_cast<double>(s1);
                }
            }
        }
    }
}

// Decode packed MXFP4 buffer produced by GPU act_pack_mxfp4 back to FP64
inline void decode_mxfp4_buffer(const uint8_t* data,
                                const uint8_t* scales,
                                uint32_t rows,
                                uint32_t K,
                                std::vector<double>& out) {
    const uint32_t S_elems = grain_s_elems_4bit(K);
    const uint32_t row_bytes = S_elems / 2u;
    const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
    out.assign(static_cast<size_t>(rows) * K, 0.0);
    const uint32_t num_blocks = K / 32u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            double s = static_cast<double>(grain_host::ue8m0_to_float(
                scales[static_cast<size_t>(r) * scale_stride + b]));
            const uint8_t* p = data + static_cast<size_t>(r) * row_bytes + b * 16u;
            for (uint32_t j = 0; j < 32u; j += 2u) {
                uint8_t byte = p[j / 2u];
                out[static_cast<size_t>(r) * K + b * 32u + j] =
                    static_cast<double>(fp4_e2m1_decode(byte & 0x0Fu)) * s;
                out[static_cast<size_t>(r) * K + b * 32u + j + 1u] =
                    static_cast<double>(fp4_e2m1_decode((byte >> 4u) & 0x0Fu)) * s;
            }
        }
    }
}

// Decode packed MXFP8 buffer produced by GPU act_pack_mxfp8 back to FP64
inline void decode_mxfp8_buffer(const uint8_t* data,
                                const uint8_t* scales,
                                uint32_t rows,
                                uint32_t K,
                                std::vector<double>& out) {
    const uint32_t S_elems = grain_s_elems_8bit(K);
    const uint32_t scale_stride = grain_scale_stride_ue8m0(S_elems);
    out.assign(static_cast<size_t>(rows) * K, 0.0);
    const uint32_t num_blocks = K / 32u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < num_blocks; ++b) {
            double s = static_cast<double>(grain_host::ue8m0_to_float(
                scales[static_cast<size_t>(r) * scale_stride + b]));
            const uint8_t* p = data + static_cast<size_t>(r) * S_elems + b * 32u;
            for (uint32_t j = 0; j < 32u; ++j) {
                out[static_cast<size_t>(r) * K + b * 32u + j] =
                    static_cast<double>(fp8_e4m3_decode(p[j])) * s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Block-16 4o6kv KV-cache exact FP64 reference pack / unpack
// ---------------------------------------------------------------------------

// Quantizes 16 float elements with plain block-16 FP4 (divisor = 6.0 only) for MAE baseline comparison.
inline double pack_fp4_div6_block16(const float* x16,
                                    uint8_t* dst_data8,
                                    uint8_t& dst_scale,
                                    double* decoded16_out = nullptr) {
    float amax = 0.0f;
    for (uint32_t j = 0; j < 16u; ++j) {
        amax = std::max(amax, std::fabs(x16[j]));
    }
    if (!(amax > 0.0f)) {
        std::memset(dst_data8, 0, 8);
        dst_scale = 0u;
        if (decoded16_out) std::fill(decoded16_out, decoded16_out + 16, 0.0);
        return 0.0;
    }
    const float sc_raw = std::clamp(amax / 6.0f, 0.0f, GRAIN_FP8_E4M3_MAX);
    const uint8_t s_byte = fp8_e4m3_encode(sc_raw);
    const float s = fp8_e4m3_decode(s_byte);
    dst_scale = s_byte;
    if (!(s > 0.0f)) {
        std::memset(dst_data8, 0, 8);
        double err = 0.0;
        for (uint32_t j = 0; j < 16u; ++j) {
            err += std::fabs(static_cast<double>(x16[j]));
            if (decoded16_out) decoded16_out[j] = 0.0;
        }
        return err;
    }
    uint8_t q[16];
    double err = 0.0;
    for (uint32_t j = 0; j < 16u; ++j) {
        q[j] = fp4_e2m1_encode(std::clamp(x16[j] / s, -GRAIN_FP4_E2M1_MAX, GRAIN_FP4_E2M1_MAX));
        const double dq = static_cast<double>(fp4_e2m1_decode(q[j])) * static_cast<double>(s);
        err += std::fabs(static_cast<double>(x16[j]) - dq);
        if (decoded16_out) decoded16_out[j] = dq;
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        dst_data8[i] = static_cast<uint8_t>((q[2u * i] & 0x0Fu) | ((q[2u * i + 1u] & 0x0Fu) << 4u));
    }
    return err;
}

// Quantizes 16 float elements via block-16 4o6kv (E2M1 + E4M3 4-or-6 L1-MAE selector).
// Returns L1 error (FP64) and optionally sets picked_four = true when Candidate 4 won.
inline double pack_4o6kv_block16(const float* x16,
                                 uint8_t* dst_data8,
                                 uint8_t& dst_scale,
                                 double* decoded16_out = nullptr,
                                 bool* picked_four = nullptr) {
    if (picked_four) *picked_four = false;
    float amax = 0.0f;
    for (uint32_t j = 0; j < 16u; ++j) {
        amax = std::max(amax, std::fabs(x16[j]));
    }
    if (!(amax > 0.0f)) {
        std::memset(dst_data8, 0, 8);
        dst_scale = 0u;
        if (decoded16_out) std::fill(decoded16_out, decoded16_out + 16, 0.0);
        return 0.0;
    }

    const uint8_t s6_byte = fp8_e4m3_encode(std::clamp(amax / 6.0f, 0.0f, GRAIN_FP8_E4M3_MAX));
    const uint8_t s4_byte = fp8_e4m3_encode(std::clamp(amax / 4.0f, 0.0f, GRAIN_FP8_E4M3_MAX));
    const float s6 = fp8_e4m3_decode(s6_byte);
    const float s4 = fp8_e4m3_decode(s4_byte);

    uint8_t q6[16] = {};
    double dq6[16] = {};
    double err6 = INFINITY;
    if (s6 > 0.0f) {
        err6 = 0.0;
        for (uint32_t j = 0; j < 16u; ++j) {
            q6[j] = fp4_e2m1_encode(std::clamp(x16[j] / s6, -GRAIN_FP4_E2M1_MAX, GRAIN_FP4_E2M1_MAX));
            dq6[j] = static_cast<double>(fp4_e2m1_decode(q6[j])) * static_cast<double>(s6);
            err6 += std::fabs(static_cast<double>(x16[j]) - dq6[j]);
        }
    }

    uint8_t q4[16] = {};
    double dq4[16] = {};
    double err4 = INFINITY;
    if (s4 > 0.0f) {
        err4 = 0.0;
        for (uint32_t j = 0; j < 16u; ++j) {
            q4[j] = fp4_e2m1_encode(std::clamp(x16[j] / s4, -GRAIN_FP4_E2M1_MAX, GRAIN_FP4_E2M1_MAX));
            dq4[j] = static_cast<double>(fp4_e2m1_decode(q4[j])) * static_cast<double>(s4);
            err4 += std::fabs(static_cast<double>(x16[j]) - dq4[j]);
        }
    }

    const bool use4 = (err4 < err6);
    if (picked_four) *picked_four = use4;
    const uint8_t* q_win = use4 ? q4 : q6;
    const double* dq_win = use4 ? dq4 : dq6;
    dst_scale = use4 ? s4_byte : s6_byte;
    for (uint32_t i = 0; i < 8u; ++i) {
        dst_data8[i] = static_cast<uint8_t>((q_win[2u * i] & 0x0Fu) | ((q_win[2u * i + 1u] & 0x0Fu) << 4u));
    }
    if (decoded16_out) {
        for (uint32_t j = 0; j < 16u; ++j) {
            decoded16_out[j] = dq_win[j];
        }
    }
    if (use4) return err4;
    if (std::isfinite(err6)) return err6;
    // Both s4 and s6 underflowed E4M3 -> emitted zeros; return exact L1 error vs 0
    double zero_err = 0.0;
    for (uint32_t j = 0; j < 16u; ++j) zero_err += std::fabs(static_cast<double>(x16[j]));
    return zero_err;
}

// Packs one BF16 head vector [D] (D % 16 == 0) into contiguous 4o6kv record of size
// head_bytes = (D/2) + (D/16) = 9*(D/16). Optional `decoded_out` receives dequantized FP64
// values already multiplied back by global `plane_scale`.
inline void pack_4o6kv_head(const uint16_t* in_bf16,
                            uint32_t D,
                            float plane_scale,
                            uint8_t* dst_rec,
                            double* decoded_out = nullptr) {
    const uint32_t num_blocks = D >> 4u;
    const uint32_t data_bytes = D >> 1u;
    const float sc_eff = (plane_scale > 0.0f) ? plane_scale : 1.0f;
    const float inv_s = (plane_scale > 0.0f) ? (1.0f / plane_scale) : 1.0f;
    float x16[16];
    double dq16[16];
    for (uint32_t b = 0; b < num_blocks; ++b) {
        for (uint32_t j = 0; j < 16u; ++j) {
            x16[j] = bf16_to_float(in_bf16[b * 16u + j]) * inv_s;
        }
        uint8_t sc_byte = 0u;
        pack_4o6kv_block16(x16, dst_rec + b * 8u, sc_byte, decoded_out ? dq16 : nullptr);
        dst_rec[data_bytes + b] = sc_byte;
        if (decoded_out) {
            for (uint32_t j = 0; j < 16u; ++j) {
                decoded_out[b * 16u + j] = dq16[j] * static_cast<double>(sc_eff);
            }
        }
    }
}

// Decodes one 4o6kv head record [head_bytes] into FP64 [D] multiplied by global `plane_scale`.
inline void decode_4o6kv_head(const uint8_t* rec,
                              uint32_t D,
                              float plane_scale,
                              double* out) {
    const uint32_t num_blocks = D >> 4u;
    const uint32_t data_bytes = D >> 1u;
    const double sc_eff = static_cast<double>((plane_scale > 0.0f) ? plane_scale : 1.0f);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const double s = static_cast<double>(fp8_e4m3_decode(rec[data_bytes + b])) * sc_eff;
        const uint8_t* p = rec + b * 8u;
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint8_t byte = p[i];
            out[b * 16u + 2u * i]      = static_cast<double>(fp4_e2m1_decode(byte & 0x0Fu)) * s;
            out[b * 16u + 2u * i + 1u] = static_cast<double>(fp4_e2m1_decode((byte >> 4u) & 0x0Fu)) * s;
        }
    }
}

// Exact FP64 NT GEMM reference: C[M, N] = A[M, K] * B[N, K]^T
inline void ref_gemm_nt_f64(const double* A,
                            const double* B,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            std::vector<double>& C) {
    C.assign(static_cast<size_t>(M) * N, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        const double* a_row = A + static_cast<size_t>(m) * K;
        for (uint32_t n = 0; n < N; ++n) {
            const double* b_row = B + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            C[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

struct ErrorMetrics {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double rmse = 0.0;
    double ref_rms = 0.0;
    size_t nan_or_inf_count = 0;
};

inline ErrorMetrics compare_f32_vs_f64(const float* got,
                                       const double* expected,
                                       uint32_t M,
                                       uint32_t N,
                                       uint32_t got_stride) {
    ErrorMetrics m;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    const size_t total = static_cast<size_t>(M) * N;
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float gv = got[static_cast<size_t>(r) * got_stride + c];
            double ev = expected[static_cast<size_t>(r) * N + c];
            if (!std::isfinite(gv)) {
                ++m.nan_or_inf_count;
                continue;
            }
            double diff = std::fabs(static_cast<double>(gv) - ev);
            m.max_abs_err = std::max(m.max_abs_err, diff);
            double denom = std::max(1.0, std::fabs(ev));
            m.max_rel_err = std::max(m.max_rel_err, diff / denom);
            sum_sq_err += diff * diff;
            sum_sq_ref += ev * ev;
        }
    }
    m.rmse = (total > 0) ? std::sqrt(sum_sq_err / static_cast<double>(total)) : 0.0;
    m.ref_rms = (total > 0) ? std::sqrt(sum_sq_ref / static_cast<double>(total)) : 0.0;
    return m;
}

} // namespace grain::ref
