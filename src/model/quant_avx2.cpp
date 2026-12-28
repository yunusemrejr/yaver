#include "model/quant_avx2.hpp"

#include "model/compute_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define YAVER_HAVE_AVX2 1
#else
#define YAVER_HAVE_AVX2 0
#endif

namespace yaver::quant {
namespace {

inline constexpr float kF16MaxFinite = 65504.0f;
inline constexpr int kPreparedStackCap = 512;

#if YAVER_HAVE_AVX2
inline float hsum_f32_avx2(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

inline int32_t hsum_i32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

// Fast branchless AVX2 expf using Cody-Waite range reduction + degree-5 polynomial.
// Relative error < 3e-6 across the entire clamped domain [-88, 88] (including subnormals).
inline __m256 fast_exp_avx2(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(-88.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_min_ps(hi, _mm256_max_ps(lo, x));

    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);

    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    // Handle n == -127 subnormal edge accurately without branching.
    const __m256i n = _mm256_cvtps_epi32(fx);
    const __m256i n_min = _mm256_set1_epi32(-126);
    const __m256i n_safe = _mm256_max_epi32(n, n_min);
    const __m256 pow2n = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(n_safe, _mm256_set1_epi32(127)), 23));
    const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(n_min, n));
    const __m256 sub_scale = _mm256_blendv_ps(_mm256_set1_ps(1.0f), _mm256_set1_ps(0.5f), is_sub);
    return _mm256_mul_ps(_mm256_mul_ps(p, pow2n), sub_scale);
}

// Each packed byte holds weights j and j+16 in its low and high nibbles.
// Duplicate the bytes and shift only the upper lane before masking.
inline __m256i unpack_q4(const BlockQ4_0& block) noexcept {
    const auto bytes = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qs)));
    const auto shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    return _mm256_and_si256(_mm256_srlv_epi32(bytes, shift), _mm256_set1_epi8(15));
}

inline __m256 dot_q4_block(__m256i weight, __m256i input, __m256i bias) noexcept {
    // Subtract 8*x in 16-bit lanes so the signed -128 case stays exact.
    const auto p = _mm256_sub_epi16(_mm256_maddubs_epi16(weight, input), bias);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p, _mm256_set1_epi16(1)));
}

struct alignas(32) PreparedQ8Block {
    int8_t qs[32];
    int16_t bias[16];
    float d;
};

inline void prepare_q8_blocks(const BlockQ8_0* x, PreparedQ8Block* out, int nb) noexcept {
    const __m256i eights = _mm256_set1_epi8(8);
    for (int i = 0; i < nb; ++i) {
        const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const __m256i bias = _mm256_maddubs_epi16(eights, xi);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[i].qs), xi);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[i].bias), bias);
        out[i].d = _cvtsh_ss(x[i].d);
    }
}

inline float q4_dot_row_prepared(const BlockQ4_0* row, const PreparedQ8Block* px, int nb) noexcept {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const auto xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(px[i].qs));
        const auto bias = _mm256_load_si256(reinterpret_cast<const __m256i*>(px[i].bias));
        const auto dot = dot_q4_block(unpack_q4(row[i]), xi, bias);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(row[i].d) * px[i].d), dot, acc);
    }
    return hsum_f32_avx2(acc);
}

inline void q4_dot_row_group4(const BlockQ4_0* w, const PreparedQ8Block* px, float* y,
                              int r0, int nb) noexcept {
    const auto* row0 = w + static_cast<size_t>(r0) * nb;
    const auto* row1 = row0 + nb;
    const auto* row2 = row1 + nb;
    const auto* row3 = row2 + nb;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const auto xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(px[i].qs));
        const auto bias = _mm256_load_si256(reinterpret_cast<const __m256i*>(px[i].bias));
        const float dx = px[i].d;
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(row0[i].d) * dx),
                               dot_q4_block(unpack_q4(row0[i]), xi, bias), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(row1[i].d) * dx),
                               dot_q4_block(unpack_q4(row1[i]), xi, bias), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(row2[i].d) * dx),
                               dot_q4_block(unpack_q4(row2[i]), xi, bias), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(row3[i].d) * dx),
                               dot_q4_block(unpack_q4(row3[i]), xi, bias), acc3);
    }
    y[r0 + 0] = hsum_f32_avx2(acc0);
    y[r0 + 1] = hsum_f32_avx2(acc1);
    y[r0 + 2] = hsum_f32_avx2(acc2);
    y[r0 + 3] = hsum_f32_avx2(acc3);
}

inline void q4_dot_row_group4_pair(const BlockQ4_0* w_gate, const BlockQ4_0* w_up,
                                   const PreparedQ8Block* px,
                                   float* gate_out, float* up_out,
                                   int r0, int nb) noexcept {
    const auto* g0 = w_gate + static_cast<size_t>(r0) * nb;
    const auto* g1 = g0 + nb;
    const auto* g2 = g1 + nb;
    const auto* g3 = g2 + nb;
    const auto* u0 = w_up + static_cast<size_t>(r0) * nb;
    const auto* u1 = u0 + nb;
    const auto* u2 = u1 + nb;
    const auto* u3 = u2 + nb;
    __m256 ga0 = _mm256_setzero_ps(), ga1 = _mm256_setzero_ps();
    __m256 ga2 = _mm256_setzero_ps(), ga3 = _mm256_setzero_ps();
    __m256 ua0 = _mm256_setzero_ps(), ua1 = _mm256_setzero_ps();
    __m256 ua2 = _mm256_setzero_ps(), ua3 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const auto xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(px[i].qs));
        const auto bias = _mm256_load_si256(reinterpret_cast<const __m256i*>(px[i].bias));
        const float dx = px[i].d;
        ga0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(g0[i].d) * dx),
                              dot_q4_block(unpack_q4(g0[i]), xi, bias), ga0);
        ga1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(g1[i].d) * dx),
                              dot_q4_block(unpack_q4(g1[i]), xi, bias), ga1);
        ga2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(g2[i].d) * dx),
                              dot_q4_block(unpack_q4(g2[i]), xi, bias), ga2);
        ga3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(g3[i].d) * dx),
                              dot_q4_block(unpack_q4(g3[i]), xi, bias), ga3);
        ua0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(u0[i].d) * dx),
                              dot_q4_block(unpack_q4(u0[i]), xi, bias), ua0);
        ua1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(u1[i].d) * dx),
                              dot_q4_block(unpack_q4(u1[i]), xi, bias), ua1);
        ua2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(u2[i].d) * dx),
                              dot_q4_block(unpack_q4(u2[i]), xi, bias), ua2);
        ua3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(u3[i].d) * dx),
                              dot_q4_block(unpack_q4(u3[i]), xi, bias), ua3);
    }
    gate_out[r0 + 0] = hsum_f32_avx2(ga0);
    gate_out[r0 + 1] = hsum_f32_avx2(ga1);
    gate_out[r0 + 2] = hsum_f32_avx2(ga2);
    gate_out[r0 + 3] = hsum_f32_avx2(ga3);
    up_out[r0 + 0] = hsum_f32_avx2(ua0);
    up_out[r0 + 1] = hsum_f32_avx2(ua1);
    up_out[r0 + 2] = hsum_f32_avx2(ua2);
    up_out[r0 + 3] = hsum_f32_avx2(ua3);
}

inline __m256 dot_q8_block_sign(__m256i wi, __m256i xi, __m256i ones16) noexcept {
    // Valid for all w in [-128, 127] and x in [-127, 127]:
    // ax = |w| as uint8 [0, 128]; sy = x * sign(w) as int8 [-127, 127].
    // Max pair sum magnitude: 2 * 128 * 127 = 32512 < 32767 (never saturates).
    const __m256i ax = _mm256_sign_epi8(wi, wi);
    const __m256i sy = _mm256_sign_epi8(xi, wi);
    const __m256i p = _mm256_maddubs_epi16(ax, sy);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones16));
}

inline __m256 dot_q8_block_widen(const int8_t* w_qs, const int8_t* x_qs) noexcept {
    const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_qs));
    const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_qs + 16));
    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_qs));
    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_qs + 16));
    // 16-bit widen + madd_epi16 avoids any (-128 * -128) saturation corner case.
    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w0), _mm256_cvtepi8_epi16(x0));
    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1), _mm256_cvtepi8_epi16(x1));
    return _mm256_cvtepi32_ps(_mm256_add_epi32(p0, p1));
}

template<int Width>
void q4_batch_tile(const BlockQ4_0* w, const BlockQ8_0* x_batch, float* y_batch,
                   int groups, int out_dim, int nb, int threads) {
    // Keep aligned activations and precomputed biases for adjacent tokens in the same tile.
    // Bias and half-scale expansion happen once per input, outside the row loop.
    struct alignas(32) PackedQ8 {
        int8_t qs[Width][32];
        int16_t bias[Width][16];
        float scale[Width];
    };
    thread_local std::vector<PackedQ8> scratch;
    const size_t count = static_cast<size_t>(nb) * static_cast<size_t>(groups);
    if (scratch.size() < count) scratch.resize(count);
    auto* packed = scratch.data();
    const __m256i eights = _mm256_set1_epi8(8);
    for (int g = 0; g < groups; ++g) {
        for (int i = 0; i < nb; ++i) {
            auto& block = packed[static_cast<size_t>(g) * nb + i];
            for (int j = 0; j < Width; ++j) {
                const auto& x = x_batch[static_cast<size_t>(Width * g + j) * nb + i];
                const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.qs));
                const __m256i bias = _mm256_maddubs_epi16(eights, xi);
                _mm256_store_si256(reinterpret_cast<__m256i*>(block.qs[j]), xi);
                _mm256_store_si256(reinterpret_cast<__m256i*>(block.bias[j]), bias);
                block.scale[j] = _cvtsh_ss(x.d);
            }
        }
    }

    ComputePool::global().parallel_rows(out_dim, threads, [&](int begin, int end) noexcept {
        // L1d-safe 4-row stripe: 4 * 344 * 18B ~= 24.8KB < 32KB Zen 3 L1d.
        for (size_t first = static_cast<size_t>(begin); first < static_cast<size_t>(end); first += 4) {
            const size_t last = std::min(first + 4, static_cast<size_t>(end));
            for (int g = 0; g < groups; ++g) {
                const auto* x = packed + static_cast<size_t>(g) * nb;
                auto* y = y_batch + static_cast<size_t>(Width * g) * out_dim;
                for (size_t r = first; r < last; ++r) {
                    const auto* row = w + static_cast<size_t>(r) * nb;
                    __m256 acc[Width]{};
                    for (int i = 0; i < nb; ++i) {
                        const auto weight = unpack_q4(row[i]);
                        const float dw = _cvtsh_ss(row[i].d);
                        for (int j = 0; j < Width; ++j) {
                            const auto xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[i].qs[j]));
                            const auto bias = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[i].bias[j]));
                            acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(dw * x[i].scale[j]),
                                                     dot_q4_block(weight, xi, bias), acc[j]);
                        }
                    }
                    for (int j = 0; j < Width; ++j) {
                        y[static_cast<size_t>(j) * out_dim + r] = hsum_f32_avx2(acc[j]);
                    }
                }
            }
        }
    });
}

template<int Width>
void q8_batch_tile(const BlockQ8_0* w, const BlockQ8_0* x_batch, float* y_batch,
                   int out_dim, int nb, int threads) {
    // Interleave B activations per block i to avoid 4 KB L1d set-associativity aliasing
    // and stream each weight row once from DRAM across all B input vectors.
    struct alignas(32) PackedQ8Batch {
        int8_t qs[Width][32];
        float d[Width];
    };
    thread_local std::vector<PackedQ8Batch> scratch;
    if (scratch.size() < static_cast<size_t>(nb)) {
        scratch.resize(static_cast<size_t>(nb));
    }
    auto* packed = scratch.data();

    const __m256i neg128 = _mm256_set1_epi8(-128);
    int neg128_mask = 0;
    for (int i = 0; i < nb; ++i) {
        auto& blk = packed[i];
        for (int b = 0; b < Width; ++b) {
            const auto& x = x_batch[static_cast<size_t>(b) * nb + i];
            const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.qs));
            _mm256_store_si256(reinterpret_cast<__m256i*>(blk.qs[b]), xi);
            blk.d[b] = _cvtsh_ss(x.d);
            neg128_mask |= _mm256_movemask_epi8(_mm256_cmpeq_epi8(xi, neg128));
        }
    }
    const bool any_neg128 = (neg128_mask != 0);

    if constexpr (Width <= 4) {
        // 2-row unroll: 2*Width <= 8 YMM accumulators fit in 16 AVX2 registers with zero spills.
        const int groups2 = out_dim / 2;
        if (!any_neg128) {
            const __m256i ones16 = _mm256_set1_epi16(1);
            ComputePool::global().parallel_rows(groups2, threads, [&](int g_begin, int g_end) noexcept {
                for (int g = g_begin; g < g_end; ++g) {
                    const int r0 = g * 2;
                    const BlockQ8_0* w0 = w + static_cast<size_t>(r0) * nb;
                    const BlockQ8_0* w1 = w0 + nb;
                    __m256 acc0[Width]{};
                    __m256 acc1[Width]{};
                    for (int i = 0; i < nb; ++i) {
                        const auto& px = packed[i];
                        const float dw0 = _cvtsh_ss(w0[i].d);
                        const float dw1 = _cvtsh_ss(w1[i].d);
                        const __m256i wi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[i].qs));
                        const __m256i wi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1[i].qs));
                        for (int b = 0; b < Width; ++b) {
                            const __m256i xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(px.qs[b]));
                            const float dxb = px.d[b];
                            acc0[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dxb),
                                                      dot_q8_block_sign(wi0, xi, ones16), acc0[b]);
                            acc1[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * dxb),
                                                      dot_q8_block_sign(wi1, xi, ones16), acc1[b]);
                        }
                    }
                    for (int b = 0; b < Width; ++b) {
                        float* yb = y_batch + static_cast<size_t>(b) * out_dim;
                        yb[r0 + 0] = hsum_f32_avx2(acc0[b]);
                        yb[r0 + 1] = hsum_f32_avx2(acc1[b]);
                    }
                }
            });
            for (int r = groups2 * 2; r < out_dim; ++r) {
                const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
                __m256 acc[Width]{};
                for (int i = 0; i < nb; ++i) {
                    const auto& px = packed[i];
                    const float dw = _cvtsh_ss(row[i].d);
                    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[i].qs));
                    for (int b = 0; b < Width; ++b) {
                        const __m256i xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(px.qs[b]));
                        acc[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw * px.d[b]),
                                                 dot_q8_block_sign(wi, xi, ones16), acc[b]);
                    }
                }
                for (int b = 0; b < Width; ++b) {
                    y_batch[static_cast<size_t>(b) * out_dim + r] = hsum_f32_avx2(acc[b]);
                }
            }
        } else {
            ComputePool::global().parallel_rows(groups2, threads, [&](int g_begin, int g_end) noexcept {
                for (int g = g_begin; g < g_end; ++g) {
                    const int r0 = g * 2;
                    const BlockQ8_0* w0 = w + static_cast<size_t>(r0) * nb;
                    const BlockQ8_0* w1 = w0 + nb;
                    __m256 acc0[Width]{};
                    __m256 acc1[Width]{};
                    for (int i = 0; i < nb; ++i) {
                        const auto& px = packed[i];
                        const float dw0 = _cvtsh_ss(w0[i].d);
                        const float dw1 = _cvtsh_ss(w1[i].d);
                        for (int b = 0; b < Width; ++b) {
                            const float dxb = px.d[b];
                            acc0[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dxb),
                                                      dot_q8_block_widen(w0[i].qs, px.qs[b]), acc0[b]);
                            acc1[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * dxb),
                                                      dot_q8_block_widen(w1[i].qs, px.qs[b]), acc1[b]);
                        }
                    }
                    for (int b = 0; b < Width; ++b) {
                        float* yb = y_batch + static_cast<size_t>(b) * out_dim;
                        yb[r0 + 0] = hsum_f32_avx2(acc0[b]);
                        yb[r0 + 1] = hsum_f32_avx2(acc1[b]);
                    }
                }
            });
            for (int r = groups2 * 2; r < out_dim; ++r) {
                const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
                __m256 acc[Width]{};
                for (int i = 0; i < nb; ++i) {
                    const auto& px = packed[i];
                    const float dw = _cvtsh_ss(row[i].d);
                    for (int b = 0; b < Width; ++b) {
                        acc[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw * px.d[b]),
                                                 dot_q8_block_widen(row[i].qs, px.qs[b]), acc[b]);
                    }
                }
                for (int b = 0; b < Width; ++b) {
                    y_batch[static_cast<size_t>(b) * out_dim + r] = hsum_f32_avx2(acc[b]);
                }
            }
        }
    } else {
        // 1-row unroll for Width in [5..8]: 5..8 YMM accumulators fit with zero spills.
        if (!any_neg128) {
            const __m256i ones16 = _mm256_set1_epi16(1);
            ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
                for (int r = r_begin; r < r_end; ++r) {
                    const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
                    __m256 acc[Width]{};
                    for (int i = 0; i < nb; ++i) {
                        const auto& px = packed[i];
                        const float dw = _cvtsh_ss(row[i].d);
                        const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[i].qs));
                        for (int b = 0; b < Width; ++b) {
                            const __m256i xi = _mm256_load_si256(reinterpret_cast<const __m256i*>(px.qs[b]));
                            acc[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw * px.d[b]),
                                                     dot_q8_block_sign(wi, xi, ones16), acc[b]);
                        }
                    }
                    for (int b = 0; b < Width; ++b) {
                        y_batch[static_cast<size_t>(b) * out_dim + r] = hsum_f32_avx2(acc[b]);
                    }
                }
            });
        } else {
            ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
                for (int r = r_begin; r < r_end; ++r) {
                    const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
                    __m256 acc[Width]{};
                    for (int i = 0; i < nb; ++i) {
                        const auto& px = packed[i];
                        const float dw = _cvtsh_ss(row[i].d);
                        for (int b = 0; b < Width; ++b) {
                            acc[b] = _mm256_fmadd_ps(_mm256_set1_ps(dw * px.d[b]),
                                                     dot_q8_block_widen(row[i].qs, px.qs[b]), acc[b]);
                        }
                    }
                    for (int b = 0; b < Width; ++b) {
                        y_batch[static_cast<size_t>(b) * out_dim + r] = hsum_f32_avx2(acc[b]);
                    }
                }
            });
        }
    }
}
#endif

inline float silu_scalar_clamped(float g) noexcept {
    if (g >= 88.0f) return g;
    if (g <= -88.0f) return 0.0f;
    return g / (1.0f + std::exp(-g));
}

inline int8_t clamp_round_i8(float v, int lo, int hi) noexcept {
    if (!std::isfinite(v)) return 0;
    const float clamped = std::clamp(v, static_cast<float>(lo), static_cast<float>(hi));
    int r = static_cast<int>(std::rint(clamped));
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    return static_cast<int8_t>(r);
}

} // namespace

void quantize_row_q8_0_scalar(const float* x, BlockQ8_0* y, int n) {
    if (!x || !y || n <= 0) return;
    const int nb = n / QK8_0;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * QK8_0;
        float amax = 0.0f;
        bool nonfinite = false;
        for (int j = 0; j < QK8_0; ++j) {
            const float v = std::fabs(src[j]);
            if (!std::isfinite(v)) {
                nonfinite = true;
                break;
            }
            if (v > amax) amax = v;
        }
        if (nonfinite || !std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK8_0);
            continue;
        }
        const float raw_scale = std::min(amax / 127.0f, kF16MaxFinite);
        const uint16_t d_f16 = yvr_f32_to_f16(raw_scale);
        const float d = yvr_f16_to_f32(d_f16);
        const float id = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        y[i].d = d_f16;
        for (int j = 0; j < QK8_0; ++j) {
            y[i].qs[j] = clamp_round_i8(src[j] * id, -127, 127);
        }
    }
}

void dequant_row_q8_0_scalar(const BlockQ8_0* x, float* y, int n) {
    if (!x || !y || n <= 0) return;
    const int nb = n / QK8_0;
    for (int i = 0; i < nb; ++i) {
        const float d = yvr_f16_to_f32(x[i].d);
        float* dst = y + static_cast<size_t>(i) * QK8_0;
        for (int j = 0; j < QK8_0; ++j) {
            dst[j] = d * static_cast<float>(x[i].qs[j]);
        }
    }
}

void quantize_row_q8_0(const float* x, BlockQ8_0* y, int n) {
#if YAVER_HAVE_AVX2
    if (!x || !y || n <= 0) return;
    const int nb = n / QK8_0;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * QK8_0;
        const __m256 v0 = _mm256_loadu_ps(src);
        const __m256 v1 = _mm256_loadu_ps(src + 8);
        const __m256 v2 = _mm256_loadu_ps(src + 16);
        const __m256 v3 = _mm256_loadu_ps(src + 24);

        // Explicit non-finite check catches NaN even in MAXPS first-operand position.
        const __m256i nf0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask);
        const __m256i nf1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask);
        const __m256i nf2 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v2), exp_mask), exp_mask);
        const __m256i nf3 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v3), exp_mask), exp_mask);
        const __m256i any_nf = _mm256_or_si256(_mm256_or_si256(nf0, nf1), _mm256_or_si256(nf2, nf3));
        if (_mm256_movemask_epi8(any_nf) != 0) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK8_0);
            continue;
        }

        __m256 m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        __m256 m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        __m256 m = _mm256_max_ps(m0, m1);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        if (!std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK8_0);
            continue;
        }

        const float raw_scale = std::min(amax / 127.0f, kF16MaxFinite);
        const uint16_t d_f16 = _cvtss_sh(raw_scale, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const float d = _cvtsh_ss(d_f16);
        const float id = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        const __m256 vid = _mm256_set1_ps(id);

        const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v0, vid))));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v1, vid))));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v2, vid))));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v3, vid))));

        // Pack preserving lane order: [i0(8), i1(8)] -> 16xi16, [i2(8), i3(8)] -> 16xi16
        __m256i p01 = _mm256_packs_epi32(i0, i1);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8); // [i0.lo, i0.hi, i1.lo, i1.hi]
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8); // [i2.lo, i2.hi, i3.lo, i3.hi]
        __m256i p = _mm256_packs_epi16(p01, p23);
        p = _mm256_permute4x64_epi64(p, 0xD8);     // [0..31]

        y[i].d = d_f16;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[i].qs), p);
    }
#else
    quantize_row_q8_0_scalar(x, y, n);
#endif
}

void dequant_row_q8_0(const BlockQ8_0* x, float* y, int n) {
#if YAVER_HAVE_AVX2
    if (!x || !y || n <= 0) return;
    const int nb = n / QK8_0;
    for (int i = 0; i < nb; ++i) {
        const __m256 vd = _mm256_set1_ps(_cvtsh_ss(x[i].d));
        const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs));
        const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs + 16));
        float* dst = y + static_cast<size_t>(i) * QK8_0;

        _mm256_storeu_ps(dst,      _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo))));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)))));
    }
#else
    dequant_row_q8_0_scalar(x, y, n);
#endif
}

void quantize_row_q4_0(const float* x, BlockQ4_0* y, int n) {
    if (!x || !y || n <= 0) return;
    const int nb = n / QK4_0;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * QK4_0;
        float amax = 0.0f;
        bool nonfinite = false;
        for (int j = 0; j < QK4_0; ++j) {
            const float v = std::fabs(src[j]);
            if (!std::isfinite(v)) {
                nonfinite = true;
                break;
            }
            if (v > amax) amax = v;
        }
        if (nonfinite || !std::isfinite(amax)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }
        const float raw_scale = std::min(amax / 7.0f, kF16MaxFinite);
        const uint16_t d_f16 = yvr_f32_to_f16(raw_scale);
        const float d = yvr_f16_to_f32(d_f16);
        const float id = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        y[i].d = d_f16;
        for (int j = 0; j < 16; ++j) {
            const int q0 = static_cast<int>(clamp_round_i8(src[j] * id, -8, 7)) + 8;
            const int q1 = static_cast<int>(clamp_round_i8(src[j + 16] * id, -8, 7)) + 8;
            y[i].qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void dequant_row_q4_0(const BlockQ4_0* x, float* y, int n) {
    if (!x || !y || n <= 0) return;
    const int nb = n / QK4_0;
    for (int i = 0; i < nb; ++i) {
        const float d = yvr_f16_to_f32(x[i].d);
        float* dst = y + static_cast<size_t>(i) * QK4_0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = x[i].qs[j];
            dst[j] = d * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
            dst[j + 16] = d * static_cast<float>(static_cast<int>(byte >> 4) - 8);
        }
    }
}

float vec_dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int n) {
    if (!w || !x || n <= 0) return 0.0f;
    const int nb = n / QK4_0;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = w[i].qs[j];
            const int32_t w0 = static_cast<int32_t>(byte & 0x0Fu) - 8;
            const int32_t w1 = static_cast<int32_t>(byte >> 4) - 8;
            sumi += w0 * static_cast<int32_t>(x[i].qs[j]);
            sumi += w1 * static_cast<int32_t>(x[i].qs[j + 16]);
        }
        const float dw = yvr_f16_to_f32(w[i].d);
        const float dx = yvr_f16_to_f32(x[i].d);
        sumf += (dw * dx) * static_cast<float>(sumi);
    }
    return sumf;
}

float vec_dot_q8_0_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int n) {
    if (!w || !x || n <= 0) return 0.0f;
    const int nb = n / QK8_0;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;
        for (int j = 0; j < QK8_0; ++j) {
            sumi += static_cast<int32_t>(w[i].qs[j]) * static_cast<int32_t>(x[i].qs[j]);
        }
        const float dw = yvr_f16_to_f32(w[i].d);
        const float dx = yvr_f16_to_f32(x[i].d);
        sumf += (dw * dx) * static_cast<float>(sumi);
    }
    return sumf;
}

float vec_dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, int n) {
#if YAVER_HAVE_AVX2
    if (!w || !x || n <= 0) return 0.0f;
    const int nb = n / QK4_0;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(w[i].d) * _cvtsh_ss(x[i].d);
        const auto xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const auto bias = _mm256_maddubs_epi16(_mm256_set1_epi8(8), xi);
        const auto dot = dot_q4_block(unpack_q4(w[i]), xi, bias);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), dot, acc);
    }
    return hsum_f32_avx2(acc);
#else
    return vec_dot_q4_0_q8_0_scalar(w, x, n);
#endif
}

float vec_dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, int n) {
#if YAVER_HAVE_AVX2
    if (!w || !x || n <= 0) return 0.0f;
    const int nb = n / QK8_0;
    const __m256i neg128 = _mm256_set1_epi8(-128);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(w[i].d) * _cvtsh_ss(x[i].d);
        const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const __m256 dot = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(xi, neg128)) == 0)
            ? dot_q8_block_sign(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qs)), xi, ones16)
            : dot_q8_block_widen(w[i].qs, x[i].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), dot, acc);
    }
    return hsum_f32_avx2(acc);
#else
    return vec_dot_q8_0_q8_0_scalar(w, x, n);
#endif
}

float vec_dot_q8_0_f32_prefix(const BlockQ8_0* b_blocks, const float* x_f32, int active_cols) noexcept {
    if (!b_blocks || !x_f32 || active_cols <= 0) return 0.0f;
    const int full_blocks = active_cols / QK8_0;
    const int rem = active_cols - full_blocks * QK8_0;
#if YAVER_HAVE_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < full_blocks; ++b) {
        const float d = _cvtsh_ss(b_blocks[b].d);
        const float* xp = x_f32 + static_cast<size_t>(b) * QK8_0;
        const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_blocks[b].qs));
        const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_blocks[b].qs + 16));
        __m256 bsum = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)),
                                    _mm256_loadu_ps(xp));
        bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8))),
                               _mm256_loadu_ps(xp + 8), bsum);
        bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)),
                               _mm256_loadu_ps(xp + 16), bsum);
        bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8))),
                               _mm256_loadu_ps(xp + 24), bsum);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
    }
    float total = hsum_f32_avx2(acc);
    if (rem > 0) {
        const BlockQ8_0& blk = b_blocks[full_blocks];
        const float d = _cvtsh_ss(blk.d);
        const float* xp = x_f32 + static_cast<size_t>(full_blocks) * QK8_0;
        __m256 bsum = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= rem; j += 8) {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + j));
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            bsum = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp + j), bsum);
        }
        float tail = 0.0f;
        for (; j < rem; ++j) {
            tail += static_cast<float>(blk.qs[j]) * xp[j];
        }
        total += d * (hsum_f32_avx2(bsum) + tail);
    }
    return total;
#else
    float total = 0.0f;
    for (int b = 0; b < full_blocks; ++b) {
        const float d = yvr_f16_to_f32(b_blocks[b].d);
        const float* xp = x_f32 + static_cast<size_t>(b) * QK8_0;
        float bsum = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            bsum += static_cast<float>(b_blocks[b].qs[j]) * xp[j];
        }
        total += d * bsum;
    }
    if (rem > 0) {
        const BlockQ8_0& blk = b_blocks[full_blocks];
        const float d = yvr_f16_to_f32(blk.d);
        const float* xp = x_f32 + static_cast<size_t>(full_blocks) * QK8_0;
        float bsum = 0.0f;
        for (int j = 0; j < rem; ++j) {
            bsum += static_cast<float>(blk.qs[j]) * xp[j];
        }
        total += d * bsum;
    }
    return total;
#endif
}

float vec_dot_f32_avx2(const float* a, const float* b, int n) {
    if (!a || !b || n <= 0) return 0.0f;
#if YAVER_HAVE_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum_f32_avx2(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

float cosine_similarity_avx2(const float* a, const float* b, int n) {
    if (!a || !b || n <= 0) return 0.0f;
#if YAVER_HAVE_AVX2
    __m256 dot = _mm256_setzero_ps();
    __m256 na = _mm256_setzero_ps();
    __m256 nb = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        dot = _mm256_fmadd_ps(va, vb, dot);
        na = _mm256_fmadd_ps(va, va, na);
        nb = _mm256_fmadd_ps(vb, vb, nb);
    }
    float d = hsum_f32_avx2(dot);
    float sa = hsum_f32_avx2(na);
    float sb = hsum_f32_avx2(nb);
    for (; i < n; ++i) {
        d += a[i] * b[i];
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
#else
    float d = 0.0f, sa = 0.0f, sb = 0.0f;
    for (int i = 0; i < n; ++i) {
        d += a[i] * b[i];
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
#endif
    const float denom = std::sqrt(sa * sb);
    return (denom > 1e-12f) ? (d / denom) : 0.0f;
}

int32_t vec_dot_i8_avx2(const int8_t* a, const int8_t* b, int n) {
    if (!a || !b || n <= 0) return 0;
    int i = 0;
#if YAVER_HAVE_AVX2
    __m256i acc = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1), _mm256_cvtepi8_epi16(b1)));
    }
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0)));
    }
    int32_t sum = hsum_i32_avx2(acc);
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#else
    int32_t sum = 0;
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#endif
}

void f32_to_f16_avx2(const float* src, uint16_t* dst, int n) {
    if (!src || !dst || n <= 0) return;
    int i = 0;
#if YAVER_HAVE_AVX2
    const __m256 v_max = _mm256_set1_ps(kF16MaxFinite);
    const __m256 v_min = _mm256_set1_ps(-kF16MaxFinite);
    const __m256 zero = _mm256_setzero_ps();
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m256i is_nonfinite = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
        const __m256 finite_v = _mm256_blendv_ps(v, zero, _mm256_castsi256_ps(is_nonfinite));
        const __m256 clamped = _mm256_min_ps(v_max, _mm256_max_ps(v_min, finite_v));
        const __m128i h = _mm256_cvtps_ph(clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        const float v = std::isfinite(src[i])
            ? std::clamp(src[i], -kF16MaxFinite, kF16MaxFinite)
            : 0.0f;
        dst[i] = yvr_f32_to_f16(v);
    }
}

void f16_to_f32_avx2(const uint16_t* src, float* dst, int n) {
    if (!src || !dst || n <= 0) return;
    int i = 0;
#if YAVER_HAVE_AVX2
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = yvr_f16_to_f32(src[i]);
    }
}

float vec_dot_f32_f16_avx2(const float* a, const uint16_t* b_f16, int n) {
    if (!a || !b_f16 || n <= 0) return 0.0f;
#if YAVER_HAVE_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_f16 + i)));
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float sum = hsum_f32_avx2(acc);
    for (; i < n; ++i) sum += a[i] * yvr_f16_to_f32(b_f16[i]);
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * yvr_f16_to_f32(b_f16[i]);
    return sum;
#endif
}

void axpy_f16_avx2(float* out, float scale, const uint16_t* v_f16, int n) {
    if (!out || !v_f16 || n <= 0 || scale == 0.0f) return;
    int i = 0;
#if YAVER_HAVE_AVX2
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        const __m256 vo = _mm256_loadu_ps(out + i);
        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v_f16 + i)));
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vs, vv, vo));
    }
#endif
    for (; i < n; ++i) {
        out[i] += scale * yvr_f16_to_f32(v_f16[i]);
    }
}

void matvec_q4_0(const BlockQ4_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int nb = in_dim / QK4_0;
    const int threads = (out_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
#if YAVER_HAVE_AVX2
    alignas(32) PreparedQ8Block stack_px[kPreparedStackCap];
    PreparedQ8Block* px = stack_px;
    if (nb > kPreparedStackCap) {
        thread_local std::vector<PreparedQ8Block> tl_px;
        if (tl_px.size() < static_cast<size_t>(nb)) tl_px.resize(static_cast<size_t>(nb));
        px = tl_px.data();
    }
    prepare_q8_blocks(x, px, nb);

    const int groups4 = out_dim / 4;
    ComputePool::global().parallel_rows(groups4, threads, [&](int g_begin, int g_end) noexcept {
        for (int g = g_begin; g < g_end; ++g) {
            q4_dot_row_group4(w, px, y, g * 4, nb);
        }
    });
    for (int r = groups4 * 4; r < out_dim; ++r) {
        y[r] = q4_dot_row_prepared(w + static_cast<size_t>(r) * nb, px, nb);
    }
#else
    ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
        for (int r = r_begin; r < r_end; ++r) {
            const BlockQ4_0* row = w + static_cast<size_t>(r) * nb;
            y[r] = vec_dot_q4_0_q8_0(row, x, in_dim);
        }
    });
#endif
}

void matvec_q4_0_qkv(const BlockQ4_0* wq, const BlockQ4_0* wk, const BlockQ4_0* wv,
                     const BlockQ8_0* x, float* q_out, float* k_out, float* v_out,
                     int q_dim, int kv_dim, int in_dim, int num_threads) {
    if (!x || in_dim <= 0 || (q_dim <= 0 && kv_dim <= 0)) return;
    if (q_dim > 0 && (!wq || !q_out)) return;
    if (kv_dim > 0 && (!wk || !wv || !k_out || !v_out)) return;

    const int nb = in_dim / QK4_0;
    const int q_safe = (q_dim > 0) ? q_dim : 0;
    const int kv_safe = (kv_dim > 0) ? kv_dim : 0;
    const int total_out = q_safe + 2 * kv_safe;
    const int threads = (total_out >= 64) ? yvr_clamp_threads(num_threads) : 1;

    const int q_tasks = (q_safe + 3) / 4;
    const int k_tasks = (kv_safe + 3) / 4;
    const int v_tasks = (kv_safe + 3) / 4;
    const int total_tasks = q_tasks + k_tasks + v_tasks;

#if YAVER_HAVE_AVX2
    alignas(32) PreparedQ8Block stack_px[kPreparedStackCap];
    PreparedQ8Block* px = stack_px;
    if (nb > kPreparedStackCap) {
        thread_local std::vector<PreparedQ8Block> tl_px;
        if (tl_px.size() < static_cast<size_t>(nb)) tl_px.resize(static_cast<size_t>(nb));
        px = tl_px.data();
    }
    prepare_q8_blocks(x, px, nb);
#endif

    auto run_slice = [&](const BlockQ4_0* w, float* out, int dim, int task_idx) noexcept {
        const int r0 = task_idx * 4;
#if YAVER_HAVE_AVX2
        if (r0 + 4 <= dim) {
            q4_dot_row_group4(w, px, out, r0, nb);
            return;
        }
        const int r_end = std::min(r0 + 4, dim);
        for (int r = r0; r < r_end; ++r) {
            out[r] = q4_dot_row_prepared(w + static_cast<size_t>(r) * nb, px, nb);
        }
#else
        const int r_end = std::min(r0 + 4, dim);
        for (int r = r0; r < r_end; ++r) {
            out[r] = vec_dot_q4_0_q8_0(w + static_cast<size_t>(r) * nb, x, in_dim);
        }
#endif
    };

    ComputePool::global().parallel_rows(total_tasks, threads, [&](int t_begin, int t_end) noexcept {
        for (int t = t_begin; t < t_end; ++t) {
            if (t < q_tasks) {
                run_slice(wq, q_out, q_safe, t);
            } else if (t < q_tasks + k_tasks) {
                run_slice(wk, k_out, kv_safe, t - q_tasks);
            } else {
                run_slice(wv, v_out, kv_safe, t - q_tasks - k_tasks);
            }
        }
    });
}

void matvec_q4_0_gate_up(const BlockQ4_0* w_gate, const BlockQ4_0* w_up,
                         const BlockQ8_0* x, float* gate_out, float* up_out,
                         float* ffn_mid_out, bool fuse_silu,
                         int ffn_dim, int in_dim, int num_threads) {
    if (!w_gate || !w_up || !x || !gate_out || !up_out || ffn_dim <= 0 || in_dim <= 0) return;
    const bool do_fuse = fuse_silu && (ffn_mid_out != nullptr);
    const int nb = in_dim / QK4_0;
    const int threads = (ffn_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
    const int tasks = (ffn_dim + 3) / 4;

#if YAVER_HAVE_AVX2
    alignas(32) PreparedQ8Block stack_px[kPreparedStackCap];
    PreparedQ8Block* px = stack_px;
    if (nb > kPreparedStackCap) {
        thread_local std::vector<PreparedQ8Block> tl_px;
        if (tl_px.size() < static_cast<size_t>(nb)) tl_px.resize(static_cast<size_t>(nb));
        px = tl_px.data();
    }
    prepare_q8_blocks(x, px, nb);
#endif

    ComputePool::global().parallel_rows(tasks, threads, [&](int t_begin, int t_end) noexcept {
        for (int t = t_begin; t < t_end; ++t) {
            const int r0 = t * 4;
            if (r0 + 4 <= ffn_dim) {
#if YAVER_HAVE_AVX2
                q4_dot_row_group4_pair(w_gate, w_up, px, gate_out, up_out, r0, nb);
#else
                for (int k = 0; k < 4; ++k) {
                    const int r = r0 + k;
                    gate_out[r] = vec_dot_q4_0_q8_0(w_gate + static_cast<size_t>(r) * nb, x, in_dim);
                    up_out[r] = vec_dot_q4_0_q8_0(w_up + static_cast<size_t>(r) * nb, x, in_dim);
                }
#endif
                if (do_fuse) {
                    for (int k = 0; k < 4; ++k) {
                        const int r = r0 + k;
                        ffn_mid_out[r] = silu_scalar_clamped(gate_out[r]) * up_out[r];
                    }
                }
            } else {
                for (int r = r0; r < ffn_dim; ++r) {
#if YAVER_HAVE_AVX2
                    const float g = q4_dot_row_prepared(w_gate + static_cast<size_t>(r) * nb, px, nb);
                    const float u = q4_dot_row_prepared(w_up + static_cast<size_t>(r) * nb, px, nb);
#else
                    const float g = vec_dot_q4_0_q8_0(w_gate + static_cast<size_t>(r) * nb, x, in_dim);
                    const float u = vec_dot_q4_0_q8_0(w_up + static_cast<size_t>(r) * nb, x, in_dim);
#endif
                    gate_out[r] = g;
                    up_out[r] = u;
                    if (do_fuse) {
                        ffn_mid_out[r] = silu_scalar_clamped(g) * u;
                    }
                }
            }
        }
    });
}

void matvec_q4_0_batch(const BlockQ4_0* w, const BlockQ8_0* x_batch, float* y_batch,
                       int batch_size, int out_dim, int in_dim, int num_threads) {
    if (!w || !x_batch || !y_batch || batch_size <= 0 || out_dim <= 0 || in_dim <= 0) return;
    if (batch_size == 1) {
        matvec_q4_0(w, x_batch, y_batch, out_dim, in_dim, num_threads);
        return;
    }
    const int nb = in_dim / QK4_0;
    const int threads = (out_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
#if YAVER_HAVE_AVX2
    // Bound scratch even for callers with batches larger than the engine's 16.
    while (batch_size >= 8) {
        const int groups = std::min(2, batch_size / 8);
        q4_batch_tile<8>(w, x_batch, y_batch, groups, out_dim, nb, threads);
        x_batch += static_cast<size_t>(8 * groups) * nb;
        y_batch += static_cast<size_t>(8 * groups) * out_dim;
        batch_size -= 8 * groups;
    }
    while (batch_size >= 4) {
        const int groups = std::min(4, batch_size / 4);
        q4_batch_tile<4>(w, x_batch, y_batch, groups, out_dim, nb, threads);
        x_batch += static_cast<size_t>(4 * groups) * nb;
        y_batch += static_cast<size_t>(4 * groups) * out_dim;
        batch_size -= 4 * groups;
    }
    if (batch_size >= 2) {
        q4_batch_tile<2>(w, x_batch, y_batch, 1, out_dim, nb, threads);
        x_batch += static_cast<size_t>(2) * nb;
        y_batch += static_cast<size_t>(2) * out_dim;
        batch_size -= 2;
    }
    if (batch_size) matvec_q4_0(w, x_batch, y_batch, out_dim, in_dim, threads);
#else
    ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
        for (int r = r_begin; r < r_end; ++r) {
            const BlockQ4_0* row = w + static_cast<size_t>(r) * nb;
            for (int b = 0; b < batch_size; ++b) {
                y_batch[static_cast<size_t>(b) * out_dim + r] =
                    vec_dot_q4_0_q8_0(row, x_batch + static_cast<size_t>(b) * nb, in_dim);
            }
        }
    });
#endif
}

void matvec_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int nb = in_dim / QK8_0;
    const int threads = (out_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
#if YAVER_HAVE_AVX2
    float stack_dx[kPreparedStackCap];
    float* dx = stack_dx;
    if (nb > kPreparedStackCap) {
        thread_local std::vector<float> tl_dx;
        if (tl_dx.size() < static_cast<size_t>(nb)) tl_dx.resize(static_cast<size_t>(nb));
        dx = tl_dx.data();
    }
    const __m256i neg128 = _mm256_set1_epi8(-128);
    int neg128_mask = 0;
    for (int i = 0; i < nb; ++i) {
        dx[i] = _cvtsh_ss(x[i].d);
        const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        neg128_mask |= _mm256_movemask_epi8(_mm256_cmpeq_epi8(xi, neg128));
    }
    const bool x_has_neg128 = (neg128_mask != 0);

    const int groups4 = out_dim / 4;
    if (!x_has_neg128) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        ComputePool::global().parallel_rows(groups4, threads, [&](int g_begin, int g_end) noexcept {
            for (int g = g_begin; g < g_end; ++g) {
                const int r0 = g * 4;
                const BlockQ8_0* w0 = w + static_cast<size_t>(r0) * nb;
                const BlockQ8_0* w1 = w0 + nb;
                const BlockQ8_0* w2 = w1 + nb;
                const BlockQ8_0* w3 = w2 + nb;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                for (int i = 0; i < nb; ++i) {
                    const float dxi = dx[i];
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
                    acc0 = _mm256_fmadd_ps(
                        _mm256_set1_ps(_cvtsh_ss(w0[i].d) * dxi),
                        dot_q8_block_sign(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[i].qs)), xi, ones16),
                        acc0);
                    acc1 = _mm256_fmadd_ps(
                        _mm256_set1_ps(_cvtsh_ss(w1[i].d) * dxi),
                        dot_q8_block_sign(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1[i].qs)), xi, ones16),
                        acc1);
                    acc2 = _mm256_fmadd_ps(
                        _mm256_set1_ps(_cvtsh_ss(w2[i].d) * dxi),
                        dot_q8_block_sign(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2[i].qs)), xi, ones16),
                        acc2);
                    acc3 = _mm256_fmadd_ps(
                        _mm256_set1_ps(_cvtsh_ss(w3[i].d) * dxi),
                        dot_q8_block_sign(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3[i].qs)), xi, ones16),
                        acc3);
                }
                y[r0 + 0] = hsum_f32_avx2(acc0);
                y[r0 + 1] = hsum_f32_avx2(acc1);
                y[r0 + 2] = hsum_f32_avx2(acc2);
                y[r0 + 3] = hsum_f32_avx2(acc3);
            }
        });
    } else {
        ComputePool::global().parallel_rows(groups4, threads, [&](int g_begin, int g_end) noexcept {
            for (int g = g_begin; g < g_end; ++g) {
                const int r0 = g * 4;
                const BlockQ8_0* w0 = w + static_cast<size_t>(r0) * nb;
                const BlockQ8_0* w1 = w0 + nb;
                const BlockQ8_0* w2 = w1 + nb;
                const BlockQ8_0* w3 = w2 + nb;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                for (int i = 0; i < nb; ++i) {
                    const float dxi = dx[i];
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w0[i].d) * dxi),
                                           dot_q8_block_widen(w0[i].qs, x[i].qs), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w1[i].d) * dxi),
                                           dot_q8_block_widen(w1[i].qs, x[i].qs), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w2[i].d) * dxi),
                                           dot_q8_block_widen(w2[i].qs, x[i].qs), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w3[i].d) * dxi),
                                           dot_q8_block_widen(w3[i].qs, x[i].qs), acc3);
                }
                y[r0 + 0] = hsum_f32_avx2(acc0);
                y[r0 + 1] = hsum_f32_avx2(acc1);
                y[r0 + 2] = hsum_f32_avx2(acc2);
                y[r0 + 3] = hsum_f32_avx2(acc3);
            }
        });
    }
    for (int r = groups4 * 4; r < out_dim; ++r) {
        y[r] = vec_dot_q8_0_q8_0(w + static_cast<size_t>(r) * nb, x, in_dim);
    }
#else
    ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
        for (int r = r_begin; r < r_end; ++r) {
            const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
            y[r] = vec_dot_q8_0_q8_0(row, x, in_dim);
        }
    });
#endif
}

void matvec_q8_0_batch(const BlockQ8_0* w, const BlockQ8_0* x_batch, float* y_batch,
                       int batch_size, int out_dim, int in_dim, int num_threads) {
    if (!w || !x_batch || !y_batch || batch_size <= 0 || out_dim <= 0 || in_dim < QK8_0) return;
    if (batch_size == 1) {
        matvec_q8_0(w, x_batch, y_batch, out_dim, in_dim, num_threads);
        return;
    }
    const int nb = in_dim / QK8_0;
    const int threads = (out_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
#if YAVER_HAVE_AVX2
    while (batch_size > 0) {
        const int b = std::min(batch_size, 8);
        switch (b) {
            case 8: q8_batch_tile<8>(w, x_batch, y_batch, out_dim, nb, threads); break;
            case 7: q8_batch_tile<7>(w, x_batch, y_batch, out_dim, nb, threads); break;
            case 6: q8_batch_tile<6>(w, x_batch, y_batch, out_dim, nb, threads); break;
            case 5: q8_batch_tile<5>(w, x_batch, y_batch, out_dim, nb, threads); break;
            case 4: q8_batch_tile<4>(w, x_batch, y_batch, out_dim, nb, threads); break;
            case 3: q8_batch_tile<3>(w, x_batch, y_batch, out_dim, nb, threads); break;
            case 2: q8_batch_tile<2>(w, x_batch, y_batch, out_dim, nb, threads); break;
            default:
                matvec_q8_0(w, x_batch, y_batch, out_dim, in_dim, threads);
                break;
        }
        x_batch += static_cast<size_t>(b) * nb;
        y_batch += static_cast<size_t>(b) * out_dim;
        batch_size -= b;
    }
#else
    ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
        for (int r = r_begin; r < r_end; ++r) {
            const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
            for (int b = 0; b < batch_size; ++b) {
                y_batch[static_cast<size_t>(b) * out_dim + r] =
                    vec_dot_q8_0_q8_0(row, x_batch + static_cast<size_t>(b) * nb, in_dim);
            }
        }
    });
#endif
}

void matvec_f32(const float* w, const float* x, float* y, int out_dim, int in_dim,
                int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int threads = (out_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
    ComputePool::global().parallel_rows(out_dim, threads, [&](int r_begin, int r_end) noexcept {
        for (int r = r_begin; r < r_end; ++r) {
            y[r] = vec_dot_f32_avx2(w + static_cast<size_t>(r) * in_dim, x, in_dim);
        }
    });
}

void rmsnorm_avx2(const float* x, const float* weight, float* out, int n, float eps) {
    if (!x || !out || n <= 0) return;
#if YAVER_HAVE_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = hsum_f32_avx2(acc);
    for (; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const __m256 vs = _mm256_set1_ps(scale);
    i = 0;
    if (weight) {
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 w = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(v, vs), w));
        }
        for (; i < n; ++i) out[i] = x[i] * scale * weight[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
        }
        for (; i < n; ++i) out[i] = x[i] * scale;
    }
#else
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    if (weight) {
        for (int i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * scale;
    }
#endif
}

void silu_mul_avx2(const float* gate, const float* up, float* out, int n) {
    if (!gate || !up || !out || n <= 0) return;
    int i = 0;
#if YAVER_HAVE_AVX2
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 e = fast_exp_avx2(_mm256_sub_ps(zero, g));
        const __m256 s = _mm256_div_ps(g, _mm256_add_ps(ones, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, u));
    }
#endif
    for (; i < n; ++i) {
        out[i] = silu_scalar_clamped(gate[i]) * up[i];
    }
}

void rope_apply_inplace(float* vec, int num_heads, int head_dim, int pos, float rope_theta) {
    if (!vec || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return;
    const int half = head_dim / 2;
    const double inv_dim = 1.0 / static_cast<double>(head_dim);
    const double dpos = static_cast<double>(pos);
    const double log_theta = std::log(static_cast<double>(rope_theta));

    for (int i = 0; i < half; ++i) {
        // Half-split Llama/SmolLM3 RoPE: freq_i = theta^(-2i / head_dim)
        const double inv_freq = std::exp(-log_theta * (2.0 * static_cast<double>(i) * inv_dim));
        const double angle = dpos * inv_freq;
        const float cos_v = static_cast<float>(std::cos(angle));
        const float sin_v = static_cast<float>(std::sin(angle));
        for (int h = 0; h < num_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * head_dim;
            const float x0 = vh[i];
            const float x1 = vh[i + half];
            vh[i] = x0 * cos_v - x1 * sin_v;
            vh[i + half] = x1 * cos_v + x0 * sin_v;
        }
    }
}

void RopeTable::clear() noexcept {
    max_pos = 0;
    head_dim = 0;
    cos_tab.clear();
    sin_tab.clear();
}

void RopeTable::init(int max_pos_, int head_dim_, float rope_theta_) {
    clear();
    if (max_pos_ <= 0 || head_dim_ <= 0 || (head_dim_ & 1) != 0 ||
        !std::isfinite(rope_theta_) || rope_theta_ <= 1.0f) {
        return;
    }
    max_pos = max_pos_;
    head_dim = head_dim_;
    rope_theta = rope_theta_;
    const int half = head_dim / 2;
    const size_t total = static_cast<size_t>(max_pos) * static_cast<size_t>(half);
    cos_tab.resize(total);
    sin_tab.resize(total);

    std::vector<double> inv_freq(static_cast<size_t>(half));
    const double inv_dim = 1.0 / static_cast<double>(head_dim);
    const double log_theta = std::log(static_cast<double>(rope_theta));
    for (int i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            std::exp(-log_theta * (2.0 * static_cast<double>(i) * inv_dim));
    }
    for (int p = 0; p < max_pos; ++p) {
        const double dp = static_cast<double>(p);
        float* c_row = cos_tab.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
        float* s_row = sin_tab.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
        for (int i = 0; i < half; ++i) {
            const double angle = dp * inv_freq[static_cast<size_t>(i)];
            c_row[i] = static_cast<float>(std::cos(angle));
            s_row[i] = static_cast<float>(std::sin(angle));
        }
    }
}

void rope_apply_cached(float* vec, int num_heads, int head_dim, int pos, const RopeTable& table) {
    if (!vec || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return;
    if (!table.valid() || pos < 0 || pos >= table.max_pos || head_dim != table.head_dim) {
        rope_apply_inplace(vec, num_heads, head_dim, pos,
                           table.valid() ? table.rope_theta : 5000000.0f);
        return;
    }
    const int half = head_dim / 2;
    const float* cos_row = table.cos_tab.data() + static_cast<size_t>(pos) * static_cast<size_t>(half);
    const float* sin_row = table.sin_tab.data() + static_cast<size_t>(pos) * static_cast<size_t>(half);

    for (int h = 0; h < num_heads; ++h) {
        float* vh = vec + static_cast<size_t>(h) * head_dim;
        int i = 0;
#if YAVER_HAVE_AVX2
        for (; i + 8 <= half; i += 8) {
            const __m256 x0 = _mm256_loadu_ps(vh + i);
            const __m256 x1 = _mm256_loadu_ps(vh + i + half);
            const __m256 c = _mm256_loadu_ps(cos_row + i);
            const __m256 s = _mm256_loadu_ps(sin_row + i);
            _mm256_storeu_ps(vh + i, _mm256_fnmadd_ps(x1, s, _mm256_mul_ps(x0, c)));
            _mm256_storeu_ps(vh + i + half, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
        }
#endif
        for (; i < half; ++i) {
            const float x0 = vh[i];
            const float x1 = vh[i + half];
            const float c = cos_row[i];
            const float s = sin_row[i];
            vh[i] = x0 * c - x1 * s;
            vh[i + half] = x1 * c + x0 * s;
        }
    }
}

void rope_apply_cached_pos(float* vec, int num_heads, int head_dim, int64_t pos,
                           const RopeTable& table) {
    if (!vec || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return;
    if (table.valid() && pos >= 0 && pos < static_cast<int64_t>(table.max_pos) &&
        head_dim == table.head_dim) {
        rope_apply_cached(vec, num_heads, head_dim, static_cast<int>(pos), table);
        return;
    }
    constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
    const float rope_theta = table.valid() ? table.rope_theta : 5000000.0f;
    const int half = head_dim / 2;
    const double inv_dim = 1.0 / static_cast<double>(head_dim);
    const double dpos = static_cast<double>(pos);
    const double log_theta = std::log(static_cast<double>(rope_theta));

    for (int i = 0; i < half; ++i) {
        const double inv_freq = std::exp(-log_theta * (2.0 * static_cast<double>(i) * inv_dim));
        const double angle = std::remainder(dpos * inv_freq, kTwoPi);
        const float cos_v = static_cast<float>(std::cos(angle));
        const float sin_v = static_cast<float>(std::sin(angle));
        for (int h = 0; h < num_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * head_dim;
            const float x0 = vh[i];
            const float x1 = vh[i + half];
            vh[i] = x0 * cos_v - x1 * sin_v;
            vh[i + half] = x1 * cos_v + x0 * sin_v;
        }
    }
}

void softmax_inplace(float* x, int n) {
    if (!x || n <= 0) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    float max_val = neg_inf;
    int i = 0;
#if YAVER_HAVE_AVX2
    const __m256 v_neg_inf = _mm256_set1_ps(neg_inf);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256 vmax = v_neg_inf;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256i is_inf_nan = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
        const __m256 vf = _mm256_blendv_ps(v, v_neg_inf, _mm256_castsi256_ps(is_inf_nan));
        vmax = _mm256_max_ps(vmax, vf);
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    max_val = _mm_cvtss_f32(m128);
#endif
    for (; i < n; ++i) {
        if (std::isfinite(x[i]) && x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    i = 0;
#if YAVER_HAVE_AVX2
    const __m256 v_max_b = _mm256_set1_ps(max_val);
    const __m256 v_neg88 = _mm256_set1_ps(-88.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256i is_inf_nan = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
        const __m256 diff = _mm256_sub_ps(v, v_max_b);
        const __m256 underflow = _mm256_cmp_ps(diff, v_neg88, _CMP_LE_OQ);
        const __m256 is_zero = _mm256_or_ps(_mm256_castsi256_ps(is_inf_nan), underflow);
        const __m256 e_raw = fast_exp_avx2(_mm256_blendv_ps(diff, v_zero, is_zero));
        const __m256 e = _mm256_blendv_ps(e_raw, v_zero, is_zero);
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum = hsum_f32_avx2(vsum);
#endif
    for (; i < n; ++i) {
        float e = 0.0f;
        if (std::isfinite(x[i])) {
            const float diff = x[i] - max_val;
            if (diff > -88.0f) {
                e = std::exp(std::min(diff, 88.0f));
            }
        }
        x[i] = e;
        sum += e;
    }

    const float inv_sum = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : (1.0f / static_cast<float>(n));
    i = 0;
#if YAVER_HAVE_AVX2
    const __m256 vinv = _mm256_set1_ps(inv_sum);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    }
#endif
    for (; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

} // namespace yaver::quant
