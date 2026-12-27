#include "model/quant_avx2.hpp"

#include "model/compute_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define YAVER_HAVE_AVX2 1
#else
#define YAVER_HAVE_AVX2 0
#endif

namespace yaver::quant {
namespace {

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

inline void q4_dot_row_group4(const BlockQ4_0* w, const BlockQ8_0* x, float* y,
                              int r0, int nb) noexcept {
    const BlockQ4_0* w0 = w + static_cast<size_t>(r0 + 0) * nb;
    const BlockQ4_0* w1 = w + static_cast<size_t>(r0 + 1) * nb;
    const BlockQ4_0* w2 = w + static_cast<size_t>(r0 + 2) * nb;
    const BlockQ4_0* w3 = w + static_cast<size_t>(r0 + 3) * nb;

    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eights = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = _cvtsh_ss(x[i].d);
        const __m256i x_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const __m256i p_8x = _mm256_maddubs_epi16(eights, x_i8);

        {
            const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0[i].qs));
            const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo),
                                                _mm_and_si128(pk, mask_lo));
            const __m256i p32 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(wu, x_i8), p_8x), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w0[i].d) * dx), _mm256_cvtepi32_ps(p32), acc0);
        }
        {
            const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1[i].qs));
            const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo),
                                                _mm_and_si128(pk, mask_lo));
            const __m256i p32 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(wu, x_i8), p_8x), ones16);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w1[i].d) * dx), _mm256_cvtepi32_ps(p32), acc1);
        }
        {
            const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2[i].qs));
            const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo),
                                                _mm_and_si128(pk, mask_lo));
            const __m256i p32 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(wu, x_i8), p_8x), ones16);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w2[i].d) * dx), _mm256_cvtepi32_ps(p32), acc2);
        }
        {
            const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w3[i].qs));
            const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo),
                                                _mm_and_si128(pk, mask_lo));
            const __m256i p32 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(wu, x_i8), p_8x), ones16);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w3[i].d) * dx), _mm256_cvtepi32_ps(p32), acc3);
        }
    }
    y[r0 + 0] = hsum_f32_avx2(acc0);
    y[r0 + 1] = hsum_f32_avx2(acc1);
    y[r0 + 2] = hsum_f32_avx2(acc2);
    y[r0 + 3] = hsum_f32_avx2(acc3);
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
        for (int j = 0; j < QK8_0; ++j) {
            const float v = std::fabs(src[j]);
            if (v > amax) amax = v;
        }
        const uint16_t d_f16 = yvr_f32_to_f16(amax / 127.0f);
        const float d = yvr_f16_to_f32(d_f16);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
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
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + static_cast<size_t>(i) * QK8_0;
        const __m256 v0 = _mm256_loadu_ps(src);
        const __m256 v1 = _mm256_loadu_ps(src + 8);
        const __m256 v2 = _mm256_loadu_ps(src + 16);
        const __m256 v3 = _mm256_loadu_ps(src + 24);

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

        const uint16_t d_f16 = _cvtss_sh(amax / 127.0f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const float d = _cvtsh_ss(d_f16);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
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
        for (int j = 0; j < QK4_0; ++j) {
            const float v = std::fabs(src[j]);
            if (v > amax) amax = v;
        }
        const uint16_t d_f16 = yvr_f32_to_f16(amax / 7.0f);
        const float d = yvr_f16_to_f32(d_f16);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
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
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eights = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(w[i].d) * _cvtsh_ss(x[i].d);
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        const __m128i w_lo = _mm_and_si128(packed, mask_lo);
        const __m128i w_hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
        const __m256i w_u8 = _mm256_set_m128i(w_hi, w_lo); // [0..15, 16..31] unsigned 0..15
        const __m256i x_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));

        // Exact signed dot without int8/int16 overflow even for x == -128:
        // sum((w_u8 - 8) * x) = sum(w_u8 * x) - sum(8 * x)
        const __m256i p_wx = _mm256_maddubs_epi16(w_u8, x_i8);
        const __m256i p_8x = _mm256_maddubs_epi16(eights, x_i8);
        const __m256i p16 = _mm256_sub_epi16(p_wx, p_8x);
        const __m256i p32 = _mm256_madd_epi16(p16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), acc);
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
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(w[i].d) * _cvtsh_ss(x[i].d);
        const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs + 16));
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs + 16));

        // 16-bit widen + madd_epi16 avoids any (-128 * -128) saturation corner case.
        const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w0), _mm256_cvtepi8_epi16(x0));
        const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1), _mm256_cvtepi8_epi16(x1));
        const __m256i p32 = _mm256_add_epi32(p0, p1);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), acc);
    }
    return hsum_f32_avx2(acc);
#else
    return vec_dot_q8_0_q8_0_scalar(w, x, n);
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
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = yvr_f32_to_f16(src[i]);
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
    const int groups4 = out_dim / 4;
    ComputePool::global().parallel_for(groups4, threads, [&](int g_begin, int g_end) noexcept {
        for (int g = g_begin; g < g_end; ++g) {
            q4_dot_row_group4(w, x, y, g * 4, nb);
        }
    });
    for (int r = groups4 * 4; r < out_dim; ++r) {
        y[r] = vec_dot_q4_0_q8_0(w + static_cast<size_t>(r) * nb, x, in_dim);
    }
#else
    ComputePool::global().parallel_for(out_dim, threads, [&](int r_begin, int r_end) noexcept {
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

    auto run_slice = [&](const BlockQ4_0* w, float* out, int dim, int task_idx) noexcept {
        const int r0 = task_idx * 4;
#if YAVER_HAVE_AVX2
        if (r0 + 4 <= dim) {
            q4_dot_row_group4(w, x, out, r0, nb);
            return;
        }
#endif
        const int r_end = std::min(r0 + 4, dim);
        for (int r = r0; r < r_end; ++r) {
            out[r] = vec_dot_q4_0_q8_0(w + static_cast<size_t>(r) * nb, x, in_dim);
        }
    };

    ComputePool::global().parallel_for(total_tasks, threads, [&](int t_begin, int t_end) noexcept {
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

    ComputePool::global().parallel_for(tasks, threads, [&](int t_begin, int t_end) noexcept {
        for (int t = t_begin; t < t_end; ++t) {
            const int r0 = t * 4;
            if (r0 + 4 <= ffn_dim) {
#if YAVER_HAVE_AVX2
                q4_dot_row_group4(w_gate, x, gate_out, r0, nb);
                q4_dot_row_group4(w_up, x, up_out, r0, nb);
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
                    const float g = vec_dot_q4_0_q8_0(w_gate + static_cast<size_t>(r) * nb, x, in_dim);
                    const float u = vec_dot_q4_0_q8_0(w_up + static_cast<size_t>(r) * nb, x, in_dim);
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
    ComputePool::global().parallel_for(out_dim, threads, [&](int r_begin, int r_end) noexcept {
    for (int r = r_begin; r < r_end; ++r) {
        const BlockQ4_0* row = w + static_cast<size_t>(r) * nb;
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m256i eights = _mm256_set1_epi8(8);
        const __m256i ones16 = _mm256_set1_epi16(1);

        // One Q4 row fits completely in Zen 3 32 KiB L1D (1.1..6.0 KiB), so chunking
        // tokens in groups of 4 unpacks each weight block once per 4 tokens with zero
        // YMM register spills and hits L1D on subsequent token chunks.
        int b = 0;
        for (; b + 4 <= batch_size; b += 4) {
            const BlockQ8_0* x0 = x_batch + static_cast<size_t>(b + 0) * nb;
            const BlockQ8_0* x1 = x_batch + static_cast<size_t>(b + 1) * nb;
            const BlockQ8_0* x2 = x_batch + static_cast<size_t>(b + 2) * nb;
            const BlockQ8_0* x3 = x_batch + static_cast<size_t>(b + 3) * nb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int i = 0; i < nb; ++i) {
                const float dw = _cvtsh_ss(row[i].d);
                const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[i].qs));
                const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo),
                                                    _mm_and_si128(pk, mask_lo));
                {
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu, xi), _mm256_maddubs_epi16(eights, xi));
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(x0[i].d)),
                                           _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16)), acc0);
                }
                {
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qs));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu, xi), _mm256_maddubs_epi16(eights, xi));
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(x1[i].d)),
                                           _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16)), acc1);
                }
                {
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2[i].qs));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu, xi), _mm256_maddubs_epi16(eights, xi));
                    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(x2[i].d)),
                                           _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16)), acc2);
                }
                {
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3[i].qs));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu, xi), _mm256_maddubs_epi16(eights, xi));
                    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(x3[i].d)),
                                           _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16)), acc3);
                }
            }
            y_batch[static_cast<size_t>(b + 0) * out_dim + r] = hsum_f32_avx2(acc0);
            y_batch[static_cast<size_t>(b + 1) * out_dim + r] = hsum_f32_avx2(acc1);
            y_batch[static_cast<size_t>(b + 2) * out_dim + r] = hsum_f32_avx2(acc2);
            y_batch[static_cast<size_t>(b + 3) * out_dim + r] = hsum_f32_avx2(acc3);
        }
        for (; b + 2 <= batch_size; b += 2) {
            const BlockQ8_0* x0 = x_batch + static_cast<size_t>(b + 0) * nb;
            const BlockQ8_0* x1 = x_batch + static_cast<size_t>(b + 1) * nb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const float dw = _cvtsh_ss(row[i].d);
                const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[i].qs));
                const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_lo),
                                                    _mm_and_si128(pk, mask_lo));
                {
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qs));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu, xi), _mm256_maddubs_epi16(eights, xi));
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(x0[i].d)),
                                           _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16)), acc0);
                }
                {
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qs));
                    const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu, xi), _mm256_maddubs_epi16(eights, xi));
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(x1[i].d)),
                                           _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16)), acc1);
                }
            }
            y_batch[static_cast<size_t>(b + 0) * out_dim + r] = hsum_f32_avx2(acc0);
            y_batch[static_cast<size_t>(b + 1) * out_dim + r] = hsum_f32_avx2(acc1);
        }
        for (; b < batch_size; ++b) {
            y_batch[static_cast<size_t>(b) * out_dim + r] =
                vec_dot_q4_0_q8_0(row, x_batch + static_cast<size_t>(b) * nb, in_dim);
        }
    }
    });
#else
    ComputePool::global().parallel_for(out_dim, threads, [&](int r_begin, int r_end) noexcept {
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
    const int pairs = out_dim / 2;
    ComputePool::global().parallel_for(pairs, threads, [&](int p_begin, int p_end) noexcept {
        for (int p = p_begin; p < p_end; ++p) {
            const int r0 = p * 2;
            const BlockQ8_0* w0 = w + static_cast<size_t>(r0 + 0) * nb;
            const BlockQ8_0* w1 = w + static_cast<size_t>(r0 + 1) * nb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const float dx = _cvtsh_ss(x[i].d);
                const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs)));
                const __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs + 16)));
                {
                    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0[i].qs))), x0);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0[i].qs + 16))), x1);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w0[i].d) * dx), _mm256_cvtepi32_ps(_mm256_add_epi32(p0, p1)), acc0);
                }
                {
                    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1[i].qs))), x0);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1[i].qs + 16))), x1);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(w1[i].d) * dx), _mm256_cvtepi32_ps(_mm256_add_epi32(p0, p1)), acc1);
                }
            }
            y[r0 + 0] = hsum_f32_avx2(acc0);
            y[r0 + 1] = hsum_f32_avx2(acc1);
        }
    });
    for (int r = pairs * 2; r < out_dim; ++r) {
        y[r] = vec_dot_q8_0_q8_0(w + static_cast<size_t>(r) * nb, x, in_dim);
    }
#else
    ComputePool::global().parallel_for(out_dim, threads, [&](int r_begin, int r_end) noexcept {
        for (int r = r_begin; r < r_end; ++r) {
            const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
            y[r] = vec_dot_q8_0_q8_0(row, x, in_dim);
        }
    });
#endif
}

void matvec_f32(const float* w, const float* x, float* y, int out_dim, int in_dim,
                int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int threads = (out_dim >= 64) ? yvr_clamp_threads(num_threads) : 1;
    ComputePool::global().parallel_for(out_dim, threads, [&](int r_begin, int r_end) noexcept {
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

void softmax_inplace(float* x, int n) {
    if (!x || n <= 0) return;
    float max_val = -1e30f;
    int i = 0;
#if YAVER_HAVE_AVX2
    const __m256 neg_big = _mm256_set1_ps(-1e30f);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256 vmax = neg_big;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256i is_inf_nan = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
        const __m256 vf = _mm256_blendv_ps(v, neg_big, _mm256_castsi256_ps(is_inf_nan));
        vmax = _mm256_max_ps(vmax, vf);
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    max_val = _mm_cvtss_f32(m128);
#endif
    for (; i < n; ++i) {
        const float v = std::isfinite(x[i]) ? x[i] : -1e30f;
        if (v > max_val) max_val = v;
    }

    float sum = 0.0f;
    i = 0;
#if YAVER_HAVE_AVX2
    const __m256 v_max_b = _mm256_set1_ps(max_val);
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256i is_inf_nan = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
        const __m256 vf = _mm256_blendv_ps(v, neg_big, _mm256_castsi256_ps(is_inf_nan));
        const __m256 e = fast_exp_avx2(_mm256_sub_ps(vf, v_max_b));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum = hsum_f32_avx2(vsum);
#endif
    for (; i < n; ++i) {
        const float v = std::isfinite(x[i]) ? x[i] : -1e30f;
        const float e = std::exp(std::clamp(v - max_val, -88.0f, 88.0f));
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
