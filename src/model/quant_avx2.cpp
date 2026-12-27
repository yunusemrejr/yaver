#include "model/quant_avx2.hpp"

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

#if defined(_OPENMP)
#include <omp.h>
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
#endif

inline int8_t clamp_round_i8(float v, int lo, int hi) noexcept {
    int r = static_cast<int>(std::rint(v));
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

void matvec_q4_0(const BlockQ4_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int nb = in_dim / QK4_0;
    const int threads = yvr_clamp_threads(num_threads);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(threads) if (out_dim >= 64 && threads > 1)
#endif
    for (int r = 0; r < out_dim; ++r) {
        const BlockQ4_0* row = w + static_cast<size_t>(r) * nb;
        y[r] = vec_dot_q4_0_q8_0(row, x, in_dim);
    }
}

void matvec_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int nb = in_dim / QK8_0;
    const int threads = yvr_clamp_threads(num_threads);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(threads) if (out_dim >= 64 && threads > 1)
#endif
    for (int r = 0; r < out_dim; ++r) {
        const BlockQ8_0* row = w + static_cast<size_t>(r) * nb;
        y[r] = vec_dot_q8_0_q8_0(row, x, in_dim);
    }
}

void matvec_f32(const float* w, const float* x, float* y, int out_dim, int in_dim,
                int num_threads) {
    if (!w || !x || !y || out_dim <= 0 || in_dim <= 0) return;
    const int threads = yvr_clamp_threads(num_threads);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(threads) if (out_dim >= 64 && threads > 1)
#endif
    for (int r = 0; r < out_dim; ++r) {
        y[r] = vec_dot_f32_avx2(w + static_cast<size_t>(r) * in_dim, x, in_dim);
    }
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
    // Compiler auto-vectorizes or uses exact libm expf cleanly; clamp extreme inputs to avoid Inf/NaN.
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        float s = 0.0f;
        if (g >= 88.0f) {
            s = g;
        } else if (g <= -88.0f) {
            s = 0.0f;
        } else {
            s = g / (1.0f + std::exp(-g));
        }
        out[i] = s * up[i];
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

void softmax_inplace(float* x, int n) {
    if (!x || n <= 0) return;
    float max_val = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float e = std::exp(x[i] - max_val);
        x[i] = e;
        sum += e;
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(n));
    for (int i = 0; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

} // namespace yaver::quant
