#pragma once

#include "model/yvr_format.hpp"

namespace yaver::quant {

inline constexpr int QK8_0 = 32;
inline constexpr int QK4_0 = 32;
inline constexpr int DEFAULT_MAX_THREADS = 6;

// Quantization / dequantization (n must be a multiple of 32)
void quantize_row_q8_0(const float* x, BlockQ8_0* y, int n);
void dequant_row_q8_0(const BlockQ8_0* x, float* y, int n);
void quantize_row_q4_0(const float* x, BlockQ4_0* y, int n);
void dequant_row_q4_0(const BlockQ4_0* x, float* y, int n);

// Portable scalar references (used for fallback & unit verification)
void quantize_row_q8_0_scalar(const float* x, BlockQ8_0* y, int n);
void dequant_row_q8_0_scalar(const BlockQ8_0* x, float* y, int n);
float vec_dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int n);
float vec_dot_q8_0_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int n);

// AVX2+FMA+F16C dot products (automatically fall back to scalar when __AVX2__ is not defined)
float vec_dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, int n);
float vec_dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, int n);

// Dense F32 SIMD helpers
float vec_dot_f32_avx2(const float* a, const float* b, int n);
float cosine_similarity_avx2(const float* a, const float* b, int n);

// Matrix-vector products (OpenMP parallel over output rows, bounded <= 6 threads by default)
void matvec_q4_0(const BlockQ4_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads = DEFAULT_MAX_THREADS);
void matvec_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads = DEFAULT_MAX_THREADS);
void matvec_f32(const float* w, const float* x, float* y, int out_dim, int in_dim,
                int num_threads = DEFAULT_MAX_THREADS);

// Transformer elementwise/attention kernels
void rmsnorm_avx2(const float* x, const float* weight, float* out, int n, float eps);
void silu_mul_avx2(const float* gate, const float* up, float* out, int n);
void rope_apply_inplace(float* vec, int num_heads, int head_dim, int pos, float rope_theta);
void softmax_inplace(float* x, int n);

} // namespace yaver::quant
