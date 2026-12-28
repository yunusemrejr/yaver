#pragma once

#include "model/yvr_format.hpp"

#include <cstdint>
#include <vector>

namespace yaver::quant {

inline constexpr int QK8_0 = 32;
inline constexpr int QK4_0 = 32;
inline constexpr int DEFAULT_MAX_THREADS = 6;

// Quantization / dequantization (n must be a multiple of 32)
void quantize_row_q8_0(const float* x, BlockQ8_0* y, int n);
void dequant_row_q8_0(const BlockQ8_0* x, float* y, int n);
void quantize_row_q4_0(const float* x, BlockQ4_0* y, int n);
void dequant_row_q4_0(const BlockQ4_0* x, float* y, int n);

// IEEE 754 binary16 (F16C-accelerated) vector helpers for F16 KV cache & attention
void f32_to_f16_avx2(const float* src, uint16_t* dst, int n);
void f16_to_f32_avx2(const uint16_t* src, float* dst, int n);
float vec_dot_f32_f16_avx2(const float* a, const uint16_t* b_f16, int n);
void axpy_f16_avx2(float* out, float scale, const uint16_t* v_f16, int n);

// Portable scalar references (used for fallback & unit verification)
void quantize_row_q8_0_scalar(const float* x, BlockQ8_0* y, int n);
void dequant_row_q8_0_scalar(const BlockQ8_0* x, float* y, int n);
float vec_dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int n);
float vec_dot_q8_0_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int n);

// AVX2+FMA+F16C dot products (automatically fall back to scalar when __AVX2__ is not defined)
float vec_dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, int n);
float vec_dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, int n);
float vec_dot_q8_0_f32_prefix(const BlockQ8_0* b_blocks, const float* x_f32, int active_cols) noexcept;

// Dense F32 & INT8 SIMD helpers
float vec_dot_f32_avx2(const float* a, const float* b, int n);
float cosine_similarity_avx2(const float* a, const float* b, int n);
int32_t vec_dot_i8_avx2(const int8_t* a, const int8_t* b, int n);

// Matrix-vector and batched matrix-matrix products (ComputePool parallel over output rows)
void matvec_q4_0(const BlockQ4_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads = DEFAULT_MAX_THREADS);
// Fused Q+K+V single-dispatch projection (cuts 3 thread barriers to 1 per layer)
void matvec_q4_0_qkv(const BlockQ4_0* wq, const BlockQ4_0* wk, const BlockQ4_0* wv,
                     const BlockQ8_0* x, float* q_out, float* k_out, float* v_out,
                     int q_dim, int kv_dim, int in_dim,
                     int num_threads = DEFAULT_MAX_THREADS);
// Fused Gate+Up (and optional inline SwiGLU) single-dispatch projection
void matvec_q4_0_gate_up(const BlockQ4_0* w_gate, const BlockQ4_0* w_up,
                         const BlockQ8_0* x, float* gate_out, float* up_out,
                         float* ffn_mid_out, bool fuse_silu,
                         int ffn_dim, int in_dim,
                         int num_threads = DEFAULT_MAX_THREADS);
void matvec_q4_0_batch(const BlockQ4_0* w, const BlockQ8_0* x_batch, float* y_batch,
                       int batch_size, int out_dim, int in_dim,
                       int num_threads = DEFAULT_MAX_THREADS);
void matvec_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, float* y, int out_dim, int in_dim,
                 int num_threads = DEFAULT_MAX_THREADS);
void matvec_q8_0_batch(const BlockQ8_0* w, const BlockQ8_0* x_batch, float* y_batch,
                       int batch_size, int out_dim, int in_dim,
                       int num_threads = DEFAULT_MAX_THREADS);
void matvec_f32(const float* w, const float* x, float* y, int out_dim, int in_dim,
                int num_threads = DEFAULT_MAX_THREADS);

// Precomputed RoPE cos/sin lookup table (eliminates per-token/per-head trig calls)
struct RopeTable {
    int max_pos = 0;
    int head_dim = 0;
    float rope_theta = 5000000.0f;
    std::vector<float> cos_tab; // [max_pos * (head_dim / 2)]
    std::vector<float> sin_tab; // [max_pos * (head_dim / 2)]

    void init(int max_pos_, int head_dim_, float rope_theta_);
    void clear() noexcept;
    bool valid() const noexcept {
        return max_pos > 0 && head_dim > 0 && (head_dim & 1) == 0 && !cos_tab.empty();
    }
};

// Transformer elementwise/attention kernels
void rmsnorm_avx2(const float* x, const float* weight, float* out, int n, float eps);
void silu_mul_avx2(const float* gate, const float* up, float* out, int n);
void rope_apply_inplace(float* vec, int num_heads, int head_dim, int pos, float rope_theta);
void rope_apply_cached(float* vec, int num_heads, int head_dim, int pos, const RopeTable& table);
void rope_apply_cached_pos(float* vec, int num_heads, int head_dim, int64_t pos, const RopeTable& table);
void softmax_inplace(float* x, int n);

} // namespace yaver::quant
