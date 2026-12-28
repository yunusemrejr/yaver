#include "knowledge/knowledge_ml.hpp"
#include "model/yvr_format.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace yaver::knowledge {

namespace {

inline unsigned char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

inline bool is_token_char(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') ||
           c == '_' || c == '+' || c == '#';
}

inline float clamp_finite(float x, float lo, float hi, float fallback) noexcept {
    if (!std::isfinite(x)) return fallback;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

inline float fast_sigmoid(float x) noexcept {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline bool contains_any(std::string_view hay, const char* const* needles, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (hay.find(needles[i]) != std::string_view::npos) return true;
    }
    return false;
}

inline bool token_in_list(std::string_view tok, const char* const* words, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (tok == words[i]) return true;
    }
    return false;
}

inline float count_word_hits(const std::vector<std::string>& toks,
                             const char* const* words,
                             size_t n) noexcept {
    float hits = 0.0f;
    for (const auto& t : toks) {
        if (token_in_list(t, words, n)) hits += 1.0f;
    }
    return hits;
}

inline void to_lower_ascii_copy(std::string_view src, std::string& dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = static_cast<char>(ascii_lower(static_cast<unsigned char>(src[i])));
    }
}

} // namespace

uint32_t fnv1a_32(std::string_view s) noexcept {
    uint32_t h = 2166136261u;
    for (char ch : s) {
        h ^= static_cast<uint8_t>(ch);
        h *= 16777619u;
    }
    return h;
}

void tokenize_knowledge_text(std::string_view text, std::vector<std::string>& out_tokens) {
    out_tokens.clear();
    if (text.empty()) return;

    char buf[25];
    size_t len = 0;
    bool overflow = false;

    for (char raw : text) {
        const unsigned char c = ascii_lower(static_cast<unsigned char>(raw));
        if (is_token_char(c)) {
            if (!overflow) {
                if (len < 24) {
                    buf[len++] = static_cast<char>(c);
                } else {
                    overflow = true;
                }
            }
        } else {
            if (!overflow && len >= 2) {
                out_tokens.emplace_back(buf, len);
            }
            len = 0;
            overflow = false;
        }
    }
    if (!overflow && len >= 2) {
        out_tokens.emplace_back(buf, len);
    }
}

void extract_hashed_features(std::string_view text,
                             uint32_t hash_buckets,
                             std::vector<std::pair<uint32_t, float>>& out_feats) {
    out_feats.clear();
    if (hash_buckets == 0 || text.empty()) return;

    std::vector<std::string> tokens;
    tokenize_knowledge_text(text, tokens);
    if (tokens.empty()) return;

    std::unordered_map<uint32_t, float> acc;
    acc.reserve(tokens.size() * 2 + 4);

    char affix[6];
    for (const std::string& t : tokens) {
        acc[fnv1a_32(t) % hash_buckets] += 1.0f;
        if (t.size() >= 5) {
            affix[0] = 'p';
            affix[1] = ':';
            std::memcpy(affix + 2, t.data(), 4);
            acc[fnv1a_32(std::string_view(affix, 6)) % hash_buckets] += 0.35f;

            affix[0] = 's';
            affix[1] = ':';
            std::memcpy(affix + 2, t.data() + (t.size() - 4), 4);
            acc[fnv1a_32(std::string_view(affix, 6)) % hash_buckets] += 0.25f;
        }
    }

    out_feats.reserve(acc.size());
    double sq = 0.0;
    for (const auto& [bucket, raw_v] : acc) {
        if (raw_v <= 0.0f) continue;
        const float v = 1.0f + std::log(raw_v);
        if (!std::isfinite(v)) continue;
        out_feats.emplace_back(bucket, v);
        sq += static_cast<double>(v) * static_cast<double>(v);
    }
    if (out_feats.empty()) return;

    const float inv = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-8f);
    for (auto& [bucket, v] : out_feats) {
        (void)bucket;
        v *= inv;
    }
    std::sort(out_feats.begin(), out_feats.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
}

void KnowledgeSemanticEncoder::clear() noexcept {
    valid_ = false;
    hash_buckets_ = 0;
    sem_dim_ = 0;
    doc_count_ = 0;
    w_scale_ = 1.0f;
    y_scale_ = 1.0f;
    idf_.clear();
    w_q8_.clear();
    y_q8_.clear();
    doc_inv_norms_.clear();
}

bool KnowledgeSemanticEncoder::load_from_buffer(const uint8_t* data,
                                                size_t size,
                                                uint32_t hash_buckets,
                                                uint32_t sem_dim,
                                                uint32_t doc_count,
                                                float w_scale,
                                                float y_scale) {
    clear();
    if (!data || hash_buckets == 0 || sem_dim == 0 || doc_count == 0) return false;
    if (!std::isfinite(w_scale) || w_scale < 0.0f) return false;
    if (!std::isfinite(y_scale) || y_scale < 0.0f) return false;

    uint64_t idf_bytes = 0;
    uint64_t w_bytes = 0;
    uint64_t y_bytes = 0;
    uint64_t tmp = 0;
    uint64_t expected = 0;
    if (!yvr_checked_mul_u64(hash_buckets, 2u, idf_bytes)) return false;
    if (!yvr_checked_mul_u64(hash_buckets, sem_dim, w_bytes)) return false;
    if (!yvr_checked_mul_u64(doc_count, sem_dim, y_bytes)) return false;
    if (!yvr_checked_add_u64(idf_bytes, w_bytes, tmp)) return false;
    if (!yvr_checked_add_u64(tmp, y_bytes, expected)) return false;
    if (expected != static_cast<uint64_t>(size)) return false;

    std::vector<float> idf(hash_buckets);
    for (uint32_t i = 0; i < hash_buckets; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, data + static_cast<size_t>(i) * 2u, sizeof(h));
        const float f = yvr_f16_to_f32(h);
        if (!std::isfinite(f)) return false;
        idf[i] = f;
    }

    const uint8_t* w_ptr = data + static_cast<size_t>(idf_bytes);
    const uint8_t* y_ptr = w_ptr + static_cast<size_t>(w_bytes);

    std::vector<int8_t> w_q8(static_cast<size_t>(w_bytes));
    std::memcpy(w_q8.data(), w_ptr, static_cast<size_t>(w_bytes));

    std::vector<int8_t> y_q8(static_cast<size_t>(y_bytes));
    std::memcpy(y_q8.data(), y_ptr, static_cast<size_t>(y_bytes));

    std::vector<float> inv_norms(doc_count, 0.0f);
    for (uint32_t i = 0; i < doc_count; ++i) {
        const int8_t* row = y_q8.data() + static_cast<size_t>(i) * sem_dim;
        int64_t sq = 0;
        for (uint32_t d = 0; d < sem_dim; ++d) {
            const int32_t v = static_cast<int32_t>(row[d]);
            sq += static_cast<int64_t>(v) * static_cast<int64_t>(v);
        }
        if (sq > 0) {
            inv_norms[i] = 1.0f / std::sqrt(static_cast<float>(sq));
        }
    }

    idf_ = std::move(idf);
    w_q8_ = std::move(w_q8);
    y_q8_ = std::move(y_q8);
    doc_inv_norms_ = std::move(inv_norms);
    hash_buckets_ = hash_buckets;
    sem_dim_ = sem_dim;
    doc_count_ = doc_count;
    w_scale_ = w_scale;
    y_scale_ = y_scale;
    valid_ = true;
    return true;
}

bool KnowledgeSemanticEncoder::encode_query(std::string_view text, std::vector<float>& out_unit) const {
    if (!valid_ || sem_dim_ == 0) {
        out_unit.clear();
        return false;
    }

    std::vector<std::pair<uint32_t, float>> feats;
    extract_hashed_features(text, hash_buckets_, feats);
    if (feats.empty()) {
        out_unit.assign(sem_dim_, 0.0f);
        return false;
    }

    double sp_sq = 0.0;
    for (auto& [b, w] : feats) {
        w *= idf_[b];
        sp_sq += static_cast<double>(w) * static_cast<double>(w);
    }
    if (sp_sq <= 1e-12) {
        out_unit.assign(sem_dim_, 0.0f);
        return false;
    }
    const float sp_inv = 1.0f / std::sqrt(static_cast<float>(sp_sq) + 1e-8f);
    for (auto& [b, w] : feats) {
        (void)b;
        w *= sp_inv;
    }

    out_unit.assign(sem_dim_, 0.0f);
    for (const auto& [b, w] : feats) {
        const int8_t* row = w_q8_.data() + static_cast<size_t>(b) * sem_dim_;
        for (uint32_t d = 0; d < sem_dim_; ++d) {
            out_unit[d] += w * static_cast<float>(row[d]);
        }
    }

    double sq = 0.0;
    for (uint32_t d = 0; d < sem_dim_; ++d) {
        sq += static_cast<double>(out_unit[d]) * static_cast<double>(out_unit[d]);
    }
    if (sq <= 1e-12 || !std::isfinite(sq)) {
        out_unit.assign(sem_dim_, 0.0f);
        return false;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq));
    for (uint32_t d = 0; d < sem_dim_; ++d) {
        out_unit[d] *= inv;
    }
    return true;
}

void KnowledgeSemanticEncoder::quantize_query_i8(const float* unit_vec,
                                                 int dim,
                                                 int8_t* out_i8,
                                                 float& out_scale) noexcept {
    out_scale = 0.0f;
    if (!unit_vec || !out_i8 || dim <= 0) return;

    float amax = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float v = std::isfinite(unit_vec[i]) ? std::fabs(unit_vec[i]) : 0.0f;
        if (v > amax) amax = v;
    }
    if (amax <= 1e-12f) {
        std::memset(out_i8, 0, static_cast<size_t>(dim));
        return;
    }

    out_scale = amax / 127.0f;
    const float inv_scale = 127.0f / amax;
    for (int i = 0; i < dim; ++i) {
        const float v = std::isfinite(unit_vec[i]) ? unit_vec[i] : 0.0f;
        const long q = std::lround(v * inv_scale);
        const long clamped = (q < -127L) ? -127L : ((q > 127L) ? 127L : q);
        out_i8[i] = static_cast<int8_t>(clamped);
    }
}

int32_t KnowledgeSemanticEncoder::dot_i8_i8_scalar(const int8_t* a, const int8_t* b, int n) noexcept {
    int32_t acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return acc;
}

int32_t KnowledgeSemanticEncoder::dot_i8_i8_avx2(const int8_t* a, const int8_t* b, int n) noexcept {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i va = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i vb = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    const __m128i lo = _mm256_castsi256_si128(acc);
    const __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t total = _mm_cvtsi128_si32(s);
    for (; i < n; ++i) {
        total += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return total;
#else
    return dot_i8_i8_scalar(a, b, n);
#endif
}

void KnowledgeSemanticEncoder::score_all_docs(const float* query_unit, std::vector<float>& out_scores) const {
    if (!valid_ || !query_unit || sem_dim_ == 0 || doc_count_ == 0) {
        out_scores.clear();
        return;
    }

    int8_t stack_q[256];
    std::vector<int8_t> heap_q;
    int8_t* q_i8 = stack_q;
    if (sem_dim_ > 256u) {
        heap_q.resize(sem_dim_);
        q_i8 = heap_q.data();
    }

    float q_scale = 0.0f;
    quantize_query_i8(query_unit, static_cast<int>(sem_dim_), q_i8, q_scale);

    out_scores.assign(doc_count_, 0.0f);
    if (q_scale <= 0.0f) return;

    int64_t q_sq = 0;
    for (uint32_t d = 0; d < sem_dim_; ++d) {
        const int32_t v = static_cast<int32_t>(q_i8[d]);
        q_sq += static_cast<int64_t>(v) * static_cast<int64_t>(v);
    }
    if (q_sq <= 0) return;
    const float q_inv_norm = 1.0f / std::sqrt(static_cast<float>(q_sq));
    const int dim = static_cast<int>(sem_dim_);

    for (uint32_t i = 0; i < doc_count_; ++i) {
        const float d_inv = doc_inv_norms_[i];
        if (d_inv <= 0.0f) continue;
        const int8_t* row = y_q8_.data() + static_cast<size_t>(i) * sem_dim_;
        const int32_t dot = dot_i8_i8_avx2(q_i8, row, dim);
        const float cos = static_cast<float>(dot) * q_inv_norm * d_inv;
        out_scores[i] = clamp_finite(cos, -1.0f, 1.0f, 0.0f);
    }
}

void KnowledgeSemanticEncoder::score_all_docs_scalar(const float* query_unit, std::vector<float>& out_scores) const {
    if (!valid_ || !query_unit || sem_dim_ == 0 || doc_count_ == 0) {
        out_scores.clear();
        return;
    }

    int8_t stack_q[256];
    std::vector<int8_t> heap_q;
    int8_t* q_i8 = stack_q;
    if (sem_dim_ > 256u) {
        heap_q.resize(sem_dim_);
        q_i8 = heap_q.data();
    }

    float q_scale = 0.0f;
    quantize_query_i8(query_unit, static_cast<int>(sem_dim_), q_i8, q_scale);

    out_scores.assign(doc_count_, 0.0f);
    if (q_scale <= 0.0f) return;

    int64_t q_sq = 0;
    for (uint32_t d = 0; d < sem_dim_; ++d) {
        const int32_t v = static_cast<int32_t>(q_i8[d]);
        q_sq += static_cast<int64_t>(v) * static_cast<int64_t>(v);
    }
    if (q_sq <= 0) return;
    const float q_inv_norm = 1.0f / std::sqrt(static_cast<float>(q_sq));
    const int dim = static_cast<int>(sem_dim_);

    for (uint32_t i = 0; i < doc_count_; ++i) {
        const float d_inv = doc_inv_norms_[i];
        if (d_inv <= 0.0f) continue;
        const int8_t* row = y_q8_.data() + static_cast<size_t>(i) * sem_dim_;
        const int32_t dot = dot_i8_i8_scalar(q_i8, row, dim);
        const float cos = static_cast<float>(dot) * q_inv_norm * d_inv;
        out_scores[i] = clamp_finite(cos, -1.0f, 1.0f, 0.0f);
    }
}

float KnowledgeSemanticEncoder::score_doc(const float* query_unit, uint32_t doc_idx) const noexcept {
    if (!valid_ || !query_unit || doc_idx >= doc_count_ || sem_dim_ == 0) return 0.0f;
    const float d_inv = doc_inv_norms_[doc_idx];
    if (d_inv <= 0.0f) return 0.0f;

    int8_t stack_q[256];
    std::vector<int8_t> heap_q;
    int8_t* q_i8 = stack_q;
    if (sem_dim_ > 256u) {
        heap_q.resize(sem_dim_);
        q_i8 = heap_q.data();
    }

    float q_scale = 0.0f;
    quantize_query_i8(query_unit, static_cast<int>(sem_dim_), q_i8, q_scale);
    if (q_scale <= 0.0f) return 0.0f;

    int64_t q_sq = 0;
    for (uint32_t d = 0; d < sem_dim_; ++d) {
        const int32_t v = static_cast<int32_t>(q_i8[d]);
        q_sq += static_cast<int64_t>(v) * static_cast<int64_t>(v);
    }
    if (q_sq <= 0) return 0.0f;
    const float q_inv_norm = 1.0f / std::sqrt(static_cast<float>(q_sq));
    const int8_t* row = y_q8_.data() + static_cast<size_t>(doc_idx) * sem_dim_;
    const int32_t dot = dot_i8_i8_avx2(q_i8, row, static_cast<int>(sem_dim_));
    return clamp_finite(static_cast<float>(dot) * q_inv_norm * d_inv, -1.0f, 1.0f, 0.0f);
}

// --- KnowledgeRerankerMLP ---

KnowledgeRerankerMLP::KnowledgeRerankerMLP() {
    init_priors(w_);
    healthy_snapshot_ = w_;
}

void KnowledgeRerankerMLP::init_priors(Weights& w) noexcept {
    w.linear_w = {
        1.35f, // [0] bm25_norm
        1.65f, // [1] semantic_cos
        0.95f, // [2] title_exact
        0.55f, // [3] tag_overlap
        0.02f, // [4] src_wiki
        0.08f, // [5] src_skill
        0.05f, // [6] src_component
        0.06f, // [7] src_template
        0.05f, // [8] len_norm
        0.35f, // [9] quality_prior
        0.55f, // [10] template_affinity
        0.45f, // [11] intent_alignment
    };
    w.linear_b = -1.35f;

    // Small deterministic symmetry-breaking MLP initialization around the analytical linear head.
    uint32_t rng = 0x59415645u; // "YAVE"
    auto next_sym = [&rng]() noexcept -> float {
        rng = rng * 1664525u + 1013904223u;
        const float u = static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
        return (u * 2.0f - 1.0f);
    };
    for (size_t i = 0; i < kHidden * kIn; ++i) {
        w.w1[i] = next_sym() * 0.04f;
    }
    w.b1.fill(0.0f);
    for (size_t h = 0; h < kHidden; ++h) {
        w.w2[h] = next_sym() * 0.04f;
    }
    w.b2 = 0.0f;
}

bool KnowledgeRerankerMLP::weights_healthy(const Weights& w) noexcept {
    auto ok = [](float v) noexcept { return std::isfinite(v) && std::fabs(v) <= 20.0f; };
    if (!ok(w.linear_b) || !ok(w.b2)) return false;
    for (float v : w.linear_w) if (!ok(v)) return false;
    for (float v : w.w1) if (!ok(v)) return false;
    for (float v : w.b1) if (!ok(v)) return false;
    for (float v : w.w2) if (!ok(v)) return false;
    return true;
}

void KnowledgeRerankerMLP::reset_to_priors() {
    std::lock_guard<std::mutex> lk(mu_);
    init_priors(w_);
    healthy_snapshot_ = w_;
    updates_ = 0;
}

float KnowledgeRerankerMLP::score(const RerankFeatures& f,
                                  const std::array<float, 8>* evolved_scales) const noexcept {
    std::array<float, kIn> x = f.to_array();
    for (size_t i = 0; i < kIn; ++i) {
        x[i] = clamp_finite(x[i], -10.0f, 10.0f, 0.0f);
    }
    if (evolved_scales) {
        // Scale only continuous matching features [0..3] (bm25, semantic, title, tag).
        // One-hot source flags [4..7] stay binary so class-prior balance is not distorted.
        for (size_t i = 0; i < 4; ++i) {
            x[i] *= clamp_finite((*evolved_scales)[i], 0.5f, 1.8f, 1.0f);
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    float logit = w_.linear_b;
    for (size_t i = 0; i < kIn; ++i) {
        logit += w_.linear_w[i] * x[i];
    }

    float mlp = w_.b2;
    for (size_t h = 0; h < kHidden; ++h) {
        float z = w_.b1[h];
        const size_t base = h * kIn;
        for (size_t i = 0; i < kIn; ++i) {
            z += w_.w1[base + i] * x[i];
        }
        const float sig = fast_sigmoid(z);
        const float act = z * sig;
        mlp += w_.w2[h] * act;
    }

    logit += mlp;
    if (!std::isfinite(logit)) return 0.5f;
    return fast_sigmoid(logit);
}

void KnowledgeRerankerMLP::update_feedback(const RerankFeatures& f,
                                           float target_reward,
                                           float lr,
                                           const std::array<float, 8>* evolved_scales) {
    if (!std::isfinite(target_reward) || !std::isfinite(lr) || lr <= 0.0f) return;
    const float target = std::clamp(target_reward, 0.0f, 1.0f);
    const float eff_lr = std::clamp(lr, 1e-5f, 0.25f);
    constexpr float kDecay = 1e-4f;

    std::array<float, kIn> x = f.to_array();
    for (size_t i = 0; i < kIn; ++i) {
        x[i] = clamp_finite(x[i], -10.0f, 10.0f, 0.0f);
    }
    // Apply the exact same continuous feature scaling used at serve time (eliminates train/serve skew).
    if (evolved_scales) {
        for (size_t i = 0; i < 4; ++i) {
            x[i] *= clamp_finite((*evolved_scales)[i], 0.5f, 1.8f, 1.0f);
        }
    }

    std::lock_guard<std::mutex> lk(mu_);

    // Forward pass
    float logit = w_.linear_b;
    for (size_t i = 0; i < kIn; ++i) {
        logit += w_.linear_w[i] * x[i];
    }

    std::array<float, kHidden> z{};
    std::array<float, kHidden> sig{};
    std::array<float, kHidden> act{};
    float mlp = w_.b2;
    for (size_t h = 0; h < kHidden; ++h) {
        float zh = w_.b1[h];
        const size_t base = h * kIn;
        for (size_t i = 0; i < kIn; ++i) {
            zh += w_.w1[base + i] * x[i];
        }
        const float s = fast_sigmoid(zh);
        const float a = zh * s;
        z[h] = zh;
        sig[h] = s;
        act[h] = a;
        mlp += w_.w2[h] * a;
    }

    logit += mlp;
    const float pred = std::isfinite(logit) ? fast_sigmoid(logit) : 0.5f;
    const float err = std::clamp(pred - target, -1.0f, 1.0f);

    // Snapshot old w2 before updating so hidden-layer backprop uses consistent weights.
    const std::array<float, kHidden> old_w2 = w_.w2;

    for (size_t i = 0; i < kIn; ++i) {
        const float g = std::clamp(err * x[i], -1.0f, 1.0f);
        w_.linear_w[i] -= eff_lr * (g + kDecay * w_.linear_w[i]);
    }
    w_.linear_b -= eff_lr * (err + kDecay * w_.linear_b);

    for (size_t h = 0; h < kHidden; ++h) {
        const float g_w2 = std::clamp(err * act[h], -1.0f, 1.0f);
        w_.w2[h] -= eff_lr * (g_w2 + kDecay * w_.w2[h]);
    }
    w_.b2 -= eff_lr * (err + kDecay * w_.b2);

    for (size_t h = 0; h < kHidden; ++h) {
        const float d_silu = sig[h] + z[h] * sig[h] * (1.0f - sig[h]);
        const float dz = std::clamp(err * old_w2[h] * d_silu, -1.0f, 1.0f);
        const size_t base = h * kIn;
        for (size_t i = 0; i < kIn; ++i) {
            const float g = std::clamp(dz * x[i], -1.0f, 1.0f);
            w_.w1[base + i] -= eff_lr * (g + kDecay * w_.w1[base + i]);
        }
        w_.b1[h] -= eff_lr * (dz + kDecay * w_.b1[h]);
    }

    if (!weights_healthy(w_)) {
        if (weights_healthy(healthy_snapshot_)) {
            w_ = healthy_snapshot_;
        } else {
            init_priors(w_);
            healthy_snapshot_ = w_;
        }
        ++heals_;
    }
    ++updates_;
}

bool KnowledgeRerankerMLP::health_check_and_heal() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (weights_healthy(w_)) return false;
    if (weights_healthy(healthy_snapshot_)) {
        w_ = healthy_snapshot_;
    } else {
        init_priors(w_);
        healthy_snapshot_ = w_;
    }
    ++heals_;
    return true;
}

void KnowledgeRerankerMLP::commit_healthy_snapshot() {
    std::lock_guard<std::mutex> lk(mu_);
    if (weights_healthy(w_)) {
        healthy_snapshot_ = w_;
    }
}

uint64_t KnowledgeRerankerMLP::updates() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return updates_;
}

uint64_t KnowledgeRerankerMLP::heals() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return heals_;
}

json::Value KnowledgeRerankerMLP::to_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    json::Value obj = json::Value::make_object();
    obj["version"] = 1;
    obj["updates"] = static_cast<unsigned long long>(updates_);
    obj["heals"] = static_cast<unsigned long long>(heals_);
    obj["linear_b"] = static_cast<double>(w_.linear_b);
    obj["b2"] = static_cast<double>(w_.b2);

    auto pack = [](const auto& arr) {
        json::Value a = json::Value::make_array();
        a.as_array_mut().reserve(arr.size());
        for (float v : arr) a.push_back(static_cast<double>(v));
        return a;
    };
    obj["linear_w"] = pack(w_.linear_w);
    obj["w1"] = pack(w_.w1);
    obj["b1"] = pack(w_.b1);
    obj["w2"] = pack(w_.w2);
    return obj;
}

bool KnowledgeRerankerMLP::from_json(const json::Value& v) {
    if (!v.is_object()) return false;
    auto unpack = [](const json::Value& arr, auto& dst) -> bool {
        if (!arr.is_array() || arr.as_array().size() != dst.size()) return false;
        const auto& src = arr.as_array();
        for (size_t i = 0; i < dst.size(); ++i) {
            if (!src[i].is_number()) return false;
            const double d = src[i].as_number();
            if (!std::isfinite(d)) return false;
            dst[i] = static_cast<float>(d);
        }
        return true;
    };

    Weights cand{};
    if (!v.at("linear_b").is_number() || !v.at("b2").is_number()) return false;
    cand.linear_b = static_cast<float>(v.at("linear_b").as_number());
    cand.b2 = static_cast<float>(v.at("b2").as_number());
    if (!unpack(v.at("linear_w"), cand.linear_w)) return false;
    if (!unpack(v.at("w1"), cand.w1)) return false;
    if (!unpack(v.at("b1"), cand.b1)) return false;
    if (!unpack(v.at("w2"), cand.w2)) return false;
    if (!weights_healthy(cand)) return false;

    std::lock_guard<std::mutex> lk(mu_);
    w_ = cand;
    healthy_snapshot_ = cand;
    updates_ = static_cast<uint64_t>(std::max<int64_t>(0, v.get_int("updates", 0)));
    heals_ = static_cast<uint64_t>(std::max<int64_t>(0, v.get_int("heals", 0)));
    return true;
}

// --- QueryIntentRouter ---

IntentRouteResult QueryIntentRouter::route(std::string_view query,
                                           const KnowledgeSemanticEncoder* enc,
                                           const std::array<float, 4>* bg_source_priors) {
    IntentRouteResult r{};
    if (query.empty()) return r;

    std::string lower;
    to_lower_ascii_copy(query, lower);
    std::vector<std::string> toks;
    tokenize_knowledge_text(lower, toks);

    if (bg_source_priors) {
        for (size_t i = 0; i < 4; ++i) {
            r.source_weights[i] = clamp_finite((*bg_source_priors)[i], 0.5f, 1.8f, 1.0f);
        }
    }

    static constexpr const char* kGreetings[] = {
        "hi", "hello", "hey", "yo", "sup", "thanks", "thank", "thx", "ok", "okay",
        "yes", "no", "nope", "yep", "bye", "goodbye", "merhaba", "selam", "sagol"
    };
    bool is_pure_greeting = !toks.empty() && toks.size() <= 3;
    if (is_pure_greeting) {
        for (const auto& t : toks) {
            if (!token_in_list(t, kGreetings, std::size(kGreetings))) {
                is_pure_greeting = false;
                break;
            }
        }
    }
    // Output-format instructions often match unrelated articles. Only skip
    // retrieval for a self-contained calculation with no other subject.
    const auto arithmetic_only = [](std::string_view text) {
        static constexpr const char* words[] = {
            "what", "is", "calculate", "compute", "evaluate", "how", "much", "equals",
            "plus", "minus", "times", "multiplied", "divided", "by", "and", "add",
            "please", "give", "me", "the", "answer", "result", "with", "a", "as",
            "in", "just", "only", "single", "digit", "digits", "number", "no", "explanation"
        };
        unsigned numbers = 0;
        bool operation = false;
        while (!text.empty()) {
            if (text.front() >= '0' && text.front() <= '9') {
                ++numbers;
                const auto end = text.find_first_not_of("0123456789.");
                if (end == text.npos) break;
                text.remove_prefix(end);
            } else if (text.front() >= 'a' && text.front() <= 'z') {
                const auto end = text.find_first_not_of("abcdefghijklmnopqrstuvwxyz");
                const auto word = text.substr(0, end);
                if (std::find(std::begin(words), std::end(words), word) == std::end(words)) return false;
                operation |= word == "plus" || word == "minus" || word == "times" ||
                             word == "multiplied" || word == "divided" || word == "add";
                if (end == text.npos) break;
                text.remove_prefix(end);
            } else {
                if (std::string_view("+-*/%").find(text.front()) != text.npos) operation = true;
                else if (std::string_view(" \t\n\r.,?!:()=").find(text.front()) == text.npos) return false;
                text.remove_prefix(1);
            }
        }
        return operation && numbers >= 2;
    };
    if (is_pure_greeting || (lower.find_first_of("0123456789") != lower.npos && arithmetic_only(lower))) {
        r.knowledge_conf = 0.05f;
        r.needs_knowledge = false;
        return r;
    }

    static constexpr const char* kPopupWords[] = {
        "popup", "calculator", "calc", "converter", "timer", "stopwatch", "pomodoro",
        "dashboard", "widget", "interactive", "chart", "graph", "visualizer", "modal",
        "kanban", "checklist", "editor", "regex", "picker", "palette", "gradient",
        "clock", "calendar", "metronome", "playground", "planner", "tracker",
        "viewer", "formatter", "diff", "ui", "html", "form", "board", "notes",
        "counter", "slider", "preview", "sandbox", "app", "microtool",
        "highlighter", "highlighting", "highlight", "uppercase", "capital",
        "analyzer", "inspector", "tester", "diagram", "sketch", "canvas", "plot"
    };
    static constexpr const char* kPopupPhrases[] = {
        "open a", "show me a", "build a", "make a", "render a", "pop up", "pop-up",
        "write and open", "quick tool", "small tool", "mini tool", "small quick tool",
        "open tool", "open html", "open it in a popup", "in a popup",
        "highlight capital", "highlighting capital", "capital letters",
        "color picker", "unit converter", "json formatter", "markdown viewer",
        "code playground", "timer app", "todo list", "to-do"
    };
    static constexpr const char* kSavePhrases[] = {
        "save to", "save it", "save as", "save file", "write to", "export to",
        "create file", "download", "persist to", "to disk", "into a file",
        ".html", ".py", ".cpp", ".hpp", ".md", ".json", ".csv", ".txt", ".js", ".css"
    };
    static constexpr const char* kFollowupPhrases[] = {
        "make it", "change color", "change the", "update the", "switch to", "add a",
        "add button", "remove the", "bigger", "smaller", "darker", "lighter", "wider",
        "taller", "more neon", "tweak", "adjust", "rename", "font size", "dark mode",
        "light mode", "color to", "turn it", "fix the", "also add"
    };

    static constexpr const char* kWikiWords[] = {
        "what", "why", "who", "when", "where", "history", "explain", "define",
        "definition", "theory", "science", "physics", "math", "biology", "chemistry",
        "geography", "law", "medicine", "wiki", "wikipedia", "overview", "concept",
        "algorithm", "complexity", "origin", "meaning", "difference", "compare",
        "causes", "effects", "facts", "quantum", "gravity", "entropy", "calculus"
    };
    static constexpr const char* kSkillWords[] = {
        "how", "guide", "workflow", "steps", "checklist", "debug", "refactor",
        "review", "deploy", "security", "audit", "best", "practice", "practices",
        "skill", "playbook", "strategy", "architecture", "test", "verify", "optimize",
        "linux", "git", "docker", "c++", "cpp", "python", "rust", "bash", "shell",
        "cmake", "gdb", "perf", "memory", "simd", "avx2", "concurrency", "sqlite"
    };
    static constexpr const char* kCompWords[] = {
        "component", "button", "card", "navbar", "sidebar", "modal", "dialog",
        "accordion", "tabs", "dropdown", "tooltip", "slider", "input", "badge",
        "alert", "toast", "css", "tailwind", "animation", "layout", "grid",
        "flexbox", "icon", "svg", "shader", "glassmorphism", "gradient", "hover"
    };
    static constexpr const char* kTplWords[] = {
        "template", "boilerplate", "starter", "scaffold", "dashboard", "landing",
        "portfolio", "calculator", "timer", "kanban", "editor", "viewer", "widget",
        "html", "popup", "tool", "form", "table", "chart", "tracker", "planner"
    };

    static constexpr const char* kToolWords[] = {
        "search", "find", "lookup", "read", "write", "run", "execute", "build",
        "compile", "open", "show", "list", "inspect", "fetch", "popup", "save", "file"
    };
    static constexpr const char* kCodeWords[] = {
        "code", "cpp", "c++", "hpp", "python", "py", "rust", "js", "ts", "html", "css",
        "sql", "bash", "sh", "regex", "json", "api", "function", "class", "struct",
        "bug", "error", "compile", "linker", "segfault", "refactor", "test", "unit",
        "algorithm", "simd", "avx2", "vector", "thread", "mutex", "mmap"
    };
    static constexpr const char* kMultiWords[] = {
        "turkish", "turkce", "ceviri", "translate", "translation", "spanish", "french",
        "german", "arabic", "japanese", "korean", "chinese", "merhaba", "nasil", "nedir",
        "bonjour", "hola", "danke", "multilingual", "language", "bilingual"
    };
    static constexpr const char* kVerifyWords[] = {
        "verify", "verification", "test", "check", "audit", "proof", "security",
        "validate", "review", "parity", "benchmark", "assert", "invariant", "safe",
        "sanitize", "bounds", "overflow", "crc", "checksum", "regression"
    };

    static constexpr const char* kPopupActionWords[] = {
        "open", "launch", "popup", "render", "build", "create", "make", "write",
        "show", "tool", "microtool", "generate", "give"
    };
    const float popup_hits = count_word_hits(toks, kPopupWords, std::size(kPopupWords));
    const bool popup_phrase = contains_any(lower, kPopupPhrases, std::size(kPopupPhrases));
    const bool has_popup_action =
        popup_phrase || count_word_hits(toks, kPopupActionWords, std::size(kPopupActionWords)) >= 1.0f;
    const bool purely_explanatory =
        !has_popup_action &&
        (lower.rfind("what is ", 0) == 0 || lower.rfind("what are ", 0) == 0 ||
         lower.rfind("explain ", 0) == 0 || lower.rfind("how does ", 0) == 0 ||
         lower.rfind("why does ", 0) == 0 || lower.rfind("define ", 0) == 0);

    r.popup_conf = std::clamp(popup_hits * 0.32f + (popup_phrase ? 0.30f : 0.0f), 0.0f, 1.0f);
    if (purely_explanatory) {
        r.popup_conf *= 0.30f;
    }
    r.wants_popup_tool = !purely_explanatory &&
                         ((r.popup_conf >= 0.45f && has_popup_action) ||
                          (popup_hits >= 1.0f && popup_phrase));

    r.wants_file_save = contains_any(lower, kSavePhrases, std::size(kSavePhrases));
    if (r.wants_file_save && popup_hits < 1.0f) {
        r.wants_popup_tool = false;
    }

    const bool followup_phrase = contains_any(lower, kFollowupPhrases, std::size(kFollowupPhrases));
    r.is_followup_tweak = followup_phrase && (toks.size() <= 14);

    const float wiki_h = count_word_hits(toks, kWikiWords, std::size(kWikiWords));
    const float skill_h = count_word_hits(toks, kSkillWords, std::size(kSkillWords));
    const float comp_h = count_word_hits(toks, kCompWords, std::size(kCompWords));
    const float tpl_h = count_word_hits(toks, kTplWords, std::size(kTplWords));

    r.source_weights[0] *= (1.0f + std::min(wiki_h * 0.28f, 0.9f));
    r.source_weights[1] *= (1.0f + std::min(skill_h * 0.26f, 0.9f));
    r.source_weights[2] *= (1.0f + std::min(comp_h * 0.30f, 1.0f));
    r.source_weights[3] *= (1.0f + std::min(tpl_h * 0.32f + (r.wants_popup_tool ? 0.45f : 0.0f), 1.2f));

    for (float& w : r.source_weights) {
        w = clamp_finite(w, 0.5f, 2.5f, 1.0f);
    }

    // Choose preferred source only when one source stands out clearly.
    int best_idx = 0;
    float best_w = r.source_weights[0];
    float second_w = 0.0f;
    for (int i = 1; i < 4; ++i) {
        if (r.source_weights[i] > best_w) {
            second_w = best_w;
            best_w = r.source_weights[i];
            best_idx = i;
        } else if (r.source_weights[i] > second_w) {
            second_w = r.source_weights[i];
        }
    }
    if (best_w >= 1.25f && best_w >= second_w * 1.12f) {
        r.preferred_source = best_idx;
    }

    // Knowledge lookup confidence
    const float total_domain_hits = wiki_h + skill_h + comp_h + tpl_h;
    float kconf = 0.0f;
    kconf += std::min(total_domain_hits * 0.22f, 0.72f);
    if (lower.find('?') != std::string::npos) kconf += 0.16f;
    if (toks.size() >= 4) kconf += 0.12f;
    if (toks.size() >= 8) kconf += 0.10f;
    if (r.wants_popup_tool) kconf = std::max(kconf, 0.75f);
    if (r.is_followup_tweak && total_domain_hits < 1.0f) kconf *= 0.6f;

    if (enc && enc->valid() && kconf >= 0.25f && kconf <= 0.60f && toks.size() >= 2) {
        kconf += 0.08f;
    }
    r.knowledge_conf = std::clamp(kconf, 0.0f, 1.0f);
    r.needs_knowledge = (r.knowledge_conf >= 0.42f) || r.wants_popup_tool;

    // Complexity estimate [0..1]
    float cplx = std::min(static_cast<float>(toks.size()) / 24.0f, 0.55f);
    if (query.find('\n') != std::string_view::npos) cplx += 0.15f;
    if (query.find("```") != std::string_view::npos) cplx += 0.20f;
    if (contains_any(lower, (const char* const[]){"compare", "architecture", "optimize", "implement", "design", "tradeoff", "proof", "debug"}, 8)) {
        cplx += 0.18f;
    }
    if (query.find(',') != std::string_view::npos || query.find(';') != std::string_view::npos) {
        cplx += 0.07f;
    }
    r.complexity_score = std::clamp(cplx, 0.0f, 1.0f);

    // LoRA affinity boosts: [tools, code, multilingual, verify]
    const float tool_h = count_word_hits(toks, kToolWords, std::size(kToolWords));
    const float code_h = count_word_hits(toks, kCodeWords, std::size(kCodeWords));
    const float multi_h = count_word_hits(toks, kMultiWords, std::size(kMultiWords));
    const float ver_h = count_word_hits(toks, kVerifyWords, std::size(kVerifyWords));

    bool has_non_ascii = false;
    for (unsigned char c : query) {
        if (c >= 0x80u) {
            has_non_ascii = true;
            break;
        }
    }
    const bool has_code_sym = (query.find("::") != std::string_view::npos) ||
                              (query.find("->") != std::string_view::npos) ||
                              (query.find('{') != std::string_view::npos) ||
                              (query.find("()") != std::string_view::npos);

    r.lora_boost[0] = std::clamp(tool_h * 0.18f + (r.wants_popup_tool ? 0.28f : 0.0f) + (r.wants_file_save ? 0.22f : 0.0f), 0.0f, 1.0f);
    r.lora_boost[1] = std::clamp(code_h * 0.20f + (has_code_sym ? 0.25f : 0.0f), 0.0f, 1.0f);
    r.lora_boost[2] = std::clamp(multi_h * 0.28f + (has_non_ascii ? 0.35f : 0.0f), 0.0f, 1.0f);
    r.lora_boost[3] = std::clamp(ver_h * 0.24f, 0.0f, 1.0f);

    return r;
}

} // namespace yaver::knowledge
