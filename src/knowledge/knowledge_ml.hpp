#pragma once

#include "tools/mini_json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace yaver::knowledge {

// Deterministic FNV-1a 32-bit hash shared bit-for-bit with tools/build_library04k.py.
uint32_t fnv1a_32(std::string_view s) noexcept;

// ASCII-fast tokenizer (lowercased [a-z0-9_+#], len 2..24) shared with Python builder.
void tokenize_knowledge_text(std::string_view text, std::vector<std::string>& out_tokens);

// Hashed sparse TF-IDF feature vector (words + 4-char morphological prefix/suffix affixes).
void extract_hashed_features(std::string_view text,
                             uint32_t hash_buckets,
                             std::vector<std::pair<uint32_t, float>>& out_feats);

// Distilled offline semantic encoder (trained via SVD + Dual Ridge from pplx-embed-v1-4b 1024d fp16).
// Uses INT8 AVX2 dot products for sub-millisecond full-corpus semantic scoring (<1 MB compressed).
class KnowledgeSemanticEncoder {
public:
    bool load_from_buffer(const uint8_t* data,
                          size_t size,
                          uint32_t hash_buckets,
                          uint32_t sem_dim,
                          uint32_t doc_count,
                          float w_scale,
                          float y_scale);
    void clear() noexcept;

    bool valid() const noexcept { return valid_; }
    uint32_t hash_buckets() const noexcept { return hash_buckets_; }
    uint32_t sem_dim() const noexcept { return sem_dim_; }
    uint32_t doc_count() const noexcept { return doc_count_; }

    // Encodes query into L2-normalized dense vector of length sem_dim().
    bool encode_query(std::string_view text, std::vector<float>& out_unit) const;

    // Quantizes an L2-normalized float query vector to INT8 + returns its scale.
    static void quantize_query_i8(const float* unit_vec, int dim, int8_t* out_i8, float& out_scale) noexcept;

    // Scores all doc_count() entries against query_unit using AVX2 (falls back to scalar).
    void score_all_docs(const float* query_unit, std::vector<float>& out_scores) const;
    void score_all_docs_scalar(const float* query_unit, std::vector<float>& out_scores) const;
    float score_doc(const float* query_unit, uint32_t doc_idx) const noexcept;

    // Direct dot product helper (exposed for AVX2 vs scalar unit parity tests).
    static int32_t dot_i8_i8_avx2(const int8_t* a, const int8_t* b, int n) noexcept;
    static int32_t dot_i8_i8_scalar(const int8_t* a, const int8_t* b, int n) noexcept;

private:
    bool valid_ = false;
    uint32_t hash_buckets_ = 0;
    uint32_t sem_dim_ = 0;
    uint32_t doc_count_ = 0;
    float w_scale_ = 1.0f;
    float y_scale_ = 1.0f;

    std::vector<float> idf_;           // [hash_buckets_]
    std::vector<int8_t> w_q8_;         // [hash_buckets_ * sem_dim_]
    std::vector<int8_t> y_q8_;         // [doc_count_ * sem_dim_]
    std::vector<float> doc_inv_norms_; // [doc_count_] inverse L2 norm of y_q8 row
};

struct RerankFeatures {
    static constexpr size_t kDim = 12;

    float bm25_norm = 0.0f;         // [0] log-saturated BM25F
    float semantic_cos = 0.0f;      // [1] distilled 4B-teacher cosine
    float title_exact = 0.0f;       // [2] query token overlap with title
    float tag_overlap = 0.0f;       // [3] query token overlap with tags/category
    float src_wiki = 0.0f;          // [4]
    float src_skill = 0.0f;         // [5]
    float src_component = 0.0f;     // [6]
    float src_template = 0.0f;      // [7]
    float len_norm = 0.0f;          // [8] normalized log doc length
    float quality_prior = 1.0f;     // [9] static corpus quality prior
    float template_affinity = 0.0f; // [10] interactive UI/HTML query affinity
    float intent_alignment = 0.0f;  // [11] QueryIntentRouter source alignment

    static RerankFeatures from_array(const std::array<float, kDim>& v) noexcept {
        return {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]};
    }

    std::array<float, kDim> to_array() const noexcept {
        return {bm25_norm, semantic_cos, title_exact, tag_overlap,
                src_wiki, src_skill, src_component, src_template,
                len_norm, quality_prior, template_affinity, intent_alignment};
    }
};

// Lightweight online 2-layer neural cross-reranker (12 -> 16 SiLU -> 1 + residual linear head)
// with gradient clipping, L2 decay, NaN/Inf self-healing, healthy-snapshot rollback, and JSON I/O.
class KnowledgeRerankerMLP {
public:
    static constexpr size_t kIn = RerankFeatures::kDim;
    static constexpr size_t kHidden = 16;

    KnowledgeRerankerMLP();

    void reset_to_priors();
    float score(const RerankFeatures& f, const std::array<float, 8>* evolved_scales = nullptr) const noexcept;
    void update_feedback(const RerankFeatures& f,
                         float target_reward,
                         float lr = 0.025f,
                         const std::array<float, 8>* evolved_scales = nullptr);

    // Self-healing: checks all weights for NaN/Inf/explosion, rolls back to last healthy snapshot if needed.
    bool health_check_and_heal() noexcept;
    void commit_healthy_snapshot();

    uint64_t updates() const noexcept;
    uint64_t heals() const noexcept;

    json::Value to_json() const;
    bool from_json(const json::Value& v);

private:
    struct Weights {
        std::array<float, kIn> linear_w{};
        float linear_b = 0.0f;
        std::array<float, kHidden * kIn> w1{};
        std::array<float, kHidden> b1{};
        std::array<float, kHidden> w2{};
        float b2 = 0.0f;
    };

    static bool weights_healthy(const Weights& w) noexcept;
    static void init_priors(Weights& w) noexcept;

    mutable std::mutex mu_;
    Weights w_{};
    Weights healthy_snapshot_{};
    uint64_t updates_ = 0;
    uint64_t heals_ = 0;
};

struct IntentRouteResult {
    bool needs_knowledge = false;
    bool wants_popup_tool = false;
    bool wants_file_save = false;
    bool is_followup_tweak = false;
    int preferred_source = -1; // -1 any, 0 wiki, 1 skill, 2 component, 3 template
    float knowledge_conf = 0.0f;
    float popup_conf = 0.0f;
    float complexity_score = 0.0f;
    std::array<float, 4> source_weights = {1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> lora_boost = {0.0f, 0.0f, 0.0f, 0.0f}; // tools, code, multilingual, verify
};

// Blazing-fast (<20 us) multi-signal router for knowledge lookup, ephemeral HTML popup detection,
// follow-up tweak detection, and LoRA/source affinity steering.
class QueryIntentRouter {
public:
    static IntentRouteResult route(std::string_view query,
                                   const KnowledgeSemanticEncoder* enc = nullptr,
                                   const std::array<float, 4>* bg_source_priors = nullptr);
};

} // namespace yaver::knowledge
