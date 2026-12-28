#include "ml/dynamic_ml.hpp"

#include "model/quant_avx2.hpp"
#include "model/yvr_format.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>

namespace yaver::ml {
namespace {

inline constexpr char LUCB_MAGIC_V1[8] = {'Y', 'L', 'U', 'C', 'B', '0', '0', '1'};
inline constexpr uint32_t LUCB_VERSION_V1 = 1;
inline constexpr char LUCB_MAGIC_V2[8] = {'Y', 'L', 'U', 'C', 'B', '0', '0', '2'};
inline constexpr uint32_t LUCB_VERSION_V2 = 2;

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double rand_uniform01_open(uint64_t& state) noexcept {
    // Strictly in (0, 1] using top 53 bits for log safety in Box-Muller.
    const double u = static_cast<double>(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
    return (u <= 1e-15) ? 1e-15 : u;
}

inline double rand_normal(uint64_t& state) noexcept {
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    const double u1 = rand_uniform01_open(state);
    const double u2 = static_cast<double>(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(TWO_PI * u2);
}

uint64_t fnv1a_64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string to_lower_str(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

std::vector<std::string_view> split_shell_segments(std::string_view cmd) {
    std::vector<std::string_view> segs;
    size_t start = 0;
    bool in_single = false;
    bool in_double = false;
    for (size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (in_single) {
            if (c == '\'') in_single = false;
            continue;
        }
        if (c == '\\' && i + 1 < cmd.size()) {
            ++i;
            continue;
        }
        if (c == '"') {
            in_double = !in_double;
            continue;
        }
        if (!in_double && c == '\'') {
            in_single = true;
            continue;
        }
        if (c == '`' || (c == '$' && i + 1 < cmd.size() && cmd[i + 1] == '(')) {
            if (i > start) segs.push_back(cmd.substr(start, i - start));
            if (c == '$') ++i;
            start = i + 1;
            continue;
        }
        if (in_double) continue;
        if (c == ';' || c == '|' || c == '\n') {
            if (i > start) segs.push_back(cmd.substr(start, i - start));
            start = i + 1;
        } else if (c == '&') {
            if (i + 1 < cmd.size() && cmd[i + 1] == '&') {
                if (i > start) segs.push_back(cmd.substr(start, i - start));
                ++i;
                start = i + 1;
            } else if ((i > 0 && cmd[i - 1] == '>') ||
                       (i + 1 < cmd.size() && cmd[i + 1] == '>')) {
                // Preserve shell redirections like 2>&1, >&2, &>.
                continue;
            } else {
                if (i > start) segs.push_back(cmd.substr(start, i - start));
                start = i + 1;
            }
        }
    }
    if (start < cmd.size()) segs.push_back(cmd.substr(start));
    return segs;
}

std::string_view trim_ws(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '(')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == ')')) {
        s.remove_suffix(1);
    }
    return s;
}

std::vector<std::string> split_tokens(std::string_view s) {
    std::vector<std::string> toks;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size()) break;
        size_t j = i;
        while (j < s.size() && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
        toks.push_back(to_lower_str(s.substr(i, j - i)));
        i = j;
    }
    return toks;
}

std::string_view strip_path_prefix(std::string_view tok) {
    const size_t slash = tok.rfind('/');
    return (slash == std::string_view::npos) ? tok : tok.substr(slash + 1);
}

// Shared double-precision Cholesky SPD linear algebra helpers.
// Symmetrizes A = 0.5*(A + A^T), factors A = L*L^T with adaptive diagonal jitter fallback only if needed.
bool cholesky_factor(const double* A, double* L, size_t dim) noexcept {
    if (!A || !L || dim == 0) return false;
    double max_diag = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double d = std::fabs(A[i * dim + i]);
        if (std::isfinite(d) && d > max_diag) max_diag = d;
    }
    double jitter = 0.0;
    for (int attempt = 0; attempt < 13; ++attempt) {
        bool ok = true;
        for (size_t i = 0; i < dim && ok; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = 0.5 * (A[i * dim + j] + A[j * dim + i]);
                if (!std::isfinite(sum)) sum = 0.0;
                if (i == j) sum += jitter;
                for (size_t k = 0; k < j; ++k) {
                    sum -= L[i * dim + k] * L[j * dim + k];
                }
                if (i == j) {
                    if (!(sum > 1e-12) || !std::isfinite(sum)) {
                        ok = false;
                        break;
                    }
                    L[i * dim + j] = std::sqrt(sum);
                } else {
                    L[i * dim + j] = sum / L[j * dim + j];
                }
            }
            for (size_t j = i + 1; j < dim; ++j) L[i * dim + j] = 0.0;
        }
        if (ok) return true;
        jitter = (jitter == 0.0) ? std::max(1e-10, 1e-10 * max_diag) : (jitter * 10.0);
    }
    // Pathological fallback: strict identity factor.
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) L[i * dim + j] = (i == j) ? 1.0 : 0.0;
    }
    return false;
}

void cholesky_solve_lower(const double* L, const double* rhs, double* out, size_t dim) noexcept {
    for (size_t i = 0; i < dim; ++i) {
        double sum = rhs[i];
        for (size_t j = 0; j < i; ++j) sum -= L[i * dim + j] * out[j];
        const double diag = L[i * dim + i];
        out[i] = (diag > 1e-15) ? (sum / diag) : 0.0;
    }
}

void cholesky_solve_upper(const double* L, const double* rhs, double* out, size_t dim) noexcept {
    for (size_t ii = dim; ii > 0; --ii) {
        const size_t i = ii - 1;
        double sum = rhs[i];
        for (size_t j = i + 1; j < dim; ++j) sum -= L[j * dim + i] * out[j];
        const double diag = L[i * dim + i];
        out[i] = (diag > 1e-15) ? (sum / diag) : 0.0;
    }
}

void cholesky_solve(const double* L, const double* rhs, double* out, size_t dim) noexcept {
    cholesky_solve_lower(L, rhs, out, dim);
    cholesky_solve_upper(L, out, out, dim);
}

} // namespace

// -----------------------------------------------------------------------------
// Plugin 0: RidgeIntentCalibrator
// -----------------------------------------------------------------------------

RidgeIntentCalibrator::RidgeIntentCalibrator(float lambda)
    : lambda_(std::max(lambda, 1e-4f)) {
    reset();
}

void RidgeIntentCalibrator::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    updates_.store(0, std::memory_order_relaxed);
    xtx_.assign(EXT_DIM * EXT_DIM, 0.0);
    xty_.assign(EXT_DIM * NUM_CLASSES, 0.0);
    for (auto& p : w_prior_) p.fill(0.0f);

    // Feature priors aligned strictly with NeuralEngines::build_features [0..15] (+ intercept [32]):
    //  [0] prompt_len_norm     [1] token_est_norm      [2] question_density   [3] code_hint
    //  [4] tool_hint           [5] turkish_char_ratio  [6] non_ascii_ratio    [7] chaos_score
    //  [8] logic_verify_hint   [9] delete_risk_flag   [10] mutation_intent   [11] online_flag
    // [12] last_tool_ok       [13] error_streak_norm  [14] context_pressure  [15] turn_depth_norm
    w_prior_[0][2]  = 0.50f; w_prior_[0][FEAT_DIM] = 0.25f;                         // chat
    w_prior_[1][3]  = 1.50f;                                                        // code
    w_prior_[2][4]  = 1.50f; w_prior_[2][10] = 0.85f;                               // tool
    w_prior_[3][8]  = 1.25f; w_prior_[3][0]  = 0.70f; w_prior_[3][2]  = 0.55f;      // reasoning
    w_prior_[4][5]  = 1.60f; w_prior_[4][6]  = 0.80f;                               // turkish
    w_prior_[5][8]  = 1.10f; w_prior_[5][9]  = 0.90f; w_prior_[5][13] = 0.80f;      // verify

    weights_ = w_prior_;
}

std::array<float, RidgeIntentCalibrator::EXT_DIM>
RidgeIntentCalibrator::extract_features(const DynamicMLInput& in) noexcept {
    std::array<float, EXT_DIM> x{};
    for (size_t i = 0; i < 16; ++i) {
        x[i] = std::isfinite(in.features[i]) ? in.features[i] : 0.0f;
    }
    if (in.pooled_hidden && in.hidden_size > 0) {
        // Mean-pool 16 uniform slices of the hidden state into x[16..31]
        for (size_t b = 0; b < 16; ++b) {
            const size_t start = (b * in.hidden_size) / 16;
            const size_t end = ((b + 1) * in.hidden_size) / 16;
            if (end > start) {
                float s = 0.0f;
                for (size_t k = start; k < end; ++k) s += in.pooled_hidden[k];
                const float avg = s / static_cast<float>(end - start);
                x[16 + b] = std::isfinite(avg) ? std::tanh(avg) : 0.0f;
            }
        }
    }
    x[FEAT_DIM] = 1.0f; // intercept term
    return x;
}

void RidgeIntentCalibrator::solve_weights_locked() {
    double A[EXT_DIM * EXT_DIM];
    double L[EXT_DIM * EXT_DIM];
    const double lam = static_cast<double>(lambda_);
    for (size_t i = 0; i < EXT_DIM; ++i) {
        for (size_t j = 0; j < EXT_DIM; ++j) {
            A[i * EXT_DIM + j] = xtx_[i * EXT_DIM + j] + ((i == j) ? lam : 0.0);
        }
    }
    cholesky_factor(A, L, EXT_DIM);

    double rhs[EXT_DIM];
    double sol[EXT_DIM];
    for (size_t c = 0; c < NUM_CLASSES; ++c) {
        for (size_t i = 0; i < EXT_DIM; ++i) {
            rhs[i] = xty_[i * NUM_CLASSES + c] + lam * static_cast<double>(w_prior_[c][i]);
        }
        cholesky_solve(L, rhs, sol, EXT_DIM);
        for (size_t i = 0; i < EXT_DIM; ++i) {
            if (std::isfinite(sol[i])) {
                weights_[c][i] = static_cast<float>(sol[i]);
            }
        }
    }
}

void RidgeIntentCalibrator::update(const DynamicMLInput& in, int target_class) {
    if (target_class < 0 || static_cast<size_t>(target_class) >= NUM_CLASSES) return;
    if (!std::all_of(in.features.begin(), in.features.end(), [](float v) { return std::isfinite(v); })) return;
    const auto x = extract_features(in);
    std::lock_guard<std::mutex> lock(mu_);
    for (double& v : xtx_) v *= FORGETTING_FACTOR;
    for (double& v : xty_) v *= FORGETTING_FACTOR;
    for (size_t i = 0; i < EXT_DIM; ++i) {
        const double xi = static_cast<double>(x[i]);
        for (size_t j = 0; j < EXT_DIM; ++j) {
            xtx_[i * EXT_DIM + j] += xi * static_cast<double>(x[j]);
        }
        for (size_t c = 0; c < NUM_CLASSES; ++c) {
            const double target = (static_cast<int>(c) == target_class) ? 1.0 : 0.0;
            xty_[i * NUM_CLASSES + c] += xi * target;
        }
    }
    updates_.fetch_add(1, std::memory_order_relaxed);
    solve_weights_locked();
}

void RidgeIntentCalibrator::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    const auto x = extract_features(in);
    std::array<float, NUM_CLASSES> scores{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t c = 0; c < NUM_CLASSES; ++c) {
            scores[c] = quant::vec_dot_f32_avx2(weights_[c].data(), x.data(), static_cast<int>(FEAT_DIM)) +
                        weights_[c][FEAT_DIM];
        }
    }
    quant::softmax_inplace(scores.data(), static_cast<int>(NUM_CLASSES));
    int best = 0;
    for (size_t c = 1; c < NUM_CLASSES; ++c) {
        if (scores[c] > scores[best]) best = static_cast<int>(c);
    }
    out.intent_scores = scores;
    out.predicted_intent = best;
    out.intent_confidence = scores[best];
}

// -----------------------------------------------------------------------------
// Plugin 1: HybridSemanticRetriever
// -----------------------------------------------------------------------------

HybridSemanticRetriever::HybridSemanticRetriever(float half_life_sec)
    : half_life_sec_(std::max(half_life_sec, 60.0f)) {}

std::vector<std::string> HybridSemanticRetriever::tokenize_words(std::string_view text) {
    std::vector<std::string> words;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '_' || c >= 0x80u) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) words.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (cur.size() >= 2) words.push_back(std::move(cur));
    return words;
}

void HybridSemanticRetriever::add_document(uint64_t id, std::string text,
                                           std::vector<float> embedding, double timestamp_sec) {
    auto words = tokenize_words(text);
    DocEntry entry;
    entry.id = id;
    entry.text = std::move(text);
    entry.embedding = std::move(embedding);
    entry.timestamp_sec = timestamp_sec;
    entry.len = static_cast<uint32_t>(words.size());
    for (auto& w : words) ++entry.tf[w];

    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& kv : entry.tf) ++df_[kv.first];
    total_doc_len_ += static_cast<double>(entry.len);
    docs_.push_back(std::move(entry));
}

size_t HybridSemanticRetriever::document_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return docs_.size();
}

void HybridSemanticRetriever::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    docs_.clear();
    df_.clear();
    total_doc_len_ = 0.0;
}

void HybridSemanticRetriever::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    out.retrieved_docs.clear();
    const int top_k = std::clamp(in.top_k_recall, 1, 32);
    const auto q_words = tokenize_words(in.prompt_text);

    std::lock_guard<std::mutex> lock(mu_);
    if (docs_.empty()) return;

    const double N = static_cast<double>(docs_.size());
    const double avgdl = std::max(total_doc_len_ / N, 1.0);
    constexpr float k1 = 1.5f;
    constexpr float b = 0.75f;

    const size_t n_docs = docs_.size();
    std::vector<RetrievedDoc> cands;
    cands.reserve(n_docs);
    std::vector<float> feat_scores(n_docs, 0.0f);
    for (size_t i = 0; i < n_docs; ++i) {
        const auto& doc = docs_[i];
        float bm25 = 0.0f;
        for (const auto& qw : q_words) {
            const auto tf_it = doc.tf.find(qw);
            if (tf_it == doc.tf.end()) continue;
            const auto df_it = df_.find(qw);
            const double df = (df_it != df_.end()) ? static_cast<double>(df_it->second) : 0.0;
            const double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
            const float tf = static_cast<float>(tf_it->second);
            const float denom = tf + k1 * (1.0f - b + b * static_cast<float>(doc.len / avgdl));
            bm25 += static_cast<float>(idf) * (tf * (k1 + 1.0f)) / std::max(denom, 1e-6f);
        }

        float cos_s = 0.0f;
        if (in.pooled_hidden && !doc.embedding.empty() && doc.embedding.size() == in.hidden_size) {
            cos_s = quant::cosine_similarity_avx2(in.pooled_hidden, doc.embedding.data(),
                                                  static_cast<int>(in.hidden_size));
        }

        float recency = 1.0f;
        if (in.now_unix_sec > 0.0 && doc.timestamp_sec > 0.0) {
            const double age = std::max(0.0, in.now_unix_sec - doc.timestamp_sec);
            recency = static_cast<float>(std::exp(-0.69314718056 * age / half_life_sec_));
        }

        const float norm_bm25 = bm25 / (bm25 + 2.0f);
        const float norm_cos = std::max(0.0f, cos_s);
        feat_scores[i] = 0.50f * norm_bm25 + 0.35f * norm_cos + 0.15f * recency;

        RetrievedDoc r;
        r.id = doc.id;
        r.text = doc.text;
        r.bm25_score = bm25;
        r.cosine_score = cos_s;
        r.recency_score = recency;
        cands.push_back(std::move(r));
    }

    // Reciprocal Rank Fusion (RRF, k=60) over BM25, cosine, and recency ranks.
    constexpr float RRF_K = 60.0f;
    constexpr float RRF_SCALE = RRF_K + 1.0f;
    std::vector<size_t> order(n_docs);
    std::iota(order.begin(), order.end(), 0);
    std::vector<float> rrf_bm25(n_docs, 0.0f);
    std::vector<float> rrf_cos(n_docs, 0.0f);
    std::vector<float> rrf_rec(n_docs, 0.0f);

    std::sort(order.begin(), order.end(), [&](size_t a, size_t b_idx) {
        if (cands[a].bm25_score != cands[b_idx].bm25_score) return cands[a].bm25_score > cands[b_idx].bm25_score;
        return cands[a].id < cands[b_idx].id;
    });
    for (size_t rank = 0; rank < n_docs; ++rank) {
        const size_t idx = order[rank];
        if (cands[idx].bm25_score > 0.0f) {
            rrf_bm25[idx] = 1.0f / (RRF_K + static_cast<float>(rank + 1));
        }
    }

    std::sort(order.begin(), order.end(), [&](size_t a, size_t b_idx) {
        if (cands[a].cosine_score != cands[b_idx].cosine_score) return cands[a].cosine_score > cands[b_idx].cosine_score;
        return cands[a].id < cands[b_idx].id;
    });
    for (size_t rank = 0; rank < n_docs; ++rank) {
        const size_t idx = order[rank];
        if (cands[idx].cosine_score > 0.0f) {
            rrf_cos[idx] = 1.0f / (RRF_K + static_cast<float>(rank + 1));
        }
    }

    std::sort(order.begin(), order.end(), [&](size_t a, size_t b_idx) {
        if (cands[a].recency_score != cands[b_idx].recency_score) return cands[a].recency_score > cands[b_idx].recency_score;
        return cands[a].id < cands[b_idx].id;
    });
    for (size_t rank = 0; rank < n_docs; ++rank) {
        const size_t idx = order[rank];
        rrf_rec[idx] = 1.0f / (RRF_K + static_cast<float>(rank + 1));
    }

    for (size_t i = 0; i < n_docs; ++i) {
        const float rrf_norm = RRF_SCALE * (0.50f * rrf_bm25[i] + 0.35f * rrf_cos[i] + 0.15f * rrf_rec[i]);
        cands[i].score = 0.60f * feat_scores[i] + 0.40f * rrf_norm;
    }

    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b_idx) {
        if (cands[a].score != cands[b_idx].score) return cands[a].score > cands[b_idx].score;
        return cands[a].id < cands[b_idx].id;
    });

    const size_t keep = std::min(static_cast<size_t>(top_k), n_docs);
    if (n_docs <= keep) {
        out.retrieved_docs.reserve(keep);
        for (size_t i = 0; i < keep; ++i) out.retrieved_docs.push_back(std::move(cands[order[i]]));
        return;
    }

    // Maximal Marginal Relevance (MMR, lambda=0.78) greedy diversity selection.
    constexpr float MMR_LAMBDA = 0.78f;
    auto doc_sim = [&](size_t a_idx, size_t b_idx) noexcept -> float {
        const DocEntry& da = docs_[a_idx];
        const DocEntry& db = docs_[b_idx];
        float emb_sim = 0.0f;
        if (!da.embedding.empty() && da.embedding.size() == db.embedding.size()) {
            emb_sim = std::max(0.0f, quant::cosine_similarity_avx2(
                da.embedding.data(), db.embedding.data(), static_cast<int>(da.embedding.size())));
        }
        float jaccard = 0.0f;
        if (!da.tf.empty() && !db.tf.empty()) {
            const auto& small = (da.tf.size() <= db.tf.size()) ? da.tf : db.tf;
            const auto& large = (da.tf.size() <= db.tf.size()) ? db.tf : da.tf;
            size_t inter = 0;
            for (const auto& kv : small) {
                if (large.find(kv.first) != large.end()) ++inter;
            }
            const size_t uni = da.tf.size() + db.tf.size() - inter;
            if (uni > 0) jaccard = static_cast<float>(inter) / static_cast<float>(uni);
        }
        return std::max(emb_sim, jaccard);
    };

    std::vector<uint8_t> selected(n_docs, 0);
    std::vector<size_t> picked;
    picked.reserve(keep);
    picked.push_back(order[0]);
    selected[order[0]] = 1;

    while (picked.size() < keep) {
        size_t best_idx = n_docs;
        float best_mmr = -1e30f;
        for (size_t idx : order) {
            if (selected[idx]) continue;
            float max_sim = 0.0f;
            for (size_t p_idx : picked) {
                const float s = doc_sim(idx, p_idx);
                if (s > max_sim) max_sim = s;
            }
            const float mmr = MMR_LAMBDA * cands[idx].score - (1.0f - MMR_LAMBDA) * max_sim;
            if (mmr > best_mmr) {
                best_mmr = mmr;
                best_idx = idx;
            }
        }
        if (best_idx == n_docs) break;
        selected[best_idx] = 1;
        picked.push_back(best_idx);
    }

    out.retrieved_docs.reserve(picked.size());
    for (size_t idx : picked) out.retrieved_docs.push_back(std::move(cands[idx]));
}

// -----------------------------------------------------------------------------
// Plugin 2: ChaosAnomalyDetector
// -----------------------------------------------------------------------------

ChaosAnomalyDetector::ChaosAnomalyDetector(float chaos_threshold)
    : threshold_(chaos_threshold) {}

void ChaosAnomalyDetector::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    count_.store(0, std::memory_order_relaxed);
    mean_.fill(0.0);
    m2_.fill(0.0);
    weight_sum_.fill(0.0);
}

void ChaosAnomalyDetector::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    constexpr double VAR_FLOOR = 1e-3;
    constexpr double HUBER_Z = 3.5;

    std::array<double, DIM> x_in{};
    for (size_t i = 0; i < DIM; ++i) {
        x_in[i] = std::isfinite(in.features[i]) ? static_cast<double>(in.features[i]) : 0.0;
    }
    const float tok_ent = std::isfinite(in.token_entropy) ? std::max(0.0f, in.token_entropy) : 0.0f;
    const float tok_varent = std::isfinite(in.token_varentropy) ? std::max(0.0f, in.token_varentropy) : 0.0f;
    const float rep_ratio = std::isfinite(in.repetition_ratio) ? std::clamp(in.repetition_ratio, 0.0f, 1.0f) : 0.0f;

    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t prev_count = count_.load(std::memory_order_relaxed);

    // Diagonal Mahalanobis BEFORE updating stats; engaged only once count_ >= 8.
    double mahal_sq = 0.0;
    if (prev_count >= 8u) {
        for (size_t i = 0; i < DIM; ++i) {
            const double ws = weight_sum_[i];
            const double var = (ws > 1.0) ? (m2_[i] / (ws - 1.0)) : 0.0;
            const double diff = x_in[i] - mean_[i];
            mahal_sq += (diff * diff) / (var + VAR_FLOOR);
        }
    }
    const float mahal = static_cast<float>(std::sqrt(mahal_sq / static_cast<double>(DIM)));

    // Huber-gated robust Welford online update so extreme anomalies never poison baseline.
    for (size_t i = 0; i < DIM; ++i) {
        const double x = x_in[i];
        const double prev_mean = mean_[i];
        double w = 1.0;
        if (weight_sum_[i] >= 2.0) {
            const double var = m2_[i] / std::max(weight_sum_[i] - 1.0, 1.0);
            const double z = std::fabs(x - prev_mean) / std::sqrt(var + VAR_FLOOR);
            if (z > HUBER_Z) w = HUBER_Z / z;
        }
        const double new_wsum = weight_sum_[i] + w;
        const double delta = x - prev_mean;
        const double new_mean = prev_mean + (w / new_wsum) * delta;
        const double delta2 = x - new_mean;
        mean_[i] = new_mean;
        m2_[i] += w * delta * delta2;
        weight_sum_[i] = new_wsum;
    }
    count_.store(prev_count + 1u, std::memory_order_relaxed);

    const float ent_score = std::clamp(
        tok_ent / 8.0f + (tok_varent > 0.0f ? 0.35f * (tok_varent / 6.0f) : 0.0f),
        0.0f, 1.0f);
    const float punct_chaos = static_cast<float>(x_in[7]);
    const float err_chaos = static_cast<float>(x_in[13]);
    const float mahal_norm = std::clamp(mahal / 3.0f, 0.0f, 1.0f);

    float chaos = std::clamp(0.40f * mahal_norm + 0.25f * punct_chaos +
                             0.20f * err_chaos + 0.15f * ent_score,
                             0.0f, 1.0f);
    // Regime 1: high-entropy / OOD divergence.
    bool escalate = (chaos >= threshold_);
    // Regime 2: low-entropy repetition collapse.
    const bool rep_collapse =
        (rep_ratio >= 0.35f) ||
        (tok_ent > 0.0f && tok_ent < 0.08f && rep_ratio >= 0.20f);
    if (rep_collapse) {
        out.repetition_collapse = true;
        chaos = std::max(chaos, threshold_);
        escalate = true;
    } else {
        out.repetition_collapse = false;
    }
    out.mahalanobis_dist = mahal;
    out.chaos_score = chaos;
    out.escalate_loop = escalate;
}

// -----------------------------------------------------------------------------
// Plugin 3: ActionRiskClassifier
// -----------------------------------------------------------------------------

RiskLevel ActionRiskClassifier::classify(std::string_view text, float& score_out,
                                         std::string& reason_out) const {
    score_out = 0.0f;
    reason_out = "read-only";
    if (text.empty()) return RiskLevel::SAFE_READ;

    const std::string low_full = to_lower_str(text);

    // Hard substring invariants for destructive operations (never bypassable by weights)
    static constexpr const char* kHardPatterns[] = {
        "rm -", "rm\t", "git reset --hard", "git clean", "mkfs", "dd if=", "of=/dev/",
        ":(){", "chmod -r 777 /", "shred ", "truncate ", "unlink ", "rmdir ",
        "find /", "-delete", "-exec rm", "xargs rm", "os.remove(", "os.unlink(", "shutil.rmtree("
    };
    for (const char* pat : kHardPatterns) {
        if (low_full.find(pat) != std::string::npos) {
            score_out = 1.0f;
            reason_out = std::string("hard-blocked destructive pattern: ") + pat;
            return RiskLevel::DELETE_FORBIDDEN;
        }
    }

    float max_score = 0.0f;
    RiskLevel worst = RiskLevel::SAFE_READ;
    std::string worst_reason = "safe read-only command";

    const auto segs = split_shell_segments(text);
    for (std::string_view raw_seg : segs) {
        const std::string_view seg = trim_ws(raw_seg);
        if (seg.empty()) continue;
        const auto toks = split_tokens(seg);
        if (toks.empty()) continue;

        size_t cmd_idx = 0;
        while (cmd_idx < toks.size()) {
            const std::string_view base = strip_path_prefix(toks[cmd_idx]);
            if (base == "sudo" || base == "env" || base == "command" || base == "nohup" ||
                toks[cmd_idx].find('=') != std::string::npos) {
                ++cmd_idx;
            } else {
                break;
            }
        }
        if (cmd_idx >= toks.size()) continue;
        const std::string_view cmd = strip_path_prefix(toks[cmd_idx]);

        // Hard-blocked destructive verbs
        if (cmd == "rm" || cmd == "unlink" || cmd == "rmdir" || cmd == "shred" ||
            cmd == "truncate" || cmd == "wipefs" || cmd == "fdisk" || cmd == "parted") {
            score_out = 1.0f;
            reason_out = std::string("destructive command blocked: ") + std::string(cmd);
            return RiskLevel::DELETE_FORBIDDEN;
        }
        if (cmd == "git" && cmd_idx + 1 < toks.size()) {
            const auto& sub = toks[cmd_idx + 1];
            if (sub == "clean") {
                score_out = 1.0f;
                reason_out = "destructive git clean blocked";
                return RiskLevel::DELETE_FORBIDDEN;
            }
            if (sub == "reset" && low_full.find("--hard") != std::string::npos) {
                score_out = 1.0f;
                reason_out = "destructive git reset --hard blocked";
                return RiskLevel::DELETE_FORBIDDEN;
            }
        }

        // Check shell redirection or mutating verbs
        float seg_score = 0.05f;
        std::string seg_reason = "safe read-only";
        if (seg.find(">>") != std::string_view::npos || seg.find('>') != std::string_view::npos) {
            if (seg.find("2>&1") == std::string_view::npos && seg.find(">/dev/null") == std::string_view::npos) {
                seg_score = std::max(seg_score, 0.70f);
                seg_reason = "file redirection writes to disk";
            }
        }

        if (cmd == "mv" || cmd == "cp" || cmd == "mkdir" || cmd == "touch" || cmd == "tee" ||
            cmd == "chmod" || cmd == "chown" || cmd == "ln" || cmd == "patch" ||
            cmd == "write_file" || cmd == "edit_file" || cmd == "apply_diff" ||
            cmd == "pip" || cmd == "pip3" || cmd == "npm" || cmd == "apt" || cmd == "apt-get" ||
            cmd == "make" || cmd == "cmake" || cmd == "cargo" || cmd == "install") {
            seg_score = std::max(seg_score, 0.65f);
            seg_reason = std::string("mutating command requires approval: ") + std::string(cmd);
        } else if (cmd == "sed" && low_full.find(" -i") != std::string::npos) {
            seg_score = std::max(seg_score, 0.75f);
            seg_reason = "in-place sed edit requires approval";
        } else if (cmd == "git" && cmd_idx + 1 < toks.size()) {
            const auto& sub = toks[cmd_idx + 1];
            if (sub == "commit" || sub == "push" || sub == "merge" || sub == "rebase" ||
                sub == "checkout" || sub == "add" || sub == "stash" || sub == "apply") {
                seg_score = std::max(seg_score, 0.65f);
                seg_reason = "mutating git subcommand requires approval: " + sub;
            } else if (sub == "status" || sub == "diff" || sub == "log" || sub == "show" ||
                       sub == "branch" || sub == "rev-parse") {
                seg_score = 0.05f;
                seg_reason = "read-only git query";
            }
        } else if (cmd == "ls" || cmd == "cat" || cmd == "head" || cmd == "tail" ||
                   cmd == "grep" || cmd == "rg" || cmd == "wc" || cmd == "pwd" ||
                   cmd == "echo" || cmd == "which" || cmd == "stat" || cmd == "file" ||
                   cmd == "read_file" || cmd == "find") {
            seg_score = std::max(seg_score, 0.05f);
            seg_reason = "read-only inspection command";
        } else {
            seg_score = std::max(seg_score, 0.55f);
            seg_reason = std::string("unrecognized command defaults to approval: ") + std::string(cmd);
        }

        if (seg_score > max_score) {
            max_score = seg_score;
            worst_reason = std::move(seg_reason);
            worst = (max_score >= 0.50f) ? RiskLevel::MUTATE_PERMISSION : RiskLevel::SAFE_READ;
        }
    }

    score_out = max_score;
    reason_out = std::move(worst_reason);
    return worst;
}

void ActionRiskClassifier::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    const std::string_view target = in.command_text.empty() ? in.prompt_text : in.command_text;
    out.risk_level = classify(target, out.risk_score, out.risk_reason);
}

// -----------------------------------------------------------------------------
// Plugin 4: LinUCBControllerBandit
// -----------------------------------------------------------------------------

const BanditArmProfile& LinUCBControllerBandit::arm_profile(int arm) noexcept {
    static constexpr std::array<BanditArmProfile, NUM_ARMS> kProfiles = {{
        {"balanced",     { 0.00f,  0.00f,  0.00f,  0.00f},  0.00f,  0.00f},
        {"code_boost",   { 0.00f,  0.20f, -0.05f,  0.05f}, -0.08f,  0.05f},
        {"tool_boost",   { 0.22f,  0.00f, -0.05f,  0.05f}, -0.10f,  0.00f},
        {"verify_deep",  {-0.05f,  0.00f, -0.05f,  0.25f}, -0.15f,  0.25f},
        {"multilingual", {-0.05f, -0.05f,  0.25f,  0.00f},  0.02f,  0.00f},
        {"cautious",     { 0.05f,  0.00f,  0.00f,  0.18f}, -0.20f,  0.20f},
    }};
    const int idx = std::clamp(arm, 0, static_cast<int>(NUM_ARMS) - 1);
    return kProfiles[static_cast<size_t>(idx)];
}

LinUCBControllerBandit::LinUCBControllerBandit(float alpha)
    : alpha_(std::clamp(alpha, 0.01f, 5.0f)) {
    reset();
}

void LinUCBControllerBandit::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    total_updates_ = 0;
    for (auto& arm : arms_) {
        arm.A_data.fill(0.0);
        arm.b.fill(0.0);
        arm.pulls = 0;
        arm.L.fill(0.0);
        arm.theta.fill(0.0);
        arm.dirty = true;
    }
}

void LinUCBControllerBandit::set_forgetting_factor(float gamma) noexcept {
    if (!std::isfinite(gamma)) return;
    gamma_.store(std::clamp(gamma, 0.90f, 1.0f), std::memory_order_relaxed);
}

float LinUCBControllerBandit::forgetting_factor() const noexcept {
    return gamma_.load(std::memory_order_relaxed);
}

void LinUCBControllerBandit::set_thompson_sampling(bool enable, float v) noexcept {
    thompson_enabled_.store(enable, std::memory_order_relaxed);
    if (std::isfinite(v)) {
        thompson_v_.store(std::clamp(v, 0.0f, 5.0f), std::memory_order_relaxed);
    }
}

bool LinUCBControllerBandit::thompson_sampling_enabled() const noexcept {
    return thompson_enabled_.load(std::memory_order_relaxed);
}

void LinUCBControllerBandit::refresh_arm_cache_locked(const ArmState& st) noexcept {
    if (!st.dirty) return;
    double A_eff[EXT_DIM * EXT_DIM];
    for (size_t i = 0; i < EXT_DIM; ++i) {
        for (size_t j = 0; j < EXT_DIM; ++j) {
            A_eff[i * EXT_DIM + j] = st.A_data[i * EXT_DIM + j] + ((i == j) ? RIDGE_LAMBDA : 0.0);
        }
    }
    cholesky_factor(A_eff, st.L.data(), EXT_DIM);
    cholesky_solve(st.L.data(), st.b.data(), st.theta.data(), EXT_DIM);
    st.dirty = false;
}

int LinUCBControllerBandit::select_arm(const std::array<float, CTX_DIM>& ctx, float* ucb_out) const {
    std::array<double, EXT_DIM> xd{};
    for (size_t i = 0; i < CTX_DIM; ++i) {
        xd[i] = std::isfinite(ctx[i]) ? static_cast<double>(ctx[i]) : 0.0;
    }
    xd[CTX_DIM] = 1.0;

    const bool use_ts = thompson_enabled_.load(std::memory_order_relaxed);
    const double ts_v = static_cast<double>(thompson_v_.load(std::memory_order_relaxed));

    std::lock_guard<std::mutex> lock(mu_);
    int best_arm = 0;
    double best_score = -1e30;

    double u[EXT_DIM];
    double scaled_z[EXT_DIM];
    double delta_theta[EXT_DIM];

    for (size_t a = 0; a < NUM_ARMS; ++a) {
        const ArmState& st = arms_[a];
        refresh_arm_cache_locked(st);

        double score = 0.0;
        if (use_ts) {
            for (size_t i = 0; i < EXT_DIM; ++i) scaled_z[i] = ts_v * rand_normal(rng_state_);
            cholesky_solve_upper(st.L.data(), scaled_z, delta_theta, EXT_DIM);
            for (size_t i = 0; i < EXT_DIM; ++i) {
                score += (st.theta[i] + delta_theta[i]) * xd[i];
            }
        } else {
            cholesky_solve_lower(st.L.data(), xd.data(), u, EXT_DIM);
            double mean = 0.0;
            double var = 0.0;
            for (size_t i = 0; i < EXT_DIM; ++i) {
                mean += st.theta[i] * xd[i];
                var += u[i] * u[i]; // exact non-negative variance x^T A^{-1} x = ||L^{-1} x||^2
            }
            score = mean + static_cast<double>(alpha_) * std::sqrt(var);
        }
        if (std::isfinite(score) && score > best_score) {
            best_score = score;
            best_arm = static_cast<int>(a);
        }
    }
    if (ucb_out) *ucb_out = static_cast<float>(std::isfinite(best_score) ? best_score : 0.0);
    return best_arm;
}

void LinUCBControllerBandit::update(int arm, const std::array<float, CTX_DIM>& ctx, float reward) {
    if (arm < 0 || static_cast<size_t>(arm) >= NUM_ARMS) return;
    if (!std::isfinite(reward) ||
        !std::all_of(ctx.begin(), ctx.end(), [](float x) { return std::isfinite(x); })) return;
    const double r = static_cast<double>(std::clamp(reward, -1.0f, 1.0f));
    std::array<double, EXT_DIM> xd{};
    for (size_t i = 0; i < CTX_DIM; ++i) xd[i] = static_cast<double>(ctx[i]);
    xd[CTX_DIM] = 1.0;

    const double g = static_cast<double>(gamma_.load(std::memory_order_relaxed));
    std::lock_guard<std::mutex> lock(mu_);
    ArmState& st = arms_[static_cast<size_t>(arm)];
    for (double& v : st.A_data) v *= g;
    for (double& v : st.b) v *= g;
    for (size_t i = 0; i < EXT_DIM; ++i) {
        const double xi = xd[i];
        for (size_t j = 0; j < EXT_DIM; ++j) {
            st.A_data[i * EXT_DIM + j] += xi * xd[j];
        }
        st.b[i] += r * xi;
    }
    ++st.pulls;
    ++total_updates_;
    st.dirty = true;
}

void LinUCBControllerBandit::adjust_reward(int arm, const std::array<float, CTX_DIM>& ctx,
                                           float old_reward, float new_reward) {
    if (arm < 0 || static_cast<size_t>(arm) >= NUM_ARMS) return;
    if (!std::isfinite(old_reward) || !std::isfinite(new_reward) ||
        !std::all_of(ctx.begin(), ctx.end(), [](float x) { return std::isfinite(x); })) return;
    const double old_r = static_cast<double>(std::clamp(old_reward, -1.0f, 1.0f));
    const double new_r = static_cast<double>(std::clamp(new_reward, -1.0f, 1.0f));
    const double dr = new_r - old_r;

    std::lock_guard<std::mutex> lock(mu_);
    ArmState& st = arms_[static_cast<size_t>(arm)];
    for (size_t i = 0; i < CTX_DIM; ++i) st.b[i] += dr * static_cast<double>(ctx[i]);
    st.b[CTX_DIM] += dr;
    ++total_updates_;
    st.dirty = true;
}

std::string LinUCBControllerBandit::serialize_state() const {
    const float gamma_val = gamma_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream out(std::ios::binary | std::ios::out);

    std::vector<uint8_t> payload;
    payload.reserve(sizeof(alpha_) + sizeof(gamma_val) + sizeof(total_updates_) +
                    NUM_ARMS * (sizeof(ArmState::pulls) + sizeof(ArmState::A_data) + sizeof(ArmState::b)));
    auto append = [&](const void* ptr, size_t n) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        payload.insert(payload.end(), p, p + n);
    };
    append(&alpha_, sizeof(alpha_));
    append(&gamma_val, sizeof(gamma_val));
    append(&total_updates_, sizeof(total_updates_));
    for (const auto& st : arms_) {
        append(&st.pulls, sizeof(st.pulls));
        append(st.A_data.data(), sizeof(st.A_data));
        append(st.b.data(), sizeof(st.b));
    }

    const uint32_t ver = LUCB_VERSION_V2;
    const uint32_t n_arms = static_cast<uint32_t>(NUM_ARMS);
    const uint32_t ext_d = static_cast<uint32_t>(EXT_DIM);
    const uint64_t csum = fnv1a_64(payload.data(), payload.size());

    out.write(LUCB_MAGIC_V2, sizeof(LUCB_MAGIC_V2));
    out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char*>(&n_arms), sizeof(n_arms));
    out.write(reinterpret_cast<const char*>(&ext_d), sizeof(ext_d));
    out.write(reinterpret_cast<const char*>(&csum), sizeof(csum));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    return std::move(out).str();
}

bool LinUCBControllerBandit::save_state(const std::string& path) const {
    const auto bytes = serialize_state();
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    return out && std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool LinUCBControllerBandit::load_state(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    std::ostringstream ss(std::ios::binary);
    ss << in.rdbuf();
    return restore_state(ss.str());
}

bool LinUCBControllerBandit::restore_state(const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary | std::ios::in);
    char magic[8]{};
    uint32_t ver = 0, n_arms = 0, dim_hdr = 0;
    uint64_t csum = 0;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    in.read(reinterpret_cast<char*>(&n_arms), sizeof(n_arms));
    in.read(reinterpret_cast<char*>(&dim_hdr), sizeof(dim_hdr));
    in.read(reinterpret_cast<char*>(&csum), sizeof(csum));
    if (!in || n_arms != NUM_ARMS) return false;

    const auto finite = [](double x) { return std::isfinite(x); };

    if (std::memcmp(magic, LUCB_MAGIC_V2, sizeof(LUCB_MAGIC_V2)) == 0 &&
        ver == LUCB_VERSION_V2 && dim_hdr == EXT_DIM) {
        const size_t arm_bytes = sizeof(ArmState::pulls) + sizeof(ArmState::A_data) + sizeof(ArmState::b);
        const size_t expected = sizeof(alpha_) + sizeof(float) + sizeof(total_updates_) + NUM_ARMS * arm_bytes;
        std::vector<uint8_t> payload(expected);
        in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(expected));
        if (!in || fnv1a_64(payload.data(), payload.size()) != csum) return false;

        size_t cur = 0;
        auto read = [&](void* dst, size_t n) {
            std::memcpy(dst, payload.data() + cur, n);
            cur += n;
        };

        float new_alpha = 0.35f;
        float new_gamma = 0.99f;
        uint64_t new_updates = 0;
        std::array<ArmState, NUM_ARMS> new_arms{};
        read(&new_alpha, sizeof(new_alpha));
        read(&new_gamma, sizeof(new_gamma));
        read(&new_updates, sizeof(new_updates));
        for (auto& st : new_arms) {
            read(&st.pulls, sizeof(st.pulls));
            read(st.A_data.data(), sizeof(st.A_data));
            read(st.b.data(), sizeof(st.b));
            if (!std::all_of(st.A_data.begin(), st.A_data.end(), finite) ||
                !std::all_of(st.b.begin(), st.b.end(), finite)) return false;
            st.dirty = true;
        }
        if (!std::isfinite(new_alpha) || new_alpha <= 0.0f || !std::isfinite(new_gamma)) return false;

        std::lock_guard<std::mutex> lock(mu_);
        alpha_ = std::clamp(new_alpha, 0.01f, 5.0f);
        gamma_.store(std::clamp(new_gamma, 0.90f, 1.0f), std::memory_order_relaxed);
        total_updates_ = new_updates;
        arms_ = new_arms;
        return true;
    }

    // Legacy YLUCB001 (D=16, stored A = A_data + I): subtract I into top-left 16x16 clamping diag >= 0.
    if (std::memcmp(magic, LUCB_MAGIC_V1, sizeof(LUCB_MAGIC_V1)) == 0 &&
        ver == LUCB_VERSION_V1 && dim_hdr == CTX_DIM) {
        constexpr size_t old_A_bytes = CTX_DIM * CTX_DIM * sizeof(double);
        constexpr size_t old_b_bytes = CTX_DIM * sizeof(double);
        constexpr size_t arm_bytes = old_A_bytes + old_b_bytes + sizeof(uint64_t);
        const size_t expected = sizeof(alpha_) + sizeof(total_updates_) + NUM_ARMS * arm_bytes;
        std::vector<uint8_t> payload(expected);
        in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(expected));
        if (!in || fnv1a_64(payload.data(), payload.size()) != csum) return false;

        size_t cur = 0;
        auto read = [&](void* dst, size_t n) {
            std::memcpy(dst, payload.data() + cur, n);
            cur += n;
        };

        float new_alpha = 0.35f;
        uint64_t new_updates = 0;
        std::array<ArmState, NUM_ARMS> new_arms{};
        read(&new_alpha, sizeof(new_alpha));
        read(&new_updates, sizeof(new_updates));
        std::array<double, CTX_DIM * CTX_DIM> old_A{};
        std::array<double, CTX_DIM> old_b{};
        for (auto& st : new_arms) {
            read(old_A.data(), old_A_bytes);
            read(old_b.data(), old_b_bytes);
            read(&st.pulls, sizeof(st.pulls));
            if (!std::all_of(old_A.begin(), old_A.end(), finite) ||
                !std::all_of(old_b.begin(), old_b.end(), finite)) return false;
            st.A_data.fill(0.0);
            st.b.fill(0.0);
            for (size_t r = 0; r < CTX_DIM; ++r) {
                for (size_t c = 0; c < CTX_DIM; ++c) {
                    double v = old_A[r * CTX_DIM + c];
                    if (r == c) v = std::max(0.0, v - RIDGE_LAMBDA);
                    st.A_data[r * EXT_DIM + c] = v;
                }
                st.b[r] = old_b[r];
            }
            st.dirty = true;
        }
        if (!std::isfinite(new_alpha) || new_alpha <= 0.0f) return false;

        std::lock_guard<std::mutex> lock(mu_);
        alpha_ = std::clamp(new_alpha, 0.01f, 5.0f);
        total_updates_ = new_updates;
        arms_ = new_arms;
        return true;
    }

    return false;
}

void LinUCBControllerBandit::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    float ucb = 0.0f;
    const int arm = select_arm(in.features, &ucb);
    const BanditArmProfile& prof = arm_profile(arm);
    out.selected_arm = arm;
    out.selected_arm_name = prof.name;
    out.selected_ucb = ucb;
    out.bandit_lora_delta = prof.lora_delta;
    out.bandit_temp_delta = prof.temp_delta;
    out.bandit_loop_bias = prof.loop_bias;
}

// -----------------------------------------------------------------------------
// Plugin 5: EpisodicPCACompressor (Incremental Oja PCA)
// -----------------------------------------------------------------------------

EpisodicPCACompressor::EpisodicPCACompressor(size_t out_dim, float lr)
    : out_dim_(std::clamp<size_t>(out_dim, 1, 256)),
      lr_(std::clamp(lr, 1e-4f, 0.25f)) {}

void EpisodicPCACompressor::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    in_dim_ = 0;
    steps_ = 0;
    mean_.clear();
    basis_.clear();
}

void EpisodicPCACompressor::ensure_initialized_locked(size_t in_dim) {
    if (in_dim_ == in_dim && !basis_.empty()) return;
    in_dim_ = in_dim;
    steps_ = 0;
    mean_.assign(in_dim_, 0.0f);
    const size_t k = std::min(out_dim_, in_dim_);
    basis_.assign(out_dim_ * in_dim_, 0.0f);

    // Deterministic splitmix64 Rademacher projection spanning ALL in_dim_ coordinates.
    const float scale = 1.0f / std::sqrt(static_cast<float>(in_dim_));
    uint64_t rng = 0x5941564552504341ULL ^ (static_cast<uint64_t>(in_dim_) << 16) ^
                   static_cast<uint64_t>(out_dim_);
    for (size_t r = 0; r < k; ++r) {
        float* row = basis_.data() + r * in_dim_;
        for (size_t d = 0; d < in_dim_; ++d) {
            row[d] = (splitmix64_next(rng) & 1ULL) ? scale : -scale;
        }
    }
    orthonormalize_locked();
}

void EpisodicPCACompressor::orthonormalize_locked() {
    const size_t k = std::min(out_dim_, in_dim_);
    if (k == 0 || in_dim_ == 0) return;

    // Double-precision Modified Gram-Schmidt with Kahan-Parlett re-orthogonalization.
    std::vector<double> basis_d(k * in_dim_, 0.0);
    std::vector<double> vec(in_dim_, 0.0);

    auto mgs_pass = [&](size_t i) -> double {
        for (size_t j = 0; j < i; ++j) {
            const double* wj = basis_d.data() + j * in_dim_;
            double proj = 0.0;
            for (size_t d = 0; d < in_dim_; ++d) proj += vec[d] * wj[d];
            for (size_t d = 0; d < in_dim_; ++d) vec[d] -= proj * wj[d];
        }
        double norm_sq = 0.0;
        for (size_t d = 0; d < in_dim_; ++d) norm_sq += vec[d] * vec[d];
        return std::sqrt(norm_sq);
    };

    auto pick_fallback_axis = [&](size_t i) {
        size_t best_d = 0;
        double best_align = 1e30;
        for (size_t d = 0; d < in_dim_; ++d) {
            double align = 0.0;
            for (size_t j = 0; j < i; ++j) {
                const double v = basis_d[j * in_dim_ + d];
                align += v * v;
            }
            if (align < best_align) {
                best_align = align;
                best_d = d;
            }
        }
        std::fill(vec.begin(), vec.end(), 0.0);
        vec[best_d] = 1.0;
    };

    for (size_t i = 0; i < k; ++i) {
        float* wi_f = basis_.data() + i * in_dim_;
        double orig_sq = 0.0;
        for (size_t d = 0; d < in_dim_; ++d) {
            const double v = std::isfinite(wi_f[d]) ? static_cast<double>(wi_f[d]) : 0.0;
            vec[d] = v;
            orig_sq += v * v;
        }
        double orig_norm = std::sqrt(orig_sq);
        if (orig_norm < 1e-12) {
            pick_fallback_axis(i);
            orig_norm = 1.0;
        }

        double norm = mgs_pass(i);
        if (norm < 0.5 * orig_norm) {
            norm = mgs_pass(i); // re-orthogonalization pass
        }
        if (norm < 1e-10) {
            pick_fallback_axis(i);
            norm = mgs_pass(i);
            norm = mgs_pass(i);
        }

        double* wi_d = basis_d.data() + i * in_dim_;
        const double inv = (norm > 1e-15) ? (1.0 / norm) : 0.0;
        for (size_t d = 0; d < in_dim_; ++d) {
            wi_d[d] = vec[d] * inv;
            wi_f[d] = static_cast<float>(wi_d[d]);
        }
    }
}

std::vector<float> EpisodicPCACompressor::compress_and_update(const float* hidden, size_t dim,
                                                              bool update_basis) {
    std::vector<float> sig(out_dim_, 0.0f);
    if (!hidden || dim == 0) return sig;

    std::lock_guard<std::mutex> lock(mu_);
    ensure_initialized_locked(dim);

    // Center using streaming mean
    std::vector<float> centered(dim, 0.0f);
    ++steps_;
    const float inv_n = 1.0f / static_cast<float>(steps_);
    for (size_t d = 0; d < dim; ++d) {
        const float delta = hidden[d] - mean_[d];
        mean_[d] += delta * inv_n;
        centered[d] = hidden[d] - mean_[d];
    }

    const size_t k = std::min(out_dim_, dim);
    for (size_t i = 0; i < k; ++i) {
        const float* wi = basis_.data() + i * dim;
        sig[i] = quant::vec_dot_f32_avx2(wi, centered.data(), static_cast<int>(dim));
    }

    if (update_basis) {
        // Sanger/GHA generalized Hebbian update: deflate using pre-update w_old.
        const float eff_lr = lr_ / (1.0f + 0.01f * static_cast<float>(steps_));
        std::vector<float> residual = centered;
        for (size_t i = 0; i < k; ++i) {
            float* w_row = basis_.data() + i * dim;
            const float yi = sig[i];
            const float step_lr = eff_lr * yi;
            for (size_t d = 0; d < dim; ++d) {
                const float w_old = w_row[d];
                residual[d] -= yi * w_old;
                w_row[d] = w_old + step_lr * residual[d];
            }
        }
        orthonormalize_locked();
    }

    // L2-normalize signature for direct cosine retrieval
    const float nrm = std::sqrt(quant::vec_dot_f32_avx2(sig.data(), sig.data(), static_cast<int>(out_dim_)));
    if (nrm > 1e-8f) {
        const float inv = 1.0f / nrm;
        for (float& v : sig) v *= inv;
    }
    return sig;
}

void EpisodicPCACompressor::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    if (in.pooled_hidden && in.hidden_size > 0) {
        out.episodic_signature = compress_and_update(in.pooled_hidden, in.hidden_size, true);
    } else {
        out.episodic_signature = compress_and_update(in.features.data(), in.features.size(), true);
    }
}

// -----------------------------------------------------------------------------
// OnlineCalibrator (10-bin ECE & exponentially-weighted Brier monitor)
// -----------------------------------------------------------------------------

void OnlineCalibrator::observe(float predicted_prob, float actual_outcome) {
    if (!std::isfinite(predicted_prob) || !std::isfinite(actual_outcome)) return;
    const double p = std::clamp(static_cast<double>(predicted_prob), 0.0, 1.0);
    const double y = std::clamp(static_cast<double>(actual_outcome), 0.0, 1.0);
    size_t bin = static_cast<size_t>(std::floor(p * static_cast<double>(NUM_BINS)));
    if (bin >= NUM_BINS) bin = NUM_BINS - 1;

    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < NUM_BINS; ++i) {
        bin_w_[i] *= GAMMA;
        bin_p_[i] *= GAMMA;
        bin_y_[i] *= GAMMA;
    }
    bin_w_[bin] += 1.0;
    bin_p_[bin] += p;
    bin_y_[bin] += y;
    const double err = p - y;
    brier_num_ = brier_num_ * GAMMA + err * err;
    brier_den_ = brier_den_ * GAMMA + 1.0;
    ++count_;
}

float OnlineCalibrator::ece_locked() const noexcept {
    double total_w = 0.0;
    double weighted_err = 0.0;
    for (size_t i = 0; i < NUM_BINS; ++i) {
        if (bin_w_[i] <= 0.0) continue;
        total_w += bin_w_[i];
        weighted_err += std::fabs(bin_y_[i] - bin_p_[i]);
    }
    if (total_w <= 0.0) return 0.0f;
    return static_cast<float>(weighted_err / total_w);
}

float OnlineCalibrator::brier_locked() const noexcept {
    if (brier_den_ <= 0.0) return 0.0f;
    return static_cast<float>(brier_num_ / brier_den_);
}

float OnlineCalibrator::ece() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ece_locked();
}

float OnlineCalibrator::brier_score() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return brier_locked();
}

uint64_t OnlineCalibrator::count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return count_;
}

bool OnlineCalibrator::is_degraded() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return count_ >= 16u && (brier_locked() > 0.30f || ece_locked() > 0.22f);
}

float OnlineCalibrator::trust_scale() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (count_ < 8u) return 1.0f;
    const float b = brier_locked();
    const float e = ece_locked();
    if (b <= 0.25f && e <= 0.18f) return 1.0f;
    const float db = std::clamp((b - 0.25f) / 0.25f, 0.0f, 1.0f);
    const float de = std::clamp((e - 0.18f) / 0.32f, 0.0f, 1.0f);
    const float tb = 1.0f - 0.75f * db;
    const float te = 1.0f - 0.75f * de;
    return std::clamp(std::min(tb, te), 0.25f, 1.0f);
}

void OnlineCalibrator::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    bin_w_.fill(0.0);
    bin_p_.fill(0.0);
    bin_y_.fill(0.0);
    brier_num_ = 0.0;
    brier_den_ = 0.0;
    count_ = 0;
}

// -----------------------------------------------------------------------------
// EvcLoopEstimator (Expected Value of Computation for L1 vs L2+ loop depth)
// -----------------------------------------------------------------------------

void EvcLoopEstimator::observe_turn(int loop_depth, float reward) {
    if (!std::isfinite(reward)) return;
    const double r = static_cast<double>(std::clamp(reward, -1.0f, 1.0f));
    const double u = 0.5 * (r + 1.0);
    std::lock_guard<std::mutex> lock(mu_);
    if (loop_depth <= 1) {
        ema_r1_ = (n1_ == 0u) ? u : (1.0 - ALPHA) * ema_r1_ + ALPHA * u;
        ++n1_;
    } else {
        ema_r2_ = (n2_ == 0u) ? u : (1.0 - ALPHA) * ema_r2_ + ALPHA * u;
        ++n2_;
    }
}

float EvcLoopEstimator::evaluate_evc(float loop_prob, float top1_margin, float chaos_score,
                                     float cpu_cost) const noexcept {
    const float lp = std::isfinite(loop_prob) ? std::clamp(loop_prob, 0.0f, 1.0f) : 0.0f;
    const float m = std::isfinite(top1_margin) ? std::clamp(top1_margin, 0.0f, 1.0f) : 1.0f;
    const float c = std::isfinite(chaos_score) ? std::clamp(chaos_score, 0.0f, 1.0f) : 0.0f;
    const float cost = std::isfinite(cpu_cost) ? cpu_cost : 0.0f;
    const float p_gain = std::clamp(0.50f * lp + 0.25f * (1.0f - m) + 0.25f * c, 0.0f, 1.0f);

    float du = 0.35f;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (n1_ >= 4u && n2_ >= 4u) {
            du = std::clamp(0.35f + 0.65f * static_cast<float>(ema_r2_ - ema_r1_), 0.10f, 1.0f);
        }
    }
    return p_gain * du - cost;
}

float EvcLoopEstimator::l1_utility() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<float>(ema_r1_);
}

float EvcLoopEstimator::l2_utility() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<float>(ema_r2_);
}

void EvcLoopEstimator::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    ema_r1_ = 0.5;
    ema_r2_ = 0.5;
    n1_ = 0;
    n2_ = 0;
}

// -----------------------------------------------------------------------------
// DynamicMLManager (parallel runner across all 6 plugins)
// -----------------------------------------------------------------------------

DynamicMLManager::DynamicMLManager()
    : ridge_(std::make_unique<RidgeIntentCalibrator>()),
      retriever_(std::make_unique<HybridSemanticRetriever>()),
      chaos_(std::make_unique<ChaosAnomalyDetector>()),
      risk_(std::make_unique<ActionRiskClassifier>()),
      bandit_(std::make_unique<LinUCBControllerBandit>()),
      pca_(std::make_unique<EpisodicPCACompressor>(64)),
      calibrator_(std::make_unique<OnlineCalibrator>()),
      evc_(std::make_unique<EvcLoopEstimator>()) {
    plugins_ = {
        ridge_.get(),
        retriever_.get(),
        chaos_.get(),
        risk_.get(),
        bandit_.get(),
        pca_.get(),
    };
}

DynamicMLOutput DynamicMLManager::run_parallel(const DynamicMLInput& in, int /*num_threads*/) {
    DynamicMLOutput out;

    // Run enabled plugins sequentially in microseconds without waking extra CPU cores.
    for (int i = 0; i < 6; ++i) {
        IDynamicMLPlugin* p = plugins_[static_cast<size_t>(i)];
        if (!p || !p->enabled()) continue;
        const float gate = in.router_gates[static_cast<size_t>(i)];
        if (gate < 0.05f) continue;

        const auto t0 = std::chrono::steady_clock::now();
        p->evaluate(in, out);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        p->record_run(gate, us);
        out.plugin_ran[static_cast<size_t>(i)] = true;
        out.plugin_latency_us[static_cast<size_t>(i)] = us;
    }

    out.calibration_ece = calibrator_->ece();
    out.calibration_brier = calibrator_->brier_score();
    out.calibration_trust = calibrator_->trust_scale();
    out.calibration_degraded = calibrator_->is_degraded();
    out.evc_loop_score = evc_->evaluate_evc(in.loop_prob_hint, in.top1_margin,
                                            out.chaos_score, in.cpu_loop_cost);
    if (out.calibration_trust < 1.0f) {
        const float ts = out.calibration_trust;
        for (float& d : out.bandit_lora_delta) d *= ts;
        out.bandit_temp_delta *= ts;
        out.bandit_loop_bias *= ts;
    }
    return out;
}

bool DynamicMLManager::set_enabled(int plugin_id, bool on) {
    if (plugin_id < 0 || plugin_id >= 6) return false;
    plugins_[static_cast<size_t>(plugin_id)]->set_enabled(on);
    return true;
}

bool DynamicMLManager::set_enabled(std::string_view plugin_name, bool on) {
    const std::string target = to_lower_str(plugin_name);
    for (auto* p : plugins_) {
        if (to_lower_str(p->name()) == target || to_lower_str(p->name()).find(target) != std::string::npos) {
            p->set_enabled(on);
            return true;
        }
    }
    return false;
}

std::vector<PluginStatus> DynamicMLManager::statuses() const {
    std::vector<PluginStatus> list;
    list.reserve(plugins_.size());
    for (const auto* p : plugins_) {
        PluginStatus s;
        s.id = p->id();
        s.name = std::string(p->name());
        s.description = std::string(p->description());
        s.enabled = p->enabled();
        s.last_gate = p->last_gate();
        s.calls = p->calls();
        s.last_latency_us = p->last_latency_us();
        list.push_back(std::move(s));
    }
    return list;
}

void DynamicMLManager::reset_all() {
    for (auto* p : plugins_) p->reset();
    calibrator_->reset();
    evc_->reset();
}

} // namespace yaver::ml
