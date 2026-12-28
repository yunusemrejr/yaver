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

inline constexpr char LUCB_MAGIC[8] = {'Y', 'L', 'U', 'C', 'B', '0', '0', '1'};
inline constexpr uint32_t LUCB_VERSION = 1;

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

bool solve_spd_system(size_t n, const std::vector<double>& A_in,
                      const std::vector<double>& b_in, std::vector<double>& x_out) {
    // Gauss-Jordan elimination with partial pivoting (numerically solid for small n <= 32).
    std::vector<double> M(n * (n + 1), 0.0);
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) M[r * (n + 1) + c] = A_in[r * n + c];
        M[r * (n + 1) + n] = b_in[r];
    }
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double best = std::fabs(M[col * (n + 1) + col]);
        for (size_t r = col + 1; r < n; ++r) {
            const double v = std::fabs(M[r * (n + 1) + col]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (best < 1e-12) return false;
        if (pivot != col) {
            for (size_t c = col; c <= n; ++c) {
                std::swap(M[col * (n + 1) + c], M[pivot * (n + 1) + c]);
            }
        }
        const double diag = M[col * (n + 1) + col];
        for (size_t c = col; c <= n; ++c) M[col * (n + 1) + c] /= diag;
        for (size_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const double factor = M[r * (n + 1) + col];
            if (factor == 0.0) continue;
            for (size_t c = col; c <= n; ++c) {
                M[r * (n + 1) + c] -= factor * M[col * (n + 1) + c];
            }
        }
    }
    x_out.resize(n);
    for (size_t r = 0; r < n; ++r) x_out[r] = M[r * (n + 1) + n];
    return true;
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
    updates_ = 0;
    xtx_.assign(FEAT_DIM * FEAT_DIM, 0.0);
    xty_.assign(FEAT_DIM * NUM_CLASSES, 0.0);
    for (size_t i = 0; i < FEAT_DIM; ++i) {
        xtx_[i * FEAT_DIM + i] = static_cast<double>(lambda_);
    }
    for (auto& w : weights_) w.fill(0.0f);

    // Sensible prior weights tied to lexical/telemetry indices before online updates
    weights_[0][0] = 0.25f; // chat
    weights_[1][1] = 1.40f; // code
    weights_[2][5] = 1.40f; // tool
    weights_[3][3] = 1.30f; weights_[3][2] = 0.45f; // reasoning
    weights_[4][4] = 1.60f; // turkish / multilingual
    weights_[5][9] = 0.80f; weights_[5][3] = 0.65f; weights_[5][6] = 0.45f; // verify
}

std::array<float, RidgeIntentCalibrator::FEAT_DIM>
RidgeIntentCalibrator::extract_features(const DynamicMLInput& in) noexcept {
    std::array<float, FEAT_DIM> x{};
    for (size_t i = 0; i < 16; ++i) x[i] = in.features[i];
    if (in.pooled_hidden && in.hidden_size > 0) {
        // Mean-pool 16 uniform slices of the hidden state into x[16..31]
        for (size_t b = 0; b < 16; ++b) {
            const size_t start = (b * in.hidden_size) / 16;
            const size_t end = ((b + 1) * in.hidden_size) / 16;
            if (end > start) {
                float s = 0.0f;
                for (size_t k = start; k < end; ++k) s += in.pooled_hidden[k];
                x[16 + b] = std::tanh(s / static_cast<float>(end - start));
            }
        }
    }
    return x;
}

void RidgeIntentCalibrator::solve_weights_locked() {
    std::vector<double> rhs(FEAT_DIM, 0.0);
    std::vector<double> sol(FEAT_DIM, 0.0);
    for (size_t c = 0; c < NUM_CLASSES; ++c) {
        for (size_t i = 0; i < FEAT_DIM; ++i) rhs[i] = xty_[i * NUM_CLASSES + c];
        if (solve_spd_system(FEAT_DIM, xtx_, rhs, sol)) {
            for (size_t i = 0; i < FEAT_DIM; ++i) {
                weights_[c][i] = static_cast<float>(sol[i]);
            }
        }
    }
}

void RidgeIntentCalibrator::update(const DynamicMLInput& in, int target_class) {
    if (target_class < 0 || static_cast<size_t>(target_class) >= NUM_CLASSES) return;
    const auto x = extract_features(in);
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < FEAT_DIM; ++i) {
        const double xi = static_cast<double>(x[i]);
        for (size_t j = 0; j < FEAT_DIM; ++j) {
            xtx_[i * FEAT_DIM + j] += xi * static_cast<double>(x[j]);
        }
        for (size_t c = 0; c < NUM_CLASSES; ++c) {
            const double target = (static_cast<int>(c) == target_class) ? 1.0 : 0.0;
            xty_[i * NUM_CLASSES + c] += xi * target;
        }
    }
    ++updates_;
    solve_weights_locked();
}

void RidgeIntentCalibrator::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    const auto x = extract_features(in);
    std::array<float, NUM_CLASSES> scores{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t c = 0; c < NUM_CLASSES; ++c) {
            scores[c] = quant::vec_dot_f32_avx2(weights_[c].data(), x.data(), static_cast<int>(FEAT_DIM));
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

    std::vector<RetrievedDoc> ranked;
    ranked.reserve(docs_.size());
    for (const auto& doc : docs_) {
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
        const float total = 0.50f * norm_bm25 + 0.35f * norm_cos + 0.15f * recency;

        RetrievedDoc r;
        r.id = doc.id;
        r.text = doc.text;
        r.score = total;
        r.bm25_score = bm25;
        r.cosine_score = cos_s;
        r.recency_score = recency;
        ranked.push_back(std::move(r));
    }

    std::sort(ranked.begin(), ranked.end(), [](const RetrievedDoc& a, const RetrievedDoc& b) {
        return a.score > b.score;
    });
    const size_t keep = std::min(static_cast<size_t>(top_k), ranked.size());
    ranked.resize(keep);
    out.retrieved_docs = std::move(ranked);
}

// -----------------------------------------------------------------------------
// Plugin 2: ChaosAnomalyDetector
// -----------------------------------------------------------------------------

ChaosAnomalyDetector::ChaosAnomalyDetector(float chaos_threshold)
    : threshold_(chaos_threshold) {}

void ChaosAnomalyDetector::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    count_ = 0;
    mean_.fill(0.0);
    m2_.fill(0.0);
}

void ChaosAnomalyDetector::evaluate(const DynamicMLInput& in, DynamicMLOutput& out) {
    std::lock_guard<std::mutex> lock(mu_);

    double mahal_sq = 0.0;
    if (count_ >= 3) {
        for (size_t i = 0; i < DIM; ++i) {
            const double var = (m2_[i] / static_cast<double>(count_ - 1)) + 0.02;
            const double diff = static_cast<double>(in.features[i]) - mean_[i];
            mahal_sq += (diff * diff) / var;
        }
    }
    const float mahal = static_cast<float>(std::sqrt(mahal_sq / static_cast<double>(DIM)));

    // Welford online update
    ++count_;
    const double n = static_cast<double>(count_);
    for (size_t i = 0; i < DIM; ++i) {
        const double x = static_cast<double>(in.features[i]);
        const double delta = x - mean_[i];
        mean_[i] += delta / n;
        const double delta2 = x - mean_[i];
        m2_[i] += delta * delta2;
    }

    const float ent_score = std::clamp(in.token_entropy / 8.0f, 0.0f, 1.0f);
    const float punct_chaos = in.features[7];
    const float err_chaos = in.features[13];
    const float mahal_norm = std::clamp(mahal / 3.0f, 0.0f, 1.0f);

    const float chaos = std::clamp(0.40f * mahal_norm + 0.25f * punct_chaos +
                                   0.20f * err_chaos + 0.15f * ent_score,
                                   0.0f, 1.0f);
    out.mahalanobis_dist = mahal;
    out.chaos_score = chaos;
    out.escalate_loop = (chaos >= threshold_);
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
        arm.A.fill(0.0);
        for (size_t i = 0; i < CTX_DIM; ++i) {
            arm.A[i * CTX_DIM + i] = 1.0;
        }
        arm.b.fill(0.0);
        arm.pulls = 0;
    }
}

bool LinUCBControllerBandit::solve_linear_system(const std::array<double, CTX_DIM * CTX_DIM>& A,
                                                 const std::array<double, CTX_DIM>& b,
                                                 std::array<double, CTX_DIM>& x) noexcept {
    std::vector<double> av(A.begin(), A.end());
    std::vector<double> bv(b.begin(), b.end());
    std::vector<double> xv;
    if (!solve_spd_system(CTX_DIM, av, bv, xv)) return false;
    for (size_t i = 0; i < CTX_DIM; ++i) x[i] = xv[i];
    return true;
}

int LinUCBControllerBandit::select_arm(const std::array<float, CTX_DIM>& ctx, float* ucb_out) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::array<double, CTX_DIM> xd{};
    for (size_t i = 0; i < CTX_DIM; ++i) xd[i] = static_cast<double>(ctx[i]);

    int best_arm = 0;
    double best_ucb = -1e30;

    for (size_t a = 0; a < NUM_ARMS; ++a) {
        std::array<double, CTX_DIM> theta{};
        std::array<double, CTX_DIM> ainv_x{};
        if (!solve_linear_system(arms_[a].A, arms_[a].b, theta) ||
            !solve_linear_system(arms_[a].A, xd, ainv_x)) {
            continue;
        }
        double mean = 0.0;
        double var = 0.0;
        for (size_t i = 0; i < CTX_DIM; ++i) {
            mean += theta[i] * xd[i];
            var += xd[i] * ainv_x[i];
        }
        const double ucb = mean + static_cast<double>(alpha_) * std::sqrt(std::max(var, 0.0));
        if (ucb > best_ucb) {
            best_ucb = ucb;
            best_arm = static_cast<int>(a);
        }
    }
    if (ucb_out) *ucb_out = static_cast<float>(std::isfinite(best_ucb) ? best_ucb : 0.0);
    return best_arm;
}

void LinUCBControllerBandit::update(int arm, const std::array<float, CTX_DIM>& ctx, float reward) {
    if (arm < 0 || static_cast<size_t>(arm) >= NUM_ARMS) return;
    if (!std::isfinite(reward) ||
        !std::all_of(ctx.begin(), ctx.end(), [](float x) { return std::isfinite(x); })) return;
    const double r = static_cast<double>(std::clamp(reward, -1.0f, 1.0f));
    std::lock_guard<std::mutex> lock(mu_);
    ArmState& st = arms_[static_cast<size_t>(arm)];
    for (size_t i = 0; i < CTX_DIM; ++i) {
        const double xi = static_cast<double>(ctx[i]);
        for (size_t j = 0; j < CTX_DIM; ++j) {
            st.A[i * CTX_DIM + j] += xi * static_cast<double>(ctx[j]);
        }
        st.b[i] += r * xi;
    }
    ++st.pulls;
    ++total_updates_;
}

std::string LinUCBControllerBandit::serialize_state() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream out(std::ios::binary | std::ios::out);

    std::vector<uint8_t> payload;
    payload.reserve(sizeof(arms_) + sizeof(total_updates_) + sizeof(alpha_));
    auto append = [&](const void* ptr, size_t n) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        payload.insert(payload.end(), p, p + n);
    };
    append(&alpha_, sizeof(alpha_));
    append(&total_updates_, sizeof(total_updates_));
    for (const auto& st : arms_) {
        append(st.A.data(), sizeof(st.A));
        append(st.b.data(), sizeof(st.b));
        append(&st.pulls, sizeof(st.pulls));
    }

    const uint32_t ver = LUCB_VERSION;
    const uint32_t n_arms = static_cast<uint32_t>(NUM_ARMS);
    const uint32_t ctx_d = static_cast<uint32_t>(CTX_DIM);
    const uint64_t csum = fnv1a_64(payload.data(), payload.size());

    out.write(LUCB_MAGIC, sizeof(LUCB_MAGIC));
    out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char*>(&n_arms), sizeof(n_arms));
    out.write(reinterpret_cast<const char*>(&ctx_d), sizeof(ctx_d));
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

    std::string bytes(1024 * 64, '\0');
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    bytes.resize(static_cast<size_t>(in.gcount()));
    return restore_state(bytes);
}

bool LinUCBControllerBandit::restore_state(const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary | std::ios::in);
    char magic[8]{};
    uint32_t ver = 0, n_arms = 0, ctx_d = 0;
    uint64_t csum = 0;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    in.read(reinterpret_cast<char*>(&n_arms), sizeof(n_arms));
    in.read(reinterpret_cast<char*>(&ctx_d), sizeof(ctx_d));
    in.read(reinterpret_cast<char*>(&csum), sizeof(csum));
    if (!in || std::memcmp(magic, LUCB_MAGIC, sizeof(LUCB_MAGIC)) != 0 ||
        ver != LUCB_VERSION || n_arms != NUM_ARMS || ctx_d != CTX_DIM) {
        return false;
    }

    const size_t arm_bytes = sizeof(ArmState::A) + sizeof(ArmState::b) + sizeof(ArmState::pulls);
    const size_t expected = sizeof(alpha_) + sizeof(total_updates_) + NUM_ARMS * arm_bytes;
    std::vector<uint8_t> payload(expected);
    in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(expected));
    if (!in || fnv1a_64(payload.data(), payload.size()) != csum) {
        return false;
    }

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
    for (auto& st : new_arms) {
        read(st.A.data(), sizeof(st.A));
        read(st.b.data(), sizeof(st.b));
        read(&st.pulls, sizeof(st.pulls));
        const auto finite = [](double x) { return std::isfinite(x); };
        if (!std::all_of(st.A.begin(), st.A.end(), finite) ||
            !std::all_of(st.b.begin(), st.b.end(), finite)) return false;
    }

    if (!std::isfinite(new_alpha) || new_alpha <= 0.0f) return false;

    std::lock_guard<std::mutex> lock(mu_);
    alpha_ = std::clamp(new_alpha, 0.01f, 5.0f);
    total_updates_ = new_updates;
    arms_ = new_arms;
    return true;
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
    // Deterministic orthonormal initialization using identity basis + seeded rotation feel
    for (size_t r = 0; r < k; ++r) {
        basis_[r * in_dim_ + r] = 1.0f;
    }
}

void EpisodicPCACompressor::orthonormalize_locked() {
    const size_t k = std::min(out_dim_, in_dim_);
    for (size_t i = 0; i < k; ++i) {
        float* wi = basis_.data() + i * in_dim_;
        for (size_t j = 0; j < i; ++j) {
            const float* wj = basis_.data() + j * in_dim_;
            const float proj = quant::vec_dot_f32_avx2(wi, wj, static_cast<int>(in_dim_));
            for (size_t d = 0; d < in_dim_; ++d) wi[d] -= proj * wj[d];
        }
        const float norm = std::sqrt(quant::vec_dot_f32_avx2(wi, wi, static_cast<int>(in_dim_)));
        if (norm > 1e-8f) {
            const float inv = 1.0f / norm;
            for (size_t d = 0; d < in_dim_; ++d) wi[d] *= inv;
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
        // Sanger/Oja generalized Hebbian update: w_i += lr * y_i * (x_res - y_i * w_i)
        const float eff_lr = lr_ / (1.0f + 0.01f * static_cast<float>(steps_));
        std::vector<float> residual = centered;
        for (size_t i = 0; i < k; ++i) {
            float* wi = basis_.data() + i * dim;
            const float yi = sig[i];
            const float step = eff_lr * yi;
            for (size_t d = 0; d < dim; ++d) {
                wi[d] += step * (residual[d] - yi * wi[d]);
                residual[d] -= yi * wi[d];
            }
        }
        if ((steps_ % 8u) == 0u || steps_ == 1u) {
            orthonormalize_locked();
        }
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
// DynamicMLManager (parallel runner across all 6 plugins)
// -----------------------------------------------------------------------------

DynamicMLManager::DynamicMLManager()
    : ridge_(std::make_unique<RidgeIntentCalibrator>()),
      retriever_(std::make_unique<HybridSemanticRetriever>()),
      chaos_(std::make_unique<ChaosAnomalyDetector>()),
      risk_(std::make_unique<ActionRiskClassifier>()),
      bandit_(std::make_unique<LinUCBControllerBandit>()),
      pca_(std::make_unique<EpisodicPCACompressor>(64)) {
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
}

} // namespace yaver::ml
