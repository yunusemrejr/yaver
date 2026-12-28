#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::ml {

enum class RiskLevel : uint8_t {
    SAFE_READ = 0,
    MUTATE_PERMISSION = 1,
    DELETE_FORBIDDEN = 2,
};

inline constexpr std::string_view risk_level_name(RiskLevel lvl) noexcept {
    switch (lvl) {
        case RiskLevel::SAFE_READ:         return "SAFE_READ";
        case RiskLevel::MUTATE_PERMISSION: return "MUTATE_PERMISSION";
        case RiskLevel::DELETE_FORBIDDEN:  return "DELETE_FORBIDDEN";
    }
    return "UNKNOWN";
}

struct RetrievedDoc {
    uint64_t id = 0;
    std::string text;
    float score = 0.0f;
    float bm25_score = 0.0f;
    float cosine_score = 0.0f;
    float recency_score = 0.0f;
};

struct BanditArmProfile {
    const char* name = "";
    std::array<float, 4> lora_delta{}; // additive delta on [tools, code, multilingual, verify]
    float temp_delta = 0.0f;
    float loop_bias = 0.0f;
};

struct DynamicMLInput {
    std::string_view prompt_text;
    std::string_view command_text; // optional candidate command/action to classify
    const float* pooled_hidden = nullptr;
    size_t hidden_size = 0;
    std::array<float, 16> features{};
    float token_entropy = 0.0f;
    float token_varentropy = 0.0f;
    float repetition_ratio = 0.0f;
    double now_unix_sec = 0.0;
    int top_k_recall = 4;
    std::array<float, 6> router_gates{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float top1_margin = 1.0f;
    float loop_prob_hint = 0.0f;
    float cpu_loop_cost = 0.20f;
};

struct DynamicMLOutput {
    // 0: RidgeIntentCalibrator
    std::array<float, 6> intent_scores{}; // chat, code, tool, reasoning, turkish, verify
    int predicted_intent = 0;
    float intent_confidence = 0.0f;

    // 1: HybridSemanticRetriever
    std::vector<RetrievedDoc> retrieved_docs;

    // 2: ChaosAnomalyDetector
    float chaos_score = 0.0f;
    float mahalanobis_dist = 0.0f;
    bool escalate_loop = false;
    bool repetition_collapse = false;

    // 3: ActionRiskClassifier
    RiskLevel risk_level = RiskLevel::SAFE_READ;
    float risk_score = 0.0f;
    std::string risk_reason;

    // 4: LinUCBControllerBandit
    int selected_arm = 0;
    std::string selected_arm_name;
    float selected_ucb = 0.0f;
    std::array<float, 4> bandit_lora_delta{};
    float bandit_temp_delta = 0.0f;
    float bandit_loop_bias = 0.0f;

    // 5: EpisodicPCACompressor
    std::vector<float> episodic_signature; // L2-normalized compressed vector (default 64-d)

    std::array<bool, 6> plugin_ran{};
    std::array<double, 6> plugin_latency_us{};

    float calibration_ece = 0.0f;
    float calibration_brier = 0.0f;
    float calibration_trust = 1.0f;
    float evc_loop_score = 0.0f;
    bool calibration_degraded = false;
};

struct PluginStatus {
    int id = 0;
    std::string name;
    std::string description;
    bool enabled = true;
    float last_gate = 1.0f;
    uint64_t calls = 0;
    double last_latency_us = 0.0;
};

class IDynamicMLPlugin {
public:
    virtual ~IDynamicMLPlugin() = default;
    virtual int id() const noexcept = 0;
    virtual std::string_view name() const noexcept = 0;
    virtual std::string_view description() const noexcept = 0;

    bool enabled() const noexcept { return enabled_; }
    void set_enabled(bool on) noexcept { enabled_ = on; }

    virtual void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) = 0;
    virtual void reset() = 0;

    uint64_t calls() const noexcept { return calls_.load(std::memory_order_relaxed); }
    double last_latency_us() const noexcept { return last_latency_us_.load(std::memory_order_relaxed); }
    float last_gate() const noexcept { return last_gate_.load(std::memory_order_relaxed); }
    void record_run(float gate, double latency_us) noexcept {
        calls_.fetch_add(1, std::memory_order_relaxed);
        last_gate_.store(gate, std::memory_order_relaxed);
        last_latency_us_.store(latency_us, std::memory_order_relaxed);
    }

protected:
    bool enabled_ = true;
    std::atomic<uint64_t> calls_{0};
    std::atomic<double> last_latency_us_{0.0};
    std::atomic<float> last_gate_{1.0f};
};

// Plugin 0: L2-regularized Ridge linear probe on compact projected hidden + telemetry features
class RidgeIntentCalibrator final : public IDynamicMLPlugin {
public:
    static constexpr size_t NUM_CLASSES = 6; // chat, code, tool, reasoning, turkish, verify
    static constexpr size_t FEAT_DIM = 32;   // 16 lexical/telemetry + 16 pooled hidden buckets

    explicit RidgeIntentCalibrator(float lambda = 1.0f);

    int id() const noexcept override { return 0; }
    std::string_view name() const noexcept override { return "RidgeIntentCalibrator"; }
    std::string_view description() const noexcept override {
        return "L2 linear probe calibrating 6 intent scores from embeddings and telemetry";
    }

    void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) override;
    void reset() override;

    // Online L2-regularized ridge update with verified intent label in [0, 5]
    void update(const DynamicMLInput& in, int target_class);
    uint64_t update_count() const noexcept { return updates_.load(std::memory_order_relaxed); }

private:
    static constexpr size_t EXT_DIM = FEAT_DIM + 1; // +1 intercept term at index FEAT_DIM
    static constexpr double FORGETTING_FACTOR = 0.995;

    static std::array<float, EXT_DIM> extract_features(const DynamicMLInput& in) noexcept;
    void solve_weights_locked();

    mutable std::mutex mu_;
    float lambda_ = 1.0f;
    std::atomic<uint64_t> updates_{0};
    std::vector<double> xtx_; // EXT_DIM x EXT_DIM (data Gram matrix without lambda*I)
    std::vector<double> xty_; // EXT_DIM x NUM_CLASSES (data RHS without lambda*W_prior)
    std::array<std::array<float, EXT_DIM>, NUM_CLASSES> w_prior_{};
    std::array<std::array<float, EXT_DIM>, NUM_CLASSES> weights_{};
};

// Plugin 1: Hybrid BM25 + AVX2 cosine similarity + exponential recency decay ranker
class HybridSemanticRetriever final : public IDynamicMLPlugin {
public:
    explicit HybridSemanticRetriever(float half_life_sec = 86400.0f);

    int id() const noexcept override { return 1; }
    std::string_view name() const noexcept override { return "HybridSemanticRetriever"; }
    std::string_view description() const noexcept override {
        return "BM25 + AVX2 cosine similarity + recency decay episodic ranker";
    }

    void add_document(uint64_t id, std::string text, std::vector<float> embedding, double timestamp_sec);
    size_t document_count() const;

    void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) override;
    void reset() override;

private:
    struct DocEntry {
        uint64_t id = 0;
        std::string text;
        std::vector<float> embedding;
        double timestamp_sec = 0.0;
        std::unordered_map<std::string, uint32_t> tf;
        uint32_t len = 0;
    };

    static std::vector<std::string> tokenize_words(std::string_view text);

    mutable std::mutex mu_;
    float half_life_sec_ = 86400.0f;
    std::vector<DocEntry> docs_;
    std::unordered_map<std::string, uint32_t> df_;
    double total_doc_len_ = 0.0;
};

// Plugin 2: Streaming Welford mean/var + diagonal Mahalanobis + entropy chaos detector
class ChaosAnomalyDetector final : public IDynamicMLPlugin {
public:
    static constexpr size_t DIM = 16;

    explicit ChaosAnomalyDetector(float chaos_threshold = 0.72f);

    int id() const noexcept override { return 2; }
    std::string_view name() const noexcept override { return "ChaosAnomalyDetector"; }
    std::string_view description() const noexcept override {
        return "Streaming Welford variance & Mahalanobis chaos detector escalating loop depth";
    }

    void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) override;
    void reset() override;

    uint64_t observations() const noexcept { return count_.load(std::memory_order_relaxed); }

private:
    mutable std::mutex mu_;
    float threshold_ = 0.72f;
    std::atomic<uint64_t> count_{0};
    std::array<double, DIM> mean_{};
    std::array<double, DIM> m2_{};
    std::array<double, DIM> weight_sum_{};
};

// Plugin 3: Deterministic hard-block + weighted decision-tree action risk classifier
class ActionRiskClassifier final : public IDynamicMLPlugin {
public:
    int id() const noexcept override { return 3; }
    std::string_view name() const noexcept override { return "ActionRiskClassifier"; }
    std::string_view description() const noexcept override {
        return "Classifies commands/actions into SAFE_READ, MUTATE_PERMISSION, or DELETE_FORBIDDEN";
    }

    RiskLevel classify(std::string_view text, float& score_out, std::string& reason_out) const;

    void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) override;
    void reset() override {}
};

// Plugin 4: Persisted LinUCB contextual bandit adapting LoRA/ML/temp adjustments
class LinUCBControllerBandit final : public IDynamicMLPlugin {
public:
    static constexpr size_t NUM_ARMS = 6;
    static constexpr size_t CTX_DIM = 16;

    explicit LinUCBControllerBandit(float alpha = 0.35f);

    int id() const noexcept override { return 4; }
    std::string_view name() const noexcept override { return "LinUCBControllerBandit"; }
    std::string_view description() const noexcept override {
        return "Persisted LinUCB contextual bandit adapting LoRA mix, temp, and loop bias";
    }

    static const BanditArmProfile& arm_profile(int arm) noexcept;

    int select_arm(const std::array<float, CTX_DIM>& ctx, float* ucb_out = nullptr) const;
    void update(int arm, const std::array<float, CTX_DIM>& ctx, float reward);
    void adjust_reward(int arm, const std::array<float, CTX_DIM>& ctx, float old_reward, float new_reward);

    void set_forgetting_factor(float gamma) noexcept;
    float forgetting_factor() const noexcept;
    void set_thompson_sampling(bool enable, float v = 0.25f) noexcept;
    bool thompson_sampling_enabled() const noexcept;

    std::string serialize_state() const;
    bool restore_state(const std::string& bytes);
    bool save_state(const std::string& path) const;
    bool load_state(const std::string& path);

    void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) override;
    void reset() override;

    uint64_t total_updates() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_updates_;
    }

private:
    static constexpr size_t EXT_DIM = CTX_DIM + 1; // +1 intercept term at index CTX_DIM
    static constexpr double RIDGE_LAMBDA = 1.0;

    struct ArmState {
        std::array<double, EXT_DIM * EXT_DIM> A_data{}; // unregularized data Gram matrix
        std::array<double, EXT_DIM> b{};                // reward-weighted context sum
        uint64_t pulls = 0;
        mutable std::array<double, EXT_DIM * EXT_DIM> L{}; // cached Cholesky factor of A_data + lambda*I
        mutable std::array<double, EXT_DIM> theta{};       // cached ridge estimate
        mutable bool dirty = true;
    };

    static void refresh_arm_cache_locked(const ArmState& st) noexcept;

    mutable std::mutex mu_;
    float alpha_ = 0.35f;
    std::atomic<float> gamma_{0.99f};
    std::atomic<bool> thompson_enabled_{false};
    std::atomic<float> thompson_v_{0.25f};
    mutable uint64_t rng_state_ = 0x9E3779B97F4A7C15ULL;
    uint64_t total_updates_ = 0;
    std::array<ArmState, NUM_ARMS> arms_{};
};

// Plugin 5: Incremental Oja PCA projecting high-dim hidden states into 64-d signatures
class EpisodicPCACompressor final : public IDynamicMLPlugin {
public:
    explicit EpisodicPCACompressor(size_t out_dim = 64, float lr = 0.02f);

    int id() const noexcept override { return 5; }
    std::string_view name() const noexcept override { return "EpisodicPCACompressor"; }
    std::string_view description() const noexcept override {
        return "Incremental Oja PCA compressing hidden states into 64-d episodic signatures";
    }

    size_t out_dim() const noexcept { return out_dim_; }
    size_t in_dim() const noexcept { return in_dim_; }

    std::vector<float> compress_and_update(const float* hidden, size_t dim, bool update_basis = true);

    void evaluate(const DynamicMLInput& in, DynamicMLOutput& out) override;
    void reset() override;

private:
    void ensure_initialized_locked(size_t in_dim);
    void orthonormalize_locked();

    mutable std::mutex mu_;
    size_t in_dim_ = 0;
    size_t out_dim_ = 64;
    float lr_ = 0.02f;
    uint64_t steps_ = 0;
    std::vector<float> mean_;
    std::vector<float> basis_; // out_dim_ x in_dim_ (rows = principal directions)
};

// Online 10-bin ECE & exponentially-weighted Brier calibration monitor.
class OnlineCalibrator {
public:
    static constexpr size_t NUM_BINS = 10;
    static constexpr double GAMMA = 0.99;

    void observe(float predicted_prob, float actual_outcome);
    float ece() const noexcept;
    float brier_score() const noexcept;
    uint64_t count() const noexcept;
    bool is_degraded() const noexcept;
    float trust_scale() const noexcept;
    void reset();

private:
    float ece_locked() const noexcept;
    float brier_locked() const noexcept;

    mutable std::mutex mu_;
    std::array<double, NUM_BINS> bin_w_{};
    std::array<double, NUM_BINS> bin_p_{};
    std::array<double, NUM_BINS> bin_y_{};
    double brier_num_ = 0.0;
    double brier_den_ = 0.0;
    uint64_t count_ = 0;
};

// Online Expected Value of Computation (EVC) estimator for L1 vs L2+ loop depth.
class EvcLoopEstimator {
public:
    static constexpr double ALPHA = 0.12;

    void observe_turn(int loop_depth, float reward);
    float evaluate_evc(float loop_prob, float top1_margin, float chaos_score,
                       float cpu_cost) const noexcept;
    float l1_utility() const noexcept;
    float l2_utility() const noexcept;
    void reset();

private:
    mutable std::mutex mu_;
    double ema_r1_ = 0.5;
    double ema_r2_ = 0.5;
    uint64_t n1_ = 0;
    uint64_t n2_ = 0;
};

// Parallel orchestrator running all 6 swappable DynamicML plugins concurrently.
class DynamicMLManager {
public:
    DynamicMLManager();

    DynamicMLOutput run_parallel(const DynamicMLInput& in, int num_threads = 6);

    bool set_enabled(int plugin_id, bool on);
    bool set_enabled(std::string_view plugin_name, bool on);
    std::vector<PluginStatus> statuses() const;

    RidgeIntentCalibrator& ridge() noexcept { return *ridge_; }
    HybridSemanticRetriever& retriever() noexcept { return *retriever_; }
    ChaosAnomalyDetector& chaos() noexcept { return *chaos_; }
    ActionRiskClassifier& risk() noexcept { return *risk_; }
    LinUCBControllerBandit& bandit() noexcept { return *bandit_; }
    EpisodicPCACompressor& pca() noexcept { return *pca_; }
    OnlineCalibrator& calibrator() noexcept { return *calibrator_; }
    EvcLoopEstimator& evc() noexcept { return *evc_; }

    const RidgeIntentCalibrator& ridge() const noexcept { return *ridge_; }
    const HybridSemanticRetriever& retriever() const noexcept { return *retriever_; }
    const ChaosAnomalyDetector& chaos() const noexcept { return *chaos_; }
    const ActionRiskClassifier& risk() const noexcept { return *risk_; }
    const LinUCBControllerBandit& bandit() const noexcept { return *bandit_; }
    const EpisodicPCACompressor& pca() const noexcept { return *pca_; }
    const OnlineCalibrator& calibrator() const noexcept { return *calibrator_; }
    const EvcLoopEstimator& evc() const noexcept { return *evc_; }

    void reset_all();

private:
    std::unique_ptr<RidgeIntentCalibrator> ridge_;
    std::unique_ptr<HybridSemanticRetriever> retriever_;
    std::unique_ptr<ChaosAnomalyDetector> chaos_;
    std::unique_ptr<ActionRiskClassifier> risk_;
    std::unique_ptr<LinUCBControllerBandit> bandit_;
    std::unique_ptr<EpisodicPCACompressor> pca_;
    std::unique_ptr<OnlineCalibrator> calibrator_;
    std::unique_ptr<EvcLoopEstimator> evc_;
    std::array<IDynamicMLPlugin*, 6> plugins_{};
};

} // namespace yaver::ml
