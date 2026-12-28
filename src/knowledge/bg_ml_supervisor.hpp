#pragma once

#include "knowledge/knowledge_ml.hpp"
#include "knowledge/library04k.hpp"
#include "tools/mini_json.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace yaver::knowledge {

// Lock-free immutable snapshot published by BackgroundMLSupervisor.
// Inference, retrieval, and TUI paths read snapshot() with zero locks and zero stalls.
struct BgMlSnapshot {
    uint64_t generation = 0;
    uint64_t ticks = 0;
    uint64_t observations = 0;
    uint64_t heals_performed = 0;
    uint64_t evolutions_accepted = 0;
    uint64_t evolutions_tested = 0;
    uint64_t prefetches_completed = 0;

    bool drift_detected = false;
    float cusum_stat = 0.0f;
    float ph_stat = 0.0f;
    float ema_reward = 0.5f;
    float ema_latency_ms = 0.0f;
    float ema_entropy = 0.0f;

    float recommended_temp_delta = 0.0f;
    float recommended_loop_bias = 0.0f;
    float knowledge_weight = 1.0f;

    std::array<float, 4> source_priors = {1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> lora_priors = {0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 8> evolved_rerank_scales = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    double bg_cpu_ratio = 0.0; // self-measured thread CPU / wall time
    std::string last_event = "init";
};

struct BgMlObservation {
    std::string query;
    float reward = 0.5f; // [0..1]
    float latency_ms = 0.0f;
    float token_entropy = 0.0f;
    int active_loop_depth = 1;
    int top_source = -1; // -1 none, else SourceKind
    bool tool_ok = true;
    bool popup_used = false;
    bool had_followup = false;
    std::vector<std::pair<RerankFeatures, float>> rerank_feedback;
};

// Always-on, ultra-low-resource (<0.05% idle CPU) self-healing & evolving background ML daemon.
// Runs on a single SCHED_IDLE / nice(+19) condvar-parked thread:
//   1. Predictive Library04K block prefetching on typing/query hints (bounded LRU).
//   2. CUSUM + Page-Hinkley concept-drift detection on reward/latency/entropy streams.
//   3. NaN/Inf/collapse self-healing watchdog + automatic rollback to healthy checkpoints.
//   4. Shadow-candidate evolutionary mutation/selection of reranker & routing hyperparameters.
//   5. Atomic JSON state persistence across continuous Jarvis restarts.
class BackgroundMLSupervisor {
public:
    BackgroundMLSupervisor();
    ~BackgroundMLSupervisor();

    BackgroundMLSupervisor(const BackgroundMLSupervisor&) = delete;
    BackgroundMLSupervisor& operator=(const BackgroundMLSupervisor&) = delete;

    void start(const Library04K* lib = nullptr,
               KnowledgeRerankerMLP* reranker = nullptr,
               int idle_interval_ms = 15000);
    void stop();

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    // Wait-free/lock-free read of the latest published immutable snapshot.
    std::shared_ptr<const BgMlSnapshot> snapshot() const noexcept;

    // Non-blocking event hooks (O(1), never stall UI or token decode).
    void notify_typing(std::string_view partial_input);
    void notify_observation(BgMlObservation obs);
    void trigger_health_check();

    // Apply the turn before the app checkpoints its state. Expensive evolution stays off-thread.
    void observe_turn(const BgMlObservation& obs);
    void rate_reference(int source, const RerankFeatures& features, bool helpful);

    bool save_state(const std::string& path) const;
    bool load_state(const std::string& path);
    json::Value to_json() const;
    bool from_json(const json::Value& v);

private:
    struct ShadowCandidate {
        std::array<float, 8> scales = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        float sum_score = 0.0f;
        uint32_t trials = 0;
        bool active = false;
    };

    void worker_loop();
    void learn_reference_locked(const RerankFeatures& features, float target);
    void adjust_source_locked(int source, float reward);
    void process_observation_locked(const BgMlObservation& obs);
    void run_health_and_evolution_locked();
    void publish_snapshot_locked(std::string_view event_label);

    const Library04K* lib_ = nullptr;
    KnowledgeRerankerMLP* reranker_ = nullptr;
    int idle_interval_ms_ = 15000;

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_req_{false};
    std::thread worker_;

    mutable std::mutex mu_;
    std::condition_variable cv_;

    std::chrono::steady_clock::time_point prefetch_after_{};
    std::string pending_prefetch_query_;
    bool has_pending_prefetch_ = false;
    bool health_check_req_ = false;
    std::deque<BgMlObservation> obs_queue_;

    // Internal mutable ML state (protected by mu_)
    BgMlSnapshot state_{};
    BgMlSnapshot healthy_state_{};
    float ph_mean_ = 0.5f;
    float ph_min_ = 0.0f;
    float ph_cum_ = 0.0f;
    float cusum_pos_ = 0.0f;
    float cusum_neg_ = 0.0f;
    uint64_t rng_state_ = 0x9E3779B97F4A7C15ULL;
    ShadowCandidate shadow_{};
    std::deque<std::pair<RerankFeatures, float>> replay_buf_;

    // Published immutable snapshot (C++20 atomic shared_ptr)
    std::atomic<std::shared_ptr<const BgMlSnapshot>> published_;
};

} // namespace yaver::knowledge
