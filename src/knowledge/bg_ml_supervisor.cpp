#include "knowledge/bg_ml_supervisor.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

#if defined(__linux__)
#include <sched.h>
#endif

namespace yaver::knowledge {

namespace {

constexpr size_t kMaxObsQueue = 64;
constexpr size_t kMaxReplayBuf = 64;
constexpr size_t kMaxPrefetchQueryLen = 512;
constexpr size_t kMaxStateFileBytes = 1024u * 1024u;
constexpr int kMinIdleIntervalMs = 50;
constexpr int kMaxIdleIntervalMs = 3600000;

constexpr float kCusumAllowance = 0.05f;
constexpr float kCusumThreshold = 0.65f;
constexpr float kPhAllowance = 0.02f;
constexpr float kPhThreshold = 0.70f;
constexpr float kScaleMin = 0.65f;
constexpr float kScaleMax = 1.55f;

inline bool finite_in(float v, float lo, float hi) noexcept {
    return std::isfinite(v) && v >= lo && v <= hi;
}

inline double monotonic_wall_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double thread_cpu_sec() noexcept {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
    }
#endif
    return 0.0;
}

// Fast deterministic SplitMix64/xorshift64* PRNG (zero heap allocations).
inline uint64_t next_u64(uint64_t& state) noexcept {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline float next_unit_float(uint64_t& state) noexcept {
    // [0, 1) using top 24 bits
    return static_cast<float>(next_u64(state) >> 40) * (1.0f / 16777216.0f);
}

inline bool is_snapshot_healthy(const BgMlSnapshot& s) noexcept {
    if (!finite_in(s.cusum_stat, 0.0f, 1e4f)) return false;
    if (!finite_in(s.ph_stat, 0.0f, 1e4f)) return false;
    if (!finite_in(s.ema_reward, 0.0f, 1.0f)) return false;
    if (!finite_in(s.ema_latency_ms, 0.0f, 1e7f)) return false;
    if (!finite_in(s.ema_entropy, 0.0f, 100.0f)) return false;
    if (!finite_in(s.recommended_temp_delta, -0.5f, 0.5f)) return false;
    if (!finite_in(s.recommended_loop_bias, -1.0f, 1.0f)) return false;
    if (!finite_in(s.knowledge_weight, 0.25f, 3.0f)) return false;
    if (!std::isfinite(s.bg_cpu_ratio) || s.bg_cpu_ratio < 0.0 || s.bg_cpu_ratio > 1.0) return false;
    for (float v : s.source_priors) {
        if (!finite_in(v, 0.25f, 3.0f)) return false;
    }
    for (float v : s.lora_priors) {
        if (!finite_in(v, -1.0f, 1.0f)) return false;
    }
    for (float v : s.evolved_rerank_scales) {
        if (!finite_in(v, 0.4f, 2.5f)) return false;
    }
    return true;
}

inline bool features_finite(const RerankFeatures& f) noexcept {
    const auto arr = f.to_array();
    for (float v : arr) {
        if (!std::isfinite(v) || std::fabs(v) > 1e4f) return false;
    }
    return true;
}

// Evaluates candidate evolved_rerank_scales against the held-out validation tail of the
// replay buffer using direct calibrated probability Brier + BCE + unnormalized pairwise
// ranking loss. Avoids double-sigmoid and scale-invariant variance normalization traps.
float evaluate_scales_loss(const KnowledgeRerankerMLP& reranker,
                           const std::deque<std::pair<RerankFeatures, float>>& replay,
                           const std::array<float, 8>& scales) noexcept {
    const size_t n = replay.size();
    if (n < 4) return 1e6f;

    // Evaluate on the most recent held-out split (up to 40% of replay, min 4 samples)
    // so evolution measures out-of-sample generalization rather than memorized old rows.
    const size_t m = std::min(n, kMaxReplayBuf);
    const size_t start = (m >= 10) ? (m * 3u) / 5u : 0u;
    const size_t eval_n = m - start;
    if (eval_n < 2) return 1e6f;

    std::array<float, kMaxReplayBuf> probs{};
    std::array<float, kMaxReplayBuf> logits{};
    std::array<float, kMaxReplayBuf> targets{};

    double brier = 0.0;
    double bce = 0.0;
    for (size_t k = 0; k < eval_n; ++k) {
        const float p_raw = reranker.score(replay[start + k].first, &scales);
        if (!std::isfinite(p_raw)) return 1e6f;
        // reranker.score() ALREADY returns a probability in (0, 1) via fast_sigmoid(logit).
        const double p = std::clamp(static_cast<double>(p_raw), 1e-5, 1.0 - 1e-5);
        const double y = static_cast<double>(std::clamp(replay[start + k].second, 0.0f, 1.0f));
        probs[k] = static_cast<float>(p);
        logits[k] = static_cast<float>(std::log(p / (1.0 - p)));
        targets[k] = static_cast<float>(y);

        const double err = p - y;
        brier += err * err;
        bce += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
    }
    brier /= static_cast<double>(eval_n);
    bce /= static_cast<double>(eval_n);

    // Pairwise logistic ranking loss on unnormalized recovered logits (sensitive to real margin).
    double rank_loss = 0.0;
    size_t pairs = 0;
    for (size_t i = 0; i < eval_n; ++i) {
        for (size_t j = 0; j < eval_n; ++j) {
            if (targets[i] > targets[j] + 0.05f) {
                const double gap = std::clamp(static_cast<double>(logits[i]) - static_cast<double>(logits[j]), -16.0, 16.0);
                rank_loss += std::log1p(std::exp(-gap));
                ++pairs;
            }
        }
    }

    // L2 anchor on evolved continuous feature scales [0..3] toward neutral 1.0.
    double l2_anchor = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        const double d = static_cast<double>(scales[i]) - 1.0;
        l2_anchor += d * d;
    }
    l2_anchor /= 4.0;

    const double base_loss = (pairs > 0) ? (0.55 * (rank_loss / static_cast<double>(pairs)) + 0.45 * bce) : bce;
    return static_cast<float>(base_loss + 0.25 * brier + 0.03 * l2_anchor);
}

bool write_all_fd(int fd, const char* data, size_t len) noexcept {
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        written += static_cast<size_t>(n);
    }
    return true;
}

template <size_t N>
json::Value array_to_json(const std::array<float, N>& arr) {
    json::Value out = json::Value::make_array();
    for (float v : arr) {
        out.push_back(static_cast<double>(std::isfinite(v) ? v : 0.0f));
    }
    return out;
}

template <size_t N>
bool array_from_json(const json::Value& v,
                     std::array<float, N>& out,
                     float lo,
                     float hi) noexcept {
    if (!v.is_array() || v.as_array().size() != N) return false;
    std::array<float, N> tmp{};
    for (size_t i = 0; i < N; ++i) {
        const auto& elem = v[i];
        if (!elem.is_number()) return false;
        const double d = elem.as_number();
        if (!std::isfinite(d)) return false;
        tmp[i] = std::clamp(static_cast<float>(d), lo, hi);
    }
    out = tmp;
    return true;
}

bool read_finite_float(const json::Value& obj,
                       const char* key,
                       float& out,
                       float lo,
                       float hi) noexcept {
    if (!obj.contains(key)) return true; // optional for forward/backward compatibility
    const auto& v = obj.at(key);
    if (!v.is_number()) return false;
    const double d = v.as_number();
    if (!std::isfinite(d)) return false;
    out = std::clamp(static_cast<float>(d), lo, hi);
    return true;
}

uint64_t read_u64(const json::Value& obj, const char* key, uint64_t def) noexcept {
    if (!obj.contains(key)) return def;
    const auto& v = obj.at(key);
    if (!v.is_number()) return def;
    const int64_t n = v.as_int(static_cast<int64_t>(def));
    return n < 0 ? 0 : static_cast<uint64_t>(n);
}

} // namespace

BackgroundMLSupervisor::BackgroundMLSupervisor() {
    healthy_state_ = state_;
    published_.store(std::make_shared<const BgMlSnapshot>(state_), std::memory_order_release);
}

BackgroundMLSupervisor::~BackgroundMLSupervisor() {
    stop();
}

void BackgroundMLSupervisor::start(const Library04K* lib,
                                   KnowledgeRerankerMLP* reranker,
                                   int idle_interval_ms) {
    if (running_.load(std::memory_order_acquire)) {
        stop();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        lib_ = lib;
        reranker_ = reranker;
        idle_interval_ms_ = std::clamp(idle_interval_ms, kMinIdleIntervalMs, kMaxIdleIntervalMs);
        stop_req_.store(false, std::memory_order_relaxed);
    }

    running_.store(true, std::memory_order_release);
    worker_ = std::thread(&BackgroundMLSupervisor::worker_loop, this);
}

void BackgroundMLSupervisor::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_req_.store(true, std::memory_order_release);
        has_pending_prefetch_ = false;
        pending_prefetch_query_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    running_.store(false, std::memory_order_release);
}

std::shared_ptr<const BgMlSnapshot> BackgroundMLSupervisor::snapshot() const noexcept {
    return published_.load(std::memory_order_acquire);
}

void BackgroundMLSupervisor::notify_typing(std::string_view partial_input) {
    const size_t first = partial_input.find_first_not_of(" \t\n\r");
    if (first != std::string_view::npos) partial_input.remove_prefix(first);
    const bool useful = first != std::string_view::npos && partial_input.size() >= 4 &&
                        partial_input.front() != '/' && partial_input.size() <= kMaxPrefetchQueryLen;
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!useful || stop_req_.load(std::memory_order_relaxed)) {
            pending_prefetch_query_.clear();
            has_pending_prefetch_ = false;
            return;
        }
        wake = !has_pending_prefetch_;
        pending_prefetch_query_.assign(partial_input);
        has_pending_prefetch_ = true;
        prefetch_after_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
    }
    if (wake) cv_.notify_one();
}

void BackgroundMLSupervisor::observe_turn(const BgMlObservation& obs) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        process_observation_locked(obs);
        publish_snapshot_locked("turn");
        health_check_req_ = true;
    }
    cv_.notify_one();
}

void BackgroundMLSupervisor::notify_observation(BgMlObservation obs) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_req_.load(std::memory_order_relaxed)) return;
        if (obs_queue_.size() >= kMaxObsQueue) {
            obs_queue_.pop_front();
        }
        obs_queue_.push_back(std::move(obs));
    }
    cv_.notify_one();
}

void BackgroundMLSupervisor::trigger_health_check() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        health_check_req_ = true;
    }
    cv_.notify_one();
}

void BackgroundMLSupervisor::worker_loop() {
#if defined(__linux__)
    struct sched_param sp{};
    sp.sched_priority = 0;
    if (sched_setscheduler(0, SCHED_IDLE, &sp) != 0) {
        errno = 0;
        const int niceness = ::nice(19);
        (void)niceness;
    }
#endif

    double prev_wall = monotonic_wall_sec();
    double prev_cpu = thread_cpu_sec();
    double start_wall = prev_wall;
    double start_cpu = prev_cpu;

    for (;;) {
        std::string prefetch_q;
        bool do_prefetch = false;
        bool do_health = false;
        bool timed_out = false;
        std::deque<BgMlObservation> local_obs;
        const Library04K* lib_ptr = nullptr;

        {
            std::unique_lock<std::mutex> lk(mu_);
            using namespace std::chrono;
            const auto idle_at = steady_clock::now() + milliseconds(idle_interval_ms_);
            while (!stop_req_.load(std::memory_order_relaxed) && obs_queue_.empty() &&
                   !health_check_req_) {
                const auto now = steady_clock::now();
                timed_out = now >= idle_at;
                if (timed_out || (has_pending_prefetch_ && now >= prefetch_after_)) break;
                cv_.wait_until(lk, has_pending_prefetch_ ? std::min(idle_at, prefetch_after_) : idle_at);
            }

            if (stop_req_.load(std::memory_order_relaxed) && obs_queue_.empty()) break;
            lib_ptr = lib_;
            if (has_pending_prefetch_ && steady_clock::now() >= prefetch_after_) {
                prefetch_q = std::move(pending_prefetch_query_);
                pending_prefetch_query_.clear();
                has_pending_prefetch_ = false;
                do_prefetch = true;
            }

            if (!obs_queue_.empty()) {
                local_obs.swap(obs_queue_);
            }

            if (health_check_req_ || timed_out) {
                health_check_req_ = false;
                do_health = true;
            }
        }

        // Perform predictive prefetching outside mu_ so callers never block on decompression.
        bool did_prefetch = false;
        if (do_prefetch && lib_ptr && lib_ptr->is_loaded() && prefetch_q.size() >= 4) {
            lib_ptr->prefetch_blocks_for_query(prefetch_q, 3);
            did_prefetch = true;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            // Finish the accepted batch even if stop() raced with decompression.
            ++state_.ticks;
            std::string_view event_label = "tick";

            if (did_prefetch) {
                ++state_.prefetches_completed;
                event_label = "prefetch";
            }

            if (!local_obs.empty()) {
                for (const auto& obs : local_obs) {
                    process_observation_locked(obs);
                }
                event_label = state_.drift_detected ? "drift_adapted" : "observation";
            }

            if (do_health || !local_obs.empty()) {
                const uint64_t heals_before = state_.heals_performed;
                const uint64_t evols_before = state_.evolutions_accepted;
                run_health_and_evolution_locked();
                if (state_.heals_performed > heals_before) {
                    event_label = "healed";
                } else if (state_.evolutions_accepted > evols_before) {
                    event_label = "evolved";
                } else if (local_obs.empty() && !did_prefetch) {
                    event_label = "health_tick";
                }
            }

            // Self-measure thread CPU ratio against real wall elapsed time.
            const double wall_now = monotonic_wall_sec();
            const double cpu_now = thread_cpu_sec();
            const double dwall = wall_now - prev_wall;
            const double dcpu = std::max(0.0, cpu_now - prev_cpu);
            const double total_wall = wall_now - start_wall;
            const double total_cpu = std::max(0.0, cpu_now - start_cpu);
            if (dwall > 1e-6) {
                const double inst = std::clamp(dcpu / dwall, 0.0, 1.0);
                const double cum = (total_wall > 1e-6) ? std::clamp(total_cpu / total_wall, 0.0, 1.0) : inst;
                // Time-weighted exponential decay so long idle sleeps accurately decay burst readings.
                const double decay = std::exp(-dwall / 1.5);
                const double decayed = decay * state_.bg_cpu_ratio + (1.0 - decay) * inst;
                state_.bg_cpu_ratio = (state_.ticks <= 1) ? cum : std::min(decayed, std::max(cum, inst));
                prev_wall = wall_now;
                prev_cpu = cpu_now;
            }

            publish_snapshot_locked(event_label);
        }
    }
}

void BackgroundMLSupervisor::process_observation_locked(const BgMlObservation& obs) {
    ++state_.observations;

    bool had_bad_input = false;
    float reward = obs.reward;
    if (!std::isfinite(reward)) {
        reward = state_.ema_reward;
        had_bad_input = true;
    }
    reward = std::clamp(reward, 0.0f, 1.0f);

    float latency = obs.latency_ms;
    if (!std::isfinite(latency)) {
        latency = state_.ema_latency_ms;
        had_bad_input = true;
    }
    latency = std::clamp(latency, 0.0f, 600000.0f);

    float entropy = obs.token_entropy;
    if (!std::isfinite(entropy)) {
        entropy = state_.ema_entropy;
        had_bad_input = true;
    }
    entropy = std::clamp(entropy, 0.0f, 20.0f);

    if (had_bad_input) {
        ++state_.heals_performed;
    }

    // 1. Update EMAs (slightly faster warm-up during first 8 observations).
    const float alpha = (state_.observations <= 8) ? 0.20f : 0.10f;
    state_.ema_reward = (1.0f - alpha) * state_.ema_reward + alpha * reward;
    state_.ema_latency_ms = (1.0f - alpha) * state_.ema_latency_ms + alpha * latency;
    state_.ema_entropy = (1.0f - alpha) * state_.ema_entropy + alpha * entropy;

    // 2. Gentle online source & LoRA prior updates.
    adjust_source_locked(obs.top_source, reward);

    // [0]: tools, [1]: code/popup, [2]: multilingual/general, [3]: verify
    if (!obs.tool_ok) {
        state_.lora_priors[0] = std::clamp(state_.lora_priors[0] - 0.03f, -0.5f, 0.5f);
        state_.lora_priors[3] = std::clamp(state_.lora_priors[3] + 0.04f, -0.5f, 0.5f);
    } else if (reward > 0.55f) {
        state_.lora_priors[0] = std::clamp(state_.lora_priors[0] + 0.015f, -0.5f, 0.5f);
    }
    if (obs.popup_used) {
        state_.lora_priors[1] = std::clamp(state_.lora_priors[1] + (reward - 0.45f) * 0.05f, -0.5f, 0.5f);
    }
    if (obs.had_followup) {
        state_.lora_priors[3] = std::clamp(state_.lora_priors[3] + 0.025f, -0.5f, 0.5f);
    } else {
        state_.lora_priors[3] *= 0.98f;
    }
    state_.lora_priors[2] *= 0.99f;

    // 3. Two-sided CUSUM + Page-Hinkley concept-drift detectors on reward stream.
    const float residual = reward - ph_mean_;
    cusum_pos_ = std::max(0.0f, cusum_pos_ + (residual - kCusumAllowance));
    cusum_neg_ = std::max(0.0f, cusum_neg_ + (-residual - kCusumAllowance));
    state_.cusum_stat = std::max(cusum_pos_, cusum_neg_);

    ph_cum_ += (ph_mean_ - reward - kPhAllowance);
    ph_min_ = std::min(ph_min_, ph_cum_);
    state_.ph_stat = ph_cum_ - ph_min_;

    // Update slow baseline mean after computing residuals so regime jumps stand out.
    ph_mean_ = std::clamp(0.95f * ph_mean_ + 0.05f * reward, 0.05f, 0.95f);

    const bool cusum_trip = state_.cusum_stat > kCusumThreshold;
    const bool ph_trip = state_.ph_stat > kPhThreshold;

    if (cusum_trip || ph_trip) {
        state_.drift_detected = true;

        // Softly decay stale source & LoRA biases back toward neutral.
        for (float& sp : state_.source_priors) {
            sp = 1.0f + (sp - 1.0f) * 0.5f;
        }
        for (float& lp : state_.lora_priors) {
            lp *= 0.5f;
        }

        const bool negative_drift = (cusum_neg_ >= cusum_pos_) || ph_trip;
        if (negative_drift) {
            // On quality degradation, sharpen decoding (lower temperature) and increase
            // reasoning loop bias rather than adding randomness.
            state_.recommended_temp_delta = std::clamp(state_.recommended_temp_delta - 0.06f, -0.20f, 0.15f);
            state_.recommended_loop_bias = std::clamp(state_.recommended_loop_bias + 0.10f, -0.35f, 0.45f);
        } else {
            state_.recommended_temp_delta = std::clamp(state_.recommended_temp_delta + 0.02f, -0.20f, 0.15f);
            state_.recommended_loop_bias = std::clamp(state_.recommended_loop_bias - 0.05f, -0.35f, 0.45f);
        }

        // Reset sequential change-point accumulators cleanly and re-anchor ph_mean_
        // to the post-change EMA so the detector tracks the new regime properly.
        cusum_pos_ = 0.0f;
        cusum_neg_ = 0.0f;
        ph_cum_ = 0.0f;
        ph_min_ = 0.0f;
        ph_mean_ = std::clamp(state_.ema_reward, 0.10f, 0.90f);
    } else {
        // Never wipe a live drift flag on a repaired NaN/Inf observation or a single low-residual step;
        // clear only when the reward stream genuinely stabilizes close to baseline.
        if (!had_bad_input &&
            std::fabs(residual) < 0.12f &&
            state_.cusum_stat < kCusumThreshold * 0.25f &&
            state_.ph_stat < kPhThreshold * 0.25f) {
            state_.drift_detected = false;
        }
        // Gently revert recommendations toward neutral during stable periods.
        state_.recommended_temp_delta *= 0.95f;
        state_.recommended_loop_bias *= 0.95f;
        if (obs.active_loop_depth >= 2 && latency > 12000.0f) {
            state_.recommended_loop_bias = std::clamp(state_.recommended_loop_bias - 0.02f, -0.35f, 0.45f);
        }
    }

    // 4. Online reranker feedback + bounded replay buffer for evolutionary shadow eval.
    for (const auto& [feat, raw_target] : obs.rerank_feedback) {
        learn_reference_locked(feat, raw_target);
    }
}

void BackgroundMLSupervisor::learn_reference_locked(const RerankFeatures& feat, float raw_target) {
    if (!features_finite(feat) || !std::isfinite(raw_target)) {
        ++state_.heals_performed;
        return;
    }
    const float target = std::clamp(raw_target, 0.0f, 1.0f);
    // Pass active evolved_rerank_scales to eliminate train/serve skew.
    if (reranker_) reranker_->update_feedback(feat, target, 0.025f, &state_.evolved_rerank_scales);
    if (replay_buf_.size() >= kMaxReplayBuf) replay_buf_.pop_front();
    replay_buf_.emplace_back(feat, target);
}

void BackgroundMLSupervisor::adjust_source_locked(int source, float reward) {
    if (source < 0 || source >= static_cast<int>(state_.source_priors.size())) return;
    float& prior = state_.source_priors[static_cast<size_t>(source)];
    prior = std::clamp(prior + (reward - 0.5f) * 0.08f, 0.55f, 1.65f);
    state_.knowledge_weight = std::clamp(state_.knowledge_weight + (reward - 0.5f) * 0.04f, 0.60f, 1.50f);
}

void BackgroundMLSupervisor::rate_reference(int source, const RerankFeatures& features, bool helpful) {
    if (source < 0 || source >= 4 || !features_finite(features)) return;
    const float target = helpful ? 1.0f : 0.0f;
    std::lock_guard<std::mutex> lk(mu_);
    // A reference rating says nothing about tool success, latency or generation quality.
    learn_reference_locked(features, target);
    adjust_source_locked(source, target);
    publish_snapshot_locked("reference_rating");
}

void BackgroundMLSupervisor::run_health_and_evolution_locked() {
    // 1. Self-healing watchdog on internal supervisor state.
    const bool detectors_ok = finite_in(ph_mean_, 0.0f, 1.0f) &&
                              finite_in(ph_min_, -1e4f, 1e4f) &&
                              finite_in(ph_cum_, -1e4f, 1e4f) &&
                              finite_in(cusum_pos_, 0.0f, 1e4f) &&
                              finite_in(cusum_neg_, 0.0f, 1e4f);

    if (!is_snapshot_healthy(state_) || !detectors_ok) {
        const uint64_t gen = state_.generation;
        const uint64_t ticks = state_.ticks;
        const uint64_t obs = state_.observations;
        const uint64_t heals = state_.heals_performed;
        const uint64_t evol_acc = state_.evolutions_accepted;
        const uint64_t evol_test = state_.evolutions_tested;
        const uint64_t prefetches = state_.prefetches_completed;
        const double cpu_ratio = std::isfinite(state_.bg_cpu_ratio) ? std::clamp(state_.bg_cpu_ratio, 0.0, 1.0) : 0.0;

        state_ = is_snapshot_healthy(healthy_state_) ? healthy_state_ : BgMlSnapshot{};
        state_.generation = gen;
        state_.ticks = ticks;
        state_.observations = obs;
        state_.heals_performed = heals + 1;
        state_.evolutions_accepted = evol_acc;
        state_.evolutions_tested = evol_test;
        state_.prefetches_completed = prefetches;
        state_.bg_cpu_ratio = cpu_ratio;

        ph_mean_ = 0.5f;
        ph_min_ = 0.0f;
        ph_cum_ = 0.0f;
        cusum_pos_ = 0.0f;
        cusum_neg_ = 0.0f;
        shadow_ = ShadowCandidate{};
    }

    // 2. Reranker health watchdog (delta-based so return convention is never ambiguous).
    if (reranker_) {
        const uint64_t heals_before = reranker_->heals();
        (void)reranker_->health_check_and_heal();
        const uint64_t heals_after = reranker_->heals();
        if (heals_after > heals_before) {
            state_.heals_performed += (heals_after - heals_before);
        } else {
            reranker_->commit_healthy_snapshot();
        }
    }

    // 3. Shadow-candidate evolutionary optimization of continuous reranker feature scales [0..3].
    //    One-hot source indicator slots [4..7] stay anchored at 1.0f.
    if (reranker_ && replay_buf_.size() >= 6) {
        for (size_t i = 4; i < 8; ++i) state_.evolved_rerank_scales[i] = 1.0f;
        const float cur_loss = evaluate_scales_loss(*reranker_, replay_buf_, state_.evolved_rerank_scales);

        if (std::isfinite(cur_loss) && cur_loss < 1e5f) {
            std::array<float, 8> cand = state_.evolved_rerank_scales;
            const size_t num_mut = 1u + static_cast<size_t>(next_u64(rng_state_) % 2u);
            for (size_t k = 0; k < num_mut; ++k) {
                const size_t idx = static_cast<size_t>(next_u64(rng_state_) % 4u);
                // Irwin-Hall approx-Gaussian centered at 0, scaled gently to ~[-0.09, +0.09].
                const float g = (next_unit_float(rng_state_) + next_unit_float(rng_state_) +
                                 next_unit_float(rng_state_) - 1.5f) * 0.06f;
                cand[idx] = std::clamp(cand[idx] + g, kScaleMin, kScaleMax);
            }

            const float cand_loss = evaluate_scales_loss(*reranker_, replay_buf_, cand);
            ++state_.evolutions_tested;

            shadow_.scales = cand;
            shadow_.sum_score = -cand_loss;
            shadow_.trials += 1;
            shadow_.active = true;

            if (std::isfinite(cand_loss) && cand_loss + 1e-4f < cur_loss) {
                state_.evolved_rerank_scales = cand;
                ++state_.evolutions_accepted;
            }
        }
    }

    // 4. Refresh healthy checkpoint after clean verification.
    if (is_snapshot_healthy(state_)) {
        healthy_state_ = state_;
    }
}

void BackgroundMLSupervisor::publish_snapshot_locked(std::string_view event_label) {
    ++state_.generation;
    state_.last_event.assign(event_label.data(), event_label.size());
    published_.store(std::make_shared<const BgMlSnapshot>(state_), std::memory_order_release);
}

json::Value BackgroundMLSupervisor::to_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    json::Value root = json::Value::make_object();
    root["version"] = 1;
    root["generation"] = static_cast<double>(state_.generation);
    root["ticks"] = static_cast<double>(state_.ticks);
    root["observations"] = static_cast<double>(state_.observations);
    root["heals_performed"] = static_cast<double>(state_.heals_performed);
    root["evolutions_accepted"] = static_cast<double>(state_.evolutions_accepted);
    root["evolutions_tested"] = static_cast<double>(state_.evolutions_tested);
    root["prefetches_completed"] = static_cast<double>(state_.prefetches_completed);

    root["drift_detected"] = state_.drift_detected;
    root["cusum_stat"] = static_cast<double>(state_.cusum_stat);
    root["ph_stat"] = static_cast<double>(state_.ph_stat);
    root["ema_reward"] = static_cast<double>(state_.ema_reward);
    root["ema_latency_ms"] = static_cast<double>(state_.ema_latency_ms);
    root["ema_entropy"] = static_cast<double>(state_.ema_entropy);

    root["recommended_temp_delta"] = static_cast<double>(state_.recommended_temp_delta);
    root["recommended_loop_bias"] = static_cast<double>(state_.recommended_loop_bias);
    root["knowledge_weight"] = static_cast<double>(state_.knowledge_weight);

    root["source_priors"] = array_to_json(state_.source_priors);
    root["lora_priors"] = array_to_json(state_.lora_priors);
    root["evolved_rerank_scales"] = array_to_json(state_.evolved_rerank_scales);

    // Only numeric ranking signals are retained, never the query or reference text.
    auto replay = json::Value::make_array();
    for (const auto& [features, reward] : replay_buf_) {
        auto row = array_to_json(features.to_array());
        row.push_back(static_cast<double>(reward));
        replay.push_back(std::move(row));
    }
    root["replay"] = std::move(replay);
    root["bg_cpu_ratio"] = state_.bg_cpu_ratio;
    root["last_event"] = state_.last_event;

    root["ph_mean"] = static_cast<double>(ph_mean_);
    root["ph_min"] = static_cast<double>(ph_min_);
    root["ph_cum"] = static_cast<double>(ph_cum_);
    root["cusum_pos"] = static_cast<double>(cusum_pos_);
    root["cusum_neg"] = static_cast<double>(cusum_neg_);
    root["rng_state"] = static_cast<double>(rng_state_ & 0x1FFFFFFFFFFFFFULL);
    return root;
}

bool BackgroundMLSupervisor::from_json(const json::Value& v) {
    if (!v.is_object()) return false;

    BgMlSnapshot loaded{};
    loaded.generation = read_u64(v, "generation", 0);
    loaded.ticks = read_u64(v, "ticks", 0);
    loaded.observations = read_u64(v, "observations", 0);
    loaded.heals_performed = read_u64(v, "heals_performed", 0);
    loaded.evolutions_accepted = read_u64(v, "evolutions_accepted", 0);
    loaded.evolutions_tested = read_u64(v, "evolutions_tested", 0);
    loaded.prefetches_completed = read_u64(v, "prefetches_completed", 0);
    loaded.drift_detected = v.get_bool("drift_detected", false);

    if (!read_finite_float(v, "cusum_stat", loaded.cusum_stat, 0.0f, 1e4f)) return false;
    if (!read_finite_float(v, "ph_stat", loaded.ph_stat, 0.0f, 1e4f)) return false;
    if (!read_finite_float(v, "ema_reward", loaded.ema_reward, 0.0f, 1.0f)) return false;
    if (!read_finite_float(v, "ema_latency_ms", loaded.ema_latency_ms, 0.0f, 1e7f)) return false;
    if (!read_finite_float(v, "ema_entropy", loaded.ema_entropy, 0.0f, 100.0f)) return false;
    if (!read_finite_float(v, "recommended_temp_delta", loaded.recommended_temp_delta, -0.5f, 0.5f)) return false;
    if (!read_finite_float(v, "recommended_loop_bias", loaded.recommended_loop_bias, -1.0f, 1.0f)) return false;
    if (!read_finite_float(v, "knowledge_weight", loaded.knowledge_weight, 0.25f, 3.0f)) return false;

    if (v.contains("source_priors") &&
        !array_from_json(v.at("source_priors"), loaded.source_priors, 0.25f, 3.0f)) {
        return false;
    }
    if (v.contains("lora_priors") &&
        !array_from_json(v.at("lora_priors"), loaded.lora_priors, -1.0f, 1.0f)) {
        return false;
    }
    if (v.contains("evolved_rerank_scales") &&
        !array_from_json(v.at("evolved_rerank_scales"), loaded.evolved_rerank_scales, kScaleMin, kScaleMax)) {
        return false;
    }

    if (v.contains("bg_cpu_ratio")) {
        const auto& c = v.at("bg_cpu_ratio");
        if (!c.is_number() || !std::isfinite(c.as_number())) return false;
        loaded.bg_cpu_ratio = std::clamp(c.as_number(), 0.0, 1.0);
    }
    loaded.last_event = v.get_string("last_event", "loaded");

    float ph_mean = 0.5f;
    float ph_min = 0.0f;
    float ph_cum = 0.0f;
    float cusum_pos = 0.0f;
    float cusum_neg = 0.0f;
    if (!read_finite_float(v, "ph_mean", ph_mean, 0.0f, 1.0f)) return false;
    if (!read_finite_float(v, "ph_min", ph_min, -1e4f, 1e4f)) return false;
    if (!read_finite_float(v, "ph_cum", ph_cum, -1e4f, 1e4f)) return false;
    if (!read_finite_float(v, "cusum_pos", cusum_pos, 0.0f, 1e4f)) return false;
    if (!read_finite_float(v, "cusum_neg", cusum_neg, 0.0f, 1e4f)) return false;

    bool has_rng = false;
    uint64_t parsed_rng = 0;
    if (v.contains("rng_state")) {
        parsed_rng = read_u64(v, "rng_state", 0);
        has_rng = (parsed_rng != 0);
    }

    decltype(replay_buf_) replay;
    if (v.contains("replay")) {
        const auto& rows = v.at("replay");
        if (!rows.is_array() || rows.as_array().size() > kMaxReplayBuf) return false;
        for (const auto& row : rows.as_array()) {
            std::array<float, RerankFeatures::kDim> values{};
            if (!row.is_array() || row.as_array().size() != values.size() + 1) return false;
            for (size_t i = 0; i < values.size(); ++i) {
                if (!row[i].is_number() || !std::isfinite(row[i].as_number()) ||
                    std::fabs(row[i].as_number()) > 1e4) return false;
                values[i] = static_cast<float>(row[i].as_number());
            }
            const double reward = row[values.size()].as_number(-1);
            if (!std::isfinite(reward) || reward < 0 || reward > 1) return false;
            replay.emplace_back(RerankFeatures::from_array(values), static_cast<float>(reward));
        }
    }
    if (!is_snapshot_healthy(loaded)) return false;

    std::lock_guard<std::mutex> lk(mu_);
    replay_buf_ = std::move(replay);
    state_ = std::move(loaded);
    healthy_state_ = state_;
    ph_mean_ = ph_mean;
    ph_min_ = ph_min;
    ph_cum_ = ph_cum;
    cusum_pos_ = cusum_pos;
    cusum_neg_ = cusum_neg;
    if (has_rng) rng_state_ = parsed_rng;
    publish_snapshot_locked("loaded");
    return true;
}

bool BackgroundMLSupervisor::save_state(const std::string& path) const {
    if (path.empty()) return false;

    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) return false;
    }

    const std::string payload = json::dump(to_json(), 2) + "\n";
    const std::string tmp_path = path + ".tmp";

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;

    const bool ok_write = write_all_fd(fd, payload.data(), payload.size());
    const bool ok_sync = ok_write && (::fsync(fd) == 0);
    const bool ok_close = (::close(fd) == 0);
    if (!ok_write || !ok_sync || !ok_close) {
        return false;
    }

    return ::rename(tmp_path.c_str(), path.c_str()) == 0;
}

bool BackgroundMLSupervisor::load_state(const std::string& path) {
    if (path.empty()) return false;

    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }
    if (st.st_size <= 0 || static_cast<size_t>(st.st_size) > kMaxStateFileBytes) {
        return false;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string content = oss.str();

    json::Value v;
    if (!json::parse(content, v, nullptr)) {
        return false;
    }
    return from_json(v);
}

} // namespace yaver::knowledge
