#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace yaver::tts {

struct TTSStats {
    uint64_t clauses_enqueued = 0;
    uint64_t clauses_dropped = 0;
    uint64_t clauses_synthesized = 0;
    uint64_t samples_synthesized = 0;
    double last_synth_ms = 0.0;
    bool using_pipewire = false;
    bool using_alsa = false;
};

class RoboticTTS {
public:
    static constexpr int kSampleRate = 22050;
    static constexpr size_t kMaxQueuedClauses = 64;

    RoboticTTS();
    ~RoboticTTS();

    RoboticTTS(const RoboticTTS&) = delete;
    RoboticTTS& operator=(const RoboticTTS&) = delete;

    // Fast language filter: true on natural English prose, false on Turkish,
    // pure JSON, code blocks, or markup-only text.
    static bool is_likely_english(std::string_view text) noexcept;

    // Strips Markdown, fenced code blocks, <think>/<tool_call>/<tool_response>,
    // URLs; expands common abbreviations and integer numbers (0..999+).
    static std::string normalize_text(std::string_view text);

    // Pure deterministic synthesis to 22050 Hz mono signed 16-bit PCM.
    // Returns empty vector if normalized text has no speakable content.
    std::vector<int16_t> synthesize_to_pcm(std::string_view text) const;

    // Streaming API: feed generated tokens incrementally. Completed clauses
    // (. ! ? : ; \n or >=10 words on ',') are queued immediately if enabled
    // and detected as English.
    void feed_token(std::string_view token);

    // Flushes any remaining buffered text as a final clause.
    void flush();

    // Clears sticky markdown/tag stream filter state without interrupting active speech.
    void reset_parser_state();

    // Immediately clears queued speech and halts active playback.
    void stop_speaking();

    // Waits briefly until queued clauses finish synthesizing (useful for tests/shutdown).
    void wait_idle(int timeout_ms = 2000);

    // Enabled by default. Disabling immediately cancels queued & active speech.
    void set_enabled(bool enabled);
    bool is_enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    // Controls real audio device output via pw-cat / aplay. Set false in headless tests.
    void set_audio_output(bool allow_audio);
    bool audio_output_enabled() const noexcept { return audio_output_.load(std::memory_order_relaxed); }

    bool is_speaking() const noexcept { return speaking_.load(std::memory_order_relaxed); }
    float current_level() const noexcept { return current_level_.load(std::memory_order_relaxed); }
    TTSStats stats() const;

    // Debug/inspection helper: exact phoneme count for a word or short text.
    static size_t estimate_phoneme_count(std::string_view text);

private:
    void enqueue_clause_locked(std::string clause);
    void worker_loop();
    void play_pcm_pipe(const std::vector<int16_t>& pcm, uint64_t expected_epoch);
    void kill_active_player() noexcept;
    void signal_wake_pipe() noexcept;
    void drain_wake_pipe() noexcept;
    void emit_silent_level_envelope(const std::vector<int16_t>& pcm, uint64_t expected_epoch);
    void reset_stream_state_locked();
    void append_filtered_stream_locked(std::string_view token);
    void extract_ready_clauses_locked(bool force_all);

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::deque<std::string> queue_;

    // Streaming filter state (protected by mutex_)
    std::string raw_stream_buf_;
    std::string clause_buf_;
    bool in_code_fence_ = false;
    bool in_think_tag_ = false;
    bool in_tool_call_tag_ = false;
    bool in_tool_resp_tag_ = false;

    std::atomic<bool> enabled_{true};
    std::atomic<bool> audio_output_{true};
    std::atomic<bool> stop_worker_{false};
    std::atomic<bool> speaking_{false};
    std::atomic<bool> busy_processing_{false};
    std::atomic<float> current_level_{0.0f};
    std::atomic<uint64_t> epoch_{0};

    // Cached audio player binary resolved once in constructor (immutable afterward).
    std::string player_path_;
    bool player_is_pipewire_ = false;
    bool player_is_alsa_ = false;

    // Self-pipe for interrupting poll() immediately on epoch change or shutdown.
    int wake_read_fd_ = -1;
    int wake_write_fd_ = -1;

    // Active audio subprocess tracking
    std::mutex proc_mutex_;
    std::condition_variable proc_cv_;
    int active_pid_ = -1;
    int active_fd_ = -1;
    bool polling_fd_ = false;

    TTSStats stats_{};
    std::thread worker_;
};

} // namespace yaver::tts
