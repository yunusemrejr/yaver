#pragma once

#include "tui/mascot.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

struct termios;

namespace yaver::tui {

struct TuiTelemetry {
    bool online = false;
    bool voice_enabled = true;
    bool voice_speaking = false;
    float voice_level = 0.0f;
    int loop_pass = 1; // 1 => L1, 2 => L2
    uint64_t total_turns = 0;
    float tokens_per_sec = 0.0f;

    // Parallel Dynamic LoRA weights: [tools, code, tr-en, verify]
    std::array<float, 4> lora_weights{0.10f, 0.15f, 0.05f, 0.10f};

    // Parallel DynamicML plugins (6 plugins)
    std::array<bool, 6> ml_plugin_active{true, true, true, true, true, true};
    std::array<std::string, 6> ml_plugin_names{
        "RidgeProb", "HybridRAG", "ChaosDet", "RiskGuard", "LinUCBArm", "EpisodPCA"
    };
    float chaos_score = 0.0f;

    // Continuous context & neural engines
    uint32_t kv_used = 0;
    uint32_t kv_cap = 4096;
    uint32_t kv_sinks = 4;
    float temperature = 0.60f;
    float top_p = 0.90f;
    uint32_t sandbox_files = 0;
    uint32_t bridged_files = 0;
    uint32_t living_docs = 0;
    uint32_t kb_docs = 0;
    uint32_t open_popups = 0;
    uint64_t bg_ml_ticks = 0;
    bool busy_streaming = false;
    std::string cpu_mode = "balanced";

    MascotState mascot_state = MascotState::IDLE;
    std::string status_note;
};

enum class MessageRole : uint8_t {
    USER = 0,
    ASSISTANT = 1,
    THINK = 2,
    TOOL_CALL = 3,
    TOOL_RESPONSE = 4,
    SYSTEM = 5,
    DELETE_SHIELD = 6,
    LIVE_MERGE = 7,
};

struct ChatMessage {
    MessageRole role = MessageRole::ASSISTANT;
    std::string title;
    std::string content;
    std::string manual_command; // Copyable command shown on DELETE_SHIELD cards
    bool collapsed = false;     // Used for collapsible <think> blocks
    std::string timestamp;
};

struct PermissionRequest {
    bool active = false;
    std::string action_type; // e.g. EDIT_FILE, WRITE_FILE, BRIDGE_APPLY, RUN_COMMAND
    std::string target_path;
    std::string preview;     // Colored unified diff or shell command preview
};

struct TuiCallbacks {
    std::function<void(const std::string& text)> on_submit;
    std::function<void(const std::string& draft)> on_input_change;
    std::function<void(bool allowed)> on_permission_decision;
    std::function<void()> on_interrupt;
    std::function<void()> on_quit;
};

class YaverTui {
public:
    static constexpr int kHudMinWidth = 104;
    static constexpr int kHudWidth = 30;
    static constexpr int kTargetFps = 16;

    YaverTui();
    ~YaverTui();

    YaverTui(const YaverTui&) = delete;
    YaverTui& operator=(const YaverTui&) = delete;

    // Lifecycle for interactive raw-TTY session
    bool start();
    void stop();
    bool is_running() const noexcept { return active_; }

    // Non-blocking / event-driven poll of stdin + eventfd wakeup & resize signal;
    // renders frame ONLY when dirty or mascot animation cadence advances.
    // Returns false when quit requested (e.g. Ctrl+Q or callback sets stop).
    bool poll_once(int timeout_ms = 250);

    // Wakes a sleeping poll_once() immediately from any background thread (O(1), signal-safe).
    void wake() noexcept;

    // Force immediate differential flush to stdout if active
    void render_now();

    // Thread-safe state mutators (may be called from turn worker / popup / ML threads)
    void set_telemetry(const TuiTelemetry& t);
    TuiTelemetry telemetry() const;

    void add_message(ChatMessage msg);
    void append_to_last_assistant(std::string_view delta);
    void toggle_think_blocks();
    void clear_messages();

    void set_permission_request(const PermissionRequest& req);
    void clear_permission_request();
    PermissionRequest permission_request() const;

    void set_hud_visible(bool visible) noexcept { hud_visible_ = visible; }
    bool hud_visible() const noexcept { return hud_visible_; }
    void toggle_hud() noexcept { hud_visible_ = !hud_visible_; }

    void scroll_by(int delta_lines) noexcept;
    void scroll_to_bottom() noexcept { scroll_offset_ = 0; }

    void set_input_text(std::string text);
    const std::string& input_text() const noexcept { return input_buf_; }

    void set_callbacks(TuiCallbacks cb) { callbacks_ = std::move(cb); }

    // Deterministic offscreen renderer for tests and previews (no TTY required).
    // Returns rows joined with '\n'.
    std::string render_snapshot_ansi(int cols, int rows) const;
    std::vector<std::string> render_lines(int cols, int rows) const;

    // Public UTF-8 / ANSI helpers (also handy for unit tests)
    static int utf8_visual_width(std::string_view text) noexcept;
    static std::string pad_or_clip_ansi(std::string_view s, int target_cols);

    void advance_tick() noexcept { ++tick_; }
    uint64_t tick() const noexcept { return tick_; }

private:
    void query_terminal_size(int& cols, int& rows) const noexcept;
    void handle_input_bytes(const char* buf, size_t n);
    void handle_escape_seq(std::string_view seq);
    void handle_key_byte(unsigned char c);
    void deny_pending_escape();
    void handle_utf8_insert(std::string_view utf8_bytes);
    void move_cursor_left();
    void move_cursor_right();
    void delete_prev_char();
    void delete_curr_char();
    void delete_prev_word();
    void history_prev();
    void history_next();
    void autocomplete_slash();

    std::vector<std::string> build_header(int cols, const TuiTelemetry& tel) const;
    std::vector<std::string> build_hud_rail(int inner_h, const TuiTelemetry& tel, bool perm_active) const;
    const std::vector<std::string>& get_cached_chat_lines_locked(int width) const;
    std::vector<std::string> build_composer(int cols, const TuiTelemetry& tel) const;
    void overlay_permission_modal(std::vector<std::string>& frame, int cols, int rows,
                                  const PermissionRequest& perm) const;

    mutable std::mutex state_mu_;
    TuiTelemetry telemetry_{};
    std::vector<ChatMessage> messages_;
    PermissionRequest permission_{};
    TuiCallbacks callbacks_{};

    // The complete prefix stays valid while the last assistant card streams.
    mutable size_t cached_message_count_ = 0;
    mutable size_t cached_tail_start_ = 0;
    mutable int cached_chat_width_ = 0;
    mutable std::vector<std::string> cached_chat_lines_;

    // Cached mascot rows (invalidated only when state, anim tick, or voice bucket changes)
    mutable uint64_t cached_mascot_tick_ = UINT64_MAX;
    mutable MascotState cached_mascot_state_ = MascotState::IDLE;
    mutable int cached_mascot_voice_bucket_ = -1;
    mutable std::vector<std::string> cached_mascot_rows_;

    // Input composer state (cursor_byte_ is always on a UTF-8 codepoint boundary; main-thread owned)
    std::string input_buf_;
    size_t cursor_byte_ = 0;
    std::vector<std::string> history_;
    int history_index_ = -1; // -1 = editing new line
    std::string history_draft_;
    std::string esc_buf_;
    std::chrono::steady_clock::time_point esc_deadline_{};
    uint64_t esc_request_ = 0;
    uint64_t permission_generation_ = 0;
    std::string partial_utf8_;
    mutable int composer_cursor_col_ = 1;
    int last_cursor_col_ = 0;

    // Layout & rendering state
    bool hud_visible_ = true;
    int scroll_offset_ = 0; // 0 = pinned to bottom
    mutable int last_chat_max_scroll_ = 0;
    uint64_t tick_ = 0;
    std::chrono::steady_clock::time_point last_anim_tp_{};
    std::atomic<bool> active_{false};
    std::atomic<bool> dirty_{true};
    int wakeup_fd_ = -1;
    int last_cols_ = 0;
    int last_rows_ = 0;
    std::vector<std::string> prev_rows_;

    // Saved original termios (allocated only when live TTY starts)
    termios* orig_termios_ = nullptr;
    bool has_orig_termios_ = false;
};

} // namespace yaver::tui
