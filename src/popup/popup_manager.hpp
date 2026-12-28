#pragma once

#include "popup/popup_protocol.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::popup {

struct PopupInfo {
    uint64_t id = 0;
    std::string title;
    std::string template_id;
    int width = 0;
    int height = 0;
    int pid = -1;
    bool alive = false;
    int64_t opened_ts = 0;
};

struct PopupEvent {
    FrameType type = FrameType::CLOSE;
    uint64_t id = 0;
    std::string title;
    std::string payload;
    int width = 0;
    int height = 0;
};

class PopupManager {
public:
    static constexpr size_t kMaxOpenPopups = 6;
    static constexpr size_t kMaxRecentFeedback = 32;

    explicit PopupManager(std::string helper_path = "");
    ~PopupManager();

    PopupManager(const PopupManager&) = delete;
    PopupManager& operator=(const PopupManager&) = delete;

    static bool has_display() noexcept;
    static std::string discover_helper_path(std::string_view exe_dir = "");

    // Optional lazy warm-up of 1 hidden `--warm` helper process when a display and helper
    // binary exist and test_sink_ is NOT set. Zero CPU while idle; reaped in close_all()/dtor.
    void warm_standby();

    // Opens a new ephemeral HTML popup. Returns 0 on failure and populates *err if non-null.
    uint64_t open_popup(std::string_view title,
                        std::string_view html,
                        int width = 920,
                        int height = 640,
                        std::string_view template_id = "",
                        std::string* err = nullptr);

    bool update_popup_html(uint64_t id,
                           std::string_view title,
                           std::string_view html,
                           int width = 0,
                           int height = 0,
                           std::string* err = nullptr);

    bool patch_popup_js(uint64_t id,
                        std::string_view js,
                        std::string* err = nullptr);

    bool close_popup(uint64_t id);
    void close_all();
    size_t reap_closed();

    std::vector<PopupInfo> list_open() const;
    uint64_t latest_open_id() const;
    size_t open_count() const;

    // Non-blocking accessors for bidirectional helper feedback (EVAL_RESULT / JS_ERROR).
    std::string last_js_error(uint64_t id) const;
    std::string last_eval_result(uint64_t id) const;

    // Deterministic headless test mode: bypasses fork/exec and display checks when set.
    void set_test_sink(std::function<void(const PopupEvent&)> sink);

private:
    struct Feedback {
        std::string last_eval_result;
        std::string last_js_error;
        bool acked = false;
        bool closed_by_peer = false;
    };

    struct Entry {
        PopupInfo info;
        std::mutex io_mutex;
        int write_fd = -1;
        int read_fd = -1;
        bool is_mock = false;
        std::atomic<bool> closing{false};

        // Incremental response frame parser (guarded by io_mutex).
        uint8_t header_buf[sizeof(FrameHeader)]{};
        size_t header_got = 0;
        bool reading_payload = false;
        bool discard_payload = false;
        FrameType current_type = FrameType::ACK;
        uint32_t payload_expected = 0;
        uint32_t payload_got = 0;
        std::string payload_buf;

        Feedback feedback;
    };

    struct Standby {
        int pid = -1;
        int write_fd = -1;
        int read_fd = -1;
        std::string helper_path;
    };

    static bool spawn_helper_process(const std::string& helper,
                                     bool warm,
                                     int& out_wfd,
                                     int& out_rfd,
                                     int& out_pid,
                                     std::string* err) noexcept;
    static void drain_entry_stdout_locked(Entry& entry) noexcept;
    static void close_standby_raw(Standby& sb) noexcept;
    static void close_and_reap_entry(const std::shared_ptr<Entry>& entry,
                                     bool send_close_frame) noexcept;

    void remember_feedback_locked(uint64_t id, const Feedback& fb) const;
    void reap_closed_locked(size_t* out_reaped = nullptr) const;
    std::shared_ptr<Entry> find_entry_locked(uint64_t id) const;
    void remove_entry_locked(uint64_t id);
    std::string resolve_helper_locked() const;

    std::string helper_path_;
    mutable std::mutex mutex_;
    mutable std::vector<std::shared_ptr<Entry>> entries_;
    mutable std::unordered_map<uint64_t, Feedback> recent_feedback_;
    mutable std::vector<uint64_t> recent_feedback_order_;
    Standby standby_;
    uint64_t next_id_ = 1;
    std::function<void(const PopupEvent&)> test_sink_;
};

} // namespace yaver::popup
