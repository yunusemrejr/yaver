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

    explicit PopupManager(std::string helper_path = "");
    ~PopupManager();

    PopupManager(const PopupManager&) = delete;
    PopupManager& operator=(const PopupManager&) = delete;

    static bool has_display() noexcept;
    static std::string discover_helper_path(std::string_view exe_dir = "");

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

    // Deterministic headless test mode: bypasses fork/exec and display checks when set.
    void set_test_sink(std::function<void(const PopupEvent&)> sink);

private:
    struct Entry {
        PopupInfo info;
        std::mutex io_mutex;
        int write_fd = -1;
        bool is_mock = false;
        std::atomic<bool> closing{false};
    };

    void reap_closed_locked(size_t* out_reaped = nullptr) const;
    std::shared_ptr<Entry> find_entry_locked(uint64_t id) const;
    void remove_entry_locked(uint64_t id);
    static void close_and_reap_entry(const std::shared_ptr<Entry>& entry, bool send_close_frame) noexcept;

    std::string helper_path_;
    mutable std::mutex mutex_;
    mutable std::vector<std::shared_ptr<Entry>> entries_;
    uint64_t next_id_ = 1;
    std::function<void(const PopupEvent&)> test_sink_;
};

} // namespace yaver::popup
