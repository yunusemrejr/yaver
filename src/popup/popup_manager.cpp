#include "popup/popup_manager.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace yaver::popup {

namespace {

constexpr int kWriteTimeoutMs = 5000;
constexpr int kCloseFrameTimeoutMs = 200;

int64_t now_unix_seconds() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

bool is_executable_file(const std::string& path) noexcept {
    if (path.empty()) return false;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(path.c_str(), X_OK) == 0;
}

std::string dirname_of(std::string_view path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string_view::npos) return {};
    if (slash == 0) return "/";
    return std::string(path.substr(0, slash));
}

// Per-thread SIGPIPE shield so writing to a closed popup pipe returns EPIPE
// without mutating process-wide signal dispositions.
class ScopedSigpipeBlock {
public:
    ScopedSigpipeBlock() noexcept {
        sigemptyset(&pipe_set_);
        sigaddset(&pipe_set_, SIGPIPE);
        sigset_t old_set{};
        if (::pthread_sigmask(SIG_BLOCK, &pipe_set_, &old_set) == 0) {
            guarded_ = true;
            was_blocked_ = (sigismember(&old_set, SIGPIPE) == 1);
            old_set_ = old_set;
        }
    }

    ~ScopedSigpipeBlock() noexcept {
        if (!guarded_) return;
        if (!was_blocked_) {
            struct timespec zero{0, 0};
            while (::sigtimedwait(&pipe_set_, nullptr, &zero) > 0 || errno == EINTR) {}
        }
        ::pthread_sigmask(SIG_SETMASK, &old_set_, nullptr);
    }

    ScopedSigpipeBlock(const ScopedSigpipeBlock&) = delete;
    ScopedSigpipeBlock& operator=(const ScopedSigpipeBlock&) = delete;

private:
    sigset_t pipe_set_{};
    sigset_t old_set_{};
    bool guarded_ = false;
    bool was_blocked_ = false;
};

bool write_frame_nonblocking(int fd,
                             const std::string& frame,
                             int timeout_ms,
                             const std::atomic<bool>* cancel_flag,
                             std::string* err) {
    if (fd < 0) {
        if (err) *err = "popup pipe is closed";
        return false;
    }

    ScopedSigpipeBlock sigpipe_guard;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t offset = 0;

    while (offset < frame.size()) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            if (err) *err = "popup closing";
            return false;
        }

        const ssize_t wr = ::write(fd, frame.data() + offset, frame.size() - offset);
        if (wr > 0) {
            offset += static_cast<size_t>(wr);
            continue;
        }
        if (wr == 0) {
            if (err) *err = "popup pipe closed during write";
            return false;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            if (err) *err = std::string("popup pipe write failed: ") + std::strerror(errno);
            return false;
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            if (err) *err = "popup pipe write timed out";
            return false;
        }
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int poll_ms = static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, rem_ms), 50));

        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        const int pr = ::poll(&pfd, 1, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("popup poll failed: ") + std::strerror(errno);
            return false;
        }
        if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            if (err) *err = "popup closed by user";
            return false;
        }
    }
    return true;
}

void reap_pid_escalating(pid_t pid) noexcept {
    if (pid <= 0) return;
    int status = 0;
    const auto graceful_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (true) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) return;
        if (r < 0) {
            if (errno == EINTR) continue;
            return;
        }
        if (std::chrono::steady_clock::now() >= graceful_deadline) break;
        ::poll(nullptr, 0, 10);
    }

    ::kill(pid, SIGTERM);
    const auto term_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (true) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) return;
        if (r < 0) {
            if (errno == EINTR) continue;
            return;
        }
        if (std::chrono::steady_clock::now() >= term_deadline) break;
        ::poll(nullptr, 0, 10);
    }

    ::kill(pid, SIGKILL);
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
}

} // namespace

PopupManager::PopupManager(std::string helper_path)
    : helper_path_(std::move(helper_path)) {}

PopupManager::~PopupManager() {
    close_all();
}

bool PopupManager::has_display() noexcept {
    const char* disp = std::getenv("DISPLAY");
    if (disp && *disp) return true;
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    if (wayland && *wayland) return true;
    return false;
}

std::string PopupManager::discover_helper_path(std::string_view exe_dir) {
    auto try_dir = [](std::string_view dir) -> std::string {
        if (dir.empty()) return {};
        std::string candidate(dir);
        if (candidate.back() != '/') candidate.push_back('/');
        candidate.append("yaver-popup");
        return is_executable_file(candidate) ? candidate : std::string{};
    };

    if (std::string p = try_dir(exe_dir); !p.empty()) return p;

    char self_buf[PATH_MAX];
    const ssize_t n = ::readlink("/proc/self/exe", self_buf, sizeof(self_buf) - 1);
    if (n > 0) {
        self_buf[n] = '\0';
        if (std::string p = try_dir(dirname_of(self_buf)); !p.empty()) return p;
    }

    if (is_executable_file("build/yaver-popup")) return "build/yaver-popup";
    if (is_executable_file("./yaver-popup")) return "./yaver-popup";
    return {};
}

void PopupManager::reap_closed_locked(size_t* out_reaped) const {
    size_t reaped = 0;
    auto it = entries_.begin();
    while (it != entries_.end()) {
        const auto& e = *it;
        if (!e->is_mock && e->info.pid > 0) {
            int status = 0;
            const pid_t r = ::waitpid(static_cast<pid_t>(e->info.pid), &status, WNOHANG);
            if (r == static_cast<pid_t>(e->info.pid) || (r < 0 && errno == ECHILD)) {
                e->closing.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> io_lock(e->io_mutex);
                if (e->write_fd >= 0) {
                    ::close(e->write_fd);
                    e->write_fd = -1;
                }
                e->info.alive = false;
                e->info.pid = -1;
                it = entries_.erase(it);
                ++reaped;
                continue;
            }
        }
        ++it;
    }
    if (out_reaped) *out_reaped = reaped;
}

std::shared_ptr<PopupManager::Entry> PopupManager::find_entry_locked(uint64_t id) const {
    for (const auto& e : entries_) {
        if (e->info.id == id && e->info.alive) return e;
    }
    return nullptr;
}

void PopupManager::remove_entry_locked(uint64_t id) {
    entries_.erase(
        std::remove_if(entries_.begin(), entries_.end(),
                       [id](const std::shared_ptr<Entry>& e) { return e->info.id == id; }),
        entries_.end());
}

void PopupManager::close_and_reap_entry(const std::shared_ptr<Entry>& entry, bool send_close_frame) noexcept {
    if (!entry || entry->is_mock) return;
    entry->closing.store(true, std::memory_order_release);
    int pid = -1;
    {
        std::lock_guard<std::mutex> io_lock(entry->io_mutex);
        if (send_close_frame && entry->write_fd >= 0) {
            const std::string close_frame = encode_frame(FrameType::CLOSE, "");
            if (!close_frame.empty()) {
                write_frame_nonblocking(entry->write_fd, close_frame, kCloseFrameTimeoutMs, nullptr, nullptr);
            }
        }
        if (entry->write_fd >= 0) {
            ::close(entry->write_fd);
            entry->write_fd = -1;
        }
        pid = entry->info.pid;
        entry->info.pid = -1;
        entry->info.alive = false;
    }
    if (pid > 0) {
        reap_pid_escalating(static_cast<pid_t>(pid));
    }
}

uint64_t PopupManager::open_popup(std::string_view title,
                                  std::string_view html,
                                  int width,
                                  int height,
                                  std::string_view template_id,
                                  std::string* err) {
    const int clamped_w = clamp_width(width);
    const int clamped_h = clamp_height(height);
    const std::string clean_title = sanitize_title(title);
    const std::string payload = encode_load_html(clean_title, clamped_w, clamped_h, html);
    if (payload.empty()) {
        if (err) *err = "popup HTML payload exceeds 4 MiB limit";
        return 0;
    }
    const std::string frame = encode_frame(FrameType::LOAD_HTML, payload);
    if (frame.empty()) {
        if (err) *err = "failed to frame popup HTML payload";
        return 0;
    }

    std::function<void(const PopupEvent&)> sink_copy;
    uint64_t mock_id = 0;
    std::string helper;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reap_closed_locked();
        if (entries_.size() >= kMaxOpenPopups) {
            if (err) *err = "maximum open popups (6) reached";
            return 0;
        }
        if (test_sink_) {
            sink_copy = test_sink_;
            auto entry = std::make_shared<Entry>();
            entry->info.id = next_id_++;
            entry->info.title = clean_title;
            entry->info.template_id = std::string(template_id);
            entry->info.width = clamped_w;
            entry->info.height = clamped_h;
            entry->info.pid = -1;
            entry->info.alive = true;
            entry->info.opened_ts = now_unix_seconds();
            entry->is_mock = true;
            mock_id = entry->info.id;
            entries_.push_back(std::move(entry));
        } else {
            helper = helper_path_;
        }
    }

    if (sink_copy) {
        sink_copy(PopupEvent{
            FrameType::LOAD_HTML,
            mock_id,
            clean_title,
            std::string(html),
            clamped_w,
            clamped_h,
        });
        return mock_id;
    }

    if (!has_display()) {
        if (err) *err = "no graphical display available (DISPLAY/WAYLAND_DISPLAY unset)";
        return 0;
    }
    if (helper.empty()) {
        helper = discover_helper_path();
    }
    if (!is_executable_file(helper)) {
        if (err) *err = "popup helper executable not found or not executable";
        return 0;
    }

    int pipefd[2] = {-1, -1};
    if (::pipe2(pipefd, O_CLOEXEC) != 0) {
        if (err) *err = std::string("pipe2 failed: ") + std::strerror(errno);
        return 0;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        const int saved_errno = errno;
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        if (err) *err = std::string("fork failed: ") + std::strerror(saved_errno);
        return 0;
    }

    if (pid == 0) {
        if (pipefd[0] != STDIN_FILENO) {
            if (::dup2(pipefd[0], STDIN_FILENO) < 0) _exit(127);
            ::close(pipefd[0]);
        } else {
            const int fd_flags = ::fcntl(STDIN_FILENO, F_GETFD, 0);
            if (fd_flags >= 0) {
                ::fcntl(STDIN_FILENO, F_SETFD, fd_flags & ~FD_CLOEXEC);
            }
        }
        if (pipefd[1] != STDIN_FILENO) ::close(pipefd[1]);

        const int devnull = ::open("/dev/null", O_WRONLY | O_CLOEXEC);
        if (devnull >= 0) {
            ::dup2(devnull, STDOUT_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            if (devnull != STDOUT_FILENO && devnull != STDERR_FILENO) ::close(devnull);
        }

        char* const argv[] = {const_cast<char*>(helper.c_str()), nullptr};
        ::execv(helper.c_str(), argv);
        _exit(127);
    }

    ::close(pipefd[0]);
    const int wfd = pipefd[1];
    const int fl = ::fcntl(wfd, F_GETFL, 0);
    if (fl >= 0) {
        ::fcntl(wfd, F_SETFL, fl | O_NONBLOCK);
    }

    if (!write_frame_nonblocking(wfd, frame, kWriteTimeoutMs, nullptr, err)) {
        ::close(wfd);
        reap_pid_escalating(pid);
        return 0;
    }

    auto entry = std::make_shared<Entry>();
    entry->write_fd = wfd;
    entry->is_mock = false;
    entry->info.title = clean_title;
    entry->info.template_id = std::string(template_id);
    entry->info.width = clamped_w;
    entry->info.height = clamped_h;
    entry->info.pid = static_cast<int>(pid);
    entry->info.alive = true;
    entry->info.opened_ts = now_unix_seconds();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        reap_closed_locked();
        if (entries_.size() >= kMaxOpenPopups) {
            if (err) *err = "maximum open popups (6) reached";
            // Close outside lock to avoid holding mutex_ during waitpid.
            entry->closing.store(true, std::memory_order_release);
        } else {
            entry->info.id = next_id_++;
            const uint64_t id = entry->info.id;
            entries_.push_back(std::move(entry));
            return id;
        }
    }

    close_and_reap_entry(entry, true);
    return 0;
}

bool PopupManager::update_popup_html(uint64_t id,
                                     std::string_view title,
                                     std::string_view html,
                                     int width,
                                     int height,
                                     std::string* err) {
    std::shared_ptr<Entry> entry;
    std::function<void(const PopupEvent&)> sink_copy;
    std::string new_title;
    int new_w = 0;
    int new_h = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reap_closed_locked();
        entry = find_entry_locked(id);
        if (!entry) {
            if (err) *err = "popup not found or already closed";
            return false;
        }
        new_title = title.empty() ? entry->info.title : sanitize_title(title);
        new_w = (width > 0) ? clamp_width(width) : entry->info.width;
        new_h = (height > 0) ? clamp_height(height) : entry->info.height;
        if (entry->is_mock) {
            sink_copy = test_sink_;
        }
    }

    const std::string payload = encode_load_html(new_title, new_w, new_h, html);
    if (payload.empty()) {
        if (err) *err = "popup HTML payload exceeds 4 MiB limit";
        return false;
    }
    const std::string frame = encode_frame(FrameType::LOAD_HTML, payload);
    if (frame.empty()) {
        if (err) *err = "failed to frame popup HTML payload";
        return false;
    }

    if (entry->is_mock) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!find_entry_locked(id)) {
                if (err) *err = "popup closed during update";
                return false;
            }
            entry->info.title = new_title;
            entry->info.width = new_w;
            entry->info.height = new_h;
        }
        if (sink_copy) {
            sink_copy(PopupEvent{
                FrameType::LOAD_HTML,
                id,
                new_title,
                std::string(html),
                new_w,
                new_h,
            });
        }
        return true;
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> io_lock(entry->io_mutex);
        if (entry->closing.load(std::memory_order_acquire) || entry->write_fd < 0) {
            if (err) *err = "popup is closing";
            return false;
        }
        ok = write_frame_nonblocking(entry->write_fd, frame, kWriteTimeoutMs, &entry->closing, err);
    }

    if (!ok) {
        close_and_reap_entry(entry, false);
        std::lock_guard<std::mutex> lock(mutex_);
        remove_entry_locked(id);
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    entry->info.title = new_title;
    entry->info.width = new_w;
    entry->info.height = new_h;
    return true;
}

bool PopupManager::patch_popup_js(uint64_t id,
                                  std::string_view js,
                                  std::string* err) {
    const std::string frame = encode_frame(FrameType::EVAL_JS, js);
    if (frame.empty()) {
        if (err) *err = "popup JS payload exceeds 4 MiB limit";
        return false;
    }

    std::shared_ptr<Entry> entry;
    std::function<void(const PopupEvent&)> sink_copy;
    std::string title;
    int width = 0;
    int height = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reap_closed_locked();
        entry = find_entry_locked(id);
        if (!entry) {
            if (err) *err = "popup not found or already closed";
            return false;
        }
        title = entry->info.title;
        width = entry->info.width;
        height = entry->info.height;
        if (entry->is_mock) {
            sink_copy = test_sink_;
        }
    }

    if (entry->is_mock) {
        if (sink_copy) {
            sink_copy(PopupEvent{
                FrameType::EVAL_JS,
                id,
                title,
                std::string(js),
                width,
                height,
            });
        }
        return true;
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> io_lock(entry->io_mutex);
        if (entry->closing.load(std::memory_order_acquire) || entry->write_fd < 0) {
            if (err) *err = "popup is closing";
            return false;
        }
        ok = write_frame_nonblocking(entry->write_fd, frame, kWriteTimeoutMs, &entry->closing, err);
    }

    if (!ok) {
        close_and_reap_entry(entry, false);
        std::lock_guard<std::mutex> lock(mutex_);
        remove_entry_locked(id);
        return false;
    }
    return true;
}

bool PopupManager::close_popup(uint64_t id) {
    std::shared_ptr<Entry> entry;
    std::function<void(const PopupEvent&)> sink_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = std::find_if(entries_.begin(), entries_.end(),
                               [id](const std::shared_ptr<Entry>& e) { return e->info.id == id; });
        if (it == entries_.end()) return false;
        entry = std::move(*it);
        entries_.erase(it);
        if (entry->is_mock) sink_copy = test_sink_;
    }

    if (entry->is_mock) {
        entry->closing.store(true, std::memory_order_release);
        entry->info.alive = false;
        if (sink_copy) {
            sink_copy(PopupEvent{
                FrameType::CLOSE,
                entry->info.id,
                entry->info.title,
                {},
                entry->info.width,
                entry->info.height,
            });
        }
        return true;
    }

    close_and_reap_entry(entry, true);
    return true;
}

void PopupManager::close_all() {
    std::vector<std::shared_ptr<Entry>> to_close;
    std::function<void(const PopupEvent&)> sink_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        to_close.swap(entries_);
        sink_copy = test_sink_;
    }

    for (const auto& entry : to_close) {
        if (entry->is_mock) {
            entry->closing.store(true, std::memory_order_release);
            entry->info.alive = false;
            if (sink_copy) {
                sink_copy(PopupEvent{
                    FrameType::CLOSE,
                    entry->info.id,
                    entry->info.title,
                    {},
                    entry->info.width,
                    entry->info.height,
                });
            }
        } else {
            close_and_reap_entry(entry, true);
        }
    }
}

size_t PopupManager::reap_closed() {
    size_t reaped = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    reap_closed_locked(&reaped);
    return reaped;
}

std::vector<PopupInfo> PopupManager::list_open() const {
    std::vector<PopupInfo> out;
    std::lock_guard<std::mutex> lock(mutex_);
    reap_closed_locked();
    out.reserve(entries_.size());
    for (const auto& e : entries_) {
        out.push_back(e->info);
    }
    return out;
}

uint64_t PopupManager::latest_open_id() const {
    std::lock_guard<std::mutex> lock(mutex_);
    reap_closed_locked();
    uint64_t latest = 0;
    for (const auto& e : entries_) {
        if (e->info.id > latest) latest = e->info.id;
    }
    return latest;
}

size_t PopupManager::open_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    reap_closed_locked();
    return entries_.size();
}

void PopupManager::set_test_sink(std::function<void(const PopupEvent&)> sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    test_sink_ = std::move(sink);
}

} // namespace yaver::popup
