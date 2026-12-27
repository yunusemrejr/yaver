#include "tools/connectivity.hpp"

#include "tools/proc_util.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace yaver::tools {

namespace {

constexpr int kProbeTimeoutMs = 400;

struct ProbeTarget {
    const char* ip;
    uint16_t port;
};

constexpr ProbeTarget kTargets[] = {
    {"1.1.1.1", 443},
    {"8.8.8.8", 53},
};

} // namespace

ConnectivityMonitor::ConnectivityMonitor(bool auto_start, std::chrono::milliseconds interval)
    : interval_(interval) {
    if (auto_start) {
        start();
    }
}

ConnectivityMonitor::~ConnectivityMonitor() {
    stop();
}

void ConnectivityMonitor::start() {
    std::lock_guard<std::mutex> lock(mu_);
    if (running_) return;
    stop_requested_ = false;
    running_ = true;
    worker_ = std::thread(&ConnectivityMonitor::loop, this);
}

void ConnectivityMonitor::stop() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!running_) return;
        stop_requested_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    std::lock_guard<std::mutex> lock(mu_);
    running_ = false;
}

bool ConnectivityMonitor::tcp_probe(const char* ipv4, uint16_t port, int timeout_ms, int& out_latency_ms) noexcept {
    out_latency_ms = -1;
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, ipv4, &addr.sin_addr) != 1) {
        ::close(fd);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int cr = ::connect(fd, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr));
    if (cr == 0) {
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        out_latency_ms = static_cast<int>(dt < 0 ? 0 : dt);
        ::close(fd);
        return true;
    }
    if (errno != EINPROGRESS) {
        ::close(fd);
        return false;
    }

    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLOUT;

    int remaining = timeout_ms;
    const auto deadline = t0 + std::chrono::milliseconds(timeout_ms);
    while (remaining >= 0) {
        const int pr = ::poll(&pfd, 1, remaining);
        if (pr < 0) {
            if (errno == EINTR) {
                remaining = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now())
                        .count());
                continue;
            }
            ::close(fd);
            return false;
        }
        if (pr == 0) {
            ::close(fd);
            return false;
        }
        int so_err = 0;
        socklen_t len = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) != 0 || so_err != 0) {
            ::close(fd);
            return false;
        }
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        out_latency_ms = static_cast<int>(dt < 0 ? 0 : dt);
        ::close(fd);
        return true;
    }
    ::close(fd);
    return false;
}

bool ConnectivityMonitor::probe_now() {
    bool ok = false;
    int lat = -1;
    for (const auto& t : kTargets) {
        if (tcp_probe(t.ip, t.port, kProbeTimeoutMs, lat)) {
            ok = true;
            break;
        }
    }
    online_.store(ok, std::memory_order_release);
    latency_ms_.store(ok ? lat : -1, std::memory_order_release);
    last_probe_ts_.store(util::unix_now_sec(), std::memory_order_release);
    has_probed_.store(true, std::memory_order_release);
    return ok;
}

std::string ConnectivityMonitor::status_label() const {
    if (!has_probed_.load(std::memory_order_acquire)) {
        return "PROBING";
    }
    if (online_.load(std::memory_order_acquire)) {
        const int lat = latency_ms_.load(std::memory_order_acquire);
        if (lat >= 0) {
            return "ONLINE (" + std::to_string(lat) + "ms)";
        }
        return "ONLINE";
    }
    return "OFFLINE";
}

void ConnectivityMonitor::loop() {
    for (;;) {
        (void)probe_now();
        std::unique_lock<std::mutex> lock(mu_);
        if (cv_.wait_for(lock, interval_, [this] { return stop_requested_; })) {
            return;
        }
    }
}

} // namespace yaver::tools
