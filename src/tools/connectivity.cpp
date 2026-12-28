#include "tools/connectivity.hpp"

#include "tools/proc_util.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>

namespace yaver::tools {

namespace {

constexpr int kFirstProbeTimeoutMs = 150;
constexpr int kProbeTimeoutMs = 400;

struct ProbeTarget {
    const char* ip;
    uint16_t port;
};

constexpr ProbeTarget kTargets[] = {
    {"1.1.1.1", 443},
    {"8.8.8.8", 53},
};

const char* first_non_empty_env(std::initializer_list<const char*> names) noexcept {
    for (const char* name : names) {
        const char* val = std::getenv(name);
        if (val != nullptr && val[0] != '\0') return val;
    }
    return nullptr;
}

struct ParsedProxy {
    bool valid = false;
    std::string host;
    uint16_t port = 0;
};

ParsedProxy parse_proxy_url(std::string_view raw) {
    ParsedProxy out;
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.remove_prefix(1);
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.remove_suffix(1);
    if (raw.empty()) return out;

    uint16_t default_port = 80;
    const size_t scheme_pos = raw.find("://");
    if (scheme_pos != std::string_view::npos) {
        const std::string_view scheme = raw.substr(0, scheme_pos);
        if (scheme == "https" || scheme == "HTTPS") default_port = 443;
        else if (scheme.size() >= 5 &&
                 (scheme.substr(0, 5) == "socks" || scheme.substr(0, 5) == "SOCKS")) {
            default_port = 1080;
        } else if (scheme != "http" && scheme != "HTTP") {
            return out;
        }
        raw.remove_prefix(scheme_pos + 3);
    }

    const size_t path_pos = raw.find_first_of("/?#");
    std::string_view authority = (path_pos == std::string_view::npos) ? raw : raw.substr(0, path_pos);
    const size_t at_pos = authority.rfind('@');
    if (at_pos != std::string_view::npos) {
        authority.remove_prefix(at_pos + 1);
    }
    if (authority.empty()) return out;

    std::string_view host;
    uint16_t port = default_port;
    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string_view::npos || rb == 1) return out;
        host = authority.substr(1, rb - 1);
        if (rb + 1 < authority.size() && authority[rb + 1] == ':') {
            const std::string_view psv = authority.substr(rb + 2);
            uint32_t pv = 0;
            for (char c : psv) {
                if (c < '0' || c > '9') { pv = 0; break; }
                pv = pv * 10u + static_cast<uint32_t>(c - '0');
                if (pv > 65535u) { pv = 0; break; }
            }
            if (pv == 0) return out;
            port = static_cast<uint16_t>(pv);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            host = authority.substr(0, colon);
            const std::string_view psv = authority.substr(colon + 1);
            uint32_t pv = 0;
            for (char c : psv) {
                if (c < '0' || c > '9') { pv = 0; break; }
                pv = pv * 10u + static_cast<uint32_t>(c - '0');
                if (pv > 65535u) { pv = 0; break; }
            }
            if (pv == 0) return out;
            port = static_cast<uint16_t>(pv);
        } else {
            host = authority;
        }
    }

    if (host.empty()) return out;
    out.valid = true;
    out.host = std::string(host);
    out.port = port;
    return out;
}

bool is_ip_literal(const char* host) noexcept {
    struct in_addr v4{};
    struct in6_addr v6{};
    return ::inet_pton(AF_INET, host, &v4) == 1 || ::inet_pton(AF_INET6, host, &v6) == 1;
}

} // namespace

bool ConnectivityMonitor::has_proxy_env() noexcept {
    const char* raw = first_non_empty_env({
        "HTTPS_PROXY", "https_proxy",
        "HTTP_PROXY", "http_proxy",
        "ALL_PROXY", "all_proxy",
    });
    return raw != nullptr;
}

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

bool ConnectivityMonitor::tcp_probe(const char* ip_literal, uint16_t port, int timeout_ms, int& out_latency_ms) noexcept {
    out_latency_ms = -1;
    struct sockaddr_in addr4{};
    struct sockaddr_in6 addr6{};
    const struct sockaddr* sa = nullptr;
    socklen_t salen = 0;
    int family = AF_INET;

    if (::inet_pton(AF_INET, ip_literal, &addr4.sin_addr) == 1) {
        addr4.sin_family = AF_INET;
        addr4.sin_port = htons(port);
        sa = reinterpret_cast<const struct sockaddr*>(&addr4);
        salen = sizeof(addr4);
        family = AF_INET;
    } else if (::inet_pton(AF_INET6, ip_literal, &addr6.sin6_addr) == 1) {
        addr6.sin6_family = AF_INET6;
        addr6.sin6_port = htons(port);
        sa = reinterpret_cast<const struct sockaddr*>(&addr6);
        salen = sizeof(addr6);
        family = AF_INET6;
    } else {
        return false;
    }

    const int fd = ::socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const int cr = ::connect(fd, sa, salen);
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
    return probe_with_timeout(kProbeTimeoutMs);
}

bool ConnectivityMonitor::probe_with_timeout(int timeout_ms) {
    const int clamped_ms = std::clamp(timeout_ms, 50, 5000);
    bool ok = false;
    bool proxy_used = false;
    int lat = -1;

    for (const auto& t : kTargets) {
        if (tcp_probe(t.ip, t.port, clamped_ms, lat)) {
            ok = true;
            break;
        }
    }

    // Recognize proxy env vars so corporate/proxy environments don't false-negative offline.
    if (!ok) {
        const char* raw_proxy = first_non_empty_env({
            "HTTPS_PROXY", "https_proxy",
            "HTTP_PROXY", "http_proxy",
            "ALL_PROXY", "all_proxy",
        });
        if (raw_proxy != nullptr) {
            const ParsedProxy px = parse_proxy_url(raw_proxy);
            if (px.valid) {
                if (is_ip_literal(px.host.c_str())) {
                    if (tcp_probe(px.host.c_str(), px.port, clamped_ms, lat)) {
                        ok = true;
                        proxy_used = true;
                    }
                } else {
                    // Non-literal proxy hostname: avoid blocking DNS in probe path.
                    ok = true;
                    proxy_used = true;
                    lat = -1;
                }
            }
        }
    }

    online_.store(ok, std::memory_order_release);
    via_proxy_.store(ok && proxy_used, std::memory_order_release);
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
        const bool px = via_proxy_.load(std::memory_order_acquire);
        if (px) {
            return lat >= 0 ? ("ONLINE (proxy " + std::to_string(lat) + "ms)") : "ONLINE (proxy)";
        }
        if (lat >= 0) {
            return "ONLINE (" + std::to_string(lat) + "ms)";
        }
        return "ONLINE";
    }
    return "OFFLINE";
}

void ConnectivityMonitor::loop() {
    bool first = true;
    for (;;) {
        (void)probe_with_timeout(first ? kFirstProbeTimeoutMs : kProbeTimeoutMs);
        first = false;
        std::unique_lock<std::mutex> lock(mu_);
        if (cv_.wait_for(lock, interval_, [this] { return stop_requested_; })) {
            return;
        }
    }
}

} // namespace yaver::tools
