#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace yaver::tools {

class ConnectivityMonitor {
public:
    explicit ConnectivityMonitor(bool auto_start = true,
                                 std::chrono::milliseconds interval = std::chrono::seconds(15));
    ~ConnectivityMonitor();

    ConnectivityMonitor(const ConnectivityMonitor&) = delete;
    ConnectivityMonitor& operator=(const ConnectivityMonitor&) = delete;

    void start();
    void stop();

    // Runs an immediate bounded probe (non-blocking TCP connect, 400ms poll timeout).
    bool probe_now();
    // Runs an immediate bounded probe with custom per-target timeout (clamped 50..5000ms).
    bool probe_with_timeout(int timeout_ms);

    static bool has_proxy_env() noexcept;

    bool is_online() const noexcept { return online_.load(std::memory_order_acquire); }
    int latency_ms() const noexcept { return latency_ms_.load(std::memory_order_acquire); }
    int64_t last_probe_ts() const noexcept { return last_probe_ts_.load(std::memory_order_acquire); }
    bool via_proxy() const noexcept { return via_proxy_.load(std::memory_order_acquire); }
    std::string status_label() const;

private:
    static bool tcp_probe(const char* ip_literal, uint16_t port, int timeout_ms, int& out_latency_ms) noexcept;
    void loop();

    std::chrono::milliseconds interval_;
    std::atomic<bool> online_{false};
    std::atomic<bool> via_proxy_{false};
    std::atomic<int> latency_ms_{-1};
    std::atomic<int64_t> last_probe_ts_{0};
    std::atomic<bool> has_probed_{false};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool running_ = false;
    bool stop_requested_ = false;
    std::thread worker_;
};

} // namespace yaver::tools
