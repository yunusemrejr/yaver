#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace yaver {

enum class CpuMode : uint8_t {
    ECO = 0,       // Whisper-quiet laptop mode: 3 prefill / 2 decode threads
    BALANCED = 1,  // Default: 4 prefill / 3 decode threads (low CPU + strong tok/s)
    TURBO = 2,     // Max speed: up to configured num_threads (max 6)
};

inline constexpr std::string_view cpu_mode_name(CpuMode m) noexcept {
    switch (m) {
        case CpuMode::ECO:      return "eco";
        case CpuMode::BALANCED: return "balanced";
        case CpuMode::TURBO:    return "turbo";
    }
    return "balanced";
}

inline int effective_prefill_threads(int max_threads, CpuMode mode) noexcept {
    const int cap = (max_threads < 1) ? 1 : (max_threads > 6 ? 6 : max_threads);
    switch (mode) {
        case CpuMode::ECO:      return (cap < 3) ? cap : 3;
        case CpuMode::BALANCED: return (cap < 4) ? cap : 4;
        case CpuMode::TURBO:    return cap;
    }
    return (cap < 4) ? cap : 4;
}

inline int effective_decode_threads(int max_threads, CpuMode mode) noexcept {
    const int cap = (max_threads < 1) ? 1 : (max_threads > 6 ? 6 : max_threads);
    switch (mode) {
        case CpuMode::ECO:      return (cap < 2) ? cap : 2;
        case CpuMode::BALANCED: return (cap < 3) ? cap : 3;
        case CpuMode::TURBO:    return cap;
    }
    return (cap < 3) ? cap : 3;
}

// Ultra-lean C++20 hybrid short-spin-then-futex thread pool.
// - Zero libgomp / OpenMP post-turn spin-waiting (0.00% CPU when idle).
// - Brief ~60us _mm_pause spin ONLY inside active ComputePool::BurstGuard scopes.
// - Static range partitioning with zero heap allocation per dispatch.
class ComputePool {
public:
    static constexpr int kMaxThreads = 6;
    static constexpr int kMaxWorkers = kMaxThreads - 1;

    using RangeFn = void (*)(void* ctx, int begin, int end) noexcept;

    class BurstGuard {
    public:
        explicit BurstGuard(ComputePool& pool) noexcept : pool_(pool) {
            pool_.enter_burst();
        }
        ~BurstGuard() noexcept {
            pool_.leave_burst();
        }
        BurstGuard(const BurstGuard&) = delete;
        BurstGuard& operator=(const BurstGuard&) = delete;
    private:
        ComputePool& pool_;
    };

    static ComputePool& global();

    ComputePool();
    ~ComputePool();

    ComputePool(const ComputePool&) = delete;
    ComputePool& operator=(const ComputePool&) = delete;

    void enter_burst() noexcept {
        burst_depth_.fetch_add(1, std::memory_order_relaxed);
    }
    void leave_burst() noexcept {
        burst_depth_.fetch_sub(1, std::memory_order_release);
    }

    // Dispatches [0, total_items) across up to `num_threads` threads (caller runs slice 0).
    // Safe to call concurrently from outside (serialized lightly if nested/contended).
    void parallel_for_raw(int total_items, int num_threads, RangeFn fn, void* ctx) noexcept;

    template <typename Fn>
    void parallel_for(int total_items, int num_threads, Fn&& fn) noexcept {
        if (total_items <= 0) return;
        if (num_threads <= 1 || total_items <= 1) {
            fn(0, total_items);
            return;
        }
        struct Wrapper {
            std::remove_reference_t<Fn>* f;
            static void invoke(void* p, int b, int e) noexcept {
                (*static_cast<Wrapper*>(p)->f)(b, e);
            }
        };
        Wrapper w{&fn};
        parallel_for_raw(total_items, num_threads, &Wrapper::invoke, &w);
    }

    // Dense projections have many independent rows. A worker that finishes
    // early can claim another stripe while a slower core catches up.
    template <typename Fn>
    void parallel_rows(int rows, int threads, Fn&& fn) noexcept {
        if (rows < 256 || threads <= 1) {
            parallel_for(rows, threads, std::forward<Fn>(fn));
            return;
        }
        threads = std::min(threads, kMaxThreads);
        const unsigned stripe = std::max(16u, (static_cast<unsigned>(rows) /
                                                (8u * threads) + 15u) & ~15u);
        alignas(64) std::atomic<unsigned> next{0};
        parallel_for(threads, threads, [&](int, int) noexcept {
            for (;;) {
                const unsigned first = next.fetch_add(stripe, std::memory_order_relaxed);
                if (first >= static_cast<unsigned>(rows)) return;
                fn(static_cast<int>(first), static_cast<int>(std::min(first + stripe,
                                                                    static_cast<unsigned>(rows))));
            }
        });
    }

    uint64_t dispatch_count() const noexcept {
        return dispatches_.load(std::memory_order_relaxed);
    }

private:
    enum Completion : unsigned { Pending, Running, Waiting, Done };
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t> epoch{0};
        std::atomic<unsigned> completion{Done};
        int begin = 0;
        int end = 0;
    };

    void ensure_workers_started(int needed_workers);
    void worker_main(int worker_idx);

    std::atomic<bool> shutdown_{false};
    std::atomic<int> burst_depth_{0};
    std::atomic<int> started_workers_{0};
    std::atomic<bool> dispatch_busy_{false};
    std::atomic<uint64_t> dispatches_{0};

    RangeFn cur_fn_ = nullptr;
    void* cur_ctx_ = nullptr;

    WorkerSlot slots_[kMaxWorkers];
    std::thread workers_[kMaxWorkers];
};

} // namespace yaver
