#include "model/compute_pool.hpp"

#include <algorithm>
#include <chrono>
#include <mutex>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cpu_relax() noexcept { _mm_pause(); }
#else
static inline void cpu_relax() noexcept {}
#endif

namespace yaver {

namespace {
std::mutex g_init_mu;
} // namespace

ComputePool& ComputePool::global() {
    static ComputePool pool;
    return pool;
}

ComputePool::ComputePool() = default;

ComputePool::~ComputePool() {
    shutdown_.store(true, std::memory_order_release);
    const int n = started_workers_.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        slots_[i].epoch.fetch_add(1, std::memory_order_release);
        slots_[i].epoch.notify_one();
    }
    for (int i = 0; i < n; ++i) {
        if (workers_[i].joinable()) {
            workers_[i].join();
        }
    }
}

void ComputePool::ensure_workers_started(int needed_workers) {
    if (needed_workers <= started_workers_.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_init_mu);
    const int cur = started_workers_.load(std::memory_order_relaxed);
    const int target = std::clamp(needed_workers, 0, kMaxWorkers);
    for (int i = cur; i < target; ++i) {
        workers_[i] = std::thread(&ComputePool::worker_main, this, i);
    }
    started_workers_.store(target, std::memory_order_release);
}

void ComputePool::worker_main(int worker_idx) {
    WorkerSlot& slot = slots_[worker_idx];
    uint64_t seen_epoch = 0;

    while (true) {
        uint64_t cur_epoch = slot.epoch.load(std::memory_order_acquire);
        if (cur_epoch == seen_epoch) {
            // Brief spin ONLY while actively inside a forward-pass burst;
            // immediately park on kernel futex (0.00% CPU) otherwise.
            if (burst_depth_.load(std::memory_order_relaxed) > 0) {
                for (int spin = 0; spin < 1600; ++spin) {
                    cpu_relax();
                    cur_epoch = slot.epoch.load(std::memory_order_acquire);
                    if (cur_epoch != seen_epoch) break;
                    if ((spin & 63) == 63 && burst_depth_.load(std::memory_order_relaxed) == 0) {
                        break;
                    }
                }
            }
            while (cur_epoch == seen_epoch) {
                if (shutdown_.load(std::memory_order_acquire)) return;
                slot.epoch.wait(seen_epoch, std::memory_order_acquire);
                cur_epoch = slot.epoch.load(std::memory_order_acquire);
            }
        }
        seen_epoch = cur_epoch;
        if (shutdown_.load(std::memory_order_acquire)) return;

        // A delayed wake can outlive its dispatch. Only a successful claim grants
        // access to the current caller's stack, range and function pointer.
        unsigned pending = Pending;
        if (!slot.completion.compare_exchange_strong(pending, Running, std::memory_order_acquire)) continue;
        const RangeFn fn = cur_fn_;
        void* const ctx = cur_ctx_;
        const int b = slot.begin;
        const int e = slot.end;
        if (fn && b < e) {
            fn(ctx, b, e);
        }
        if (slot.completion.exchange(Done, std::memory_order_release) == Waiting) {
            slot.completion.notify_one();
        }
    }
}

void ComputePool::parallel_for_raw(int total_items, int num_threads, RangeFn fn, void* ctx) noexcept {
    if (!fn || total_items <= 0) return;

    const int threads = std::clamp(num_threads, 1, std::min(kMaxThreads, total_items));
    if (threads <= 1) {
        fn(ctx, 0, total_items);
        return;
    }

    // Re-entrancy / rare concurrent caller guard: run inline instead of deadlocking.
    bool expected = false;
    if (!dispatch_busy_.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
        fn(ctx, 0, total_items);
        return;
    }

    const int num_workers = threads - 1;
    ensure_workers_started(num_workers);

    cur_fn_ = fn;
    cur_ctx_ = ctx;
    dispatches_.fetch_add(1, std::memory_order_relaxed);

    const int base_chunk = total_items / threads;
    const int rem = total_items % threads;

    // Slice 0 runs on the calling thread; slices 1..num_workers run on pool workers.
    int cursor = base_chunk + (0 < rem ? 1 : 0);
    const int main_end = cursor;

    for (int w = 0; w < num_workers; ++w) {
        const int sz = base_chunk + ((w + 1) < rem ? 1 : 0);
        WorkerSlot& slot = slots_[w];
        slot.begin = cursor;
        slot.end = cursor + sz;
        cursor += sz;
        slot.completion.store(Pending, std::memory_order_release);
        slot.epoch.fetch_add(1, std::memory_order_release);
        slot.epoch.notify_one();
    }

    // Execute caller slice immediately
    if (main_end > 0) {
        fn(ctx, 0, main_end);
    }

    // Under load the OS may not schedule a worker before the caller has
    // finished. Reclaim its unstarted slice. For striped work all rows may
    // already have been claimed, so this is usually just one counter read.
    for (int w = 0; w < num_workers; ++w) {
        auto& slot = slots_[w];
        unsigned pending = Pending;
        if (slot.completion.load(std::memory_order_relaxed) == Pending &&
            slot.completion.compare_exchange_strong(pending, Done, std::memory_order_acq_rel)) {
            fn(ctx, slot.begin, slot.end);
        }
    }

    // A short imbalance is common. If a worker is preempted, park the
    // caller instead of consuming a CPU for the rest of its time slice.
    for (int w = 0; w < num_workers; ++w) {
        auto& completion = slots_[w].completion;
        for (int spin = 0; spin < 1024; ++spin) {
            if (completion.load(std::memory_order_acquire) == Done) break;
            cpu_relax();
        }
        if (completion.load(std::memory_order_acquire) == Done) continue;
        unsigned running = Running;
        if (completion.compare_exchange_strong(running, Waiting, std::memory_order_acq_rel)) {
            completion.wait(Waiting, std::memory_order_acquire);
        }
    }

    dispatch_busy_.store(false, std::memory_order_release);
}

} // namespace yaver
