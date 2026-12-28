// Bounded kernel comparison. No TUI, Jarvis state, model sampling or tool calls.
#include "model/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: bench_runtime <model.yvr>\n");
        return 2;
    }
    yaver::YaverModelEngine engine;
    yaver::EngineConfig cfg;
    cfg.model_path = argv[1];
    cfg.loras_dir = "models/loras";
    cfg.num_threads = 4;
    std::string err;
    const auto start = Clock::now();
    if (!engine.load(cfg, &err)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 1;
    }
    const auto loaded = Clock::now();
    const auto info = engine.inspect();
    std::printf("load_ms=%.2f kv_bytes=%zu adapters_loaded=%zu\n",
                std::chrono::duration<double, std::milli>(loaded - start).count(),
                info.kv_memory_bytes, info.loaded_loras);

    // Use the same 32-token prefix for every trial, without routing or adapter mixing.
    const auto ids = engine.tokenizer().encode(
        "<|im_start|>system\nYou are YAVER, a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nHow does a computer cache speed up repeated operations? "
        "Give a concrete example in one short sentence.<|im_end|>\n<|im_start|>assistant\n",
        false, engine.header().bos_id);
    constexpr int prefill = 32, decode = 5;
    if (ids.size() < prefill) {
        std::fprintf(stderr, "This comparison requires the YAVER tokenizer.\n");
        return 1;
    }
    for (int trial = 1; trial <= 3; ++trial) {
        engine.reset_context();
        const auto cpu_start = std::clock();
        const auto before = Clock::now();
        const float* logits = engine.forward_tokens_batch(ids.data(), prefill, 1, true);
        const auto ready = Clock::now();
        int tokens[decode]{};
        for (auto& id : tokens) {
            if (!logits) return 1;
            id = static_cast<int>(std::max_element(logits, logits + info.vocab_size) - logits);
            logits = engine.forward_token(id, 1, true);
        }
        const auto done = Clock::now();
        const double cpu_sec = static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC;
        if (!logits) return 1;
        double checksum = 0;
        for (unsigned i = 0; i < info.vocab_size; ++i) checksum += logits[i];
        if (!std::isfinite(checksum)) return 1;
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0) return 1;
        std::printf("trial=%d greedy", trial);
        for (int id : tokens) std::printf(" %d", id);
        std::printf(" checksum=%.12g prefill=%.3f decode=%.3f cpu_s=%.3f rss_kib=%ld\n",
                    checksum, prefill / std::chrono::duration<double>(ready - before).count(),
                    decode / std::chrono::duration<double>(done - ready).count(), cpu_sec, usage.ru_maxrss);
    }
}
