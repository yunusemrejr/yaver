// Bounded kernel comparison. No TUI, Jarvis state, model sampling or tool calls.
#include "model/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    const bool full_mode = (argc == 3 && std::strcmp(argv[2], "--full") == 0);
    if (argc != 2 && !full_mode) {
        std::fprintf(stderr, "Usage: bench_runtime <model.yvr> [--full]\n");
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

    if (!full_mode) return 0;

    // 1. L1 decode with 4 LoRAs active
    {
        engine.reset_context();
        engine.loras().clear_all_overrides();
        engine.loras().set_auto_weights({0.25f, 0.25f, 0.25f, 0.25f});
        const auto view = engine.loras().prepare_active_view(yaver::DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
        const float* logits = engine.forward_tokens_batch(ids.data(), prefill, 1, true);
        constexpr int lora_decode = 12;
        const auto t0 = Clock::now();
        for (int i = 0; i < lora_decode; ++i) {
            if (!logits) return 1;
            const int id = static_cast<int>(std::max_element(logits, logits + info.vocab_size) - logits);
            logits = engine.forward_token(id, 1, true);
        }
        const double sec = std::max(std::chrono::duration<double>(Clock::now() - t0).count(), 1e-9);
        std::printf("lora_decode_tok_s=%.3f active_loras=%zu decode_tokens=%d\n",
                    lora_decode / sec, view.size(), lora_decode);
    }

    // 2. Greedy Prompt-Lookup Speculative Decoding vs Non-Speculative on a code-editing prompt
    {
        engine.loras().clear_all_overrides();
        engine.loras().set_auto_weights({0.0f, 0.0f, 0.0f, 0.0f});
        const std::string code_prompt =
            "<|im_start|>user\nRepeat the exact code block below verbatim:\n"
            "int compute_sum(const std::vector<int>& values) {\n"
            "    int total = 0;\n"
            "    for (int v : values) {\n"
            "        total += v;\n"
            "    }\n"
            "    return total;\n"
            "}\n<|im_end|>\n<|im_start|>assistant\n"
            "int compute_sum(const std::vector<int>& values) {\n";

        auto run_spec = [&](bool enable_spec) {
            engine.reset_context();
            yaver::GenerateRequest req;
            req.prompt_text = code_prompt;
            req.sampling.temperature = 0.0f;
            req.sampling.max_new_tokens = 24;
            req.sampling.force_loop_depth = 1;
            req.sampling.repetition_penalty = 1.0f;
            req.sampling.dry_multiplier = 0.0f;
            req.sampling.enable_repetition_watchdog = false;
            req.sampling.enable_evc_loop = false;
            req.sampling.dola_alpha = 0.0f;
            req.sampling.enable_speculative_lookup = enable_spec;
            req.sampling.speculative_draft_tokens = 4;
            req.has_prefill_lora_weights = true;
            req.prefill_lora_weights = {0.0f, 0.0f, 0.0f, 0.0f};
            return engine.generate(req);
        };

        const auto res_ns = run_spec(false);
        const auto res_sp = run_spec(true);
        const bool exact = (res_ns.generated_tokens == res_sp.generated_tokens);
        const double draft_rate = (res_sp.telemetry.speculative_drafted > 0)
            ? (static_cast<double>(res_sp.telemetry.speculative_accepted) /
               static_cast<double>(res_sp.telemetry.speculative_drafted))
            : 0.0;
        const double speedup = (res_ns.telemetry.decode_tok_per_sec > 0.0)
            ? (res_sp.telemetry.decode_tok_per_sec / res_ns.telemetry.decode_tok_per_sec)
            : 0.0;
        std::printf("spec_parity bit_exact=%s tokens=%zu drafted=%u accepted=%u "
                    "accept_rate=%.3f nonspec_tok_s=%.3f spec_tok_s=%.3f speedup=%.3fx\n",
                    exact ? "yes" : "no", res_sp.generated_tokens.size(),
                    res_sp.telemetry.speculative_drafted, res_sp.telemetry.speculative_accepted,
                    draft_rate, res_ns.telemetry.decode_tok_per_sec,
                    res_sp.telemetry.decode_tok_per_sec, speedup);
        if (!exact) return 1;
    }

    // 3. T=1 vs T=2 vs T=3 latency + mean log-likelihood on a short math/reasoning prompt
    {
        engine.loras().clear_all_overrides();
        engine.loras().set_auto_weights({0.0f, 0.0f, 0.0f, 0.0f});
        const auto math_ids = engine.tokenizer().encode(
            "<|im_start|>user\nProve why the sum of two odd integers is always even.<|im_end|>\n"
            "<|im_start|>assistant\nLet a = 2k+1 and b = 2m+1. Then a+b = 2(k+m+1), which is even.",
            false, engine.header().bos_id);
        const size_t n_tok = std::min<size_t>(math_ids.size(), 24);
        if (n_tok >= 2) {
            for (int depth : {1, 2, 3}) {
                engine.reset_context();
                double sum_ll = 0.0;
                const auto t0 = Clock::now();
                for (size_t i = 0; i + 1 < n_tok; ++i) {
                    const float* lg = engine.forward_token(math_ids[i], depth, true);
                    if (!lg) return 1;
                    double max_l = -1e30;
                    for (uint32_t v = 0; v < info.vocab_size; ++v) {
                        if (std::isfinite(lg[v]) && lg[v] > max_l) max_l = lg[v];
                    }
                    double sum_e = 0.0;
                    for (uint32_t v = 0; v < info.vocab_size; ++v) {
                        if (std::isfinite(lg[v])) {
                            const double d = static_cast<double>(lg[v]) - max_l;
                            if (d > -700.0) sum_e += std::exp(d);
                        }
                    }
                    const int32_t target = math_ids[i + 1];
                    const double log_p = (static_cast<double>(lg[target]) - max_l) -
                                         std::log(std::max(sum_e, 1e-300));
                    sum_ll += log_p;
                }
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                const double mean_ll = sum_ll / static_cast<double>(n_tok - 1);
                std::printf("loop_cmp depth=%d tokens=%zu ms=%.2f tok_s=%.3f mean_ll=%.6f\n",
                            depth, n_tok - 1, ms,
                            (n_tok - 1) / std::max(ms * 1e-3, 1e-9), mean_ll);
            }
        }
    }
    return 0;
}
