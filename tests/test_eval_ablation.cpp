#include "eval/eval_harness.hpp"
#include "tools/mini_json.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)      \
                      << "\n";                                                          \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

} // namespace

int main() {
    constexpr uint64_t kSeed = 0x5941564552ULL;
    const auto report = yaver::eval::OfflineEvalSuite::run_full(kSeed);

    CHECK(report.dimensions.size() == 15, "Expected exactly 15 evaluation dimensions");
    CHECK(report.ablations.size() == 8, "Expected exactly 8 controlled ablations");
    CHECK(report.total_elapsed_ms > 0.0 && report.total_elapsed_ms < 15000.0,
          "Full eval + ablation suite must finish in < 15000 ms (got " +
              std::to_string(report.total_elapsed_ms) + " ms)");
    CHECK(report.peak_rss_kb > 0 && report.peak_rss_kb < 262144,
          "Peak RSS must be > 0 and < 256 MiB (got " +
              std::to_string(report.peak_rss_kb) + " KiB)");

    for (const auto& d : report.dimensions) {
        CHECK(d.score_0_to_1 >= 0.0 && d.score_0_to_1 <= 1.0,
              "Dimension score out of [0,1]: " + d.name);
        CHECK(d.score_0_to_1 >= d.pass_threshold && d.passed,
              "Dimension failed threshold: " + d.name + " score=" +
                  std::to_string(d.score_0_to_1) + " thresh=" +
                  std::to_string(d.pass_threshold) + " details=" + d.details);
    }

    for (const auto& a : report.ablations) {
        CHECK(a.treatment_value > a.baseline_value && a.improved,
              "Ablation did not strictly improve: " + a.id +
                  " base=" + std::to_string(a.baseline_value) +
                  " treat=" + std::to_string(a.treatment_value) +
                  " notes=" + a.notes);
    }

    CHECK(report.dimensions_passed == 15, "Expected dimensions_passed == 15");
    CHECK(report.ablations_improved == 8, "Expected ablations_improved == 8");
    CHECK(report.all_passed(), "Expected report.all_passed() == true");

    // Verify lossless JSON serialization & round-trip parse.
    const std::string json_text = yaver::json::dump(report.to_json(), 2);
    yaver::json::Value parsed;
    std::string parse_err;
    CHECK(yaver::json::parse(json_text, parsed, &parse_err),
          "to_json() failed json::parse: " + parse_err);
    CHECK(parsed.is_object(), "Parsed JSON root must be object");
    CHECK(parsed.get_bool("all_passed", false), "JSON all_passed must be true");
    CHECK(parsed["dimensions"].is_array() && parsed["dimensions"].as_array().size() == 15,
          "JSON dimensions array must have 15 entries");
    CHECK(parsed["ablations"].is_array() && parsed["ablations"].as_array().size() == 8,
          "JSON ablations array must have 8 entries");

    // Verify Markdown report includes every dimension name & ablation id/name.
    const std::string md = report.to_markdown();
    CHECK(!md.empty(), "Markdown report must be non-empty");
    for (const auto& d : report.dimensions) {
        CHECK(md.find(d.name) != std::string::npos,
              "Markdown missing dimension name: " + d.name);
    }
    for (const auto& a : report.ablations) {
        CHECK(md.find(a.id) != std::string::npos,
              "Markdown missing ablation id: " + a.id);
        CHECK(md.find(a.name) != std::string::npos,
              "Markdown missing ablation name: " + a.name);
    }

    if (g_failures > 0) {
        std::cerr << "test_eval_ablation FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }

    std::cout << "[PASS] test_eval_ablation: 15/15 dimensions passed, 8/8 ablations improved, "
              << report.total_elapsed_ms << " ms, peak RSS "
              << (static_cast<double>(report.peak_rss_kb) / 1024.0) << " MiB.\n";
    return 0;
}
