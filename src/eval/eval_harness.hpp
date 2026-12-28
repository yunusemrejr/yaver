#pragma once

#include "tools/mini_json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yaver::eval {

struct EvalDimensionScore {
    std::string name;
    double score_0_to_1 = 0.0;
    double pass_threshold = 0.0;
    bool passed = false;
    size_t cases_run = 0;
    size_t cases_passed = 0;
    double elapsed_ms = 0.0;
    std::string details;
};

struct AblationResult {
    std::string id;
    std::string name;
    std::string metric_name;
    double baseline_value = 0.0;
    double treatment_value = 0.0;
    double absolute_gain = 0.0;
    double relative_gain_pct = 0.0;
    double baseline_ms = 0.0;
    double treatment_ms = 0.0;
    bool improved = false;
    std::string notes;
};

struct EvalConfig {
    uint64_t seed = 0x5941564552ULL; // "YAVER"
    bool quick = false;
    bool run_dimensions = true;
    bool run_ablations = true;
    std::string staging_dir = "/tmp/yaver_eval_stage";
};

struct EvalReport {
    uint64_t seed = 0x5941564552ULL;
    bool quick_mode = false;
    bool ablations_only = false;
    std::vector<EvalDimensionScore> dimensions;
    std::vector<AblationResult> ablations;
    size_t dimensions_passed = 0;
    size_t ablations_improved = 0;
    double total_elapsed_ms = 0.0;
    size_t peak_rss_kb = 0;

    yaver::json::Value to_json() const;
    std::string to_markdown() const;
    bool all_passed() const noexcept;
};

class OfflineEvalSuite {
public:
    static EvalReport run_full(uint64_t seed = 0x5941564552ULL);
    static EvalReport run_quick(uint64_t seed = 0x5941564552ULL);
    static EvalReport run_ablations_only(uint64_t seed = 0x5941564552ULL);
    static EvalReport run(const EvalConfig& cfg);

    // Reads real peak resident set size (VmHWM in KiB) from /proc/self/status.
    static size_t read_peak_rss_kb() noexcept;
};

} // namespace yaver::eval
