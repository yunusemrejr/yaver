#pragma once

#include "cognition/ir.hpp"
#include "compute/grammar_decoder.hpp"
#include "tools/proc_util.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::compute {

// ============================================================================
// 1. Compiler Diagnostic Parser & Repair Engine
// ============================================================================
struct CompilerDiagnostic {
    std::string file;
    int line = 0;
    int col = 0;
    std::string severity; // "error", "warning", "note"
    std::string message;
    std::string suggested_fix;
};

struct RepairResult {
    bool ok = false;
    std::string final_source;
    std::string source_path;
    std::string binary_path;
    std::string staging_dir;
    int rounds_used = 0;
    std::vector<std::string> applied_fixes;
    std::vector<CompilerDiagnostic> diagnostics;
    util::ExecResult compile_exec;
    util::ExecResult run_exec;
    std::string note;
};

class CompilerRepairEngine {
public:
    static std::vector<CompilerDiagnostic> parse_gcc_diagnostics(std::string_view stderr_text);
    static std::vector<CompilerDiagnostic> parse_python_diagnostics(std::string_view stderr_text);
    static std::vector<CompilerDiagnostic> parse_node_diagnostics(std::string_view stderr_text);

    // Repairs & compiles C++ source in an isolated /tmp staging directory.
    // Never deletes user files. Optionally runs the compiled binary.
    static RepairResult repair_cpp_source(std::string_view source,
                                          std::string_view compiler_bin = "g++",
                                          int max_rounds = 5,
                                          std::string_view staging_dir = "",
                                          bool run_binary = false,
                                          int timeout_ms = 8000);

    // Repairs & syntax-checks Python source in an isolated /tmp staging directory.
    static RepairResult repair_python_source(std::string_view source,
                                             std::string_view python_bin = "python3",
                                             int max_rounds = 4,
                                             std::string_view staging_dir = "",
                                             int timeout_ms = 5000);
};

// ============================================================================
// 2. ExecutionVerifier — sandboxed runner & deterministic replay
// ============================================================================
struct SandboxRunResult {
    bool ok = false;
    double elapsed_ms = 0.0;
    std::string stdout_sha256;
    util::ExecResult exec;
};

struct ReplayResult {
    bool deterministic = false;
    bool all_succeeded = false;
    std::vector<std::string> hashes;
    std::vector<SandboxRunResult> runs;
};

class ExecutionVerifier {
public:
    static SandboxRunResult run_sandboxed(const std::vector<std::string>& argv,
                                          const util::ExecOptions& opts = default_opts());

    static ReplayResult verify_deterministic_replay(const std::vector<std::string>& argv,
                                                    int runs = 2,
                                                    const util::ExecOptions& opts = default_opts());

    static util::ExecOptions default_opts() noexcept;
};

// ============================================================================
// 3. PropertyTestHarness — SplitMix64 deterministic PRNG + shrinking
// ============================================================================
class Rng64 {
public:
    explicit Rng64(uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept : state_(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    int64_t next_int(int64_t lo, int64_t hi) noexcept {
        if (hi <= lo) return lo;
        const uint64_t span = static_cast<uint64_t>(hi - lo) + 1u;
        return lo + static_cast<int64_t>(next_u64() % span);
    }

    double next_double(double lo, double hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }

private:
    uint64_t state_;
};

struct PropertyResult {
    bool passed = false;
    int trials_run = 0;
    int shrink_steps = 0;
    uint64_t seed = 0;
    std::string counterexample;
    std::string note;
};

class PropertyTestHarness {
public:
    static PropertyResult check_int_property(const std::function<bool(int64_t)>& prop,
                                             int trials = 200,
                                             int64_t min_val = -1000,
                                             int64_t max_val = 1000,
                                             uint64_t seed = 0x9E3779B97F4A7C15ULL);

    static PropertyResult check_double_property(const std::function<bool(double)>& prop,
                                                int trials = 200,
                                                double min_val = -100.0,
                                                double max_val = 100.0,
                                                uint64_t seed = 0x9E3779B97F4A7C15ULL);

    static PropertyResult check_differential(const std::function<double(double)>& ref_fn,
                                             const std::function<double(double)>& cand_fn,
                                             int trials = 200,
                                             double min_val = -100.0,
                                             double max_val = 100.0,
                                             double tol = 1e-9,
                                             uint64_t seed = 0x9E3779B97F4A7C15ULL);
};

// ============================================================================
// 4. ArtifactSemanticValidator — SVG / HTML / GIF89a / JSON Schema / ComputeIR
// ============================================================================
struct ValidationResult {
    bool valid = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    int frame_count = 0; // populated for GIF89a
    std::string summary;
};

class ArtifactSemanticValidator {
public:
    static ValidationResult validate_svg(std::string_view svg);
    static ValidationResult validate_html_offline(std::string_view html);
    static ValidationResult validate_gif89a(const std::vector<uint8_t>& data);
    static ValidationResult validate_json_schema(std::string_view json_str,
                                                 const JsonSchema& schema);
    static ValidationResult validate_compute_ir(const cognition::ComputeIR& ir,
                                                double max_residual = 1e-6);
};

} // namespace yaver::compute
