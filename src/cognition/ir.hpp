#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::cognition {

// Explicit artifact and task lifecycle states required for verified delivery.
enum class LifecycleState : uint8_t {
    PLANNED = 0,
    GENERATED = 1,
    STAGED = 2,
    EXECUTED = 3,
    VERIFIED = 4,
    DELIVERED = 5,
    FAILED = 6,
};

inline constexpr const char* lifecycle_state_name(LifecycleState s) noexcept {
    switch (s) {
        case LifecycleState::PLANNED:   return "PLANNED";
        case LifecycleState::GENERATED: return "GENERATED";
        case LifecycleState::STAGED:    return "STAGED";
        case LifecycleState::EXECUTED:  return "EXECUTED";
        case LifecycleState::VERIFIED:  return "VERIFIED";
        case LifecycleState::DELIVERED: return "DELIVERED";
        case LifecycleState::FAILED:    return "FAILED";
    }
    return "UNKNOWN";
}

// High-level compositional intent dimensions (multi-label, non-exclusive).
enum class IntentDim : uint8_t {
    CONVERSATION = 0,
    COMPUTE_MATH = 1,
    CODE_BUILD = 2,
    VISUAL_DESIGN = 3,
    ANIMATION = 4,
    GAME_DEV = 5,
    TEACH_ADAPTIVE = 6,
    KNOWLEDGE_RESEARCH = 7,
    CREATIVE_WRITE = 8,
    FILE_TOOLS = 9,
    SYSTEM_EXEC = 10,
    MEMORY_FOLLOWUP = 11,
    COUNT = 12,
};

inline constexpr size_t kNumIntentDims = static_cast<size_t>(IntentDim::COUNT);

inline constexpr const char* intent_dim_name(IntentDim d) noexcept {
    switch (d) {
        case IntentDim::CONVERSATION:       return "conversation";
        case IntentDim::COMPUTE_MATH:       return "compute_math";
        case IntentDim::CODE_BUILD:         return "code_build";
        case IntentDim::VISUAL_DESIGN:      return "visual_design";
        case IntentDim::ANIMATION:          return "animation";
        case IntentDim::GAME_DEV:           return "game_dev";
        case IntentDim::TEACH_ADAPTIVE:     return "teach_adaptive";
        case IntentDim::KNOWLEDGE_RESEARCH: return "knowledge_research";
        case IntentDim::CREATIVE_WRITE:     return "creative_write";
        case IntentDim::FILE_TOOLS:         return "file_tools";
        case IntentDim::SYSTEM_EXEC:        return "system_exec";
        case IntentDim::MEMORY_FOLLOWUP:    return "memory_followup";
        default:                            return "unknown";
    }
}

enum class ExecutionEngine : uint8_t {
    LLM_AUTOREGRESSIVE = 0,
    COMPUTE_NATIVE = 1,
    VISUAL_NATIVE = 2,
    ANIMATION_NATIVE = 3,
    GAME_PROJECT_NATIVE = 4,
    TEACHING_NATIVE = 5,
    KNOWLEDGE_RETRIEVAL = 6,
    TOOL_SANDBOX = 7,
    VERIFIER_REPAIR = 8,
};

inline constexpr const char* execution_engine_name(ExecutionEngine e) noexcept {
    switch (e) {
        case ExecutionEngine::LLM_AUTOREGRESSIVE:  return "llm_autoregressive";
        case ExecutionEngine::COMPUTE_NATIVE:      return "compute_native";
        case ExecutionEngine::VISUAL_NATIVE:       return "visual_native";
        case ExecutionEngine::ANIMATION_NATIVE:    return "animation_native";
        case ExecutionEngine::GAME_PROJECT_NATIVE: return "game_project_native";
        case ExecutionEngine::TEACHING_NATIVE:     return "teaching_native";
        case ExecutionEngine::KNOWLEDGE_RETRIEVAL: return "knowledge_retrieval";
        case ExecutionEngine::TOOL_SANDBOX:        return "tool_sandbox";
        case ExecutionEngine::VERIFIER_REPAIR:     return "verifier_repair";
    }
    return "unknown";
}

// ============================================================================
// Pillar A <-> Pillar C Zero-Alloc Grammar-Constrained Decoding Contract
// ============================================================================
// Supports snapshot()/restore() so speculative-decoding draft rollbacks stay
// bit-for-bit synchronized with incremental JSON/EBNF parser state.
struct ConstraintSnapshot {
    uint64_t state_id = 0;
    uint32_t depth = 0;
    uint32_t cursor = 0;
    std::vector<uint32_t> stack;
    std::string partial_token;
};

class ILogitConstraint {
public:
    virtual ~ILogitConstraint() = default;

    // Masks disallowed token logits in-place (typically setting them to -INF).
    // Returns number of allowed tokens (>0 on valid state).
    virtual size_t mask_logits(float* logits, size_t vocab_size) const = 0;

    // Optional deterministic fast-forward: if exactly one continuation token ID
    // is forced by the grammar (e.g., boilerplate JSON key/delimiter), returns
    // that token ID; otherwise returns -1.
    virtual int32_t forced_next_token() const noexcept { return -1; }

    // Advances the incremental constraint state with the committed token ID.
    // Returns false if the token violates the grammar.
    virtual bool accept(int32_t token_id) = 0;

    // True when the grammar has reached a valid terminal state.
    virtual bool is_complete() const noexcept = 0;

    virtual void reset() = 0;

    // Speculative decoding / beam rollback state capture & restore.
    virtual ConstraintSnapshot snapshot() const = 0;
    virtual void restore(const ConstraintSnapshot& snap) = 0;
};

// ============================================================================
// Shared Typed Intermediate Representations (PlanDAG, ComputeIR, ArtifactIR, TraceIR)
// ============================================================================

enum class ConstraintKind : uint8_t {
    NEGATION = 0,          // "without X", "do not use Y", "olmadan"
    FORMAT = 1,            // "JSON", "SVG", "GIF", "HTML", "C++20", "Markdown"
    LANGUAGE = 2,          // "Turkish", "English", "bilingual"
    STYLE_TONE = 3,        // "concise", "academic", "poetic", "no fluff", "accessible"
    LENGTH_BUDGET = 4,     // "under 200 words", "3 stanzas", "60 fps"
    ENVIRONMENT = 5,       // "offline", "no external libs", "Ryzen CPU", "read-only"
    DOMAIN_NUMERIC = 6,    // "x in [0, 10]", "tolerance 1e-6", "800x600"
    SAFETY_INVARIANT = 7,  // "never delete", "permission required"
};

struct PromptConstraint {
    ConstraintKind kind = ConstraintKind::FORMAT;
    std::string key;
    std::string value;
    bool negated = false;
    bool hard = true;
    float confidence = 1.0f;
};

struct CompletionCriterion {
    std::string id;
    std::string description;
    std::string check_type; // "non_empty", "math_verified", "schema_valid", "svg_valid",
                            // "gif_valid", "html_offline", "compiles", "tests_pass",
                            // "negation_respected", "language_match", "contrast_wcag"
    std::string expected_value;
    bool satisfied = false;
    std::string evidence;
};

struct PlanObjective {
    std::string id;
    std::string text;
    IntentDim primary_intent = IntentDim::CONVERSATION;
    ExecutionEngine preferred_engine = ExecutionEngine::LLM_AUTOREGRESSIVE;
    float priority = 1.0f;
    bool implicit = false;
    std::vector<std::string> entities;
};

struct ExecutionBudget {
    uint32_t max_time_ms = 2000;
    uint32_t max_tokens = 512;
    uint32_t max_retries = 2;
    uint32_t max_memory_mb = 256;
    int recommended_loop_depth = 1; // 1 = fast, 2 = deep looped reasoning
};

struct PlanNode {
    std::string id;
    std::string label;
    ExecutionEngine engine = ExecutionEngine::LLM_AUTOREGRESSIVE;
    IntentDim intent = IntentDim::CONVERSATION;
    std::string action_spec;
    std::string grammar_id;      // optional grammar ID for constrained decoding
    std::string expected_output; // "text", "math_cert", "svg", "gif", "html", "project", "lesson"
    ExecutionBudget budget;
    LifecycleState state = LifecycleState::PLANNED;
    float evc_score = 0.0f;      // Expected Value of Computation
    std::vector<std::string> input_artifact_ids;
    std::string output_artifact_id;
    std::string verification_note;
    int retries_used = 0;
};

struct PlanEdge {
    std::string from_node;
    std::string to_node;
    std::string relation = "depends_on"; // "depends_on", "verifies", "refines"
};

struct ResolvedEntity {
    std::string surface;
    std::string canonical;
    std::string kind; // "file", "symbol", "artifact", "concept", "variable", "number", "url"
    bool from_history = false;
    float confidence = 1.0f;
};

struct PlanDAG {
    std::string plan_id;
    std::string original_prompt;
    std::string normalized_prompt;
    std::vector<std::string> detected_languages; // e.g., {"en"}, {"tr"}, {"en","tr"}
    bool is_multilingual = false;
    bool is_compound = false;
    bool is_correction = false;
    bool is_interruption = false;
    bool has_negations = false;
    bool has_implicit_requests = false;

    std::array<float, kNumIntentDims> intent_probs{};
    IntentDim dominant_intent = IntentDim::CONVERSATION;
    float intent_entropy = 0.0f;      // calibrated uncertainty (nats)
    float intent_margin = 0.0f;       // p1 - p2
    bool can_bypass_llm = false;      // deterministic engine can answer with higher accuracy

    // Pre-prefill hints for Pillar A (frozen before prefill!)
    std::array<float, 4> prefill_lora_weights{0.0f, 0.0f, 0.0f, 0.0f}; // [tools, code, multilingual, verify]
    int recommended_loop_depth = 1;
    float recommended_temperature = 0.55f;

    std::vector<PlanObjective> objectives;
    std::vector<PromptConstraint> constraints;
    std::vector<ResolvedEntity> entities;
    std::vector<PlanNode> nodes;
    std::vector<PlanEdge> edges;
    std::vector<std::string> topo_order;
    std::vector<CompletionCriterion> completion_criteria;
    LifecycleState overall_state = LifecycleState::PLANNED;
};

// Shared Compute IR carrying mathematical/scientific specification + verifiable certificate.
struct ComputeIR {
    std::string id;
    std::string kind; // "expr", "derivative", "integral", "equation", "linear_system",
                      // "eigen", "ode", "units", "geometry", "stats", "csp", "lp", "optimize", "sim"
    std::string input_expr;
    std::string canonical_expr;
    std::string latex_expr;
    std::string result_text;
    double numeric_value = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> numeric_vector;
    std::string units;
    bool verified = false;
    double residual_error = 0.0;
    std::string certificate; // human & machine verifiable proof trace
    double elapsed_ms = 0.0;
};

// Content-addressed bi-temporal Artifact IR (supports zero-delete versioning & lineage).
struct ArtifactIR {
    std::string handle;       // "art://<16-hex-sha256>"
    std::string sha256;
    std::string kind;         // "math_ir", "svg", "gif", "html", "code", "project", "lesson", "game", "doc"
    std::string title;
    std::string mime_type;
    std::string text_payload;
    std::vector<uint8_t> binary_payload;
    std::string staged_path;
    std::string delivered_path;
    LifecycleState state = LifecycleState::GENERATED;
    uint64_t version = 1;
    int64_t valid_from_ts = 0;
    int64_t valid_to_ts = 0;  // 0 = currently valid
    uint64_t tx_id = 0;
    std::vector<std::string> parent_handles;
    std::map<std::string, std::string> metadata;
    bool verified = false;
    std::string verification_report;
};

// Execution & Telemetry Trace IR for offline evaluation and ablation benchmarks.
struct TraceIR {
    std::string trace_id;
    std::string scenario_id;
    std::string config_label; // e.g., "baseline", "+grammar", "+compute", "+dag", "+full"
    double total_ms = 0.0;
    double compute_ms = 0.0;
    double retrieval_ms = 0.0;
    double verify_ms = 0.0;
    size_t peak_rss_kb = 0;
    uint32_t llm_tokens_saved = 0;
    uint32_t retries = 0;
    bool deterministic_bypass = false;
    bool verified_ok = false;
    float confidence = 0.0f;
    float calibration_error = 0.0f;
    std::map<std::string, double> metrics;
};

} // namespace yaver::cognition
