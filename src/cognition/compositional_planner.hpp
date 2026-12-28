#pragma once

#include "cognition/ir.hpp"
#include "knowledge/knowledge_ml.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::cognition {

struct DiscourseArtifactRef {
    std::string handle;
    std::string title;
    std::string kind;
    int64_t ts = 0;
};

struct DiscourseRequirementRef {
    std::string id;
    std::string key;
    std::string value;
    bool hard = true;
};

// Lightweight read-only snapshot of prior continuous conversation context
// supplied by memory/graph layers for entity & coreference resolution.
struct DiscourseMemorySnapshot {
    std::vector<ResolvedEntity> recent_entities;
    std::vector<DiscourseArtifactRef> recent_artifacts;
    std::vector<std::string> numbered_items;
    std::vector<DiscourseRequirementRef> active_requirements;
    std::string last_topic;
    std::string last_assistant_summary;
};

struct VerificationSummary {
    bool all_hard_passed = false;
    size_t total_criteria = 0;
    size_t passed_criteria = 0;
    std::vector<std::string> missing;
    std::string report;
};

// Pure compositional analyzer, probabilistic intent estimator, DAG scheduler,
// dynamic replanner, and objective completion verifier.
// Does NOT execute tools or duplicate CognitiveController execution paths.
class CompositionalPlanner {
public:
    CompositionalPlanner() = default;

    // Transforms any user prompt (+ optional discourse context, offline semantic
    // encoder, and connectivity state) into a typed, topologically ordered PlanDAG.
    PlanDAG plan(std::string_view prompt,
                 const DiscourseMemorySnapshot* discourse = nullptr,
                 const knowledge::KnowledgeSemanticEncoder* encoder = nullptr,
                 bool is_online = false) const;

    // Controlled single-keyword baseline ONLY for offline ablation benchmarks.
    PlanDAG decompose_keyword_baseline(std::string_view prompt) const;

    // Dynamically inserts a bounded repair or fallback node when a DAG node fails
    // and updates topo_order. Returns false if node is missing or retry budget exhausted.
    bool replan_on_failure(PlanDAG& dag,
                           std::string_view failed_node_id,
                           std::string_view error_reason) const;

    // Independently checks every CompletionCriterion against response text and artifacts.
    // Transitions dag.overall_state to VERIFIED only if all hard criteria pass, else FAILED.
    VerificationSummary verify_completion(PlanDAG& dag,
                                          std::string_view response_text,
                                          const std::vector<ArtifactIR>& artifacts) const;

    // Exposed deterministic linguistic utilities (reusable by memory/eval layers).
    static std::string fold_utf8_lower(std::string_view s);
    static std::string utf8_lower(std::string_view s);
    static std::vector<std::string> detect_languages(std::string_view raw_prompt,
                                                     std::string_view folded_prompt);
    static std::vector<std::string> split_clauses(std::string_view prompt);
    static std::vector<std::string> compute_topo_order(const std::vector<PlanNode>& nodes,
                                                       const std::vector<PlanEdge>& edges,
                                                       bool* had_cycle = nullptr);

private:
    struct EncoderCache {
        const knowledge::KnowledgeSemanticEncoder* owner = nullptr;
        uint32_t sem_dim = 0;
        uint32_t doc_count = 0;
        std::array<std::vector<float>, kNumIntentDims> prototypes;
        bool ready = false;
    };

    const std::array<std::vector<float>, kNumIntentDims>* get_intent_prototypes(
        const knowledge::KnowledgeSemanticEncoder* encoder) const;

    mutable std::mutex proto_mu_;
    mutable EncoderCache proto_cache_;
};

} // namespace yaver::cognition
