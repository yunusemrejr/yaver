#pragma once

#include "cognition/compositional_planner.hpp"
#include "cognition/ir.hpp"
#include "compute/grammar_decoder.hpp"
#include "compute/math_engine.hpp"
#include "knowledge/knowledge_ml.hpp"
#include "memory_graph/temporal_graph.hpp"
#include "model/tokenizer.hpp"
#include "teaching/knowledge_packs.hpp"
#include "teaching/teaching_engine.hpp"
#include "tools/mini_json.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::cognition {

struct PillarCTurnContext {
    PlanDAG dag;
    memory_graph::FollowupAnalysis followup;
    std::optional<ComputeIR> native_compute;
    std::vector<ArtifactIR> generated_artifacts;
    std::string diagnostic_summary;
    bool deterministic_bypass_ready = false;
    std::string direct_response;
};

struct KnowledgePackLookup {
    std::vector<teaching::ConceptPackEntry> concepts;
    std::vector<teaching::YunPowerHit> yunpowers;
    teaching::DiagnosticReport diagnostics;
    std::string formatted_context;
};

// Lightweight, lazy-initialized, thread-safe integration facade exposing all
// Pillar C capabilities through a single header with flat startup RSS.
class PillarCOrchestrator {
public:
    PillarCOrchestrator() = default;
    ~PillarCOrchestrator() = default;

    PillarCOrchestrator(const PillarCOrchestrator&) = delete;
    PillarCOrchestrator& operator=(const PillarCOrchestrator&) = delete;
    PillarCOrchestrator(PillarCOrchestrator&&) = delete;
    PillarCOrchestrator& operator=(PillarCOrchestrator&&) = delete;

    PillarCTurnContext analyze_and_prepare_turn(
        std::string_view prompt,
        const knowledge::KnowledgeSemanticEncoder* encoder = nullptr,
        bool is_online = false,
        int64_t now_ts = 0);

    std::unique_ptr<ILogitConstraint> make_tool_call_constraint(
        const std::vector<std::string>& allowed_tools,
        const yaver::YvrTokenizer* tokenizer) const;

    std::unique_ptr<ILogitConstraint> make_json_schema_constraint(
        const compute::JsonSchema& schema,
        const yaver::YvrTokenizer* tokenizer) const;

    bool try_generate_visual_artifact(std::string_view prompt, ArtifactIR& out_artifact);

    bool try_generate_lesson(std::string_view prompt_or_concept,
                             bool turkish,
                             uint64_t seed,
                             teaching::LessonIR& out_lesson,
                             ArtifactIR* out_html_artifact = nullptr);

    KnowledgePackLookup query_offline_knowledge(std::string_view query,
                                                size_t top_k = 4,
                                                int64_t now_ts = 0);

    VerificationSummary verify_turn_output(PlanDAG& dag,
                                           std::string_view response_text,
                                           const std::vector<ArtifactIR>& artifacts) const;

    bool record_turn_commit(const PlanDAG& dag,
                            const std::vector<ArtifactIR>& artifacts,
                            uint64_t kv_checkpoint_id,
                            std::string_view tool_receipt,
                            int64_t now_ts = 0);

    json::Value export_state_json() const;
    bool import_state_json(const json::Value& v);

    std::string status_summary() const;

    // Lazy-initialized direct subsystem accessors.
    memory_graph::TemporalKnowledgeGraph& temporal_graph();
    const memory_graph::TemporalKnowledgeGraph& temporal_graph() const;

    teaching::LearnerModel& learner_model();
    const teaching::LearnerModel& learner_model() const;

    compute::ArtifactHandleStore& artifact_store();
    const compute::ArtifactHandleStore& artifact_store() const;

    teaching::DomainKnowledgePackRegistry& packs();
    const teaching::DomainKnowledgePackRegistry& packs() const;

    teaching::YunPowersReader& yunpowers();
    const teaching::YunPowersReader& yunpowers() const;

private:
    CompositionalPlanner& ensure_planner_unlocked() const;
    compute::ComputeRegistry& ensure_compute_unlocked() const;
    memory_graph::TemporalKnowledgeGraph& ensure_graph_unlocked() const;
    teaching::LearnerModel& ensure_learner_unlocked() const;
    compute::ArtifactHandleStore& ensure_store_unlocked() const;
    teaching::DomainKnowledgePackRegistry& ensure_packs_unlocked() const;
    teaching::YunPowersReader& ensure_yunpowers_unlocked() const;
    std::shared_ptr<const compute::VocabMaskIndex> get_vocab_index_unlocked(
        const yaver::YvrTokenizer* tokenizer) const;

    DiscourseMemorySnapshot build_discourse_snapshot_unlocked() const;
    static int64_t resolve_timestamp(int64_t now_ts) noexcept;

    mutable std::mutex mu_;
    mutable std::unique_ptr<CompositionalPlanner> planner_;
    mutable std::unique_ptr<compute::ComputeRegistry> compute_;
    mutable std::unique_ptr<memory_graph::TemporalKnowledgeGraph> graph_;
    mutable std::unique_ptr<teaching::LearnerModel> learner_;
    mutable std::unique_ptr<compute::ArtifactHandleStore> store_;
    mutable std::unique_ptr<teaching::DomainKnowledgePackRegistry> packs_;
    mutable std::unique_ptr<teaching::YunPowersReader> yunpowers_;

    mutable const yaver::YvrTokenizer* cached_tokenizer_ = nullptr;
    mutable uint32_t cached_vocab_size_ = 0;
    mutable uint32_t cached_merge_count_ = 0;
    mutable uint32_t cached_special_count_ = 0;
    mutable std::shared_ptr<const compute::VocabMaskIndex> cached_vocab_;
};

} // namespace yaver::cognition
