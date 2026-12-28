#pragma once

#include "cognition/ir.hpp"
#include "tools/mini_json.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::memory_graph {

enum class MemoryPartition : uint8_t {
    EPISODIC = 0,
    SEMANTIC = 1,
    PROCEDURAL = 2,
    PREFERENCE = 3,
    PROJECT = 4,
    ARTIFACT = 5,
};

enum class GraphNodeKind : uint8_t {
    ENTITY = 0,
    REQUIREMENT = 1,
    ARTIFACT = 2,
    CONCEPT = 3,
    PROCEDURE = 4,
    EPISODE = 5,
    TOPIC = 6,
};

enum class GraphEdgeKind : uint8_t {
    DEPENDS_ON = 0,
    SUPERSEDES = 1,
    PRODUCED_BY = 2,
    DERIVED_FROM = 3,
    RELATES_TO = 4,
    PREFERS = 5,
    CONFLICTS_WITH = 6,
    MODIFIES = 7,
};

enum class FollowupKind : uint8_t {
    INDEPENDENT_REQUEST = 0,
    REQUIREMENT_ADD = 1,
    CORRECTION_SUPERSEDE = 2,
    INTERRUPTION = 3,
    TOPIC_TRANSITION = 4,
    ARTIFACT_REF_MODIFY = 5,
    CLARIFICATION = 6,
};

const char* memory_partition_name(MemoryPartition p) noexcept;
const char* graph_node_kind_name(GraphNodeKind k) noexcept;
const char* graph_edge_kind_name(GraphEdgeKind k) noexcept;
const char* followup_kind_name(FollowupKind k) noexcept;

struct TemporalNode {
    std::string id;
    GraphNodeKind kind = GraphNodeKind::CONCEPT;
    MemoryPartition partition = MemoryPartition::SEMANTIC;
    std::string key;
    std::string label;
    std::string content;
    uint64_t version = 1;
    int64_t valid_from_ts = 0;
    int64_t valid_to_ts = 0; // 0 = currently active
    uint64_t tx_id = 0;
    float confidence = 1.0f;
    std::string artifact_handle;
    std::map<std::string, std::string> metadata;

    bool is_active(int64_t as_of_ts = 0) const noexcept {
        if (as_of_ts <= 0) return valid_to_ts == 0;
        return valid_from_ts <= as_of_ts && (valid_to_ts == 0 || valid_to_ts > as_of_ts);
    }
};

struct TemporalEdge {
    std::string id;
    std::string from_id;
    std::string to_id;
    GraphEdgeKind kind = GraphEdgeKind::RELATES_TO;
    float weight = 1.0f;
    int64_t valid_from_ts = 0;
    int64_t valid_to_ts = 0; // 0 = currently active
    uint64_t tx_id = 0;

    bool is_active(int64_t as_of_ts = 0) const noexcept {
        if (as_of_ts <= 0) return valid_to_ts == 0;
        return valid_from_ts <= as_of_ts && (valid_to_ts == 0 || valid_to_ts > as_of_ts);
    }
};

struct FollowupAnalysis {
    FollowupKind kind = FollowupKind::INDEPENDENT_REQUEST;
    float confidence = 0.0f;
    std::vector<TemporalNode> preserved_requirements;
    std::vector<std::string> superseded_requirement_ids;
    std::vector<std::string> referenced_artifact_ids;
    std::vector<std::string> selective_regen_targets;
    std::string rationale;
};

struct TxRecord {
    uint64_t tx_id = 0;
    uint64_t kv_checkpoint_id = 0;
    bool committed = false;
    bool rolled_back = false;
    std::string tool_receipt;
    int64_t start_ts = 0;
    int64_t end_ts = 0;
};

// Strictly zero-delete bi-temporal knowledge graph with artifact lineage,
// dependency-aware selective invalidation, follow-up requirement preservation,
// and atomic snapshot-backed transaction rollback.
class TemporalKnowledgeGraph {
public:
    TemporalKnowledgeGraph() = default;

    // Inserts a new node without overwriting existing records (zero-delete).
    // If node.id is empty, assigns a deterministic sequential ID.
    // Returns inserted node ID, or empty string if node.id already exists.
    std::string add_node(TemporalNode node);

    // Inserts a directed typed edge between two existing nodes.
    // Returns edge ID, or empty string if either endpoint does not exist.
    std::string add_edge(TemporalEdge edge);

    // Bi-temporal supersession: closes old node (valid_to_ts = now_ts), inserts
    // new_node with version = old.version + 1, and adds a SUPERSEDES edge.
    // Never deletes old node. Returns new node ID or empty string on failure.
    std::string supersede_node(std::string_view old_id, TemporalNode new_node, int64_t now_ts);

    // Soft-closes an active edge by setting valid_to_ts = now_ts (never deletes).
    bool retire_edge(std::string_view edge_id, int64_t now_ts);

    // Registers an ArtifactIR as a versioned ARTIFACT node with DEPENDS_ON edges
    // to dep_node_ids and DERIVED_FROM/SUPERSEDES lineage for parent_handles.
    std::string register_artifact(const cognition::ArtifactIR& art,
                                  const std::vector<std::string>& dep_node_ids,
                                  int64_t now_ts);

    // Traverses reverse DEPENDS_ON / DERIVED_FROM edges over active nodes and
    // returns the minimal topologically-ordered list of downstream nodes needing
    // regeneration. Unaffected siblings are untouched; changed_node_id is excluded.
    std::vector<std::string> compute_invalidation_set(std::string_view changed_node_id) const;

    // Returns complete version/derivation lineage ordered chronologically.
    std::vector<TemporalNode> get_lineage(std::string_view node_id) const;

    // Classifies conversational follow-up transition, resolves artifact references,
    // preserves non-contradicted active requirements, and computes selective regen targets.
    FollowupAnalysis analyze_followup(const cognition::PlanDAG& current_plan, int64_t now_ts) const;

    // Multi-signal retrieval combining lexical BM25-style overlap, exponential
    // recency decay, graph centrality/1-hop boost, and partition weighting.
    std::vector<TemporalNode> query_relevant(std::string_view query,
                                             const MemoryPartition* partition_filter,
                                             size_t top_k,
                                             int64_t now_ts) const;

    // Transactional consistency journal with atomic state rollback.
    uint64_t begin_tx(uint64_t kv_checkpoint_id = 0);
    bool commit_tx(uint64_t tx_id, std::string_view tool_receipt = "");
    bool rollback_tx(uint64_t tx_id);

    // Read accessors.
    const TemporalNode* get_node(std::string_view id) const noexcept;
    const TemporalEdge* get_edge(std::string_view id) const noexcept;
    std::vector<TemporalNode> active_nodes(const MemoryPartition* partition_filter = nullptr,
                                           const GraphNodeKind* kind_filter = nullptr) const;
    std::vector<TemporalNode> all_nodes() const;
    std::vector<TemporalEdge> active_edges() const;
    std::vector<TemporalEdge> all_edges() const;
    const std::vector<TxRecord>& tx_journal() const noexcept { return tx_journal_; }

    size_t node_count() const noexcept { return nodes_.size(); }
    size_t active_node_count() const noexcept;
    size_t edge_count() const noexcept { return edges_.size(); }

    // Lossless JSON serialization preserving full bi-temporal history & tx journal.
    json::Value to_json() const;
    bool from_json(const json::Value& v);

private:
    struct GraphSnapshot {
        std::vector<TemporalNode> nodes;
        std::unordered_map<std::string, size_t> node_index;
        std::vector<TemporalEdge> edges;
        std::unordered_map<std::string, size_t> edge_index;
        std::unordered_map<std::string, std::vector<size_t>> out_edges;
        std::unordered_map<std::string, std::vector<size_t>> in_edges;
        uint64_t next_node_seq = 1;
        uint64_t next_edge_seq = 1;
    };

    GraphSnapshot capture_snapshot() const;
    void restore_snapshot(const GraphSnapshot& snap);
    void rebuild_indices();

    std::string make_node_id();
    std::string make_edge_id();
    TxRecord* find_tx(uint64_t tx_id) noexcept;

    std::vector<TemporalNode> nodes_;
    std::unordered_map<std::string, size_t> node_index_;
    std::vector<TemporalEdge> edges_;
    std::unordered_map<std::string, size_t> edge_index_;
    std::unordered_map<std::string, std::vector<size_t>> out_edges_;
    std::unordered_map<std::string, std::vector<size_t>> in_edges_;

    uint64_t next_node_seq_ = 1;
    uint64_t next_edge_seq_ = 1;
    uint64_t next_tx_id_ = 1;
    uint64_t current_tx_id_ = 0;

    std::vector<TxRecord> tx_journal_;
    std::map<uint64_t, GraphSnapshot> open_tx_snapshots_;
};

} // namespace yaver::memory_graph
