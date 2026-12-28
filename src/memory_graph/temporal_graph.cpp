#include "memory_graph/temporal_graph.hpp"

#include "tools/proc_util.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace yaver::memory_graph {

namespace {

inline bool is_alnum_ascii(char c) noexcept {
    return std::isalnum(static_cast<unsigned char>(c)) != 0;
}

// Fast ASCII + Turkish-friendly lowercase fold for lexical matching inside graph.
std::string fold_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        if (b < 0x80u) {
            out.push_back(static_cast<char>(std::tolower(b)));
            continue;
        }
        if (i + 1 < s.size()) {
            const unsigned char b2 = static_cast<unsigned char>(s[i + 1]);
            if (b == 0xC3u) {
                if (b2 == 0x87u || b2 == 0xA7u) { out.push_back('c'); ++i; continue; }
                if (b2 == 0x96u || b2 == 0xB6u) { out.push_back('o'); ++i; continue; }
                if (b2 == 0x9Cu || b2 == 0xBCu) { out.push_back('u'); ++i; continue; }
            } else if (b == 0xC4u) {
                if (b2 == 0x9Eu || b2 == 0x9Fu) { out.push_back('g'); ++i; continue; }
                if (b2 == 0xB0u || b2 == 0xB1u) { out.push_back('i'); ++i; continue; }
            } else if (b == 0xC5u) {
                if (b2 == 0x9Eu || b2 == 0x9Fu) { out.push_back('s'); ++i; continue; }
            }
        }
        out.push_back(static_cast<char>(b));
    }
    return out;
}

std::vector<std::string> tokenize_graph_text(std::string_view text) {
    const std::string low = fold_lower(text);
    std::vector<std::string> toks;
    size_t i = 0;
    while (i < low.size()) {
        while (i < low.size() && !is_alnum_ascii(low[i]) && low[i] != '_') ++i;
        const size_t s = i;
        while (i < low.size() && (is_alnum_ascii(low[i]) || low[i] == '_')) ++i;
        if (i - s >= 2) {
            toks.emplace_back(low.substr(s, i - s));
        }
    }
    return toks;
}

std::string slug_id(std::string_view s) {
    std::string out;
    bool prev_us = false;
    for (char c : s) {
        if (is_alnum_ascii(c)) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            prev_us = false;
        } else if (!prev_us && !out.empty()) {
            out.push_back('_');
            prev_us = true;
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "item" : out;
}

bool parse_partition(std::string_view s, MemoryPartition& out) noexcept {
    if (s == "EPISODIC")   { out = MemoryPartition::EPISODIC; return true; }
    if (s == "SEMANTIC")   { out = MemoryPartition::SEMANTIC; return true; }
    if (s == "PROCEDURAL") { out = MemoryPartition::PROCEDURAL; return true; }
    if (s == "PREFERENCE") { out = MemoryPartition::PREFERENCE; return true; }
    if (s == "PROJECT")    { out = MemoryPartition::PROJECT; return true; }
    if (s == "ARTIFACT")   { out = MemoryPartition::ARTIFACT; return true; }
    return false;
}

bool parse_node_kind(std::string_view s, GraphNodeKind& out) noexcept {
    if (s == "ENTITY")      { out = GraphNodeKind::ENTITY; return true; }
    if (s == "REQUIREMENT") { out = GraphNodeKind::REQUIREMENT; return true; }
    if (s == "ARTIFACT")    { out = GraphNodeKind::ARTIFACT; return true; }
    if (s == "CONCEPT")     { out = GraphNodeKind::CONCEPT; return true; }
    if (s == "PROCEDURE")   { out = GraphNodeKind::PROCEDURE; return true; }
    if (s == "EPISODE")     { out = GraphNodeKind::EPISODE; return true; }
    if (s == "TOPIC")       { out = GraphNodeKind::TOPIC; return true; }
    return false;
}

bool parse_edge_kind(std::string_view s, GraphEdgeKind& out) noexcept {
    if (s == "DEPENDS_ON")     { out = GraphEdgeKind::DEPENDS_ON; return true; }
    if (s == "SUPERSEDES")     { out = GraphEdgeKind::SUPERSEDES; return true; }
    if (s == "PRODUCED_BY")    { out = GraphEdgeKind::PRODUCED_BY; return true; }
    if (s == "DERIVED_FROM")   { out = GraphEdgeKind::DERIVED_FROM; return true; }
    if (s == "RELATES_TO")     { out = GraphEdgeKind::RELATES_TO; return true; }
    if (s == "PREFERS")        { out = GraphEdgeKind::PREFERS; return true; }
    if (s == "CONFLICTS_WITH") { out = GraphEdgeKind::CONFLICTS_WITH; return true; }
    if (s == "MODIFIES")       { out = GraphEdgeKind::MODIFIES; return true; }
    return false;
}

float partition_weight(MemoryPartition p, bool artifact_query) noexcept {
    switch (p) {
        case MemoryPartition::PREFERENCE: return 1.25f;
        case MemoryPartition::PROJECT:    return 1.20f;
        case MemoryPartition::ARTIFACT:   return artifact_query ? 1.45f : 1.05f;
        case MemoryPartition::PROCEDURAL: return 1.10f;
        case MemoryPartition::SEMANTIC:   return 1.00f;
        case MemoryPartition::EPISODIC:   return 0.92f;
    }
    return 1.0f;
}

bool tokens_overlap(const std::vector<std::string>& a, const std::vector<std::string>& b) noexcept {
    for (const auto& ta : a) {
        for (const auto& tb : b) {
            if (ta == tb) return true;
        }
    }
    return false;
}

} // namespace

const char* memory_partition_name(MemoryPartition p) noexcept {
    switch (p) {
        case MemoryPartition::EPISODIC:   return "EPISODIC";
        case MemoryPartition::SEMANTIC:   return "SEMANTIC";
        case MemoryPartition::PROCEDURAL: return "PROCEDURAL";
        case MemoryPartition::PREFERENCE: return "PREFERENCE";
        case MemoryPartition::PROJECT:    return "PROJECT";
        case MemoryPartition::ARTIFACT:   return "ARTIFACT";
    }
    return "SEMANTIC";
}

const char* graph_node_kind_name(GraphNodeKind k) noexcept {
    switch (k) {
        case GraphNodeKind::ENTITY:      return "ENTITY";
        case GraphNodeKind::REQUIREMENT: return "REQUIREMENT";
        case GraphNodeKind::ARTIFACT:    return "ARTIFACT";
        case GraphNodeKind::CONCEPT:     return "CONCEPT";
        case GraphNodeKind::PROCEDURE:   return "PROCEDURE";
        case GraphNodeKind::EPISODE:     return "EPISODE";
        case GraphNodeKind::TOPIC:       return "TOPIC";
    }
    return "CONCEPT";
}

const char* graph_edge_kind_name(GraphEdgeKind k) noexcept {
    switch (k) {
        case GraphEdgeKind::DEPENDS_ON:     return "DEPENDS_ON";
        case GraphEdgeKind::SUPERSEDES:     return "SUPERSEDES";
        case GraphEdgeKind::PRODUCED_BY:    return "PRODUCED_BY";
        case GraphEdgeKind::DERIVED_FROM:   return "DERIVED_FROM";
        case GraphEdgeKind::RELATES_TO:     return "RELATES_TO";
        case GraphEdgeKind::PREFERS:        return "PREFERS";
        case GraphEdgeKind::CONFLICTS_WITH: return "CONFLICTS_WITH";
        case GraphEdgeKind::MODIFIES:       return "MODIFIES";
    }
    return "RELATES_TO";
}

const char* followup_kind_name(FollowupKind k) noexcept {
    switch (k) {
        case FollowupKind::INDEPENDENT_REQUEST:  return "INDEPENDENT_REQUEST";
        case FollowupKind::REQUIREMENT_ADD:      return "REQUIREMENT_ADD";
        case FollowupKind::CORRECTION_SUPERSEDE: return "CORRECTION_SUPERSEDE";
        case FollowupKind::INTERRUPTION:         return "INTERRUPTION";
        case FollowupKind::TOPIC_TRANSITION:     return "TOPIC_TRANSITION";
        case FollowupKind::ARTIFACT_REF_MODIFY:  return "ARTIFACT_REF_MODIFY";
        case FollowupKind::CLARIFICATION:        return "CLARIFICATION";
    }
    return "INDEPENDENT_REQUEST";
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

std::string TemporalKnowledgeGraph::make_node_id() {
    std::string id;
    do {
        id = "n_" + std::to_string(next_node_seq_++);
    } while (node_index_.find(id) != node_index_.end());
    return id;
}

std::string TemporalKnowledgeGraph::make_edge_id() {
    std::string id;
    do {
        id = "e_" + std::to_string(next_edge_seq_++);
    } while (edge_index_.find(id) != edge_index_.end());
    return id;
}

TxRecord* TemporalKnowledgeGraph::find_tx(uint64_t tx_id) noexcept {
    for (auto& rec : tx_journal_) {
        if (rec.tx_id == tx_id) return &rec;
    }
    return nullptr;
}

TemporalKnowledgeGraph::GraphSnapshot TemporalKnowledgeGraph::capture_snapshot() const {
    return {nodes_, node_index_, edges_, edge_index_, out_edges_, in_edges_,
            next_node_seq_, next_edge_seq_};
}

void TemporalKnowledgeGraph::restore_snapshot(const GraphSnapshot& snap) {
    nodes_ = snap.nodes;
    node_index_ = snap.node_index;
    edges_ = snap.edges;
    edge_index_ = snap.edge_index;
    out_edges_ = snap.out_edges;
    in_edges_ = snap.in_edges;
    next_node_seq_ = snap.next_node_seq;
    next_edge_seq_ = snap.next_edge_seq;
}

void TemporalKnowledgeGraph::rebuild_indices() {
    node_index_.clear();
    edge_index_.clear();
    out_edges_.clear();
    in_edges_.clear();
    node_index_.reserve(nodes_.size());
    edge_index_.reserve(edges_.size());
    for (size_t i = 0; i < nodes_.size(); ++i) {
        node_index_.emplace(nodes_[i].id, i);
    }
    for (size_t i = 0; i < edges_.size(); ++i) {
        edge_index_.emplace(edges_[i].id, i);
        out_edges_[edges_[i].from_id].push_back(i);
        in_edges_[edges_[i].to_id].push_back(i);
    }
}

// ---------------------------------------------------------------------------
// Zero-delete bi-temporal mutations
// ---------------------------------------------------------------------------

std::string TemporalKnowledgeGraph::add_node(TemporalNode node) {
    if (node.id.empty()) {
        node.id = make_node_id();
    } else if (node_index_.find(node.id) != node_index_.end()) {
        // Strictly refuse destructive overwrite (zero-delete invariant).
        return {};
    }
    if (node.tx_id == 0 && current_tx_id_ != 0) {
        node.tx_id = current_tx_id_;
    }
    if (node.key.empty()) {
        node.key = slug_id(node.label.empty() ? node.id : node.label);
    }
    if (!std::isfinite(node.confidence)) node.confidence = 1.0f;
    node.confidence = std::clamp(node.confidence, 0.0f, 1.0f);

    const size_t idx = nodes_.size();
    std::string id = node.id;
    node_index_.emplace(id, idx);
    nodes_.push_back(std::move(node));
    return id;
}

std::string TemporalKnowledgeGraph::add_edge(TemporalEdge edge) {
    if (node_index_.find(edge.from_id) == node_index_.end() ||
        node_index_.find(edge.to_id) == node_index_.end()) {
        return {};
    }
    if (edge.id.empty()) {
        edge.id = make_edge_id();
    } else if (edge_index_.find(edge.id) != edge_index_.end()) {
        return {};
    }
    if (edge.tx_id == 0 && current_tx_id_ != 0) {
        edge.tx_id = current_tx_id_;
    }
    if (!std::isfinite(edge.weight)) edge.weight = 1.0f;

    // Avoid duplicate active edge with identical (from, to, kind).
    auto oit = out_edges_.find(edge.from_id);
    if (oit != out_edges_.end()) {
        for (size_t eidx : oit->second) {
            const auto& ex = edges_[eidx];
            if (ex.valid_to_ts == 0 && ex.to_id == edge.to_id && ex.kind == edge.kind) {
                return ex.id;
            }
        }
    }

    const size_t idx = edges_.size();
    std::string id = edge.id;
    edge_index_.emplace(id, idx);
    out_edges_[edge.from_id].push_back(idx);
    in_edges_[edge.to_id].push_back(idx);
    edges_.push_back(std::move(edge));
    return id;
}

std::string TemporalKnowledgeGraph::supersede_node(std::string_view old_id,
                                                   TemporalNode new_node,
                                                   int64_t now_ts) {
    auto it = node_index_.find(std::string(old_id));
    if (it == node_index_.end()) return {};
    const size_t old_idx = it->second;
    if (nodes_[old_idx].valid_to_ts != 0) {
        // Already superseded; caller must supersede the active head.
        return {};
    }

    // Preserve old snapshot fields before mutating vector (reallocation safety).
    const std::string old_id_copy = nodes_[old_idx].id;
    const std::string old_key = nodes_[old_idx].key;
    const GraphNodeKind old_kind = nodes_[old_idx].kind;
    const MemoryPartition old_part = nodes_[old_idx].partition;
    const uint64_t old_version = nodes_[old_idx].version;

    // Soft-close old node (zero-delete!).
    nodes_[old_idx].valid_to_ts = (now_ts > 0) ? now_ts : 1;

    if (new_node.id.empty() || new_node.id == old_id_copy ||
        node_index_.find(new_node.id) != node_index_.end()) {
        new_node.id = make_node_id();
    }
    if (new_node.key.empty()) new_node.key = old_key;
    if (new_node.label.empty()) new_node.label = nodes_[old_idx].label;
    // Inherit kind/partition when caller leaves defaults on a non-default old node?
    // Respect explicit values while keeping key/version strictly chained.
    if (new_node.kind == GraphNodeKind::CONCEPT && old_kind != GraphNodeKind::CONCEPT) {
        new_node.kind = old_kind;
    }
    if (new_node.partition == MemoryPartition::SEMANTIC && old_part != MemoryPartition::SEMANTIC) {
        new_node.partition = old_part;
    }
    new_node.version = old_version + 1;
    new_node.valid_from_ts = (now_ts > 0) ? now_ts : nodes_[old_idx].valid_to_ts;
    new_node.valid_to_ts = 0;
    if (current_tx_id_ != 0) new_node.tx_id = current_tx_id_;

    const std::string new_id = add_node(std::move(new_node));
    if (new_id.empty()) {
        // Restore old valid_to_ts if insertion unexpectedly failed.
        nodes_[old_idx].valid_to_ts = 0;
        return {};
    }

    TemporalEdge sup;
    sup.from_id = new_id;
    sup.to_id = old_id_copy;
    sup.kind = GraphEdgeKind::SUPERSEDES;
    sup.weight = 1.0f;
    sup.valid_from_ts = now_ts;
    sup.valid_to_ts = 0;
    sup.tx_id = current_tx_id_;
    add_edge(std::move(sup));
    return new_id;
}

bool TemporalKnowledgeGraph::retire_edge(std::string_view edge_id, int64_t now_ts) {
    auto it = edge_index_.find(std::string(edge_id));
    if (it == edge_index_.end()) return false;
    auto& e = edges_[it->second];
    if (e.valid_to_ts != 0) return false;
    e.valid_to_ts = (now_ts > 0) ? now_ts : 1;
    return true;
}

// ---------------------------------------------------------------------------
// Artifact versioning & dependency-aware selective invalidation
// ---------------------------------------------------------------------------

std::string TemporalKnowledgeGraph::register_artifact(const cognition::ArtifactIR& art,
                                                      const std::vector<std::string>& dep_node_ids,
                                                      int64_t now_ts) {
    TemporalNode node;
    node.kind = GraphNodeKind::ARTIFACT;
    node.partition = MemoryPartition::ARTIFACT;
    node.key = art.handle.empty() ? (art.kind + ":" + slug_id(art.title)) : art.handle;
    node.label = art.title.empty() ? art.kind : art.title;
    node.content = !art.text_payload.empty()
                       ? art.text_payload.substr(0, 4096)
                       : art.verification_report;
    node.version = art.version > 0 ? art.version : 1;
    node.valid_from_ts = now_ts > 0 ? now_ts : art.valid_from_ts;
    node.valid_to_ts = 0;
    node.tx_id = current_tx_id_ != 0 ? current_tx_id_ : art.tx_id;
    node.confidence = art.verified ? 1.0f : 0.75f;
    node.artifact_handle = art.handle;
    node.metadata = art.metadata;
    node.metadata["artifact_kind"] = art.kind;
    node.metadata["mime_type"] = art.mime_type;
    node.metadata["verified"] = art.verified ? "true" : "false";
    if (!art.sha256.empty()) node.metadata["sha256"] = art.sha256;

    // Look for active parent artifacts to chain version/derivation lineage.
    std::vector<std::string> parent_node_ids;
    for (const auto& ph : art.parent_handles) {
        if (ph.empty()) continue;
        for (const auto& n : nodes_) {
            if (n.kind == GraphNodeKind::ARTIFACT &&
                (n.artifact_handle == ph || n.id == ph)) {
                parent_node_ids.push_back(n.id);
                break;
            }
        }
    }

    std::string node_id;
    // Supersede the first active parent artifact if present; else insert fresh.
    std::string active_parent;
    for (const auto& pid : parent_node_ids) {
        const TemporalNode* pn = get_node(pid);
        if (pn && pn->is_active()) {
            active_parent = pid;
            break;
        }
    }
    if (!active_parent.empty()) {
        node_id = supersede_node(active_parent, std::move(node), now_ts);
    } else {
        node_id = add_node(std::move(node));
    }
    if (node_id.empty()) return {};

    for (const auto& pid : parent_node_ids) {
        TemporalEdge e;
        e.from_id = node_id;
        e.to_id = pid;
        e.kind = GraphEdgeKind::DERIVED_FROM;
        e.weight = 1.0f;
        e.valid_from_ts = now_ts;
        add_edge(std::move(e));
    }
    for (const auto& dep_id : dep_node_ids) {
        if (node_index_.find(dep_id) == node_index_.end()) continue;
        TemporalEdge e;
        e.from_id = node_id;
        e.to_id = dep_id;
        e.kind = GraphEdgeKind::DEPENDS_ON;
        e.weight = 1.0f;
        e.valid_from_ts = now_ts;
        add_edge(std::move(e));
    }
    return node_id;
}

std::vector<std::string> TemporalKnowledgeGraph::compute_invalidation_set(
    std::string_view changed_node_id) const {
    const std::string start_id(changed_node_id);
    if (node_index_.find(start_id) == node_index_.end()) return {};

    // BFS over reverse DEPENDS_ON / DERIVED_FROM edges to discover affected active nodes.
    // An edge (u -> v) with DEPENDS_ON/DERIVED_FROM means u depends on v, so changing v affects u.
    std::unordered_set<std::string> affected;
    std::queue<std::string> q;
    q.push(start_id);

    while (!q.empty()) {
        const std::string cur = std::move(q.front());
        q.pop();
        auto iit = in_edges_.find(cur);
        if (iit == in_edges_.end()) continue;
        for (size_t eidx : iit->second) {
            const auto& e = edges_[eidx];
            if (e.valid_to_ts != 0) continue;
            if (e.kind != GraphEdgeKind::DEPENDS_ON && e.kind != GraphEdgeKind::DERIVED_FROM) {
                continue;
            }
            const auto nit = node_index_.find(e.from_id);
            if (nit == node_index_.end()) continue;
            if (nodes_[nit->second].valid_to_ts != 0) continue;
            if (e.from_id == start_id) continue;
            if (affected.insert(e.from_id).second) {
                q.push(e.from_id);
            }
        }
    }

    if (affected.empty()) return {};

    // Topological sort of the affected subgraph (upstream before downstream).
    // Edge direction for regen order: dependency (to_id) -> dependent (from_id).
    std::unordered_map<std::string, size_t> indeg;
    std::unordered_map<std::string, std::vector<std::string>> regen_adj;
    for (const auto& id : affected) indeg[id] = 0;

    for (const auto& id : affected) {
        auto oit = out_edges_.find(id);
        if (oit == out_edges_.end()) continue;
        for (size_t eidx : oit->second) {
            const auto& e = edges_[eidx];
            if (e.valid_to_ts != 0) continue;
            if (e.kind != GraphEdgeKind::DEPENDS_ON && e.kind != GraphEdgeKind::DERIVED_FROM) {
                continue;
            }
            if (affected.count(e.to_id) > 0 && e.to_id != id) {
                regen_adj[e.to_id].push_back(id);
                ++indeg[id];
            }
        }
    }

    std::priority_queue<std::string, std::vector<std::string>, std::greater<std::string>> pq;
    for (const auto& [id, d] : indeg) {
        if (d == 0) pq.push(id);
    }

    std::vector<std::string> ordered;
    ordered.reserve(affected.size());
    std::unordered_set<std::string> emitted;
    while (!pq.empty()) {
        std::string u = pq.top();
        pq.pop();
        if (!emitted.insert(u).second) continue;
        ordered.push_back(u);
        auto ait = regen_adj.find(u);
        if (ait != regen_adj.end()) {
            for (const auto& v : ait->second) {
                if (--indeg[v] == 0) pq.push(v);
            }
        }
    }
    // Cycle-guard fallback: deterministic sorted append.
    if (ordered.size() < affected.size()) {
        std::vector<std::string> rem;
        for (const auto& id : affected) {
            if (emitted.count(id) == 0) rem.push_back(id);
        }
        std::sort(rem.begin(), rem.end());
        ordered.insert(ordered.end(), rem.begin(), rem.end());
    }
    return ordered;
}

std::vector<TemporalNode> TemporalKnowledgeGraph::get_lineage(std::string_view node_id) const {
    const std::string start_id(node_id);
    if (node_index_.find(start_id) == node_index_.end()) return {};

    // Gather connected version/derivation history across SUPERSEDES (both directions)
    // and DERIVED_FROM (backward).
    std::unordered_set<std::string> visited;
    std::queue<std::string> q;
    visited.insert(start_id);
    q.push(start_id);

    while (!q.empty()) {
        const std::string cur = std::move(q.front());
        q.pop();
        auto oit = out_edges_.find(cur);
        if (oit != out_edges_.end()) {
            for (size_t eidx : oit->second) {
                const auto& e = edges_[eidx];
                if (e.kind == GraphEdgeKind::SUPERSEDES || e.kind == GraphEdgeKind::DERIVED_FROM) {
                    if (visited.insert(e.to_id).second) q.push(e.to_id);
                }
            }
        }
        auto iit = in_edges_.find(cur);
        if (iit != in_edges_.end()) {
            for (size_t eidx : iit->second) {
                const auto& e = edges_[eidx];
                if (e.kind == GraphEdgeKind::SUPERSEDES || e.kind == GraphEdgeKind::DERIVED_FROM) {
                    if (visited.insert(e.from_id).second) q.push(e.from_id);
                }
            }
        }
    }

    std::vector<TemporalNode> out;
    out.reserve(visited.size());
    for (const auto& id : visited) {
        auto it = node_index_.find(id);
        if (it != node_index_.end()) out.push_back(nodes_[it->second]);
    }
    std::sort(out.begin(), out.end(), [](const TemporalNode& a, const TemporalNode& b) {
        if (a.valid_from_ts != b.valid_from_ts) return a.valid_from_ts < b.valid_from_ts;
        if (a.version != b.version) return a.version < b.version;
        return a.id < b.id;
    });
    return out;
}

// ---------------------------------------------------------------------------
// Follow-up intelligence & requirement preservation
// ---------------------------------------------------------------------------

FollowupAnalysis TemporalKnowledgeGraph::analyze_followup(const cognition::PlanDAG& current_plan,
                                                          int64_t now_ts) const {
    (void)now_ts;
    FollowupAnalysis res;
    const auto prompt_toks = tokenize_graph_text(current_plan.normalized_prompt);

    std::vector<TemporalNode> active_reqs;
    std::vector<TemporalNode> active_arts;
    std::vector<TemporalNode> active_topics;
    for (const auto& n : nodes_) {
        if (!n.is_active()) continue;
        if (n.kind == GraphNodeKind::REQUIREMENT) active_reqs.push_back(n);
        else if (n.kind == GraphNodeKind::ARTIFACT) active_arts.push_back(n);
        else if (n.kind == GraphNodeKind::TOPIC) active_topics.push_back(n);
    }

    // 1. Resolve referenced artifacts from plan entities (history refs + lexical title/key match).
    std::unordered_set<std::string> ref_art_set;
    for (const auto& ent : current_plan.entities) {
        const std::string low_c = fold_lower(ent.canonical);
        for (const auto& art : active_arts) {
            if (!art.artifact_handle.empty() && ent.canonical == art.artifact_handle) {
                ref_art_set.insert(art.id);
            } else if (ent.from_history &&
                       (art.id == ent.canonical ||
                        fold_lower(art.label) == low_c ||
                        fold_lower(art.key) == low_c)) {
                ref_art_set.insert(art.id);
            } else if (low_c.size() >= 3 &&
                       (fold_lower(art.label).find(low_c) != std::string::npos ||
                        fold_lower(art.key).find(low_c) != std::string::npos)) {
                ref_art_set.insert(art.id);
            }
        }
    }
    res.referenced_artifact_ids.assign(ref_art_set.begin(), ref_art_set.end());
    std::sort(res.referenced_artifact_ids.begin(), res.referenced_artifact_ids.end());

    // 2. Partition active requirements into superseded vs preserved.
    std::unordered_set<std::string> sup_set;
    for (const auto& req : active_reqs) {
        const std::string rk = fold_lower(req.key);
        const std::string rv = fold_lower(req.content.empty() ? req.label : req.content);
        const auto rv_toks = tokenize_graph_text(rv);
        const auto rk_toks = tokenize_graph_text(rk);
        bool contradicted = false;

        for (const auto& c : current_plan.constraints) {
            const std::string ck = fold_lower(c.key);
            const std::string cv = fold_lower(c.value);
            if (c.kind == cognition::ConstraintKind::SAFETY_INVARIANT) continue;

            if (c.kind == cognition::ConstraintKind::NEGATION && c.negated) {
                // Negation explicitly rejects this requirement's key or content value.
                const auto cv_toks = tokenize_graph_text(cv);
                if ((!rk.empty() && (rk == ck || rk.find(ck) != std::string::npos || ck.find(rk) != std::string::npos)) ||
                    (!cv.empty() && (rv.find(cv) != std::string::npos || cv.find(rv) != std::string::npos)) ||
                    tokens_overlap(cv_toks, rv_toks) ||
                    tokens_overlap(cv_toks, rk_toks)) {
                    contradicted = true;
                    break;
                }
            } else if (!rk.empty() && ck == rk && !cv.empty() && rv != cv) {
                // Same requirement key replaced by a different value (e.g. format: svg -> json).
                contradicted = true;
                break;
            }
        }

        if (contradicted) {
            sup_set.insert(req.id);
            res.superseded_requirement_ids.push_back(req.id);
        } else {
            res.preserved_requirements.push_back(req);
        }
    }
    std::sort(res.superseded_requirement_ids.begin(), res.superseded_requirement_ids.end());

    // 3. Selective regeneration targets: downstream dependents of superseded reqs + referenced artifacts.
    std::unordered_set<std::string> target_set;
    std::vector<std::string> targets;
    auto push_target = [&](const std::string& id) {
        if (target_set.insert(id).second) targets.push_back(id);
    };
    for (const auto& sid : res.superseded_requirement_ids) {
        for (const auto& dep : compute_invalidation_set(sid)) {
            push_target(dep);
        }
    }
    for (const auto& aid : res.referenced_artifact_ids) {
        push_target(aid);
        for (const auto& dep : compute_invalidation_set(aid)) {
            push_target(dep);
        }
    }
    res.selective_regen_targets = std::move(targets);

    // 4. Classify transition kind.
    const bool has_history = !active_reqs.empty() || !active_arts.empty() || !active_topics.empty();
    const bool has_topic_overlap = [&]() {
        for (const auto& t : active_topics) {
            if (tokens_overlap(prompt_toks, tokenize_graph_text(t.label + " " + t.content))) {
                return true;
            }
        }
        for (const auto& r : active_reqs) {
            if (tokens_overlap(prompt_toks, tokenize_graph_text(r.label + " " + r.content))) {
                return true;
            }
        }
        return false;
    }();
    const bool has_new_constraints = std::any_of(
        current_plan.constraints.begin(), current_plan.constraints.end(),
        [](const cognition::PromptConstraint& c) {
            return c.kind != cognition::ConstraintKind::SAFETY_INVARIANT;
        });

    if (current_plan.is_interruption) {
        res.kind = FollowupKind::INTERRUPTION;
        res.confidence = 0.94f;
        res.rationale = "Prompt contains interruption marker; preserving active requirements.";
    } else if (current_plan.is_correction || !res.superseded_requirement_ids.empty()) {
        res.kind = FollowupKind::CORRECTION_SUPERSEDE;
        res.confidence = !res.superseded_requirement_ids.empty() ? 0.93f : 0.82f;
        res.rationale = "Detected correction/contradiction; superseded " +
                        std::to_string(res.superseded_requirement_ids.size()) +
                        " requirement(s), preserved " +
                        std::to_string(res.preserved_requirements.size()) + ".";
    } else if (!res.referenced_artifact_ids.empty()) {
        res.kind = FollowupKind::ARTIFACT_REF_MODIFY;
        res.confidence = 0.88f;
        res.rationale = "Referenced " + std::to_string(res.referenced_artifact_ids.size()) +
                        " existing artifact(s) for targeted update.";
    } else if (!has_history) {
        res.kind = FollowupKind::INDEPENDENT_REQUEST;
        res.confidence = 0.95f;
        res.rationale = "No active prior context in temporal graph.";
    } else if (current_plan.dominant_intent == cognition::IntentDim::MEMORY_FOLLOWUP ||
               (current_plan.original_prompt.find('?') != std::string::npos && has_topic_overlap &&
                !has_new_constraints)) {
        res.kind = FollowupKind::CLARIFICATION;
        res.confidence = 0.78f;
        res.rationale = "Clarifying prior context without changing active requirements.";
    } else if (has_new_constraints && (has_topic_overlap || current_plan.entities.empty() ||
               std::any_of(current_plan.entities.begin(), current_plan.entities.end(),
                           [](const cognition::ResolvedEntity& e) { return e.from_history; }))) {
        res.kind = FollowupKind::REQUIREMENT_ADD;
        res.confidence = 0.84f;
        res.rationale = "Additive constraint(s) layered onto preserved active requirements.";
    } else if (!has_topic_overlap && !current_plan.is_correction) {
        res.kind = FollowupKind::TOPIC_TRANSITION;
        res.confidence = 0.76f;
        res.rationale = "Low overlap with active graph context; treated as topic transition.";
    } else {
        res.kind = FollowupKind::INDEPENDENT_REQUEST;
        res.confidence = 0.70f;
        res.rationale = "Self-contained request alongside existing graph state.";
    }

    return res;
}

// ---------------------------------------------------------------------------
// Relevance query (BM25-style lexical + recency decay + centrality/hop + partition)
// ---------------------------------------------------------------------------

std::vector<TemporalNode> TemporalKnowledgeGraph::query_relevant(
    std::string_view query,
    const MemoryPartition* partition_filter,
    size_t top_k,
    int64_t now_ts) const {
    if (top_k == 0 || nodes_.empty()) return {};

    const auto q_toks = tokenize_graph_text(query);
    const std::string q_low = fold_lower(query);
    const bool artifact_query =
        (q_low.find("svg") != std::string::npos || q_low.find("gif") != std::string::npos ||
         q_low.find("chart") != std::string::npos || q_low.find("artifact") != std::string::npos ||
         q_low.find("html") != std::string::npos || q_low.find("grafik") != std::string::npos);

    // Collect active candidate indices.
    std::vector<size_t> cands;
    cands.reserve(nodes_.size());
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (!nodes_[i].is_active()) continue;
        if (partition_filter && nodes_[i].partition != *partition_filter) continue;
        cands.push_back(i);
    }
    if (cands.empty()) return {};

    // Document frequencies & lengths for BM25-style scoring.
    std::unordered_map<std::string, size_t> df;
    std::vector<std::unordered_map<std::string, size_t>> tfs(cands.size());
    std::vector<size_t> doc_lens(cands.size(), 0);
    double total_len = 0.0;
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const auto& n = nodes_[cands[ci]];
        const std::string text = n.key + " " + n.label + " " + n.label + " " + n.content;
        const auto toks = tokenize_graph_text(text);
        doc_lens[ci] = toks.size();
        total_len += static_cast<double>(toks.size());
        auto& tf = tfs[ci];
        for (const auto& t : toks) ++tf[t];
        for (const auto& [tok, _] : tf) ++df[tok];
    }
    const double N = static_cast<double>(cands.size());
    const double avg_dl = std::max(1.0, total_len / N);
    constexpr double k1 = 1.2;
    constexpr double b = 0.75;
    constexpr double tau_sec = 7.0 * 86400.0; // 7-day recency decay constant

    std::vector<float> base_scores(cands.size(), 0.0f);
    std::unordered_map<std::string, float> lex_by_id;
    lex_by_id.reserve(cands.size());

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const auto& n = nodes_[cands[ci]];
        double lex = 0.0;
        if (!q_toks.empty()) {
            const auto& tf = tfs[ci];
            const double dl = static_cast<double>(doc_lens[ci]);
            for (const auto& qt : q_toks) {
                auto tit = tf.find(qt);
                if (tit == tf.end()) continue;
                const double f = static_cast<double>(tit->second);
                const double dfv = static_cast<double>(df[qt]);
                const double idf = std::log((N - dfv + 0.5) / (dfv + 0.5) + 1.0);
                const double norm = f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * dl / avg_dl));
                lex += idf * norm;
            }
        }
        const double age = (now_ts > n.valid_from_ts && n.valid_from_ts > 0)
                               ? static_cast<double>(now_ts - n.valid_from_ts)
                               : 0.0;
        const float recency = static_cast<float>(std::exp(-age / tau_sec));
        size_t active_deg = 0;
        if (auto oit = out_edges_.find(n.id); oit != out_edges_.end()) {
            for (size_t eidx : oit->second) if (edges_[eidx].valid_to_ts == 0) ++active_deg;
        }
        if (auto iit = in_edges_.find(n.id); iit != in_edges_.end()) {
            for (size_t eidx : iit->second) if (edges_[eidx].valid_to_ts == 0) ++active_deg;
        }
        const float centrality = 0.12f * std::log1p(static_cast<float>(active_deg));
        const float pw = partition_weight(n.partition, artifact_query);

        lex_by_id[n.id] = static_cast<float>(lex);
        base_scores[ci] = (static_cast<float>(lex) + 0.35f * recency + centrality) *
                          pw * std::max(0.1f, n.confidence);
    }

    // 1-hop graph propagation boost from lexical hits.
    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(cands.size());
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const auto& n = nodes_[cands[ci]];
        float hop_boost = 0.0f;
        auto accum = [&](const std::string& nbr_id, float w) {
            auto lit = lex_by_id.find(nbr_id);
            if (lit != lex_by_id.end() && lit->second > 0.0f) {
                hop_boost += 0.22f * w * lit->second;
            }
        };
        if (auto oit = out_edges_.find(n.id); oit != out_edges_.end()) {
            for (size_t eidx : oit->second) {
                if (edges_[eidx].valid_to_ts == 0) accum(edges_[eidx].to_id, edges_[eidx].weight);
            }
        }
        if (auto iit = in_edges_.find(n.id); iit != in_edges_.end()) {
            for (size_t eidx : iit->second) {
                if (edges_[eidx].valid_to_ts == 0) accum(edges_[eidx].from_id, edges_[eidx].weight);
            }
        }
        ranked.emplace_back(base_scores[ci] + std::min(1.5f, hop_boost), cands[ci]);
    }

    std::sort(ranked.begin(), ranked.end(), [&](const auto& a, const auto& b) {
        if (std::fabs(a.first - b.first) > 1e-6f) return a.first > b.first;
        const auto& na = nodes_[a.second];
        const auto& nb = nodes_[b.second];
        if (na.valid_from_ts != nb.valid_from_ts) return na.valid_from_ts > nb.valid_from_ts;
        return na.id < nb.id;
    });

    const size_t take = std::min(top_k, ranked.size());
    std::vector<TemporalNode> out;
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        out.push_back(nodes_[ranked[i].second]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Transactional consistency journal (snapshot + atomic rollback)
// ---------------------------------------------------------------------------

uint64_t TemporalKnowledgeGraph::begin_tx(uint64_t kv_checkpoint_id) {
    const uint64_t tx_id = next_tx_id_++;
    open_tx_snapshots_.emplace(tx_id, capture_snapshot());
    TxRecord rec;
    rec.tx_id = tx_id;
    rec.kv_checkpoint_id = kv_checkpoint_id;
    rec.start_ts = util::unix_now_sec();
    tx_journal_.push_back(std::move(rec));
    current_tx_id_ = tx_id;
    return tx_id;
}

bool TemporalKnowledgeGraph::commit_tx(uint64_t tx_id, std::string_view tool_receipt) {
    TxRecord* rec = find_tx(tx_id);
    if (!rec || rec->committed || rec->rolled_back) return false;
    rec->committed = true;
    rec->tool_receipt = std::string(tool_receipt);
    rec->end_ts = util::unix_now_sec();
    open_tx_snapshots_.erase(tx_id);
    if (current_tx_id_ == tx_id) {
        current_tx_id_ = open_tx_snapshots_.empty() ? 0 : open_tx_snapshots_.rbegin()->first;
    }
    return true;
}

bool TemporalKnowledgeGraph::rollback_tx(uint64_t tx_id) {
    TxRecord* rec = find_tx(tx_id);
    auto sit = open_tx_snapshots_.find(tx_id);
    if (!rec || rec->committed || rec->rolled_back || sit == open_tx_snapshots_.end()) {
        return false;
    }
    restore_snapshot(sit->second);
    const int64_t now = util::unix_now_sec();
    rec->rolled_back = true;
    rec->end_ts = now;
    // Also mark any newer nested open transactions as rolled back and drop their snapshots.
    for (auto it = open_tx_snapshots_.lower_bound(tx_id); it != open_tx_snapshots_.end();) {
        if (TxRecord* nrec = find_tx(it->first); nrec && !nrec->committed && !nrec->rolled_back) {
            nrec->rolled_back = true;
            nrec->end_ts = now;
        }
        it = open_tx_snapshots_.erase(it);
    }
    current_tx_id_ = open_tx_snapshots_.empty() ? 0 : open_tx_snapshots_.rbegin()->first;
    return true;
}

// ---------------------------------------------------------------------------
// Read accessors
// ---------------------------------------------------------------------------

const TemporalNode* TemporalKnowledgeGraph::get_node(std::string_view id) const noexcept {
    auto it = node_index_.find(std::string(id));
    if (it == node_index_.end()) return nullptr;
    return &nodes_[it->second];
}

const TemporalEdge* TemporalKnowledgeGraph::get_edge(std::string_view id) const noexcept {
    auto it = edge_index_.find(std::string(id));
    if (it == edge_index_.end()) return nullptr;
    return &edges_[it->second];
}

std::vector<TemporalNode> TemporalKnowledgeGraph::active_nodes(
    const MemoryPartition* partition_filter,
    const GraphNodeKind* kind_filter) const {
    std::vector<TemporalNode> out;
    for (const auto& n : nodes_) {
        if (!n.is_active()) continue;
        if (partition_filter && n.partition != *partition_filter) continue;
        if (kind_filter && n.kind != *kind_filter) continue;
        out.push_back(n);
    }
    return out;
}

std::vector<TemporalNode> TemporalKnowledgeGraph::all_nodes() const {
    return nodes_;
}

std::vector<TemporalEdge> TemporalKnowledgeGraph::active_edges() const {
    std::vector<TemporalEdge> out;
    for (const auto& e : edges_) {
        if (e.is_active()) out.push_back(e);
    }
    return out;
}

std::vector<TemporalEdge> TemporalKnowledgeGraph::all_edges() const {
    return edges_;
}

size_t TemporalKnowledgeGraph::active_node_count() const noexcept {
    size_t c = 0;
    for (const auto& n : nodes_) if (n.is_active()) ++c;
    return c;
}

// ---------------------------------------------------------------------------
// JSON serialization (lossless bi-temporal persistence)
// ---------------------------------------------------------------------------

json::Value TemporalKnowledgeGraph::to_json() const {
    json::Value root = json::Value::make_object();
    root["schema_version"] = 1;
    root["next_node_seq"] = static_cast<double>(next_node_seq_);
    root["next_edge_seq"] = static_cast<double>(next_edge_seq_);
    root["next_tx_id"] = static_cast<double>(next_tx_id_);

    json::Value jnodes = json::Value::make_array();
    for (const auto& n : nodes_) {
        json::Value o = json::Value::make_object();
        o["id"] = n.id;
        o["kind"] = graph_node_kind_name(n.kind);
        o["partition"] = memory_partition_name(n.partition);
        o["key"] = n.key;
        o["label"] = n.label;
        o["content"] = n.content;
        o["version"] = static_cast<double>(n.version);
        o["valid_from_ts"] = static_cast<double>(n.valid_from_ts);
        o["valid_to_ts"] = static_cast<double>(n.valid_to_ts);
        o["tx_id"] = static_cast<double>(n.tx_id);
        o["confidence"] = static_cast<double>(n.confidence);
        o["artifact_handle"] = n.artifact_handle;
        json::Value meta = json::Value::make_object();
        for (const auto& [mk, mv] : n.metadata) meta[mk] = mv;
        o["metadata"] = std::move(meta);
        jnodes.push_back(std::move(o));
    }
    root["nodes"] = std::move(jnodes);

    json::Value jedges = json::Value::make_array();
    for (const auto& e : edges_) {
        json::Value o = json::Value::make_object();
        o["id"] = e.id;
        o["from_id"] = e.from_id;
        o["to_id"] = e.to_id;
        o["kind"] = graph_edge_kind_name(e.kind);
        o["weight"] = static_cast<double>(e.weight);
        o["valid_from_ts"] = static_cast<double>(e.valid_from_ts);
        o["valid_to_ts"] = static_cast<double>(e.valid_to_ts);
        o["tx_id"] = static_cast<double>(e.tx_id);
        jedges.push_back(std::move(o));
    }
    root["edges"] = std::move(jedges);

    json::Value jtx = json::Value::make_array();
    for (const auto& t : tx_journal_) {
        json::Value o = json::Value::make_object();
        o["tx_id"] = static_cast<double>(t.tx_id);
        o["kv_checkpoint_id"] = static_cast<double>(t.kv_checkpoint_id);
        o["committed"] = t.committed;
        o["rolled_back"] = t.rolled_back;
        o["tool_receipt"] = t.tool_receipt;
        o["start_ts"] = static_cast<double>(t.start_ts);
        o["end_ts"] = static_cast<double>(t.end_ts);
        jtx.push_back(std::move(o));
    }
    root["tx_journal"] = std::move(jtx);

    return root;
}

bool TemporalKnowledgeGraph::from_json(const json::Value& v) {
    if (!v.is_object()) return false;
    if (!v.contains("nodes") || !v["nodes"].is_array() ||
        !v.contains("edges") || !v["edges"].is_array()) {
        return false;
    }

    TemporalKnowledgeGraph tmp;
    const int64_t ns = v.get_int("next_node_seq", 1);
    const int64_t es = v.get_int("next_edge_seq", 1);
    const int64_t ts = v.get_int("next_tx_id", 1);
    tmp.next_node_seq_ = (ns > 0) ? static_cast<uint64_t>(ns) : 1u;
    tmp.next_edge_seq_ = (es > 0) ? static_cast<uint64_t>(es) : 1u;
    tmp.next_tx_id_ = (ts > 0) ? static_cast<uint64_t>(ts) : 1u;

    for (const auto& jn : v["nodes"].as_array()) {
        if (!jn.is_object()) return false;
        TemporalNode n;
        n.id = jn.get_string("id");
        if (n.id.empty()) return false;
        if (!parse_node_kind(jn.get_string("kind", "CONCEPT"), n.kind)) return false;
        if (!parse_partition(jn.get_string("partition", "SEMANTIC"), n.partition)) return false;
        n.key = jn.get_string("key");
        n.label = jn.get_string("label");
        n.content = jn.get_string("content");
        const int64_t ver = jn.get_int("version", 1);
        n.version = (ver > 0) ? static_cast<uint64_t>(ver) : 1u;
        n.valid_from_ts = jn.get_int("valid_from_ts", 0);
        n.valid_to_ts = jn.get_int("valid_to_ts", 0);
        const int64_t txid = jn.get_int("tx_id", 0);
        n.tx_id = (txid >= 0) ? static_cast<uint64_t>(txid) : 0u;
        const double conf = jn.get_double("confidence", 1.0);
        n.confidence = std::isfinite(conf) ? std::clamp(static_cast<float>(conf), 0.0f, 1.0f) : 1.0f;
        n.artifact_handle = jn.get_string("artifact_handle");
        if (jn.contains("metadata") && jn["metadata"].is_object()) {
            for (const auto& [mk, mv] : jn["metadata"].as_object()) {
                if (mv.is_string()) n.metadata[mk] = mv.as_string();
            }
        }
        tmp.nodes_.push_back(std::move(n));
    }

    for (const auto& je : v["edges"].as_array()) {
        if (!je.is_object()) return false;
        TemporalEdge e;
        e.id = je.get_string("id");
        e.from_id = je.get_string("from_id");
        e.to_id = je.get_string("to_id");
        if (e.id.empty() || e.from_id.empty() || e.to_id.empty()) return false;
        if (!parse_edge_kind(je.get_string("kind", "RELATES_TO"), e.kind)) return false;
        const double w = je.get_double("weight", 1.0);
        e.weight = std::isfinite(w) ? static_cast<float>(w) : 1.0f;
        e.valid_from_ts = je.get_int("valid_from_ts", 0);
        e.valid_to_ts = je.get_int("valid_to_ts", 0);
        const int64_t txid = je.get_int("tx_id", 0);
        e.tx_id = (txid >= 0) ? static_cast<uint64_t>(txid) : 0u;
        tmp.edges_.push_back(std::move(e));
    }

    tmp.rebuild_indices();
    if (tmp.node_index_.size() != tmp.nodes_.size() ||
        tmp.edge_index_.size() != tmp.edges_.size()) {
        return false; // Duplicate IDs rejected.
    }
    for (const auto& e : tmp.edges_) {
        if (tmp.node_index_.find(e.from_id) == tmp.node_index_.end() ||
            tmp.node_index_.find(e.to_id) == tmp.node_index_.end()) {
            return false; // Dangling edge rejected.
        }
    }

    if (v.contains("tx_journal") && v["tx_journal"].is_array()) {
        for (const auto& jt : v["tx_journal"].as_array()) {
            if (!jt.is_object()) return false;
            TxRecord rec;
            const int64_t id = jt.get_int("tx_id", 0);
            rec.tx_id = (id >= 0) ? static_cast<uint64_t>(id) : 0u;
            const int64_t kvc = jt.get_int("kv_checkpoint_id", 0);
            rec.kv_checkpoint_id = (kvc >= 0) ? static_cast<uint64_t>(kvc) : 0u;
            rec.committed = jt.get_bool("committed", false);
            rec.rolled_back = jt.get_bool("rolled_back", false);
            rec.tool_receipt = jt.get_string("tool_receipt");
            rec.start_ts = jt.get_int("start_ts", 0);
            rec.end_ts = jt.get_int("end_ts", 0);
            tmp.tx_journal_.push_back(std::move(rec));
        }
    }

    // Atomic swap: only replaces live state after full validation passes.
    *this = std::move(tmp);
    return true;
}

} // namespace yaver::memory_graph
