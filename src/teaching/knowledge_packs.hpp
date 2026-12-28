#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct sqlite3;

namespace yaver::teaching {

// ============================================================================
// 1. Knowledge Epistemic Taxonomy
// ============================================================================
enum class KnowledgeCategory : uint8_t {
    FACTUAL = 0,
    PROCEDURAL = 1,
    REUSABLE_COMPONENT = 2,
    PERSONAL_PREFERENCE = 3,
    PROJECT_SPECIFIC = 4,
    HISTORICAL_EXPERIENCE = 5,
};

const char* knowledge_category_name(KnowledgeCategory c) noexcept;

struct CategoryClassification {
    KnowledgeCategory category = KnowledgeCategory::FACTUAL;
    double confidence = 0.0; // [0..1]
    std::string rationale;
};

CategoryClassification classify_knowledge_category(std::string_view title,
                                                   std::string_view content,
                                                   std::string_view source_tag = "");

// ============================================================================
// 2. Bilingual (EN <-> TR) Query Decomposition & Expansion
// ============================================================================
struct DecomposedQuery {
    std::string original;
    std::vector<std::string> sub_queries;
    std::vector<std::string> expanded_terms;
    std::vector<std::string> bilingual_equivalents;
    bool has_turkish = false;
};

// Case-folds ASCII and Turkish UTF-8 diacritics into lowercase ASCII tokens.
std::string fold_turkish_ascii(std::string_view input);

// Tokenizes UTF-8 text into lowercase folded alphanumeric tokens.
std::vector<std::string> tokenize_folded(std::string_view input);

DecomposedQuery decompose_and_expand_query(std::string_view query);

// ============================================================================
// 3. Offline Domain Knowledge Packs (DAG + Hybrid BM25 + MMR Search)
// ============================================================================
struct WorkedExample {
    std::string problem;
    std::vector<std::string> steps;
    std::string expr_to_verify;
    double expected_numeric = 0.0;
    std::string units;
};

struct MisconceptionPattern {
    std::string id;
    std::string name;
    std::string wrong_pattern;
    std::string diagnosis;
    std::string remediation;
    std::string trap_expr;
};

struct ExerciseTemplate {
    int tier = 1; // 1=EASY, 2=MEDIUM, 3=HARD, 4=TRANSFER
    std::string prompt_template;
    std::string expr_template;
    std::vector<std::pair<double, double>> param_ranges;
    std::string hint;
};

struct ConceptPackEntry {
    std::string id;
    std::string domain;
    std::string title;
    std::string title_tr;
    std::vector<std::string> prerequisites;
    int difficulty = 1; // 1..4
    std::string core_definition;
    std::string math_formula;
    std::string everyday_analogy;
    std::string visual_diagram_spec;
    std::vector<WorkedExample> validated_examples;
    std::vector<MisconceptionPattern> common_misconceptions;
    std::vector<ExerciseTemplate> exercise_templates;
    std::string version = "1.0.0";
    int64_t updated_unix_ts = 0;
    std::vector<std::string> tags;
};

struct PackSearchHit {
    std::string concept_id;
    std::string domain;
    std::string title;
    std::string title_tr;
    double bm25_score = 0.0;
    double final_score = 0.0;
    bool from_prereq_expansion = false;
    std::vector<std::string> matched_terms;
};

class DomainKnowledgePackRegistry {
public:
    DomainKnowledgePackRegistry();

    size_t size() const noexcept { return entries_.size(); }
    const std::vector<ConceptPackEntry>& all_entries() const noexcept { return entries_; }
    const ConceptPackEntry* find(std::string_view concept_id) const noexcept;
    std::vector<std::string> domains() const;
    std::vector<const ConceptPackEntry*> by_domain(std::string_view domain) const;

    // Inserts or replaces a concept entry and rebuilds lookup/BM25 indexes.
    void register_entry(ConceptPackEntry entry);

    // Validates that all prerequisites exist and the prerequisite graph is a DAG.
    bool validate_dag(std::string* err = nullptr) const;

    // Cycle-safe topological study order of unmastered prerequisites leading to concept_id.
    std::vector<std::string> resolve_prerequisite_chain(
        std::string_view concept_id,
        const std::unordered_set<std::string>& mastered_set = {}) const;

    // Hybrid BM25 + morphological/TR-EN token match + prereq expansion + MMR deduplication.
    std::vector<PackSearchHit> search_packs(std::string_view query,
                                            size_t top_k = 6,
                                            double mmr_lambda = 0.72) const;

private:
    struct DocIndex {
        std::unordered_map<std::string, uint32_t> tf;
        std::vector<std::string> dedup_tokens;
        size_t length = 0;
    };

    std::vector<ConceptPackEntry> entries_;
    std::unordered_map<std::string, size_t> id_to_idx_;
    std::vector<DocIndex> docs_;
    std::unordered_map<std::string, uint32_t> df_;
    double avg_doc_len_ = 1.0;

    void load_builtin_packs();
    void rebuild_index();
    void topo_dfs(const std::string& id,
                  const std::unordered_set<std::string>& mastered_set,
                  std::unordered_map<std::string, uint8_t>& color,
                  std::vector<std::string>& order) const;
};

// ============================================================================
// 4. Strictly Read-Only Offline YunPowersReader
// ============================================================================
struct YunPowerHit {
    int64_t id = 0;
    std::string title;
    std::string path;
    std::string snippet;
    double bm25_score = 0.0; // Positive relevance score (-sqlite fts5 bm25).
    KnowledgeCategory category = KnowledgeCategory::FACTUAL;
};

// Opens ~/.local/share/yunpowers/library.sqlite3 (or a custom path) strictly
// READ-ONLY via SQLITE_OPEN_READONLY | SQLITE_OPEN_URI (?mode=ro) and enforces
// PRAGMA query_only = ON. Zero write paths exist.
class YunPowersReader {
public:
    YunPowersReader();
    explicit YunPowersReader(std::string_view custom_path);
    ~YunPowersReader();

    YunPowersReader(const YunPowersReader&) = delete;
    YunPowersReader& operator=(const YunPowersReader&) = delete;
    YunPowersReader(YunPowersReader&& other) noexcept;
    YunPowersReader& operator=(YunPowersReader&& other) noexcept;

    bool open(std::string_view db_path);
    void close() noexcept;

    bool is_open() const noexcept { return db_ != nullptr; }
    int64_t note_count() const noexcept { return note_count_; }
    constexpr bool strictly_read_only() const noexcept { return true; }
    const std::string& db_path() const noexcept { return db_path_; }
    const std::string& last_error() const noexcept { return last_error_; }

    std::vector<YunPowerHit> search(std::string_view query, size_t top_k = 8) const;
    bool get_note(int64_t id,
                  std::string& out_body,
                  std::string* out_title = nullptr,
                  std::string* out_path = nullptr) const;

    static std::string default_db_path();

private:
    mutable std::mutex mu_;
    sqlite3* db_ = nullptr;
    int64_t note_count_ = 0;
    std::string db_path_;
    std::string last_error_;

    bool open_unlocked(std::string_view db_path);
    void close_unlocked() noexcept;
};

// ============================================================================
// 5. Knowledge Gap, Contradiction, Staleness & Evidence Coverage Analyzer
// ============================================================================
struct EvidenceItem {
    std::string source;
    std::string id;
    std::string title;
    std::string text;
    int64_t timestamp_sec = 0;
    double reliability = 0.8; // [0..1]
    KnowledgeCategory category = KnowledgeCategory::FACTUAL;
};

struct ContradictionFinding {
    std::string kind; // "numeric" | "polarity"
    std::string subject;
    std::string item_a_id;
    std::string item_b_id;
    std::string claim_a;
    std::string claim_b;
    double value_a = 0.0;
    double value_b = 0.0;
    double severity = 0.0; // [0..1]
};

struct StalenessFinding {
    std::string item_id;
    std::string source;
    int64_t age_sec = 0;
    int64_t horizon_sec = 0;
};

struct DiagnosticReport {
    double evidence_coverage = 0.0; // [0..1]
    bool insufficient_evidence = true;
    std::vector<std::string> knowledge_gaps;
    std::vector<std::string> missing_prerequisites;
    std::vector<ContradictionFinding> contradictions;
    std::vector<StalenessFinding> stale_items;
    std::vector<std::string> grounded_sub_queries;
    std::string summary;
};

class KnowledgeDiagnostics {
public:
    DiagnosticReport analyze_evidence(
        std::string_view query,
        const std::vector<std::string>& sub_queries,
        const std::vector<EvidenceItem>& items,
        int64_t now_unix_sec,
        int64_t stale_horizon_sec = 86400LL * 365LL,
        const DomainKnowledgePackRegistry* registry = nullptr,
        const std::unordered_set<std::string>* mastered_concepts = nullptr) const;
};

} // namespace yaver::teaching
