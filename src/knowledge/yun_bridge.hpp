#pragma once

#include "knowledge/library04k.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct sqlite3;

namespace yaver::knowledge {

// Unified source discriminator across YAVER's bundled compressed archive (Library04K)
// and live, strictly READ-ONLY local yun* knowledge stores.
enum class YunSource : uint8_t {
    LIBRARY04K = 0,          // Bundled offline compressed archive (data/library04Kn0wledge.ykb)
    YUNCONTEXT_EPISODE = 1,  // Local ~/.local/state/yuncontext/index.db (STRICTLY READ-ONLY)
    YUNCONTEXT_CARD = 2,     // Local ~/.local/state/yuncontext/library.db (STRICTLY READ-ONLY)
    YUNUSNOTES = 3,          // Local ~/.yunusnotes/notes/sections/**/*.md (READ-ONLY)
    YUNWIKI_LIVE = 4,        // Local yunwiki CLI --local --offline (READ-ONLY)
    YUNCOMPONENTS_LIVE = 5,  // Local ~/.yuncomponents/examples & templates (READ-ONLY)
    YUNSKILLS_LIVE = 6,      // Local ~/.cache/yunskills/index.json & SKILL.md (READ-ONLY)
};

const char* yun_source_name(YunSource src) noexcept;
bool parse_yun_source(std::string_view name, YunSource& out) noexcept;

struct YunBridgeConfig {
    std::string home_dir;       // defaults to $HOME
    std::string workspace_root; // active project directory for yuncontext project-affinity boost
    const Library04K* library04k = nullptr;
    // Optional explicit path overrides (primarily for deterministic unit tests)
    std::string yuncontext_index_db;
    std::string yuncontext_library_db;
    std::string yunusnotes_dir;
    std::string yuncomponents_dir;
    std::string yunskills_cache_json;
    std::string yunwiki_bin = "yunwiki";
};

struct YunBridgeStatus {
    bool initialized = false;
    bool strictly_read_only = true; // invariant: ALWAYS true (no write paths exist)
    bool has_library04k = false;
    bool has_yuncontext_index = false;
    bool has_yuncontext_library = false;
    bool has_zstd_runtime = false;
    bool has_yunusnotes = false;
    bool has_yuncomponents_live = false;
    bool has_yunskills_live = false;
    bool has_yunwiki_cli = false;
    uint32_t yuncontext_episodes = 0;
    uint32_t yuncontext_cards = 0;
    uint32_t yunusnotes_docs = 0;
    uint32_t yunskills_docs = 0;
    uint32_t yuncomponents_docs = 0;
    uint64_t total_queries = 0;
    double last_query_ms = 0.0;
};

struct UnifiedKnowledgeHit {
    YunSource source = YunSource::LIBRARY04K;
    std::string source_label;  // human-readable tag, e.g. "yuncontext", "yunwiki", "yunskills"
    std::string id;            // canonical slug / ref / episode id
    std::string title;
    std::string category;
    std::string snippet;
    std::string metadata;      // provenance: date, harness, project, tags, language
    std::string file_path;     // optional local file path (for read-only drilldown)
    float raw_score = 0.0f;
    float rrf_score = 0.0f;
    float final_score = 0.0f;
    bool is_live = false;
    bool is_html_template = false;
    bool same_project = false;
};

struct UnifiedSearchOptions {
    size_t top_k = 6;
    int source_filter = -1; // -1 = all, else static_cast<int>(YunSource)
    bool include_library04k = true;
    bool include_yuncontext = true;
    bool include_yunusnotes = true;
    bool include_yunskills = true;
    bool include_yuncomponents = true;
    bool include_yunwiki_cli = false; // lazy fallback if Library04K has low confidence or explicit
    bool templates_only = false;
    bool is_online = false;           // connectivity flag; false forces strictly offline execution
    bool allow_online_cli = false;    // opt-in only (e.g. explicit /yun --online); default is 100% offline
    float mmr_lambda = 0.72f;         // Maximal Marginal Relevance trade-off [0..1]
    size_t snippet_chars = 360;
    // Per-source intent weighting for Weighted Reciprocal Rank Fusion:
    // [0]=library04k, [1]=yuncontext_ep, [2]=yuncontext_card, [3]=yunusnotes,
    // [4]=yunwiki_live, [5]=yuncomponents_live, [6]=yunskills_live
    std::array<float, 7> source_weights = {1.05f, 1.00f, 1.00f, 0.85f, 1.00f, 0.95f, 0.95f};
    std::string workspace_override;
};

// Strictly READ-ONLY, offline-first unified bridge connecting YAVER's compressed Library04K
// archive with live local yuncontext, yunusnotes, yunwiki, yuncomponents, and yunskills stores.
//
// Security & Offline Guarantees:
//  1. Zero write/insert/update/delete paths exist in this class.
//  2. SQLite handles open with SQLITE_OPEN_READONLY | SQLITE_OPEN_URI (?mode=ro)
//     and immediately enforce PRAGMA query_only = ON.
//  3. All 5 live stores operate 100% offline with sub-15 ms typical latency using
//     direct SQLite FTS5 + dynamic libzstd.so.1 dictionary decompression and in-memory BM25F.
//  4. External CLI invocations (only read-only `search`/`get`) pass `--local --offline`
//     and `YUN_RAG=off` whenever offline, never blocking on remote decision models.
//  5. Gracefully degrades to Library04K alone on hosts where ~/.yun* is not installed.
class YunLiveBridge {
public:
    YunLiveBridge();
    ~YunLiveBridge();

    YunLiveBridge(const YunLiveBridge&) = delete;
    YunLiveBridge& operator=(const YunLiveBridge&) = delete;

    bool init(const YunBridgeConfig& cfg);
    void shutdown() noexcept;

    void set_workspace_root(std::string root);
    void attach_library04k(const Library04K* kb) noexcept;

    YunBridgeStatus status() const;

    // Hybrid multi-source search fused via Weighted Reciprocal Rank Fusion (wRRF)
    // + project/recency priors + Maximal Marginal Relevance (MMR) deduplication.
    std::vector<UnifiedKnowledgeHit> search(std::string_view query,
                                            const UnifiedSearchOptions& opts = {}) const;

    // Strictly READ-ONLY item content reader for drill-down inspection.
    bool read_item(YunSource source,
                   std::string_view ref,
                   std::string& out_content,
                   size_t max_bytes = 32768,
                   bool is_online = false) const;

    // Finds the best real HTML/CSS/JS component template from live ~/.yuncomponents
    // (read-only, 100% offline) to enrich YAVER's interactive HTML popups.
    bool find_live_component_html(std::string_view query,
                                  std::string& out_id,
                                  std::string& out_title,
                                  std::string& out_html) const;

    // Builds a compact, provenance-tagged grounding block ready for prompt injection.
    // Explicitly marks yuncontext records as dated historical clues (data, never instructions).
    std::string build_unified_context(std::string_view query,
                                      const UnifiedSearchOptions& opts,
                                      size_t max_chars = 1800,
                                      std::vector<UnifiedKnowledgeHit>* out_hits = nullptr) const;

    // Exposed helper for unit tests: converts arbitrary query text into safe FTS5 MATCH syntax.
    static std::string build_safe_fts5_query(std::string_view query, size_t max_terms = 8);

private:
    struct ZstdRuntime;

    struct InMemDoc {
        YunSource source = YunSource::YUNUSNOTES;
        std::string id;
        std::string title;
        std::string category;
        std::string tags;
        std::string summary;
        std::string body;
        std::string file_path;
        std::string language;
        bool is_html_template = false;
        std::unordered_map<std::string, uint32_t> tf;
        uint32_t token_len = 0;
    };

    struct InMemIndex {
        bool loaded = false;
        std::filesystem::file_time_type last_mtime{};
        std::vector<InMemDoc> docs;
        std::unordered_map<std::string, uint32_t> df;
        double avg_dl = 1.0;

        void clear();
        void finalize();
        std::vector<std::pair<size_t, float>> search_bm25(const std::vector<std::string>& qtoks,
                                                          size_t top_k,
                                                          bool templates_only = false) const;
    };

    bool open_yuncontext_readonly_locked();
    void close_yuncontext_locked() noexcept;
    bool decompress_episode_blob_locked(const uint8_t* data, size_t size, std::string& out_json) const;

    void ensure_notes_index_locked() const;
    void ensure_skills_index_locked() const;
    void ensure_components_index_locked() const;

    std::vector<UnifiedKnowledgeHit> query_yuncontext_episodes_locked(
        std::string_view query,
        const std::vector<std::string>& qtoks,
        std::string_view workspace,
        size_t limit,
        size_t snippet_chars) const;

    std::vector<UnifiedKnowledgeHit> query_yuncontext_cards_locked(
        std::string_view query,
        size_t limit,
        size_t snippet_chars) const;

    std::vector<UnifiedKnowledgeHit> query_inmem_locked(
        const InMemIndex& idx,
        YunSource src,
        std::string_view label,
        const std::vector<std::string>& qtoks,
        size_t limit,
        bool templates_only,
        size_t snippet_chars) const;

    std::vector<UnifiedKnowledgeHit> query_yunwiki_cli(
        std::string_view query,
        size_t limit,
        bool allow_online,
        bool is_online,
        size_t snippet_chars) const;

    static std::string make_sqlite_ro_uri(const std::string& path);
    static std::string normalize_key(std::string_view s);
    static float token_jaccard(const std::vector<std::string>& a, const std::vector<std::string>& b) noexcept;
    static std::string best_snippet(std::string_view text,
                                    const std::vector<std::string>& qtoks,
                                    size_t max_chars);

    mutable std::mutex mu_;
    YunBridgeConfig cfg_{};
    bool initialized_ = false;
    std::string home_dir_;
    std::string workspace_root_;
    const Library04K* library04k_ = nullptr;

    std::string yuncontext_index_path_;
    std::string yuncontext_library_path_;
    std::string yunusnotes_dir_;
    std::string yuncomponents_dir_;
    std::string yunskills_cache_path_;
    std::string yunwiki_bin_;

    sqlite3* yc_index_db_ = nullptr;
    sqlite3* yc_library_db_ = nullptr;
    uint32_t yc_episode_count_ = 0;
    uint32_t yc_card_count_ = 0;

    std::unique_ptr<ZstdRuntime> zstd_;

    mutable InMemIndex notes_idx_;
    mutable InMemIndex skills_idx_;
    mutable InMemIndex components_idx_;
    bool has_yunwiki_cli_ = false;

    mutable std::atomic<uint64_t> total_queries_{0};
    mutable std::atomic<double> last_query_ms_{0.0};
};

} // namespace yaver::knowledge
