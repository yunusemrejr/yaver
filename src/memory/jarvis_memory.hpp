#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

struct sqlite3;

namespace yaver::memory {

struct TurnRecord {
    int64_t id = 0;
    int64_t ts = 0; // 0 = auto current unix timestamp on write
    std::string role;
    std::string content;
    std::string tool_calls; // optional JSON string
    std::string metadata;   // optional JSON string
    std::vector<float> emb; // optional float32 embedding
};

struct LearningState {
    int64_t revision = 0;
    std::string bandit;
    std::string reranker;
    std::string supervisor;
};

struct FactRecord {
    int64_t id = 0;
    int64_t ts = 0;
    std::string key;
    std::string value;
    std::string category;
    double confidence = 0.9;
    std::vector<float> emb;
};

struct MemoryHit {
    std::string source; // "fact" | "turn"
    int64_t id = 0;
    int64_t ts = 0;
    std::string label;   // fact key or turn role
    std::string content; // fact value or turn content
    double score = 0.0;
    double bm25_score = 0.0;
    double cosine_score = 0.0;
};

struct PopupRecord {
    int64_t id = 0;
    int64_t ts = 0;
    std::string title;
    std::string template_id;
    std::string prompt;
    std::string html_code;
    std::string saved_path; // empty for ephemeral popups not saved to disk
};

// Single Continuous Entity ("Jarvis") memory store.
// Persists ONE continuous identity across restarts in SQLite3 (WAL, synchronous=FULL)
// plus living Markdown documents under <data_dir>/docs/.
// By design, this class exposes NO session reset, NO new session, NO switch session,
// and NO delete operations.
class JarvisMemory {
public:
    static constexpr const char* kLivingDocs[] = {
        "identity.md",
        "user_profile.md",
        "active_context.md",
        "decisions_log.md",
        "projects.md",
        "tool_lessons.md",
        "episodic_archive.md",
    };

    static std::string default_data_dir();

    explicit JarvisMemory(std::string data_dir = "");
    ~JarvisMemory();

    JarvisMemory(const JarvisMemory&) = delete;
    JarvisMemory& operator=(const JarvisMemory&) = delete;

    bool is_open() const noexcept { return db_ != nullptr; }
    const std::string& data_dir() const noexcept { return data_dir_; }
    const std::string& docs_dir() const noexcept { return docs_dir_; }
    const std::string& last_error() const noexcept { return last_error_; }

    // Pre-turn retrieval hook: combines FTS5 BM25 + cosine similarity over stored
    // embeddings + matching facts + living Markdown doc snippets + recent turns.
    std::string build_recall_context(std::string_view query,
                                     const std::vector<float>& query_emb = {},
                                     size_t max_chars = 2400,
                                     int64_t before_turn = 0,
                                     bool include_recent = true) const;

    // Narrow, unambiguous questions about a saved personal fact.
    std::string personal_answer(std::string_view query) const;

    // Post-turn atomic persistence hook: inserts turn, updates FTS5, increments
    // continuous lifetime counter, extracts lightweight facts, updates active_context.md
    // atomically, and flushes a FULL WAL checkpoint.
    int64_t record_turn_and_persist(const TurnRecord& turn);
    int64_t record_turn_and_persist(std::string_view role,
                                    std::string_view content,
                                    std::string_view tool_calls = "",
                                    std::string_view metadata = "",
                                    const std::vector<float>& emb = {});

    bool save_fact(std::string_view key,
                   std::string_view value,
                   std::string_view category = "general",
                   double confidence = 0.9,
                   const std::vector<float>& emb = {});

    std::vector<MemoryHit> search_memory(std::string_view query,
                                         const std::vector<float>& query_emb = {},
                                         size_t top_k = 8) const;

    // A rating and the learned weights it produced commit together.
    bool load_learning_state(LearningState& state) const;
    bool save_learning_state(const LearningState& state, const TurnRecord* expected = nullptr,
                             std::string_view metadata = {});
    std::vector<TurnRecord> get_recent_turns(size_t limit = 10) const;
    std::vector<FactRecord> get_facts(size_t limit = 50) const;

    // Ephemeral HTML popup history: preserves what YAVER generated and the code
    // in continuous Jarvis memory even after the temporary popup closes.
    int64_t record_popup_history(std::string_view title,
                                 std::string_view template_id,
                                 std::string_view prompt,
                                 std::string_view html_code,
                                 std::string_view saved_path = "");
    std::vector<PopupRecord> get_recent_popups(size_t limit = 20) const;

    // Continuous entity_state key/value store.
    std::string get_state(std::string_view key, std::string_view default_val = "") const;
    bool set_state(std::string_view key, std::string_view value);

    int64_t lifetime_turns() const;
    int64_t last_active_ts() const;
    bool voice_enabled() const;
    bool set_voice_enabled(bool enabled);
    uint64_t kv_cursor() const;
    bool set_kv_cursor(uint64_t cursor);
    std::string bandit_state_path() const;
    std::string bg_ml_state_path() const;
    std::string reranker_state_path() const;

    // Living Markdown knowledge docs (never deletes, strictly sandboxed to docs_dir_).
    std::vector<std::string> doc_list() const;
    uint32_t doc_count_fast() const noexcept;
    bool doc_read(std::string_view name, std::string& out_content, std::string* err = nullptr) const;
    bool doc_append(std::string_view name, std::string_view text, std::string* err = nullptr);

    // Explicit WAL FULL checkpoint (safe for shutdown / signal handlers).
    bool checkpoint();

private:
    bool init_directories();
    bool init_schema();
    bool init_entity_state();
    bool init_living_docs();
    bool checkpoint_locked() const;
    bool set_state_locked(std::string_view key, std::string_view value);
    std::string get_state_locked(std::string_view key, std::string_view default_val) const;
    bool save_fact_locked(std::string_view key,
                          std::string_view value,
                          std::string_view category,
                          double confidence,
                          const std::vector<float>& emb,
                          int64_t ts);
    bool extract_and_save_facts_locked(std::string_view user_text, int64_t ts);
    void update_active_context_locked(int64_t lifetime_count, int64_t now_ts);
    std::vector<MemoryHit> search_locked(std::string_view query,
                                         const std::vector<float>& query_emb,
                                         size_t top_k,
                                         int64_t before_turn = 0,
                                         bool for_prompt = false) const;
    std::string personal_answer_locked(std::string_view query) const;
    std::vector<TurnRecord> recent_turns_locked(size_t limit) const;
    std::vector<FactRecord> facts_locked(size_t limit) const;
    bool doc_read_locked(std::string_view name, std::string& out_content, std::string* err) const;

    static bool is_valid_doc_name(std::string_view name) noexcept;
    static std::string build_safe_fts_query(std::string_view text);
    static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) noexcept;
    static std::vector<float> blob_to_vec(const void* data, int nbytes);
    static std::string truncate_utf8(std::string_view s, size_t max_bytes);

    std::string data_dir_;
    std::string db_path_;
    std::string docs_dir_;
    std::string last_error_;
    mutable std::mutex mu_;
    sqlite3* db_ = nullptr;
    mutable std::atomic<int64_t> cached_lifetime_turns_{-1};
    mutable std::atomic<uint32_t> cached_doc_count_{0};
    mutable std::atomic<bool> cached_doc_count_valid_{false};
};

} // namespace yaver::memory
