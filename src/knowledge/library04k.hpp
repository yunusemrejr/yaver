#pragma once

#include "knowledge/knowledge_ml.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::knowledge {

class BackgroundMLSupervisor;

enum class SourceKind : uint8_t {
    WIKI = 0,
    SKILL = 1,
    COMPONENT = 2,
    TEMPLATE = 3,
};

const char* source_kind_name(SourceKind kind) noexcept;
bool parse_source_kind(std::string_view s, SourceKind& out) noexcept;

// Binary contract for data/library04Kn0wledge.ykb (little-endian, immutable mmap)
inline constexpr char L04K_MAGIC[4] = {'L', '0', '4', 'K'};
inline constexpr uint32_t L04K_VERSION = 1;
inline constexpr uint32_t L04K_FLAG_PUBLIC_SAFE = 1u << 0;
inline constexpr uint32_t L04K_FLAG_HAS_SEMANTIC_ML = 1u << 1;
inline constexpr uint32_t L04K_FLAG_XZ_BLOCKS = 1u << 2;

#pragma pack(push, 1)
struct L04kSectionRef {
    uint64_t offset = 0;
    uint32_t comp_size = 0;
    uint32_t raw_size = 0;
    uint32_t crc32 = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(L04kSectionRef) == 24, "L04kSectionRef must be 24 bytes");

struct L04kHeader {
    char magic[4];
    uint32_t version;
    uint32_t flags;
    uint32_t doc_count;
    uint32_t block_count;
    uint32_t vocab_size;
    uint32_t hash_buckets;
    uint32_t sem_dim;
    float avg_doc_len;
    float w_scale;
    float y_scale;
    uint32_t wiki_count;
    uint32_t skill_count;
    uint32_t component_count;
    uint32_t template_count;
    uint32_t reserved0;
    uint64_t raw_total_bytes;
    L04kSectionRef sec_strings;
    L04kSectionRef sec_docs;
    L04kSectionRef sec_bm25;
    L04kSectionRef sec_semantic;
    L04kSectionRef sec_blocks_table;
    uint64_t blocks_data_offset;
    uint32_t reserved1;
    uint32_t header_crc32;
};
static_assert(sizeof(L04kHeader) == 208, "L04kHeader must be 208 bytes");

struct L04kDocRecord {
    uint8_t source_kind;     // SourceKind
    uint8_t doc_flags;       // bit0: is_html_template, bit1: has_code, bit2: curated
    uint16_t token_len;      // clamped to 65535 for BM25F
    uint32_t block_id;       // index into block table
    uint32_t offset_in_block;
    uint32_t raw_len;
    uint32_t id_off;
    uint16_t id_len;
    uint16_t title_len;
    uint32_t title_off;
    uint32_t category_off;
    uint16_t category_len;
    uint16_t tags_len;
    uint32_t tags_off;
    uint32_t summary_off;
    uint16_t summary_len;
    uint16_t language_len;
    uint32_t language_off;
    float quality_prior;     // [0.5 .. 1.5]
};
static_assert(sizeof(L04kDocRecord) == 56, "L04kDocRecord must be 56 bytes");

struct L04kBlockRecord {
    uint64_t rel_offset;     // relative to header.blocks_data_offset
    uint32_t comp_size;
    uint32_t raw_size;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(L04kBlockRecord) == 24, "L04kBlockRecord must be 24 bytes");
#pragma pack(pop)

inline constexpr uint8_t L04K_DOC_FLAG_HTML_TEMPLATE = 1u << 0;
inline constexpr uint8_t L04K_DOC_FLAG_HAS_CODE = 1u << 1;
inline constexpr uint8_t L04K_DOC_FLAG_CURATED = 1u << 2;

struct KnowledgeHit {
    uint32_t doc_idx = 0;
    SourceKind source = SourceKind::WIKI;
    std::string id;
    std::string title;
    std::string category;
    std::string summary;
    std::string tags;
    std::string language;
    std::string snippet;
    float bm25_score = 0.0f;
    float semantic_score = 0.0f;
    float rerank_score = 0.0f;
    float final_score = 0.0f;
    uint32_t raw_bytes = 0;
    bool is_html_template = false;
    RerankFeatures rerank_features{};
};

struct LibraryStats {
    bool loaded = false;
    std::string path;
    uint64_t file_bytes = 0;
    uint64_t raw_total_bytes = 0;
    float compression_ratio = 0.0f;
    uint32_t doc_count = 0;
    uint32_t wiki_count = 0;
    uint32_t skill_count = 0;
    uint32_t component_count = 0;
    uint32_t template_count = 0;
    uint32_t block_count = 0;
    uint32_t vocab_size = 0;
    uint32_t sem_dim = 0;
    uint32_t hash_buckets = 0;
    bool has_semantic_ml = false;
    bool public_safe = false;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
};

struct SearchOptions {
    size_t top_k = 6;
    int source_filter = -1; // -1 = all, else static_cast<int>(SourceKind)
    bool templates_only = false;
    bool include_snippet = true;
    size_t snippet_chars = 360;
    const float* query_hidden = nullptr;
    size_t query_hidden_dim = 0;
    // Optional precomputed intent route & query embedding to avoid redundant per-turn passes.
    const IntentRouteResult* precomputed_route = nullptr;
    const std::vector<float>* precomputed_query_unit = nullptr;
};

// Pure C++20 zero-copy mmap reader + hybrid BM25F + distilled INT8 AVX2 semantic search
// for data/library04Kn0wledge.ykb. Thread-safe for concurrent searches & background prefetching.
class Library04K {
public:
    static constexpr size_t kDefaultBlockCacheCap = 16; // ~2 MB bounded RAM

    Library04K() = default;
    ~Library04K();

    Library04K(const Library04K&) = delete;
    Library04K& operator=(const Library04K&) = delete;

    bool load(const std::string& path, std::string* err = nullptr);
    bool discover_and_load(std::string_view exe_dir = "",
                           std::string_view data_dir = "",
                           std::string* err = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    LibraryStats stats() const;

    std::vector<KnowledgeHit> search(std::string_view query,
                                     const SearchOptions& opts = {}) const;
    std::vector<KnowledgeHit> search(std::string_view query,
                                     size_t top_k,
                                     int source_filter = -1) const;

    bool read_doc(std::string_view doc_id,
                  std::string& out_content,
                  KnowledgeHit* out_meta = nullptr,
                  size_t max_bytes = 65536) const;

    bool read_doc_by_index(uint32_t doc_idx,
                           std::string& out_content,
                           KnowledgeHit* out_meta = nullptr,
                           size_t max_bytes = 65536) const;

    std::vector<KnowledgeHit> list_templates(std::string_view query = "",
                                             size_t limit = 20) const;

    std::string build_context_injection(std::string_view query,
                                        size_t max_chars = 2400,
                                        size_t top_k = 4,
                                        std::vector<KnowledgeHit>* out_hits = nullptr) const;

    // Warm bounded LRU cache for top candidate blocks (used by BackgroundMLSupervisor).
    void prefetch_blocks_for_query(std::string_view query, size_t max_blocks = 3) const;
    void clear_block_cache() const;

    void attach_reranker(KnowledgeRerankerMLP* reranker) noexcept { reranker_ = reranker; }
    void attach_bg_supervisor(BackgroundMLSupervisor* sup) noexcept { bg_supervisor_ = sup; }

    uint32_t doc_count() const noexcept { return static_cast<uint32_t>(docs_.size()); }
    const KnowledgeSemanticEncoder& semantic_encoder() const noexcept { return semantic_; }

    static uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept;

private:
    struct TermEntry {
        uint32_t term_off = 0;
        uint16_t term_len = 0;
        uint32_t df = 0;
        uint32_t post_off = 0;
        uint32_t post_len = 0;
    };

    std::string_view str_slice(uint32_t off, uint32_t len) const noexcept;
    bool lookup_term(std::string_view term, TermEntry& out) const noexcept;
    bool decode_block(uint32_t block_id, std::shared_ptr<const std::string>& out_block) const;
    KnowledgeHit make_meta_hit(uint32_t doc_idx) const;
    std::string extract_best_snippet(std::string_view body,
                                     const std::vector<std::string>& qtokens,
                                     size_t max_chars) const;

    bool loaded_ = false;
    std::string path_;
    int fd_ = -1;
    const uint8_t* map_base_ = nullptr;
    size_t map_size_ = 0;

    L04kHeader header_{};
    std::string string_pool_;
    std::vector<L04kDocRecord> docs_;
    std::vector<L04kBlockRecord> blocks_;
    std::unordered_map<std::string_view, uint32_t> id_to_idx_;

    // Decoded BM25F index buffers (compact in-RAM, zero per-query allocations)
    std::string term_pool_;
    std::vector<TermEntry> terms_;
    std::vector<uint8_t> postings_;

    KnowledgeSemanticEncoder semantic_;
    KnowledgeRerankerMLP* reranker_ = nullptr;
    BackgroundMLSupervisor* bg_supervisor_ = nullptr;

    // Bounded LRU cache of decompressed 128 KB blocks
    mutable std::mutex cache_mu_;
    mutable std::list<uint32_t> lru_order_;
    mutable std::unordered_map<uint32_t, std::pair<std::shared_ptr<const std::string>, std::list<uint32_t>::iterator>> block_cache_;
    mutable std::atomic<uint64_t> cache_hits_{0};
    mutable std::atomic<uint64_t> cache_misses_{0};
};

} // namespace yaver::knowledge
