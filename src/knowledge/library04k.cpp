#include "knowledge/library04k.hpp"
#include "knowledge/bg_ml_supervisor.hpp"
#include "model/yvr_format.hpp"

#include <lzma.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace yaver::knowledge {

namespace {

constexpr uint64_t kMaxXzMemLimit = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kHeaderCrcSpan = 204u;
constexpr size_t kBm25HeaderBytes = 12u;
constexpr size_t kBm25EntryBytes = 20u;
constexpr size_t kHybridPoolPerLeg = 48u;
constexpr uint8_t kXzMagic[6] = {0xFD, '7', 'z', 'X', 'Z', 0x00};

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline bool has_xz_magic(const uint8_t* data, size_t len) noexcept {
    return data && len >= sizeof(kXzMagic) && std::memcmp(data, kXzMagic, sizeof(kXzMagic)) == 0;
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool decode_uleb128_u32(const uint8_t*& p, const uint8_t* end, uint32_t& out) noexcept {
    uint32_t result = 0;
    unsigned shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (p >= end) return false;
        const uint8_t byte = *p++;
        const uint32_t low = static_cast<uint32_t>(byte & 0x7Fu);
        if (shift == 28u && low > 0x0Fu) return false;
        result |= (low << shift);
        if ((byte & 0x80u) == 0) {
            out = result;
            return true;
        }
        shift += 7u;
    }
    return false;
}

inline constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        table[i] = c;
    }
    return table;
}

inline constexpr auto kCrc32Table = make_crc32_table();

bool decode_xz_checked(const uint8_t* comp,
                       size_t comp_len,
                       uint32_t raw_len,
                       uint32_t expected_crc,
                       bool allow_raw_fallback,
                       std::vector<uint8_t>& out,
                       std::string* err) {
    if (static_cast<uint64_t>(raw_len) > kMaxXzMemLimit) {
        set_err(err, "decompressed size exceeds 64 MiB limit");
        return false;
    }

    if (raw_len == 0 && comp_len == 0) {
        out.clear();
        if (expected_crc != 0u) {
            set_err(err, "CRC32 mismatch on empty payload");
            return false;
        }
        return true;
    }
    if (!comp || comp_len == 0) {
        set_err(err, "empty compressed buffer for non-empty payload");
        return false;
    }

    if (allow_raw_fallback && !has_xz_magic(comp, comp_len) && comp_len == raw_len) {
        out.assign(comp, comp + comp_len);
        if (Library04K::crc32_ieee(out.data(), out.size()) != expected_crc) {
            out.clear();
            set_err(err, "CRC32 mismatch on raw payload");
            return false;
        }
        return true;
    }

    out.resize(raw_len);
    uint8_t dummy = 0;
    uint8_t* dst = (raw_len > 0) ? out.data() : &dummy;
    uint64_t memlimit = kMaxXzMemLimit;
    size_t in_pos = 0;
    size_t out_pos = 0;
    const lzma_ret ret = lzma_stream_buffer_decode(
        &memlimit, 0, nullptr, comp, &in_pos, comp_len, dst, &out_pos, raw_len);
    if (ret != LZMA_OK || out_pos != raw_len) {
        out.clear();
        set_err(err, "XZ decompression failed");
        return false;
    }

    const uint32_t got_crc = Library04K::crc32_ieee(out.data(), out.size());
    if (got_crc != expected_crc) {
        out.clear();
        set_err(err, "CRC32 mismatch after XZ decode");
        return false;
    }
    return true;
}

inline unsigned char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(a[i])) !=
            ascii_lower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline bool doc_matches_filter(const L04kDocRecord& d, const SearchOptions& opts) noexcept {
    if (opts.source_filter >= 0 && static_cast<int>(d.source_kind) != opts.source_filter) {
        return false;
    }
    if (opts.templates_only && (d.doc_flags & L04K_DOC_FLAG_HTML_TEMPLATE) == 0u) {
        return false;
    }
    return true;
}

inline float token_overlap_ratio(std::string_view hay,
                                 const std::vector<std::string>& qtokens,
                                 std::string& scratch) {
    if (hay.empty() || qtokens.empty()) return 0.0f;
    scratch.resize(hay.size());
    for (size_t i = 0; i < hay.size(); ++i) {
        scratch[i] = static_cast<char>(ascii_lower(static_cast<unsigned char>(hay[i])));
    }
    size_t hits = 0;
    for (const auto& t : qtokens) {
        if (scratch.find(t) != std::string::npos) ++hits;
    }
    return static_cast<float>(hits) / static_cast<float>(qtokens.size());
}

inline bool is_utf8_cont(unsigned char c) noexcept {
    return (c & 0xC0u) == 0x80u;
}

inline std::string utf8_truncate(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    size_t end = max_bytes;
    while (end > 0 && is_utf8_cont(static_cast<unsigned char>(s[end]))) {
        --end;
    }
    return std::string(s.substr(0, end));
}

inline std::string join_path(std::string_view dir, std::string_view leaf) {
    if (dir.empty()) return std::string(leaf);
    std::string out(dir);
    if (out.back() != '/') out.push_back('/');
    out.append(leaf);
    return out;
}

inline bool file_exists_regular(const std::string& p) noexcept {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline const KnowledgeRerankerMLP& default_reranker() {
    static const KnowledgeRerankerMLP kDefault;
    return kDefault;
}

} // namespace

const char* source_kind_name(SourceKind kind) noexcept {
    switch (kind) {
        case SourceKind::WIKI:      return "wiki";
        case SourceKind::SKILL:     return "skill";
        case SourceKind::COMPONENT: return "component";
        case SourceKind::TEMPLATE:  return "template";
        default:                    return "unknown";
    }
}

bool parse_source_kind(std::string_view s, SourceKind& out) noexcept {
    if (iequals_ascii(s, "wiki") || iequals_ascii(s, "wikipedia")) {
        out = SourceKind::WIKI;
        return true;
    }
    if (iequals_ascii(s, "skill") || iequals_ascii(s, "skills")) {
        out = SourceKind::SKILL;
        return true;
    }
    if (iequals_ascii(s, "component") || iequals_ascii(s, "components")) {
        out = SourceKind::COMPONENT;
        return true;
    }
    if (iequals_ascii(s, "template") || iequals_ascii(s, "templates") || iequals_ascii(s, "popup")) {
        out = SourceKind::TEMPLATE;
        return true;
    }
    return false;
}

uint32_t Library04K::crc32_ieee(const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0) return 0u;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = kCrc32Table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

Library04K::~Library04K() {
    unload();
}

void Library04K::unload() noexcept {
    clear_block_cache();
    cache_hits_.store(0, std::memory_order_relaxed);
    cache_misses_.store(0, std::memory_order_relaxed);

    id_to_idx_.clear();
    docs_.clear();
    blocks_.clear();
    string_pool_.clear();
    term_pool_.clear();
    terms_.clear();
    postings_.clear();
    semantic_.clear();
    header_ = L04kHeader{};
    path_.clear();
    loaded_ = false;

    if (map_base_ && map_base_ != MAP_FAILED && map_size_ > 0) {
        ::munmap(const_cast<uint8_t*>(map_base_), map_size_);
    }
    map_base_ = nullptr;
    map_size_ = 0;

    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool Library04K::load(const std::string& path, std::string* err) {
    unload();
    if (path.empty()) {
        set_err(err, "empty library path");
        return false;
    }

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_err(err, "failed to open " + path);
        return false;
    }
    fd_ = fd;

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
        set_err(err, "library path is not a regular file: " + path);
        unload();
        return false;
    }
    if (st.st_size < static_cast<off_t>(sizeof(L04kHeader))) {
        set_err(err, "library file too small for L04K header");
        unload();
        return false;
    }

    const size_t fsize = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        set_err(err, "mmap failed for " + path);
        unload();
        return false;
    }
    map_base_ = static_cast<const uint8_t*>(mapped);
    map_size_ = fsize;

    std::memcpy(&header_, map_base_, sizeof(L04kHeader));
    if (std::memcmp(header_.magic, L04K_MAGIC, sizeof(L04K_MAGIC)) != 0) {
        set_err(err, "invalid L04K magic");
        unload();
        return false;
    }
    if (header_.version != L04K_VERSION) {
        set_err(err, "unsupported L04K version");
        unload();
        return false;
    }
    const uint32_t hdr_crc = crc32_ieee(map_base_, kHeaderCrcSpan);
    if (hdr_crc != header_.header_crc32) {
        set_err(err, "L04K header CRC32 mismatch");
        unload();
        return false;
    }

    const bool allow_raw = true;
    auto load_section = [&](const L04kSectionRef& ref,
                            const char* name,
                            std::vector<uint8_t>& out) -> bool {
        if (ref.offset > static_cast<uint64_t>(map_size_) ||
            static_cast<uint64_t>(ref.comp_size) > static_cast<uint64_t>(map_size_) - ref.offset) {
            set_err(err, std::string("section out of file bounds: ") + name);
            return false;
        }
        std::string dec_err;
        if (!decode_xz_checked(map_base_ + static_cast<size_t>(ref.offset),
                               ref.comp_size,
                               ref.raw_size,
                               ref.crc32,
                               allow_raw,
                               out,
                               &dec_err)) {
            set_err(err, std::string(name) + ": " + dec_err);
            return false;
        }
        return true;
    };

    // 1. sec_strings
    std::vector<uint8_t> raw_buf;
    if (!load_section(header_.sec_strings, "sec_strings", raw_buf)) {
        unload();
        return false;
    }
    string_pool_.assign(reinterpret_cast<const char*>(raw_buf.data()), raw_buf.size());

    // 2. sec_docs
    if (!load_section(header_.sec_docs, "sec_docs", raw_buf)) {
        unload();
        return false;
    }
    uint64_t expected_docs = 0;
    if (!yvr_checked_mul_u64(header_.doc_count, sizeof(L04kDocRecord), expected_docs) ||
        expected_docs != raw_buf.size()) {
        set_err(err, "sec_docs size mismatch");
        unload();
        return false;
    }
    docs_.resize(header_.doc_count);
    if (!raw_buf.empty()) {
        std::memcpy(docs_.data(), raw_buf.data(), raw_buf.size());
    }

    // 3. sec_blocks_table
    if (!load_section(header_.sec_blocks_table, "sec_blocks_table", raw_buf)) {
        unload();
        return false;
    }
    uint64_t expected_blocks = 0;
    if (!yvr_checked_mul_u64(header_.block_count, sizeof(L04kBlockRecord), expected_blocks) ||
        expected_blocks != raw_buf.size()) {
        set_err(err, "sec_blocks_table size mismatch");
        unload();
        return false;
    }
    blocks_.resize(header_.block_count);
    if (!raw_buf.empty()) {
        std::memcpy(blocks_.data(), raw_buf.data(), raw_buf.size());
    }

    if (header_.blocks_data_offset > static_cast<uint64_t>(map_size_)) {
        set_err(err, "blocks_data_offset out of file bounds");
        unload();
        return false;
    }
    const uint64_t blocks_region = static_cast<uint64_t>(map_size_) - header_.blocks_data_offset;
    for (uint32_t i = 0; i < header_.block_count; ++i) {
        const auto& b = blocks_[i];
        if (b.rel_offset > blocks_region || static_cast<uint64_t>(b.comp_size) > blocks_region - b.rel_offset) {
            set_err(err, "block payload out of file bounds");
            unload();
            return false;
        }
        if (static_cast<uint64_t>(b.raw_size) > kMaxXzMemLimit) {
            set_err(err, "block raw_size exceeds 64 MiB limit");
            unload();
            return false;
        }
    }

    // Validate all doc records & build id -> doc_idx map.
    const size_t spool_sz = string_pool_.size();
    auto slice_ok = [spool_sz](uint32_t off, uint32_t len) noexcept {
        size_t end = 0;
        return checked_add_size(off, len, end) && end <= spool_sz;
    };
    id_to_idx_.reserve(docs_.size());
    uint64_t sum_token_len = 0;
    for (uint32_t i = 0; i < header_.doc_count; ++i) {
        const auto& d = docs_[i];
        if (d.source_kind > static_cast<uint8_t>(SourceKind::TEMPLATE)) {
            set_err(err, "invalid doc source_kind");
            unload();
            return false;
        }
        if (d.block_id >= header_.block_count) {
            set_err(err, "doc block_id out of range");
            unload();
            return false;
        }
        uint64_t doc_end = 0;
        if (!yvr_checked_add_u64(d.offset_in_block, d.raw_len, doc_end) ||
            doc_end > blocks_[d.block_id].raw_size) {
            set_err(err, "doc byte range out of block bounds");
            unload();
            return false;
        }
        if (!slice_ok(d.id_off, d.id_len) ||
            !slice_ok(d.title_off, d.title_len) ||
            !slice_ok(d.category_off, d.category_len) ||
            !slice_ok(d.tags_off, d.tags_len) ||
            !slice_ok(d.summary_off, d.summary_len) ||
            !slice_ok(d.language_off, d.language_len)) {
            set_err(err, "doc string slice out of pool bounds");
            unload();
            return false;
        }
        const std::string_view doc_id = str_slice(d.id_off, d.id_len);
        if (!doc_id.empty()) {
            id_to_idx_.emplace(doc_id, i);
        }
        sum_token_len += d.token_len;
    }

    if (!std::isfinite(header_.avg_doc_len) || header_.avg_doc_len <= 0.0f) {
        header_.avg_doc_len = docs_.empty() ? 1.0f : static_cast<float>(sum_token_len) / static_cast<float>(docs_.size());
    }

    // 4. sec_bm25
    if (!load_section(header_.sec_bm25, "sec_bm25", raw_buf)) {
        unload();
        return false;
    }
    if (raw_buf.size() < kBm25HeaderBytes) {
        set_err(err, "sec_bm25 too small for header");
        unload();
        return false;
    }
    const uint32_t vocab_sz = read_u32_le(raw_buf.data());
    const uint32_t term_pool_bytes = read_u32_le(raw_buf.data() + 4);
    const uint32_t postings_bytes = read_u32_le(raw_buf.data() + 8);
    if (vocab_sz != header_.vocab_size) {
        set_err(err, "sec_bm25 vocab_size mismatch with header");
        unload();
        return false;
    }
    uint64_t terms_table_bytes = 0;
    uint64_t total_bm25 = 0;
    uint64_t tmp_bm25 = 0;
    if (!yvr_checked_mul_u64(vocab_sz, kBm25EntryBytes, terms_table_bytes) ||
        !yvr_checked_add_u64(kBm25HeaderBytes, term_pool_bytes, tmp_bm25) ||
        !yvr_checked_add_u64(tmp_bm25, terms_table_bytes, tmp_bm25) ||
        !yvr_checked_add_u64(tmp_bm25, postings_bytes, total_bm25) ||
        total_bm25 != raw_buf.size()) {
        set_err(err, "sec_bm25 section size mismatch");
        unload();
        return false;
    }

    const uint8_t* tpool_ptr = raw_buf.data() + kBm25HeaderBytes;
    const uint8_t* ttab_ptr = tpool_ptr + term_pool_bytes;
    const uint8_t* post_ptr = ttab_ptr + static_cast<size_t>(terms_table_bytes);

    term_pool_.assign(reinterpret_cast<const char*>(tpool_ptr), term_pool_bytes);
    postings_.assign(post_ptr, post_ptr + postings_bytes);
    terms_.resize(vocab_sz);

    bool sorted = true;
    std::string_view prev_term;
    for (uint32_t i = 0; i < vocab_sz; ++i) {
        const uint8_t* e = ttab_ptr + static_cast<size_t>(i) * kBm25EntryBytes;
        TermEntry te{};
        te.term_off = read_u32_le(e + 0);
        te.term_len = read_u16_le(e + 4);
        // e + 6..7 is pad
        te.df = read_u32_le(e + 8);
        te.post_off = read_u32_le(e + 12);
        te.post_len = read_u32_le(e + 16);

        size_t t_end = 0, p_end = 0;
        if (!checked_add_size(te.term_off, te.term_len, t_end) || t_end > term_pool_.size()) {
            set_err(err, "sec_bm25 term slice out of bounds");
            unload();
            return false;
        }
        if (!checked_add_size(te.post_off, te.post_len, p_end) || p_end > postings_.size()) {
            set_err(err, "sec_bm25 posting slice out of bounds");
            unload();
            return false;
        }
        const std::string_view cur_term(term_pool_.data() + te.term_off, te.term_len);
        if (i > 0 && cur_term < prev_term) sorted = false;
        prev_term = cur_term;
        terms_[i] = te;
    }
    if (!sorted) {
        std::sort(terms_.begin(), terms_.end(), [this](const TermEntry& a, const TermEntry& b) {
            return std::string_view(term_pool_.data() + a.term_off, a.term_len) <
                   std::string_view(term_pool_.data() + b.term_off, b.term_len);
        });
    }

    // 5. sec_semantic (optional)
    if ((header_.flags & L04K_FLAG_HAS_SEMANTIC_ML) != 0u && header_.sec_semantic.raw_size > 0u) {
        if (!load_section(header_.sec_semantic, "sec_semantic", raw_buf)) {
            unload();
            return false;
        }
        if (!semantic_.load_from_buffer(raw_buf.data(),
                                        raw_buf.size(),
                                        header_.hash_buckets,
                                        header_.sem_dim,
                                        header_.doc_count,
                                        header_.w_scale,
                                        header_.y_scale)) {
            set_err(err, "sec_semantic encoder layout/size invalid");
            unload();
            return false;
        }
    }

    path_ = path;
    loaded_ = true;
    return true;
}

bool Library04K::discover_and_load(std::string_view exe_dir,
                                   std::string_view data_dir,
                                   std::string* err) {
    static constexpr std::string_view kFile = "library04Kn0wledge.ykb";
    std::vector<std::string> candidates;
    candidates.reserve(6);

    if (const char* env_path = std::getenv("YAVER_LIBRARY04K"); env_path && env_path[0] != '\0') {
        candidates.emplace_back(env_path);
    }
    if (!data_dir.empty()) {
        candidates.push_back(join_path(data_dir, kFile));
    }
    if (!exe_dir.empty()) {
        candidates.push_back(join_path(exe_dir, std::string("../data/") + std::string(kFile)));
    }
    candidates.emplace_back("./data/library04Kn0wledge.ykb");
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        candidates.push_back(join_path(home, std::string(".local/share/yaver/") + std::string(kFile)));
    }

    std::string last_err = "library04Kn0wledge.ykb not found";
    for (const auto& c : candidates) {
        if (!file_exists_regular(c)) continue;
        std::string cur_err;
        if (load(c, &cur_err)) {
            return true;
        }
        last_err = std::move(cur_err);
    }
    set_err(err, last_err);
    return false;
}

LibraryStats Library04K::stats() const {
    LibraryStats s{};
    s.loaded = loaded_;
    s.path = path_;
    s.file_bytes = static_cast<uint64_t>(map_size_);
    s.raw_total_bytes = header_.raw_total_bytes;
    s.compression_ratio = (map_size_ > 0)
                              ? static_cast<float>(static_cast<double>(header_.raw_total_bytes) /
                                                   static_cast<double>(map_size_))
                              : 0.0f;
    s.doc_count = header_.doc_count;
    s.wiki_count = header_.wiki_count;
    s.skill_count = header_.skill_count;
    s.component_count = header_.component_count;
    s.template_count = header_.template_count;
    s.block_count = header_.block_count;
    s.vocab_size = header_.vocab_size;
    s.sem_dim = header_.sem_dim;
    s.hash_buckets = header_.hash_buckets;
    s.has_semantic_ml = semantic_.valid();
    s.public_safe = (header_.flags & L04K_FLAG_PUBLIC_SAFE) != 0u;
    s.cache_hits = cache_hits_.load(std::memory_order_relaxed);
    s.cache_misses = cache_misses_.load(std::memory_order_relaxed);
    return s;
}

std::string_view Library04K::str_slice(uint32_t off, uint32_t len) const noexcept {
    if (len == 0 || off >= string_pool_.size() || len > string_pool_.size() - off) {
        return {};
    }
    return std::string_view(string_pool_.data() + off, len);
}

bool Library04K::lookup_term(std::string_view term, TermEntry& out) const noexcept {
    size_t lo = 0;
    size_t hi = terms_.size();
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        const TermEntry& te = terms_[mid];
        const std::string_view cur(term_pool_.data() + te.term_off, te.term_len);
        if (cur == term) {
            out = te;
            return true;
        }
        if (cur < term) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return false;
}

bool Library04K::decode_block(uint32_t block_id, std::shared_ptr<const std::string>& out_block) const {
    if (!loaded_ || block_id >= blocks_.size()) return false;

    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = block_cache_.find(block_id);
        if (it != block_cache_.end()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.second);
            out_block = it->second.first;
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    cache_misses_.fetch_add(1, std::memory_order_relaxed);

    const auto& br = blocks_[block_id];
    const uint8_t* comp_ptr = map_base_ + static_cast<size_t>(header_.blocks_data_offset + br.rel_offset);
    std::vector<uint8_t> raw;
    std::string dec_err;
    if (!decode_xz_checked(comp_ptr, br.comp_size, br.raw_size, br.crc32, true, raw, &dec_err)) {
        return false;
    }

    auto blk = std::make_shared<std::string>(reinterpret_cast<const char*>(raw.data()), raw.size());
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = block_cache_.find(block_id);
        if (it != block_cache_.end()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.second);
            out_block = it->second.first;
            return true;
        }
        while (block_cache_.size() >= kDefaultBlockCacheCap && !lru_order_.empty()) {
            const uint32_t victim = lru_order_.back();
            lru_order_.pop_back();
            block_cache_.erase(victim);
        }
        lru_order_.push_front(block_id);
        block_cache_.emplace(block_id, std::make_pair(blk, lru_order_.begin()));
    }
    out_block = std::move(blk);
    return true;
}

KnowledgeHit Library04K::make_meta_hit(uint32_t doc_idx) const {
    KnowledgeHit hit{};
    const auto& d = docs_[doc_idx];
    hit.doc_idx = doc_idx;
    hit.source = static_cast<SourceKind>(d.source_kind);
    hit.id = std::string(str_slice(d.id_off, d.id_len));
    hit.title = std::string(str_slice(d.title_off, d.title_len));
    hit.category = std::string(str_slice(d.category_off, d.category_len));
    hit.tags = std::string(str_slice(d.tags_off, d.tags_len));
    hit.summary = std::string(str_slice(d.summary_off, d.summary_len));
    hit.language = std::string(str_slice(d.language_off, d.language_len));
    hit.raw_bytes = d.raw_len;
    hit.is_html_template = (d.doc_flags & L04K_DOC_FLAG_HTML_TEMPLATE) != 0u;
    return hit;
}

std::string Library04K::extract_best_snippet(std::string_view body,
                                             const std::vector<std::string>& qtokens,
                                             size_t max_chars) const {
    if (body.empty() || max_chars == 0) return {};
    if (body.size() <= max_chars) return std::string(body);

    size_t best_pos = 0;
    if (!qtokens.empty()) {
        std::string lower;
        lower.resize(std::min<size_t>(body.size(), 16384u));
        for (size_t i = 0; i < lower.size(); ++i) {
            lower[i] = static_cast<char>(ascii_lower(static_cast<unsigned char>(body[i])));
        }
        size_t first_hit = std::string::npos;
        size_t best_score = 0;
        const size_t step = std::max<size_t>(64u, max_chars / 3u);
        for (size_t pos = 0; pos < lower.size(); pos += step) {
            const size_t win_len = std::min(max_chars, lower.size() - pos);
            const std::string_view win(lower.data() + pos, win_len);
            size_t sc = 0;
            for (const auto& t : qtokens) {
                if (win.find(t) != std::string_view::npos) ++sc;
            }
            if (sc > best_score) {
                best_score = sc;
                best_pos = pos;
            }
            if (first_hit == std::string::npos && sc > 0) {
                first_hit = pos;
            }
        }
        if (best_score == 0 && first_hit != std::string::npos) {
            best_pos = first_hit;
        }
        // Align start back to a whitespace boundary if close.
        if (best_pos > 0) {
            size_t back = best_pos;
            while (back > 0 && (best_pos - back) < 40u && body[back] != ' ' && body[back] != '\n') {
                --back;
            }
            if (body[back] == ' ' || body[back] == '\n') best_pos = back + 1;
            while (best_pos < body.size() && is_utf8_cont(static_cast<unsigned char>(body[best_pos]))) {
                ++best_pos;
            }
        }
    }

    std::string out = utf8_truncate(body.substr(best_pos), max_chars);
    if (best_pos > 0) out.insert(0, "...");
    if (best_pos + max_chars < body.size()) out.append("...");
    return out;
}

std::vector<KnowledgeHit> Library04K::search(std::string_view query,
                                             size_t top_k,
                                             int source_filter) const {
    SearchOptions opts{};
    opts.top_k = top_k;
    opts.source_filter = source_filter;
    return search(query, opts);
}

std::vector<KnowledgeHit> Library04K::search(std::string_view query,
                                             const SearchOptions& opts) const {
    if (!loaded_ || docs_.empty() || opts.top_k == 0 || query.empty()) return {};

    std::vector<std::string> raw_tokens;
    tokenize_knowledge_text(query, raw_tokens);
    std::vector<std::string> qtokens;
    qtokens.reserve(raw_tokens.size());
    std::unordered_set<std::string_view> seen;
    seen.reserve(raw_tokens.size() * 2 + 1);
    for (const auto& t : raw_tokens) {
        if (seen.insert(t).second) {
            qtokens.push_back(t);
        }
    }

    std::shared_ptr<const BgMlSnapshot> bg_snap;
    if (bg_supervisor_) {
        bg_snap = bg_supervisor_->snapshot();
    }
    IntentRouteResult local_route{};
    const IntentRouteResult& route = opts.precomputed_route
        ? *opts.precomputed_route
        : (local_route = QueryIntentRouter::route(
               query,
               semantic_.valid() ? &semantic_ : nullptr,
               bg_snap ? &bg_snap->source_priors : nullptr));

    const uint32_t N = static_cast<uint32_t>(docs_.size());
    constexpr float k1 = 1.2f;
    constexpr float b = 0.75f;
    const float avgdl = (std::isfinite(header_.avg_doc_len) && header_.avg_doc_len > 1.0f)
                            ? header_.avg_doc_len
                            : 128.0f;

    // 1. BM25F scoring across inverted postings.
    std::vector<float> bm25_scores(N, 0.0f);
    std::vector<uint32_t> bm25_touched;
    bm25_touched.reserve(256);

    for (const auto& qtok : qtokens) {
        TermEntry te{};
        if (!lookup_term(qtok, te) || te.df == 0) continue;

        const float df_f = static_cast<float>(te.df);
        const float n_f = static_cast<float>(N);
        const float idf = std::log(1.0f + (n_f - df_f + 0.5f) / (df_f + 0.5f));
        if (idf <= 0.0f) continue;

        const uint8_t* p = postings_.data() + te.post_off;
        const uint8_t* end = p + te.post_len;
        uint32_t doc_idx = 0;

        for (uint32_t k = 0; k < te.df; ++k) {
            uint32_t delta = 0;
            if (!decode_uleb128_u32(p, end, delta) || p >= end) break;
            const uint8_t packed = *p++;
            if (delta > (std::numeric_limits<uint32_t>::max() - doc_idx)) break;
            doc_idx += delta;
            if (doc_idx >= N) break;

            const auto& d = docs_[doc_idx];
            if (!doc_matches_filter(d, opts)) continue;

            const float tf = static_cast<float>(std::max<uint8_t>(1u, packed & 0x3Fu));
            const bool in_title = (packed & 0x40u) != 0u;
            const bool in_tags = (packed & 0x80u) != 0u;
            const float wtf = tf + (in_title ? 2.6f : 0.0f) + (in_tags ? 1.8f : 0.0f);
            const float dl = static_cast<float>(d.token_len);
            const float denom = wtf + k1 * (1.0f - b + b * (dl / avgdl));
            const float inc = idf * (wtf * (k1 + 1.0f)) / denom;

            if (bm25_scores[doc_idx] == 0.0f) {
                bm25_touched.push_back(doc_idx);
            }
            bm25_scores[doc_idx] += inc;
        }
    }

    // 2. Distilled INT8 AVX2 semantic scoring (reuses precomputed query unit vector if provided).
    std::vector<float> sem_scores;
    if (semantic_.valid()) {
        if (opts.precomputed_query_unit && opts.precomputed_query_unit->size() == semantic_.sem_dim()) {
            semantic_.score_all_docs(opts.precomputed_query_unit->data(), sem_scores);
        } else {
            std::vector<float> q_unit;
            if (semantic_.encode_query(query, q_unit)) {
                semantic_.score_all_docs(q_unit.data(), sem_scores);
            }
        }
    }

    // 3. Hybrid candidate pool: top 48 BM25F union top 48 semantic.
    std::vector<uint32_t> pool;
    pool.reserve(kHybridPoolPerLeg * 2u);
    std::vector<uint8_t> in_pool(N, 0);

    if (!bm25_touched.empty()) {
        const size_t keep = std::min(kHybridPoolPerLeg, bm25_touched.size());
        std::partial_sort(bm25_touched.begin(),
                          bm25_touched.begin() + static_cast<std::ptrdiff_t>(keep),
                          bm25_touched.end(),
                          [&bm25_scores](uint32_t a, uint32_t b_idx) {
                              if (bm25_scores[a] != bm25_scores[b_idx]) {
                                  return bm25_scores[a] > bm25_scores[b_idx];
                              }
                              return a < b_idx;
                          });
        for (size_t i = 0; i < keep; ++i) {
            const uint32_t idx = bm25_touched[i];
            if (!in_pool[idx]) {
                in_pool[idx] = 1;
                pool.push_back(idx);
            }
        }
    }

    if (sem_scores.size() == N) {
        std::vector<uint32_t> sem_candidates;
        sem_candidates.reserve(N);
        for (uint32_t i = 0; i < N; ++i) {
            if (doc_matches_filter(docs_[i], opts) && sem_scores[i] > 0.0f) {
                sem_candidates.push_back(i);
            }
        }
        if (!sem_candidates.empty()) {
            const size_t keep = std::min(kHybridPoolPerLeg, sem_candidates.size());
            std::partial_sort(sem_candidates.begin(),
                              sem_candidates.begin() + static_cast<std::ptrdiff_t>(keep),
                              sem_candidates.end(),
                              [&sem_scores](uint32_t a, uint32_t b_idx) {
                                  if (sem_scores[a] != sem_scores[b_idx]) {
                                      return sem_scores[a] > sem_scores[b_idx];
                                  }
                                  return a < b_idx;
                              });
            for (size_t i = 0; i < keep; ++i) {
                const uint32_t idx = sem_candidates[i];
                if (!in_pool[idx]) {
                    in_pool[idx] = 1;
                    pool.push_back(idx);
                }
            }
        }
    }

    if (pool.empty()) return {};

    // 4. Rerank pool with KnowledgeRerankerMLP + BackgroundMLSupervisor snapshot.
    const KnowledgeRerankerMLP& reranker = reranker_ ? *reranker_ : default_reranker();
    const std::array<float, 8>* evolved_scales = bg_snap ? &bg_snap->evolved_rerank_scales : nullptr;
    const float kw = bg_snap ? std::clamp(bg_snap->knowledge_weight, 0.5f, 1.5f) : 1.0f;

    struct ScoredCand {
        uint32_t doc_idx;
        float bm25;
        float sem;
        float rerank;
        float final_s;
        RerankFeatures feats;
    };
    std::vector<ScoredCand> scored;
    scored.reserve(pool.size());
    std::string scratch;

    for (uint32_t idx : pool) {
        const auto& d = docs_[idx];
        const float bm25 = bm25_scores[idx];
        const float sem = (sem_scores.size() == N) ? sem_scores[idx] : 0.0f;
        const float bm25_log = std::log1p(std::max(0.0f, bm25));

        RerankFeatures rf{};
        rf.bm25_norm = bm25_log / (1.0f + bm25_log);
        rf.semantic_cos = std::clamp(sem, -1.0f, 1.0f);
        rf.title_exact = token_overlap_ratio(str_slice(d.title_off, d.title_len), qtokens, scratch);
        const float tag_ov = token_overlap_ratio(str_slice(d.tags_off, d.tags_len), qtokens, scratch);
        const float cat_ov = token_overlap_ratio(str_slice(d.category_off, d.category_len), qtokens, scratch);
        rf.tag_overlap = std::min(1.0f, std::max(tag_ov, cat_ov * 0.85f));
        rf.src_wiki = (d.source_kind == static_cast<uint8_t>(SourceKind::WIKI)) ? 1.0f : 0.0f;
        rf.src_skill = (d.source_kind == static_cast<uint8_t>(SourceKind::SKILL)) ? 1.0f : 0.0f;
        rf.src_component = (d.source_kind == static_cast<uint8_t>(SourceKind::COMPONENT)) ? 1.0f : 0.0f;
        rf.src_template = (d.source_kind == static_cast<uint8_t>(SourceKind::TEMPLATE)) ? 1.0f : 0.0f;
        rf.len_norm = std::clamp(std::log1p(static_cast<float>(d.raw_len)) / 12.0f, 0.0f, 1.0f);
        rf.quality_prior = std::isfinite(d.quality_prior) ? std::clamp(d.quality_prior, 0.5f, 1.5f) : 1.0f;
        rf.template_affinity = ((d.doc_flags & L04K_DOC_FLAG_HTML_TEMPLATE) != 0u) ? route.popup_conf : 0.0f;
        rf.intent_alignment = std::clamp(route.source_weights[d.source_kind] - 1.0f, 0.0f, 1.0f);

        // route.source_weights already incorporates bg_snap->source_priors via QueryIntentRouter,
        // so do not multiply by source_priors a second time (prevents double-weighting).
        const float rscore = reranker.score(rf, evolved_scales);
        const float final_s = rscore * (0.90f + 0.10f * kw);
        scored.push_back(ScoredCand{idx, bm25, sem, rscore, final_s, rf});
    }

    const size_t out_n = std::min(opts.top_k, scored.size());
    std::partial_sort(scored.begin(),
                      scored.begin() + static_cast<std::ptrdiff_t>(out_n),
                      scored.end(),
                      [](const ScoredCand& a, const ScoredCand& b_c) {
                          if (a.final_s != b_c.final_s) return a.final_s > b_c.final_s;
                          return a.doc_idx < b_c.doc_idx;
                      });

    std::vector<KnowledgeHit> results;
    results.reserve(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        const auto& sc = scored[i];
        KnowledgeHit hit = make_meta_hit(sc.doc_idx);
        hit.bm25_score = sc.bm25;
        hit.semantic_score = sc.sem;
        hit.rerank_score = sc.rerank;
        hit.final_score = sc.final_s;
        hit.rerank_features = sc.feats;

        if (opts.include_snippet && opts.snippet_chars > 0) {
            const auto& d = docs_[sc.doc_idx];
            std::shared_ptr<const std::string> blk;
            if (decode_block(d.block_id, blk) && blk &&
                d.offset_in_block <= blk->size() &&
                d.raw_len <= blk->size() - d.offset_in_block) {
                const std::string_view body(blk->data() + d.offset_in_block, d.raw_len);
                hit.snippet = extract_best_snippet(body, qtokens, opts.snippet_chars);
            }
            if (hit.snippet.empty()) {
                hit.snippet = utf8_truncate(hit.summary, opts.snippet_chars);
            }
        }
        results.push_back(std::move(hit));
    }
    return results;
}

bool Library04K::read_doc(std::string_view doc_id,
                          std::string& out_content,
                          KnowledgeHit* out_meta,
                          size_t max_bytes) const {
    if (!loaded_ || doc_id.empty()) return false;
    auto it = id_to_idx_.find(doc_id);
    if (it == id_to_idx_.end()) return false;
    return read_doc_by_index(it->second, out_content, out_meta, max_bytes);
}

bool Library04K::read_doc_by_index(uint32_t doc_idx,
                                   std::string& out_content,
                                   KnowledgeHit* out_meta,
                                   size_t max_bytes) const {
    if (!loaded_ || doc_idx >= docs_.size()) return false;
    const auto& d = docs_[doc_idx];
    std::shared_ptr<const std::string> blk;
    if (!decode_block(d.block_id, blk) || !blk) return false;
    if (d.offset_in_block > blk->size() || d.raw_len > blk->size() - d.offset_in_block) {
        return false;
    }
    const size_t n = std::min<size_t>(d.raw_len, max_bytes);
    out_content.assign(blk->data() + d.offset_in_block, n);
    if (out_meta) {
        *out_meta = make_meta_hit(doc_idx);
    }
    return true;
}

std::vector<KnowledgeHit> Library04K::list_templates(std::string_view query, size_t limit) const {
    if (!loaded_ || limit == 0) return {};
    if (!query.empty()) {
        SearchOptions opts{};
        opts.top_k = limit;
        opts.templates_only = true;
        opts.include_snippet = false;
        return search(query, opts);
    }

    std::vector<uint32_t> idxs;
    idxs.reserve(header_.template_count + 16);
    for (uint32_t i = 0; i < docs_.size(); ++i) {
        const auto& d = docs_[i];
        if ((d.doc_flags & L04K_DOC_FLAG_HTML_TEMPLATE) != 0u ||
            d.source_kind == static_cast<uint8_t>(SourceKind::TEMPLATE)) {
            idxs.push_back(i);
        }
    }
    const size_t out_n = std::min(limit, idxs.size());
    std::partial_sort(idxs.begin(),
                      idxs.begin() + static_cast<std::ptrdiff_t>(out_n),
                      idxs.end(),
                      [this](uint32_t a, uint32_t b_idx) {
                          if (docs_[a].quality_prior != docs_[b_idx].quality_prior) {
                              return docs_[a].quality_prior > docs_[b_idx].quality_prior;
                          }
                          return a < b_idx;
                      });

    std::vector<KnowledgeHit> out;
    out.reserve(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        KnowledgeHit hit = make_meta_hit(idxs[i]);
        hit.final_score = docs_[idxs[i]].quality_prior;
        out.push_back(std::move(hit));
    }
    return out;
}

std::string Library04K::build_context_injection(std::string_view query,
                                                size_t max_chars,
                                                size_t top_k,
                                                std::vector<KnowledgeHit>* out_hits) const {
    if (out_hits) out_hits->clear();
    if (!loaded_ || query.empty() || max_chars == 0 || top_k == 0) return {};

    SearchOptions opts{};
    opts.top_k = top_k;
    opts.include_snippet = true;
    opts.snippet_chars = std::clamp<size_t>(max_chars / std::max<size_t>(1u, top_k), 120u, 600u);
    std::vector<KnowledgeHit> hits = search(query, opts);
    if (hits.empty()) return {};

    std::string out;
    out.reserve(std::min<size_t>(max_chars, 4096u));
    out += "[Library04K offline references]\n";

    size_t included = 0;
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& h = hits[i];
        std::string block = "- [" + std::string(source_kind_name(h.source)) + "] " + h.title;
        if (!h.id.empty()) block += " (" + h.id + ")";
        block.push_back('\n');
        const size_t header_size = block.size();
        const std::string_view body = !h.snippet.empty() ? std::string_view(h.snippet)
                                                         : std::string_view(h.summary);
        if (!body.empty()) {
            block += "  ";
            block.append(body);
            block.push_back('\n');
        }
        if (out.size() + block.size() > max_chars) {
            if (i == 0 && max_chars >= out.size() + header_size) {
                const size_t avail = max_chars - out.size();
                out += utf8_truncate(block, avail);
                ++included;
            }
            break;
        }
        out += block;
        ++included;
    }

    if (!included) return {};
    if (out_hits) {
        hits.resize(included);
        *out_hits = std::move(hits);
    }
    return out;
}

void Library04K::prefetch_blocks_for_query(std::string_view query, size_t max_blocks) const {
    if (!loaded_ || query.empty() || max_blocks == 0) return;

    SearchOptions opts{};
    opts.top_k = max_blocks * 2u;
    opts.include_snippet = false;
    const auto hits = search(query, opts);

    std::unordered_set<uint32_t> warmed;
    warmed.reserve(max_blocks * 2u + 1u);
    for (const auto& h : hits) {
        if (warmed.size() >= max_blocks) break;
        if (h.doc_idx >= docs_.size()) continue;
        const uint32_t blk_id = docs_[h.doc_idx].block_id;
        if (!warmed.insert(blk_id).second) continue;
        std::shared_ptr<const std::string> blk;
        (void)decode_block(blk_id, blk);
    }
}

void Library04K::clear_block_cache() const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    block_cache_.clear();
    lru_order_.clear();
}

} // namespace yaver::knowledge
