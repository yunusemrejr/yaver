#include "memory/jarvis_memory.hpp"

#include "tools/proc_util.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <sqlite3.h>
#include <sstream>
#include <sys/stat.h>
#include <unordered_map>

namespace yaver::memory {

namespace fs = std::filesystem;

namespace {

struct StmtGuard {
    sqlite3_stmt* s = nullptr;
    explicit StmtGuard(sqlite3_stmt* stmt = nullptr) noexcept : s(stmt) {}
    ~StmtGuard() {
        if (s) sqlite3_finalize(s);
    }
    StmtGuard(const StmtGuard&) = delete;
    StmtGuard& operator=(const StmtGuard&) = delete;
    operator sqlite3_stmt*() const noexcept { return s; }
};

std::string format_utc(int64_t ts) {
    const std::time_t tt = static_cast<std::time_t>(ts);
    struct tm gmt{};
    gmtime_r(&tt, &gmt);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S UTC", &gmt);
    return buf;
}

std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
    }
    return out;
}

std::string trim_copy(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

std::string sanitize_single_line(std::string_view sv, size_t max_bytes) {
    std::string out;
    out.reserve(std::min(sv.size(), max_bytes));
    bool prev_space = false;
    for (unsigned char c : sv) {
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!prev_space && !out.empty()) out.push_back(' ');
            prev_space = true;
        } else if (c >= 0x20u || c >= 0x80u) {
            out.push_back(static_cast<char>(c));
            prev_space = false;
        }
        if (out.size() >= max_bytes) break;
    }
    // Trim trailing UTF-8 continuation bytes if cut mid-codepoint.
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0u) == 0x80u) {
        out.pop_back();
    }
    if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0u) == 0xC0u) {
        out.pop_back();
    }
    return trim_copy(out);
}

std::string read_file_bounded(const fs::path& p, size_t max_bytes) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return "";
    std::string buf(max_bytes, '\0');
    in.read(buf.data(), static_cast<std::streamsize>(max_bytes));
    buf.resize(static_cast<size_t>(in.gcount()));
    return buf;
}

std::string default_doc_template(std::string_view name) {
    if (name == "identity.md") {
        return "# YAVER Identity\n\n"
               "- **Name:** YAVER (Yunus's Agent for Verification, Execution and Research)\n"
               "- **Architecture:** Single Continuous Entity (Jarvis model — one lifetime mind)\n"
               "- **Invariants:** Never delete files; explicit user permission before mutations; offline-first; streaming robotic English TTS (`/voice on|off`).\n";
    }
    if (name == "user_profile.md") {
        return "# User Profile\n\n"
               "- Continuous preferences, workflow habits, and hardware constraints captured over time.\n"
               "- Host profile: Linux desktop/laptop; keep builds bounded (`-j4`).\n";
    }
    if (name == "active_context.md") {
        return "# Active Context\n\n"
               "- Entity initialized. No turns recorded yet.\n";
    }
    if (name == "decisions_log.md") {
        return "# Decisions Log\n\n"
               "- Append-only record of verified architectural and engineering decisions.\n";
    }
    if (name == "projects.md") {
        return "# Projects\n\n"
               "- Track active repositories, goals, milestones, and known constraints.\n";
    }
    if (name == "tool_lessons.md") {
        return "# Tool Lessons\n\n"
               "- Verified causes, traps, environment quirks, and fixes discovered during execution.\n";
    }
    if (name == "episodic_archive.md") {
        return "# Episodic Archive\n\n"
               "- Long-horizon chronological milestones preserved permanently across restarts.\n";
    }
    return "# " + std::string(name) + "\n\n";
}

bool exec_sql(sqlite3* db, const char* sql, std::string* err = nullptr) {
    char* emsg = nullptr;
    const int rc = sqlite3_exec(db, sql, nullptr, nullptr, &emsg);
    if (rc != SQLITE_OK) {
        if (err) *err = emsg ? emsg : sqlite3_errmsg(db);
        if (emsg) sqlite3_free(emsg);
        return false;
    }
    return true;
}

double token_overlap_score(std::string_view query, std::string_view doc) {
    auto tokenize = [](std::string_view sv) {
        std::set<std::string> toks;
        std::string cur;
        for (unsigned char c : sv) {
            if (std::isalnum(c) || c == '_' || c >= 0x80u) {
                cur.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
            } else if (!cur.empty()) {
                if (cur.size() >= 2) toks.insert(std::move(cur));
                cur.clear();
            }
        }
        if (cur.size() >= 2) toks.insert(std::move(cur));
        return toks;
    };
    const auto qt = tokenize(query);
    if (qt.empty()) return 0.0;
    const auto dt = tokenize(doc);
    if (dt.empty()) return 0.0;
    size_t hits = 0;
    for (const auto& t : qt) {
        if (dt.find(t) != dt.end()) ++hits;
    }
    return static_cast<double>(hits) / static_cast<double>(qt.size());
}

} // namespace

std::string JarvisMemory::default_data_dir() {
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) {
        return (fs::path(xdg) / "yaver").string();
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        return (fs::path(home) / ".local" / "share" / "yaver").string();
    }
    return ".yaver_data";
}

JarvisMemory::JarvisMemory(std::string data_dir)
    : data_dir_(data_dir.empty() ? default_data_dir() : std::move(data_dir)) {
    db_path_ = (fs::path(data_dir_) / "mind.db").string();
    docs_dir_ = (fs::path(data_dir_) / "docs").string();

    if (!init_directories()) return;

    const int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
    const int rc = sqlite3_open_v2(db_path_.c_str(), &db_, flags, nullptr);
    if (rc != SQLITE_OK) {
        last_error_ = db_ ? sqlite3_errmsg(db_) : "sqlite3_open_v2 failed";
        if (db_) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
        return;
    }
    (void)::chmod(db_path_.c_str(), 0600);
    sqlite3_busy_timeout(db_, 5000);

    if (!init_schema() || !init_entity_state() || !init_living_docs()) {
        sqlite3_close(db_);
        db_ = nullptr;
        return;
    }
}

JarvisMemory::~JarvisMemory() {
    std::lock_guard<std::mutex> lock(mu_);
    if (db_) {
        (void)checkpoint_locked();
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

bool JarvisMemory::init_directories() {
    std::error_code ec;
    fs::create_directories(data_dir_, ec);
    if (ec) {
        last_error_ = "failed to create data_dir: " + ec.message();
        return false;
    }
    fs::create_directories(docs_dir_, ec);
    if (ec) {
        last_error_ = "failed to create docs_dir: " + ec.message();
        return false;
    }
    (void)::chmod(data_dir_.c_str(), 0700);
    (void)::chmod(docs_dir_.c_str(), 0700);
    return true;
}

bool JarvisMemory::init_schema() {
    static constexpr const char* kSchemaSql = R"SQL(
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = FULL;
        PRAGMA foreign_keys = ON;
        PRAGMA temp_store = MEMORY;

        CREATE TABLE IF NOT EXISTS turns (
            id INTEGER PRIMARY KEY,
            ts INTEGER,
            role TEXT,
            content TEXT,
            tool_calls TEXT,
            metadata TEXT,
            emb BLOB
        );

        CREATE INDEX IF NOT EXISTS idx_turns_ts ON turns(ts);

        CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
            content,
            role UNINDEXED,
            content='turns',
            content_rowid='id',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
            INSERT INTO turns_fts(rowid, content, role) VALUES (new.id, new.content, new.role);
        END;

        CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE ON turns BEGIN
            INSERT INTO turns_fts(turns_fts, rowid, content, role) VALUES('delete', old.id, old.content, old.role);
            INSERT INTO turns_fts(rowid, content, role) VALUES (new.id, new.content, new.role);
        END;

        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY,
            ts INTEGER,
            key TEXT UNIQUE,
            value TEXT,
            category TEXT,
            confidence REAL,
            emb BLOB
        );

        CREATE TABLE IF NOT EXISTS entity_state (
            k TEXT PRIMARY KEY,
            v TEXT
        );

        CREATE TABLE IF NOT EXISTS popup_history (
            id INTEGER PRIMARY KEY,
            ts INTEGER,
            title TEXT,
            template_id TEXT,
            prompt TEXT,
            html_code TEXT,
            saved_path TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_popup_history_ts ON popup_history(ts);
    )SQL";

    if (!exec_sql(db_, kSchemaSql, &last_error_)) {
        return false;
    }
    return true;
}

bool JarvisMemory::init_entity_state() {
    const int64_t now = util::unix_now_sec();
    const std::string now_str = std::to_string(now);
    const std::string bandit_path = (fs::path(data_dir_) / "bandit_state.json").string();

    const std::pair<const char*, std::string> defaults[] = {
        {"entity_id", "yaver-continuous-entity-v1"},
        {"created_ts", now_str},
        {"lifetime_turns", "0"},
        {"last_active_ts", now_str},
        {"kv_cursor", "0"},
        {"bandit_state_path", bandit_path},
        {"voice_enabled", "1"},
    };

    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(db_, "INSERT OR IGNORE INTO entity_state(k, v) VALUES(?1, ?2);", -1, &raw, nullptr) != SQLITE_OK) {
        last_error_ = sqlite3_errmsg(db_);
        return false;
    }
    StmtGuard stmt(raw);
    for (const auto& [k, v] : defaults) {
        sqlite3_reset(stmt);
        sqlite3_bind_text(stmt, 1, k, -1, SQLITE_STATIC);
        sqlite3_bind_text(stmt, 2, v.c_str(), static_cast<int>(v.size()), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            last_error_ = sqlite3_errmsg(db_);
            return false;
        }
    }
    return true;
}

bool JarvisMemory::init_living_docs() {
    for (const char* name : kLivingDocs) {
        const fs::path p = fs::path(docs_dir_) / name;
        std::error_code ec;
        if (!fs::exists(p, ec)) {
            if (!util::atomic_write_file(p, default_doc_template(name), &last_error_, 0644)) {
                return false;
            }
        }
    }
    return true;
}

bool JarvisMemory::checkpoint_locked() const {
    if (!db_) return false;
    int log_frames = 0;
    int ck_frames = 0;
    const int rc = sqlite3_wal_checkpoint_v2(db_, nullptr, SQLITE_CHECKPOINT_FULL, &log_frames, &ck_frames);
    return rc == SQLITE_OK;
}

bool JarvisMemory::checkpoint() {
    std::lock_guard<std::mutex> lock(mu_);
    return checkpoint_locked();
}

bool JarvisMemory::is_valid_doc_name(std::string_view name) noexcept {
    if (name.size() < 4 || name.size() > 96) return false;
    if (name.substr(name.size() - 3) != ".md") return false;
    if (name[0] == '.' || name.find("..") != std::string_view::npos) return false;
    for (unsigned char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') ||
                        (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') ||
                        c == '_' || c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

std::string JarvisMemory::build_safe_fts_query(std::string_view text) {
    std::vector<std::string> tokens;
    std::set<std::string> seen;
    std::string cur;
    auto flush = [&]() {
        if (cur.empty()) return;
        std::string low = ascii_lower(cur);
        cur.clear();
        // Drop pure FTS5 operator keywords so user input can never break parser rules.
        if (low == "and" || low == "or" || low == "not" || low == "near") return;
        if (seen.insert(low).second) {
            tokens.push_back(std::move(low));
        }
    };

    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '_' || c >= 0x80u) {
            cur.push_back(static_cast<char>(c));
        } else {
            flush();
        }
    }
    flush();

    if (tokens.empty()) return "";
    if (tokens.size() > 16) tokens.resize(16);

    std::string out;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) out += " OR ";
        out.push_back('"');
        for (char c : tokens[i]) {
            if (c == '"') out += "\"\"";
            else out.push_back(c);
        }
        out += "\"";
        if (tokens[i].size() >= 3) out.push_back('*');
    }
    return out;
}

double JarvisMemory::cosine_sim(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    if (denom <= 1e-12 || !std::isfinite(denom)) return 0.0;
    return dot / denom;
}

std::vector<float> JarvisMemory::blob_to_vec(const void* data, int nbytes) {
    if (!data || nbytes <= 0 || (nbytes % static_cast<int>(sizeof(float))) != 0) {
        return {};
    }
    const size_t count = static_cast<size_t>(nbytes) / sizeof(float);
    std::vector<float> out(count);
    std::memcpy(out.data(), data, count * sizeof(float));
    return out;
}

std::string JarvisMemory::truncate_utf8(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0u) == 0x80u) {
        --n;
    }
    return std::string(s.substr(0, n));
}

bool JarvisMemory::set_state_locked(std::string_view key, std::string_view value) {
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "INSERT INTO entity_state(k, v) VALUES(?1, ?2) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v;",
            -1, &raw, nullptr) != SQLITE_OK) {
        last_error_ = sqlite3_errmsg(db_);
        return false;
    }
    StmtGuard stmt(raw);
    sqlite3_bind_text(stmt, 1, key.data(), static_cast<int>(key.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, value.data(), static_cast<int>(value.size()), SQLITE_TRANSIENT);
    if (sqlite3_step(stmt) != SQLITE_DONE) {
        last_error_ = sqlite3_errmsg(db_);
        return false;
    }
    return true;
}

std::string JarvisMemory::get_state_locked(std::string_view key, std::string_view default_val) const {
    if (!db_) return std::string(default_val);
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT v FROM entity_state WHERE k=?1;", -1, &raw, nullptr) != SQLITE_OK) {
        return std::string(default_val);
    }
    StmtGuard stmt(raw);
    sqlite3_bind_text(stmt, 1, key.data(), static_cast<int>(key.size()), SQLITE_TRANSIENT);
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const unsigned char* txt = sqlite3_column_text(stmt, 0);
        const int n = sqlite3_column_bytes(stmt, 0);
        if (txt && n >= 0) {
            return std::string(reinterpret_cast<const char*>(txt), static_cast<size_t>(n));
        }
    }
    return std::string(default_val);
}

std::string JarvisMemory::get_state(std::string_view key, std::string_view default_val) const {
    std::lock_guard<std::mutex> lock(mu_);
    return get_state_locked(key, default_val);
}

bool JarvisMemory::set_state(std::string_view key, std::string_view value) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return false;
    const bool ok = set_state_locked(key, value);
    if (ok) {
        if (key == "lifetime_turns") {
            try {
                cached_lifetime_turns_.store(std::stoll(std::string(value)), std::memory_order_relaxed);
            } catch (...) {}
        }
        (void)checkpoint_locked();
    }
    return ok;
}

int64_t JarvisMemory::lifetime_turns() const {
    const int64_t cached = cached_lifetime_turns_.load(std::memory_order_relaxed);
    if (cached >= 0) return cached;
    const std::string s = get_state("lifetime_turns", "0");
    int64_t val = 0;
    try {
        val = std::stoll(s);
    } catch (...) {
        val = 0;
    }
    cached_lifetime_turns_.store(val, std::memory_order_relaxed);
    return val;
}

int64_t JarvisMemory::last_active_ts() const {
    const std::string s = get_state("last_active_ts", "0");
    try {
        return std::stoll(s);
    } catch (...) {
        return 0;
    }
}

bool JarvisMemory::voice_enabled() const {
    return get_state("voice_enabled", "1") != "0";
}

bool JarvisMemory::set_voice_enabled(bool enabled) {
    return set_state("voice_enabled", enabled ? "1" : "0");
}

uint64_t JarvisMemory::kv_cursor() const {
    const std::string s = get_state("kv_cursor", "0");
    try {
        return std::stoull(s);
    } catch (...) {
        return 0;
    }
}

bool JarvisMemory::set_kv_cursor(uint64_t cursor) {
    return set_state("kv_cursor", std::to_string(cursor));
}

std::string JarvisMemory::bandit_state_path() const {
    return get_state("bandit_state_path", (fs::path(data_dir_) / "bandit_state.json").string());
}

std::string JarvisMemory::bg_ml_state_path() const {
    return (fs::path(data_dir_) / "bg_ml_state.json").string();
}

std::string JarvisMemory::reranker_state_path() const {
    return (fs::path(data_dir_) / "knowledge_reranker.json").string();
}

int64_t JarvisMemory::record_popup_history(std::string_view title,
                                           std::string_view template_id,
                                           std::string_view prompt,
                                           std::string_view html_code,
                                           std::string_view saved_path) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return -1;
    const int64_t now_ts = util::unix_now_sec();
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "INSERT INTO popup_history(ts, title, template_id, prompt, html_code, saved_path) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6);",
            -1, &raw, nullptr) != SQLITE_OK) {
        last_error_ = sqlite3_errmsg(db_);
        return -1;
    }
    StmtGuard stmt(raw);
    sqlite3_bind_int64(stmt, 1, now_ts);
    sqlite3_bind_text(stmt, 2, title.data(), static_cast<int>(title.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, template_id.data(), static_cast<int>(template_id.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, prompt.data(), static_cast<int>(prompt.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, html_code.data(), static_cast<int>(html_code.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 6, saved_path.data(), static_cast<int>(saved_path.size()), SQLITE_TRANSIENT);
    if (sqlite3_step(stmt) != SQLITE_DONE) {
        last_error_ = sqlite3_errmsg(db_);
        return -1;
    }
    const int64_t id = sqlite3_last_insert_rowid(db_);
    // Record compact searchable fact so recall remembers recent ephemeral tools too
    const std::string fkey = "popup:" + std::to_string(id);
    std::string fval = std::string(title);
    if (!template_id.empty()) {
        fval += " [tpl:" + std::string(template_id) + "]";
    }
    fval += saved_path.empty() ? " (ephemeral popup, not saved on disk)" : (" (saved: " + std::string(saved_path) + ")");
    if (!prompt.empty()) {
        fval += " — " + sanitize_single_line(prompt, 140);
    }
    (void)save_fact_locked(fkey, fval, "popup", 0.92, {}, now_ts);
    (void)checkpoint_locked();
    return id;
}

std::vector<PopupRecord> JarvisMemory::get_recent_popups(size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<PopupRecord> out;
    if (!db_ || limit == 0) return out;
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "SELECT id, ts, title, template_id, prompt, html_code, saved_path "
            "FROM popup_history ORDER BY id DESC LIMIT ?1;",
            -1, &raw, nullptr) != SQLITE_OK) {
        return out;
    }
    StmtGuard stmt(raw);
    sqlite3_bind_int64(stmt, 1, static_cast<int64_t>(limit));
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        PopupRecord r;
        r.id = sqlite3_column_int64(stmt, 0);
        r.ts = sqlite3_column_int64(stmt, 1);
        auto col_str = [&](int c) -> std::string {
            const unsigned char* t = sqlite3_column_text(stmt, c);
            const int n = sqlite3_column_bytes(stmt, c);
            return (t && n > 0) ? std::string(reinterpret_cast<const char*>(t), static_cast<size_t>(n)) : "";
        };
        r.title = col_str(2);
        r.template_id = col_str(3);
        r.prompt = col_str(4);
        r.html_code = col_str(5);
        r.saved_path = col_str(6);
        out.push_back(std::move(r));
    }
    return out;
}

bool JarvisMemory::save_fact_locked(std::string_view key,
                                    std::string_view value,
                                    std::string_view category,
                                    double confidence,
                                    const std::vector<float>& emb,
                                    int64_t ts) {
    if (key.empty() || value.empty()) return false;
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "INSERT INTO facts(ts, key, value, category, confidence, emb) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6) "
            "ON CONFLICT(key) DO UPDATE SET "
            "ts=excluded.ts, value=excluded.value, category=excluded.category, "
            "confidence=excluded.confidence, "
            "emb=CASE WHEN excluded.emb IS NOT NULL THEN excluded.emb ELSE facts.emb END;",
            -1, &raw, nullptr) != SQLITE_OK) {
        last_error_ = sqlite3_errmsg(db_);
        return false;
    }
    StmtGuard stmt(raw);
    sqlite3_bind_int64(stmt, 1, ts);
    sqlite3_bind_text(stmt, 2, key.data(), static_cast<int>(key.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, value.data(), static_cast<int>(value.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, category.data(), static_cast<int>(category.size()), SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 5, std::clamp(confidence, 0.0, 1.0));
    if (!emb.empty()) {
        sqlite3_bind_blob(stmt, 6, emb.data(), static_cast<int>(emb.size() * sizeof(float)), SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 6);
    }
    if (sqlite3_step(stmt) != SQLITE_DONE) {
        last_error_ = sqlite3_errmsg(db_);
        return false;
    }
    return true;
}

bool JarvisMemory::save_fact(std::string_view key,
                             std::string_view value,
                             std::string_view category,
                             double confidence,
                             const std::vector<float>& emb) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return false;
    const int64_t now = util::unix_now_sec();
    if (!save_fact_locked(key, value, category, confidence, emb, now)) return false;
    if (!set_state_locked("last_active_ts", std::to_string(now))) return false;
    (void)checkpoint_locked();
    return true;
}

void JarvisMemory::extract_and_save_facts_locked(std::string_view user_text, int64_t ts) {
    const std::string low = ascii_lower(user_text);
    struct Pattern {
        const char* prefix;
        const char* key;
        const char* category;
        double confidence;
    };
    static constexpr Pattern kPatterns[] = {
        {"my name is ", "user_name", "identity", 0.90},
        {"call me ", "user_preferred_name", "identity", 0.85},
        {"i prefer ", "user_preference", "preference", 0.78},
        {"always use ", "rule_always_use", "preference", 0.82},
        {"never use ", "rule_never_use", "preference", 0.82},
        {"i am working on ", "active_project", "project", 0.80},
        {"i'm working on ", "active_project", "project", 0.80},
        {"remember that ", "note_remembered", "note", 0.85},
        {"remember: ", "note_remembered", "note", 0.85},
        {"decision: ", "last_decision", "decision", 0.88},
    };

    for (const auto& p : kPatterns) {
        const size_t pos = low.find(p.prefix);
        if (pos == std::string::npos) continue;
        // Require start-of-string or whitespace/punctuation boundary before prefix.
        if (pos > 0 && std::isalnum(static_cast<unsigned char>(low[pos - 1]))) continue;
        const size_t val_start = pos + std::strlen(p.prefix);
        size_t val_end = user_text.find_first_of("\r\n;", val_start);
        if (val_end == std::string_view::npos) val_end = user_text.size();
        // Stop at sentence period if followed by space or end.
        for (size_t i = val_start; i < val_end; ++i) {
            if (user_text[i] == '.' && (i + 1 >= val_end || std::isspace(static_cast<unsigned char>(user_text[i + 1])))) {
                val_end = i;
                break;
            }
        }
        const std::string val = sanitize_single_line(user_text.substr(val_start, val_end - val_start), 200);
        if (val.size() >= 2) {
            (void)save_fact_locked(p.key, val, p.category, p.confidence, {}, ts);
        }
    }
}

void JarvisMemory::update_active_context_locked(int64_t lifetime_count, int64_t now_ts) {
    std::ostringstream oss;
    oss << "# Active Context\n\n";
    oss << "- **Lifetime Turns:** " << lifetime_count << "\n";
    oss << "- **Last Active:** " << format_utc(now_ts) << "\n\n";

    const auto facts = facts_locked(12);
    if (!facts.empty()) {
        oss << "## Key Facts\n";
        for (const auto& f : facts) {
            oss << "- `" << f.key << "` (" << f.category << "): "
                << sanitize_single_line(f.value, 180) << "\n";
        }
        oss << "\n";
    }

    const auto recent = recent_turns_locked(6);
    if (!recent.empty()) {
        oss << "## Recent Continuity\n";
        for (const auto& t : recent) {
            oss << "- **[" << t.id << " " << t.role << "]** "
                << sanitize_single_line(t.content, 200) << "\n";
        }
    }

    const fs::path ctx_path = fs::path(docs_dir_) / "active_context.md";
    (void)util::atomic_write_file(ctx_path, oss.str(), nullptr, 0644);
}

int64_t JarvisMemory::record_turn_and_persist(const TurnRecord& turn) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return -1;

    const int64_t now_ts = turn.ts > 0 ? turn.ts : util::unix_now_sec();
    if (!exec_sql(db_, "BEGIN IMMEDIATE;", &last_error_)) {
        return -1;
    }

    int64_t inserted_id = -1;
    {
        sqlite3_stmt* raw = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO turns(ts, role, content, tool_calls, metadata, emb) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6);",
                -1, &raw, nullptr) != SQLITE_OK) {
            last_error_ = sqlite3_errmsg(db_);
            (void)exec_sql(db_, "ROLLBACK;");
            return -1;
        }
        StmtGuard stmt(raw);
        sqlite3_bind_int64(stmt, 1, now_ts);
        sqlite3_bind_text(stmt, 2, turn.role.data(), static_cast<int>(turn.role.size()), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, turn.content.data(), static_cast<int>(turn.content.size()), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 4, turn.tool_calls.data(), static_cast<int>(turn.tool_calls.size()), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 5, turn.metadata.data(), static_cast<int>(turn.metadata.size()), SQLITE_TRANSIENT);
        if (!turn.emb.empty()) {
            sqlite3_bind_blob(stmt, 6, turn.emb.data(), static_cast<int>(turn.emb.size() * sizeof(float)), SQLITE_TRANSIENT);
        } else {
            sqlite3_bind_null(stmt, 6);
        }
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            last_error_ = sqlite3_errmsg(db_);
            (void)exec_sql(db_, "ROLLBACK;");
            return -1;
        }
        inserted_id = sqlite3_last_insert_rowid(db_);
    }

    int64_t count = 0;
    try {
        count = std::stoll(get_state_locked("lifetime_turns", "0"));
    } catch (...) {
        count = 0;
    }
    ++count;
    if (!set_state_locked("lifetime_turns", std::to_string(count)) ||
        !set_state_locked("last_active_ts", std::to_string(now_ts))) {
        (void)exec_sql(db_, "ROLLBACK;");
        return -1;
    }
    cached_lifetime_turns_.store(count, std::memory_order_relaxed);

    if (ascii_lower(turn.role) == "user") {
        extract_and_save_facts_locked(turn.content, now_ts);
    }

    if (!exec_sql(db_, "COMMIT;", &last_error_)) {
        (void)exec_sql(db_, "ROLLBACK;");
        return -1;
    }

    update_active_context_locked(count, now_ts);

    // Every 25 lifetime turns, append a compact milestone entry to episodic_archive.md.
    if (count % 25 == 0) {
        const fs::path archive_path = fs::path(docs_dir_) / "episodic_archive.md";
        std::string cur;
        std::error_code ec;
        const bool exists = fs::exists(archive_path, ec);
        if (!ec && !exists) {
            cur = default_doc_template("episodic_archive.md");
        } else if (!doc_read_locked("episodic_archive.md", cur, nullptr)) {
            // Do not overwrite/truncate existing archive if read fails.
            (void)checkpoint_locked();
            return inserted_id;
        }
        cur += "\n- [" + format_utc(now_ts) + "] Turn #" + std::to_string(count) +
               " (" + turn.role + "): " + sanitize_single_line(turn.content, 160) + "\n";
        (void)util::atomic_write_file(archive_path, cur, nullptr, 0644);
    }

    (void)checkpoint_locked();
    return inserted_id;
}

int64_t JarvisMemory::record_turn_and_persist(std::string_view role,
                                              std::string_view content,
                                              std::string_view tool_calls,
                                              std::string_view metadata,
                                              const std::vector<float>& emb) {
    TurnRecord t;
    t.role = std::string(role);
    t.content = std::string(content);
    t.tool_calls = std::string(tool_calls);
    t.metadata = std::string(metadata);
    t.emb = emb;
    return record_turn_and_persist(t);
}

std::vector<TurnRecord> JarvisMemory::recent_turns_locked(size_t limit) const {
    std::vector<TurnRecord> out;
    if (!db_ || limit == 0) return out;
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "SELECT id, ts, role, content, tool_calls, metadata "
            "FROM turns ORDER BY id DESC LIMIT ?1;",
            -1, &raw, nullptr) != SQLITE_OK) {
        return out;
    }
    StmtGuard stmt(raw);
    sqlite3_bind_int64(stmt, 1, static_cast<int64_t>(limit));
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        TurnRecord r;
        r.id = sqlite3_column_int64(stmt, 0);
        r.ts = sqlite3_column_int64(stmt, 1);
        auto col_str = [&](int idx) {
            const unsigned char* p = sqlite3_column_text(stmt, idx);
            const int n = sqlite3_column_bytes(stmt, idx);
            return (p && n > 0) ? std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(n)) : std::string();
        };
        r.role = col_str(2);
        r.content = col_str(3);
        r.tool_calls = col_str(4);
        r.metadata = col_str(5);
        out.push_back(std::move(r));
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<TurnRecord> JarvisMemory::get_recent_turns(size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    return recent_turns_locked(limit);
}

std::vector<FactRecord> JarvisMemory::facts_locked(size_t limit) const {
    std::vector<FactRecord> out;
    if (!db_ || limit == 0) return out;
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "SELECT id, ts, key, value, category, confidence "
            "FROM facts ORDER BY confidence DESC, ts DESC LIMIT ?1;",
            -1, &raw, nullptr) != SQLITE_OK) {
        return out;
    }
    StmtGuard stmt(raw);
    sqlite3_bind_int64(stmt, 1, static_cast<int64_t>(limit));
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        FactRecord f;
        f.id = sqlite3_column_int64(stmt, 0);
        f.ts = sqlite3_column_int64(stmt, 1);
        auto col_str = [&](int idx) {
            const unsigned char* p = sqlite3_column_text(stmt, idx);
            const int n = sqlite3_column_bytes(stmt, idx);
            return (p && n > 0) ? std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(n)) : std::string();
        };
        f.key = col_str(2);
        f.value = col_str(3);
        f.category = col_str(4);
        f.confidence = sqlite3_column_double(stmt, 5);
        out.push_back(std::move(f));
    }
    return out;
}

std::vector<FactRecord> JarvisMemory::get_facts(size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    return facts_locked(limit);
}

std::vector<MemoryHit> JarvisMemory::search_locked(std::string_view query,
                                                   const std::vector<float>& query_emb,
                                                   size_t top_k) const {
    if (!db_ || top_k == 0) return {};

    std::unordered_map<int64_t, MemoryHit> turn_hits;
    std::vector<MemoryHit> fact_hits;

    // 1. FTS5 BM25 keyword search over turns.
    const std::string fts_q = build_safe_fts_query(query);
    if (!fts_q.empty()) {
        sqlite3_stmt* raw = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT t.id, t.ts, t.role, t.content, bm25(turns_fts) AS rank "
                "FROM turns_fts JOIN turns t ON t.id = turns_fts.rowid "
                "WHERE turns_fts MATCH ?1 "
                "ORDER BY rank ASC LIMIT ?2;",
                -1, &raw, nullptr) == SQLITE_OK) {
            StmtGuard stmt(raw);
            sqlite3_bind_text(stmt, 1, fts_q.data(), static_cast<int>(fts_q.size()), SQLITE_TRANSIENT);
            sqlite3_bind_int64(stmt, 2, static_cast<int64_t>(std::max<size_t>(top_k * 3, 24)));
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                MemoryHit h;
                h.source = "turn";
                h.id = sqlite3_column_int64(stmt, 0);
                h.ts = sqlite3_column_int64(stmt, 1);
                const unsigned char* role_p = sqlite3_column_text(stmt, 2);
                const int role_n = sqlite3_column_bytes(stmt, 2);
                const unsigned char* cnt_p = sqlite3_column_text(stmt, 3);
                const int cnt_n = sqlite3_column_bytes(stmt, 3);
                h.label = (role_p && role_n > 0) ? std::string(reinterpret_cast<const char*>(role_p), static_cast<size_t>(role_n)) : "";
                h.content = (cnt_p && cnt_n > 0) ? std::string(reinterpret_cast<const char*>(cnt_p), static_cast<size_t>(cnt_n)) : "";
                // SQLite bm25() is negative where more negative = better match.
                const double raw_bm25 = sqlite3_column_double(stmt, 4);
                const double pos_bm25 = raw_bm25 < 0.0 ? -raw_bm25 : 0.0;
                h.bm25_score = pos_bm25 / (1.0 + pos_bm25);
                h.score = 0.55 * h.bm25_score;
                turn_hits.insert_or_assign(h.id, std::move(h));
            }
        }
    }

    // 2. Cosine similarity scan over bounded recent turns with embeddings.
    if (!query_emb.empty()) {
        sqlite3_stmt* raw = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT id, ts, role, content, emb FROM turns "
                "WHERE emb IS NOT NULL ORDER BY id DESC LIMIT 4096;",
                -1, &raw, nullptr) == SQLITE_OK) {
            StmtGuard stmt(raw);
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                const void* blob = sqlite3_column_blob(stmt, 4);
                const int nbytes = sqlite3_column_bytes(stmt, 4);
                const auto vec = blob_to_vec(blob, nbytes);
                const double cos = cosine_sim(query_emb, vec);
                if (cos <= 0.05) continue;
                const int64_t id = sqlite3_column_int64(stmt, 0);
                auto it = turn_hits.find(id);
                if (it != turn_hits.end()) {
                    it->second.cosine_score = cos;
                    it->second.score += 0.65 * cos;
                } else {
                    MemoryHit h;
                    h.source = "turn";
                    h.id = id;
                    h.ts = sqlite3_column_int64(stmt, 1);
                    const unsigned char* role_p = sqlite3_column_text(stmt, 2);
                    const int role_n = sqlite3_column_bytes(stmt, 2);
                    const unsigned char* cnt_p = sqlite3_column_text(stmt, 3);
                    const int cnt_n = sqlite3_column_bytes(stmt, 3);
                    h.label = (role_p && role_n > 0) ? std::string(reinterpret_cast<const char*>(role_p), static_cast<size_t>(role_n)) : "";
                    h.content = (cnt_p && cnt_n > 0) ? std::string(reinterpret_cast<const char*>(cnt_p), static_cast<size_t>(cnt_n)) : "";
                    h.cosine_score = cos;
                    h.score = 0.65 * cos;
                    turn_hits.insert_or_assign(id, std::move(h));
                }
            }
        }
    }

    // 3. Facts search (token overlap + cosine similarity + confidence weight).
    {
        sqlite3_stmt* raw = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT id, ts, key, value, category, confidence, emb "
                "FROM facts ORDER BY confidence DESC, ts DESC LIMIT 512;",
                -1, &raw, nullptr) == SQLITE_OK) {
            StmtGuard stmt(raw);
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                MemoryHit h;
                h.source = "fact";
                h.id = sqlite3_column_int64(stmt, 0);
                h.ts = sqlite3_column_int64(stmt, 1);
                auto col_str = [&](int idx) {
                    const unsigned char* p = sqlite3_column_text(stmt, idx);
                    const int n = sqlite3_column_bytes(stmt, idx);
                    return (p && n > 0) ? std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(n)) : std::string();
                };
                h.label = col_str(2);
                h.content = col_str(3);
                const std::string cat = col_str(4);
                const double conf = sqlite3_column_double(stmt, 5);
                const double lex = token_overlap_score(query, h.label + " " + h.content + " " + cat);
                double cos = 0.0;
                if (!query_emb.empty()) {
                    const void* blob = sqlite3_column_blob(stmt, 6);
                    const int nbytes = sqlite3_column_bytes(stmt, 6);
                    cos = std::max(0.0, cosine_sim(query_emb, blob_to_vec(blob, nbytes)));
                }
                if (query.empty() && query_emb.empty()) {
                    h.score = 0.4 * conf;
                } else if (lex > 0.0 || cos > 0.05) {
                    h.bm25_score = lex;
                    h.cosine_score = cos;
                    h.score = 0.55 * lex + 0.65 * cos + 0.25 * conf;
                } else {
                    continue;
                }
                fact_hits.push_back(std::move(h));
            }
        }
    }

    std::vector<MemoryHit> combined;
    combined.reserve(turn_hits.size() + fact_hits.size());
    for (auto& [_, h] : turn_hits) combined.push_back(std::move(h));
    for (auto& h : fact_hits) combined.push_back(std::move(h));

    std::sort(combined.begin(), combined.end(), [](const MemoryHit& a, const MemoryHit& b) {
        if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
        return a.ts > b.ts;
    });
    if (combined.size() > top_k) combined.resize(top_k);
    return combined;
}

std::vector<MemoryHit> JarvisMemory::search_memory(std::string_view query,
                                                   const std::vector<float>& query_emb,
                                                   size_t top_k) const {
    std::lock_guard<std::mutex> lock(mu_);
    return search_locked(query, query_emb, top_k);
}

std::string JarvisMemory::build_recall_context(std::string_view query,
                                               const std::vector<float>& query_emb,
                                               size_t max_chars) const {
    if (max_chars == 0) return "";
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return "";

    std::string out;
    out.reserve(std::min<size_t>(max_chars, 4096));

    auto append_bounded = [&](std::string_view section) {
        if (section.empty() || out.size() >= max_chars) return;
        const size_t avail = max_chars - out.size();
        if (section.size() <= avail) {
            out.append(section);
        } else if (avail > 3) {
            out.append(truncate_utf8(section, avail));
        }
    };

    const int64_t lturns = [&]() -> int64_t {
        try { return static_cast<int64_t>(std::stoll(get_state_locked("lifetime_turns", "0"))); } catch (...) { return 0; }
    }();
    append_bounded("[JARVIS_MEMORY lifetime_turns=" + std::to_string(lturns) + "]\n");

    // 1. Retrieved facts + BM25/cosine matched turns.
    const auto hits = search_locked(query, query_emb, 8);
    if (!hits.empty()) {
        std::string sec = "### Relevant Recall\n";
        for (const auto& h : hits) {
            if (h.source == "fact") {
                sec += "- [fact:" + h.label + "] " + sanitize_single_line(h.content, 200) + "\n";
            } else {
                sec += "- [turn#" + std::to_string(h.id) + " " + h.label + "] " +
                       sanitize_single_line(h.content, 220) + "\n";
            }
        }
        append_bounded(sec);
    }

    // 2. Living docs snippets (compact budget per doc).
    std::string docs_sec;
    const char* priority_docs[] = {"user_profile.md", "projects.md", "decisions_log.md", "tool_lessons.md"};
    for (const char* name : priority_docs) {
        if (out.size() + docs_sec.size() >= max_chars) break;
        std::string txt = read_file_bounded(fs::path(docs_dir_) / name, 16384);
        if (txt.empty()) continue;
        // Pick matching lines if query is non-empty, else top summary lines.
        std::istringstream iss(txt);
        std::string line;
        std::string picked;
        int lines_added = 0;
        while (std::getline(iss, line) && lines_added < 3) {
            std::string trimmed = trim_copy(line);
            if (trimmed.empty() || trimmed[0] == '#') continue;
            if (!query.empty() && token_overlap_score(query, trimmed) <= 0.0 && name != priority_docs[0]) {
                continue;
            }
            picked += "  " + sanitize_single_line(trimmed, 160) + "\n";
            ++lines_added;
        }
        if (!picked.empty()) {
            docs_sec += "- [" + std::string(name) + "]\n" + picked;
        }
    }
    if (!docs_sec.empty()) {
        append_bounded("### Living Docs\n" + docs_sec);
    }

    // 3. Recent turns for immediate conversational continuity.
    const auto recent = recent_turns_locked(4);
    if (!recent.empty()) {
        std::string rec = "### Recent Turns\n";
        for (const auto& t : recent) {
            rec += "- [" + std::to_string(t.id) + " " + t.role + "] " +
                   sanitize_single_line(t.content, 180) + "\n";
        }
        append_bounded(rec);
    }

    if (out.size() > max_chars) {
        out = truncate_utf8(out, max_chars);
    }
    return out;
}

std::vector<std::string> JarvisMemory::doc_list() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::set<std::string> names;
    for (const char* k : kLivingDocs) names.insert(k);
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(docs_dir_, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string fn = ent.path().filename().string();
        if (is_valid_doc_name(fn)) names.insert(fn);
    }
    cached_doc_count_.store(static_cast<uint32_t>(names.size()), std::memory_order_relaxed);
    cached_doc_count_valid_.store(true, std::memory_order_relaxed);
    return std::vector<std::string>(names.begin(), names.end());
}

uint32_t JarvisMemory::doc_count_fast() const noexcept {
    if (cached_doc_count_valid_.load(std::memory_order_relaxed)) {
        return cached_doc_count_.load(std::memory_order_relaxed);
    }
    return static_cast<uint32_t>(doc_list().size());
}

bool JarvisMemory::doc_read_locked(std::string_view name, std::string& out_content, std::string* err) const {
    if (!is_valid_doc_name(name)) {
        if (err) *err = "invalid doc name (must be a safe basename ending in .md)";
        return false;
    }
    const fs::path p = fs::path(docs_dir_) / std::string(name);
    std::error_code ec;
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        if (err) *err = "document not found: " + std::string(name);
        return false;
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        if (err) *err = "failed to open document: " + std::string(name);
        return false;
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    out_content = oss.str();
    return true;
}

bool JarvisMemory::doc_read(std::string_view name, std::string& out_content, std::string* err) const {
    std::lock_guard<std::mutex> lock(mu_);
    return doc_read_locked(name, out_content, err);
}

bool JarvisMemory::doc_append(std::string_view name, std::string_view text, std::string* err) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!is_valid_doc_name(name)) {
        if (err) *err = "invalid doc name (must be a safe basename ending in .md)";
        return false;
    }
    const fs::path p = fs::path(docs_dir_) / std::string(name);
    std::string cur;
    std::error_code ec;
    if (fs::exists(p, ec)) {
        if (!doc_read_locked(name, cur, err)) return false;
    } else {
        cur = default_doc_template(name);
    }
    if (!cur.empty() && cur.back() != '\n' && (text.empty() || text.front() != '\n')) {
        cur.push_back('\n');
    }
    cur.append(text);
    if (!cur.empty() && cur.back() != '\n') {
        cur.push_back('\n');
    }
    const bool ok = util::atomic_write_file(p, cur, err, 0644);
    if (ok) cached_doc_count_valid_.store(false, std::memory_order_relaxed);
    return ok;
}

} // namespace yaver::memory
