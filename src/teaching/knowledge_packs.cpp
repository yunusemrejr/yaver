#include "teaching/knowledge_packs.hpp"

#include <sqlite3.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace yaver::teaching {

namespace {

namespace fs = std::filesystem;

constexpr int64_t kPackTimestamp = 1766966400LL; // 2025-12-29T00:00:00Z

const std::unordered_set<std::string>& stop_words() {
    static const std::unordered_set<std::string> kStop = {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with",
        "is", "are", "was", "were", "be", "been", "being", "as", "it", "this", "that",
        "these", "those", "and", "or", "but", "if", "then", "than", "so", "very",
        "how", "what", "why", "when", "where", "which", "who", "do", "does", "did",
        "has", "have", "had", "can", "could", "should", "would", "will", "into", "about",
        "ve", "veya", "ile", "icin", "gibi", "olan", "bir", "bu", "su", "o", "mi", "mu",
        "da", "de", "ne", "nasil", "neden", "nedir", "hakkinda", "kadar", "cok", "daha",
        "var", "yok", "olarak", "ama", "fakat", "ise"
    };
    return kStop;
}

bool is_stop_word(const std::string& w) {
    return w.size() <= 1 || stop_words().count(w) > 0;
}

std::string trim_copy(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

std::string truncate_utf8(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(s.substr(0, cut)) + "...";
}

bool contains_substr(std::string_view hay, std::string_view needle) noexcept {
    return hay.find(needle) != std::string_view::npos;
}

struct BilingualPair {
    const char* en;
    const char* tr;
};

constexpr std::array<BilingualPair, 44> kBilingualPairs = {{
    {"derivative", "turev"},
    {"differentiation", "turevleme"},
    {"chain rule", "zincir kurali"},
    {"integral", "integral"},
    {"integration", "integrasyon"},
    {"linear equation", "dogrusal denklem"},
    {"linear", "dogrusal"},
    {"quadratic", "ikinci derece"},
    {"quadratic formula", "kuadratik formul"},
    {"equation", "denklem"},
    {"matrix", "matris"},
    {"matrices", "matrisler"},
    {"eigenvalue", "ozdeger"},
    {"eigenvector", "ozvektor"},
    {"determinant", "determinant"},
    {"probability", "olasilik"},
    {"bayes", "bayes"},
    {"conditional", "kosullu"},
    {"differential equation", "diferansiyel denklem"},
    {"velocity", "hiz"},
    {"acceleration", "ivme"},
    {"kinematics", "kinematik"},
    {"force", "kuvvet"},
    {"newton", "newton"},
    {"oscillator", "salinici"},
    {"harmonic", "harmonik"},
    {"energy", "enerji"},
    {"conservation", "korunum"},
    {"circuit", "devre"},
    {"resistance", "direnc"},
    {"current", "akim"},
    {"voltage", "gerilim"},
    {"complexity", "karmasiklik"},
    {"graph", "graf"},
    {"shortest path", "en kisa yol"},
    {"dynamic programming", "dinamik programlama"},
    {"memory", "bellek"},
    {"cache", "onbellek"},
    {"ownership", "sahiplik"},
    {"vector", "vektor"},
    {"contrast", "kontrast"},
    {"inverse kinematics", "ters kinematik"},
    {"bandit", "haydut"},
    {"calibration", "kalibrasyon"},
}};

constexpr std::array<std::pair<const char*, const char*>, 18> kDomainSynonyms = {{
    {"big o", "asymptotic complexity"},
    {"bfs", "breadth first search graph"},
    {"dfs", "depth first search graph"},
    {"dijkstra", "shortest path heuristic"},
    {"astar", "shortest path heuristic"},
    {"ode", "differential equation"},
    {"bayes", "posterior conditional probability"},
    {"eigen", "eigenvalue eigenvector matrix"},
    {"linucb", "contextual bandit upper confidence"},
    {"ece", "calibration expected error brier"},
    {"brier", "calibration probability scoring"},
    {"rrf", "reciprocal rank fusion hybrid search"},
    {"raii", "resource acquisition ownership destructor"},
    {"avx2", "simd vector lane throughput"},
    {"wal", "write ahead log sqlite"},
    {"oklch", "perceptual color contrast wcag"},
    {"wcag", "luminance contrast accessibility"},
    {"fabrik", "inverse kinematics joint solver"},
}};

std::string percent_encode_sqlite_path(std::string_view path) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(path.size() + 16);
    for (unsigned char c : path) {
        const bool safe = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                          (c >= '0' && c <= '9') || c == '/' || c == '-' ||
                          c == '_' || c == '.' || c == ':' || c == '~';
        if (safe) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        }
    }
    return out;
}

bool has_turkish_utf8(std::string_view s) noexcept {
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b0 == 0xC3u && (b1 == 0x87u || b1 == 0xA7u || b1 == 0x96u || b1 == 0xB6u ||
                             b1 == 0x9Cu || b1 == 0xBCu)) ||
            (b0 == 0xC4u && (b1 == 0x9Eu || b1 == 0x9Fu || b1 == 0xB0u || b1 == 0xB1u)) ||
            (b0 == 0xC5u && (b1 == 0x9Eu || b1 == 0x9Fu))) {
            return true;
        }
    }
    return false;
}

std::string build_safe_fts_query(std::string_view raw_query) {
    static const std::unordered_set<std::string> kFtsReserved = {
        "and", "or", "not", "near"
    };
    const DecomposedQuery dq = decompose_and_expand_query(raw_query);
    std::vector<std::string> terms;
    std::unordered_set<std::string> seen;

    auto add_term = [&](const std::string& t) {
        if (terms.size() >= 12) return;
        if (t.size() < 2 || is_stop_word(t) || kFtsReserved.count(t) > 0) return;
        bool valid = true;
        for (unsigned char c : t) {
            if (!std::isalnum(c)) {
                valid = false;
                break;
            }
        }
        if (!valid || !seen.insert(t).second) return;
        terms.push_back(t);
    };

    for (const auto& t : tokenize_folded(raw_query)) add_term(t);
    for (const auto& eq : dq.bilingual_equivalents) {
        for (const auto& t : tokenize_folded(eq)) add_term(t);
    }

    if (terms.empty()) return {};
    std::string fts;
    for (size_t i = 0; i < terms.size(); ++i) {
        if (i > 0) fts += " OR ";
        fts.push_back('"');
        fts += terms[i];
        fts.push_back('"');
        if (terms[i].size() >= 3) fts.push_back('*');
    }
    return fts;
}

std::string make_snippet(std::string_view body,
                         const std::vector<std::string>& query_tokens,
                         size_t max_chars = 260) {
    if (body.empty()) return {};
    std::string folded = fold_turkish_ascii(body);
    size_t hit_pos = std::string::npos;
    for (const auto& tok : query_tokens) {
        if (tok.size() < 2 || is_stop_word(tok)) continue;
        const size_t p = folded.find(tok);
        if (p != std::string::npos && (hit_pos == std::string::npos || p < hit_pos)) {
            hit_pos = p;
        }
    }
    size_t start = 0;
    if (hit_pos != std::string::npos && hit_pos > 60 && body.size() > max_chars) {
        // Approximate byte offset safely when UTF-8 lengths match closely.
        start = std::min(hit_pos - 60, body.size() - max_chars);
        while (start > 0 && (static_cast<unsigned char>(body[start]) & 0xC0u) == 0x80u) {
            --start;
        }
    }
    std::string out = trim_copy(truncate_utf8(body.substr(start), max_chars));
    for (char& c : out) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    return start > 0 ? ("..." + out) : out;
}

double jaccard_similarity(const std::vector<std::string>& a,
                          const std::vector<std::string>& b) {
    if (a.empty() || b.empty()) return 0.0;
    size_t inter = 0;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++inter;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    const size_t uni = a.size() + b.size() - inter;
    return uni == 0 ? 0.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

struct NumericClaim {
    std::string item_id;
    std::string raw_clause;
    std::string subject_key;
    std::vector<std::string> subject_tokens;
    double value = 0.0;
    std::string unit;
};

struct PolarityClaim {
    std::string item_id;
    std::string raw_clause;
    std::vector<std::string> topic_tokens;
    int polarity = 0; // +1 positive, -1 negative
    std::string marker;
};

std::vector<std::string> split_clauses(std::string_view text) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i <= text.size(); ++i) {
        const bool is_end = (i == text.size());
        const bool is_sep = !is_end && (text[i] == '\n' || text[i] == ';' ||
                                        text[i] == '!' || text[i] == '?' ||
                                        (text[i] == '.' &&
                                         (i + 1 == text.size() ||
                                          std::isspace(static_cast<unsigned char>(text[i + 1])))));
        if (is_end || is_sep) {
            std::string c = trim_copy(text.substr(start, i - start));
            if (!c.empty()) out.push_back(std::move(c));
            start = i + 1;
        }
    }
    return out;
}

std::string normalize_unit(std::string_view u) {
    std::string f = fold_turkish_ascii(u);
    if (f == "second" || f == "seconds" || f == "sec" || f == "s") return "s";
    if (f == "millisecond" || f == "milliseconds" || f == "msec" || f == "ms") return "ms";
    if (f == "meter" || f == "meters" || f == "m") return "m";
    if (f == "percent" || f == "pct" || f == "%") return "%";
    if (f == "byte" || f == "bytes" || f == "b") return "bytes";
    if (f == "kb" || f == "kib") return "kb";
    if (f == "mb" || f == "mib") return "mb";
    if (f == "gb" || f == "gib") return "gb";
    if (f == "hz") return "hz";
    if (f == "j" || f == "joule" || f == "joules") return "j";
    if (f == "w" || f == "watt" || f == "watts") return "w";
    if (f == "v" || f == "volt" || f == "volts") return "v";
    if (f == "a" || f == "amp" || f == "amps" || f == "ampere") return "a";
    if (f == "n" || f == "newton" || f == "newtons") return "n";
    return f;
}

bool is_known_unit(std::string_view raw) {
    static const std::unordered_set<std::string> kUnits = {
        "s", "sec", "second", "seconds", "ms", "msec", "millisecond", "milliseconds",
        "m", "meter", "meters", "cm", "mm", "km", "kg", "g", "hz", "khz", "mhz", "ghz",
        "b", "byte", "bytes", "kb", "kib", "mb", "mib", "gb", "gib",
        "j", "joule", "joules", "w", "watt", "watts", "v", "volt", "volts",
        "a", "amp", "amps", "ampere", "n", "newton", "newtons", "percent", "pct",
        "usd", "eur", "cycles", "ops", "fps", "tokens", "items", "users", "days", "hours"
    };
    return kUnits.count(fold_turkish_ascii(raw)) > 0;
}

std::vector<NumericClaim> extract_numeric_claims(const EvidenceItem& item) {
    std::vector<NumericClaim> claims;
    const std::string combined = item.title + ". " + item.text;
    for (const auto& clause : split_clauses(combined)) {
        const std::string low = fold_turkish_ascii(clause);
        static const std::array<const char*, 7> kOps = {
            " equals ", " equal to ", " is ", " are ", " was ", " were ", " costs "
        };
        size_t op_pos = std::string::npos;
        size_t op_len = 0;
        for (const char* op : kOps) {
            const size_t p = low.find(op);
            if (p != std::string::npos && (op_pos == std::string::npos || p < op_pos)) {
                op_pos = p;
                op_len = std::strlen(op);
            }
        }
        if (op_pos == std::string::npos) {
            const size_t eq = low.find('=');
            const size_t col = low.find(':');
            if (eq != std::string::npos) {
                op_pos = eq;
                op_len = 1;
            } else if (col != std::string::npos) {
                op_pos = col;
                op_len = 1;
            }
        }
        if (op_pos == std::string::npos) continue;

        const std::string lhs = low.substr(0, op_pos);
        std::string rhs = trim_copy(low.substr(op_pos + op_len));
        // Skip optional leading approximation words.
        for (const char* prefix : {"approximately ", "about ", "around ", "roughly ", "exactly "}) {
            const size_t plen = std::strlen(prefix);
            if (rhs.rfind(prefix, 0) == 0) {
                rhs = trim_copy(rhs.substr(plen));
                break;
            }
        }
        if (rhs.empty()) continue;

        char* endptr = nullptr;
        const double val = std::strtod(rhs.c_str(), &endptr);
        if (endptr == rhs.c_str() || !std::isfinite(val)) continue;

        std::string unit;
        std::string rest = trim_copy(endptr);
        if (!rest.empty()) {
            if (rest[0] == '%') {
                unit = "%";
            } else {
                std::string first_word;
                for (char c : rest) {
                    if (std::isalpha(static_cast<unsigned char>(c))) first_word.push_back(c);
                    else break;
                }
                if (is_known_unit(first_word)) unit = normalize_unit(first_word);
            }
        }

        std::vector<std::string> lhs_tokens = tokenize_folded(lhs);
        std::vector<std::string> subj;
        for (auto it = lhs_tokens.rbegin(); it != lhs_tokens.rend() && subj.size() < 4; ++it) {
            if (!is_stop_word(*it)) subj.push_back(*it);
        }
        std::reverse(subj.begin(), subj.end());
        if (subj.empty()) continue;

        NumericClaim nc;
        nc.item_id = item.id;
        nc.raw_clause = clause;
        nc.subject_tokens = subj;
        for (size_t i = 0; i < subj.size(); ++i) {
            if (i > 0) nc.subject_key.push_back(' ');
            nc.subject_key += subj[i];
        }
        nc.value = val;
        nc.unit = std::move(unit);
        claims.push_back(std::move(nc));
    }
    return claims;
}

std::vector<PolarityClaim> extract_polarity_claims(const EvidenceItem& item) {
    static const std::array<std::pair<const char*, int>, 22> kMarkers = {{
        {"does not support", -1},
        {"do not support", -1},
        {"not supported", -1},
        {"supports", +1},
        {"always", +1},
        {"never", -1},
        {"disables", -1},
        {"enables", +1},
        {"decreases", -1},
        {"increases", +1},
        {"unsafe", -1},
        {"invalid", -1},
        {"forbidden", -1},
        {"blocked", -1},
        {"optional", -1},
        {"required", +1},
        {"allowed", +1},
        {"false", -1},
        {"true", +1},
        {"cannot", -1},
        {"is not", -1},
        {"safe", +1},
    }};
    static const std::unordered_set<std::string> kPolarityNoise = {
        "does", "not", "do", "support", "supports", "supported", "always", "never",
        "disables", "enables", "decreases", "increases", "unsafe", "safe", "invalid",
        "valid", "forbidden", "allowed", "blocked", "optional", "required", "false",
        "true", "cannot", "can", "her", "zaman", "asla", "degil"
    };

    std::vector<PolarityClaim> out;
    const std::string combined = item.title + ". " + item.text;
    for (const auto& clause : split_clauses(combined)) {
        const std::string low = fold_turkish_ascii(clause);
        int pol = 0;
        std::string found_marker;
        for (const auto& [marker, p] : kMarkers) {
            const size_t pos = low.find(marker);
            if (pos != std::string::npos) {
                // Ensure word boundary for short tokens like "safe" vs "unsafe".
                const bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(low[pos - 1]));
                const size_t end = pos + std::strlen(marker);
                const bool right_ok = (end == low.size()) || !std::isalnum(static_cast<unsigned char>(low[end]));
                if (left_ok && right_ok) {
                    pol = p;
                    found_marker = marker;
                    break;
                }
            }
        }
        if (pol == 0) continue;

        std::vector<std::string> topic;
        std::unordered_set<std::string> seen;
        for (const auto& t : tokenize_folded(low)) {
            if (is_stop_word(t) || kPolarityNoise.count(t) > 0) continue;
            if (seen.insert(t).second) topic.push_back(t);
        }
        if (topic.empty()) continue;

        PolarityClaim pc;
        pc.item_id = item.id;
        pc.raw_clause = clause;
        pc.topic_tokens = std::move(topic);
        pc.polarity = pol;
        pc.marker = std::move(found_marker);
        out.push_back(std::move(pc));
    }
    return out;
}

size_t count_overlap(const std::vector<std::string>& a,
                     const std::vector<std::string>& b) {
    size_t hits = 0;
    for (const auto& ta : a) {
        if (std::find(b.begin(), b.end(), ta) != b.end()) ++hits;
    }
    return hits;
}

ConceptPackEntry make_entry(std::string id,
                            std::string domain,
                            std::string title,
                            std::string title_tr,
                            std::vector<std::string> prerequisites,
                            int difficulty,
                            std::string core_definition,
                            std::string math_formula,
                            std::string everyday_analogy,
                            std::string visual_diagram_spec,
                            std::vector<WorkedExample> examples,
                            std::vector<MisconceptionPattern> misconceptions,
                            std::vector<ExerciseTemplate> exercises,
                            std::vector<std::string> tags) {
    ConceptPackEntry e;
    e.id = std::move(id);
    e.domain = std::move(domain);
    e.title = std::move(title);
    e.title_tr = std::move(title_tr);
    e.prerequisites = std::move(prerequisites);
    e.difficulty = difficulty;
    e.core_definition = std::move(core_definition);
    e.math_formula = std::move(math_formula);
    e.everyday_analogy = std::move(everyday_analogy);
    e.visual_diagram_spec = std::move(visual_diagram_spec);
    e.validated_examples = std::move(examples);
    e.common_misconceptions = std::move(misconceptions);
    e.exercise_templates = std::move(exercises);
    e.version = "1.0.0";
    e.updated_unix_ts = kPackTimestamp;
    e.tags = std::move(tags);
    return e;
}

} // namespace

// ============================================================================
// 1. Epistemic Taxonomy
// ============================================================================
const char* knowledge_category_name(KnowledgeCategory c) noexcept {
    switch (c) {
        case KnowledgeCategory::FACTUAL:               return "FACTUAL";
        case KnowledgeCategory::PROCEDURAL:            return "PROCEDURAL";
        case KnowledgeCategory::REUSABLE_COMPONENT:    return "REUSABLE_COMPONENT";
        case KnowledgeCategory::PERSONAL_PREFERENCE:   return "PERSONAL_PREFERENCE";
        case KnowledgeCategory::PROJECT_SPECIFIC:      return "PROJECT_SPECIFIC";
        case KnowledgeCategory::HISTORICAL_EXPERIENCE: return "HISTORICAL_EXPERIENCE";
    }
    return "FACTUAL";
}

CategoryClassification classify_knowledge_category(std::string_view title,
                                                   std::string_view content,
                                                   std::string_view source_tag) {
    const std::string t = fold_turkish_ascii(title);
    const std::string c = fold_turkish_ascii(content);
    const std::string s = fold_turkish_ascii(source_tag);
    const std::string all = t + " " + c;

    std::array<double, 6> scores = {0.35, 0.20, 0.15, 0.10, 0.10, 0.10};

    auto bump = [&](KnowledgeCategory cat, double w, const std::vector<const char*>& cues,
                    std::string_view hay) {
        for (const char* cue : cues) {
            if (contains_substr(hay, cue)) {
                scores[static_cast<size_t>(cat)] += w;
            }
        }
    };

    // Source-tag priors
    bump(KnowledgeCategory::REUSABLE_COMPONENT, 1.4,
         {"component", "template", "snippet", "yuncomponents", "pattern"}, s);
    bump(KnowledgeCategory::HISTORICAL_EXPERIENCE, 1.3,
         {"history", "episode", "yuncontext", "log", "postmortem", "retro"}, s);
    bump(KnowledgeCategory::PERSONAL_PREFERENCE, 1.4,
         {"preference", "profile", "style", "persona", "user_pref"}, s);
    bump(KnowledgeCategory::PROJECT_SPECIFIC, 1.2,
         {"project", "repo", "yaver", "workspace", "architecture", "spec"}, s);
    bump(KnowledgeCategory::PROCEDURAL, 1.0,
         {"skill", "runbook", "guide", "howto", "tutorial", "workflow"}, s);

    // Content & title cues (EN + TR)
    bump(KnowledgeCategory::FACTUAL, 0.45,
         {"definition", "theorem", "law", "formula", "constant", "equation",
          "tanimi", "teorem", "formul", "denklem", "overview", "reference"}, all);
    bump(KnowledgeCategory::PROCEDURAL, 0.65,
         {"step ", "steps", "how to", "procedure", "algorithm", "workflow",
          "install", "configure", "run ", "build ", "adim", "nasil", "yontem",
          "first,", "then,", "finally,"}, all);
    bump(KnowledgeCategory::REUSABLE_COMPONENT, 0.70,
         {"template", "reusable", "component", "widget", "boilerplate", "helper",
          "interface", "api", "utility", "bilesen", "sablon", "fonksiyon", "class "}, all);
    bump(KnowledgeCategory::PERSONAL_PREFERENCE, 0.85,
         {"i prefer", "my preference", "favorite", "always use", "never use",
          "i like", "tercih", "benim stilim", "tone", "coding style", "dark mode"}, all);
    bump(KnowledgeCategory::PROJECT_SPECIFIC, 0.65,
         {"yaver", "this repo", "our codebase", "milestone", "src/", ".yvr", ".ylora",
          "in this project", "proje", "depo", "mimari", "sprint", "branch"}, all);
    bump(KnowledgeCategory::HISTORICAL_EXPERIENCE, 0.75,
         {"yesterday", "last week", "incident", "postmortem", "regression", "fixed",
          "previous attempt", "lesson learned", "bug fix", "root cause", "deneyim",
          "gecmis", "hata cozumu", "cozuldu"}, all);

    size_t best = 0;
    double sum = 0.0;
    for (size_t i = 0; i < scores.size(); ++i) {
        sum += scores[i];
        if (scores[i] > scores[best]) best = i;
    }

    double second = 0.0;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (i != best && scores[i] > second) second = scores[i];
    }

    CategoryClassification res;
    res.category = static_cast<KnowledgeCategory>(best);
    const double frac = sum > 0.0 ? scores[best] / sum : 0.25;
    const double margin = sum > 0.0 ? (scores[best] - second) / sum : 0.0;
    res.confidence = std::clamp(0.30 + 0.55 * frac + 0.35 * margin, 0.25, 0.99);
    res.rationale = std::string("matched ") + knowledge_category_name(res.category) +
                    " cues (share=" + std::to_string(static_cast<int>(frac * 100.0)) + "%)";
    return res;
}

// ============================================================================
// 2. Turkish-Aware Folding, Tokenization & Query Decomposition
// ============================================================================
std::string fold_turkish_ascii(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const unsigned char b0 = static_cast<unsigned char>(input[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(std::tolower(b0)));
            continue;
        }
        if (i + 1 < input.size()) {
            const unsigned char b1 = static_cast<unsigned char>(input[i + 1]);
            if (b0 == 0xC3u) {
                if (b1 == 0x87u || b1 == 0xA7u) { out.push_back('c'); ++i; continue; } // Ç ç
                if (b1 == 0x96u || b1 == 0xB6u) { out.push_back('o'); ++i; continue; } // Ö ö
                if (b1 == 0x9Cu || b1 == 0xBCu) { out.push_back('u'); ++i; continue; } // Ü ü
            } else if (b0 == 0xC4u) {
                if (b1 == 0x9Eu || b1 == 0x9Fu) { out.push_back('g'); ++i; continue; } // Ğ ğ
                if (b1 == 0xB0u || b1 == 0xB1u) { out.push_back('i'); ++i; continue; } // İ ı
            } else if (b0 == 0xC5u) {
                if (b1 == 0x9Eu || b1 == 0x9Fu) { out.push_back('s'); ++i; continue; } // Ş ş
            }
        }
        out.push_back(' ');
    }
    return out;
}

std::vector<std::string> tokenize_folded(std::string_view input) {
    const std::string folded = fold_turkish_ascii(input);
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : folded) {
        if (std::isalnum(c)) {
            cur.push_back(static_cast<char>(c));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(std::move(cur));
    return tokens;
}

DecomposedQuery decompose_and_expand_query(std::string_view query) {
    DecomposedQuery dq;
    dq.original = trim_copy(query);
    dq.has_turkish = has_turkish_utf8(query);

    const std::string folded_full = fold_turkish_ascii(query);

    // Split compound queries on structural & conjunction delimiters.
    std::vector<std::string> parts;
    parts.push_back(dq.original);

    auto split_on = [&](std::string_view delim) {
        std::vector<std::string> next;
        for (const auto& p : parts) {
            const std::string low = fold_turkish_ascii(p);
            // If folded length differs from raw (UTF-8 TR bytes), split on folded string.
            const std::string& ref = (low.size() == p.size()) ? p : low;
            size_t start = 0;
            size_t pos = low.find(delim);
            if (pos == std::string::npos) {
                next.push_back(p);
                continue;
            }
            while (pos != std::string::npos) {
                std::string piece = trim_copy(ref.substr(start, pos - start));
                if (piece.size() >= 2) next.push_back(std::move(piece));
                start = pos + delim.size();
                pos = low.find(delim, start);
            }
            std::string tail = trim_copy(ref.substr(start));
            if (tail.size() >= 2) next.push_back(std::move(tail));
        }
        parts.swap(next);
    };

    for (std::string_view d : {
             std::string_view(";"),
             std::string_view("\n"),
             std::string_view("?"),
             std::string_view(" versus "),
             std::string_view(" vs "),
             std::string_view(" and "),
             std::string_view(" then "),
             std::string_view(" also "),
             std::string_view(" veya "),
             std::string_view(" ayrica "),
             std::string_view(" karsilastir "),
             std::string_view(" ve "),
             std::string_view(", "),
         }) {
        split_on(d);
    }

    std::unordered_set<std::string> seen_sub;
    for (const auto& p : parts) {
        if (dq.sub_queries.size() >= 12) break;
        const std::string key = fold_turkish_ascii(p);
        if (key.size() >= 2 && seen_sub.insert(key).second) {
            dq.sub_queries.push_back(p);
        }
    }
    if (dq.sub_queries.empty() && !dq.original.empty()) {
        dq.sub_queries.push_back(dq.original);
    }

    std::unordered_set<std::string> seen_term;
    std::unordered_set<std::string> seen_eq;
    auto push_term = [&](const std::string& term) {
        if (term.size() >= 2 && !is_stop_word(term) && seen_term.insert(term).second) {
            dq.expanded_terms.push_back(term);
        }
    };
    auto push_eq = [&](const std::string& eq) {
        if (seen_eq.insert(eq).second) dq.bilingual_equivalents.push_back(eq);
        for (const auto& t : tokenize_folded(eq)) push_term(t);
    };

    for (const auto& t : tokenize_folded(query)) push_term(t);

    // Detect EN <-> TR equivalents (substring + morphological prefix for TR suffixes).
    for (const auto& pair : kBilingualPairs) {
        const bool en_hit = contains_substr(folded_full, pair.en);
        const bool tr_hit = contains_substr(folded_full, pair.tr);
        if (tr_hit) {
            dq.has_turkish = true;
            push_eq(pair.en);
        }
        if (en_hit) {
            push_eq(pair.tr);
        }
    }
    for (const auto& [k, syn] : kDomainSynonyms) {
        if (contains_substr(folded_full, k)) {
            for (const auto& t : tokenize_folded(syn)) push_term(t);
        }
    }

    return dq;
}

// ============================================================================
// 3. DomainKnowledgePackRegistry (27 curated concepts across 6 domains)
// ============================================================================
DomainKnowledgePackRegistry::DomainKnowledgePackRegistry() {
    load_builtin_packs();
    rebuild_index();
}

void DomainKnowledgePackRegistry::load_builtin_packs() {
    entries_.clear();
    entries_.reserve(27);

    // --- Domain 1: Mathematics (9 concepts) ---
    entries_.push_back(make_entry(
        "algebra.linear_equations", "Mathematics",
        "Linear Equations", "Dogrusal Denklemler",
        {}, 1,
        "A linear equation expresses an affine balance a*x + b = c where the unknown x appears only to the first power and has a unique solution x = (c - b)/a whenever a != 0.",
        "a*x + b = c  =>  x = (c - b) / a  (a != 0)",
        "A balanced seesaw: remove the same weight from both sides, then divide the remaining pile equally among x baskets.",
        "kind=line_plot; expr=a*x+b; mark=root",
        {{"Solve 4x + 3 = 15",
          {"Subtract 3 from both sides: 4x = 12.", "Divide both sides by 4: x = 3.", "Check: 4(3) + 3 = 15."},
          "(15 - 3) / 4", 3.0, ""}},
        {{"alg.lin.sign_flip", "Sign-flip error on transposition", "a*x + b = c -> x = (c + b)/a",
          "Added b instead of subtracting b when isolating the variable term.",
          "Apply the inverse operation symmetrically to both sides: subtract b from left and right.",
          "(15 + 3) / 4"},
         {"alg.lin.freshman_square", "Freshman's dream binomial expansion", "(x+y)^2 = x^2 + y^2",
          "Dropped the cross term 2*x*y when squaring a sum.",
          "Distribute both terms: (x+y)(x+y) = x^2 + 2*x*y + y^2.",
          "x^2 + y^2"}},
        {{1, "Solve {a}*x + {b} = {c} for x.", "({c} - {b}) / {a}", {{2, 7}, {1, 9}, {10, 40}}, "Isolate the x term first."},
         {2, "Solve {a}*x - {b} = {c} + x for x.", "({c} + {b}) / ({a} - 1)", {{3, 8}, {2, 10}, {4, 20}}, "Group x terms on the left."},
         {3, "Compute the x-intercept of y = {a}*x - {b}.", "{b} / {a}", {{2, 9}, {5, 25}}, "Set y = 0 and solve for x."},
         {4, "A taxi charges {b} base fee plus {a} per km; distance for fare {c}:", "({c} - {b}) / {a}", {{2, 6}, {5, 15}, {25, 85}}, "Subtract the fixed fee before dividing by rate."}},
        {"algebra", "linear", "equation", "solve", "intercept", "dogrusal", "denklem"}));

    entries_.push_back(make_entry(
        "algebra.quadratic_formula", "Mathematics",
        "Quadratic Formula", "Ikinci Derece Formul",
        {"algebra.linear_equations"}, 2,
        "A quadratic equation a*x^2 + b*x + c = 0 (a != 0) is solved by completing the square, yielding roots determined by the discriminant D = b^2 - 4ac.",
        "x = (-b +- sqrt(b^2 - 4*a*c)) / (2*a)",
        "Finding the exact two instants a tossed ball crosses a chosen height along its symmetric parabolic arc.",
        "kind=parabola; expr=a*x^2+b*x+c; mark=roots,vertex",
        {{"Find the larger root of x^2 - 5x + 6 = 0",
          {"Identify a=1, b=-5, c=6.", "Compute D = (-5)^2 - 4(1)(6) = 1.", "Larger root x = (5 + sqrt(1))/2 = 3."},
          "(-(-5) + sqrt((-5)^2 - 4*1*6)) / (2*1)", 3.0, ""}},
        {{"alg.quad.sign_b", "Missing negation on b", "x = (b + sqrt(D))/(2a)",
          "Forgot the leading minus sign in -b inside the quadratic formula.",
          "Remember the vertex axis sits at -b/(2a), so roots are symmetric around -b/(2a).",
          "(-5 + sqrt((-5)^2 - 4*1*6)) / (2*1)"},
         {"alg.quad.no_2a", "Dividing only by a instead of 2a", "x = (-b + sqrt(D))/a",
          "Dropped the factor of 2 in the denominator from completing the square.",
          "Verify by substituting the root back into a*x^2 + b*x + c.",
          "(-(-5) + sqrt((-5)^2 - 4*1*6)) / 1"}},
        {{1, "Evaluate the discriminant b^2 - 4*a*c for a={a}, b={b}, c={c}.", "{b}^2 - 4*{a}*{c}", {{1, 3}, {6, 12}, {1, 5}}, "Square b first, then subtract 4ac."},
         {2, "Find the axis of symmetry x = -b/(2a) for {a}*x^2 + {b}*x + {c}.", "-{b} / (2*{a})", {{1, 4}, {4, 16}, {1, 8}}, "Vertex x lies halfway between the roots."},
         {3, "Compute the larger root of x^2 - ({a}+{b})*x + {a}*{b} = 0.", "max({a}, {b})", {{1, 5}, {6, 12}}, "Factor as (x-a)(x-b)=0 or apply quadratic formula."},
         {4, "Height h(t) = -{a}*t^2 + {b}*t; positive landing time:", "{b} / {a}", {{1, 5}, {10, 40}}, "Set h(t)=0 and factor out t."}},
        {"algebra", "quadratic", "discriminant", "parabola", "roots", "kuadratik", "ikinci derece"}));

    entries_.push_back(make_entry(
        "calculus.derivatives", "Mathematics",
        "Derivatives & Differentiation", "Turev ve Turevleme",
        {"algebra.linear_equations"}, 2,
        "The derivative f'(x) = lim_{h->0} (f(x+h) - f(x))/h measures the instantaneous rate of change and tangent slope of f at x.",
        "d/dx [x^n] = n * x^(n-1)",
        "Your car's speedometer shows instantaneous velocity (derivative of odometer distance), not your trip average.",
        "kind=tangent_plot; expr=x^2; mark=slope",
        {{"Compute f'(2) for f(x) = x^3 + 4x",
          {"Differentiate term-by-term: f'(x) = 3x^2 + 4.", "Evaluate at x = 2: 3*(4) + 4 = 16."},
          "3 * 2^2 + 4", 16.0, ""}},
        {{"calc.deriv.power_offbyone", "Power rule exponent not decremented", "d/dx[x^n] = n*x^n",
          "Multiplied by n but forgot to reduce the exponent by 1.",
          "Check with x^2: slope of parabola rises linearly (2x), not quadratically (2x^2).",
          "3 * 2^3 + 4"},
         {"calc.deriv.const_nonzero", "Derivative of constant kept", "d/dx[c] = c",
          "Treated a constant term as having non-zero slope.",
          "A flat horizontal line y = c has zero rise everywhere, so its slope is 0.",
          "3 * 2^2 + 4 + 7"}},
        {{1, "Derivative of {a}*x^{b} evaluated at x=1.", "{a}*{b}", {{2, 8}, {2, 5}}, "Apply the power rule n*x^(n-1)."},
         {2, "Slope of f(x) = {a}*x^2 + {b}*x at x = {c}.", "2*{a}*{c} + {b}", {{1, 5}, {1, 8}, {1, 6}}, "Differentiate each term then plug in x."},
         {3, "Derivative of f(x) = x^3 + {a}*x at x = {b}.", "3*{b}^2 + {a}", {{1, 9}, {1, 5}}, "Compute 3*x^2 + a."},
         {4, "Position s(t) = {a}*t^2 + {b}*t; instantaneous velocity at t = {c}:", "2*{a}*{c} + {b}", {{1, 4}, {2, 10}, {1, 6}}, "Velocity is ds/dt."}},
        {"calculus", "derivative", "slope", "tangent", "rate", "turev", "turevleme"}));

    entries_.push_back(make_entry(
        "calculus.chain_rule", "Mathematics",
        "Chain Rule", "Zincir Kurali",
        {"calculus.derivatives"}, 3,
        "For a composite function h(x) = f(g(x)), the derivative multiplies the outer derivative evaluated at g(x) by the inner derivative g'(x).",
        "d/dx [f(g(x))] = f'(g(x)) * g'(x)",
        "Connected gears: if pedal turns gear A at rate g'(x) and gear A turns wheel at rate f'(g), the wheel turns at their product.",
        "kind=chain_composition; outer=f; inner=g; mark=product",
        {{"Compute h'(1) for h(x) = (3x + 2)^2",
          {"Let g(x)=3x+2, f(u)=u^2.", "f'(u)=2u and g'(x)=3.", "h'(x)=2(3x+2)*3; at x=1: 2*5*3 = 30."},
          "2 * 3 * (3*1 + 2)", 30.0, ""}},
        {{"calc.chain.missing_inner", "Missing inner derivative factor", "d/dx[f(g(x))] = f'(g(x))",
          "Differentiated only the outer layer and omitted g'(x).",
          "Always peel compositions from outside in, multiplying by each inner layer's derivative.",
          "2 * (3*1 + 2)"},
         {"calc.chain.replace_instead_mult", "Plugging g'(x) inside f'", "d/dx[f(g(x))] = f'(g'(x))",
          "Substituted g'(x) into f' instead of multiplying f'(g(x)) by g'(x).",
          "Keep g(x) intact inside f'(g(x)), then multiply outside by g'(x).",
          "2 * 3"}},
        {{1, "Derivative of ({a}*x + {b})^2 evaluated at x = 0.", "2*{a}*{b}", {{2, 6}, {1, 8}}, "Outer derivative 2u times inner derivative a."},
         {2, "Derivative of ({a}*x + {b})^2 evaluated at x = {c}.", "2*{a}*({a}*{c} + {b})", {{2, 5}, {1, 7}, {1, 4}}, "Multiply f'(ax+b) by a."},
         {3, "Derivative of ({a}*x^2 + 1)^2 evaluated at x = {b}.", "4*{a}*{b}*({a}*{b}^2 + 1)", {{1, 3}, {1, 4}}, "Inner derivative is 2*a*x."},
         {4, "Cost C(q)=q^2 and demand q(t)={a}*t+{b}; find dC/dt at t={c}:", "2*{a}*({a}*{c}+{b})", {{2, 5}, {1, 6}, {1, 4}}, "Apply dC/dt = (dC/dq)*(dq/dt)."}},
        {"calculus", "chain rule", "composite", "derivative", "zincir kurali", "turev"}));

    entries_.push_back(make_entry(
        "calculus.integrals", "Mathematics",
        "Definite Integrals", "Belirli Integraller",
        {"calculus.derivatives"}, 3,
        "The definite integral accumulates signed area under f(x) over [a, b], computed exactly via antiderivative F(b) - F(a) by the Fundamental Theorem of Calculus.",
        "int_a^b f(x) dx = F(b) - F(a),  F'(x) = f(x)",
        "Total distance traveled equals adding up speedometer readings over tiny time slices.",
        "kind=area_plot; expr=x^2+2; range=[0,3]",
        {{"Evaluate int_0^3 (x^2 + 2) dx",
          {"Find antiderivative F(x) = x^3/3 + 2x.", "F(3) = 9 + 6 = 15, F(0) = 0.", "Result = 15 - 0 = 15."},
          "3^3 / 3 + 2 * 3 - (0^3 / 3 + 2 * 0)", 15.0, ""}},
        {{"calc.int.diff_instead", "Differentiated instead of integrating", "int x^n dx = n*x^(n-1)",
          "Applied differentiation power rule instead of reversing it.",
          "Check your antiderivative by differentiating it back to recover the integrand.",
          "2 * 3"},
         {"calc.int.drop_lower_bound", "Ignored lower limit F(a)", "int_a^b f(x) dx = F(b)",
          "Evaluated only the upper bound F(b) and forgot to subtract F(a).",
          "Always compute F(upper) - F(lower) even when lower looks small.",
          "3^3 / 3 + 2 * 3"}},
        {{1, "Evaluate int_0^{b} {a} dx.", "{a}*{b}", {{2, 9}, {2, 8}}, "Area of a rectangle of height a and width b."},
         {2, "Evaluate int_0^{b} {a}*x dx.", "0.5*{a}*{b}^2", {{2, 8}, {2, 6}}, "Antiderivative of a*x is 0.5*a*x^2."},
         {3, "Evaluate int_{a}^{b} x^2 dx.", "({b}^3 - {a}^3) / 3", {{1, 2}, {3, 6}}, "Compute F(b) - F(a) with F(x)=x^3/3."},
         {4, "Flow rate r(t) = 2*t + {a} L/s; total liters from t=0 to t={b}:", "{b}^2 + {a}*{b}", {{1, 5}, {2, 6}}, "Integrate flow rate over [0, b]."}},
        {"calculus", "integral", "area", "antiderivative", "riemann", "integral"}));

    entries_.push_back(make_entry(
        "linalg.matrices_and_systems", "Mathematics",
        "Matrices & Linear Systems", "Matrisler ve Dogrusal Sistemler",
        {"algebra.linear_equations"}, 2,
        "A matrix A represents a linear transformation; solving A*x = b finds inputs mapped to b, and det(A) != 0 guarantees a unique inverse and solution.",
        "det([[a,b],[c,d]]) = a*d - b*c;  A*x = b => x = A^-1 * b",
        "A recipe scaling machine turning raw ingredient vectors into finished dish vectors.",
        "kind=matrix_grid; values=[[4,2],[1,3]]; mark=det",
        {{"Compute determinant of [[4, 2], [1, 3]]",
          {"Apply 2x2 determinant formula ad - bc.", "4*3 - 2*1 = 12 - 2 = 10."},
          "4*3 - 2*1", 10.0, ""}},
        {{"la.det.add_instead_sub", "Added diagonal products in determinant", "det = ad + bc",
          "Added bc instead of subtracting bc in the 2x2 determinant.",
          "Remember determinant tracks signed area: swapping columns flips its sign.",
          "4*3 + 2*1"}},
        {{1, "Compute det([[{a}, 0], [0, {b}]]).", "{a}*{b}", {{2, 8}, {2, 7}}, "Diagonal matrix determinant is product of diagonal entries."},
         {2, "Compute det([[{a}, {b}], [1, {c}]]).", "{a}*{c} - {b}", {{3, 8}, {1, 5}, {2, 7}}, "Apply a*d - b*c."},
         {3, "Solve x in 2x + y = {a}, x - y = {b}.", "({a} + {b}) / 3", {{5, 11}, {1, 7}}, "Add the two equations to eliminate y."},
         {4, "Compute trace(A) for [[{a}, {b}], [3, {c}]].", "{a} + {c}", {{2, 9}, {1, 6}, {2, 9}}, "Trace is the sum of diagonal elements."}},
        {"linear algebra", "matrix", "determinant", "system", "matris", "dogrusal sistem"}));

    entries_.push_back(make_entry(
        "linalg.eigenvalues", "Mathematics",
        "Eigenvalues & Eigenvectors", "Ozdegerler ve Ozvektorler",
        {"algebra.quadratic_formula", "linalg.matrices_and_systems"}, 4,
        "An eigenvector v != 0 keeps its direction under matrix A, scaled only by eigenvalue lambda: A*v = lambda*v, solving det(A - lambda*I) = 0.",
        "det(A - lambda*I) = 0  =>  lambda^2 - tr(A)*lambda + det(A) = 0",
        "Stretching a rubber sheet: most arrows twist, while eigenvector arrows stay on their own line and only stretch or shrink.",
        "kind=eigen_vectors; matrix=[[3,1],[1,3]]; lambdas=[2,4]",
        {{"Find the largest eigenvalue of [[3, 1], [1, 3]]",
          {"tr(A) = 6, det(A) = 8.", "Solve lambda^2 - 6*lambda + 8 = 0.", "Largest root is (6 + sqrt(36 - 32))/2 = 4."},
          "(3 + 3 + sqrt((3 - 3)^2 + 4*1*1)) / 2", 4.0, ""}},
        {{"la.eig.trace_only", "Equated eigenvalues to diagonal entries", "lambda = A_ii",
          "Ignored off-diagonal coupling when computing eigenvalues of a non-triangular matrix.",
          "Include off-diagonal entries via det(A - lambda*I) = 0.",
          "3"}},
        {{1, "Sum of eigenvalues of [[{a}, 2], [2, {b}]].", "{a} + {b}", {{2, 9}, {1, 8}}, "Sum of eigenvalues equals trace(A)."},
         {2, "Product of eigenvalues of [[{a}, 1], [1, {b}]].", "{a}*{b} - 1", {{3, 8}, {3, 8}}, "Product of eigenvalues equals det(A)."},
         {3, "Largest eigenvalue of symmetric [[{a}, {b}], [{b}, {a}]].", "{a} + {b}", {{3, 9}, {1, 4}}, "Symmetric matrix with equal diagonals has eigenvalues a+-b."},
         {4, "Spectral radius of [[{a}, 0], [0, -{b}]].", "max({a}, {b})", {{2, 7}, {4, 10}}, "Spectral radius is max(|lambda_i|)."}},
        {"linear algebra", "eigenvalue", "eigenvector", "spectral", "ozdeger", "ozvektor"}));

    entries_.push_back(make_entry(
        "prob.bayes_theorem", "Mathematics",
        "Bayes' Theorem", "Bayes Teoremi",
        {"algebra.linear_equations"}, 2,
        "Bayes' theorem updates prior belief P(A) into posterior P(A|B) using likelihood P(B|A) normalized by total evidence P(B).",
        "P(A|B) = (P(B|A) * P(A)) / (P(B|A)*P(A) + P(B|~A)*P(~A))",
        "A medical test with rare disease: even a 99% accurate test produces many false alarms when almost nobody has the disease.",
        "kind=bar_compare; labels=[Prior,Posterior]; values=[0.01,0.1667]",
        {{"Find P(disease|positive) with prior=0.01, sens=0.99, fpr=0.05",
          {"True positive mass = 0.99*0.01 = 0.0099.", "False positive mass = 0.05*0.99 = 0.0495.", "Posterior = 0.0099 / (0.0099 + 0.0495) = 0.166667."},
          "(0.99 * 0.01) / (0.99 * 0.01 + 0.05 * 0.99)", 1.0 / 6.0, ""}},
        {{"prob.bayes.swap_cond", "Confused P(A|B) with P(B|A)", "P(A|B) = P(B|A)",
          "Dropped the prior base rate P(A) and total evidence P(B) (base-rate fallacy).",
          "Multiply likelihood by prior, then divide by the sum of all ways evidence B can happen.",
          "0.99"}},
        {{1, "Total evidence P(B) for P(A)=0.2, P(B|A)=0.8, P(B|~A)={a}/10.", "0.2*0.8 + 0.8*({a}/10)", {{1, 5}}, "Use the law of total probability."},
         {2, "Posterior P(A|B) for prior=0.5, sens=0.8, fpr={a}/10.", "0.4 / (0.4 + 0.5*({a}/10))", {{1, 4}}, "Equal priors cancel nicely in Bayes' ratio."},
         {3, "Posterior P(A|B) with prior=0.1, sens=0.9, fpr={a}/10.", "0.09 / (0.09 + 0.9*({a}/10))", {{1, 3}}, "Denominator adds TP and FP branches."},
         {4, "Posterior odds multiplier (likelihood ratio) for sens=0.9, fpr={a}/20:", "0.9 / ({a}/20)", {{1, 6}}, "Likelihood ratio = P(B|A) / P(B|~A)."}},
        {"probability", "bayes", "posterior", "prior", "conditional", "olasilik", "kosullu"}));

    entries_.push_back(make_entry(
        "odes.first_order", "Mathematics",
        "First-Order ODEs", "Birinci Mertebe Diferansiyel Denklemler",
        {"calculus.derivatives", "calculus.integrals"}, 3,
        "A first-order ODE dy/dt = -k*y relates a quantity's rate of change directly to its current size, producing exponential decay/growth y(t) = y0 * exp(-k*t).",
        "dy/dt = -k*y  =>  y(t) = y0 * exp(-k*t)",
        "Warm coffee cooling toward room temperature: the hotter it is, the faster it loses heat each minute.",
        "kind=decay_plot; expr=10*exp(-0.5*t); range=[0,6]",
        {{"Evaluate y(2) for y' = -0.5y with y(0) = 10",
          {"Closed-form solution is y(t) = 10*exp(-0.5*t).", "At t=2: y(2) = 10*exp(-1) = 3.67879."},
          "10 * exp(-0.5 * 2)", 3.6787944117144233, ""}},
        {{"ode.linear_approx", "Assumed linear decay instead of exponential", "y(t) = y0 * (1 - k*t)",
          "Used a single Euler tangent step instead of exact exponential decay.",
          "Separate variables dy/y = -k dt and integrate to obtain the logarithm/exponential.",
          "10 * (1 - 0.5 * 2)"}},
        {{1, "Evaluate y(0) for dy/dt = -{a}*y with y(0) = {b}.", "{b}", {{1, 3}, {5, 20}}, "Initial condition gives the value at t=0."},
         {2, "Decay factor exp(-k*t) for k = 1, t = {a}.", "exp(-{a})", {{1, 3}}, "Evaluate e^(-k*t)."},
         {3, "Half-life ln(2)/k for decay rate k = {a}/10.", "ln(2) / ({a}/10)", {{1, 7}}, "Solve exp(-k*t) = 0.5."},
         {4, "Cooling gap T(t) = {a}*exp(-0.5*t) at t = 2:", "{a}*exp(-1)", {{10, 50}}, "Plug t=2 into the exponential law."}},
        {"ode", "differential", "exponential", "decay", "rk4", "diferansiyel denklem"}));

    // --- Domain 2: Physics (5 concepts) ---
    entries_.push_back(make_entry(
        "physics.kinematics", "Physics",
        "1D Kinematics", "Bir Boyutlu Kinematik",
        {"algebra.linear_equations", "calculus.derivatives"}, 1,
        "With constant acceleration a, velocity changes linearly and displacement grows quadratically in time: x(t) = x0 + v0*t + 0.5*a*t^2.",
        "v = v0 + a*t;  dx = v0*t + 0.5*a*t^2",
        "Pulling out of a green light: steady pedal pressure adds equal speed every second, so distance covered per second keeps growing.",
        "kind=motion_plot; expr=5*t+t^2; range=[0,6]",
        {{"Displacement for v0 = 5 m/s, a = 2 m/s^2, t = 4 s",
          {"Apply dx = v0*t + 0.5*a*t^2.", "5*4 + 0.5*2*16 = 20 + 16 = 36 m."},
          "5 * 4 + 0.5 * 2 * 4^2", 36.0, "m"}},
        {{"phys.kin.missing_half", "Dropped the 1/2 in displacement formula", "dx = v0*t + a*t^2",
          "Used peak acceleration times t^2 instead of average velocity gain 0.5*a*t^2.",
          "Remember area under a velocity triangle of height a*t and base t is 0.5*a*t^2.",
          "5 * 4 + 2 * 4^2"}},
        {{1, "Final speed v = v0 + a*t with v0={a}, a={b}, t={c}.", "{a} + {b}*{c}", {{1, 10}, {1, 5}, {2, 6}}, "Add velocity gain a*t to v0."},
         {2, "Displacement dx = v0*t + 0.5*a*t^2 with v0={a}, a=2, t={b}.", "{a}*{b} + {b}^2", {{2, 8}, {2, 6}}, "With a=2, 0.5*a simplifies to 1."},
         {3, "Stopping distance v0^2 / (2*a) for v0={a}, a={b}.", "{a}^2 / (2*{b})", {{6, 18}, {2, 6}}, "Use v^2 = v0^2 - 2*a*dx with v=0."},
         {4, "Drone climbs from rest at a={a} m/s^2 for t={b} s; altitude:", "0.5*{a}*{b}^2", {{2, 6}, {2, 5}}, "Initial velocity v0=0."}},
        {"physics", "kinematics", "velocity", "acceleration", "motion", "kinematik", "hiz", "ivme"}));

    entries_.push_back(make_entry(
        "physics.newtons_laws", "Physics",
        "Newton's Laws of Motion", "Newton Hareket Yasalari",
        {"physics.kinematics", "linalg.matrices_and_systems"}, 2,
        "Newton's second law states net vector force equals mass times acceleration (F_net = m*a), linking cause (force) directly to motion change.",
        "F_net = sum(F_i) = m * a",
        "Pushing an empty shopping cart versus a loaded one: the same push gives far less acceleration to the heavier cart.",
        "kind=force_vectors; F_app=25; F_fric=5; m=4",
        {{"Acceleration of a 4 kg block pushed with 25 N against 5 N friction",
          {"Net force F_net = 25 - 5 = 20 N.", "a = F_net / m = 20 / 4 = 5 m/s^2."},
          "(25 - 5) / 4", 5.0, "m/s^2"}},
        {{"phys.newton.ignore_fric", "Ignored opposing forces in F_net", "a = F_applied / m",
          "Divided only the applied force by mass instead of summing all forces with signs.",
          "Draw a free-body diagram and sum signed forces before dividing by mass.",
          "25 / 4"}},
        {{1, "Net force for push {a} N and opposing friction {b} N.", "{a} - {b}", {{15, 40}, {2, 12}}, "Subtract opposing force."},
         {2, "Acceleration a = ({a} - {b}) / {c}.", "({a} - {b}) / {c}", {{20, 50}, {2, 10}, {2, 6}}, "Use F_net / m."},
         {3, "Required force for m={a} kg, a={b} m/s^2 against friction {c} N.", "{a}*{b} + {c}", {{2, 8}, {2, 6}, {3, 12}}, "Applied force must overcome friction too."},
         {4, "Elevator apparent weight m*(g+a) with m={a}, g=10, a={b}:", "{a}*(10 + {b})", {{40, 80}, {1, 4}}, "Add upward acceleration to g."}},
        {"physics", "newton", "force", "mass", "friction", "kuvvet"}));

    entries_.push_back(make_entry(
        "physics.harmonic_oscillator", "Physics",
        "Simple Harmonic Oscillator", "Basit Harmonik Salinici",
        {"physics.newtons_laws", "odes.first_order"}, 3,
        "A restoring force F = -k*x produces sinusoidal oscillation at angular frequency omega = sqrt(k/m), conserving total mechanical energy when undamped.",
        "m*x'' + k*x = 0  =>  omega = sqrt(k / m),  T = 2*pi/omega",
        "A playground swing or guitar string: pull it farther from center and it snaps back harder, keeping a remarkably steady rhythm.",
        "kind=oscillator_wave; omega=5; amp=1",
        {{"Angular frequency for k = 100 N/m and m = 4 kg",
          {"Use omega = sqrt(k/m).", "sqrt(100 / 4) = sqrt(25) = 5 rad/s."},
          "sqrt(100 / 4)", 5.0, "rad/s"}},
        {{"phys.sho.no_sqrt", "Forgot square root in omega = sqrt(k/m)", "omega = k / m",
          "Computed omega^2 = k/m instead of taking its square root.",
          "Check units: (N/m)/kg = s^-2, so omega requires sqrt to yield s^-1.",
          "100 / 4"}},
        {{1, "Spring restoring force magnitude |F| = k*x for k={a}, x={b}.", "{a}*{b}", {{10, 50}, {1, 5}}, "Hooke's law magnitude."},
         {2, "Angular frequency omega = sqrt(k/m) for k={a}, m={b}.", "sqrt({a} / {b})", {{16, 100}, {1, 4}}, "Take the square root of k/m."},
         {3, "Stored spring energy 0.5*k*x^2 for k={a}, x={b}.", "0.5*{a}*{b}^2", {{10, 40}, {1, 5}}, "Elastic potential energy."},
         {4, "Period T = 2*pi*sqrt(m/k) for m={a}, k={b}:", "2*pi*sqrt({a}/{b})", {{1, 4}, {16, 64}}, "Remember period grows with sqrt(m)."}},
        {"physics", "harmonic", "oscillator", "spring", "frequency", "harmonik", "salinici"}));

    entries_.push_back(make_entry(
        "physics.energy_conservation", "Physics",
        "Conservation of Energy", "Enerji Korunumu",
        {"physics.newtons_laws", "calculus.integrals"}, 2,
        "In an isolated conservative system, kinetic energy 0.5*m*v^2 plus potential energy m*g*h remains constant across all transitions.",
        "E = K + U = 0.5*m*v^2 + m*g*h = const",
        "Water behind a dam swaps stored height energy for rushing speed energy as it drops through the turbine.",
        "kind=bar_compare; labels=[Kinetic,Potential]; values=[36,0]",
        {{"Kinetic energy of a 2 kg mass moving at 6 m/s",
          {"Apply K = 0.5*m*v^2.", "0.5 * 2 * 36 = 36 J."},
          "0.5 * 2 * 6^2", 36.0, "J"}},
        {{"phys.energy.no_square", "Forgot to square velocity in kinetic energy", "K = 0.5*m*v",
          "Used momentum-like scaling instead of quadratic speed dependence.",
          "Doubling speed quadruples kinetic energy and stopping distance.",
          "0.5 * 2 * 6"}},
        {{1, "Gravitational potential energy m*g*h with m={a}, g=10, h={b}.", "{a}*10*{b}", {{1, 8}, {2, 12}}, "Multiply mass, g, and height."},
         {2, "Kinetic energy 0.5*m*v^2 with m={a}, v={b}.", "0.5*{a}*{b}^2", {{2, 8}, {2, 10}}, "Square velocity first."},
         {3, "Speed v = sqrt(2*g*h) dropping from h={a} (g=10).", "sqrt(20*{a})", {{5, 25}}, "Equate m*g*h = 0.5*m*v^2."},
         {4, "Work W = F*d for push {a} N over {b} m:", "{a}*{b}", {{5, 25}, {2, 10}}, "Work transfers energy."}},
        {"physics", "energy", "kinetic", "potential", "conservation", "enerji", "korunum"}));

    entries_.push_back(make_entry(
        "physics.ohms_and_circuits", "Physics",
        "Ohm's Law & Circuits", "Ohm Yasasi ve Devreler",
        {"algebra.linear_equations", "linalg.matrices_and_systems"}, 1,
        "Ohm's law links voltage V, current I, and resistance R via V = I*R; series resistances add directly while parallel resistances combine via reciprocals.",
        "V = I * R;  R_series = R1 + R2;  1/R_par = 1/R1 + 1/R2",
        "Water flowing through pipes: voltage is pump pressure, current is flow rate, and resistance is pipe narrowness.",
        "kind=bar_compare; labels=[R1,R2,Total]; values=[4,2,6]",
        {{"Current for 12 V across 4 ohm and 2 ohm resistors in series",
          {"Series total R = 4 + 2 = 6 ohm.", "Current I = V / R = 12 / 6 = 2 A."},
          "12 / (4 + 2)", 2.0, "A"}},
        {{"phys.ohm.add_parallel", "Added parallel resistors directly", "R_par = R1 + R2",
          "Treated parallel branches as series, ignoring extra current paths.",
          "Parallel resistance is always smaller than the smallest branch: (R1*R2)/(R1+R2).",
          "12 / (4*2/(4+2))"}},
        {{1, "Voltage V = I*R for I={a} A, R={b} ohm.", "{a}*{b}", {{1, 6}, {2, 12}}, "Apply Ohm's law directly."},
         {2, "Series current V/(R1+R2) for V={a}, R1={b}, R2={c}.", "{a}/({b}+{c})", {{12, 48}, {2, 8}, {2, 8}}, "Add series resistors first."},
         {3, "Parallel equivalent (R1*R2)/(R1+R2) for R1={a}, R2={b}.", "({a}*{b})/({a}+{b})", {{4, 12}, {4, 12}}, "Product over sum for two parallel resistors."},
         {4, "Power dissipated P = V^2/R for V={a} V, R={b} ohm:", "{a}^2 / {b}", {{5, 20}, {2, 10}}, "Combine P=V*I with I=V/R."}},
        {"physics", "ohm", "circuit", "voltage", "current", "resistance", "devre", "direnc"}));

    // --- Domain 3: CS & Algorithms (5 concepts) ---
    entries_.push_back(make_entry(
        "cs.big_o_complexity", "CS & Algorithms",
        "Big-O Asymptotic Complexity", "Buyuk-O Asimptotik Karmasiklik",
        {"algebra.linear_equations"}, 1,
        "Big-O classifies how runtime or memory scales with input size n as n grows large, retaining only the dominant growth term and dropping constant factors.",
        "T(n) = O(g(n))  iff  exists c,n0: T(n) <= c*g(n) for n >= n0",
        "Compare moving houses by bike vs truck: the truck costs more setup per trip, yet dominates as the pile of boxes explodes.",
        "kind=complexity_curves; n=1024; ops=10240",
        {{"Operation count of n*log2(n) for n = 1024",
          {"log2(1024) = 10.", "Multiply: 1024 * 10 = 10240 ops."},
          "1024 * 10", 10240.0, "ops"}},
        {{"cs.bigo.keep_lower", "Kept dominated lower-order term", "O(n^2 + 100*n) = O(n^2 + 100*n)",
          "Failed to drop lower-order terms and constant multipliers in asymptotic notation.",
          "Divide every term by the fastest-growing term as n -> infinity; only the dominant term stays.",
          "1024 * 10 + 1024"}},
        {{1, "Linear scan work {a}*n for n={b}.", "{a}*{b}", {{2, 5}, {100, 500}}, "Multiply constant factor by n."},
         {2, "Quadratic pair count n*(n-1)/2 for n={a}.", "{a}*({a}-1)/2", {{10, 50}}, "Every unordered pair is checked once."},
         {3, "Binary search steps ceil(log2(n)) for n=2^{a}.", "{a}", {{6, 16}}, "Halving n each step takes log2(n) steps."},
         {4, "Speedup ratio n^2 / (n*log2(n)) for n=2^{a}:", "2^{a} / {a}", {{4, 10}}, "Cancel one factor of n."}},
        {"cs", "algorithms", "big o", "complexity", "asymptotic", "karmasiklik"}));

    entries_.push_back(make_entry(
        "cs.graph_bfs_dfs", "CS & Algorithms",
        "Graph Traversal (BFS & DFS)", "Graf Gezintisi (BFS ve DFS)",
        {"cs.big_o_complexity"}, 2,
        "BFS explores vertices layer-by-layer with a queue (finding shortest unweighted paths), while DFS dives deep with a stack/recursion; both run in O(|V| + |E|).",
        "T_traversal(V, E) = O(|V| + |E|)",
        "Ripples in a pond (BFS) versus walking every corridor of a maze to its dead end before backtracking (DFS).",
        "kind=bar_compare; labels=[Vertices,Edges,Total]; values=[120,380,500]",
        {{"Total vertex+edge inspections for |V|=120, |E|=380",
          {"Each vertex is enqueued once: 120.", "Each directed edge is relaxed once: 380.", "Sum = 500 inspections."},
          "120 + 380", 500.0, "visits"}},
        {{"cs.graph.dfs_shortest", "Assumed DFS yields shortest unweighted paths", "DFS => shortest path",
          "DFS follows the first branch deep and can visit a longer detour before a shorter path.",
          "Use BFS for unweighted shortest paths because queue order expands by hop distance.",
          "120 * 380"}},
        {{1, "Adjacency-list BFS visit count |V| + |E| for |V|={a}, |E|={b}.", "{a}+{b}", {{20, 100}, {40, 300}}, "Sum vertices and edges."},
         {2, "Adjacency-matrix BFS scan cost |V|^2 for |V|={a}.", "{a}^2", {{10, 40}}, "Matrix checks every row entry."},
         {3, "Max edges in simple undirected graph on |V|={a} nodes.", "{a}*({a}-1)/2", {{5, 20}}, "Every pair can have one edge."},
         {4, "Tree edge count for |V|={a} connected acyclic vertices:", "{a}-1", {{10, 100}}, "Trees always satisfy |E| = |V| - 1."}},
        {"cs", "graph", "bfs", "dfs", "queue", "stack", "graf"}));

    entries_.push_back(make_entry(
        "cs.dijkstra_astar", "CS & Algorithms",
        "Dijkstra & A* Shortest Path", "Dijkstra ve A* En Kisa Yol",
        {"cs.graph_bfs_dfs"}, 3,
        "Dijkstra greedily settles the closest vertex for non-negative edge weights in O((|V|+|E|) log |V|); A* focuses the frontier with an admissible heuristic f = g + h.",
        "f(n) = g(n) + h(n),  0 <= h(n) <= h*(n)",
        "GPS navigation combining driven miles so far (g) with straight-line distance to the destination (h).",
        "kind=bar_compare; labels=[e1,e2,e3,Total]; values=[4,3,2,9]",
        {{"Shortest path cost across segments 4, 3, 2",
          {"Relax edges sequentially: 0 -> 4 -> 7 -> 9.", "Total optimal path cost = 9."},
          "4 + 3 + 2", 9.0, "cost"}},
        {{"cs.astar.inadmissible", "Overestimating heuristic breaks optimality", "h(n) > h*(n)",
          "An inadmissible heuristic can prune the truly optimal path from the priority queue.",
          "Keep h(n) <= true remaining cost (e.g., Euclidean distance) to preserve optimality.",
          "4 + 3 + 2 + 10"}},
        {{1, "Total priority f = g + h for g={a}, h={b}.", "{a}+{b}", {{5, 30}, {2, 20}}, "Sum path cost and heuristic."},
         {2, "3-edge path cost {a} + {b} + {c}.", "{a}+{b}+{c}", {{1, 9}, {1, 9}, {1, 9}}, "Accumulate non-negative edge weights."},
         {3, "Euclidean heuristic from (0,0) to ({a},{b}).", "sqrt({a}^2 + {b}^2)", {{3, 6}, {4, 8}}, "Straight-line distance is admissible."},
         {4, "Manhattan heuristic from (0,0) to ({a},{b}) on 4-way grid:", "{a}+{b}", {{3, 12}, {2, 10}}, "Use |dx| + |dy| for 4-neighbor grids."}},
        {"cs", "dijkstra", "astar", "shortest path", "heuristic", "en kisa yol"}));

    entries_.push_back(make_entry(
        "cs.dynamic_programming", "CS & Algorithms",
        "Dynamic Programming", "Dinamik Programlama",
        {"cs.big_o_complexity"}, 3,
        "Dynamic programming solves problems exhibiting optimal substructure and overlapping subproblems by memoizing or tabulating each state exactly once.",
        "dp[i][w] = max(dp[i-1][w], v_i + dp[i-1][w - w_i])",
        "Keeping a sticky note of totals you already added instead of recounting the whole jar of coins every time.",
        "kind=bar_compare; labels=[Items,Capacity,States]; values=[10,50,500]",
        {{"0/1 knapsack DP table states for N=10, W=50",
          {"Table has N rows and W capacity states.", "10 * 50 = 500 states."},
          "10 * 50", 500.0, "states"}},
        {{"cs.dp.greedy_fail", "Used greedy ratio for 0/1 knapsack", "sort by value/weight",
          "Greedy fails when items cannot be split fractionally.",
          "Tabulate subproblem capacities so combinations are compared globally.",
          "2^10"}},
        {{1, "Grid DP states for {a} rows by {b} cols.", "{a}*{b}", {{4, 12}, {4, 12}}, "Multiply dimensions."},
         {2, "Interval DP subproblems n*(n+1)/2 for n={a}.", "{a}*({a}+1)/2", {{6, 16}}, "Only pairs i <= j exist."},
         {3, "Edit distance table entries for lengths {a} and {b}.", "({a}+1)*({b}+1)", {{4, 10}, {4, 10}}, "Include empty-prefix row and column."},
         {4, "Knapsack states N*W for N={a}, W={b}:", "{a}*{b}", {{5, 15}, {10, 40}}, "One cell per (item prefix, remaining weight)."}},
        {"cs", "dynamic programming", "dp", "memoization", "knapsack", "dinamik programlama"}));

    entries_.push_back(make_entry(
        "cs.memory_hierarchy", "CS & Algorithms",
        "Memory Hierarchy & Cache", "Bellek Hiyerarsisi ve Onbellek",
        {"cs.big_o_complexity"}, 2,
        "Fast small SRAM caches sit near CPU cores above large slow DRAM; spatial and temporal locality govern Average Memory Access Time (AMAT).",
        "AMAT = t_hit + (1 - hit_rate) * t_miss",
        "A carpenter's tool belt (L1 cache), workbench (L2/L3), and garage shelf (RAM): reaching into the belt beats walking to the garage.",
        "kind=bar_compare; labels=[HitCost,MissPenalty,AMAT]; values=[1,4,4.95]",
        {{"AMAT for hit_rate=0.95, t_hit=1 cycle, t_miss=80 cycles",
          {"Miss rate = 1 - 0.95 = 0.05.", "Weighted hit = 0.95 * 1 = 0.95 cycles; weighted miss = 0.05 * 80 = 4.0 cycles.", "AMAT = 0.95 + 4.0 = 4.95 cycles."},
          "0.95 * 1 + 0.05 * 80", 4.95, "cycles"}},
        {{"cs.mem.miss_only", "Ignored hit latency in AMAT", "AMAT = miss_rate * t_miss",
          "Omitted base hit time paid on every access.",
          "Include hit time weighted by hit rate (or paid unconditionally before miss check).",
          "0.05 * 80"}},
        {{1, "Miss rate 1 - h/100 for hit percent h={a}.", "1 - {a}/100", {{80, 98}}, "Convert percent to fraction."},
         {2, "Total bytes for {a} cache lines of 64 bytes.", "{a}*64", {{4, 32}}, "Standard x86 cache line is 64 bytes."},
         {3, "AMAT = 1 + (1 - 0.9)*{a} for miss penalty {a} cycles.", "1 + 0.1*{a}", {{20, 120}}, "Multiply miss rate by miss penalty."},
         {4, "Bandwidth in GB/s for {a} bytes in 1 ns:", "{a}", {{8, 64}}, "1 byte/ns equals 1 GB/s."}},
        {"cs", "memory", "cache", "locality", "amat", "bellek", "onbellek"}));

    // --- Domain 4: Systems & C++20 (3 concepts) ---
    entries_.push_back(make_entry(
        "cpp.raii_ownership", "Systems & C++20",
        "RAII & Smart Ownership", "RAII ve Akilli Sahiplik",
        {"cs.memory_hierarchy"}, 2,
        "RAII binds resource lifetime (heap memory, file descriptors, SQLite handles) to object scope so destructors release resources deterministically on every exit path.",
        "acquire() in ctor  <=>  release() in ~dtor (noexcept)",
        "A hotel keycard that automatically unlocks only while you hold it and checks out cleanly when you leave the room.",
        "kind=bar_compare; labels=[Handles,BytesEach,Total]; values=[4,8,32]",
        {{"Size of 4 unique_ptr handles on 64-bit Linux",
          {"Each default-deleter unique_ptr stores a single 8-byte pointer.", "4 * 8 = 32 bytes."},
          "4 * 8", 32.0, "bytes"}},
        {{"cpp.raii.shared_overhead", "Defaulted to shared_ptr everywhere", "shared_ptr = zero cost",
          "Atomic reference counting adds control-block allocation and cache contention.",
          "Default to unique_ptr / value ownership; use shared_ptr only for truly shared lifetimes.",
          "4 * 16"}},
        {{1, "Total bytes for {a} unique_ptr<int> on 64-bit.", "{a}*8", {{2, 16}}, "Zero-overhead single pointer size."},
         {2, "Total bytes for {a} shared_ptr handles (pointer + ctrl ptr).", "{a}*16", {{2, 16}}, "Each shared_ptr is two pointers wide."},
         {3, "Bytes held by std::vector<double> of {a} elements.", "{a}*8", {{4, 64}}, "double is 8 bytes."},
         {4, "Remaining leaks after {a} RAII scopes exit normally:", "0", {{1, 10}}, "Deterministic destructors close every handle."}},
        {"cpp", "raii", "ownership", "unique_ptr", "smart pointer", "sahiplik"}));

    entries_.push_back(make_entry(
        "cpp.simd_avx2", "Systems & C++20",
        "SIMD AVX2 Vectorization", "SIMD AVX2 Vektorlestirme",
        {"cs.memory_hierarchy", "linalg.matrices_and_systems"}, 4,
        "AVX2 processes 256-bit YMM registers in parallel, executing 8 FP32 or 4 FP64 operations per instruction when data is contiguous and free of loop-carried hazards.",
        "lanes_fp32 = 256 / 32 = 8;  speedup <= lanes * ipc_gain",
        "An eight-lane highway moving eight cars side-by-side at once instead of one single-file country road.",
        "kind=bar_compare; labels=[Scalar,SSE,AVX2]; values=[1,4,8]",
        {{"FP32 lanes in a single 256-bit AVX2 register",
          {"Each FP32 element occupies 32 bits.", "256 / 32 = 8 parallel lanes."},
          "256 / 32", 8.0, "lanes"}},
        {{"cpp.simd.ignore_tail", "Ignored scalar tail elements", "iters = n / 8",
          "Dropped the final n % 8 elements when n is not divisible by SIMD width.",
          "Always handle the scalar remainder loop after the vectorized bulk loop.",
          "256 / 64"}},
        {{1, "FP32 elements per 256-bit register * {a} unrolled registers.", "{a}*8", {{1, 4}}, "Each AVX2 YMM holds 8 floats."},
         {2, "FP64 elements per 256-bit register * {a} registers.", "{a}*4", {{1, 4}}, "Each AVX2 YMM holds 4 doubles."},
         {3, "Tail elements left for n={a} with AVX2 FP32 width 8.", "{a} - floor({a}/8)*8", {{10, 45}}, "Compute n mod 8."},
         {4, "Vector iterations for n={a} floats processed 8 per cycle:", "floor({a}/8)", {{16, 128}}, "Bulk loop runs n/8 times."}},
        {"cpp", "simd", "avx2", "fma", "vectorization", "vektor"}));

    entries_.push_back(make_entry(
        "cpp.sqlite_wal", "Systems & C++20",
        "SQLite WAL & Read-Only Safety", "SQLite WAL ve Salt-Okunur Guvenlik",
        {"cs.memory_hierarchy", "cpp.raii_ownership"}, 3,
        "SQLite Write-Ahead Logging appends changes sequentially to a -wal file so readers never block writers; read-only clients open with ?mode=ro and PRAGMA query_only=ON.",
        "wal_bytes = pages * page_size",
        "Appending new journal entries on a separate sticky pad while keeping the original bound book untouched for readers.",
        "kind=bar_compare; labels=[PageKB,Pages,TotalKB]; values=[4,128,512]",
        {{"Size of 128 SQLite pages at 4096 bytes each",
          {"Multiply page count by page size.", "128 * 4096 = 524288 bytes (512 KiB)."},
          "4096 * 128", 524288.0, "bytes"}},
        {{"cpp.sqlite.string_concat", "Interpolated raw input into SQL/FTS5", "MATCH '" + std::string("query") + "'",
          "Unparameterized queries risk SQL injection or FTS5 syntax errors on punctuation.",
          "Always bind parameters with sqlite3_bind_text and sanitize FTS5 tokens.",
          "4096 * 64"}},
        {{1, "Bytes in {a} pages of 4096 bytes.", "{a}*4096", {{4, 64}}, "Standard SQLite page size is 4 KiB."},
         {2, "Pages needed for {a} KiB using 4 KiB pages.", "{a}/4", {{16, 128}}, "Divide KiB by 4."},
         {3, "WAL checkpoint frame bytes (4096+24)*{a}.", "4120*{a}", {{5, 30}}, "Each frame carries a 24-byte header."},
         {4, "Writers allowed concurrently with readers in WAL mode:", "1", {{1, 5}}, "WAL allows 1 writer + many readers."}},
        {"cpp", "sqlite", "wal", "fts5", "readonly", "database"}));

    // --- Domain 5: ML & Adaptive Control (3 concepts) ---
    entries_.push_back(make_entry(
        "ml.linucb_bandits", "ML & Adaptive Control",
        "LinUCB Contextual Bandits", "LinUCB Baglamsal Haydutlar",
        {"linalg.matrices_and_systems", "prob.bayes_theorem"}, 4,
        "LinUCB selects the action maximizing predicted linear reward plus an upper confidence exploration bonus proportional to estimation uncertainty sqrt(x^T A^-1 x).",
        "score(a) = x^T * theta_a + alpha * sqrt(x^T * A_a^-1 * x)",
        "Choosing a restaurant using both your average rating (exploitation) and extra curiosity bonus for new places (exploration).",
        "kind=bar_compare; labels=[Mean,Bonus,UCB]; values=[0.65,0.30,0.95]",
        {{"UCB score for mean=0.65, alpha=0.5, variance=0.36",
          {"Uncertainty std = sqrt(0.36) = 0.6.", "Bonus = 0.5 * 0.6 = 0.30.", "UCB = 0.65 + 0.30 = 0.95."},
          "0.65 + 0.5 * sqrt(0.36)", 0.95, "score"}},
        {{"ml.ucb.greedy_only", "Ignored exploration bonus (alpha=0)", "score = x^T * theta",
          "Pure greed gets permanently trapped on early noisy estimates.",
          "Keep alpha > 0 so uncertain arms get sampled until variance shrinks.",
          "0.65"}},
        {{1, "UCB score with mean 0.5, alpha=1, var=0.{a} (use {a}/100).", "0.5 + sqrt({a}/100)", {{4, 36}}, "Take sqrt of variance."},
         {2, "UCB bonus alpha * sqrt(var) for alpha={a}/10, var=0.25.", "({a}/10)*0.5", {{2, 12}}, "sqrt(0.25) = 0.5."},
         {3, "Ridge diagonal matrix entries count for d={a} features.", "{a}^2", {{4, 16}}, "A is a d x d matrix."},
         {4, "Total UCB for mean={a}/10, alpha=0.5, std=0.4:", "{a}/10 + 0.2", {{3, 8}}, "Add mean + alpha*std."}},
        {"ml", "linucb", "bandit", "exploration", "ucb", "haydut"}));

    entries_.push_back(make_entry(
        "ml.calibration_ece_brier", "ML & Adaptive Control",
        "Calibration (ECE & Brier Score)", "Kalibrasyon (ECE ve Brier Skoru)",
        {"prob.bayes_theorem"}, 3,
        "Brier score measures mean squared error between predicted probability p and outcome y in {0,1}; Expected Calibration Error (ECE) averages bin-level |acc - conf|.",
        "Brier = (1/N) * sum((p_i - y_i)^2);  ECE = sum((n_b/N)*|acc_b - conf_b|)",
        "A weather forecaster who says '70% chance of rain' is calibrated if it actually rains on 7 out of 10 such days.",
        "kind=bar_compare; labels=[Bin1Err,Bin2Err,Brier]; values=[0.01,0.04,0.025]",
        {{"Brier score for (p=0.9, y=1) and (p=0.2, y=0)",
          {"(0.9 - 1)^2 = 0.01.", "(0.2 - 0)^2 = 0.04.", "Mean = 0.5*(0.01 + 0.04) = 0.025."},
          "(0.9 - 1)^2 * 0.5 + (0.2 - 0)^2 * 0.5", 0.025, ""}},
        {{"ml.cal.accuracy_eq_cal", "Equated high accuracy with calibration", "acc=0.95 => ECE=0",
          "Overconfident models can be accurate yet wildly miscalibrated on errors.",
          "Measure ECE/Brier separately from accuracy before trusting confidence thresholds.",
          "0.9 - 0.2"}},
        {{1, "Single-sample Brier error (p - 1)^2 for p={a}/10.", "({a}/10 - 1)^2", {{5, 9}}, "Square difference from outcome 1."},
         {2, "Bin gap |acc - conf| for acc={a}/10, conf=0.9.", "abs({a}/10 - 0.9)", {{5, 9}}, "Calibration error uses absolute gap."},
         {3, "Weighted bin ECE contribution (w=0.4) for gap={a}/20.", "0.4*({a}/20)", {{1, 6}}, "Weight gap by bin fraction."},
         {4, "Coin-flip baseline Brier score for p=0.5:", "0.25", {{1, 4}}, "(0.5 - 0)^2 = (0.5 - 1)^2 = 0.25."}},
        {"ml", "calibration", "ece", "brier", "confidence", "kalibrasyon"}));

    entries_.push_back(make_entry(
        "ml.hybrid_search_rrf", "ML & Adaptive Control",
        "Hybrid Search & RRF", "Hibrit Arama ve RRF",
        {"cs.big_o_complexity", "prob.bayes_theorem"}, 3,
        "Reciprocal Rank Fusion (RRF) merges heterogeneous ranked lists (e.g., BM25 + dense vectors) using rank positions 1/(k + r), making it immune to raw score scale mismatch.",
        "RRF(d) = sum_m  1 / (k + rank_m(d)),  typically k = 60",
        "Combining two judges who grade on different scales by averaging their rank placements rather than raw points.",
        "kind=bar_compare; labels=[Rank1,Rank3,RRF]; values=[0.0164,0.0159,0.0323]",
        {{"RRF score for rank 1 in list A and rank 3 in list B (k=60)",
          {"List A: 1/(60+1) = 0.016393.", "List B: 1/(60+3) = 0.015873.", "Sum = 0.032266."},
          "1 / (60 + 1) + 1 / (60 + 3)", 1.0 / 61.0 + 1.0 / 63.0, ""}},
        {{"ml.rrf.raw_sum", "Summed unnormalized BM25 + cosine scores", "score = bm25 + cosine",
          "Unbounded BM25 scores overwhelm bounded [0,1] cosine similarity.",
          "Fuse by rank with RRF or normalize each score distribution before linear blending.",
          "1 / 1 + 1 / 3"}},
        {{1, "Single-list RRF term 1/(60 + r) for rank r={a}.", "1 / (60 + {a})", {{1, 10}}, "Add constant k=60 to rank."},
         {2, "Two-list RRF for equal rank r={a} in both lists.", "2 / (60 + {a})", {{1, 8}}, "Double single contribution."},
         {3, "RRF with k=10 for rank 1 + rank {a}.", "1/11 + 1/(10+{a})", {{1, 5}}, "Lower k emphasizes top ranks more."},
         {4, "Rank gap penalty ratio (60+1)/(60+{a}):", "61 / (60 + {a})", {{2, 20}}, "Compare rank r to rank 1."}},
        {"ml", "hybrid search", "rrf", "bm25", "retrieval", "arama"}));

    // --- Domain 6: Visual & Game Craft (2 concepts) ---
    entries_.push_back(make_entry(
        "visual.oklch_wcag_contrast", "Visual & Game Craft",
        "OKLCH & WCAG Contrast", "OKLCH ve WCAG Kontrast",
        {"algebra.linear_equations", "calculus.derivatives"}, 2,
        "WCAG contrast ratio (L_light + 0.05)/(L_dark + 0.05) ensures readable text (>=4.5:1 AA, >=7:1 AAA); OKLCH tunes lightness perceptually without shifting hue.",
        "CR = (L1 + 0.05) / (L2 + 0.05),  L1 >= L2",
        "Dark ink on crisp paper maximizes contrast (21:1), while light gray on white washes out and strains the eye.",
        "kind=bar_compare; labels=[AA,AAA,Max]; values=[4.5,7.0,21.0]",
        {{"Maximum WCAG contrast ratio (pure white L=1 vs black L=0)",
          {"Apply CR = (1.0 + 0.05) / (0.0 + 0.05).", "1.05 / 0.05 = 21.0:1."},
          "(1.0 + 0.05) / (0.0 + 0.05)", 21.0, ":1"}},
        {{"vis.wcag.ratio_no_offset", "Omitted 0.05 flare offset", "CR = L1 / L2",
          "Produces infinite contrast against black and ignores display ambient glare.",
          "Include +0.05 in both numerator and denominator as specified by WCAG 2.x.",
          "1.0 / 0.01"}},
        {{1, "Contrast ratio for white (L=1) vs dark L={a}/100.", "1.05 / ({a}/100 + 0.05)", {{2, 15}}, "Add 0.05 to both luminances."},
         {2, "Minimum L1 for AA (4.5:1) against black (L2=0).", "4.5*0.05 - 0.05", {{1, 4}}, "Solve (L1+0.05)/0.05 = 4.5."},
         {3, "Minimum L1 for AAA (7:1) against dark L2={a}/100.", "7*({a}/100 + 0.05) - 0.05", {{1, 5}}, "Solve for L1."},
         {4, "Contrast ratio for L1=0.8 vs L2={a}/100:", "0.85 / ({a}/100 + 0.05)", {{2, 12}}, "Ensure L1 >= L2."}},
        {"visual", "oklch", "wcag", "contrast", "luminance", "accessibility", "kontrast"}));

    entries_.push_back(make_entry(
        "visual.inverse_kinematics_fabrik", "Visual & Game Craft",
        "FABRIK Inverse Kinematics", "FABRIK Ters Kinematik",
        {"linalg.matrices_and_systems", "physics.kinematics"}, 4,
        "FABRIK iterates backward (end-effector to root) and forward (root to target) projections along fixed link lengths, solving articulated chains in linear time per pass.",
        "p_i' = p_{i+1}' + L_i * unit(p_i - p_{i+1}')",
        "Pulling a wooden puppet's hand toward a teacup (backward pass), then re-pinning its shoulder to the torso (forward pass).",
        "kind=ik_chain; target=(3,4); reach=5",
        {{"Reach distance to target (3, 4) from origin",
          {"Euclidean norm sqrt(dx^2 + dy^2).", "sqrt(9 + 16) = 5 units."},
          "sqrt(3^2 + 4^2)", 5.0, "units"}},
        {{"vis.ik.stretch_links", "Skipped length renormalization", "p_i' = target",
          "Snapping joints without projecting onto fixed bone length L_i stretches the limb.",
          "Always normalize the direction vector and scale by the bone's rest length L_i.",
          "3 + 4"}},
        {{1, "Total reach of two links L1={a}, L2={b}.", "{a}+{b}", {{2, 6}, {2, 6}}, "Sum segment lengths."},
         {2, "Minimum reach |L1 - L2| for L1={a}, L2={b}.", "abs({a}-{b})", {{2, 8}, {2, 8}}, "Folded-back limit."},
         {3, "Target distance from origin to ({a},{b}).", "sqrt({a}^2 + {b}^2)", {{3, 6}, {4, 8}}, "Euclidean norm."},
         {4, "Remaining slack (reach - dist) for L1=4, L2=4, dist={a}:", "8 - {a}", {{2, 7}}, "Compare max reach to target distance."}},
        {"visual", "ik", "fabrik", "inverse kinematics", "animation", "game", "ters kinematik"}));
}

void DomainKnowledgePackRegistry::rebuild_index() {
    id_to_idx_.clear();
    docs_.clear();
    df_.clear();

    docs_.resize(entries_.size());
    size_t total_len = 0;

    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        id_to_idx_[e.id] = i;

        std::string text;
        text.reserve(512);
        // Weight ID, titles, and tags slightly higher by repetition.
        text += e.id + " " + e.domain + " " + e.title + " " + e.title + " " +
                e.title_tr + " " + e.title_tr + " " + e.core_definition + " " +
                e.math_formula + " " + e.everyday_analogy + " ";
        for (const auto& tag : e.tags) text += tag + " " + tag + " ";
        for (const auto& ex : e.validated_examples) text += ex.problem + " ";

        auto tokens = tokenize_folded(text);
        auto& d = docs_[i];
        d.length = tokens.size();
        total_len += d.length;

        std::set<std::string> uniq;
        for (const auto& tok : tokens) {
            if (is_stop_word(tok)) continue;
            d.tf[tok] += 1;
            uniq.insert(tok);
        }
        d.dedup_tokens.assign(uniq.begin(), uniq.end());
        for (const auto& tok : uniq) df_[tok] += 1;
    }

    avg_doc_len_ = entries_.empty()
                       ? 1.0
                       : std::max(1.0, static_cast<double>(total_len) / static_cast<double>(entries_.size()));
}

const ConceptPackEntry* DomainKnowledgePackRegistry::find(std::string_view concept_id) const noexcept {
    auto it = id_to_idx_.find(std::string(concept_id));
    if (it == id_to_idx_.end()) return nullptr;
    return &entries_[it->second];
}

std::vector<std::string> DomainKnowledgePackRegistry::domains() const {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    for (const auto& e : entries_) {
        if (seen.insert(e.domain).second) out.push_back(e.domain);
    }
    return out;
}

std::vector<const ConceptPackEntry*> DomainKnowledgePackRegistry::by_domain(std::string_view domain) const {
    std::vector<const ConceptPackEntry*> out;
    for (const auto& e : entries_) {
        if (e.domain == domain) out.push_back(&e);
    }
    return out;
}

void DomainKnowledgePackRegistry::register_entry(ConceptPackEntry entry) {
    auto it = id_to_idx_.find(entry.id);
    if (it != id_to_idx_.end()) {
        entries_[it->second] = std::move(entry);
    } else {
        entries_.push_back(std::move(entry));
    }
    rebuild_index();
}

bool DomainKnowledgePackRegistry::validate_dag(std::string* err) const {
    std::unordered_map<std::string, uint8_t> color;
    std::function<bool(const std::string&)> dfs = [&](const std::string& id) -> bool {
        const auto* e = find(id);
        if (!e) {
            if (err) *err = "missing prerequisite concept: " + id;
            return false;
        }
        color[id] = 1;
        for (const auto& pre : e->prerequisites) {
            if (!find(pre)) {
                if (err) *err = "dangling prerequisite '" + pre + "' in '" + id + "'";
                return false;
            }
            const uint8_t c = color[pre];
            if (c == 1) {
                if (err) *err = "cycle detected involving '" + id + "' -> '" + pre + "'";
                return false;
            }
            if (c == 0 && !dfs(pre)) return false;
        }
        color[id] = 2;
        return true;
    };

    for (const auto& e : entries_) {
        if (color[e.id] == 0 && !dfs(e.id)) return false;
    }
    return true;
}

void DomainKnowledgePackRegistry::topo_dfs(
    const std::string& id,
    const std::unordered_set<std::string>& mastered_set,
    std::unordered_map<std::string, uint8_t>& color,
    std::vector<std::string>& order) const {
    if (mastered_set.count(id) > 0) return;
    const auto* e = find(id);
    if (!e) return;
    auto& state = color[id];
    if (state != 0) return; // cycle-safe guard
    state = 1;
    for (const auto& pre : e->prerequisites) {
        topo_dfs(pre, mastered_set, color, order);
    }
    state = 2;
    order.push_back(id);
}

std::vector<std::string> DomainKnowledgePackRegistry::resolve_prerequisite_chain(
    std::string_view concept_id,
    const std::unordered_set<std::string>& mastered_set) const {
    std::vector<std::string> order;
    if (!find(concept_id)) return order;
    std::unordered_map<std::string, uint8_t> color;
    topo_dfs(std::string(concept_id), mastered_set, color, order);
    return order;
}

std::vector<PackSearchHit> DomainKnowledgePackRegistry::search_packs(
    std::string_view query,
    size_t top_k,
    double mmr_lambda) const {
    if (entries_.empty() || top_k == 0) return {};
    const DecomposedQuery dq = decompose_and_expand_query(query);
    if (dq.expanded_terms.empty()) return {};

    constexpr double kK1 = 1.2;
    constexpr double kB = 0.75;
    const double N = static_cast<double>(entries_.size());

    std::vector<double> scores(entries_.size(), 0.0);
    std::vector<double> bm25s(entries_.size(), 0.0);
    std::vector<std::vector<std::string>> matched(entries_.size());
    std::vector<bool> from_prereq(entries_.size(), false);

    const std::string q_fold = fold_turkish_ascii(query);

    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& d = docs_[i];
        const auto& e = entries_[i];
        double bm25 = 0.0;
        std::unordered_set<std::string> seen_m;
        for (const auto& qt : dq.expanded_terms) {
            uint32_t tf_val = 0;
            auto tf_it = d.tf.find(qt);
            if (tf_it != d.tf.end()) {
                tf_val = tf_it->second;
            } else if (qt.size() >= 4) {
                // Lightweight morphological prefix match (great for TR agglutination).
                for (const auto& [dt, cnt] : d.tf) {
                    if (dt.size() >= 4 && (dt.rfind(qt, 0) == 0 || qt.rfind(dt, 0) == 0)) {
                        tf_val = std::max(tf_val, cnt);
                    }
                }
            }
            if (tf_val == 0) continue;

            auto df_it = df_.find(qt);
            const double df_val = df_it != df_.end() ? static_cast<double>(df_it->second) : 0.5;
            const double idf = std::log(1.0 + (N - df_val + 0.5) / (df_val + 0.5));
            const double denom = tf_val + kK1 * (1.0 - kB + kB * (static_cast<double>(d.length) / avg_doc_len_));
            bm25 += idf * ((static_cast<double>(tf_val) * (kK1 + 1.0)) / denom);
            if (seen_m.insert(qt).second) matched[i].push_back(qt);
        }

        double bonus = 0.0;
        const std::string t_en = fold_turkish_ascii(e.title);
        const std::string t_tr = fold_turkish_ascii(e.title_tr);
        if (!q_fold.empty() && (t_en.find(q_fold) != std::string::npos || t_tr.find(q_fold) != std::string::npos)) {
            bonus += 1.5;
        }
        if (e.id == q_fold) bonus += 3.0;

        bm25s[i] = bm25;
        scores[i] = bm25 + bonus;
    }

    // Prerequisite graph expansion: lightly lift direct prerequisites of top 2 seeds.
    std::vector<size_t> rank_idx(entries_.size());
    std::iota(rank_idx.begin(), rank_idx.end(), 0);
    std::sort(rank_idx.begin(), rank_idx.end(),
              [&](size_t a, size_t b) { return scores[a] > scores[b]; });

    for (size_t s = 0; s < std::min<size_t>(2, rank_idx.size()); ++s) {
        const size_t si = rank_idx[s];
        if (scores[si] <= 0.0) break;
        for (const auto& pre : entries_[si].prerequisites) {
            auto pit = id_to_idx_.find(pre);
            if (pit == id_to_idx_.end()) continue;
            const size_t pi = pit->second;
            const double boost = 0.30 * scores[si];
            if (scores[pi] < boost) {
                scores[pi] = boost;
                from_prereq[pi] = true;
            } else {
                scores[pi] += 0.12 * scores[si];
            }
        }
    }

    // Build candidate pool and apply MMR deduplication.
    std::vector<size_t> pool;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (scores[i] > 0.0) pool.push_back(i);
    }
    if (pool.empty()) return {};

    const double max_score = *std::max_element(scores.begin(), scores.end());
    const double norm = max_score > 1e-9 ? max_score : 1.0;
    const double lam = std::clamp(mmr_lambda, 0.0, 1.0);

    std::vector<size_t> selected;
    std::vector<bool> taken(pool.size(), false);
    const size_t limit = std::min(top_k, pool.size());

    for (size_t step = 0; step < limit; ++step) {
        size_t best_pos = 0;
        double best_mmr = -1e9;
        bool found = false;
        for (size_t p = 0; p < pool.size(); ++p) {
            if (taken[p]) continue;
            const size_t idx = pool[p];
            const double rel = scores[idx] / norm;
            double max_sim = 0.0;
            for (size_t sel : selected) {
                max_sim = std::max(max_sim, jaccard_similarity(docs_[idx].dedup_tokens, docs_[sel].dedup_tokens));
            }
            const double mmr = lam * rel - (1.0 - lam) * max_sim;
            if (!found || mmr > best_mmr) {
                best_mmr = mmr;
                best_pos = p;
                found = true;
            }
        }
        if (!found) break;
        taken[best_pos] = true;
        selected.push_back(pool[best_pos]);
    }

    std::vector<PackSearchHit> hits;
    hits.reserve(selected.size());
    for (size_t idx : selected) {
        const auto& e = entries_[idx];
        PackSearchHit h;
        h.concept_id = e.id;
        h.domain = e.domain;
        h.title = e.title;
        h.title_tr = e.title_tr;
        h.bm25_score = bm25s[idx];
        h.final_score = scores[idx];
        h.from_prereq_expansion = from_prereq[idx];
        h.matched_terms = matched[idx];
        hits.push_back(std::move(h));
    }
    return hits;
}

// ============================================================================
// 4. Strictly Read-Only Offline YunPowersReader
// ============================================================================
std::string YunPowersReader::default_db_path() {
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') return {};
    return (fs::path(home) / ".local" / "share" / "yunpowers" / "library.sqlite3").string();
}

YunPowersReader::YunPowersReader() {
    const std::string def = default_db_path();
    if (!def.empty()) (void)open(def);
}

YunPowersReader::YunPowersReader(std::string_view custom_path) {
    const std::string target = custom_path.empty() ? default_db_path() : std::string(custom_path);
    if (!target.empty()) (void)open(target);
}

YunPowersReader::~YunPowersReader() {
    close();
}

YunPowersReader::YunPowersReader(YunPowersReader&& other) noexcept {
    std::lock_guard<std::mutex> lock(other.mu_);
    db_ = other.db_;
    note_count_ = other.note_count_;
    db_path_ = std::move(other.db_path_);
    last_error_ = std::move(other.last_error_);
    other.db_ = nullptr;
    other.note_count_ = 0;
}

YunPowersReader& YunPowersReader::operator=(YunPowersReader&& other) noexcept {
    if (this == &other) return *this;
    std::scoped_lock lock(mu_, other.mu_);
    close_unlocked();
    db_ = other.db_;
    note_count_ = other.note_count_;
    db_path_ = std::move(other.db_path_);
    last_error_ = std::move(other.last_error_);
    other.db_ = nullptr;
    other.note_count_ = 0;
    return *this;
}

void YunPowersReader::close_unlocked() noexcept {
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
    note_count_ = 0;
}

void YunPowersReader::close() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    close_unlocked();
}

bool YunPowersReader::open(std::string_view db_path) {
    std::lock_guard<std::mutex> lock(mu_);
    return open_unlocked(db_path);
}

bool YunPowersReader::open_unlocked(std::string_view db_path) {
    close_unlocked();
    db_path_.clear();
    last_error_.clear();

    if (db_path.empty() || db_path.find('\0') != std::string_view::npos) {
        last_error_ = "invalid empty or NUL database path";
        return false;
    }

    std::error_code ec;
    const fs::path abs_path = fs::absolute(fs::path(db_path), ec);
    if (ec || !fs::exists(abs_path, ec) || !fs::is_regular_file(abs_path, ec)) {
        last_error_ = "database file does not exist or is not a regular file";
        return false;
    }

    const std::string encoded = percent_encode_sqlite_path(abs_path.string());
    const std::string uri_ro = "file:" + encoded + "?mode=ro";
    constexpr int kFlags = SQLITE_OPEN_READONLY | SQLITE_OPEN_URI;

    sqlite3* handle = nullptr;
    int rc = sqlite3_open_v2(uri_ro.c_str(), &handle, kFlags, nullptr);
    if (rc != SQLITE_OK) {
        if (handle) {
            sqlite3_close(handle);
            handle = nullptr;
        }
        // Read-only fallback for WAL files residing on non-writable directories.
        const std::string uri_imm = "file:" + encoded + "?mode=ro&immutable=1";
        rc = sqlite3_open_v2(uri_imm.c_str(), &handle, kFlags, nullptr);
        if (rc != SQLITE_OK) {
            last_error_ = handle ? sqlite3_errmsg(handle) : "sqlite3_open_v2 failed";
            if (handle) sqlite3_close(handle);
            return false;
        }
    }

    // Enforce strictly read-only invariant at connection level.
    char* errmsg = nullptr;
    if (sqlite3_exec(handle, "PRAGMA query_only = ON; PRAGMA busy_timeout = 1000;", nullptr, nullptr, &errmsg) != SQLITE_OK) {
        last_error_ = errmsg ? errmsg : "failed to enable PRAGMA query_only = ON";
        if (errmsg) sqlite3_free(errmsg);
        sqlite3_close(handle);
        return false;
    }

    // Verify expected notes + passages schema exists.
    bool has_notes = false;
    bool has_passages = false;
    sqlite3_stmt* schema_stmt = nullptr;
    if (sqlite3_prepare_v2(
            handle,
            "SELECT name FROM sqlite_master WHERE name IN ('notes', 'passages');",
            -1, &schema_stmt, nullptr) == SQLITE_OK) {
        while (sqlite3_step(schema_stmt) == SQLITE_ROW) {
            const unsigned char* nm = sqlite3_column_text(schema_stmt, 0);
            if (!nm) continue;
            const std::string_view sv(reinterpret_cast<const char*>(nm));
            if (sv == "notes") has_notes = true;
            if (sv == "passages") has_passages = true;
        }
        sqlite3_finalize(schema_stmt);
    }
    if (!has_notes || !has_passages) {
        last_error_ = "database missing required tables 'notes' and/or 'passages'";
        sqlite3_close(handle);
        return false;
    }

    int64_t count = 0;
    sqlite3_stmt* cnt_stmt = nullptr;
    if (sqlite3_prepare_v2(
            handle,
            "SELECT COUNT(*) FROM notes WHERE COALESCE(deleted, 0) = 0;",
            -1, &cnt_stmt, nullptr) == SQLITE_OK) {
        if (sqlite3_step(cnt_stmt) == SQLITE_ROW) {
            count = sqlite3_column_int64(cnt_stmt, 0);
        }
        sqlite3_finalize(cnt_stmt);
    }

    db_ = handle;
    note_count_ = count;
    db_path_ = abs_path.string();
    return true;
}

std::vector<YunPowerHit> YunPowersReader::search(std::string_view query, size_t top_k) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<YunPowerHit> hits;
    if (!db_ || top_k == 0 || query.empty()) return hits;

    const std::string fts_q = build_safe_fts_query(query);
    if (fts_q.empty()) return hits;

    const std::vector<std::string> q_tokens = tokenize_folded(query);
    const int raw_limit = static_cast<int>(std::min<size_t>(top_k * 3, 200));

    sqlite3_stmt* stmt = nullptr;
    constexpr const char* kSql =
        "SELECT p.id, n.title, n.path, p.body, -bm25(passages) AS score "
        "FROM passages p "
        "JOIN notes n ON n.id = p.id "
        "WHERE passages MATCH ?1 AND COALESCE(n.deleted, 0) = 0 "
        "ORDER BY bm25(passages) ASC "
        "LIMIT ?2;";

    if (sqlite3_prepare_v2(db_, kSql, -1, &stmt, nullptr) != SQLITE_OK) {
        return hits;
    }

    sqlite3_bind_text(stmt, 1, fts_q.c_str(), static_cast<int>(fts_q.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, raw_limit);

    std::unordered_set<int64_t> seen_ids;
    while (hits.size() < top_k && sqlite3_step(stmt) == SQLITE_ROW) {
        const int64_t id = sqlite3_column_int64(stmt, 0);
        if (!seen_ids.insert(id).second) continue;

        auto col_str = [&](int col) -> std::string {
            const unsigned char* txt = sqlite3_column_text(stmt, col);
            const int len = sqlite3_column_bytes(stmt, col);
            return (txt && len > 0) ? std::string(reinterpret_cast<const char*>(txt), static_cast<size_t>(len))
                                    : std::string();
        };

        YunPowerHit h;
        h.id = id;
        h.title = col_str(1);
        h.path = col_str(2);
        const std::string body = col_str(3);
        h.snippet = make_snippet(body, q_tokens, 260);
        h.bm25_score = std::max(0.0, sqlite3_column_double(stmt, 4));
        h.category = classify_knowledge_category(h.title, h.snippet, "yunpowers:" + h.path).category;
        hits.push_back(std::move(h));
    }

    sqlite3_finalize(stmt);
    return hits;
}

bool YunPowersReader::get_note(int64_t id,
                               std::string& out_body,
                               std::string* out_title,
                               std::string* out_path) const {
    std::lock_guard<std::mutex> lock(mu_);
    out_body.clear();
    if (out_title) out_title->clear();
    if (out_path) out_path->clear();
    if (!db_) return false;

    sqlite3_stmt* stmt = nullptr;
    constexpr const char* kSql =
        "SELECT title, path, body FROM notes "
        "WHERE id = ?1 AND COALESCE(deleted, 0) = 0 LIMIT 1;";
    if (sqlite3_prepare_v2(db_, kSql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_int64(stmt, 1, id);

    bool found = false;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        auto col_str = [&](int col) -> std::string {
            const unsigned char* txt = sqlite3_column_text(stmt, col);
            const int len = sqlite3_column_bytes(stmt, col);
            return (txt && len > 0) ? std::string(reinterpret_cast<const char*>(txt), static_cast<size_t>(len))
                                    : std::string();
        };
        if (out_title) *out_title = col_str(0);
        if (out_path) *out_path = col_str(1);
        out_body = col_str(2);
        found = true;
    }
    sqlite3_finalize(stmt);
    return found;
}

// ============================================================================
// 5. KnowledgeDiagnostics
// ============================================================================
DiagnosticReport KnowledgeDiagnostics::analyze_evidence(
    std::string_view query,
    const std::vector<std::string>& sub_queries,
    const std::vector<EvidenceItem>& items,
    int64_t now_unix_sec,
    int64_t stale_horizon_sec,
    const DomainKnowledgePackRegistry* registry,
    const std::unordered_set<std::string>* mastered_concepts) const {
    DiagnosticReport report;

    std::vector<std::string> facets = sub_queries;
    if (facets.empty() && !query.empty()) {
        facets = decompose_and_expand_query(query).sub_queries;
    }

    // Build token sets per evidence item (ignoring extremely low-reliability records for coverage).
    std::vector<std::unordered_set<std::string>> ev_tokens;
    ev_tokens.reserve(items.size());
    for (const auto& it : items) {
        std::unordered_set<std::string> ts;
        if (it.reliability > 0.1) {
            for (const auto& tok : tokenize_folded(it.title + " " + it.text)) {
                if (!is_stop_word(tok)) ts.insert(tok);
            }
        }
        ev_tokens.push_back(std::move(ts));
    }

    // 1. Evidence coverage & knowledge gaps across sub-queries.
    size_t covered = 0;
    for (const auto& sq : facets) {
        const DecomposedQuery dq = decompose_and_expand_query(sq);
        std::vector<std::string> core;
        for (const auto& tok : tokenize_folded(sq)) {
            if (!is_stop_word(tok)) core.push_back(tok);
        }
        if (core.empty()) {
            core = dq.expanded_terms;
        }
        if (core.empty()) continue;

        double best_cov = 0.0;
        for (const auto& ev : ev_tokens) {
            size_t hits = 0;
            for (const auto& ct : core) {
                if (ev.count(ct) > 0) {
                    ++hits;
                } else if (ct.size() >= 4) {
                    for (const auto& et : ev) {
                        if (et.size() >= 4 && (et.rfind(ct, 0) == 0 || ct.rfind(et, 0) == 0)) {
                            ++hits;
                            break;
                        }
                    }
                }
            }
            const double frac = static_cast<double>(hits) / static_cast<double>(core.size());
            best_cov = std::max(best_cov, frac);
        }
        // Also allow bilingual equivalent grounding.
        if (best_cov < 0.5 && !dq.bilingual_equivalents.empty()) {
            for (const auto& eq : dq.bilingual_equivalents) {
                const auto eq_toks = tokenize_folded(eq);
                if (eq_toks.empty()) continue;
                for (const auto& ev : ev_tokens) {
                    size_t hits = 0;
                    for (const auto& t : eq_toks) {
                        if (ev.count(t) > 0) ++hits;
                    }
                    best_cov = std::max(best_cov, static_cast<double>(hits) / static_cast<double>(eq_toks.size()));
                }
            }
        }

        const double need = core.size() == 1 ? 1.0 : 0.49;
        if (best_cov >= need) {
            ++covered;
            report.grounded_sub_queries.push_back(sq);
        } else {
            report.knowledge_gaps.push_back("ungrounded sub-query: " + sq);
        }
    }

    report.evidence_coverage = facets.empty()
                                   ? (items.empty() ? 0.0 : 1.0)
                                   : static_cast<double>(covered) / static_cast<double>(facets.size());

    // 2. Missing prerequisite concepts (when registry is supplied).
    if (registry) {
        const std::unordered_set<std::string> empty_mastered;
        const auto& mastered = mastered_concepts ? *mastered_concepts : empty_mastered;
        const auto pack_hits = registry->search_packs(query, 1);
        if (!pack_hits.empty()) {
            const std::string& target = pack_hits.front().concept_id;
            const auto chain = registry->resolve_prerequisite_chain(target, mastered);
            for (const auto& cid : chain) {
                if (cid != target && mastered.count(cid) == 0) {
                    report.missing_prerequisites.push_back(cid);
                }
            }
        }
    }

    // 3. Staleness detection.
    if (stale_horizon_sec > 0 && now_unix_sec > 0) {
        for (const auto& it : items) {
            if (it.timestamp_sec > 0 && now_unix_sec > it.timestamp_sec) {
                const int64_t age = now_unix_sec - it.timestamp_sec;
                if (age > stale_horizon_sec) {
                    StalenessFinding sf;
                    sf.item_id = it.id;
                    sf.source = it.source;
                    sf.age_sec = age;
                    sf.horizon_sec = stale_horizon_sec;
                    report.stale_items.push_back(std::move(sf));
                }
            }
        }
    }

    // 4. Contradiction detection (numeric & polarity across distinct items).
    std::vector<NumericClaim> num_claims;
    std::vector<PolarityClaim> pol_claims;
    for (const auto& it : items) {
        auto nc = extract_numeric_claims(it);
        num_claims.insert(num_claims.end(), nc.begin(), nc.end());
        auto pc = extract_polarity_claims(it);
        pol_claims.insert(pol_claims.end(), pc.begin(), pc.end());
    }

    std::unordered_set<std::string> seen_contra;
    for (size_t i = 0; i < num_claims.size(); ++i) {
        for (size_t j = i + 1; j < num_claims.size(); ++j) {
            const auto& a = num_claims[i];
            const auto& b = num_claims[j];
            if (a.item_id == b.item_id) continue;
            if (!a.unit.empty() && !b.unit.empty() && a.unit != b.unit) continue;

            const size_t overlap = count_overlap(a.subject_tokens, b.subject_tokens);
            if (overlap == 0) continue;
            // Require stronger overlap if subjects have multiple tokens.
            const size_t min_len = std::min(a.subject_tokens.size(), b.subject_tokens.size());
            if (min_len >= 3 && overlap < 2) continue;

            const double denom = std::max({std::abs(a.value), std::abs(b.value), 1e-9});
            const double diff = std::abs(a.value - b.value);
            if (diff <= std::max(1e-6, 0.05 * denom)) continue;

            const std::string key = "N|" + a.item_id + "|" + b.item_id + "|" + a.subject_key;
            if (!seen_contra.insert(key).second) continue;

            ContradictionFinding cf;
            cf.kind = "numeric";
            cf.subject = a.subject_key;
            cf.item_a_id = a.item_id;
            cf.item_b_id = b.item_id;
            cf.claim_a = a.raw_clause;
            cf.claim_b = b.raw_clause;
            cf.value_a = a.value;
            cf.value_b = b.value;
            cf.severity = std::clamp(diff / denom, 0.1, 1.0);
            report.contradictions.push_back(std::move(cf));
        }
    }

    for (size_t i = 0; i < pol_claims.size(); ++i) {
        for (size_t j = i + 1; j < pol_claims.size(); ++j) {
            const auto& a = pol_claims[i];
            const auto& b = pol_claims[j];
            if (a.item_id == b.item_id || a.polarity == b.polarity) continue;

            const size_t overlap = count_overlap(a.topic_tokens, b.topic_tokens);
            const size_t min_len = std::min(a.topic_tokens.size(), b.topic_tokens.size());
            const size_t needed = (min_len >= 2) ? 2 : 1;
            if (overlap < needed) continue;

            const std::string key = "P|" + a.item_id + "|" + b.item_id + "|" + a.topic_tokens.front();
            if (!seen_contra.insert(key).second) continue;

            ContradictionFinding cf;
            cf.kind = "polarity";
            cf.subject = a.topic_tokens.front();
            cf.item_a_id = a.item_id;
            cf.item_b_id = b.item_id;
            cf.claim_a = a.raw_clause;
            cf.claim_b = b.raw_clause;
            cf.severity = std::clamp(0.5 + 0.15 * static_cast<double>(overlap), 0.5, 1.0);
            report.contradictions.push_back(std::move(cf));
        }
    }

    bool high_contra = false;
    for (const auto& c : report.contradictions) {
        if (c.severity >= 0.5) high_contra = true;
    }
    report.insufficient_evidence = items.empty() ||
                                   report.evidence_coverage < 0.5 ||
                                   (report.evidence_coverage < 0.75 && high_contra);

    std::ostringstream oss;
    oss << "coverage=" << static_cast<int>(std::round(report.evidence_coverage * 100.0)) << "%"
        << ", gaps=" << report.knowledge_gaps.size()
        << ", prereqs=" << report.missing_prerequisites.size()
        << ", contradictions=" << report.contradictions.size()
        << ", stale=" << report.stale_items.size()
        << ", insufficient=" << (report.insufficient_evidence ? "true" : "false");
    report.summary = oss.str();
    return report;
}

} // namespace yaver::teaching
