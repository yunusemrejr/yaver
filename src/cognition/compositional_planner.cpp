#include "cognition/compositional_planner.hpp"

#include "tools/mini_json.hpp"
#include "tools/proc_util.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace yaver::cognition {

namespace {

// ---------------------------------------------------------------------------
// UTF-8 decoding / encoding / folding helpers (zero-locale, byte-safe)
// ---------------------------------------------------------------------------

inline uint32_t next_utf8_cp(std::string_view s, size_t& i) noexcept {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) {
        ++i;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            i += 2;
            return ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                    static_cast<uint32_t>(b1 & 0x3Fu));
        }
    }
    if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            i += 3;
            return ((static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                    (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                    static_cast<uint32_t>(b2 & 0x3Fu));
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            i += 4;
            return ((static_cast<uint32_t>(b0 & 0x07u) << 18) |
                    (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                    (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                    static_cast<uint32_t>(b3 & 0x3Fu));
        }
    }
    ++i;
    return b0;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

inline bool is_word_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '\'';
}

inline bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

inline bool is_ident_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_';
}

// Tokenizes already-folded text into lowercase alphanumeric words.
std::vector<std::string> tokenize_words(std::string_view folded) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < folded.size()) {
        while (i < folded.size() && !is_word_char(folded[i])) ++i;
        const size_t start = i;
        while (i < folded.size() && is_word_char(folded[i])) ++i;
        if (i > start) {
            std::string tok(folded.substr(start, i - start));
            while (!tok.empty() && tok.front() == '\'') tok.erase(tok.begin());
            while (!tok.empty() && tok.back() == '\'') tok.pop_back();
            if (!tok.empty()) out.push_back(std::move(tok));
        }
    }
    return out;
}

bool contains_phrase(std::string_view folded, std::string_view phrase) noexcept {
    if (phrase.empty()) return false;
    size_t pos = 0;
    while ((pos = folded.find(phrase, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || !is_ident_char(folded[pos - 1]);
        const size_t end = pos + phrase.size();
        const bool right_ok = (end == folded.size()) || !is_ident_char(folded[end]);
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

bool has_token_prefix(const std::vector<std::string>& tokens, std::string_view prefix) noexcept {
    for (const auto& t : tokens) {
        if (t.size() >= prefix.size() && t.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

bool has_exact_token(const std::vector<std::string>& tokens, std::string_view word) noexcept {
    for (const auto& t : tokens) {
        if (t == word) return true;
    }
    return false;
}

std::string slugify_key(std::string_view s) {
    std::string out;
    bool prev_us = false;
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u)) {
            out.push_back(static_cast<char>(std::tolower(u)));
            prev_us = false;
        } else if (!prev_us && !out.empty()) {
            out.push_back('_');
            prev_us = true;
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "item" : out;
}

// Parse first unsigned integer found starting at or after pos.
bool parse_uint_from(std::string_view s, size_t start, size_t& out_val, size_t& end_pos) noexcept {
    size_t i = start;
    while (i < s.size() && !is_ascii_digit(s[i])) ++i;
    if (i >= s.size()) return false;
    size_t val = 0;
    size_t digits = 0;
    while (i < s.size() && is_ascii_digit(s[i])) {
        if (digits < 9) {
            val = val * 10u + static_cast<size_t>(s[i] - '0');
        }
        ++digits;
        ++i;
    }
    out_val = val;
    end_pos = i;
    return digits > 0;
}

bool has_emoji_bytes(std::string_view raw) noexcept {
    size_t i = 0;
    while (i < raw.size()) {
        const uint32_t cp = next_utf8_cp(raw, i);
        if ((cp >= 0x1F300u && cp <= 0x1FAFFu) ||
            (cp >= 0x2600u && cp <= 0x27BFu)) {
            return true;
        }
    }
    return false;
}

std::string normalize_negation_key(std::string_view target_folded) {
    static constexpr std::pair<std::string_view, std::string_view> kMap[] = {
        {"popup", "popup"}, {"modal", "popup"}, {"pencere", "popup"},
        {"code", "code"}, {"kod", "code"}, {"snippet", "code"},
        {"recursion", "recursion"}, {"recursive", "recursion"}, {"ozyineleme", "recursion"},
        {"jargon", "jargon"}, {"fluff", "fluff"},
        {"emoji", "emoji"}, {"emojis", "emoji"},
        {"json", "json"}, {"svg", "svg"}, {"gif", "gif"}, {"html", "html"},
        {"python", "python"}, {"cpp", "cpp"}, {"c++", "cpp"}, {"markdown", "markdown"},
        {"latex", "latex"}, {"animation", "animation"}, {"animasyon", "animation"},
        {"chart", "visual"}, {"plot", "visual"}, {"graph", "visual"}, {"diagram", "visual"},
        {"grafik", "visual"}, {"sema", "visual"}, {"visual", "visual"}, {"gorsel", "visual"},
        {"game", "game"}, {"oyun", "game"},
        {"file", "file"}, {"dosya", "file"},
        {"shell", "shell"}, {"command", "shell"}, {"terminal", "shell"}, {"komut", "shell"},
        {"comment", "comments"}, {"comments", "comments"}, {"yorum", "comments"},
        {"external", "external_deps"}, {"dependency", "external_deps"},
        {"dependencies", "external_deps"}, {"library", "external_deps"},
        {"libraries", "external_deps"}, {"bagimlilik", "external_deps"},
        {"delete", "never_delete"}, {"remove", "never_delete"}, {"sil", "never_delete"},
        {"explanation", "explanation"}, {"aciklama", "explanation"},
        {"jquery", "jquery"}, {"react", "react"}, {"numpy", "numpy"},
    };
    const auto toks = tokenize_words(target_folded);
    for (const auto& t : toks) {
        for (const auto& [needle, canon] : kMap) {
            if (t == needle || (needle.size() >= 5 && t.size() >= needle.size() &&
                                t.compare(0, needle.size(), needle) == 0)) {
                return std::string(canon);
            }
        }
    }
    return slugify_key(target_folded);
}

// Checks whether a token is a stopword we should skip as lone negation target.
bool is_filler_word(std::string_view w) noexcept {
    static constexpr std::string_view kFill[] = {
        "a", "an", "the", "any", "some", "my", "your", "this", "that", "it",
        "is", "are", "be", "to", "of", "in", "on", "at", "for", "with", "use",
        "using", "include", "including", "add", "adding", "make", "making",
        "write", "bir", "bu", "su", "o", "ile", "icin", "de", "da", "mi",
        "ein", "eine", "der", "die", "das", "un", "une", "le", "la", "el",
    };
    for (std::string_view f : kFill) {
        if (w == f) return true;
    }
    return false;
}

bool is_clause_stopper(std::string_view w) noexcept {
    static constexpr std::string_view kStop[] = {
        "and", "but", "also", "then", "plus", "ve", "ama", "fakat", "ancak",
        "ayrica", "sonra", "instead", "yerine", "however", "while", "because",
    };
    for (std::string_view s : kStop) {
        if (w == s) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Negation extraction (EN prefix + TR postposition + DE/FR/ES prefix)
// ---------------------------------------------------------------------------

std::vector<PromptConstraint> extract_negations(std::string_view folded,
                                                const std::vector<std::string>& detected_langs) {
    const bool allow_es = std::find(detected_langs.begin(), detected_langs.end(), "es") !=
                          detected_langs.end();
    std::vector<PromptConstraint> out;
    std::unordered_set<std::string> seen;

    struct Span {
        size_t start;
        size_t end;
        std::string tok;
    };
    std::vector<Span> spans;
    size_t i = 0;
    while (i < folded.size()) {
        while (i < folded.size() && !is_word_char(folded[i])) ++i;
        const size_t s = i;
        while (i < folded.size() && is_word_char(folded[i])) ++i;
        if (i > s) {
            std::string tok(folded.substr(s, i - s));
            // Strip surrounding apostrophes while preserving "don't".
            while (!tok.empty() && tok.front() == '\'') tok.erase(tok.begin());
            while (!tok.empty() && tok.back() == '\'') tok.pop_back();
            if (!tok.empty()) spans.push_back({s, i, std::move(tok)});
        }
    }

    auto has_hard_punct_between = [&](size_t a_end, size_t b_start) -> bool {
        if (b_start <= a_end) return false;
        for (size_t k = a_end; k < b_start; ++k) {
            const char c = folded[k];
            if (c == ',' || c == ';' || c == '.' || c == '\n' || c == ':' || c == '!' || c == '?') {
                return true;
            }
        }
        return false;
    };

    auto push_neg = [&](std::string_view raw_target, float conf) {
        std::string cleaned;
        const auto toks = tokenize_words(raw_target);
        for (const auto& t : toks) {
            if (!cleaned.empty()) cleaned.push_back(' ');
            cleaned += t;
        }
        if (cleaned.empty()) return;
        std::string key = normalize_negation_key(cleaned);
        if (key == "only" || key == "problem" || key == "worries" || key == "matter") return;
        const std::string dedup = key + "|" + cleaned;
        if (!seen.insert(dedup).second) return;
        PromptConstraint c;
        c.kind = ConstraintKind::NEGATION;
        c.key = std::move(key);
        c.value = std::move(cleaned);
        c.negated = true;
        c.hard = true;
        c.confidence = conf;
        out.push_back(std::move(c));
    };

    auto is_prefix_trigger = [&](size_t idx, size_t& skip_count) -> bool {
        const std::string& w = spans[idx].tok;
        skip_count = 1;
        if (w == "do" && idx + 1 < spans.size() && spans[idx + 1].tok == "not") {
            skip_count = 2;
            return true;
        }
        if (w == "not") {
            if (idx + 1 < spans.size() && spans[idx + 1].tok == "only") return false;
            return true;
        }
        if (w == "don't" || w == "dont" || w == "doesn't" || w == "doesnt" ||
            w == "won't" || w == "wont" || w == "never" || w == "without" ||
            w == "avoid" || w == "except" || w == "exclude" || w == "excluding" ||
            w == "ohne" || w == "nicht" || w == "kein" || w == "keine" ||
            w == "sans") {
            return true;
        }
        if (w == "sin" && allow_es) {
            size_t p = spans[idx].end;
            while (p < folded.size() && std::isspace(static_cast<unsigned char>(folded[p]))) ++p;
            if (p < folded.size() && folded[p] == '(') return false; // trig sin(...)
            return true;
        }
        if (w == "no") {
            if (idx + 1 < spans.size()) {
                const std::string& nxt = spans[idx + 1].tok;
                if (nxt == "problem" || nxt == "worries" || nxt == "thanks" || nxt == "idea") {
                    return false;
                }
                return true;
            }
            return false;
        }
        return false;
    };

    auto is_tr_postposition = [](std::string_view w) noexcept -> bool {
        return w == "olmadan" || w == "degil" || w == "haric" || w == "yapma" ||
               w == "kullanma" || w == "olmasin" || w == "icermesin" || w == "ekleme" ||
               w == "kullanmadan" || w == "koyma" || w == "yazma";
    };

    for (size_t idx = 0; idx < spans.size(); ++idx) {
        size_t skip = 1;
        if (is_prefix_trigger(idx, skip)) {
            std::string target;
            int kept = 0;
            size_t prev_end = spans[idx + skip - 1].end;
            for (size_t j = idx + skip; j < spans.size() && kept < 4; ++j) {
                if (has_hard_punct_between(prev_end, spans[j].start)) break;
                const std::string& nw = spans[j].tok;
                if (is_clause_stopper(nw)) break;
                if (is_filler_word(nw)) {
                    prev_end = spans[j].end;
                    if (kept == 0) continue;
                    break;
                }
                if (!target.empty()) target.push_back(' ');
                target += nw;
                ++kept;
                prev_end = spans[j].end;
            }
            if (!target.empty()) {
                push_neg(target, 0.92f);
            }
            idx += skip - 1;
            continue;
        }

        if (is_tr_postposition(spans[idx].tok)) {
            // Walk backward up to 3 content tokens within the same clause.
            std::vector<std::string> rev;
            size_t next_start = spans[idx].start;
            for (size_t j = idx; j > 0 && rev.size() < 3; --j) {
                const size_t k = j - 1;
                if (has_hard_punct_between(spans[k].end, next_start)) break;
                const std::string& pw = spans[k].tok;
                if (is_clause_stopper(pw)) break;
                if (is_filler_word(pw)) {
                    next_start = spans[k].start;
                    if (rev.empty()) continue;
                    break;
                }
                rev.push_back(pw);
                next_start = spans[k].start;
            }
            if (!rev.empty()) {
                std::reverse(rev.begin(), rev.end());
                std::string target;
                for (const auto& t : rev) {
                    if (!target.empty()) target.push_back(' ');
                    target += t;
                }
                push_neg(target, 0.93f);
            }
        }
    }

    return out;
}

bool is_negated_target(const std::vector<PromptConstraint>& negations,
                       std::string_view key_or_token) noexcept {
    for (const auto& n : negations) {
        if (n.key == key_or_token || contains_phrase(n.value, key_or_token)) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Constraint extraction (FORMAT, LANGUAGE, STYLE_TONE, LENGTH_BUDGET, ENV, NUMERIC, SAFETY)
// ---------------------------------------------------------------------------

void extract_non_negation_constraints(std::string_view raw,
                                      std::string_view folded,
                                      const std::vector<PromptConstraint>& negations,
                                      const std::vector<std::string>& detected_langs,
                                      std::vector<PromptConstraint>& out) {
    const auto tokens = tokenize_words(folded);
    std::unordered_set<std::string> seen;
    auto push_c = [&](ConstraintKind kind, std::string key, std::string val, bool hard, float conf) {
        const std::string dedup = std::to_string(static_cast<int>(kind)) + "|" + key + "|" + val;
        if (!seen.insert(dedup).second) return;
        PromptConstraint c;
        c.kind = kind;
        c.key = std::move(key);
        c.value = std::move(val);
        c.negated = false;
        c.hard = hard;
        c.confidence = conf;
        out.push_back(std::move(c));
    };

    // FORMAT
    struct FmtRule { std::string_view needle; std::string_view key; std::string_view val; };
    static constexpr FmtRule kFormats[] = {
        {"json", "format", "json"},
        {"svg", "format", "svg"},
        {"gif", "format", "gif"},
        {"html", "format", "html"},
        {"c++20", "format", "cpp"},
        {"c++", "format", "cpp"},
        {"cpp", "format", "cpp"},
        {"python", "format", "python"},
        {"latex", "format", "latex"},
        {"markdown", "format", "markdown"},
        {"csv", "format", "csv"},
        {"yaml", "format", "yaml"},
        {"xml", "format", "xml"},
        {"sql", "format", "sql"},
    };
    for (const auto& r : kFormats) {
        bool hit = (r.needle == "c++" || r.needle == "c++20")
                       ? (folded.find(r.needle) != std::string_view::npos)
                       : contains_phrase(folded, r.needle);
        if (hit && !is_negated_target(negations, r.val) && !is_negated_target(negations, r.needle)) {
            push_c(ConstraintKind::FORMAT, std::string(r.key), std::string(r.val), true, 0.90f);
        }
    }

    // LANGUAGE (explicit requests)
    if (contains_phrase(folded, "bilingual") || contains_phrase(folded, "iki dilli")) {
        push_c(ConstraintKind::LANGUAGE, "language", "bilingual", true, 0.95f);
    } else if (contains_phrase(folded, "in turkish") || contains_phrase(folded, "turkce")) {
        push_c(ConstraintKind::LANGUAGE, "language", "tr", true, 0.95f);
    } else if (contains_phrase(folded, "in english") || contains_phrase(folded, "ingilizce")) {
        push_c(ConstraintKind::LANGUAGE, "language", "en", true, 0.95f);
    } else if (contains_phrase(folded, "in german") || contains_phrase(folded, "auf deutsch") ||
               contains_phrase(folded, "almanca")) {
        push_c(ConstraintKind::LANGUAGE, "language", "de", true, 0.95f);
    } else if (contains_phrase(folded, "in french") || contains_phrase(folded, "en francais") ||
               contains_phrase(folded, "fransizca")) {
        push_c(ConstraintKind::LANGUAGE, "language", "fr", true, 0.95f);
    } else if (contains_phrase(folded, "in spanish") || contains_phrase(folded, "en espanol") ||
               contains_phrase(folded, "ispanyolca")) {
        push_c(ConstraintKind::LANGUAGE, "language", "es", true, 0.95f);
    } else if (detected_langs.size() == 1 && detected_langs[0] != "en") {
        push_c(ConstraintKind::LANGUAGE, "language", detected_langs[0], false, 0.72f);
    }

    // STYLE_TONE
    static constexpr FmtRule kStyles[] = {
        {"concise", "tone", "concise"}, {"brief", "tone", "concise"}, {"short", "tone", "concise"},
        {"kisa", "tone", "concise"}, {"ozet", "tone", "concise"},
        {"formal", "tone", "formal"}, {"resmi", "tone", "formal"},
        {"playful", "tone", "playful"}, {"eglenceli", "tone", "playful"},
        {"poetic", "tone", "poetic"}, {"siirsel", "tone", "poetic"},
        {"academic", "tone", "academic"}, {"akademik", "tone", "academic"},
        {"accessible", "tone", "accessible"}, {"beginner", "tone", "accessible"},
        {"eli5", "tone", "accessible"}, {"basit", "tone", "accessible"},
        {"no fluff", "tone", "no_fluff"}, {"sade", "tone", "no_fluff"},
        {"step by step", "tone", "step_by_step"}, {"adim adim", "tone", "step_by_step"},
    };
    for (const auto& s : kStyles) {
        if (contains_phrase(folded, s.needle)) {
            push_c(ConstraintKind::STYLE_TONE, std::string(s.key), std::string(s.val), false, 0.85f);
        }
    }

    // LENGTH_BUDGET (numeric + unit)
    static constexpr std::pair<std::string_view, std::string_view> kLengthUnits[] = {
        {"words", "max_words"}, {"word", "max_words"}, {"kelime", "max_words"},
        {"lines", "max_lines"}, {"line", "max_lines"}, {"satir", "max_lines"},
        {"sentences", "max_sentences"}, {"sentence", "max_sentences"}, {"cumle", "max_sentences"},
        {"stanzas", "stanzas"}, {"stanza", "stanzas"}, {"kita", "stanzas"},
        {"frames", "frames"}, {"frame", "frames"}, {"kare", "frames"},
        {"fps", "fps"},
    };
    for (size_t idx = 0; idx + 1 < tokens.size(); ++idx) {
        size_t val = 0;
        bool all_dig = !tokens[idx].empty() &&
                       std::all_of(tokens[idx].begin(), tokens[idx].end(), is_ascii_digit);
        if (!all_dig) continue;
        size_t endp = 0;
        if (!parse_uint_from(tokens[idx], 0, val, endp) || val == 0 || val > 1000000) continue;
        for (const auto& [unit, key] : kLengthUnits) {
            if (tokens[idx + 1] == unit) {
                push_c(ConstraintKind::LENGTH_BUDGET, std::string(key), std::to_string(val), true, 0.92f);
                break;
            }
        }
    }

    // ENVIRONMENT
    if (contains_phrase(folded, "offline") || contains_phrase(folded, "cevrimdisi")) {
        push_c(ConstraintKind::ENVIRONMENT, "env", "offline", true, 0.96f);
    }
    if (contains_phrase(folded, "zero deps") || contains_phrase(folded, "zero-deps") ||
        contains_phrase(folded, "no external") || contains_phrase(folded, "stdlib only") ||
        contains_phrase(folded, "bagimliliksiz") || contains_phrase(folded, "no dependencies")) {
        push_c(ConstraintKind::ENVIRONMENT, "env", "zero_deps", true, 0.92f);
    }
    if (contains_phrase(folded, "read-only") || contains_phrase(folded, "readonly") ||
        contains_phrase(folded, "salt okunur")) {
        push_c(ConstraintKind::ENVIRONMENT, "env", "read_only", true, 0.94f);
    }
    if (contains_phrase(folded, "cpu-only") || contains_phrase(folded, "cpu only") ||
        contains_phrase(folded, "no gpu")) {
        push_c(ConstraintKind::ENVIRONMENT, "env", "cpu_only", true, 0.90f);
    }

    // DOMAIN_NUMERIC: dimensions WxH, tolerances, intervals [a, b], durations
    for (size_t i = 0; i < folded.size(); ++i) {
        if (!is_ascii_digit(folded[i])) continue;
        const size_t s1 = i;
        while (i < folded.size() && is_ascii_digit(folded[i])) ++i;
        if (i - s1 >= 2 && i - s1 <= 5 && i < folded.size() && folded[i] == 'x') {
            const size_t s2 = i + 1;
            size_t j = s2;
            while (j < folded.size() && is_ascii_digit(folded[j])) ++j;
            if (j > s2 && j - s2 >= 2 && j - s2 <= 5) {
                const bool left_ok = (s1 == 0 || !is_ident_char(folded[s1 - 1]));
                const bool right_ok = (j == folded.size() || !is_ident_char(folded[j]));
                if (left_ok && right_ok) {
                    push_c(ConstraintKind::DOMAIN_NUMERIC, "dimensions",
                           std::string(folded.substr(s1, j - s1)), true, 0.94f);
                    i = j - 1;
                }
            }
        }
    }

    // Intervals like [0, 10] or [-1, 1]
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '[') {
            const size_t close = raw.find(']', i + 1);
            if (close != std::string_view::npos && close - i <= 28) {
                const std::string_view inner = raw.substr(i + 1, close - i - 1);
                if (inner.find(',') != std::string_view::npos) {
                    bool numeric_like = false;
                    for (char c : inner) {
                        if (is_ascii_digit(c)) { numeric_like = true; break; }
                    }
                    if (numeric_like) {
                        push_c(ConstraintKind::DOMAIN_NUMERIC, "range",
                               std::string(raw.substr(i, close - i + 1)), true, 0.86f);
                    }
                }
                i = close;
            }
        }
    }

    // Tolerance patterns: "tolerance 1e-6", "tol 0.001", "epsilon 1e-5"
    for (size_t idx = 0; idx + 1 < tokens.size(); ++idx) {
        if (tokens[idx] == "tolerance" || tokens[idx] == "tol" || tokens[idx] == "epsilon") {
            std::string_view next = tokens[idx + 1];
            if (!next.empty() && (is_ascii_digit(next[0]) || next[0] == '.')) {
                push_c(ConstraintKind::DOMAIN_NUMERIC, "tolerance", std::string(next), true, 0.90f);
            }
        }
    }

    // Durations: "<N> ms", "<N>s", "<N> seconds", "<N> saniye"
    for (size_t idx = 0; idx + 1 < tokens.size(); ++idx) {
        bool all_dig = !tokens[idx].empty() &&
                       std::all_of(tokens[idx].begin(), tokens[idx].end(), is_ascii_digit);
        if (!all_dig) continue;
        if (tokens[idx + 1] == "s" || tokens[idx + 1] == "sec" ||
            tokens[idx + 1] == "seconds" || tokens[idx + 1] == "second" ||
            tokens[idx + 1] == "saniye") {
            push_c(ConstraintKind::DOMAIN_NUMERIC, "duration_s", tokens[idx], true, 0.88f);
        } else if (tokens[idx + 1] == "ms" || tokens[idx + 1] == "milliseconds") {
            push_c(ConstraintKind::DOMAIN_NUMERIC, "duration_ms", tokens[idx], true, 0.88f);
        }
    }

    // SAFETY_INVARIANT: always enforce never-delete (YAVER contract).
    push_c(ConstraintKind::SAFETY_INVARIANT, "never_delete", "enabled", true, 1.0f);
    if (contains_phrase(folded, "edit") || contains_phrase(folded, "write file") ||
        contains_phrase(folded, "modify") || contains_phrase(folded, "overwrite") ||
        contains_phrase(folded, "duzenle") || contains_phrase(folded, "degistir") ||
        contains_phrase(folded, "kaydet") || contains_phrase(folded, "delete") ||
        contains_phrase(folded, "remove") || contains_phrase(folded, "sil")) {
        push_c(ConstraintKind::SAFETY_INVARIANT, "permission_before_mutation", "required", true, 1.0f);
    }
}

// ---------------------------------------------------------------------------
// Intent feature scoring (lexical + structural + semantic + negation-aware)
// ---------------------------------------------------------------------------

struct PrototypeDef {
    IntentDim dim;
    const char* text;
};

static constexpr std::array<PrototypeDef, kNumIntentDims> kIntentPrototypes = {{
    {IntentDim::CONVERSATION, "hello chat greeting thanks opinion conversation discuss sohbet merhaba"},
    {IntentDim::COMPUTE_MATH, "solve equation derivative integral eigenvalue matrix calculus optimize math plot hesapla turev denklem"},
    {IntentDim::CODE_BUILD, "implement cpp python function class debug compile refactor algorithm build code kodla fonksiyon derle"},
    {IntentDim::VISUAL_DESIGN, "svg diagram chart plot graph layout icon palette visual design grafik sema ciz"},
    {IntentDim::ANIMATION, "animate gif frames fps bounce orbit easing motion transition animasyon kare hareket"},
    {IntentDim::GAME_DEV, "build game snake tetris pong chess physics collision loop score oyun yap"},
    {IntentDim::TEACH_ADAPTIVE, "teach learn explain intuition prerequisite exercise quiz tutor ogret anlat ornek"},
    {IntentDim::KNOWLEDGE_RESEARCH, "research summarize compare documentation architecture reference fact arastir karsilastir nedir"},
    {IntentDim::CREATIVE_WRITE, "write poem story essay haiku metaphor creative dialogue siir hikaye yazi"},
    {IntentDim::FILE_TOOLS, "read edit save patch file directory workspace path dosya klasor oku kaydet"},
    {IntentDim::SYSTEM_EXEC, "run shell command terminal process benchmark build test testleri calistir komut"},
    {IntentDim::MEMORY_FOLLOWUP, "previous earlier last chart modify update instead correction actually onceki duzelt yerine"},
}};

std::array<float, kNumIntentDims> compute_lexical_logits(std::string_view raw,
                                                         std::string_view folded,
                                                         const std::vector<std::string>& tokens) {
    std::array<float, kNumIntentDims> z{};
    z.fill(-0.8f);
    z[static_cast<size_t>(IntentDim::CONVERSATION)] = 0.25f;

    auto add_terms = [&](IntentDim dim, std::initializer_list<std::pair<std::string_view, float>> terms,
                         bool prefix_mode = false) {
        float& s = z[static_cast<size_t>(dim)];
        for (const auto& [t, w] : terms) {
            bool hit = false;
            if (prefix_mode) {
                hit = has_token_prefix(tokens, t);
            } else {
                hit = (t.find(' ') != std::string_view::npos) ? contains_phrase(folded, t)
                                                              : has_exact_token(tokens, t);
            }
            if (hit) s += w;
        }
    };

    // CONVERSATION
    add_terms(IntentDim::CONVERSATION, {
        {"hello", 1.8f}, {"hi", 1.5f}, {"hey", 1.5f}, {"thanks", 1.6f}, {"thank", 1.4f},
        {"merhaba", 1.9f}, {"selam", 1.9f}, {"tesekkur", 1.7f}, {"sagol", 1.6f},
        {"hallo", 1.6f}, {"bonjour", 1.6f}, {"hola", 1.6f}, {"how are you", 2.0f},
    });

    // COMPUTE_MATH
    add_terms(IntentDim::COMPUTE_MATH, {
        {"solve", 1.8f}, {"deriv", 2.2f}, {"integr", 2.2f}, {"eigen", 2.6f}, {"matrix", 2.1f},
        {"linear", 1.1f}, {"equat", 2.1f}, {"polynom", 2.1f}, {"calcul", 1.9f}, {"optim", 1.5f},
        {"minim", 1.2f}, {"maxim", 1.2f}, {"grad", 1.6f}, {"probab", 1.6f}, {"statist", 1.6f},
        {"varian", 1.7f}, {"sine", 1.5f}, {"cosine", 1.5f}, {"tangent", 1.4f}, {"logarithm", 1.5f},
        {"sqrt", 1.7f}, {"limit", 1.4f}, {"ode", 2.2f}, {"fft", 2.1f}, {"determinant", 2.2f},
        {"hesap", 2.0f}, {"turev", 2.4f}, {"coz", 1.9f}, {"denklem", 2.3f}, {"matris", 2.2f},
        {"ozdeger", 2.5f}, {"formul", 1.7f}, {"math", 2.0f}, {"matematik", 2.1f},
        {"convert", 1.3f}, {"donustur", 1.3f}, {"tolerance", 1.3f}, {"root", 1.2f},
    }, true);
    if (folded.find("sin(") != std::string_view::npos ||
        folded.find("cos(") != std::string_view::npos ||
        folded.find("tan(") != std::string_view::npos ||
        folded.find("log(") != std::string_view::npos ||
        folded.find("ln(") != std::string_view::npos ||
        folded.find("exp(") != std::string_view::npos) {
        z[static_cast<size_t>(IntentDim::COMPUTE_MATH)] += 2.2f;
    }

    // CODE_BUILD
    add_terms(IntentDim::CODE_BUILD, {
        {"code", 1.6f}, {"kod", 1.7f}, {"implement", 2.1f}, {"uygula", 1.4f},
        {"function", 1.8f}, {"fonksiyon", 1.8f}, {"class", 1.7f}, {"struct", 1.9f},
        {"algorithm", 1.9f}, {"algoritma", 1.9f}, {"cpp", 2.2f}, {"python", 2.1f},
        {"rust", 1.9f}, {"javascript", 1.9f}, {"typescript", 1.9f}, {"compile", 1.8f},
        {"derle", 1.8f}, {"debug", 2.2f}, {"refactor", 2.0f}, {"parser", 1.9f},
        {"api", 1.4f}, {"script", 1.8f}, {"bug", 1.7f}, {"hata", 1.5f}, {"traceback", 2.6f},
        {"exception", 2.3f}, {"segfault", 2.7f}, {"unittest", 2.0f}, {"regex", 1.8f},
        {"html", 1.4f}, {"css", 1.4f}, {"sql", 1.6f}, {"build", 1.3f}, {"program", 1.6f},
        {"yaz", 0.9f}, {"olustur", 1.0f}, {"fix", 1.4f}, {"duzelt", 1.3f},
    }, true);

    // VISUAL_DESIGN
    add_terms(IntentDim::VISUAL_DESIGN, {
        {"svg", 2.8f}, {"plot", 2.4f}, {"chart", 2.3f}, {"graph", 2.2f}, {"grafik", 2.5f},
        {"diagram", 2.4f}, {"sema", 2.3f}, {"visual", 1.9f}, {"gorsel", 2.0f},
        {"draw", 2.0f}, {"ciz", 2.2f}, {"icon", 2.0f}, {"ikon", 2.0f}, {"logo", 2.1f},
        {"layout", 1.6f}, {"palette", 1.8f}, {"renk", 1.2f}, {"curve", 1.7f}, {"egri", 1.7f},
        {"render", 1.4f}, {"vector", 1.3f}, {"popup", 1.8f}, {"ui", 1.3f}, {"canvas", 1.7f},
        {"histogram", 2.3f}, {"scatter", 2.1f}, {"heatmap", 2.2f},
    }, true);

    // ANIMATION
    add_terms(IntentDim::ANIMATION, {
        {"gif", 3.0f}, {"animat", 2.7f}, {"animasyon", 2.8f}, {"fps", 2.6f},
        {"frame", 1.9f}, {"kare", 1.7f}, {"bounce", 2.2f}, {"orbit", 2.2f},
        {"easing", 2.4f}, {"keyframe", 2.6f}, {"sprite", 1.9f}, {"motion", 1.8f},
        {"looping", 1.5f}, {"transition", 1.4f}, {"spin", 1.6f}, {"pulse", 1.5f},
        {"hareket", 1.5f}, {"donen", 1.8f},
    }, true);

    // GAME_DEV
    add_terms(IntentDim::GAME_DEV, {
        {"game", 2.8f}, {"oyun", 2.9f}, {"snake", 2.8f}, {"yilan", 2.1f},
        {"tetris", 2.9f}, {"pong", 2.8f}, {"chess", 2.6f}, {"satranc", 2.6f},
        {"platformer", 2.8f}, {"arcade", 2.4f}, {"collision", 2.0f}, {"carpisma", 2.0f},
        {"gameplay", 2.6f}, {"scoreboard", 2.0f}, {"roguelike", 2.8f}, {"maze", 2.2f},
        {"flappy", 2.8f}, {"breakout", 2.8f}, {"tic-tac-toe", 2.6f}, {"tictactoe", 2.6f},
    }, true);

    // TEACH_ADAPTIVE
    add_terms(IntentDim::TEACH_ADAPTIVE, {
        {"teach", 2.7f}, {"ogret", 2.8f}, {"learn", 2.2f}, {"ogren", 2.2f},
        {"explain", 2.1f}, {"anlat", 2.3f}, {"acikla", 2.0f}, {"explica", 2.2f},
        {"expliqu", 2.2f}, {"erklar", 2.2f}, {"ensena", 2.4f}, {"tutorial", 2.4f},
        {"lesson", 2.4f}, {"ders", 2.4f}, {"intuition", 2.3f}, {"sezgi", 2.1f},
        {"exercise", 2.0f}, {"alistirma", 2.2f}, {"quiz", 2.2f}, {"prerequisit", 2.3f},
        {"eli5", 2.6f}, {"beginner", 1.8f}, {"understand", 1.6f}, {"anla", 1.5f},
        {"walk me through", 2.3f}, {"step by step", 1.7f}, {"adim adim", 1.8f},
    }, true);

    // KNOWLEDGE_RESEARCH
    add_terms(IntentDim::KNOWLEDGE_RESEARCH, {
        {"research", 2.4f}, {"arastir", 2.4f}, {"compar", 1.8f}, {"karsilastir", 1.9f},
        {"summariz", 2.0f}, {"ozet", 2.0f}, {"difference", 1.8f}, {"fark", 1.6f},
        {"overview", 1.8f}, {"history", 1.5f}, {"tarih", 1.5f}, {"who", 1.2f},
        {"what", 1.0f}, {"why", 1.2f}, {"nedir", 1.8f}, {"neden", 1.6f}, {"nasil", 1.5f},
        {"benchmark", 1.5f}, {"spec", 1.3f}, {"document", 1.5f}, {"reference", 1.6f},
        {"explain", 0.9f}, {"find out", 1.8f}, {"search", 1.7f}, {"lookup", 1.8f},
    }, true);

    // CREATIVE_WRITE
    add_terms(IntentDim::CREATIVE_WRITE, {
        {"poem", 2.8f}, {"poetry", 2.8f}, {"siir", 2.9f}, {"haiku", 3.0f},
        {"story", 2.6f}, {"hikaye", 2.7f}, {"novel", 2.4f}, {"roman", 2.2f},
        {"essay", 2.1f}, {"makale", 1.8f}, {"metaphor", 2.1f}, {"creative", 2.2f},
        {"yaratici", 2.2f}, {"fiction", 2.3f}, {"stanza", 2.5f}, {"kita", 2.3f},
        {"ballad", 2.6f}, {"sonnet", 2.7f}, {"lyric", 2.4f}, {"dialogue", 1.8f},
        {"rhyme", 2.2f}, {"kafiye", 2.2f}, {"narrative", 2.0f},
    }, true);

    // FILE_TOOLS
    add_terms(IntentDim::FILE_TOOLS, {
        {"file", 2.0f}, {"dosya", 2.1f}, {"folder", 2.0f}, {"directory", 2.0f},
        {"klasor", 2.1f}, {"read", 1.5f}, {"oku", 1.4f}, {"save", 1.7f}, {"kaydet", 1.8f},
        {"patch", 1.8f}, {"edit", 1.7f}, {"duzenle", 1.6f}, {"workspace", 1.8f},
        {"path", 1.4f}, {"rename", 1.8f}, {"grep", 1.9f}, {"open", 1.1f},
    }, true);

    // SYSTEM_EXEC
    add_terms(IntentDim::SYSTEM_EXEC, {
        {"run", 1.4f}, {"calistir", 1.9f}, {"shell", 2.4f}, {"terminal", 2.3f},
        {"command", 2.0f}, {"komut", 2.1f}, {"execute", 2.1f}, {"process", 1.6f},
        {"systemctl", 2.4f}, {"docker", 2.2f}, {"git", 2.1f}, {"make", 1.2f},
        {"pytest", 2.4f}, {"cargo", 2.1f}, {"bash", 2.2f}, {"curl", 2.0f},
        {"cpu", 1.2f}, {"memory", 1.0f}, {"benchmark", 1.5f},
    }, true);

    // MEMORY_FOLLOWUP
    add_terms(IntentDim::MEMORY_FOLLOWUP, {
        {"previous", 2.4f}, {"earlier", 2.2f}, {"last", 1.4f}, {"onceki", 2.6f},
        {"demin", 2.4f}, {"instead", 2.2f}, {"yerine", 2.3f}, {"actually", 1.9f},
        {"aslinda", 2.0f}, {"modify", 1.7f}, {"update", 1.6f}, {"tweak", 2.3f},
        {"adjust", 1.7f}, {"change", 1.4f}, {"degistir", 1.7f}, {"guncelle", 1.7f},
        {"ikincisi", 2.4f}, {"birincisi", 2.4f}, {"bunu", 2.2f}, {"onu", 1.9f},
        {"sunu", 2.0f}, {"remember", 2.0f}, {"hatirla", 2.2f}, {"scratch", 2.0f},
        {"correction", 2.4f}, {"duzelt", 1.8f},
    }, true);

    // Structural features
    int math_ops = 0;
    int code_syms = 0;
    int digits = 0;
    bool has_path = false;
    bool has_question = (raw.find('?') != std::string_view::npos);
    bool has_eq = (raw.find('=') != std::string_view::npos);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == '+' || c == '*' || c == '^' || c == '=') ++math_ops;
        if (c == '{' || c == '}' || c == ';' || c == '`') ++code_syms;
        if (is_ascii_digit(c)) ++digits;
        if (c == '/' && i + 1 < raw.size() && std::isalpha(static_cast<unsigned char>(raw[i + 1]))) {
            has_path = true;
        }
    }
    if (folded.find("::") != std::string_view::npos || folded.find("->") != std::string_view::npos ||
        folded.find("#include") != std::string_view::npos || folded.find("def ") != std::string_view::npos) {
        code_syms += 3;
    }
    if (math_ops >= 2 && (digits >= 1 || has_eq)) {
        z[static_cast<size_t>(IntentDim::COMPUTE_MATH)] += std::min(3.0f, 0.7f * static_cast<float>(math_ops));
    }
    if (code_syms >= 2) {
        z[static_cast<size_t>(IntentDim::CODE_BUILD)] += std::min(2.8f, 0.6f * static_cast<float>(code_syms));
    }
    if (has_path || folded.find(".cpp") != std::string_view::npos ||
        folded.find(".hpp") != std::string_view::npos || folded.find(".py") != std::string_view::npos) {
        z[static_cast<size_t>(IntentDim::FILE_TOOLS)] += 1.6f;
    }
    if (has_question) {
        z[static_cast<size_t>(IntentDim::KNOWLEDGE_RESEARCH)] += 0.9f;
        z[static_cast<size_t>(IntentDim::TEACH_ADAPTIVE)] += 0.6f;
    }
    if (raw.find("```") != std::string_view::npos) {
        z[static_cast<size_t>(IntentDim::CODE_BUILD)] += 1.8f;
    }
    // Traceback structural boost
    if (folded.find("error:") != std::string_view::npos ||
        folded.find("traceback") != std::string_view::npos ||
        folded.find("undefined reference") != std::string_view::npos ||
        (folded.find("line ") != std::string_view::npos && folded.find("error") != std::string_view::npos)) {
        z[static_cast<size_t>(IntentDim::CODE_BUILD)] += 2.2f;
    }
    // Dimensions WxH boost visual/animation
    for (size_t i = 0; i + 2 < folded.size(); ++i) {
        if (is_ascii_digit(folded[i]) && folded[i + 1] == 'x' && is_ascii_digit(folded[i + 2])) {
            z[static_cast<size_t>(IntentDim::VISUAL_DESIGN)] += 1.2f;
            break;
        }
    }
    // Mild boost if prompt is very short and pure greeting/chitchat
    if (tokens.size() <= 3 && !has_eq && code_syms == 0 && math_ops == 0) {
        z[static_cast<size_t>(IntentDim::CONVERSATION)] += 0.4f;
    }

    return z;
}

void apply_negation_dampening(std::array<float, kNumIntentDims>& z,
                              const std::vector<PromptConstraint>& negations) {
    auto damp = [&](IntentDim dim, float amount) {
        z[static_cast<size_t>(dim)] -= amount;
    };
    for (const auto& n : negations) {
        if (!n.negated) continue;
        const std::string& k = n.key;
        if (k == "code" || k == "cpp" || k == "python") damp(IntentDim::CODE_BUILD, 4.5f);
        else if (k == "animation" || k == "gif") damp(IntentDim::ANIMATION, 4.8f);
        else if (k == "visual" || k == "svg" || k == "popup") damp(IntentDim::VISUAL_DESIGN, 4.2f);
        else if (k == "game") damp(IntentDim::GAME_DEV, 4.8f);
        else if (k == "file") damp(IntentDim::FILE_TOOLS, 4.0f);
        else if (k == "shell") damp(IntentDim::SYSTEM_EXEC, 4.0f);
        else if (k == "explanation") damp(IntentDim::TEACH_ADAPTIVE, 2.5f);
        else if (k == "math" || k == "formula" ||
                 n.value.find("formul") != std::string::npos ||
                 n.value.find("math") != std::string::npos ||
                 n.value.find("equat") != std::string::npos ||
                 n.value.find("denklem") != std::string::npos) {
            damp(IntentDim::COMPUTE_MATH, 4.2f);
        }
    }
}

std::array<float, kNumIntentDims> softmax_temp(const std::array<float, kNumIntentDims>& z,
                                               float temperature) noexcept {
    const float inv_t = 1.0f / std::max(0.1f, temperature);
    float max_z = z[0];
    for (size_t i = 1; i < kNumIntentDims; ++i) {
        if (z[i] > max_z) max_z = z[i];
    }
    std::array<float, kNumIntentDims> p{};
    float sum = 0.0f;
    for (size_t i = 0; i < kNumIntentDims; ++i) {
        p[i] = std::exp((z[i] - max_z) * inv_t);
        sum += p[i];
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(kNumIntentDims));
    for (size_t i = 0; i < kNumIntentDims; ++i) {
        p[i] *= inv_s;
    }
    return p;
}

inline float sigmoidf(float x) noexcept {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

ExecutionEngine preferred_engine_for(IntentDim d) noexcept {
    switch (d) {
        case IntentDim::COMPUTE_MATH:       return ExecutionEngine::COMPUTE_NATIVE;
        case IntentDim::VISUAL_DESIGN:      return ExecutionEngine::VISUAL_NATIVE;
        case IntentDim::ANIMATION:          return ExecutionEngine::ANIMATION_NATIVE;
        case IntentDim::GAME_DEV:           return ExecutionEngine::GAME_PROJECT_NATIVE;
        case IntentDim::TEACH_ADAPTIVE:     return ExecutionEngine::TEACHING_NATIVE;
        case IntentDim::KNOWLEDGE_RESEARCH: return ExecutionEngine::KNOWLEDGE_RETRIEVAL;
        case IntentDim::FILE_TOOLS:         return ExecutionEngine::TOOL_SANDBOX;
        case IntentDim::SYSTEM_EXEC:        return ExecutionEngine::TOOL_SANDBOX;
        case IntentDim::CODE_BUILD:
        case IntentDim::CREATIVE_WRITE:
        case IntentDim::CONVERSATION:
        case IntentDim::MEMORY_FOLLOWUP:
        default:                            return ExecutionEngine::LLM_AUTOREGRESSIVE;
    }
}

ExecutionBudget budget_for_engine(ExecutionEngine e, bool compound, int loop_depth) noexcept {
    ExecutionBudget b;
    b.recommended_loop_depth = loop_depth;
    switch (e) {
        case ExecutionEngine::COMPUTE_NATIVE:
            b.max_time_ms = 500; b.max_tokens = 0; b.max_retries = 2; b.max_memory_mb = 64; break;
        case ExecutionEngine::VISUAL_NATIVE:
            b.max_time_ms = 1000; b.max_tokens = 0; b.max_retries = 2; b.max_memory_mb = 128; break;
        case ExecutionEngine::ANIMATION_NATIVE:
            b.max_time_ms = 2500; b.max_tokens = 0; b.max_retries = 2; b.max_memory_mb = 192; break;
        case ExecutionEngine::GAME_PROJECT_NATIVE:
            b.max_time_ms = 3500; b.max_tokens = 1024; b.max_retries = 2; b.max_memory_mb = 256; break;
        case ExecutionEngine::TEACHING_NATIVE:
            b.max_time_ms = 2500; b.max_tokens = 768; b.max_retries = 1; b.max_memory_mb = 192; break;
        case ExecutionEngine::KNOWLEDGE_RETRIEVAL:
            b.max_time_ms = 800; b.max_tokens = 0; b.max_retries = 2; b.max_memory_mb = 128; break;
        case ExecutionEngine::TOOL_SANDBOX:
            b.max_time_ms = 5000; b.max_tokens = 256; b.max_retries = 1; b.max_memory_mb = 256; break;
        case ExecutionEngine::VERIFIER_REPAIR:
            b.max_time_ms = 1500; b.max_tokens = 256; b.max_retries = 1; b.max_memory_mb = 128; break;
        case ExecutionEngine::LLM_AUTOREGRESSIVE:
        default:
            b.max_time_ms = compound ? 6000 : 4000;
            b.max_tokens = compound ? 768 : 512;
            b.max_retries = 2;
            b.max_memory_mb = 512;
            break;
    }
    return b;
}

float compute_evc(float expected_gain, const ExecutionBudget& b) noexcept {
    const float cost = 0.25f +
                       (static_cast<float>(b.max_time_ms) / 4000.0f) +
                       (static_cast<float>(b.max_tokens) / 1024.0f) +
                       (static_cast<float>(b.max_memory_mb) / 512.0f) * 0.5f;
    return expected_gain / std::max(0.1f, cost);
}

// ---------------------------------------------------------------------------
// Entity & Coreference Resolution
// ---------------------------------------------------------------------------

std::vector<ResolvedEntity> resolve_entities(std::string_view raw,
                                             std::string_view folded,
                                             const DiscourseMemorySnapshot* discourse) {
    std::vector<ResolvedEntity> out;
    std::unordered_set<std::string> seen;
    auto push_e = [&](std::string surface, std::string canonical, std::string kind,
                      bool from_hist, float conf) {
        const std::string dedup = kind + "|" + canonical;
        if (!seen.insert(dedup).second) return;
        ResolvedEntity e;
        e.surface = std::move(surface);
        e.canonical = std::move(canonical);
        e.kind = std::move(kind);
        e.from_history = from_hist;
        e.confidence = conf;
        out.push_back(std::move(e));
    };

    // URLs
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t h1 = raw.find("http://", pos);
        size_t h2 = raw.find("https://", pos);
        size_t hit = std::min(h1, h2);
        if (hit == std::string_view::npos) break;
        size_t end = hit;
        while (end < raw.size() && !std::isspace(static_cast<unsigned char>(raw[end])) &&
               raw[end] != ')' && raw[end] != '"' && raw[end] != '\'') {
            ++end;
        }
        std::string url(raw.substr(hit, end - hit));
        while (!url.empty() && (url.back() == '.' || url.back() == ',' || url.back() == ';')) {
            url.pop_back();
        }
        push_e(url, url, "url", false, 0.99f);
        pos = end;
    }

    // File paths & extensions
    static constexpr std::string_view kExts[] = {
        ".cpp", ".hpp", ".h", ".c", ".py", ".js", ".ts", ".json", ".svg",
        ".gif", ".html", ".md", ".txt", ".csv", ".sql", ".yvr", ".ylora", ".sh"
    };
    auto is_tok_delim = [](char c) noexcept -> bool {
        return std::isspace(static_cast<unsigned char>(c)) ||
               c == '"' || c == '\'' || c == '(' || c == ',' ||
               c == ';' || c == '`' || c == ')';
    };
    size_t i = 0;
    while (i < raw.size()) {
        while (i < raw.size() && is_tok_delim(raw[i])) {
            ++i;
        }
        const size_t start = i;
        while (i < raw.size() && !is_tok_delim(raw[i])) {
            ++i;
        }
        if (i == start) {
            ++i;
            continue;
        }
        if (i > start) {
            std::string_view tok = raw.substr(start, i - start);
            // Include trailing "()" when immediately following an identifier (symbol detection).
            if (tok.find('(') == std::string_view::npos && i < raw.size() && raw[i] == '(') {
                const size_t close = raw.find(')', i + 1);
                if (close != std::string_view::npos && close - i <= 24) {
                    tok = raw.substr(start, close - start + 1);
                    i = close + 1;
                }
            }
            if (tok.find("http://") == 0 || tok.find("https://") == 0) continue;
            bool is_file = (tok.find('/') != std::string_view::npos && tok.size() > 2 &&
                            tok.find('=') == std::string_view::npos &&
                            tok.find('+') == std::string_view::npos);
            if (!is_file) {
                std::string low = CompositionalPlanner::fold_utf8_lower(tok);
                for (std::string_view ext : kExts) {
                    if (low.size() > ext.size() &&
                        low.compare(low.size() - ext.size(), ext.size(), ext) == 0) {
                        is_file = true;
                        break;
                    }
                }
            }
            if (is_file) {
                std::string s(tok);
                while (!s.empty() && s.back() == '.') s.pop_back();
                push_e(s, s, "file", false, 0.94f);
            } else if (tok.find("::") != std::string_view::npos ||
                       (tok.size() >= 3 && tok.back() == ')' && tok.find('(') != std::string_view::npos)) {
                push_e(std::string(tok), std::string(tok), "symbol", false, 0.88f);
            }
        }
    }

    // Backticked code symbols
    size_t bt = 0;
    while ((bt = raw.find('`', bt)) != std::string_view::npos) {
        if (bt + 2 < raw.size() && raw[bt + 1] == '`' && raw[bt + 2] == '`') {
            const size_t close = raw.find("```", bt + 3);
            if (close == std::string_view::npos) break;
            bt = close + 3;
            continue;
        }
        const size_t close = raw.find('`', bt + 1);
        if (close == std::string_view::npos) break;
        const std::string_view inner = trim_sv(raw.substr(bt + 1, close - bt - 1));
        if (!inner.empty() && inner.size() <= 48) {
            push_e(std::string(inner), std::string(inner), "symbol", false, 0.90f);
        }
        bt = close + 1;
    }

    // Numbers (integers / floats / scientific)
    for (size_t k = 0; k < raw.size(); ++k) {
        if (!is_ascii_digit(raw[k])) continue;
        if (k > 0 && (is_ident_char(raw[k - 1]) || raw[k - 1] == '.')) continue;
        size_t j = k;
        while (j < raw.size() && is_ascii_digit(raw[j])) ++j;
        if (j < raw.size() && raw[j] == '.' && j + 1 < raw.size() && is_ascii_digit(raw[j + 1])) {
            ++j;
            while (j < raw.size() && is_ascii_digit(raw[j])) ++j;
        }
        if (j < raw.size() && (raw[j] == 'e' || raw[j] == 'E')) {
            size_t epos = j + 1;
            if (epos < raw.size() && (raw[epos] == '+' || raw[epos] == '-')) ++epos;
            if (epos < raw.size() && is_ascii_digit(raw[epos])) {
                j = epos;
                while (j < raw.size() && is_ascii_digit(raw[j])) ++j;
            }
        }
        if (j < raw.size() && (raw[j] == 'x' || is_ident_char(raw[j]))) {
            k = j;
            continue;
        }
        std::string num(raw.substr(k, j - k));
        push_e(num, num, "number", false, 0.95f);
        k = j - 1;
    }

    // Math variables (single letter in math context)
    if (raw.find('=') != std::string_view::npos ||
        folded.find("sin(") != std::string_view::npos ||
        folded.find("cos(") != std::string_view::npos || contains_phrase(folded, "solve") ||
        contains_phrase(folded, "plot") || contains_phrase(folded, "deriv")) {
        for (size_t k = 0; k < folded.size(); ++k) {
            const char c = folded[k];
            if (c == 'x' || c == 'y' || c == 'z' || c == 't' || c == 'n') {
                const bool left_ok = (k == 0 || !std::isalpha(static_cast<unsigned char>(folded[k - 1])));
                const bool right_ok = (k + 1 == folded.size() || !std::isalpha(static_cast<unsigned char>(folded[k + 1])));
                if (left_ok && right_ok) {
                    std::string v(1, c);
                    push_e(v, v, "variable", false, 0.80f);
                }
            }
        }
    }

    // Coreference & ordinal resolution against DiscourseMemorySnapshot
    if (discourse != nullptr) {
        auto resolve_artifact_by_kind = [&](std::string_view kind_hint, std::string_view surface) {
            for (auto it = discourse->recent_artifacts.rbegin();
                 it != discourse->recent_artifacts.rend(); ++it) {
                if (kind_hint.empty() || it->kind == kind_hint ||
                    CompositionalPlanner::fold_utf8_lower(it->title).find(kind_hint) != std::string::npos) {
                    push_e(std::string(surface), it->handle.empty() ? it->title : it->handle,
                           "artifact", true, 0.88f);
                    return true;
                }
            }
            return false;
        };

        // Explicit artifact reference phrases
        static constexpr std::pair<std::string_view, std::string_view> kArtRefs[] = {
            {"previous chart", "svg"}, {"last chart", "svg"}, {"that chart", "svg"},
            {"previous plot", "svg"}, {"last plot", "svg"}, {"previous svg", "svg"},
            {"the chart", "svg"}, {"the plot", "svg"}, {"the svg", "svg"},
            {"onceki grafik", "svg"}, {"onceki sema", "svg"},
            {"previous gif", "gif"}, {"last gif", "gif"}, {"previous animation", "gif"},
            {"the gif", "gif"}, {"the animation", "gif"}, {"onceki animasyon", "gif"},
            {"previous html", "html"}, {"the html", "html"}, {"previous page", "html"},
            {"previous game", "game"}, {"the game", "game"}, {"onceki oyun", "game"},
            {"previous code", "code"}, {"the code", "code"}, {"onceki kod", "code"},
            {"previous file", "doc"}, {"onceki dosya", "doc"},
        };
        for (const auto& [phrase, kind] : kArtRefs) {
            if (contains_phrase(folded, phrase)) {
                if (!resolve_artifact_by_kind(kind, phrase)) {
                    resolve_artifact_by_kind("", phrase);
                }
            }
        }

        // Ordinal resolution into numbered_items (fallback to recent_artifacts)
        static constexpr std::pair<std::string_view, size_t> kOrdinals[] = {
            {"the first one", 0}, {"first one", 0}, {"birincisi", 0}, {"ilki", 0},
            {"the second one", 1}, {"second one", 1}, {"ikincisi", 1}, {"ikinciyi", 1},
            {"the third one", 2}, {"third one", 2}, {"ucuncusu", 2}, {"ucuncuyu", 2},
            {"the fourth one", 3}, {"fourth one", 3}, {"dorduncusu", 3},
        };
        for (const auto& [phrase, idx] : kOrdinals) {
            if (contains_phrase(folded, phrase)) {
                if (idx < discourse->numbered_items.size()) {
                    push_e(std::string(phrase), discourse->numbered_items[idx], "concept", true, 0.90f);
                } else if (idx < discourse->recent_artifacts.size()) {
                    const auto& a = discourse->recent_artifacts[idx];
                    push_e(std::string(phrase), a.handle.empty() ? a.title : a.handle, "artifact", true, 0.80f);
                }
            }
        }
        if (contains_phrase(folded, "the last one") || contains_phrase(folded, "sonuncusu")) {
            if (!discourse->numbered_items.empty()) {
                push_e("the last one", discourse->numbered_items.back(), "concept", true, 0.86f);
            } else if (!discourse->recent_artifacts.empty()) {
                const auto& a = discourse->recent_artifacts.back();
                push_e("the last one", a.handle.empty() ? a.title : a.handle, "artifact", true, 0.82f);
            }
        }

        // Generic pronoun anaphora ("it", "that", "this", "bunu", "onu", "onceki")
        static constexpr std::string_view kPronouns[] = {
            "it", "that", "this", "bunu", "onu", "sunu", "onceki"
        };
        for (std::string_view pron : kPronouns) {
            if (contains_phrase(folded, pron)) {
                if (!discourse->recent_artifacts.empty()) {
                    const auto& a = discourse->recent_artifacts.back();
                    push_e(std::string(pron), a.handle.empty() ? a.title : a.handle,
                           "artifact", true, 0.68f);
                } else if (!discourse->recent_entities.empty()) {
                    const auto& e = discourse->recent_entities.back();
                    push_e(std::string(pron), e.canonical, e.kind, true, 0.65f);
                }
                break;
            }
        }

        // Direct mention of prior entities
        for (const auto& re : discourse->recent_entities) {
            std::string low_c = CompositionalPlanner::fold_utf8_lower(re.canonical);
            if (low_c.size() >= 3 && contains_phrase(folded, low_c)) {
                push_e(re.surface, re.canonical, re.kind, true, 0.92f);
            }
        }
        for (const auto& ra : discourse->recent_artifacts) {
            std::string low_t = CompositionalPlanner::fold_utf8_lower(ra.title);
            if (low_t.size() >= 3 && contains_phrase(folded, low_t)) {
                push_e(ra.title, ra.handle.empty() ? ra.title : ra.handle, "artifact", true, 0.94f);
            }
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// Response language estimation for verification
// ---------------------------------------------------------------------------

std::string dominant_text_language(std::string_view raw) {
    const std::string folded = CompositionalPlanner::fold_utf8_lower(raw);
    const auto langs = CompositionalPlanner::detect_languages(raw, folded);
    if (langs.empty()) return "en";
    return langs[0];
}

// Extracts first fenced block matching lang (or empty if absent).
std::string extract_fenced_block(std::string_view text, std::string_view lang_hint) {
    size_t pos = 0;
    while ((pos = text.find("```", pos)) != std::string_view::npos) {
        const size_t nl = text.find('\n', pos + 3);
        if (nl == std::string_view::npos) break;
        std::string tag = CompositionalPlanner::fold_utf8_lower(trim_sv(text.substr(pos + 3, nl - pos - 3)));
        const size_t close = text.find("```", nl + 1);
        if (close == std::string_view::npos) break;
        if (lang_hint.empty() || tag == lang_hint) {
            return std::string(trim_sv(text.substr(nl + 1, close - nl - 1)));
        }
        pos = close + 3;
    }
    return {};
}

// Checks whether a response violates a negated term without falsely penalizing
// explicit compliance disclaimers like "without popup" or "no recursion".
bool response_violates_negation(std::string_view raw_resp,
                                std::string_view folded_resp,
                                const std::vector<ArtifactIR>& artifacts,
                                const PromptConstraint& neg) {
    const std::string& key = neg.key;
    const std::string& val = neg.value;

    // 1. Artifact-level hard violations
    for (const auto& art : artifacts) {
        if (key == "code" && art.kind == "code") return true;
        if (key == "svg" && art.kind == "svg") return true;
        if (key == "gif" && art.kind == "gif") return true;
        if (key == "html" && art.kind == "html") return true;
        if (key == "popup" && art.kind == "html") return true;
        if (key == "animation" && art.kind == "gif") return true;
        if (key == "game" && art.kind == "game") return true;
    }

    // 2. Structural violations
    if (key == "code") {
        if (raw_resp.find("```") != std::string_view::npos) return true;
        if (folded_resp.find("#include") != std::string_view::npos ||
            folded_resp.find("int main(") != std::string_view::npos ||
            contains_phrase(folded_resp, "def ") ||
            folded_resp.find("function(") != std::string_view::npos) {
            return true;
        }
        return false;
    }
    if (key == "emoji") {
        return has_emoji_bytes(raw_resp);
    }
    if (key == "svg") {
        return folded_resp.find("<svg") != std::string_view::npos;
    }
    if (key == "html") {
        return folded_resp.find("<html") != std::string_view::npos ||
               folded_resp.find("<!doctype html") != std::string_view::npos;
    }
    if (key == "json") {
        std::string blk = extract_fenced_block(raw_resp, "json");
        if (!blk.empty()) return true;
        std::string_view t = trim_sv(raw_resp);
        if (!t.empty() && (t.front() == '{' || t.front() == '[')) {
            json::Value parsed;
            if (json::parse(t, parsed, nullptr)) return true;
        }
        return false;
    }

    // 3. Phrase/token check ignoring explicit negation context right before the term.
    auto check_term_violation = [&](std::string_view haystack, std::string_view needle) -> bool {
        if (needle.empty()) return false;
        size_t pos = 0;
        while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
            const bool left_ok = (pos == 0) || !is_ident_char(haystack[pos - 1]);
            const size_t end = pos + needle.size();
            const bool right_ok = (end == haystack.size()) || !is_ident_char(haystack[end]);
            if (left_ok && right_ok) {
                // Check short prefix/suffix disclaimer windows.
                const size_t pre_start = (pos > 28) ? (pos - 28) : 0;
                const std::string_view pre = haystack.substr(pre_start, pos - pre_start);
                const size_t suf_len = std::min<size_t>(24, haystack.size() - end);
                const std::string_view suf = haystack.substr(end, suf_len);
                const bool disclaimed =
                    contains_phrase(pre, "no") || contains_phrase(pre, "without") ||
                    contains_phrase(pre, "not") || contains_phrase(pre, "avoid") ||
                    contains_phrase(pre, "avoiding") || contains_phrase(pre, "never") ||
                    contains_phrase(pre, "skip") || contains_phrase(pre, "excluded") ||
                    contains_phrase(pre, "zero") || contains_phrase(pre, "free of") ||
                    contains_phrase(suf, "olmadan") || contains_phrase(suf, "yok") ||
                    contains_phrase(suf, "kullanilmadi") || contains_phrase(suf, "degil");
                if (!disclaimed) return true;
            }
            pos += 1;
        }
        return false;
    };

    if (check_term_violation(folded_resp, val)) return true;
    // Also check individual key if distinct from phrase value (e.g. "popup" for "popup window")
    if (key.size() >= 3 && key != val && key != "external_deps" && key != "visual") {
        if (check_term_violation(folded_resp, key)) return true;
    }
    for (const auto& art : artifacts) {
        if (!art.text_payload.empty()) {
            const std::string af = CompositionalPlanner::fold_utf8_lower(art.text_payload);
            if (check_term_violation(af, val)) return true;
        }
    }
    return false;
}

size_t count_words(std::string_view s) noexcept {
    size_t count = 0;
    bool in_w = false;
    for (char c : s) {
        const bool ws = std::isspace(static_cast<unsigned char>(c)) != 0;
        if (!ws && !in_w) {
            ++count;
            in_w = true;
        } else if (ws) {
            in_w = false;
        }
    }
    return count;
}

size_t count_lines(std::string_view s) noexcept {
    if (trim_sv(s).empty()) return 0;
    size_t lines = 1;
    for (char c : s) {
        if (c == '\n') ++lines;
    }
    return lines;
}

size_t count_stanzas(std::string_view s) noexcept {
    size_t stanzas = 0;
    bool in_block = false;
    size_t i = 0;
    while (i < s.size()) {
        const size_t nl = s.find('\n', i);
        const std::string_view line = (nl == std::string_view::npos)
                                          ? s.substr(i)
                                          : s.substr(i, nl - i);
        if (!trim_sv(line).empty()) {
            if (!in_block) {
                ++stanzas;
                in_block = true;
            }
        } else {
            in_block = false;
        }
        if (nl == std::string_view::npos) break;
        i = nl + 1;
    }
    return stanzas;
}

size_t count_sentences(std::string_view s) noexcept {
    size_t count = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '.' || c == '!' || c == '?') {
            if (i == 0 || !is_ascii_digit(s[i - 1])) {
                ++count;
            }
        }
    }
    return (count == 0 && !trim_sv(s).empty()) ? 1 : count;
}

bool has_external_html_refs(std::string_view folded_html) noexcept {
    return folded_html.find("src=\"http://") != std::string_view::npos ||
           folded_html.find("src=\"https://") != std::string_view::npos ||
           folded_html.find("src='http://") != std::string_view::npos ||
           folded_html.find("src='https://") != std::string_view::npos ||
           folded_html.find("href=\"http://") != std::string_view::npos ||
           folded_html.find("href=\"https://") != std::string_view::npos ||
           folded_html.find("href='http://") != std::string_view::npos ||
           folded_html.find("href='https://") != std::string_view::npos;
}

} // namespace

// ---------------------------------------------------------------------------
// Static utilities
// ---------------------------------------------------------------------------

std::string CompositionalPlanner::utf8_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = next_utf8_cp(s, i);
        if (cp >= 'A' && cp <= 'Z') {
            out.push_back(static_cast<char>(cp + 32));
        } else if (cp == 0x0130u) { // Turkish İ
            out.push_back('i');
        } else if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) {
            append_utf8_cp(out, cp + 32u);
        } else if (cp == 0x011Eu) { // Ğ -> ğ
            append_utf8_cp(out, 0x011Fu);
        } else if (cp == 0x015Eu) { // Ş -> ş
            append_utf8_cp(out, 0x015Fu);
        } else {
            append_utf8_cp(out, cp);
        }
    }
    return out;
}

std::string CompositionalPlanner::fold_utf8_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = next_utf8_cp(s, i);
        if (cp >= 'A' && cp <= 'Z') {
            out.push_back(static_cast<char>(cp + 32));
            continue;
        }
        switch (cp) {
            // Turkish
            case 0x00C7u: case 0x00E7u: out.push_back('c'); break; // Ç ç
            case 0x011Eu: case 0x011Fu: out.push_back('g'); break; // Ğ ğ
            case 0x0130u: case 0x0131u: out.push_back('i'); break; // İ ı
            case 0x00D6u: case 0x00F6u: out.push_back('o'); break; // Ö ö
            case 0x015Eu: case 0x015Fu: out.push_back('s'); break; // Ş ş
            case 0x00DCu: case 0x00FCu: out.push_back('u'); break; // Ü ü
            // German / French / Spanish common diacritics
            case 0x00DFu: out += "ss"; break;                      // ß
            case 0x00C0u: case 0x00C1u: case 0x00C2u: case 0x00C3u: case 0x00C4u:
            case 0x00E0u: case 0x00E1u: case 0x00E2u: case 0x00E3u: case 0x00E4u:
                out.push_back('a'); break;
            case 0x00C8u: case 0x00C9u: case 0x00CAu: case 0x00CBu:
            case 0x00E8u: case 0x00E9u: case 0x00EAu: case 0x00EBu:
                out.push_back('e'); break;
            case 0x00CCu: case 0x00CDu: case 0x00CEu: case 0x00CFu:
            case 0x00ECu: case 0x00EDu: case 0x00EEu: case 0x00EFu:
                out.push_back('i'); break;
            case 0x00D1u: case 0x00F1u: out.push_back('n'); break; // Ñ ñ
            case 0x00D2u: case 0x00D3u: case 0x00D4u: case 0x00D5u:
            case 0x00F2u: case 0x00F3u: case 0x00F4u: case 0x00F5u:
                out.push_back('o'); break;
            case 0x00D9u: case 0x00DAu: case 0x00DBu:
            case 0x00F9u: case 0x00FAu: case 0x00FBu:
                out.push_back('u'); break;
            case 0x0152u: case 0x0153u: out += "oe"; break;        // Œ œ
            default:
                append_utf8_cp(out, cp);
                break;
        }
    }
    return out;
}

std::vector<std::string> CompositionalPlanner::detect_languages(std::string_view raw_prompt,
                                                                std::string_view folded_prompt) {
    float s_en = 0.0f, s_tr = 0.0f, s_de = 0.0f, s_fr = 0.0f, s_es = 0.0f;

    // 1. Distinctive Unicode codepoints from raw prompt.
    size_t i = 0;
    while (i < raw_prompt.size()) {
        const uint32_t cp = next_utf8_cp(raw_prompt, i);
        if (cp == 0x011Eu || cp == 0x011Fu || cp == 0x0130u || cp == 0x0131u ||
            cp == 0x015Eu || cp == 0x015Fu) {
            s_tr += 2.2f;
        } else if (cp == 0x00DFu) {
            s_de += 2.8f;
        } else if (cp == 0x00C4u || cp == 0x00E4u) {
            s_de += 1.6f;
        } else if (cp == 0x00D6u || cp == 0x00F6u || cp == 0x00DCu || cp == 0x00FCu) {
            s_tr += 0.7f;
            s_de += 0.6f;
        } else if (cp == 0x00C7u || cp == 0x00E7u) {
            s_tr += 0.9f;
            s_fr += 0.9f;
        } else if (cp == 0x00E9u || cp == 0x00E8u || cp == 0x00EAu || cp == 0x00E0u ||
                   cp == 0x00EEu || cp == 0x00F4u || cp == 0x0153u) {
            s_fr += 1.1f;
        } else if (cp == 0x00F1u || cp == 0x00D1u || cp == 0x00BFu || cp == 0x00A1u) {
            s_es += 2.2f;
        } else if (cp == 0x00E1u || cp == 0x00EDu || cp == 0x00F3u || cp == 0x00FAu) {
            s_es += 0.8f;
        }
    }

    // 2. Distinctive lexical markers on folded lowercase.
    const auto toks = tokenize_words(folded_prompt);
    auto score_lex = [&](float& dst, std::initializer_list<std::string_view> words, float w) {
        for (const auto& t : toks) {
            for (std::string_view kw : words) {
                if (t == kw) {
                    dst += w;
                    break;
                }
            }
        }
    };

    score_lex(s_en, {
        "the", "and", "with", "without", "not", "don't", "do", "write", "build",
        "create", "make", "show", "explain", "teach", "plot", "solve", "for",
        "from", "that", "this", "what", "how", "why", "into", "using", "instead",
        "actually", "previous", "please", "code", "file", "words", "under", "function"
    }, 1.0f);

    score_lex(s_tr, {
        "ve", "bir", "icin", "ile", "olmadan", "degil", "ayrica", "sonra", "ama",
        "fakat", "haric", "yap", "yaz", "ciz", "hesapla", "coz", "ogret", "anlat",
        "acikla", "goster", "olustur", "duzelt", "aslinda", "yerine", "bekle",
        "hayir", "onceki", "bunu", "onu", "grafik", "kod", "dosya", "oyun", "siir",
        "turkce", "kullanma", "yapma", "kelime", "kisa", "ozet", "nedir", "nasil", "neden"
    }, 1.25f);

    score_lex(s_de, {
        "und", "der", "die", "das", "ein", "eine", "nicht", "ohne", "bitte",
        "erklare", "schreibe", "erstelle", "berechne", "zeichne", "wie", "warum",
        "fuer", "fur", "mit", "kein", "keine", "deutsch", "oder", "auch"
    }, 1.25f);

    score_lex(s_fr, {
        "et", "le", "la", "les", "des", "une", "pour", "avec", "sans", "pas",
        "bonjour", "merci", "ecris", "explique", "calcule", "dessine", "comment",
        "pourquoi", "francais", "dans", "mais", "aussi", "cree", "montre"
    }, 1.25f);

    score_lex(s_es, {
        "el", "los", "las", "una", "por", "para", "con", "sin", "hola", "gracias",
        "escribe", "explica", "calcula", "dibuja", "como", "porque", "espanol",
        "pero", "tambien", "crea", "muestra", "hacer", "sobre"
    }, 1.25f);

    std::vector<std::pair<std::string, float>> ranked = {
        {"en", s_en}, {"tr", s_tr}, {"de", s_de}, {"fr", s_fr}, {"es", s_es}
    };
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });

    std::vector<std::string> out;
    if (ranked[0].second < 0.9f) {
        out.push_back("en");
        return out;
    }
    out.push_back(ranked[0].first);
    for (size_t k = 1; k < ranked.size(); ++k) {
        // Require a solid secondary signal so stray shared words don't trigger multilingual.
        if (ranked[k].second >= 1.2f && ranked[k].second >= ranked[0].second * 0.25f) {
            out.push_back(ranked[k].first);
        }
    }
    return out;
}

std::vector<std::string> CompositionalPlanner::split_clauses(std::string_view prompt) {
    std::vector<std::string> clauses;
    auto push_clause = [&](std::string_view raw) {
        std::string_view t = trim_sv(raw);
        // Strip leading list markers like "1)", "2.", "- ", "* ", "• ".
        while (!t.empty()) {
            if (t.front() == '-' || t.front() == '*' || t.front() == ';') {
                if (t.size() == 1 || std::isspace(static_cast<unsigned char>(t[1]))) {
                    t.remove_prefix(1);
                    t = trim_sv(t);
                    continue;
                }
            }
            if (t.size() >= 3 && static_cast<unsigned char>(t[0]) == 0xE2u &&
                static_cast<unsigned char>(t[1]) == 0x80u &&
                static_cast<unsigned char>(t[2]) == 0xA2u) { // bullet •
                t.remove_prefix(3);
                t = trim_sv(t);
                continue;
            }
            if (is_ascii_digit(t.front())) {
                size_t k = 0;
                while (k < t.size() && is_ascii_digit(t[k])) ++k;
                if (k < t.size() && (t[k] == ')' || t[k] == '.') &&
                    (k + 1 < t.size() && std::isspace(static_cast<unsigned char>(t[k + 1])))) {
                    t.remove_prefix(k + 1);
                    t = trim_sv(t);
                    continue;
                }
            }
            break;
        }
        while (!t.empty() && (t.back() == ';' || t.back() == ',')) {
            t.remove_suffix(1);
            t = trim_sv(t);
        }
        if (t.size() >= 3) {
            clauses.emplace_back(t);
        }
    };

    const std::string folded = fold_utf8_lower(prompt);
    // Split on top-level delimiters outside quotes/parens/brackets.
    int paren = 0;
    int bracket = 0;
    bool in_sq = false;
    bool in_dq = false;
    bool in_bt = false;
    size_t seg_start = 0;

    auto is_numbered_marker_at = [&](size_t idx) -> bool {
        if (idx == 0) return false;
        if (!std::isspace(static_cast<unsigned char>(prompt[idx - 1]))) return false;
        size_t k = idx;
        if (k >= prompt.size() || !is_ascii_digit(prompt[k])) return false;
        while (k < prompt.size() && is_ascii_digit(prompt[k])) ++k;
        return (k < prompt.size() && (prompt[k] == ')' || prompt[k] == '.') &&
                k + 1 < prompt.size() && std::isspace(static_cast<unsigned char>(prompt[k + 1])));
    };

    // Match conjunctions on original text using UTF-8-aware byte walk or folded alignment.
    // To stay byte-exact, check conjunctions only when outside ASCII-folded shift? Even simpler:
    // keep a helper that checks conjunction word boundaries directly on prompt[i..] case-insensitively
    // for ASCII words and explicit UTF-8 "ayrıca".
    auto match_conj_at = [&](size_t idx) -> size_t {
        if (idx == 0 || !std::isspace(static_cast<unsigned char>(prompt[idx - 1]))) return 0;
        static constexpr std::string_view kConjs[] = {
            "as well as", "additionally", "finally", "ayrıca", "ayrica",
            "also", "then", "plus", "sonra", "and", "ve"
        };
        for (std::string_view c : kConjs) {
            if (idx + c.size() > prompt.size()) continue;
            bool match = true;
            for (size_t k = 0; k < c.size(); ++k) {
                const unsigned char p_ch = static_cast<unsigned char>(prompt[idx + k]);
                const unsigned char c_ch = static_cast<unsigned char>(c[k]);
                if (c_ch < 0x80u) {
                    if (std::tolower(p_ch) != c_ch) { match = false; break; }
                } else {
                    if (p_ch != c_ch) { match = false; break; }
                }
            }
            if (!match) continue;
            const size_t end = idx + c.size();
            if (end < prompt.size() && std::isspace(static_cast<unsigned char>(prompt[end]))) {
                return c.size();
            }
        }
        return 0;
    };

    for (size_t i = 0; i < prompt.size(); ++i) {
        const char ch = prompt[i];
        if (ch == '`' && !in_sq && !in_dq) {
            in_bt = !in_bt;
            continue;
        }
        if (in_bt) continue;
        if (ch == '"' && !in_sq) { in_dq = !in_dq; continue; }
        if (in_dq || in_sq) {
            if (ch == '\'' && in_sq) in_sq = false;
            continue;
        }
        if (ch == '(') { ++paren; continue; }
        if (ch == ')' && paren > 0) { --paren; continue; }
        if (ch == '[') { ++bracket; continue; }
        if (ch == ']' && bracket > 0) { --bracket; continue; }
        if (paren > 0 || bracket > 0) continue;

        if (ch == ';' || ch == '\n') {
            push_clause(prompt.substr(seg_start, i - seg_start));
            seg_start = i + 1;
            continue;
        }
        if (is_numbered_marker_at(i)) {
            if (trim_sv(prompt.substr(seg_start, i - seg_start)).size() >= 3) {
                push_clause(prompt.substr(seg_start, i - seg_start));
                seg_start = i;
            }
            continue;
        }
        const size_t clen = match_conj_at(i);
        if (clen > 0) {
            const std::string_view left = trim_sv(prompt.substr(seg_start, i - seg_start));
            const std::string_view right = trim_sv(prompt.substr(i + clen));
            // Only split if both sides look like real sub-clauses (>= 2 words or >= 10 chars).
            if (left.size() >= 8 && right.size() >= 8 &&
                (count_words(left) >= 2 && count_words(right) >= 2)) {
                push_clause(left);
                seg_start = i + clen;
                i += clen - 1;
            }
        }
    }
    push_clause(prompt.substr(seg_start));
    if (clauses.empty() && !trim_sv(prompt).empty()) {
        clauses.emplace_back(trim_sv(prompt));
    }
    (void)folded;
    return clauses;
}

std::vector<std::string> CompositionalPlanner::compute_topo_order(const std::vector<PlanNode>& nodes,
                                                                  const std::vector<PlanEdge>& edges,
                                                                  bool* had_cycle) {
    if (had_cycle) *had_cycle = false;
    const size_t n = nodes.size();
    std::unordered_map<std::string, size_t> id_to_idx;
    id_to_idx.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        id_to_idx.emplace(nodes[i].id, i);
    }

    std::vector<std::vector<size_t>> adj(n);
    std::vector<size_t> indeg(n, 0);
    for (const auto& e : edges) {
        auto it_u = id_to_idx.find(e.from_node);
        auto it_v = id_to_idx.find(e.to_node);
        if (it_u == id_to_idx.end() || it_v == id_to_idx.end() || it_u->second == it_v->second) {
            continue;
        }
        adj[it_u->second].push_back(it_v->second);
        ++indeg[it_v->second];
    }

    // Deterministic min-heap ordered by node index (preserving priority/declaration order).
    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> q;
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) q.push(i);
    }

    std::vector<std::string> order;
    order.reserve(n);
    std::vector<uint8_t> visited(n, 0);
    while (!q.empty()) {
        const size_t u = q.top();
        q.pop();
        if (visited[u]) continue;
        visited[u] = 1;
        order.push_back(nodes[u].id);
        for (size_t v : adj[u]) {
            if (indeg[v] > 0 && --indeg[v] == 0) {
                q.push(v);
            }
        }
    }

    if (order.size() < n) {
        if (had_cycle) *had_cycle = true;
        for (size_t i = 0; i < n; ++i) {
            if (!visited[i]) {
                order.push_back(nodes[i].id);
            }
        }
    }
    return order;
}

const std::array<std::vector<float>, kNumIntentDims>* CompositionalPlanner::get_intent_prototypes(
    const knowledge::KnowledgeSemanticEncoder* encoder) const {
    if (!encoder || !encoder->valid()) return nullptr;
    std::lock_guard<std::mutex> lock(proto_mu_);
    if (proto_cache_.ready &&
        proto_cache_.owner == encoder &&
        proto_cache_.sem_dim == encoder->sem_dim() &&
        proto_cache_.doc_count == encoder->doc_count()) {
        return &proto_cache_.prototypes;
    }
    proto_cache_.owner = encoder;
    proto_cache_.sem_dim = encoder->sem_dim();
    proto_cache_.doc_count = encoder->doc_count();
    proto_cache_.ready = true;
    for (const auto& def : kIntentPrototypes) {
        auto& vec = proto_cache_.prototypes[static_cast<size_t>(def.dim)];
        vec.clear();
        if (!encoder->encode_query(def.text, vec)) {
            proto_cache_.ready = false;
            return nullptr;
        }
    }
    return &proto_cache_.prototypes;
}

// ---------------------------------------------------------------------------
// Main planner
// ---------------------------------------------------------------------------

PlanDAG CompositionalPlanner::plan(std::string_view prompt,
                                   const DiscourseMemorySnapshot* discourse,
                                   const knowledge::KnowledgeSemanticEncoder* encoder,
                                   bool is_online) const {
    PlanDAG dag;
    dag.original_prompt = std::string(prompt);
    dag.normalized_prompt = fold_utf8_lower(trim_sv(prompt));
    dag.plan_id = "plan_" + util::sha256_hex(prompt).substr(0, 12);

    const std::string& folded = dag.normalized_prompt;
    const auto tokens = tokenize_words(folded);

    // 1. Language detection
    dag.detected_languages = detect_languages(prompt, folded);
    dag.is_multilingual = dag.detected_languages.size() > 1;

    // 2. Clause splitting
    const auto clauses = split_clauses(trim_sv(prompt));
    dag.is_compound = clauses.size() > 1;

    // 3. Correction / Interruption detection
    static constexpr std::string_view kCorrections[] = {
        "actually", "instead", "scratch that", "never mind", "nevermind",
        "i meant", "correction", "fix that", "rather than", "change it to",
        "update it to", "aslinda", "yerine", "duzelt", "hayir", "vazgectim",
        "kastettim"
    };
    static constexpr std::string_view kInterrupts[] = {
        "wait", "stop", "hold on", "pause", "cancel", "abort", "scratch that",
        "bekle", "dur", "iptal"
    };
    for (std::string_view m : kCorrections) {
        if (contains_phrase(folded, m)) { dag.is_correction = true; break; }
    }
    for (std::string_view m : kInterrupts) {
        if (contains_phrase(folded, m)) { dag.is_interruption = true; break; }
    }

    // 4. Negation & typed constraint extraction
    auto negations = extract_negations(folded, dag.detected_languages);
    dag.has_negations = !negations.empty();
    for (auto& n : negations) {
        dag.constraints.push_back(n);
    }
    extract_non_negation_constraints(prompt, folded, negations, dag.detected_languages, dag.constraints);

    // 5. Hybrid intent scoring (lexical + structural + optional semantic + negation dampening)
    auto logits = compute_lexical_logits(prompt, folded, tokens);
    if (const auto* protos = get_intent_prototypes(encoder)) {
        std::vector<float> qvec;
        if (encoder->encode_query(prompt, qvec) && !qvec.empty()) {
            for (size_t d = 0; d < kNumIntentDims; ++d) {
                const auto& pv = (*protos)[d];
                if (pv.size() != qvec.size()) continue;
                float dot = 0.0f;
                for (size_t k = 0; k < qvec.size(); ++k) dot += qvec[k] * pv[k];
                if (dot > 0.0f) logits[d] += 2.2f * dot;
            }
        }
    }
    if (dag.is_correction || dag.is_interruption) {
        logits[static_cast<size_t>(IntentDim::MEMORY_FOLLOWUP)] += 1.6f;
    }
    apply_negation_dampening(logits, negations);

    // Temperature-scaled softmax calibration
    dag.intent_probs = softmax_temp(logits, 1.15f);

    float p1 = -1.0f, p2 = -1.0f;
    size_t best_d = 0;
    float entropy = 0.0f;
    for (size_t d = 0; d < kNumIntentDims; ++d) {
        const float p = dag.intent_probs[d];
        if (p > p1) {
            p2 = p1;
            p1 = p;
            best_d = d;
        } else if (p > p2) {
            p2 = p;
        }
        entropy -= p * std::log(std::max(p, 1e-12f));
    }
    dag.dominant_intent = static_cast<IntentDim>(best_d);
    dag.intent_entropy = entropy;
    dag.intent_margin = std::max(0.0f, p1 - std::max(0.0f, p2));

    // Pre-prefill LoRA hints: [tools, code, multilingual, verify]
    const auto P = [&](IntentDim d) { return dag.intent_probs[static_cast<size_t>(d)]; };
    const float w_tools = std::clamp(
        P(IntentDim::FILE_TOOLS) + P(IntentDim::SYSTEM_EXEC) +
            (is_online ? 0.65f : 0.40f) * P(IntentDim::KNOWLEDGE_RESEARCH),
        0.0f, 1.0f);
    const float w_code = std::clamp(
        P(IntentDim::CODE_BUILD) + 0.8f * P(IntentDim::GAME_DEV) + 0.25f * P(IntentDim::COMPUTE_MATH),
        0.0f, 1.0f);
    const float non_en = (dag.detected_languages.size() == 1 && dag.detected_languages[0] != "en") ? 0.72f : 0.05f;
    const float w_multi = dag.is_multilingual ? 0.92f : non_en;
    const float verify_need = std::clamp(
        P(IntentDim::COMPUTE_MATH) + P(IntentDim::CODE_BUILD) + P(IntentDim::GAME_DEV) +
            0.7f * P(IntentDim::VISUAL_DESIGN) + 0.7f * P(IntentDim::ANIMATION) +
            (dag.has_negations ? 0.20f : 0.0f) + (dag.is_correction ? 0.15f : 0.0f),
        0.0f, 1.0f);
    dag.prefill_lora_weights = {w_tools, w_code, w_multi, verify_need};

    // Deterministic bypass check
    const bool has_creative = sigmoidf(logits[static_cast<size_t>(IntentDim::CREATIVE_WRITE)]) >= 0.55f;
    const bool has_teach = sigmoidf(logits[static_cast<size_t>(IntentDim::TEACH_ADAPTIVE)]) >= 0.55f;
    const bool has_research = sigmoidf(logits[static_cast<size_t>(IntentDim::KNOWLEDGE_RESEARCH)]) >= 0.65f;
    const bool has_code_req = sigmoidf(logits[static_cast<size_t>(IntentDim::CODE_BUILD)]) >= 0.55f;
    const bool pure_det_dom =
        (dag.dominant_intent == IntentDim::COMPUTE_MATH) ||
        (dag.dominant_intent == IntentDim::VISUAL_DESIGN) ||
        (dag.dominant_intent == IntentDim::ANIMATION) ||
        (dag.dominant_intent == IntentDim::GAME_DEV && !has_code_req);
    dag.can_bypass_llm = pure_det_dom && !has_creative && !has_teach && !has_research &&
                         !dag.is_interruption && p1 >= 0.22f;

    // EVC-based loop depth (1 or 2)
    const float norm_entropy = std::clamp(entropy / std::log(static_cast<float>(kNumIntentDims)), 0.0f, 1.0f);
    const float complexity = std::clamp((static_cast<float>(clauses.size()) - 1.0f) * 0.25f +
                                            static_cast<float>(dag.constraints.size()) * 0.06f,
                                        0.0f, 1.0f);
    const float evc_deep = 0.35f * norm_entropy + 0.30f * complexity + 0.35f * verify_need -
                           (dag.can_bypass_llm ? 0.15f : 0.0f);
    dag.recommended_loop_depth = (evc_deep >= 0.42f) ? 2 : 1;

    // Recommended temperature
    if (dag.dominant_intent == IntentDim::COMPUTE_MATH ||
        dag.dominant_intent == IntentDim::FILE_TOOLS ||
        dag.dominant_intent == IntentDim::SYSTEM_EXEC ||
        dag.is_correction) {
        dag.recommended_temperature = 0.20f;
    } else if (dag.dominant_intent == IntentDim::CODE_BUILD) {
        dag.recommended_temperature = 0.28f;
    } else if (dag.dominant_intent == IntentDim::CREATIVE_WRITE) {
        dag.recommended_temperature = 0.78f;
    } else {
        dag.recommended_temperature = 0.50f;
    }

    // 6. Contextual entity & coreference resolution
    dag.entities = resolve_entities(prompt, folded, discourse);

    // 7. Build objectives (explicit per-clause + multi-label + implicit)
    std::vector<std::string> entity_names;
    entity_names.reserve(dag.entities.size());
    for (const auto& e : dag.entities) entity_names.push_back(e.canonical);

    auto add_obj = [&](std::string text, IntentDim intent, float prio, bool implicit) {
        PlanObjective obj;
        obj.id = "obj_" + std::to_string(dag.objectives.size() + 1);
        obj.text = std::move(text);
        obj.primary_intent = intent;
        obj.preferred_engine = preferred_engine_for(intent);
        obj.priority = prio;
        obj.implicit = implicit;
        obj.entities = entity_names;
        dag.objectives.push_back(std::move(obj));
        if (implicit) dag.has_implicit_requests = true;
    };

    // Per-clause primary objectives
    std::unordered_set<int> covered_intents;
    for (size_t ci = 0; ci < clauses.size(); ++ci) {
        const std::string cf = fold_utf8_lower(clauses[ci]);
        const auto ct = tokenize_words(cf);
        auto cl = compute_lexical_logits(clauses[ci], cf, ct);
        apply_negation_dampening(cl, negations);
        size_t best_c = 0;
        for (size_t d = 1; d < kNumIntentDims; ++d) {
            if (cl[d] > cl[best_c]) best_c = d;
        }
        IntentDim cid = static_cast<IntentDim>(best_c);
        // If single clause, align with hybrid dominant intent.
        if (clauses.size() == 1) cid = dag.dominant_intent;
        covered_intents.insert(static_cast<int>(cid));
        add_obj(clauses[ci], cid, 1.0f - 0.05f * static_cast<float>(ci), false);
    }

    // Add strongly activated secondary multi-label intents not yet covered.
    for (size_t d = 0; d < kNumIntentDims; ++d) {
        if (d == static_cast<size_t>(IntentDim::CONVERSATION)) continue;
        if (covered_intents.count(static_cast<int>(d)) > 0) continue;
        if (sigmoidf(logits[d]) >= 0.72f) {
            const IntentDim idim = static_cast<IntentDim>(d);
            add_obj(std::string("Fulfill ") + intent_dim_name(idim) + " requirement", idim, 0.85f, false);
            covered_intents.insert(static_cast<int>(d));
        }
    }

    // Implicit request inference
    const bool has_traceback =
        (folded.find("traceback") != std::string_view::npos ||
         folded.find("segfault") != std::string_view::npos ||
         folded.find("undefined reference") != std::string_view::npos ||
         folded.find("error:") != std::string_view::npos);
    if (has_traceback) {
        add_obj("Diagnose root cause and verify fix", IntentDim::CODE_BUILD, 0.95f, true);
    }
    const bool wants_plot =
        (contains_phrase(folded, "plot") || contains_phrase(folded, "grafik") ||
         contains_phrase(folded, "graph") || contains_phrase(folded, "draw curve")) &&
        !is_negated_target(negations, "visual") && !is_negated_target(negations, "svg");
    if (wants_plot) {
        if (covered_intents.count(static_cast<int>(IntentDim::COMPUTE_MATH)) == 0) {
            add_obj("Evaluate math samples deterministically", IntentDim::COMPUTE_MATH, 0.90f, true);
            covered_intents.insert(static_cast<int>(IntentDim::COMPUTE_MATH));
        }
        if (covered_intents.count(static_cast<int>(IntentDim::VISUAL_DESIGN)) == 0) {
            add_obj("Render verified SVG plot", IntentDim::VISUAL_DESIGN, 0.90f, true);
            covered_intents.insert(static_cast<int>(IntentDim::VISUAL_DESIGN));
        }
    }
    if (covered_intents.count(static_cast<int>(IntentDim::TEACH_ADAPTIVE)) > 0 &&
        !is_negated_target(negations, "explanation")) {
        add_obj("Check prerequisites and generate practice exercises",
                IntentDim::TEACH_ADAPTIVE, 0.82f, true);
        if (!is_negated_target(negations, "visual") &&
            covered_intents.count(static_cast<int>(IntentDim::VISUAL_DESIGN)) == 0 &&
            (contains_phrase(folded, "eigen") || contains_phrase(folded, "matrix") ||
             contains_phrase(folded, "vector") || contains_phrase(folded, "graph") ||
             contains_phrase(folded, "tree") || contains_phrase(folded, "sort"))) {
            add_obj("Create conceptual SVG diagram", IntentDim::VISUAL_DESIGN, 0.78f, true);
            covered_intents.insert(static_cast<int>(IntentDim::VISUAL_DESIGN));
        }
    }
    if (covered_intents.count(static_cast<int>(IntentDim::GAME_DEV)) > 0 &&
        !is_negated_target(negations, "game")) {
        add_obj("Run deterministic simulation & syntax verification",
                IntentDim::CODE_BUILD, 0.88f, true);
    }
    if (covered_intents.count(static_cast<int>(IntentDim::ANIMATION)) > 0 &&
        !is_negated_target(negations, "animation")) {
        add_obj("Verify GIF frame timing and header integrity",
                IntentDim::ANIMATION, 0.85f, true);
    }

    // 8. Build typed PlanNodes & PlanEdges
    std::string fmt_constraint;
    for (const auto& c : dag.constraints) {
        if (c.kind == ConstraintKind::FORMAT) {
            fmt_constraint = c.value;
            break;
        }
    }

    auto make_node = [&](std::string label, ExecutionEngine eng, IntentDim intent,
                         std::string spec, std::string expected_out,
                         float gain) -> std::string {
        PlanNode node;
        node.id = "n" + std::to_string(dag.nodes.size() + 1);
        node.label = std::move(label);
        node.engine = eng;
        node.intent = intent;
        node.action_spec = std::move(spec);
        if (fmt_constraint == "json" && eng == ExecutionEngine::LLM_AUTOREGRESSIVE) {
            node.grammar_id = "json";
        } else if (fmt_constraint == "svg" && eng == ExecutionEngine::VISUAL_NATIVE) {
            node.grammar_id = "svg";
        }
        node.expected_output = std::move(expected_out);
        node.budget = budget_for_engine(eng, dag.is_compound, dag.recommended_loop_depth);
        node.evc_score = compute_evc(gain, node.budget);
        node.state = LifecycleState::PLANNED;
        std::string nid = node.id;
        dag.nodes.push_back(std::move(node));
        return nid;
    };

    auto add_edge = [&](std::string from, std::string to, std::string rel) {
        if (from == to || from.empty() || to.empty()) return;
        PlanEdge e;
        e.from_node = std::move(from);
        e.to_node = std::move(to);
        e.relation = std::move(rel);
        dag.edges.push_back(std::move(e));
    };

    std::string compute_nid, visual_nid, anim_nid, game_nid, retrieve_nid, synth_nid, tool_nid;
    for (const auto& obj : dag.objectives) {
        switch (obj.primary_intent) {
            case IntentDim::COMPUTE_MATH:
                if (compute_nid.empty()) {
                    compute_nid = make_node("Compute & certify math", ExecutionEngine::COMPUTE_NATIVE,
                                            IntentDim::COMPUTE_MATH, obj.text, "math_cert", 0.95f);
                }
                break;
            case IntentDim::VISUAL_DESIGN:
                if (visual_nid.empty()) {
                    visual_nid = make_node("Synthesize SVG visual", ExecutionEngine::VISUAL_NATIVE,
                                           IntentDim::VISUAL_DESIGN, obj.text, "svg", 0.90f);
                }
                break;
            case IntentDim::ANIMATION:
                if (anim_nid.empty()) {
                    anim_nid = make_node("Render GIF animation", ExecutionEngine::ANIMATION_NATIVE,
                                         IntentDim::ANIMATION, obj.text, "gif", 0.88f);
                }
                break;
            case IntentDim::GAME_DEV:
                if (game_nid.empty()) {
                    game_nid = make_node("Assemble game project", ExecutionEngine::GAME_PROJECT_NATIVE,
                                         IntentDim::GAME_DEV, obj.text, "project", 0.92f);
                }
                break;
            case IntentDim::KNOWLEDGE_RESEARCH:
                if (retrieve_nid.empty()) {
                    retrieve_nid = make_node("Retrieve offline knowledge",
                                             ExecutionEngine::KNOWLEDGE_RETRIEVAL,
                                             IntentDim::KNOWLEDGE_RESEARCH,
                                             std::string(is_online ? "online_aware:" : "offline:") + obj.text,
                                             "text", 0.85f);
                }
                break;
            case IntentDim::TEACH_ADAPTIVE:
                if (retrieve_nid.empty()) {
                    retrieve_nid = make_node("Retrieve prerequisites",
                                             ExecutionEngine::KNOWLEDGE_RETRIEVAL,
                                             IntentDim::KNOWLEDGE_RESEARCH,
                                             "offline_prereq:" + obj.text, "text", 0.78f);
                }
                if (synth_nid.empty()) {
                    synth_nid = make_node("Compose adaptive lesson", ExecutionEngine::TEACHING_NATIVE,
                                          IntentDim::TEACH_ADAPTIVE, obj.text, "lesson", 0.88f);
                }
                break;
            case IntentDim::FILE_TOOLS:
            case IntentDim::SYSTEM_EXEC:
                if (tool_nid.empty()) {
                    tool_nid = make_node("Execute sandboxed tool", ExecutionEngine::TOOL_SANDBOX,
                                         obj.primary_intent,
                                         "permission_required:" + obj.text, "text", 0.86f);
                }
                break;
            case IntentDim::CODE_BUILD:
                if (synth_nid.empty()) {
                    synth_nid = make_node("Synthesize code", ExecutionEngine::LLM_AUTOREGRESSIVE,
                                          IntentDim::CODE_BUILD, obj.text,
                                          fmt_constraint.empty() ? "text" : fmt_constraint, 0.86f);
                }
                break;
            case IntentDim::CREATIVE_WRITE:
            case IntentDim::CONVERSATION:
            case IntentDim::MEMORY_FOLLOWUP:
            default:
                if (synth_nid.empty()) {
                    synth_nid = make_node("Synthesize response", ExecutionEngine::LLM_AUTOREGRESSIVE,
                                          obj.primary_intent, obj.text,
                                          fmt_constraint.empty() ? "text" : fmt_constraint, 0.80f);
                }
                break;
        }
    }

    if (dag.nodes.empty()) {
        synth_nid = make_node("Synthesize response", ExecutionEngine::LLM_AUTOREGRESSIVE,
                              dag.dominant_intent, std::string(prompt), "text", 0.75f);
    }

    // Wire hierarchical dependencies: compute -> visual/anim; retrieve -> synth; everything -> verify
    if (!compute_nid.empty() && !visual_nid.empty()) add_edge(compute_nid, visual_nid, "depends_on");
    if (!compute_nid.empty() && !anim_nid.empty()) add_edge(compute_nid, anim_nid, "depends_on");
    if (!retrieve_nid.empty() && !synth_nid.empty()) add_edge(retrieve_nid, synth_nid, "depends_on");
    if (!compute_nid.empty() && !synth_nid.empty() && visual_nid.empty() && anim_nid.empty()) {
        add_edge(compute_nid, synth_nid, "depends_on");
    }
    if (!game_nid.empty() && !synth_nid.empty()) add_edge(game_nid, synth_nid, "refines");
    if (!tool_nid.empty() && !synth_nid.empty()) add_edge(tool_nid, synth_nid, "depends_on");
    if (!retrieve_nid.empty() && synth_nid.empty() && visual_nid.empty() && anim_nid.empty() &&
        compute_nid.empty() && game_nid.empty() && tool_nid.empty()) {
        synth_nid = make_node("Synthesize grounded answer", ExecutionEngine::LLM_AUTOREGRESSIVE,
                              IntentDim::KNOWLEDGE_RESEARCH, std::string(prompt), "text", 0.82f);
        add_edge(retrieve_nid, synth_nid, "depends_on");
    }

    // Add independent verification node when warranted.
    const bool needs_verify_node =
        !compute_nid.empty() || !visual_nid.empty() || !anim_nid.empty() ||
        !game_nid.empty() || !tool_nid.empty() || dag.has_negations ||
        !fmt_constraint.empty() || has_traceback;
    if (needs_verify_node) {
        std::vector<std::string> producers;
        for (const auto& n : dag.nodes) producers.push_back(n.id);
        const std::string ver_nid = make_node("Verify completion & constraints",
                                              ExecutionEngine::VERIFIER_REPAIR,
                                              dag.dominant_intent,
                                              "verify_all_hard_criteria", "verification", 0.96f);
        for (const auto& pid : producers) {
            add_edge(pid, ver_nid, "verifies");
        }
    }

    // 9. Topological order (Kahn's algorithm with cycle guard)
    dag.topo_order = compute_topo_order(dag.nodes, dag.edges, nullptr);

    // 10. Auto-generate objective CompletionCriteria
    auto push_crit = [&](std::string desc, std::string check_type, std::string expected) {
        CompletionCriterion cc;
        cc.id = "crit_" + std::to_string(dag.completion_criteria.size() + 1);
        cc.description = std::move(desc);
        cc.check_type = std::move(check_type);
        cc.expected_value = std::move(expected);
        dag.completion_criteria.push_back(std::move(cc));
    };

    push_crit("Response or artifact payload is non-empty", "non_empty", "true");

    for (const auto& c : dag.constraints) {
        if (c.kind == ConstraintKind::NEGATION && c.hard) {
            push_crit("Respect negation: avoid '" + c.value + "'",
                      "negation_respected", c.key + "|" + c.value);
        } else if (c.kind == ConstraintKind::LANGUAGE && c.hard) {
            push_crit("Output language matches '" + c.value + "'",
                      "language_match", c.value);
        } else if (c.kind == ConstraintKind::FORMAT && c.hard) {
            if (c.value == "json") {
                push_crit("Valid JSON schema/syntax", "schema_valid", "json");
            } else if (c.value == "svg") {
                push_crit("Valid SVG markup", "svg_valid", "svg");
            } else if (c.value == "gif") {
                push_crit("Valid GIF binary artifact", "gif_valid", "gif");
            } else if (c.value == "html") {
                push_crit("Offline self-contained HTML", "html_offline", "html");
            } else {
                push_crit("Format matches '" + c.value + "'", "format_match", c.value);
            }
        } else if (c.kind == ConstraintKind::LENGTH_BUDGET && c.hard) {
            push_crit("Satisfy length budget " + c.key + "=" + c.value,
                      "length_budget", c.key + "=" + c.value);
        }
    }

    if (!visual_nid.empty()) {
        push_crit("SVG visual artifact present", "artifact_present", "svg");
        push_crit("SVG visual artifact verified", "artifact_verified", "svg");
    }
    if (!anim_nid.empty()) {
        push_crit("GIF animation artifact present", "artifact_present", "gif");
        push_crit("GIF animation artifact verified", "artifact_verified", "gif");
    }
    if (!game_nid.empty()) {
        push_crit("Game artifact present", "artifact_present", "game");
        push_crit("Game artifact verified", "artifact_verified", "game");
    }

    dag.overall_state = LifecycleState::PLANNED;
    return dag;
}

// Controlled single-keyword baseline ONLY for ablation eval.
PlanDAG CompositionalPlanner::decompose_keyword_baseline(std::string_view prompt) const {
    PlanDAG dag;
    dag.original_prompt = std::string(prompt);
    dag.normalized_prompt = fold_utf8_lower(trim_sv(prompt));
    dag.plan_id = "base_" + util::sha256_hex(prompt).substr(0, 12);
    dag.detected_languages = {"en"};

    const std::string& f = dag.normalized_prompt;
    IntentDim dom = IntentDim::CONVERSATION;
    if (f.find("gif") != std::string::npos) dom = IntentDim::ANIMATION;
    else if (f.find("game") != std::string::npos) dom = IntentDim::GAME_DEV;
    else if (f.find("svg") != std::string::npos || f.find("plot") != std::string::npos) dom = IntentDim::VISUAL_DESIGN;
    else if (f.find("solve") != std::string::npos || f.find("math") != std::string::npos) dom = IntentDim::COMPUTE_MATH;
    else if (f.find("code") != std::string::npos || f.find("cpp") != std::string::npos) dom = IntentDim::CODE_BUILD;
    else if (f.find("teach") != std::string::npos) dom = IntentDim::TEACH_ADAPTIVE;
    else if (f.find("poem") != std::string::npos) dom = IntentDim::CREATIVE_WRITE;

    dag.dominant_intent = dom;
    dag.intent_probs.fill(0.0f);
    dag.intent_probs[static_cast<size_t>(dom)] = 1.0f;
    dag.intent_entropy = 0.0f;
    dag.intent_margin = 1.0f;

    PlanObjective obj;
    obj.id = "obj_1";
    obj.text = std::string(prompt);
    obj.primary_intent = dom;
    obj.preferred_engine = preferred_engine_for(dom);
    dag.objectives.push_back(obj);

    PlanNode node;
    node.id = "n1";
    node.label = "Single-step baseline";
    node.engine = obj.preferred_engine;
    node.intent = dom;
    node.action_spec = std::string(prompt);
    node.expected_output = "text";
    dag.nodes.push_back(node);
    dag.topo_order = {"n1"};

    CompletionCriterion cc;
    cc.id = "crit_1";
    cc.description = "Response is non-empty";
    cc.check_type = "non_empty";
    cc.expected_value = "true";
    dag.completion_criteria.push_back(cc);
    dag.overall_state = LifecycleState::PLANNED;
    return dag;
}

bool CompositionalPlanner::replan_on_failure(PlanDAG& dag,
                                             std::string_view failed_node_id,
                                             std::string_view error_reason) const {
    auto it = std::find_if(dag.nodes.begin(), dag.nodes.end(),
                           [&](const PlanNode& n) { return n.id == failed_node_id; });
    if (it == dag.nodes.end()) return false;
    if (it->retries_used >= static_cast<int>(it->budget.max_retries)) {
        it->state = LifecycleState::FAILED;
        it->verification_note = "retry_budget_exhausted: " + std::string(error_reason);
        dag.overall_state = LifecycleState::FAILED;
        return false;
    }

    it->state = LifecycleState::FAILED;
    it->retries_used += 1;
    it->verification_note = std::string(error_reason);

    const std::string failed_id = it->id;
    const IntentDim failed_intent = it->intent;
    const ExecutionEngine failed_eng = it->engine;
    const std::string failed_spec = it->action_spec;
    const std::string failed_out = it->expected_output;
    const uint32_t remain_retries = (it->budget.max_retries > static_cast<uint32_t>(it->retries_used))
                                        ? (it->budget.max_retries - static_cast<uint32_t>(it->retries_used))
                                        : 0u;

    // Choose repair/fallback engine: native engine failure -> LLM fallback; else VERIFIER_REPAIR.
    const bool native_engine =
        (failed_eng == ExecutionEngine::COMPUTE_NATIVE ||
         failed_eng == ExecutionEngine::VISUAL_NATIVE ||
         failed_eng == ExecutionEngine::ANIMATION_NATIVE ||
         failed_eng == ExecutionEngine::GAME_PROJECT_NATIVE ||
         failed_eng == ExecutionEngine::TOOL_SANDBOX);
    const ExecutionEngine repair_eng = native_engine
                                           ? ExecutionEngine::LLM_AUTOREGRESSIVE
                                           : ExecutionEngine::VERIFIER_REPAIR;

    PlanNode repair;
    repair.id = failed_id + "_r" + std::to_string(it->retries_used);
    // Guarantee uniqueness even if called repeatedly after restoration.
    size_t suffix = 1;
    auto id_exists = [&](const std::string& cand) {
        return std::any_of(dag.nodes.begin(), dag.nodes.end(),
                           [&](const PlanNode& n) { return n.id == cand; });
    };
    while (id_exists(repair.id)) {
        repair.id = failed_id + "_r" + std::to_string(it->retries_used) + "_" + std::to_string(suffix++);
    }
    repair.label = native_engine ? ("Fallback repair for " + failed_id)
                                 : ("Verify/repair " + failed_id);
    repair.engine = repair_eng;
    repair.intent = failed_intent;
    repair.action_spec = "repair(" + std::string(error_reason) + "): " + failed_spec;
    repair.expected_output = failed_out;
    repair.budget = budget_for_engine(repair_eng, dag.is_compound, 2);
    repair.budget.max_retries = remain_retries;
    repair.evc_score = compute_evc(0.85f, repair.budget);
    repair.state = LifecycleState::PLANNED;
    const std::string repair_id = repair.id;
    dag.nodes.push_back(std::move(repair));

    // Link failed -> repair, and wire repair -> existing downstream dependents of failed.
    std::vector<PlanEdge> new_edges;
    new_edges.push_back({failed_id, repair_id, "refines"});
    for (const auto& e : dag.edges) {
        if (e.from_node == failed_id && e.to_node != repair_id) {
            new_edges.push_back({repair_id, e.to_node, e.relation});
        }
    }
    dag.edges.insert(dag.edges.end(), new_edges.begin(), new_edges.end());

    bool had_cycle = false;
    dag.topo_order = compute_topo_order(dag.nodes, dag.edges, &had_cycle);
    dag.overall_state = had_cycle ? LifecycleState::FAILED : LifecycleState::PLANNED;
    return !had_cycle;
}

VerificationSummary CompositionalPlanner::verify_completion(
    PlanDAG& dag,
    std::string_view response_text,
    const std::vector<ArtifactIR>& artifacts) const {
    VerificationSummary summary;
    const std::string folded_resp = fold_utf8_lower(response_text);
    const std::string trimmed_resp(trim_sv(response_text));

    auto find_art = [&](std::string_view kind) -> const ArtifactIR* {
        for (const auto& a : artifacts) {
            if (a.kind == kind) return &a;
        }
        return nullptr;
    };

    summary.all_hard_passed = true;
    summary.total_criteria = dag.completion_criteria.size();

    for (auto& crit : dag.completion_criteria) {
        crit.satisfied = false;
        crit.evidence.clear();

        if (crit.check_type == "non_empty") {
            if (!trimmed_resp.empty() || !artifacts.empty()) {
                crit.satisfied = true;
                crit.evidence = "chars=" + std::to_string(trimmed_resp.size()) +
                                ", artifacts=" + std::to_string(artifacts.size());
            } else {
                crit.evidence = "empty response and no artifacts";
            }
        } else if (crit.check_type == "negation_respected") {
            const size_t bar = crit.expected_value.find('|');
            PromptConstraint neg;
            neg.kind = ConstraintKind::NEGATION;
            neg.negated = true;
            neg.hard = true;
            if (bar != std::string::npos) {
                neg.key = crit.expected_value.substr(0, bar);
                neg.value = crit.expected_value.substr(bar + 1);
            } else {
                neg.key = crit.expected_value;
                neg.value = crit.expected_value;
            }
            const bool violated = response_violates_negation(response_text, folded_resp, artifacts, neg);
            crit.satisfied = !violated;
            crit.evidence = violated ? ("violation detected for '" + neg.value + "'")
                                     : ("no violation for '" + neg.value + "'");
        } else if (crit.check_type == "language_match") {
            const std::string exp = crit.expected_value;
            if (exp == "bilingual") {
                const auto langs = detect_languages(response_text, folded_resp);
                crit.satisfied = langs.size() >= 2;
                crit.evidence = "detected_count=" + std::to_string(langs.size());
            } else {
                const std::string det = dominant_text_language(response_text);
                crit.satisfied = (!trimmed_resp.empty() && det == exp);
                crit.evidence = "expected=" + exp + ", detected=" + det;
            }
        } else if (crit.check_type == "schema_valid") {
            std::string candidate = extract_fenced_block(response_text, "json");
            if (candidate.empty()) candidate = trimmed_resp;
            json::Value parsed;
            std::string err;
            if (!candidate.empty() && json::parse(candidate, parsed, &err)) {
                crit.satisfied = true;
                crit.evidence = "valid JSON parsed";
            } else {
                crit.evidence = "invalid JSON: " + (err.empty() ? "empty" : err);
            }
        } else if (crit.check_type == "svg_valid") {
            const ArtifactIR* art = find_art("svg");
            const std::string& payload = art ? art->text_payload : trimmed_resp;
            const std::string low = fold_utf8_lower(payload);
            const bool ok = (low.find("<svg") != std::string::npos &&
                             low.find("</svg>") != std::string::npos);
            crit.satisfied = ok;
            crit.evidence = ok ? "svg open/close tags present" : "missing <svg>...</svg>";
        } else if (crit.check_type == "gif_valid") {
            const ArtifactIR* art = find_art("gif");
            bool ok = false;
            if (art && art->binary_payload.size() >= 14) {
                const auto& b = art->binary_payload;
                ok = (b[0] == 'G' && b[1] == 'I' && b[2] == 'F' &&
                      b[3] == '8' && (b[4] == '7' || b[4] == '9') && b[5] == 'a');
            }
            crit.satisfied = ok;
            crit.evidence = ok ? "valid GIF87a/89a header" : "missing or invalid GIF artifact";
        } else if (crit.check_type == "html_offline") {
            const ArtifactIR* art = find_art("html");
            const std::string& payload = art ? art->text_payload : trimmed_resp;
            const std::string low = fold_utf8_lower(payload);
            const bool has_html = (low.find("<html") != std::string::npos ||
                                   low.find("<!doctype html") != std::string::npos);
            const bool ext = has_external_html_refs(low);
            crit.satisfied = has_html && !ext;
            crit.evidence = !has_html ? "missing HTML root"
                                      : (ext ? "external http/https resource ref found"
                                             : "offline HTML valid");
        } else if (crit.check_type == "format_match") {
            const std::string& fmt = crit.expected_value;
            bool ok = false;
            if (fmt == "cpp") {
                ok = (folded_resp.find("#include") != std::string_view::npos ||
                      folded_resp.find("std::") != std::string_view::npos ||
                      folded_resp.find("```cpp") != std::string_view::npos ||
                      folded_resp.find("```c++") != std::string_view::npos);
            } else if (fmt == "python") {
                ok = (contains_phrase(folded_resp, "def") ||
                      contains_phrase(folded_resp, "import") ||
                      folded_resp.find("```python") != std::string_view::npos);
            } else if (fmt == "latex") {
                ok = (response_text.find('$') != std::string_view::npos ||
                      response_text.find("\\[") != std::string_view::npos ||
                      response_text.find("\\begin{") != std::string_view::npos);
            } else if (fmt == "markdown") {
                ok = (response_text.find('#') != std::string_view::npos ||
                      response_text.find("- ") != std::string_view::npos ||
                      response_text.find("| ") != std::string_view::npos);
            } else {
                ok = !trimmed_resp.empty();
            }
            crit.satisfied = ok;
            crit.evidence = ok ? ("format matched " + fmt) : ("missing format cues for " + fmt);
        } else if (crit.check_type == "length_budget") {
            const size_t eq = crit.expected_value.find('=');
            const std::string k = (eq != std::string::npos) ? crit.expected_value.substr(0, eq) : "";
            const std::string vs = (eq != std::string::npos) ? crit.expected_value.substr(eq + 1) : "0";
            size_t target = 0, endp = 0;
            parse_uint_from(vs, 0, target, endp);
            if (k == "max_words") {
                const size_t n = count_words(trimmed_resp);
                crit.satisfied = (n <= target);
                crit.evidence = "words=" + std::to_string(n) + "/" + std::to_string(target);
            } else if (k == "max_lines") {
                const size_t n = count_lines(trimmed_resp);
                crit.satisfied = (n <= target);
                crit.evidence = "lines=" + std::to_string(n) + "/" + std::to_string(target);
            } else if (k == "max_sentences") {
                const size_t n = count_sentences(trimmed_resp);
                crit.satisfied = (n <= target);
                crit.evidence = "sentences=" + std::to_string(n) + "/" + std::to_string(target);
            } else if (k == "stanzas") {
                const size_t n = count_stanzas(trimmed_resp);
                crit.satisfied = (n == target);
                crit.evidence = "stanzas=" + std::to_string(n) + "/" + std::to_string(target);
            } else {
                crit.satisfied = !trimmed_resp.empty() || !artifacts.empty();
                crit.evidence = "metadata budget=" + crit.expected_value;
            }
        } else if (crit.check_type == "artifact_present") {
            const ArtifactIR* art = find_art(crit.expected_value);
            bool inline_svg = (crit.expected_value == "svg" &&
                               folded_resp.find("<svg") != std::string::npos);
            crit.satisfied = (art != nullptr) || inline_svg;
            crit.evidence = crit.satisfied ? ("artifact present: " + crit.expected_value)
                                           : ("missing artifact: " + crit.expected_value);
        } else if (crit.check_type == "artifact_verified") {
            const ArtifactIR* art = find_art(crit.expected_value);
            crit.satisfied = (art != nullptr && art->verified);
            crit.evidence = crit.satisfied ? ("artifact verified: " + art->handle)
                                           : ("artifact not verified: " + crit.expected_value);
        } else {
            crit.satisfied = !trimmed_resp.empty();
            crit.evidence = "default non-empty check";
        }

        if (crit.satisfied) {
            ++summary.passed_criteria;
        } else {
            summary.all_hard_passed = false;
            summary.missing.push_back(crit.description + " (" + crit.evidence + ")");
        }
    }

    dag.overall_state = summary.all_hard_passed ? LifecycleState::VERIFIED : LifecycleState::FAILED;
    std::ostringstream oss;
    oss << (summary.all_hard_passed ? "VERIFIED" : "FAILED") << " "
        << summary.passed_criteria << "/" << summary.total_criteria << " criteria";
    if (!summary.missing.empty()) {
        oss << "; missing: ";
        for (size_t i = 0; i < summary.missing.size(); ++i) {
            if (i > 0) oss << " | ";
            oss << summary.missing[i];
        }
    }
    summary.report = oss.str();
    return summary;
}

} // namespace yaver::cognition
