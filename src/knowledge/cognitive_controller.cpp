#include "knowledge/cognitive_controller.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace yaver::knowledge {

namespace {

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim_sv(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

bool contains_ci(std::string_view hay_lower, std::string_view needle_lower) noexcept {
    return !needle_lower.empty() && hay_lower.find(needle_lower) != std::string_view::npos;
}

bool contains_word(std::string_view hay_lower, std::string_view word) noexcept {
    if (word.empty() || hay_lower.size() < word.size()) return false;
    size_t pos = 0;
    while ((pos = hay_lower.find(word, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(hay_lower[pos - 1]));
        const size_t end = pos + word.size();
        const bool right_ok = (end == hay_lower.size()) || !std::isalnum(static_cast<unsigned char>(hay_lower[end]));
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

bool is_discourse_stopword(std::string_view t) noexcept {
    static const std::unordered_set<std::string_view> kStop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "could", "should",
        "would", "will", "into", "about", "what", "when", "where", "which", "who",
        "how", "why", "does", "did", "doing", "done", "use", "using", "used", "make",
        "just", "than", "then", "there", "their", "them", "they", "our", "out", "all",
        "any", "some", "more", "most", "very", "here", "been", "being", "over", "please",
        "show", "tell", "give", "help", "explain", "check", "find", "search", "open",
        "bir", "ve", "ile", "icin", "bu", "su", "gibi", "daha", "cok", "nasil", "neden",
        "nedir", "var", "yok", "olarak", "kadar", "ama", "veya", "lutfen", "bana", "bunu",
    };
    return kStop.find(t) != kStop.end();
}

std::string format_number_clean(double v) {
    if (!std::isfinite(v)) return "undefined";
    if (std::fabs(v) < 1e-12) v = 0.0;
    const double rounded = std::round(v);
    if (std::fabs(v - rounded) < 1e-9 && std::fabs(v) < 1e15) {
        std::ostringstream oss;
        oss << static_cast<long long>(rounded);
        return oss.str();
    }
    std::ostringstream oss;
    oss << std::setprecision(10) << v;
    std::string s = oss.str();
    // Trim redundant trailing zeros after decimal point
    if (s.find('.') != std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

// Safe recursive-descent arithmetic expression parser with bounded recursion depth.
class MathParser {
public:
    explicit MathParser(std::string_view expr) : s_(expr) {}

    bool parse(double& out) {
        pos_ = 0;
        depth_ = 0;
        has_operator_or_fn_ = false;
        if (!parse_expr(out)) return false;
        skip_ws();
        if (pos_ != s_.size()) return false;
        return std::isfinite(out) && has_operator_or_fn_;
    }

private:
    static constexpr int kMaxDepth = 32;

    void skip_ws() noexcept {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_expr(double& out) {
        if (++depth_ > kMaxDepth) return false;
        if (!parse_term(out)) return false;
        while (true) {
            skip_ws();
            if (pos_ >= s_.size()) break;
            char op = s_[pos_];
            if (op != '+' && op != '-') break;
            ++pos_;
            has_operator_or_fn_ = true;
            double rhs = 0.0;
            if (!parse_term(rhs)) return false;
            out = (op == '+') ? (out + rhs) : (out - rhs);
            if (!std::isfinite(out)) return false;
        }
        --depth_;
        return true;
    }

    bool parse_term(double& out) {
        if (!parse_power(out)) return false;
        while (true) {
            skip_ws();
            if (pos_ >= s_.size()) break;
            char op = s_[pos_];
            if (op == 'x' || op == 'X') {
                // Only treat 'x' as multiply if flanked by spaces or digits
                if (pos_ > 0 && (std::isdigit(static_cast<unsigned char>(s_[pos_ - 1])) ||
                                 s_[pos_ - 1] == ' ' || s_[pos_ - 1] == ')')) {
                    op = '*';
                } else {
                    break;
                }
            }
            if (op != '*' && op != '/' && op != '%') break;
            ++pos_;
            has_operator_or_fn_ = true;
            double rhs = 0.0;
            if (!parse_power(rhs)) return false;
            if (op == '*') out *= rhs;
            else if (op == '/') {
                if (std::fabs(rhs) < 1e-15) return false;
                out /= rhs;
            } else {
                if (std::fabs(rhs) < 1e-15) return false;
                out = std::fmod(out, rhs);
            }
            if (!std::isfinite(out)) return false;
        }
        return true;
    }

    bool parse_power(double& out) {
        if (!parse_unary(out)) return false;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '^') {
            ++pos_;
            has_operator_or_fn_ = true;
            double exp_v = 0.0;
            if (!parse_power(exp_v)) return false;
            if (std::fabs(exp_v) > 1000.0) return false;
            out = std::pow(out, exp_v);
            return std::isfinite(out);
        }
        if (pos_ + 1 < s_.size() && s_[pos_] == '*' && s_[pos_ + 1] == '*') {
            pos_ += 2;
            has_operator_or_fn_ = true;
            double exp_v = 0.0;
            if (!parse_power(exp_v)) return false;
            if (std::fabs(exp_v) > 1000.0) return false;
            out = std::pow(out, exp_v);
            return std::isfinite(out);
        }
        return true;
    }

    bool parse_unary(double& out) {
        skip_ws();
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
            char sign = s_[pos_++];
            if (!parse_unary(out)) return false;
            if (sign == '-') out = -out;
            return true;
        }
        if (!parse_primary(out)) return false;
        // Postfix factorial n! (bounded to integers 0..20)
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '!') {
            ++pos_;
            has_operator_or_fn_ = true;
            const double r = std::round(out);
            if (out < 0.0 || out > 20.0 || std::fabs(out - r) > 1e-9) return false;
            double f = 1.0;
            for (int i = 2; i <= static_cast<int>(r); ++i) f *= static_cast<double>(i);
            out = f;
        }
        return true;
    }

    bool parse_primary(double& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;

        if (s_[pos_] == '(') {
            ++pos_;
            if (!parse_expr(out)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ')') return false;
            ++pos_;
            return true;
        }

        // Hex literal 0x... or binary literal 0b...
        if (pos_ + 2 < s_.size() && s_[pos_] == '0' && (s_[pos_ + 1] == 'x' || s_[pos_ + 1] == 'X')) {
            pos_ += 2;
            size_t start = pos_;
            unsigned long long val = 0;
            while (pos_ < s_.size() && std::isxdigit(static_cast<unsigned char>(s_[pos_]))) {
                char c = s_[pos_++];
                unsigned d = std::isdigit(static_cast<unsigned char>(c))
                                 ? static_cast<unsigned>(c - '0')
                                 : static_cast<unsigned>(std::tolower(static_cast<unsigned char>(c)) - 'a' + 10);
                if (val > (std::numeric_limits<unsigned long long>::max() >> 4)) return false;
                val = (val << 4) | d;
            }
            if (pos_ == start) return false;
            out = static_cast<double>(val);
            has_operator_or_fn_ = true;
            return true;
        }
        if (pos_ + 2 < s_.size() && s_[pos_] == '0' && (s_[pos_ + 1] == 'b' || s_[pos_ + 1] == 'B')) {
            pos_ += 2;
            size_t start = pos_;
            unsigned long long val = 0;
            while (pos_ < s_.size() && (s_[pos_] == '0' || s_[pos_] == '1')) {
                if (pos_ - start >= 62) return false;
                val = (val << 1) | static_cast<unsigned long long>(s_[pos_++] - '0');
            }
            if (pos_ == start) return false;
            out = static_cast<double>(val);
            has_operator_or_fn_ = true;
            return true;
        }

        // Number literal
        if (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.') {
            size_t start = pos_;
            bool seen_dot = false;
            while (pos_ < s_.size()) {
                char c = s_[pos_];
                if (std::isdigit(static_cast<unsigned char>(c))) {
                    ++pos_;
                } else if (c == '.' && !seen_dot) {
                    seen_dot = true;
                    ++pos_;
                } else if (c == ',' && pos_ + 3 < s_.size() &&
                           std::isdigit(static_cast<unsigned char>(s_[pos_ + 1]))) {
                    ++pos_;
                } else {
                    break;
                }
            }
            std::string num;
            num.reserve(pos_ - start);
            for (size_t i = start; i < pos_; ++i) {
                if (s_[i] != ',') num.push_back(s_[i]);
            }
            try {
                size_t used = 0;
                out = std::stod(num, &used);
                return used == num.size() && std::isfinite(out);
            } catch (...) {
                return false;
            }
        }

        // Named constants or functions
        if (std::isalpha(static_cast<unsigned char>(s_[pos_]))) {
            size_t start = pos_;
            while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_')) {
                ++pos_;
            }
            const std::string ident = lower_ascii(s_.substr(start, pos_ - start));
            if (ident == "pi") { out = 3.14159265358979323846; has_operator_or_fn_ = true; return true; }
            if (ident == "e")  { out = 2.71828182845904523536; has_operator_or_fn_ = true; return true; }

            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '(') return false;
            ++pos_;
            double arg = 0.0;
            if (!parse_expr(arg)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ')') return false;
            ++pos_;
            has_operator_or_fn_ = true;

            if (ident == "sqrt") { if (arg < 0.0) return false; out = std::sqrt(arg); return true; }
            if (ident == "abs")  { out = std::fabs(arg); return true; }
            if (ident == "sin")  { out = std::sin(arg); return true; }
            if (ident == "cos")  { out = std::cos(arg); return true; }
            if (ident == "tan")  { out = std::tan(arg); return std::isfinite(out); }
            if (ident == "ln" || ident == "log") { if (arg <= 0.0) return false; out = std::log(arg); return true; }
            if (ident == "log10") { if (arg <= 0.0) return false; out = std::log10(arg); return true; }
            if (ident == "log2")  { if (arg <= 0.0) return false; out = std::log2(arg); return true; }
            if (ident == "exp")   { if (arg > 700.0) return false; out = std::exp(arg); return std::isfinite(out); }
            if (ident == "floor") { out = std::floor(arg); return true; }
            if (ident == "ceil")  { out = std::ceil(arg); return true; }
            if (ident == "round") { out = std::round(arg); return true; }
            return false;
        }
        return false;
    }

    std::string_view s_;
    size_t pos_ = 0;
    int depth_ = 0;
    bool has_operator_or_fn_ = false;
};

std::string normalize_sentence_for_dedup(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool prev_sp = true;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_sp = false;
        } else if (!prev_sp) {
            out.push_back(' ');
            prev_sp = true;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

float normalized_word_jaccard(std::string_view a, std::string_view b) noexcept {
    auto split_words = [](std::string_view s) {
        std::unordered_set<std::string_view> ws;
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && s[i] == ' ') ++i;
            size_t j = i;
            while (j < s.size() && s[j] != ' ') ++j;
            if (j > i) ws.insert(s.substr(i, j - i));
            i = j;
        }
        return ws;
    };
    const auto sa = split_words(a);
    const auto sb = split_words(b);
    if (sa.empty() || sb.empty()) return 0.0f;
    size_t inter = 0;
    for (auto w : sa) {
        if (sb.find(w) != sb.end()) ++inter;
    }
    const size_t uni = sa.size() + sb.size() - inter;
    return uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.0f;
}

std::string strip_lead_wrapper(std::string_view raw, const std::vector<std::string_view>& prefixes) {
    std::string cur = trim_sv(raw);
    for (int pass = 0; pass < 3; ++pass) {
        std::string lo = lower_ascii(cur);
        bool changed = false;
        for (auto p : prefixes) {
            if (lo.size() > p.size() && lo.rfind(p, 0) == 0) {
                char next = lo[p.size()];
                if (std::isspace(static_cast<unsigned char>(next)) || next == ':' || next == '?' || next == ',') {
                    cur = trim_sv(std::string_view(cur).substr(p.size()));
                    if (!cur.empty() && (cur[0] == ':' || cur[0] == ',')) cur = trim_sv(std::string_view(cur).substr(1));
                    changed = true;
                    break;
                }
            }
        }
        if (!changed) break;
    }
    return cur;
}

} // namespace

void CognitiveController::reset_discourse() {
    std::lock_guard<std::mutex> lk(mu_);
    history_.clear();
}

bool CognitiveController::detect_turkish(std::string_view text) noexcept {
    // Check Turkish UTF-8 characters (ç/Ç, ğ/Ğ, ı/İ, ö/Ö, ş/Ş, ü/Ü) or high-confidence Turkish words.
    for (size_t i = 0; i + 1 < text.size(); ++i) {
        const uint8_t b0 = static_cast<uint8_t>(text[i]);
        const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
        if ((b0 == 0xC4 && (b1 == 0xB0 || b1 == 0xB1 || b1 == 0x9E || b1 == 0x9F)) ||
            (b0 == 0xC5 && (b1 == 0x9E || b1 == 0x9F)) ||
            (b0 == 0xC3 && (b1 == 0x87 || b1 == 0xA7 || b1 == 0x96 || b1 == 0xB6 || b1 == 0x9C || b1 == 0xBC))) {
            return true;
        }
    }
    const std::string lo = lower_ascii(text);
    int tr_hits = 0;
    for (std::string_view w : {"nedir", "nasil", "neden", "hesapla", "acikla", "ornek",
                               "dosya", "internette", "merhaba", "selam", "tesekkur",
                               "kac", "eder", "bunu", "sunu", "rengini", "hizli"}) {
        if (contains_word(lo, w)) ++tr_hits;
    }
    return tr_hits >= 1;
}

std::vector<std::string> CognitiveController::extract_topic_terms(std::string_view text, size_t max_terms) {
    std::vector<std::string> raw;
    tokenize_knowledge_text(text, raw);
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    for (const auto& t : raw) {
        if (t.size() < 2 || is_discourse_stopword(t)) continue;
        if (seen.insert(t).second) {
            out.push_back(t);
            if (out.size() >= max_terms) break;
        }
    }
    return out;
}

std::vector<std::string> CognitiveController::extract_entities(std::string_view text, size_t max_items) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    size_t i = 0;
    while (i < text.size() && out.size() < max_items) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        size_t j = i;
        while (j < text.size() && !std::isspace(static_cast<unsigned char>(text[j]))) ++j;
        if (j > i) {
            std::string tok(text.substr(i, j - i));
            while (!tok.empty() && std::string_view(".,;:!?\"'()[]{}<>`").find(tok.back()) != std::string_view::npos) {
                tok.pop_back();
            }
            while (!tok.empty() && std::string_view("\"'([{<`").find(tok.front()) != std::string_view::npos) {
                tok.erase(tok.begin());
            }
            const bool is_path = tok.find('/') != std::string::npos || tok.find(".cpp") != std::string::npos ||
                                 tok.find(".hpp") != std::string::npos || tok.find(".py") != std::string::npos ||
                                 tok.find(".md") != std::string::npos || tok.find(".json") != std::string::npos;
            const bool is_url = tok.rfind("http://", 0) == 0 || tok.rfind("https://", 0) == 0;
            const bool is_ident = tok.find('_') != std::string::npos || tok.find("::") != std::string::npos;
            if ((is_path || is_url || is_ident) && tok.size() >= 3 && tok.size() <= 120) {
                if (seen.insert(tok).second) out.push_back(std::move(tok));
            }
        }
        i = j;
    }
    return out;
}

std::vector<std::string> CognitiveController::extract_list_items(std::string_view assistant_text, size_t max_items) {
    std::vector<std::string> items;
    std::istringstream iss{std::string(assistant_text)};
    std::string line;
    while (std::getline(iss, line) && items.size() < max_items) {
        std::string tr = trim_sv(line);
        if (tr.size() < 5) continue;
        // Match "1. ...", "2) ...", "- ...", "* ..."
        bool is_item = false;
        size_t body_pos = 0;
        if ((tr[0] == '-' || tr[0] == '*') && tr[1] == ' ') {
            is_item = true;
            body_pos = 2;
        } else if (std::isdigit(static_cast<unsigned char>(tr[0]))) {
            size_t d = 0;
            while (d < tr.size() && std::isdigit(static_cast<unsigned char>(tr[d]))) ++d;
            if (d < tr.size() && (tr[d] == '.' || tr[d] == ')') && d + 1 < tr.size() && tr[d + 1] == ' ') {
                is_item = true;
                body_pos = d + 2;
            }
        }
        if (is_item) {
            std::string item = trim_sv(std::string_view(tr).substr(body_pos));
            if (item.size() > 96) item.resize(96);
            if (!item.empty()) items.push_back(std::move(item));
        }
    }
    return items;
}

void CognitiveController::seed_from_turn(std::string_view user_query, std::string_view assistant_reply) {
    if (user_query.empty()) return;
    TurnPlan dummy;
    dummy.original_query = std::string(user_query);
    dummy.rewritten_query = std::string(user_query);
    record_turn(dummy, assistant_reply);
}

bool CognitiveController::try_solve_math_directly(std::string_view query, std::string& out_answer) {
    out_answer.clear();
    std::string q = trim_sv(query);
    if (q.empty() || q.size() > 160) return false;
    // Never hijack multi-line, code, or file/URL questions
    if (q.find('\n') != std::string::npos || q.find("http") != std::string::npos ||
        (q.find('/') != std::string::npos && q.find(".cpp") != std::string::npos)) {
        return false;
    }

    const std::string lo_full = lower_ascii(q);
    // Reject explanatory / conceptual / coding prompts
    for (std::string_view guard : {"explain", "why", "proof", "prove", "derive", "code", "python",
                                   "c++", "function", "algorithm", "complexity", "popup", "html",
                                   "chart", "plot", "graph", "search", "file", "acikla", "neden",
                                   "kod", "ornek", "program"}) {
        if (contains_word(lo_full, guard)) return false;
    }

    // Strip polite wrappers & trailing question mark / equals sign
    std::string body = strip_lead_wrapper(q, {
        "what is", "what's", "calculate", "compute", "evaluate", "solve", "convert",
        "hesapla", "kac eder", "sonucu nedir", "sonuc"
    });
    while (!body.empty() && (body.back() == '?' || body.back() == '=' || body.back() == ' ')) {
        body.pop_back();
    }
    body = trim_sv(body);
    if (body.empty()) return false;

    const std::string lo = lower_ascii(body);

    // 1. Percentage pattern: "<A>% of <B>"
    {
        size_t pct = lo.find("% of ");
        if (pct != std::string::npos) {
            try {
                size_t u1 = 0, u2 = 0;
                const std::string left = trim_sv(std::string_view(lo).substr(0, pct));
                const std::string right = trim_sv(std::string_view(lo).substr(pct + 5));
                const double a = std::stod(left, &u1);
                const double b = std::stod(right, &u2);
                if (u1 == left.size() && u2 == right.size() && std::isfinite(a) && std::isfinite(b)) {
                    const double val = (a / 100.0) * b;
                    out_answer = format_number_clean(a) + "% of " + format_number_clean(b) +
                                 " = " + format_number_clean(val);
                    return true;
                }
            } catch (...) {}
        }
    }

    // 2. Base conversion pattern: "<N> to/in hex|binary|bin|decimal|dec|octal"
    {
        size_t sep = lo.find(" to ");
        size_t sep_len = 4;
        if (sep == std::string::npos) { sep = lo.find(" in "); sep_len = 4; }
        if (sep != std::string::npos) {
            const std::string lhs = trim_sv(std::string_view(lo).substr(0, sep));
            const std::string rhs = trim_sv(std::string_view(lo).substr(sep + sep_len));
            auto parse_int = [](const std::string& s, long long& v) -> bool {
                if (s.empty()) return false;
                try {
                    size_t used = 0;
                    if (s.rfind("0x", 0) == 0) v = std::stoll(s.substr(2), &used, 16), used += 2;
                    else if (s.rfind("0b", 0) == 0) v = std::stoll(s.substr(2), &used, 2), used += 2;
                    else v = std::stoll(s, &used, 10);
                    return used == s.size();
                } catch (...) { return false; }
            };
            long long iv = 0;
            if (parse_int(lhs, iv)) {
                if (rhs == "hex" || rhs == "hexadecimal") {
                    std::ostringstream oss;
                    oss << lhs << " in hexadecimal = 0x" << std::uppercase << std::hex
                        << static_cast<unsigned long long>(iv);
                    out_answer = oss.str();
                    return true;
                }
                if (rhs == "bin" || rhs == "binary") {
                    unsigned long long u = static_cast<unsigned long long>(iv);
                    std::string bits;
                    if (u == 0) bits = "0";
                    else {
                        while (u > 0) { bits.push_back((u & 1ULL) ? '1' : '0'); u >>= 1; }
                        std::reverse(bits.begin(), bits.end());
                    }
                    out_answer = lhs + " in binary = 0b" + bits;
                    return true;
                }
                if (rhs == "dec" || rhs == "decimal") {
                    out_answer = lhs + " in decimal = " + std::to_string(iv);
                    return true;
                }
                if (rhs == "oct" || rhs == "octal") {
                    std::ostringstream oss;
                    oss << lhs << " in octal = 0o" << std::oct << static_cast<unsigned long long>(iv);
                    out_answer = oss.str();
                    return true;
                }
            }

            // 3. Common physical / storage unit conversions: "<num> <u1> to <u2>"
            size_t sp = lhs.find(' ');
            if (sp != std::string::npos) {
                try {
                    size_t used = 0;
                    const std::string nstr = trim_sv(std::string_view(lhs).substr(0, sp));
                    const std::string u1 = trim_sv(std::string_view(lhs).substr(sp + 1));
                    const double val = std::stod(nstr, &used);
                    if (used == nstr.size() && std::isfinite(val)) {
                        double res = 0.0;
                        bool matched = true;
                        if ((u1 == "km") && (rhs == "mi" || rhs == "miles")) res = val * 0.621371192;
                        else if ((u1 == "mi" || u1 == "miles") && rhs == "km") res = val * 1.609344;
                        else if ((u1 == "kg") && (rhs == "lb" || rhs == "lbs" || rhs == "pounds")) res = val * 2.20462262;
                        else if ((u1 == "lb" || u1 == "lbs" || u1 == "pounds") && rhs == "kg") res = val * 0.45359237;
                        else if ((u1 == "c" || u1 == "celsius") && (rhs == "f" || rhs == "fahrenheit")) res = val * 9.0 / 5.0 + 32.0;
                        else if ((u1 == "f" || u1 == "fahrenheit") && (rhs == "c" || rhs == "celsius")) res = (val - 32.0) * 5.0 / 9.0;
                        else if ((u1 == "c" || u1 == "celsius") && (rhs == "k" || rhs == "kelvin")) res = val + 273.15;
                        else if ((u1 == "mb") && rhs == "gb") res = val / 1024.0;
                        else if ((u1 == "gb") && rhs == "mb") res = val * 1024.0;
                        else if ((u1 == "gb") && rhs == "tb") res = val / 1024.0;
                        else if ((u1 == "tb") && rhs == "gb") res = val * 1024.0;
                        else if ((u1 == "m" || u1 == "meters") && (rhs == "ft" || rhs == "feet")) res = val * 3.2808399;
                        else if ((u1 == "ft" || u1 == "feet") && (rhs == "m" || rhs == "meters")) res = val * 0.3048;
                        else matched = false;
                        if (matched) {
                            out_answer = format_number_clean(val) + " " + u1 + " = " +
                                         format_number_clean(res) + " " + rhs;
                            return true;
                        }
                    }
                } catch (...) {}
            }
        }
    }

    // 4. General pure arithmetic expression via safe recursive-descent parser
    double val = 0.0;
    MathParser parser(body);
    if (parser.parse(val)) {
        out_answer = body + " = " + format_number_clean(val);
        return true;
    }
    return false;
}

TurnPlan CognitiveController::plan_turn(std::string_view user_query,
                                        bool is_online,
                                        const ActivePopupState& active_popup,
                                        const KnowledgeSemanticEncoder* sem_enc,
                                        const std::array<float, 4>* bg_source_priors) const {
    TurnPlan plan;
    plan.original_query = trim_sv(user_query);
    plan.rewritten_query = plan.original_query;
    plan.is_turkish = detect_turkish(plan.original_query);

    if (plan.original_query.empty()) return plan;

    // 1. Fast deterministic math/conversion path (zero hallucination, <0.1 ms)
    if (try_solve_math_directly(plan.original_query, plan.direct_answer)) {
        plan.has_direct_answer = true;
        plan.recommended_loop_depth = 1;
        return plan;
    }

    const std::string lo = lower_ascii(plan.original_query);
    std::vector<std::string> qtoks;
    tokenize_knowledge_text(plan.original_query, qtoks);

    // 2. Inspect rolling discourse state for follow-up / coreference resolution
    DiscourseTurnSummary prev{};
    bool has_prev = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!history_.empty()) {
            prev = history_.back();
            has_prev = true;
        }
    }

    // Check explicit popup cancellation ("no popup", "just text", "don't open popup")
    plan.cancel_popup =
        contains_ci(lo, "no popup") || contains_ci(lo, "don't open") ||
        contains_ci(lo, "do not open") || contains_ci(lo, "just text") ||
        contains_ci(lo, "in text only") || contains_ci(lo, "popup acma");

    // Detect anaphoric / elliptical follow-up signals (English + Turkish)
    bool has_anaphora = false;
    for (std::string_view p : {"it", "that", "this", "them", "those", "same", "instead",
                               "more", "elaborate", "continue", "again", "deeper",
                               "bunu", "sunu", "onu", "aynisini", "devam", "daha"}) {
        if (contains_word(lo, p)) { has_anaphora = true; break; }
    }
    const bool very_short_question =
        qtoks.size() <= 5 &&
        (contains_word(lo, "why") || contains_word(lo, "how") || contains_word(lo, "what") ||
         contains_word(lo, "example") || contains_word(lo, "faster") || contains_word(lo, "better") ||
         contains_word(lo, "neden") || contains_word(lo, "nasil") || contains_word(lo, "ornek"));

    // Ordinal list reference ("first one", "second one", "third one", "#2", "ikincisi")
    int ordinal_ref = -1;
    if (contains_ci(lo, "first one") || contains_ci(lo, "#1") || contains_ci(lo, "birincisi")) ordinal_ref = 0;
    else if (contains_ci(lo, "second one") || contains_ci(lo, "#2") || contains_ci(lo, "ikincisi")) ordinal_ref = 1;
    else if (contains_ci(lo, "third one") || contains_ci(lo, "#3") || contains_ci(lo, "ucuncusu")) ordinal_ref = 2;

    if (has_prev && (very_short_question || ordinal_ref >= 0 || (has_anaphora && qtoks.size() <= 14))) {
        plan.is_followup = true;
        std::ostringstream rw;
        rw << plan.original_query;

        std::string anchor;
        if (ordinal_ref >= 0 && static_cast<size_t>(ordinal_ref) < prev.list_items.size()) {
            anchor = prev.list_items[static_cast<size_t>(ordinal_ref)];
            rw << " (" << anchor << ")";
        } else {
            // Append up to 5 highest-signal topic terms / entities from prior turn
            size_t added = 0;
            std::ostringstream aoss;
            for (const auto& e : prev.entities) {
                if (lo.find(lower_ascii(e)) == std::string::npos) {
                    if (added > 0) aoss << ' ';
                    aoss << e;
                    if (++added >= 2) break;
                }
            }
            for (const auto& t : prev.topic_terms) {
                if (lo.find(t) == std::string::npos) {
                    if (added > 0) aoss << ' ';
                    aoss << t;
                    if (++added >= 5) break;
                }
            }
            anchor = aoss.str();
            if (!anchor.empty()) rw << " " << anchor;
        }
        plan.rewritten_query = rw.str();

        std::ostringstream hint;
        hint << "[Follow-up Anchor] Prior topic: \"" << prev.user_query.substr(0, 120) << "\"";
        if (!anchor.empty()) hint << " | Referent: " << anchor;
        if (!prev.last_tool_name.empty()) hint << " | Last tool: " << prev.last_tool_name;
        plan.discourse_hint = hint.str();
    }

    // 3. Single authoritative QueryIntentRouter pass on rewritten query
    plan.intent_route = QueryIntentRouter::route(plan.rewritten_query, sem_enc, bg_source_priors);

    // 4. Popup decisions: distinguish live popup tweak vs new popup vs report popup
    const bool mentions_popup_tweak =
        active_popup.id != 0 && !plan.cancel_popup &&
        (plan.intent_route.is_followup_tweak ||
         contains_ci(lo, "light mode") || contains_ci(lo, "dark mode") ||
         contains_ci(lo, "bigger font") || contains_ci(lo, "smaller font") ||
         contains_ci(lo, "change color") || contains_ci(lo, "change accent") ||
         contains_ci(lo, "make it blue") || contains_ci(lo, "make it green") ||
         contains_ci(lo, "make it red") || contains_ci(lo, "switch to bar") ||
         contains_ci(lo, "switch to line") || contains_ci(lo, "switch to pie") ||
         contains_ci(lo, "rengini") || contains_ci(lo, "popup title") ||
         contains_ci(lo, "update popup") || contains_ci(lo, "update the popup"));

    const bool mentions_report_popup =
        !plan.cancel_popup &&
        (contains_ci(lo, "in a popup") || contains_ci(lo, "as a popup") ||
         contains_ci(lo, "open a popup") || contains_ci(lo, "html popup") ||
         contains_ci(lo, "show this in html") || contains_ci(lo, "popup viewer") ||
         contains_ci(lo, "popup olarak"));

    if (mentions_popup_tweak) {
        plan.wants_popup_patch = true;
    } else if (!plan.cancel_popup && (plan.intent_route.wants_popup_tool || mentions_report_popup)) {
        plan.wants_popup_open = true;
        plan.wants_report_popup = mentions_report_popup && !plan.intent_route.wants_popup_tool;
    }

    // 5. Proactive fast Web Search detection (explicit web / current / live lookup when online)
    const bool explicit_web =
        contains_ci(lo, "search the web") || contains_ci(lo, "web search") ||
        contains_ci(lo, "search online") || contains_ci(lo, "look up online") ||
        contains_ci(lo, "google ") || contains_ci(lo, "duckduckgo") ||
        contains_ci(lo, "internette ara") || contains_ci(lo, "webde ara") ||
        contains_ci(lo, "latest news") || contains_ci(lo, "current version") ||
        contains_ci(lo, "latest release") || contains_ci(lo, "weather in ") ||
        contains_ci(lo, "price of ") || contains_ci(lo, "today's ");
    if (explicit_web) {
        plan.proactive_web_search = is_online;
        plan.web_query = strip_lead_wrapper(plan.rewritten_query, {
            "search the web for", "search the web", "web search for", "web search",
            "search online for", "search online", "look up online", "google",
            "internette ara", "webde ara"
        });
        if (plan.web_query.empty()) plan.web_query = plan.rewritten_query;
    }

    // 6. Proactive fast Computer Search detection (local files / codebase / grep)
    const bool explicit_computer =
        contains_ci(lo, "find file") || contains_ci(lo, "find files") ||
        contains_ci(lo, "search my files") || contains_ci(lo, "search my computer") ||
        contains_ci(lo, "search the codebase") || contains_ci(lo, "in this repo") ||
        contains_ci(lo, "in this codebase") ||
        (contains_ci(lo, "where is ") && (contains_ci(lo, "defined") || contains_ci(lo, "implemented") || contains_ci(lo, "file"))) ||
        contains_ci(lo, "grep for") || contains_ci(lo, "which file") ||
        contains_ci(lo, "dosya bul") || contains_ci(lo, "dosyalarda ara");
    if (explicit_computer && !explicit_web) {
        plan.proactive_computer_search = true;
        plan.computer_query = strip_lead_wrapper(plan.rewritten_query, {
            "find files named", "find files", "find file", "search my files for",
            "search my computer for", "search the codebase for", "grep for",
            "where is", "which file has", "which file defines", "dosyalarda ara"
        });
        if (plan.computer_query.empty()) plan.computer_query = plan.rewritten_query;
    }

    // 7. Unified Read-Only Offline Yun* Lookup calibration (wRRF weights per intent)
    const bool mentions_yun_explicit =
        contains_ci(lo, "yuncontext") || contains_ci(lo, "yunwiki") ||
        contains_ci(lo, "yunskills") || contains_ci(lo, "yunusnotes") ||
        contains_ci(lo, "yuncomponents") || contains_ci(lo, "earlier session") ||
        contains_ci(lo, "past session") || contains_ci(lo, "my notes") ||
        contains_ci(lo, "standing rule") || contains_ci(lo, "what did we do");

    plan.proactive_yun_lookup = plan.intent_route.needs_knowledge || mentions_yun_explicit || plan.is_followup;
    plan.yun_opts.top_k = 5;
    plan.yun_opts.is_online = is_online;
    plan.yun_opts.allow_online_cli = false; // ALWAYS 100% offline-first on hot turns!
    plan.yun_opts.include_library04k = true;
    plan.yun_opts.include_yuncontext = true;
    plan.yun_opts.include_yunusnotes = true;
    plan.yun_opts.include_yunskills = true;
    plan.yun_opts.include_yuncomponents = plan.wants_popup_open || contains_ci(lo, "component") ||
                                          contains_ci(lo, "html") || contains_ci(lo, "css") ||
                                          contains_ci(lo, "ui") || contains_ci(lo, "yuncomponents");
    plan.yun_opts.include_yunwiki_cli = contains_ci(lo, "yunwiki");

    // Per-source wRRF weights: [0]=l04k, [1]=yuncontext_ep, [2]=yuncontext_card,
    // [3]=yunusnotes, [4]=yunwiki_live, [5]=yuncomponents_live, [6]=yunskills_live
    auto& sw = plan.yun_opts.source_weights;
    sw = {1.05f, 0.90f, 0.95f, 0.75f, 1.00f, 0.85f, 0.90f};

    if (contains_ci(lo, "yuncontext") || contains_ci(lo, "earlier") || contains_ci(lo, "previous") ||
        contains_ci(lo, "bug") || contains_ci(lo, "error") || contains_ci(lo, "crash") ||
        contains_ci(lo, "fix") || contains_ci(lo, "repo") || contains_ci(lo, "yaver")) {
        sw[1] = 1.45f; // yuncontext episodes
        sw[2] = 1.25f; // yuncontext guidance cards
    }
    if (contains_ci(lo, "yunusnotes") || contains_ci(lo, "rule") || contains_ci(lo, "policy") ||
        contains_ci(lo, "preference") || contains_ci(lo, "note") || contains_ci(lo, "contract")) {
        sw[3] = 1.50f; // yunusnotes
    }
    if (contains_ci(lo, "yunskills") || contains_ci(lo, "skill") || contains_ci(lo, "workflow") ||
        contains_ci(lo, "how to") || contains_ci(lo, "best practice")) {
        sw[6] = 1.40f; // yunskills
    }
    if (contains_ci(lo, "yuncomponents") || plan.wants_popup_open || contains_ci(lo, "ui") ||
        contains_ci(lo, "component") || contains_ci(lo, "modal") || contains_ci(lo, "chart")) {
        sw[5] = 1.45f; // yuncomponents
    }
    if (contains_ci(lo, "yunwiki")) {
        sw[0] = 1.30f;
        sw[4] = 1.50f;
    }

    // 8. Compute-adaptive inference & decoding parameters (for Pillar A engine)
    const bool simple_chat =
        qtoks.size() <= 4 && !plan.intent_route.needs_knowledge &&
        !plan.proactive_web_search && !plan.proactive_computer_search &&
        !plan.wants_popup_open && !plan.is_followup;
    const bool deep_reasoning =
        plan.intent_route.complexity_score >= 0.58f ||
        contains_word(lo, "compare") || contains_word(lo, "prove") ||
        contains_word(lo, "architecture") || contains_word(lo, "optimize") ||
        contains_word(lo, "debug") || contains_word(lo, "analyze") ||
        contains_word(lo, "tradeoff") || contains_word(lo, "design");

    if (simple_chat) {
        plan.recommended_loop_depth = 1;
        plan.recommended_dola_alpha = 0.0f;
        plan.recommended_temp = 0.55f;
        plan.recommended_max_tokens = 192;
    } else if (deep_reasoning) {
        plan.recommended_loop_depth = 0; // auto up to max_loop_depth=4 via entropy gate
        plan.recommended_dola_alpha = (plan.proactive_computer_search || plan.wants_popup_open) ? 0.0f : 0.15f;
        plan.recommended_temp = 0.45f;
        plan.recommended_max_tokens = 512;
    } else {
        plan.recommended_loop_depth = 0;
        plan.recommended_dola_alpha = (plan.proactive_yun_lookup || plan.proactive_web_search) ? 0.12f : 0.0f;
        plan.recommended_temp = 0.52f;
        plan.recommended_max_tokens = 384;
    }

    // 9. Select compact, task-relevant tool subset so 3B sees exact schemas with minimal prefill cost
    std::vector<std::string> tools;
    auto add_tool = [&](const char* name) {
        for (const auto& t : tools) if (t == name) return;
        tools.emplace_back(name);
    };

    if (is_online) {
        add_tool("web_search");
        if (explicit_web || contains_ci(lo, "http://") || contains_ci(lo, "https://") || contains_ci(lo, "url")) {
            add_tool("web_fetch");
        }
    }
    add_tool("computer_search");
    add_tool("yun_search");
    if (plan.wants_popup_open || plan.wants_popup_patch || active_popup.id != 0) {
        add_tool("popup_open");
        add_tool("popup_update");
    }
    if (explicit_computer || contains_ci(lo, "file") || contains_ci(lo, "read") ||
        contains_ci(lo, "code") || contains_ci(lo, "edit") || contains_ci(lo, "run")) {
        add_tool("read_file");
        add_tool("edit_file");
        add_tool("run_terminal");
    }
    add_tool("memory_search");
    plan.relevant_tools = std::move(tools);
    plan.compact_tool_guide = build_compact_tool_guide(plan.relevant_tools);

    return plan;
}

void CognitiveController::record_turn(const TurnPlan& plan,
                                      std::string_view assistant_reply,
                                      std::string_view last_tool_name,
                                      std::string_view last_tool_summary,
                                      bool opened_popup) {
    DiscourseTurnSummary s;
    s.user_query = plan.original_query;
    s.rewritten_query = plan.rewritten_query;
    s.topic_terms = extract_topic_terms(plan.rewritten_query, 10);
    s.entities = extract_entities(plan.rewritten_query, 6);
    auto ans_entities = extract_entities(assistant_reply, 4);
    for (auto& e : ans_entities) {
        if (s.entities.size() < 8) s.entities.push_back(std::move(e));
    }
    s.list_items = extract_list_items(assistant_reply, 6);
    s.last_tool_name = std::string(last_tool_name);
    s.last_tool_summary = std::string(last_tool_summary.substr(0, 180));
    s.assistant_gist = trim_sv(assistant_reply.substr(0, 200));
    s.opened_popup = opened_popup;

    std::lock_guard<std::mutex> lk(mu_);
    if (history_.size() >= kMaxHistoryTurns) history_.pop_front();
    history_.push_back(std::move(s));
}

void CognitiveController::normalize_tool_call(std::string& tool_name, json::Value& args) {
    tool_name = trim_sv(tool_name);
    if (!args.is_object()) args = json::Value::make_object();

    auto rename_if_missing = [&](const char* from, const char* to) {
        if (!args.contains(to) && args.contains(from)) {
            args[to] = args.at(from);
        }
    };

    // Map common 3B model tool-name & argument aliases cleanly
    if (tool_name == "search_web" || tool_name == "google" || tool_name == "internet_search") {
        tool_name = "web_search";
    } else if (tool_name == "search_files" || tool_name == "grep" || tool_name == "search_code") {
        tool_name = "computer_search";
    } else if (tool_name == "search_knowledge" || tool_name == "search_yun") {
        tool_name = "yun_search";
    }

    if (tool_name == "web_search" || tool_name == "computer_search" ||
        tool_name == "yun_search" || tool_name == "knowledge_search" ||
        tool_name == "memory_search") {
        rename_if_missing("q", "query");
        rename_if_missing("search", "query");
        rename_if_missing("term", "query");
        rename_if_missing("pattern", "query");
    }
    if (tool_name == "read_file" || tool_name == "write_file" || tool_name == "edit_file" ||
        tool_name == "list_dir" || tool_name == "find_files" || tool_name == "grep_text" ||
        tool_name == "computer_search") {
        rename_if_missing("file_path", "path");
        rename_if_missing("filepath", "path");
        rename_if_missing("file", "path");
        rename_if_missing("dir", "path");
        rename_if_missing("directory", "path");
    }
    if (tool_name == "grep_text") {
        rename_if_missing("query", "pattern");
        rename_if_missing("q", "pattern");
        rename_if_missing("text", "pattern");
    }
    if (tool_name == "run_terminal" || tool_name == "sandbox_exec") {
        rename_if_missing("cmd", "command");
        rename_if_missing("shell", "command");
    }
    if (tool_name == "write_file") {
        rename_if_missing("text", "content");
        rename_if_missing("data", "content");
    }
    if (tool_name == "yun_read") {
        rename_if_missing("id", "ref");
    }
    if (tool_name == "web_fetch") {
        rename_if_missing("link", "url");
        rename_if_missing("href", "url");
    }
}

std::string CognitiveController::canonical_tool_signature(std::string_view tool_name,
                                                          const json::Value& args) {
    std::string sig = lower_ascii(trim_sv(tool_name));
    sig.push_back('|');
    if (args.is_object()) {
        const auto& obj = args.as_object();
        for (const auto& [k, v] : obj) {
            sig += k;
            sig.push_back('=');
            if (v.is_string()) sig += lower_ascii(trim_sv(v.as_string()));
            else sig += json::dump(v);
            sig.push_back(';');
        }
    }
    return sig;
}

std::string CognitiveController::build_compact_tool_guide(const std::vector<std::string>& tool_names) {
    auto schema_for = [](std::string_view t) -> std::string_view {
        if (t == "web_search")      return "web_search(query, max_results?)";
        if (t == "web_fetch")       return "web_fetch(url, max_bytes?)";
        if (t == "computer_search") return "computer_search(query, path?, max_results?)";
        if (t == "yun_search")      return "yun_search(query, source?, top_k?) [read-only]";
        if (t == "yun_read")        return "yun_read(source, ref) [read-only]";
        if (t == "read_file")       return "read_file(path)";
        if (t == "edit_file")       return "edit_file(path, old_text, new_text)";
        if (t == "write_file")      return "write_file(path, content)";
        if (t == "find_files")      return "find_files(pattern, path?)";
        if (t == "grep_text")       return "grep_text(pattern, path?, regex?)";
        if (t == "run_terminal")    return "run_terminal(command)";
        if (t == "popup_open")      return "popup_open(title, html|template_id|prompt)";
        if (t == "popup_update")    return "popup_update(id?, js|html)";
        if (t == "memory_search")   return "memory_search(query)";
        return {};
    };
    std::ostringstream oss;
    bool first = true;
    for (const auto& t : tool_names) {
        std::string_view sc = schema_for(t);
        if (sc.empty()) continue;
        if (!first) oss << "; ";
        oss << sc;
        first = false;
    }
    return oss.str();
}

bool CognitiveController::is_repetitive_or_degenerate(std::string_view text) noexcept {
    if (text.size() < 80) return false;

    // 1. Check exact repeated chunk of length >= 28 appearing >= 3 times
    const size_t n = text.size();
    for (size_t win : {size_t{48}, size_t{32}}) {
        if (n < win * 3) continue;
        std::string_view tail = text.substr(n - win, win);
        if (tail.find_first_not_of(" \t\r\n") == std::string_view::npos) continue;
        int count = 0;
        size_t pos = 0;
        while ((pos = text.find(tail, pos)) != std::string_view::npos) {
            ++count;
            pos += win / 2;
            if (count >= 3) return true;
        }
    }

    // 2. Sentence-level duplicate ratio (catches paraphrased/exact sentence loops)
    std::vector<std::string> norms;
    size_t start = 0;
    for (size_t i = 0; i <= n; ++i) {
        const bool boundary = (i == n) || text[i] == '\n' ||
                              ((text[i] == '.' || text[i] == '!' || text[i] == '?') &&
                               (i + 1 == n || std::isspace(static_cast<unsigned char>(text[i + 1]))));
        if (boundary && i > start) {
            std::string ns = normalize_sentence_for_dedup(text.substr(start, i - start));
            if (ns.size() >= 18) norms.push_back(std::move(ns));
            start = i + 1;
        }
    }
    if (norms.size() < 3) return false;

    size_t dupes = 0;
    for (size_t i = 1; i < norms.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (norms[i] == norms[j] || normalized_word_jaccard(norms[i], norms[j]) >= 0.82f) {
                ++dupes;
                break;
            }
        }
    }
    return dupes >= 2 && (static_cast<double>(dupes) / static_cast<double>(norms.size())) >= 0.35;
}

ResponseVerification CognitiveController::verify_and_clean_response(std::string_view raw_text,
                                                                    std::string_view /*user_query*/) {
    ResponseVerification v;
    std::string s = trim_sv(raw_text);

    // 1. Strip leaked ChatML / control markers and stray <think>...</think> blocks
    //    that small models occasionally emit outside valid structure.
    while (true) {
        const size_t open_t = s.find("<think>");
        if (open_t == std::string::npos) break;
        const size_t close_t = s.find("</think>", open_t + 7);
        if (close_t != std::string::npos) {
            s.erase(open_t, (close_t + 8) - open_t);
            v.stripped_markup = true;
        } else {
            s.erase(open_t, 7);
            v.stripped_markup = true;
        }
    }
    for (std::string_view tag : {"</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"}) {
        size_t pos = 0;
        while ((pos = s.find(tag, pos)) != std::string::npos) {
            s.erase(pos, tag.size());
            v.stripped_markup = true;
        }
    }
    // Strip any unclosed trailing <tool_call>... fragment that got truncated mid-generation.
    if (const size_t tc_open = s.rfind("<tool_call>"); tc_open != std::string::npos) {
        if (s.find("</tool_call>", tc_open) == std::string::npos) {
            s.erase(tc_open);
            v.stripped_markup = true;
        }
    }

    // 2. Deduplicate repeated sentences / lines (preserving code blocks intact!)
    std::vector<std::string> out_lines;
    std::vector<std::string> seen_norms;
    std::istringstream iss(s);
    std::string line;
    bool in_fence = false;
    int fence_count = 0;
    int consecutive_dupes = 0;

    while (std::getline(iss, line)) {
        std::string tr = trim_sv(line);
        if (tr.rfind("```", 0) == 0) {
            in_fence = !in_fence;
            ++fence_count;
            out_lines.push_back(line);
            consecutive_dupes = 0;
            continue;
        }
        if (in_fence || tr.size() < 20) {
            out_lines.push_back(line);
            continue;
        }

        // Split long prose paragraphs by sentence boundaries to strip in-line repetition loops
        std::string cleaned_line;
        size_t seg_start = 0;
        bool line_had_keep = false;
        for (size_t i = 0; i <= line.size(); ++i) {
            const bool is_end = (i == line.size()) ||
                                ((line[i] == '.' || line[i] == '!' || line[i] == '?') &&
                                 (i + 1 == line.size() || std::isspace(static_cast<unsigned char>(line[i + 1]))));
            if (!is_end) continue;
            const size_t seg_end = (i < line.size()) ? (i + 1) : i;
            std::string_view seg(line.data() + seg_start, seg_end - seg_start);
            seg_start = seg_end;
            std::string norm = normalize_sentence_for_dedup(seg);

            bool is_dup = false;
            if (norm.size() >= 18) {
                for (const auto& prev_n : seen_norms) {
                    if (norm == prev_n || normalized_word_jaccard(norm, prev_n) >= 0.84f) {
                        is_dup = true;
                        break;
                    }
                }
            }
            if (is_dup) {
                v.trimmed_repetition = true;
                ++consecutive_dupes;
                if (consecutive_dupes >= 2) break; // cut off runaway loop tail cleanly
            } else {
                if (norm.size() >= 18) seen_norms.push_back(std::move(norm));
                cleaned_line.append(seg.data(), seg.size());
                line_had_keep = true;
                consecutive_dupes = 0;
            }
        }
        if (line_had_keep) {
            out_lines.push_back(std::move(cleaned_line));
            consecutive_dupes = 0; // line had unique content; don't drop subsequent lines/code blocks
        }
        if (consecutive_dupes >= 3) break;
    }

    std::ostringstream rebuilt;
    for (size_t i = 0; i < out_lines.size(); ++i) {
        if (i > 0) rebuilt << '\n';
        rebuilt << out_lines[i];
    }
    if ((fence_count % 2) != 0) {
        rebuilt << "\n```";
        v.closed_code_fence = true;
    }

    v.cleaned_text = trim_sv(rebuilt.str());
    if (v.cleaned_text.size() < 4 && raw_text.size() > 24) {
        v.ok = false;
        v.should_retry = true;
        v.retry_hint = "Previous draft collapsed into repetition. Give a single concise, direct answer without repeating any sentence.";
    }
    return v;
}

} // namespace yaver::knowledge
