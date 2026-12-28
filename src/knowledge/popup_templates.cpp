#include "knowledge/popup_templates.hpp"

#include "knowledge/yun_bridge.hpp"
#include "popup/popup_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace yaver::knowledge {

namespace {

using yaver::popup::kStrictOfflineCspMeta;

constexpr size_t kMaxSampleBytes = 8192;
constexpr size_t kMaxLibDocBytes = 262144;
constexpr size_t kMaxReportBytes = 524288;

inline char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(ascii_lower(c));
    }
    return out;
}

std::string_view trim_ws(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

bool istarts_with(std::string_view hay, std::string_view needle) noexcept {
    if (hay.size() < needle.size()) return false;
    for (size_t i = 0; i < needle.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(hay[i])) !=
            ascii_lower(static_cast<unsigned char>(needle[i]))) {
            return false;
        }
    }
    return true;
}

bool is_tag_boundary(char c) noexcept {
    return c == '>' || c == '/' || std::isspace(static_cast<unsigned char>(c));
}

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(a[i])) !=
            ascii_lower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string escape_html(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

// Safe JS double-quoted string literal escape (guards against </script> and line separators).
std::string escape_js_string(std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\'': out += "\\'"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '<':  out += "\\u003c"; break;
            case '>':  out += "\\u003e"; break;
            case '/':  out += "\\/"; break;
            case 0xE2:
                if (i + 2 < s.size() &&
                    static_cast<unsigned char>(s[i + 1]) == 0x80 &&
                    (static_cast<unsigned char>(s[i + 2]) == 0xA8 ||
                     static_cast<unsigned char>(s[i + 2]) == 0xA9)) {
                    out += (static_cast<unsigned char>(s[i + 2]) == 0xA8) ? "\\u2028" : "\\u2029";
                    i += 2;
                    break;
                }
                out.push_back(static_cast<char>(c));
                break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0Fu]);
                    out.push_back(kHex[c & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::vector<std::string> split_prompt_tokens(std::string_view lower_prompt) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : lower_prompt) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            cur.push_back(static_cast<char>(c));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(std::move(cur));
    return tokens;
}

bool contains_token(const std::vector<std::string>& toks, std::string_view needle) noexcept {
    for (const auto& t : toks) {
        if (t == needle) return true;
    }
    return false;
}

// ---------- HTML Hardening helpers ----------

size_t find_tag_end(std::string_view html, size_t start) noexcept {
    bool in_single = false;
    bool in_double = false;
    for (size_t i = start + 1; i < html.size(); ++i) {
        const char c = html[i];
        if (in_single) {
            if (c == '\'') in_single = false;
        } else if (in_double) {
            if (c == '"') in_double = false;
        } else {
            if (c == '\'') in_single = true;
            else if (c == '"') in_double = true;
            else if (c == '>') return i + 1;
        }
    }
    return std::string_view::npos;
}

size_t find_close_raw_text(std::string_view html, size_t from, std::string_view close_prefix) noexcept {
    for (size_t i = from; i + close_prefix.size() <= html.size(); ++i) {
        if (html[i] == '<' && istarts_with(html.substr(i), close_prefix)) {
            const size_t after = i + close_prefix.size();
            if (after < html.size() && (html[after] == '>' || std::isspace(static_cast<unsigned char>(html[after])))) {
                const size_t end = find_tag_end(html, i);
                return (end == std::string_view::npos) ? html.size() : end;
            }
        }
    }
    return html.size();
}

std::string get_attr_value(std::string_view tag, std::string_view attr_name) {
    size_t i = 1;
    while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '>' && tag[i] != '/') {
        ++i;
    }
    while (i < tag.size()) {
        while (i < tag.size() && (std::isspace(static_cast<unsigned char>(tag[i])) || tag[i] == '/')) ++i;
        if (i >= tag.size() || tag[i] == '>') break;
        const size_t nstart = i;
        while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) &&
               tag[i] != '=' && tag[i] != '>' && tag[i] != '/') {
            ++i;
        }
        const std::string_view name = tag.substr(nstart, i - nstart);
        while (i < tag.size() && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
        std::string_view val;
        if (i < tag.size() && tag[i] == '=') {
            ++i;
            while (i < tag.size() && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
            if (i < tag.size() && (tag[i] == '"' || tag[i] == '\'')) {
                const char q = tag[i++];
                const size_t vstart = i;
                while (i < tag.size() && tag[i] != q) ++i;
                val = tag.substr(vstart, i - vstart);
                if (i < tag.size()) ++i;
            } else {
                const size_t vstart = i;
                while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '>') ++i;
                val = tag.substr(vstart, i - vstart);
            }
        }
        if (iequals(name, attr_name)) {
            return std::string(trim_ws(val));
        }
    }
    return {};
}

bool is_forbidden_external_uri(std::string_view raw_uri) noexcept {
    std::string_view u = trim_ws(raw_uri);
    if (u.size() >= 2 && ((u.front() == '"' && u.back() == '"') ||
                          (u.front() == '\'' && u.back() == '\''))) {
        u = trim_ws(u.substr(1, u.size() - 2));
    }
    if (u.empty()) return false;
    return istarts_with(u, "http://") ||
           istarts_with(u, "https://") ||
           istarts_with(u, "//") ||
           istarts_with(u, "file://") ||
           istarts_with(u, "ftp://") ||
           istarts_with(u, "ws://") ||
           istarts_with(u, "wss://");
}

std::string sanitize_srcset_value(std::string_view srcset) {
    std::string out;
    size_t i = 0;
    while (i < srcset.size()) {
        while (i < srcset.size() && (std::isspace(static_cast<unsigned char>(srcset[i])) || srcset[i] == ',')) {
            ++i;
        }
        if (i >= srcset.size()) break;
        const size_t url_start = i;
        if (istarts_with(srcset.substr(i), "data:")) {
            while (i < srcset.size() && !std::isspace(static_cast<unsigned char>(srcset[i]))) ++i;
        } else {
            while (i < srcset.size() && !std::isspace(static_cast<unsigned char>(srcset[i])) && srcset[i] != ',') ++i;
        }
        const std::string_view url = srcset.substr(url_start, i - url_start);
        const size_t desc_start = i;
        while (i < srcset.size() && srcset[i] != ',') ++i;
        const std::string_view desc = trim_ws(srcset.substr(desc_start, i - desc_start));
        if (!url.empty() && !is_forbidden_external_uri(url)) {
            if (!out.empty()) out += ", ";
            out.append(url);
            if (!desc.empty()) {
                out.push_back(' ');
                out.append(desc);
            }
        }
    }
    return out;
}

std::string sanitize_css_urls(std::string_view css) {
    std::string out;
    out.reserve(css.size());
    for (size_t i = 0; i < css.size();) {
        const std::string_view rem = css.substr(i);

        // Preserve CSS comments.
        if (rem.starts_with("/*")) {
            const size_t end = rem.find("*/", 2);
            if (end == std::string_view::npos) {
                out.append(rem);
                break;
            }
            out.append(rem.substr(0, end + 2));
            i += end + 2;
            continue;
        }

        // Strip @import rules referencing external URIs (quoted or url(...)).
        if (css[i] == '@' && istarts_with(rem, "@import") && rem.size() > 7 &&
            (std::isspace(static_cast<unsigned char>(rem[7])) || rem[7] == '"' || rem[7] == '\'')) {
            size_t j = 7;
            while (j < rem.size() && std::isspace(static_cast<unsigned char>(rem[j]))) ++j;
            bool strip_import = false;
            if (j < rem.size() && (rem[j] == '"' || rem[j] == '\'')) {
                const char q = rem[j];
                const size_t close = rem.find(q, j + 1);
                if (close != std::string_view::npos) {
                    strip_import = is_forbidden_external_uri(rem.substr(j + 1, close - j - 1));
                }
            } else if (istarts_with(rem.substr(j), "url(")) {
                const size_t close = rem.find(')', j + 4);
                if (close != std::string_view::npos) {
                    strip_import = is_forbidden_external_uri(rem.substr(j + 4, close - (j + 4)));
                }
            }
            if (strip_import) {
                const size_t semi = rem.find(';');
                if (semi == std::string_view::npos) break;
                i += semi + 1;
                continue;
            }
        }

        // Rewrite external url(...) to none; preserve url(#id), url(data:...), url(blob:...).
        if (istarts_with(rem, "url(")) {
            const bool word_ok = (i == 0) ||
                                 (!std::isalnum(static_cast<unsigned char>(css[i - 1])) &&
                                  css[i - 1] != '-' && css[i - 1] != '_');
            if (word_ok) {
                size_t j = 4;
                while (j < rem.size() && std::isspace(static_cast<unsigned char>(rem[j]))) ++j;
                char q = 0;
                if (j < rem.size() && (rem[j] == '"' || rem[j] == '\'')) {
                    q = rem[j++];
                }
                const size_t ustart = j;
                size_t uend = j;
                size_t close_paren = std::string_view::npos;
                if (q != 0) {
                    const size_t qend = rem.find(q, j);
                    if (qend != std::string_view::npos) {
                        uend = qend;
                        size_t k = qend + 1;
                        while (k < rem.size() && std::isspace(static_cast<unsigned char>(rem[k]))) ++k;
                        if (k < rem.size() && rem[k] == ')') close_paren = k;
                    }
                } else {
                    const size_t pend = rem.find(')', j);
                    if (pend != std::string_view::npos) {
                        uend = pend;
                        close_paren = pend;
                    }
                }
                if (close_paren != std::string_view::npos) {
                    const std::string_view target = trim_ws(rem.substr(ustart, uend - ustart));
                    if (is_forbidden_external_uri(target)) {
                        out += "none";
                        i += close_paren + 1;
                        continue;
                    }
                    out.append(rem.substr(0, close_paren + 1));
                    i += close_paren + 1;
                    continue;
                }
            }
        }

        out.push_back(css[i++]);
    }
    return out;
}

// Rewrites or removes a single attribute inside an opening HTML tag while preserving everything else.
std::string rewrite_tag_attrs(std::string_view tag, bool sanitize_style_attr,
                              const std::vector<std::string_view>& strip_if_external,
                              bool sanitize_srcset) {
    if (tag.size() < 2 || tag.front() != '<' || tag.back() != '>') return std::string(tag);
    std::string out;
    out.reserve(tag.size());
    size_t i = 0;
    while (i < tag.size() - 1 && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '/') {
        out.push_back(tag[i++]);
    }
    while (i < tag.size() - 1) {
        const size_t ws_start = i;
        while (i < tag.size() - 1 && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
        if (i >= tag.size() - 1) {
            out.append(tag.substr(ws_start, i - ws_start));
            break;
        }
        if (tag[i] == '/') {
            out.append(tag.substr(ws_start, i - ws_start));
            out.push_back(tag[i++]);
            continue;
        }
        const size_t nstart = i;
        while (i < tag.size() - 1 && !std::isspace(static_cast<unsigned char>(tag[i])) &&
               tag[i] != '=' && tag[i] != '/') {
            ++i;
        }
        const std::string_view name = tag.substr(nstart, i - nstart);
        size_t after_name = i;
        while (after_name < tag.size() - 1 && std::isspace(static_cast<unsigned char>(tag[after_name]))) ++after_name;
        bool has_eq = false;
        char quote = 0;
        std::string_view val;
        size_t attr_end = i;
        if (after_name < tag.size() - 1 && tag[after_name] == '=') {
            has_eq = true;
            size_t j = after_name + 1;
            while (j < tag.size() - 1 && std::isspace(static_cast<unsigned char>(tag[j]))) ++j;
            if (j < tag.size() - 1 && (tag[j] == '"' || tag[j] == '\'')) {
                quote = tag[j++];
                const size_t vstart = j;
                while (j < tag.size() - 1 && tag[j] != quote) ++j;
                val = tag.substr(vstart, j - vstart);
                if (j < tag.size() - 1 && tag[j] == quote) ++j;
                attr_end = j;
            } else {
                const size_t vstart = j;
                while (j < tag.size() - 1 && !std::isspace(static_cast<unsigned char>(tag[j]))) ++j;
                val = tag.substr(vstart, j - vstart);
                if (!val.empty() && val.back() == '/' && j == tag.size() - 1) {
                    val.remove_suffix(1);
                    --j;
                }
                attr_end = j;
            }
        }

        bool drop = false;
        if (has_eq) {
            for (std::string_view target : strip_if_external) {
                if (iequals(name, target) && is_forbidden_external_uri(val)) {
                    drop = true;
                    break;
                }
            }
        }
        if (drop) {
            i = attr_end;
            continue;
        }
        if (has_eq && sanitize_srcset && iequals(name, "srcset")) {
            const std::string clean_ss = sanitize_srcset_value(val);
            if (!clean_ss.empty()) {
                out.append(tag.substr(ws_start, nstart - ws_start));
                out.append(name);
                out += "=\"" + escape_html(clean_ss) + "\"";
            }
            i = attr_end;
            continue;
        }
        if (has_eq && sanitize_style_attr && iequals(name, "style")) {
            const std::string clean_css = sanitize_css_urls(val);
            out.append(tag.substr(ws_start, nstart - ws_start));
            out.append(name);
            out += "=";
            const char q = (quote != 0) ? quote : '"';
            out.push_back(q);
            out.append(clean_css);
            out.push_back(q);
            i = attr_end;
            continue;
        }
        out.append(tag.substr(ws_start, attr_end - ws_start));
        i = attr_end;
    }
    out.push_back('>');
    return out;
}

std::string strip_unsafe_tags(std::string_view html) {
    static const std::vector<std::string_view> kExternalAttrs = {
        "src", "poster", "action", "formaction", "href", "xlink:href"
    };

    std::string out;
    out.reserve(html.size());

    for (size_t i = 0; i < html.size();) {
        if (html[i] != '<') {
            out.push_back(html[i++]);
            continue;
        }
        const std::string_view rem = html.substr(i);

        // Preserve HTML comments untouched.
        if (rem.starts_with("<!--")) {
            const size_t close = rem.find("-->", 4);
            if (close == std::string_view::npos) {
                out.append(rem);
                break;
            }
            out.append(rem.substr(0, close + 3));
            i += close + 3;
            continue;
        }

        // Closing tags pass straight through.
        if (rem.size() > 1 && rem[1] == '/') {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) {
                out.append(rem);
                break;
            }
            out.append(html.substr(i, end - i));
            i = end;
            continue;
        }

        // Strip <base ...>
        if (istarts_with(rem, "<base") && rem.size() > 5 && is_tag_boundary(rem[5])) {
            const size_t end = find_tag_end(html, i);
            i = (end == std::string_view::npos) ? html.size() : end;
            continue;
        }

        // Strip existing CSP and refresh meta tags so our authoritative offline policy wins.
        if (istarts_with(rem, "<meta") && rem.size() > 5 && is_tag_boundary(rem[5])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string equiv = get_attr_value(tag, "http-equiv");
            if (iequals(equiv, "content-security-policy") || iequals(equiv, "refresh")) {
                i = end;
                continue;
            }
            out.append(tag);
            i = end;
            continue;
        }

        // Strip external <script src="http.../file://..."> completely; preserve inline <script>.
        if (istarts_with(rem, "<script") && rem.size() > 7 && is_tag_boundary(rem[7])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string src = get_attr_value(tag, "src");
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            const size_t elem_end = self_close ? end : find_close_raw_text(html, end, "</script");
            if (!src.empty() && is_forbidden_external_uri(src)) {
                i = elem_end;
                continue;
            }
            out.append(html.substr(i, elem_end - i));
            i = elem_end;
            continue;
        }

        // Sanitize CSS url(...) and @import inside <style> blocks.
        if (istarts_with(rem, "<style") && rem.size() > 6 && is_tag_boundary(rem[6])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            if (self_close) {
                out.append(tag);
                i = end;
                continue;
            }
            const size_t elem_end = find_close_raw_text(html, end, "</style");
            const size_t close_pos = (elem_end < html.size()) ? html.rfind('<', elem_end - 1) : html.size();
            const size_t body_end = (close_pos >= end && close_pos <= elem_end) ? close_pos : elem_end;
            out.append(tag);
            out.append(sanitize_css_urls(html.substr(end, body_end - end)));
            if (body_end < elem_end) out.append(html.substr(body_end, elem_end - body_end));
            i = elem_end;
            continue;
        }

        // Strip external <link href="http.../file://...">
        if (istarts_with(rem, "<link") && rem.size() > 5 && is_tag_boundary(rem[5])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string href = get_attr_value(tag, "href");
            if (!href.empty() && is_forbidden_external_uri(href)) {
                i = end;
                continue;
            }
            out.append(tag);
            i = end;
            continue;
        }

        // Strip <iframe>, <object>, <embed>.
        if (istarts_with(rem, "<iframe") && rem.size() > 7 && is_tag_boundary(rem[7])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            i = self_close ? end : find_close_raw_text(html, end, "</iframe");
            continue;
        }
        if (istarts_with(rem, "<object") && rem.size() > 7 && is_tag_boundary(rem[7])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            i = self_close ? end : find_close_raw_text(html, end, "</object");
            continue;
        }
        if (istarts_with(rem, "<embed") && rem.size() > 6 && is_tag_boundary(rem[6])) {
            const size_t end = find_tag_end(html, i);
            i = (end == std::string_view::npos) ? html.size() : end;
            continue;
        }

        // Generic opening tag sanitization: strip external src/poster/action/formaction/href/xlink:href
        // on resource/form elements, sanitize srcset on <img>/<source>, and sanitize inline style="...".
        if (rem.size() > 1 && std::isalpha(static_cast<unsigned char>(rem[1]))) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) {
                out.append(rem);
                break;
            }
            const std::string_view tag = html.substr(i, end - i);
            const bool is_img = istarts_with(rem, "<img") && rem.size() > 4 && is_tag_boundary(rem[4]);
            const bool is_source = istarts_with(rem, "<source") && rem.size() > 7 && is_tag_boundary(rem[7]);
            const bool is_form = istarts_with(rem, "<form") && rem.size() > 5 && is_tag_boundary(rem[5]);
            const bool is_media = (istarts_with(rem, "<video") && rem.size() > 6 && is_tag_boundary(rem[6])) ||
                                  (istarts_with(rem, "<audio") && rem.size() > 6 && is_tag_boundary(rem[6])) ||
                                  (istarts_with(rem, "<track") && rem.size() > 6 && is_tag_boundary(rem[6]));
            const bool is_svg_img = (istarts_with(rem, "<image") && rem.size() > 6 && is_tag_boundary(rem[6])) ||
                                    (istarts_with(rem, "<feimage") && rem.size() > 8 && is_tag_boundary(rem[8]));
            const bool is_btn_in = (istarts_with(rem, "<button") && rem.size() > 7 && is_tag_boundary(rem[7])) ||
                                   (istarts_with(rem, "<input") && rem.size() > 6 && is_tag_boundary(rem[6]));

            if (is_img && !get_attr_value(tag, "src").empty() &&
                is_forbidden_external_uri(get_attr_value(tag, "src")) &&
                get_attr_value(tag, "srcset").empty()) {
                i = end;
                continue;
            }

            const bool check_style = (to_lower_ascii(tag).find("style") != std::string::npos);
            const bool check_srcset = (is_img || is_source);
            const bool check_ext = (is_img || is_source || is_form || is_media || is_svg_img || is_btn_in);
            if (check_style || check_srcset || check_ext) {
                static const std::vector<std::string_view> kNoAttrs;
                out.append(rewrite_tag_attrs(tag, check_style,
                                             check_ext ? kExternalAttrs : kNoAttrs,
                                             check_srcset));
                i = end;
                continue;
            }
            out.append(tag);
            i = end;
            continue;
        }

        out.push_back(html[i++]);
    }
    return out;
}

// ---------- Crisp Daylight Studio Workbench Shell (Light default + Dark toggle) ----------

std::string build_tool_shell(std::string_view id,
                             std::string_view title,
                             std::string_view body_html,
                             std::string_view extra_css,
                             std::string_view tool_js) {
    const std::string esc_title = escape_html(title);
    const std::string esc_id = escape_html(id);

    std::string html;
    html.reserve(body_html.size() + extra_css.size() + tool_js.size() + 7168);
    html += "<!doctype html><html lang=\"en\" data-theme=\"light\"><head><meta charset=\"utf-8\">";
    html += "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">";
    html += kStrictOfflineCspMeta;
    html += "<title>" + esc_title + "</title><style>";
    html += R"CSS(
:root{
  --bg:#F7F6F3;--surface:#FFFFFF;--surface2:#EFECE7;--border:#E0DCD5;
  --ink:#18161A;--text:#18161A;--muted:#5C5660;
  --accent:#D41975;--accent-soft:#FDECF5;
  --yaver-pink:#FF2A9D;--yaver-green:#39FF14;--yaver-orange:#FF7A00;
  --ok:#15803D;--ok-soft:#ECFDF3;
  --warn:#A15C07;--warn-soft:#FFFBEB;
  --bad:#B42318;--bad-soft:#FEF2F2;
  --base-size:13px;
  --sans:"Archivo","Liberation Sans",sans-serif;
  --display:"Archivo","Liberation Sans",sans-serif;
  --mono:"JetBrains Mono","Liberation Mono","DejaVu Sans Mono",monospace;
  --radius:6px;
}
html[data-theme="dark"]{
  --bg:#18161B;--surface:#211E24;--surface2:#2B2730;--border:#3A3540;
  --ink:#F4F1F6;--text:#F4F1F6;--muted:#AEA6B5;
  --accent:#FF47A8;--accent-soft:rgba(255,42,157,.16);
  --ok:#39FF14;--ok-soft:rgba(57,255,20,.14);
  --warn:#FF8A1E;--warn-soft:rgba(255,122,0,.14);
  --bad:#F06E6B;--bad-soft:rgba(240,110,107,.14);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:var(--base-size);line-height:1.45;height:100%}
body{display:flex;flex-direction:column;height:100vh;min-height:100vh}
.topbar{height:44px;min-height:44px;display:flex;align-items:center;justify-content:space-between;gap:10px;padding:0 12px;background:var(--surface);border-bottom:1px solid var(--border);flex-shrink:0}
.brand{display:flex;align-items:center;gap:8px;min-width:0}
.yaver-mark{width:24px;height:24px;flex-shrink:0;display:block}
.brand h1{margin:0;font-family:var(--display);font-size:14.5px;font-weight:700;letter-spacing:-.015em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--ink)}
.controls{display:flex;align-items:center;gap:5px;flex-shrink:0}
.controls button{padding:4px 8px;font-size:12px}
#btn-theme{display:inline-flex;align-items:center;gap:5px;background:var(--surface2);border:1px solid var(--border);color:var(--ink);font-weight:500;padding:4px 9px}
#btn-theme:hover{border-color:var(--muted);background:var(--bg)}
#btn-theme svg{width:13px;height:13px;flex-shrink:0;display:block}
body[data-tool="data-chart-studio"] #btn-font-dec,body[data-tool="data-chart-studio"] #btn-font-inc,
body[data-tool="data-chart-studio"] #btn-reset,
body[data-tool="diagram-studio"] #btn-font-dec,body[data-tool="diagram-studio"] #btn-font-inc,
body[data-tool="rich-report-viewer"] #btn-reset{display:none}
@media (max-width:680px){
  .grid2,.split{grid-template-columns:1fr}
  .topbar{padding:0 8px;gap:6px}
  .brand h1{font-size:13px}
  .controls button{padding:3px 6px;font-size:11.5px}
}
button,.btn{font-family:var(--sans);font-size:12px;font-weight:500;color:var(--ink);background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:4px 9px;cursor:pointer;line-height:1.25;white-space:nowrap}
button:hover{background:var(--surface2);border-color:var(--muted)}
button.primary{background:var(--accent);border-color:var(--accent);color:#FFFFFF}
button.primary:hover{opacity:.92}
button.active{border-color:var(--accent);background:var(--accent-soft);color:var(--accent)}
button.ghost{background:transparent;border-color:transparent;color:var(--muted)}
button.ghost:hover{background:var(--surface2);color:var(--ink);border-color:transparent}
button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
input,textarea,select{font-family:var(--sans);font-size:1em;color:var(--ink);background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:5px 8px}
textarea.code,input.code,.code{font-family:var(--mono)}
textarea{resize:vertical;width:100%;line-height:1.5}
.main{flex:1;min-height:0;padding:10px 12px;display:flex;flex-direction:column;gap:8px;overflow:auto}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.row-between{display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.grid2,.split{display:grid;grid-template-columns:1fr 1fr;gap:8px;flex:1;min-height:200px}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:9px 10px;display:flex;flex-direction:column;gap:7px;min-width:0;min-height:0}
.label{font-family:var(--sans);font-size:11px;font-weight:600;letter-spacing:.03em;text-transform:uppercase;color:var(--muted)}
.metrics{display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.metrics b{color:var(--ink);font-family:var(--sans);font-variant-numeric:tabular-nums;font-weight:600}
.mono{font-family:var(--sans);font-variant-numeric:tabular-nums}
.tabs{display:flex;gap:2px;border-bottom:1px solid var(--border)}
.tab{background:transparent;border:none;border-bottom:2px solid transparent;border-radius:0;padding:5px 10px;color:var(--muted);font-weight:500}
.tab:hover{background:transparent;color:var(--ink);border-color:transparent}
.tab.active{color:var(--accent);border-bottom-color:var(--accent);background:transparent}
.toast{position:fixed;right:14px;bottom:14px;background:var(--ink);color:var(--surface);padding:6px 12px;border-radius:var(--radius);font-size:12px;opacity:0;pointer-events:none;transition:opacity .15s;z-index:50}
.toast.show{opacity:.96}
.err{color:var(--bad);font-size:12px}
.ok{color:var(--ok);font-size:12px}
.warn{color:var(--warn);font-size:12px}
.muted{color:var(--muted)}
.swatches{display:flex;gap:4px;align-items:center}
.swatch{width:16px;height:16px;padding:0;border-radius:4px;border:1px solid var(--border)}
.swatch.active{outline:2px solid var(--ink);outline-offset:1px}
.divider{width:1px;height:18px;background:var(--border);margin:0 2px}
@media (max-width:680px){
  .grid2,.split{grid-template-columns:1fr}
  .hide-sm{display:none}
}
@media print{
  .topbar,.toast,.no-print{display:none!important}
  body{background:#fff;color:#111}
  .main{padding:0;overflow:visible}
  .panel{border:none;padding:0}
}
)CSS";
    html += extra_css;
    html += "</style></head><body data-tool=\"" + esc_id + "\">";
    html += "<header class=\"topbar\"><div class=\"brand\">"
            "<svg class=\"yaver-mark\" viewBox=\"0 0 28 28\" aria-hidden=\"true\">"
            "<path d=\"M7 10L4.2 3.2l5.2 3.3L14 1.8l4.6 4.7 5.2-3.3L21 10z\" fill=\"#FF2A9D\" stroke=\"#18161A\" stroke-width=\"1.35\" stroke-linejoin=\"round\"/>"
            "<rect x=\"4.5\" y=\"9\" width=\"19\" height=\"16.8\" rx=\"5.5\" fill=\"#39FF14\" stroke=\"#18161A\" stroke-width=\"1.5\"/>"
            "<circle cx=\"14\" cy=\"17.4\" r=\"5.3\" fill=\"#18161A\"/>"
            "<circle cx=\"14\" cy=\"17.4\" r=\"4.2\" fill=\"#FF7A00\"/>"
            "<circle cx=\"14\" cy=\"17.4\" r=\"1.85\" fill=\"#18161A\"/>"
            "<circle cx=\"15.4\" cy=\"16.0\" r=\"0.95\" fill=\"#FFFFFF\"/>"
            "</svg>"
            "<h1 id=\"tool-title\">" + esc_title + "</h1></div>"
            "<div class=\"controls\">"
            "<button id=\"btn-font-dec\" class=\"ghost\" title=\"Smaller text\">A-</button>"
            "<button id=\"btn-font-inc\" class=\"ghost\" title=\"Larger text\">A+</button>"
            "<button id=\"btn-theme\" aria-pressed=\"false\" title=\"Switch color theme (Alt+T)\">"
            "<svg viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" aria-hidden=\"true\">"
            "<path d=\"M12.6 9.8A5.4 5.4 0 0 1 6.2 3.4a5.6 5.6 0 1 0 6.4 6.4Z\"/></svg>"
            "<span id=\"btn-theme-lbl\">Dark</span></button>"
            "<button id=\"btn-reset\" class=\"ghost\" title=\"Reset tool\">Reset</button>"
            "</div></header>";
    html += "<main class=\"main\">";
    html += body_html;
    html += "</main><div id=\"toast\" class=\"toast\" role=\"status\" aria-live=\"polite\"></div><script>";
    html += R"JS(
(function(){
  const root=document.documentElement;
  let baseSize=13;
  const toastEl=document.getElementById('toast');
  let toastT=0;
  window.__yaverToast=function(msg){
    if(!toastEl)return;
    toastEl.textContent=msg;
    toastEl.classList.add('show');
    clearTimeout(toastT);
    toastT=setTimeout(()=>toastEl.classList.remove('show'),1600);
  };
  window.__yaverCopy=function(text,label){
    const s=String(text==null?'':text);
    const done=()=>window.__yaverToast((label||'Copied')+' ('+s.length+' chars)');
    if(navigator.clipboard&&navigator.clipboard.writeText){
      navigator.clipboard.writeText(s).then(done).catch(()=>fallback());
    }else fallback();
    function fallback(){
      try{
        const ta=document.createElement('textarea');
        ta.value=s;ta.style.position='fixed';ta.style.opacity='0';
        document.body.appendChild(ta);ta.select();
        document.execCommand('copy');ta.remove();done();
      }catch(e){window.__yaverToast('Copy unavailable');}
    }
  };
  window.__yaverSetTheme=function(mode){
    const next=mode==='toggle'?(root.dataset.theme==='dark'?'light':'dark'):mode;
    const isDark=(next==='dark');
    root.dataset.theme=isDark?'dark':'light';
    const b=document.getElementById('btn-theme');
    const lbl=document.getElementById('btn-theme-lbl');
    if(b)b.setAttribute('aria-pressed',isDark?'true':'false');
    if(lbl)lbl.textContent=isDark?'Light':'Dark';
    else if(b)b.textContent=isDark?'Light':'Dark';
    return root.dataset.theme;
  };
  window.__yaverSetFont=function(delta,exact){
    baseSize=exact?exact:Math.max(10,Math.min(22,baseSize+delta));
    root.style.setProperty('--base-size',baseSize+'px');
    return baseSize;
  };
  window.__yaverSetAccent=function(hex){
    if(!/^#[0-9a-fA-F]{6}$/.test(hex))return hex;
    root.style.setProperty('--accent',hex);
    const r=parseInt(hex.slice(1,3),16),g=parseInt(hex.slice(3,5),16),b=parseInt(hex.slice(5,7),16);
    root.style.setProperty('--accent-soft','rgba('+r+','+g+','+b+',0.12)');
    return hex;
  };
  const bCopy=document.getElementById('btn-top-copy');
  const bDec=document.getElementById('btn-font-dec');
  const bInc=document.getElementById('btn-font-inc');
  const bTheme=document.getElementById('btn-theme');
  const bReset=document.getElementById('btn-reset');
  if(bCopy)bCopy.addEventListener('click',()=>{
    if(typeof window.__yaverExport==='function')window.__yaverExport();
    else{
      const el=document.getElementById('sample-input')||document.querySelector('textarea');
      if(el)window.__yaverCopy(el.value,'Copied');
    }
  });
  if(bDec)bDec.addEventListener('click',()=>window.__yaverSetFont(-1));
  if(bInc)bInc.addEventListener('click',()=>window.__yaverSetFont(1));
  if(bTheme)bTheme.addEventListener('click',()=>window.__yaverSetTheme('toggle'));
  if(bReset)bReset.addEventListener('click',()=>{
    if(typeof window.__yaverReset==='function')window.__yaverReset();
    window.__yaverToast('Reset');
  });
  document.addEventListener('keydown',function(e){
    const mod=e.ctrlKey||e.metaKey;
    if(e.altKey&&e.key.toLowerCase()==='t'){e.preventDefault();window.__yaverSetTheme('toggle');}
    else if(mod&&e.key==='Enter'){
      if(typeof window.__yaverRun==='function'){e.preventDefault();window.__yaverRun();}
    }else if(mod&&e.shiftKey&&e.key.toLowerCase()==='c'){
      if(typeof window.__yaverExport==='function'){e.preventDefault();window.__yaverExport();}
    }else if(e.key==='Escape'){
      if(typeof window.__yaverEscape==='function'){window.__yaverEscape();}
      else{
        const flt=document.querySelector('#filter-input,#csv-filter,#sql-where,#rpt-search,[data-filter]');
        if(flt&&flt.value){flt.value='';flt.dispatchEvent(new Event('input',{bubbles:true}));window.__yaverToast('Filter cleared');}
      }
    }
  });
})();
)JS";
    html += tool_js;
    html += "</script></body></html>";
    return html;
}

// ---------- Existing 12 Curated Micro-Tools (upgraded to Studio Workbench) ----------

std::string render_capital_highlighter(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "YAVER inspects Capital Letters in Real Time. Edit this text or toggle filters."
        : std::string(sample);

    const std::string css = R"CSS(
.preview{font-family:var(--mono);font-size:1.05em;line-height:1.7;white-space:pre-wrap;word-break:break-word;overflow:auto;flex:1;min-height:160px;padding:10px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius)}
.cap{background:var(--accent-soft);color:var(--accent);font-weight:700;border-bottom:2px solid var(--accent);border-radius:2px;padding:0 1px}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<div class=\"row\">"
        "<span class=\"label\">Accent</span>"
        "<div class=\"swatches\">"
        "<button class=\"swatch active\" data-color=\"#0F52BA\" style=\"background:#0F52BA\" title=\"Cobalt\"></button>"
        "<button class=\"swatch\" data-color=\"#157F3C\" style=\"background:#157F3C\" title=\"Forest\"></button>"
        "<button class=\"swatch\" data-color=\"#B45309\" style=\"background:#B45309\" title=\"Amber\"></button>"
        "<button class=\"swatch\" data-color=\"#B91C1C\" style=\"background:#B91C1C\" title=\"Crimson\"></button>"
        "</div>"
        "<label class=\"row\" style=\"gap:5px;cursor:pointer;font-size:12px\"><input type=\"checkbox\" id=\"chk-cap-only\"><span>Only words with capitals</span></label>"
        "<button id=\"btn-upper\">UPPER</button>"
        "<button id=\"btn-lower\">lower</button>"
        "<button id=\"btn-title\">Title</button>"
        "</div>"
        "<div class=\"metrics\">"
        "<span>Chars <b id=\"st-total\">0</b></span>"
        "<span>Upper <b id=\"st-upper\">0</b></span>"
        "<span>Words <b id=\"st-words\">0</b></span>"
        "<span>Cap words <b id=\"st-capwords\">0</b></span>"
        "<span>Ratio <b id=\"st-pct\">0%</b></span>"
        "</div></div>"
        "<div class=\"split\">"
        "<div class=\"panel\"><span class=\"label\">Input Text</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"12\" style=\"flex:1\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Highlighted Inspector</span>"
        "<div id=\"cap-preview\" class=\"preview\"></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input');
const prev=document.getElementById('cap-preview');
const chkOnly=document.getElementById('chk-cap-only');
let upperRe;
try{upperRe=new RegExp('\\p{Lu}','u');}catch(e){upperRe=/[A-Z]/;}
function isUpper(ch){return upperRe.test(ch);}
function render(){
  const txt=inp.value;
  let upperCount=0,words=0,capWords=0;
  const frag=document.createDocumentFragment();
  const parts=txt.split(/(\s+)/);
  for(const part of parts){
    if(!part)continue;
    if(/^\s+$/.test(part)){
      if(!chkOnly.checked)frag.appendChild(document.createTextNode(part));
      continue;
    }
    words++;
    let hasCap=false;
    for(const ch of part){if(isUpper(ch)){hasCap=true;upperCount++;}}
    if(hasCap)capWords++;
    if(chkOnly.checked&&!hasCap)continue;
    const wSpan=document.createElement('span');
    for(const ch of part){
      if(isUpper(ch)){
        const m=document.createElement('mark');
        m.className='cap';m.textContent=ch;
        wSpan.appendChild(m);
      }else{
        wSpan.appendChild(document.createTextNode(ch));
      }
    }
    frag.appendChild(wSpan);
    if(chkOnly.checked)frag.appendChild(document.createTextNode(' '));
  }
  prev.textContent='';prev.appendChild(frag);
  const total=Array.from(txt).length;
  document.getElementById('st-total').textContent=total;
  document.getElementById('st-upper').textContent=upperCount;
  document.getElementById('st-words').textContent=words;
  document.getElementById('st-capwords').textContent=capWords;
  document.getElementById('st-pct').textContent=(total?((upperCount*100)/total).toFixed(1):'0.0')+'%';
}
function getExport(){
  return chkOnly.checked?inp.value.split(/\s+/).filter(w=>Array.from(w).some(isUpper)).join(' '):inp.value;
}
inp.addEventListener('input',render);
chkOnly.addEventListener('change',render);
document.querySelectorAll('.swatch').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('.swatch').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    window.__yaverSetAccent(btn.dataset.color);
  });
});
document.getElementById('btn-upper').addEventListener('click',()=>{inp.value=inp.value.toUpperCase();render();});
document.getElementById('btn-lower').addEventListener('click',()=>{inp.value=inp.value.toLowerCase();render();});
document.getElementById('btn-title').addEventListener('click',()=>{
  inp.value=inp.value.toLowerCase().replace(/(^|\s)(\S)/g,(_,sp,c)=>sp+c.toUpperCase());render();
});
window.__yaverRun=render;
window.__yaverExport=()=>window.__yaverCopy(getExport(),'Copied text');
window.__yaverEscape=()=>{if(chkOnly.checked){chkOnly.checked=false;render();}};
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;chkOnly.checked=false;window.__yaverSetAccent('#0F52BA');render();};
render();
)JS";

    return build_tool_shell("capital-highlighter", "Capital Letter Highlighter", body, css, js);
}

std::string render_regex_lab(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "Order #A-1042 shipped 2026-12-28 (qty: 3)\nOrder #B-2099 pending 2026-12-29 (qty: 12)"
        : std::string(sample);

    const std::string css = R"CSS(
.hl{background:var(--accent-soft);color:var(--accent);border-bottom:2px solid var(--accent);border-radius:2px;font-weight:600}
.preview{font-family:var(--mono);font-size:12.5px;white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px;min-height:110px;overflow:auto;flex:1}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px}
th,td{border-bottom:1px solid var(--border);padding:4px 6px;text-align:left}
th{color:var(--muted);font-family:var(--sans);font-size:11px;font-weight:600;text-transform:uppercase}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<input id=\"re-pat\" class=\"code\" style=\"flex:2;min-width:180px\" value=\"#([A-Z])-(\\d+)\" placeholder=\"Regex pattern\">"
        "<div class=\"row\" style=\"gap:6px;font-size:12px\">"
        "<label><input type=\"checkbox\" id=\"fl-g\" checked> g</label>"
        "<label><input type=\"checkbox\" id=\"fl-i\"> i</label>"
        "<label><input type=\"checkbox\" id=\"fl-m\"> m</label>"
        "<label><input type=\"checkbox\" id=\"fl-s\"> s</label>"
        "</div>"
        "<input id=\"re-rep\" class=\"code\" style=\"flex:1;min-width:120px\" value=\"[$1:$2]\" placeholder=\"Replace with\">"
        "<span class=\"metrics\"><span>Matches <b id=\"re-cnt\">0</b></span></span>"
        "</div>"
        "<div id=\"re-err\" class=\"err\"></div>"
        "<div class=\"split\">"
        "<div class=\"panel\"><span class=\"label\">Test Text</span><textarea id=\"sample-input\" class=\"code\" rows=\"7\" spellcheck=\"false\">" +
        escape_html(init_text) + "</textarea>"
        "<span class=\"label\">Highlighted Matches</span><div id=\"re-prev\" class=\"preview\"></div></div>"
        "<div class=\"panel\"><span class=\"label\">Replace Preview</span><div id=\"re-out\" class=\"preview\"></div>"
        "<span class=\"label\">Capture Groups</span><div style=\"overflow:auto;max-height:190px\">"
        "<table><thead><tr><th>#</th><th>Idx</th><th>Match</th><th>Groups</th></tr></thead><tbody id=\"re-tbl\"></tbody></table></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const patEl=document.getElementById('re-pat');
const repEl=document.getElementById('re-rep');
const txtEl=document.getElementById('sample-input');
const prevEl=document.getElementById('re-prev');
const outEl=document.getElementById('re-out');
const tblEl=document.getElementById('re-tbl');
const errEl=document.getElementById('re-err');
const cntEl=document.getElementById('re-cnt');
function run(){
  const flags=['g','i','m','s'].filter(f=>document.getElementById('fl-'+f).checked).join('');
  errEl.textContent='';
  let re;
  try{re=new RegExp(patEl.value,flags);}catch(e){errEl.textContent=e.message;cntEl.textContent='0';return;}
  const text=txtEl.value;
  const frag=document.createDocumentFragment();
  tblEl.textContent='';
  let last=0,count=0;
  const matches=[];
  if(re.global){
    let m;
    while((m=re.exec(text))!==null && count<500){
      matches.push(m);count++;
      if(m[0].length===0){re.lastIndex++;if(re.lastIndex>text.length)break;}
    }
  }else{
    const m=re.exec(text);if(m){matches.push(m);count=1;}
  }
  matches.forEach((m,idx)=>{
    if(m.index>last)frag.appendChild(document.createTextNode(text.slice(last,m.index)));
    const mk=document.createElement('mark');mk.className='hl';mk.textContent=m[0];
    frag.appendChild(mk);
    last=m.index+m[0].length;
    const tr=document.createElement('tr');
    const g=m.slice(1).map((x,i)=>'$'+(i+1)+'='+(x===undefined?'null':x)).join(', ');
    [String(idx+1),String(m.index),m[0],g].forEach(val=>{
      const td=document.createElement('td');td.textContent=val;tr.appendChild(td);
    });
    tblEl.appendChild(tr);
  });
  if(last<text.length)frag.appendChild(document.createTextNode(text.slice(last)));
  prevEl.textContent='';prevEl.appendChild(frag);
  cntEl.textContent=String(count);
  try{outEl.textContent=text.replace(new RegExp(patEl.value,flags),repEl.value);}catch(e){outEl.textContent='';}
}
[patEl,repEl,txtEl].forEach(el=>el.addEventListener('input',run));
['g','i','m','s'].forEach(f=>document.getElementById('fl-'+f).addEventListener('change',run));
window.__yaverRun=run;
window.__yaverExport=()=>window.__yaverCopy(outEl.textContent,'Copied output');
window.__yaverReset=()=>{patEl.value='#([A-Z])-(\\d+)';repEl.value='[$1:$2]';txtEl.value=DEFAULT_TEXT;document.getElementById('fl-i').checked=false;run();};
run();
)JS";

    return build_tool_shell("regex-lab", "RegExp Lab", body, css, js);
}

std::string render_json_explorer(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "{\"name\":\"YAVER\",\"offline\":true,\"engine\":{\"quant\":\"Q4\",\"threads\":4},\"tags\":[\"cpp20\",\"avx2\",\"local\"]}"
        : std::string(sample);

    const std::string css = R"CSS(
.tree{font-family:var(--mono);font-size:12px;overflow:auto;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px;flex:1;min-height:200px}
.tree details{margin-left:14px}
.tree summary{cursor:pointer;color:var(--ink)}
.k{color:var(--accent)}.s{color:var(--ok)}.n{color:var(--warn)}.b{color:var(--bad)}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<div class=\"row\">"
        "<button id=\"j-fmt\" class=\"primary\">Format</button>"
        "<button id=\"j-min\">Minify</button>"
        "<input id=\"filter-input\" data-filter placeholder=\"Filter keys...\" style=\"width:150px\">"
        "</div>"
        "<div class=\"metrics\">"
        "<span>Keys <b id=\"j-keys\">0</b></span>"
        "<span>Depth <b id=\"j-depth\">0</b></span>"
        "<span>Bytes <b id=\"j-bytes\">0</b></span>"
        "</div></div>"
        "<div id=\"j-status\" class=\"ok\"></div>"
        "<div class=\"split\">"
        "<div class=\"panel\"><span class=\"label\">JSON Input</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"14\" style=\"flex:1\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Tree View</span><div id=\"j-tree\" class=\"tree\"></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input');
const tree=document.getElementById('j-tree');
const st=document.getElementById('j-status');
const flt=document.getElementById('filter-input');
function measure(v,d){
  if(v===null||typeof v!=='object')return{keys:0,depth:d};
  let keys=0,mx=d;
  const entries=Array.isArray(v)?v:Object.values(v);
  if(!Array.isArray(v))keys+=Object.keys(v).length;
  for(const c of entries){const r=measure(c,d+1);keys+=r.keys;if(r.depth>mx)mx=r.depth;}
  return{keys,depth:mx};
}
function matchesFilter(key,val,q){
  if(!q)return true;
  if(key!==null&&key.toLowerCase().includes(q))return true;
  if(val===null||typeof val!=='object')return String(val).toLowerCase().includes(q);
  const items=Array.isArray(val)?val.map((x,i)=>[String(i),x]):Object.entries(val);
  return items.some(([k,v])=>matchesFilter(k,v,q));
}
function buildNode(key,val,depth,q){
  if(val!==null&&typeof val==='object'){
    const isArr=Array.isArray(val);
    const det=document.createElement('details');
    if(depth<2||q)det.open=true;
    const sum=document.createElement('summary');
    if(key!==null){const ks=document.createElement('span');ks.className='k';ks.textContent=key+': ';sum.appendChild(ks);}
    const info=document.createElement('span');info.className='muted';
    info.textContent=isArr?('['+val.length+']'):('{'+Object.keys(val).length+'}');
    sum.appendChild(info);det.appendChild(sum);
    if(isArr){val.forEach((item,i)=>{if(matchesFilter(String(i),item,q))det.appendChild(buildNode(String(i),item,depth+1,q));});}
    else{Object.keys(val).forEach(k=>{if(matchesFilter(k,val[k],q))det.appendChild(buildNode(k,val[k],depth+1,q));});}
    return det;
  }
  const div=document.createElement('div');div.style.marginLeft='14px';
  if(key!==null){const ks=document.createElement('span');ks.className='k';ks.textContent=key+': ';div.appendChild(ks);}
  const vs=document.createElement('span');
  if(typeof val==='string'){vs.className='s';vs.textContent='"'+val+'"';}
  else if(typeof val==='number'){vs.className='n';vs.textContent=String(val);}
  else{vs.className='b';vs.textContent=String(val);}
  div.appendChild(vs);return div;
}
function posToLineCol(str,pos){
  let line=1,col=1;
  for(let i=0;i<Math.min(pos,str.length);i++){if(str[i]==='\n'){line++;col=1;}else col++;}
  return line+':'+col;
}
function parse(){
  const raw=inp.value;
  const q=flt.value.trim().toLowerCase();
  document.getElementById('j-bytes').textContent=String(raw.length);
  tree.textContent='';
  try{
    const obj=JSON.parse(raw);
    const m=measure(obj,0);
    document.getElementById('j-keys').textContent=String(m.keys);
    document.getElementById('j-depth').textContent=String(m.depth);
    st.className='ok';st.textContent='Valid JSON';
    tree.appendChild(buildNode(null,obj,0,q));
    return obj;
  }catch(e){
    const match=/position\s+(\d+)/i.exec(e.message);
    const loc=match?(' (line:col '+posToLineCol(raw,Number(match[1]))+')'):'';
    st.className='err';st.textContent=e.message+loc;
    document.getElementById('j-keys').textContent='0';
    document.getElementById('j-depth').textContent='0';
    return undefined;
  }
}
document.getElementById('j-fmt').addEventListener('click',()=>{const o=parse();if(o!==undefined){inp.value=JSON.stringify(o,null,2);parse();}});
document.getElementById('j-min').addEventListener('click',()=>{const o=parse();if(o!==undefined){inp.value=JSON.stringify(o);parse();}});
inp.addEventListener('input',parse);
flt.addEventListener('input',parse);
window.__yaverRun=()=>{const o=parse();if(o!==undefined){inp.value=JSON.stringify(o,null,2);parse();}};
window.__yaverExport=()=>window.__yaverCopy(inp.value,'Copied JSON');
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;flt.value='';parse();};
parse();
)JS";

    return build_tool_shell("json-explorer", "JSON Explorer", body, css, js);
}

std::string render_text_diff(std::string_view sample) {
    const std::string left_init = sample.empty()
        ? "alpha\nbeta\ngamma\ndelta\nepsilon"
        : std::string(sample);
    const std::string right_init = sample.empty()
        ? "alpha\nBETA\ngamma\nzeta\nepsilon\ntheta"
        : std::string(sample);

    const std::string css = R"CSS(
.diff-box{font-family:var(--mono);font-size:12px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);overflow:auto;flex:1;min-height:180px}
.dline{display:flex;gap:8px;padding:1px 8px;white-space:pre}
.dln{color:var(--muted);min-width:26px;text-align:right;user-select:none}
.dadd{background:var(--ok-soft);color:var(--ok)}
.ddel{background:var(--bad-soft);color:var(--bad)}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<div class=\"row\"><button id=\"df-swap\">Swap A / B</button>"
        "<label style=\"font-size:12px;display:flex;gap:4px;align-items:center\"><input type=\"checkbox\" id=\"df-ws\"> Ignore whitespace</label></div>"
        "<div class=\"metrics\">"
        "<span>Added <b id=\"df-add\" style=\"color:var(--ok)\">0</b></span>"
        "<span>Removed <b id=\"df-del\" style=\"color:var(--bad)\">0</b></span>"
        "<span>Hunks <b id=\"df-hunk\">0</b></span>"
        "<span>Same <b id=\"df-same\">0</b></span>"
        "</div></div>"
        "<div class=\"split\" style=\"flex:0;min-height:140px\">"
        "<div class=\"panel\"><span class=\"label\">Original (A)</span><textarea id=\"sample-input\" class=\"code\" rows=\"6\" spellcheck=\"false\">" +
        escape_html(left_init) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Modified (B)</span><textarea id=\"df-b\" class=\"code\" rows=\"6\" spellcheck=\"false\">" +
        escape_html(right_init) + "</textarea></div></div>"
        "<div class=\"panel\" style=\"flex:1\"><span class=\"label\">LCS Unified Diff</span><div id=\"df-out\" class=\"diff-box\"></div></div>";

    std::string js = "const DEF_A=\"" + escape_js_string(left_init) + "\";const DEF_B=\"" + escape_js_string(right_init) + "\";";
    js += R"JS(
const aEl=document.getElementById('sample-input');
const bEl=document.getElementById('df-b');
const wsEl=document.getElementById('df-ws');
const outEl=document.getElementById('df-out');
let lastPatch='';
function norm(s){return wsEl.checked?s.trim().replace(/\s+/g,' '):s;}
function computeDiff(a,b){
  const n=a.length,m=b.length;
  if(n*m>160000){
    const ops=[];let i=0,j=0;
    while(i<n||j<m){
      if(i<n&&j<m&&norm(a[i])===norm(b[j])){ops.push(['=',a[i],i+1,j+1]);i++;j++;}
      else if(i<n){ops.push(['-',a[i],i+1,0]);i++;}
      else{ops.push(['+',b[j],0,j+1]);j++;}
    }
    return ops;
  }
  const dp=Array.from({length:n+1},()=>new Int32Array(m+1));
  for(let i=n-1;i>=0;i--){
    for(let j=m-1;j>=0;j--){
      dp[i][j]=norm(a[i])===norm(b[j])?dp[i+1][j+1]+1:Math.max(dp[i+1][j],dp[i][j+1]);
    }
  }
  const ops=[];let i=0,j=0;
  while(i<n&&j<m){
    if(norm(a[i])===norm(b[j])){ops.push(['=',a[i],i+1,j+1]);i++;j++;}
    else if(dp[i+1][j]>=dp[i][j+1]){ops.push(['-',a[i],i+1,0]);i++;}
    else{ops.push(['+',b[j],0,j+1]);j++;}
  }
  while(i<n){ops.push(['-',a[i],i+1,0]);i++;}
  while(j<m){ops.push(['+',b[j],0,j+1]);j++;}
  return ops;
}
function render(){
  const ops=computeDiff(aEl.value.split('\n'),bEl.value.split('\n'));
  outEl.textContent='';
  let add=0,del=0,same=0,hunks=0,inHunk=false;
  const patchLines=[];
  for(const [op,line,la,lb] of ops){
    if(op==='+'){add++;if(!inHunk){hunks++;inHunk=true;}}
    else if(op==='-'){del++;if(!inHunk){hunks++;inHunk=true;}}
    else{same++;inHunk=false;}
    patchLines.push(op+' '+line);
    const row=document.createElement('div');
    row.className='dline'+(op==='+'?' dadd':(op==='-'?' ddel':''));
    const s1=document.createElement('span');s1.className='dln';s1.textContent=la||'';
    const s2=document.createElement('span');s2.className='dln';s2.textContent=lb||'';
    const s3=document.createElement('span');s3.textContent=op+' '+line;
    row.appendChild(s1);row.appendChild(s2);row.appendChild(s3);
    outEl.appendChild(row);
  }
  lastPatch=patchLines.join('\n');
  document.getElementById('df-add').textContent=String(add);
  document.getElementById('df-del').textContent=String(del);
  document.getElementById('df-same').textContent=String(same);
  document.getElementById('df-hunk').textContent=String(hunks);
}
aEl.addEventListener('input',render);bEl.addEventListener('input',render);wsEl.addEventListener('change',render);
document.getElementById('df-swap').addEventListener('click',()=>{const t=aEl.value;aEl.value=bEl.value;bEl.value=t;render();});
window.__yaverRun=render;
window.__yaverExport=()=>window.__yaverCopy(lastPatch,'Copied diff');
window.__yaverReset=()=>{aEl.value=DEF_A;bEl.value=DEF_B;wsEl.checked=false;render();};
render();
)JS";

    return build_tool_shell("text-diff", "Text Diff Viewer", body, css, js);
}

std::string render_color_oklch_lab() {
    const std::string css = R"CSS(
.ramp{display:grid;grid-template-columns:repeat(9,1fr);gap:4px}
.chip{height:52px;border-radius:var(--radius);border:1px solid var(--border);cursor:pointer;display:flex;align-items:flex-end;justify-content:center;padding:4px;font-family:var(--mono);font-size:10px}
.wcag-card{border-radius:var(--radius);border:1px solid var(--border);padding:20px;font-size:16px;font-weight:600}
.grade{font-size:11.5px;font-weight:600;padding:2px 6px;border-radius:4px;border:1px solid var(--border)}
.pass{color:var(--ok);border-color:var(--ok);background:var(--ok-soft)}
.fail{color:var(--bad);border-color:var(--bad);background:var(--bad-soft)}
@media (max-width:680px){.ramp{grid-template-columns:repeat(3,1fr)}}
)CSS";

    const std::string body = R"HTML(
<div class="split" style="flex:0;min-height:110px">
  <div class="panel">
    <span class="label">Foreground</span>
    <div class="row"><input type="color" id="c-fg-pick" value="#0f52ba"><input id="sample-input" class="code" value="#0f52ba" style="width:110px"><button id="c-swap">Swap</button></div>
    <div class="mono muted" id="c-fg-info" style="font-size:12px"></div>
  </div>
  <div class="panel">
    <span class="label">Background</span>
    <div class="row"><input type="color" id="c-bg-pick" value="#ffffff"><input id="c-bg" class="code" value="#ffffff" style="width:110px"></div>
    <div class="mono muted" id="c-bg-info" style="font-size:12px"></div>
  </div>
</div>
<div class="panel">
  <div class="row-between">
    <span class="label">WCAG Contrast</span>
    <div class="row"><span class="metrics"><span>Ratio <b id="c-ratio">1.00:1</b></span></span><span id="p-aa" class="grade">AA</span><span id="p-aaa" class="grade">AAA</span><span id="p-aal" class="grade">AA Large</span></div>
  </div>
  <div id="c-card" class="wcag-card">The quick brown fox jumps over the lazy dog — 0123456789</div>
</div>
<div class="panel">
  <span class="label">Tint / Shade Ramp (Click to copy hex)</span>
  <div id="c-ramp" class="ramp"></div>
</div>
)HTML";

    const std::string js = R"JS(
const fgIn=document.getElementById('sample-input'),fgPk=document.getElementById('c-fg-pick');
const bgIn=document.getElementById('c-bg'),bgPk=document.getElementById('c-bg-pick');
function parseHex(h){
  h=h.trim().replace(/^#/,'');
  if(h.length===3)h=h.split('').map(c=>c+c).join('');
  if(!/^[0-9a-fA-F]{6}$/.test(h))return null;
  return[parseInt(h.slice(0,2),16),parseInt(h.slice(2,4),16),parseInt(h.slice(4,6),16)];
}
function toHex(r,g,b){return '#'+[r,g,b].map(x=>Math.max(0,Math.min(255,Math.round(x))).toString(16).padStart(2,'0')).join('');}
function lin(v){const s=v/255;return s<=0.04045?s/12.92:Math.pow((s+0.055)/1.055,2.4);}
function lum(rgb){return 0.2126*lin(rgb[0])+0.7152*lin(rgb[1])+0.0722*lin(rgb[2]);}
function rgbToHsl(r,g,b){
  r/=255;g/=255;b/=255;const mx=Math.max(r,g,b),mn=Math.min(r,g,b),d=mx-mn;
  let h=0,s=0,l=(mx+mn)/2;
  if(d){s=l>0.5?d/(2-mx-mn):d/(mx+mn);h=mx===r?((g-b)/d+(g<b?6:0)):mx===g?((b-r)/d+2):((r-g)/d+4);h*=60;}
  return Math.round(h)+'deg '+Math.round(s*100)+'% '+Math.round(l*100)+'%';
}
function rgbToOklch(r,g,b){
  const lr=lin(r),lg=lin(g),lb=lin(b);
  const l=Math.cbrt(0.4122214708*lr+0.5363325363*lg+0.0514459929*lb);
  const m=Math.cbrt(0.2119034982*lr+0.6806995451*lg+0.1073969566*lb);
  const s=Math.cbrt(0.0883024619*lr+0.2817188376*lg+0.6299787005*lb);
  const L=0.2104542553*l+0.7936177850*m-0.0040720468*s;
  const A=1.9779984951*l-2.4285922050*m+0.4505937099*s;
  const B=0.0259040371*l+0.7827717662*m-0.8086757660*s;
  const C=Math.hypot(A,B);
  let H=Math.atan2(B,A)*180/Math.PI;if(H<0)H+=360;
  return 'oklch('+(L*100).toFixed(1)+'% '+C.toFixed(3)+' '+H.toFixed(1)+')';
}
function setGrade(id,ok,lbl){const el=document.getElementById(id);el.className='grade '+(ok?'pass':'fail');el.textContent=lbl+(ok?' Pass':' Fail');}
function render(){
  const fg=parseHex(fgIn.value),bg=parseHex(bgIn.value);
  if(!fg||!bg)return;
  const fgH=toHex(...fg),bgH=toHex(...bg);
  fgPk.value=fgH;bgPk.value=bgH;
  document.getElementById('c-fg-info').textContent='rgb('+fg.join(', ')+')  |  hsl('+rgbToHsl(...fg)+')  |  '+rgbToOklch(...fg);
  document.getElementById('c-bg-info').textContent='rgb('+bg.join(', ')+')  |  hsl('+rgbToHsl(...bg)+')  |  '+rgbToOklch(...bg);
  const l1=lum(fg),l2=lum(bg),ratio=(Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05);
  document.getElementById('c-ratio').textContent=ratio.toFixed(2)+':1';
  setGrade('p-aa',ratio>=4.5,'AA');setGrade('p-aaa',ratio>=7.0,'AAA');setGrade('p-aal',ratio>=3.0,'AA Large');
  const card=document.getElementById('c-card');card.style.color=fgH;card.style.background=bgH;
  const ramp=document.getElementById('c-ramp');ramp.textContent='';
  [0.85,0.65,0.45,0.22,0,-0.2,-0.4,-0.6,-0.8].forEach(f=>{
    const nr=f>=0?fg.map(c=>c+(255-c)*f):fg.map(c=>c*(1+f));
    const hx=toHex(...nr);
    const d=document.createElement('div');d.className='chip';d.style.background=hx;
    d.style.color=lum(nr)>0.35?'#16181D':'#F6F7F9';d.textContent=hx;
    d.addEventListener('click',()=>window.__yaverCopy(hx,'Copied '+hx));
    ramp.appendChild(d);
  });
}
fgIn.addEventListener('input',render);bgIn.addEventListener('input',render);
fgPk.addEventListener('input',()=>{fgIn.value=fgPk.value;render();});
bgPk.addEventListener('input',()=>{bgIn.value=bgPk.value;render();});
document.getElementById('c-swap').addEventListener('click',()=>{const t=fgIn.value;fgIn.value=bgIn.value;bgIn.value=t;render();});
window.__yaverRun=render;
window.__yaverExport=()=>window.__yaverCopy(document.getElementById('c-fg-info').textContent,'Copied color');
window.__yaverReset=()=>{fgIn.value='#0f52ba';bgIn.value='#ffffff';render();};
render();
)JS";

    return build_tool_shell("color-oklch-lab", "Color & OKLCH Lab", body, css, js);
}

std::string render_markdown_preview(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "# YAVER Offline Notes\n\nFast **pure C++20** runtime with `AVX2` and *strict CSP*.\n\n- Zero external requests\n- Instant split-pane rendering\n- Safe link sanitization\n\n> Built for speed and clarity.\n\n```cpp\nint main() { return 0; }\n```"
        : std::string(sample);

    const std::string css = R"CSS(
.md-out{overflow:auto;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:12px 14px;flex:1;min-height:220px}
.md-out h1,.md-out h2,.md-out h3{margin:.6em 0 .3em;line-height:1.25}
.md-out code{font-family:var(--mono);background:var(--surface2);padding:1px 4px;border-radius:3px;font-size:.92em}
.md-out pre{background:var(--surface2);padding:10px;border-radius:var(--radius);overflow:auto;border:1px solid var(--border)}
.md-out pre code{background:none;padding:0}
.md-out blockquote{margin:8px 0;padding:4px 12px;border-left:3px solid var(--accent);color:var(--muted)}
.md-out a{color:var(--accent)}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<button id=\"md-copy\" class=\"primary\">Copy HTML</button>"
        "<div class=\"metrics\">"
        "<span>Words <b id=\"md-words\">0</b></span>"
        "<span>Chars <b id=\"md-chars\">0</b></span>"
        "<span>Read <b id=\"md-read\">1 min</b></span>"
        "</div></div>"
        "<div class=\"split\">"
        "<div class=\"panel\"><span class=\"label\">Markdown</span><textarea id=\"sample-input\" class=\"code\" rows=\"16\" style=\"flex:1\" spellcheck=\"false\">" +
        escape_html(init_text) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Preview</span><div id=\"md-prev\" class=\"md-out\"></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),prev=document.getElementById('md-prev');
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function safeHref(u){return /^(https?:|mailto:|#)/i.test(u.trim())?esc(u.trim()):'#';}
function inline(s){
  s=esc(s);
  s=s.replace(/`([^`]+)`/g,'<code>$1</code>');
  s=s.replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/\*([^*]+)\*/g,'<em>$1</em>');
  s=s.replace(/~~([^~]+)~~/g,'<del>$1</del>');
  s=s.replace(/\[([^\]]+)\]\(([^)]+)\)/g,(_,t,u)=>'<a href="'+safeHref(u)+'" rel="noopener">'+t+'</a>');
  return s;
}
function renderMd(src){
  const lines=src.replace(/\r/g,'').split('\n');
  let out='',inCode=false,inList=false,listTag='ul';
  const closeList=()=>{if(inList){out+='</'+listTag+'>';inList=false;}};
  for(const ln of lines){
    if(ln.startsWith('```')){closeList();if(!inCode){out+='<pre><code>';inCode=true;}else{out+='</code></pre>';inCode=false;}continue;}
    if(inCode){out+=esc(ln)+'\n';continue;}
    const h=/^(#{1,6})\s+(.*)$/.exec(ln);
    if(h){closeList();const n=h[1].length;out+='<h'+n+'>'+inline(h[2])+'</h'+n+'>';continue;}
    if(/^---+$/.test(ln.trim())){closeList();out+='<hr>';continue;}
    if(ln.startsWith('> ')){closeList();out+='<blockquote>'+inline(ln.slice(2))+'</blockquote>';continue;}
    const ul=/^[-*]\s+(.*)$/.exec(ln);
    if(ul){if(!inList||listTag!=='ul'){closeList();out+='<ul>';inList=true;listTag='ul';}out+='<li>'+inline(ul[1])+'</li>';continue;}
    const ol=/^\d+\.\s+(.*)$/.exec(ln);
    if(ol){if(!inList||listTag!=='ol'){closeList();out+='<ol>';inList=true;listTag='ol';}out+='<li>'+inline(ol[1])+'</li>';continue;}
    closeList();
    if(ln.trim())out+='<p>'+inline(ln)+'</p>';
  }
  closeList();if(inCode)out+='</code></pre>';
  return out;
}
function update(){
  const raw=inp.value;
  prev.innerHTML=renderMd(raw);
  const words=(raw.trim().match(/\S+/g)||[]).length;
  document.getElementById('md-words').textContent=String(words);
  document.getElementById('md-chars').textContent=String(raw.length);
  document.getElementById('md-read').textContent=Math.max(1,Math.ceil(words/200))+' min';
}
inp.addEventListener('input',update);
document.getElementById('md-copy').addEventListener('click',()=>window.__yaverCopy(prev.innerHTML,'Copied HTML'));
window.__yaverRun=update;
window.__yaverExport=()=>window.__yaverCopy(prev.innerHTML,'Copied HTML');
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;update();};
update();
)JS";

    return build_tool_shell("markdown-preview", "Markdown Preview", body, css, js);
}

std::string render_csv_table_lab(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "name,latency_ms,score,category\nalpha,12.4,0.88,search\nbeta,8.1,0.93,ml\ngamma,19.7,0.74,tools\ndelta,6.5,0.95,ml\nepsilon,14.2,0.81,search"
        : std::string(sample);

    const std::string css = R"CSS(
.tbl-wrap{overflow:auto;border:1px solid var(--border);border-radius:var(--radius);background:var(--surface);flex:1;min-height:160px}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:6px 9px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}
td.num{font-family:var(--mono);text-align:right}
th{background:var(--surface2);cursor:pointer;position:sticky;top:0;user-select:none;font-weight:600;color:var(--muted)}
tr:hover td{background:var(--bg)}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<div class=\"row\" style=\"flex:1\">"
        "<input id=\"csv-filter\" data-filter placeholder=\"Filter rows (Esc to clear)...\" style=\"flex:1;min-width:160px\">"
        "<button id=\"csv-copy\" class=\"primary\">Copy CSV</button>"
        "</div>"
        "<div class=\"metrics\"><span>Rows <b id=\"csv-rc\">0</b></span><span>Cols <b id=\"csv-cc\">0</b></span></div>"
        "</div>"
        "<div class=\"panel\" style=\"flex:0\"><span class=\"label\">CSV / TSV Input</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"5\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea></div>"
        "<div id=\"csv-stats\" class=\"metrics\"></div>"
        "<div class=\"tbl-wrap\"><table><thead id=\"csv-hd\"></thead><tbody id=\"csv-bd\"></tbody></table></div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),flt=document.getElementById('csv-filter');
let sortCol=-1,sortAsc=true,headers=[],lastRows=[];
function parseDelim(text){
  const first=text.split('\n')[0]||'';
  const delim=(first.split('\t').length>first.split(',').length)?'\t':(first.split(';').length>first.split(',').length?';':',');
  const rows=[];let row=[],cell='',q=false;
  for(let i=0;i<text.length;i++){
    const c=text[i],n=text[i+1];
    if(q){if(c==='"'&&n==='"'){cell+='"';i++;}else if(c==='"')q=false;else cell+=c;}
    else{
      if(c==='"')q=true;
      else if(c===delim){row.push(cell);cell='';}
      else if(c==='\n'){row.push(cell);if(row.some(x=>x!==''))rows.push(row);row=[];cell='';}
      else if(c!=='\r')cell+=c;
    }
  }
  row.push(cell);if(row.some(x=>x!==''))rows.push(row);
  return rows;
}
function csvOut(){
  const esc=s=>/[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
  return [headers,...lastRows].map(r=>r.map(esc).join(',')).join('\n');
}
function render(){
  const raw=parseDelim(inp.value);
  headers=raw[0]||[];
  const q=flt.value.toLowerCase();
  let rows=raw.slice(1).filter(r=>!q||r.some(c=>c.toLowerCase().includes(q)));
  if(sortCol>=0&&sortCol<headers.length){
    rows=rows.slice().sort((a,b)=>{
      const av=a[sortCol]||'',bv=b[sortCol]||'';
      const an=Number(av),bn=Number(bv);
      const cmp=(av!==''&&bv!==''&&isFinite(an)&&isFinite(bn))?(an-bn):av.localeCompare(bv);
      return sortAsc?cmp:-cmp;
    });
  }
  lastRows=rows;
  document.getElementById('csv-rc').textContent=String(rows.length);
  document.getElementById('csv-cc').textContent=String(headers.length);
  const hd=document.getElementById('csv-hd'),bd=document.getElementById('csv-bd');
  hd.textContent='';bd.textContent='';
  const hr=document.createElement('tr');
  headers.forEach((h,i)=>{
    const th=document.createElement('th');
    th.textContent=h+(sortCol===i?(sortAsc?' [asc]':' [desc]'):'');
    th.addEventListener('click',()=>{if(sortCol===i)sortAsc=!sortAsc;else{sortCol=i;sortAsc=true;}render();});
    hr.appendChild(th);
  });
  hd.appendChild(hr);
  rows.forEach(r=>{
    const tr=document.createElement('tr');
    headers.forEach((_,i)=>{
      const v=r[i]||'';
      const td=document.createElement('td');
      if(v.trim()!==''&&isFinite(Number(v)))td.className='num';
      td.textContent=v;tr.appendChild(td);
    });
    bd.appendChild(tr);
  });
  const stEl=document.getElementById('csv-stats');stEl.textContent='';
  headers.forEach((h,i)=>{
    const nums=rows.map(r=>r[i]).filter(x=>x!==undefined&&x.trim()!==''&&isFinite(Number(x))).map(Number);
    if(nums.length){
      const mn=Math.min(...nums),mx=Math.max(...nums),mean=nums.reduce((a,b)=>a+b,0)/nums.length;
      const sp=document.createElement('span');
      sp.textContent=h+': ';
      const b=document.createElement('b');
      b.textContent='min '+mn.toFixed(2)+' / max '+mx.toFixed(2)+' / mean '+mean.toFixed(2);
      sp.appendChild(b);stEl.appendChild(sp);
    }
  });
}
inp.addEventListener('input',render);flt.addEventListener('input',render);
document.getElementById('csv-copy').addEventListener('click',()=>window.__yaverCopy(csvOut(),'Copied CSV'));
window.__yaverSetSort=function(dir){if(headers.length){sortCol=sortCol<0?0:sortCol;sortAsc=(dir==='toggle'?!sortAsc:dir!=='desc');render();}};
window.__yaverRun=render;
window.__yaverExport=()=>window.__yaverCopy(csvOut(),'Copied CSV');
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;flt.value='';sortCol=-1;render();};
render();
)JS";

    return build_tool_shell("csv-table-lab", "CSV / TSV Table Lab", body, css, js);
}

std::string render_unit_base_converter(std::string_view sample) {
    const std::string init_text = sample.empty() ? "YAVER Offline Runtime 2026" : std::string(sample);

    const std::string css = R"CSS(
.kv{display:grid;grid-template-columns:86px 1fr;gap:6px;align-items:center}
.kv span{font-size:12px;color:var(--muted)}
)CSS";

    std::string body =
        "<div class=\"panel\"><span class=\"label\">Text / Base64 / URL Encoding</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"3\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea>"
        "<div class=\"row\">"
        "<button id=\"ub-b64e\">Base64 Encode</button><button id=\"ub-b64d\">Base64 Decode</button>"
        "<button id=\"ub-urle\">URL Encode</button><button id=\"ub-urld\">URL Decode</button>"
        "<button id=\"ub-copy\" class=\"primary\">Copy Output</button>"
        "</div><textarea id=\"ub-out\" class=\"code\" rows=\"3\" readonly></textarea><div id=\"ub-err\" class=\"err\"></div></div>"
        "<div class=\"split\" style=\"flex:0;min-height:170px\">"
        "<div class=\"panel\"><span class=\"label\">Integer Radix (BigInt)</span>"
        "<div class=\"kv\">"
        "<span>Decimal</span><input id=\"rd-10\" class=\"code\" value=\"4096\">"
        "<span>Hex (0x)</span><input id=\"rd-16\" class=\"code\" value=\"1000\">"
        "<span>Binary</span><input id=\"rd-2\" class=\"code\" value=\"1000000000000\">"
        "<span>Octal</span><input id=\"rd-8\" class=\"code\" value=\"10000\">"
        "</div><div id=\"rd-err\" class=\"err\"></div></div>"
        "<div class=\"panel\"><span class=\"label\">Unix Epoch / ISO-8601</span>"
        "<div class=\"kv\">"
        "<span>Epoch (s)</span><input id=\"ts-sec\" class=\"code\" value=\"1766872800\">"
        "<span>Epoch (ms)</span><input id=\"ts-ms\" class=\"code\" value=\"1766872800000\">"
        "<span>ISO UTC</span><input id=\"ts-iso\" class=\"code\" value=\"\">"
        "</div><div class=\"row\"><button id=\"ts-now\">Now</button></div></div></div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),out=document.getElementById('ub-out'),err=document.getElementById('ub-err');
function encB64(s){const bytes=new TextEncoder().encode(s);let bin='';bytes.forEach(b=>bin+=String.fromCharCode(b));return btoa(bin);}
function decB64(s){const bin=atob(s.trim());const bytes=Uint8Array.from(bin,c=>c.charCodeAt(0));return new TextDecoder().decode(bytes);}
function runEnc(fn){err.textContent='';try{out.value=fn(inp.value);}catch(e){err.textContent=e.message;}}
document.getElementById('ub-b64e').addEventListener('click',()=>runEnc(encB64));
document.getElementById('ub-b64d').addEventListener('click',()=>runEnc(decB64));
document.getElementById('ub-urle').addEventListener('click',()=>runEnc(encodeURIComponent));
document.getElementById('ub-urld').addEventListener('click',()=>runEnc(decodeURIComponent));
document.getElementById('ub-copy').addEventListener('click',()=>window.__yaverCopy(out.value,'Copied output'));
const rErr=document.getElementById('rd-err');
function parseBigIntRadix(str,radix){
  let s=str.trim().toLowerCase().replace(/_/g,'');
  let neg=false;if(s.startsWith('-')){neg=true;s=s.slice(1);}
  if(radix===16&&s.startsWith('0x'))s=s.slice(2);
  if(radix===2&&s.startsWith('0b'))s=s.slice(2);
  if(radix===8&&s.startsWith('0o'))s=s.slice(2);
  if(!s)throw new Error('Empty number');
  const digits='0123456789abcdef'.slice(0,radix);
  let val=0n,base=BigInt(radix);
  for(const ch of s){const d=digits.indexOf(ch);if(d<0)throw new Error('Invalid base-'+radix+' digit: '+ch);val=val*base+BigInt(d);}
  return neg?-val:val;
}
function syncRadix(srcRadix){
  rErr.textContent='';
  try{
    const v=parseBigIntRadix(document.getElementById('rd-'+srcRadix).value,srcRadix);
    [10,16,2,8].forEach(r=>{if(r!==srcRadix)document.getElementById('rd-'+r).value=v.toString(r);});
  }catch(e){rErr.textContent=e.message;}
}
[10,16,2,8].forEach(r=>document.getElementById('rd-'+r).addEventListener('input',()=>syncRadix(r)));
const tsSec=document.getElementById('ts-sec'),tsMs=document.getElementById('ts-ms'),tsIso=document.getElementById('ts-iso');
function setFromMs(ms){if(!isFinite(ms))return;const d=new Date(ms);if(isNaN(d))return;tsSec.value=String(Math.floor(ms/1000));tsMs.value=String(Math.floor(ms));tsIso.value=d.toISOString();}
tsSec.addEventListener('input',()=>setFromMs(Number(tsSec.value)*1000));
tsMs.addEventListener('input',()=>setFromMs(Number(tsMs.value)));
tsIso.addEventListener('change',()=>{const t=Date.parse(tsIso.value);if(!isNaN(t))setFromMs(t);});
document.getElementById('ts-now').addEventListener('click',()=>setFromMs(Date.now()));
window.__yaverRun=()=>runEnc(encB64);
window.__yaverExport=()=>window.__yaverCopy(out.value,'Copied output');
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;out.value='';err.textContent='';document.getElementById('rd-10').value='4096';syncRadix(10);setFromMs(1766872800000);runEnc(encB64);};
setFromMs(1766872800000);runEnc(encB64);
)JS";

    return build_tool_shell("unit-base-converter", "Base, Encoding & Time Converter", body, css, js);
}

std::string render_timer_pomodoro() {
    const std::string css = R"CSS(
.clock-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;padding:18px;flex:1}
.clock-svg{width:210px;height:210px}
.clock-txt{font-family:var(--mono);font-size:22px;font-weight:700;font-variant-numeric:tabular-nums}
.laps{font-family:var(--mono);font-size:12px;max-height:140px;overflow:auto;width:100%}
)CSS";

    const std::string body = R"HTML(
<div class="tabs" id="tm-tabs">
  <button class="tab active" data-mode="pomo">Pomodoro 25/5</button>
  <button class="tab" data-mode="down">Countdown</button>
  <button class="tab" data-mode="stop">Stopwatch</button>
</div>
<div class="panel clock-wrap">
  <svg class="clock-svg" viewBox="0 0 120 120">
    <circle cx="60" cy="60" r="52" fill="none" stroke="var(--border)" stroke-width="5"/>
    <circle id="tm-ring" cx="60" cy="60" r="52" fill="none" stroke="var(--accent)" stroke-width="5" stroke-linecap="round"
            stroke-dasharray="326.7" stroke-dashoffset="0" transform="rotate(-90 60 60)"/>
    <text id="tm-disp" x="60" y="66" text-anchor="middle" fill="var(--ink)" class="clock-txt">25:00</text>
  </svg>
  <div class="row">
    <label class="row" style="gap:4px;font-size:12px"><span class="muted">Minutes</span><input id="tm-min" class="code" type="number" min="1" max="180" value="25" style="width:66px"></label>
    <button id="tm-start" class="primary">Start (Space)</button>
    <button id="tm-lap">Lap (L)</button>
    <button id="tm-zero">Clear (R)</button>
    <button id="tm-chime">Chime</button>
  </div>
  <div id="tm-phase" class="muted" style="font-size:12px">Ready — Focus session</div>
</div>
<div class="panel"><span class="label">Lap Log</span><div id="tm-laps" class="laps"></div></div>
)HTML";

    const std::string js = R"JS(
let mode='pomo',running=false,timerId=0,totalMs=25*60000,remainMs=25*60000,elapsedMs=0,lastTick=0,pomoBreak=false;
const disp=document.getElementById('tm-disp'),ring=document.getElementById('tm-ring'),phase=document.getElementById('tm-phase'),lapsEl=document.getElementById('tm-laps');
const C=326.7;
function fmt(ms){const s=Math.max(0,Math.ceil(ms/1000));const m=Math.floor(s/60),sec=s%60;return String(m).padStart(2,'0')+':'+String(sec).padStart(2,'0');}
function chime(){
  try{
    const ctx=new (window.AudioContext||window.webkitAudioContext)();
    [523.25,659.25,783.99].forEach((freq,i)=>{
      const osc=ctx.createOscillator(),g=ctx.createGain();
      osc.type='sine';osc.frequency.value=freq;
      g.gain.setValueAtTime(0.08,ctx.currentTime+i*0.12);
      g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+i*0.12+0.35);
      osc.connect(g);g.connect(ctx.destination);
      osc.start(ctx.currentTime+i*0.12);osc.stop(ctx.currentTime+i*0.12+0.36);
    });
  }catch(e){}
}
function draw(){
  if(mode==='stop'){
    disp.textContent=fmt(elapsedMs);
    const frac=(elapsedMs%60000)/60000;
    ring.setAttribute('stroke-dashoffset',String(C*(1-frac)));
  }else{
    disp.textContent=fmt(remainMs);
    const frac=totalMs?remainMs/totalMs:0;
    ring.setAttribute('stroke-dashoffset',String(C*(1-frac)));
  }
}
function tick(){
  if(!running)return;
  const now=performance.now(),dt=now-lastTick;lastTick=now;
  if(mode==='stop'){elapsedMs+=dt;}
  else{
    remainMs-=dt;
    if(remainMs<=0){
      chime();
      if(mode==='pomo'){
        pomoBreak=!pomoBreak;
        totalMs=(pomoBreak?5:25)*60000;remainMs=totalMs;
        phase.textContent=pomoBreak?'Break (5 min)':'Focus (25 min)';
      }else{running=false;remainMs=0;phase.textContent='Complete';document.getElementById('tm-start').textContent='Start (Space)';}
    }
  }
  draw();
  if(running)timerId=requestAnimationFrame(tick);
}
function toggle(){
  running=!running;
  document.getElementById('tm-start').textContent=running?'Pause (Space)':'Start (Space)';
  if(running){lastTick=performance.now();timerId=requestAnimationFrame(tick);}else cancelAnimationFrame(timerId);
}
function resetMode(){
  running=false;cancelAnimationFrame(timerId);
  document.getElementById('tm-start').textContent='Start (Space)';
  pomoBreak=false;elapsedMs=0;
  const mins=Math.max(1,Math.min(180,Number(document.getElementById('tm-min').value)||25));
  totalMs=(mode==='pomo'?25:mins)*60000;remainMs=totalMs;
  phase.textContent=mode==='stop'?'Stopwatch ready':(mode==='pomo'?'Ready — Focus session':'Countdown ready');
  lapsEl.textContent='';draw();
}
function setMode(m){
  if(!['pomo','down','stop'].includes(m))return;
  document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('active',x.dataset.mode===m));
  mode=m;resetMode();
}
document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
document.getElementById('tm-start').addEventListener('click',toggle);
document.getElementById('tm-zero').addEventListener('click',resetMode);
document.getElementById('tm-chime').addEventListener('click',chime);
document.getElementById('tm-min').addEventListener('change',()=>{if(mode==='down')resetMode();});
document.getElementById('tm-lap').addEventListener('click',()=>{
  const d=document.createElement('div');
  d.textContent='#'+(lapsEl.children.length+1)+'  '+disp.textContent+'  ('+mode+')';
  lapsEl.prepend(d);
});
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT')return;
  if(e.code==='Space'){e.preventDefault();toggle();}
  else if(e.key.toLowerCase()==='r')resetMode();
  else if(e.key.toLowerCase()==='l')document.getElementById('tm-lap').click();
});
window.__yaverSetMode=setMode;
window.__yaverRun=toggle;
window.__yaverExport=()=>window.__yaverCopy(disp.textContent,'Copied time');
window.__yaverReset=resetMode;
draw();
)JS";

    return build_tool_shell("timer-pomodoro", "Timer & Pomodoro", body, css, js);
}

std::string render_svg_canvas_plotter(std::string_view sample) {
    const std::string init_expr = sample.empty() ? "sin(x) * cos(x/2) + 0.2*x" : std::string(sample);

    const std::string css = R"CSS(
.plot-wrap{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);flex:1;min-height:280px;display:flex;position:relative;overflow:hidden}
.plot-svg{width:100%;height:100%;min-height:280px;display:block}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<button id=\"pl-mode-fn\" class=\"active\">Math f(x)</button>"
        "<button id=\"pl-mode-csv\">CSV X,Y</button>"
        "<input id=\"sample-input\" class=\"code\" style=\"flex:2;min-width:180px\" value=\"" + escape_html(init_expr) + "\" placeholder=\"e.g. sin(x) + 0.1*x^2\">"
        "<label class=\"mono\" style=\"font-size:12px\">x:[<input id=\"pl-xmin\" class=\"code\" value=\"-10\" style=\"width:50px\">,<input id=\"pl-xmax\" class=\"code\" value=\"10\" style=\"width:50px\">]</label>"
        "<span id=\"pl-coords\" class=\"mono muted\" style=\"font-size:12px\">Hover plot</span>"
        "</div>"
        "<div id=\"pl-err\" class=\"err\"></div>"
        "<div id=\"pl-csv-panel\" class=\"panel\" style=\"display:none;flex:0\">"
        "<span class=\"label\">CSV X,Y pairs (one per line)</span>"
        "<textarea id=\"pl-csv\" class=\"code\" rows=\"4\">0,1\n1,2.4\n2,1.8\n3,3.9\n4,3.1\n5,5.2</textarea></div>"
        "<div class=\"plot-wrap\"><svg id=\"pl-svg\" class=\"plot-svg\" viewBox=\"0 0 760 360\"></svg></div>";

    std::string js = "const DEF_EXPR=\"" + escape_js_string(init_expr) + "\";";
    js += R"JS(
const exprEl=document.getElementById('sample-input'),svg=document.getElementById('pl-svg');
const errEl=document.getElementById('pl-err'),coordEl=document.getElementById('pl-coords');
const csvPanel=document.getElementById('pl-csv-panel'),csvEl=document.getElementById('pl-csv');
let mode='fn',lastBounds={xmin:-10,xmax:10,ymin:-1,ymax:1};
const FUNS={sin:Math.sin,cos:Math.cos,tan:Math.tan,asin:Math.asin,acos:Math.acos,atan:Math.atan,
  sqrt:Math.sqrt,abs:Math.abs,exp:Math.exp,log:Math.log10,ln:Math.log,floor:Math.floor,ceil:Math.ceil,min:Math.min,max:Math.max};
function tokenize(s){
  const t=[];let i=0;
  while(i<s.length){
    const c=s[i];if(/\s/.test(c)){i++;continue;}
    if(/[0-9.]/.test(c)){let j=i;while(j<s.length&&/[0-9.eE]/.test(s[j]))j++;t.push({k:'num',v:Number(s.slice(i,j))});i=j;continue;}
    if(/[a-zA-Z_]/.test(c)){let j=i;while(j<s.length&&/[a-zA-Z0-9_]/.test(s[j]))j++;t.push({k:'id',v:s.slice(i,j).toLowerCase()});i=j;continue;}
    if('+-*/^(),'.includes(c)){t.push({k:'op',v:c});i++;continue;}
    throw new Error('Unexpected char: '+c);
  }
  return t;
}
function evalMath(tokens,xVal){
  let p=0;
  const peek=()=>tokens[p],eat=()=>tokens[p++];
  function expr(){let v=term();while(peek()&&peek().k==='op'&&(peek().v==='+'||peek().v==='-')){const op=eat().v;v=op==='+'?v+term():v-term();}return v;}
  function term(){let v=pow();while(peek()&&peek().k==='op'&&(peek().v==='*'||peek().v==='/')){const op=eat().v;v=op==='*'?v*pow():v/pow();}return v;}
  function pow(){let v=unary();if(peek()&&peek().k==='op'&&peek().v==='^'){eat();v=Math.pow(v,pow());}return v;}
  function unary(){if(peek()&&peek().k==='op'&&peek().v==='-'){eat();return -unary();}if(peek()&&peek().k==='op'&&peek().v==='+'){eat();return unary();}return primary();}
  function primary(){
    const tk=eat();if(!tk)throw new Error('Unexpected end of expression');
    if(tk.k==='num')return tk.v;
    if(tk.k==='op'&&tk.v==='('){const v=expr();const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');return v;}
    if(tk.k==='id'){
      if(tk.v==='x')return xVal;
      if(tk.v==='pi')return Math.PI;
      if(tk.v==='e')return Math.E;
      const fn=FUNS[tk.v];if(!fn)throw new Error('Unknown symbol: '+tk.v);
      const op=eat();if(!op||op.v!=='(')throw new Error('Expected ( after '+tk.v);
      const args=[expr()];
      while(peek()&&peek().k==='op'&&peek().v===','){eat();args.push(expr());}
      const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');
      return fn(...args);
    }
    throw new Error('Bad token: '+tk.v);
  }
  const r=expr();if(p<tokens.length)throw new Error('Trailing token: '+tokens[p].v);return r;
}
function el(tag,attrs){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));return n;}
function draw(){
  errEl.textContent='';svg.textContent='';
  const W=760,H=360,pad=44;
  let pts=[];
  try{
    if(mode==='fn'){
      const tks=tokenize(exprEl.value);
      const xmin=Number(document.getElementById('pl-xmin').value),xmax=Number(document.getElementById('pl-xmax').value);
      if(!isFinite(xmin)||!isFinite(xmax)||xmax<=xmin)throw new Error('Invalid X range');
      const N=280;
      for(let i=0;i<=N;i++){const x=xmin+(xmax-xmin)*i/N;const y=evalMath(tks,x);if(isFinite(y)&&Math.abs(y)<1e6)pts.push([x,y]);else pts.push([x,NaN]);}
    }else{
      csvEl.value.split('\n').forEach(ln=>{const p=ln.split(/[,\s]+/).filter(Boolean).map(Number);if(p.length>=2&&isFinite(p[0])&&isFinite(p[1]))pts.push([p[0],p[1]]);});
      pts.sort((a,b)=>a[0]-b[0]);
    }
  }catch(e){errEl.textContent=e.message;return;}
  const valid=pts.filter(p=>isFinite(p[1]));
  if(!valid.length){errEl.textContent='No finite points to plot';return;}
  const xmin=Math.min(...valid.map(p=>p[0])),xmax=Math.max(...valid.map(p=>p[0]));
  let ymin=Math.min(...valid.map(p=>p[1])),ymax=Math.max(...valid.map(p=>p[1]));
  if(ymin===ymax){ymin-=1;ymax+=1;}
  const ypad=(ymax-ymin)*0.08;ymin-=ypad;ymax+=ypad;
  const dx=Math.max(1e-9,xmax-xmin),dy=Math.max(1e-9,ymax-ymin);
  lastBounds={xmin,xmax,ymin,ymax};
  const sx=x=>pad+(x-xmin)/dx*(W-pad*2);
  const sy=y=>H-pad-(y-ymin)/dy*(H-pad*2);
  for(let g=0;g<=4;g++){
    const gx=pad+g*(W-pad*2)/4,gy=pad+g*(H-pad*2)/4;
    svg.appendChild(el('line',{x1:gx,y1:pad,x2:gx,y2:H-pad,stroke:'var(--border)','stroke-width':1}));
    svg.appendChild(el('line',{x1:pad,y1:gy,x2:W-pad,y2:gy,stroke:'var(--border)','stroke-width':1}));
    const tx=el('text',{x:gx,y:H-pad+16,'text-anchor':'middle',fill:'var(--muted)','font-size':10,'font-family':'var(--mono)'});
    tx.textContent=(xmin+dx*g/4).toFixed(2);svg.appendChild(tx);
    const ty=el('text',{x:pad-6,y:gy+3,'text-anchor':'end',fill:'var(--muted)','font-size':10,'font-family':'var(--mono)'});
    ty.textContent=(ymax-dy*g/4).toFixed(2);svg.appendChild(ty);
  }
  if(ymin<0&&ymax>0)svg.appendChild(el('line',{x1:pad,y1:sy(0),x2:W-pad,y2:sy(0),stroke:'var(--muted)','stroke-width':1.2,'stroke-dasharray':'3 3'}));
  if(xmin<0&&xmax>0)svg.appendChild(el('line',{x1:sx(0),y1:pad,x2:sx(0),y2:H-pad,stroke:'var(--muted)','stroke-width':1.2,'stroke-dasharray':'3 3'}));
  let d='',penDown=false;
  pts.forEach(([x,y])=>{if(!isFinite(y)){penDown=false;return;}d+=(penDown?'L':'M')+sx(x).toFixed(1)+','+sy(y).toFixed(1)+' ';penDown=true;});
  svg.appendChild(el('path',{d,fill:'none',stroke:'var(--accent)','stroke-width':2}));
  if(mode==='csv')valid.forEach(([x,y])=>svg.appendChild(el('circle',{cx:sx(x),cy:sy(y),r:3.5,fill:'var(--accent)'})));
}
svg.addEventListener('mousemove',e=>{
  const r=svg.getBoundingClientRect();
  const px=(e.clientX-r.left)*(760/r.width),py=(e.clientY-r.top)*(360/r.height);
  const {xmin,xmax,ymin,ymax}=lastBounds;
  const x=xmin+(px-44)/(760-88)*(xmax-xmin);
  const y=ymax-(py-44)/(360-88)*(ymax-ymin);
  coordEl.textContent='x='+x.toFixed(2)+'  y='+y.toFixed(2);
});
function setMode(m){
  if(m!=='fn'&&m!=='csv')return;
  mode=m;
  csvPanel.style.display=m==='csv'?'':'none';
  exprEl.style.display=m==='fn'?'':'none';
  document.getElementById('pl-mode-fn').classList.toggle('active',m==='fn');
  document.getElementById('pl-mode-csv').classList.toggle('active',m==='csv');
  draw();
}
document.getElementById('pl-mode-fn').addEventListener('click',()=>setMode('fn'));
document.getElementById('pl-mode-csv').addEventListener('click',()=>setMode('csv'));
[exprEl,csvEl,document.getElementById('pl-xmin'),document.getElementById('pl-xmax')].forEach(n=>n.addEventListener('input',draw));
window.__yaverSetMode=setMode;
window.__yaverRun=draw;
window.__yaverExport=()=>window.__yaverCopy(new XMLSerializer().serializeToString(svg),'Copied SVG');
window.__yaverReset=()=>{exprEl.value=DEF_EXPR;document.getElementById('pl-xmin').value='-10';document.getElementById('pl-xmax').value='10';setMode('fn');};
draw();
)JS";

    return build_tool_shell("svg-canvas-plotter", "SVG Math Plotter", body, css, js);
}

std::string render_kanban_scratchpad() {
    const std::string css = R"CSS(
.board{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;flex:1;min-height:240px}
.col{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:10px;display:flex;flex-direction:column;gap:8px;min-height:220px}
.card{background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px;display:flex;flex-direction:column;gap:6px}
.card-title{font-weight:500;word-break:break-word;font-size:12.5px}
.prio{font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.prio-high{color:var(--bad)}
.prio-med{color:var(--warn)}
.prio-low{color:var(--ok)}
@media (max-width:680px){.board{grid-template-columns:1fr}}
)CSS";

    const std::string body = R"HTML(
<div class="row">
  <input id="sample-input" placeholder="New task title..." style="flex:2;min-width:180px">
  <select id="kb-prio"><option value="med">Medium</option><option value="high">High</option><option value="low">Low</option></select>
  <button id="kb-add" class="primary">Add Task</button>
</div>
<div class="board" id="kb-board"></div>
)HTML";

    const std::string js = R"JS(
const INIT=[
  {id:1,col:0,prio:'high',title:'Verify offline CSP headers'},
  {id:2,col:1,prio:'med',title:'Review warm helper startup latency'},
  {id:3,col:2,prio:'low',title:'Build C++20 bidirectional protocol'}
];
const COLS=['Todo','Doing','Done'];
let cards=INIT.map(c=>({...c})),nextId=4;
const board=document.getElementById('kb-board');
function render(){
  board.textContent='';
  COLS.forEach((name,ci)=>{
    const col=document.createElement('div');col.className='col';
    const items=cards.filter(c=>c.col===ci);
    const hdr=document.createElement('div');hdr.className='row-between';
    const lbl=document.createElement('span');lbl.className='label';lbl.textContent=name;
    const cnt=document.createElement('span');cnt.className='mono muted';cnt.style.fontSize='11px';cnt.textContent=String(items.length);
    hdr.appendChild(lbl);hdr.appendChild(cnt);col.appendChild(hdr);
    items.forEach(c=>{
      const card=document.createElement('div');card.className='card';
      const p=document.createElement('span');p.className='prio prio-'+c.prio;p.textContent=c.prio;
      const t=document.createElement('div');t.className='card-title';t.textContent=c.title;
      const acts=document.createElement('div');acts.className='row';
      if(ci>0){const l=document.createElement('button');l.textContent='Back';l.addEventListener('click',()=>{c.col--;render();});acts.appendChild(l);}
      if(ci<2){const r=document.createElement('button');r.textContent='Next';r.addEventListener('click',()=>{c.col++;render();});acts.appendChild(r);}
      const del=document.createElement('button');del.className='ghost';del.textContent='Remove';del.addEventListener('click',()=>{cards=cards.filter(x=>x.id!==c.id);render();});
      acts.appendChild(del);
      card.appendChild(p);card.appendChild(t);card.appendChild(acts);col.appendChild(card);
    });
    board.appendChild(col);
  });
}
function add(){
  const inp=document.getElementById('sample-input');
  const title=inp.value.trim();if(!title)return;
  cards.push({id:nextId++,col:0,prio:document.getElementById('kb-prio').value,title});
  inp.value='';render();
}
function toMarkdown(){
  return COLS.map((name,ci)=>'## '+name+'\n'+cards.filter(c=>c.col===ci).map(c=>'- ['+(ci===2?'x':' ')+'] ('+c.prio+') '+c.title).join('\n')).join('\n\n');
}
document.getElementById('kb-add').addEventListener('click',add);
document.getElementById('sample-input').addEventListener('keydown',e=>{if(e.key==='Enter')add();});
window.__yaverRun=add;
window.__yaverExport=()=>window.__yaverCopy(toMarkdown(),'Copied Markdown');
window.__yaverReset=()=>{cards=INIT.map(c=>({...c}));nextId=4;render();};
render();
)JS";

    return build_tool_shell("kanban-scratchpad", "Kanban Scratchpad", body, css, js);
}

std::string render_cron_chmod_calc(std::string_view sample) {
    const std::string init_cron = sample.empty() ? "*/15 9-17 * * 1-5" : std::string(sample);

    const std::string css = R"CSS(
.matrix{display:grid;grid-template-columns:80px repeat(3,1fr);gap:6px;align-items:center}
.matrix-hd{font-size:11px;color:var(--muted);text-align:center;font-weight:600;text-transform:uppercase}
.chk-cell{display:flex;justify-content:center;align-items:center;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:6px;cursor:pointer}
.runs{font-family:var(--mono);font-size:12px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px;white-space:pre-wrap}
)CSS";

    std::string body =
        "<div class=\"panel\">"
        "<span class=\"label\">5-Field Cron Explainer (min hour dom mon dow)</span>"
        "<div class=\"row\">"
        "<input id=\"sample-input\" class=\"code\" value=\"" + escape_html(init_cron) + "\" style=\"flex:1;min-width:180px\">"
        "<button data-cron=\"*/15 * * * *\">Every 15m</button>"
        "<button data-cron=\"0 9 * * 1-5\">Weekdays 09:00</button>"
        "<button data-cron=\"0 0 1 * *\">Monthly</button>"
        "</div>"
        "<div id=\"cr-desc\" class=\"ok\"></div>"
        "<div id=\"cr-err\" class=\"err\"></div>"
        "<div class=\"runs\" id=\"cr-runs\"></div>"
        "</div>"
        "<div class=\"panel\">"
        "<span class=\"label\">chmod Octal / Symbolic Matrix</span>"
        "<div class=\"row\">"
        "<label style=\"font-size:12px\">Octal <input id=\"cm-oct\" class=\"code\" value=\"0755\" style=\"width:72px\"></label>"
        "<label style=\"font-size:12px\">Symbolic <input id=\"cm-sym\" class=\"code\" value=\"rwxr-xr-x\" style=\"width:110px\"></label>"
        "<button id=\"cm-copy\" class=\"primary\">Copy Command</button>"
        "</div>"
        "<div class=\"matrix\" id=\"cm-mat\"></div>"
        "<div class=\"mono muted\" id=\"cm-cmd\">chmod 0755 path/to/file</div>"
        "</div>";

    std::string js = "const DEF_CRON=\"" + escape_js_string(init_cron) + "\";";
    js += R"JS(
const cronIn=document.getElementById('sample-input'),crDesc=document.getElementById('cr-desc'),crErr=document.getElementById('cr-err'),crRuns=document.getElementById('cr-runs');
function expandField(f,min,max){
  const set=new Set();
  for(const part of f.split(',')){
    let step=1,range=part;
    if(part.includes('/')){const sp=part.split('/');if(sp.length!==2)throw new Error('Bad step: '+part);range=sp[0];step=Number(sp[1]);if(!Number.isInteger(step)||step<=0)throw new Error('Bad step value');}
    let a=min,b=max;
    if(range!=='*'){
      if(range.includes('-')){const r=range.split('-').map(Number);if(r.length!==2||!r.every(Number.isInteger))throw new Error('Bad range: '+range);a=r[0];b=r[1];}
      else{const n=Number(range);if(!Number.isInteger(n))throw new Error('Bad value: '+range);a=b=n;}
    }
    if(a<min||b>max||a>b)throw new Error('Out of range: '+part);
    for(let v=a;v<=b;v+=step)set.add(v);
  }
  return set;
}
function explainCron(){
  crErr.textContent='';crDesc.textContent='';crRuns.textContent='';
  const parts=cronIn.value.trim().split(/\s+/);
  if(parts.length!==5){crErr.textContent='Expected exactly 5 fields: min hour dom mon dow';return;}
  try{
    const mins=expandField(parts[0],0,59),hrs=expandField(parts[1],0,23),doms=expandField(parts[2],1,31),mons=expandField(parts[3],1,12),dows=expandField(parts[4],0,6);
    crDesc.textContent='Schedule: min ['+parts[0]+'], hour ['+parts[1]+'], day ['+parts[2]+'], month ['+parts[3]+'], weekday ['+parts[4]+']';
    const d=new Date();d.setUTCSeconds(0,0);d.setUTCMinutes(d.getUTCMinutes()+1);
    const found=[];let guard=0;
    while(found.length<5&&guard<200000){
      guard++;
      if(mons.has(d.getUTCMonth()+1)&&doms.has(d.getUTCDate())&&dows.has(d.getUTCDay())&&hrs.has(d.getUTCHours())&&mins.has(d.getUTCMinutes())){
        found.push(d.toISOString().replace('T',' ').slice(0,16)+' UTC');
      }
      d.setUTCMinutes(d.getUTCMinutes()+1);
    }
    crRuns.textContent=found.length?('Next runs:\n'+found.join('\n')):'No matching run found within scan window.';
  }catch(e){crErr.textContent=e.message;}
}
cronIn.addEventListener('input',explainCron);
document.querySelectorAll('[data-cron]').forEach(b=>b.addEventListener('click',()=>{cronIn.value=b.dataset.cron;explainCron();}));
const mat=document.getElementById('cm-mat'),octIn=document.getElementById('cm-oct'),symIn=document.getElementById('cm-sym'),cmdEl=document.getElementById('cm-cmd');
let mode=0o755;
function buildMatrix(){
  mat.textContent='';
  ['','Read (4)','Write (2)','Exec (1)'].forEach(h=>{const d=document.createElement('div');d.className='matrix-hd';d.textContent=h;mat.appendChild(d);});
  [['Owner',6],['Group',3],['Other',0]].forEach(([lbl,sh])=>{
    const n=document.createElement('div');n.style.fontSize='12px';n.textContent=lbl;mat.appendChild(n);
    [4,2,1].forEach(bit=>{
      const lb=document.createElement('label');lb.className='chk-cell';
      const cb=document.createElement('input');cb.type='checkbox';cb.checked=((mode>>sh)&bit)!==0;
      cb.addEventListener('change',()=>{if(cb.checked)mode|=(bit<<sh);else mode&=~(bit<<sh);syncChmod();});
      lb.appendChild(cb);mat.appendChild(lb);
    });
  });
}
function syncChmod(){
  const o=mode.toString(8).padStart(4,'0');
  let sym='';
  [6,3,0].forEach(sh=>{sym+=((mode>>sh)&4)?'r':'-';sym+=((mode>>sh)&2)?'w':'-';sym+=((mode>>sh)&1)?'x':'-';});
  octIn.value=o;symIn.value=sym;cmdEl.textContent='chmod '+o+' path/to/file';
  buildMatrix();
}
octIn.addEventListener('input',()=>{const s=octIn.value.trim();if(/^[0-7]{3,4}$/.test(s)){mode=parseInt(s,8)&0o777;syncChmod();}});
symIn.addEventListener('input',()=>{const s=symIn.value.trim();if(/^[r-][w-][x-][r-][w-][x-][r-][w-][x-]$/.test(s)){
  let m=0;for(let i=0;i<9;i++){if(s[i]!=='-')m|=(1<<(8-i));}mode=m;syncChmod();
}});
document.getElementById('cm-copy').addEventListener('click',()=>window.__yaverCopy(cmdEl.textContent,'Copied command'));
window.__yaverRun=explainCron;
window.__yaverExport=()=>window.__yaverCopy(cmdEl.textContent,'Copied command');
window.__yaverReset=()=>{cronIn.value=DEF_CRON;mode=0o755;explainCron();syncChmod();};
explainCron();syncChmod();
)JS";

    return build_tool_shell("cron-chmod-calc", "Cron & chmod Calculator", body, css, js);
}

// ---------- 6 NEW Offline Interactive Studio Tools ----------

std::string render_scientific_calc(std::string_view sample) {
    const std::string init_expr = sample.empty() ? "sin(30)^2 + sqrt(144) / 4 + 5!" : std::string(sample);

    const std::string css = R"CSS(
.calc-display{background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:10px 12px;display:flex;flex-direction:column;gap:4px}
.calc-out{font-family:var(--sans);font-size:26px;font-weight:700;font-variant-numeric:tabular-nums;text-align:right;overflow:auto;white-space:nowrap}
.radix-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.radix-cell{background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:5px 8px;cursor:pointer}
.radix-cell span{display:block;font-size:10px;color:var(--muted);text-transform:uppercase;font-weight:600}
.radix-cell b{font-family:var(--sans);font-size:11.5px;word-break:break-all;font-variant-numeric:tabular-nums}
.keypad{display:grid;grid-template-columns:repeat(6,1fr);gap:5px}
.keypad button{padding:8px 4px;font-size:12.5px}
.tape{overflow:auto;flex:1;min-height:140px;display:flex;flex-direction:column;gap:4px}
.tape-row{padding:5px 8px;border:1px solid var(--border);border-radius:var(--radius);background:var(--bg);cursor:pointer;display:flex;justify-content:space-between;gap:8px;font-family:var(--sans);font-variant-numeric:tabular-nums;font-size:12px}
.tape-row:hover{border-color:var(--accent)}
@media (max-width:680px){.radix-grid{grid-template-columns:1fr 1fr}.keypad{grid-template-columns:repeat(4,1fr)}}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<div class=\"tabs\">"
        "<button class=\"tab active\" data-mode=\"sci\">Scientific</button>"
        "<button class=\"tab\" data-mode=\"prog\">Programmer (BigInt)</button>"
        "</div>"
        "<div class=\"row\"><button id=\"sc-angle\" class=\"active\">DEG</button></div>"
        "</div>"
        "<div class=\"calc-display\">"
        "<input id=\"sample-input\" class=\"code\" value=\"" + escape_html(init_expr) + "\" placeholder=\"Expression (Enter to evaluate)\" style=\"font-size:14px;border:none;background:transparent;padding:2px 0\">"
        "<div id=\"sc-out\" class=\"calc-out\">0</div>"
        "<div id=\"sc-err\" class=\"err\"></div>"
        "</div>"
        "<div class=\"radix-grid\">"
        "<div class=\"radix-cell\" data-copy=\"dec\"><span>DEC</span><b id=\"rx-dec\">0</b></div>"
        "<div class=\"radix-cell\" data-copy=\"hex\"><span>HEX</span><b id=\"rx-hex\">0x0</b></div>"
        "<div class=\"radix-cell\" data-copy=\"bin\"><span>BIN</span><b id=\"rx-bin\">0b0</b></div>"
        "<div class=\"radix-cell\" data-copy=\"oct\"><span>OCT</span><b id=\"rx-oct\">0o0</b></div>"
        "</div>"
        "<div class=\"split\">"
        "<div class=\"panel\">"
        "<div class=\"keypad\" id=\"sc-keys\"></div>"
        "<div class=\"row\" style=\"margin-top:4px;border-top:1px solid var(--border);padding-top:8px\">"
        "<span class=\"label\">Convert</span>"
        "<input id=\"uc-val\" class=\"code\" value=\"1\" style=\"width:72px\">"
        "<select id=\"uc-cat\"><option value=\"len\">Length</option><option value=\"mass\">Mass</option><option value=\"data\">Data</option><option value=\"time\">Time</option><option value=\"temp\">Temp</option></select>"
        "<select id=\"uc-from\"></select><span class=\"muted\">to</span><select id=\"uc-to\"></select>"
        "<b id=\"uc-res\" class=\"mono\"></b>"
        "</div></div>"
        "<div class=\"panel\"><span class=\"label\">History Tape (click to reuse)</span><div id=\"sc-tape\" class=\"tape\"></div></div>"
        "</div>";

    std::string js = "const DEF_EXPR=\"" + escape_js_string(init_expr) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),outEl=document.getElementById('sc-out'),errEl=document.getElementById('sc-err');
const tapeEl=document.getElementById('sc-tape'),angBtn=document.getElementById('sc-angle');
let mode='sci',useDeg=true,lastAns=0,lastAnsBig=0n,lastResultStr='0';
const SCI_KEYS=['sin(','cos(','tan(','sqrt(','ln(','log(','(', ')', '^', '%', '!', 'pi','7','8','9','/','C','BS','4','5','6','*','e','ans','1','2','3','-','abs(','fact(','0','.','+','=','pow(','cbrt('];
const PROG_KEYS=['0x','0b','0o','<<','>>','&','|','^','~','(',')','%','7','8','9','/','C','BS','4','5','6','*','A','B','1','2','3','-','C','D','0','E','F','+','=','ans'];
function renderKeys(){
  const kp=document.getElementById('sc-keys');kp.textContent='';
  (mode==='sci'?SCI_KEYS:PROG_KEYS).forEach(k=>{
    const b=document.createElement('button');b.textContent=k;
    if(k==='=')b.className='primary';
    b.addEventListener('click',()=>{
      if(k==='='){evaluate(true);return;}
      if(k==='C'){inp.value='';evaluate(false);return;}
      if(k==='BS'){inp.value=inp.value.slice(0,-1);evaluate(false);return;}
      inp.value+=k;inp.focus();evaluate(false);
    });
    kp.appendChild(b);
  });
}
function factorial(n){
  if(!isFinite(n)||n<0||Math.floor(n)!==n)throw new Error('Factorial requires non-negative integer');
  if(n>170)return Infinity;
  let r=1;for(let i=2;i<=n;i++)r*=i;return r;
}
function tokenizeSci(s){
  const t=[];let i=0;
  while(i<s.length){
    const c=s[i];if(/\s/.test(c)){i++;continue;}
    if(/[0-9.]/.test(c)){
      let j=i;while(j<s.length&&/[0-9.]/.test(s[j]))j++;
      if(j<s.length&&(s[j]==='e'||s[j]==='E')&&(s[j+1]==='+'||s[j+1]==='-'||/[0-9]/.test(s[j+1]||''))){
        j++;if(s[j]==='+'||s[j]==='-')j++;while(j<s.length&&/[0-9]/.test(s[j]))j++;
      }
      const n=Number(s.slice(i,j));if(isNaN(n))throw new Error('Bad number');
      t.push({k:'num',v:n});i=j;continue;
    }
    if(/[a-zA-Z_]/.test(c)){let j=i;while(j<s.length&&/[a-zA-Z0-9_]/.test(s[j]))j++;t.push({k:'id',v:s.slice(i,j).toLowerCase()});i=j;continue;}
    if('+-*/%^()!,'.includes(c)){t.push({k:'op',v:c});i++;continue;}
    throw new Error('Unexpected character: '+c);
  }
  return t;
}
// Safe recursive-descent scientific expression parser (NO eval/Function).
function evalSci(s){
  const tks=tokenizeSci(s);if(!tks.length)return 0;
  const toRad=x=>useDeg?x*Math.PI/180:x;
  const fromRad=x=>useDeg?x*180/Math.PI:x;
  const FUNS={
    sin:x=>Math.sin(toRad(x)),cos:x=>Math.cos(toRad(x)),tan:x=>Math.tan(toRad(x)),
    asin:x=>fromRad(Math.asin(x)),acos:x=>fromRad(Math.acos(x)),atan:x=>fromRad(Math.atan(x)),
    sinh:Math.sinh,cosh:Math.cosh,tanh:Math.tanh,sqrt:Math.sqrt,cbrt:Math.cbrt,abs:Math.abs,
    exp:Math.exp,ln:Math.log,log:Math.log10,log2:Math.log2,floor:Math.floor,ceil:Math.ceil,
    round:Math.round,pow:Math.pow,min:Math.min,max:Math.max,fact:factorial
  };
  let p=0;const pk=()=>tks[p],eat=()=>tks[p++];
  function expr(){let v=term();while(pk()&&pk().k==='op'&&(pk().v==='+'||pk().v==='-')){const op=eat().v;v=op==='+'?v+term():v-term();}return v;}
  function term(){let v=pow();while(pk()&&pk().k==='op'&&(pk().v==='*'||pk().v==='/'||pk().v==='%')){const op=eat().v;const r=pow();v=op==='*'?v*r:(op==='/'?v/r:v%r);}return v;}
  function pow(){let v=unary();if(pk()&&pk().k==='op'&&pk().v==='^'){eat();v=Math.pow(v,pow());}return v;}
  function unary(){if(pk()&&pk().k==='op'&&pk().v==='-'){eat();return -unary();}if(pk()&&pk().k==='op'&&pk().v==='+'){eat();return unary();}return postfix();}
  function postfix(){let v=primary();while(pk()&&pk().k==='op'&&pk().v==='!'){eat();v=factorial(v);}return v;}
  function primary(){
    const tk=eat();if(!tk)throw new Error('Unexpected end');
    if(tk.k==='num')return tk.v;
    if(tk.k==='op'&&tk.v==='('){const v=expr();const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');return v;}
    if(tk.k==='id'){
      if(tk.v==='pi')return Math.PI;
      if(tk.v==='e')return Math.E;
      if(tk.v==='ans')return lastAns;
      const fn=FUNS[tk.v];if(!fn)throw new Error('Unknown symbol: '+tk.v);
      const op=eat();if(!op||op.v!=='(')throw new Error('Expected ( after '+tk.v);
      const args=[expr()];while(pk()&&pk().k==='op'&&pk().v===','){eat();args.push(expr());}
      const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');
      return fn(...args);
    }
    throw new Error('Unexpected token: '+tk.v);
  }
  const res=expr();if(p<tks.length)throw new Error('Trailing token: '+tks[p].v);return res;
}
// Safe BigInt recursive-descent bitwise/integer parser for Programmer mode.
function evalProg(s){
  const tks=[];let i=0;
  while(i<s.length){
    const c=s[i];if(/\s/.test(c)){i++;continue;}
    if(s.slice(i,i+2)==='<<'||s.slice(i,i+2)==='>>'){tks.push({k:'op',v:s.slice(i,i+2)});i+=2;continue;}
    if(/[0-9]/.test(c)){
      let j=i;
      if(s[i]==='0'&&(s[i+1]==='x'||s[i+1]==='X'||s[i+1]==='b'||s[i+1]==='B'||s[i+1]==='o'||s[i+1]==='O')){
        j+=2;while(j<s.length&&/[0-9a-fA-F_]/.test(s[j]))j++;
      }else{while(j<s.length&&/[0-9_]/.test(s[j]))j++;}
      tks.push({k:'num',v:BigInt(s.slice(i,j).replace(/_/g,''))});i=j;continue;
    }
    if(/[a-zA-Z_]/.test(c)){let j=i;while(j<s.length&&/[a-zA-Z0-9_]/.test(s[j]))j++;tks.push({k:'id',v:s.slice(i,j).toLowerCase()});i=j;continue;}
    if('+-*/%&|^~()'.includes(c)){tks.push({k:'op',v:c});i++;continue;}
    throw new Error('Unexpected character: '+c);
  }
  if(!tks.length)return 0n;
  let p=0;const pk=()=>tks[p],eat=()=>tks[p++];
  function bor(){let v=bxor();while(pk()&&pk().v==='|'){eat();v=v|bxor();}return v;}
  function bxor(){let v=band();while(pk()&&pk().v==='^'){eat();v=v^band();}return v;}
  function band(){let v=sh();while(pk()&&pk().v==='&'){eat();v=v&sh();}return v;}
  function sh(){let v=add();while(pk()&&(pk().v==='<<'||pk().v==='>>')){const op=eat().v;const n=add();v=op==='<<'?v<<n:v>>n;}return v;}
  function add(){let v=mul();while(pk()&&(pk().v==='+'||pk().v==='-')){const op=eat().v;v=op==='+'?v+mul():v-mul();}return v;}
  function mul(){let v=un();while(pk()&&(pk().v==='*'||pk().v==='/'||pk().v==='%')){const op=eat().v;const r=un();v=op==='*'?v*r:(op==='/'?v/r:v%r);}return v;}
  function un(){const t=pk();if(t&&t.k==='op'&&t.v==='~'){eat();return ~un();}if(t&&t.k==='op'&&t.v==='-'){eat();return -un();}if(t&&t.k==='op'&&t.v==='+'){eat();return un();}return prim();}
  function prim(){
    const tk=eat();if(!tk)throw new Error('Unexpected end');
    if(tk.k==='num')return tk.v;
    if(tk.k==='id'&&tk.v==='ans')return lastAnsBig;
    if(tk.k==='op'&&tk.v==='('){const v=bor();const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');return v;}
    throw new Error('Bad token: '+tk.v);
  }
  const res=bor();if(p<tks.length)throw new Error('Trailing token: '+tks[p].v);return res;
}
function fmtRadix(big){
  const neg=big<0n,a=neg?-big:big,pre=neg?'-':'';
  document.getElementById('rx-dec').textContent=big.toString(10);
  document.getElementById('rx-hex').textContent=pre+'0x'+a.toString(16).toUpperCase();
  document.getElementById('rx-bin').textContent=pre+'0b'+a.toString(2);
  document.getElementById('rx-oct').textContent=pre+'0o'+a.toString(8);
}
function evaluate(record){
  errEl.textContent='';
  const expr=inp.value.trim();if(!expr){outEl.textContent='0';return;}
  try{
    if(mode==='prog'){
      const v=evalProg(expr);lastAnsBig=v;lastResultStr=v.toString(10);
      outEl.textContent=lastResultStr;fmtRadix(v);
    }else{
      const v=evalSci(expr);lastAns=v;
      lastResultStr=Number.isFinite(v)?String(Number(v.toPrecision(12))):String(v);
      outEl.textContent=lastResultStr;
      if(Number.isSafeInteger(Math.round(v))&&Math.abs(v-Math.round(v))<1e-9&&Math.abs(v)<1e15){fmtRadix(BigInt(Math.round(v)));}
      else{['dec','hex','bin','oct'].forEach(id=>document.getElementById('rx-'+id).textContent='n/a');}
    }
    if(record){
      const row=document.createElement('div');row.className='tape-row';
      const le=document.createElement('span');le.className='muted';le.textContent=expr;
      const re=document.createElement('b');re.textContent='= '+lastResultStr;
      row.appendChild(le);row.appendChild(re);
      row.addEventListener('click',()=>{inp.value=expr;evaluate(false);});
      tapeEl.prepend(row);
    }
  }catch(e){errEl.textContent=e.message;}
}
const UNITS={
  len:{m:1,km:1000,cm:0.01,mm:0.001,mi:1609.344,ft:0.3048,in:0.0254},
  mass:{kg:1,g:0.001,mg:1e-6,lb:0.45359237,oz:0.0283495231},
  data:{B:1,KB:1000,MB:1e6,GB:1e9,KiB:1024,MiB:1048576,GiB:1073741824},
  time:{ms:0.001,s:1,min:60,h:3600,day:86400},
  temp:{C:1,F:1,K:1}
};
const ucCat=document.getElementById('uc-cat'),ucFrom=document.getElementById('uc-from'),ucTo=document.getElementById('uc-to'),ucVal=document.getElementById('uc-val'),ucRes=document.getElementById('uc-res');
function fillUnits(){
  const keys=Object.keys(UNITS[ucCat.value]);
  ucFrom.textContent='';ucTo.textContent='';
  keys.forEach((k,i)=>{
    const o1=document.createElement('option');o1.value=k;o1.textContent=k;ucFrom.appendChild(o1);
    const o2=document.createElement('option');o2.value=k;o2.textContent=k;if(i===1)o2.selected=true;ucTo.appendChild(o2);
  });
  convertUnit();
}
function convertUnit(){
  const v=Number(ucVal.value);if(!isFinite(v)){ucRes.textContent='—';return;}
  const cat=ucCat.value,f=ucFrom.value,t=ucTo.value;let r=v;
  if(cat==='temp'){
    let c=f==='C'?v:(f==='F'?(v-32)*5/9:v-273.15);
    r=t==='C'?c:(t==='F'?c*9/5+32:c+273.15);
  }else{r=v*UNITS[cat][f]/UNITS[cat][t];}
  ucRes.textContent='= '+Number(r.toPrecision(8))+' '+t;
}
function setMode(m){
  if(m!=='sci'&&m!=='prog')return;
  mode=m;
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===m));
  angBtn.style.display=m==='sci'?'':'none';
  if(m==='prog'&&/[a-z]+\(/i.test(inp.value))inp.value='(0xFF << 4) | 0b1010';
  renderKeys();evaluate(false);
}
document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
angBtn.addEventListener('click',()=>{useDeg=!useDeg;angBtn.textContent=useDeg?'DEG':'RAD';evaluate(false);});
inp.addEventListener('input',()=>evaluate(false));
inp.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();evaluate(true);}});
document.querySelectorAll('.radix-cell').forEach(c=>c.addEventListener('click',()=>{
  window.__yaverCopy(document.getElementById('rx-'+c.dataset.copy).textContent,'Copied '+c.dataset.copy.toUpperCase());
}));
ucCat.addEventListener('change',fillUnits);
[ucVal,ucFrom,ucTo].forEach(el=>el.addEventListener('input',convertUnit));
window.__yaverSetMode=setMode;
window.__yaverRun=()=>evaluate(true);
window.__yaverExport=()=>window.__yaverCopy(lastResultStr,'Copied result');
window.__yaverReset=()=>{mode='sci';useDeg=true;angBtn.textContent='DEG';inp.value=DEF_EXPR;tapeEl.textContent='';setMode('sci');evaluate(true);};
renderKeys();fillUnits();evaluate(true);
)JS";

    return build_tool_shell("scientific-calc", "Scientific & Programmer Calculator", body, css, js);
}

std::string extract_chart_series_from_prompt(std::string_view prompt, std::string_view sample) {
    // 1. If explicit sample looks like CSV or JSON, reuse it verbatim.
    if (!sample.empty()) {
        const std::string_view t = trim_ws(sample);
        if ((t.front() == '[' && t.back() == ']') ||
            (t.find('\n') != std::string_view::npos && (t.find(',') != std::string_view::npos || t.find('\t') != std::string_view::npos))) {
            return std::string(t);
        }
    }

    // 2. Scan for "Label: number" or "Label=number" pairs (at least 2 pairs).
    std::string pairs_csv;
    int pair_count = 0;
    const std::string_view src = sample.empty() ? prompt : sample;
    for (size_t i = 0; i < src.size();) {
        while (i < src.size() && (std::isspace(static_cast<unsigned char>(src[i])) || src[i] == ',' || src[i] == ';')) ++i;
        const size_t lstart = i;
        while (i < src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_' || src[i] == '-')) ++i;
        const std::string_view lbl = src.substr(lstart, i - lstart);
        size_t j = i;
        while (j < src.size() && std::isspace(static_cast<unsigned char>(src[j]))) ++j;
        if (!lbl.empty() && j < src.size() && (src[j] == ':' || src[j] == '=')) {
            ++j;
            while (j < src.size() && std::isspace(static_cast<unsigned char>(src[j]))) ++j;
            const size_t nstart = j;
            if (j < src.size() && (src[j] == '-' || src[j] == '+')) ++j;
            bool has_digit = false;
            while (j < src.size() && (std::isdigit(static_cast<unsigned char>(src[j])) || src[j] == '.')) {
                if (std::isdigit(static_cast<unsigned char>(src[j]))) has_digit = true;
                ++j;
            }
            if (has_digit) {
                pairs_csv += std::string(lbl) + "," + std::string(src.substr(nstart, j - nstart)) + "\n";
                ++pair_count;
                i = j;
                continue;
            }
        }
        if (i == lstart) ++i;
    }
    if (pair_count >= 2) {
        return "label,value\n" + pairs_csv;
    }

    // 3. Scan for 3+ numeric literals in the prompt.
    std::vector<std::string> nums;
    for (size_t i = 0; i < prompt.size() && nums.size() < 24;) {
        const unsigned char c = static_cast<unsigned char>(prompt[i]);
        const bool start_num = std::isdigit(c) || (prompt[i] == '-' && i + 1 < prompt.size() && std::isdigit(static_cast<unsigned char>(prompt[i + 1])));
        if (start_num && (i == 0 || !std::isalnum(static_cast<unsigned char>(prompt[i - 1])))) {
            const size_t s = i++;
            while (i < prompt.size() && (std::isdigit(static_cast<unsigned char>(prompt[i])) || prompt[i] == '.')) ++i;
            nums.emplace_back(prompt.substr(s, i - s));
        } else {
            ++i;
        }
    }
    if (nums.size() >= 3) {
        std::string csv = "label,value\n";
        for (size_t k = 0; k < nums.size(); ++k) {
            csv += "P" + std::to_string(k + 1) + "," + nums[k] + "\n";
        }
        return csv;
    }

    return "label,value,target\nQ1,120,110\nQ2,185,150\nQ3,150,170\nQ4,240,210";
}

std::string render_data_chart_studio(std::string_view prompt, std::string_view sample) {
    const std::string init_data = extract_chart_series_from_prompt(prompt, sample);

    const std::string css = R"CSS(
body[data-tool="data-chart-studio"] .main{padding:0;gap:0;overflow:hidden;display:flex;flex-direction:column}
.ch-workbench{flex:1;min-height:0;display:grid;grid-template-columns:288px 1fr;width:100%}
.ch-editor{background:var(--bg);border-right:1px solid var(--border);display:flex;flex-direction:column;min-width:0;min-height:0}
.ch-pane-head{height:40px;padding:0 12px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:8px;flex-shrink:0}
.ch-pane-title{font-size:12.5px;font-weight:600;color:var(--ink)}
.ch-pane-actions{display:flex;align-items:center;gap:4px}
.ch-pane-actions button{padding:3px 7px;font-size:11.5px}
.ch-editor textarea{flex:1;min-height:0;width:100%;border:none;border-radius:0;resize:none;background:transparent;padding:12px 13px;font-size:12.5px;line-height:1.65;color:var(--ink);outline:none}
.ch-editor textarea:focus-visible{outline:none;box-shadow:inset 2px 0 0 var(--accent)}
.ch-editor-foot{min-height:36px;padding:6px 12px;border-top:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11.5px;color:var(--muted);flex-shrink:0}
.ch-editor-foot .err{font-size:11.5px;font-weight:500}
.ch-stage{background:var(--surface);display:flex;flex-direction:column;min-width:0;min-height:0;position:relative}
.ch-toolbar{min-height:40px;padding:0 14px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-shrink:0}
.ch-toolbar .tabs{border-bottom:none;gap:2px}
.ch-toolbar .tab{padding:9px 10px 8px;font-size:12.5px}
.ch-exports{display:flex;align-items:center;gap:6px;flex-shrink:0}
.ch-legend-bar{padding:9px 14px 2px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;flex-shrink:0}
.legend{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.leg-btn{display:inline-flex;align-items:center;gap:6px;padding:3px 8px;border:1px solid var(--border);border-radius:4px;background:var(--bg);color:var(--ink);font-size:12px;font-weight:500;cursor:pointer;transition:opacity .12s,border-color .12s}
.leg-btn:hover{border-color:var(--muted)}
.leg-btn[aria-pressed="false"]{opacity:.42;text-decoration:line-through;background:transparent}
.leg-dot{width:9px;height:9px;border-radius:2px;flex-shrink:0}
.ch-canvas-wrap{flex:1;min-height:0;padding:4px 12px 6px;display:flex;align-items:stretch;justify-content:stretch;position:relative}
.chart-svg{width:100%;height:100%;display:block;overflow:visible}
.ch-mark{cursor:pointer;transition:opacity .12s}
.ch-mark:hover{opacity:.86}
.ch-mark.dim{opacity:.38}
.ch-readout{min-height:36px;padding:6px 14px;border-top:1px solid var(--border);background:var(--bg);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:12px;font-variant-numeric:tabular-nums;flex-shrink:0}
.ch-readout-vals{display:flex;align-items:center;gap:12px;flex-wrap:wrap;color:var(--ink)}
.ch-readout-label{font-weight:700;color:var(--ink)}
.ch-readout-item{display:inline-flex;align-items:center;gap:5px}
.ch-readout-delta{color:var(--muted);font-weight:500}
.ch-mobile-exports{display:none}
.tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);padding:4px 8px;border-radius:4px;font-size:11.5px;font-family:var(--sans);font-variant-numeric:tabular-nums;opacity:0;transition:opacity .08s;z-index:40}
@media (max-width:680px){
  body[data-tool="data-chart-studio"] .main{overflow-y:auto}
  .ch-workbench{display:flex;flex-direction:column;min-height:100%}
  .ch-stage{order:1;border-bottom:1px solid var(--border);flex-shrink:0}
  .ch-editor{order:2;border-right:none;flex:1;min-height:190px}
  .ch-toolbar{padding:0 8px}
  .ch-toolbar .ch-exports{display:none}
  .ch-toolbar .tabs{width:100%;justify-content:space-between}
  .ch-toolbar .tab{padding:8px 6px 7px;font-size:12px}
  .ch-legend-bar{padding:8px 10px 0}
  .ch-canvas-wrap{flex:0 0 236px;height:236px;padding:2px 8px 4px}
  .ch-readout{padding:7px 10px;gap:8px}
  .ch-mobile-exports{display:flex;align-items:center;gap:6px;margin-left:auto}
  .ch-mobile-exports button{padding:4px 8px;font-size:11.5px}
  .ch-editor textarea{min-height:112px;padding:10px 11px}
}
)CSS";

    std::string body =
        "<div class=\"ch-workbench\">"
        "<section class=\"ch-editor\" aria-label=\"Source data\">"
        "<div class=\"ch-pane-head\">"
        "<span class=\"ch-pane-title\">Data (CSV / JSON)</span>"
        "<div class=\"ch-pane-actions\">"
        "<button id=\"ch-add-row\" class=\"ghost\" title=\"Append a sample row\">+ Row</button>"
        "<button id=\"ch-data-reset\" title=\"Restore initial dataset\">Reset</button>"
        "</div></div>"
        "<textarea id=\"sample-input\" class=\"code\" spellcheck=\"false\" aria-label=\"CSV or JSON data\">" + escape_html(init_data) + "</textarea>"
        "<div class=\"ch-editor-foot\">"
        "<span id=\"ch-status\"></span>"
        "<span id=\"ch-err\" class=\"err\"></span>"
        "</div></section>"
        "<section class=\"ch-stage\" aria-label=\"Chart canvas\">"
        "<div class=\"ch-toolbar\">"
        "<div class=\"tabs\" id=\"ch-types\" role=\"tablist\">"
        "<button class=\"tab active\" role=\"tab\" aria-selected=\"true\" data-chart=\"bar\">Bar</button>"
        "<button class=\"tab\" role=\"tab\" aria-selected=\"false\" data-chart=\"line\">Line</button>"
        "<button class=\"tab\" role=\"tab\" aria-selected=\"false\" data-chart=\"area\">Area</button>"
        "<button class=\"tab\" role=\"tab\" aria-selected=\"false\" data-chart=\"pie\">Pie</button>"
        "<button class=\"tab\" role=\"tab\" aria-selected=\"false\" data-chart=\"scatter\">Scatter</button>"
        "</div>"
        "<div class=\"ch-exports\">"
        "<button id=\"ch-png\">Save PNG</button>"
        "<button id=\"ch-svg\" class=\"primary\">Copy SVG</button>"
        "</div></div>"
        "<div class=\"ch-legend-bar\"><div id=\"ch-legend\" class=\"legend\" aria-label=\"Series toggles\"></div></div>"
        "<div class=\"ch-canvas-wrap\" id=\"ch-wrap\"><svg id=\"ch-svg-el\" class=\"chart-svg\" role=\"img\" aria-label=\"Interactive data chart\"></svg></div>"
        "<div class=\"ch-readout\" id=\"ch-readout\">"
        "<div class=\"ch-readout-vals\" id=\"ch-readout-vals\"></div>"
        "<div class=\"ch-mobile-exports\">"
        "<button id=\"ch-png-m\">Save PNG</button>"
        "<button id=\"ch-svg-m\" class=\"primary\">Copy SVG</button>"
        "</div></div></section></div>"
        "<div id=\"ch-tip\" class=\"tip\"></div>";

    std::string js = "const DEF_DATA=\"" + escape_js_string(init_data) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),svg=document.getElementById('ch-svg-el'),wrap=document.getElementById('ch-wrap');
const legEl=document.getElementById('ch-legend'),errEl=document.getElementById('ch-err'),statEl=document.getElementById('ch-status');
const tip=document.getElementById('ch-tip'),readoutEl=document.getElementById('ch-readout-vals');
const PAL_LIGHT=['#D41975','#D96500','#15803D','#334155','#86198F','#0F766E'];
const PAL_DARK=['#FF47A8','#FF8A1E','#39FF14','#CBD5E1','#E879F9','#2DD4BF'];
let chartType='bar',hiddenSeries=new Set(),selectedIdx=-1,lastData=null;
function pal(){return document.documentElement.dataset.theme==='dark'?PAL_DARK:PAL_LIGHT;}
function svgEl(tag,attrs){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));return n;}
function niceStep(range,target){
  const rough=range/Math.max(1,target),mag=Math.pow(10,Math.floor(Math.log10(rough||1))),norm=rough/mag;
  const f=norm<=1?1:(norm<=2?2:(norm<=5?5:10));return f*mag;
}
function barPath(x,y,w,h,r,pos){
  const rad=Math.min(r,w/2,h);
  if(rad<=0.3)return 'M'+x.toFixed(1)+','+y.toFixed(1)+' h'+w.toFixed(1)+' v'+h.toFixed(1)+' h-'+w.toFixed(1)+' Z';
  if(pos){
    return 'M'+x.toFixed(1)+','+(y+h).toFixed(1)+' L'+x.toFixed(1)+','+(y+rad).toFixed(1)+
      ' Q'+x.toFixed(1)+','+y.toFixed(1)+' '+(x+rad).toFixed(1)+','+y.toFixed(1)+
      ' L'+(x+w-rad).toFixed(1)+','+y.toFixed(1)+' Q'+(x+w).toFixed(1)+','+y.toFixed(1)+' '+(x+w).toFixed(1)+','+(y+rad).toFixed(1)+
      ' L'+(x+w).toFixed(1)+','+(y+h).toFixed(1)+' Z';
  }
  return 'M'+x.toFixed(1)+','+y.toFixed(1)+' L'+(x+w).toFixed(1)+','+y.toFixed(1)+
    ' L'+(x+w).toFixed(1)+','+(y+h-rad).toFixed(1)+' Q'+(x+w).toFixed(1)+','+(y+h).toFixed(1)+' '+(x+w-rad).toFixed(1)+','+(y+h).toFixed(1)+
    ' L'+(x+rad).toFixed(1)+','+(y+h).toFixed(1)+' Q'+x.toFixed(1)+','+(y+h).toFixed(1)+' '+x.toFixed(1)+','+(y+h-rad).toFixed(1)+' Z';
}
function parseData(raw){
  const s=raw.trim();if(!s)return{labels:[],series:[],fmt:'empty',hasHdr:false};
  if(s.startsWith('[')){
    const arr=JSON.parse(s);if(!Array.isArray(arr)||!arr.length)return{labels:[],series:[],fmt:'JSON',hasHdr:false};
    if(typeof arr[0]==='number')return{labels:arr.map((_,i)=>'#'+(i+1)),series:[{name:'value',values:arr}],fmt:'JSON',hasHdr:false};
    const keys=Object.keys(arr[0]);
    const lblKey=keys.find(k=>typeof arr[0][k]==='string')||keys[0];
    const numKeys=keys.filter(k=>k!==lblKey&&arr.some(o=>typeof o[k]==='number'||isFinite(Number(o[k]))));
    return{labels:arr.map(o=>String(o[lblKey])),series:numKeys.map(k=>({name:k,values:arr.map(o=>Number(o[k])||0)})),fmt:'JSON',hasHdr:false};
  }
  const lines=s.split(/\r?\n/).map(l=>l.trim()).filter(Boolean);
  const delim=lines[0].includes('\t')?'\t':',';
  const grid=lines.map(l=>l.split(delim).map(c=>c.trim()));
  const hasHdr=grid[0].slice(1).some(c=>isNaN(Number(c)));
  const hdr=hasHdr?grid[0]:grid[0].map((_,i)=>i===0?'label':'series_'+i);
  const body=hasHdr?grid.slice(1):grid;
  const labels=body.map(r=>r[0]||'');
  const series=[];
  for(let c=1;c<hdr.length;c++)series.push({name:hdr[c],values:body.map(r=>Number(r[c])||0)});
  return{labels,series,fmt:delim==='\t'?'TSV':'CSV',hasHdr};
}
function selectRowInEditor(idx){
  if(!lastData||lastData.fmt==='JSON'||idx<0)return;
  const lineNo=idx+(lastData.hasHdr?1:0);
  const lines=inp.value.split(/\r?\n/);
  if(lineNo>=lines.length)return;
  let pos=0;for(let i=0;i<lineNo;i++)pos+=lines[i].length+1;
  inp.focus();inp.setSelectionRange(pos,pos+lines[lineNo].length);
}
function updateReadout(idx){
  if(!lastData||!lastData.labels.length){readoutEl.textContent='';return;}
  const vis=lastData.series.map((sr,si)=>({sr,si})).filter(x=>!hiddenSeries.has(x.sr.name));
  if(!vis.length){readoutEl.textContent='All series hidden — toggle a series above.';return;}
  if(idx<0||idx>=lastData.labels.length){
    let best=0,bestV=-Infinity;
    lastData.labels.forEach((_,i)=>{const v=vis[0].sr.values[i];if(v>bestV){bestV=v;best=i;}});
    idx=best;
  }
  const cols=pal();
  readoutEl.textContent='';
  const lb=document.createElement('span');lb.className='ch-readout-label';lb.textContent=lastData.labels[idx];
  readoutEl.appendChild(lb);
  vis.forEach(({sr,si})=>{
    const sp=document.createElement('span');sp.className='ch-readout-item';
    const dot=document.createElement('span');dot.className='leg-dot';dot.style.background=cols[si%cols.length];
    sp.appendChild(dot);sp.appendChild(document.createTextNode(sr.name+' '+Number(sr.values[idx].toFixed(2))));
    readoutEl.appendChild(sp);
  });
  if(vis.length>=2){
    const a=vis[0].sr.values[idx],b=vis[1].sr.values[idx],diff=a-b;
    const pct=b!==0?(' ('+(diff>=0?'+':'')+(diff*100/Math.abs(b)).toFixed(1)+'%)'):'';
    const d=document.createElement('span');d.className='ch-readout-delta';
    d.textContent='Δ '+(diff>=0?'+':'')+Number(diff.toFixed(2))+pct;
    readoutEl.appendChild(d);
  }
}
function showTip(e,txt){tip.textContent=txt;tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY-24)+'px';tip.style.opacity='1';}
function hideTip(){tip.style.opacity='0';}
function render(){
  errEl.textContent='';svg.textContent='';legEl.textContent='';
  let data;try{data=parseData(inp.value);}catch(e){statEl.textContent='';errEl.textContent='Parse error: '+e.message;return;}
  lastData=data;
  const {labels,series,fmt}=data;
  if(!labels.length||!series.length){statEl.textContent='';errEl.textContent='Enter CSV, TSV, or JSON with at least one numeric column.';return;}
  const vis=series.map((sr,si)=>({sr,si})).filter(x=>!hiddenSeries.has(x.sr.name));
  statEl.textContent=fmt+' · '+vis.length+'/'+series.length+' series active';
  const dark=document.documentElement.dataset.theme==='dark';
  const cols=pal();
  const ink=dark?'#F4F1F6':'#18161A',muted=dark?'#AEA6B5':'#5C5660',gridC=dark?'#3A3540':'#E5E1DA';
  series.forEach((sr,si)=>{
    const on=!hiddenSeries.has(sr.name);
    const btn=document.createElement('button');
    btn.type='button';btn.className='leg-btn';btn.setAttribute('aria-pressed',on?'true':'false');
    btn.title=on?('Hide '+sr.name):('Show '+sr.name);
    const dot=document.createElement('span');dot.className='leg-dot';dot.style.background=cols[si%cols.length];
    btn.appendChild(dot);btn.appendChild(document.createTextNode(sr.name));
    btn.addEventListener('click',()=>{
      if(hiddenSeries.has(sr.name))hiddenSeries.delete(sr.name);
      else if(vis.length>1)hiddenSeries.add(sr.name);
      else window.__yaverToast('Keep at least one series visible');
      render();
    });
    legEl.appendChild(btn);
  });
  const rect=wrap.getBoundingClientRect();
  const W=Math.max(300,Math.round(rect.width>40?rect.width:(window.innerWidth<680?336:640)));
  const H=Math.max(210,Math.round(rect.height>40?rect.height:(window.innerWidth<680?228:460)));
  const narrow=W<420;
  const pl=narrow?40:46,pr=14,pt=22,pb=30,pw=W-pl-pr,ph=H-pt-pb;
  svg.setAttribute('viewBox','0 0 '+W+' '+H);
  const fs=11.5;
  if(!vis.length){updateReadout(-1);return;}
  if(selectedIdx>=labels.length)selectedIdx=-1;
  updateReadout(selectedIdx);

  if(chartType==='pie'){
    const sr=vis[0].sr;
    const vals=sr.values.map(v=>Math.max(0,v));
    const total=vals.reduce((a,b)=>a+b,0)||1;
    const cx=narrow?W*0.36:W*0.42,cy=H/2,r=Math.min(pw*0.36,ph*0.42);let a=-Math.PI/2;
    vals.forEach((v,i)=>{
      const ang=(v/total)*Math.PI*2;const a2=a+ang;
      const x1=cx+r*Math.cos(a),y1=cy+r*Math.sin(a),x2=cx+r*Math.cos(a2),y2=cy+r*Math.sin(a2);
      const large=ang>Math.PI?1:0;
      const p=svgEl('path',{class:'ch-mark',d:'M'+cx+','+cy+' L'+x1.toFixed(1)+','+y1.toFixed(1)+' A'+r+','+r+' 0 '+large+',1 '+x2.toFixed(1)+','+y2.toFixed(1)+' Z',fill:cols[i%cols.length],stroke:dark?'#211E24':'#FFFFFF','stroke-width':1.5});
      p.addEventListener('mousemove',e=>{showTip(e,labels[i]+': '+v+' ('+(v*100/total).toFixed(1)+'%)');updateReadout(i);});
      p.addEventListener('mouseleave',()=>{hideTip();updateReadout(selectedIdx);});
      p.addEventListener('click',()=>{selectedIdx=i;updateReadout(i);selectRowInEditor(i);});
      svg.appendChild(p);a=a2;
      const ly=pt+16+i*22;if(ly<H-16){
        svg.appendChild(svgEl('rect',{x:cx+r+20,y:ly-9,width:9,height:9,rx:2,fill:cols[i%cols.length]}));
        const tx=svgEl('text',{x:cx+r+34,y:ly,fill:ink,'font-size':fs,'font-family':'Archivo,Liberation Sans,sans-serif'});
        tx.textContent=labels[i]+' · '+v;svg.appendChild(tx);
      }
    });
    return;
  }
  const allVals=vis.flatMap(x=>x.sr.values);
  let vmin=Math.min(0,...allVals),vmax=Math.max(0,...allVals);
  if(vmin===vmax)vmax=vmin+10;
  const step=niceStep(vmax-vmin,narrow?4:5);
  const y0=Math.floor(vmin/step)*step,y1=Math.ceil(vmax/step)*step;
  const sy=v=>pt+ph-(v-y0)/(y1-y0)*ph;
  for(let v=y0;v<=y1+step*0.01;v+=step){
    const y=sy(v);
    const isZero=Math.abs(v)<step*0.001;
    svg.appendChild(svgEl('line',{x1:pl,y1:y.toFixed(1),x2:W-pr,y2:y.toFixed(1),stroke:isZero?muted:gridC,'stroke-opacity':isZero?'0.45':'1','stroke-width':isZero?1.2:1}));
    const t=svgEl('text',{x:pl-7,y:(y+4).toFixed(1),'text-anchor':'end',fill:muted,'font-size':fs,'font-family':'Archivo,Liberation Sans,sans-serif'});
    t.textContent=Number(v.toFixed(2));svg.appendChild(t);
  }
  const n=labels.length;
  const xAt=i=>chartType==='bar'?(pl+(i+0.5)*(pw/n)):(n===1?pl+pw/2:pl+i*(pw/(n-1)));
  labels.forEach((lbl,i)=>{
    if(n>14&&i%Math.ceil(n/10)!==0)return;
    const isSel=(i===selectedIdx);
    const t=svgEl('text',{x:xAt(i).toFixed(1),y:(H-pb+18).toFixed(1),'text-anchor':'middle',fill:isSel?ink:muted,'font-weight':isSel?'700':'400','font-size':fs,'font-family':'Archivo,Liberation Sans,sans-serif'});
    t.textContent=lbl.slice(0,12);svg.appendChild(t);
  });
  if(chartType==='bar'){
    const gw=pw/n*0.66,bw=gw/vis.length,gap=vis.length>1?3:0;
    const showVal=(n*vis.length)<=14;
    const zeroY=sy(0);
    vis.forEach(({sr,si},vi)=>{
      sr.values.forEach((v,i)=>{
        const x=pl+i*(pw/n)+(pw/n-gw)/2+vi*bw;
        const w=Math.max(4,bw-gap);
        const yv=sy(v);
        const top=Math.min(yv,zeroY),h=Math.max(1.5,Math.abs(zeroY-yv));
        const cls='ch-mark'+(selectedIdx>=0&&selectedIdx!==i?' dim':'');
        const p=svgEl('path',{class:cls,d:barPath(x,top,w,h,3,v>=0),fill:cols[si%cols.length]});
        p.addEventListener('mousemove',e=>{showTip(e,sr.name+' ['+labels[i]+']: '+v);updateReadout(i);});
        p.addEventListener('mouseleave',()=>{hideTip();updateReadout(selectedIdx);});
        p.addEventListener('click',()=>{selectedIdx=(selectedIdx===i?-1:i);render();if(selectedIdx>=0)selectRowInEditor(selectedIdx);});
        svg.appendChild(p);
        if(showVal){
          const vt=svgEl('text',{x:(x+w/2).toFixed(1),y:(v>=0?(top-5):(top+h+13)).toFixed(1),'text-anchor':'middle',fill:muted,'font-size':11,'font-family':'Archivo,Liberation Sans,sans-serif'});
          vt.textContent=Number(v.toFixed(1));svg.appendChild(vt);
        }
      });
    });
  }else if(chartType==='line'||chartType==='area'){
    vis.forEach(({sr,si})=>{
      const col=cols[si%cols.length];
      const pts=sr.values.map((v,i)=>[xAt(i),sy(v)]);
      const d=pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+','+p[1].toFixed(1)).join(' ');
      if(chartType==='area'){
        const base=sy(0);
        svg.appendChild(svgEl('path',{d:d+' L'+pts[pts.length-1][0].toFixed(1)+','+base.toFixed(1)+' L'+pts[0][0].toFixed(1)+','+base.toFixed(1)+' Z',fill:col,'fill-opacity':'0.14'}));
      }
      svg.appendChild(svgEl('path',{d,fill:'none',stroke:col,'stroke-width':2.2}));
      pts.forEach((p,i)=>{
        const c=svgEl('circle',{class:'ch-mark',cx:p[0].toFixed(1),cy:p[1].toFixed(1),r:selectedIdx===i?5.5:4,fill:col,stroke:dark?'#211E24':'#FFFFFF','stroke-width':1.5});
        c.addEventListener('mousemove',e=>{showTip(e,sr.name+' ['+labels[i]+']: '+sr.values[i]);updateReadout(i);});
        c.addEventListener('mouseleave',()=>{hideTip();updateReadout(selectedIdx);});
        c.addEventListener('click',()=>{selectedIdx=(selectedIdx===i?-1:i);render();if(selectedIdx>=0)selectRowInEditor(selectedIdx);});
        svg.appendChild(c);
      });
    });
  }else if(chartType==='scatter'){
    vis.forEach(({sr,si})=>{
      const col=cols[si%cols.length];
      sr.values.forEach((v,i)=>{
        const c=svgEl('circle',{class:'ch-mark',cx:xAt(i).toFixed(1),cy:sy(v).toFixed(1),r:selectedIdx===i?6.5:5,fill:col,'fill-opacity':'0.88'});
        c.addEventListener('mousemove',e=>{showTip(e,sr.name+' ('+labels[i]+', '+v+')');updateReadout(i);});
        c.addEventListener('mouseleave',()=>{hideTip();updateReadout(selectedIdx);});
        c.addEventListener('click',()=>{selectedIdx=(selectedIdx===i?-1:i);render();if(selectedIdx>=0)selectRowInEditor(selectedIdx);});
        svg.appendChild(c);
      });
    });
  }
}
function getSvgText(){
  const clone=svg.cloneNode(true);
  clone.setAttribute('xmlns','http://www.w3.org/2000/svg');
  const dark=document.documentElement.dataset.theme==='dark';
  clone.style.background=dark?'#211E24':'#FFFFFF';
  return new XMLSerializer().serializeToString(clone);
}
function exportPng(){
  const xml=getSvgText();const img=new Image();
  img.onload=()=>{
    const cv=document.createElement('canvas');cv.width=1560;cv.height=960;
    const ctx=cv.getContext('2d');ctx.drawImage(img,0,0,1560,960);
    const a=document.createElement('a');a.download='chart.png';a.href=cv.toDataURL('image/png');a.click();
    window.__yaverToast('PNG exported');
  };
  img.onerror=()=>window.__yaverToast('PNG export unavailable');
  img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(xml);
}
function setChartType(t){
  if(!['bar','line','area','pie','scatter'].includes(t))return;
  chartType=t;
  document.querySelectorAll('[data-chart]').forEach(b=>{
    const on=(b.dataset.chart===t);
    b.classList.toggle('active',on);
    b.setAttribute('aria-selected',on?'true':'false');
  });
  render();
}
document.querySelectorAll('[data-chart]').forEach(b=>b.addEventListener('click',()=>setChartType(b.dataset.chart)));
inp.addEventListener('input',render);
document.getElementById('ch-svg').addEventListener('click',()=>window.__yaverCopy(getSvgText(),'Copied SVG'));
document.getElementById('ch-png').addEventListener('click',exportPng);
document.getElementById('ch-svg-m').addEventListener('click',()=>window.__yaverCopy(getSvgText(),'Copied SVG'));
document.getElementById('ch-png-m').addEventListener('click',exportPng);
document.getElementById('ch-data-reset').addEventListener('click',()=>{window.__yaverReset();window.__yaverToast('Data reset');});
document.getElementById('ch-add-row').addEventListener('click',()=>{
  const lines=inp.value.trim().split(/\r?\n/).filter(Boolean);
  if(!lines.length||lines[0].trim().startsWith('['))return;
  const cols=lines[0].split(',').length;
  const nextLabel='Q'+lines.length;
  const vals=Array.from({length:Math.max(1,cols-1)},(_,i)=>Math.round(140+i*25+lines.length*15));
  inp.value=inp.value.trimEnd()+'\n'+nextLabel+','+vals.join(',');
  render();
});
const prevSetTheme=window.__yaverSetTheme;
window.__yaverSetTheme=function(m){const r=prevSetTheme(m);render();return r;};
window.__yaverSetChartType=setChartType;
window.__yaverSetMode=setChartType;
window.__yaverRun=render;
window.__yaverExport=()=>window.__yaverCopy(getSvgText(),'Copied SVG');
window.__yaverReset=()=>{inp.value=DEF_DATA;hiddenSeries.clear();selectedIdx=-1;setChartType('bar');};
window.addEventListener('resize',render);
if(typeof ResizeObserver==='function'){new ResizeObserver(()=>render()).observe(wrap);}
render();
)JS";

    return build_tool_shell("data-chart-studio", "Data Chart Studio", body, css, js);
}

std::string render_sql_table_lab(std::string_view sample) {
    const std::string init_data = sample.empty()
        ? "region,team,revenue,deals,quarter\nEMEA,Core,142000,14,Q1\nUS,Core,215000,19,Q1\nAPAC,Edge,98000,11,Q1\nEMEA,Edge,118000,9,Q2\nUS,Core,248000,22,Q2\nAPAC,Core,131000,13,Q2"
        : std::string(sample);

    const std::string css = R"CSS(
.tbl-wrap{overflow:auto;border:1px solid var(--border);border-radius:var(--radius);background:var(--surface);flex:1;min-height:170px}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:6px 9px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}
td.num{font-family:var(--mono);text-align:right}
th{background:var(--surface2);cursor:pointer;position:sticky;top:0;font-weight:600;color:var(--muted);user-select:none}
tr:hover td{background:var(--bg)}
)CSS";

    std::string body =
        "<div class=\"panel\" style=\"flex:0 0 auto\">"
        "<div class=\"row\">"
        "<span class=\"label\">WHERE</span>"
        "<input id=\"sql-where\" data-filter class=\"code\" placeholder=\"e.g. revenue > 120000 AND region = US\" style=\"flex:2;min-width:200px\">"
        "<span class=\"label\">GROUP BY</span><select id=\"sql-grp\"><option value=\"\">(none)</option></select>"
        "<select id=\"sql-agg\"><option value=\"sum\">SUM</option><option value=\"avg\">AVG</option><option value=\"min\">MIN</option><option value=\"max\">MAX</option><option value=\"count\">COUNT</option></select>"
        "<select id=\"sql-col\"></select>"
        "<span class=\"label\">LIMIT</span><input id=\"sql-lim\" class=\"code\" type=\"number\" min=\"1\" max=\"5000\" value=\"200\" style=\"width:68px\">"
        "</div>"
        "<div class=\"row-between\">"
        "<div id=\"sql-err\" class=\"err\"></div>"
        "<div class=\"row\"><button id=\"sql-json\">Copy JSON</button><button id=\"sql-csv\" class=\"primary\">Copy CSV</button></div>"
        "</div></div>"
        "<div class=\"panel\" style=\"flex:0 0 auto\"><span class=\"label\">Source JSON / CSV Data</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"4\" spellcheck=\"false\">" + escape_html(init_data) + "</textarea></div>"
        "<div class=\"metrics\"><span>Matched <b id=\"sql-in\">0</b></span><span>Output rows <b id=\"sql-out\">0</b></span></div>"
        "<div class=\"tbl-wrap\"><table><thead id=\"sql-hd\"></thead><tbody id=\"sql-bd\"></tbody></table></div>";

    std::string js = "const DEF_DATA=\"" + escape_js_string(init_data) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),whereEl=document.getElementById('sql-where');
const grpEl=document.getElementById('sql-grp'),aggEl=document.getElementById('sql-agg'),colEl=document.getElementById('sql-col'),limEl=document.getElementById('sql-lim');
const errEl=document.getElementById('sql-err');
let sortCol='',sortAsc=true,outHeaders=[],outRows=[];
function parseTable(raw){
  const s=raw.trim();if(!s)return{cols:[],rows:[]};
  if(s.startsWith('[')){
    const arr=JSON.parse(s);if(!Array.isArray(arr)||!arr.length)return{cols:[],rows:[]};
    const cols=Array.from(new Set(arr.flatMap(o=>Object.keys(o))));
    return{cols,rows:arr.map(o=>{const r={};cols.forEach(c=>r[c]=o[c]==null?'':String(o[c]));return r;})};
  }
  const lines=s.split(/\r?\n/).filter(l=>l.trim()!=='');
  const d=lines[0].includes('\t')?'\t':(lines[0].includes(';')&&!lines[0].includes(',')?';':',');
  const splitCsv=line=>{
    const out=[];let cur='',q=false;
    for(let i=0;i<line.length;i++){
      const c=line[i];if(q){if(c==='"'&&line[i+1]==='"'){cur+='"';i++;}else if(c==='"')q=false;else cur+=c;}
      else{if(c==='"')q=true;else if(c===d){out.push(cur);cur='';}else cur+=c;}
    }
    out.push(cur);return out.map(x=>x.trim());
  };
  const cols=splitCsv(lines[0]);
  const rows=lines.slice(1).map(ln=>{const vals=splitCsv(ln);const r={};cols.forEach((c,i)=>r[c]=vals[i]||'');return r;});
  return{cols,rows};
}
function matchCond(row,expr){
  const e=expr.trim();if(!e)return true;
  const orParts=e.split(/\s+OR\s+/i);
  return orParts.some(orP=>{
    return orP.split(/\s+AND\s+/i).every(term=>{
      const m=/^([a-zA-Z_][\w.-]*)\s*(>=|<=|!=|=|>|<|~)\s*(.+)$/.exec(term.trim());
      if(!m){const q=term.trim().toLowerCase();return Object.values(row).some(v=>String(v).toLowerCase().includes(q));}
      const [,col,op,rawR]=m;
      const rhs=rawR.trim().replace(/^['"]|['"]$/g,'');
      const lv=row[col];if(lv===undefined)return false;
      const ln=Number(lv),rn=Number(rhs),numOk=lv!==''&&rhs!==''&&isFinite(ln)&&isFinite(rn);
      if(op==='=')return numOk?ln===rn:String(lv).toLowerCase()===rhs.toLowerCase();
      if(op==='!=')return numOk?ln!==rn:String(lv).toLowerCase()!==rhs.toLowerCase();
      if(op==='~')return String(lv).toLowerCase().includes(rhs.toLowerCase());
      if(op==='>')return numOk?ln>rn:String(lv)>rhs;
      if(op==='<')return numOk?ln<rn:String(lv)<rhs;
      if(op==='>=')return numOk?ln>=rn:String(lv)>=rhs;
      if(op==='<=')return numOk?ln<=rn:String(lv)<=rhs;
      return false;
    });
  });
}
function syncCols(cols){
  const prevG=grpEl.value,prevC=colEl.value;
  grpEl.textContent='';const opt0=document.createElement('option');opt0.value='';opt0.textContent='(none)';grpEl.appendChild(opt0);
  colEl.textContent='';
  cols.forEach(c=>{
    const og=document.createElement('option');og.value=c;og.textContent=c;grpEl.appendChild(og);
    const oc=document.createElement('option');oc.value=c;oc.textContent=c;colEl.appendChild(oc);
  });
  if(cols.includes(prevG))grpEl.value=prevG;
  if(cols.includes(prevC))colEl.value=prevC;
  else if(cols.length)colEl.value=cols[Math.min(2,cols.length-1)];
}
function run(){
  errEl.textContent='';
  let tbl;try{tbl=parseTable(inp.value);}catch(e){errEl.textContent=e.message;return;}
  syncCols(tbl.cols);
  const filtered=tbl.rows.filter(r=>matchCond(r,whereEl.value));
  document.getElementById('sql-in').textContent=String(filtered.length);
  const grp=grpEl.value,agg=aggEl.value,aggCol=colEl.value;
  let cols,rows;
  if(grp){
    const map=new Map();
    filtered.forEach(r=>{const k=r[grp]??'';if(!map.has(k))map.set(k,[]);map.get(k).push(r);});
    const metric=agg+'_'+aggCol;
    cols=[grp,'count',metric];
    rows=[];
    map.forEach((items,k)=>{
      const nums=items.map(r=>Number(r[aggCol])).filter(isFinite);
      let mv=0;
      if(agg==='count')mv=items.length;
      else if(nums.length){
        if(agg==='sum')mv=nums.reduce((a,b)=>a+b,0);
        else if(agg==='avg')mv=nums.reduce((a,b)=>a+b,0)/nums.length;
        else if(agg==='min')mv=Math.min(...nums);
        else if(agg==='max')mv=Math.max(...nums);
      }
      const obj={};obj[grp]=k;obj['count']=String(items.length);obj[metric]=Number.isInteger(mv)?String(mv):mv.toFixed(2);
      rows.push(obj);
    });
  }else{cols=tbl.cols;rows=filtered.slice();}
  if(sortCol&&cols.includes(sortCol)){
    rows.sort((a,b)=>{
      const av=a[sortCol]||'',bv=b[sortCol]||'';
      const an=Number(av),bn=Number(bv);
      const cmp=(av!==''&&bv!==''&&isFinite(an)&&isFinite(bn))?(an-bn):String(av).localeCompare(String(bv));
      return sortAsc?cmp:-cmp;
    });
  }
  const lim=Math.max(1,Number(limEl.value)||200);
  outHeaders=cols;outRows=rows.slice(0,lim);
  document.getElementById('sql-out').textContent=String(outRows.length);
  const hd=document.getElementById('sql-hd'),bd=document.getElementById('sql-bd');
  hd.textContent='';bd.textContent='';
  const hr=document.createElement('tr');
  outHeaders.forEach(c=>{
    const th=document.createElement('th');th.textContent=c+(sortCol===c?(sortAsc?' [asc]':' [desc]'):'');
    th.addEventListener('click',()=>{if(sortCol===c)sortAsc=!sortAsc;else{sortCol=c;sortAsc=true;}run();});
    hr.appendChild(th);
  });
  hd.appendChild(hr);
  outRows.forEach(r=>{
    const tr=document.createElement('tr');
    outHeaders.forEach(c=>{
      const v=r[c]||'';const td=document.createElement('td');
      if(v.trim()!==''&&isFinite(Number(v)))td.className='num';
      td.textContent=v;tr.appendChild(td);
    });
    bd.appendChild(tr);
  });
}
function exportCsv(){
  const esc=s=>/[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
  return [outHeaders,...outRows.map(r=>outHeaders.map(c=>String(r[c]||'')))].map(r=>r.map(esc).join(',')).join('\n');
}
[inp,whereEl,grpEl,aggEl,colEl,limEl].forEach(el=>el.addEventListener('input',run));
document.getElementById('sql-csv').addEventListener('click',()=>window.__yaverCopy(exportCsv(),'Copied CSV'));
document.getElementById('sql-json').addEventListener('click',()=>window.__yaverCopy(JSON.stringify(outRows,null,2),'Copied JSON'));
window.__yaverSetSort=function(dir){if(outHeaders.length){sortCol=sortCol||outHeaders[0];sortAsc=(dir==='toggle'?!sortAsc:dir!=='desc');run();}};
window.__yaverRun=run;
window.__yaverExport=()=>window.__yaverCopy(exportCsv(),'Copied CSV');
window.__yaverReset=()=>{inp.value=DEF_DATA;whereEl.value='';grpEl.value='';sortCol='';run();};
run();
)JS";

    return build_tool_shell("sql-table-lab", "SQL & Table Query Lab", body, css, js);
}

std::string extract_jwt_from_prompt(std::string_view prompt, std::string_view sample) {
    const std::string_view src = sample.empty() ? prompt : sample;
    for (size_t i = 0; i + 10 < src.size(); ++i) {
        if (src.substr(i, 3) == "eyJ" && (i == 0 || !std::isalnum(static_cast<unsigned char>(src[i - 1])))) {
            size_t j = i;
            int dots = 0;
            while (j < src.size()) {
                const unsigned char c = static_cast<unsigned char>(src[j]);
                if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
                    if (c == '.') ++dots;
                    ++j;
                } else break;
            }
            if (dots == 2 && j - i >= 20) return std::string(src.substr(i, j - i));
        }
    }
    return {};
}

std::string render_jwt_hash_inspector(std::string_view prompt, std::string_view sample) {
    const std::string init_jwt = extract_jwt_from_prompt(prompt, sample);

    const std::string css = R"CSS(
.code-box{font-family:var(--mono);font-size:12px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:9px;overflow:auto;white-space:pre-wrap;word-break:break-all;flex:1;min-height:110px}
.kv-row{display:flex;justify-content:space-between;gap:12px;padding:4px 0;border-bottom:1px solid var(--border);font-size:12px}
.kv-row b{font-family:var(--mono);font-weight:500;text-align:right;word-break:break-all}
.hash-out{font-family:var(--mono);font-size:11.5px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:6px 8px;word-break:break-all}
.match-ok{color:var(--ok);font-weight:600}
.match-bad{color:var(--bad);font-weight:600}
.pane{display:flex;flex-direction:column;gap:8px;flex:1;min-height:0}
.pane[hidden]{display:none}
)CSS";

    std::string body =
        "<div class=\"tabs\" id=\"jh-tabs\">"
        "<button class=\"tab active\" data-mode=\"jwt\">JWT Inspector</button>"
        "<button class=\"tab\" data-mode=\"hash\">SHA Hasher</button>"
        "<button class=\"tab\" data-mode=\"encode\">URL / Base64</button>"
        "</div>"
        "<div id=\"pane-jwt\" class=\"pane\">"
        "<div class=\"panel\" style=\"flex:0\"><span class=\"label\">JWT Token (offline decode only — signature is not verified)</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"3\" spellcheck=\"false\">" + escape_html(init_jwt) + "</textarea>"
        "<div id=\"jwt-status\" class=\"muted\" style=\"font-size:12px\"></div></div>"
        "<div class=\"split\">"
        "<div class=\"panel\"><span class=\"label\">Header</span><pre id=\"jwt-hdr\" class=\"code-box\" style=\"margin:0\"></pre>"
        "<span class=\"label\">Claims Summary</span><div id=\"jwt-claims\"></div></div>"
        "<div class=\"panel\"><span class=\"label\">Payload</span><pre id=\"jwt-pay\" class=\"code-box\" style=\"margin:0\"></pre></div>"
        "</div></div>"
        "<div id=\"pane-hash\" class=\"pane\" hidden>"
        "<div class=\"panel\" style=\"flex:0\"><span class=\"label\">Input Text (UTF-8, computed locally via SubtleCrypto)</span>"
        "<textarea id=\"hs-in\" class=\"code\" rows=\"4\" spellcheck=\"false\">YAVER offline verification payload</textarea>"
        "<div class=\"row\"><input id=\"hs-cmp\" class=\"code\" placeholder=\"Optional expected hex digest to verify match...\" style=\"flex:1\"><span id=\"hs-match\" style=\"font-size:12px\"></span></div>"
        "<div id=\"hs-err\" class=\"err\"></div></div>"
        "<div class=\"panel\" id=\"hs-results\"></div>"
        "</div>"
        "<div id=\"pane-encode\" class=\"pane\" hidden>"
        "<div class=\"panel\" style=\"flex:0\"><span class=\"label\">Input</span>"
        "<textarea id=\"ec-in\" class=\"code\" rows=\"4\" spellcheck=\"false\">Hello YAVER: a+b=c?x=1</textarea>"
        "<div class=\"row\">"
        "<button id=\"ec-b64e\">Base64 Encode</button><button id=\"ec-b64d\">Base64 Decode</button>"
        "<button id=\"ec-b64ue\">Base64URL Encode</button><button id=\"ec-b64ud\">Base64URL Decode</button>"
        "<button id=\"ec-urle\">URL Encode</button><button id=\"ec-urld\">URL Decode</button>"
        "<button id=\"ec-hex\">UTF-8 Hex</button>"
        "</div></div>"
        "<div class=\"panel\" style=\"flex:1\"><span class=\"label\">Output</span><textarea id=\"ec-out\" class=\"code\" rows=\"8\" style=\"flex:1\" readonly></textarea><div id=\"ec-err\" class=\"err\"></div></div>"
        "</div>";

    std::string js = "const INIT_JWT=\"" + escape_js_string(init_jwt) + "\";";
    js += R"JS(
const jwtIn=document.getElementById('sample-input');
const enc=new TextEncoder(),dec=new TextDecoder();
let curMode='jwt',lastExport='';
function b64uEnc(str){
  const bytes=enc.encode(str);let bin='';bytes.forEach(b=>bin+=String.fromCharCode(b));
  return btoa(bin).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'');
}
function b64uDec(str){
  let s=str.trim().replace(/-/g,'+').replace(/_/g,'/');
  while(s.length%4)s+='=';
  const bin=atob(s);return dec.decode(Uint8Array.from(bin,c=>c.charCodeAt(0)));
}
const DEMO_JWT=b64uEnc('{"alg":"HS256","typ":"JWT"}')+'.'+b64uEnc('{"sub":"demo-user","name":"Ada Lovelace","role":"analyst","iat":1735689600,"exp":1893456000}')+'.demo-unsigned-signature';
if(!jwtIn.value.trim())jwtIn.value=DEMO_JWT;
function fmtSpan(sec){
  const a=Math.abs(Math.round(sec));
  const d=Math.floor(a/86400),h=Math.floor((a%86400)/3600),m=Math.floor((a%3600)/60);
  if(d>0)return d+'d '+h+'h';if(h>0)return h+'h '+m+'m';return m+'m';
}
function decodeJwt(){
  const raw=jwtIn.value.trim(),st=document.getElementById('jwt-status'),hEl=document.getElementById('jwt-hdr'),pEl=document.getElementById('jwt-pay'),clEl=document.getElementById('jwt-claims');
  clEl.textContent='';hEl.textContent='';pEl.textContent='';
  const parts=raw.split('.');
  if(parts.length!==3){st.className='err';st.textContent='Expected 3 dot-separated JWT segments.';return;}
  try{
    const hdr=JSON.parse(b64uDec(parts[0])),pay=JSON.parse(b64uDec(parts[1]));
    hEl.textContent=JSON.stringify(hdr,null,2);
    pEl.textContent=JSON.stringify(pay,null,2);
    lastExport=pEl.textContent;
    const now=Date.now()/1000;
    if(typeof pay.nbf==='number'&&pay.nbf>now){st.className='warn';st.textContent='Not yet valid (starts in '+fmtSpan(pay.nbf-now)+')';}
    else if(typeof pay.exp==='number'&&pay.exp<now){st.className='err';st.textContent='Expired '+fmtSpan(now-pay.exp)+' ago (signature unverified)';}
    else if(typeof pay.exp==='number'){st.className='ok';st.textContent='Expires in '+fmtSpan(pay.exp-now)+' (signature unverified)';}
    else{st.className='muted';st.textContent='Decoded offline (no exp claim; signature unverified)';}
    [['alg',hdr.alg],['typ',hdr.typ],['iss',pay.iss],['sub',pay.sub],['aud',pay.aud],
     ['iat',typeof pay.iat==='number'?new Date(pay.iat*1000).toISOString():undefined],
     ['exp',typeof pay.exp==='number'?new Date(pay.exp*1000).toISOString():undefined]].forEach(([k,v])=>{
      if(v===undefined)return;
      const r=document.createElement('div');r.className='kv-row';
      const s=document.createElement('span');s.className='muted';s.textContent=k;
      const b=document.createElement('b');b.textContent=typeof v==='object'?JSON.stringify(v):String(v);
      r.appendChild(s);r.appendChild(b);clEl.appendChild(r);
    });
  }catch(e){st.className='err';st.textContent='Decode failed: '+e.message;}
}
async function runHashes(){
  const txt=document.getElementById('hs-in').value,cmp=document.getElementById('hs-cmp').value.trim().toLowerCase();
  const resEl=document.getElementById('hs-results'),mEl=document.getElementById('hs-match'),errEl=document.getElementById('hs-err');
  errEl.textContent='';mEl.textContent='';resEl.textContent='';
  if(!window.crypto||!crypto.subtle){errEl.textContent='SubtleCrypto is unavailable in this WebView context.';return;}
  const bytes=enc.encode(txt);
  const algos=[['SHA-256',''],['SHA-384',''],['SHA-512',''],['SHA-1','legacy']];
  let matched=false;
  for(const [alg,note] of algos){
    const buf=await crypto.subtle.digest(alg,bytes);
    const arr=new Uint8Array(buf);
    const hex=Array.from(arr).map(b=>b.toString(16).padStart(2,'0')).join('');
    if(alg==='SHA-256')lastExport=hex;
    if(cmp&&cmp===hex)matched=true;
    const row=document.createElement('div');row.style.marginBottom='8px';
    const top=document.createElement('div');top.className='row-between';
    const lbl=document.createElement('span');lbl.className='label';lbl.textContent=alg+(note?' ('+note+')':'')+' — '+bytes.length+' bytes input';
    const btn=document.createElement('button');btn.textContent='Copy';btn.addEventListener('click',()=>window.__yaverCopy(hex,'Copied '+alg));
    top.appendChild(lbl);top.appendChild(btn);
    const val=document.createElement('div');val.className='hash-out';val.textContent=hex;
    row.appendChild(top);row.appendChild(val);resEl.appendChild(row);
  }
  if(cmp){mEl.className=matched?'match-ok':'match-bad';mEl.textContent=matched?'Match':'Mismatch';}
}
const ecIn=document.getElementById('ec-in'),ecOut=document.getElementById('ec-out'),ecErr=document.getElementById('ec-err');
function runEc(fn){ecErr.textContent='';try{ecOut.value=fn(ecIn.value);lastExport=ecOut.value;}catch(e){ecErr.textContent=e.message;}}
document.getElementById('ec-b64e').addEventListener('click',()=>runEc(s=>{const b=enc.encode(s);let bin='';b.forEach(x=>bin+=String.fromCharCode(x));return btoa(bin);}));
document.getElementById('ec-b64d').addEventListener('click',()=>runEc(s=>{const bin=atob(s.trim());return dec.decode(Uint8Array.from(bin,c=>c.charCodeAt(0)));}));
document.getElementById('ec-b64ue').addEventListener('click',()=>runEc(b64uEnc));
document.getElementById('ec-b64ud').addEventListener('click',()=>runEc(b64uDec));
document.getElementById('ec-urle').addEventListener('click',()=>runEc(encodeURIComponent));
document.getElementById('ec-urld').addEventListener('click',()=>runEc(decodeURIComponent));
document.getElementById('ec-hex').addEventListener('click',()=>runEc(s=>Array.from(enc.encode(s)).map(b=>b.toString(16).padStart(2,'0')).join(' ')));
function setMode(m){
  if(!['jwt','hash','encode'].includes(m))return;
  curMode=m;
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===m));
  document.getElementById('pane-jwt').hidden=(m!=='jwt');
  document.getElementById('pane-hash').hidden=(m!=='hash');
  document.getElementById('pane-encode').hidden=(m!=='encode');
  if(m==='jwt')decodeJwt();else if(m==='hash')runHashes();
}
document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
jwtIn.addEventListener('input',decodeJwt);
document.getElementById('hs-in').addEventListener('input',runHashes);
document.getElementById('hs-cmp').addEventListener('input',runHashes);
window.__yaverSetMode=setMode;
window.__yaverRun=()=>{if(curMode==='jwt')decodeJwt();else if(curMode==='hash')runHashes();};
window.__yaverExport=()=>window.__yaverCopy(lastExport,'Copied');
window.__yaverReset=()=>{jwtIn.value=INIT_JWT||DEMO_JWT;document.getElementById('hs-cmp').value='';setMode('jwt');};
decodeJwt();
)JS";

    return build_tool_shell("jwt-hash-inspector", "JWT & Hash Inspector", body, css, js);
}

std::string extract_diagram_from_prompt(std::string_view prompt, std::string_view sample) {
    if (!sample.empty() && sample.find("->") != std::string_view::npos) {
        return std::string(trim_ws(sample));
    }
    if (prompt.find("->") != std::string_view::npos) {
        std::string out;
        std::istringstream iss{std::string(prompt)};
        std::string line;
        while (std::getline(iss, line)) {
            if (line.find("->") != std::string::npos) {
                if (!out.empty()) out += "\n";
                out += std::string(trim_ws(line));
            }
        }
        if (!out.empty()) return out;
    }
    return "Client -> Gateway: HTTPS\nGateway -> Auth: JWT\nGateway -> Cache\nAuth -> PrimaryDB\nCache -> ReadReplica";
}

std::string render_diagram_studio(std::string_view prompt, std::string_view sample) {
    const std::string init_dsl = extract_diagram_from_prompt(prompt, sample);

    const std::string css = R"CSS(
.dg-stage{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);flex:1;min-height:280px;position:relative;overflow:hidden;cursor:grab}
.dg-stage.dragging{cursor:grabbing}
.dg-svg{width:100%;height:100%;display:block}
)CSS";

    std::string body =
        "<div class=\"row-between\">"
        "<div class=\"row\">"
        "<button id=\"dg-lr\" class=\"active\">LR</button>"
        "<button id=\"dg-tb\">TB</button>"
        "<span class=\"divider\"></span>"
        "<button data-preset=\"micro\">Microservices</button>"
        "<button data-preset=\"ci\">CI Pipeline</button>"
        "<button data-preset=\"state\">State Machine</button>"
        "</div>"
        "<div class=\"row\">"
        "<button id=\"dg-zout\">-</button>"
        "<button id=\"dg-fit\">Fit</button>"
        "<button id=\"dg-zin\">+</button>"
        "<button id=\"dg-copy\" class=\"primary\">Copy SVG</button>"
        "</div></div>"
        "<div class=\"split\" style=\"grid-template-columns:280px 1fr\">"
        "<div class=\"panel\"><span class=\"label\">Arrow DSL (A -&gt; B: label)</span>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"12\" style=\"flex:1\" spellcheck=\"false\">" + escape_html(init_dsl) + "</textarea>"
        "<div class=\"muted\" style=\"font-size:11.5px\">Shapes: [Box], (Round), {Decision}. Separate edges with newline or semicolon.</div>"
        "<div class=\"metrics\"><span>Nodes <b id=\"dg-nc\">0</b></span><span>Edges <b id=\"dg-ec\">0</b></span><span>Layers <b id=\"dg-lc\">0</b></span></div>"
        "</div>"
        "<div class=\"dg-stage\" id=\"dg-stage\"><svg id=\"dg-svg\" class=\"dg-svg\"></svg></div>"
        "</div>";

    std::string js = "const DEF_DSL=\"" + escape_js_string(init_dsl) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),svg=document.getElementById('dg-svg'),stage=document.getElementById('dg-stage');
let dir='LR',vb={x:-20,y:-20,w:640,h:360},dragging=false,dragStart={x:0,y:0,vx:0,vy:0},autoBox={x:0,y:0,w:640,h:360};
const PRESETS={
  micro:'Client -> Gateway: HTTPS\nGateway -> Auth: JWT\nGateway -> Cache\nAuth -> PrimaryDB\nCache -> ReadReplica',
  ci:'Commit -> Lint\nCommit -> Build\nLint -> Gate\nBuild -> UnitTests\nUnitTests -> Gate\nGate -> {Deploy?}\n{Deploy?} -> Prod: yes',
  state:'(Idle) -> (Running): start\n(Running) -> (Paused): pause\n(Paused) -> (Running): resume\n(Running) -> (Done): finish\n(Running) -> (Idle): reset'
};
function svgEl(tag,attrs){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));return n;}
function parseNodeToken(tok){
  let s=tok.trim(),shape='box';
  if(s.startsWith('{')&&s.endsWith('}')&&s.length>2){shape='diamond';s=s.slice(1,-1).trim();}
  else if(s.startsWith('(')&&s.endsWith(')')&&s.length>2){shape='round';s=s.slice(1,-1).trim();}
  else if(s.startsWith('[')&&s.endsWith(']')&&s.length>2){shape='box';s=s.slice(1,-1).trim();}
  return{id:s,label:s,shape};
}
function parseDsl(text){
  const nodes=new Map(),edges=[];
  const ensure=tok=>{
    const info=parseNodeToken(tok);if(!info.id)return null;
    if(!nodes.has(info.id))nodes.set(info.id,info);
    else if(info.shape!=='box')nodes.get(info.id).shape=info.shape;
    return info.id;
  };
  text.split(/[\n;]+/).forEach(raw=>{
    const line=raw.trim();if(!line||line.startsWith('#'))return;
    let label='';const ci=line.lastIndexOf(':');
    let path=line;
    if(ci>0&&!line.slice(ci).includes('->')){label=line.slice(ci+1).trim();path=line.slice(0,ci).trim();}
    const chain=path.split(/\s*->\s*/).filter(Boolean);
    if(chain.length===1){ensure(chain[0]);return;}
    for(let i=0;i+1<chain.length;i++){
      const u=ensure(chain[i]),v=ensure(chain[i+1]);
      if(u&&v)edges.push({from:u,to:v,label:i===chain.length-2?label:''});
    }
  });
  return{nodes,edges};
}
function layout(nodes,edges){
  const ids=Array.from(nodes.keys());
  const adj=new Map(ids.map(id=>[id,[]]));
  const pred=new Map(ids.map(id=>[id,[]]));
  edges.forEach(e=>{if(e.from!==e.to){adj.get(e.from).push(e.to);pred.get(e.to).push(e.from);}});
  // Break cycles via DFS color stack so layering always terminates cleanly.
  const state=new Map(),dagAdj=new Map(ids.map(id=>[id,[]]));
  function dfs(u){
    state.set(u,1);
    for(const v of adj.get(u)){
      const st=state.get(v)||0;
      if(st===1)continue; // back-edge ignored for ranking
      dagAdj.get(u).push(v);
      if(st===0)dfs(v);
    }
    state.set(u,2);
  }
  ids.forEach(id=>{if(!state.get(id))dfs(id);});
  const rank=new Map(ids.map(id=>[id,0]));
  for(let iter=0;iter<ids.length;iter++){
    let changed=false;
    for(const u of ids){for(const v of dagAdj.get(u)){if(rank.get(v)<rank.get(u)+1){rank.set(v,rank.get(u)+1);changed=true;}}}
    if(!changed)break;
  }
  let maxR=0;rank.forEach(r=>{if(r>maxR)maxR=r;});
  const layers=Array.from({length:maxR+1},()=>[]);
  ids.forEach(id=>layers[rank.get(id)].push(id));
  // 2-pass barycenter sweep to reduce crossings.
  for(let pass=0;pass<2;pass++){
    for(let l=1;l<=maxR;l++){
      const pos=new Map(layers[l-1].map((id,i)=>[id,i]));
      layers[l].sort((a,b)=>{
        const pa=pred.get(a).filter(x=>pos.has(x)).map(x=>pos.get(x));
        const pb=pred.get(b).filter(x=>pos.has(x)).map(x=>pos.get(x));
        const ma=pa.length?pa.reduce((x,y)=>x+y,0)/pa.length:999;
        const mb=pb.length?pb.reduce((x,y)=>x+y,0)/pb.length:999;
        return ma-mb;
      });
    }
  }
  const nw=136,nh=44,gx=76,gy=56,coords=new Map();
  let maxCross=1;layers.forEach(ly=>{if(ly.length>maxCross)maxCross=ly.length;});
  layers.forEach((ly,l)=>{
    const span=ly.length;
    ly.forEach((id,i)=>{
      const offset=(maxCross-span)/2;
      if(dir==='LR')coords.set(id,{x:l*(nw+gx),y:(i+offset)*(nh+gy),w:nw,h:nh});
      else coords.set(id,{x:(i+offset)*(nw+gx*0.6),y:l*(nh+gy),w:nw,h:nh});
    });
  });
  return{coords,layerCount:layers.length};
}
function applyVb(){svg.setAttribute('viewBox',vb.x.toFixed(1)+' '+vb.y.toFixed(1)+' '+vb.w.toFixed(1)+' '+vb.h.toFixed(1));}
function render(refit){
  const {nodes,edges}=parseDsl(inp.value);
  const {coords,layerCount}=layout(nodes,edges);
  document.getElementById('dg-nc').textContent=String(nodes.size);
  document.getElementById('dg-ec').textContent=String(edges.length);
  document.getElementById('dg-lc').textContent=String(layerCount);
  svg.textContent='';
  const dark=document.documentElement.dataset.theme==='dark';
  const stroke=dark?'#5B8DEF':'#0F52BA',ink=dark?'#E9EDF5':'#16181D',surf=dark?'#212631':'#FFFFFF',bdr=dark?'#3B4457':'#CBD2DF',edgeC=dark?'#8B95A8':'#647084';
  const defs=svgEl('defs',{});
  const mk=svgEl('marker',{id:'arrow',viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:6,markerHeight:6,orient:'auto-start-reverse'});
  mk.appendChild(svgEl('path',{d:'M 0 1 L 10 5 L 0 9 z',fill:edgeC}));defs.appendChild(mk);svg.appendChild(defs);
  edges.forEach(e=>{
    const a=coords.get(e.from),b=coords.get(e.to);if(!a||!b)return;
    let d,lx,ly;
    if(dir==='LR'){
      const x1=a.x+a.w,y1=a.y+a.h/2,x2=b.x,y2=b.y+b.h/2,dx=Math.max(28,Math.abs(x2-x1)*0.45);
      d=x2<x1?('M'+x1+','+y1+' C'+(x1+44)+','+(y1-58)+' '+(x2-44)+','+(y2-58)+' '+x2+','+y2):
              ('M'+x1+','+y1+' C'+(x1+dx)+','+y1+' '+(x2-dx)+','+y2+' '+x2+','+y2);
      lx=(x1+x2)/2;ly=(y1+y2)/2-(x2<x1?36:6);
    }else{
      const x1=a.x+a.w/2,y1=a.y+a.h,x2=b.x+b.w/2,y2=b.y,dy=Math.max(24,Math.abs(y2-y1)*0.45);
      d='M'+x1+','+y1+' C'+x1+','+(y1+dy)+' '+x2+','+(y2-dy)+' '+x2+','+y2;
      lx=(x1+x2)/2;ly=(y1+y2)/2;
    }
    svg.appendChild(svgEl('path',{d,fill:'none',stroke:edgeC,'stroke-width':1.5,'marker-end':'url(#arrow)'}));
    if(e.label){
      const tw=e.label.length*6.5+10;
      svg.appendChild(svgEl('rect',{x:lx-tw/2,y:ly-9,width:tw,height:16,rx:3,fill:dark?'#181B22':'#F6F7F9'}));
      const t=svgEl('text',{x:lx,y:ly+3,'text-anchor':'middle',fill:edgeC,'font-size':10.5,'font-family':'sans-serif'});
      t.textContent=e.label;svg.appendChild(t);
    }
  });
  let minX=0,minY=0,maxX=240,maxY=120;
  if(coords.size){minX=1e9;minY=1e9;maxX=-1e9;maxY=-1e9;}
  nodes.forEach((n,id)=>{
    const c=coords.get(id);
    minX=Math.min(minX,c.x);minY=Math.min(minY,c.y);maxX=Math.max(maxX,c.x+c.w);maxY=Math.max(maxY,c.y+c.h);
    if(n.shape==='diamond'){
      const cx=c.x+c.w/2,cy=c.y+c.h/2;
      svg.appendChild(svgEl('polygon',{points:cx+','+(c.y-4)+' '+(c.x+c.w+4)+','+cy+' '+cx+','+(c.y+c.h+4)+' '+(c.x-4)+','+cy,fill:surf,stroke:stroke,'stroke-width':1.6}));
    }else{
      svg.appendChild(svgEl('rect',{x:c.x,y:c.y,width:c.w,height:c.h,rx:n.shape==='round'?22:6,fill:surf,stroke:bdr,'stroke-width':1.4}));
    }
    const tx=svgEl('text',{x:c.x+c.w/2,y:c.y+c.h/2+4,'text-anchor':'middle',fill:ink,'font-size':12,'font-weight':500,'font-family':'sans-serif'});
    tx.textContent=n.label.slice(0,20);svg.appendChild(tx);
  });
  autoBox={x:minX-28,y:minY-28,w:Math.max(200,maxX-minX+56),h:Math.max(140,maxY-minY+56)};
  if(refit){vb={...autoBox};applyVb();}
}
function getSvgText(){
  const clone=svg.cloneNode(true);
  clone.setAttribute('xmlns','http://www.w3.org/2000/svg');
  return new XMLSerializer().serializeToString(clone);
}
function setOrientation(o){
  dir=(o==='TB'||o==='tb'||o==='vertical')?'TB':'LR';
  document.getElementById('dg-lr').classList.toggle('active',dir==='LR');
  document.getElementById('dg-tb').classList.toggle('active',dir==='TB');
  render(true);
}
stage.addEventListener('pointerdown',e=>{dragging=true;stage.classList.add('dragging');dragStart={x:e.clientX,y:e.clientY,vx:vb.x,vy:vb.y};stage.setPointerCapture(e.pointerId);});
stage.addEventListener('pointermove',e=>{
  if(!dragging)return;const r=stage.getBoundingClientRect();
  vb.x=dragStart.vx-(e.clientX-dragStart.x)*(vb.w/Math.max(1,r.width));
  vb.y=dragStart.vy-(e.clientY-dragStart.y)*(vb.h/Math.max(1,r.height));
  applyVb();
});
stage.addEventListener('pointerup',()=>{dragging=false;stage.classList.remove('dragging');});
stage.addEventListener('wheel',e=>{
  e.preventDefault();const f=e.deltaY>0?1.12:0.89;
  const cx=vb.x+vb.w/2,cy=vb.y+vb.h/2;vb.w*=f;vb.h*=f;vb.x=cx-vb.w/2;vb.y=cy-vb.h/2;applyVb();
},{passive:false});
document.getElementById('dg-lr').addEventListener('click',()=>setOrientation('LR'));
document.getElementById('dg-tb').addEventListener('click',()=>setOrientation('TB'));
document.getElementById('dg-zin').addEventListener('click',()=>{vb.x+=vb.w*0.1;vb.y+=vb.h*0.1;vb.w*=0.8;vb.h*=0.8;applyVb();});
document.getElementById('dg-zout').addEventListener('click',()=>{vb.x-=vb.w*0.125;vb.y-=vb.h*0.125;vb.w*=1.25;vb.h*=1.25;applyVb();});
document.getElementById('dg-fit').addEventListener('click',()=>{vb={...autoBox};applyVb();});
document.getElementById('dg-copy').addEventListener('click',()=>window.__yaverCopy(getSvgText(),'Copied SVG'));
document.querySelectorAll('[data-preset]').forEach(b=>b.addEventListener('click',()=>{inp.value=PRESETS[b.dataset.preset];render(true);}));
inp.addEventListener('input',()=>render(true));
const prevSetTheme=window.__yaverSetTheme;
window.__yaverSetTheme=function(m){const r=prevSetTheme(m);render(false);return r;};
window.__yaverSetOrientation=setOrientation;
window.__yaverRun=()=>render(true);
window.__yaverExport=()=>window.__yaverCopy(getSvgText(),'Copied SVG');
window.__yaverReset=()=>{inp.value=DEF_DSL;setOrientation('LR');};
render(true);
)JS";

    return build_tool_shell("diagram-studio", "Diagram Studio", body, css, js);
}

std::string render_report_document(std::string_view title,
                                   std::string_view markdown_or_sections,
                                   std::string_view subtitle) {
    std::string safe_md(markdown_or_sections.substr(0, std::min(markdown_or_sections.size(), kMaxReportBytes)));
    const std::string sub_low = to_lower_ascii(trim_ws(subtitle));
    const bool hide_sub = sub_low.empty() || sub_low == "offline interactive viewer" ||
                          sub_low == "yaver interactive view";
    const std::string esc_sub = hide_sub ? "" : escape_html(subtitle);

    const std::string css = R"CSS(
.rpt-layout{display:grid;grid-template-columns:200px 1fr;gap:12px;flex:1;min-height:0;align-items:start;align-content:start}
.rpt-main{display:flex;flex-direction:column;gap:8px;min-width:0}
.rpt-tools{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.rpt-search-wrap{display:flex;align-items:center;gap:6px;flex:1;min-width:140px;max-width:340px}
.rpt-search-wrap input{flex:1;min-width:0;padding:4px 8px;font-size:12.5px}
.rpt-hits{font-size:12px;color:var(--muted);white-space:nowrap;display:none}
.rpt-hits.show{display:inline}
.rpt-hits b{color:var(--ink);font-variant-numeric:tabular-nums}
.toc-box{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:8px 10px;align-self:start;min-width:0}
.toc-box summary{list-style:none;cursor:pointer;display:flex;align-items:center;justify-content:space-between;font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--ink);padding:2px 0}
.toc-box summary::-webkit-details-marker{display:none}
.toc-box summary::after{content:"\25BE";font-size:12px;color:var(--muted);transition:transform .15s}
.toc-box:not([open]) summary::after{transform:rotate(-90deg)}
.toc-box[open] summary{padding-bottom:6px;margin-bottom:4px;border-bottom:1px solid var(--border)}
.toc{display:flex;flex-direction:column;gap:2px}
.toc a{display:block;color:var(--muted);text-decoration:none;font-size:12.5px;padding:4px 8px;border-left:2px solid transparent;border-radius:0 4px 4px 0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.toc a:hover{background:var(--surface2);color:var(--ink)}
.toc a.active{color:var(--ink);font-weight:600;border-left-color:var(--accent);background:var(--accent-soft)}
.toc a.lvl-2{padding-left:10px}
.toc a.lvl-3{padding-left:18px;font-size:11.5px}
.rpt-body{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:18px 22px;overflow:auto;line-height:1.62;min-width:0}
.rpt-doc-title{font-family:var(--display);font-size:21px;font-weight:700;letter-spacing:-.02em;margin:0 0 12px;padding-bottom:8px;border-bottom:1px solid var(--border);line-height:1.25}
.rpt-sub{color:var(--muted);font-size:12.5px;margin:-4px 0 12px}
.rpt-body h1{font-family:var(--display);font-size:20px;font-weight:700;letter-spacing:-.02em;margin:16px 0 8px}
.rpt-body h2{font-family:var(--display);font-size:17px;font-weight:700;letter-spacing:-.015em;margin:16px 0 6px}
.rpt-body h2:first-child{margin-top:0}
.rpt-body h3{font-family:var(--display);font-size:14.5px;font-weight:600;margin:12px 0 4px}
.rpt-body h4{font-size:13px;font-weight:600;margin:10px 0 4px}
.rpt-body p{margin:6px 0}
.rpt-body ul,.rpt-body ol{margin:6px 0;padding-left:20px}
.rpt-body code{font-family:var(--mono);background:var(--surface2);padding:1px 4px;border-radius:3px;font-size:.9em}
.rpt-body pre code{background:transparent;padding:0;border-radius:0;font-size:12px}
.rpt-body blockquote{margin:8px 0;padding:4px 12px;border-left:3px solid var(--accent);color:var(--muted)}
.rpt-body a{color:var(--accent)}
.rpt-body table{width:100%;border-collapse:collapse;margin:10px 0;font-size:12px}
.rpt-body th,.rpt-body td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.rpt-body th{background:var(--surface2);font-weight:600}
.code-blk{margin:10px 0;border:1px solid var(--border);border-radius:var(--radius);overflow:hidden;background:var(--bg);max-width:100%}
.code-hd{display:flex;justify-content:space-between;align-items:center;padding:4px 8px;background:var(--surface2);border-bottom:1px solid var(--border);font-size:11.5px;font-weight:600;color:var(--ink);font-family:var(--sans)}
.code-blk pre{margin:0;padding:10px 12px;overflow-x:auto;max-width:100%;font-family:var(--mono);font-size:12px;line-height:1.5;white-space:pre-wrap;word-break:break-word}
.diff-add{background:var(--ok-soft);color:var(--ok);display:block;padding:0 4px}
.diff-del{background:var(--bad-soft);color:var(--bad);display:block;padding:0 4px}
mark.hit{background:var(--warn-soft);color:var(--ink);border-bottom:2px solid var(--warn);border-radius:2px;padding:0 1px}
@media (max-width:680px){
  .rpt-layout{grid-template-columns:1fr;flex:0 0 auto;gap:8px}
  .rpt-search-wrap{max-width:none}
  .rpt-body{padding:14px}
  .rpt-doc-title{font-size:18px;margin-bottom:10px}
  .rpt-body h2{font-size:15.5px}
}
@media print{.toc-box,.no-print{display:none!important}.rpt-layout{grid-template-columns:1fr}.rpt-body{border:none;padding:0}}
)CSS";

    const std::string esc_doc_title = escape_html(title.empty() ? "YAVER Report" : title);
    std::string body =
        "<div class=\"rpt-layout\">"
        "<details class=\"toc-box\" id=\"rpt-toc-box\" open><summary id=\"rpt-toc-sum\">Contents</summary>"
        "<nav class=\"toc\" id=\"rpt-toc\" aria-label=\"Table of contents\"></nav></details>"
        "<div class=\"rpt-main\">"
        "<div class=\"rpt-tools no-print\">"
        "<div class=\"rpt-search-wrap\">"
        "<input id=\"rpt-search\" data-filter placeholder=\"Filter sections...\">"
        "<span id=\"rpt-hits-wrap\" class=\"rpt-hits\"><b id=\"rpt-hits\">0</b> hits</span>"
        "</div>"
        "<div class=\"row\">"
        "<button id=\"rpt-print\">Print</button>"
        "<button id=\"rpt-export\">Export</button>"
        "</div></div>"
        "<article class=\"rpt-body\" id=\"rpt-article\">"
        "<h1 class=\"rpt-doc-title\">" + esc_doc_title + "</h1>";
    if (!esc_sub.empty()) {
        body += "<p class=\"rpt-sub\">" + esc_sub + "</p>";
    }
    body += "<div id=\"rpt-content\"></div></article></div></div>";

    std::string js = "const RPT_MD=\"" + escape_js_string(safe_md) + "\";const RPT_TITLE=\"" +
                     escape_js_string(title.empty() ? "YAVER Report" : title) + "\";";
    js += R"JS(
const tocEl=document.getElementById('rpt-toc'),tocBox=document.getElementById('rpt-toc-box'),tocSum=document.getElementById('rpt-toc-sum');
const contentEl=document.getElementById('rpt-content');
const searchEl=document.getElementById('rpt-search'),hitsEl=document.getElementById('rpt-hits'),hitsWrap=document.getElementById('rpt-hits-wrap');
if(tocBox&&window.innerWidth<=680)tocBox.removeAttribute('open');
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function safeHref(u){return /^(https?:|mailto:|#)/i.test(u.trim())?esc(u.trim()):'#';}
function inline(s){
  s=esc(s);
  s=s.replace(/`([^`]+)`/g,'<code>$1</code>');
  s=s.replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/\*([^*]+)\*/g,'<em>$1</em>');
  s=s.replace(/\[([^\]]+)\]\(([^)]+)\)/g,(_,t,u)=>'<a href="'+safeHref(u)+'" rel="noopener">'+t+'</a>');
  return s;
}
function setActiveToc(hid){
  tocEl.querySelectorAll('a').forEach(a=>a.classList.toggle('active',a.getAttribute('href')==='#'+hid));
}
function render(){
  contentEl.textContent='';tocEl.textContent='';
  const lines=RPT_MD.replace(/\r/g,'').split('\n');
  let i=0,secIdx=0,codeBlocks=[];
  while(i<lines.length){
    const ln=lines[i];
    if(ln.startsWith('```')){
      const lang=ln.slice(3).trim()||'text';i++;
      const buf=[];while(i<lines.length&&!lines[i].startsWith('```')){buf.push(lines[i]);i++;}
      if(i<lines.length)i++;
      const codeTxt=buf.join('\n');codeBlocks.push(codeTxt);
      const wrap=document.createElement('div');wrap.className='code-blk';
      const hd=document.createElement('div');hd.className='code-hd';
      const lb=document.createElement('span');lb.textContent=lang;
      const cb=document.createElement('button');cb.textContent='Copy';
      cb.addEventListener('click',()=>window.__yaverCopy(codeTxt,'Copied code'));
      hd.appendChild(lb);hd.appendChild(cb);
      const pre=document.createElement('pre');const code=document.createElement('code');
      if(lang==='diff'){
        buf.forEach(dl=>{
          const sp=document.createElement('span');
          if(dl.startsWith('+'))sp.className='diff-add';
          else if(dl.startsWith('-'))sp.className='diff-del';
          sp.textContent=dl+'\n';code.appendChild(sp);
        });
      }else{code.textContent=codeTxt;}
      pre.appendChild(code);wrap.appendChild(hd);wrap.appendChild(pre);contentEl.appendChild(wrap);
      continue;
    }
    const h=/^(#{1,4})\s+(.*)$/.exec(ln);
    if(h){
      secIdx++;const lvl=h[1].length,hid='sec-'+secIdx;
      const el=document.createElement('h'+lvl);el.id=hid;el.innerHTML=inline(h[2]);contentEl.appendChild(el);
      const a=document.createElement('a');a.href='#'+hid;a.textContent=h[2];a.className='lvl-'+lvl+(secIdx===1?' active':'');
      a.addEventListener('click',()=>setActiveToc(hid));
      tocEl.appendChild(a);
      i++;continue;
    }
    if(ln.includes('|')&&i+1<lines.length&&/^[\s|:-]+$/.test(lines[i+1])&&lines[i+1].includes('-')){
      const splitRow=r=>r.replace(/^\||\|$/g,'').split('|').map(c=>c.trim());
      const tbl=document.createElement('table'),thd=document.createElement('thead'),tbd=document.createElement('tbody');
      const hr=document.createElement('tr');splitRow(ln).forEach(c=>{const th=document.createElement('th');th.innerHTML=inline(c);hr.appendChild(th);});
      thd.appendChild(hr);i+=2;
      while(i<lines.length&&lines[i].includes('|')&&lines[i].trim()){
        const tr=document.createElement('tr');splitRow(lines[i]).forEach(c=>{const td=document.createElement('td');td.innerHTML=inline(c);tr.appendChild(td);});
        tbd.appendChild(tr);i++;
      }
      tbl.appendChild(thd);tbl.appendChild(tbd);contentEl.appendChild(tbl);continue;
    }
    if(ln.startsWith('> ')){
      const bq=document.createElement('blockquote');bq.innerHTML=inline(ln.slice(2));contentEl.appendChild(bq);i++;continue;
    }
    if(/^[-*]\s+/.test(ln)){
      const ul=document.createElement('ul');
      while(i<lines.length&&/^[-*]\s+/.test(lines[i])){const li=document.createElement('li');li.innerHTML=inline(lines[i].replace(/^[-*]\s+/,''));ul.appendChild(li);i++;}
      contentEl.appendChild(ul);continue;
    }
    if(/^\d+\.\s+/.test(ln)){
      const ol=document.createElement('ol');
      while(i<lines.length&&/^\d+\.\s+/.test(lines[i])){const li=document.createElement('li');li.innerHTML=inline(lines[i].replace(/^\d+\.\s+/,''));ol.appendChild(li);i++;}
      contentEl.appendChild(ol);continue;
    }
    if(/^---+$/.test(ln.trim())){contentEl.appendChild(document.createElement('hr'));i++;continue;}
    if(ln.trim()){const p=document.createElement('p');p.innerHTML=inline(ln);contentEl.appendChild(p);}
    i++;
  }
  if(tocSum)tocSum.textContent='Contents ('+secIdx+')';
  applySearch();
}
function clearMarks(){
  contentEl.querySelectorAll('mark.hit').forEach(m=>{const p=m.parentNode;p.replaceChild(document.createTextNode(m.textContent),m);p.normalize();});
}
function applySearch(){
  clearMarks();
  const q=searchEl.value.trim().toLowerCase();
  if(!q){hitsEl.textContent='0';if(hitsWrap)hitsWrap.classList.remove('show');return;}
  let hits=0;
  const walker=document.createTreeWalker(contentEl,NodeFilter.SHOW_TEXT);
  const nodes=[];let n;while((n=walker.nextNode()))nodes.push(n);
  nodes.forEach(tn=>{
    const txt=tn.nodeValue,lo=txt.toLowerCase();
    if(!lo.includes(q))return;
    const frag=document.createDocumentFragment();let pos=0,idx;
    while((idx=lo.indexOf(q,pos))>=0){
      if(idx>pos)frag.appendChild(document.createTextNode(txt.slice(pos,idx)));
      const mk=document.createElement('mark');mk.className='hit';mk.textContent=txt.slice(idx,idx+q.length);
      frag.appendChild(mk);hits++;pos=idx+q.length;
    }
    if(pos<txt.length)frag.appendChild(document.createTextNode(txt.slice(pos)));
    tn.parentNode.replaceChild(frag,tn);
  });
  hitsEl.textContent=String(hits);
  if(hitsWrap)hitsWrap.classList.add('show');
}
function exportStandalone(){
  const html='<!doctype html><html><head><meta charset="utf-8"><title>'+esc(RPT_TITLE)+'</title></head><body>'+document.getElementById('rpt-article').innerHTML+'</body></html>';
  window.__yaverCopy(html,'Copied HTML');
}
searchEl.addEventListener('input',applySearch);
document.getElementById('rpt-print').addEventListener('click',()=>window.print());
document.getElementById('rpt-export').addEventListener('click',exportStandalone);
window.__yaverRun=applySearch;
window.__yaverExport=exportStandalone;
window.__yaverReset=()=>{searchEl.value='';applySearch();};
render();
)JS";

    return build_tool_shell("rich-report-viewer", title.empty() ? "Structured Report Viewer" : title, body, css, js);
}

std::string render_rich_report_viewer_sample(std::string_view sample) {
    const std::string md = sample.empty()
        ? "# Verification Summary\n\nAll popup components operate **100% offline** inside an ephemeral WebKitGTK context.\n\n## Key Metrics\n\n| Metric | Value | Status |\n| --- | --- | --- |\n| Curated tools | 18 | Ready |\n| External requests | 0 | Blocked |\n| Warm startup | ~15 ms | Standby |\n\n## Security Diff\n\n```diff\n- default-src 'none'; script-src 'unsafe-inline';\n+ default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none';\n```\n\n## Usage Notes\n\n- Use the search box to highlight matching terms across headings, tables, and code blocks.\n- Press `Ctrl+Shift+C` to export clean standalone HTML."
        : std::string(sample);
    return render_report_document("Structured Report Viewer", md, "Offline interactive report with live search, TOC, and copyable blocks");
}

std::string render_scratchpad_fallback(std::string_view prompt, std::string_view sample) {
    const std::string init_text = sample.empty() ? std::string(prompt) : std::string(sample);
    const std::string body =
        "<div class=\"panel\" style=\"flex:1\">"
        "<div class=\"row-between\">"
        "<span class=\"label\">Ephemeral Scratchpad</span>"
        "<div class=\"metrics\">"
        "<span>Chars <b id=\"sp-c\">0</b></span>"
        "<span>Words <b id=\"sp-w\">0</b></span>"
        "<span>Lines <b id=\"sp-l\">0</b></span>"
        "</div></div>"
        "<textarea id=\"sample-input\" class=\"code\" rows=\"16\" style=\"flex:1\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea>"
        "</div>";
    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input');
function upd(){
  const v=inp.value;
  document.getElementById('sp-c').textContent=String(v.length);
  document.getElementById('sp-w').textContent=String((v.trim().match(/\S+/g)||[]).length);
  document.getElementById('sp-l').textContent=String(v?v.split('\n').length:0);
}
inp.addEventListener('input',upd);
window.__yaverRun=upd;
window.__yaverExport=()=>window.__yaverCopy(inp.value,'Copied scratchpad');
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;upd();};
upd();
)JS";
    return build_tool_shell("scratchpad-shell", "YAVER Scratchpad", body, "", js);
}

struct TemplateSpec {
    CuratedTemplateInfo info;
    std::vector<std::string> phrases;
    std::string (*render)(std::string_view prompt, std::string_view sample);
};

std::string wrap_cap(std::string_view, std::string_view s) { return render_capital_highlighter(s); }
std::string wrap_regex(std::string_view, std::string_view s) { return render_regex_lab(s); }
std::string wrap_json(std::string_view, std::string_view s) { return render_json_explorer(s); }
std::string wrap_diff(std::string_view, std::string_view s) { return render_text_diff(s); }
std::string wrap_color(std::string_view, std::string_view) { return render_color_oklch_lab(); }
std::string wrap_md(std::string_view, std::string_view s) { return render_markdown_preview(s); }
std::string wrap_csv(std::string_view, std::string_view s) { return render_csv_table_lab(s); }
std::string wrap_unit(std::string_view, std::string_view s) { return render_unit_base_converter(s); }
std::string wrap_timer(std::string_view, std::string_view) { return render_timer_pomodoro(); }
std::string wrap_plot(std::string_view, std::string_view s) { return render_svg_canvas_plotter(s); }
std::string wrap_kanban(std::string_view, std::string_view) { return render_kanban_scratchpad(); }
std::string wrap_cron(std::string_view, std::string_view s) { return render_cron_chmod_calc(s); }
std::string wrap_calc(std::string_view, std::string_view s) { return render_scientific_calc(s); }
std::string wrap_chart(std::string_view p, std::string_view s) { return render_data_chart_studio(p, s); }
std::string wrap_sql(std::string_view, std::string_view s) { return render_sql_table_lab(s); }
std::string wrap_jwt(std::string_view p, std::string_view s) { return render_jwt_hash_inspector(p, s); }
std::string wrap_diagram(std::string_view p, std::string_view s) { return render_diagram_studio(p, s); }
std::string wrap_report(std::string_view, std::string_view s) { return render_rich_report_viewer_sample(s); }

const std::vector<TemplateSpec>& get_specs() {
    static const std::vector<TemplateSpec> kSpecs = {
        {{"capital-highlighter", "Capital Letter Highlighter", "text",
          "Live uppercase letter highlighter with stats, accents, word filter, and case converters.",
          {"capital", "uppercase", "highlight", "highlighter", "letter", "letters", "caps", "case", "inspector"}, 880, 620},
         {"capital letter", "capital letters", "highlight capital", "uppercase letter", "uppercase letters", "only words with capitals", "letter highlighter"},
         wrap_cap},

        {{"regex-lab", "RegExp Lab", "dev",
          "Interactive JS RegExp tester with match highlighting, flags, capture groups, and replace preview.",
          {"regex", "regexp", "pattern", "capture", "match", "replace", "expression"}, 940, 660},
         {"regex tester", "regex lab", "regular expression", "capture group", "match highlighter"},
         wrap_regex},

        {{"json-explorer", "JSON Explorer", "data",
          "JSON formatter, minifier, validator with line/col error locator, and filterable tree viewer.",
          {"json", "formatter", "format", "minify", "minifier", "validator", "validate", "tree", "prettify"}, 900, 640},
         {"json formatter", "json viewer", "json explorer", "json validator", "pretty print json", "minify json"},
         wrap_json},

        {{"text-diff", "Text Diff Viewer", "text",
          "LCS line-by-line diff viewer with whitespace toggle, line numbers, and hunk counters.",
          {"diff", "compare", "comparison", "patch", "lcs", "changes", "side-by-side"}, 920, 680},
         {"text diff", "diff viewer", "compare text", "line by line diff", "lcs diff"},
         wrap_diff},

        {{"color-oklch-lab", "Color & OKLCH Lab", "design",
          "Hex/RGB/HSL/OKLCH color converter, WCAG AA/AAA contrast checker, and tint/shade ramp.",
          {"color", "colour", "hex", "rgb", "hsl", "oklch", "contrast", "wcag", "palette", "swatch", "tint", "shade"}, 880, 640},
         {"color converter", "color picker", "wcag contrast", "oklch", "contrast ratio", "tint shade"},
         wrap_color},

        {{"markdown-preview", "Markdown Preview", "writing",
          "Split-pane offline Markdown renderer with word count, reading time, and safe links.",
          {"markdown", "md", "preview", "editor", "split-pane", "reading"}, 940, 640},
         {"markdown preview", "markdown editor", "render markdown", "md preview"},
         wrap_md},

        {{"csv-table-lab", "CSV / TSV Table Lab", "data",
          "CSV/TSV parser into a sortable, filterable table with numeric min/max/mean stats.",
          {"csv", "tsv", "table", "spreadsheet", "sort", "filter", "column", "dataset"}, 940, 660},
         {"csv viewer", "csv table", "tsv viewer", "csv parser", "csv lab"},
         wrap_csv},

        {{"unit-base-converter", "Base, Encoding & Time Converter", "dev",
          "Base64/URL encoder-decoder, BigInt radix converter, and Unix epoch / ISO-8601 tool.",
          {"base64", "urlencode", "url", "encode", "decode", "hex", "binary", "octal", "decimal", "radix", "epoch", "unix", "timestamp", "iso"}, 880, 620},
         {"base64 encode", "base64 decode", "url encode", "unix epoch", "timestamp converter", "hex to dec", "base converter", "binary converter"},
         wrap_unit},

        {{"timer-pomodoro", "Timer & Pomodoro", "productivity",
          "Countdown timer, Pomodoro 25/5 cycle, and stopwatch with SVG ring, laps, and chime.",
          {"timer", "pomodoro", "countdown", "stopwatch", "lap", "alarm", "chime", "focus"}, 640, 620},
         {"pomodoro timer", "countdown timer", "focus timer", "stopwatch"},
         wrap_timer},

        {{"svg-canvas-plotter", "SVG Math Plotter", "math",
          "Safe math expression y=f(x) and CSV X,Y plotter in SVG with hover coordinates.",
          {"plot", "plotter", "graph", "svg", "curve", "sin", "cos", "function", "math", "xy"}, 900, 620},
         {"plot function", "math plotter", "svg plot", "graph plotter", "xy plot", "function plotter"},
         wrap_plot},

        {{"kanban-scratchpad", "Kanban Scratchpad", "productivity",
          "3-column Todo/Doing/Done task board with priority labels and Markdown export.",
          {"kanban", "board", "todo", "doing", "done", "task", "tasks", "cards", "checklist"}, 920, 620},
         {"kanban board", "task board", "todo board", "todo list"},
         wrap_kanban},

        {{"cron-chmod-calc", "Cron & chmod Calculator", "sysadmin",
          "5-field Linux cron explainer with next run preview and chmod rwx/octal matrix.",
          {"cron", "crontab", "chmod", "permissions", "octal", "symbolic", "rwx", "schedule", "linux"}, 840, 640},
         {"cron explainer", "cron expression", "crontab", "chmod calculator", "file permissions", "permission matrix"},
         wrap_cron},

        {{"scientific-calc", "Scientific & Programmer Calculator", "math",
          "Safe recursive-descent calculator with trig/log/factorial, BigInt bitwise mode, history tape, and unit converter.",
          {"calculator", "calc", "scientific", "programmer", "trig", "factorial", "bitwise", "arithmetic", "unit", "convert"}, 920, 680},
         {"scientific calculator", "programmer calculator", "unit converter", "bitwise calculator", "math calculator", "expression calculator"},
         wrap_calc},

        {{"data-chart-studio", "Data Chart Studio", "data",
          "Interactive SVG chart builder supporting bar, line, area, pie, and scatter charts with tooltips and PNG/SVG export.",
          {"chart", "charts", "bar", "line", "area", "pie", "scatter", "series", "visualize", "visualization", "dashboard", "histogram"}, 960, 680},
         {"bar chart", "line chart", "area chart", "pie chart", "scatter chart", "scatter plot", "chart builder", "svg chart", "data chart", "make a chart", "create a chart"},
         wrap_chart},

        {{"sql-table-lab", "SQL & Table Query Lab", "data",
          "Interactive JSON/CSV query workbench with WHERE filter, GROUP BY, SUM/AVG/MIN/MAX/COUNT, sort, and CSV/JSON export.",
          {"sql", "query", "group", "aggregate", "aggregation", "sum", "avg", "pivot", "where", "dataset", "records"}, 980, 680},
         {"sql lab", "sql table", "group by", "query table", "filter json", "aggregate data", "json table"},
         wrap_sql},

        {{"jwt-hash-inspector", "JWT & Hash Inspector", "security",
          "Offline JWT header/payload/expiry decoder plus SubtleCrypto SHA-256/384/512/1 hasher and URL/Base64 inspector.",
          {"jwt", "token", "bearer", "sha256", "sha512", "sha1", "hash", "digest", "checksum", "claims", "expiry"}, 920, 680},
         {"jwt decoder", "decode jwt", "jwt inspector", "sha-256", "sha-512", "hash inspector", "token inspector", "checksum verify"},
         wrap_jwt},

        {{"diagram-studio", "Diagram Studio", "design",
          "Interactive SVG flowchart and architecture diagram builder from arrow DSL with layered auto-layout, pan/zoom, and SVG export.",
          {"diagram", "flowchart", "architecture", "arrows", "dsl", "nodes", "edges", "workflow", "pipeline", "mermaid"}, 1000, 680},
         {"diagram builder", "diagram studio", "flowchart", "architecture diagram", "flow diagram", "pipeline diagram", "state diagram", "sequence diagram"},
         wrap_diagram},

        {{"rich-report-viewer", "Structured Report Viewer", "writing",
          "Interactive report, search result, and code comparison viewer with live search, section TOC, copyable blocks, and print/HTML export.",
          {"report", "summary", "viewer", "results", "toc", "outline", "comparison", "document", "briefing"}, 980, 700},
         {"report viewer", "search results", "code comparison", "structured report", "open report", "summary report"},
         wrap_report},
    };
    return kSpecs;
}

int score_template(const TemplateSpec& spec,
                   std::string_view prompt,
                   std::string_view lower_prompt,
                   const std::vector<std::string>& tokens) {
    int score = 0;

    if (lower_prompt.find(spec.info.id) != std::string_view::npos) {
        score += 12;
    }
    for (const auto& phrase : spec.phrases) {
        if (lower_prompt.find(phrase) != std::string_view::npos) {
            score += 8;
        }
    }
    for (const auto& kw : spec.info.keywords) {
        if (contains_token(tokens, kw)) {
            score += 2;
        }
    }

    // Boost diagram-studio when arrow DSL is explicitly paired with multiple arrows or diagram cues.
    if (spec.info.id == "diagram-studio") {
        size_t arrows = 0;
        size_t pos = 0;
        while ((pos = prompt.find("->", pos)) != std::string_view::npos) {
            ++arrows;
            pos += 2;
        }
        if (arrows >= 2) score += 8;
        else if (arrows == 1 && (contains_token(tokens, "diagram") || contains_token(tokens, "flow") ||
                                 contains_token(tokens, "flowchart") || contains_token(tokens, "architecture"))) {
            score += 6;
        }
    }

    // Boost jwt-hash-inspector when prompt includes an explicit 3-part JWT.
    if (spec.info.id == "jwt-hash-inspector" && !extract_jwt_from_prompt(prompt, "").empty()) {
        score += 10;
    }

    // Guard against false positives like "what is the capital of France?"
    if (spec.info.id == "capital-highlighter") {
        const bool has_text_cue =
            contains_token(tokens, "letter") || contains_token(tokens, "letters") ||
            contains_token(tokens, "uppercase") || contains_token(tokens, "highlight") ||
            contains_token(tokens, "highlighter") || contains_token(tokens, "caps") ||
            contains_token(tokens, "case") || contains_token(tokens, "lowercase") ||
            contains_token(tokens, "text") || contains_token(tokens, "word") ||
            contains_token(tokens, "words");
        if (!has_text_cue && score < 8) {
            score = 0;
        }
    }

    return score;
}

} // namespace

std::string PopupTemplateEngine::extract_sample_text(std::string_view prompt) {
    const std::string_view p = trim_ws(prompt);
    if (p.empty()) return {};

    auto clamp_ret = [](std::string_view sv) -> std::string {
        sv = trim_ws(sv);
        if (sv.size() > kMaxSampleBytes) sv = sv.substr(0, kMaxSampleBytes);
        return std::string(sv);
    };

    // 1. Triple-backtick fenced block
    const size_t fence = p.find("```");
    if (fence != std::string_view::npos) {
        size_t start = fence + 3;
        const size_t nl = p.find('\n', start);
        if (nl != std::string_view::npos && nl - start < 24) {
            start = nl + 1;
        }
        const size_t end = p.find("```", start);
        if (end != std::string_view::npos && end > start) {
            return clamp_ret(p.substr(start, end - start));
        }
    }

    // 2. Quoted text ("..." or '...') skipping apostrophe contractions
    for (const char q : {'"', '\''}) {
        size_t pos = 0;
        while ((pos = p.find(q, pos)) != std::string_view::npos) {
            if (q == '\'' && pos > 0 && std::isalnum(static_cast<unsigned char>(p[pos - 1]))) {
                ++pos;
                continue;
            }
            const size_t close = p.find(q, pos + 1);
            if (close != std::string_view::npos && close - (pos + 1) >= 2) {
                return clamp_ret(p.substr(pos + 1, close - (pos + 1)));
            }
            ++pos;
        }
    }

    // 3. Inline backticks `...`
    const size_t bt = p.find('`');
    if (bt != std::string_view::npos) {
        const size_t close = p.find('`', bt + 1);
        if (close != std::string_view::npos && close - (bt + 1) >= 2) {
            return clamp_ret(p.substr(bt + 1, close - (bt + 1)));
        }
    }

    // 4. Explicit marker phrases like "text: ...", "sample: ...", "for: ..."
    const std::string lower = to_lower_ascii(p);
    static constexpr std::string_view kMarkers[] = {
        "sample text:", "sample:", "text:", "input:", "string:", "expression:", "data:", "for:"
    };
    for (std::string_view m : kMarkers) {
        const size_t pos = lower.find(m);
        if (pos != std::string_view::npos) {
            const std::string_view after = trim_ws(p.substr(pos + m.size()));
            if (after.size() >= 2) {
                return clamp_ret(after);
            }
        }
    }

    return {};
}

std::string PopupTemplateEngine::build_report_popup_html(std::string_view title,
                                                         std::string_view markdown_or_sections,
                                                         std::string_view subtitle) {
    return render_report_document(title, markdown_or_sections, subtitle);
}

std::string PopupTemplateEngine::harden_ephemeral_html(std::string_view raw_html,
                                                       std::string_view title) {
    const std::string cleaned = strip_unsafe_tags(raw_html);
    const std::string esc_title = escape_html(title.empty() ? "YAVER Ephemeral Tool" : title);

    auto find_open_tag = [](std::string_view lower_html, std::string_view tag) -> size_t {
        const std::string pat = "<" + std::string(tag);
        size_t pos = 0;
        while (pos < lower_html.size()) {
            const size_t cstart = lower_html.find("<!--", pos);
            const size_t hit = lower_html.find(pat, pos);
            if (hit == std::string_view::npos) return std::string_view::npos;
            if (cstart != std::string_view::npos && cstart < hit) {
                const size_t cend = lower_html.find("-->", cstart + 4);
                if (cend == std::string_view::npos) return std::string_view::npos;
                pos = cend + 3;
                continue;
            }
            const size_t after = hit + pat.size();
            if (after < lower_html.size()) {
                const char c = lower_html[after];
                if (c == '>' || c == '/' || std::isspace(static_cast<unsigned char>(c))) {
                    return hit;
                }
            }
            pos = after;
        }
        return std::string_view::npos;
    };

    const bool has_doctype = istarts_with(trim_ws(cleaned), "<!doctype");
    const std::string lower = to_lower_ascii(cleaned);
    const size_t head_pos = find_open_tag(lower, "head");
    const size_t html_pos = find_open_tag(lower, "html");
    const bool has_html_tag = (html_pos != std::string_view::npos);

    if (!has_doctype && !has_html_tag) {
        std::string out;
        out.reserve(cleaned.size() + 384);
        out += "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">";
        out += "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">";
        out += kStrictOfflineCspMeta;
        out += "<title>" + esc_title + "</title></head><body>";
        out += cleaned;
        out += "</body></html>";
        return out;
    }

    std::string out;
    out.reserve(cleaned.size() + 320);

    if (!has_doctype) {
        out += "<!doctype html>";
    }

    if (head_pos != std::string_view::npos) {
        const size_t head_end = find_tag_end(cleaned, head_pos);
        if (head_end != std::string_view::npos) {
            out.append(cleaned.data(), head_end);
            out.append(kStrictOfflineCspMeta);
            out.append(cleaned.data() + head_end, cleaned.size() - head_end);
            return out;
        }
    }

    if (html_pos != std::string_view::npos) {
        const size_t html_end = find_tag_end(cleaned, html_pos);
        if (html_end != std::string_view::npos) {
            out.append(cleaned.data(), html_end);
            out += "<head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">";
            out.append(kStrictOfflineCspMeta);
            out += "<title>" + esc_title + "</title></head>";
            out.append(cleaned.data() + html_end, cleaned.size() - html_end);
            return out;
        }
    }

    out.append(kStrictOfflineCspMeta);
    out.append(cleaned);
    return out;
}

std::string PopupTemplateEngine::build_eval_js_patch(std::string_view tweak_instruction) {
    const std::string lower = to_lower_ascii(tweak_instruction);
    const std::string sample = extract_sample_text(tweak_instruction);

    std::string body;

    // 1. Theme tweak
    if (lower.find("light mode") != std::string::npos || lower.find("light theme") != std::string::npos ||
        lower.find("switch to light") != std::string::npos || lower.find("make it light") != std::string::npos) {
        body += "if(window.__yaverSetTheme)window.__yaverSetTheme('light');"
                "else document.documentElement.dataset.theme='light';_did.push('theme=light');";
    } else if (lower.find("dark mode") != std::string::npos || lower.find("dark theme") != std::string::npos ||
               lower.find("switch to dark") != std::string::npos || lower.find("make it dark") != std::string::npos) {
        body += "if(window.__yaverSetTheme)window.__yaverSetTheme('dark');"
                "else document.documentElement.dataset.theme='dark';_did.push('theme=dark');";
    } else if (lower.find("toggle theme") != std::string::npos || lower.find("toggle mode") != std::string::npos) {
        body += "var _th=window.__yaverSetTheme?window.__yaverSetTheme('toggle'):"
                "(document.documentElement.dataset.theme=document.documentElement.dataset.theme==='light'?'dark':'light');"
                "_did.push('theme='+_th);";
    }

    // 2. Highlight / accent color tweak (explicit #rrggbb wins over named color)
    std::string accent_hex;
    for (size_t i = 0; i + 6 < lower.size(); ++i) {
        if (lower[i] == '#') {
            bool ok = true;
            for (size_t j = 1; j <= 6; ++j) {
                if (!std::isxdigit(static_cast<unsigned char>(lower[i + j]))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                accent_hex = lower.substr(i, 7);
                break;
            }
        }
    }
    if (accent_hex.empty()) {
        if (lower.find("cobalt") != std::string::npos || lower.find("blue") != std::string::npos) accent_hex = "#0F52BA";
        else if (lower.find("emerald") != std::string::npos || lower.find("green") != std::string::npos ||
                 lower.find("forest") != std::string::npos) accent_hex = "#157F3C";
        else if (lower.find("amber") != std::string::npos || lower.find("orange") != std::string::npos ||
                 lower.find("gold") != std::string::npos || lower.find("yellow") != std::string::npos) accent_hex = "#B45309";
        else if (lower.find("red") != std::string::npos || lower.find("crimson") != std::string::npos) accent_hex = "#B91C1C";
        else if (lower.find("cyan") != std::string::npos || lower.find("teal") != std::string::npos) accent_hex = "#0E7490";
        else if (lower.find("purple") != std::string::npos || lower.find("violet") != std::string::npos) accent_hex = "#6D28D9";
        else if (lower.find("pink") != std::string::npos || lower.find("magenta") != std::string::npos ||
                 lower.find("neon") != std::string::npos) accent_hex = "#BE185D";
        else if (lower.find("slate") != std::string::npos || lower.find("gray") != std::string::npos ||
                 lower.find("grey") != std::string::npos) accent_hex = "#475569";
    }
    if (!accent_hex.empty()) {
        const std::string esc = escape_js_string(accent_hex);
        body += "if(window.__yaverSetAccent)window.__yaverSetAccent(\"" + esc + "\");"
                "else document.documentElement.style.setProperty('--accent',\"" + esc + "\");"
                "_did.push(\"accent=" + esc + "\");";
    }

    // 3. Font scaling
    if (lower.find("bigger") != std::string::npos || lower.find("larger") != std::string::npos ||
        lower.find("increase font") != std::string::npos || lower.find("zoom in") != std::string::npos ||
        lower.find("font up") != std::string::npos || lower.find("font+") != std::string::npos) {
        body += "var _fs=window.__yaverSetFont?window.__yaverSetFont(2):15;_did.push('font='+_fs+'px');";
    } else if (lower.find("smaller") != std::string::npos || lower.find("decrease font") != std::string::npos ||
               lower.find("zoom out") != std::string::npos || lower.find("font down") != std::string::npos ||
               lower.find("font-") != std::string::npos) {
        body += "var _fs=window.__yaverSetFont?window.__yaverSetFont(-2):11;_did.push('font='+_fs+'px');";
    } else if (lower.find("reset font") != std::string::npos) {
        body += "if(window.__yaverSetFont)window.__yaverSetFont(0,13);_did.push('font=13px');";
    }

    // 4. Title update
    bool has_title_marker = false;
    static constexpr std::string_view kTitleMarkers[] = {"title:", "rename to ", "heading:", "set title to "};
    for (std::string_view m : kTitleMarkers) {
        const size_t pos = lower.find(m);
        if (pos != std::string_view::npos) {
            has_title_marker = true;
            std::string_view val = trim_ws(tweak_instruction.substr(pos + m.size()));
            if (!val.empty() && (val.front() == '"' || val.front() == '\'')) {
                const char q = val.front();
                const size_t close = val.find(q, 1);
                if (close != std::string_view::npos) {
                    val = val.substr(1, close - 1);
                }
            }
            if (!val.empty()) {
                const std::string esc = escape_js_string(val.substr(0, std::min<size_t>(val.size(), 120)));
                body += "var _t=document.getElementById('tool-title')||document.querySelector('h1');"
                        "if(_t)_t.textContent=\"" + esc + "\";document.title=\"" + esc + "\";"
                        "_did.push('title');";
            }
            break;
        }
    }

    // 5. Chart type switching (data-chart-studio)
    static constexpr std::pair<std::string_view, std::string_view> kCharts[] = {
        {"bar chart", "bar"}, {"to bar", "bar"}, {"line chart", "line"}, {"to line", "line"},
        {"area chart", "area"}, {"to area", "area"}, {"pie chart", "pie"}, {"to pie", "pie"},
        {"scatter chart", "scatter"}, {"scatter plot", "scatter"}, {"to scatter", "scatter"},
    };
    for (const auto& [pat, ctype] : kCharts) {
        if (lower.find(pat) != std::string::npos) {
            body += "if(window.__yaverSetChartType){window.__yaverSetChartType('" + std::string(ctype) +
                    "');_did.push('chart=" + std::string(ctype) + "');}";
            break;
        }
    }

    // 6. Diagram orientation switching (diagram-studio)
    if (lower.find("top-to-bottom") != std::string::npos || lower.find("top to bottom") != std::string::npos ||
        lower.find("vertical layout") != std::string::npos || lower.find("orientation: tb") != std::string::npos) {
        body += "if(window.__yaverSetOrientation){window.__yaverSetOrientation('TB');_did.push('orientation=TB');}";
    } else if (lower.find("left-to-right") != std::string::npos || lower.find("left to right") != std::string::npos ||
               lower.find("horizontal layout") != std::string::npos || lower.find("orientation: lr") != std::string::npos) {
        body += "if(window.__yaverSetOrientation){window.__yaverSetOrientation('LR');_did.push('orientation=LR');}";
    }

    // 7. Filter / case / sort toggles
    if (lower.find("only words with capitals") != std::string::npos ||
        lower.find("only capitals") != std::string::npos ||
        lower.find("filter capitals") != std::string::npos) {
        body += "var _ck=document.getElementById('chk-cap-only');"
                "if(_ck){_ck.checked=true;_ck.dispatchEvent(new Event('change'));_did.push('capitalsOnly=true');}";
    } else if (lower.find("show all words") != std::string::npos ||
               lower.find("all words") != std::string::npos) {
        body += "var _ck=document.getElementById('chk-cap-only');"
                "if(_ck){_ck.checked=false;_ck.dispatchEvent(new Event('change'));_did.push('capitalsOnly=false');}";
    }

    if (lower.find("case insensitive") != std::string::npos || lower.find("ignore case") != std::string::npos) {
        body += "var _ci=document.getElementById('fl-i');"
                "if(_ci){_ci.checked=true;_ci.dispatchEvent(new Event('change'));_did.push('ignoreCase=true');}";
    } else if (lower.find("case sensitive") != std::string::npos) {
        body += "var _ci=document.getElementById('fl-i');"
                "if(_ci){_ci.checked=false;_ci.dispatchEvent(new Event('change'));_did.push('ignoreCase=false');}";
    }

    if (lower.find("sort desc") != std::string::npos || lower.find("descending") != std::string::npos) {
        body += "if(window.__yaverSetSort){window.__yaverSetSort('desc');_did.push('sort=desc');}";
    } else if (lower.find("sort asc") != std::string::npos || lower.find("ascending") != std::string::npos) {
        body += "if(window.__yaverSetSort){window.__yaverSetSort('asc');_did.push('sort=asc');}";
    } else if (lower.find("toggle sort") != std::string::npos) {
        body += "if(window.__yaverSetSort){window.__yaverSetSort('toggle');_did.push('sort=toggle');}";
    }

    if (lower.find("clear filter") != std::string::npos) {
        body += "var _fl=document.querySelector('#filter-input,#csv-filter,#sql-where,#rpt-search,[data-filter]');"
                "if(_fl){_fl.value='';_fl.dispatchEvent(new Event('input',{bubbles:true}));_did.push('filter=cleared');}";
    } else {
        const size_t fpos = lower.find("filter:");
        if (fpos != std::string::npos) {
            std::string_view fval = trim_ws(tweak_instruction.substr(fpos + 7));
            if (!fval.empty()) {
                const std::string esc = escape_js_string(fval.substr(0, std::min<size_t>(fval.size(), 160)));
                body += "var _fl=document.querySelector('#filter-input,#csv-filter,#sql-where,#rpt-search,[data-filter]');"
                        "if(_fl){_fl.value=\"" + esc + "\";_fl.dispatchEvent(new Event('input',{bubbles:true}));_did.push('filter');}";
            }
        }
    }

    // 8. View mode switching
    static constexpr std::pair<std::string_view, std::string_view> kModes[] = {
        {"mode: jwt", "jwt"}, {"switch to jwt", "jwt"},
        {"mode: hash", "hash"}, {"switch to hash", "hash"},
        {"mode: encode", "encode"}, {"switch to encode", "encode"},
        {"mode: sci", "sci"}, {"scientific mode", "sci"},
        {"mode: prog", "prog"}, {"programmer mode", "prog"},
        {"mode: pomo", "pomo"}, {"pomodoro mode", "pomo"},
        {"mode: down", "down"}, {"countdown mode", "down"},
        {"mode: stop", "stop"}, {"stopwatch mode", "stop"},
        {"csv mode", "csv"}, {"function mode", "fn"},
    };
    for (const auto& [pat, mode_name] : kModes) {
        if (lower.find(pat) != std::string::npos) {
            body += "if(window.__yaverSetMode){window.__yaverSetMode('" + std::string(mode_name) +
                    "');_did.push('mode=" + std::string(mode_name) + "');}";
            break;
        }
    }

    // 9. Sample / data injection (only when tweak isn't solely a title rename)
    const bool is_title_only = has_title_marker &&
                               lower.find("text:") == std::string::npos &&
                               lower.find("sample:") == std::string::npos &&
                               lower.find("data:") == std::string::npos;
    if (!sample.empty() && !is_title_only) {
        const std::string esc = escape_js_string(sample);
        body += "var _inp=document.getElementById('sample-input')||document.querySelector('textarea');"
                "if(_inp){_inp.value=\"" + esc + "\";"
                "_inp.dispatchEvent(new Event('input',{bubbles:true}));_did.push('data');}";
    }

    // 10. Reset
    if (lower == "reset" || lower.find("reset tool") != std::string::npos ||
        lower.find("restore default") != std::string::npos) {
        body += "if(window.__yaverReset)window.__yaverReset();_did.push('reset');";
    }

    if (body.empty()) {
        const std::string esc = escape_js_string(trim_ws(tweak_instruction).substr(0, 80));
        body = "if(window.__yaverToast)window.__yaverToast(\"No direct patch for: " + esc + "\");";
    }

    return "(function(){try{var _did=[];" + body +
           "return _did.length?('Applied: '+_did.join(', ')):'No direct patch';}"
           "catch(e){return 'Error: '+e.message;}})();";
}

std::vector<CuratedTemplateInfo> PopupTemplateEngine::list_curated_templates() const {
    const auto& specs = get_specs();
    std::vector<CuratedTemplateInfo> out;
    out.reserve(specs.size());
    for (const auto& s : specs) {
        out.push_back(s.info);
    }
    return out;
}

bool PopupTemplateEngine::get_curated_template(std::string_view template_id,
                                               PopupRenderPlan& out) const {
    const auto& specs = get_specs();
    for (const auto& s : specs) {
        if (s.info.id == template_id) {
            out = PopupRenderPlan{};
            out.matched = true;
            out.template_id = s.info.id;
            out.title = s.info.title;
            out.html = s.render("", "");
            out.width = s.info.width;
            out.height = s.info.height;
            out.summary = s.info.summary;
            out.source_origin = "curated";
            return true;
        }
    }
    return false;
}

PopupRenderPlan PopupTemplateEngine::plan_popup(std::string_view prompt,
                                                const Library04K* lib,
                                                const YunLiveBridge* yun_bridge) const {
    const std::string lower = to_lower_ascii(prompt);
    const std::vector<std::string> tokens = split_prompt_tokens(lower);
    const std::string sample = extract_sample_text(prompt);

    const auto& specs = get_specs();
    const TemplateSpec* best_spec = nullptr;
    int best_score = 0;

    for (const auto& spec : specs) {
        const int sc = score_template(spec, prompt, lower, tokens);
        if (sc > best_score) {
            best_score = sc;
            best_spec = &spec;
        }
    }

    std::vector<std::string> ref_ids;
    std::unordered_set<std::string> seen_ids;
    std::vector<KnowledgeHit> tpl_hits;
    if (lib && lib->is_loaded()) {
        tpl_hits = lib->list_templates(prompt, 5);
        for (const auto& h : tpl_hits) {
            if (!h.id.empty() && ref_ids.size() < 6 && seen_ids.insert(h.id).second) {
                ref_ids.push_back(h.id);
            }
        }
        SearchOptions opts;
        opts.top_k = 4;
        opts.include_snippet = false;
        const auto search_hits = lib->search(prompt, opts);
        for (const auto& h : search_hits) {
            if (!h.id.empty() && ref_ids.size() < 6 && seen_ids.insert(h.id).second) {
                ref_ids.push_back(h.id);
            }
        }
    }

    PopupRenderPlan plan;
    plan.reference_ids = std::move(ref_ids);

    // 1. Strong curated match (enriched with Library04K references if any).
    if (best_spec && best_score >= 4) {
        plan.matched = true;
        plan.template_id = best_spec->info.id;
        plan.title = best_spec->info.title;
        plan.html = best_spec->render(prompt, sample);
        plan.width = best_spec->info.width;
        plan.height = best_spec->info.height;
        plan.summary = best_spec->info.summary;
        plan.source_origin = plan.reference_ids.empty() ? "curated" : "hybrid";
        return plan;
    }

    // 2. Live offline ~/.yuncomponents lookup via YunLiveBridge (before Library04K templates).
    if (yun_bridge) {
        std::string yc_id;
        std::string yc_title;
        std::string yc_html;
        if (yun_bridge->find_live_component_html(prompt, yc_id, yc_title, yc_html) &&
            !yc_html.empty()) {
            plan.matched = true;
            plan.template_id = yc_id.empty() ? "yuncomponent-live" : yc_id;
            plan.title = yc_title.empty() ? "YAVER Live Component" : yc_title;
            plan.html = harden_ephemeral_html(yc_html, plan.title);
            plan.width = 920;
            plan.height = 660;
            plan.summary = "Offline component loaded from local ~/.yuncomponents and hardened with strict CSP.";
            plan.source_origin = "yuncomponents";
            if (!yc_id.empty() && seen_ids.insert(yc_id).second) {
                plan.reference_ids.insert(plan.reference_ids.begin(), yc_id);
            }
            return plan;
        }
    }

    // 3. Matching Library04K HTML template/component.
    if (lib && lib->is_loaded()) {
        for (const auto& h : tpl_hits) {
            if (!h.is_html_template || h.final_score < 0.25f) continue;
            std::string body;
            KnowledgeHit meta;
            if (lib->read_doc_by_index(h.doc_idx, body, &meta, kMaxLibDocBytes) && !body.empty()) {
                const std::string title = meta.title.empty() ? h.title : meta.title;
                plan.matched = true;
                plan.template_id = meta.id.empty() ? h.id : meta.id;
                plan.title = title.empty() ? "YAVER Library Tool" : title;
                plan.html = harden_ephemeral_html(body, plan.title);
                plan.width = 900;
                plan.height = 660;
                plan.summary = meta.summary.empty() ? h.summary : meta.summary;
                plan.source_origin = "library04k";
                return plan;
            }
        }
    }

    // 4. Fallback clean studio scratchpad shell.
    plan.matched = false;
    plan.template_id = "scratchpad-shell";
    plan.title = "YAVER Scratchpad";
    plan.html = render_scratchpad_fallback(prompt, sample);
    plan.width = 820;
    plan.height = 560;
    plan.summary = "Clean offline studio scratchpad ready for prompt text or live tweaks.";
    plan.source_origin = plan.reference_ids.empty() ? "curated" : "hybrid";
    return plan;
}

} // namespace yaver::knowledge
