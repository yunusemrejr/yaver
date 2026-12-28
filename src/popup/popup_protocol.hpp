#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace yaver::popup {

inline constexpr char kMagic[5] = "YPOP";
inline constexpr uint32_t kMaxPayloadBytes = 4u * 1024u * 1024u; // 4 MiB
inline constexpr size_t kMaxTitleBytes = 256u;
inline constexpr int kMinWidth = 360;
inline constexpr int kMaxWidth = 1600;
inline constexpr int kMinHeight = 260;
inline constexpr int kMaxHeight = 1100;

inline constexpr std::string_view kStrictOfflineCspMeta =
    "<meta http-equiv=\"Content-Security-Policy\" "
    "content=\"default-src 'none'; style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none';\">";

enum class FrameType : uint8_t {
    LOAD_HTML = 1,
    EVAL_JS = 2,
    CLOSE = 3,
    ACK = 4,
    EVAL_RESULT = 5,
    JS_ERROR = 6,
    CLOSED = 7,
};

inline constexpr uint32_t kMaxResponsePayloadBytes = 64u * 1024u; // 64 KiB cap for helper -> manager frames

struct FrameHeader {
    char magic[4];
    uint8_t type;
    uint8_t reserved[3];
    uint32_t payload_len;
};

static_assert(sizeof(FrameHeader) == 12, "FrameHeader must be exactly 12 bytes");
static_assert(offsetof(FrameHeader, payload_len) == 8, "FrameHeader layout mismatch");

inline int clamp_width(int w) noexcept {
    return std::clamp(w, kMinWidth, kMaxWidth);
}

inline int clamp_height(int h) noexcept {
    return std::clamp(h, kMinHeight, kMaxHeight);
}

inline std::string sanitize_title(std::string_view title) {
    std::string out;
    out.reserve(std::min(title.size(), kMaxTitleBytes));
    for (unsigned char ch : title) {
        if (out.size() >= kMaxTitleBytes) break;
        if (ch < 0x20u || ch == 0x7Fu) {
            if (!out.empty() && out.back() != ' ') out.push_back(' ');
            continue;
        }
        out.push_back(static_cast<char>(ch));
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    size_t lead = 0;
    while (lead < out.size() && out[lead] == ' ') ++lead;
    if (lead > 0) out.erase(0, lead);
    return out;
}

inline void write_u32_le(char* dst, uint32_t v) noexcept {
    dst[0] = static_cast<char>(v & 0xFFu);
    dst[1] = static_cast<char>((v >> 8) & 0xFFu);
    dst[2] = static_cast<char>((v >> 16) & 0xFFu);
    dst[3] = static_cast<char>((v >> 24) & 0xFFu);
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline bool is_request_frame_type(FrameType t) noexcept {
    return t == FrameType::LOAD_HTML ||
           t == FrameType::EVAL_JS ||
           t == FrameType::CLOSE;
}

inline bool is_response_frame_type(FrameType t) noexcept {
    return t == FrameType::ACK ||
           t == FrameType::EVAL_RESULT ||
           t == FrameType::JS_ERROR ||
           t == FrameType::CLOSED;
}

inline bool is_valid_frame_type(uint8_t raw) noexcept {
    return raw >= static_cast<uint8_t>(FrameType::LOAD_HTML) &&
           raw <= static_cast<uint8_t>(FrameType::CLOSED);
}

inline std::string encode_frame(FrameType type, std::string_view payload) {
    if (!is_valid_frame_type(static_cast<uint8_t>(type))) return {};
    if (payload.size() > kMaxPayloadBytes) return {};

    std::string out;
    out.resize(sizeof(FrameHeader) + payload.size());
    std::memcpy(out.data(), kMagic, 4);
    out[4] = static_cast<char>(static_cast<uint8_t>(type));
    out[5] = 0;
    out[6] = 0;
    out[7] = 0;
    write_u32_le(out.data() + 8, static_cast<uint32_t>(payload.size()));
    if (!payload.empty()) {
        std::memcpy(out.data() + sizeof(FrameHeader), payload.data(), payload.size());
    }
    return out;
}

inline bool decode_header(const uint8_t* data, size_t len, FrameType& out_type, uint32_t& out_payload_len) noexcept {
    if (!data || len < sizeof(FrameHeader)) return false;
    if (std::memcmp(data, kMagic, 4) != 0) return false;
    if (data[5] != 0 || data[6] != 0 || data[7] != 0) return false;
    if (!is_valid_frame_type(data[4])) return false;

    const uint32_t payload_len = read_u32_le(data + 8);
    if (payload_len > kMaxPayloadBytes) return false;

    out_type = static_cast<FrameType>(data[4]);
    out_payload_len = payload_len;
    return true;
}

// Payload layout for LOAD_HTML (all integers little-endian):
//   [0..3]   int32_t  width
//   [4..7]   int32_t  height
//   [8..11]  uint32_t title_len
//   [12..]   title bytes (title_len) followed by html bytes (remainder)
inline std::string encode_load_html(std::string_view title, int width, int height, std::string_view html) {
    constexpr size_t kSubHeaderBytes = 12u;
    if (title.size() > kMaxPayloadBytes - kSubHeaderBytes) return {};
    if (html.size() > kMaxPayloadBytes - kSubHeaderBytes - title.size()) return {};

    std::string payload;
    payload.resize(kSubHeaderBytes + title.size() + html.size());
    write_u32_le(payload.data(), static_cast<uint32_t>(width));
    write_u32_le(payload.data() + 4, static_cast<uint32_t>(height));
    write_u32_le(payload.data() + 8, static_cast<uint32_t>(title.size()));
    if (!title.empty()) {
        std::memcpy(payload.data() + kSubHeaderBytes, title.data(), title.size());
    }
    if (!html.empty()) {
        std::memcpy(payload.data() + kSubHeaderBytes + title.size(), html.data(), html.size());
    }
    return payload;
}

inline bool decode_load_html(std::string_view payload,
                             std::string& out_title,
                             int& out_width,
                             int& out_height,
                             std::string& out_html) {
    constexpr size_t kSubHeaderBytes = 12u;
    if (payload.size() < kSubHeaderBytes || payload.size() > kMaxPayloadBytes) return false;

    const auto* bytes = reinterpret_cast<const uint8_t*>(payload.data());
    const uint32_t raw_w = read_u32_le(bytes);
    const uint32_t raw_h = read_u32_le(bytes + 4);
    const uint32_t title_len = read_u32_le(bytes + 8);
    if (title_len > payload.size() - kSubHeaderBytes) return false;

    int w = 0;
    int h = 0;
    std::memcpy(&w, &raw_w, sizeof(w));
    std::memcpy(&h, &raw_h, sizeof(h));

    out_width = w;
    out_height = h;
    out_title.assign(payload.data() + kSubHeaderBytes, title_len);
    const size_t html_off = kSubHeaderBytes + title_len;
    out_html.assign(payload.data() + html_off, payload.size() - html_off);
    return true;
}

namespace detail {

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool is_html_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f';
}

inline bool is_tag_delim(char c) noexcept {
    return is_html_space(c) || c == '>' || c == '/';
}

inline bool is_attr_name_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_' || c == ':';
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

inline bool istarts_with_ascii(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (ascii_lower(s[i]) != ascii_lower(prefix[i])) return false;
    }
    return true;
}

inline std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && is_html_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_html_space(s.back())) s.remove_suffix(1);
    return s;
}

// Returns position immediately after the closing '>' of the tag starting at pos, or npos.
inline size_t skip_tag_end(std::string_view html, size_t pos) noexcept {
    char quote = 0;
    for (size_t i = pos + 1; i < html.size(); ++i) {
        const char ch = html[i];
        if (quote != 0) {
            if (ch == quote) quote = 0;
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
        } else if (ch == '>') {
            return i + 1;
        }
    }
    return std::string_view::npos;
}

inline bool is_self_closing_tag(std::string_view tag) noexcept {
    if (tag.size() < 2 || tag.back() != '>') return false;
    size_t i = tag.size() - 1;
    while (i > 0 && is_html_space(tag[i - 1])) --i;
    return i > 0 && tag[i - 1] == '/';
}

inline size_t skip_raw_text_element(std::string_view html, size_t after_open, std::string_view close_tag) noexcept {
    for (size_t i = after_open; i + close_tag.size() < html.size(); ++i) {
        if (html[i] != '<') continue;
        const std::string_view rem = html.substr(i);
        if (istarts_with_ascii(rem, close_tag) && is_tag_delim(rem[close_tag.size()])) {
            const size_t end = skip_tag_end(html, i);
            return end == std::string_view::npos ? html.size() : end;
        }
    }
    return html.size();
}

// Skips nested <template>...</template> elements whose contents are inert and cannot apply CSP.
inline size_t skip_template_element(std::string_view html, size_t after_open) noexcept {
    int depth = 1;
    for (size_t i = after_open; i < html.size();) {
        if (html[i] != '<') {
            ++i;
            continue;
        }
        const std::string_view rem = html.substr(i);
        if (rem.starts_with("<!--")) {
            const size_t close = rem.find("-->", 4);
            if (close == std::string_view::npos) return html.size();
            i += close + 3;
            continue;
        }
        if (istarts_with_ascii(rem, "<template") && rem.size() > 9 && is_tag_delim(rem[9])) {
            const size_t end = skip_tag_end(html, i);
            if (end == std::string_view::npos) return html.size();
            if (!is_self_closing_tag(html.substr(i, end - i))) ++depth;
            i = end;
            continue;
        }
        if (istarts_with_ascii(rem, "</template") && rem.size() > 10 && is_tag_delim(rem[10])) {
            const size_t end = skip_tag_end(html, i);
            if (end == std::string_view::npos) return html.size();
            if (--depth == 0) return end;
            i = end;
            continue;
        }
        ++i;
    }
    return html.size();
}

struct AttrResult {
    bool found = false;
    std::string_view value;
};

inline AttrResult find_tag_attr(std::string_view tag, std::string_view target_name) noexcept {
    if (tag.size() < 2 || tag.front() != '<' || tag.back() != '>') return {};
    size_t i = 1;
    while (i < tag.size() - 1 && !is_html_space(tag[i]) && tag[i] != '/' && tag[i] != '>') ++i;
    while (i < tag.size() - 1) {
        while (i < tag.size() - 1 && (is_html_space(tag[i]) || tag[i] == '/')) ++i;
        if (i >= tag.size() - 1 || tag[i] == '>') break;
        const size_t name_start = i;
        while (i < tag.size() - 1 && is_attr_name_char(tag[i])) ++i;
        const std::string_view name = tag.substr(name_start, i - name_start);
        if (name.empty()) {
            ++i;
            continue;
        }
        while (i < tag.size() - 1 && is_html_space(tag[i])) ++i;
        std::string_view val;
        if (i < tag.size() - 1 && tag[i] == '=') {
            ++i;
            while (i < tag.size() - 1 && is_html_space(tag[i])) ++i;
            if (i < tag.size() - 1 && (tag[i] == '"' || tag[i] == '\'')) {
                const char q = tag[i++];
                const size_t val_start = i;
                while (i < tag.size() - 1 && tag[i] != q) ++i;
                val = tag.substr(val_start, i - val_start);
                if (i < tag.size() - 1 && tag[i] == q) ++i;
            } else {
                const size_t val_start = i;
                while (i < tag.size() - 1 && !is_html_space(tag[i]) && tag[i] != '>') ++i;
                val = tag.substr(val_start, i - val_start);
                if (!val.empty() && val.back() == '/') val.remove_suffix(1);
            }
        }
        if (iequals_ascii(name, target_name)) {
            return {true, val};
        }
    }
    return {};
}

} // namespace detail

inline std::string inject_strict_offline_csp(std::string_view html) {
    size_t head_insert_pos = std::string_view::npos;
    size_t html_insert_pos = std::string_view::npos;
    size_t doctype_insert_pos = std::string_view::npos;
    bool in_head = false;

    for (size_t i = 0; i < html.size();) {
        if (html[i] != '<') {
            ++i;
            continue;
        }
        const std::string_view rem = html.substr(i);

        // Skip HTML comments so commented-out CSP or <head> tags are ignored.
        if (rem.starts_with("<!--")) {
            const size_t close = rem.find("-->", 4);
            if (close == std::string_view::npos) break;
            i += close + 3;
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<!doctype") &&
            rem.size() > 9 && detail::is_tag_delim(rem[9])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            if (doctype_insert_pos == std::string_view::npos) doctype_insert_pos = end;
            i = end;
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<script") &&
            rem.size() > 7 && detail::is_tag_delim(rem[7])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</script");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<style") &&
            rem.size() > 6 && detail::is_tag_delim(rem[6])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</style");
            continue;
        }
        // Skip RCDATA, raw-text, and inert <template> elements so fake CSP tags inside them
        // (e.g. <title><meta ...></title>, <textarea>, <template>) can never suppress injection.
        if (detail::istarts_with_ascii(rem, "<title") &&
            rem.size() > 6 && detail::is_tag_delim(rem[6])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</title");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<textarea") &&
            rem.size() > 9 && detail::is_tag_delim(rem[9])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            // In HTML5, <textarea> implicitly terminates <head>.
            in_head = false;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</textarea");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<template") &&
            rem.size() > 9 && detail::is_tag_delim(rem[9])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_template_element(html, end);
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<xmp") &&
            rem.size() > 4 && detail::is_tag_delim(rem[4])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            in_head = false;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</xmp");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<noembed") &&
            rem.size() > 8 && detail::is_tag_delim(rem[8])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            in_head = false;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</noembed");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<noframes") &&
            rem.size() > 9 && detail::is_tag_delim(rem[9])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            in_head = false;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</noframes");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<noscript") &&
            rem.size() > 9 && detail::is_tag_delim(rem[9])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            i = detail::is_self_closing_tag(tag) ? end : detail::skip_raw_text_element(html, end, "</noscript");
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<plaintext") &&
            rem.size() > 10 && detail::is_tag_delim(rem[10])) {
            break;
        }
        if (detail::istarts_with_ascii(rem, "<meta") &&
            rem.size() > 5 && detail::is_tag_delim(rem[5])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            // Only skip injection if our exact strict offline CSP meta tag is already present
            // inside the header before any body/textarea; any other/weaker CSP (e.g. default-src *)
            // MUST still have our strict policy injected because browser CSPs intersect.
            if (in_head && tag == kStrictOfflineCspMeta) {
                return std::string(html);
            }
            i = end;
            continue;
        }
        if (detail::istarts_with_ascii(rem, "</head") &&
            rem.size() > 6 && detail::is_tag_delim(rem[6])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            in_head = false;
            i = end;
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<body") &&
            rem.size() > 5 && detail::is_tag_delim(rem[5])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            in_head = false;
            i = end;
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<head") &&
            rem.size() > 5 && detail::is_tag_delim(rem[5])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            if (head_insert_pos == std::string_view::npos) {
                head_insert_pos = end;
                in_head = true;
            }
            i = end;
            continue;
        }
        if (detail::istarts_with_ascii(rem, "<html") &&
            rem.size() > 5 && detail::is_tag_delim(rem[5])) {
            const size_t end = detail::skip_tag_end(html, i);
            if (end == std::string_view::npos) break;
            if (html_insert_pos == std::string_view::npos) html_insert_pos = end;
            i = end;
            continue;
        }
        ++i;
    }

    std::string out;
    if (head_insert_pos != std::string_view::npos) {
        out.reserve(html.size() + kStrictOfflineCspMeta.size());
        out.append(html.substr(0, head_insert_pos));
        out.append(kStrictOfflineCspMeta);
        out.append(html.substr(head_insert_pos));
    } else if (html_insert_pos != std::string_view::npos) {
        constexpr std::string_view kHeadOpen = "<head>";
        constexpr std::string_view kHeadClose = "</head>";
        out.reserve(html.size() + kHeadOpen.size() + kStrictOfflineCspMeta.size() + kHeadClose.size());
        out.append(html.substr(0, html_insert_pos));
        out.append(kHeadOpen);
        out.append(kStrictOfflineCspMeta);
        out.append(kHeadClose);
        out.append(html.substr(html_insert_pos));
    } else if (doctype_insert_pos != std::string_view::npos) {
        out.reserve(html.size() + kStrictOfflineCspMeta.size());
        out.append(html.substr(0, doctype_insert_pos));
        out.append(kStrictOfflineCspMeta);
        out.append(html.substr(doctype_insert_pos));
    } else {
        out.reserve(html.size() + kStrictOfflineCspMeta.size());
        out.append(kStrictOfflineCspMeta);
        out.append(html);
    }
    return out;
}

} // namespace yaver::popup
