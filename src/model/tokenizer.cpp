#include "model/tokenizer.hpp"

#include "model/yvr_format.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <queue>

namespace yaver {
namespace {

inline bool read_u16_le(const uint8_t* data, size_t size, size_t& cursor, uint16_t& out) noexcept {
    if (cursor > size || size - cursor < 2) return false;
    std::memcpy(&out, data + cursor, 2);
    cursor += 2;
    return true;
}

inline bool read_u32_le(const uint8_t* data, size_t size, size_t& cursor, uint32_t& out) noexcept {
    if (cursor > size || size - cursor < 4) return false;
    std::memcpy(&out, data + cursor, 4);
    cursor += 4;
    return true;
}

inline bool is_continuation(uint8_t b) noexcept {
    return (b & 0xC0u) == 0x80u;
}

inline void append_replacement(std::string& out) {
    out.append("\xEF\xBF\xBD", 3);
}

inline bool is_valid_multibyte(const uint8_t* buf, size_t len) noexcept {
    if (len == 2) {
        if ((buf[0] & 0xE0u) != 0xC0u || !is_continuation(buf[1])) return false;
        const uint32_t cp = ((static_cast<uint32_t>(buf[0] & 0x1Fu)) << 6) |
                            static_cast<uint32_t>(buf[1] & 0x3Fu);
        return cp >= 0x80u;
    }
    if (len == 3) {
        if ((buf[0] & 0xF0u) != 0xE0u || !is_continuation(buf[1]) || !is_continuation(buf[2])) {
            return false;
        }
        const uint32_t cp = ((static_cast<uint32_t>(buf[0] & 0x0Fu)) << 12) |
                            ((static_cast<uint32_t>(buf[1] & 0x3Fu)) << 6) |
                            static_cast<uint32_t>(buf[2] & 0x3Fu);
        return cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu);
    }
    if (len == 4) {
        if ((buf[0] & 0xF8u) != 0xF0u || !is_continuation(buf[1]) ||
            !is_continuation(buf[2]) || !is_continuation(buf[3])) {
            return false;
        }
        const uint32_t cp = ((static_cast<uint32_t>(buf[0] & 0x07u)) << 18) |
                            ((static_cast<uint32_t>(buf[1] & 0x3Fu)) << 12) |
                            ((static_cast<uint32_t>(buf[2] & 0x3Fu)) << 6) |
                            static_cast<uint32_t>(buf[3] & 0x3Fu);
        return cp >= 0x10000u && cp <= 0x10FFFFu;
    }
    return false;
}

} // namespace

std::string Utf8StreamDecoder::push_bytes(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size() + pending_len_);

    for (char ch : bytes) {
        const uint8_t b = static_cast<uint8_t>(ch);
        if (pending_len_ == 0) {
            if (b < 0x80u) {
                out.push_back(static_cast<char>(b));
            } else if (b >= 0xC2u && b <= 0xDFu) {
                pending_[0] = b;
                pending_len_ = 1;
                expected_len_ = 2;
            } else if (b >= 0xE0u && b <= 0xEFu) {
                pending_[0] = b;
                pending_len_ = 1;
                expected_len_ = 3;
            } else if (b >= 0xF0u && b <= 0xF4u) {
                pending_[0] = b;
                pending_len_ = 1;
                expected_len_ = 4;
            } else {
                append_replacement(out);
            }
            continue;
        }

        if (!is_continuation(b)) {
            // Current sequence was truncated/invalid; emit replacement and reprocess b.
            append_replacement(out);
            pending_len_ = 0;
            expected_len_ = 0;
            if (b < 0x80u) {
                out.push_back(static_cast<char>(b));
            } else if (b >= 0xC2u && b <= 0xDFu) {
                pending_[0] = b;
                pending_len_ = 1;
                expected_len_ = 2;
            } else if (b >= 0xE0u && b <= 0xEFu) {
                pending_[0] = b;
                pending_len_ = 1;
                expected_len_ = 3;
            } else if (b >= 0xF0u && b <= 0xF4u) {
                pending_[0] = b;
                pending_len_ = 1;
                expected_len_ = 4;
            } else {
                append_replacement(out);
            }
            continue;
        }

        pending_[pending_len_++] = b;
        if (pending_len_ == expected_len_) {
            if (is_valid_multibyte(pending_.data(), expected_len_)) {
                out.append(reinterpret_cast<const char*>(pending_.data()), expected_len_);
            } else {
                append_replacement(out);
            }
            pending_len_ = 0;
            expected_len_ = 0;
        }
    }
    return out;
}

std::string Utf8StreamDecoder::flush() {
    if (pending_len_ == 0) return {};
    pending_len_ = 0;
    expected_len_ = 0;
    return std::string("\xEF\xBF\xBD", 3);
}

void Utf8StreamDecoder::reset() noexcept {
    pending_len_ = 0;
    expected_len_ = 0;
}

void YvrTokenizer::clear() noexcept {
    loaded_ = false;
    vocab_count_ = 0;
    merge_count_ = 0;
    vocab_bytes_.clear();
    byte_to_token_.fill(-1);
    merges_.clear();
    specials_.clear();
    for (auto& bucket : specials_by_first_byte_) bucket.clear();
    is_special_.clear();
}

bool YvrTokenizer::load_from_memory(const uint8_t* data, size_t size, std::string* err) {
    clear();
    if (!data || size < 16) {
        if (err) *err = "YTOK section missing or truncated (< 16 bytes)";
        return false;
    }

    size_t cursor = 0;
    uint32_t magic = 0, vocab_count = 0, merge_count = 0, special_count = 0;
    if (!read_u32_le(data, size, cursor, magic) ||
        !read_u32_le(data, size, cursor, vocab_count) ||
        !read_u32_le(data, size, cursor, merge_count) ||
        !read_u32_le(data, size, cursor, special_count)) {
        if (err) *err = "Failed to read YTOK header";
        return false;
    }
    if (magic != YVR_TOKENIZER_MAGIC) {
        if (err) *err = "Invalid YTOK magic";
        return false;
    }
    if (vocab_count == 0 || vocab_count > 1000000u ||
        merge_count > 5000000u || special_count > 65536u) {
        if (err) *err = "YTOK counts exceed safe bounds";
        return false;
    }

    vocab_bytes_.resize(vocab_count);
    is_special_.assign(vocab_count, 0);
    byte_to_token_.fill(-1);

    for (uint32_t id = 0; id < vocab_count; ++id) {
        uint16_t byte_len = 0;
        if (!read_u16_le(data, size, cursor, byte_len)) {
            if (err) *err = "Truncated YTOK vocab entry length";
            clear();
            return false;
        }
        if (cursor > size || size - cursor < byte_len) {
            if (err) *err = "Truncated YTOK vocab entry bytes";
            clear();
            return false;
        }
        vocab_bytes_[id].assign(reinterpret_cast<const char*>(data + cursor), byte_len);
        cursor += byte_len;
        if (byte_len == 1) {
            const uint8_t b = static_cast<uint8_t>(vocab_bytes_[id][0]);
            if (byte_to_token_[b] < 0) {
                byte_to_token_[b] = static_cast<int32_t>(id);
            }
        }
    }

    merges_.reserve(static_cast<size_t>(merge_count) + 16);
    for (uint32_t rank = 0; rank < merge_count; ++rank) {
        uint32_t l_id = 0, r_id = 0, m_id = 0;
        if (!read_u32_le(data, size, cursor, l_id) ||
            !read_u32_le(data, size, cursor, r_id) ||
            !read_u32_le(data, size, cursor, m_id)) {
            if (err) *err = "Truncated YTOK merge entry";
            clear();
            return false;
        }
        if (l_id >= vocab_count || r_id >= vocab_count || m_id >= vocab_count) {
            if (err) *err = "YTOK merge token ID out of range";
            clear();
            return false;
        }
        const uint64_t key = pair_key(l_id, r_id);
        if (merges_.find(key) == merges_.end()) {
            merges_.emplace(key, MergeValue{rank, m_id});
        }
    }

    specials_.reserve(special_count);
    for (uint32_t s = 0; s < special_count; ++s) {
        uint32_t tid = 0;
        uint16_t str_len = 0;
        if (!read_u32_le(data, size, cursor, tid) ||
            !read_u16_le(data, size, cursor, str_len)) {
            if (err) *err = "Truncated YTOK special token entry";
            clear();
            return false;
        }
        if (cursor > size || size - cursor < str_len) {
            if (err) *err = "Truncated YTOK special token bytes";
            clear();
            return false;
        }
        std::string txt(reinterpret_cast<const char*>(data + cursor), str_len);
        cursor += str_len;
        if (tid < vocab_count) {
            is_special_[tid] = 1;
            if (vocab_bytes_[tid].empty()) {
                vocab_bytes_[tid] = txt;
            }
        }
        if (!txt.empty() && tid < static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            specials_.push_back(SpecialToken{static_cast<int32_t>(tid), std::move(txt)});
        }
    }

    // Build first-byte buckets sorted longest-first for greedy exact special matching.
    std::sort(specials_.begin(), specials_.end(), [](const SpecialToken& a, const SpecialToken& b) {
        return a.text.size() > b.text.size();
    });
    for (size_t i = 0; i < specials_.size(); ++i) {
        const uint8_t fb = static_cast<uint8_t>(specials_[i].text[0]);
        specials_by_first_byte_[fb].push_back(i);
    }

    vocab_count_ = vocab_count;
    merge_count_ = merge_count;
    loaded_ = true;
    return true;
}

void YvrTokenizer::encode_bpe_segment(std::string_view segment, std::vector<int32_t>& out) const {
    if (segment.empty()) return;

    const size_t n = segment.size();
    std::vector<int32_t> tok;
    tok.reserve(n);
    for (char ch : segment) {
        const uint8_t b = static_cast<uint8_t>(ch);
        const int32_t tid = byte_to_token_[b];
        if (tid >= 0) {
            tok.push_back(tid);
        }
    }
    const size_t len = tok.size();
    if (len == 0) return;
    if (len == 1 || merges_.empty()) {
        out.insert(out.end(), tok.begin(), tok.end());
        return;
    }

    std::vector<int32_t> prev(len);
    std::vector<int32_t> next(len);
    std::vector<uint8_t> alive(len, 1);
    for (size_t i = 0; i < len; ++i) {
        prev[i] = static_cast<int32_t>(i) - 1;
        next[i] = (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1;
    }

    struct HeapItem {
        uint32_t rank;
        int32_t pos;
        uint32_t left_id;
        uint32_t right_id;
        bool operator>(const HeapItem& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return pos > o.pos;
        }
    };

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    auto push_pair = [&](int32_t p) {
        if (p < 0 || !alive[p]) return;
        const int32_t np = next[p];
        if (np < 0 || !alive[np]) return;
        const uint32_t l = static_cast<uint32_t>(tok[p]);
        const uint32_t r = static_cast<uint32_t>(tok[np]);
        const auto it = merges_.find(pair_key(l, r));
        if (it != merges_.end()) {
            pq.push(HeapItem{it->second.rank, p, l, r});
        }
    };

    for (size_t i = 0; i + 1 < len; ++i) {
        push_pair(static_cast<int32_t>(i));
    }

    while (!pq.empty()) {
        const HeapItem top = pq.top();
        pq.pop();
        const int32_t p = top.pos;
        if (!alive[p]) continue;
        const int32_t np = next[p];
        if (np < 0 || !alive[np]) continue;
        if (static_cast<uint32_t>(tok[p]) != top.left_id ||
            static_cast<uint32_t>(tok[np]) != top.right_id) {
            continue;
        }
        const auto it = merges_.find(pair_key(top.left_id, top.right_id));
        if (it == merges_.end()) continue;

        tok[p] = static_cast<int32_t>(it->second.merged_id);
        alive[np] = 0;
        const int32_t nnp = next[np];
        next[p] = nnp;
        if (nnp >= 0) prev[nnp] = p;

        push_pair(prev[p]);
        push_pair(p);
    }

    int32_t cur = 0;
    while (cur >= 0 && !alive[cur]) cur = next[cur];
    for (size_t i = 0; i < len; ++i) {
        if (alive[i]) {
            cur = static_cast<int32_t>(i);
            break;
        }
    }
    while (cur >= 0) {
        if (alive[cur]) out.push_back(tok[cur]);
        cur = next[cur];
    }
}

std::vector<int32_t> YvrTokenizer::encode(std::string_view text, bool add_bos, int32_t bos_id) const {
    std::vector<int32_t> out;
    if (!loaded_) return out;
    out.reserve(text.size() + (add_bos ? 1 : 0));
    if (add_bos && bos_id >= 0 && static_cast<uint32_t>(bos_id) < vocab_count_) {
        out.push_back(bos_id);
    }

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        const uint8_t fb = static_cast<uint8_t>(text[pos]);
        const auto& bucket = specials_by_first_byte_[fb];
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (size_t idx : bucket) {
            const auto& sp = specials_[idx];
            if (text.size() - pos >= sp.text.size() &&
                text.compare(pos, sp.text.size(), sp.text) == 0) {
                matched_id = sp.id;
                matched_len = sp.text.size();
                break;
            }
        }
        if (matched_len > 0) {
            if (pos > seg_start) {
                encode_bpe_segment(text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (pos > seg_start) {
        encode_bpe_segment(text.substr(seg_start, pos - seg_start), out);
    }
    return out;
}

std::string_view YvrTokenizer::decode_token(int32_t id) const noexcept {
    if (!loaded_ || id < 0 || static_cast<uint32_t>(id) >= vocab_count_) {
        return {};
    }
    return vocab_bytes_[static_cast<size_t>(id)];
}

bool YvrTokenizer::is_special_token(int32_t id) const noexcept {
    if (!loaded_ || id < 0 || static_cast<uint32_t>(id) >= vocab_count_) {
        return false;
    }
    return is_special_[static_cast<size_t>(id)] != 0;
}

std::string YvrTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    Utf8StreamDecoder decoder;
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (skip_special && is_special_token(id)) continue;
        out.append(decoder.push_bytes(decode_token(id)));
    }
    out.append(decoder.flush());
    return out;
}

std::string YvrTokenizer::decode_token_streaming(int32_t id, Utf8StreamDecoder& state,
                                                 bool skip_special) const {
    if (skip_special && is_special_token(id)) return {};
    return state.push_bytes(decode_token(id));
}

} // namespace yaver
