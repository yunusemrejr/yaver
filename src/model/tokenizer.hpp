#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver {

// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across tokens.
class Utf8StreamDecoder {
public:
    std::string push_bytes(std::string_view bytes);
    std::string flush();
    void reset() noexcept;
    bool has_pending() const noexcept { return pending_len_ > 0; }

private:
    std::array<uint8_t, 4> pending_{};
    size_t pending_len_ = 0;
    size_t expected_len_ = 0;
};

class YvrTokenizer {
public:
    bool load_from_memory(const uint8_t* data, size_t size, std::string* err = nullptr);
    void clear() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    uint32_t vocab_size() const noexcept { return vocab_count_; }
    uint32_t merge_count() const noexcept { return merge_count_; }
    uint32_t special_count() const noexcept { return static_cast<uint32_t>(specials_.size()); }

    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, int32_t bos_id = -1) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string_view decode_token(int32_t id) const noexcept;
    std::string decode_token_streaming(int32_t id, Utf8StreamDecoder& state,
                                       bool skip_special = false) const;
    bool is_special_token(int32_t id) const noexcept;

private:
    struct SpecialToken {
        int32_t id = -1;
        std::string text;
    };

    struct MergeValue {
        uint32_t rank = 0;
        uint32_t merged_id = 0;
    };

    static inline uint64_t pair_key(uint32_t left, uint32_t right) noexcept {
        return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
    }

    void encode_bpe_segment(std::string_view segment, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    uint32_t vocab_count_ = 0;
    uint32_t merge_count_ = 0;

    std::vector<std::string> vocab_bytes_;
    std::array<int32_t, 256> byte_to_token_{};
    std::unordered_map<uint64_t, MergeValue> merges_;
    std::vector<SpecialToken> specials_;
    std::array<std::vector<size_t>, 256> specials_by_first_byte_;
    std::vector<uint8_t> is_special_;
};

} // namespace yaver
