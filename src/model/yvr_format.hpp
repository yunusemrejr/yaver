#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace yaver {

inline constexpr uint64_t YVR_ALIGN = 64;
inline constexpr char YVR_MODEL_MAGIC[8] = {'Y', 'V', 'R', '1', 'M', 'O', 'D', '\0'};
inline constexpr char YVR_LORA_MAGIC[8] = {'Y', 'V', 'R', '1', 'L', 'O', 'R', '\0'};
inline constexpr uint32_t YVR_TOKENIZER_MAGIC = 0x59544F4Bu; // "YTOK"
inline constexpr uint32_t YVR_VERSION = 1;

// YvrHeader::flags bits
inline constexpr uint32_t YVR_FLAG_LOOP_CORE = 1u << 0;
inline constexpr uint32_t YVR_FLAG_NEURAL_ENGINES = 1u << 1;
inline constexpr uint32_t YVR_FLAG_TOKENIZER = 1u << 2;

enum class YvrDType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
};

#pragma pack(push, 1)

// 18 bytes: 2B f16 scale + 16B packed 4-bit nibbles (lo = elem j+8, hi = elem j+16+8)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};

// 34 bytes: 2B f16 scale + 32B signed int8 quants
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

// 4096 bytes (.yvr v1 header)
// Note: pad1 makes the 4-byte alignment gap before metadata_offset explicit so the
// layout matches the unpacked C++ struct in docs/YVR_FORMAT.md (metadata_offset at 184,
// pre-reserved size 248) regardless of compiler packing flags.
struct YvrHeader {
    char magic[8];               // "YVR1MOD\0"
    uint32_t version;            // 1
    uint32_t flags;              // bit0=loop_core, bit1=neural_engines, bit2=tokenizer
    uint32_t vocab_size;         // 128256
    uint32_t hidden_size;        // 2048
    uint32_t intermediate_size;  // 11008
    uint32_t num_layers;         // 36
    uint32_t num_heads;          // 16
    uint32_t num_kv_heads;       // 4
    uint32_t head_dim;           // 128
    uint32_t max_context;        // 4096
    uint32_t sink_tokens;        // 64
    float rms_norm_eps;          // 1e-6f
    float rope_theta;            // 5000000.0f
    uint8_t no_rope_layers[64];  // 1 = RoPE, 0 = NoPE (SmolLM3 3:1 pattern)
    uint32_t loop_start_layer;   // 14
    uint32_t loop_end_layer;     // 20 (exclusive -> layers 14..19)
    uint32_t max_loop_steps;     // 2 (T in {1, 2})
    int32_t bos_id;              // 128000
    int32_t eos_id;              // 128012 (<|im_end|>)
    int32_t im_start_id;         // 128011
    int32_t im_end_id;           // 128012
    int32_t think_start_id;      // 128002
    int32_t think_end_id;        // 128003
    int32_t tool_call_start_id;  // 128015
    int32_t tool_call_end_id;    // 128016
    int32_t tool_resp_start_id;  // 128013
    int32_t tool_resp_end_id;    // 128014
    uint32_t pad0;
    uint32_t pad1;               // explicit 8-byte alignment before metadata_offset (offset 184)
    uint64_t metadata_offset;
    uint64_t metadata_size;
    uint64_t tokenizer_offset;
    uint64_t tokenizer_size;
    uint64_t tensor_index_offset;
    uint64_t tensor_count;
    uint64_t tensor_data_offset;
    uint64_t total_file_size;
    uint8_t reserved[4096 - 248];
};

// 128 bytes (shared by .yvr and .ylora)
struct YvrTensorEntry {
    char name[64];
    uint32_t dtype;      // YvrDType
    uint32_t ndim;       // 1..4
    uint32_t shape[4];   // [out_dim, in_dim, ...]
    uint64_t offset;     // absolute byte offset in file (64-byte aligned)
    uint64_t nbytes;     // payload size in bytes
    uint8_t reserved[24];
};

// 512 bytes (.ylora v1 header; packed so tensor_index_offset is at 204, matching export_yvr.py)
struct YloraHeader {
    char magic[8];               // "YVR1LOR\0"
    uint32_t version;            // 1
    char name[48];
    char description[128];
    uint32_t rank;               // 16
    float alpha;                 // 32.0f
    uint32_t num_layers;         // 36
    uint32_t tensor_count;
    uint64_t tensor_index_offset;
    uint64_t tensor_data_offset;
    uint8_t reserved[512 - 220];
};

#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(YvrHeader) == 4096, "YvrHeader must be 4096 bytes");
static_assert(offsetof(YvrHeader, metadata_offset) == 184, "YvrHeader::metadata_offset must be at 184");
static_assert(offsetof(YvrHeader, total_file_size) == 240, "YvrHeader::total_file_size must be at 240");
static_assert(sizeof(YvrTensorEntry) == 128, "YvrTensorEntry must be 128 bytes");
static_assert(offsetof(YvrTensorEntry, offset) == 88, "YvrTensorEntry::offset must be at 88");
static_assert(sizeof(YloraHeader) == 512, "YloraHeader must be 512 bytes");
static_assert(offsetof(YloraHeader, tensor_index_offset) == 204, "YloraHeader::tensor_index_offset must be at 204");
static_assert(offsetof(YloraHeader, tensor_data_offset) == 212, "YloraHeader::tensor_data_offset must be at 212");

inline constexpr uint64_t yvr_align64(uint64_t n) noexcept {
    return (n + (YVR_ALIGN - 1)) & ~(YVR_ALIGN - 1);
}

inline constexpr std::string_view yvr_dtype_name(uint32_t dtype) noexcept {
    switch (static_cast<YvrDType>(dtype)) {
        case YvrDType::F32:  return "F32";
        case YvrDType::F16:  return "F16";
        case YvrDType::Q8_0: return "Q8_0";
        case YvrDType::Q4_0: return "Q4_0";
        default:             return "UNKNOWN";
    }
}

inline bool yvr_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool yvr_checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool yvr_range_in_bounds(uint64_t offset, uint64_t size, uint64_t total) noexcept {
    uint64_t end = 0;
    return yvr_checked_add_u64(offset, size, end) && end <= total;
}

inline bool yvr_tensor_expected_bytes(uint32_t dtype, uint64_t num_elems, uint64_t& out_bytes) noexcept {
    switch (static_cast<YvrDType>(dtype)) {
        case YvrDType::F32:
            return yvr_checked_mul_u64(num_elems, 4u, out_bytes);
        case YvrDType::F16:
            return yvr_checked_mul_u64(num_elems, 2u, out_bytes);
        case YvrDType::Q8_0: {
            if ((num_elems % 32u) != 0) return false;
            return yvr_checked_mul_u64(num_elems / 32u, sizeof(BlockQ8_0), out_bytes);
        }
        case YvrDType::Q4_0: {
            if ((num_elems % 32u) != 0) return false;
            return yvr_checked_mul_u64(num_elems / 32u, sizeof(BlockQ4_0), out_bytes);
        }
        default:
            return false;
    }
}

// IEEE 754 binary16 <-> binary32 conversion helpers (F16C hardware path when available)
inline float yvr_f16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__) && defined(__AVX2__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 0;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                ++e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = 127u - 15u - e + 1u;
            bits = sign | (f_exp << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = exp + (127u - 15u);
        bits = sign | (f_exp << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

inline uint16_t yvr_f32_to_f16(float f) noexcept {
#if defined(__F16C__) && defined(__AVX2__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    const uint32_t rounded = mant + 0x00001000u;
    uint32_t e = static_cast<uint32_t>(exp);
    if (rounded & 0x00800000u) {
        mant = 0;
        ++e;
        if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    } else {
        mant = rounded;
    }
    return static_cast<uint16_t>(sign | (e << 10) | (mant >> 13));
#endif
}

inline int yvr_clamp_threads(int requested) noexcept {
    if (requested <= 0) return 1;
    if (requested > 6) return 6; // Bounded default for Ryzen 5 7530U (6 physical cores)
    return requested;
}

} // namespace yaver
