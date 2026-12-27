#pragma once

#include "model/yvr_format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace yaver {

enum class LoraProjId : uint32_t {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    GATE = 4,
    UP = 5,
    DOWN = 6,
    COUNT = 7,
};

struct LoraMatrixRef {
    const void* data = nullptr;
    uint32_t dtype = static_cast<uint32_t>(YvrDType::Q8_0);
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t padded_cols = 0; // actual stored columns per row (rounded up to 32 for Q8_0)
};

struct LoraProjPair {
    LoraMatrixRef A; // [rank, in_dim]
    LoraMatrixRef B; // [out_dim, rank]
    bool present() const noexcept { return A.data != nullptr && B.data != nullptr; }
};

class YloraAdapter {
public:
    YloraAdapter() = default;
    ~YloraAdapter();

    YloraAdapter(const YloraAdapter&) = delete;
    YloraAdapter& operator=(const YloraAdapter&) = delete;
    YloraAdapter(YloraAdapter&& other) noexcept;
    YloraAdapter& operator=(YloraAdapter&& other) noexcept;

    bool load(const std::string& path, std::string* err = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept { return mmap_ptr_ != nullptr; }
    const std::string& path() const noexcept { return path_; }
    const std::string& name() const noexcept { return name_; }
    const std::string& description() const noexcept { return description_; }
    uint32_t rank() const noexcept { return rank_; }
    float alpha() const noexcept { return alpha_; }
    float scale() const noexcept { return (rank_ > 0) ? (alpha_ / static_cast<float>(rank_)) : 0.0f; }
    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t tensor_count() const noexcept { return tensor_count_; }

    const LoraProjPair* get(uint32_t layer, LoraProjId proj) const noexcept;

private:
    std::string path_;
    std::string name_;
    std::string description_;
    uint8_t* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    uint32_t rank_ = 0;
    float alpha_ = 0.0f;
    uint32_t num_layers_ = 0;
    uint32_t tensor_count_ = 0;
    std::vector<LoraProjPair> table_; // size = num_layers_ * LoraProjId::COUNT
};

struct LoraStatus {
    std::string name;
    std::string description;
    std::string path;
    uint32_t rank = 0;
    float alpha = 0.0f;
    float scale = 0.0f;
    float weight = 0.0f;
    float auto_weight = 0.0f;
    bool overridden = false;
};

class DynamicLoraBank {
public:
    bool load_adapter(const std::string& path, std::string* err = nullptr);
    size_t load_directory(const std::string& dir_path, std::vector<std::string>* errors = nullptr);
    bool unload_adapter(std::string_view name);
    void clear();

    bool set_override(std::string_view name, float weight);
    bool clear_override(std::string_view name);
    void clear_all_overrides();

    bool set_weight(std::string_view name, float weight);
    // Maps RouterEngine's 4 slots: [0]=tools, [1]=code, [2]=multilingual, [3]=verify
    void set_auto_weights(const std::array<float, 4>& router_weights);

    std::vector<LoraStatus> snapshot() const;
    size_t adapter_count() const;
    float get_weight(std::string_view name) const;
    std::array<float, 4> get_router_slot_weights() const;

    // Parallel weighted delta injection: y += sum_k (w_k * scale_k) * B_k(A_k x)
    void apply_delta(uint32_t layer, LoraProjId proj,
                     const BlockQ8_0* x_q8, const float* x_f32, int in_dim,
                     float* y, int out_dim,
                     float* scratch_mid, int scratch_cap,
                     BlockQ8_0* scratch_mid_q8, int scratch_q8_cap) const;

private:
    struct Slot {
        std::unique_ptr<YloraAdapter> adapter;
        float auto_weight = 0.0f;
        float override_weight = 0.0f;
        bool overridden = false;
        int router_slot = -1; // 0..3 if matched to tools/code/multilingual/verify

        float effective_weight() const noexcept {
            return overridden ? override_weight : auto_weight;
        }
    };

    static int classify_router_slot(std::string_view name) noexcept;

    mutable std::mutex mu_;
    std::vector<Slot> slots_;
};

} // namespace yaver
