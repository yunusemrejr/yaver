#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yaver {

struct KvRingConfig {
    uint32_t num_layers = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t sink_tokens = 64;
    uint32_t ring_capacity = 4096;
    uint32_t loop_start_layer = 0;
    uint32_t loop_end_layer = 0;
    uint32_t max_loop_steps = 2;
    float rope_theta = 5000000.0f;
    std::vector<uint8_t> no_rope_layers; // 1 = RoPE, 0 = NoPE
};

struct KvSlotMeta {
    uint32_t sink_len = 0;
    uint32_t ring_len = 0;
    uint32_t ring_head = 0;
    uint64_t evicted_count = 0;
    uint64_t total_pushed = 0;
};

struct KvRingSnapshot {
    uint64_t lineage = 0;
    uint32_t num_layers = 0;
    uint32_t sink_capacity = 0;
    uint32_t ring_capacity = 0;
    int64_t next_logical_pos = 0;
    std::vector<KvSlotMeta> slots;
};

// O(1)-RAM Continuous KV Cache:
// - Fixed attention sink slots (never evicted) + circular rolling ring slots.
// - Stores PRE-RoPE K and raw V for RoPE layers, and direct K/V for NoPE layers.
// - Separate per-step KV slots (0 and 1) for looped layers [loop_start, loop_end).
class ContinuousKvRing {
    static constexpr uint32_t kPageTokens = 16;
    struct Page {
        explicit Page(size_t dim) : data(2 * kPageTokens * dim) {}
        std::vector<uint16_t> data; // F16 keys followed by values
        int64_t pos[kPageTokens]{};
    };
    struct SlotBuffer {
        KvSlotMeta meta;
        std::vector<std::shared_ptr<Page>> pages;
    };

public:
    // In-process checkpoints retain the original pages across ring overwrites.
    // Only a page being written after a checkpoint or loop sync is copied.
    class Checkpoint {
        friend class ContinuousKvRing;
        uint64_t generation = 0;
        int64_t next_pos = 0;
        std::vector<SlotBuffer> slots;
    };
    Checkpoint checkpoint() const;
    bool restore(const Checkpoint& checkpoint);

    bool init(const KvRingConfig& cfg);
    void clear() noexcept; // release pages, retain the bounded page tables

    bool is_initialized() const noexcept { return initialized_; }
    bool is_rope_layer(uint32_t layer) const noexcept;
    bool is_looped_layer(uint32_t layer) const noexcept;
    uint32_t num_slots_for_layer(uint32_t layer) const noexcept;

    uint32_t sink_capacity() const noexcept { return cfg_.sink_tokens; }
    uint32_t ring_capacity() const noexcept { return cfg_.ring_capacity; }
    uint32_t total_slot_capacity() const noexcept { return cfg_.sink_tokens + cfg_.ring_capacity; }
    uint32_t kv_dim() const noexcept { return kv_dim_; }
    float rope_theta() const noexcept { return cfg_.rope_theta; }

    int64_t next_logical_pos() const noexcept { return next_logical_pos_; }
    void set_next_logical_pos(int64_t pos) noexcept { next_logical_pos_ = pos; }
    void advance_logical_pos() noexcept { ++next_logical_pos_; }

    // Append PRE-RoPE K (for RoPE layers) / direct K (for NoPE layers) and raw V.
    void append(uint32_t layer, uint32_t step_slot, int64_t logical_pos,
                const float* k_raw, const float* v_raw);

    // Overwrite the most recently appended entry in-place (COW-safe) without changing metadata.
    void overwrite_last(uint32_t layer, uint32_t step_slot, int64_t logical_pos,
                        const float* k_raw, const float* v_raw);

    // Number of active KV entries (sink_len + ring_len) for a (layer, step_slot).
    uint32_t active_len(uint32_t layer, uint32_t step_slot) const noexcept;
    uint32_t sink_len(uint32_t layer, uint32_t step_slot) const noexcept;
    uint32_t ring_len(uint32_t layer, uint32_t step_slot) const noexcept;
    uint64_t evicted_count(uint32_t layer, uint32_t step_slot) const noexcept;
    bool has_evictions(uint32_t layer, uint32_t step_slot) const noexcept;
    uint64_t total_pushed(uint32_t layer, uint32_t step_slot) const noexcept;

    // Fast hot-path F16 accessor (zero dequantization copy; halves KV RAM & doubles attention bandwidth).
    bool get_entry_f16(uint32_t layer, uint32_t step_slot, uint32_t idx,
                       const uint16_t*& k_out, const uint16_t*& v_out,
                       int64_t& logical_pos_out, int& effective_rope_pos_out) const noexcept;

    // Backward-compatible F32 accessor (dequantizes the requested entry into thread-local storage).
    bool get_entry(uint32_t layer, uint32_t step_slot, uint32_t idx,
                   const float*& k_out, const float*& v_out,
                   int64_t& logical_pos_out, int& effective_rope_pos_out) const noexcept;

    // Effective RoPE position for a query at `q_logical_pos` relative to the current window.
    int effective_query_pos(uint32_t layer, uint32_t step_slot, int64_t q_logical_pos) const noexcept;

    // SO(2)-ready key RoPE position for the next entry to be appended.
    int64_t next_key_rope_pos(uint32_t layer, uint32_t step_slot, int64_t logical_pos) const noexcept;

    // Compact metadata snapshot/restore for single-entity continuity
    KvRingSnapshot snapshot_metadata() const;
    bool restore_metadata(const KvRingSnapshot& snap);
    bool rollback_to(const KvRingSnapshot& snap);
    bool keep_prefix_since(const KvRingSnapshot& pre_snap, uint32_t keep_tokens);
    void sync_slot_from_zero(uint32_t layer, uint32_t dst_slot);
    void sync_slot_tail_from_zero(uint32_t layer, uint32_t dst_slot);
    bool save_metadata(const std::string& path) const;
    bool load_metadata(const std::string& path);

    size_t memory_bytes() const noexcept;

private:
    uint64_t lineage_ = 0;
    uint64_t generation_ = 0;

    const SlotBuffer* get_slot(uint32_t layer, uint32_t step_slot) const noexcept;
    SlotBuffer* get_slot_mut(uint32_t layer, uint32_t step_slot) noexcept;
    uint32_t physical_index(const SlotBuffer& s, uint32_t logical_idx) const noexcept;
    int64_t oldest_ring_pos(const SlotBuffer& s) const noexcept;

    bool initialized_ = false;
    KvRingConfig cfg_;
    uint32_t kv_dim_ = 0;
    uint32_t total_cap_ = 0;
    int64_t next_logical_pos_ = 0;
    std::vector<uint32_t> layer_slot_offset_;
    std::vector<uint32_t> layer_slot_count_;
    std::vector<SlotBuffer> slots_;
};

} // namespace yaver
