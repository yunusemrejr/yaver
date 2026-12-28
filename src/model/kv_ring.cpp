#include "model/kv_ring.hpp"

#include "model/quant_avx2.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>

namespace yaver {
namespace {

inline constexpr char KV_META_MAGIC[8] = {'Y', 'K', 'V', 'M', 'E', 'T', 'A', '2'};

// Metadata alone only identifies a prefix of a still-live cache. A reset,
// branch change or loop-slot replacement invalidates all older cursors.
uint64_t new_lineage() noexcept {
    static std::atomic<uint64_t> id{static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count())};
    return id.fetch_add(1, std::memory_order_relaxed);
}

} // namespace

bool ContinuousKvRing::init(const KvRingConfig& cfg) {
    initialized_ = false;
    slots_.clear();
    layer_slot_offset_.clear();
    layer_slot_count_.clear();
    next_logical_pos_ = 0;

    if (cfg.num_layers == 0 || cfg.num_layers > 64 || cfg.max_loop_steps > 64 || cfg.num_kv_heads == 0 || cfg.head_dim == 0 || cfg.ring_capacity == 0) {
        return false;
    }
    const uint64_t kv_dim64 = static_cast<uint64_t>(cfg.num_kv_heads) * cfg.head_dim;
    const uint64_t total_cap64 = static_cast<uint64_t>(cfg.sink_tokens) + cfg.ring_capacity;
    if (kv_dim64 > 65536u || total_cap64 > 131072u) {
        return false;
    }

    cfg_ = cfg;
    if (cfg_.max_loop_steps == 0) cfg_.max_loop_steps = 1;
    if (cfg_.no_rope_layers.size() < cfg_.num_layers) {
        cfg_.no_rope_layers.resize(cfg_.num_layers, 1);
    }

    kv_dim_ = static_cast<uint32_t>(kv_dim64);
    total_cap_ = static_cast<uint32_t>(total_cap64);

    layer_slot_offset_.resize(cfg_.num_layers, 0);
    layer_slot_count_.resize(cfg_.num_layers, 1);

    uint32_t total_slots = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        layer_slot_offset_[l] = total_slots;
        const bool looped = (cfg_.loop_end_layer > cfg_.loop_start_layer) &&
                            (l >= cfg_.loop_start_layer && l < cfg_.loop_end_layer);
        const uint32_t cnt = looped ? cfg_.max_loop_steps : 1u;
        layer_slot_count_[l] = cnt;
        total_slots += cnt;
    }

    generation_ = lineage_ = new_lineage();
    slots_.resize(total_slots);
    for (auto& s : slots_) {
        s.pages.resize((total_cap_ + kPageTokens - 1) / kPageTokens);
    }

    initialized_ = true;
    return true;
}

void ContinuousKvRing::clear() noexcept {
    next_logical_pos_ = 0;
    generation_ = lineage_ = new_lineage();
    for (auto& s : slots_) {
        s.meta = KvSlotMeta{};
        for (auto& page : s.pages) page.reset();
    }
}

bool ContinuousKvRing::is_rope_layer(uint32_t layer) const noexcept {
    if (layer >= cfg_.no_rope_layers.size()) return true;
    return cfg_.no_rope_layers[layer] != 0;
}

bool ContinuousKvRing::is_looped_layer(uint32_t layer) const noexcept {
    return (cfg_.loop_end_layer > cfg_.loop_start_layer) &&
           (layer >= cfg_.loop_start_layer && layer < cfg_.loop_end_layer);
}

uint32_t ContinuousKvRing::num_slots_for_layer(uint32_t layer) const noexcept {
    if (layer >= layer_slot_count_.size()) return 0;
    return layer_slot_count_[layer];
}

const ContinuousKvRing::SlotBuffer* ContinuousKvRing::get_slot(uint32_t layer,
                                                              uint32_t step_slot) const noexcept {
    if (!initialized_ || layer >= cfg_.num_layers) return nullptr;
    const uint32_t cnt = layer_slot_count_[layer];
    const uint32_t clamped = (step_slot < cnt) ? step_slot : 0u;
    return &slots_[layer_slot_offset_[layer] + clamped];
}

ContinuousKvRing::SlotBuffer* ContinuousKvRing::get_slot_mut(uint32_t layer,
                                                             uint32_t step_slot) noexcept {
    if (!initialized_ || layer >= cfg_.num_layers) return nullptr;
    const uint32_t cnt = layer_slot_count_[layer];
    const uint32_t clamped = (step_slot < cnt) ? step_slot : 0u;
    return &slots_[layer_slot_offset_[layer] + clamped];
}

void ContinuousKvRing::append(uint32_t layer, uint32_t step_slot, int64_t logical_pos,
                              const float* k_raw, const float* v_raw) {
    SlotBuffer* s = get_slot_mut(layer, step_slot);
    if (!s || !k_raw || !v_raw) return;

    uint32_t phys = 0;
    if (s->meta.sink_len < cfg_.sink_tokens) {
        phys = s->meta.sink_len++;
    } else {
        phys = cfg_.sink_tokens + s->meta.ring_head;
        s->meta.ring_head = (s->meta.ring_head + 1u) % cfg_.ring_capacity;
        if (s->meta.ring_len < cfg_.ring_capacity) {
            ++s->meta.ring_len;
        } else {
            ++s->meta.evicted_count;
        }
    }
    ++s->meta.total_pushed;

    auto& page = s->pages[phys / kPageTokens];
    if (!page) page = std::make_shared<Page>(kv_dim_);
    else if (page.use_count() > 1) page = std::make_shared<Page>(*page);
    const uint32_t row = phys % kPageTokens;
    auto* key = page->data.data() + static_cast<size_t>(row) * kv_dim_;
    quant::f32_to_f16_avx2(k_raw, key, static_cast<int>(kv_dim_));
    quant::f32_to_f16_avx2(v_raw, key + kPageTokens * kv_dim_, static_cast<int>(kv_dim_));
    page->pos[row] = logical_pos;
}

uint32_t ContinuousKvRing::active_len(uint32_t layer, uint32_t step_slot) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    return s ? (s->meta.sink_len + s->meta.ring_len) : 0u;
}

uint32_t ContinuousKvRing::sink_len(uint32_t layer, uint32_t step_slot) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    return s ? s->meta.sink_len : 0u;
}

uint32_t ContinuousKvRing::ring_len(uint32_t layer, uint32_t step_slot) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    return s ? s->meta.ring_len : 0u;
}

uint64_t ContinuousKvRing::evicted_count(uint32_t layer, uint32_t step_slot) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    return s ? s->meta.evicted_count : 0u;
}

uint64_t ContinuousKvRing::total_pushed(uint32_t layer, uint32_t step_slot) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    return s ? s->meta.total_pushed : 0u;
}

uint32_t ContinuousKvRing::physical_index(const SlotBuffer& s, uint32_t logical_idx) const noexcept {
    if (logical_idx < s.meta.sink_len) {
        return logical_idx;
    }
    const uint32_t ring_idx = logical_idx - s.meta.sink_len;
    const uint32_t oldest = (s.meta.ring_head + cfg_.ring_capacity - s.meta.ring_len) % cfg_.ring_capacity;
    return cfg_.sink_tokens + ((oldest + ring_idx) % cfg_.ring_capacity);
}

int64_t ContinuousKvRing::oldest_ring_pos(const SlotBuffer& s) const noexcept {
    if (s.meta.ring_len == 0) return 0;
    const uint32_t oldest = (s.meta.ring_head + cfg_.ring_capacity - s.meta.ring_len) % cfg_.ring_capacity;
    const uint32_t phys = cfg_.sink_tokens + oldest;
    return s.pages[phys / kPageTokens]->pos[phys % kPageTokens];
}

bool ContinuousKvRing::get_entry_f16(uint32_t layer, uint32_t step_slot, uint32_t idx,
                                     const uint16_t*& k_out, const uint16_t*& v_out,
                                     int64_t& logical_pos_out, int& effective_rope_pos_out) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    if (!s) return false;
    const uint32_t total = s->meta.sink_len + s->meta.ring_len;
    if (idx >= total) return false;

    const uint32_t phys = physical_index(*s, idx);
    const Page& page = *s->pages[phys / kPageTokens];
    const uint32_t row = phys % kPageTokens;
    k_out = page.data.data() + static_cast<size_t>(row) * kv_dim_;
    v_out = k_out + kPageTokens * kv_dim_;
    logical_pos_out = page.pos[row];

    if (idx < s->meta.sink_len) {
        // Attention sinks remain anchored at positions [0, sink_len)
        effective_rope_pos_out = static_cast<int>(idx);
    } else {
        // Ring positions stay shifted relative to the oldest active ring token
        // so evicting older slots never corrupts pairwise relative distances.
        const int64_t base = oldest_ring_pos(*s);
        const int64_t rel = static_cast<int64_t>(s->meta.sink_len) + (logical_pos_out - base);
        effective_rope_pos_out = static_cast<int>(std::clamp<int64_t>(rel, 0, static_cast<int64_t>(total_cap_ * 2)));
    }
    return true;
}

bool ContinuousKvRing::get_entry(uint32_t layer, uint32_t step_slot, uint32_t idx,
                                 const float*& k_out, const float*& v_out,
                                 int64_t& logical_pos_out, int& effective_rope_pos_out) const noexcept {
    const uint16_t* kf = nullptr;
    const uint16_t* vf = nullptr;
    if (!get_entry_f16(layer, step_slot, idx, kf, vf, logical_pos_out, effective_rope_pos_out)) {
        return false;
    }
    thread_local std::vector<float> tl_k;
    thread_local std::vector<float> tl_v;
    if (tl_k.size() < kv_dim_) tl_k.resize(kv_dim_);
    if (tl_v.size() < kv_dim_) tl_v.resize(kv_dim_);
    quant::f16_to_f32_avx2(kf, tl_k.data(), static_cast<int>(kv_dim_));
    quant::f16_to_f32_avx2(vf, tl_v.data(), static_cast<int>(kv_dim_));
    k_out = tl_k.data();
    v_out = tl_v.data();
    return true;
}

int ContinuousKvRing::effective_query_pos(uint32_t layer, uint32_t step_slot,
                                          int64_t q_logical_pos) const noexcept {
    const SlotBuffer* s = get_slot(layer, step_slot);
    if (!s) return 0;
    if (s->meta.ring_len == 0) {
        return static_cast<int>(std::clamp<int64_t>(q_logical_pos, 0, static_cast<int64_t>(total_cap_ * 2)));
    }
    const int64_t base = oldest_ring_pos(*s);
    const int64_t rel = static_cast<int64_t>(s->meta.sink_len) + (q_logical_pos - base);
    return static_cast<int>(std::clamp<int64_t>(rel, 0, static_cast<int64_t>(total_cap_ * 2)));
}

KvRingSnapshot ContinuousKvRing::snapshot_metadata() const {
    KvRingSnapshot snap;
    snap.lineage = lineage_;
    snap.num_layers = cfg_.num_layers;
    snap.sink_capacity = cfg_.sink_tokens;
    snap.ring_capacity = cfg_.ring_capacity;
    snap.next_logical_pos = next_logical_pos_;
    snap.slots.reserve(slots_.size());
    for (const auto& s : slots_) {
        snap.slots.push_back(s.meta);
    }
    return snap;
}

ContinuousKvRing::Checkpoint ContinuousKvRing::checkpoint() const {
    Checkpoint c;
    c.generation = generation_;
    c.next_pos = next_logical_pos_;
    c.slots = slots_;
    return c;
}

bool ContinuousKvRing::restore(const Checkpoint& c) {
    if (!initialized_ || c.generation != generation_ ||
        c.slots.size() != slots_.size()) return false;
    lineage_ = new_lineage();
    slots_ = c.slots;
    next_logical_pos_ = c.next_pos;
    return true;
}

bool ContinuousKvRing::restore_metadata(const KvRingSnapshot& snap) {
    // A metadata file has no K/V payload. Never expose missing or overwritten rows.
    return rollback_to(snap);
}

bool ContinuousKvRing::rollback_to(const KvRingSnapshot& snap) {
    if (!initialized_) return false;
    if (snap.lineage != lineage_ || snap.num_layers != cfg_.num_layers ||
        snap.sink_capacity != cfg_.sink_tokens ||
        snap.ring_capacity != cfg_.ring_capacity ||
        snap.slots.size() != slots_.size()) {
        return false;
    }
    if (snap.next_logical_pos < 0 || snap.next_logical_pos > next_logical_pos_) {
        return false;
    }
    for (size_t i = 0; i < slots_.size(); ++i) {
        const auto& m = snap.slots[i];
        const auto& cur = slots_[i].meta;
        if (m.sink_len > cfg_.sink_tokens ||
            m.ring_len > cfg_.ring_capacity ||
            m.ring_head >= cfg_.ring_capacity) {
            return false;
        }
        if (cur.total_pushed < m.total_pushed) return false;
        const uint64_t sink = std::min<uint64_t>(m.total_pushed, cfg_.sink_tokens);
        const uint64_t rolling = m.total_pushed - sink;
        if (m.sink_len != sink || m.ring_len != std::min<uint64_t>(rolling, cfg_.ring_capacity) ||
            m.ring_head != rolling % cfg_.ring_capacity || m.evicted_count != rolling - m.ring_len) return false;
        if (cur.evicted_count != m.evicted_count) return false;
    }
    lineage_ = new_lineage();
    next_logical_pos_ = snap.next_logical_pos;
    for (size_t i = 0; i < slots_.size(); ++i) {
        slots_[i].meta = snap.slots[i];
    }
    return true;
}

void ContinuousKvRing::sync_slot_from_zero(uint32_t layer, uint32_t dst_slot) {
    if (!initialized_ || layer >= cfg_.num_layers || dst_slot == 0) return;
    if (dst_slot >= layer_slot_count_[layer]) return;
    const SlotBuffer& src = slots_[layer_slot_offset_[layer]];
    SlotBuffer& dst = slots_[layer_slot_offset_[layer] + dst_slot];
    lineage_ = new_lineage();
    dst = src;
}

bool ContinuousKvRing::save_metadata(const std::string& path) const {
    if (!initialized_) return false;
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    const KvRingSnapshot snap = snapshot_metadata();
    const uint32_t slot_count = static_cast<uint32_t>(snap.slots.size());
    out.write(KV_META_MAGIC, sizeof(KV_META_MAGIC));
    out.write(reinterpret_cast<const char*>(&snap.lineage), sizeof(snap.lineage));
    out.write(reinterpret_cast<const char*>(&snap.num_layers), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&snap.sink_capacity), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&snap.ring_capacity), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&slot_count), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&snap.next_logical_pos), sizeof(int64_t));
    if (slot_count > 0) {
        out.write(reinterpret_cast<const char*>(snap.slots.data()),
                  static_cast<std::streamsize>(slot_count * sizeof(KvSlotMeta)));
    }
    out.flush();
    if (!out) return false;
    out.close();
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool ContinuousKvRing::load_metadata(const std::string& path) {
    if (!initialized_) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char magic[8]{};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, KV_META_MAGIC, sizeof(KV_META_MAGIC)) != 0) return false;

    KvRingSnapshot snap;
    uint32_t slot_count = 0;
    in.read(reinterpret_cast<char*>(&snap.lineage), sizeof(snap.lineage));
    in.read(reinterpret_cast<char*>(&snap.num_layers), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&snap.sink_capacity), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&snap.ring_capacity), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&slot_count), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&snap.next_logical_pos), sizeof(int64_t));
    if (!in || slot_count != slots_.size()) return false;

    snap.slots.resize(slot_count);
    if (slot_count > 0) {
        in.read(reinterpret_cast<char*>(snap.slots.data()),
                static_cast<std::streamsize>(slot_count * sizeof(KvSlotMeta)));
        if (!in) return false;
    }
    return restore_metadata(snap);
}

size_t ContinuousKvRing::memory_bytes() const noexcept {
    size_t total = 0;
    // The same physical page can back several loop slots. Each is counted once.
    for (uint32_t layer = 0; layer < cfg_.num_layers && initialized_; ++layer) {
        const auto offset = layer_slot_offset_[layer];
        for (uint32_t slot = 0; slot < layer_slot_count_[layer]; ++slot) {
            const auto& pages = slots_[offset + slot].pages;
            for (size_t i = 0; i < pages.size(); ++i) {
                if (!pages[i]) continue;
                bool shared = false;
                for (uint32_t prev = 0; prev < slot; ++prev) {
                    if (slots_[offset + prev].pages[i] == pages[i]) {
                        shared = true;
                        break;
                    }
                }
                if (!shared) total += pages[i]->data.size() * sizeof(uint16_t) + sizeof(Page::pos);
            }
        }
    }
    return total;
}

} // namespace yaver
