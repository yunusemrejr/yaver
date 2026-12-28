#include "model/engine.hpp"

#include "model/compute_pool.hpp"
#include "model/quant_avx2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace yaver {
namespace {

std::string bounded_name(const char* s, size_t max_len) {
    size_t len = 0;
    while (len < max_len && s[len] != '\0') ++len;
    return std::string(s, len);
}

inline float silu_scalar(float x) noexcept {
    if (x >= 88.0f) return x;
    if (x <= -88.0f) return 0.0f;
    return x / (1.0f + std::exp(-x));
}

} // namespace

YaverModelEngine::~YaverModelEngine() {
    unload();
}

void YaverModelEngine::unload() noexcept {
    if (mmap_ptr_) {
        ::munmap(mmap_ptr_, mmap_size_);
        mmap_ptr_ = nullptr;
        mmap_size_ = 0;
    }
    tensor_map_.clear();
    embed_tokens_ = nullptr;
    final_norm_ = nullptr;
    layers_.clear();
    loop_core_ = LoopCoreWeights{};
    rope_table_.clear();
    tanh_gate_alpha_.clear();
    tokenizer_.clear();
    engines_.clear();
    kv_ring_.clear();
    metadata_json_.clear();
    header_ = YvrHeader{};
    last_error_.clear();
    pooled_count_ = 0;
    recent_tokens_.clear();
    state_ = EngineState::UNLOADED;
    telemetry_ = EngineTelemetry{};
}

const YaverModelEngine::RawTensor* YaverModelEngine::find_tensor(std::string_view name) const {
    const auto it = tensor_map_.find(std::string(name));
    return (it == tensor_map_.end()) ? nullptr : &it->second;
}

F32TensorView YaverModelEngine::find_f32_tensor(std::string_view name) const {
    const RawTensor* t = find_tensor(name);
    if (!t || t->dtype != static_cast<uint32_t>(YvrDType::F32) || !t->ptr) {
        return F32TensorView{};
    }
    F32TensorView v;
    v.data = reinterpret_cast<const float*>(t->ptr);
    v.rows = t->shape[0];
    v.cols = (t->ndim >= 2) ? t->shape[1] : 1u;
    return v;
}

bool YaverModelEngine::bind_backbone_tensors(std::string* err) {
    const auto fail = [&](std::string msg) {
        if (err) *err = msg;
        last_error_ = std::move(msg);
        return false;
    };

    const RawTensor* emb = find_tensor("embed_tokens.weight");
    if (!emb || emb->dtype != static_cast<uint32_t>(YvrDType::Q8_0) ||
        emb->ndim != 2 || emb->shape[0] != header_.vocab_size ||
        emb->shape[1] != header_.hidden_size) {
        return fail("Missing or invalid embed_tokens.weight (expected Q8_0 [vocab, hidden])");
    }
    embed_tokens_ = reinterpret_cast<const BlockQ8_0*>(emb->ptr);

    const RawTensor* norm = find_tensor("norm.weight");
    if (!norm || norm->dtype != static_cast<uint32_t>(YvrDType::F32) ||
        norm->shape[0] != header_.hidden_size) {
        return fail("Missing or invalid norm.weight (expected F32 [hidden])");
    }
    final_norm_ = reinterpret_cast<const float*>(norm->ptr);

    const uint32_t h = header_.hidden_size;
    const uint32_t ffn = header_.intermediate_size;
    q_dim_ = header_.num_heads * header_.head_dim;
    kv_dim_ = header_.num_kv_heads * header_.head_dim;

    auto check_q4 = [&](const std::string& name, uint32_t rows, uint32_t cols) -> const BlockQ4_0* {
        const RawTensor* t = find_tensor(name);
        if (!t || t->dtype != static_cast<uint32_t>(YvrDType::Q4_0) ||
            t->ndim != 2 || t->shape[0] != rows || t->shape[1] != cols) {
            return nullptr;
        }
        return reinterpret_cast<const BlockQ4_0*>(t->ptr);
    };
    auto check_f32_1d = [&](const std::string& name, uint32_t len) -> const float* {
        const RawTensor* t = find_tensor(name);
        if (!t || t->dtype != static_cast<uint32_t>(YvrDType::F32) || t->shape[0] != len) {
            return nullptr;
        }
        return reinterpret_cast<const float*>(t->ptr);
    };

    layers_.resize(header_.num_layers);
    for (uint32_t i = 0; i < header_.num_layers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        LayerWeights& lw = layers_[i];
        lw.in_norm = check_f32_1d(p + "in_norm", h);
        lw.post_norm = check_f32_1d(p + "post_norm", h);
        lw.q_proj = check_q4(p + "q_proj", q_dim_, h);
        lw.k_proj = check_q4(p + "k_proj", kv_dim_, h);
        lw.v_proj = check_q4(p + "v_proj", kv_dim_, h);
        lw.o_proj = check_q4(p + "o_proj", h, q_dim_);
        lw.gate_proj = check_q4(p + "gate_proj", ffn, h);
        lw.up_proj = check_q4(p + "up_proj", ffn, h);
        lw.down_proj = check_q4(p + "down_proj", h, ffn);
        if (!lw.in_norm || !lw.post_norm || !lw.q_proj || !lw.k_proj || !lw.v_proj ||
            !lw.o_proj || !lw.gate_proj || !lw.up_proj || !lw.down_proj) {
            return fail("Missing or mismatched projection/norm tensors for layer " + std::to_string(i));
        }
    }

    // Optional Looped Recurrent Latent Core tensors
    loop_core_ = LoopCoreWeights{};
    const F32TensorView se = find_f32_tensor("loop.step_embed");
    const F32TensorView ga = find_f32_tensor("loop.gate_alpha");
    const F32TensorView bn = find_f32_tensor("loop.bridge_norm");
    const F32TensorView bd = find_f32_tensor("loop.bridge_down");
    const F32TensorView bu = find_f32_tensor("loop.bridge_up");
    if (se.valid() && ga.valid() && bn.valid() && bd.valid() && bu.valid() &&
        se.rows >= 2 && se.cols == h && ga.rows == h && bn.rows == h &&
        bd.cols == h && bu.rows == h && bd.rows == bu.cols && bd.rows > 0) {
        loop_core_.step_embed = se.data;
        loop_core_.gate_alpha = ga.data;
        loop_core_.bridge_norm = bn.data;
        loop_core_.bridge_down = bd.data;
        loop_core_.bridge_up = bu.data;
        loop_core_.bridge_dim = bd.rows;
    }

    return true;
}

void YaverModelEngine::allocate_scratch() {
    const uint32_t h = header_.hidden_size;
    const uint32_t ffn = header_.intermediate_size;
    const uint32_t max_in = std::max({h, q_dim_, ffn});
    const uint32_t max_out = std::max({h, q_dim_, kv_dim_, ffn});
    const uint32_t total_kv = kv_ring_.total_slot_capacity();

    h_.assign(h, 0.0f);
    h_norm_.assign(h, 0.0f);
    h_0_.assign(h, 0.0f);
    h_ref_.assign(h, 0.0f);
    bridge_mid_.assign(std::max<uint32_t>(loop_core_.bridge_dim, 1u), 0.0f);
    q_.assign(q_dim_, 0.0f);
    k_.assign(kv_dim_, 0.0f);
    v_.assign(kv_dim_, 0.0f);
    attn_out_.assign(q_dim_, 0.0f);
    attn_scores_.assign(std::max<size_t>(static_cast<size_t>(header_.num_heads) * total_kv, 1u), 0.0f);
    attn_k_ptrs_.assign(std::max<size_t>(total_kv, 1u), nullptr);
    attn_v_ptrs_.assign(std::max<size_t>(total_kv, 1u), nullptr);
    attn_k_pos_.assign(std::max<size_t>(total_kv, 1u), 0);
    q_rot_.assign(header_.head_dim, 0.0f);
    k_rot_.assign(static_cast<size_t>(header_.num_kv_heads) * header_.head_dim, 0.0f);
    gate_.assign(ffn, 0.0f);
    up_.assign(ffn, 0.0f);
    ffn_mid_.assign(ffn, 0.0f);
    proj_tmp_.assign(max_out, 0.0f);
    logits_.assign(header_.vocab_size, 0.0f);
    pooled_hidden_.assign(h, 0.0f);
    pooled_accum_.assign(h, 0.0f);
    pooled_count_ = 0;

    x_q8_.assign(max_in / 32u + 1u, BlockQ8_0{});
    ffn_q8_.assign(ffn / 32u + 1u, BlockQ8_0{});

    // Scratch space for up to rank-1024 Dynamic LoRA intermediates
    lora_scratch_.assign(1024u, 0.0f);
    lora_scratch_q8_.assign(32u, BlockQ8_0{});
    sample_cand_.reserve(header_.vocab_size);

    // Pre-allocated batched prefill scratch (~3.2 MiB for B=16 on 3B)
    const size_t B = static_cast<size_t>(kPrefillBatchSize);
    h_batch_.assign(B * h, 0.0f);
    h_norm_batch_.assign(B * h, 0.0f);
    h_0_batch_.assign(B * h, 0.0f);
    q_batch_.assign(B * q_dim_, 0.0f);
    k_batch_.assign(B * kv_dim_, 0.0f);
    v_batch_.assign(B * kv_dim_, 0.0f);
    attn_out_batch_.assign(B * q_dim_, 0.0f);
    gate_batch_.assign(B * ffn, 0.0f);
    up_batch_.assign(B * ffn, 0.0f);
    ffn_mid_batch_.assign(B * ffn, 0.0f);
    proj_tmp_batch_.assign(B * max_out, 0.0f);
    x_q8_batch_.assign(B * (max_in / 32u + 1u), BlockQ8_0{});
    ffn_q8_batch_.assign(B * (ffn / 32u + 1u), BlockQ8_0{});

    // Precomputed RoPE cos/sin table & tanh(gate_alpha)
    const int rope_max_pos = static_cast<int>(std::min<uint64_t>(
        static_cast<uint64_t>(total_kv) * 2u + 16u, 32768u));
    rope_table_.init(rope_max_pos, static_cast<int>(header_.head_dim), header_.rope_theta);

    tanh_gate_alpha_.clear();
    if (loop_core_.valid()) {
        tanh_gate_alpha_.resize(h);
        for (uint32_t i = 0; i < h; ++i) {
            tanh_gate_alpha_[i] = std::tanh(loop_core_.gate_alpha[i]);
        }
    }
}

bool YaverModelEngine::load(const EngineConfig& cfg, std::string* err) {
    unload();
    cfg_ = cfg;
    cfg_.num_threads = yvr_clamp_threads(cfg_.num_threads);
    cpu_mode_.store(cfg_.cpu_mode, std::memory_order_release);

    std::error_code ec;
    if (cfg_.model_path.empty() || !std::filesystem::exists(cfg_.model_path, ec)) {
        state_ = EngineState::MODEL_MISSING;
        last_error_ = "Model file not found: " + cfg_.model_path;
        telemetry_.state = state_;
        if (err) *err = last_error_;
        return false;
    }

    const int fd = ::open(cfg_.model_path.c_str(), O_RDONLY);
    if (fd < 0) {
        state_ = EngineState::ERROR;
        last_error_ = "Failed to open model file: " + cfg_.model_path;
        telemetry_.state = state_;
        if (err) *err = last_error_;
        return false;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(YvrHeader))) {
        ::close(fd);
        state_ = EngineState::ERROR;
        last_error_ = "Model file truncated or stat failed: " + cfg_.model_path;
        telemetry_.state = state_;
        if (err) *err = last_error_;
        return false;
    }

    const size_t file_size = static_cast<size_t>(st.st_size);
    void* map = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) {
        state_ = EngineState::ERROR;
        last_error_ = "POSIX mmap failed for: " + cfg_.model_path;
        telemetry_.state = state_;
        if (err) *err = last_error_;
        return false;
    }
    ::madvise(map, file_size, MADV_SEQUENTIAL);

    mmap_ptr_ = static_cast<uint8_t*>(map);
    mmap_size_ = file_size;
    std::memcpy(&header_, mmap_ptr_, sizeof(header_));

    auto fail = [&](std::string msg) {
        unload();
        state_ = EngineState::ERROR;
        last_error_ = msg;
        telemetry_.state = state_;
        if (err) *err = std::move(msg);
        return false;
    };

    if (std::memcmp(header_.magic, YVR_MODEL_MAGIC, sizeof(YVR_MODEL_MAGIC)) != 0 ||
        header_.version != YVR_VERSION) {
        return fail("Invalid .yvr magic or version");
    }
    if (header_.vocab_size == 0 || header_.hidden_size == 0 ||
        (header_.hidden_size % 32u) != 0 ||
        header_.intermediate_size == 0 || (header_.intermediate_size % 32u) != 0 ||
        header_.num_layers == 0 || header_.num_layers > 64u ||
        header_.num_heads == 0 || header_.num_kv_heads == 0 ||
        (header_.num_heads % header_.num_kv_heads) != 0 ||
        header_.head_dim == 0 || (header_.head_dim % 2u) != 0 ||
        (header_.num_heads * header_.head_dim % 32u) != 0 ||
        (header_.num_kv_heads * header_.head_dim % 32u) != 0 ||
        !std::isfinite(header_.rms_norm_eps) || header_.rms_norm_eps <= 0.0f ||
        !std::isfinite(header_.rope_theta) || header_.rope_theta <= 1.0f) {
        return fail("Invalid .yvr architectural hyperparameters");
    }
    if (header_.loop_start_layer > header_.loop_end_layer ||
        header_.loop_end_layer > header_.num_layers) {
        return fail("Invalid .yvr loop layer range");
    }

    if (header_.metadata_size > 0) {
        if (!yvr_range_in_bounds(header_.metadata_offset, header_.metadata_size, mmap_size_)) {
            return fail("Out-of-bounds .yvr metadata section");
        }
        metadata_json_.assign(reinterpret_cast<const char*>(mmap_ptr_ + header_.metadata_offset),
                              static_cast<size_t>(header_.metadata_size));
    }

    if (header_.tokenizer_size > 0) {
        if (!yvr_range_in_bounds(header_.tokenizer_offset, header_.tokenizer_size, mmap_size_)) {
            return fail("Out-of-bounds .yvr tokenizer section");
        }
        std::string tok_err;
        if (!tokenizer_.load_from_memory(mmap_ptr_ + header_.tokenizer_offset,
                                         static_cast<size_t>(header_.tokenizer_size), &tok_err)) {
            return fail("Tokenizer load error: " + tok_err);
        }
    }

    uint64_t idx_bytes = 0;
    if (!yvr_checked_mul_u64(header_.tensor_count, sizeof(YvrTensorEntry), idx_bytes) ||
        !yvr_range_in_bounds(header_.tensor_index_offset, idx_bytes, mmap_size_)) {
        return fail("Out-of-bounds .yvr tensor index");
    }

    tensor_map_.reserve(static_cast<size_t>(header_.tensor_count) + 16);
    for (uint64_t i = 0; i < header_.tensor_count; ++i) {
        YvrTensorEntry entry{};
        std::memcpy(&entry,
                    mmap_ptr_ + header_.tensor_index_offset + i * sizeof(YvrTensorEntry),
                    sizeof(entry));
        if (entry.ndim == 0 || entry.ndim > 4) {
            return fail("Invalid tensor ndim in .yvr index");
        }
        if (!yvr_range_in_bounds(entry.offset, entry.nbytes, mmap_size_)) {
            return fail("Out-of-bounds tensor payload in .yvr: " +
                        bounded_name(entry.name, sizeof(entry.name)));
        }
        uint64_t elems = 1;
        for (uint32_t d = 0; d < entry.ndim; ++d) {
            if (!yvr_checked_mul_u64(elems, entry.shape[d], elems)) {
                return fail("Tensor shape overflow in .yvr");
            }
        }
        uint64_t expected_bytes = 0;
        if (!yvr_tensor_expected_bytes(entry.dtype, elems, expected_bytes) ||
            entry.nbytes < expected_bytes) {
            return fail("Tensor payload size mismatch in .yvr: " +
                        bounded_name(entry.name, sizeof(entry.name)));
        }

        RawTensor rt;
        rt.ptr = mmap_ptr_ + entry.offset;
        rt.dtype = entry.dtype;
        rt.ndim = entry.ndim;
        std::memcpy(rt.shape, entry.shape, sizeof(rt.shape));
        rt.nbytes = entry.nbytes;
        tensor_map_[bounded_name(entry.name, sizeof(entry.name))] = rt;
    }

    std::string bind_err;
    if (!bind_backbone_tensors(&bind_err)) {
        return fail(bind_err);
    }

    // Load 3 Built-in Neural Metacognitive Engines
    engines_.load(header_.hidden_size, [this](std::string_view name) {
        return find_f32_tensor(name);
    });

    // Initialize Continuous Pre-RoPE/NoPE Sink+Sliding KV Ring
    KvRingConfig kv_cfg;
    kv_cfg.num_layers = header_.num_layers;
    kv_cfg.num_kv_heads = header_.num_kv_heads;
    kv_cfg.head_dim = header_.head_dim;
    kv_cfg.sink_tokens = (cfg_.sink_tokens_override > 0) ? cfg_.sink_tokens_override
                                                         : ((header_.sink_tokens > 0) ? header_.sink_tokens : 64u);
    kv_cfg.ring_capacity = (cfg_.ring_capacity_override > 0) ? cfg_.ring_capacity_override
                                                             : ((header_.max_context > 0) ? header_.max_context : 4096u);
    kv_cfg.loop_start_layer = header_.loop_start_layer;
    kv_cfg.loop_end_layer = header_.loop_end_layer;
    kv_cfg.max_loop_steps = std::max<uint32_t>(header_.max_loop_steps, 2u);
    kv_cfg.rope_theta = header_.rope_theta;
    kv_cfg.no_rope_layers.assign(header_.no_rope_layers, header_.no_rope_layers + 64);
    if (!kv_ring_.init(kv_cfg)) {
        return fail("Failed to initialize ContinuousKvRing");
    }

    allocate_scratch();

    // Auto-load any .ylora adapters present in loras_dir
    if (!cfg_.loras_dir.empty()) {
        loras_.load_directory(cfg_.loras_dir);
    }

    state_ = EngineState::READY;
    last_error_.clear();
    telemetry_ = EngineTelemetry{};
    telemetry_.state = EngineState::READY;
    telemetry_.kv_capacity = kv_ring_.total_slot_capacity();
    telemetry_.lora_mix = loras_.snapshot();
    return true;
}

EngineInspectInfo YaverModelEngine::inspect() const {
    EngineInspectInfo info;
    info.state = state_;
    info.model_path = cfg_.model_path;
    info.error_message = last_error_;
    info.metadata_json = metadata_json_;
    info.file_size_bytes = mmap_size_;
    if (state_ == EngineState::READY) {
        info.vocab_size = header_.vocab_size;
        info.hidden_size = header_.hidden_size;
        info.intermediate_size = header_.intermediate_size;
        info.num_layers = header_.num_layers;
        info.num_heads = header_.num_heads;
        info.num_kv_heads = header_.num_kv_heads;
        info.head_dim = header_.head_dim;
        info.loop_start_layer = header_.loop_start_layer;
        info.loop_end_layer = header_.loop_end_layer;
        info.max_loop_steps = header_.max_loop_steps;
        info.has_loop_core = loop_core_.valid();
        info.has_neural_engines = engines_.has_router() || engines_.has_loop() || engines_.has_telemetry();
        info.has_tokenizer = tokenizer_.is_loaded();
        info.loaded_loras = loras_.adapter_count();
        info.kv_memory_bytes = kv_ring_.memory_bytes();
    }
    return info;
}

YaverModelEngine::GenerationCheckpoint YaverModelEngine::snapshot_kv() const {
    GenerationCheckpoint c;
    c.kv = kv_ring_.checkpoint();
    c.recent = recent_tokens_;
    c.pooled = pooled_hidden_;
    c.accum = pooled_accum_;
    c.pooled_count = pooled_count_;
    c.loop_ema = recent_loop_ema_;
    c.telemetry = telemetry_;
    c.adapters = loras_.snapshot();
    return c;
}

bool YaverModelEngine::rollback_kv(const GenerationCheckpoint& c) {
    if (!kv_ring_.restore(c.kv)) return false;
    recent_tokens_ = c.recent;
    pooled_hidden_ = c.pooled;
    pooled_accum_ = c.accum;
    pooled_count_ = c.pooled_count;
    recent_loop_ema_ = c.loop_ema;
    telemetry_ = c.telemetry;
    for (const auto& a : c.adapters) loras_.set_weight(a.name, a.auto_weight);
    return true;
}

void YaverModelEngine::reset_context() noexcept {
    kv_ring_.clear();
    std::fill(pooled_hidden_.begin(), pooled_hidden_.end(), 0.0f);
    std::fill(pooled_accum_.begin(), pooled_accum_.end(), 0.0f);
    pooled_count_ = 0;
    recent_tokens_.clear();
}

void YaverModelEngine::compute_attention_single(uint32_t layer_idx, uint32_t kv_slot,
                                                int64_t logical_pos, float* q_buf, float* out_buf,
                                                int num_threads) {
    const int head_dim = static_cast<int>(header_.head_dim);
    const int num_heads = static_cast<int>(header_.num_heads);
    const int num_kv_heads = static_cast<int>(header_.num_kv_heads);
    const int gqa_ratio = num_heads / num_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const bool use_rope = kv_ring_.is_rope_layer(layer_idx);
    const uint32_t seq_len = kv_ring_.active_len(layer_idx, kv_slot);
    if (use_rope) {
        const int q_eff_pos = kv_ring_.effective_query_pos(layer_idx, kv_slot, logical_pos);
        quant::rope_apply_cached(q_buf, num_heads, head_dim, q_eff_pos, rope_table_);
    }

    std::memset(out_buf, 0, static_cast<size_t>(q_dim_) * sizeof(float));
    if (seq_len == 0) return;

    const size_t needed_scores = static_cast<size_t>(num_heads) * seq_len;
    if (attn_scores_.size() < needed_scores) {
        attn_scores_.resize(needed_scores, 0.0f);
    }
    if (attn_k_ptrs_.size() < seq_len) {
        attn_k_ptrs_.resize(seq_len, nullptr);
        attn_v_ptrs_.resize(seq_len, nullptr);
        attn_k_pos_.resize(seq_len, 0);
    }

    // Cache K/V pointers and effective RoPE positions once per step (avoids 2x*num_kv_heads redundant lookups).
    for (uint32_t t = 0; t < seq_len; ++t) {
        const uint16_t* k_f16 = nullptr;
        const uint16_t* v_f16 = nullptr;
        int64_t k_log_pos = 0;
        int k_eff_pos = 0;
        kv_ring_.get_entry_f16(layer_idx, kv_slot, t, k_f16, v_f16, k_log_pos, k_eff_pos);
        attn_k_ptrs_[t] = k_f16;
        attn_v_ptrs_[t] = v_f16;
        attn_k_pos_[t] = k_eff_pos;
    }

    const int attn_threads = (seq_len >= 32u) ? std::min(num_threads, num_kv_heads) : 1;
    ComputePool::global().parallel_for(num_kv_heads, attn_threads, [&](int kvh_begin, int kvh_end) noexcept {
        for (int kvh = kvh_begin; kvh < kvh_end; ++kvh) {
            const int qh_base = kvh * gqa_ratio;
            float* k_rot_local = k_rot_.data() + static_cast<size_t>(kvh) * head_dim;
            float* scores_base = attn_scores_.data() + static_cast<size_t>(qh_base) * seq_len;
            const size_t head_off = static_cast<size_t>(kvh) * head_dim;

            for (uint32_t t = 0; t < seq_len; ++t) {
                const uint16_t* k_h_f16 = attn_k_ptrs_[t] + head_off;
                if (use_rope) {
                    quant::f16_to_f32_avx2(k_h_f16, k_rot_local, head_dim);
                    quant::rope_apply_cached(k_rot_local, 1, head_dim, attn_k_pos_[t], rope_table_);
                    for (int g = 0; g < gqa_ratio; ++g) {
                        const float* q_h = q_buf + static_cast<size_t>(qh_base + g) * head_dim;
                        scores_base[static_cast<size_t>(g) * seq_len + t] =
                            quant::vec_dot_f32_avx2(q_h, k_rot_local, head_dim) * inv_sqrt_hd;
                    }
                } else {
                    for (int g = 0; g < gqa_ratio; ++g) {
                        const float* q_h = q_buf + static_cast<size_t>(qh_base + g) * head_dim;
                        scores_base[static_cast<size_t>(g) * seq_len + t] =
                            quant::vec_dot_f32_f16_avx2(q_h, k_h_f16, head_dim) * inv_sqrt_hd;
                    }
                }
            }

            for (int g = 0; g < gqa_ratio; ++g) {
                float* sc = scores_base + static_cast<size_t>(g) * seq_len;
                quant::softmax_inplace(sc, static_cast<int>(seq_len));
                float* out_h = out_buf + static_cast<size_t>(qh_base + g) * head_dim;
                for (uint32_t t = 0; t < seq_len; ++t) {
                    const uint16_t* v_h_f16 = attn_v_ptrs_[t] + head_off;
                    quant::axpy_f16_avx2(out_h, sc[t], v_h_f16, head_dim);
                }
            }
        }
    });
}

void YaverModelEngine::run_layer(uint32_t layer_idx, uint32_t kv_slot, int64_t logical_pos,
                                 const ActiveLoraView& active_loras) {
    const LayerWeights& lw = layers_[layer_idx];
    const int h = static_cast<int>(header_.hidden_size);
    const int ffn = static_cast<int>(header_.intermediate_size);
    const int q_dim = static_cast<int>(q_dim_);
    const int kv_dim = static_cast<int>(kv_dim_);
    const int threads = effective_decode_threads(cfg_.num_threads, cpu_mode_.load(std::memory_order_acquire));

    // 1. Attention RMSNorm + Q8_0 activation quantization
    quant::rmsnorm_avx2(h_.data(), lw.in_norm, h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);

    // 2. Fused Q/K/V projection (single dispatch) + lockless sparse parallel Dynamic LoRA injection
    quant::matvec_q4_0_qkv(lw.q_proj, lw.k_proj, lw.v_proj, x_q8_.data(),
                           q_.data(), k_.data(), v_.data(), q_dim, kv_dim, h, threads);

    if (!active_loras.empty()) {
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::Q, x_q8_.data(), h_norm_.data(), h,
                                q_.data(), q_dim, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::K, x_q8_.data(), h_norm_.data(), h,
                                k_.data(), kv_dim, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::V, x_q8_.data(), h_norm_.data(), h,
                                v_.data(), kv_dim, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
    }

    // 3. Store PRE-RoPE K and raw V as F16 in Continuous KV Ring
    kv_ring_.append(layer_idx, kv_slot, logical_pos, k_.data(), v_.data());

    // 4. Parallel GQA Attention over F16 Continuous KV Ring with cached AVX2 RoPE
    compute_attention_single(layer_idx, kv_slot, logical_pos, q_.data(), attn_out_.data(), threads);

    // 5. Output projection + Dynamic LoRA + residual
    quant::quantize_row_q8_0(attn_out_.data(), x_q8_.data(), q_dim);
    quant::matvec_q4_0(lw.o_proj, x_q8_.data(), proj_tmp_.data(), h, q_dim, threads);
    if (!active_loras.empty()) {
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::O, x_q8_.data(), attn_out_.data(), q_dim,
                                proj_tmp_.data(), h, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
    }
    for (int i = 0; i < h; ++i) h_[i] += proj_tmp_[i];

    // 6. Fused SwiGLU FFN (inline SiLU when no LoRA active) + Dynamic LoRA + residual
    quant::rmsnorm_avx2(h_.data(), lw.post_norm, h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);
    const bool fuse_silu = active_loras.empty();
    quant::matvec_q4_0_gate_up(lw.gate_proj, lw.up_proj, x_q8_.data(),
                               gate_.data(), up_.data(), ffn_mid_.data(),
                               fuse_silu, ffn, h, threads);

    if (!fuse_silu) {
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::GATE, x_q8_.data(), h_norm_.data(), h,
                                gate_.data(), ffn, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::UP, x_q8_.data(), h_norm_.data(), h,
                                up_.data(), ffn, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
        quant::silu_mul_avx2(gate_.data(), up_.data(), ffn_mid_.data(), ffn);
    }
    quant::quantize_row_q8_0(ffn_mid_.data(), ffn_q8_.data(), ffn);
    quant::matvec_q4_0(lw.down_proj, ffn_q8_.data(), proj_tmp_.data(), h, ffn, threads);
    if (!active_loras.empty()) {
        loras_.apply_delta_view(active_loras, layer_idx, LoraProjId::DOWN, ffn_q8_.data(), ffn_mid_.data(), ffn,
                                proj_tmp_.data(), h, lora_scratch_.data(),
                                static_cast<int>(lora_scratch_.size()),
                                lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()), threads);
    }
    for (int i = 0; i < h; ++i) h_[i] += proj_tmp_[i];
}

void YaverModelEngine::run_layer_batch(uint32_t layer_idx, uint32_t kv_slot, int64_t pos_start,
                                       int batch_size, const ActiveLoraView& active_loras) {
    const LayerWeights& lw = layers_[layer_idx];
    const int h = static_cast<int>(header_.hidden_size);
    const int ffn = static_cast<int>(header_.intermediate_size);
    const int q_dim = static_cast<int>(q_dim_);
    const int kv_dim = static_cast<int>(kv_dim_);
    const int threads = effective_prefill_threads(cfg_.num_threads, cpu_mode_.load(std::memory_order_acquire));
    const int nb_h = h / 32;
    const int nb_q = q_dim / 32;
    const int nb_ffn = ffn / 32;

    // 1. Batched Attention RMSNorm + Q8_0 quantization
    for (int b = 0; b < batch_size; ++b) {
        quant::rmsnorm_avx2(h_batch_.data() + static_cast<size_t>(b) * h, lw.in_norm,
                            h_norm_batch_.data() + static_cast<size_t>(b) * h, h, header_.rms_norm_eps);
        quant::quantize_row_q8_0(h_norm_batch_.data() + static_cast<size_t>(b) * h,
                                 x_q8_batch_.data() + static_cast<size_t>(b) * nb_h, h);
    }

    // 2. Batched Q/K/V projections (1 weight pass across all batch_size tokens)
    quant::matvec_q4_0_batch(lw.q_proj, x_q8_batch_.data(), q_batch_.data(), batch_size, q_dim, h, threads);
    quant::matvec_q4_0_batch(lw.k_proj, x_q8_batch_.data(), k_batch_.data(), batch_size, kv_dim, h, threads);
    quant::matvec_q4_0_batch(lw.v_proj, x_q8_batch_.data(), v_batch_.data(), batch_size, kv_dim, h, threads);

    if (!active_loras.empty()) {
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::Q,
                                      x_q8_batch_.data(), h_norm_batch_.data(), batch_size, h,
                                      q_batch_.data(), q_dim, threads);
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::K,
                                      x_q8_batch_.data(), h_norm_batch_.data(), batch_size, h,
                                      k_batch_.data(), kv_dim, threads);
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::V,
                                      x_q8_batch_.data(), h_norm_batch_.data(), batch_size, h,
                                      v_batch_.data(), kv_dim, threads);
    }

    // 3-4. Causal chronological KV append + F16 GQA attention for each token in the batch
    for (int b = 0; b < batch_size; ++b) {
        const int64_t lpos = pos_start + b;
        kv_ring_.append(layer_idx, kv_slot, lpos,
                        k_batch_.data() + static_cast<size_t>(b) * kv_dim,
                        v_batch_.data() + static_cast<size_t>(b) * kv_dim);
        compute_attention_single(layer_idx, kv_slot, lpos,
                                 q_batch_.data() + static_cast<size_t>(b) * q_dim,
                                 attn_out_batch_.data() + static_cast<size_t>(b) * q_dim,
                                 threads);
    }

    // 5. Batched O projection + LoRA + residual
    for (int b = 0; b < batch_size; ++b) {
        quant::quantize_row_q8_0(attn_out_batch_.data() + static_cast<size_t>(b) * q_dim,
                                 x_q8_batch_.data() + static_cast<size_t>(b) * nb_q, q_dim);
    }
    quant::matvec_q4_0_batch(lw.o_proj, x_q8_batch_.data(), proj_tmp_batch_.data(), batch_size, h, q_dim, threads);
    if (!active_loras.empty()) {
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::O,
                                      x_q8_batch_.data(), attn_out_batch_.data(), batch_size, q_dim,
                                      proj_tmp_batch_.data(), h, threads);
    }
    const size_t bh = static_cast<size_t>(batch_size) * h;
    for (size_t i = 0; i < bh; ++i) h_batch_[i] += proj_tmp_batch_[i];

    // 6. Batched SwiGLU FFN + LoRA + residual
    for (int b = 0; b < batch_size; ++b) {
        quant::rmsnorm_avx2(h_batch_.data() + static_cast<size_t>(b) * h, lw.post_norm,
                            h_norm_batch_.data() + static_cast<size_t>(b) * h, h, header_.rms_norm_eps);
        quant::quantize_row_q8_0(h_norm_batch_.data() + static_cast<size_t>(b) * h,
                                 x_q8_batch_.data() + static_cast<size_t>(b) * nb_h, h);
    }
    quant::matvec_q4_0_batch(lw.gate_proj, x_q8_batch_.data(), gate_batch_.data(), batch_size, ffn, h, threads);
    quant::matvec_q4_0_batch(lw.up_proj, x_q8_batch_.data(), up_batch_.data(), batch_size, ffn, h, threads);
    if (!active_loras.empty()) {
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::GATE,
                                      x_q8_batch_.data(), h_norm_batch_.data(), batch_size, h,
                                      gate_batch_.data(), ffn, threads);
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::UP,
                                      x_q8_batch_.data(), h_norm_batch_.data(), batch_size, h,
                                      up_batch_.data(), ffn, threads);
    }
    for (int b = 0; b < batch_size; ++b) {
        quant::silu_mul_avx2(gate_batch_.data() + static_cast<size_t>(b) * ffn,
                             up_batch_.data() + static_cast<size_t>(b) * ffn,
                             ffn_mid_batch_.data() + static_cast<size_t>(b) * ffn, ffn);
        quant::quantize_row_q8_0(ffn_mid_batch_.data() + static_cast<size_t>(b) * ffn,
                                 ffn_q8_batch_.data() + static_cast<size_t>(b) * nb_ffn, ffn);
    }
    quant::matvec_q4_0_batch(lw.down_proj, ffn_q8_batch_.data(), proj_tmp_batch_.data(), batch_size, h, ffn, threads);
    if (!active_loras.empty()) {
        loras_.apply_delta_view_batch(active_loras, layer_idx, LoraProjId::DOWN,
                                      ffn_q8_batch_.data(), ffn_mid_batch_.data(), batch_size, ffn,
                                      proj_tmp_batch_.data(), h, threads);
    }
    for (size_t i = 0; i < bh; ++i) h_batch_[i] += proj_tmp_batch_[i];
}

bool YaverModelEngine::push_token_no_logits(int32_t token_id, int loop_depth) {
    if (state_ != EngineState::READY) return false;
    const ActiveLoraView active_loras = loras_.prepare_active_view(DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
    forward_token_with_loras(token_id, loop_depth, false, active_loras);
    return true;
}

const float* YaverModelEngine::forward_token(int32_t token_id, int loop_depth, bool compute_logits) {
    if (state_ != EngineState::READY) return nullptr;
    const ActiveLoraView active_loras = loras_.prepare_active_view(DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
    return forward_token_with_loras(token_id, loop_depth, compute_logits, active_loras);
}

const float* YaverModelEngine::forward_token_with_loras(int32_t token_id, int loop_depth, bool compute_logits,
                                                        const ActiveLoraView& active_loras) {
    if (state_ != EngineState::READY) return nullptr;
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= header_.vocab_size) {
        token_id = 0;
    }

    ComputePool::BurstGuard burst(ComputePool::global());

    const int h = static_cast<int>(header_.hidden_size);
    const int nb_h = h / 32;
    const int64_t pos = kv_ring_.next_logical_pos();

    // Token embedding lookup (Q8_0 row -> F32)
    quant::dequant_row_q8_0(embed_tokens_ + static_cast<size_t>(token_id) * nb_h, h_.data(), h);

    const bool has_loop = loop_core_.valid() && header_.loop_end_layer > header_.loop_start_layer;
    const int eff_T = (has_loop && loop_depth >= 2) ? 2 : 1;

    uint32_t l = 0;
    while (l < header_.num_layers) {
        if (has_loop && l == header_.loop_start_layer) {
            // Ensure KV slot 1 is caught up BEFORE pass 0 appends the current token to slot 0.
            if (eff_T == 2) {
                for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                    if (kv_ring_.total_pushed(jl, 1u) < kv_ring_.total_pushed(jl, 0u)) {
                        kv_ring_.sync_slot_from_zero(jl, 1u);
                    }
                }
            }

            // Pass 0 with step_embed[0] on KV slot 0
            for (int i = 0; i < h; ++i) h_[i] += loop_core_.step_embed[i];
            for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                run_layer(jl, 0u, pos, active_loras);
            }

            if (eff_T == 2) {
                // Save h_0
                std::memcpy(h_0_.data(), h_.data(), static_cast<size_t>(h) * sizeof(float));

                // h_ref = h_0 + bridge_up(silu(bridge_down(rmsnorm(h_0, bridge_norm)))) + step_embed[1]
                quant::rmsnorm_avx2(h_0_.data(), loop_core_.bridge_norm, h_norm_.data(), h, header_.rms_norm_eps);
                const int bd = static_cast<int>(loop_core_.bridge_dim);
                for (int r = 0; r < bd; ++r) {
                    const float z = quant::vec_dot_f32_avx2(
                        loop_core_.bridge_down + static_cast<size_t>(r) * h, h_norm_.data(), h);
                    bridge_mid_[r] = silu_scalar(z);
                }
                const float* se1 = loop_core_.step_embed + h;
                for (int i = 0; i < h; ++i) {
                    const float up_i = quant::vec_dot_f32_avx2(
                        loop_core_.bridge_up + static_cast<size_t>(i) * bd, bridge_mid_.data(), bd);
                    h_ref_[i] = h_0_[i] + up_i + se1[i];
                }
                std::memcpy(h_.data(), h_ref_.data(), static_cast<size_t>(h) * sizeof(float));

                // Pass 1 on separate per-step KV slot 1
                for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                    run_layer(jl, 1u, pos, active_loras);
                }

                // Fuse: h_out = h_0 + tanh(gate_alpha) * (h_1 - h_0)
                for (int i = 0; i < h; ++i) {
                    h_[i] = h_0_[i] + tanh_gate_alpha_[i] * (h_[i] - h_0_[i]);
                }
            }

            l = header_.loop_end_layer;
            continue;
        }
        run_layer(l, 0u, pos, active_loras);
        ++l;
    }

    kv_ring_.advance_logical_pos();
    recent_tokens_.push_back(token_id);
    if (recent_tokens_.size() > 512) {
        recent_tokens_.erase(recent_tokens_.begin(), recent_tokens_.begin() + 256);
    }

    // Final norm + running pooled hidden state update
    quant::rmsnorm_avx2(h_.data(), final_norm_, h_norm_.data(), h, header_.rms_norm_eps);
    ++pooled_count_;
    const float inv_c = 1.0f / static_cast<float>(pooled_count_);
    for (int i = 0; i < h; ++i) {
        pooled_accum_[i] += h_norm_[i];
        pooled_hidden_[i] = pooled_accum_[i] * inv_c;
    }

    if (!compute_logits) return nullptr;

    // Tied Q8_0 lm_head (2-row unrolled AVX2)
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);
    quant::matvec_q8_0(embed_tokens_, x_q8_.data(), logits_.data(),
                       static_cast<int>(header_.vocab_size), h,
                       effective_decode_threads(cfg_.num_threads, cpu_mode_.load(std::memory_order_acquire)));
    return logits_.data();
}

const float* YaverModelEngine::forward_tokens_batch(const int32_t* token_ids, int batch_size,
                                                    int loop_depth, bool compute_last_logits) {
    if (state_ != EngineState::READY || !token_ids || batch_size <= 0) return nullptr;
    const ActiveLoraView active_loras = loras_.prepare_active_view(DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
    return forward_tokens_batch_with_loras(token_ids, batch_size, loop_depth, compute_last_logits, active_loras);
}

const float* YaverModelEngine::forward_tokens_batch_with_loras(const int32_t* token_ids, int batch_size,
                                                               int loop_depth, bool compute_last_logits,
                                                               const ActiveLoraView& active_loras,
                                                               const std::function<bool()>* should_abort,
                                                               bool* aborted_out) {
    if (aborted_out) *aborted_out = false;
    if (state_ != EngineState::READY || !token_ids || batch_size <= 0) return nullptr;
    auto cancelled = [&]() {
        if (!should_abort || !*should_abort || !(*should_abort)()) return false;
        if (aborted_out) *aborted_out = true;
        return true;
    };

    ComputePool::BurstGuard burst(ComputePool::global());

    const int pf_threads = effective_prefill_threads(cfg_.num_threads, cpu_mode_.load(std::memory_order_acquire));
    const float* last_logits = nullptr;
    int offset = 0;
    while (offset < batch_size) {
        if (cancelled()) return nullptr;
        const int chunk = std::min(kPrefillBatchSize, batch_size - offset);
        const bool is_final_chunk = (offset + chunk == batch_size);
        if (chunk == 1 && !should_abort) {
            last_logits = forward_token_with_loras(token_ids[offset], loop_depth,
                                                   compute_last_logits && is_final_chunk, active_loras);
            offset += 1;
            continue;
        }

        const int h = static_cast<int>(header_.hidden_size);
        const int nb_h = h / 32;
        const int64_t pos_start = kv_ring_.next_logical_pos();

        for (int b = 0; b < chunk; ++b) {
            int32_t tid = token_ids[offset + b];
            if (tid < 0 || static_cast<uint32_t>(tid) >= header_.vocab_size) tid = 0;
            quant::dequant_row_q8_0(embed_tokens_ + static_cast<size_t>(tid) * nb_h,
                                    h_batch_.data() + static_cast<size_t>(b) * h, h);
        }

        const bool has_loop = loop_core_.valid() && header_.loop_end_layer > header_.loop_start_layer;
        const int eff_T = (has_loop && loop_depth >= 2) ? 2 : 1;

        uint32_t l = 0;
        while (l < header_.num_layers) {
            if (has_loop && l == header_.loop_start_layer) {
                // Ensure KV slot 1 is caught up BEFORE pass 0 appends this chunk to slot 0.
                if (eff_T == 2) {
                    for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                        if (kv_ring_.total_pushed(jl, 1u) < kv_ring_.total_pushed(jl, 0u)) {
                            kv_ring_.sync_slot_from_zero(jl, 1u);
                        }
                    }
                }

                for (int b = 0; b < chunk; ++b) {
                    float* hb = h_batch_.data() + static_cast<size_t>(b) * h;
                    for (int i = 0; i < h; ++i) hb[i] += loop_core_.step_embed[i];
                }
                for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                    run_layer_batch(jl, 0u, pos_start, chunk, active_loras);
                    if (cancelled()) return nullptr;
                }

                if (eff_T == 2) {
                    const size_t ch_elems = static_cast<size_t>(chunk) * h;
                    std::memcpy(h_0_batch_.data(), h_batch_.data(), ch_elems * sizeof(float));

                    const int bd = static_cast<int>(loop_core_.bridge_dim);
                    const float* se1 = loop_core_.step_embed + h;
                    for (int b = 0; b < chunk; ++b) {
                        const float* h0_b = h_0_batch_.data() + static_cast<size_t>(b) * h;
                        float* dst_b = h_batch_.data() + static_cast<size_t>(b) * h;
                        quant::rmsnorm_avx2(h0_b, loop_core_.bridge_norm, h_norm_.data(), h, header_.rms_norm_eps);
                        for (int r = 0; r < bd; ++r) {
                            const float z = quant::vec_dot_f32_avx2(
                                loop_core_.bridge_down + static_cast<size_t>(r) * h, h_norm_.data(), h);
                            bridge_mid_[r] = silu_scalar(z);
                        }
                        for (int i = 0; i < h; ++i) {
                            const float up_i = quant::vec_dot_f32_avx2(
                                loop_core_.bridge_up + static_cast<size_t>(i) * bd, bridge_mid_.data(), bd);
                            dst_b[i] = h0_b[i] + up_i + se1[i];
                        }
                    }

                    for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                        run_layer_batch(jl, 1u, pos_start, chunk, active_loras);
                        if (cancelled()) return nullptr;
                    }

                    for (int b = 0; b < chunk; ++b) {
                        const float* h0_b = h_0_batch_.data() + static_cast<size_t>(b) * h;
                        float* hb = h_batch_.data() + static_cast<size_t>(b) * h;
                        for (int i = 0; i < h; ++i) {
                            hb[i] = h0_b[i] + tanh_gate_alpha_[i] * (hb[i] - h0_b[i]);
                        }
                    }
                }

                l = header_.loop_end_layer;
                continue;
            }
            run_layer_batch(l, 0u, pos_start, chunk, active_loras);
            if (cancelled()) return nullptr;
            ++l;
        }

        kv_ring_.set_next_logical_pos(pos_start + chunk);
        for (int b = 0; b < chunk; ++b) {
            int32_t tid = token_ids[offset + b];
            if (tid < 0 || static_cast<uint32_t>(tid) >= header_.vocab_size) tid = 0;
            recent_tokens_.push_back(tid);
        }
        if (recent_tokens_.size() > 512) {
            recent_tokens_.erase(recent_tokens_.begin(),
                                 recent_tokens_.begin() + static_cast<std::ptrdiff_t>(recent_tokens_.size() - 256));
        }

        // Final norm + running pooled hidden state update for every token in chunk
        for (int b = 0; b < chunk; ++b) {
            float* norm_b = h_norm_batch_.data() + static_cast<size_t>(b) * h;
            quant::rmsnorm_avx2(h_batch_.data() + static_cast<size_t>(b) * h, final_norm_,
                                norm_b, h, header_.rms_norm_eps);
            ++pooled_count_;
            for (int i = 0; i < h; ++i) pooled_accum_[i] += norm_b[i];
        }
        const float inv_c = 1.0f / static_cast<float>(pooled_count_);
        for (int i = 0; i < h; ++i) pooled_hidden_[i] = pooled_accum_[i] * inv_c;

        if (compute_last_logits && is_final_chunk) {
            const float* last_norm = h_norm_batch_.data() + static_cast<size_t>(chunk - 1) * h;
            quant::quantize_row_q8_0(last_norm, x_q8_.data(), h);
            quant::matvec_q8_0(embed_tokens_, x_q8_.data(), logits_.data(),
                               static_cast<int>(header_.vocab_size), h, pf_threads);
            last_logits = logits_.data();
        }
        offset += chunk;
    }
    return last_logits;
}

int32_t YaverModelEngine::sample_token(float* logits, float temperature, float top_p, int top_k,
                                       const std::vector<int32_t>& recent_tokens,
                                       float repetition_penalty, int repeat_last_n,
                                       std::mt19937_64& rng, float* entropy_out) const {
    const int V = static_cast<int>(header_.vocab_size);
    if (!logits || V <= 0) return 0;

    // Repetition penalty on last `repeat_last_n` tokens
    if (repetition_penalty > 1.0f && repeat_last_n > 0 && !recent_tokens.empty()) {
        const size_t start = (recent_tokens.size() > static_cast<size_t>(repeat_last_n))
                                 ? (recent_tokens.size() - static_cast<size_t>(repeat_last_n))
                                 : 0;
        for (size_t i = start; i < recent_tokens.size(); ++i) {
            const int32_t tid = recent_tokens[i];
            if (tid >= 0 && tid < V) {
                if (logits[tid] > 0.0f) logits[tid] /= repetition_penalty;
                else logits[tid] *= repetition_penalty;
            }
        }
    }

    if (temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        if (entropy_out) *entropy_out = 0.0f;
        return best;
    }

    const float inv_t = 1.0f / temperature;
    if (sample_cand_.size() < static_cast<size_t>(V)) {
        sample_cand_.resize(static_cast<size_t>(V));
    }
    for (int i = 0; i < V; ++i) {
        const float v = std::isfinite(logits[i]) ? (logits[i] * inv_t) : -1e9f;
        sample_cand_[static_cast<size_t>(i)] = {v, i};
    }

    const auto by_logit_desc = [](const auto& a, const auto& b) { return a.first > b.first; };
    const auto cand_begin = sample_cand_.begin();
    const auto cand_end = cand_begin + V;
    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (k < V) {
        std::nth_element(cand_begin, cand_begin + k, cand_end, by_logit_desc);
        std::sort(cand_begin, cand_begin + k, by_logit_desc);
    } else {
        std::sort(cand_begin, cand_end, by_logit_desc);
    }

    float max_l = sample_cand_[0].first;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float e = std::exp(sample_cand_[static_cast<size_t>(i)].first - max_l);
        sample_cand_[static_cast<size_t>(i)].first = e;
        sum += e;
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(k));
    float entropy = 0.0f;
    for (int i = 0; i < k; ++i) {
        float& p = sample_cand_[static_cast<size_t>(i)].first;
        p *= inv_sum;
        if (p > 1e-12f) entropy -= p * std::log(p);
    }
    if (entropy_out) *entropy_out = entropy;

    // Nucleus top-p cutoff
    const float p_lim = std::clamp(top_p, 0.01f, 1.0f);
    float cum = 0.0f;
    int keep = 0;
    for (; keep < k; ++keep) {
        cum += sample_cand_[static_cast<size_t>(keep)].first;
        if (cum >= p_lim) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;

    std::uniform_real_distribution<float> dist(0.0f, cum);
    const float r = dist(rng);
    float acc = 0.0f;
    for (int i = 0; i < keep; ++i) {
        acc += sample_cand_[static_cast<size_t>(i)].first;
        if (acc >= r) return sample_cand_[static_cast<size_t>(i)].second;
    }
    return sample_cand_[static_cast<size_t>(keep - 1)].second;
}

GenerateResult YaverModelEngine::generate(const GenerateRequest& req) {
    GenerateResult res;
    if (state_ != EngineState::READY) {
        telemetry_.state = state_;
        res.telemetry = telemetry_;
        return res;
    }

    std::vector<int32_t> prompt = req.prompt_tokens;
    if (prompt.empty()) {
        if (tokenizer_.is_loaded()) {
            prompt = tokenizer_.encode(req.prompt_text, false, header_.bos_id);
        }
        if (prompt.empty()) {
            prompt.push_back((header_.bos_id >= 0 && static_cast<uint32_t>(header_.bos_id) < header_.vocab_size)
                                 ? header_.bos_id
                                 : 0);
        }
    }

    const auto prefill_start = snapshot_kv();

    // 1. Reset prefill pooled hidden accumulator for this turn (KV ring persists!)
    std::fill(pooled_accum_.begin(), pooled_accum_.end(), 0.0f);
    pooled_count_ = 0;

    // 2. Batched Prefill (lazy L1 prefill on short/eco prompts; sync_slot_from_zero handles L1->L2 escalation)
    const std::string_view signal_text = !req.user_text.empty() ? req.user_text : req.prompt_text;
    const auto t_pf0 = std::chrono::steady_clock::now();
    const bool prefill_l2 = loop_core_.valid() &&
                            req.sampling.force_loop_depth != 1 &&
                            (req.sampling.force_loop_depth == 2 ||
                             cpu_mode_.load(std::memory_order_acquire) == CpuMode::TURBO ||
                             signal_text.size() >= 64);
    const int pf_depth = prefill_l2 ? 2 : 1;
    const ActiveLoraView prefill_loras = loras_.prepare_active_view(DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
    bool prefill_aborted = false;
    const float* logits = forward_tokens_batch_with_loras(
        prompt.data(), static_cast<int>(prompt.size()), pf_depth, true, prefill_loras,
        req.should_abort ? &req.should_abort : nullptr, &prefill_aborted);
    if (prefill_aborted || (req.should_abort && req.should_abort())) {
        rollback_kv(prefill_start);
        res.aborted = true;
        res.prefill_aborted = true;
        telemetry_.state = state_;
        res.telemetry = telemetry_;
        return res;
    }
    const auto t_pf1 = std::chrono::steady_clock::now();
    const double pf_sec = std::max(std::chrono::duration<double>(t_pf1 - t_pf0).count(), 1e-6);

    // 3. Build 16 features & evaluate 3 Built-in Neural Engines (prefer raw user_text over full system prompt)
    TelemetryContext tctx;
    tctx.prompt_text = signal_text;
    tctx.is_online = req.is_online;
    tctx.last_tool_ok = req.last_tool_ok;
    tctx.error_streak = req.error_streak;
    tctx.context_pressure = (kv_ring_.total_slot_capacity() > 0)
                                ? (static_cast<float>(kv_ring_.active_len(0, 0)) /
                                   static_cast<float>(kv_ring_.total_slot_capacity()))
                                : 0.0f;
    tctx.loop_history = recent_loop_ema_;
    tctx.avg_token_entropy = telemetry_.avg_token_entropy;
    tctx.turn_count = req.turn_count;
    const auto feats = NeuralEngines::build_features(tctx);

    const RouterOutput r_out = engines_.eval_router(pooled_hidden_.data(), pooled_hidden_.size(), feats);
    const LoopOutput l_out = engines_.eval_loop(pooled_hidden_.data(), pooled_hidden_.size(), feats,
                                                cfg_.loop_threshold);
    const TelemetryOutput t_out = engines_.eval_telemetry(pooled_hidden_.data(), pooled_hidden_.size(), feats);

    // 4. Evaluate enabled DynamicML plugins against the same feature vector
    ml::DynamicMLInput ml_in;
    ml_in.prompt_text = signal_text;
    ml_in.command_text = req.candidate_command;
    ml_in.pooled_hidden = pooled_hidden_.data();
    ml_in.hidden_size = pooled_hidden_.size();
    ml_in.features = feats;
    ml_in.token_entropy = telemetry_.avg_token_entropy;
    ml_in.now_unix_sec = req.now_unix_sec;
    ml_in.top_k_recall = t_out.recall_depth;
    ml_in.router_gates = r_out.ml_gates;
    const ml::DynamicMLOutput ml_out = dynamic_ml_.run_parallel(ml_in, cfg_.num_threads);

    // 5. Apply combined Router + LinUCB Bandit LoRA mix
    const auto bounded_bias = [](float value, float limit) {
        return std::isfinite(value) ? std::clamp(value, -limit, limit) : 0.0f;
    };
    std::array<float, 4> mix = r_out.lora_weights;
    for (size_t i = 0; i < 4; ++i) {
        mix[i] = std::max(0.0f, mix[i] + ml_out.bandit_lora_delta[i] + bounded_bias(req.lora_bias[i], 0.15f));
    }
    const float mix_sum = mix[0] + mix[1] + mix[2] + mix[3];
    if (mix_sum > 1e-6f) {
        for (float& m : mix) m /= mix_sum;
    }
    loras_.set_auto_weights(mix);

    // 6. Select effective loop depth and sampling parameters
    const float loop_bias = bounded_bias(ml_out.bandit_loop_bias + bounded_bias(req.loop_bias, 0.12f), 0.25f);
    int loop_depth = l_out.loop_prob + loop_bias >= cfg_.loop_threshold ? 2 : 1;
    if (ml_out.escalate_loop) loop_depth = 2;
    if (req.sampling.force_loop_depth == 1 || req.sampling.force_loop_depth == 2) {
        loop_depth = req.sampling.force_loop_depth;
    }
    if (!loop_core_.valid()) loop_depth = 1;
    recent_loop_ema_ = 0.7f * recent_loop_ema_ + 0.3f * static_cast<float>(loop_depth - 1);

    const float eff_temp = (req.sampling.temperature <= 0.0f)
                               ? 0.0f
                               : std::clamp(req.sampling.temperature + t_out.delta_temp + ml_out.bandit_temp_delta +
                                            bounded_bias(req.temperature_bias, 0.12f),
                                            0.0f, 2.0f);
    const float eff_top_p = std::clamp(req.sampling.top_p + t_out.delta_top_p, 0.05f, 1.0f);

    // 7. Autoregressive streaming decode (lock-once sparse parallel LoRA view)
    const ActiveLoraView decode_loras = loras_.prepare_active_view(DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
    std::mt19937_64 rng(req.sampling.seed ? req.sampling.seed : std::random_device{}());
    Utf8StreamDecoder utf8;
    const auto t_dec0 = std::chrono::steady_clock::now();
    float ent_sum = 0.0f;

    for (int step = 0; step < req.sampling.max_new_tokens; ++step) {
        if (req.should_abort && req.should_abort()) {
            res.aborted = true;
            break;
        }
        if (!logits) break;
        float ent = 0.0f;
        const int32_t next_id = sample_token(logits_.data(), eff_temp, eff_top_p,
                                             req.sampling.top_k, recent_tokens_,
                                             req.sampling.repetition_penalty,
                                             req.sampling.repeat_last_n, rng, &ent);
        ent_sum += ent;

        if (next_id == header_.eos_id || next_id == header_.im_end_id) {
            forward_token_with_loras(next_id, loop_depth, false, decode_loras);
            res.stopped_on_eos = true;
            break;
        }

        res.generated_tokens.push_back(next_id);
        std::string chunk;
        if (tokenizer_.is_loaded()) {
            chunk = tokenizer_.decode_token_streaming(next_id, utf8, false);
        }
        if (!chunk.empty()) res.text.append(chunk);
        if (req.on_token && !req.on_token(chunk, next_id)) {
            res.aborted = true;
            break;
        }

        // The last visible token belongs to the next turn's context, even at the cap.
        logits = forward_token_with_loras(next_id, loop_depth,
                                          step + 1 < req.sampling.max_new_tokens, decode_loras);
    }

    const std::string tail = utf8.flush();
    if (!tail.empty()) {
        res.text.append(tail);
        if (req.on_token && !res.aborted) {
            if (!req.on_token(tail, -1)) res.aborted = true;
        }
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    const double dec_sec = std::max(std::chrono::duration<double>(t_dec1 - t_dec0).count(), 1e-6);

    telemetry_.state = state_;
    telemetry_.prefill_tokens = static_cast<uint32_t>(prompt.size());
    telemetry_.tokens_generated = static_cast<uint32_t>(res.generated_tokens.size());
    telemetry_.prefill_tok_per_sec = static_cast<double>(prompt.size()) / pf_sec;
    telemetry_.decode_tok_per_sec = static_cast<double>(res.generated_tokens.size()) / dec_sec;
    telemetry_.active_loop_depth = loop_depth;
    telemetry_.kv_used = kv_ring_.active_len(0, 0);
    telemetry_.kv_capacity = kv_ring_.total_slot_capacity();
    telemetry_.kv_sink_len = kv_ring_.sink_len(0, 0);
    telemetry_.kv_evicted = kv_ring_.evicted_count(0, 0);
    telemetry_.total_tokens_seen = kv_ring_.total_pushed(0, 0);
    telemetry_.lora_mix = loras_.snapshot();
    telemetry_.router_out = r_out;
    telemetry_.loop_out = l_out;
    telemetry_.telemetry_out = t_out;
    telemetry_.ml_out = ml_out;
    telemetry_.routing_features = feats;
    telemetry_.effective_temperature = eff_temp;
    telemetry_.effective_top_p = eff_top_p;
    telemetry_.avg_token_entropy = res.generated_tokens.empty()
                                       ? 0.0f
                                       : (ent_sum / static_cast<float>(res.generated_tokens.size()));

    res.telemetry = telemetry_;
    return res;
}

} // namespace yaver
