#include "model/engine.hpp"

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

#if defined(_OPENMP)
#include <omp.h>
#endif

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
    attn_scores_.assign(std::max<uint32_t>(total_kv, 1u), 0.0f);
    q_rot_.assign(header_.head_dim, 0.0f);
    k_rot_.assign(header_.head_dim, 0.0f);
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
}

bool YaverModelEngine::load(const EngineConfig& cfg, std::string* err) {
    unload();
    cfg_ = cfg;
    cfg_.num_threads = yvr_clamp_threads(cfg_.num_threads);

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
    ::madvise(map, file_size, MADV_RANDOM);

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

void YaverModelEngine::reset_context() noexcept {
    kv_ring_.clear();
    std::fill(pooled_hidden_.begin(), pooled_hidden_.end(), 0.0f);
    std::fill(pooled_accum_.begin(), pooled_accum_.end(), 0.0f);
    pooled_count_ = 0;
    recent_tokens_.clear();
}

void YaverModelEngine::run_layer(uint32_t layer_idx, uint32_t kv_slot, int64_t logical_pos) {
    const LayerWeights& lw = layers_[layer_idx];
    const int h = static_cast<int>(header_.hidden_size);
    const int ffn = static_cast<int>(header_.intermediate_size);
    const int q_dim = static_cast<int>(q_dim_);
    const int kv_dim = static_cast<int>(kv_dim_);
    const int head_dim = static_cast<int>(header_.head_dim);
    const int num_heads = static_cast<int>(header_.num_heads);
    const int num_kv_heads = static_cast<int>(header_.num_kv_heads);
    const int gqa_ratio = num_heads / num_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int threads = cfg_.num_threads;

    // 1. Attention RMSNorm + Q8_0 activation quantization
    quant::rmsnorm_avx2(h_.data(), lw.in_norm, h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);

    // 2. Q/K/V projections + parallel Dynamic LoRA injection
    quant::matvec_q4_0(lw.q_proj, x_q8_.data(), q_.data(), q_dim, h, threads);
    quant::matvec_q4_0(lw.k_proj, x_q8_.data(), k_.data(), kv_dim, h, threads);
    quant::matvec_q4_0(lw.v_proj, x_q8_.data(), v_.data(), kv_dim, h, threads);

    loras_.apply_delta(layer_idx, LoraProjId::Q, x_q8_.data(), h_norm_.data(), h,
                       q_.data(), q_dim, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));
    loras_.apply_delta(layer_idx, LoraProjId::K, x_q8_.data(), h_norm_.data(), h,
                       k_.data(), kv_dim, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));
    loras_.apply_delta(layer_idx, LoraProjId::V, x_q8_.data(), h_norm_.data(), h,
                       v_.data(), kv_dim, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));

    // 3. Store PRE-RoPE K and raw V in Continuous KV Ring
    kv_ring_.append(layer_idx, kv_slot, logical_pos, k_.data(), v_.data());

    // 4. GQA Attention over Continuous KV Ring (re-applying relative RoPE for RoPE layers)
    const bool use_rope = kv_ring_.is_rope_layer(layer_idx);
    const uint32_t seq_len = kv_ring_.active_len(layer_idx, kv_slot);
    if (use_rope) {
        const int q_eff_pos = kv_ring_.effective_query_pos(layer_idx, kv_slot, logical_pos);
        quant::rope_apply_inplace(q_.data(), num_heads, head_dim, q_eff_pos, header_.rope_theta);
    }

    std::fill(attn_out_.begin(), attn_out_.end(), 0.0f);
    // Reuse scratch attn_scores_ buffer across layers (zero per-token heap allocation!)
    const size_t needed_scores = static_cast<size_t>(gqa_ratio) * seq_len;
    if (attn_scores_.size() < needed_scores) {
        attn_scores_.resize(needed_scores, 0.0f);
    }

    for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
        const int qh_base = kvh * gqa_ratio;

        for (uint32_t t = 0; t < seq_len; ++t) {
            const float* k_raw = nullptr;
            const float* v_raw = nullptr;
            int64_t k_log_pos = 0;
            int k_eff_pos = 0;
            kv_ring_.get_entry(layer_idx, kv_slot, t, k_raw, v_raw, k_log_pos, k_eff_pos);

            const float* k_use = k_raw + static_cast<size_t>(kvh) * head_dim;
            if (use_rope) {
                std::memcpy(k_rot_.data(), k_use, static_cast<size_t>(head_dim) * sizeof(float));
                quant::rope_apply_inplace(k_rot_.data(), 1, head_dim, k_eff_pos, header_.rope_theta);
                k_use = k_rot_.data();
            }

            for (int g = 0; g < gqa_ratio; ++g) {
                const float* q_h = q_.data() + static_cast<size_t>(qh_base + g) * head_dim;
                attn_scores_[static_cast<size_t>(g) * seq_len + t] =
                    quant::vec_dot_f32_avx2(q_h, k_use, head_dim) * inv_sqrt_hd;
            }
        }

        for (int g = 0; g < gqa_ratio; ++g) {
            float* sc = attn_scores_.data() + static_cast<size_t>(g) * seq_len;
            quant::softmax_inplace(sc, static_cast<int>(seq_len));
            float* out_h = attn_out_.data() + static_cast<size_t>(qh_base + g) * head_dim;
            for (uint32_t t = 0; t < seq_len; ++t) {
                const float* k_raw = nullptr;
                const float* v_raw = nullptr;
                int64_t k_log_pos = 0;
                int k_eff_pos = 0;
                kv_ring_.get_entry(layer_idx, kv_slot, t, k_raw, v_raw, k_log_pos, k_eff_pos);
                const float* v_h = v_raw + static_cast<size_t>(kvh) * head_dim;
                const float w = sc[t];
                for (int d = 0; d < head_dim; ++d) {
                    out_h[d] += w * v_h[d];
                }
            }
        }
    }

    // 5. Output projection + Dynamic LoRA + residual
    quant::quantize_row_q8_0(attn_out_.data(), x_q8_.data(), q_dim);
    quant::matvec_q4_0(lw.o_proj, x_q8_.data(), proj_tmp_.data(), h, q_dim, threads);
    loras_.apply_delta(layer_idx, LoraProjId::O, x_q8_.data(), attn_out_.data(), q_dim,
                       proj_tmp_.data(), h, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));
    for (int i = 0; i < h; ++i) h_[i] += proj_tmp_[i];

    // 6. SwiGLU FFN + Dynamic LoRA + residual
    quant::rmsnorm_avx2(h_.data(), lw.post_norm, h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);
    quant::matvec_q4_0(lw.gate_proj, x_q8_.data(), gate_.data(), ffn, h, threads);
    quant::matvec_q4_0(lw.up_proj, x_q8_.data(), up_.data(), ffn, h, threads);

    loras_.apply_delta(layer_idx, LoraProjId::GATE, x_q8_.data(), h_norm_.data(), h,
                       gate_.data(), ffn, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));
    loras_.apply_delta(layer_idx, LoraProjId::UP, x_q8_.data(), h_norm_.data(), h,
                       up_.data(), ffn, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));

    quant::silu_mul_avx2(gate_.data(), up_.data(), ffn_mid_.data(), ffn);
    quant::quantize_row_q8_0(ffn_mid_.data(), ffn_q8_.data(), ffn);
    quant::matvec_q4_0(lw.down_proj, ffn_q8_.data(), proj_tmp_.data(), h, ffn, threads);
    loras_.apply_delta(layer_idx, LoraProjId::DOWN, ffn_q8_.data(), ffn_mid_.data(), ffn,
                       proj_tmp_.data(), h, lora_scratch_.data(),
                       static_cast<int>(lora_scratch_.size()),
                       lora_scratch_q8_.data(), static_cast<int>(lora_scratch_q8_.size()));
    for (int i = 0; i < h; ++i) h_[i] += proj_tmp_[i];
}

const float* YaverModelEngine::forward_token(int32_t token_id, int loop_depth, bool compute_logits) {
    if (state_ != EngineState::READY) return nullptr;
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= header_.vocab_size) {
        token_id = 0;
    }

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
            // Pass 0 with step_embed[0] on KV slot 0
            for (int i = 0; i < h; ++i) h_[i] += loop_core_.step_embed[i];
            for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                run_layer(jl, 0u, pos);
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
                    run_layer(jl, 1u, pos);
                }

                // Fuse: h_out = h_0 + tanh(gate_alpha) * (h_1 - h_0)
                for (int i = 0; i < h; ++i) {
                    h_[i] = h_0_[i] + std::tanh(loop_core_.gate_alpha[i]) * (h_[i] - h_0_[i]);
                }
            } else {
                // Keep KV slot 1 aligned only if needed? No — slot 1 stays cleanly independent per step.
            }

            l = header_.loop_end_layer;
            continue;
        }
        run_layer(l, 0u, pos);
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

    // Tied Q8_0 lm_head
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);
    quant::matvec_q8_0(embed_tokens_, x_q8_.data(), logits_.data(),
                       static_cast<int>(header_.vocab_size), h, cfg_.num_threads);
    return logits_.data();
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
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        if (entropy_out) *entropy_out = 0.0f;
        return best;
    }

    const float inv_t = 1.0f / temperature;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        const float v = std::isfinite(logits[i]) ? (logits[i] * inv_t) : -1e9f;
        cand.emplace_back(v, i);
    }

    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (k < V) {
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(static_cast<size_t>(k));
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float max_l = cand[0].first;
    float sum = 0.0f;
    for (auto& p : cand) {
        p.first = std::exp(p.first - max_l);
        sum += p.first;
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(cand.size()));
    float entropy = 0.0f;
    for (auto& p : cand) {
        p.first *= inv_sum;
        if (p.first > 1e-12f) entropy -= p.first * std::log(p.first);
    }
    if (entropy_out) *entropy_out = entropy;

    // Nucleus top-p cutoff
    const float p_lim = std::clamp(top_p, 0.01f, 1.0f);
    float cum = 0.0f;
    size_t keep = 0;
    for (; keep < cand.size(); ++keep) {
        cum += cand[keep].first;
        if (cum >= p_lim) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;

    std::uniform_real_distribution<float> dist(0.0f, cum);
    const float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += cand[i].first;
        if (acc >= r) return cand[i].second;
    }
    return cand[keep - 1].second;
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

    // 1. Reset prefill pooled hidden accumulator for this turn (KV ring persists!)
    std::fill(pooled_accum_.begin(), pooled_accum_.end(), 0.0f);
    pooled_count_ = 0;

    // 2. Prefill (populate both KV slot 0 & slot 1 for looped layers when loop core is active)
    const auto t_pf0 = std::chrono::steady_clock::now();
    const float* logits = nullptr;
    const int pf_depth = (req.sampling.force_loop_depth == 1)
                             ? 1
                             : (loop_core_.valid() ? 2 : 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        const bool need_logits = (i + 1 == prompt.size());
        logits = forward_token(prompt[i], pf_depth, need_logits);
    }
    const auto t_pf1 = std::chrono::steady_clock::now();
    const double pf_sec = std::max(std::chrono::duration<double>(t_pf1 - t_pf0).count(), 1e-6);

    // 3. Build 16 features & evaluate 3 Built-in Neural Engines (prefer raw user_text over full system prompt)
    const std::string_view signal_text = !req.user_text.empty() ? req.user_text : req.prompt_text;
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

    // 4. Execute all 6 DynamicML plugins in parallel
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
    std::array<float, 4> mix = r_out.lora_weights;
    for (size_t i = 0; i < 4; ++i) {
        mix[i] = std::max(0.0f, mix[i] + ml_out.bandit_lora_delta[i]);
    }
    const float mix_sum = mix[0] + mix[1] + mix[2] + mix[3];
    if (mix_sum > 1e-6f) {
        for (float& m : mix) m /= mix_sum;
    }
    loras_.set_auto_weights(mix);

    // 6. Select effective loop depth and sampling parameters
    int loop_depth = l_out.recommended_depth;
    if (ml_out.escalate_loop) loop_depth = 2;
    if (req.sampling.force_loop_depth == 1 || req.sampling.force_loop_depth == 2) {
        loop_depth = req.sampling.force_loop_depth;
    }
    if (!loop_core_.valid()) loop_depth = 1;
    recent_loop_ema_ = 0.7f * recent_loop_ema_ + 0.3f * static_cast<float>(loop_depth - 1);

    const float eff_temp = (req.sampling.temperature <= 0.0f)
                               ? 0.0f
                               : std::clamp(req.sampling.temperature + t_out.delta_temp + ml_out.bandit_temp_delta,
                                            0.0f, 2.0f);
    const float eff_top_p = std::clamp(req.sampling.top_p + t_out.delta_top_p, 0.05f, 1.0f);

    // 7. Autoregressive streaming decode
    std::mt19937_64 rng(req.sampling.seed ? req.sampling.seed : std::random_device{}());
    Utf8StreamDecoder utf8;
    const auto t_dec0 = std::chrono::steady_clock::now();
    float ent_sum = 0.0f;

    for (int step = 0; step < req.sampling.max_new_tokens; ++step) {
        if (!logits) break;
        float ent = 0.0f;
        const int32_t next_id = sample_token(logits_.data(), eff_temp, eff_top_p,
                                             req.sampling.top_k, recent_tokens_,
                                             req.sampling.repetition_penalty,
                                             req.sampling.repeat_last_n, rng, &ent);
        ent_sum += ent;

        if (next_id == header_.eos_id || next_id == header_.im_end_id) {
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

        if (step + 1 < req.sampling.max_new_tokens) {
            logits = forward_token(next_id, loop_depth, true);
        }
    }

    const std::string tail = utf8.flush();
    if (!tail.empty()) {
        res.text.append(tail);
        if (req.on_token && !res.aborted) {
            req.on_token(tail, -1);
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
    telemetry_.effective_temperature = eff_temp;
    telemetry_.effective_top_p = eff_top_p;
    telemetry_.avg_token_entropy = res.generated_tokens.empty()
                                       ? 0.0f
                                       : (ent_sum / static_cast<float>(res.generated_tokens.size()));

    res.telemetry = telemetry_;
    return res;
}

} // namespace yaver
