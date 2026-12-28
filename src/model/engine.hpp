#pragma once

#include "cognition/ir.hpp"
#include "ml/dynamic_ml.hpp"
#include "model/compute_pool.hpp"
#include "model/kv_ring.hpp"
#include "model/neural_engines.hpp"
#include "model/quant_avx2.hpp"
#include "model/tokenizer.hpp"
#include "model/ylora.hpp"
#include "model/yvr_format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver {

enum class EngineState : uint8_t {
    UNLOADED = 0,
    MODEL_MISSING = 1,
    ERROR = 2,
    READY = 3,
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float repetition_penalty = 1.08f;
    int repeat_last_n = 64;
    int max_new_tokens = 256;
    int force_loop_depth = 0; // 0 = auto (NeuralEngine + ChaosDetector), 1..4 = forced
    uint64_t seed = 0;        // 0 = nondeterministic
    float min_p = 0.05f;                   // 0 disables
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    float dry_multiplier = 0.8f;           // 0 disables
    float dry_base = 1.75f;
    int dry_allowed_length = 2;
    float dola_alpha = 0.0f;               // 0 disables; >0 enables sparse top-64 APC-DoLa (final vs pre-loop h13)
    bool adaptive_entropy_sampling = true; // subtle Entropix modulation when temperature > 0
    bool enable_repetition_watchdog = true;
    int max_loop_depth = 4;                // force_loop_depth supports 0=auto, 1..4
    bool enable_speculative_lookup = true; // lossless prompt/n-gram lookup speculative decoding
    int speculative_draft_tokens = 4;      // 0..4
    bool enable_evc_loop = true;           // Expected-Value-of-Computation adaptive L1/L2 depth
};

struct EngineConfig {
    std::string model_path;
    std::string loras_dir = "loras";
    uint32_t ring_capacity_override = 0; // 0 = use header.max_context
    uint32_t sink_tokens_override = 0;   // 0 = use header.sink_tokens
    int num_threads = 6;                 // bounded <= 6 for Ryzen 5 7530U
    float loop_threshold = 0.5f;
    CpuMode cpu_mode = CpuMode::BALANCED;
};

struct EngineTelemetry {
    EngineState state = EngineState::UNLOADED;
    double prefill_tok_per_sec = 0.0;
    double decode_tok_per_sec = 0.0;
    int active_loop_depth = 1;
    uint32_t prefill_tokens = 0;
    uint32_t tokens_generated = 0;
    uint32_t kv_used = 0;
    uint32_t kv_capacity = 0;
    uint32_t kv_sink_len = 0;
    uint64_t kv_evicted = 0;
    uint64_t total_tokens_seen = 0;
    std::vector<LoraStatus> lora_mix;
    RouterOutput router_out;
    LoopOutput loop_out;
    TelemetryOutput telemetry_out;
    ml::DynamicMLOutput ml_out;
    std::array<float, NeuralEngines::NUM_FEATURES> routing_features{};
    float effective_temperature = 0.0f;
    float effective_top_p = 0.0f;
    float avg_token_entropy = 0.0f;
    float avg_loop_depth = 1.0f;
    float avg_varentropy = 0.0f;
    uint32_t dola_triggers = 0;
    uint32_t loop_reverts = 0;
    float avg_top1_margin = 1.0f;
    uint32_t speculative_drafted = 0;
    uint32_t speculative_accepted = 0;
    uint32_t forced_grammar_tokens = 0;
};

struct EngineInspectInfo {
    EngineState state = EngineState::UNLOADED;
    std::string model_path;
    std::string error_message;
    std::string metadata_json;
    uint64_t file_size_bytes = 0;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t loop_start_layer = 0;
    uint32_t loop_end_layer = 0;
    uint32_t max_loop_steps = 0;
    bool has_loop_core = false;
    bool has_neural_engines = false;
    bool has_tokenizer = false;
    size_t loaded_loras = 0;
    size_t kv_memory_bytes = 0;
};

struct GenerateRequest {
    std::string_view prompt_text;
    std::string_view user_text;         // raw user turn text for Neural Engines (avoids SYSTEM_PROMPT false triggers)
    std::vector<int32_t> prompt_tokens; // used if non-empty; otherwise prompt_text is encoded
    std::string_view candidate_command; // optional command forwarded to ActionRiskClassifier
    bool is_online = false;
    bool last_tool_ok = true;
    int error_streak = 0;
    int turn_count = 0;
    double now_unix_sec = 0.0;
    SamplingParams sampling;
    // Hints from the local intent router and the persisted supervisor.
    std::array<float, 4> lora_bias{};
    float temperature_bias = 0.0f;
    float loop_bias = 0.0f;
    // Return false from callback to abort streaming generation cleanly.
    std::function<bool(std::string_view utf8_chunk, int32_t token_id)> on_token;
    // Optional cooperative abort check polled before prefill, between prefill layers, and during decode.
    std::function<bool()> should_abort;
    cognition::ILogitConstraint* logit_constraint = nullptr; // optional grammar/JSON constraint
    std::array<float, 4> prefill_lora_weights{};
    bool has_prefill_lora_weights = false;
};

struct GenerateResult {
    std::string text;
    std::vector<int32_t> generated_tokens;
    bool stopped_on_eos = false;
    bool stopped_on_repetition = false;
    bool aborted = false;
    bool prefill_aborted = false;
    EngineTelemetry telemetry;
};

class YaverModelEngine {
public:
    YaverModelEngine() = default;
    ~YaverModelEngine();

    YaverModelEngine(const YaverModelEngine&) = delete;
    YaverModelEngine& operator=(const YaverModelEngine&) = delete;

    bool load(const EngineConfig& cfg, std::string* err = nullptr);
    void unload() noexcept;

    EngineState state() const noexcept { return state_; }
    bool is_ready() const noexcept { return state_ == EngineState::READY; }
    const std::string& last_error() const noexcept { return last_error_; }
    const YvrHeader& header() const noexcept { return header_; }

    EngineInspectInfo inspect() const;
    EngineTelemetry telemetry() const noexcept { return telemetry_; }

    YvrTokenizer& tokenizer() noexcept { return tokenizer_; }
    const YvrTokenizer& tokenizer() const noexcept { return tokenizer_; }

    DynamicLoraBank& loras() noexcept { return loras_; }
    const DynamicLoraBank& loras() const noexcept { return loras_; }

    NeuralEngines& neural_engines() noexcept { return engines_; }
    const NeuralEngines& neural_engines() const noexcept { return engines_; }

    ContinuousKvRing& kv_ring() noexcept { return kv_ring_; }
    const ContinuousKvRing& kv_ring() const noexcept { return kv_ring_; }

    ml::DynamicMLManager& dynamic_ml() noexcept { return dynamic_ml_; }
    const ml::DynamicMLManager& dynamic_ml() const noexcept { return dynamic_ml_; }

    void reset_context() noexcept;
    bool needs_turn_delimiter() const noexcept {
        return !recent_tokens_.empty() && recent_tokens_.back() != header_.im_end_id &&
               recent_tokens_.back() != header_.eos_id;
    }

    void set_cpu_mode(CpuMode mode) noexcept {
        cpu_mode_.store(mode, std::memory_order_release);
    }
    CpuMode cpu_mode() const noexcept {
        return cpu_mode_.load(std::memory_order_acquire);
    }

    class GenerationCheckpoint {
        friend class YaverModelEngine;
        ContinuousKvRing::Checkpoint kv;
        std::vector<int32_t> recent;
        std::vector<float> pooled, accum, h_pre_loop;
        uint64_t pooled_count = 0;
        float loop_ema = 0;
        float recent_varentropy = 0.0f;
        float recent_top1_margin = 1.0f;
        float last_repetition_ratio = 0.0f;
        bool has_pre_loop = false;
        EngineTelemetry telemetry;
        std::vector<LoraStatus> adapters;
    };
    GenerationCheckpoint snapshot_kv() const;
    bool rollback_kv(const GenerationCheckpoint& checkpoint);

    bool push_token_no_logits(int32_t token_id, int loop_depth = 1);

    static constexpr int kPrefillBatchSize = 16;

    // Single-token forward pass advancing the Continuous KV Ring by 1 logical position.
    // Returns pointer to logits buffer (length vocab_size) if compute_logits==true, else nullptr.
    const float* forward_token(int32_t token_id, int loop_depth = 1, bool compute_logits = true);

    // Batched multi-token prefill sharing Q4_0 weight & LoRA reads across up to kPrefillBatchSize tokens.
    // Mathematically matches sequential forward_token() calls (causal KV ring + relative RoPE + looped core).
    const float* forward_tokens_batch(const int32_t* token_ids, int batch_size,
                                      int loop_depth = 1, bool compute_last_logits = true);

    // Current pooled normalized hidden state (length hidden_size).
    const std::vector<float>& pooled_hidden() const noexcept { return pooled_hidden_; }

    // Full prefill + metacognitive routing + parallel DynamicML + streaming decode.
    GenerateResult generate(const GenerateRequest& req);

    // Standalone sampler over a logits vector of length vocab_size.
    int32_t sample_token(float* logits, float temperature, float top_p, int top_k,
                         const std::vector<int32_t>& recent_tokens,
                         float repetition_penalty, int repeat_last_n,
                         std::mt19937_64& rng, float* entropy_out = nullptr) const;

    // Extended SOTA sampler (Min-P, frequency/presence, DRY, Entropix modulation, raw entropy+varentropy).
    int32_t sample_token_ex(float* logits, const SamplingParams& sp,
                            float eff_temp, float eff_top_p,
                            const std::vector<int32_t>& recent_tokens,
                            std::mt19937_64& rng,
                            float* raw_entropy_out = nullptr,
                            float* raw_varentropy_out = nullptr) const;

private:
    struct RawTensor {
        const uint8_t* ptr = nullptr;
        uint32_t dtype = 0;
        uint32_t ndim = 0;
        uint32_t shape[4]{};
        uint64_t nbytes = 0;
    };

    struct LayerWeights {
        const float* in_norm = nullptr;
        const float* post_norm = nullptr;
        const BlockQ4_0* q_proj = nullptr;
        const BlockQ4_0* k_proj = nullptr;
        const BlockQ4_0* v_proj = nullptr;
        const BlockQ4_0* o_proj = nullptr;
        const BlockQ4_0* gate_proj = nullptr;
        const BlockQ4_0* up_proj = nullptr;
        const BlockQ4_0* down_proj = nullptr;
    };

    struct LoopCoreWeights {
        const float* step_embed = nullptr;   // [2, hidden_size]
        const float* gate_alpha = nullptr;   // [hidden_size]
        const float* bridge_norm = nullptr;  // [hidden_size]
        const float* bridge_down = nullptr;  // [bridge_dim, hidden_size]
        const float* bridge_up = nullptr;    // [hidden_size, bridge_dim]
        uint32_t bridge_dim = 0;
        bool valid() const noexcept {
            return step_embed && gate_alpha && bridge_norm && bridge_down && bridge_up && bridge_dim > 0;
        }
    };

    const RawTensor* find_tensor(std::string_view name) const;
    F32TensorView find_f32_tensor(std::string_view name) const;
    bool bind_backbone_tensors(std::string* err);
    void allocate_scratch();
    void compute_attention_single(uint32_t layer_idx, uint32_t kv_slot, int64_t logical_pos,
                                  float* q_buf, float* out_buf, int num_threads);
    bool apply_sparse_apc_dola(float* logits, float alpha);
    void run_layer(uint32_t layer_idx, uint32_t kv_slot, int64_t logical_pos,
                   const ActiveLoraView& active_loras, bool overwrite_last = false);
    void run_layer_batch(uint32_t layer_idx, uint32_t kv_slot, int64_t pos_start, int batch_size,
                         const ActiveLoraView& active_loras);
    const float* forward_token_with_loras(int32_t token_id, int loop_depth, bool compute_logits,
                                          const ActiveLoraView& active_loras);
    bool run_chunk_hidden(const int32_t* token_ids, int chunk, int loop_depth,
                          const ActiveLoraView& active_loras,
                          const std::function<bool()>* should_abort = nullptr,
                          bool* aborted_out = nullptr);
    bool forward_tokens_batch_all_logits(const int32_t* token_ids, int batch_size,
                                         int loop_depth, const ActiveLoraView& active_loras,
                                         float* all_logits_out);
    const float* forward_tokens_batch_with_loras(const int32_t* token_ids, int batch_size,
                                                 int loop_depth, bool compute_last_logits,
                                                 const ActiveLoraView& active_loras,
                                                 const std::function<bool()>* should_abort = nullptr,
                                                 bool* aborted_out = nullptr);

    EngineState state_ = EngineState::UNLOADED;
    EngineConfig cfg_;
    std::atomic<CpuMode> cpu_mode_{CpuMode::BALANCED};
    std::string last_error_;
    std::string metadata_json_;

    uint8_t* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    YvrHeader header_{};

    std::unordered_map<std::string, RawTensor> tensor_map_;
    const BlockQ8_0* embed_tokens_ = nullptr;
    const float* final_norm_ = nullptr;
    std::vector<LayerWeights> layers_;
    LoopCoreWeights loop_core_;

    YvrTokenizer tokenizer_;
    DynamicLoraBank loras_;
    NeuralEngines engines_;
    ContinuousKvRing kv_ring_;
    ml::DynamicMLManager dynamic_ml_;
    EngineTelemetry telemetry_;

    // Pre-allocated scratch buffers (zero heap allocation inside hot forward loop)
    uint32_t q_dim_ = 0;
    uint32_t kv_dim_ = 0;
    std::vector<float> h_;
    std::vector<float> h_norm_;
    std::vector<float> h_0_;
    std::vector<float> h_ref_;
    std::vector<float> h_pre_loop_;
    std::vector<float> q_sink_;
    std::vector<float> h_cand_;
    std::vector<float> bridge_mid_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> attn_scores_;
    std::vector<const uint16_t*> attn_k_ptrs_;
    std::vector<const uint16_t*> attn_v_ptrs_;
    std::vector<int> attn_k_pos_;
    std::vector<float> q_rot_;
    std::vector<float> k_rot_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> ffn_mid_;
    std::vector<float> proj_tmp_;
    std::vector<float> logits_;
    std::vector<float> dola_h_norm_;
    std::vector<BlockQ8_0> dola_x_q8_;
    std::vector<float> pooled_hidden_;
    std::vector<float> pooled_accum_;
    uint64_t pooled_count_ = 0;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_0> ffn_q8_;
    std::vector<float> lora_scratch_;
    std::vector<BlockQ8_0> lora_scratch_q8_;
    std::vector<int32_t> recent_tokens_;
    float recent_loop_ema_ = 0.0f;
    float recent_varentropy_ = 0.0f;
    float recent_top1_margin_ = 1.0f;
    float last_repetition_ratio_ = 0.0f;
    bool has_pre_loop_ = false;
    int last_loop_depth_ = 1;

    // Precomputed RoPE table, precomputed tanh(gate_alpha), and batched prefill scratch
    quant::RopeTable rope_table_;
    std::vector<float> tanh_gate_alpha_;
    std::vector<float> h_batch_;
    std::vector<float> h_norm_batch_;
    std::vector<float> h_0_batch_;
    std::vector<float> q_batch_;
    std::vector<float> q_sink_batch_;
    std::vector<float> k_batch_;
    std::vector<float> v_batch_;
    std::vector<float> attn_out_batch_;
    std::vector<float> gate_batch_;
    std::vector<float> up_batch_;
    std::vector<float> ffn_mid_batch_;
    std::vector<float> proj_tmp_batch_;
    std::vector<BlockQ8_0> x_q8_batch_;
    std::vector<BlockQ8_0> ffn_q8_batch_;
    std::vector<float> spec_logits_;
    mutable std::vector<std::pair<float, int32_t>> sample_cand_;
    mutable std::vector<int32_t> sample_rep_buf_;
    mutable std::vector<std::pair<int32_t, int>> sample_dry_hits_;
};

} // namespace yaver
