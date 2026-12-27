#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace yaver {

struct TelemetryContext {
    std::string_view prompt_text;
    bool is_online = false;
    bool last_tool_ok = true;
    int error_streak = 0;
    float context_pressure = 0.0f;  // [0, 1]
    float loop_history = 0.0f;      // recent avg loop depth - 1 in [0, 1]
    float avg_token_entropy = 0.0f; // recent generation entropy
    int turn_count = 0;
};

struct RouterOutput {
    std::array<float, 4> lora_weights{0.25f, 0.25f, 0.25f, 0.25f}; // tools, code, multilingual, verify
    std::array<float, 6> ml_gates{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    bool from_neural_weights = false;
};

struct LoopOutput {
    float loop_prob = 0.0f;
    int recommended_depth = 1; // 1 or 2
    bool from_neural_weights = false;
};

struct TelemetryOutput {
    float delta_temp = 0.0f;    // [-0.5, 0.5]
    float delta_top_p = 0.0f;   // [-0.25, 0.25]
    float verify_boost = 0.0f;  // [0, 1]
    int recall_depth = 4;       // [1, 8]
    bool from_neural_weights = false;
};

struct F32TensorView {
    const float* data = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool valid() const noexcept { return data != nullptr && rows > 0 && cols > 0; }
};

class NeuralEngines {
public:
    static constexpr size_t NUM_FEATURES = 16;

    using TensorLookup = std::function<F32TensorView(std::string_view name)>;

    // Build exact 16 lexical/telemetry features normalized to [0, 1].
    static std::array<float, NUM_FEATURES> build_features(const TelemetryContext& ctx);

    bool load(uint32_t hidden_size, const TensorLookup& lookup);
    void clear() noexcept;

    bool has_router() const noexcept { return router_.valid(); }
    bool has_loop() const noexcept { return loop_.valid(); }
    bool has_telemetry() const noexcept { return telemetry_.valid(); }

    RouterOutput eval_router(const float* pooled_hidden, size_t hidden_size,
                             const std::array<float, NUM_FEATURES>& features) const;
    LoopOutput eval_loop(const float* pooled_hidden, size_t hidden_size,
                         const std::array<float, NUM_FEATURES>& features,
                         float threshold = 0.5f) const;
    TelemetryOutput eval_telemetry(const float* pooled_hidden, size_t hidden_size,
                                   const std::array<float, NUM_FEATURES>& features) const;

private:
    struct MlpWeights {
        F32TensorView w1; // [h, in_dim]
        F32TensorView b1; // [h]
        F32TensorView w2; // [out_dim, h]
        F32TensorView b2; // [out_dim]
        uint32_t in_dim = 0;
        uint32_t hidden_dim = 0;
        uint32_t out_dim = 0;

        bool valid() const noexcept {
            return w1.valid() && b1.valid() && w2.valid() && b2.valid() &&
                   w1.cols == in_dim && w1.rows == hidden_dim &&
                   b1.rows == hidden_dim &&
                   w2.cols == hidden_dim && w2.rows == out_dim &&
                   b2.rows == out_dim;
        }
    };

    static bool load_mlp(const TensorLookup& lookup, std::string_view prefix,
                         uint32_t expected_in, uint32_t expected_out, MlpWeights& dst);
    static void eval_mlp(const MlpWeights& m, const float* pooled_hidden,
                         const std::array<float, NUM_FEATURES>& features,
                         float* out_logits);

    uint32_t hidden_size_ = 0;
    MlpWeights router_;
    MlpWeights loop_;
    MlpWeights telemetry_;
};

} // namespace yaver
