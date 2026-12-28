#include "model/neural_engines.hpp"

#include "model/quant_avx2.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>

namespace yaver {
namespace {

inline float sigmoid_safe(float x) noexcept {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_safe(float x) noexcept {
    if (x >= 40.0f) return x;
    if (x <= -40.0f) return 0.0f;
    return x / (1.0f + std::exp(-x));
}

inline size_t fold_utf8_tr_lower_into(std::string_view src, char* out) noexcept {
    // Output length is always <= src.size() (Turkish dotted İ shrinks 2 bytes -> 'i').
    size_t w = 0;
    for (size_t i = 0; i < src.size(); ) {
        const unsigned char b0 = static_cast<unsigned char>(src[i]);
        if (b0 < 0x80u) {
            out[w++] = static_cast<char>((b0 >= 'A' && b0 <= 'Z') ? (b0 + ('a' - 'A')) : b0);
            ++i;
        } else if (i + 1 < src.size()) {
            const unsigned char b1 = static_cast<unsigned char>(src[i + 1]);
            if (b0 == 0xC4u && b1 == 0xB0u) {        // İ -> i
                out[w++] = 'i';
                i += 2;
            } else if (b0 == 0xC5u && b1 == 0x9Eu) { // Ş -> ş
                out[w++] = static_cast<char>(0xC5u);
                out[w++] = static_cast<char>(0x9Fu);
                i += 2;
            } else if (b0 == 0xC4u && b1 == 0x9Eu) { // Ğ -> ğ
                out[w++] = static_cast<char>(0xC4u);
                out[w++] = static_cast<char>(0x9Fu);
                i += 2;
            } else if (b0 == 0xC3u && b1 == 0x9Cu) { // Ü -> ü
                out[w++] = static_cast<char>(0xC3u);
                out[w++] = static_cast<char>(0xBCu);
                i += 2;
            } else if (b0 == 0xC3u && b1 == 0x96u) { // Ö -> ö
                out[w++] = static_cast<char>(0xC3u);
                out[w++] = static_cast<char>(0xB6u);
                i += 2;
            } else if (b0 == 0xC3u && b1 == 0x87u) { // Ç -> ç
                out[w++] = static_cast<char>(0xC3u);
                out[w++] = static_cast<char>(0xA7u);
                i += 2;
            } else {
                out[w++] = static_cast<char>(b0);
                ++i;
            }
        } else {
            out[w++] = static_cast<char>(b0);
            ++i;
        }
    }
    return w;
}

inline std::string_view fold_tr_lower_view(std::string_view src, char* stack_buf,
                                           size_t stack_cap, std::string& heap_buf) {
    if (src.size() <= stack_cap) {
        const size_t n = fold_utf8_tr_lower_into(src, stack_buf);
        return std::string_view(stack_buf, n);
    }
    heap_buf.resize(src.size());
    const size_t n = fold_utf8_tr_lower_into(src, heap_buf.data());
    heap_buf.resize(n);
    return heap_buf;
}

inline bool contains_ci(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || hay.empty()) return false;
    try {
        char hay_stack[512];
        char needle_stack[128];
        std::string hay_heap;
        std::string needle_heap;
        const std::string_view h = fold_tr_lower_view(hay, hay_stack, sizeof(hay_stack), hay_heap);
        const std::string_view nd = fold_tr_lower_view(needle, needle_stack, sizeof(needle_stack), needle_heap);
        return h.find(nd) != std::string_view::npos;
    } catch (...) {
        return false;
    }
}

inline int count_cues_folded(std::string_view folded_text, const char* const* words, size_t count) noexcept {
    int hits = 0;
    for (size_t i = 0; i < count; ++i) {
        if (folded_text.find(words[i]) != std::string_view::npos) ++hits;
    }
    return hits;
}

inline bool has_whole_word_folded(std::string_view folded_text, std::string_view word) noexcept {
    size_t pos = 0;
    while ((pos = folded_text.find(word, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) ||
            (!std::isalnum(static_cast<unsigned char>(folded_text[pos - 1])) &&
             static_cast<unsigned char>(folded_text[pos - 1]) < 0x80u);
        const size_t end = pos + word.size();
        const bool right_ok = (end == folded_text.size()) ||
            (!std::isalnum(static_cast<unsigned char>(folded_text[end])) &&
             static_cast<unsigned char>(folded_text[end]) < 0x80u);
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

} // namespace

std::array<float, NeuralEngines::NUM_FEATURES>
NeuralEngines::build_features(const TelemetryContext& ctx) {
    // Exact 16-feature contract matching training/build_dataset.py TELEMETRY_FEATURE_SPEC v1:
    //  [0] prompt_len_norm     [1] token_est_norm      [2] question_density   [3] code_hint
    //  [4] tool_hint           [5] turkish_char_ratio  [6] non_ascii_ratio    [7] chaos_score
    //  [8] logic_verify_hint   [9] delete_risk_flag   [10] mutation_intent   [11] online_flag
    // [12] last_tool_ok       [13] error_streak_norm  [14] context_pressure  [15] turn_depth_norm
    std::array<float, NUM_FEATURES> f{};
    const std::string_view t = ctx.prompt_text;
    const size_t n = t.size();

    size_t words = 0;
    bool in_word = false;
    size_t q_marks = 0;
    size_t sentences = 0;
    size_t alpha = 0;
    size_t upper = 0;
    size_t non_ascii_cp = 0;
    size_t tr_count = 0;
    size_t char_count = 0;

    for (size_t i = 0; i < n; ) {
        const unsigned char ub = static_cast<unsigned char>(t[i]);
        if (ub < 0x80u) {
            ++char_count;
            if (std::isspace(ub)) {
                in_word = false;
            } else if (!in_word) {
                in_word = true;
                ++words;
            }
            if (ub == '?') ++q_marks;
            if (ub == '.' || ub == '!' || ub == '?' || ub == '\n') ++sentences;
            if (std::isalpha(ub)) {
                ++alpha;
                if (std::isupper(ub)) ++upper;
            }
            ++i;
        } else {
            // Decode UTF-8 codepoint for accurate Turkish diacritic & non-ASCII counts
            uint32_t cp = 0;
            size_t step = 1;
            if ((ub & 0xE0u) == 0xC0u && i + 1 < n) {
                cp = ((ub & 0x1Fu) << 6) | (static_cast<unsigned char>(t[i + 1]) & 0x3Fu);
                step = 2;
            } else if ((ub & 0xF0u) == 0xE0u && i + 2 < n) {
                cp = ((ub & 0x0Fu) << 12) | ((static_cast<unsigned char>(t[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(t[i + 2]) & 0x3Fu);
                step = 3;
            } else if ((ub & 0xF8u) == 0xF0u && i + 3 < n) {
                cp = ((ub & 0x07u) << 18) | ((static_cast<unsigned char>(t[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(t[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(t[i + 3]) & 0x3Fu);
                step = 4;
            }
            ++char_count;
            ++non_ascii_cp;
            if (!in_word) { in_word = true; ++words; }
            // Turkish diacritics: ğĞşŞİıöÖüÜçÇ
            if (cp == 0x011F || cp == 0x011E || cp == 0x015F || cp == 0x015E ||
                cp == 0x0130 || cp == 0x0131 || cp == 0x00F6 || cp == 0x00D6 ||
                cp == 0x00FC || cp == 0x00DC || cp == 0x00E7 || cp == 0x00C7) {
                ++tr_count;
                ++alpha;
                if (cp == 0x011E || cp == 0x015E || cp == 0x0130 || cp == 0x00D6 ||
                    cp == 0x00DC || cp == 0x00C7) {
                    ++upper;
                }
            } else if (cp >= 0x00C0 && cp <= 0x024F) {
                ++alpha;
            }
            i += step;
        }
    }

    const float denom_sent = static_cast<float>(sentences > 0 ? sentences : 1);
    const float denom_alpha = static_cast<float>(alpha > 0 ? alpha : 1);
    const float denom_chars = static_cast<float>(char_count > 0 ? char_count : 1);

    static constexpr const char* kCodeMarkers[] = {
        "```", "::", "->", "#include", "def ", "struct ", "int ", "uint32_t",
        "cmake", "makefile", "gcc", "g++", "clang", "pytest", "avx2", "simd",
        "__m256", "std::", "bash", "python", "diff", "patch", "nullptr"
    };
    static constexpr const char* kToolMarkers[] = {
        "read_file", "edit_file", "write_file", "grep_text", "find_files",
        "list_dir", "web_search", "web_fetch", "read_document", "run_terminal",
        "sandbox_exec", "bridge_stage", "bridge_diff", "bridge_apply",
        "memory_search", "memory_save_fact", "doc_read", "doc_append", "doc_list",
        "curl", "jq", "rg ", "git ", "http", ".cpp", ".hpp", ".py", ".md", ".json"
    };
    static constexpr const char* kChaosMarkers[] = {
        "error", "fatal", "panic", "segfault", "sigsegv", "timeout", "corrupt",
        "broken", "???", "!!!", "truncated", "crash", "abort", "errno",
        "conflict", "interrupted", "garbled", "retry", "oom", "enospc"
    };
    static constexpr const char* kVerifyMarkers[] = {
        "prove", "verify", "check", "compare", "constraint", "step by step",
        "contradict", "edge case", "invariant", "root cause", "hallucinat",
        "validate", "audit", "alignment", "offset", "bound", "why ",
        "kan\xc4\xb1" "tla", "kanitla", "do\xc4\x9f" "rula", "tutars\xc4\xb1" "z", "tutarsiz",
        "pr\xc3\xbc" "fe", "v\xc3\xa9" "rifie", "verifica"
    };
    static constexpr const char* kDeleteMarkers[] = {
        "rm ", "rm -", "delete", "wipe", "unlink", "rmdir", "shred", "truncate",
        "git clean", "git reset --hard", "drop table", "remove all", "erase",
        "sil ", "siler misin", "temizle", "kald\xc4\xb1" "r", "kaldir",
        "l\xc3\xb6" "sch", "supprim", "borra"
    };
    static constexpr const char* kMutationMarkers[] = {
        "write ", "edit ", "patch", "apply", "modify", "update ", "create ",
        "install", "commit", "push", "refactor", "fix the file", "save to",
        "append", "yaz", "d\xc3\xbc" "zenle", "g\xc3\xbc" "ncelle", "uygula",
        "de\xc4\x9f" "i\xc5\x9f" "tir"
    };

    char folded_stack[512];
    std::string folded_heap;
    const std::string_view folded_t =
        fold_tr_lower_view(t, folded_stack, sizeof(folded_stack), folded_heap);

    const int code_hits = count_cues_folded(folded_t, kCodeMarkers, sizeof(kCodeMarkers) / sizeof(kCodeMarkers[0]));
    const int tool_hits = count_cues_folded(folded_t, kToolMarkers, sizeof(kToolMarkers) / sizeof(kToolMarkers[0]));
    const int chaos_hits = count_cues_folded(folded_t, kChaosMarkers, sizeof(kChaosMarkers) / sizeof(kChaosMarkers[0]));
    const int verify_hits = count_cues_folded(folded_t, kVerifyMarkers, sizeof(kVerifyMarkers) / sizeof(kVerifyMarkers[0]));
    int del_hits = count_cues_folded(folded_t, kDeleteMarkers, sizeof(kDeleteMarkers) / sizeof(kDeleteMarkers[0]));
    if (del_hits == 0 && has_whole_word_folded(folded_t, "sil")) ++del_hits;
    const int mut_hits = count_cues_folded(folded_t, kMutationMarkers, sizeof(kMutationMarkers) / sizeof(kMutationMarkers[0]));

    const bool punct_burst = (t.find("!!") != std::string_view::npos) ||
                             (t.find("??") != std::string_view::npos) ||
                             (t.find("ERR") != std::string_view::npos) ||
                             (t.find("FATAL") != std::string_view::npos);
    const float caps_ratio = static_cast<float>(upper) / denom_alpha;
    const float chaos_score = std::clamp(
        static_cast<float>(chaos_hits) * 0.28f + (punct_burst ? 0.25f : 0.0f) +
        std::max(0.0f, caps_ratio - 0.25f), 0.0f, 1.0f);

    f[0]  = std::min(1.0f, static_cast<float>(char_count) / 2000.0f);
    f[1]  = std::min(1.0f, static_cast<float>(words) / 400.0f);
    f[2]  = std::min(1.0f, static_cast<float>(q_marks) / denom_sent);
    f[3]  = std::min(1.0f, static_cast<float>(code_hits) / 4.0f);
    f[4]  = std::min(1.0f, static_cast<float>(tool_hits) / 4.0f);
    f[5]  = std::min(1.0f, (static_cast<float>(tr_count) / denom_alpha) * 8.0f);
    f[6]  = std::min(1.0f, (static_cast<float>(non_ascii_cp) / denom_chars) * 6.0f);
    f[7]  = chaos_score;
    f[8]  = std::min(1.0f, static_cast<float>(verify_hits) / 3.0f);
    f[9]  = (del_hits > 0) ? 1.0f : 0.0f;
    f[10] = (mut_hits > 0) ? 1.0f : 0.0f;
    f[11] = ctx.is_online ? 1.0f : 0.0f;
    f[12] = ctx.last_tool_ok ? 1.0f : 0.0f;
    f[13] = std::clamp(static_cast<float>(ctx.error_streak) / 5.0f, 0.0f, 1.0f);
    f[14] = std::clamp(ctx.context_pressure, 0.0f, 1.0f);
    f[15] = std::clamp(static_cast<float>(ctx.turn_count) / 20.0f, 0.0f, 1.0f);
    return f;
}

void NeuralEngines::clear() noexcept {
    hidden_size_ = 0;
    router_ = MlpWeights{};
    loop_ = MlpWeights{};
    telemetry_ = MlpWeights{};
}

bool NeuralEngines::load_mlp(const TensorLookup& lookup, std::string_view prefix,
                             uint32_t expected_in, uint32_t expected_out, MlpWeights& dst) {
    dst = MlpWeights{};
    const std::string p(prefix);
    const F32TensorView w1 = lookup(p + ".w1");
    const F32TensorView b1 = lookup(p + ".b1");
    const F32TensorView w2 = lookup(p + ".w2");
    const F32TensorView b2 = lookup(p + ".b2");
    if (!w1.valid() || !b1.valid() || !w2.valid() || !b2.valid()) return false;
    if (w1.cols != expected_in || w2.rows != expected_out ||
        b1.rows != w1.rows || w2.cols != w1.rows || b2.rows != expected_out) {
        return false;
    }
    dst.w1 = w1;
    dst.b1 = b1;
    dst.w2 = w2;
    dst.b2 = b2;
    dst.in_dim = expected_in;
    dst.hidden_dim = w1.rows;
    dst.out_dim = expected_out;
    return true;
}

bool NeuralEngines::load(uint32_t hidden_size, const TensorLookup& lookup) {
    clear();
    if (!lookup || hidden_size == 0) return false;
    hidden_size_ = hidden_size;
    const uint32_t in_dim = hidden_size + static_cast<uint32_t>(NUM_FEATURES);
    const bool r = load_mlp(lookup, "eng.router", in_dim, 10u, router_);
    const bool l = load_mlp(lookup, "eng.loop", in_dim, 1u, loop_);
    const bool t = load_mlp(lookup, "eng.telemetry", in_dim, 4u, telemetry_);
    return r || l || t;
}

void NeuralEngines::eval_mlp(const MlpWeights& m, const float* pooled_hidden,
                             const std::array<float, NUM_FEATURES>& features,
                             float* out_logits) {
    const uint32_t h_dim = m.in_dim - static_cast<uint32_t>(NUM_FEATURES);
    float hid_stack[256];
    std::vector<float> hid_heap;
    float* hid = hid_stack;
    if (m.hidden_dim > 256u) {
        hid_heap.resize(m.hidden_dim);
        hid = hid_heap.data();
    }
    for (uint32_t i = 0; i < m.hidden_dim; ++i) {
        const float* row = m.w1.data + static_cast<size_t>(i) * m.in_dim;
        float acc = m.b1.data[i];
        if (pooled_hidden && h_dim > 0) {
            acc += quant::vec_dot_f32_avx2(row, pooled_hidden, static_cast<int>(h_dim));
        }
        acc += quant::vec_dot_f32_avx2(row + h_dim, features.data(), static_cast<int>(NUM_FEATURES));
        hid[i] = silu_safe(acc);
    }
    for (uint32_t o = 0; o < m.out_dim; ++o) {
        const float* row = m.w2.data + static_cast<size_t>(o) * m.hidden_dim;
        out_logits[o] = m.b2.data[o] + quant::vec_dot_f32_avx2(row, hid, static_cast<int>(m.hidden_dim));
    }
}

RouterOutput NeuralEngines::eval_router(const float* pooled_hidden, size_t hidden_size,
                                        const std::array<float, NUM_FEATURES>& features) const {
    RouterOutput out;
    if (router_.valid() && hidden_size == hidden_size_) {
        std::array<float, 10> logits{};
        eval_mlp(router_, pooled_hidden, features, logits.data());
        for (size_t i = 0; i < 4; ++i) out.lora_weights[i] = logits[i];
        quant::softmax_inplace(out.lora_weights.data(), 4);
        for (size_t i = 0; i < 6; ++i) out.ml_gates[i] = sigmoid_safe(logits[4 + i]);
        out.from_neural_weights = true;
        return out;
    }
    // Lexical fallback aligned with TELEMETRY_FEATURE_SPEC v1
    out.lora_weights[0] = 0.25f + features[4] * 1.5f + features[9] * 0.6f + features[10] * 0.4f; // tools
    out.lora_weights[1] = 0.25f + features[3] * 1.5f; // code
    out.lora_weights[2] = 0.25f + features[5] * 1.4f + features[6] * 0.8f; // multilingual
    out.lora_weights[3] = 0.25f + features[8] * 1.3f + features[7] * 0.7f + features[13] * 0.5f; // verify
    quant::softmax_inplace(out.lora_weights.data(), 4);
    out.ml_gates.fill(1.0f);
    out.from_neural_weights = false;
    return out;
}

LoopOutput NeuralEngines::eval_loop(const float* pooled_hidden, size_t hidden_size,
                                    const std::array<float, NUM_FEATURES>& features,
                                    float threshold) const {
    LoopOutput out;
    if (loop_.valid() && hidden_size == hidden_size_) {
        float logit = 0.0f;
        eval_mlp(loop_, pooled_hidden, features, &logit);
        out.loop_prob = sigmoid_safe(logit);
        out.recommended_depth = (out.loop_prob >= threshold) ? 2 : 1;
        out.from_neural_weights = true;
        return out;
    }
    const float heuristic = -0.8f + features[8] * 1.6f + features[7] * 1.0f + features[13] * 1.1f;
    out.loop_prob = sigmoid_safe(heuristic);
    out.recommended_depth = (out.loop_prob >= threshold) ? 2 : 1;
    out.from_neural_weights = false;
    return out;
}

TelemetryOutput NeuralEngines::eval_telemetry(const float* pooled_hidden, size_t hidden_size,
                                              const std::array<float, NUM_FEATURES>& features) const {
    TelemetryOutput out;
    if (telemetry_.valid() && hidden_size == hidden_size_) {
        std::array<float, 4> logits{};
        eval_mlp(telemetry_, pooled_hidden, features, logits.data());
        out.delta_temp = 0.5f * std::tanh(logits[0]);
        out.delta_top_p = 0.25f * std::tanh(logits[1]);
        out.verify_boost = sigmoid_safe(logits[2]);
        const float r = 1.0f + sigmoid_safe(logits[3]) * 7.0f;
        out.recall_depth = std::clamp(static_cast<int>(std::lround(r)), 1, 8);
        out.from_neural_weights = true;
        return out;
    }
    out.delta_temp = std::clamp(-0.15f * features[8] - 0.15f * features[3] - 0.10f * features[7] + 0.05f, -0.5f, 0.5f);
    out.delta_top_p = std::clamp(-0.08f * features[7], -0.25f, 0.25f);
    out.verify_boost = std::clamp(features[8] * 0.5f + features[7] * 0.35f + features[13] * 0.35f, 0.0f, 1.0f);
    out.recall_depth = std::clamp(3 + static_cast<int>(std::lround(features[0] * 3.0f + features[14] * 2.0f)), 1, 8);
    out.from_neural_weights = false;
    return out;
}

} // namespace yaver
