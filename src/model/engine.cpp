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
#if defined(__AVX2__)
#include <immintrin.h>
#endif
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

inline void fma_scale_add(float* out, float alpha, float w, const float* v, int n) noexcept {
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vw = _mm256_set1_ps(w);
    for (; i + 8 <= n; i += 8) {
        const __m256 vo = _mm256_loadu_ps(out + i);
        const __m256 vv = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, vv, _mm256_mul_ps(vo, va)));
    }
#endif
    for (; i < n; ++i) out[i] = out[i] * alpha + w * v[i];
}

inline void fma_add(float* out, float w, const float* v, int n) noexcept {
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vw = _mm256_set1_ps(w);
    for (; i + 8 <= n; i += 8) {
        const __m256 vo = _mm256_loadu_ps(out + i);
        const __m256 vv = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vw, vv, vo));
    }
#endif
    for (; i < n; ++i) out[i] += w * v[i];
}

inline void scale_inplace(float* out, float scale, int n) noexcept {
    int i = 0;
#if defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vs));
    }
#endif
    for (; i < n; ++i) out[i] *= scale;
}

void compute_raw_entropy_varentropy(const float* logits, int V,
                                    float& H_out, float& V_out,
                                    float& margin_out) noexcept {
    H_out = 0.0f;
    V_out = 0.0f;
    margin_out = 1.0f;
    if (!logits || V <= 0) return;

    double max1 = -std::numeric_limits<double>::infinity();
    double max2 = -std::numeric_limits<double>::infinity();
    int finite_count = 0;
    for (int i = 0; i < V; ++i) {
        const float lv = logits[i];
        if (!std::isfinite(lv)) continue;
        ++finite_count;
        const double dv = static_cast<double>(lv);
        if (dv >= max1) {
            max2 = max1;
            max1 = dv;
        } else if (dv > max2) {
            max2 = dv;
        }
    }
    if (!std::isfinite(max1)) return;

    double Z = 0.0;
    double sum_u = 0.0;
    double sum_u2 = 0.0;
    for (int i = 0; i < V; ++i) {
        const float lv = logits[i];
        if (!std::isfinite(lv)) continue;
        const double u = static_cast<double>(lv) - max1;
        if (u < -88.0) continue;
        const double w = std::exp(u);
        Z += w;
        const double wu = w * u;
        sum_u += wu;
        sum_u2 += wu * u;
    }
    if (Z <= 0.0 || !std::isfinite(Z)) return;
    const double mean_u = sum_u / Z;
    const double H = std::log(Z) - mean_u;
    const double var = std::max(0.0, (sum_u2 / Z) - (mean_u * mean_u));
    H_out = std::isfinite(H) ? static_cast<float>(std::max(0.0, H)) : 0.0f;
    V_out = std::isfinite(var) ? static_cast<float>(var) : 0.0f;
    if (V > 1 && finite_count > 1) {
        const double diff = max2 - max1;
        const double e2 = (diff > -700.0) ? std::exp(diff) : 0.0;
        const double margin = (1.0 - e2) / Z;
        margin_out = std::isfinite(margin)
                         ? static_cast<float>(std::clamp(margin, 0.0, 1.0))
                         : 1.0f;
    }
}

void apply_logit_penalties(float* logits, int V, const SamplingParams& sp,
                           const std::vector<int32_t>& recent_tokens,
                           std::vector<int32_t>& rep_buf,
                           std::vector<std::pair<int32_t, int>>& dry_hits) noexcept {
    // Deduplicated repetition_penalty + additive frequency_penalty + presence_penalty
    const bool need_rep_pen = (sp.repetition_penalty > 1.0f) ||
                              (sp.frequency_penalty != 0.0f) ||
                              (sp.presence_penalty != 0.0f);
    if (need_rep_pen && sp.repeat_last_n > 0 && !recent_tokens.empty()) {
        const size_t n = recent_tokens.size();
        const size_t start = (n > static_cast<size_t>(sp.repeat_last_n))
                                 ? (n - static_cast<size_t>(sp.repeat_last_n))
                                 : 0;
        rep_buf.assign(recent_tokens.begin() + static_cast<std::ptrdiff_t>(start),
                       recent_tokens.end());
        std::sort(rep_buf.begin(), rep_buf.end());

        size_t idx = 0;
        while (idx < rep_buf.size()) {
            const int32_t tid = rep_buf[idx];
            size_t j = idx + 1;
            while (j < rep_buf.size() && rep_buf[j] == tid) ++j;
            const int count = static_cast<int>(j - idx);
            idx = j;
            if (tid >= 0 && tid < V && std::isfinite(logits[tid])) {
                float lv = logits[tid];
                if (sp.repetition_penalty > 1.0f) {
                    lv = (lv > 0.0f) ? (lv / sp.repetition_penalty) : (lv * sp.repetition_penalty);
                }
                if (sp.frequency_penalty != 0.0f && std::isfinite(sp.frequency_penalty)) {
                    lv -= sp.frequency_penalty * static_cast<float>(count);
                }
                if (sp.presence_penalty != 0.0f && std::isfinite(sp.presence_penalty)) {
                    lv -= sp.presence_penalty;
                }
                logits[tid] = lv;
            }
        }
    }

    // DRY sequence-match penalty (scan last <= 256 tokens for suffix matches >= dry_allowed_length)
    if (sp.dry_multiplier > 0.0f && std::isfinite(sp.dry_multiplier) &&
        sp.dry_allowed_length >= 1 &&
        recent_tokens.size() > static_cast<size_t>(sp.dry_allowed_length)) {
        const size_t n = recent_tokens.size();
        const size_t scan_start = (n > 256u) ? (n - 256u) : 0u;
        const float dry_base = (std::isfinite(sp.dry_base) && sp.dry_base > 0.0f)
                                   ? sp.dry_base
                                   : 1.75f;
        dry_hits.clear();
        for (size_t i = scan_start; i + 1 < n; ++i) {
            if (recent_tokens[i] != recent_tokens[n - 1]) continue;
            int L = 1;
            while (L < 64 && static_cast<size_t>(L) <= i &&
                   static_cast<size_t>(L) + 1 < n &&
                   recent_tokens[i - static_cast<size_t>(L)] ==
                       recent_tokens[n - 1 - static_cast<size_t>(L)]) {
                ++L;
            }
            if (L >= sp.dry_allowed_length) {
                const int32_t cand = recent_tokens[i + 1];
                if (cand >= 0 && cand < V) {
                    dry_hits.emplace_back(cand, L);
                }
            }
        }
        if (!dry_hits.empty()) {
            std::sort(dry_hits.begin(), dry_hits.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first < b.first) : (a.second > b.second);
                      });
            int32_t prev_cand = -1;
            bool has_prev = false;
            for (const auto& hit : dry_hits) {
                if (has_prev && hit.first == prev_cand) continue;
                prev_cand = hit.first;
                has_prev = true;
                if (std::isfinite(logits[hit.first])) {
                    const float exp_val = static_cast<float>(
                        std::min(hit.second - sp.dry_allowed_length, 64));
                    const float pen = std::min(20.0f, sp.dry_multiplier * std::pow(dry_base, exp_val));
                    if (std::isfinite(pen) && pen > 0.0f) {
                        logits[hit.first] -= pen;
                    }
                }
            }
        }
    }
}

int build_sampling_dist(const float* logits, int V, const SamplingParams& sp,
                        float eff_temp, float H_raw, float V_raw, float eff_top_p,
                        std::vector<std::pair<float, int32_t>>& cand,
                        float& cum_out) noexcept {
    // Subtle Entropix modulation when adaptive_entropy_sampling is enabled
    float step_temp = eff_temp;
    if (sp.adaptive_entropy_sampling) {
        if (H_raw < 0.25f && V_raw < 0.20f) {
            step_temp = std::max(0.05f, eff_temp * 0.65f);
        } else if (H_raw > 2.2f && V_raw > 1.5f) {
            step_temp = std::min(1.35f, eff_temp * 1.08f);
        }
    }

    // Top-K -> shifted softmax -> Min-P -> Top-P
    const float inv_t = 1.0f / step_temp;
    if (cand.size() < static_cast<size_t>(V)) {
        cand.resize(static_cast<size_t>(V));
    }
    for (int i = 0; i < V; ++i) {
        const float v = std::isfinite(logits[i]) ? (logits[i] * inv_t) : -1e9f;
        cand[static_cast<size_t>(i)] = {v, i};
    }

    const auto by_logit_desc = [](const auto& a, const auto& b) { return a.first > b.first; };
    const auto cand_begin = cand.begin();
    const auto cand_end = cand_begin + V;
    const int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    if (k < V) {
        std::nth_element(cand_begin, cand_begin + k, cand_end, by_logit_desc);
        std::sort(cand_begin, cand_begin + k, by_logit_desc);
    } else {
        std::sort(cand_begin, cand_end, by_logit_desc);
    }

    const float max_l = cand[0].first;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float e = std::exp(cand[static_cast<size_t>(i)].first - max_l);
        cand[static_cast<size_t>(i)].first = e;
        sum += e;
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(k));
    for (int i = 0; i < k; ++i) {
        cand[static_cast<size_t>(i)].first *= inv_sum;
    }

    // Min-P cutoff relative to p_max (always keep >= 1)
    int k_min = k;
    if (sp.min_p > 0.0f && std::isfinite(sp.min_p)) {
        const float thresh = std::clamp(sp.min_p, 0.0f, 1.0f) * cand[0].first;
        k_min = 1;
        for (int i = 1; i < k; ++i) {
            if (cand[static_cast<size_t>(i)].first >= thresh) {
                ++k_min;
            } else {
                break;
            }
        }
        float min_sum = 0.0f;
        for (int i = 0; i < k_min; ++i) min_sum += cand[static_cast<size_t>(i)].first;
        if (min_sum > 0.0f) {
            const float inv_min_sum = 1.0f / min_sum;
            for (int i = 0; i < k_min; ++i) {
                cand[static_cast<size_t>(i)].first *= inv_min_sum;
            }
        }
    }

    // Top-P nucleus cutoff
    const float p_lim = std::clamp(eff_top_p, 0.01f, 1.0f);
    float cum = 0.0f;
    int keep = 0;
    for (; keep < k_min; ++keep) {
        cum += cand[static_cast<size_t>(keep)].first;
        if (cum >= p_lim) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;
    cum_out = cum;
    return keep;
}

bool detect_periodic_repetition(const std::vector<int32_t>& tokens, float& ratio_out) noexcept {
    const size_t n = tokens.size();
    ratio_out = 0.0f;
    if (n < 16) return false;

    const size_t win = std::min<size_t>(n, 64);
    const size_t wstart = n - win;
    size_t dup_hits = 0;
    for (size_t i = wstart + 1; i < n; ++i) {
        for (size_t j = wstart; j < i; ++j) {
            if (tokens[j] == tokens[i]) {
                ++dup_hits;
                break;
            }
        }
    }
    ratio_out = static_cast<float>(dup_hits) / static_cast<float>(std::max<size_t>(1, win - 1));

    for (size_t P = 1; P <= 32; ++P) {
        const size_t R = (P == 1) ? 12u : ((P <= 4) ? 6u : 4u);
        const size_t need = P * R;
        if (n < need) continue;
        bool match = true;
        for (size_t k = 0; k < need - P; ++k) {
            if (tokens[n - 1 - k] != tokens[n - 1 - k - P]) {
                match = false;
                break;
            }
        }
        if (match) {
            ratio_out = 1.0f;
            return true;
        }
    }
    return false;
}

inline int32_t argmax_finite(const float* logits, int V) noexcept {
    int32_t best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

struct StructuredSpanState {
    bool in_tool_call = false;
    int brace_depth = 0;
    bool in_string = false;
    bool escaped = false;
    std::string tail;

    void init_from_prompt(std::string_view text) {
        const size_t open_p = text.rfind("<tool_call>");
        const size_t close_p = text.rfind("</tool_call>");
        if (open_p != std::string_view::npos &&
            (close_p == std::string_view::npos || open_p > close_p)) {
            in_tool_call = true;
        }
    }

    void update(std::string_view chunk) {
        if (chunk.empty()) return;
        const size_t prev_len = tail.size();
        tail.append(chunk);
        const size_t open_p = tail.rfind("<tool_call>");
        const size_t close_p = tail.rfind("</tool_call>");
        if (open_p != std::string::npos && open_p + 11 > prev_len &&
            (close_p == std::string::npos || open_p > close_p)) {
            in_tool_call = true;
        }
        if (close_p != std::string::npos && close_p + 12 > prev_len &&
            (open_p == std::string::npos || close_p > open_p)) {
            in_tool_call = false;
        }
        if (tail.size() > 64) {
            tail.erase(0, tail.size() - 64);
        }

        for (char c : chunk) {
            if (in_string) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_string = false;
                }
                continue;
            }
            if (c == '"' && brace_depth > 0) {
                in_string = true;
            } else if (c == '{') {
                ++brace_depth;
            } else if (c == '}' && brace_depth > 0) {
                --brace_depth;
            }
        }
    }

    bool active() const noexcept { return in_tool_call || brace_depth > 0; }
};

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
    recent_loop_ema_ = 0.0f;
    recent_varentropy_ = 0.0f;
    recent_top1_margin_ = 1.0f;
    last_repetition_ratio_ = 0.0f;
    has_pre_loop_ = false;
    last_loop_depth_ = 1;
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
    h_pre_loop_.assign(h, 0.0f);
    q_sink_.assign(q_dim_, 0.0f);
    h_cand_.assign(h, 0.0f);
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
    dola_h_norm_.assign(h, 0.0f);
    dola_x_q8_.assign(h / 32u + 1u, BlockQ8_0{});
    pooled_hidden_.assign(h, 0.0f);
    pooled_accum_.assign(h, 0.0f);
    pooled_count_ = 0;

    x_q8_.assign(max_in / 32u + 1u, BlockQ8_0{});
    ffn_q8_.assign(ffn / 32u + 1u, BlockQ8_0{});

    // Scratch space for up to rank-1024 Dynamic LoRA intermediates
    lora_scratch_.assign(1024u, 0.0f);
    lora_scratch_q8_.assign(32u, BlockQ8_0{});
    sample_cand_.reserve(header_.vocab_size);
    sample_rep_buf_.reserve(256u);
    sample_dry_hits_.reserve(256u);

    // Pre-allocated batched prefill scratch (~3.2 MiB for B=16 on 3B)
    const size_t B = static_cast<size_t>(kPrefillBatchSize);
    h_batch_.assign(B * h, 0.0f);
    h_norm_batch_.assign(B * h, 0.0f);
    h_0_batch_.assign(B * h, 0.0f);
    q_batch_.assign(B * q_dim_, 0.0f);
    q_sink_batch_.assign(B * q_dim_, 0.0f);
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
    c.h_pre_loop = h_pre_loop_;
    c.pooled_count = pooled_count_;
    c.loop_ema = recent_loop_ema_;
    c.recent_varentropy = recent_varentropy_;
    c.recent_top1_margin = recent_top1_margin_;
    c.last_repetition_ratio = last_repetition_ratio_;
    c.has_pre_loop = has_pre_loop_;
    c.telemetry = telemetry_;
    c.adapters = loras_.snapshot();
    return c;
}

bool YaverModelEngine::rollback_kv(const GenerationCheckpoint& c) {
    if (!kv_ring_.restore(c.kv)) return false;
    recent_tokens_ = c.recent;
    pooled_hidden_ = c.pooled;
    pooled_accum_ = c.accum;
    h_pre_loop_ = c.h_pre_loop;
    pooled_count_ = c.pooled_count;
    recent_loop_ema_ = c.loop_ema;
    recent_varentropy_ = c.recent_varentropy;
    recent_top1_margin_ = c.recent_top1_margin;
    last_repetition_ratio_ = c.last_repetition_ratio;
    has_pre_loop_ = c.has_pre_loop;
    telemetry_ = c.telemetry;
    for (const auto& a : c.adapters) loras_.set_weight(a.name, a.auto_weight);
    return true;
}

void YaverModelEngine::reset_context() noexcept {
    kv_ring_.clear();
    std::fill(pooled_hidden_.begin(), pooled_hidden_.end(), 0.0f);
    std::fill(pooled_accum_.begin(), pooled_accum_.end(), 0.0f);
    std::fill(h_pre_loop_.begin(), h_pre_loop_.end(), 0.0f);
    pooled_count_ = 0;
    recent_tokens_.clear();
    recent_varentropy_ = 0.0f;
    recent_top1_margin_ = 1.0f;
    last_repetition_ratio_ = 0.0f;
    has_pre_loop_ = false;
    last_loop_depth_ = 1;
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
    const uint32_t sink_len = kv_ring_.sink_len(layer_idx, kv_slot);
    bool split_q = false;
    if (use_rope) {
        const int q_eff_pos = kv_ring_.effective_query_pos(layer_idx, kv_slot, logical_pos);
        split_q = (static_cast<int64_t>(q_eff_pos) != logical_pos) && (sink_len > 0);
        if (split_q) {
            std::memcpy(q_sink_.data(), q_buf, static_cast<size_t>(q_dim_) * sizeof(float));
            quant::rope_apply_cached_pos(q_sink_.data(), num_heads, head_dim,
                                         static_cast<int64_t>(q_eff_pos), rope_table_);
        }
        quant::rope_apply_cached_pos(q_buf, num_heads, head_dim, logical_pos, rope_table_);
    }

    std::memset(out_buf, 0, static_cast<size_t>(q_dim_) * sizeof(float));
    if (seq_len == 0) return;

    if (attn_k_ptrs_.size() < seq_len) {
        attn_k_ptrs_.resize(seq_len, nullptr);
        attn_v_ptrs_.resize(seq_len, nullptr);
    }

    // Keys stored in ContinuousKvRing are already SO(2)-rotated on RoPE layers.
    for (uint32_t t = 0; t < seq_len; ++t) {
        const uint16_t* k_f16 = nullptr;
        const uint16_t* v_f16 = nullptr;
        int64_t k_log_pos = 0;
        int k_eff_pos = 0;
        kv_ring_.get_entry_f16(layer_idx, kv_slot, t, k_f16, v_f16, k_log_pos, k_eff_pos);
        attn_k_ptrs_[t] = k_f16;
        attn_v_ptrs_[t] = v_f16;
    }

    const int attn_threads = (seq_len >= 32u) ? std::min(num_threads, num_kv_heads) : 1;
    const bool fast_stack = (head_dim <= 256) && (gqa_ratio <= 16);
    ComputePool::global().parallel_for(num_kv_heads, attn_threads, [&](int kvh_begin, int kvh_end) noexcept {
        float m_stack[16];
        float l_stack[16];
        float k_stack[256];
        float v_stack[256];
        std::vector<float> m_dyn, l_dyn, k_dyn, v_dyn;
        float* m = m_stack;
        float* l = l_stack;
        float* k_f32 = k_stack;
        float* v_f32 = v_stack;
        if (!fast_stack) {
            m_dyn.resize(static_cast<size_t>(gqa_ratio));
            l_dyn.resize(static_cast<size_t>(gqa_ratio));
            k_dyn.resize(static_cast<size_t>(head_dim));
            v_dyn.resize(static_cast<size_t>(head_dim));
            m = m_dyn.data();
            l = l_dyn.data();
            k_f32 = k_dyn.data();
            v_f32 = v_dyn.data();
        }

        for (int kvh = kvh_begin; kvh < kvh_end; ++kvh) {
            const int qh_base = kvh * gqa_ratio;
            const size_t head_off = static_cast<size_t>(kvh) * head_dim;
            for (int g = 0; g < gqa_ratio; ++g) {
                m[g] = -1e30f;
                l[g] = 0.0f;
            }

            // Single-pass Online Flash-GQA attention: reads & F16C-converts K and V once for all query heads.
            for (uint32_t t = 0; t < seq_len; ++t) {
                quant::f16_to_f32_avx2(attn_k_ptrs_[t] + head_off, k_f32, head_dim);
                quant::f16_to_f32_avx2(attn_v_ptrs_[t] + head_off, v_f32, head_dim);
                const float* q_src = (split_q && t < sink_len) ? q_sink_.data() : q_buf;

                for (int g = 0; g < gqa_ratio; ++g) {
                    const float* q_h = q_src + static_cast<size_t>(qh_base + g) * head_dim;
                    const float s = quant::vec_dot_f32_avx2(q_h, k_f32, head_dim) * inv_sqrt_hd;
                    if (!std::isfinite(s)) continue;
                    float* out_h = out_buf + static_cast<size_t>(qh_base + g) * head_dim;
                    const float m_prev = m[g];
                    if (s > m_prev) {
                        if (m_prev <= -1e29f) {
                            m[g] = s;
                            l[g] = 1.0f;
                            std::memcpy(out_h, v_f32, static_cast<size_t>(head_dim) * sizeof(float));
                        } else {
                            const float alpha = std::exp(m_prev - s);
                            m[g] = s;
                            l[g] = l[g] * alpha + 1.0f;
                            fma_scale_add(out_h, alpha, 1.0f, v_f32, head_dim);
                        }
                    } else {
                        const float diff = s - m_prev;
                        if (diff > -88.0f) {
                            const float w = std::exp(diff);
                            l[g] += w;
                            fma_add(out_h, w, v_f32, head_dim);
                        }
                    }
                }
            }

            for (int g = 0; g < gqa_ratio; ++g) {
                const float inv_l = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
                float* out_h = out_buf + static_cast<size_t>(qh_base + g) * head_dim;
                scale_inplace(out_h, inv_l, head_dim);
            }
        }
    });
}

void YaverModelEngine::run_layer(uint32_t layer_idx, uint32_t kv_slot, int64_t logical_pos,
                                 const ActiveLoraView& active_loras, bool overwrite_last) {
    const LayerWeights& lw = layers_[layer_idx];
    const int h = static_cast<int>(header_.hidden_size);
    const int ffn = static_cast<int>(header_.intermediate_size);
    const int q_dim = static_cast<int>(q_dim_);
    const int kv_dim = static_cast<int>(kv_dim_);
    const int threads = effective_decode_threads(cfg_.num_threads, cpu_mode_.load(std::memory_order_acquire));

    // 1. Attention RMSNorm + Q8_0 activation quantization
    quant::rmsnorm_avx2(h_.data(), lw.in_norm, h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);

    // 2. Fused Q/K/V projection + fused lockless sparse parallel Dynamic LoRA dispatch
    quant::matvec_q4_0_qkv(lw.q_proj, lw.k_proj, lw.v_proj, x_q8_.data(),
                           q_.data(), k_.data(), v_.data(), q_dim, kv_dim, h, threads);

    if (!active_loras.empty()) {
        loras_.apply_delta_view_qkv(active_loras, layer_idx, x_q8_.data(), h_norm_.data(), h,
                                    q_.data(), q_dim, k_.data(), kv_dim, v_.data(), kv_dim, threads);
    }

    // 3. SO(2) Post-RoPE K rotation (once on write) + F16 Continuous KV Ring append/overwrite
    if (overwrite_last) {
        if (kv_ring_.is_rope_layer(layer_idx)) {
            const uint32_t slen = kv_ring_.sink_len(layer_idx, kv_slot);
            const uint32_t rlen = kv_ring_.ring_len(layer_idx, kv_slot);
            const int64_t k_rope_pos = (rlen == 0 && slen > 0)
                                           ? static_cast<int64_t>(slen - 1u)
                                           : logical_pos;
            quant::rope_apply_cached_pos(k_.data(), static_cast<int>(header_.num_kv_heads),
                                         static_cast<int>(header_.head_dim), k_rope_pos, rope_table_);
        }
        kv_ring_.overwrite_last(layer_idx, kv_slot, logical_pos, k_.data(), v_.data());
    } else {
        if (kv_ring_.is_rope_layer(layer_idx)) {
            const int64_t k_rope_pos = kv_ring_.next_key_rope_pos(layer_idx, kv_slot, logical_pos);
            quant::rope_apply_cached_pos(k_.data(), static_cast<int>(header_.num_kv_heads),
                                         static_cast<int>(header_.head_dim), k_rope_pos, rope_table_);
        }
        kv_ring_.append(layer_idx, kv_slot, logical_pos, k_.data(), v_.data());
    }

    // 4. Single-pass Online Flash-GQA Attention over post-RoPE F16 Continuous KV Ring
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

    // 6. Fused SwiGLU FFN + fused Gate+Up LoRA dispatch + residual
    quant::rmsnorm_avx2(h_.data(), lw.post_norm, h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(h_norm_.data(), x_q8_.data(), h);
    const bool fuse_silu = active_loras.empty();
    quant::matvec_q4_0_gate_up(lw.gate_proj, lw.up_proj, x_q8_.data(),
                               gate_.data(), up_.data(), ffn_mid_.data(),
                               fuse_silu, ffn, h, threads);

    if (!fuse_silu) {
        loras_.apply_delta_view_gate_up(active_loras, layer_idx, x_q8_.data(), h_norm_.data(), h,
                                        gate_.data(), up_.data(), ffn, threads);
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
    const int num_heads = static_cast<int>(header_.num_heads);
    const int num_kv_heads = static_cast<int>(header_.num_kv_heads);
    const int head_dim = static_cast<int>(header_.head_dim);
    const int gqa_ratio = num_heads / num_kv_heads;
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

    // 3-4. SO(2) post-RoPE K append + fused single-barrier causal Online Flash-GQA attention
    const bool use_rope = kv_ring_.is_rope_layer(layer_idx);
    const uint32_t sink_cap = kv_ring_.sink_capacity();
    const uint32_t ring_cap = kv_ring_.ring_capacity();
    const uint32_t base_sink = kv_ring_.sink_len(layer_idx, kv_slot);
    const uint32_t base_ring = kv_ring_.ring_len(layer_idx, kv_slot);
    const uint32_t base_len = base_sink + base_ring;
    const uint32_t sink_rem = (base_sink < sink_cap) ? (sink_cap - base_sink) : 0u;
    const uint32_t new_ring = (static_cast<uint32_t>(batch_size) > sink_rem)
                                  ? (static_cast<uint32_t>(batch_size) - sink_rem)
                                  : 0u;
    const bool can_fuse_batch_attn = (base_ring + new_ring <= ring_cap) &&
                                     (batch_size <= kPrefillBatchSize) &&
                                     (gqa_ratio <= 16) &&
                                     (head_dim <= 256);

    if (!can_fuse_batch_attn) {
        // Exact per-token fallback when batch crosses ring eviction boundary (or unusually large dims)
        for (int b = 0; b < batch_size; ++b) {
            const int64_t lpos = pos_start + b;
            float* kb = k_batch_.data() + static_cast<size_t>(b) * kv_dim;
            float* vb = v_batch_.data() + static_cast<size_t>(b) * kv_dim;
            if (use_rope) {
                const int64_t k_rope_pos = kv_ring_.next_key_rope_pos(layer_idx, kv_slot, lpos);
                quant::rope_apply_cached_pos(kb, num_kv_heads, head_dim, k_rope_pos, rope_table_);
            }
            kv_ring_.append(layer_idx, kv_slot, lpos, kb, vb);
            compute_attention_single(layer_idx, kv_slot, lpos,
                                     q_batch_.data() + static_cast<size_t>(b) * q_dim,
                                     attn_out_batch_.data() + static_cast<size_t>(b) * q_dim,
                                     threads);
        }
    } else {
        for (int b = 0; b < batch_size; ++b) {
            const int64_t lpos = pos_start + b;
            float* kb = k_batch_.data() + static_cast<size_t>(b) * kv_dim;
            float* vb = v_batch_.data() + static_cast<size_t>(b) * kv_dim;
            if (use_rope) {
                const int64_t k_rope_pos = kv_ring_.next_key_rope_pos(layer_idx, kv_slot, lpos);
                quant::rope_apply_cached_pos(kb, num_kv_heads, head_dim, k_rope_pos, rope_table_);
            }
            kv_ring_.append(layer_idx, kv_slot, lpos, kb, vb);
        }

        const uint32_t total_seq = base_len + static_cast<uint32_t>(batch_size);
        if (attn_k_ptrs_.size() < total_seq) {
            attn_k_ptrs_.resize(total_seq, nullptr);
            attn_v_ptrs_.resize(total_seq, nullptr);
        }
        for (uint32_t t = 0; t < total_seq; ++t) {
            const uint16_t* k_f16 = nullptr;
            const uint16_t* v_f16 = nullptr;
            int64_t k_log_pos = 0;
            int k_eff_pos = 0;
            kv_ring_.get_entry_f16(layer_idx, kv_slot, t, k_f16, v_f16, k_log_pos, k_eff_pos);
            attn_k_ptrs_[t] = k_f16;
            attn_v_ptrs_[t] = v_f16;
        }

        std::array<bool, kPrefillBatchSize> split_q_b{};
        std::array<uint32_t, kPrefillBatchSize> sink_len_b{};
        for (int b = 0; b < batch_size; ++b) {
            const int64_t lpos = pos_start + b;
            float* qb = q_batch_.data() + static_cast<size_t>(b) * q_dim;
            sink_len_b[static_cast<size_t>(b)] =
                std::min(base_sink + static_cast<uint32_t>(b + 1), sink_cap);
            if (use_rope) {
                const int q_eff_pos = (base_ring == 0 && static_cast<uint32_t>(b) < sink_rem)
                                          ? static_cast<int>(std::clamp<int64_t>(
                                                lpos, 0,
                                                static_cast<int64_t>(kv_ring_.total_slot_capacity() * 2u)))
                                          : kv_ring_.effective_query_pos(layer_idx, kv_slot, lpos);
                const bool sp = (static_cast<int64_t>(q_eff_pos) != lpos) &&
                                (sink_len_b[static_cast<size_t>(b)] > 0);
                split_q_b[static_cast<size_t>(b)] = sp;
                if (sp) {
                    float* qsb = q_sink_batch_.data() + static_cast<size_t>(b) * q_dim;
                    std::memcpy(qsb, qb, static_cast<size_t>(q_dim) * sizeof(float));
                    quant::rope_apply_cached_pos(qsb, num_heads, head_dim,
                                                 static_cast<int64_t>(q_eff_pos), rope_table_);
                }
                quant::rope_apply_cached_pos(qb, num_heads, head_dim, lpos, rope_table_);
            }
        }

        std::memset(attn_out_batch_.data(), 0,
                    static_cast<size_t>(batch_size) * q_dim * sizeof(float));

        const int attn_threads = (total_seq >= 16u || batch_size >= 4)
                                     ? std::min(threads, num_kv_heads)
                                     : 1;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ComputePool::global().parallel_for(num_kv_heads, attn_threads,
            [&](int kvh_begin, int kvh_end) noexcept {
                float m[kPrefillBatchSize][16];
                float l[kPrefillBatchSize][16];
                float k_f32[256];
                float v_f32[256];
                for (int kvh = kvh_begin; kvh < kvh_end; ++kvh) {
                    const int qh_base = kvh * gqa_ratio;
                    const size_t head_off = static_cast<size_t>(kvh) * head_dim;
                    for (int b = 0; b < batch_size; ++b) {
                        for (int g = 0; g < gqa_ratio; ++g) {
                            m[b][g] = -1e30f;
                            l[b][g] = 0.0f;
                        }
                    }

                    // Convert each KV entry once across all batch_size tokens and all gqa_ratio query heads.
                    for (uint32_t t = 0; t < total_seq; ++t) {
                        quant::f16_to_f32_avx2(attn_k_ptrs_[t] + head_off, k_f32, head_dim);
                        quant::f16_to_f32_avx2(attn_v_ptrs_[t] + head_off, v_f32, head_dim);
                        const int b_start = (t <= base_len)
                                                ? 0
                                                : static_cast<int>(t - base_len);
                        for (int b = b_start; b < batch_size; ++b) {
                            const float* q_src =
                                (split_q_b[static_cast<size_t>(b)] && t < sink_len_b[static_cast<size_t>(b)])
                                    ? (q_sink_batch_.data() + static_cast<size_t>(b) * q_dim)
                                    : (q_batch_.data() + static_cast<size_t>(b) * q_dim);
                            float* out_b = attn_out_batch_.data() + static_cast<size_t>(b) * q_dim;
                            for (int g = 0; g < gqa_ratio; ++g) {
                                const float* q_h = q_src + static_cast<size_t>(qh_base + g) * head_dim;
                                const float s = quant::vec_dot_f32_avx2(q_h, k_f32, head_dim) * inv_sqrt_hd;
                                if (!std::isfinite(s)) continue;
                                float* out_h = out_b + static_cast<size_t>(qh_base + g) * head_dim;
                                const float m_prev = m[b][g];
                                if (s > m_prev) {
                                    if (m_prev <= -1e29f) {
                                        m[b][g] = s;
                                        l[b][g] = 1.0f;
                                        std::memcpy(out_h, v_f32, static_cast<size_t>(head_dim) * sizeof(float));
                                    } else {
                                        const float alpha = std::exp(m_prev - s);
                                        m[b][g] = s;
                                        l[b][g] = l[b][g] * alpha + 1.0f;
                                        fma_scale_add(out_h, alpha, 1.0f, v_f32, head_dim);
                                    }
                                } else {
                                    const float diff = s - m_prev;
                                    if (diff > -88.0f) {
                                        const float w = std::exp(diff);
                                        l[b][g] += w;
                                        fma_add(out_h, w, v_f32, head_dim);
                                    }
                                }
                            }
                        }
                    }

                    for (int b = 0; b < batch_size; ++b) {
                        float* out_b = attn_out_batch_.data() + static_cast<size_t>(b) * q_dim;
                        for (int g = 0; g < gqa_ratio; ++g) {
                            const float inv_l = (l[b][g] > 0.0f) ? (1.0f / l[b][g]) : 0.0f;
                            float* out_h = out_b + static_cast<size_t>(qh_base + g) * head_dim;
                            scale_inplace(out_h, inv_l, head_dim);
                        }
                    }
                }
            });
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
    const int eff_T = has_loop ? std::clamp(loop_depth, 1, 4) : 1;
    const size_t h_bytes = static_cast<size_t>(h) * sizeof(float);
    last_loop_depth_ = 1;

    uint32_t l = 0;
    while (l < header_.num_layers) {
        if (has_loop && l == header_.loop_start_layer) {
            // Capture pre-loop hidden state (h13) for sparse top-64 APC-DoLa.
            std::memcpy(h_pre_loop_.data(), h_.data(), h_bytes);
            has_pre_loop_ = true;

            // Ensure KV slot 1 is caught up BEFORE pass 0 appends the current token to slot 0.
            if (eff_T >= 2) {
                for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                    if (kv_ring_.total_pushed(jl, 1u) < kv_ring_.total_pushed(jl, 0u)) {
                        kv_ring_.sync_slot_tail_from_zero(jl, 1u);
                    }
                }
            }

            // Pass 0 with step_embed[0] on KV slot 0
            for (int i = 0; i < h; ++i) h_[i] += loop_core_.step_embed[i];
            for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                run_layer(jl, 0u, pos, active_loras);
            }
            last_loop_depth_ = 1;

            if (eff_T >= 2) {
                // Save h_0
                std::memcpy(h_0_.data(), h_.data(), h_bytes);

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
                std::memcpy(h_.data(), h_ref_.data(), h_bytes);

                // Pass 1 on separate per-step KV slot 1
                for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                    run_layer(jl, 1u, pos, active_loras);
                }

                // Fuse: h_out = h_0 + tanh(gate_alpha) * (h_1 - h_0)
                for (int i = 0; i < h; ++i) {
                    h_[i] = h_0_[i] + tanh_gate_alpha_[i] * (h_[i] - h_0_[i]);
                }
                last_loop_depth_ = 2;

                // Optional Guarded Multi-Pass Loop (steps 2..eff_T-1, in-place overwrite on KV slot 1)
                if (eff_T >= 3) {
                    std::memcpy(h_0_.data(), h_.data(), h_bytes); // h_cur lives in h_0_
                    for (int step = 2; step < eff_T; ++step) {
                        // h_in = h_cur + bridge(h_cur) (NO step_embed past row 1)
                        quant::rmsnorm_avx2(h_0_.data(), loop_core_.bridge_norm, h_norm_.data(),
                                            h, header_.rms_norm_eps);
                        for (int r = 0; r < bd; ++r) {
                            const float z = quant::vec_dot_f32_avx2(
                                loop_core_.bridge_down + static_cast<size_t>(r) * h, h_norm_.data(), h);
                            bridge_mid_[r] = silu_scalar(z);
                        }
                        for (int i = 0; i < h; ++i) {
                            const float up_i = quant::vec_dot_f32_avx2(
                                loop_core_.bridge_up + static_cast<size_t>(i) * bd, bridge_mid_.data(), bd);
                            h_[i] = h_0_[i] + up_i;
                        }

                        for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                            run_layer(jl, 1u, pos, active_loras, true);
                        }
                        std::memcpy(h_cand_.data(), h_.data(), h_bytes);

                        // RMS-anchored spherical convex damping + Lyapunov/OOD guard
                        const double norm2_cur = static_cast<double>(
                            quant::vec_dot_f32_avx2(h_0_.data(), h_0_.data(), h));
                        const double norm2_cand = static_cast<double>(
                            quant::vec_dot_f32_avx2(h_cand_.data(), h_cand_.data(), h));
                        const double inv_h = 1.0 / static_cast<double>(h);
                        const float rms_cur = static_cast<float>(std::sqrt(std::max(0.0, norm2_cur * inv_h) + 1e-12));
                        const float rms_cand = static_cast<float>(std::sqrt(std::max(0.0, norm2_cand * inv_h) + 1e-12));
                        const float scale = (std::isfinite(rms_cur) && std::isfinite(rms_cand) && rms_cand > 1e-6f)
                                                ? (rms_cur / rms_cand)
                                                : 1.0f;
                        const float gamma_k = std::min(0.18f, 0.20f / static_cast<float>(step));
                        double diff2 = 0.0;
                        for (int i = 0; i < h; ++i) {
                            const float next_i = (1.0f - gamma_k) * h_0_[i] +
                                                 gamma_k * (h_cand_[i] * scale);
                            const double d = static_cast<double>(next_i) - static_cast<double>(h_0_[i]);
                            diff2 += d * d;
                            h_ref_[i] = next_i;
                        }
                        const float rel = static_cast<float>(
                            std::sqrt(diff2) / (std::sqrt(std::max(0.0, norm2_cur)) + 1e-6));
                        if (!std::isfinite(rel) || rel > 0.35f) {
                            ++telemetry_.loop_reverts;
                            break;
                        }
                        std::memcpy(h_0_.data(), h_ref_.data(), h_bytes);
                        last_loop_depth_ = step + 1;
                        if (rel < 1e-3f) break;
                    }
                    std::memcpy(h_.data(), h_0_.data(), h_bytes);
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

bool YaverModelEngine::run_chunk_hidden(const int32_t* token_ids, int chunk, int loop_depth,
                                        const ActiveLoraView& active_loras,
                                        const std::function<bool()>* should_abort,
                                        bool* aborted_out) {
    auto cancelled = [&]() {
        if (!should_abort || !*should_abort || !(*should_abort)()) return false;
        if (aborted_out) *aborted_out = true;
        return true;
    };

    const int h = static_cast<int>(header_.hidden_size);
    const int nb_h = h / 32;
    const int64_t pos_start = kv_ring_.next_logical_pos();

    for (int b = 0; b < chunk; ++b) {
        int32_t tid = token_ids[b];
        if (tid < 0 || static_cast<uint32_t>(tid) >= header_.vocab_size) tid = 0;
        quant::dequant_row_q8_0(embed_tokens_ + static_cast<size_t>(tid) * nb_h,
                                h_batch_.data() + static_cast<size_t>(b) * h, h);
    }

    const bool has_loop = loop_core_.valid() && header_.loop_end_layer > header_.loop_start_layer;
    const int eff_T = (has_loop && loop_depth >= 2) ? 2 : 1;

    uint32_t l = 0;
    while (l < header_.num_layers) {
        if (has_loop && l == header_.loop_start_layer) {
            // Capture last token's pre-loop hidden state (h13) for sparse top-64 APC-DoLa.
            std::memcpy(h_pre_loop_.data(),
                        h_batch_.data() + static_cast<size_t>(chunk - 1) * h,
                        static_cast<size_t>(h) * sizeof(float));
            has_pre_loop_ = true;

            // Ensure KV slot 1 is caught up BEFORE pass 0 appends this chunk to slot 0.
            if (eff_T == 2) {
                for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                    if (kv_ring_.total_pushed(jl, 1u) < kv_ring_.total_pushed(jl, 0u)) {
                        kv_ring_.sync_slot_tail_from_zero(jl, 1u);
                    }
                }
            }

            for (int b = 0; b < chunk; ++b) {
                float* hb = h_batch_.data() + static_cast<size_t>(b) * h;
                for (int i = 0; i < h; ++i) hb[i] += loop_core_.step_embed[i];
            }
            for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                run_layer_batch(jl, 0u, pos_start, chunk, active_loras);
                if (cancelled()) return false;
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
                    if (cancelled()) return false;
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
        if (cancelled()) return false;
        ++l;
    }

    last_loop_depth_ = eff_T;
    kv_ring_.set_next_logical_pos(pos_start + chunk);
    for (int b = 0; b < chunk; ++b) {
        int32_t tid = token_ids[b];
        if (tid < 0 || static_cast<uint32_t>(tid) >= header_.vocab_size) tid = 0;
        recent_tokens_.push_back(tid);
        if (recent_tokens_.size() > 512) {
            recent_tokens_.erase(recent_tokens_.begin(), recent_tokens_.begin() + 256);
        }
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
    return true;
}

bool YaverModelEngine::forward_tokens_batch_all_logits(const int32_t* token_ids, int batch_size,
                                                       int loop_depth,
                                                       const ActiveLoraView& active_loras,
                                                       float* all_logits_out) {
    if (state_ != EngineState::READY || !token_ids || !all_logits_out ||
        batch_size <= 0 || batch_size > 8 || batch_size > kPrefillBatchSize ||
        loop_depth < 1 || loop_depth > 2) {
        return false;
    }

    ComputePool::BurstGuard burst(ComputePool::global());
    if (!run_chunk_hidden(token_ids, batch_size, loop_depth, active_loras)) {
        return false;
    }

    const int h = static_cast<int>(header_.hidden_size);
    const int nb_h = h / 32;
    for (int b = 0; b < batch_size; ++b) {
        quant::quantize_row_q8_0(h_norm_batch_.data() + static_cast<size_t>(b) * h,
                                 x_q8_batch_.data() + static_cast<size_t>(b) * nb_h, h);
    }
    quant::matvec_q8_0_batch(
        embed_tokens_, x_q8_batch_.data(), all_logits_out, batch_size,
        static_cast<int>(header_.vocab_size), h,
        effective_decode_threads(cfg_.num_threads, cpu_mode_.load(std::memory_order_acquire)));
    return true;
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

    const bool has_loop_global = loop_core_.valid() && header_.loop_end_layer > header_.loop_start_layer;
    if (has_loop_global && loop_depth >= 3) {
        const float* seq_logits = nullptr;
        for (int i = 0; i < batch_size; ++i) {
            if (cancelled()) return nullptr;
            seq_logits = forward_token_with_loras(
                token_ids[i], loop_depth,
                compute_last_logits && (i + 1 == batch_size), active_loras);
        }
        return seq_logits;
    }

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

        if (!run_chunk_hidden(token_ids + offset, chunk, loop_depth, active_loras,
                              should_abort, aborted_out)) {
            return nullptr;
        }

        if (compute_last_logits && is_final_chunk) {
            const int h = static_cast<int>(header_.hidden_size);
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

bool YaverModelEngine::apply_sparse_apc_dola(float* logits, float alpha) {
    const int V = static_cast<int>(header_.vocab_size);
    const int h = static_cast<int>(header_.hidden_size);
    if (!logits || V <= 0 || h <= 0 || !has_pre_loop_ ||
        !final_norm_ || !embed_tokens_ ||
        !std::isfinite(alpha) || alpha <= 0.0f) {
        return false;
    }

    if (sample_cand_.size() < static_cast<size_t>(V)) {
        sample_cand_.resize(static_cast<size_t>(V));
    }
    for (int i = 0; i < V; ++i) {
        const float v = std::isfinite(logits[i]) ? logits[i] : -1e9f;
        sample_cand_[static_cast<size_t>(i)] = {v, i};
    }

    const int k = std::min(V, 64);
    const auto by_logit_desc = [](const auto& a, const auto& b) { return a.first > b.first; };
    const auto cand_begin = sample_cand_.begin();
    const auto cand_end = cand_begin + V;
    if (k < V) {
        std::nth_element(cand_begin, cand_begin + k, cand_end, by_logit_desc);
        std::sort(cand_begin, cand_begin + k, by_logit_desc);
    } else {
        std::sort(cand_begin, cand_end, by_logit_desc);
    }

    // Adaptive Plausibility Constraint (APC): p_m(v) >= 0.10 * p_m_max <=> exp(z - z_max) >= 0.10
    const float max_m = sample_cand_[0].first;
    int v_head = 1;
    for (int i = 1; i < k; ++i) {
        const float diff = sample_cand_[static_cast<size_t>(i)].first - max_m;
        if (diff > -88.0f && std::exp(diff) >= 0.10f) {
            ++v_head;
        } else {
            break;
        }
    }

    quant::rmsnorm_avx2(h_pre_loop_.data(), final_norm_, dola_h_norm_.data(), h, header_.rms_norm_eps);
    quant::quantize_row_q8_0(dola_h_norm_.data(), dola_x_q8_.data(), h);

    for (int i = 0; i < v_head; ++i) {
        const int32_t v = sample_cand_[static_cast<size_t>(i)].second;
        const float z_p = quant::vec_dot_q8_0_q8_0(
            embed_tokens_ + static_cast<size_t>(v) * static_cast<size_t>(h / 32),
            dola_x_q8_.data(), h);
        const float base_l = sample_cand_[static_cast<size_t>(i)].first;
        sample_cand_[static_cast<size_t>(i)].first = std::isfinite(z_p) ? (base_l - alpha * z_p) : base_l;
    }

    for (int i = 0; i < V; ++i) logits[i] = -1e9f;
    for (int i = 0; i < v_head; ++i) {
        const int32_t v = sample_cand_[static_cast<size_t>(i)].second;
        logits[v] = sample_cand_[static_cast<size_t>(i)].first;
    }
    return true;
}

int32_t YaverModelEngine::sample_token(float* logits, float temperature, float top_p, int top_k,
                                       const std::vector<int32_t>& recent_tokens,
                                       float repetition_penalty, int repeat_last_n,
                                       std::mt19937_64& rng, float* entropy_out) const {
    const int V = static_cast<int>(header_.vocab_size);
    if (!logits || V <= 0) return 0;

    // Step 1: True pre-penalty, pre-temperature full-vocab Shannon entropy
    float raw_h = 0.0f;
    float raw_v = 0.0f;
    float raw_m = 1.0f;
    if (entropy_out) {
        compute_raw_entropy_varentropy(logits, V, raw_h, raw_v, raw_m);
    }

    // Step 2: Deduplicated repetition penalty (at most ONCE per unique token in window)
    if (repetition_penalty > 1.0f && repeat_last_n > 0 && !recent_tokens.empty()) {
        const size_t n = recent_tokens.size();
        const size_t start = (n > static_cast<size_t>(repeat_last_n))
                                 ? (n - static_cast<size_t>(repeat_last_n))
                                 : 0;
        sample_rep_buf_.assign(recent_tokens.begin() + static_cast<std::ptrdiff_t>(start),
                               recent_tokens.end());
        std::sort(sample_rep_buf_.begin(), sample_rep_buf_.end());
        int32_t prev = -1;
        bool has_prev = false;
        for (int32_t tid : sample_rep_buf_) {
            if (has_prev && tid == prev) continue;
            prev = tid;
            has_prev = true;
            if (tid >= 0 && tid < V && std::isfinite(logits[tid])) {
                if (logits[tid] > 0.0f) logits[tid] /= repetition_penalty;
                else logits[tid] *= repetition_penalty;
            }
        }
    }

    if (temperature <= 0.0f) {
        if (entropy_out) *entropy_out = 0.0f;
        return argmax_finite(logits, V);
    }
    if (entropy_out) *entropy_out = raw_h;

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

    const float max_l = sample_cand_[0].first;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float e = std::exp(sample_cand_[static_cast<size_t>(i)].first - max_l);
        sample_cand_[static_cast<size_t>(i)].first = e;
        sum += e;
    }
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(k));
    for (int i = 0; i < k; ++i) {
        sample_cand_[static_cast<size_t>(i)].first *= inv_sum;
    }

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

int32_t YaverModelEngine::sample_token_ex(float* logits, const SamplingParams& sp,
                                          float eff_temp, float eff_top_p,
                                          const std::vector<int32_t>& recent_tokens,
                                          std::mt19937_64& rng,
                                          float* raw_entropy_out,
                                          float* raw_varentropy_out) const {
    const int V = static_cast<int>(header_.vocab_size);
    if (!logits || V <= 0) return 0;

    // Step 1: True raw full-vocab Shannon entropy, varentropy, and top1/top2 margin BEFORE penalties/temperature
    float H_raw = 0.0f;
    float V_raw = 0.0f;
    float M_raw = 1.0f;
    compute_raw_entropy_varentropy(logits, V, H_raw, V_raw, M_raw);
    if (raw_entropy_out) *raw_entropy_out = H_raw;
    if (raw_varentropy_out) *raw_varentropy_out = V_raw;

    // Step 2-3: Repetition/frequency/presence + DRY penalties
    apply_logit_penalties(logits, V, sp, recent_tokens, sample_rep_buf_, sample_dry_hits_);

    // Step 4: Greedy path
    if (eff_temp <= 0.0f) {
        return argmax_finite(logits, V);
    }

    // Step 5-6: Entropix modulation + Top-K -> shifted softmax -> Min-P -> Top-P -> sample
    float cum = 0.0f;
    const int keep = build_sampling_dist(logits, V, sp, eff_temp, H_raw, V_raw, eff_top_p,
                                         sample_cand_, cum);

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
    telemetry_.loop_reverts = 0;

    // 1. Reset prefill pooled hidden accumulator for this turn (KV ring persists!)
    std::fill(pooled_accum_.begin(), pooled_accum_.end(), 0.0f);
    pooled_count_ = 0;

    // 2. Pre-prefill DynamicLoRA prior + Batched Prefill (lazy L1 prefill on short/eco prompts;
    //    sync_slot_tail_from_zero handles L1->L2 escalation)
    const auto bounded_bias = [](float value, float limit) {
        return std::isfinite(value) ? std::clamp(value, -limit, limit) : 0.0f;
    };
    const std::string_view signal_text = !req.user_text.empty() ? req.user_text : req.prompt_text;
    const float pre_ctx_pressure = (kv_ring_.total_slot_capacity() > 0)
                                       ? (static_cast<float>(kv_ring_.active_len(0, 0)) /
                                          static_cast<float>(kv_ring_.total_slot_capacity()))
                                       : 0.0f;
    TelemetryContext pre_tctx;
    pre_tctx.prompt_text = signal_text;
    pre_tctx.is_online = req.is_online;
    pre_tctx.last_tool_ok = req.last_tool_ok;
    pre_tctx.error_streak = req.error_streak;
    pre_tctx.context_pressure = pre_ctx_pressure;
    pre_tctx.loop_history = recent_loop_ema_;
    pre_tctx.avg_token_entropy = telemetry_.avg_token_entropy;
    pre_tctx.turn_count = req.turn_count;
    const auto pre_feats = NeuralEngines::build_features(pre_tctx);

    std::array<float, 4> pre_mix{};
    if (req.has_prefill_lora_weights) {
        for (size_t i = 0; i < 4; ++i) {
            const float w = std::isfinite(req.prefill_lora_weights[i])
                                ? std::max(0.0f, req.prefill_lora_weights[i])
                                : 0.0f;
            pre_mix[i] = std::max(0.0f, w + bounded_bias(req.lora_bias[i], 0.15f));
        }
    } else {
        pre_mix[0] = 0.12f + 0.70f * pre_feats[4] + 0.20f * pre_feats[10];
        pre_mix[1] = 0.12f + 0.85f * pre_feats[3];
        pre_mix[2] = 0.12f + 0.85f * pre_feats[5] + 0.25f * pre_feats[6];
        pre_mix[3] = 0.12f + 0.65f * pre_feats[8] + 0.35f * pre_feats[9] + 0.30f * pre_feats[13];
        for (size_t i = 0; i < 4; ++i) {
            pre_mix[i] = std::max(0.0f, pre_mix[i] + bounded_bias(req.lora_bias[i], 0.15f));
        }
    }
    const float pre_sum = pre_mix[0] + pre_mix[1] + pre_mix[2] + pre_mix[3];
    if (pre_sum > 1e-6f) {
        for (float& m : pre_mix) m /= pre_sum;
    } else {
        pre_mix = {0.25f, 0.25f, 0.25f, 0.25f};
    }
    loras_.set_auto_weights(pre_mix);

    const auto t_pf0 = std::chrono::steady_clock::now();
    const int max_depth = std::clamp(req.sampling.max_loop_depth, 1, 4);
    const CpuMode mode = cpu_mode_.load(std::memory_order_acquire);
    const bool prefill_l2 = loop_core_.valid() &&
                            req.sampling.force_loop_depth != 1 &&
                            (req.sampling.force_loop_depth >= 2 ||
                             mode == CpuMode::TURBO ||
                             signal_text.size() >= 64);
    const int pf_depth = prefill_l2 ? std::min(2, max_depth) : 1;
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
    ml_in.token_varentropy = recent_varentropy_;
    ml_in.repetition_ratio = last_repetition_ratio_;
    ml_in.now_unix_sec = req.now_unix_sec;
    ml_in.top_k_recall = t_out.recall_depth;
    ml_in.router_gates = r_out.ml_gates;
    ml_in.top1_margin = recent_top1_margin_;
    ml_in.loop_prob_hint = l_out.loop_prob;
    ml_in.cpu_loop_cost = (mode == CpuMode::ECO) ? 0.28f : ((mode == CpuMode::TURBO) ? 0.10f : 0.20f);
    const ml::DynamicMLOutput ml_out = dynamic_ml_.run_parallel(ml_in, cfg_.num_threads);

    // 5. Apply combined Router + LinUCB Bandit LoRA mix
    std::array<float, 4> mix = r_out.lora_weights;
    for (size_t i = 0; i < 4; ++i) {
        mix[i] = std::max(0.0f, mix[i] + ml_out.bandit_lora_delta[i] + bounded_bias(req.lora_bias[i], 0.15f));
    }
    const float mix_sum = mix[0] + mix[1] + mix[2] + mix[3];
    if (mix_sum > 1e-6f) {
        for (float& m : mix) m /= mix_sum;
    }
    loras_.set_auto_weights(mix);

    // 6. Select effective loop depth (auto: 1..2; force_loop_depth: 1..4 capped by max_loop_depth) and sampling params
    const float loop_bias = bounded_bias(ml_out.bandit_loop_bias + bounded_bias(req.loop_bias, 0.12f), 0.25f);
    int loop_depth = l_out.loop_prob + loop_bias >= cfg_.loop_threshold ? 2 : 1;
    if (ml_out.escalate_loop) loop_depth = 2;
    const bool evc_ready = (dynamic_ml_.calibrator().count() >= 8u) ||
                           (std::fabs(dynamic_ml_.evc().l1_utility() - 0.5f) > 1e-4f) ||
                           (std::fabs(dynamic_ml_.evc().l2_utility() - 0.5f) > 1e-4f);
    if (req.sampling.force_loop_depth == 0 && req.sampling.enable_evc_loop && evc_ready) {
        if (ml_out.evc_loop_score > 0.05f) {
            loop_depth = 2;
        } else if (ml_out.evc_loop_score < -0.10f && !ml_out.escalate_loop) {
            loop_depth = 1;
        }
    }
    if (req.sampling.force_loop_depth >= 1 && req.sampling.force_loop_depth <= 4) {
        loop_depth = req.sampling.force_loop_depth;
    }
    loop_depth = std::clamp(loop_depth, 1, max_depth);
    if (!loop_core_.valid()) loop_depth = 1;
    recent_loop_ema_ = 0.7f * recent_loop_ema_ + 0.3f * static_cast<float>(loop_depth > 1 ? 1 : 0);

    const float eff_temp = (req.sampling.temperature <= 0.0f)
                               ? 0.0f
                               : std::clamp(req.sampling.temperature + t_out.delta_temp + ml_out.bandit_temp_delta +
                                            bounded_bias(req.temperature_bias, 0.12f),
                                            0.05f, 2.0f);
    const float eff_top_p = std::clamp(req.sampling.top_p + t_out.delta_top_p, 0.05f, 1.0f);

    // 7. Autoregressive streaming decode (lock-once sparse parallel LoRA view)
    const ActiveLoraView decode_loras = loras_.prepare_active_view(DynamicLoraBank::DEFAULT_SPARSE_THRESHOLD);
    std::mt19937_64 rng(req.sampling.seed ? req.sampling.seed : std::random_device{}());
    Utf8StreamDecoder utf8;
    StructuredSpanState span_state;
    span_state.init_from_prompt(req.prompt_text);

    const auto t_dec0 = std::chrono::steady_clock::now();
    const int V = static_cast<int>(header_.vocab_size);
    const size_t V_sz = static_cast<size_t>(header_.vocab_size);
    const bool can_speculate = req.sampling.enable_speculative_lookup &&
                               req.sampling.speculative_draft_tokens > 0 &&
                               req.sampling.dola_alpha <= 0.0f &&
                               loop_depth <= 2 &&
                               header_.vocab_size > 0;
    float ent_sum = 0.0f;
    float var_sum = 0.0f;
    float margin_sum = 0.0f;
    uint32_t sampled_steps = 0;
    uint32_t dola_triggers = 0;
    uint32_t loop_depth_sum = 0;
    uint32_t decode_steps = 0;
    uint32_t speculative_drafted = 0;
    uint32_t speculative_accepted = 0;
    uint32_t forced_grammar_tokens = 0;
    std::vector<int32_t> sim_recent;
    std::vector<int32_t> pre_recent_tokens;
    std::vector<float> pre_pooled_accum;
    if (can_speculate) {
        sim_recent.reserve(516u);
        pre_recent_tokens.reserve(516u);
        pre_pooled_accum.reserve(pooled_accum_.size());
    }

    auto emit_stream_token = [&](int32_t tok, bool& aborted_flag) {
        res.generated_tokens.push_back(tok);
        std::string chunk;
        if (tokenizer_.is_loaded()) {
            chunk = tokenizer_.decode_token_streaming(tok, utf8, false);
        }
        if (!chunk.empty()) {
            res.text.append(chunk);
            span_state.update(chunk);
        }
        if (req.on_token && !req.on_token(chunk, tok)) {
            aborted_flag = true;
            return false;
        }
        return true;
    };

    auto check_watchdog = [&]() {
        if (!req.sampling.enable_repetition_watchdog) return false;
        float rep_ratio = 0.0f;
        const bool cyclic = detect_periodic_repetition(res.generated_tokens, rep_ratio);
        if (res.generated_tokens.size() >= 16) {
            last_repetition_ratio_ = rep_ratio;
        }
        return cyclic;
    };

    auto sample_from_logits_with_constraint = [&](float* lg, const std::vector<int32_t>& history,
                                                  float& ent_out, float& var_out,
                                                  float& margin_out) -> int32_t {
        if (req.logit_constraint == nullptr) {
            compute_raw_entropy_varentropy(lg, V, ent_out, var_out, margin_out);
            apply_logit_penalties(lg, V, req.sampling, history, sample_rep_buf_, sample_dry_hits_);
            if (eff_temp <= 0.0f) {
                return argmax_finite(lg, V);
            }
            float cum = 0.0f;
            const int keep = build_sampling_dist(lg, V, req.sampling, eff_temp, ent_out, var_out,
                                                 eff_top_p, sample_cand_, cum);
            std::uniform_real_distribution<float> dist(0.0f, cum);
            const float r = dist(rng);
            float acc = 0.0f;
            for (int i = 0; i < keep; ++i) {
                acc += sample_cand_[static_cast<size_t>(i)].first;
                if (acc >= r) return sample_cand_[static_cast<size_t>(i)].second;
            }
            return sample_cand_[static_cast<size_t>(keep - 1)].second;
        }

        // Constrained path: compute raw entropy/varentropy/margin from unmasked logits FIRST,
        // then mask logits before applying penalties and sampling.
        compute_raw_entropy_varentropy(lg, V, ent_out, var_out, margin_out);
        req.logit_constraint->mask_logits(lg, V_sz);
        apply_logit_penalties(lg, V, req.sampling, history, sample_rep_buf_, sample_dry_hits_);
        if (eff_temp <= 0.0f) {
            return argmax_finite(lg, V);
        }
        float cum = 0.0f;
        const int keep = build_sampling_dist(lg, V, req.sampling, eff_temp, ent_out, var_out,
                                             eff_top_p, sample_cand_, cum);
        std::uniform_real_distribution<float> dist(0.0f, cum);
        const float r = dist(rng);
        float acc = 0.0f;
        for (int i = 0; i < keep; ++i) {
            acc += sample_cand_[static_cast<size_t>(i)].first;
            if (acc >= r) return sample_cand_[static_cast<size_t>(i)].second;
        }
        return sample_cand_[static_cast<size_t>(keep - 1)].second;
    };

    for (int step = 0; step < req.sampling.max_new_tokens; ++step) {
        if (req.should_abort && req.should_abort()) {
            res.aborted = true;
            break;
        }
        if (!logits) break;

        int32_t next_id = 0;
        bool forced_step = false;
        if (req.logit_constraint != nullptr) {
            const int32_t forced = req.logit_constraint->forced_next_token();
            if (forced >= 0 && static_cast<uint32_t>(forced) < header_.vocab_size) {
                next_id = forced;
                forced_step = true;
                ++forced_grammar_tokens;
            }
        }
        if (!forced_step) {
            if (req.logit_constraint == nullptr &&
                req.sampling.dola_alpha > 0.0f && has_pre_loop_ && !span_state.active()) {
                if (apply_sparse_apc_dola(logits_.data(), req.sampling.dola_alpha)) {
                    ++dola_triggers;
                }
            }
            float ent = 0.0f;
            float varent = 0.0f;
            float margin = 1.0f;
            next_id = sample_from_logits_with_constraint(logits_.data(), recent_tokens_,
                                                         ent, varent, margin);
            ent_sum += ent;
            var_sum += varent;
            margin_sum += margin;
            ++sampled_steps;
        }

        if (next_id == header_.eos_id || next_id == header_.im_end_id) {
            forward_token_with_loras(next_id, loop_depth, false, decode_loras);
            loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
            ++decode_steps;
            res.stopped_on_eos = true;
            break;
        }

        if (!emit_stream_token(next_id, res.aborted)) {
            break;
        }

        if (check_watchdog()) {
            forward_token_with_loras(next_id, loop_depth, false, decode_loras);
            loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
            ++decode_steps;
            res.stopped_on_repetition = true;
            break;
        }

        bool y0_complete = false;
        if (req.logit_constraint != nullptr) {
            req.logit_constraint->accept(next_id);
            y0_complete = req.logit_constraint->is_complete();
        }
        if (y0_complete) {
            forward_token_with_loras(next_id, loop_depth, false, decode_loras);
            loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
            ++decode_steps;
            res.stopped_on_eos = true;
            break;
        }

        const int remaining_after_y0 = req.sampling.max_new_tokens - (step + 1);
        if (can_speculate && remaining_after_y0 >= 2) {
            const int max_k = std::min(4, std::min(req.sampling.speculative_draft_tokens,
                                                   remaining_after_y0 - 1));
            std::array<int32_t, 4> draft{};
            int draft_len = 0;

            if (req.logit_constraint != nullptr) {
                const auto csnap = req.logit_constraint->snapshot();
                while (draft_len < max_k) {
                    const int32_t f = req.logit_constraint->forced_next_token();
                    if (f < 0 || static_cast<uint32_t>(f) >= header_.vocab_size ||
                        f == header_.eos_id || f == header_.im_end_id) {
                        break;
                    }
                    draft[static_cast<size_t>(draft_len++)] = f;
                    req.logit_constraint->accept(f);
                    if (req.logit_constraint->is_complete()) break;
                }
                req.logit_constraint->restore(csnap);
            }
            if (draft_len == 0) {
                const size_t p_len = prompt.size();
                const size_t g_len = res.generated_tokens.size();
                const size_t hist_len = p_len + g_len;
                auto hist_at = [&](size_t idx) noexcept -> int32_t {
                    return (idx < p_len) ? prompt[idx] : res.generated_tokens[idx - p_len];
                };
                for (int n = 4; n >= 2 && draft_len == 0; --n) {
                    const size_t ns = static_cast<size_t>(n);
                    if (hist_len <= ns) continue;
                    const size_t max_pos = hist_len - ns - 1;
                    const size_t min_pos = (hist_len > 4096u) ? (hist_len - 4096u) : 0u;
                    for (size_t pos = max_pos + 1; pos > min_pos; --pos) {
                        const size_t start = pos - 1;
                        if (hist_at(start + ns - 1) != next_id) continue;
                        bool match = true;
                        for (size_t m = 0; m + 1 < ns; ++m) {
                            if (hist_at(start + m) != hist_at(hist_len - ns + m)) {
                                match = false;
                                break;
                            }
                        }
                        if (!match) continue;
                        const size_t cont_start = start + ns;
                        const size_t cont_end = std::min(hist_len, cont_start + static_cast<size_t>(max_k));
                        for (size_t c = cont_start; c < cont_end; ++c) {
                            const int32_t tok = hist_at(c);
                            if (tok < 0 || static_cast<uint32_t>(tok) >= header_.vocab_size ||
                                tok == header_.eos_id || tok == header_.im_end_id) {
                                break;
                            }
                            draft[static_cast<size_t>(draft_len++)] = tok;
                        }
                        break;
                    }
                }
            }

            if (draft_len >= 1) {
                const size_t need_spec = static_cast<size_t>(draft_len + 1) * V_sz;
                if (spec_logits_.size() < need_spec) {
                    spec_logits_.resize(std::max(need_spec, static_cast<size_t>(5) * V_sz));
                }

                // Sync KV slot 1 BEFORE snapshotting lineage so L1->L2 transitions keep O(1) rollback intact.
                if (loop_depth >= 2 && loop_core_.valid() && header_.loop_end_layer > header_.loop_start_layer) {
                    for (uint32_t jl = header_.loop_start_layer; jl < header_.loop_end_layer; ++jl) {
                        if (kv_ring_.total_pushed(jl, 1u) < kv_ring_.total_pushed(jl, 0u)) {
                            kv_ring_.sync_slot_tail_from_zero(jl, 1u);
                        }
                    }
                }

                const KvRingSnapshot pre_kv_snap = kv_ring_.snapshot_metadata();
                const auto pre_ckpt = snapshot_kv();
                pre_recent_tokens = recent_tokens_;
                pre_pooled_accum = pooled_accum_;
                const uint64_t pre_pooled_cnt = pooled_count_;

                std::array<int32_t, 5> batch_ids{};
                batch_ids[0] = next_id;
                for (int j = 0; j < draft_len; ++j) {
                    batch_ids[static_cast<size_t>(j + 1)] = draft[static_cast<size_t>(j)];
                }

                if (forward_tokens_batch_all_logits(batch_ids.data(), draft_len + 1,
                                                    loop_depth, decode_loras, spec_logits_.data())) {
                    speculative_drafted += static_cast<uint32_t>(draft_len);
                    const int spec_loop_depth = last_loop_depth_;

                    // Prepare simulated recent_tokens_ matching exact sequential pushes (ending at next_id)
                    sim_recent = pre_recent_tokens;
                    sim_recent.push_back(next_id);
                    if (sim_recent.size() > 512) {
                        sim_recent.erase(sim_recent.begin(), sim_recent.begin() + 256);
                    }

                    cognition::ConstraintSnapshot post_y0_csnap{};
                    if (req.logit_constraint != nullptr) {
                        post_y0_csnap = req.logit_constraint->snapshot();
                    }

                    int accepted = 0;
                    int32_t corr_tok = 0;
                    bool corr_was_forced = false;
                    bool rejected = false;
                    std::array<bool, 4> draft_was_forced{};
                    std::array<bool, 4> draft_was_sampled{};
                    std::array<float, 4> draft_ent{};
                    std::array<float, 4> draft_var{};
                    std::array<float, 4> draft_margin{};
                    float corr_ent = 0.0f;
                    float corr_var = 0.0f;
                    float corr_margin = 1.0f;
                    bool corr_was_sampled = false;

                    for (int j = 0; j < draft_len; ++j) {
                        const int32_t d_j = draft[static_cast<size_t>(j)];
                        float* lg = spec_logits_.data() + static_cast<size_t>(j) * V_sz;

                        if (req.logit_constraint != nullptr) {
                            const int32_t forced = req.logit_constraint->forced_next_token();
                            if (forced >= 0 && static_cast<uint32_t>(forced) < header_.vocab_size) {
                                if (forced == d_j) {
                                    draft_was_forced[static_cast<size_t>(j)] = true;
                                    ++accepted;
                                    req.logit_constraint->accept(d_j);
                                    sim_recent.push_back(d_j);
                                    if (sim_recent.size() > 512) {
                                        sim_recent.erase(sim_recent.begin(), sim_recent.begin() + 256);
                                    }
                                    if (req.logit_constraint->is_complete()) break;
                                    continue;
                                }
                                corr_tok = forced;
                                corr_was_forced = true;
                                rejected = true;
                                break;
                            }
                        }

                        float H_raw = 0.0f;
                        float V_raw = 0.0f;
                        float M_raw = 1.0f;
                        compute_raw_entropy_varentropy(lg, V, H_raw, V_raw, M_raw);
                        if (req.logit_constraint != nullptr) {
                            req.logit_constraint->mask_logits(lg, V_sz);
                        }
                        apply_logit_penalties(lg, V, req.sampling, sim_recent,
                                              sample_rep_buf_, sample_dry_hits_);

                        if (eff_temp <= 0.0f) {
                            const int32_t best = argmax_finite(lg, V);
                            if (best == d_j) {
                                draft_was_sampled[static_cast<size_t>(j)] = true;
                                draft_ent[static_cast<size_t>(j)] = H_raw;
                                draft_var[static_cast<size_t>(j)] = V_raw;
                                draft_margin[static_cast<size_t>(j)] = M_raw;
                                ++accepted;
                                if (req.logit_constraint != nullptr) {
                                    req.logit_constraint->accept(d_j);
                                }
                                sim_recent.push_back(d_j);
                                if (sim_recent.size() > 512) {
                                    sim_recent.erase(sim_recent.begin(), sim_recent.begin() + 256);
                                }
                                if (req.logit_constraint != nullptr && req.logit_constraint->is_complete()) {
                                    break;
                                }
                            } else {
                                corr_tok = best;
                                corr_ent = H_raw;
                                corr_var = V_raw;
                                corr_margin = M_raw;
                                corr_was_sampled = true;
                                rejected = true;
                                break;
                            }
                        } else {
                            float cum = 0.0f;
                            const int keep = build_sampling_dist(lg, V, req.sampling, eff_temp,
                                                                 H_raw, V_raw, eff_top_p,
                                                                 sample_cand_, cum);
                            const float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
                            float p_d = 0.0f;
                            for (int i = 0; i < keep; ++i) {
                                const float pi = sample_cand_[static_cast<size_t>(i)].first * inv_cum;
                                sample_cand_[static_cast<size_t>(i)].first = pi;
                                if (sample_cand_[static_cast<size_t>(i)].second == d_j) {
                                    p_d = pi;
                                }
                            }
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            const float u = udist(rng);
                            if (u < p_d) {
                                draft_was_sampled[static_cast<size_t>(j)] = true;
                                draft_ent[static_cast<size_t>(j)] = H_raw;
                                draft_var[static_cast<size_t>(j)] = V_raw;
                                draft_margin[static_cast<size_t>(j)] = M_raw;
                                ++accepted;
                                if (req.logit_constraint != nullptr) {
                                    req.logit_constraint->accept(d_j);
                                }
                                sim_recent.push_back(d_j);
                                if (sim_recent.size() > 512) {
                                    sim_recent.erase(sim_recent.begin(), sim_recent.begin() + 256);
                                }
                                if (req.logit_constraint != nullptr && req.logit_constraint->is_complete()) {
                                    break;
                                }
                            } else {
                                float res_sum = 0.0f;
                                for (int i = 0; i < keep; ++i) {
                                    if (sample_cand_[static_cast<size_t>(i)].second != d_j) {
                                        res_sum += sample_cand_[static_cast<size_t>(i)].first;
                                    }
                                }
                                if (res_sum < 1e-7f) {
                                    corr_tok = sample_cand_[0].second;
                                } else {
                                    std::uniform_real_distribution<float> rdist(0.0f, res_sum);
                                    const float r = rdist(rng);
                                    float acc = 0.0f;
                                    corr_tok = sample_cand_[static_cast<size_t>(keep - 1)].second;
                                    for (int i = 0; i < keep; ++i) {
                                        if (sample_cand_[static_cast<size_t>(i)].second == d_j) continue;
                                        acc += sample_cand_[static_cast<size_t>(i)].first;
                                        corr_tok = sample_cand_[static_cast<size_t>(i)].second;
                                        if (acc >= r) break;
                                    }
                                }
                                corr_ent = H_raw;
                                corr_var = V_raw;
                                corr_margin = M_raw;
                                corr_was_sampled = true;
                                rejected = true;
                                break;
                            }
                        }
                    }

                    // Restore constraint state to post-y0 so commit handles abort/watchdog cleanly
                    if (req.logit_constraint != nullptr) {
                        req.logit_constraint->restore(post_y0_csnap);
                    }

                    // Commit accepted drafts sequentially
                    int committed = 0;
                    bool stop_early = false;
                    for (int j = 0; j < accepted; ++j) {
                        if (req.should_abort && req.should_abort()) {
                            res.aborted = true;
                            stop_early = true;
                            break;
                        }
                        const int32_t d_j = draft[static_cast<size_t>(j)];
                        if (draft_was_forced[static_cast<size_t>(j)]) {
                            ++forced_grammar_tokens;
                        }
                        if (draft_was_sampled[static_cast<size_t>(j)]) {
                            ent_sum += draft_ent[static_cast<size_t>(j)];
                            var_sum += draft_var[static_cast<size_t>(j)];
                            margin_sum += draft_margin[static_cast<size_t>(j)];
                            ++sampled_steps;
                        }
                        if (!emit_stream_token(d_j, res.aborted)) {
                            stop_early = true;
                            break;
                        }
                        ++committed;
                        if (check_watchdog()) {
                            res.stopped_on_repetition = true;
                            stop_early = true;
                            break;
                        }
                        if (req.logit_constraint != nullptr) {
                            req.logit_constraint->accept(d_j);
                            if (req.logit_constraint->is_complete()) {
                                res.stopped_on_eos = true;
                                stop_early = true;
                                break;
                            }
                        }
                    }
                    speculative_accepted += static_cast<uint32_t>(committed);

                    if (committed == draft_len && !rejected && !stop_early) {
                        // All drafts accepted: ZERO KV rollback needed!
                        std::memcpy(logits_.data(),
                                    spec_logits_.data() + static_cast<size_t>(draft_len) * V_sz,
                                    V_sz * sizeof(float));
                        logits = logits_.data();
                        loop_depth_sum += static_cast<uint32_t>(spec_loop_depth * (draft_len + 1));
                        decode_steps += static_cast<uint32_t>(draft_len + 1);
                        step += draft_len;
                        continue;
                    }

                    // Roll back KV ring cleanly to keep `1 + committed` tokens (y_0 + committed drafts)
                    if (kv_ring_.keep_prefix_since(pre_kv_snap, 1u + static_cast<uint32_t>(committed))) {
                        recent_tokens_ = pre_recent_tokens;
                        recent_tokens_.push_back(next_id);
                        if (recent_tokens_.size() > 512) {
                            recent_tokens_.erase(recent_tokens_.begin(), recent_tokens_.begin() + 256);
                        }
                        for (int j = 0; j < committed; ++j) {
                            recent_tokens_.push_back(draft[static_cast<size_t>(j)]);
                            if (recent_tokens_.size() > 512) {
                                recent_tokens_.erase(recent_tokens_.begin(), recent_tokens_.begin() + 256);
                            }
                        }
                        pooled_accum_ = pre_pooled_accum;
                        pooled_count_ = pre_pooled_cnt;
                        const int h = static_cast<int>(header_.hidden_size);
                        for (int b = 0; b <= committed; ++b) {
                            const float* norm_b = h_norm_batch_.data() + static_cast<size_t>(b) * h;
                            ++pooled_count_;
                            for (int i = 0; i < h; ++i) {
                                pooled_accum_[static_cast<size_t>(i)] += norm_b[static_cast<size_t>(i)];
                            }
                        }
                        const float inv_c = 1.0f / static_cast<float>(pooled_count_);
                        for (int i = 0; i < h; ++i) {
                            pooled_hidden_[static_cast<size_t>(i)] =
                                pooled_accum_[static_cast<size_t>(i)] * inv_c;
                        }
                    } else {
                        rollback_kv(pre_ckpt);
                        forward_token_with_loras(next_id, loop_depth, false, decode_loras);
                        for (int j = 0; j < committed; ++j) {
                            forward_token_with_loras(draft[static_cast<size_t>(j)], loop_depth,
                                                     false, decode_loras);
                        }
                    }
                    loop_depth_sum += static_cast<uint32_t>(spec_loop_depth * (committed + 1));
                    decode_steps += static_cast<uint32_t>(committed + 1);

                    if (stop_early) {
                        break;
                    }

                    // Handle the exact correction token corr_tok for step + 1 + committed
                    if (corr_was_forced) {
                        ++forced_grammar_tokens;
                    }
                    if (corr_was_sampled) {
                        ent_sum += corr_ent;
                        var_sum += corr_var;
                        margin_sum += corr_margin;
                        ++sampled_steps;
                    }

                    if (corr_tok == header_.eos_id || corr_tok == header_.im_end_id) {
                        forward_token_with_loras(corr_tok, loop_depth, false, decode_loras);
                        loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
                        ++decode_steps;
                        res.stopped_on_eos = true;
                        break;
                    }

                    if (!emit_stream_token(corr_tok, res.aborted)) {
                        break;
                    }
                    if (check_watchdog()) {
                        forward_token_with_loras(corr_tok, loop_depth, false, decode_loras);
                        loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
                        ++decode_steps;
                        res.stopped_on_repetition = true;
                        break;
                    }
                    if (req.logit_constraint != nullptr) {
                        req.logit_constraint->accept(corr_tok);
                        if (req.logit_constraint->is_complete()) {
                            forward_token_with_loras(corr_tok, loop_depth, false, decode_loras);
                            loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
                            ++decode_steps;
                            res.stopped_on_eos = true;
                            break;
                        }
                    }

                    const int corr_step = step + 1 + committed;
                    logits = forward_token_with_loras(corr_tok, loop_depth,
                                                      corr_step + 1 < req.sampling.max_new_tokens,
                                                      decode_loras);
                    loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
                    ++decode_steps;
                    step = corr_step;
                    continue;
                }
            }
        }

        // The last visible token belongs to the next turn's context, even at the cap.
        logits = forward_token_with_loras(next_id, loop_depth,
                                          step + 1 < req.sampling.max_new_tokens, decode_loras);
        loop_depth_sum += static_cast<uint32_t>(last_loop_depth_);
        ++decode_steps;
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

    const float avg_ent = (sampled_steps > 0) ? (ent_sum / static_cast<float>(sampled_steps)) : 0.0f;
    const float avg_var = (sampled_steps > 0) ? (var_sum / static_cast<float>(sampled_steps)) : 0.0f;
    const float avg_margin = (sampled_steps > 0) ? (margin_sum / static_cast<float>(sampled_steps)) : 1.0f;
    const float avg_depth = (decode_steps > 0)
                                ? (static_cast<float>(loop_depth_sum) / static_cast<float>(decode_steps))
                                : static_cast<float>(loop_depth);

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
    telemetry_.avg_token_entropy = avg_ent;
    telemetry_.avg_varentropy = avg_var;
    telemetry_.avg_top1_margin = avg_margin;
    telemetry_.avg_loop_depth = avg_depth;
    telemetry_.dola_triggers = dola_triggers;
    telemetry_.speculative_drafted = speculative_drafted;
    telemetry_.speculative_accepted = speculative_accepted;
    telemetry_.forced_grammar_tokens = forced_grammar_tokens;
    if (sampled_steps > 0) {
        recent_varentropy_ = avg_var;
        recent_top1_margin_ = avg_margin;
    }

    res.telemetry = telemetry_;
    return res;
}

} // namespace yaver
