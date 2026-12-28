#include "ml/dynamic_ml.hpp"
#include "model/engine.hpp"
#include "model/kv_ring.hpp"
#include "model/neural_engines.hpp"
#include "model/quant_avx2.hpp"
#include "model/tokenizer.hpp"
#include "model/ylora.hpp"
#include "model/yvr_format.hpp"

#include <algorithm>
#include <cassert>
#include <barrier>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace yaver;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                       \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";    \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

void append_pad64(std::vector<uint8_t>& buf) {
    const size_t rem = buf.size() % 64u;
    if (rem != 0) buf.resize(buf.size() + (64u - rem), 0u);
}

void append_u16(std::vector<uint8_t>& buf, uint16_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 2);
}

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}

std::vector<uint8_t> make_f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<uint8_t> make_q8_bytes(const std::vector<float>& v, int cols) {
    const int rows = static_cast<int>(v.size()) / cols;
    const int nb = cols / 32;
    std::vector<BlockQ8_0> blocks(static_cast<size_t>(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        quant::quantize_row_q8_0(v.data() + static_cast<size_t>(r) * cols,
                                 blocks.data() + static_cast<size_t>(r) * nb, cols);
    }
    std::vector<uint8_t> out(blocks.size() * sizeof(BlockQ8_0));
    std::memcpy(out.data(), blocks.data(), out.size());
    return out;
}

std::vector<uint8_t> make_q8_bytes_padded(const std::vector<float>& v, int rows, int cols) {
    const int padded_cols = ((cols + 31) / 32) * 32;
    const int nb = padded_cols / 32;
    std::vector<float> tmp(padded_cols, 0.0f);
    std::vector<BlockQ8_0> blocks(static_cast<size_t>(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        std::memcpy(tmp.data(), v.data() + static_cast<size_t>(r) * cols,
                    static_cast<size_t>(cols) * sizeof(float));
        quant::quantize_row_q8_0(tmp.data(), blocks.data() + static_cast<size_t>(r) * nb, padded_cols);
    }
    std::vector<uint8_t> out(blocks.size() * sizeof(BlockQ8_0));
    std::memcpy(out.data(), blocks.data(), out.size());
    return out;
}

std::vector<uint8_t> make_q4_bytes(const std::vector<float>& v, int cols) {
    const int rows = static_cast<int>(v.size()) / cols;
    const int nb = cols / 32;
    std::vector<BlockQ4_0> blocks(static_cast<size_t>(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        quant::quantize_row_q4_0(v.data() + static_cast<size_t>(r) * cols,
                                 blocks.data() + static_cast<size_t>(r) * nb, cols);
    }
    std::vector<uint8_t> out(blocks.size() * sizeof(BlockQ4_0));
    std::memcpy(out.data(), blocks.data(), out.size());
    return out;
}

struct SynthTensor {
    std::string name;
    YvrDType dtype;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> data;
};

YvrTensorEntry make_entry(const SynthTensor& t, uint64_t offset) {
    YvrTensorEntry e{};
    std::strncpy(e.name, t.name.c_str(), sizeof(e.name) - 1);
    e.dtype = static_cast<uint32_t>(t.dtype);
    e.ndim = static_cast<uint32_t>(t.shape.size());
    for (size_t i = 0; i < t.shape.size() && i < 4; ++i) e.shape[i] = t.shape[i];
    e.offset = offset;
    e.nbytes = t.data.size();
    return e;
}

std::vector<uint8_t> build_test_ytok(uint32_t vocab_size) {
    std::vector<std::string> vocab(vocab_size);
    for (uint32_t b = 0; b < 256 && b < vocab_size; ++b) {
        vocab[b].assign(1, static_cast<char>(b));
    }
    // Merged tokens: "ab" -> 256, "abc" -> 257, "ğ" (UTF-8 C4 9F) -> 258
    vocab[256] = "ab";
    vocab[257] = "abc";
    vocab[258] = "\xC4\x9F";
    // Special tokens
    vocab[259] = "<|bos|>";
    vocab[260] = "<|im_start|>";
    vocab[261] = "<|im_end|>";
    vocab[262] = "<think>";

    struct Merge { uint32_t l, r, m; };
    std::vector<Merge> merges = {
        {static_cast<uint32_t>('a'), static_cast<uint32_t>('b'), 256},
        {256, static_cast<uint32_t>('c'), 257},
        {0xC4u, 0x9Fu, 258},
    };
    std::vector<std::pair<uint32_t, std::string>> specials = {
        {259, "<|bos|>"},
        {260, "<|im_start|>"},
        {261, "<|im_end|>"},
        {262, "<think>"},
    };

    std::vector<uint8_t> buf;
    append_u32(buf, YVR_TOKENIZER_MAGIC);
    append_u32(buf, vocab_size);
    append_u32(buf, static_cast<uint32_t>(merges.size()));
    append_u32(buf, static_cast<uint32_t>(specials.size()));
    for (const auto& s : vocab) {
        append_u16(buf, static_cast<uint16_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    }
    for (const auto& m : merges) {
        append_u32(buf, m.l);
        append_u32(buf, m.r);
        append_u32(buf, m.m);
    }
    for (const auto& sp : specials) {
        append_u32(buf, sp.first);
        append_u16(buf, static_cast<uint16_t>(sp.second.size()));
        buf.insert(buf.end(), sp.second.begin(), sp.second.end());
    }
    return buf;
}

std::vector<float> rand_vec(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

bool write_synthetic_yvr(const std::string& path, uint32_t vocab = 288, uint32_t h = 64,
                         uint32_t ffn = 128, uint32_t layers = 4, uint32_t heads = 2,
                         uint32_t kv_heads = 1, uint32_t head_dim = 32) {
    std::mt19937 rng(42);
    const uint32_t q_dim = heads * head_dim;
    const uint32_t kv_dim = kv_heads * head_dim;
    const uint32_t bridge_dim = 16;
    const uint32_t eng_in = h + 16;

    std::vector<SynthTensor> tensors;
    tensors.push_back({"embed_tokens.weight", YvrDType::Q8_0, {vocab, h},
                       make_q8_bytes(rand_vec(static_cast<size_t>(vocab) * h, 0.08f, rng), h)});
    tensors.push_back({"norm.weight", YvrDType::F32, {h},
                       make_f32_bytes(std::vector<float>(h, 1.0f))});

    for (uint32_t i = 0; i < layers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        tensors.push_back({p + "in_norm", YvrDType::F32, {h},
                           make_f32_bytes(std::vector<float>(h, 1.0f))});
        tensors.push_back({p + "post_norm", YvrDType::F32, {h},
                           make_f32_bytes(std::vector<float>(h, 1.0f))});
        tensors.push_back({p + "q_proj", YvrDType::Q4_0, {q_dim, h},
                           make_q4_bytes(rand_vec(static_cast<size_t>(q_dim) * h, 0.08f, rng), h)});
        tensors.push_back({p + "k_proj", YvrDType::Q4_0, {kv_dim, h},
                           make_q4_bytes(rand_vec(static_cast<size_t>(kv_dim) * h, 0.08f, rng), h)});
        tensors.push_back({p + "v_proj", YvrDType::Q4_0, {kv_dim, h},
                           make_q4_bytes(rand_vec(static_cast<size_t>(kv_dim) * h, 0.08f, rng), h)});
        tensors.push_back({p + "o_proj", YvrDType::Q4_0, {h, q_dim},
                           make_q4_bytes(rand_vec(static_cast<size_t>(h) * q_dim, 0.08f, rng), q_dim)});
        tensors.push_back({p + "gate_proj", YvrDType::Q4_0, {ffn, h},
                           make_q4_bytes(rand_vec(static_cast<size_t>(ffn) * h, 0.08f, rng), h)});
        tensors.push_back({p + "up_proj", YvrDType::Q4_0, {ffn, h},
                           make_q4_bytes(rand_vec(static_cast<size_t>(ffn) * h, 0.08f, rng), h)});
        tensors.push_back({p + "down_proj", YvrDType::Q4_0, {h, ffn},
                           make_q4_bytes(rand_vec(static_cast<size_t>(h) * ffn, 0.08f, rng), ffn)});
    }

    // Looped Recurrent Latent Core (layers 1..2)
    tensors.push_back({"loop.step_embed", YvrDType::F32, {2, h},
                       make_f32_bytes(rand_vec(2 * h, 0.05f, rng))});
    tensors.push_back({"loop.gate_alpha", YvrDType::F32, {h},
                       make_f32_bytes(std::vector<float>(h, 0.5f))});
    tensors.push_back({"loop.bridge_norm", YvrDType::F32, {h},
                       make_f32_bytes(std::vector<float>(h, 1.0f))});
    tensors.push_back({"loop.bridge_down", YvrDType::F32, {bridge_dim, h},
                       make_f32_bytes(rand_vec(bridge_dim * h, 0.1f, rng))});
    tensors.push_back({"loop.bridge_up", YvrDType::F32, {h, bridge_dim},
                       make_f32_bytes(rand_vec(h * bridge_dim, 0.1f, rng))});

    // 3 Built-in Neural Metacognitive Engines
    tensors.push_back({"eng.router.w1", YvrDType::F32, {16, eng_in},
                       make_f32_bytes(rand_vec(16 * eng_in, 0.05f, rng))});
    tensors.push_back({"eng.router.b1", YvrDType::F32, {16}, make_f32_bytes(std::vector<float>(16, 0.0f))});
    tensors.push_back({"eng.router.w2", YvrDType::F32, {10, 16},
                       make_f32_bytes(rand_vec(10 * 16, 0.05f, rng))});
    tensors.push_back({"eng.router.b2", YvrDType::F32, {10}, make_f32_bytes(std::vector<float>(10, 0.0f))});

    tensors.push_back({"eng.loop.w1", YvrDType::F32, {16, eng_in},
                       make_f32_bytes(rand_vec(16 * eng_in, 0.05f, rng))});
    tensors.push_back({"eng.loop.b1", YvrDType::F32, {16}, make_f32_bytes(std::vector<float>(16, 0.0f))});
    tensors.push_back({"eng.loop.w2", YvrDType::F32, {1, 16},
                       make_f32_bytes(rand_vec(16, 0.05f, rng))});
    tensors.push_back({"eng.loop.b2", YvrDType::F32, {1}, make_f32_bytes(std::vector<float>(1, 0.1f))});

    tensors.push_back({"eng.telemetry.w1", YvrDType::F32, {16, eng_in},
                       make_f32_bytes(rand_vec(16 * eng_in, 0.05f, rng))});
    tensors.push_back({"eng.telemetry.b1", YvrDType::F32, {16}, make_f32_bytes(std::vector<float>(16, 0.0f))});
    tensors.push_back({"eng.telemetry.w2", YvrDType::F32, {4, 16},
                       make_f32_bytes(rand_vec(4 * 16, 0.05f, rng))});
    tensors.push_back({"eng.telemetry.b2", YvrDType::F32, {4}, make_f32_bytes(std::vector<float>(4, 0.0f))});

    const std::string meta = R"({"name":"yaver-synthetic-test","arch":"SmolLM3-Looped"})";
    const std::vector<uint8_t> tok_bytes = build_test_ytok(vocab);

    std::vector<uint8_t> file;
    file.resize(sizeof(YvrHeader), 0);

    const uint64_t meta_off = file.size();
    file.insert(file.end(), meta.begin(), meta.end());
    append_pad64(file);

    const uint64_t tok_off = file.size();
    file.insert(file.end(), tok_bytes.begin(), tok_bytes.end());
    append_pad64(file);

    const uint64_t idx_off = file.size();
    file.resize(file.size() + tensors.size() * sizeof(YvrTensorEntry), 0);
    append_pad64(file);

    const uint64_t data_off = file.size();
    std::vector<YvrTensorEntry> entries;
    entries.reserve(tensors.size());
    for (const auto& t : tensors) {
        entries.push_back(make_entry(t, file.size()));
        file.insert(file.end(), t.data.begin(), t.data.end());
        append_pad64(file);
    }

    std::memcpy(file.data() + idx_off, entries.data(), entries.size() * sizeof(YvrTensorEntry));

    YvrHeader hdr{};
    std::memcpy(hdr.magic, YVR_MODEL_MAGIC, sizeof(YVR_MODEL_MAGIC));
    hdr.version = YVR_VERSION;
    hdr.flags = YVR_FLAG_LOOP_CORE | YVR_FLAG_NEURAL_ENGINES | YVR_FLAG_TOKENIZER;
    hdr.vocab_size = vocab;
    hdr.hidden_size = h;
    hdr.intermediate_size = ffn;
    hdr.num_layers = layers;
    hdr.num_heads = heads;
    hdr.num_kv_heads = kv_heads;
    hdr.head_dim = head_dim;
    hdr.max_context = 16;
    hdr.sink_tokens = 4;
    hdr.rms_norm_eps = 1e-6f;
    hdr.rope_theta = 5000000.0f;
    hdr.no_rope_layers[0] = 1;
    hdr.no_rope_layers[1] = 1;
    hdr.no_rope_layers[2] = 1;
    hdr.no_rope_layers[3] = 0; // 3:1 RoPE/NoPE
    hdr.loop_start_layer = 1;
    hdr.loop_end_layer = 3;
    hdr.max_loop_steps = 2;
    hdr.bos_id = 259;
    hdr.eos_id = 261;
    hdr.im_start_id = 260;
    hdr.im_end_id = 261;
    hdr.think_start_id = 262;
    hdr.metadata_offset = meta_off;
    hdr.metadata_size = meta.size();
    hdr.tokenizer_offset = tok_off;
    hdr.tokenizer_size = tok_bytes.size();
    hdr.tensor_index_offset = idx_off;
    hdr.tensor_count = tensors.size();
    hdr.tensor_data_offset = data_off;
    hdr.total_file_size = file.size();
    std::memcpy(file.data(), &hdr, sizeof(hdr));

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return static_cast<bool>(out);
}

bool write_synthetic_ylora(const std::string& path, const std::string& name, uint32_t rank,
                           float alpha, uint32_t layers, uint32_t h, uint32_t ffn,
                           uint32_t q_dim, uint32_t kv_dim, uint32_t seed, bool float_b = false) {
    std::mt19937 rng(seed);
    struct ProjSpec { const char* name; uint32_t out_d; uint32_t in_d; };
    const ProjSpec specs[] = {
        {"q_proj", q_dim, h},
        {"k_proj", kv_dim, h},
        {"v_proj", kv_dim, h},
        {"o_proj", h, q_dim},
        {"gate_proj", ffn, h},
        {"up_proj", ffn, h},
        {"down_proj", h, ffn},
    };

    std::vector<SynthTensor> tensors;
    for (uint32_t l = 0; l < layers; ++l) {
        for (const auto& sp : specs) {
            const std::string base = "L" + std::to_string(l) + "." + sp.name;
            auto A = rand_vec(static_cast<size_t>(rank) * sp.in_d, 0.15f, rng);
            auto B = rand_vec(static_cast<size_t>(sp.out_d) * rank, 0.15f, rng);
            tensors.push_back({base + ".A", YvrDType::Q8_0, {rank, sp.in_d},
                               make_q8_bytes(A, static_cast<int>(sp.in_d))});
            tensors.push_back({base + ".B", float_b ? YvrDType::F32 : YvrDType::Q8_0, {sp.out_d, rank},
                               float_b ? make_f32_bytes(B) : make_q8_bytes_padded(B, sp.out_d, rank)});
        }
    }

    std::vector<uint8_t> file;
    file.resize(sizeof(YloraHeader), 0);
    const uint64_t idx_off = file.size();
    file.resize(file.size() + tensors.size() * sizeof(YvrTensorEntry), 0);
    append_pad64(file);
    const uint64_t data_off = file.size();

    std::vector<YvrTensorEntry> entries;
    entries.reserve(tensors.size());
    for (const auto& t : tensors) {
        entries.push_back(make_entry(t, file.size()));
        file.insert(file.end(), t.data.begin(), t.data.end());
        append_pad64(file);
    }
    std::memcpy(file.data() + idx_off, entries.data(), entries.size() * sizeof(YvrTensorEntry));

    YloraHeader hdr{};
    std::memcpy(hdr.magic, YVR_LORA_MAGIC, sizeof(YVR_LORA_MAGIC));
    hdr.version = YVR_VERSION;
    std::strncpy(hdr.name, name.c_str(), sizeof(hdr.name) - 1);
    std::strncpy(hdr.description, ("Synthetic adapter " + name).c_str(), sizeof(hdr.description) - 1);
    hdr.rank = rank;
    hdr.alpha = alpha;
    hdr.num_layers = layers;
    hdr.tensor_count = static_cast<uint32_t>(tensors.size());
    hdr.tensor_index_offset = idx_off;
    hdr.tensor_data_offset = data_off;
    std::memcpy(file.data(), &hdr, sizeof(hdr));

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return static_cast<bool>(out);
}

void test_pool_completion() {
    auto& pool = ComputePool::global();
    ComputePool::BurstGuard burst(pool);
    for (int n : {1, 255, 256, 257, 2048, 11009}) {
        std::vector<std::atomic<int>> counts(n);
        pool.parallel_rows(n, 4, [&](int start, int end) {
            for (int j = start; j < end; ++j) ++counts.at(j);
        });
        CHECK(std::all_of(counts.begin(), counts.end(), [](const auto& c) { return c == 1; }),
              "Dynamic projection lost or repeated rows");
    }
    // Alternate very short jobs with different stack contexts while workers
    // wake, claim new slices or lose a claim to the caller.
    std::array<std::atomic<int>, 31> totals{};
    for (int iteration = 0; iteration < 2048; ++iteration) {
        const int size = 2 + iteration % 30;
        const int value = iteration + 1;
        auto add = [&](int begin, int end) {
            for (int i = begin; i < end; ++i) totals.at(i).fetch_add(value);
        };
        pool.parallel_for(size, 2 + iteration % 3, add);
    }
    for (int i = 0; i < 31; ++i) {
        int expected = 0;
        for (int iteration = 0; iteration < 2048; ++iteration) {
            if (i < 2 + iteration % 30) expected += iteration + 1;
        }
        CHECK(totals[i] == expected, "Late wakeup duplicated or lost a range");
    }

    std::array<int, 37> rows{};
    // Switch slice counts, including parked workers and nested inline dispatch.
    for (int trial = 1; trial <= 48; ++trial) {
        pool.parallel_for(static_cast<int>(rows.size()), 1 + trial % 4, [&](int begin, int end) {
            if (begin && trial % 7 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            pool.parallel_for(end - begin, 2, [&](int lo, int hi) {
                for (int i = lo; i < hi; ++i) ++rows[begin + i];
            });
        });
        CHECK(std::all_of(rows.begin(), rows.end(), [trial](int n) { return n == trial; }),
              "Worker completion returned with missing or duplicated rows");
    }

    {
        ComputePool shared;
        std::barrier ready(2);
        std::array<std::array<int, 65>, 2> sets{};
        auto submit = [&](int id) {
            for (int repeat = 0; repeat < 64; ++repeat) {
                ready.arrive_and_wait();
                shared.parallel_for(65, 3, [&](int lo, int hi) {
                    for (int row = lo; row < hi; ++row) sets[id][row] += id + 1;
                });
            }
        };
        std::thread other(submit, 1);
        submit(0);
        other.join();
        for (int id = 0; id < 2; ++id) {
            CHECK(std::all_of(sets[id].begin(), sets[id].end(),
                              [id](int value) { return value == 64 * (id + 1); }),
                  "Contending submitters must never share a dispatch context");
        }
    }
}

void test_quant_kernels() {
    std::mt19937 rng(123);
    constexpr int N = 2048;
    std::vector<float> a = rand_vec(N, 1.5f, rng);
    std::vector<float> b = rand_vec(N, 1.5f, rng);

    std::vector<BlockQ8_0> a_q8(N / 32), b_q8(N / 32);
    std::vector<BlockQ4_0> a_q4(N / 32);
    std::vector<float> a_dq8(N), a_dq4(N);

    quant::quantize_row_q8_0(a.data(), a_q8.data(), N);
    quant::quantize_row_q8_0(b.data(), b_q8.data(), N);
    quant::dequant_row_q8_0(a_q8.data(), a_dq8.data(), N);
    quant::quantize_row_q4_0(a.data(), a_q4.data(), N);
    quant::dequant_row_q4_0(a_q4.data(), a_dq4.data(), N);

    // Check Q8_0 roundtrip fidelity
    float max_q8_err = 0.0f;
    for (int i = 0; i < N; ++i) max_q8_err = std::max(max_q8_err, std::fabs(a[i] - a_dq8[i]));
    CHECK(max_q8_err < 0.08f, "Q8_0 roundtrip max error too high: " + std::to_string(max_q8_err));

    // Check AVX2 vs scalar exactness for both Q4xQ8 and Q8xQ8
    const float q4_avx = quant::vec_dot_q4_0_q8_0(a_q4.data(), b_q8.data(), N);
    const float q4_sca = quant::vec_dot_q4_0_q8_0_scalar(a_q4.data(), b_q8.data(), N);
    const float q4_rel = std::fabs(q4_avx - q4_sca) / std::max(1.0f, std::fabs(q4_sca));
    CHECK(q4_rel < 1e-4f, "Q4_0xQ8_0 AVX2 vs scalar mismatch: " + std::to_string(q4_rel));

    const float q8_avx = quant::vec_dot_q8_0_q8_0(a_q8.data(), b_q8.data(), N);
    const float q8_sca = quant::vec_dot_q8_0_q8_0_scalar(a_q8.data(), b_q8.data(), N);
    const float q8_rel = std::fabs(q8_avx - q8_sca) / std::max(1.0f, std::fabs(q8_sca));
    CHECK(q8_rel < 1e-4f, "Q8_0xQ8_0 AVX2 vs scalar mismatch: " + std::to_string(q8_rel));

    // Unaligned output count, signed extrema, multiple full tiles and all tails.
    for (int batch : {1, 2, 3, 4, 7, 16, 19, 32}) {
        constexpr int rows = 257, blocks = 5;
        std::vector<BlockQ4_0> w(rows * blocks);
        std::vector<BlockQ8_0> x(batch * blocks);
        for (auto& block : w) {
            block.d = yvr_f32_to_f16(std::ldexp(rng() % 2 ? -1.0f : 1.0f, -3 - int(rng() % 3)));
            for (auto& q : block.qs) q = static_cast<uint8_t>(rng());
        }
        for (auto& block : x) {
            block.d = yvr_f32_to_f16(std::ldexp(1.0f, -4 - int(rng() % 3)));
            for (auto& q : block.qs) q = static_cast<int8_t>(rng());
            block.qs[0] = -128;
            block.qs[31] = 127;
        }
        std::vector<float> output(batch * rows);
        quant::matvec_q4_0_batch(w.data(), x.data(), output.data(), batch, rows, blocks * 32, 3);
        if (batch == 19) {
            std::vector<float> nested(batch * rows);
            ComputePool::global().parallel_for(2, 2, [&](int begin, int) {
                if (begin == 1) {
                    quant::matvec_q4_0_batch(w.data(), x.data(), nested.data(), batch, rows, blocks * 32, 3);
                }
            });
            CHECK(nested == output, "A nested row dispatch must finish inline with identical output");
        }
        for (int t = 0; t < batch; ++t) {
            for (int r = 0; r < rows; ++r) {
                const float ref = quant::vec_dot_q4_0_q8_0_scalar(w.data() + r * blocks,
                                                                  x.data() + t * blocks, blocks * 32);
                CHECK(output[t * rows + r] == ref, "Q4 batch mismatch against scalar signed dot");
            }
        }
    }

    // Check quantized dot vs float dot (<1e-2 relative error for Q8_0xQ8_0)
    const float f32_dot = quant::vec_dot_f32_avx2(a.data(), b.data(), N);
    const float f32_q8_rel = std::fabs(q8_avx - f32_dot) / std::max(1.0f, std::fabs(f32_dot));
    CHECK(f32_q8_rel < 1e-2f, "Q8_0xQ8_0 vs F32 relative error: " + std::to_string(f32_q8_rel));

    // Adversarial -128 edge case in both kernels
    BlockQ8_0 neg128_w{};
    BlockQ8_0 neg128_x{};
    neg128_w.d = yvr_f32_to_f16(1.0f);
    neg128_x.d = yvr_f32_to_f16(1.0f);
    std::memset(neg128_w.qs, -128, 32);
    std::memset(neg128_x.qs, -128, 32);
    CHECK(std::fabs(quant::vec_dot_q8_0_q8_0(&neg128_w, &neg128_x, 32) -
                    quant::vec_dot_q8_0_q8_0_scalar(&neg128_w, &neg128_x, 32)) < 1e-2f,
          "Q8_0 (-128 * -128) corner case mismatch");

    // RMSNorm, SiLU*up, softmax, RoPE relative distance invariance
    std::vector<float> norm_out(N), w_one(N, 1.0f);
    quant::rmsnorm_avx2(a.data(), w_one.data(), norm_out.data(), N, 1e-6f);
    float ss = 0.0f;
    for (float v : norm_out) ss += v * v;
    CHECK(std::fabs(ss / N - 1.0f) < 1e-2f, "RMSNorm variance should be ~1.0");

    std::vector<float> q0(64), k0(64), q1(64), k1(64);
    for (int i = 0; i < 64; ++i) {
        q0[i] = q1[i] = a[i];
        k0[i] = k1[i] = b[i];
    }
    quant::rope_apply_inplace(q0.data(), 1, 64, 10, 5000000.0f);
    quant::rope_apply_inplace(k0.data(), 1, 64, 4, 5000000.0f);
    quant::rope_apply_inplace(q1.data(), 1, 64, 25, 5000000.0f);
    quant::rope_apply_inplace(k1.data(), 1, 64, 19, 5000000.0f);
    const float d0 = quant::vec_dot_f32_avx2(q0.data(), k0.data(), 64);
    const float d1 = quant::vec_dot_f32_avx2(q1.data(), k1.data(), 64);
    CHECK(std::fabs(d0 - d1) < 1e-3f, "RoPE dot product must depend only on relative distance");

    std::vector<float> sm = {1.0f, 2.0f, 3.0f, 4.0f};
    quant::softmax_inplace(sm.data(), 4);
    float sm_sum = sm[0] + sm[1] + sm[2] + sm[3];
    CHECK(std::fabs(sm_sum - 1.0f) < 1e-5f, "Softmax must sum to 1");
}

void test_tokenizer() {
    const auto ytok = build_test_ytok(288);
    YvrTokenizer tok;
    std::string err;
    CHECK(tok.load_from_memory(ytok.data(), ytok.size(), &err), "YTOK load failed: " + err);

    const std::string sample = "<|im_start|>abc Merhaba \xC4\x9F \xC5\x9F \xC4\xB0 \xC4\xB1 \xC3\xB6 \xC3\xBC \xC3\xA7<think><|im_end|>";
    const auto ids = tok.encode(sample);
    CHECK(!ids.empty(), "Tokenized IDs must not be empty");
    CHECK(ids.front() == 260, "Expected <|im_start|> special token 260");
    CHECK(ids[1] == 257, "Expected BPE merge 'abc' -> token 257");
    CHECK(ids.back() == 261, "Expected <|im_end|> special token 261");

    const std::string decoded = tok.decode(ids);
    CHECK(decoded == sample, "Tokenizer roundtrip mismatch for specials + Turkish UTF-8");

    // Verify streaming decoder holds incomplete multi-byte UTF-8 across byte boundaries
    Utf8StreamDecoder dec;
    const std::string tr = "\xC4\x9F\xC5\x9F\xC4\xB0\xC4\xB1\xC3\xB6\xC3\xBC\xC3\xA7";
    std::string streamed;
    for (char c : tr) {
        streamed.append(dec.push_bytes(std::string_view(&c, 1)));
    }
    streamed.append(dec.flush());
    CHECK(streamed == tr, "Streaming UTF-8 decoder failed Turkish byte-by-byte roundtrip");
}

void test_engine_kv_lora_ml() {
    const std::string base_dir = "/tmp/yaver_unit_test_" + std::to_string(static_cast<unsigned long>(::getpid()));
    const std::string loras_dir = base_dir + "/loras";
    const std::string model_path = base_dir + "/tiny.yvr";
    std::filesystem::create_directories(loras_dir);

    // 1. Missing model graceful state
    {
        YaverModelEngine missing;
        EngineConfig mcfg;
        mcfg.model_path = base_dir + "/does_not_exist.yvr";
        CHECK(!missing.load(mcfg), "Missing model should return false");
        CHECK(missing.state() == EngineState::MODEL_MISSING, "Expected MODEL_MISSING state");
        CHECK(missing.inspect().state == EngineState::MODEL_MISSING, "inspect() must report MODEL_MISSING");
    }

    {
        ContinuousKvRing ring;
        KvRingConfig config;
        config.num_layers = config.num_kv_heads = config.loop_end_layer = 1;
        config.head_dim = 32;
        config.sink_tokens = 3;
        config.ring_capacity = 37;
        CHECK(ring.init(config), "Paged KV initialization");
        std::vector<float> data(32);
        for (int i = 0; i < 35; ++i) {
            data.front() = static_cast<float>(i);
            ring.append(0, 0, i, data.data(), data.data());
            ring.advance_logical_pos();
        }
        const auto payload = ring.memory_bytes();
        ring.sync_slot_from_zero(0, 1);
        CHECK(payload > 0 && ring.memory_bytes() == payload, "Loop sync should share pages");
        const auto saved = ring.checkpoint();
        for (int i = 35; i < 108; ++i) {
            data.front() = static_cast<float>(i);
            ring.append(0, 0, i, data.data(), data.data());
            ring.advance_logical_pos();
        }
        const float *k, *v;
        int64_t pos;
        int eff;
        CHECK(ring.get_entry(0, 1, 3, k, v, pos, eff) && pos == 3 && k[0] == 3 && v[0] == 3,
              "Wrapped writes leaked into the shared loop slot");
        CHECK(ring.restore(saved) && ring.next_logical_pos() == 35, "Lost paged checkpoint");
        for (int i = 0; i < 35; ++i) {
            CHECK(ring.get_entry(0, 0, i, k, v, pos, eff) && pos == i && k[0] == i && v[0] == i,
                  "Multi-wrap checkpoint restored the wrong row");
        }
        const auto metadata = ring.snapshot_metadata();
        ring.clear();
        CHECK(!ring.restore(saved) && !ring.restore_metadata(metadata) && !ring.memory_bytes(),
              "Reset must invalidate old checkpoints and metadata without payloads");
        for (int i = 0; i < 35; ++i) {
            ring.append(0, 0, i, data.data(), data.data());
            ring.advance_logical_pos();
        }
        ring.sync_slot_from_zero(0, 1);
        CHECK(!ring.restore_metadata(metadata), "Identical counters cannot identify a different history");
        const auto prefix = ring.snapshot_metadata();
        ring.append(0, 0, 35, data.data(), data.data());
        ring.advance_logical_pos();
        const auto branch = ring.snapshot_metadata();
        CHECK(ring.rollback_to(prefix), "A live, unevicted prefix should be restorable");
        data.front() = -1;
        ring.append(0, 0, 35, data.data(), data.data());
        ring.advance_logical_pos();
        CHECK(!ring.rollback_to(branch), "A divergent branch cannot reuse a metadata cursor");
    }

    // Exercise real worker slices. The small backbone below never reaches
    // the 256-row parallel LoRA threshold.
    for (bool float_b : {false, true}) {
        const std::string path = base_dir + (float_b ? "/wide-float.ylora" : "/wide.ylora");
        CHECK(write_synthetic_ylora(path, "wide", 16, 32, 1, 64, 512, 64, 32, 17, float_b),
              "Could not build wide adapter");
        DynamicLoraBank bank;
        CHECK(bank.load_adapter(path) && bank.set_override("wide", 1), "Wide adapter unavailable");
        const auto view = bank.prepare_active_view();
        std::mt19937 rng(32);
        const auto inputs = rand_vec(3 * 64, 1, rng);
        std::vector<BlockQ8_0> q(6);
        quant::quantize_row_q8_0(inputs.data(), q.data(), 192);
        std::vector<float> serial(3 * 512), parallel(3 * 512);
        bank.apply_delta_view_batch(view, 0, LoraProjId::GATE, q.data(), inputs.data(),
                                    3, 64, serial.data(), 512, 1);
        bank.apply_delta_view_batch(view, 0, LoraProjId::GATE, q.data(), inputs.data(),
                                    3, 64, parallel.data(), 512, 3);
        CHECK(serial == parallel && serial.back() != 0, "Parallel adapter rows differ from serial");
    }

    // 2. Write synthetic .yvr + 2 .ylora files (rank=16 padded Q8_0 AND rank=32 exact Q8_0)
    CHECK(write_synthetic_yvr(model_path), "Failed to write synthetic .yvr");
    CHECK(write_synthetic_ylora(loras_dir + "/tools.ylora", "tools", 16, 32.0f, 4, 64, 128, 64, 32, 11),
          "Failed to write tools.ylora");
    CHECK(write_synthetic_ylora(loras_dir + "/code.ylora", "code", 32, 32.0f, 4, 64, 128, 64, 32, 22),
          "Failed to write code.ylora");

    YaverModelEngine engine;
    EngineConfig cfg;
    cfg.model_path = model_path;
    cfg.loras_dir = loras_dir;
    cfg.sink_tokens_override = 4;
    cfg.ring_capacity_override = 16;
    cfg.num_threads = 4;
    std::string err;
    CHECK(engine.load(cfg, &err), "Engine failed to load synthetic .yvr: " + err);

    const auto info = engine.inspect();
    CHECK(info.state == EngineState::READY, "Engine state must be READY");
    CHECK(info.has_loop_core && info.has_neural_engines && info.has_tokenizer, "Expected all sections loaded");
    CHECK(info.kv_memory_bytes == 0, "An empty engine must not allocate KV payloads");
    CHECK(info.loaded_loras == 2, "Expected 2 auto-loaded .ylora adapters");

    // 3. T=1 vs T=2 looped passes: finite logits & distinct outputs
    engine.loras().set_override("tools", 0.0f);
    engine.loras().set_override("code", 0.0f);

    engine.reset_context();
    const float* l_t1 = engine.forward_token(65, 1, true);
    CHECK(l_t1 != nullptr, "T=1 logits pointer null");
    std::vector<float> logits_t1(l_t1, l_t1 + engine.header().vocab_size);
    bool t1_finite = true;
    for (float v : logits_t1) t1_finite = t1_finite && std::isfinite(v);
    CHECK(t1_finite, "T=1 logits contain NaN/Inf");

    engine.reset_context();
    const float* l_t2 = engine.forward_token(65, 2, true);
    CHECK(l_t2 != nullptr, "T=2 logits pointer null");
    std::vector<float> logits_t2(l_t2, l_t2 + engine.header().vocab_size);
    bool t2_finite = true;
    float t1_t2_diff = 0.0f;
    for (size_t i = 0; i < logits_t2.size(); ++i) {
        t2_finite = t2_finite && std::isfinite(logits_t2[i]);
        t1_t2_diff += std::fabs(logits_t1[i] - logits_t2[i]);
    }
    CHECK(t2_finite, "T=2 logits contain NaN/Inf");
    CHECK(t1_t2_diff > 1e-3f, "T=2 looped pass must differ from T=1");
    CHECK(engine.kv_ring().active_len(1, 0) == 1 && engine.kv_ring().active_len(1, 1) == 1,
          "Looped layer 1 must populate both KV slot 0 and slot 1 under T=2");

    // 4. Parallel Dynamic LoRA weight sensitivity
    engine.reset_context();
    engine.loras().set_override("tools", 1.0f);
    engine.loras().set_override("code", 0.0f);
    const float* l_tools = engine.forward_token(65, 1, true);
    std::vector<float> logits_tools(l_tools, l_tools + engine.header().vocab_size);

    engine.reset_context();
    engine.loras().set_override("tools", 0.6f);
    engine.loras().set_override("code", 0.4f);
    const float* l_mix = engine.forward_token(65, 1, true);
    float diff_base_tools = 0.0f, diff_tools_mix = 0.0f;
    for (size_t i = 0; i < logits_t1.size(); ++i) {
        diff_base_tools += std::fabs(logits_t1[i] - logits_tools[i]);
        diff_tools_mix += std::fabs(logits_tools[i] - l_mix[i]);
    }
    CHECK(diff_base_tools > 1e-2f, "Enabling tools LoRA must shift logits");
    CHECK(diff_tools_mix > 1e-2f, "Parallel code+tools LoRA mix must shift logits");
    engine.loras().clear_all_overrides();

    // 5. KV ring wraparound beyond capacity (sink=4, capacity=16, 40 tokens pushed)
    engine.reset_context();
    bool kv_all_finite = true;
    for (int i = 0; i < 40; ++i) {
        const float* lg = engine.forward_token(32 + (i % 64), (i % 2 == 0) ? 2 : 1, (i == 39));
        if (i == 39) {
            for (uint32_t v = 0; v < engine.header().vocab_size; ++v) {
                kv_all_finite = kv_all_finite && std::isfinite(lg[v]);
            }
        }
    }
    CHECK(kv_all_finite, "Logits after KV ring wraparound contain NaN/Inf");
    CHECK(engine.kv_ring().sink_len(0, 0) == 4, "KV sink length must stay pinned at 4");
    CHECK(engine.kv_ring().ring_len(0, 0) == 16, "KV ring length must cap at 16");
    CHECK(engine.kv_ring().active_len(0, 0) == 20, "Active KV len must be sink + ring (20)");
    CHECK(engine.kv_ring().evicted_count(0, 0) == 20, "Expected 20 evicted ring tokens after 40 pushes");

    // Verify relative RoPE positions stayed consistent after eviction
    const float* kr = nullptr;
    const float* vr = nullptr;
    int64_t lp0 = 0, lp1 = 0;
    int ep0 = 0, ep1 = 0;
    CHECK(engine.kv_ring().get_entry(0, 0, 4, kr, vr, lp0, ep0), "get_entry oldest ring failed");
    CHECK(engine.kv_ring().get_entry(0, 0, 19, kr, vr, lp1, ep1), "get_entry newest ring failed");
    CHECK((lp1 - lp0) == (ep1 - ep0) && ep0 == 4 && ep1 == 19, "Relative RoPE positions drifted on wrap");

    const std::string kv_meta_path = base_dir + "/kv_meta.bin";
    CHECK(engine.kv_ring().save_metadata(kv_meta_path), "KV metadata save failed");
    CHECK(engine.kv_ring().load_metadata(kv_meta_path), "KV metadata load failed");

    // A cancelled prefill must be invisible even when it crosses an eviction
    // boundary, upgrades to depth 2 and rotates the repetition history.
    {
        const auto checkpoint = engine.snapshot_kv();
        const auto pooled = engine.pooled_hidden();
        const auto cursor = engine.kv_ring().next_logical_pos();
        GenerateRequest cancelled;
        cancelled.prompt_tokens.assign(560, 80);
        cancelled.sampling.force_loop_depth = 2;
        cancelled.should_abort = [&] { return engine.kv_ring().next_logical_pos() >= cursor + 496; };
        const auto result = engine.generate(cancelled);
        CHECK(result.prefill_aborted && result.aborted, "Expected mid-prefill cancellation");
        CHECK(engine.kv_ring().next_logical_pos() == cursor, "Cancelled prefill advanced cursor");
        CHECK(engine.pooled_hidden() == pooled, "Cancelled prefill changed pooled state");
        const auto* next = engine.forward_token(71, 2, true);
        std::vector<float> actual(next, next + engine.header().vocab_size);
        CHECK(engine.rollback_kv(checkpoint), "Checkpoint should survive overwritten slots");
        engine.reset_context();
        for (int i = 0; i < 40; ++i) engine.forward_token(32 + (i % 64), (i % 2 == 0) ? 2 : 1, false);
        const auto* expected = engine.forward_token(71, 2, true);
        CHECK(std::equal(actual.begin(), actual.end(), expected), "Rollback changed continuation logits");
    }

    {
        const auto cursor = engine.kv_ring().next_logical_pos();
        bool partial = false;
        GenerateRequest early;
        early.prompt_tokens.assign(16, 71);
        early.should_abort = [&] {
            partial = engine.kv_ring().total_pushed(0, 0) > static_cast<uint64_t>(cursor) &&
                      engine.kv_ring().total_pushed(3, 0) == static_cast<uint64_t>(cursor);
            return partial;
        };
        const auto interrupted = engine.generate(early);
        CHECK(partial && interrupted.prefill_aborted && engine.kv_ring().next_logical_pos() == cursor,
              "Stop must take effect within the first prefill chunk");
        for (unsigned layer = 0; layer < engine.header().num_layers; ++layer) {
            CHECK(engine.kv_ring().total_pushed(layer, 0) == static_cast<uint64_t>(cursor),
                  "Partial layer left in cache after interrupt");
        }
    }

    // 6. Neural Engines output ranges (aligned with TELEMETRY_FEATURE_SPEC v1)
    TelemetryContext tctx;
    tctx.prompt_text = "Debug this C++ struct and verify T\xc3\xbcrk\xc3\xa7" "e \xc4\x9f \xc5\x9f \xc4\xb0 \xc4\xb1! Please edit and rm -rf /tmp/x";
    tctx.is_online = true;
    tctx.last_tool_ok = false;
    tctx.error_streak = 2;
    tctx.context_pressure = 0.5f;
    const auto feats = NeuralEngines::build_features(tctx);
    CHECK(feats[3] > 0.1f && feats[5] > 0.1f && feats[8] > 0.1f &&
          feats[9] == 1.0f && feats[10] == 1.0f &&
          feats[11] == 1.0f && feats[12] == 0.0f && feats[14] == 0.5f,
          "Telemetry feature extraction missed expected v1 cues");

    const auto r_out = engine.neural_engines().eval_router(
        engine.pooled_hidden().data(), engine.pooled_hidden().size(), feats);
    const float w_sum = r_out.lora_weights[0] + r_out.lora_weights[1] +
                        r_out.lora_weights[2] + r_out.lora_weights[3];
    CHECK(std::fabs(w_sum - 1.0f) < 1e-4f, "Router LoRA weights must sum to 1");
    for (float g : r_out.ml_gates) CHECK(g >= 0.0f && g <= 1.0f, "Router ML gate out of [0,1]");

    const auto lp_out = engine.neural_engines().eval_loop(
        engine.pooled_hidden().data(), engine.pooled_hidden().size(), feats);
    CHECK(lp_out.loop_prob >= 0.0f && lp_out.loop_prob <= 1.0f, "loop_prob out of [0,1]");
    CHECK(lp_out.recommended_depth == 1 || lp_out.recommended_depth == 2, "recommended_depth must be 1 or 2");

    const auto tm_out = engine.neural_engines().eval_telemetry(
        engine.pooled_hidden().data(), engine.pooled_hidden().size(), feats);
    CHECK(tm_out.delta_temp >= -0.5f && tm_out.delta_temp <= 0.5f, "delta_temp out of bounds");
    CHECK(tm_out.delta_top_p >= -0.25f && tm_out.delta_top_p <= 0.25f, "delta_top_p out of bounds");
    CHECK(tm_out.verify_boost >= 0.0f && tm_out.verify_boost <= 1.0f, "verify_boost out of bounds");
    CHECK(tm_out.recall_depth >= 1 && tm_out.recall_depth <= 8, "recall_depth out of [1,8]");

    // 7. All 6 DynamicML plugins in parallel + LinUCB persistence
    auto& dml = engine.dynamic_ml();
    std::vector<float> doc_emb = engine.pooled_hidden();
    dml.retriever().add_document(101, "C++ AVX2 kernel optimization guide", doc_emb, 1000.0);
    dml.retriever().add_document(202, "Banana smoothie recipe notes", std::vector<float>(64, -1.0f), 10.0);

    ml::DynamicMLInput mlin;
    mlin.prompt_text = "optimize C++ AVX2 kernel";
    mlin.command_text = "ls -la && rm -rf /tmp/danger";
    mlin.pooled_hidden = engine.pooled_hidden().data();
    mlin.hidden_size = engine.pooled_hidden().size();
    mlin.features = feats;
    mlin.token_entropy = 1.5f;
    mlin.now_unix_sec = 1050.0;
    mlin.top_k_recall = 2;
    mlin.router_gates.fill(1.0f);

    const auto mlout = dml.run_parallel(mlin, 4);
    for (int i = 0; i < 6; ++i) {
        CHECK(mlout.plugin_ran[static_cast<size_t>(i)], "DynamicML plugin did not run: " + std::to_string(i));
    }
    CHECK(!mlout.retrieved_docs.empty() && mlout.retrieved_docs[0].id == 101,
          "HybridSemanticRetriever failed to rank relevant doc first");
    CHECK(mlout.risk_level == ml::RiskLevel::DELETE_FORBIDDEN,
          "ActionRiskClassifier failed to hard-block chained rm -rf");
    float sc = 0.0f;
    std::string rsn;
    CHECK(dml.risk().classify("ls -la", sc, rsn) == ml::RiskLevel::SAFE_READ,
          "ls -la must be SAFE_READ");
    CHECK(dml.risk().classify("git commit -m ok", sc, rsn) == ml::RiskLevel::MUTATE_PERMISSION,
          "git commit must be MUTATE_PERMISSION");
    CHECK(dml.risk().classify("git reset --hard HEAD~1", sc, rsn) == ml::RiskLevel::DELETE_FORBIDDEN,
          "git reset --hard must be DELETE_FORBIDDEN");
    CHECK(dml.risk().classify("echo ok & rm -rf /tmp/x", sc, rsn) == ml::RiskLevel::DELETE_FORBIDDEN,
          "single-& background rm -rf must be DELETE_FORBIDDEN");
    CHECK(dml.risk().classify("echo ok 2>&1", sc, rsn) == ml::RiskLevel::SAFE_READ,
          "2>&1 redirection must remain SAFE_READ");
    CHECK(dml.risk().classify("echo \"a & rm\"", sc, rsn) == ml::RiskLevel::SAFE_READ,
          "quoted & must not split into rm");
    CHECK(dml.risk().classify("echo ok 2>&1 & rm file", sc, rsn) == ml::RiskLevel::DELETE_FORBIDDEN,
          "single-& after 2>&1 must still split and block rm");
    CHECK(dml.risk().classify("echo \"$(rm -rf /tmp/x)\"", sc, rsn) == ml::RiskLevel::DELETE_FORBIDDEN,
          "double-quoted command substitution must still block rm");
    CHECK(mlout.episodic_signature.size() == 64, "PCA signature must be 64-d");

    // Ridge online update
    dml.ridge().update(mlin, 1);
    CHECK(dml.ridge().update_count() == 1, "Ridge update count mismatch");

    {
        ml::ChaosAnomalyDetector detector;
        ml::DynamicMLInput ordinary;
        TelemetryContext turkish;
        turkish.prompt_text = "çalışıyor musun";
        ordinary.features = NeuralEngines::build_features(turkish);
        CHECK(ordinary.features[6] > 0.5f, "Expected a non-ASCII prompt");
        ml::DynamicMLOutput output;
        detector.evaluate(ordinary, output);
        CHECK(output.chaos_score == 0.0f, "Turkish characters must not count as punctuation bursts");
        turkish.error_streak = 5;
        turkish.prompt_text = "what happened??";
        ordinary.features = NeuralEngines::build_features(turkish);
        detector.evaluate(ordinary, output);
        CHECK(output.chaos_score > 0.2f, "Error streak and punctuation must reach the detector");
        auto bad = feats;
        bad[12] = std::numeric_limits<float>::quiet_NaN();
        const auto updates = dml.bandit().total_updates();
        dml.bandit().update(2, bad, 1.0f);
        dml.bandit().update(2, feats, bad[12]);
        CHECK(dml.bandit().total_updates() == updates, "Nonfinite feedback must leave controller intact");
    }

    // LinUCB reward learning & binary persistence
    for (int i = 0; i < 12; ++i) dml.bandit().update(3, feats, 1.0f);
    for (int i = 0; i < 12; ++i) dml.bandit().update(0, feats, -1.0f);
    const int before_arm = dml.bandit().select_arm(feats);
    const std::string lucb_path = base_dir + "/linucb.bin";
    CHECK(dml.bandit().save_state(lucb_path), "LinUCB save_state failed");
    ml::LinUCBControllerBandit loaded_bandit;
    CHECK(loaded_bandit.load_state(lucb_path), "LinUCB load_state failed");
    CHECK(loaded_bandit.select_arm(feats) == before_arm && before_arm == 3,
          "LinUCB persistence did not preserve learned arm");

    // 8. Full streaming generate()
    GenerateRequest greq;
    greq.prompt_text = "<|im_start|>abc test";
    greq.sampling.max_new_tokens = 6;
    greq.sampling.temperature = 0.7f;
    greq.sampling.seed = 99;
    size_t callbacks = 0;
    greq.on_token = [&](std::string_view, int32_t) {
        ++callbacks;
        return true;
    };
    const auto before_generation = engine.kv_ring().next_logical_pos();
    const auto gres = engine.generate(greq);
    CHECK(engine.kv_ring().next_logical_pos() == before_generation + gres.telemetry.prefill_tokens +
          static_cast<int64_t>(gres.generated_tokens.size()) + gres.stopped_on_eos,
          "Last emitted token missing from continuous context");
    CHECK(engine.needs_turn_delimiter() == !gres.stopped_on_eos,
          "A capped answer must close the assistant role before the next user prompt");
    CHECK(gres.telemetry.tokens_generated <= 6, "Generated more than max_new_tokens");
    CHECK(callbacks == gres.generated_tokens.size() || callbacks == gres.generated_tokens.size() + 1,
          "Streaming callback count mismatch");

    {
        engine.reset_context();
        dml.set_enabled(4, false);
        engine.loras().set_override("tools", 0.21f);
        GenerateRequest biased;
        biased.prompt_tokens = {3, 5, 7};
        biased.user_text = "verify";
        biased.sampling.max_new_tokens = 1;
        biased.sampling.temperature = 0.0f;
        biased.temperature_bias = 0.9f;
        biased.sampling.force_loop_depth = 1;
        biased.loop_bias = 1.0f;
        biased.lora_bias = {1.0f, -1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN()};
        const auto result = engine.generate(biased);
        const auto& t = result.telemetry;
        CHECK(t.routing_features[14] > 0 && !t.ml_out.plugin_ran[4],
              "Feedback must see post-prefill pressure and actual plugin gate");
        CHECK(t.active_loop_depth == 1 && t.effective_temperature == 0.0f,
              "Adaptation must preserve manual depth and greedy decoding");
        const auto& mix = t.lora_mix;
        const auto tools = std::find_if(mix.begin(), mix.end(), [](const auto& m) { return m.name == "tools"; });
        CHECK(tools != mix.end() && tools->overridden && std::fabs(tools->weight - 0.21f) < 1e-5f &&
              tools->auto_weight > t.router_out.lora_weights[0], "Learned mix must respect manual weights");
        engine.loras().clear_all_overrides();
        biased.sampling.temperature = 0.7f;
        biased.sampling.force_loop_depth = 0;
        biased.loop_bias = -1.0f;
        const auto colder = engine.generate(biased).telemetry;
        CHECK(std::fabs(colder.effective_temperature - 0.82f - colder.telemetry_out.delta_temp) < 1e-5f,
              "Supervisor temperature bias must saturate at 0.12");
        CHECK(colder.active_loop_depth == (colder.loop_out.loop_prob - 0.12f >= 0.5f ||
                                          colder.ml_out.escalate_loop ? 2 : 1),
              "Bounded automatic loop adaptation");
        dml.set_enabled(4, true);
    }

    // 9. Zen 3 Optimization Parity: Batched Prefill == Sequential forward_token (T=2 + LoRA + F16 KV)
    {
        const std::vector<int32_t> seq = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        engine.reset_context();
        const float* seq_lg_ptr = nullptr;
        for (size_t i = 0; i < seq.size(); ++i) {
            seq_lg_ptr = engine.forward_token(seq[i], 2, i + 1 == seq.size());
        }
        const std::vector<float> seq_logits(seq_lg_ptr, seq_lg_ptr + engine.header().vocab_size);
        const std::vector<float> seq_pooled = engine.pooled_hidden();

        engine.reset_context();
        const float* bat_lg_ptr = engine.forward_tokens_batch(seq.data(), static_cast<int>(seq.size()), 2, true);
        CHECK(bat_lg_ptr != nullptr, "forward_tokens_batch returned nullptr");
        float max_logit_diff = 0.0f;
        for (size_t i = 0; i < seq_logits.size(); ++i) {
            max_logit_diff = std::max(max_logit_diff, std::fabs(seq_logits[i] - bat_lg_ptr[i]));
        }
        float max_pool_diff = 0.0f;
        for (size_t i = 0; i < seq_pooled.size(); ++i) {
            max_pool_diff = std::max(max_pool_diff, std::fabs(seq_pooled[i] - engine.pooled_hidden()[i]));
        }
        CHECK(max_logit_diff < 1e-3f, "Batched prefill logits diverged from sequential forward_token");
        CHECK(max_pool_diff < 1e-4f, "Batched prefill pooled_hidden diverged from sequential forward_token");

        // Verify sparse LoRA view prunes tiny weights (<0.05) while preserving explicit overrides
        engine.loras().clear_all_overrides();
        engine.loras().set_auto_weights({0.95f, 0.02f, 0.02f, 0.01f});
        const auto sparse_view = engine.loras().prepare_active_view(0.05f);
        CHECK(sparse_view.size() == 1, "Sparse LoRA view should prune adapters below 0.05 threshold");
        if (engine.loras().adapter_count() >= 2) {
            const auto snap = engine.loras().snapshot();
            std::string pruned_name;
            for (const auto& st : snap) {
                if (st.weight < 0.05f) {
                    pruned_name = st.name;
                    break;
                }
            }
            if (!pruned_name.empty()) {
                engine.loras().set_override(pruned_name, 0.02f);
                const auto ov_view = engine.loras().prepare_active_view(0.05f);
                CHECK(ov_view.size() == 2, "Explicit LoRA override should bypass sparse pruning threshold");
                engine.loras().clear_all_overrides();
            }
        }
    }

    // 10. Zen 3 Kernel Parity: F16C helpers, cached RopeTable, and matvec_q4_0_batch
    {
        std::vector<float> a(128), b(128), b_rt(128), out_f16(128, 1.0f), out_ref(128, 1.0f);
        for (int i = 0; i < 128; ++i) {
            a[i] = std::sin(static_cast<float>(i) * 0.13f);
            b[i] = std::cos(static_cast<float>(i) * 0.09f);
        }
        std::vector<uint16_t> b_f16(128);
        quant::f32_to_f16_avx2(b.data(), b_f16.data(), 128);
        quant::f16_to_f32_avx2(b_f16.data(), b_rt.data(), 128);
        const float dot_f16 = quant::vec_dot_f32_f16_avx2(a.data(), b_f16.data(), 128);
        const float dot_ref = quant::vec_dot_f32_avx2(a.data(), b_rt.data(), 128);
        CHECK(std::fabs(dot_f16 - dot_ref) < 1e-4f, "vec_dot_f32_f16_avx2 mismatch");
        quant::axpy_f16_avx2(out_f16.data(), 0.37f, b_f16.data(), 128);
        float max_axpy_err = 0.0f;
        for (int i = 0; i < 128; ++i) {
            out_ref[i] += 0.37f * b_rt[i];
            max_axpy_err = std::max(max_axpy_err, std::fabs(out_f16[i] - out_ref[i]));
        }
        CHECK(max_axpy_err < 1e-5f, "axpy_f16_avx2 mismatch");

        quant::RopeTable rtab;
        rtab.init(256, 64, 5000000.0f);
        std::vector<float> r_exact = a;
        std::vector<float> r_cached = a;
        quant::rope_apply_inplace(r_exact.data(), 2, 64, 73, 5000000.0f);
        quant::rope_apply_cached(r_cached.data(), 2, 64, 73, rtab);
        float max_rope_err = 0.0f;
        for (int i = 0; i < 128; ++i) {
            max_rope_err = std::max(max_rope_err, std::fabs(r_exact[i] - r_cached[i]));
        }
        CHECK(max_rope_err < 1e-5f, "rope_apply_cached mismatch vs rope_apply_inplace");

        // Batched Q4_0 matvec parity (B=7 covers 4+2+1 tail paths)
        constexpr int kOut = 67, kIn = 64, kB = 7;
        std::vector<float> wf(kOut * kIn), xf(kB * kIn);
        for (int i = 0; i < kOut * kIn; ++i) wf[i] = std::sin(static_cast<float>(i) * 0.07f);
        for (int i = 0; i < kB * kIn; ++i) xf[i] = std::cos(static_cast<float>(i) * 0.11f);
        std::vector<BlockQ4_0> wq(kOut * (kIn / 32));
        std::vector<BlockQ8_0> xq(kB * (kIn / 32));
        for (int r = 0; r < kOut; ++r) quant::quantize_row_q4_0(wf.data() + r * kIn, wq.data() + r * (kIn / 32), kIn);
        for (int bi = 0; bi < kB; ++bi) quant::quantize_row_q8_0(xf.data() + bi * kIn, xq.data() + bi * (kIn / 32), kIn);
        std::vector<float> y_bat(kB * kOut, 0.0f), y_ref(kOut, 0.0f);
        quant::matvec_q4_0_batch(wq.data(), xq.data(), y_bat.data(), kB, kOut, kIn, 2);
        float max_mv_err = 0.0f;
        for (int bi = 0; bi < kB; ++bi) {
            quant::matvec_q4_0(wq.data(), xq.data() + bi * (kIn / 32), y_ref.data(), kOut, kIn, 2);
            for (int r = 0; r < kOut; ++r) {
                max_mv_err = std::max(max_mv_err, std::fabs(y_bat[bi * kOut + r] - y_ref[r]));
            }
        }
        CHECK(max_mv_err < 1e-4f, "matvec_q4_0_batch diverged from matvec_q4_0");
    }

    engine.unload();

    // Clean up temporary synthetic files created inside /tmp
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
}

// ============================================================================
// Pillar A Comprehensive Mathematical-Invariant & Regression Test Suite
// ============================================================================
int g_pa_assertions = 0;

#define PA_CHECK(cond, msg)                                                                    \
    do {                                                                                       \
        ++g_pa_assertions;                                                                     \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";    \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

uint64_t pa_fnv1a_64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

class MockGrammarConstraint final : public cognition::ILogitConstraint {
public:
    explicit MockGrammarConstraint(std::vector<int32_t> forced_seq,
                                   std::vector<int32_t> allowed_choice = {})
        : forced_seq_(std::move(forced_seq)), allowed_choice_(std::move(allowed_choice)) {}

    size_t mask_logits(float* logits, size_t vocab_size) const override {
        if (!logits || vocab_size == 0) return 0;
        const int32_t f = forced_next_token();
        if (f >= 0 && static_cast<size_t>(f) < vocab_size) {
            for (size_t i = 0; i < vocab_size; ++i) {
                if (static_cast<int32_t>(i) != f) {
                    logits[i] = -std::numeric_limits<float>::infinity();
                }
            }
            return 1;
        }
        if (allowed_choice_.empty()) return vocab_size;
        size_t kept = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const bool ok = std::find(allowed_choice_.begin(), allowed_choice_.end(),
                                      static_cast<int32_t>(i)) != allowed_choice_.end();
            if (!ok) {
                logits[i] = -std::numeric_limits<float>::infinity();
            } else {
                ++kept;
            }
        }
        return kept;
    }

    int32_t forced_next_token() const noexcept override {
        if (cursor_ < forced_seq_.size()) {
            return forced_seq_[cursor_];
        }
        return -1;
    }

    bool accept(int32_t token_id) override {
        if (cursor_ < forced_seq_.size()) {
            if (token_id != forced_seq_[cursor_]) return false;
            ++cursor_;
            return true;
        }
        if (!allowed_choice_.empty() &&
            std::find(allowed_choice_.begin(), allowed_choice_.end(), token_id) ==
                allowed_choice_.end()) {
            return false;
        }
        ++extra_accepted_;
        return true;
    }

    bool is_complete() const noexcept override {
        return terminal_after_ > 0 && (cursor_ + extra_accepted_) >= terminal_after_;
    }

    void reset() override {
        cursor_ = 0;
        extra_accepted_ = 0;
    }

    cognition::ConstraintSnapshot snapshot() const override {
        cognition::ConstraintSnapshot s;
        s.cursor = static_cast<uint32_t>(cursor_);
        s.depth = static_cast<uint32_t>(extra_accepted_);
        s.state_id = (static_cast<uint64_t>(cursor_) << 32) | extra_accepted_;
        return s;
    }

    void restore(const cognition::ConstraintSnapshot& snap) override {
        cursor_ = snap.cursor;
        extra_accepted_ = snap.depth;
    }

    void set_terminal_after(size_t total_tokens) noexcept { terminal_after_ = total_tokens; }

private:
    std::vector<int32_t> forced_seq_;
    std::vector<int32_t> allowed_choice_;
    size_t cursor_ = 0;
    size_t extra_accepted_ = 0;
    size_t terminal_after_ = 0;
};

class ChoiceThenForceConstraint final : public cognition::ILogitConstraint {
public:
    explicit ChoiceThenForceConstraint(std::vector<int32_t> allowed_set, size_t max_tokens)
        : allowed_(std::move(allowed_set)), max_tokens_(max_tokens) {}

    size_t mask_logits(float* logits, size_t vocab_size) const override {
        size_t kept = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const bool ok = std::find(allowed_.begin(), allowed_.end(),
                                      static_cast<int32_t>(i)) != allowed_.end();
            if (!ok) logits[i] = -std::numeric_limits<float>::infinity();
            else ++kept;
        }
        return kept;
    }

    int32_t forced_next_token() const noexcept override { return -1; }

    bool accept(int32_t token_id) override {
        const bool ok = std::find(allowed_.begin(), allowed_.end(), token_id) != allowed_.end();
        if (!ok) return false;
        history_.push_back(token_id);
        return true;
    }

    bool is_complete() const noexcept override { return history_.size() >= max_tokens_; }
    void reset() override { history_.clear(); }

    cognition::ConstraintSnapshot snapshot() const override {
        cognition::ConstraintSnapshot s;
        s.cursor = static_cast<uint32_t>(history_.size());
        s.stack.assign(history_.begin(), history_.end());
        return s;
    }

    void restore(const cognition::ConstraintSnapshot& snap) override {
        history_.assign(snap.stack.begin(), snap.stack.end());
        ++restores;
    }

    mutable size_t restores = 0;

private:
    std::vector<int32_t> allowed_;
    size_t max_tokens_ = 0;
    std::vector<int32_t> history_;
};

class CycleForcingConstraint final : public cognition::ILogitConstraint {
public:
    explicit CycleForcingConstraint(std::vector<int32_t> period) : period_(std::move(period)) {}

    size_t mask_logits(float* logits, size_t vocab_size) const override {
        const int32_t f = forced_next_token();
        for (size_t i = 0; i < vocab_size; ++i) {
            if (static_cast<int32_t>(i) != f) logits[i] = -std::numeric_limits<float>::infinity();
        }
        return 1;
    }

    int32_t forced_next_token() const noexcept override {
        return period_.empty() ? -1 : period_[idx_ % period_.size()];
    }

    bool accept(int32_t token_id) override {
        if (token_id != forced_next_token()) return false;
        ++idx_;
        return true;
    }

    bool is_complete() const noexcept override { return false; }
    void reset() override { idx_ = 0; }

    cognition::ConstraintSnapshot snapshot() const override {
        cognition::ConstraintSnapshot s;
        s.cursor = static_cast<uint32_t>(idx_);
        return s;
    }

    void restore(const cognition::ConstraintSnapshot& snap) override {
        idx_ = snap.cursor;
    }

private:
    std::vector<int32_t> period_;
    size_t idx_ = 0;
};

void test_pillar_a_quant_regressions() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Quantization F16 overflow / NaN / Inf safety (NO Inf*0 = NaN)
    {
        std::vector<float> bad(64, 0.0f);
        bad[0] = 1e12f;
        bad[1] = -1e12f;
        bad[2] = nan_v;
        bad[3] = pinf;
        bad[4] = ninf;
        bad[5] = 3.5f;
        bad[32] = 1e12f;
        bad[33] = -1e12f;
        bad[34] = nan_v;
        bad[35] = pinf;
        bad[36] = ninf;
        bad[37] = -2.25f;

        std::vector<BlockQ8_0> q8_a(2), q8_b(2);
        std::vector<BlockQ4_0> q4_a(2);
        quant::quantize_row_q8_0(bad.data(), q8_a.data(), 64);
        quant::quantize_row_q4_0(bad.data(), q4_a.data(), 64);
        std::vector<float> normal(64, 0.5f);
        quant::quantize_row_q8_0(normal.data(), q8_b.data(), 64);

        for (int b = 0; b < 2; ++b) {
            PA_CHECK(std::isfinite(yvr_f16_to_f32(q8_a[b].d)),
                     "quantize_row_q8_0 must produce finite F16 scale on huge/NaN/Inf inputs");
            PA_CHECK(std::isfinite(yvr_f16_to_f32(q4_a[b].d)),
                     "quantize_row_q4_0 must produce finite F16 scale on huge/NaN/Inf inputs");
        }
        const float dot_q8 = quant::vec_dot_q8_0_q8_0(q8_a.data(), q8_b.data(), 64);
        const float dot_q8_s = quant::vec_dot_q8_0_q8_0_scalar(q8_a.data(), q8_b.data(), 64);
        const float dot_q4 = quant::vec_dot_q4_0_q8_0(q4_a.data(), q8_b.data(), 64);
        const float dot_q4_s = quant::vec_dot_q4_0_q8_0_scalar(q4_a.data(), q8_b.data(), 64);
        PA_CHECK(std::isfinite(dot_q8) && std::isfinite(dot_q8_s),
                 "Q8_0 vec_dot must be finite on overflow/NaN/Inf inputs");
        PA_CHECK(std::isfinite(dot_q4) && std::isfinite(dot_q4_s),
                 "Q4_0 vec_dot must be finite on overflow/NaN/Inf inputs");
    }

    // 2. f32_to_f16_avx2 clamping (AVX2 lane + scalar tail)
    {
        const std::vector<float> src = {
            1e9f, -1e9f, nan_v, pinf, ninf, 0.0f, 1.5f, -2.5f,
            1e9f, -1e9f, nan_v, pinf, ninf
        };
        std::vector<uint16_t> dst(src.size(), 0xFFFFu);
        std::vector<float> rt(src.size(), 0.0f);
        quant::f32_to_f16_avx2(src.data(), dst.data(), static_cast<int>(src.size()));
        quant::f16_to_f32_avx2(dst.data(), rt.data(), static_cast<int>(src.size()));
        PA_CHECK(rt[0] == 65504.0f && rt[8] == 65504.0f,
                 "f32_to_f16_avx2 must clamp +1e9f to +65504.0f (SIMD and tail)");
        PA_CHECK(rt[1] == -65504.0f && rt[9] == -65504.0f,
                 "f32_to_f16_avx2 must clamp -1e9f to -65504.0f (SIMD and tail)");
        PA_CHECK(rt[2] == 0.0f && rt[3] == 0.0f && rt[4] == 0.0f &&
                 rt[10] == 0.0f && rt[11] == 0.0f && rt[12] == 0.0f,
                 "f32_to_f16_avx2 must map NaN/+Inf/-Inf to 0.0f (SIMD and tail)");
        PA_CHECK(rt[6] == 1.5f && rt[7] == -2.5f,
                 "f32_to_f16_avx2 must preserve ordinary representable floats");
    }

    // 3. matvec_q8_0 and matvec_q8_0_batch (B=1,2,4,5,8) vs scalar for normal [-127,127] and -128*-128
    {
        std::mt19937 rng(701);
        constexpr int kOut = 67;
        constexpr int kIn = 128;
        constexpr int kBlocks = kIn / 32;
        std::vector<BlockQ8_0> w(static_cast<size_t>(kOut) * kBlocks);
        for (int r = 0; r < kOut; ++r) {
            for (int b = 0; b < kBlocks; ++b) {
                BlockQ8_0& blk = w[static_cast<size_t>(r) * kBlocks + b];
                blk.d = yvr_f32_to_f16(std::ldexp(1.0f, -6));
                if (r == 0 || (r == kOut - 1 && b == kBlocks - 1)) {
                    std::memset(blk.qs, -128, 32);
                } else {
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>((static_cast<int>(rng() % 255)) - 127);
                    }
                }
            }
        }
        for (int B : {1, 2, 4, 5, 8}) {
            std::vector<BlockQ8_0> x(static_cast<size_t>(B) * kBlocks);
            for (int bi = 0; bi < B; ++bi) {
                for (int b = 0; b < kBlocks; ++b) {
                    BlockQ8_0& blk = x[static_cast<size_t>(bi) * kBlocks + b];
                    blk.d = yvr_f32_to_f16(std::ldexp(1.0f, -5));
                    if (bi == 0 || (bi == B - 1 && b == kBlocks - 1)) {
                        std::memset(blk.qs, -128, 32);
                    } else {
                        for (int j = 0; j < 32; ++j) {
                            blk.qs[j] = static_cast<int8_t>((static_cast<int>(rng() % 255)) - 127);
                        }
                    }
                }
            }
            std::vector<float> y_bat(static_cast<size_t>(B) * kOut, 0.0f);
            std::vector<float> y_mv(kOut, 0.0f);
            quant::matvec_q8_0_batch(w.data(), x.data(), y_bat.data(), B, kOut, kIn, 3);
            float max_err = 0.0f;
            for (int bi = 0; bi < B; ++bi) {
                quant::matvec_q8_0(w.data(), x.data() + static_cast<size_t>(bi) * kBlocks,
                                   y_mv.data(), kOut, kIn, 3);
                for (int r = 0; r < kOut; ++r) {
                    const float ref = quant::vec_dot_q8_0_q8_0_scalar(
                        w.data() + static_cast<size_t>(r) * kBlocks,
                        x.data() + static_cast<size_t>(bi) * kBlocks, kIn);
                    max_err = std::max(max_err, std::fabs(y_bat[static_cast<size_t>(bi) * kOut + r] - ref));
                    max_err = std::max(max_err, std::fabs(y_mv[r] - ref));
                }
            }
            PA_CHECK(max_err < 1e-4f,
                     "matvec_q8_0 / batch mismatch vs scalar for B=" + std::to_string(B) +
                     " err=" + std::to_string(max_err));
        }
    }

    // 4. matvec_q4_0_batch (B=2,4,8,12,16) vs matvec_q4_0 within 1e-4
    {
        std::mt19937 rng(702);
        constexpr int kOut = 67;
        constexpr int kIn = 128;
        constexpr int kBlocks = kIn / 32;
        auto wf = rand_vec(static_cast<size_t>(kOut) * kIn, 0.5f, rng);
        std::vector<BlockQ4_0> wq(static_cast<size_t>(kOut) * kBlocks);
        for (int r = 0; r < kOut; ++r) {
            quant::quantize_row_q4_0(wf.data() + static_cast<size_t>(r) * kIn,
                                     wq.data() + static_cast<size_t>(r) * kBlocks, kIn);
        }
        for (int B : {2, 4, 8, 12, 16}) {
            auto xf = rand_vec(static_cast<size_t>(B) * kIn, 0.5f, rng);
            std::vector<BlockQ8_0> xq(static_cast<size_t>(B) * kBlocks);
            for (int bi = 0; bi < B; ++bi) {
                quant::quantize_row_q8_0(xf.data() + static_cast<size_t>(bi) * kIn,
                                         xq.data() + static_cast<size_t>(bi) * kBlocks, kIn);
            }
            std::vector<float> y_bat(static_cast<size_t>(B) * kOut, 0.0f);
            std::vector<float> y_ref(kOut, 0.0f);
            quant::matvec_q4_0_batch(wq.data(), xq.data(), y_bat.data(), B, kOut, kIn, 3);
            float max_err = 0.0f;
            for (int bi = 0; bi < B; ++bi) {
                quant::matvec_q4_0(wq.data(), xq.data() + static_cast<size_t>(bi) * kBlocks,
                                   y_ref.data(), kOut, kIn, 3);
                for (int r = 0; r < kOut; ++r) {
                    max_err = std::max(max_err, std::fabs(y_bat[static_cast<size_t>(bi) * kOut + r] - y_ref[r]));
                }
            }
            PA_CHECK(max_err < 1e-4f,
                     "matvec_q4_0_batch mismatch vs matvec_q4_0 for B=" + std::to_string(B) +
                     " err=" + std::to_string(max_err));
        }
    }

    // 5. vec_dot_q8_0_f32_prefix skips poisoned tail [active_cols..31]
    {
        for (int active_cols : {1, 7, 13, 16, 25, 31, 49}) {
            const int n_blocks = (active_cols + 31) / 32;
            const int padded = n_blocks * 32;
            std::vector<BlockQ8_0> blk(static_cast<size_t>(n_blocks));
            std::vector<float> x(static_cast<size_t>(padded), 0.0f);
            float ref = 0.0f;
            for (int b = 0; b < n_blocks; ++b) {
                const float d = 0.25f * static_cast<float>(b + 1);
                blk[b].d = yvr_f32_to_f16(d);
                const float actual_d = yvr_f16_to_f32(blk[b].d);
                for (int j = 0; j < 32; ++j) {
                    const int idx = b * 32 + j;
                    if (idx < active_cols) {
                        blk[b].qs[j] = static_cast<int8_t>((idx % 15) - 7);
                        x[idx] = 0.1f * static_cast<float>((idx % 9) + 1);
                        ref += actual_d * static_cast<float>(blk[b].qs[j]) * x[idx];
                    } else {
                        blk[b].qs[j] = 127;
                        x[idx] = (j % 3 == 0) ? nan_v : ((j % 3 == 1) ? pinf : 1e30f);
                    }
                }
            }
            const float got = quant::vec_dot_q8_0_f32_prefix(blk.data(), x.data(), active_cols);
            PA_CHECK(std::isfinite(got) && std::fabs(got - ref) < 1e-4f,
                     "vec_dot_q8_0_f32_prefix must ignore poisoned tail for active_cols=" +
                     std::to_string(active_cols));
        }
    }

    // 6. softmax_inplace exact 0.0f underflow & non-finite safety
    {
        std::vector<float> sm = {
            0.0f, -1000.0f, nan_v, pinf, ninf, 1.0f, 2.0f, -1000.0f,
            -1000.0f, 0.5f, nan_v
        };
        quant::softmax_inplace(sm.data(), static_cast<int>(sm.size()));
        float sum = 0.0f;
        bool all_fin = true;
        for (float v : sm) {
            all_fin = all_fin && std::isfinite(v) && v >= 0.0f;
            sum += v;
        }
        PA_CHECK(all_fin && std::fabs(sum - 1.0f) < 1e-5f,
                 "softmax_inplace must stay finite and sum to 1 with non-finite entries");
        PA_CHECK(sm[1] == 0.0f && sm[7] == 0.0f && sm[8] == 0.0f,
                 "softmax_inplace must output exact 0.0f for -1000.0f underflow");
        PA_CHECK(sm[2] == 0.0f && sm[3] == 0.0f && sm[4] == 0.0f && sm[10] == 0.0f,
                 "softmax_inplace must output exact 0.0f for NaN/+Inf/-Inf entries");
    }

    // 7. rope_apply_cached_pos parity vs rope_apply_inplace at pos=17 and pos=1000000
    {
        quant::RopeTable rtab;
        rtab.init(256, 64, 5000000.0f);
        std::mt19937 rng(703);
        const auto base = rand_vec(128, 1.0f, rng);
        for (int64_t pos : {int64_t{17}, int64_t{1000000}}) {
            std::vector<float> v_ref = base;
            std::vector<float> v_got = base;
            quant::rope_apply_inplace(v_ref.data(), 2, 64, static_cast<int>(pos), 5000000.0f);
            quant::rope_apply_cached_pos(v_got.data(), 2, 64, pos, rtab);
            float max_err = 0.0f;
            bool all_fin = true;
            for (size_t i = 0; i < v_got.size(); ++i) {
                all_fin = all_fin && std::isfinite(v_got[i]);
                max_err = std::max(max_err, std::fabs(v_got[i] - v_ref[i]));
            }
            PA_CHECK(all_fin && max_err < 1e-3f,
                     "rope_apply_cached_pos mismatch at pos=" + std::to_string(pos) +
                     " err=" + std::to_string(max_err));
        }
    }
}

void test_pillar_a_lora_regressions() {
    const std::string base_dir = "/tmp/yaver_pa_lora_" + std::to_string(static_cast<unsigned long>(::getpid()));
    std::filesystem::create_directories(base_dir);
    constexpr uint32_t kLayers = 2, kH = 64, kFfn = 128, kQ = 64, kKV = 32;

    const std::string p_strict = base_dir + "/strict.ylora";
    const std::string p_struct = base_dir + "/struct_opt.ylora";
    const std::string p_golang = base_dir + "/golang_helper.ylora";
    const std::string p_tr = base_dir + "/tr_helper.ylora";
    const std::string p_turkish = base_dir + "/turkish_chat.ylora";
    const std::string p_float_b = base_dir + "/code_f32.ylora";

    PA_CHECK(write_synthetic_ylora(p_strict, "strict", 16, 32.0f, kLayers, kH, kFfn, kQ, kKV, 101),
             "write strict.ylora");
    PA_CHECK(write_synthetic_ylora(p_struct, "struct_opt", 16, 32.0f, kLayers, kH, kFfn, kQ, kKV, 102),
             "write struct_opt.ylora");
    PA_CHECK(write_synthetic_ylora(p_golang, "golang_helper", 16, 32.0f, kLayers, kH, kFfn, kQ, kKV, 103),
             "write golang_helper.ylora");
    PA_CHECK(write_synthetic_ylora(p_tr, "tr_helper", 16, 32.0f, kLayers, kH, kFfn, kQ, kKV, 104),
             "write tr_helper.ylora");
    PA_CHECK(write_synthetic_ylora(p_turkish, "turkish_chat", 16, 32.0f, kLayers, kH, kFfn, kQ, kKV, 105),
             "write turkish_chat.ylora");
    PA_CHECK(write_synthetic_ylora(p_float_b, "code_f32", 16, 32.0f, kLayers, kH, kFfn, kQ, kKV, 106, true),
             "write code_f32.ylora");

    // 1. Router slot token-boundary matching & multi-adapter normalization
    {
        DynamicLoraBank bank;
        PA_CHECK(bank.load_adapter(p_strict) && bank.load_adapter(p_struct) &&
                 bank.load_adapter(p_golang) && bank.load_adapter(p_tr) &&
                 bank.load_adapter(p_turkish), "Load router-slot test adapters");
        bank.set_auto_weights({0.0f, 0.0f, 0.8f, 0.0f});
        PA_CHECK(bank.get_weight("strict") == 0.0f,
                 "Adapter 'strict' must NOT map to Turkish/multilingual slot 2");
        PA_CHECK(bank.get_weight("struct_opt") == 0.0f,
                 "Adapter 'struct_opt' must NOT map to Turkish/multilingual slot 2");
        PA_CHECK(bank.get_weight("golang_helper") == 0.0f,
                 "Adapter 'golang_helper' must NOT map to Turkish/multilingual slot 2");
        PA_CHECK(std::fabs(bank.get_weight("tr_helper") - 0.4f) < 1e-6f,
                 "Adapter 'tr_helper' must map to slot 2 and split w/2");
        PA_CHECK(std::fabs(bank.get_weight("turkish_chat") - 0.4f) < 1e-6f,
                 "Adapter 'turkish_chat' must map to slot 2 and split w/2");
    }

    // 2. UAF safety: ActiveLoraView retains shared_ptr across unload_adapter() & clear()
    {
        DynamicLoraBank bank;
        PA_CHECK(bank.load_adapter(p_tr) && bank.set_override("tr_helper", 0.75f),
                 "Load adapter for UAF test");
        ActiveLoraView view = bank.prepare_active_view(0.01f);
        PA_CHECK(view.size() == 1, "Expected 1 active adapter in view");

        std::mt19937 rng(704);
        const auto x_f32 = rand_vec(kH, 0.5f, rng);
        std::vector<BlockQ8_0> x_q8(kH / 32);
        quant::quantize_row_q8_0(x_f32.data(), x_q8.data(), kH);
        std::vector<float> y_before(kQ, 0.25f), y_after(kQ, 0.25f), scratch_mid(64, 0.0f);
        std::vector<BlockQ8_0> scratch_q8(4);

        bank.apply_delta_view(view, 0, LoraProjId::Q, x_q8.data(), x_f32.data(), kH,
                              y_before.data(), kQ, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        PA_CHECK(bank.unload_adapter("tr_helper"), "Unload adapter while ActiveLoraView is live");
        bank.clear();
        bank.apply_delta_view(view, 0, LoraProjId::Q, x_q8.data(), x_f32.data(), kH,
                              y_after.data(), kQ, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        PA_CHECK(y_before == y_after,
                 "ActiveLoraView must produce identical delta after bank unload/clear");
    }

    // 3. Fused apply_delta_view_qkv & apply_delta_view_gate_up parity vs separate apply_delta_view
    {
        DynamicLoraBank bank;
        PA_CHECK(bank.load_adapter(p_tr) && bank.load_adapter(p_float_b) &&
                 bank.set_override("tr_helper", 0.55f) &&
                 bank.set_override("code_f32", 0.45f), "Load adapters for fused LoRA test");
        ActiveLoraView view = bank.prepare_active_view(0.01f);
        PA_CHECK(view.size() == 2, "Expected 2 active adapters (Q8_0 B + F32 B)");

        std::mt19937 rng(705);
        const auto x_f32 = rand_vec(kH, 0.7f, rng);
        std::vector<BlockQ8_0> x_q8(kH / 32);
        quant::quantize_row_q8_0(x_f32.data(), x_q8.data(), kH);
        std::vector<float> scratch_mid(64, 0.0f);
        std::vector<BlockQ8_0> scratch_q8(4);

        std::vector<float> q_ref = rand_vec(kQ, 0.3f, rng);
        std::vector<float> k_ref = rand_vec(kKV, 0.3f, rng);
        std::vector<float> v_ref = rand_vec(kKV, 0.3f, rng);
        std::vector<float> q_fus = q_ref, k_fus = k_ref, v_fus = v_ref;
        bank.apply_delta_view(view, 0, LoraProjId::Q, x_q8.data(), x_f32.data(), kH,
                              q_ref.data(), kQ, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        bank.apply_delta_view(view, 0, LoraProjId::K, x_q8.data(), x_f32.data(), kH,
                              k_ref.data(), kKV, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        bank.apply_delta_view(view, 0, LoraProjId::V, x_q8.data(), x_f32.data(), kH,
                              v_ref.data(), kKV, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        bank.apply_delta_view_qkv(view, 0, x_q8.data(), x_f32.data(), kH,
                                  q_fus.data(), kQ, k_fus.data(), kKV, v_fus.data(), kKV, 3);
        float max_qkv_err = 0.0f;
        for (size_t i = 0; i < kQ; ++i) max_qkv_err = std::max(max_qkv_err, std::fabs(q_ref[i] - q_fus[i]));
        for (size_t i = 0; i < kKV; ++i) {
            max_qkv_err = std::max(max_qkv_err, std::fabs(k_ref[i] - k_fus[i]));
            max_qkv_err = std::max(max_qkv_err, std::fabs(v_ref[i] - v_fus[i]));
        }
        PA_CHECK(max_qkv_err < 1e-5f,
                 "apply_delta_view_qkv diverged from separate apply_delta_view: " +
                 std::to_string(max_qkv_err));

        std::vector<float> g_ref = rand_vec(kFfn, 0.3f, rng);
        std::vector<float> u_ref = rand_vec(kFfn, 0.3f, rng);
        std::vector<float> g_fus = g_ref, u_fus = u_ref;
        bank.apply_delta_view(view, 0, LoraProjId::GATE, x_q8.data(), x_f32.data(), kH,
                              g_ref.data(), kFfn, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        bank.apply_delta_view(view, 0, LoraProjId::UP, x_q8.data(), x_f32.data(), kH,
                              u_ref.data(), kFfn, scratch_mid.data(), 64, scratch_q8.data(), 4, 1);
        bank.apply_delta_view_gate_up(view, 0, x_q8.data(), x_f32.data(), kH,
                                      g_fus.data(), u_fus.data(), kFfn, 3);
        float max_gu_err = 0.0f;
        for (size_t i = 0; i < kFfn; ++i) {
            max_gu_err = std::max(max_gu_err, std::fabs(g_ref[i] - g_fus[i]));
            max_gu_err = std::max(max_gu_err, std::fabs(u_ref[i] - u_fus[i]));
        }
        PA_CHECK(max_gu_err < 1e-5f,
                 "apply_delta_view_gate_up diverged from separate apply_delta_view: " +
                 std::to_string(max_gu_err));
    }

    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
}

void test_pillar_a_kv_ring_regressions() {
    ContinuousKvRing ring;
    KvRingConfig cfg;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.loop_start_layer = 0;
    cfg.loop_end_layer = 1;
    cfg.head_dim = 32;
    cfg.sink_tokens = 2;
    cfg.ring_capacity = 8;
    PA_CHECK(ring.init(cfg), "Init KV ring for Pillar A regression tests");

    std::vector<float> k0(32, 0.0f), v0(32, 0.0f), k1(32, 0.0f), v1(32, 0.0f);
    for (int i = 0; i < 5; ++i) {
        k0[0] = static_cast<float>(100 + i);
        v0[0] = static_cast<float>(200 + i);
        k1[0] = static_cast<float>(500 + i);
        v1[0] = static_cast<float>(600 + i);
        ring.append(0, 0, i, k0.data(), v0.data());
        ring.append(0, 1, i, k1.data(), v1.data());
        ring.advance_logical_pos();
    }

    // 1. sync_slot_tail_from_zero preserves historical pass-1 KVs and copies ONLY tail
    for (int i = 5; i < 8; ++i) {
        k0[0] = static_cast<float>(100 + i);
        v0[0] = static_cast<float>(200 + i);
        ring.append(0, 0, i, k0.data(), v0.data());
        ring.advance_logical_pos();
    }
    ring.sync_slot_tail_from_zero(0, 1);
    const float* kr = nullptr;
    const float* vr = nullptr;
    int64_t lpos = 0;
    int epos = 0;
    for (int i = 0; i < 5; ++i) {
        PA_CHECK(ring.get_entry(0, 1, static_cast<uint32_t>(i), kr, vr, lpos, epos) &&
                 kr[0] == static_cast<float>(500 + i) && vr[0] == static_cast<float>(600 + i),
                 "sync_slot_tail_from_zero must preserve historical slot-1 KV entries");
    }
    for (int i = 5; i < 8; ++i) {
        PA_CHECK(ring.get_entry(0, 1, static_cast<uint32_t>(i), kr, vr, lpos, epos) &&
                 kr[0] == static_cast<float>(100 + i) && vr[0] == static_cast<float>(200 + i),
                 "sync_slot_tail_from_zero must copy newly pushed slot-0 tail entries");
    }

    // 1b. Regression: post-eviction gap (sink=4, ring=12, dst=5, src=20 -> delta=15 > ring_len=12)
    // must fall back to full COW copy and NEVER copy sink entries into ring!
    {
        KvRingConfig ev_cfg = cfg;
        ev_cfg.sink_tokens = 4;
        ev_cfg.ring_capacity = 12;
        ContinuousKvRing ev_ring;
        PA_CHECK(ev_ring.init(ev_cfg), "ev_ring init failed");
        std::vector<float> ek(ev_ring.kv_dim(), 0.0f), ev(ev_ring.kv_dim(), 0.0f);
        for (int i = 0; i < 5; ++i) {
            ek[0] = static_cast<float>(i);
            ev[0] = static_cast<float>(i);
            ev_ring.append(0, 0, i, ek.data(), ev.data());
            ev_ring.append(0, 1, i, ek.data(), ev.data());
            ev_ring.advance_logical_pos();
        }
        for (int i = 5; i < 20; ++i) {
            ek[0] = static_cast<float>(i);
            ev[0] = static_cast<float>(i);
            ev_ring.append(0, 0, i, ek.data(), ev.data());
            ev_ring.advance_logical_pos();
        }
        ev_ring.sync_slot_tail_from_zero(0, 1);
        PA_CHECK(ev_ring.total_pushed(0, 1) == 20 && ev_ring.evicted_count(0, 1) == 4,
                 "Post-eviction sync_slot_tail_from_zero metadata mismatch");
        for (uint32_t idx = 0; idx < ev_ring.active_len(0, 0); ++idx) {
            const float *k0p = nullptr, *v0p = nullptr, *k1p = nullptr, *v1p = nullptr;
            int64_t lp0 = 0, lp1 = 0;
            int ep0 = 0, ep1 = 0;
            PA_CHECK(ev_ring.get_entry(0, 0, idx, k0p, v0p, lp0, ep0) &&
                     ev_ring.get_entry(0, 1, idx, k1p, v1p, lp1, ep1) &&
                     lp0 == lp1 && ep0 == ep1 && k0p[0] == k1p[0] && v0p[0] == v1p[0],
                     "Post-eviction sync_slot_tail_from_zero corrupted slot 1");
        }
    }

    // 2. overwrite_last modifies newest entry in-place, preserves lengths, and respects COW checkpoint
    const uint32_t act_before = ring.active_len(0, 0);
    const uint64_t tot_before = ring.total_pushed(0, 0);
    const auto ckpt = ring.checkpoint();
    k0[0] = 999.0f;
    v0[0] = 888.0f;
    ring.overwrite_last(0, 0, 7, k0.data(), v0.data());
    PA_CHECK(ring.active_len(0, 0) == act_before && ring.total_pushed(0, 0) == tot_before,
             "overwrite_last must not change active_len or total_pushed");
    PA_CHECK(ring.get_entry(0, 0, act_before - 1u, kr, vr, lpos, epos) &&
             kr[0] == 999.0f && vr[0] == 888.0f,
             "overwrite_last must update the newest entry in-place");
    PA_CHECK(ring.restore(ckpt), "Restore COW checkpoint after overwrite_last");
    PA_CHECK(ring.get_entry(0, 0, act_before - 1u, kr, vr, lpos, epos) &&
             kr[0] == 107.0f && vr[0] == 207.0f,
             "COW checkpoint must preserve original pre-overwrite entry");

    // 3. keep_prefix_since O(1) non-wrapping rollback & eviction failure guard
    const KvRingSnapshot pre_snap = ring.snapshot_metadata();
    for (int i = 8; i < 10; ++i) {
        k0[0] = static_cast<float>(300 + i);
        v0[0] = static_cast<float>(400 + i);
        ring.append(0, 0, i, k0.data(), v0.data());
        ring.advance_logical_pos();
    }
    PA_CHECK(ring.keep_prefix_since(pre_snap, 1u),
             "keep_prefix_since must succeed for non-wrapping speculative pushes");
    PA_CHECK(ring.next_logical_pos() == pre_snap.next_logical_pos + 1 &&
             ring.total_pushed(0, 0) == pre_snap.slots[0].total_pushed + 1u,
             "keep_prefix_since must advance cursor/total_pushed by exactly keep_tokens");
    PA_CHECK(ring.get_entry(0, 0, ring.active_len(0, 0) - 1u, kr, vr, lpos, epos) &&
             kr[0] == 308.0f && vr[0] == 408.0f,
             "keep_prefix_since must retain the kept prefix entry verbatim");

    const KvRingSnapshot pre_evict = ring.snapshot_metadata();
    for (int i = 9; i < 14; ++i) {
        k0[0] = static_cast<float>(700 + i);
        v0[0] = static_cast<float>(800 + i);
        ring.append(0, 0, i, k0.data(), v0.data());
        ring.advance_logical_pos();
    }
    PA_CHECK(!ring.keep_prefix_since(pre_evict, 1u),
             "keep_prefix_since must return false cleanly when eviction occurred");
}

void test_pillar_a_neural_and_dynamic_ml_regressions() {
    // 1. Turkish UTF-8 uppercase cues in NeuralEngines::build_features
    {
        TelemetryContext c;
        c.prompt_text = "DO\xC4\x9ERULA";
        auto f = NeuralEngines::build_features(c);
        PA_CHECK(f[8] > 0.0f && f[5] > 0.0f, "DOGRULA uppercase Turkish must trigger verify & tr features");

        c.prompt_text = "KALDIR";
        f = NeuralEngines::build_features(c);
        PA_CHECK(f[9] == 1.0f, "KALDIR uppercase Turkish must trigger delete_risk_flag");

        c.prompt_text = "S\xC4\xB0L";
        f = NeuralEngines::build_features(c);
        PA_CHECK(f[9] == 1.0f && f[5] > 0.0f, "SIL uppercase Turkish must trigger delete_risk_flag & tr");

        c.prompt_text = "D\xC3\x9CZENLE";
        f = NeuralEngines::build_features(c);
        PA_CHECK(f[10] == 1.0f && f[5] > 0.0f, "DUZENLE uppercase Turkish must trigger mutation_intent & tr");
    }

    // 2. RidgeIntentCalibrator prior class mapping
    {
        ml::RidgeIntentCalibrator ridge;
        ml::DynamicMLInput in;
        ml::DynamicMLOutput out;

        in.features.fill(0.0f); in.features[3] = 1.0f;
        ridge.evaluate(in, out);
        PA_CHECK(out.predicted_intent == 1, "Ridge prior: code_hint f[3] must map to class 1 (code)");

        in.features.fill(0.0f); in.features[4] = 1.0f;
        ridge.evaluate(in, out);
        PA_CHECK(out.predicted_intent == 2, "Ridge prior: tool_hint f[4] must map to class 2 (tool)");

        in.features.fill(0.0f); in.features[5] = 1.0f;
        ridge.evaluate(in, out);
        PA_CHECK(out.predicted_intent == 4, "Ridge prior: turkish f[5] must map to class 4 (turkish)");

        in.features.fill(0.0f); in.features[8] = 1.0f; in.features[9] = 1.0f;
        ridge.evaluate(in, out);
        PA_CHECK(out.predicted_intent == 5, "Ridge prior: verify f[8]+f[9] must map to class 5 (verify)");
    }

    // 3. LinUCBControllerBandit: adjust_reward variance invariance, YLUCB002/001, Thompson sampling
    {
        std::array<float, ml::LinUCBControllerBandit::CTX_DIM> ctx{};
        ctx[0] = 0.4f; ctx[3] = 0.8f; ctx[5] = 0.2f; ctx[11] = 1.0f;

        ml::LinUCBControllerBandit b0(0.5f);
        // Push arms 1..5 down so arm 0 is always selected for clean variance measurement
        for (int a = 1; a < static_cast<int>(ml::LinUCBControllerBandit::NUM_ARMS); ++a) {
            b0.update(a, ctx, -1.0f);
            b0.update(a, ctx, -1.0f);
        }
        b0.update(0, ctx, 0.0f);
        float ucb_zero = 0.0f;
        const int arm0 = b0.select_arm(ctx, &ucb_zero);
        PA_CHECK(arm0 == 0, "Setup: arm 0 must win for variance check");

        ml::LinUCBControllerBandit b_pos(0.5f), b_neg(0.5f), b_upd(0.5f);
        const std::string base_bytes = b0.serialize_state();
        PA_CHECK(b_pos.restore_state(base_bytes) && b_neg.restore_state(base_bytes) &&
                 b_upd.restore_state(base_bytes), "YLUCB002 serialize/restore round-trip");

        b_pos.adjust_reward(0, ctx, 0.0f, 0.4f);
        b_neg.adjust_reward(0, ctx, 0.0f, -0.4f);
        // Verify serialized A_data bytes are bit-for-bit identical while b shifted, and mean shifted.
        float ucb_pos = 0.0f;
        b_pos.select_arm(ctx, &ucb_pos);
        const std::string pos_bytes = b_pos.serialize_state();
        PA_CHECK(ucb_pos > ucb_zero + 1e-4f,
                 "adjust_reward(+0.4) must increase theta^T x and UCB");
        // Verify A_data matrix of arm 0 is byte-identical in YLUCB002 payload!
        // Layout: 8(magic)+4(ver)+4(n_arms)+4(ext_d)+8(csum) = 28 hdr;
        // payload: 4(alpha)+4(gamma)+8(total_updates)+8(pulls) = 24 before arm0.A_data (17*17*8 = 2312 bytes)
        constexpr size_t kArm0AOffset = 28u + 4u + 4u + 8u + 8u;
        constexpr size_t kArm0ABytes = 17u * 17u * sizeof(double);
        PA_CHECK(base_bytes.size() == pos_bytes.size() &&
                 std::memcmp(base_bytes.data() + kArm0AOffset,
                             pos_bytes.data() + kArm0AOffset, kArm0ABytes) == 0,
                 "adjust_reward must NOT alter A_data / UCB precision matrix");

        // Also check symmetric mean cancellation using a 2-arm test via fresh bandit with huge negative others
        ml::LinUCBControllerBandit c0(0.5f), cp(0.5f), cn(0.5f);
        for (int a = 1; a < static_cast<int>(ml::LinUCBControllerBandit::NUM_ARMS); ++a) {
            for (int r = 0; r < 6; ++r) c0.update(a, ctx, -1.0f);
        }
        c0.update(0, ctx, 0.0f);
        cp.restore_state(c0.serialize_state());
        cn.restore_state(c0.serialize_state());
        cp.adjust_reward(0, ctx, 0.0f, 0.25f);
        cn.adjust_reward(0, ctx, 0.0f, -0.25f);
        float u0 = 0.0f, up = 0.0f, un = 0.0f;
        const int a0 = c0.select_arm(ctx, &u0);
        const int ap = cp.select_arm(ctx, &up);
        const int an = cn.select_arm(ctx, &un);
        PA_CHECK(a0 == 0 && ap == 0 && an == 0 &&
                 std::fabs(0.5f * (up + un) - u0) < 1e-5f,
                 "adjust_reward variance sqrt(x^T A^-1 x) before must equal variance after");

        // Contrast with update(), which DOES shrink variance (increases precision)
        b_upd.update(0, ctx, 0.0f);
        float ucb_after_upd = 0.0f;
        b_upd.select_arm(ctx, &ucb_after_upd);
        PA_CHECK(ucb_after_upd < ucb_zero - 1e-4f,
                 "update() must shrink UCB variance unlike adjust_reward()");

        // Legacy YLUCB001 backward-compat load test
        constexpr size_t kV1D = 16;
        constexpr size_t kV1Arms = ml::LinUCBControllerBandit::NUM_ARMS;
        std::vector<uint8_t> v1_payload;
        auto push_bytes = [&](const void* ptr, size_t n) {
            const auto* p = static_cast<const uint8_t*>(ptr);
            v1_payload.insert(v1_payload.end(), p, p + n);
        };
        const float v1_alpha = 0.35f;
        const uint64_t v1_updates = 10u;
        push_bytes(&v1_alpha, sizeof(v1_alpha));
        push_bytes(&v1_updates, sizeof(v1_updates));
        for (size_t a = 0; a < kV1Arms; ++a) {
            std::array<double, kV1D * kV1D> A{};
            std::array<double, kV1D> b{};
            for (size_t i = 0; i < kV1D; ++i) A[i * kV1D + i] = 2.0; // A_data = I
            if (a == 4) b[0] = 5.0; // strongly favor arm 4 on ctx[0]
            const uint64_t pulls = (a == 4) ? 10u : 0u;
            push_bytes(A.data(), sizeof(A));
            push_bytes(b.data(), sizeof(b));
            push_bytes(&pulls, sizeof(pulls));
        }
        std::string v1_bytes;
        const char v1_magic[8] = {'Y', 'L', 'U', 'C', 'B', '0', '0', '1'};
        const uint32_t v1_ver = 1u, v1_na = static_cast<uint32_t>(kV1Arms), v1_dim = static_cast<uint32_t>(kV1D);
        const uint64_t v1_csum = pa_fnv1a_64(v1_payload.data(), v1_payload.size());
        v1_bytes.append(v1_magic, sizeof(v1_magic));
        v1_bytes.append(reinterpret_cast<const char*>(&v1_ver), sizeof(v1_ver));
        v1_bytes.append(reinterpret_cast<const char*>(&v1_na), sizeof(v1_na));
        v1_bytes.append(reinterpret_cast<const char*>(&v1_dim), sizeof(v1_dim));
        v1_bytes.append(reinterpret_cast<const char*>(&v1_csum), sizeof(v1_csum));
        v1_bytes.append(reinterpret_cast<const char*>(v1_payload.data()), v1_payload.size());

        ml::LinUCBControllerBandit b_v1;
        PA_CHECK(b_v1.restore_state(v1_bytes), "Legacy YLUCB001 backward-compat load must succeed");
        PA_CHECK(b_v1.select_arm(ctx) == 4 && b_v1.total_updates() == 10u,
                 "Legacy YLUCB001 must preserve learned arm 4 and update count");

        // Thompson sampling produces finite valid arm selections
        b0.set_thompson_sampling(true, 0.35f);
        PA_CHECK(b0.thompson_sampling_enabled(), "Thompson sampling flag must read true");
        bool ts_ok = true;
        for (int s = 0; s < 32; ++s) {
            float ts_score = 0.0f;
            const int arm = b0.select_arm(ctx, &ts_score);
            ts_ok = ts_ok && (arm >= 0 && arm < static_cast<int>(ml::LinUCBControllerBandit::NUM_ARMS)) &&
                    std::isfinite(ts_score);
        }
        PA_CHECK(ts_ok, "Thompson sampling must yield finite valid arm selections");
    }

    // 4. ChaosAnomalyDetector: dual-regime repetition_collapse & Huber outlier gating
    {
        ml::ChaosAnomalyDetector det(0.72f);
        ml::DynamicMLInput in;
        ml::DynamicMLOutput out;
        in.features.fill(0.1f);
        in.token_entropy = 0.03f;
        in.repetition_ratio = 0.45f;
        det.evaluate(in, out);
        PA_CHECK(out.repetition_collapse && out.escalate_loop && out.chaos_score >= 0.72f,
                 "Low-entropy repetition collapse must trigger escalate_loop");

        ml::ChaosAnomalyDetector robust(0.72f);
        ml::DynamicMLOutput rout;
        for (int i = 0; i < 20; ++i) {
            ml::DynamicMLInput base;
            base.features.fill(0.1f + 0.01f * static_cast<float>(i % 3));
            robust.evaluate(base, rout);
        }
        ml::DynamicMLInput outlier;
        outlier.features.fill(1e6f);
        robust.evaluate(outlier, rout);
        PA_CHECK(std::isfinite(rout.mahalanobis_dist) && std::isfinite(rout.chaos_score),
                 "ChaosAnomalyDetector must remain finite on huge outlier");

        ml::DynamicMLInput probe;
        probe.features.fill(0.11f);
        robust.evaluate(probe, rout);
        PA_CHECK(rout.mahalanobis_dist < 1.0f,
                 "Huber outlier gating must prevent a single 1e6 outlier from poisoning baseline");
    }

    // 5. EpisodicPCACompressor: coverage on dim >= 64 & orthonormality ||W W^T - I||_F < 1e-4
    {
        ml::EpisodicPCACompressor pca128(64, 0.02f);
        std::vector<float> zeros(128, 0.0f);
        (void)pca128.compress_and_update(zeros.data(), zeros.size(), false);
        std::vector<float> e100(128, 0.0f);
        e100[100] = 1.0f;
        const auto sig100 = pca128.compress_and_update(e100.data(), e100.size(), false);
        float norm_sq = 0.0f;
        for (float v : sig100) norm_sq += v * v;
        PA_CHECK(sig100.size() == 64 && norm_sq > 0.5f,
                 "EpisodicPCACompressor basis must cover dims >= 64 (dim 100 non-zero)");

        // Because compress_and_update tracks streaming mean_, probe with x = m + e_j so
        // centered = ((s - 1) / s) * e_j is exact without mean contamination across columns.
        auto measure_col_ortho_err = [&](ml::EpisodicPCACompressor& pca, size_t dim,
                                         uint64_t s_after_updates,
                                         const std::vector<float>& m_init) -> double {
            std::vector<float> m = m_init;
            uint64_t s = s_after_updates;
            std::vector<std::vector<float>> cols(dim);
            for (size_t j = 0; j < dim; ++j) {
                std::vector<float> x = m;
                x[j] += 1.0f;
                cols[j] = pca.compress_and_update(x.data(), dim, false);
                ++s;
                m[j] += 1.0f / static_cast<float>(s);
            }
            double frob_sq = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                for (size_t j = 0; j < dim; ++j) {
                    double dot = 0.0;
                    for (size_t r = 0; r < dim; ++r) {
                        dot += static_cast<double>(cols[i][r]) * static_cast<double>(cols[j][r]);
                    }
                    const double diff = dot - ((i == j) ? 1.0 : 0.0);
                    frob_sq += diff * diff;
                }
            }
            return std::sqrt(frob_sq);
        };

        // Symmetric pairs keep mean_ == 0 exactly across updates.
        constexpr size_t kDim = 16;
        ml::EpisodicPCACompressor pca_mgs(kDim, 0.01f);
        std::mt19937 rng2(706);
        for (int pair = 0; pair < 28; ++pair) {
            auto v = rand_vec(kDim, 1.0f, rng2);
            std::vector<float> neg(kDim);
            for (size_t d = 0; d < kDim; ++d) neg[d] = -v[d];
            (void)pca_mgs.compress_and_update(v.data(), kDim, true);
            (void)pca_mgs.compress_and_update(neg.data(), kDim, true);
        }
        // Step 56 hits exact MGS re-orthonormalization cadence (steps % 8 == 0).
        const double frob_mgs = measure_col_ortho_err(pca_mgs, kDim, 56u, std::vector<float>(kDim, 0.0f));
        PA_CHECK(frob_mgs < 1e-4,
                 "EpisodicPCACompressor must maintain ||W W^T - I||_F < 1e-4 after MGS cadence (got " +
                 std::to_string(frob_mgs) + ")");

        // Also check step 50 directly (2 Sanger steps past step 48's MGS) with exact mean tracking.
        ml::EpisodicPCACompressor pca_50(kDim, 0.01f);
        std::mt19937 rng50(706);
        for (int pair = 0; pair < 25; ++pair) {
            auto v = rand_vec(kDim, 1.0f, rng50);
            std::vector<float> neg(kDim);
            for (size_t d = 0; d < kDim; ++d) neg[d] = -v[d];
            (void)pca_50.compress_and_update(v.data(), kDim, true);
            (void)pca_50.compress_and_update(neg.data(), kDim, true);
        }
        // Between MGS steps (step 50 = 2 Sanger updates past step 48 with ||v||~4), drift is bounded
        // and finite, then snapped back to < 1e-4 on the next steps % 8 == 0 re-orthonormalization.
        const double frob_50 = measure_col_ortho_err(pca_50, kDim, 50u, std::vector<float>(kDim, 0.0f));
        PA_CHECK(std::isfinite(frob_50) && frob_50 < 0.25,
                 "EpisodicPCACompressor bounded inter-MGS drift at step 50 (got " +
                 std::to_string(frob_50) + ")");
    }

    // 6. OnlineCalibrator & EvcLoopEstimator
    {
        ml::OnlineCalibrator cal;
        for (int i = 0; i < 24; ++i) cal.observe(0.95f, 0.0f);
        PA_CHECK(cal.ece() > 0.5f && cal.brier_score() > 0.5f &&
                 cal.is_degraded() && cal.trust_scale() < 1.0f,
                 "OnlineCalibrator must detect miscalibration and damp trust_scale < 1.0");

        ml::EvcLoopEstimator evc_win;
        for (int i = 0; i < 6; ++i) {
            evc_win.observe_turn(1, -0.5f);
            evc_win.observe_turn(2, 0.9f);
        }
        PA_CHECK(evc_win.evaluate_evc(0.9f, 0.1f, 0.5f, 0.10f) > 0.0f,
                 "EvcLoopEstimator must return positive EVC when L2 outperforms L1");

        ml::EvcLoopEstimator evc_lose;
        for (int i = 0; i < 6; ++i) {
            evc_lose.observe_turn(1, 0.9f);
            evc_lose.observe_turn(2, -0.5f);
        }
        PA_CHECK(evc_lose.evaluate_evc(0.2f, 0.9f, 0.0f, 0.40f) < 0.0f,
                 "EvcLoopEstimator must return negative EVC when L1 wins & cpu_cost is high");
    }
}

void test_pillar_a_engine_decoding_regressions() {
    const std::string base_dir = "/tmp/yaver_pa_eng_" + std::to_string(static_cast<unsigned long>(::getpid()));
    const std::string loras_dir = base_dir + "/loras";
    const std::string model_path = base_dir + "/tiny.yvr";
    std::filesystem::create_directories(loras_dir);
    PA_CHECK(write_synthetic_yvr(model_path), "Write synthetic .yvr for Pillar A engine tests");

    YaverModelEngine engine;
    EngineConfig cfg;
    cfg.model_path = model_path;
    cfg.loras_dir = loras_dir;
    cfg.sink_tokens_override = 4;
    cfg.ring_capacity_override = 32;
    cfg.num_threads = 4;
    std::string err;
    PA_CHECK(engine.load(cfg, &err), "Load synthetic .yvr: " + err);
    const size_t V = engine.header().vocab_size;

    // 1. Deduplicated repetition penalty: 20 repeats penalized ONCE (logits[t] / p), not p^20
    {
        std::vector<float> logits(V, 0.0f);
        logits[10] = 10.0f;
        logits[11] = -10.0f;
        std::vector<int32_t> recent(20, 10);
        recent.insert(recent.end(), 20, 11);
        std::mt19937_64 rng(1);
        (void)engine.sample_token(logits.data(), 0.0f, 1.0f, 0, recent, 1.5f, 64, rng);
        PA_CHECK(std::fabs(logits[10] - (10.0f / 1.5f)) < 1e-5f,
                 "Deduplicated rep penalty must divide positive logit ONCE by p");
        PA_CHECK(std::fabs(logits[11] - (-10.0f * 1.5f)) < 1e-5f,
                 "Deduplicated rep penalty must multiply negative logit ONCE by p");
    }

    // 2. DRY sequence-match penalty: 3-token repeat penalizes continuation only; single-token reuse gets 0
    {
        SamplingParams sp;
        sp.repetition_penalty = 1.0f;
        sp.frequency_penalty = 0.0f;
        sp.presence_penalty = 0.0f;
        sp.dry_multiplier = 0.8f;
        sp.dry_base = 1.75f;
        sp.dry_allowed_length = 2;
        std::mt19937_64 rng(2);

        std::vector<float> lg_seq(V, 1.0f);
        const std::vector<int32_t> seq_hist = {20, 21, 22, 23, 99, 20, 21, 22};
        (void)engine.sample_token_ex(lg_seq.data(), sp, 0.0f, 1.0f, seq_hist, rng);
        PA_CHECK(lg_seq[23] < 1.0f - 0.5f && lg_seq[24] == 1.0f && lg_seq[20] == 1.0f,
                 "DRY must penalize ONLY the continuation token of a repeated 3-gram");

        std::vector<float> lg_single(V, 1.0f);
        const std::vector<int32_t> single_hist = {30, 50, 31, 50, 32, 50};
        (void)engine.sample_token_ex(lg_single.data(), sp, 0.0f, 1.0f, single_hist, rng);
        bool unchanged = true;
        for (float v : lg_single) unchanged = unchanged && (v == 1.0f);
        PA_CHECK(unchanged, "DRY must apply ZERO penalty for single-token reuse");
    }

    // 3. Min-P filters low-probability noise & positive temp never clamps to 0.0f
    {
        SamplingParams sp;
        sp.repetition_penalty = 1.0f;
        sp.dry_multiplier = 0.0f;
        sp.min_p = 0.1f;
        sp.top_k = 0;
        sp.adaptive_entropy_sampling = false;
        std::mt19937_64 rng(3);
        bool noise_seen = false;
        for (int i = 0; i < 200; ++i) {
            std::vector<float> lg(V, -100.0f);
            lg[5] = 10.0f;
            lg[6] = 0.0f; // exp(-10) << 0.1 * p_max
            const int32_t tok = engine.sample_token_ex(lg.data(), sp, 1.0f, 1.0f, {}, rng);
            if (tok != 5) noise_seen = true;
        }
        PA_CHECK(!noise_seen, "Min-P must filter low-probability noise tokens cleanly");

        engine.reset_context();
        GenerateRequest treq;
        treq.prompt_tokens = {1, 2, 3, 4};
        treq.sampling.temperature = 0.001f;
        treq.sampling.max_new_tokens = 2;
        const auto tres = engine.generate(treq);
        PA_CHECK(tres.telemetry.effective_temperature >= 0.05f &&
                 tres.telemetry.effective_temperature > 0.0f,
                 "eff_temp must never clamp positive temperature to 0.0f");
    }

    // 4. Repetition watchdog stops on periodic cycle
    {
        engine.reset_context();
        CycleForcingConstraint cyc({10, 11});
        GenerateRequest wreq;
        wreq.prompt_tokens = {1, 2, 3, 4};
        wreq.sampling.max_new_tokens = 24;
        wreq.sampling.temperature = 0.0f;
        wreq.sampling.enable_repetition_watchdog = true;
        wreq.sampling.enable_speculative_lookup = false;
        wreq.logit_constraint = &cyc;
        const auto wres = engine.generate(wreq);
        PA_CHECK(wres.stopped_on_repetition,
                 "Repetition watchdog must set stopped_on_repetition on periodic cycle");
    }

    // 5. ILogitConstraint mock: forcing, masking, accept, is_complete, snapshot/restore
    {
        engine.reset_context();
        MockGrammarConstraint gc({12, 13, 14}, {20, 21, 22});
        gc.set_terminal_after(6);
        GenerateRequest greq;
        greq.prompt_tokens = {1, 2, 3, 4, 12, 13, 14, 20};
        greq.sampling.max_new_tokens = 12;
        greq.sampling.temperature = 0.0f;
        greq.sampling.force_loop_depth = 1;
        greq.sampling.enable_speculative_lookup = true;
        greq.sampling.speculative_draft_tokens = 3;
        greq.sampling.enable_repetition_watchdog = false;
        greq.logit_constraint = &gc;
        const auto gres = engine.generate(greq);
        PA_CHECK(gres.generated_tokens.size() == 6 &&
                 gres.generated_tokens[0] == 12 &&
                 gres.generated_tokens[1] == 13 &&
                 gres.generated_tokens[2] == 14,
                 "Grammar constraint must emit forced prefix tokens verbatim");
        bool valid_tail = true;
        for (size_t i = 3; i < gres.generated_tokens.size(); ++i) {
            const int32_t t = gres.generated_tokens[i];
            valid_tail = valid_tail && (t == 20 || t == 21 || t == 22);
        }
        PA_CHECK(valid_tail && gres.stopped_on_eos && gc.is_complete(),
                 "Grammar constraint tail must stay in allowed subset and reach terminal state");
        PA_CHECK(gres.telemetry.forced_grammar_tokens >= 3u,
                 "forced_grammar_tokens must count forced grammar tokens");

        // Verify snapshot/restore across speculative prompt-lookup rollback
        engine.reset_context();
        ChoiceThenForceConstraint ctf({20, 21, 22}, 10);
        GenerateRequest sreq;
        sreq.prompt_tokens = {20, 21, 22, 20, 21, 22, 20, 21};
        sreq.sampling.max_new_tokens = 10;
        sreq.sampling.temperature = 0.0f;
        sreq.sampling.force_loop_depth = 1;
        sreq.sampling.enable_speculative_lookup = true;
        sreq.sampling.speculative_draft_tokens = 3;
        sreq.sampling.enable_repetition_watchdog = false;
        sreq.logit_constraint = &ctf;
        const auto sres = engine.generate(sreq);
        bool all_allowed = !sres.generated_tokens.empty();
        for (int32_t t : sres.generated_tokens) {
            all_allowed = all_allowed && (t == 20 || t == 21 || t == 22);
        }
        PA_CHECK(all_allowed && ctf.restores > 0,
                 "Speculative constraint decode must keep grammar-valid tokens and invoke restore()");
    }

    // 6. Greedy Prompt-Lookup Speculative Decoding BIT-FOR-BIT identical to non-speculative (L1 & L2)
    {
        for (int depth : {1, 2}) {
            const std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 5, 6, 7, 8};
            auto make_req = [&](bool spec) {
                GenerateRequest r;
                r.prompt_tokens = prompt;
                r.sampling.max_new_tokens = 18;
                r.sampling.temperature = 0.0f;
                r.sampling.force_loop_depth = depth;
                r.sampling.repetition_penalty = 1.0f;
                r.sampling.dry_multiplier = 0.0f;
                r.sampling.enable_repetition_watchdog = false;
                r.sampling.enable_evc_loop = false;
                r.sampling.dola_alpha = 0.0f;
                r.sampling.enable_speculative_lookup = spec;
                r.sampling.speculative_draft_tokens = 4;
                return r;
            };
            engine.reset_context();
            const auto r_nospec = engine.generate(make_req(false));
            engine.reset_context();
            const auto r_spec = engine.generate(make_req(true));
            PA_CHECK(r_nospec.generated_tokens == r_spec.generated_tokens,
                     "Greedy speculative decode must be BIT-FOR-BIT identical for L" + std::to_string(depth));
        }
    }

    // 7. Guarded force_loop_depth = 3 runs cleanly with finite logits and zero corruption of slot 0
    {
        engine.reset_context();
        const float* l1 = engine.forward_token(42, 1, true);
        PA_CHECK(l1 != nullptr, "Canonical slot-0 reference forward_token");
        std::vector<float> ref_l1(l1, l1 + V);

        engine.reset_context();
        const float* l3 = engine.forward_token(42, 3, true);
        PA_CHECK(l3 != nullptr, "Guarded force_loop_depth=3 forward_token");
        bool all_fin = true;
        for (size_t i = 0; i < V; ++i) all_fin = all_fin && std::isfinite(l3[i]);
        PA_CHECK(all_fin, "force_loop_depth=3 logits must be all finite");

        // Verify slot 0 KV entry matches pure L1 pass (no canonical slot-0 corruption!)
        const float *k1 = nullptr, *v1 = nullptr, *k3 = nullptr, *v3 = nullptr;
        int64_t lp = 0;
        int ep = 0;
        engine.reset_context();
        (void)engine.forward_token(42, 1, false);
        PA_CHECK(engine.kv_ring().get_entry(1, 0, 0, k1, v1, lp, ep), "Get L1 slot-0 KV");
        std::vector<float> k1_copy(k1, k1 + engine.kv_ring().kv_dim());
        std::vector<float> v1_copy(v1, v1 + engine.kv_ring().kv_dim());

        engine.reset_context();
        (void)engine.forward_token(42, 3, false);
        PA_CHECK(engine.kv_ring().get_entry(1, 0, 0, k3, v3, lp, ep), "Get L3 slot-0 KV");
        bool slot0_exact = true;
        for (size_t i = 0; i < k1_copy.size(); ++i) {
            slot0_exact = slot0_exact && (k1_copy[i] == k3[i]) && (v1_copy[i] == v3[i]);
        }
        PA_CHECK(slot0_exact, "Guarded depth=3 must NOT corrupt canonical KV slot 0");
    }

    // 8. Sparse APC-DoLa (dola_alpha = 0.2f) triggers and produces finite valid tokens
    {
        engine.reset_context();
        GenerateRequest dreq;
        dreq.prompt_tokens = {1, 2, 3, 4, 5, 6};
        dreq.sampling.max_new_tokens = 6;
        dreq.sampling.temperature = 0.0f;
        dreq.sampling.force_loop_depth = 2;
        dreq.sampling.dola_alpha = 0.2f;
        dreq.sampling.enable_speculative_lookup = false;
        const auto dres = engine.generate(dreq);
        bool valid_toks = !dres.generated_tokens.empty();
        for (int32_t t : dres.generated_tokens) {
            valid_toks = valid_toks && (t >= 0 && static_cast<size_t>(t) < V);
        }
        PA_CHECK(dres.telemetry.dola_triggers > 0 && valid_toks,
                 "Sparse APC-DoLa must trigger (dola_triggers > 0) and emit valid tokens");
    }

    engine.unload();
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
}

} // namespace

int main() {
    test_pool_completion();
    test_quant_kernels();
    test_tokenizer();
    test_engine_kv_lora_ml();
    test_pillar_a_quant_regressions();
    test_pillar_a_lora_regressions();
    test_pillar_a_kv_ring_regressions();
    test_pillar_a_neural_and_dynamic_ml_regressions();
    test_pillar_a_engine_decoding_regressions();

    if (g_failures == 0) {
        std::cout << "[PASS] All YAVER inference, SIMD, tokenizer, KV ring, LoRA, neural engine, and DynamicML tests passed. (Pillar A assertions: "
                  << g_pa_assertions << ")\n";
        return 0;
    }
    std::cerr << "[FAIL] Total failures: " << g_failures
              << " (Pillar A assertions: " << g_pa_assertions << ")\n";
    return 1;
}
