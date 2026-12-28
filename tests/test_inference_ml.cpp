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

} // namespace

int main() {
    test_pool_completion();
    test_quant_kernels();
    test_tokenizer();
    test_engine_kv_lora_ml();

    if (g_failures == 0) {
        std::cout << "[PASS] All YAVER inference, SIMD, tokenizer, KV ring, LoRA, neural engine, and DynamicML tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] Total failures: " << g_failures << "\n";
    return 1;
}
