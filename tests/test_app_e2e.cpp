#include "app/yaver_app.hpp"
#include "app/turn_outcome.hpp"
#include "model/quant_avx2.hpp"
#include "model/yvr_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <sqlite3.h>
#include <string>
#include <vector>

using namespace yaver;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n"; \
            ++g_failures;                                                                   \
        }                                                                                   \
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
    vocab[256] = "<|bos|>";
    vocab[257] = "<|im_start|>";
    vocab[258] = "<|im_end|>";

    std::vector<std::pair<uint32_t, std::string>> specials = {
        {256, "<|bos|>"},
        {257, "<|im_start|>"},
        {258, "<|im_end|>"},
    };

    std::vector<uint8_t> buf;
    append_u32(buf, YVR_TOKENIZER_MAGIC);
    append_u32(buf, vocab_size);
    append_u32(buf, 0u);
    append_u32(buf, static_cast<uint32_t>(specials.size()));
    for (const auto& s : vocab) {
        append_u16(buf, static_cast<uint16_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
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

bool write_tiny_yvr(const std::string& path, uint32_t vocab = 288, uint32_t h = 64,
                    uint32_t ffn = 128, uint32_t layers = 4, uint32_t heads = 2,
                    uint32_t kv_heads = 1, uint32_t head_dim = 32) {
    std::mt19937 rng(7);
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
        tensors.push_back({p + "in_norm", YvrDType::F32, {h}, make_f32_bytes(std::vector<float>(h, 1.0f))});
        tensors.push_back({p + "post_norm", YvrDType::F32, {h}, make_f32_bytes(std::vector<float>(h, 1.0f))});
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

    tensors.push_back({"loop.step_embed", YvrDType::F32, {2, h}, make_f32_bytes(rand_vec(2 * h, 0.05f, rng))});
    tensors.push_back({"loop.gate_alpha", YvrDType::F32, {h}, make_f32_bytes(std::vector<float>(h, 0.5f))});
    tensors.push_back({"loop.bridge_norm", YvrDType::F32, {h}, make_f32_bytes(std::vector<float>(h, 1.0f))});
    tensors.push_back({"loop.bridge_down", YvrDType::F32, {bridge_dim, h}, make_f32_bytes(rand_vec(bridge_dim * h, 0.1f, rng))});
    tensors.push_back({"loop.bridge_up", YvrDType::F32, {h, bridge_dim}, make_f32_bytes(rand_vec(h * bridge_dim, 0.1f, rng))});

    tensors.push_back({"eng.router.w1", YvrDType::F32, {16, eng_in}, make_f32_bytes(rand_vec(16 * eng_in, 0.05f, rng))});
    tensors.push_back({"eng.router.b1", YvrDType::F32, {16}, make_f32_bytes(std::vector<float>(16, 0.0f))});
    tensors.push_back({"eng.router.w2", YvrDType::F32, {10, 16}, make_f32_bytes(rand_vec(10 * 16, 0.05f, rng))});
    tensors.push_back({"eng.router.b2", YvrDType::F32, {10}, make_f32_bytes(std::vector<float>(10, 0.0f))});
    tensors.push_back({"eng.loop.w1", YvrDType::F32, {16, eng_in}, make_f32_bytes(rand_vec(16 * eng_in, 0.05f, rng))});
    tensors.push_back({"eng.loop.b1", YvrDType::F32, {16}, make_f32_bytes(std::vector<float>(16, 0.0f))});
    tensors.push_back({"eng.loop.w2", YvrDType::F32, {1, 16}, make_f32_bytes(rand_vec(16, 0.05f, rng))});
    tensors.push_back({"eng.loop.b2", YvrDType::F32, {1}, make_f32_bytes(std::vector<float>(1, 0.1f))});
    tensors.push_back({"eng.telemetry.w1", YvrDType::F32, {16, eng_in}, make_f32_bytes(rand_vec(16 * eng_in, 0.05f, rng))});
    tensors.push_back({"eng.telemetry.b1", YvrDType::F32, {16}, make_f32_bytes(std::vector<float>(16, 0.0f))});
    tensors.push_back({"eng.telemetry.w2", YvrDType::F32, {4, 16}, make_f32_bytes(rand_vec(4 * 16, 0.05f, rng))});
    tensors.push_back({"eng.telemetry.b2", YvrDType::F32, {4}, make_f32_bytes(std::vector<float>(4, 0.0f))});

    const std::string meta = R"({"name":"yaver-e2e-tiny"})";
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
    hdr.max_context = 256;
    hdr.sink_tokens = 4;
    hdr.rms_norm_eps = 1e-6f;
    hdr.rope_theta = 5000000.0f;
    hdr.no_rope_layers[0] = 1;
    hdr.no_rope_layers[1] = 1;
    hdr.no_rope_layers[2] = 1;
    hdr.no_rope_layers[3] = 0;
    hdr.loop_start_layer = 1;
    hdr.loop_end_layer = 3;
    hdr.max_loop_steps = 2;
    hdr.bos_id = 256;
    hdr.eos_id = 258;
    hdr.im_start_id = 257;
    hdr.im_end_id = 258;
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

bool write_tiny_ylora(const std::string& path, const std::string& name, uint32_t rank = 8,
                      float alpha = 16.0f, uint32_t layers = 4, uint32_t h = 64,
                      uint32_t ffn = 128, uint32_t q_dim = 64, uint32_t kv_dim = 32) {
    std::mt19937 rng(99);
    struct ProjSpec { const char* name; uint32_t out_d; uint32_t in_d; };
    const ProjSpec specs[] = {
        {"q_proj", q_dim, h}, {"k_proj", kv_dim, h}, {"v_proj", kv_dim, h},
        {"o_proj", h, q_dim}, {"gate_proj", ffn, h}, {"up_proj", ffn, h},
        {"down_proj", h, ffn},
    };
    std::vector<SynthTensor> tensors;
    for (uint32_t l = 0; l < layers; ++l) {
        for (const auto& sp : specs) {
            const std::string base = "L" + std::to_string(l) + "." + sp.name;
            auto A = rand_vec(static_cast<size_t>(rank) * sp.in_d, 0.1f, rng);
            auto B = rand_vec(static_cast<size_t>(sp.out_d) * rank, 0.1f, rng);
            tensors.push_back({base + ".A", YvrDType::Q8_0, {rank, sp.in_d},
                               make_q8_bytes(A, static_cast<int>(sp.in_d))});
            tensors.push_back({base + ".B", YvrDType::Q8_0, {sp.out_d, rank},
                               make_q8_bytes_padded(B, static_cast<int>(sp.out_d), static_cast<int>(rank))});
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
    std::strncpy(hdr.description, "Synthetic E2E LoRA", sizeof(hdr.description) - 1);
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

std::string capture_stdout(auto fn) {
    std::ostringstream oss;
    auto* prev = std::cout.rdbuf(oss.rdbuf());
    fn();
    std::cout.rdbuf(prev);
    return oss.str();
}

void test_cli_parse() {
    std::string err;
    app::AppOptions opts;
    char a0[] = "yaver";
    char a1[] = "--threads";
    char a2[] = "16";
    char a3[] = "--no-voice";
    char a4[] = "--prompt";
    char a5[] = "hello";
    char* argv[] = {a0, a1, a2, a3, a4, a5};
    CHECK(app::YaverApp::parse_cli(6, argv, opts, &err), "parse_cli should succeed");
    CHECK(opts.num_threads == 6, "threads should be clamped to 6");
    CHECK(opts.no_voice, "--no-voice should be set");
    CHECK(opts.prompt == "hello", "--prompt value mismatch");
}

void test_self_check(const std::string& data_dir) {
    app::AppOptions opts;
    opts.data_dir = data_dir;
    opts.model_path = data_dir + "/no_model_here.yvr";
    opts.disable_audio = true;
    opts.check_self = true;
    app::YaverApp app(opts);
    int rc = 1;
    const std::string out = capture_stdout([&]() { rc = app.run(); });
    CHECK(rc == 0, "--check-self exit code must be 0");
    CHECK(out.find("model:") != std::string::npos, "self-check missing model");
    CHECK(out.find("dynamic_ml:") != std::string::npos, "self-check missing dynamic_ml");
    CHECK(out.find("memory:") != std::string::npos, "self-check missing memory");
    CHECK(out.find("connectivity:") != std::string::npos, "self-check missing connectivity");
    CHECK(out.find("tools:") != std::string::npos, "self-check missing tools");
    CHECK(out.find("tts:") != std::string::npos, "self-check missing tts");
    CHECK(out.find("tui:") != std::string::npos, "self-check missing tui");
}

void test_continuous_persistence_and_commands(const std::string& data_dir) {
    uint64_t bandit_updates_before = 0;
    {
        app::AppOptions opts;
        opts.data_dir = data_dir;
        opts.model_path = data_dir + "/no_model_here.yvr";
        opts.disable_audio = true;
        app::YaverApp app(opts);
        std::string err;
        CHECK(app.init(&err), "app1 init failed: " + err);

        // Fresh Jarvis defaults to voice ON
        CHECK(app.tts().is_enabled(), "voice must default to ON");

        const std::string help_out = app.process_input("/help");
        CHECK(help_out.find("/sandbox") != std::string::npos, "/help missing /sandbox");

        const std::string docs_out = app.process_input("/docs");
        CHECK(docs_out.find("identity.md") != std::string::npos, "/docs missing identity.md");

        const std::string doc_read = app.process_input("/docs read identity.md");
        CHECK(!doc_read.empty(), "/docs read identity.md should return content");

        const std::string v_off = app.process_input("/voice off");
        CHECK(v_off.find("disabled") != std::string::npos && !app.tts().is_enabled(), "/voice off failed");

        const std::string v_on = app.process_input("/voice on");
        CHECK(v_on.find("enabled") != std::string::npos && app.tts().is_enabled(), "/voice on failed");

        const std::string v_off_final = app.process_input("/voice off");
        CHECK(!app.tts().is_enabled() && !v_off_final.empty(), "second /voice off failed");

        const std::string ml_out = app.process_input("/ml list");
        CHECK(ml_out.find("RidgeIntentCalibrator") != std::string::npos, "/ml list missing plugin 0");
        CHECK(app.process_input("/ml disable 0").find("disabled") != std::string::npos, "/ml disable failed");
        CHECK(app.process_input("/ml enable 0").find("enabled") != std::string::npos, "/ml enable failed");

        const std::string loop_out = app.process_input("/loop 2");
        CHECK(loop_out.find("L2") != std::string::npos && app.force_loop_depth() == 2, "/loop 2 failed");

        const std::string status_out = app.process_input("/status");
        CHECK(status_out.find("YAVER Status") != std::string::npos, "/status failed");

        const std::string mem_out = app.process_input("/memory stats");
        CHECK(mem_out.find("lifetime_turns") != std::string::npos, "/memory stats failed");

        // Run a direct no-weights turn so turn history is persisted
        const std::string turn_out = app.process_input("Remember that my favorite color is emerald");
        CHECK(turn_out.find("no-weights mode") != std::string::npos, "expected graceful no-weights response");

        // Exercise direct tool via /sandbox run echo
        const std::string sb_ok = app.process_input("/sandbox run echo yaver_ok");
        CHECK(sb_ok.find("yaver_ok") != std::string::npos, "/sandbox run echo failed: " + sb_ok);

        // Delete-shield MUST hard-block rm -rf and return manual command
        const std::string sb_del = app.process_input("/sandbox run rm -rf /tmp/foo");
        CHECK(sb_del.find("DELETE BLOCKED") != std::string::npos, "Delete-shield failed to block rm -rf: " + sb_del);
        CHECK(sb_del.find("rm -rf") != std::string::npos, "Delete-shield missing manual command: " + sb_del);

        // Update bandit directly and save on shutdown
        std::array<float, ml::LinUCBControllerBandit::CTX_DIM> ctx{};
        ctx[0] = 1.0f;
        app.engine().dynamic_ml().bandit().update(1, ctx, 0.9f);
        bandit_updates_before = app.engine().dynamic_ml().bandit().total_updates();
        CHECK(bandit_updates_before >= 1, "bandit update should increment counter");

        app.shutdown();
    }

    // Reopen brand new YaverApp on SAME data_dir and verify continuous persistence
    {
        app::AppOptions opts;
        opts.data_dir = data_dir;
        opts.model_path = data_dir + "/no_model_here.yvr";
        opts.disable_audio = true;
        app::YaverApp app2(opts);
        std::string err;
        CHECK(app2.init(&err), "app2 init failed: " + err);

        CHECK(!app2.tts().is_enabled(), "persisted /voice off must survive restart");
        CHECK(app2.force_loop_depth() == 2, "persisted /loop 2 must survive restart");
        CHECK(app2.memory()->lifetime_turns() >= 2, "persisted lifetime turns must survive restart");
        CHECK(app2.engine().dynamic_ml().bandit().total_updates() == bandit_updates_before,
              "persisted LinUCB bandit updates must survive restart");

        const auto recent = app2.memory()->get_recent_turns(10);
        bool saw_user_turn = false;
        for (const auto& t : recent) {
            if (t.content.find("emerald") != std::string::npos) saw_user_turn = true;
        }
        CHECK(saw_user_turn, "recent turn history must survive restart");

        const std::string mem_search = app2.process_input("/memory search emerald");
        CHECK(mem_search.find("emerald") != std::string::npos, "/memory search should recall persisted turn");

        const std::string docs_out = app2.process_input("/docs list");
        CHECK(docs_out.find("active_context.md") != std::string::npos, "living docs must survive restart");

        // Restore voice ON so default state stays verified
        app2.process_input("/voice on");
        CHECK(app2.tts().is_enabled(), "/voice on failed on app2");
        app2.shutdown();
    }
}

void test_personal_recall(const std::string& data_dir) {
    app::AppOptions opts;
    opts.model_path = data_dir + "/absent.yvr";
    opts.data_dir = data_dir;
    opts.no_voice = true;
    opts.disable_audio = true;
    {
        app::YaverApp app(opts);
        CHECK(app.init(), "Memory-only fixture must start");
        app.process_input("Call me River.");
        app.process_input("Correction: call me İpek.");
        app.process_input("I am working on Finch.");
        CHECK(app.process_input("What should you call me?") == "You asked me to call you İpek.",
              "Current preferred name must be available without weights");
        CHECK(app.process_input("What should you call me? Also run a command.").find("no-weights") != std::string::npos,
              "A multi-part task must not trigger a direct lookup");
        const auto& encoder = app.knowledge().semantic_encoder();
        if (encoder.valid()) {
            std::vector<float> v;
            CHECK(encoder.encode_query("I am working on Finch.", v), "Expected a usable query vector");
            const auto hits = app.memory()->search_memory("unmatchedkey", v, 3);
            CHECK(!hits.empty() && hits.front().cosine_score > .99 && hits.front().content.find("Finch") != std::string::npos,
                  "Live app must persist semantic turn vectors");
        }
    }
    app::YaverApp reopened(opts);
    CHECK(reopened.init(), "Memory-only fixture must reopen");
    CHECK(reopened.process_input("What's my name?") == "You asked me to call you İpek.",
          "Name recall after restart");
    CHECK(reopened.process_input("What is my current project?") == "You told me you were working on Finch.",
          "Project recall after restart");
    CHECK(reopened.engine().dynamic_ml().bandit().total_updates() == 0,
          "Direct lookup must not invent model feedback");
}

void test_tool_outcome() {
    app::ToolOutcome step;
    tools::ToolResult denial;
    denial.denied = true;
    bool ok = true;
    int streak = 0;
    step.record(denial, ok, streak);
    CHECK(ok && streak == 0 && step.reward() == 0.0f, "A refusal must not count as an error");
    tools::ToolResult failed;
    failed.ok = false;
    step.record(failed, ok, streak);
    step.record(denial, ok, streak);
    CHECK(!ok && streak == 1 && step.reward() < 0, "A refusal cannot hide an earlier tool error");
    app::ToolOutcome turn;
    turn.merge(step);
    app::ToolOutcome success;
    tools::ToolResult result;
    result.ok = true;
    success.record(result, ok, streak);
    turn.merge(success);
    CHECK(ok && streak == 0 && success.reward() > 0 && turn.reward() < 0, "Separate step and turn credit");
    app::ToolOutcome blocked;
    denial.blocked_delete = true;
    blocked.record(denial, ok, streak);
    CHECK(blocked.reward() < 0, "Never reward a blocked deletion");
}

void test_synthetic_model_prompt_e2e(const std::string& tmp_root) {
    const fs::path model_dir = fs::path(tmp_root) / "models";
    const fs::path loras_dir = model_dir / "loras";
    const fs::path data_dir = fs::path(tmp_root) / "data_model";
    fs::create_directories(loras_dir);

    const std::string yvr_path = (model_dir / "tiny_yaver.yvr").string();
    const std::string ylora_path = (loras_dir / "tools.ylora").string();
    CHECK(write_tiny_yvr(yvr_path), "failed to write synthetic .yvr");
    CHECK(write_tiny_ylora(ylora_path, "tools"), "failed to write synthetic .ylora");

    app::AppOptions opts;
    opts.model_path = yvr_path;
    opts.loras_dir = loras_dir.string();
    opts.data_dir = data_dir.string();
    opts.disable_audio = true;
    opts.num_threads = 2;
    opts.prompt = "Hello YAVER, verify your subsystems.";

    app::YaverApp app(opts);
    std::string err;
    CHECK(app.init(&err), "model app init failed: " + err);
    CHECK(app.engine().is_ready(), "synthetic .yvr must load into READY state");
    CHECK(app.engine().loras().adapter_count() == 1, "sibling .ylora must auto-load");

    int rc = 1;
    const std::string out = capture_stdout([&]() { rc = app.run(); });
    CHECK(rc == 0, "--prompt mode exit code must be 0");
    CHECK(app.memory()->lifetime_turns() >= 2, "--prompt mode must persist user+assistant turns");
    CHECK(app.engine().dynamic_ml().bandit().total_updates() >= 1,
          "--prompt mode post-turn hook must update LinUCB bandit");
    const auto before = app.engine().dynamic_ml().bandit().total_updates();
    app::YaverApp older(opts);
    CHECK(older.init(&err), "Concurrent older client init");
    {
        app::YaverApp resumed(opts);
        CHECK(resumed.init(&err), "Feedback restart init");
        CHECK(resumed.process_input("/feedback good").find("Reply rated good") != std::string::npos &&
              resumed.engine().dynamic_ml().bandit().total_updates() == before + 1,
              "Feedback across restarts must use the last durable reply");
        resumed.shutdown();
    }
    older.shutdown();
    {
        app::YaverApp resumed(opts);
        CHECK(resumed.init(&err), "Duplicate feedback restart init");
        CHECK(resumed.process_input("/feedback bad").find("already rated") != std::string::npos &&
              resumed.engine().dynamic_ml().bandit().total_updates() == before + 1,
              "Duplicate rating must remain blocked after another restart");
        resumed.shutdown();
    }
    (void)out;
}

void test_live_followup_kb_popup_and_cpu_modes(const std::string& tmp_root) {
    const fs::path model_dir = fs::path(tmp_root) / "models_live";
    const fs::path loras_dir = model_dir / "loras";
    const fs::path data_dir = fs::path(tmp_root) / "data_live";
    const fs::path ws_dir = fs::path(tmp_root) / "ws_live";
    fs::create_directories(loras_dir);
    fs::create_directories(ws_dir);

    const std::string yvr_path = (model_dir / "tiny_yaver.yvr").string();
    const std::string ylora_path = (loras_dir / "tools.ylora").string();
    CHECK(write_tiny_yvr(yvr_path), "failed to write synthetic .yvr for live-merge test");
    CHECK(write_tiny_ylora(ylora_path, "tools"), "failed to write synthetic .ylora for live-merge test");

    // Verify new CLI flags parse cleanly
    {
        char a0[] = "yaver";
        char a1[] = "--cpu-mode";
        char a2[] = "eco";
        char a3[] = "--kb";
        char a4[] = "data/library04Kn0wledge.ykb";
        char* argv[] = {a0, a1, a2, a3, a4};
        app::AppOptions parsed;
        std::string perr;
        CHECK(app::YaverApp::parse_cli(5, argv, parsed, &perr), "parse_cli --cpu-mode/--kb failed: " + perr);
        CHECK(parsed.cpu_mode == CpuMode::ECO, "--cpu-mode eco must parse to CpuMode::ECO");
        CHECK(parsed.kb_path == "data/library04Kn0wledge.ykb", "--kb path must be captured");
    }

    app::AppOptions opts;
    opts.model_path = yvr_path;
    opts.loras_dir = loras_dir.string();
    opts.data_dir = data_dir.string();
    opts.workspace_root = ws_dir.string();
    opts.disable_audio = true;
    opts.no_voice = true;
    opts.num_threads = 2;
    opts.cpu_mode = CpuMode::BALANCED;

    app::YaverApp app(opts);
    std::string err;
    CHECK(app.init(&err), "live-merge app init failed: " + err);
    CHECK(app.cpu_mode() == CpuMode::BALANCED, "default cpu_mode must be BALANCED");

    // Capture popup events deterministically without requiring GUI window interaction
    std::vector<popup::PopupEvent> pop_events;
    app.popups().set_test_sink([&](const popup::PopupEvent& ev) { pop_events.push_back(ev); });

    // Test /cpu, /kb, /popup slash commands
    const std::string cpu_out = app.process_input("/cpu eco");
    CHECK(app.cpu_mode() == CpuMode::ECO && cpu_out.find("eco") != std::string::npos,
          "/cpu eco must switch to CpuMode::ECO");
    (void)app.process_input("/cpu balanced");
    CHECK(app.cpu_mode() == CpuMode::BALANCED, "/cpu balanced must restore BALANCED");

    const std::string kb_stats = app.process_input("/kb stats");
    CHECK(kb_stats.find("library04Kn0wledge") != std::string::npos, "/kb stats must mention library04Kn0wledge");

    const std::string tpl_out = app.process_input("/popup templates");
    CHECK(tpl_out.find("capital") != std::string::npos || tpl_out.find("template") != std::string::npos,
          "/popup templates must list curated templates");

    auto& bandit = app.engine().dynamic_ml().bandit();
    const auto before_cancel = bandit.total_updates();
    const auto obs_before = app.bg_ml().snapshot()->observations;
    app.submit_live_followup("stop");
    (void)app.process_input("This generation will be cancelled");
    CHECK(bandit.total_updates() == before_cancel && app.bg_ml().snapshot()->observations == obs_before,
          "Cancelled prefill must not update either learner");
    CHECK(app.process_input("/feedback good").find("No eligible") != std::string::npos,
          "An aborted turn cannot receive credit");
    app.process_input("/ml disable 4");
    (void)app.process_input("Hello");
    CHECK(bandit.total_updates() == before_cancel, "Disabled bandit cannot learn a default arm");
    app.process_input("/ml enable 4");

    // Test ephemeral popup auto-assist via natural prompt (zero standalone files on disk, retained in memory)
    (void)app.process_input("write and open a small quick tool for highlighting capital letters in a text");
    CHECK(!pop_events.empty() && pop_events.front().type == popup::FrameType::LOAD_HTML,
          "natural popup prompt must render an ephemeral HTML popup");
    CHECK(app.memory()->get_recent_popups(5).size() >= 1,
          "ephemeral popup must be recorded in continuous JarvisMemory");
    bool disk_html_leak = false;
    for (const auto& ent : fs::recursive_directory_iterator(ws_dir)) {
        if (ent.is_regular_file() && ent.path().extension() == ".html") disk_html_leak = true;
    }
    CHECK(!disk_html_leak, "ephemeral popup must leave zero standalone .html files in workspace");

    const auto current = app.memory()->get_recent_turns(1).front();
    json::Value receipt;
    CHECK(json::parse(current.metadata, receipt, nullptr) &&
          receipt.at("routing_features").as_array().size() == NeuralEngines::NUM_FEATURES,
          "Persist exact routing features for the last model reply");
    const auto telemetry = app.engine().telemetry();
    if (receipt.at("routing_features").as_array().size() == NeuralEngines::NUM_FEATURES) {
        for (size_t i = 0; i < telemetry.routing_features.size(); ++i) {
            CHECK(std::fabs(receipt.at("routing_features")[i].as_number() - telemetry.routing_features[i]) < 1e-5,
                  "Stored context differs from actual routing features");
        }
    }
    const auto count = bandit.total_updates();
    const auto snap = app.bg_ml().snapshot();
    CHECK(app.process_input("/feedback").find("First reference") != std::string::npos,
          "Identify the exact reference before rating it");
    CHECK(app.process_input("/feedback good extra").find("Rate the last") != std::string::npos &&
          bandit.total_updates() == count, "Invalid feedback must have no effect");
    CHECK(app.process_input("/feedback bad").find("Reply rated bad") != std::string::npos &&
          bandit.total_updates() == count + 1, "One explicit negative reward");
    CHECK(app.process_input("/feedback good").find("already rated") != std::string::npos &&
          bandit.total_updates() == count + 1, "Duplicate feedback must be ignored");
    memory::LearningState after_rating;
    CHECK(app.memory()->load_learning_state(after_rating) && after_rating.revision > 0, "Durable learner");
    CHECK(!app.memory()->save_learning_state(after_rating, &current, "{}"), "Reject stale feedback receipts");
    const auto updated = app.memory()->get_recent_turns(1).front();
    --after_rating.revision;
    CHECK(!app.memory()->save_learning_state(after_rating, &updated, "{}") &&
          app.memory()->get_recent_turns(1).front().metadata == updated.metadata,
          "Stale learner cannot overwrite newer weights or consume a rating");
    CHECK(app.bg_ml().snapshot()->source_priors == snap->source_priors, "Answer rating leaves retrieval alone");
    // Force a database failure after the metadata update, before the model commit.
    sqlite3* db = nullptr;
    const auto database = (data_dir / "mind.db").string();
    CHECK(sqlite3_open(database.c_str(), &db) == SQLITE_OK, "Open feedback fixture");
    CHECK(sqlite3_exec(db, "CREATE TRIGGER fail_rating BEFORE UPDATE ON learning_state "
        "BEGIN SELECT RAISE(ABORT,'fixture'); END", nullptr, nullptr, nullptr) == SQLITE_OK,
        "Install transient checkpoint failure");
    const auto replay_size = app.bg_ml().to_json().at("replay").as_array().size();
    CHECK(app.process_input("/feedback source good").find("Could not record") != std::string::npos,
          "A rejected checkpoint surfaces the error");
    CHECK(app.bg_ml().snapshot()->source_priors == snap->source_priors &&
          app.bg_ml().to_json().at("replay").as_array().size() == replay_size &&
          app.memory()->get_recent_turns(1).front().metadata == updated.metadata,
          "A failed rating leaves neither a receipt nor an in-memory training sample");
    CHECK(sqlite3_exec(db, "DROP TRIGGER fail_rating", nullptr, nullptr, nullptr) == SQLITE_OK,
          "Release the simulated write failure");
    sqlite3_close(db);
    CHECK(app.process_input("/feedback source good").find("Reference rated good") != std::string::npos,
          "Rate the injected reference independently");
    const auto rated = app.bg_ml().snapshot();
    CHECK(rated->knowledge_weight > snap->knowledge_weight && rated->observations == snap->observations &&
          bandit.total_updates() == count + 1, "Reference update must not fabricate a generation");
    CHECK(app.process_input("/feedback source bad").find("already rated") != std::string::npos,
          "No second rating for the same reference");
    CHECK(fs::exists(app.memory()->reranker_state_path()), "Reference model saved immediately");

    // Test SOTA live non-blocking follow-up submission + merge (without crashing or corrupting KV!)
    app.submit_live_followup("Also highlight digits and switch to dark mode");
    const std::string merged_reply = app.process_input("Build a quick text analyzer");
    (void)merged_reply;
    CHECK(app.engine().kv_ring().is_initialized(), "KV ring remains valid after live follow-up merge");
    const auto turns = app.memory()->get_recent_turns(20);
    bool saw_followup = false;
    for (const auto& t : turns) {
        if (t.content.find("Also highlight digits") != std::string::npos) saw_followup = true;
    }
    CHECK(saw_followup, "live follow-up must be persisted in JarvisMemory");

    // Test RoboticTTS::reset_parser_state recovers cleanly from mid-tag abort
    app.tts().set_enabled(true);
    app.tts().feed_token("<think>half-finished thought that got aborted");
    app.tts().reset_parser_state();
    app.tts().feed_token("Fresh speech works cleanly now.");
    app.tts().flush();
    app.tts().wait_idle(1000);
    CHECK(app.tts().stats().clauses_synthesized >= 1,
          "RoboticTTS::reset_parser_state must recover from mid-<think> abort");

    // Test /loop 3 & 4 persistence, /yun read-only offline command, deterministic math fast-path,
    // and normal follow-up live popup patching!
    CHECK(app.process_input("/loop 3").find("3") != std::string::npos && app.force_loop_depth() == 3,
          "/loop 3 sets depth to 3");
    CHECK(app.process_input("/loop 4").find("4") != std::string::npos && app.force_loop_depth() == 4,
          "/loop 4 sets depth to 4");
    CHECK(app.process_input("/loop auto").find("auto") != std::string::npos && app.force_loop_depth() == 0,
          "/loop auto restores adaptive loop depth");

    const std::string yun_st = app.process_input("/yun status");
    CHECK(yun_st.find("read-only") != std::string::npos || yun_st.find("READ-ONLY") != std::string::npos,
          "/yun status reports read-only mode");

    const std::string math_out = app.process_input("what is 15% of 240?");
    CHECK(math_out.find("36") != std::string::npos,
          "Deterministic math fast-path solves 15% of 240 = 36 accurately");

    // Open a popup in test_sink mode, then send a normal follow-up tweak turn to verify live patching
    std::vector<popup::PopupEvent> pop_evts;
    app.popups().set_test_sink([&](const popup::PopupEvent& ev) { pop_evts.push_back(ev); });
    const std::string pop_open = app.process_input("/popup open data-chart-studio");
    CHECK(pop_open.find("Opened") != std::string::npos && app.popups().open_count() >= 1,
          "/popup open data-chart-studio opens upgraded chart studio");
    const size_t before_patch_evts = pop_evts.size();
    const std::string patch_reply = app.process_input("switch to dark mode");
    CHECK(pop_evts.size() > before_patch_evts && pop_evts.back().type == popup::FrameType::EVAL_JS &&
          (patch_reply.find("Patched") != std::string::npos || patch_reply.find("patched") != std::string::npos ||
           patch_reply.find("Updated") != std::string::npos),
          "Normal follow-up turn live-patches active popup via EVAL_JS");
    app.popups().close_all();

    app.shutdown();
}

} // namespace

int main() {
    const fs::path tmp_root = fs::temp_directory_path() / ("yaver_e2e_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    test_cli_parse();
    test_self_check((tmp_root / "data_self").string());
    test_continuous_persistence_and_commands((tmp_root / "data_persist").string());
    test_personal_recall((tmp_root / "personal").string());
    test_tool_outcome();
    test_synthetic_model_prompt_e2e(tmp_root.string());
    test_live_followup_kb_popup_and_cpu_modes(tmp_root.string());

    fs::remove_all(tmp_root, ec);

    if (g_failures == 0) {
        std::cout << "[PASS] test_app_e2e: all end-to-end assertions passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] test_app_e2e: " << g_failures << " failure(s).\n";
    return 1;
}
