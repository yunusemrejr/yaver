#include "tts/robotic_tts.hpp"
#include "tui/mascot.hpp"
#include "tui/tui.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace yaver::tts;
using namespace yaver::tui;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                       \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";    \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

bool is_valid_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            ++i;
        } else if ((c & 0xE0) == 0xC0) {
            if (i + 1 >= s.size() || (static_cast<unsigned char>(s[i + 1]) & 0xC0) != 0x80) return false;
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= s.size() ||
                (static_cast<unsigned char>(s[i + 1]) & 0xC0) != 0x80 ||
                (static_cast<unsigned char>(s[i + 2]) & 0xC0) != 0x80) return false;
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= s.size() ||
                (static_cast<unsigned char>(s[i + 1]) & 0xC0) != 0x80 ||
                (static_cast<unsigned char>(s[i + 2]) & 0xC0) != 0x80 ||
                (static_cast<unsigned char>(s[i + 3]) & 0xC0) != 0x80) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

std::vector<std::string> split_rows(const std::string& s) {
    std::vector<std::string> rows;
    std::istringstream iss(s);
    std::string line;
    while (std::getline(iss, line)) {
        rows.push_back(std::move(line));
    }
    return rows;
}

void test_english_detector() {
    CHECK(RoboticTTS::is_likely_english("YAVER online. All systems ready for verification."),
          "Should detect clear English status line");
    CHECK(RoboticTTS::is_likely_english("The quick brown fox jumps over the lazy dog."),
          "Should detect English prose");
    CHECK(RoboticTTS::is_likely_english("Please check this file and run the tests."),
          "Should detect English instruction");

    CHECK(!RoboticTTS::is_likely_english("Merhaba, bu dosya hazır mı? Sistem çalışıyor."),
          "Should reject Turkish prose with diacritics");
    CHECK(!RoboticTTS::is_likely_english("Merhaba, bu dosya hazir mi?"),
          "Should reject ASCII-folded Turkish prose");
    CHECK(!RoboticTTS::is_likely_english(R"({"status": "ok", "count": 42, "items": [1, 2]})"),
          "Should reject pure JSON");
    CHECK(!RoboticTTS::is_likely_english("```cpp\nint main() { return 0; }\n```"),
          "Should reject fenced code block");
    CHECK(!RoboticTTS::is_likely_english("int main() { return 0; }"),
          "Should reject C++ snippet");
    CHECK(!RoboticTTS::is_likely_english("   "),
          "Should reject whitespace-only text");
}

void test_normalizer() {
    const std::string norm = RoboticTTS::normalize_text(
        "<think>secret internal plan</think>"
        "**YAVER** ready in 42 ms! See https://example.com/a "
        "```cpp\nint x = 1;\n``` "
        "CPU & API check: 100%.");
    CHECK(norm.find("secret") == std::string::npos, "Must strip <think> block");
    CHECK(norm.find("int x") == std::string::npos, "Must strip fenced code block");
    CHECK(norm.find("example.com") == std::string::npos, "Must strip URL");
    CHECK(norm.find("forty two") != std::string::npos, "Must expand 42 -> forty two");
    CHECK(norm.find("one hundred") != std::string::npos, "Must expand 100 -> one hundred");
    CHECK(norm.find("percent") != std::string::npos, "Must expand % -> percent");
    CHECK(norm.find("see pee you") != std::string::npos, "Must expand CPU acronym");
}

void test_tts_synthesis_and_streaming() {
    RoboticTTS tts;
    tts.set_audio_output(false); // headless silent test mode
    CHECK(tts.is_enabled(), "TTS must be enabled by default");

    const auto t0 = std::chrono::steady_clock::now();
    const auto pcm = tts.synthesize_to_pcm("YAVER online. All systems ready for verification.");
    const double synth_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    CHECK(!pcm.empty(), "Synthesized PCM must be non-empty");
    CHECK(pcm.size() > static_cast<size_t>(RoboticTTS::kSampleRate),
          "Sentence PCM should be longer than 1 second");

    int peak = 0;
    double sum_sq = 0.0;
    int clipped = 0;
    for (int16_t s : pcm) {
        const int a = std::abs(static_cast<int>(s));
        if (a > peak) peak = a;
        if (a >= 32760) ++clipped;
        const double d = static_cast<double>(s) / 32768.0;
        sum_sq += d * d;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(pcm.size()));
    std::cout << "[INFO] TTS synth: samples=" << pcm.size()
              << " peak=" << peak
              << " rms=" << rms
              << " clipped=" << clipped
              << " time_ms=" << synth_ms << "\n";

    CHECK(peak > 3000, "PCM peak must show real audible energy (not silence)");
    CHECK(rms > 0.03 && rms < 0.70, "PCM RMS must lie in healthy speech energy range");
    CHECK(clipped == 0, "Soft-clip limiter must prevent hard int16 clipping");

    // Verify Turkish / code synthesize clean empty/filtered output via streaming
    tts.feed_token("<think>hidden internal reasoning.</think>");
    tts.feed_token("Merhaba, bu dosya hazır mı?\n");
    tts.feed_token("```cpp\nint x = 1;\n```\n");
    tts.flush();
    tts.wait_idle(1000);
    const auto st_skip = tts.stats();
    CHECK(st_skip.clauses_enqueued == 0, "Turkish/code/think tokens must not enqueue speech");

    // Streaming English tokens split across boundaries
    const std::array<const char*, 8> stream_tokens = {
        "YAVER ", "is ", "online", ". ", "All ", "tests ", "passed", "!"
    };
    for (const char* tok : stream_tokens) {
        tts.feed_token(tok);
    }
    tts.flush();
    tts.wait_idle(1000);
    const auto st = tts.stats();
    CHECK(st.clauses_enqueued >= 2, "Streaming sentences should enqueue at least 2 clauses");
    CHECK(st.clauses_synthesized == st.clauses_enqueued, "All enqueued clauses should synthesize");
    CHECK(st.samples_synthesized > 10000, "Streaming clauses must synthesize real PCM samples");

    // Disabling immediately clears and suppresses speech
    tts.set_enabled(false);
    CHECK(!tts.is_enabled(), "TTS should disable cleanly");
    const uint64_t before = tts.stats().clauses_enqueued;
    tts.feed_token("This sentence should not be queued.");
    tts.flush();
    CHECK(tts.stats().clauses_enqueued == before, "Disabled TTS must ignore new tokens");
}

void test_tts_odd_fence_inside_think_regression() {
    RoboticTTS tts;
    tts.set_audio_output(false);

    // Odd triple-backtick inside <think> must NOT leave in_code_fence_ latched
    // and mute subsequent English speech after </think>.
    tts.feed_token("<think>```code\n</think> YAVER verification complete and ready.");
    tts.flush();
    tts.wait_idle(1000);
    const auto st1 = tts.stats();
    CHECK(st1.clauses_enqueued == 1,
          "English text after </think> with odd ``` inside <think> must be enqueued");
    CHECK(st1.clauses_synthesized == 1,
          "English text after </think> with odd ``` inside <think> must be synthesized");
    CHECK(st1.samples_synthesized > 0,
          "English text after </think> with odd ``` inside <think> must produce PCM");

    // Odd triple-backtick inside <tool_call> must also never mute subsequent English speech.
    tts.feed_token("<tool_call>");
    tts.feed_token("```json\n{\"k\":1}\n");
    tts.feed_token("</tool_call> All tests passed.");
    tts.flush();
    tts.wait_idle(1000);
    const auto st2 = tts.stats();
    CHECK(st2.clauses_enqueued == 2,
          "English text after </tool_call> with odd ``` inside <tool_call> must be enqueued");
    CHECK(st2.clauses_synthesized == 2,
          "English text after </tool_call> with odd ``` inside <tool_call> must be synthesized");

    // Real fenced code blocks outside tag blocks must still be suppressed.
    tts.feed_token("```cpp\nint main() { return 0; }\n```\n");
    tts.flush();
    tts.wait_idle(1000);
    CHECK(tts.stats().clauses_enqueued == 2,
          "Top-level fenced code blocks must still be suppressed");
}

void test_mascot_renderer() {
    const std::array<MascotState, 7> states = {
        MascotState::IDLE,
        MascotState::THINKING,
        MascotState::LOOPING_L2,
        MascotState::SPEAKING,
        MascotState::TOOL_EXEC,
        MascotState::PERMISSION_WAIT,
        MascotState::DELETE_BLOCKED,
    };

    for (MascotState st : states) {
        for (uint64_t tick : {uint64_t{0}, uint64_t{12}, uint64_t{58}}) { // 58 exercises IDLE blink!
            const auto rows = MascotRenderer::render_frame(tick, 0.72f, st);
            CHECK(rows.size() == MascotRenderer::kCharRows, "Mascot must render 12 char rows");
            std::string joined;
            for (const auto& r : rows) {
                CHECK(is_valid_utf8(r), "Mascot row must be valid UTF-8");
                CHECK(YaverTui::utf8_visual_width(r) == MascotRenderer::kCols,
                      "Mascot row must have exact width 24 cols");
                joined += r;
            }
            CHECK(joined.find("255;42;157") != std::string::npos,
                  "Mascot must include punk pink (#FF2A9D / 255;42;157)");
            CHECK(joined.find("57;255;20") != std::string::npos,
                  "Mascot must include neon green (#39FF14 / 57;255;20)");
            CHECK(joined.find("255;122;0") != std::string::npos,
                  "Mascot must include orange eye (#FF7A00 / 255;122;0)");
            CHECK(joined.find("\xE2\x96\x80") != std::string::npos ||
                  joined.find("\xE2\x96\x88") != std::string::npos,
                  "Mascot must use UTF-8 half-block characters");
        }
    }
}

void test_tui_snapshots() {
    YaverTui tui;
    TuiTelemetry tel;
    tel.online = true;
    tel.voice_enabled = true;
    tel.voice_speaking = true;
    tel.voice_level = 0.68f;
    tel.loop_pass = 2;
    tel.total_turns = 148;
    tel.tokens_per_sec = 24.7f;
    tel.lora_weights = {0.35f, 0.72f, 0.25f, 0.60f};
    tel.ml_plugin_active = {true, true, true, true, false, true};
    tel.chaos_score = 0.42f;
    tel.kv_used = 1536;
    tel.kv_cap = 4096;
    tel.kv_sinks = 4;
    tel.sandbox_files = 3;
    tel.bridged_files = 1;
    tel.living_docs = 7;
    tel.mascot_state = MascotState::SPEAKING;
    tui.set_telemetry(tel);

    tui.add_message({MessageRole::USER, "YOU", "Türkçe test: ğ ş İ ı ö ü ç ve build check yap", {}, false, "23:04"});
    tui.add_message({MessageRole::THINK, "THINK", "Checking build graph and safety rules.", {}, true, {}});
    tui.add_message({MessageRole::TOOL_CALL, "read_file", "path=src/tts/robotic_tts.hpp", {}, false, {}});
    tui.add_message({MessageRole::TOOL_RESPONSE, "read_file", "OK (112 lines)", {}, false, {}});
    tui.add_message({MessageRole::ASSISTANT, "YAVER",
        "All systems green!\n```cpp\nint main() { return 0; }\n```\n"
        "@@ -1,2 +1,2 @@\n-old line\n+new line", {}, false, "23:04"});
    tui.add_message({MessageRole::DELETE_SHIELD, "DELETE SHIELD — HARD BLOCKED",
        "Refused destructive command: rm -rf build/",
        "rm -rf build/", false, "23:05"});
    tui.set_input_text("/lo");

    // Wide terminal (120x36) with full HUD Rail
    const std::string wide = tui.render_snapshot_ansi(120, 36);
    const auto wide_rows = split_rows(wide);
    CHECK(wide_rows.size() == 36, "Wide snapshot must have exactly 36 rows");
    for (const auto& r : wide_rows) {
        CHECK(is_valid_utf8(r), "Wide TUI row must be valid UTF-8");
        CHECK(YaverTui::utf8_visual_width(r) == 120, "Wide TUI row must be exactly 120 cols");
    }
    CHECK(wide.find("YAVER") != std::string::npos, "Wide snapshot must contain YAVER header");
    CHECK(wide_rows[0].find("ALIEN") == std::string::npos, "Header must replace ALIEN tag");
    CHECK(wide_rows[0].find("Yunus's Agent for Verification") != std::string::npos,
          "Header must show YAVER subtitle");
    CHECK(wide.find("ONLINE") != std::string::npos, "Wide snapshot must show ONLINE badge");
    CHECK(wide.find("VOICE ON") != std::string::npos, "Wide snapshot must show VOICE ON badge");
    CHECK(wide.find("LOOP L2") != std::string::npos, "Wide snapshot must show LOOP L2 badge");
    CHECK(wide.find("DYNAMIC LoRA") != std::string::npos, "Wide snapshot must show Dynamic LoRA HUD");
    CHECK(wide.find("DYNAMIC ML") != std::string::npos, "Wide snapshot must show DynamicML HUD");
    for (const char* name : {"RidgeProb", "HybridRAG", "ChaosDet", "RiskGuard", "LinUCBArm", "EpisodPCA"}) {
        CHECK(wide.find(name) != std::string::npos, std::string("HUD must show DynamicML name: ") + name);
    }
    CHECK(wide.find("DELETE SHIELD") != std::string::npos, "Wide snapshot must show Delete-Shield card");
    CHECK(wide.find("rm -rf build/") != std::string::npos, "Delete-Shield must show copyable command");
    // Verify DeleteShield right-border alignment (top ┓, content ┃, bottom ┛)
    {
        auto strip_ansi = [](std::string_view s) {
            std::string out;
            for (size_t i = 0; i < s.size(); ++i) {
                if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
                    i += 2;
                    while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
                    continue;
                }
                out.push_back(s[i]);
            }
            return out;
        };
        int top_col = -1, bot_col = -1;
        for (const auto& r : wide_rows) {
            const std::string plain = strip_ansi(r);
            const size_t tpos = plain.find("\xE2\x94\x93"); // ┓
            if (tpos != std::string::npos) {
                top_col = YaverTui::utf8_visual_width(std::string_view(plain.data(), tpos));
            }
            const size_t bpos = plain.find("\xE2\x94\x9B"); // ┛
            if (bpos != std::string::npos) {
                bot_col = YaverTui::utf8_visual_width(std::string_view(plain.data(), bpos));
            }
        }
        CHECK(top_col > 0 && top_col == bot_col,
              "DeleteShield top and bottom right borders must align exactly");
    }
    CHECK(wide.find("255;42;157") != std::string::npos, "Wide snapshot must include mascot pink");
    CHECK(wide.find("57;255;20") != std::string::npos, "Wide snapshot must include mascot green");
    CHECK(wide.find("255;122;0") != std::string::npos, "Wide snapshot must include mascot orange");

    // Permission modal overlay on wide terminal
    tui.set_permission_request({
        true, "EDIT_FILE", "src/main.cpp",
        "@@ -10,2 +10,3 @@\n-old();\n+new_safe();\n+verify();"
    });
    const std::string modal_snap = tui.render_snapshot_ansi(120, 36);
    const auto modal_rows = split_rows(modal_snap);
    CHECK(modal_rows.size() == 36, "Modal snapshot must keep exactly 36 rows");
    CHECK(modal_snap.find("PERMISSION REQUIRED") != std::string::npos, "Modal header must appear");
    CHECK(modal_snap.find("[A] Allow Once") != std::string::npos, "Modal must show Allow action");
    CHECK(modal_snap.find("[D] Deny") != std::string::npos, "Modal must show Deny action");
    for (const auto& r : modal_rows) {
        CHECK(YaverTui::utf8_visual_width(r) == 120, "Modal row must stay strictly 120 cols");
    }

    // Narrow terminal (76x24) hides HUD cleanly without out-of-bounds
    tui.clear_permission_request();
    const std::string narrow = tui.render_snapshot_ansi(76, 24);
    const auto narrow_rows = split_rows(narrow);
    CHECK(narrow_rows.size() == 24, "Narrow snapshot must have exactly 24 rows");
    CHECK(narrow.find("DYNAMIC LoRA") == std::string::npos, "Narrow terminal must hide HUD rail");
    for (const auto& r : narrow_rows) {
        CHECK(is_valid_utf8(r), "Narrow TUI row must be valid UTF-8");
        CHECK(YaverTui::utf8_visual_width(r) == 76, "Narrow TUI row must be exactly 76 cols");
    }
}

} // namespace

int main() {
    test_english_detector();
    test_normalizer();
    test_tts_synthesis_and_streaming();
    test_tts_odd_fence_inside_think_regression();
    test_mascot_renderer();
    test_tui_snapshots();

    if (g_failures == 0) {
        std::cout << "[PASS] All TTS, Mascot, and TUI tests passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] Total failures: " << g_failures << "\n";
    return 1;
}
