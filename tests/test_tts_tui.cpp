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
#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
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

void test_incremental_chat() {
    YaverTui streamed;
    streamed.render_lines(120, 36);
    std::vector<ChatMessage> cards{
        {MessageRole::USER, "YOU", "Explain the example", {}, false, {}},
        {MessageRole::THINK, "", "inspect", {}, true, {}},
        {MessageRole::ASSISTANT, "YAVER", "", {}, false, {}}
    };
    for (const auto& card : cards) streamed.add_message(card);
    streamed.append_to_last_assistant(std::string(260, 'a'));
    cards.back().content = std::string(260, 'a');
    int width = 120;
    for (const std::string delta : {"Türkçe ", "example\n", "```cpp\n", "int a = 4;", "\n```\n", "+yes\n-no"}) {
        streamed.append_to_last_assistant(delta);
        cards.back().content += delta;
        YaverTui fresh;
        for (const auto& card : cards) fresh.add_message(card);
        CHECK(streamed.render_lines(width, 36) == fresh.render_lines(width, 36),
              "Cached streamed response differs from a clean render");
        if (delta == "int a = 4;") {
            width = 76;
            CHECK(streamed.render_lines(width, 36) == fresh.render_lines(width, 36),
                  "A narrower terminal must rewrap the entire prefix");
            streamed.toggle_think_blocks();
            cards[1].collapsed = false;
            fresh.toggle_think_blocks();
            CHECK(streamed.render_lines(width, 36) == fresh.render_lines(width, 36),
                  "Expanding an earlier thought must invalidate its cached rows");
        }
    }
    streamed.clear_messages();
    CHECK(streamed.render_lines(76, 36) == YaverTui{}.render_lines(76, 36),
          "Clearing a streamed chat must restore the welcome screen");
}

void test_pty_composer_and_restore() {
    const int master = posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (master < 0 || grantpt(master) || unlockpt(master)) {
        CHECK(false, "Cannot create test terminal");
        if (master >= 0) close(master);
        return;
    }
    const int slave = open(ptsname(master), O_RDWR | O_NOCTTY);
    CHECK(slave >= 0, "Open terminal slave");
    if (slave < 0) { close(master); return; }
    winsize ws{10, 50, 0, 0};
    ioctl(slave, TIOCSWINSZ, &ws);
    const int in = dup(STDIN_FILENO), out = dup(STDOUT_FILENO);
    std::cout.flush();
    dup2(slave, STDIN_FILENO);
    dup2(slave, STDOUT_FILENO);
    termios before{}, after{};
    CHECK(tcgetattr(slave, &before) == 0, "Read initial terminal settings");
    YaverTui tui;
    std::vector<std::string> drafts;
    TuiCallbacks cb;
    int decisions = 0;
    cb.on_permission_decision = [&](bool allow) { decisions += allow ? 100 : 1; };
    cb.on_input_change = [&](const std::string& text) { drafts.push_back(text); };
    tui.set_callbacks(std::move(cb));
    CHECK(tui.start(), "Enter raw mode");
    auto send = [&](std::string_view text) {
        CHECK(write(master, text.data(), text.size()) == ssize_t(text.size()), "Write to terminal");
        tui.poll_once(100);
        std::string result;
        char buf[4096];
        for (ssize_t n; (n = read(master, buf, sizeof(buf))) > 0;) result.append(buf, n);
        return result;
    };
    send("test\xc4");
    send("\x9f!");
    CHECK(tui.input_text() == "testğ!", "Split UTF-8 character survives adjacent terminal reads");
    CHECK(send("\x1b[D").find("\x1b[9;9H\x1b[?25h") != std::string::npos, "Cursor-only move reaches terminal");
    send("\x7f");
    CHECK(tui.input_text() == "test!", "Backspace removes one complete code point");
    send("\r");
    CHECK(drafts == std::vector<std::string>({"test", "testğ!", "test!", ""}),
          "Publish one draft per changed input chunk, including backspace and submit");
    send(std::string(85, 'a'));
    CHECK(send("\x01").find("\x1b[9;4H") != std::string::npos, "Home moves to the prompt");
    CHECK(send("\x05").find("\x1b[9;47H") != std::string::npos, "Scrolled cursor follows visible tail");
    PermissionRequest modal;
    modal.active = true;
    tui.set_permission_request(modal);
    tui.poll_once(0);
    send("\x1b");
    send("[A");
    CHECK(decisions == 0 && tui.permission_request().active, "Fragmented Up must leave modal pending");
    send("\x1b");
    tui.set_permission_request(modal);
    std::this_thread::sleep_for(std::chrono::milliseconds(65));
    tui.poll_once(0);
    CHECK(decisions == 0 && tui.permission_request().active, "Escape cannot deny a later request");
    for (const auto prefix : {"\x1b[", "\x1bO"}) {
        send(prefix);
        std::this_thread::sleep_for(std::chrono::milliseconds(65));
        tui.poll_once(0);
        CHECK(tui.permission_request().active, "Incomplete sequence is discarded without a decision");
        send("d");
        CHECK(!tui.permission_request().active, "First key after truncated CSI/SS3 reaches modal");
        tui.set_permission_request(modal);
        tui.poll_once(0);
    }
    CHECK(decisions == 2, "Both requests denied exactly once");
    decisions = 0;
    send("\x1b");
    for (int i = 0; i < 5 && !decisions; ++i) tui.poll_once(100);
    CHECK(decisions == 1 && !tui.permission_request().active, "Standalone Escape denies once");
    send("\x11");
    CHECK(!tui.is_running(), "Ctrl-Q stops the poll loop");
    tui.stop();
    CHECK(tcgetattr(slave, &after) == 0, "Read restored terminal settings");
    dup2(in, STDIN_FILENO);
    dup2(out, STDOUT_FILENO);
    close(in); close(out); close(slave); close(master);
    CHECK(before.c_lflag == after.c_lflag && before.c_iflag == after.c_iflag &&
          before.c_oflag == after.c_oflag && before.c_cflag == after.c_cflag &&
          std::equal(std::begin(before.c_cc), std::end(before.c_cc), std::begin(after.c_cc)), "Ctrl-Q must restore the shell terminal settings");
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
    test_incremental_chat();
    test_pty_composer_and_restore();

    if (g_failures == 0) {
        std::cout << "[PASS] All TTS, Mascot, and TUI tests passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] Total failures: " << g_failures << "\n";
    return 1;
}
