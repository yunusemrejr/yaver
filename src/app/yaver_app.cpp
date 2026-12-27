#include "app/yaver_app.hpp"

#include "tools/mini_json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <unistd.h>
#include <vector>

namespace yaver::app {

namespace fs = std::filesystem;

namespace {

volatile std::sig_atomic_t g_stop_signal = 0;
struct sigaction g_prev_sigint {};
struct sigaction g_prev_sigterm {};
struct sigaction g_prev_sighup {};

void yaver_signal_handler(int sig) noexcept {
    g_stop_signal = sig;
}

std::string trim(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

std::string lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
    }
    return out;
}

std::pair<std::string, std::string> split_first_word(std::string_view sv) {
    const std::string t = trim(sv);
    size_t sp = 0;
    while (sp < t.size() && !std::isspace(static_cast<unsigned char>(t[sp]))) ++sp;
    return {t.substr(0, sp), trim(std::string_view(t).substr(sp))};
}

std::string now_hhmm() {
    const std::time_t now = std::time(nullptr);
    struct tm lt {};
    if (!::localtime_r(&now, &lt)) return "00:00";
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d", lt.tm_hour, lt.tm_min);
    return buf;
}

double now_unix_sec() {
    const auto d = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration<double>(d).count();
}

std::string exe_directory() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = '\0';
    std::error_code ec;
    fs::path p(buf);
    return p.parent_path().string();
}

std::string find_yvr_in_dir(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return "";
    std::vector<fs::path> found;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() == ".yvr") {
            found.push_back(entry.path());
        }
    }
    if (found.empty()) return "";
    std::sort(found.begin(), found.end());
    for (const auto& p : found) {
        if (lower_ascii(p.filename().string()).find("yaver") != std::string::npos) {
            return p.string();
        }
    }
    return found.front().string();
}

std::string engine_state_label(EngineState s) noexcept {
    switch (s) {
        case EngineState::UNLOADED:      return "UNLOADED";
        case EngineState::MODEL_MISSING: return "MODEL_MISSING";
        case EngineState::ERROR:         return "ERROR";
        case EngineState::READY:         return "READY";
    }
    return "UNKNOWN";
}

std::string sanitize_for_display(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        if (c == '\n' || c == '\r' || c == '\t' || c >= 0x20) {
            if (c == 0x1B) continue; // strip raw ESC from untrusted model output
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string truncate_preview(std::string_view sv, size_t max_bytes) {
    if (sv.size() <= max_bytes) return std::string(sv);
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(sv[end]) & 0xC0u) == 0x80u) --end;
    return std::string(sv.substr(0, end)) + "\n...[truncated]";
}

std::string format_duration_ts(int64_t ts) {
    if (ts <= 0) return "";
    const std::time_t t = static_cast<std::time_t>(ts);
    struct tm lt {};
    if (!::localtime_r(&t, &lt)) return "";
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d", lt.tm_hour, lt.tm_min);
    return buf;
}

std::string read_small_file(const std::string& path, size_t max_bytes = 2 * 1024 * 1024) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    std::string out;
    char buf[4096];
    while (in && out.size() < max_bytes) {
        const size_t want = std::min(sizeof(buf), max_bytes - out.size());
        in.read(buf, static_cast<std::streamsize>(want));
        const auto got = in.gcount();
        if (got <= 0) break;
        out.append(buf, static_cast<size_t>(got));
    }
    return out;
}

bool parse_int_arg(std::string_view s, int& out) {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    const long v = std::strtol(tmp.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    if (v < -100000 || v > 100000) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_float_arg(std::string_view s, float& out) {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    const float v = std::strtof(tmp.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

} // namespace

std::string YaverApp::usage_text() {
    return
        "YAVER — Yunus's Agent for Verification, Execution and Research (C++20)\n"
        "Single continuous offline-first local AI entity.\n\n"
        "Usage: yaver [options]\n"
        "  --model <path>      Path to .yvr model file (auto-discovered if omitted)\n"
        "  --loras <dir>       Path to directory of .ylora adapters\n"
        "  --data-dir <dir>    Continuous Jarvis memory dir (default: ~/.local/share/yaver)\n"
        "  --threads <N>       Compute threads (clamped 1..6 for Ryzen 5 7530U)\n"
        "  --no-voice          Mute robotic English streaming TTS for this run\n"
        "  --prompt \"<text>\"   Run one non-interactive turn (fail-closed permissions) and exit\n"
        "  --check-self        Inspect all subsystems and exit\n"
        "  --help              Show this help message\n";
}

bool YaverApp::parse_cli(int argc, char** argv, AppOptions& out, std::string* err) {
    out = AppOptions{};
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                if (err) *err = std::string("Missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            out.show_help = true;
        } else if (arg == "--check-self") {
            out.check_self = true;
        } else if (arg == "--no-voice") {
            out.no_voice = true;
        } else if (arg == "--model") {
            const char* v = need_val("--model");
            if (!v) return false;
            out.model_path = v;
        } else if (arg == "--loras") {
            const char* v = need_val("--loras");
            if (!v) return false;
            out.loras_dir = v;
        } else if (arg == "--data-dir") {
            const char* v = need_val("--data-dir");
            if (!v) return false;
            out.data_dir = v;
        } else if (arg == "--threads") {
            const char* v = need_val("--threads");
            if (!v) return false;
            int n = 6;
            if (!parse_int_arg(v, n)) {
                if (err) *err = std::string("Invalid integer for --threads: ") + v;
                return false;
            }
            out.num_threads = yvr_clamp_threads(n);
        } else if (arg == "--prompt") {
            const char* v = need_val("--prompt");
            if (!v) return false;
            out.prompt = v;
        } else if (!arg.empty() && arg[0] != '-') {
            // Positional file/directory path from desktop launcher %F or CLI; accept gracefully.
            std::error_code ec;
            if (std::filesystem::is_directory(arg, ec)) {
                std::filesystem::current_path(arg, ec);
            }
            continue;
        } else {
            if (err) *err = "Unknown argument: " + std::string(arg);
            return false;
        }
    }
    return true;
}

YaverApp::YaverApp(AppOptions opts)
    : opts_(std::move(opts)),
      connectivity_(false) {}

YaverApp::~YaverApp() {
    shutdown();
}

std::string YaverApp::discover_model_path() const {
    std::error_code ec;
    if (!opts_.model_path.empty()) {
        return opts_.model_path;
    }
    if (const char* env_model = std::getenv("YAVER_MODEL"); env_model && env_model[0] != '\0') {
        return std::string(env_model);
    }

    std::vector<fs::path> search_dirs;
    const std::string exedir = exe_directory();
    if (!exedir.empty()) {
        search_dirs.push_back(fs::path(exedir) / ".." / "models");
    }
    search_dirs.push_back(fs::path("models"));
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        search_dirs.push_back(fs::path(home) / ".local" / "share" / "yaver" / "models");
    }
    if (memory_ && !memory_->data_dir().empty()) {
        search_dirs.push_back(fs::path(memory_->data_dir()) / "models");
    }

    for (const auto& dir : search_dirs) {
        std::string hit = find_yvr_in_dir(dir);
        if (!hit.empty()) return hit;
    }
    return "";
}

std::string YaverApp::discover_loras_dir(const std::string& model_path) const {
    std::error_code ec;
    if (!opts_.loras_dir.empty()) {
        return opts_.loras_dir;
    }

    std::vector<fs::path> candidates;
    if (!model_path.empty()) {
        const fs::path mdir = fs::path(model_path).parent_path();
        if (!mdir.empty()) {
            candidates.push_back(mdir / "loras");
            candidates.push_back(mdir / ".." / "loras");
        }
    }
    const std::string exedir = exe_directory();
    if (!exedir.empty()) {
        candidates.push_back(fs::path(exedir) / ".." / "loras");
    }
    candidates.push_back(fs::path("loras"));
    if (memory_ && !memory_->data_dir().empty()) {
        candidates.push_back(fs::path(memory_->data_dir()) / "loras");
    }

    for (const auto& d : candidates) {
        if (fs::is_directory(d, ec)) {
            return d.string();
        }
    }
    return "";
}

void YaverApp::install_signal_handlers() {
    if (signals_installed_) return;
    g_stop_signal = 0;
    struct sigaction sa {};
    sa.sa_handler = yaver_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // Do not set SA_RESTART so poll() wakes promptly on signal.
    ::sigaction(SIGINT, &sa, &g_prev_sigint);
    ::sigaction(SIGTERM, &sa, &g_prev_sigterm);
    ::sigaction(SIGHUP, &sa, &g_prev_sighup);
    signals_installed_ = true;
}

void YaverApp::restore_signal_handlers() {
    if (!signals_installed_) return;
    ::sigaction(SIGINT, &g_prev_sigint, nullptr);
    ::sigaction(SIGTERM, &g_prev_sigterm, nullptr);
    ::sigaction(SIGHUP, &g_prev_sighup, nullptr);
    signals_installed_ = false;
}

bool YaverApp::init(std::string* err) {
    if (initialized_) return true;
    shutdown_done_ = false;

    if (opts_.show_help) {
        initialized_ = true;
        return true;
    }

    opts_.num_threads = yvr_clamp_threads(opts_.num_threads);

    std::string data_dir = opts_.data_dir.empty()
                               ? memory::JarvisMemory::default_data_dir()
                               : opts_.data_dir;
    std::string ws_root = opts_.workspace_root;
    if (ws_root.empty()) {
        std::error_code ec;
        ws_root = fs::current_path(ec).string();
        if (ws_root.empty()) ws_root = ".";
    }

    // 1. Continuous Jarvis Memory (single entity, never reset)
    memory_ = std::make_unique<memory::JarvisMemory>(data_dir);
    if (!memory_->is_open()) {
        const std::string msg = "Failed to open JarvisMemory at " + data_dir + ": " + memory_->last_error();
        if (err) *err = msg;
        return false;
    }

    // 2. Restore persisted LinUCB bandit state
    const std::string bandit_path = memory_->bandit_state_path();
    std::error_code ec;
    if (fs::exists(bandit_path, ec)) {
        engine_.dynamic_ml().bandit().load_state(bandit_path);
    }

    // 3. Restore persisted loop mode ("auto" | "1" | "2")
    const std::string loop_mode = memory_->get_state("loop_mode", "auto");
    if (loop_mode == "1") force_loop_depth_ = 1;
    else if (loop_mode == "2") force_loop_depth_ = 2;
    else force_loop_depth_ = 0;

    // 4. Configure Robotic English Streaming TTS (default ON)
    tts_.set_audio_output(!opts_.disable_audio);
    const bool persisted_voice = memory_->voice_enabled();
    tts_.set_enabled(persisted_voice && !opts_.no_voice);

    // 5. Start async connectivity probe (offline-first, bounded 400ms poll timeout)
    connectivity_.start();

    // 6. Auto-discover and load .yvr model + sibling .ylora directory (graceful if absent)
    resolved_model_path_ = discover_model_path();
    resolved_loras_dir_ = discover_loras_dir(resolved_model_path_);

    EngineConfig ecfg;
    ecfg.model_path = resolved_model_path_;
    ecfg.loras_dir = resolved_loras_dir_;
    ecfg.num_threads = opts_.num_threads;

    if (!resolved_model_path_.empty()) {
        std::string load_err;
        (void)engine_.load(ecfg, &load_err);
    } else if (!resolved_loras_dir_.empty()) {
        engine_.loras().load_directory(resolved_loras_dir_);
    }

    // 7. Wire Sandboxed Tool Runtime (19 tools + Delete-Shield + Permission gate)
    tools::ToolRuntimeConfig tcfg;
    tcfg.workspace_root = ws_root;
    tcfg.data_dir = memory_->data_dir();
    tcfg.memory = memory_.get();
    tcfg.connectivity = &connectivity_;
    tcfg.permission_cb = [this](const tools::PermissionRequest& req) {
        return handle_permission_request(req);
    };
    tools_ = std::make_unique<tools::ToolRuntime>(std::move(tcfg));

    // 8. Restore recent continuous history into TUI
    restore_history_to_tui();

    if (memory_->lifetime_turns() == 0) {
        tui::ChatMessage welcome;
        welcome.role = tui::MessageRole::SYSTEM;
        welcome.title = "YAVER · Continuous Entity";
        welcome.content =
            "Initialized single continuous memory at " + memory_->data_dir() + ". "
            "Type /help for commands, /status for telemetry.";
        if (!engine_.is_ready()) {
            welcome.content += "\n[No-weights mode] No .yvr model loaded. "
                               "Pass --model <path> or place a .yvr file in models/. "
                               "Tools, memory, docs, sandbox, delete-shield, and TTS remain active.";
        }
        welcome.timestamp = now_hhmm();
        tui_.add_message(std::move(welcome));
    } else if (!engine_.is_ready()) {
        tui::ChatMessage note;
        note.role = tui::MessageRole::SYSTEM;
        note.title = "Model Status";
        note.content =
            "No-weights informational mode (" + engine_state_label(engine_.state()) +
            (engine_.last_error().empty() ? "" : ": " + engine_.last_error()) +
            "). Lifetime turns restored: " + std::to_string(memory_->lifetime_turns()) + ".";
        note.timestamp = now_hhmm();
        tui_.add_message(std::move(note));
    }

    install_signal_handlers();
    refresh_telemetry(tui::MascotState::IDLE,
                      engine_.is_ready() ? "READY" : "NO WEIGHTS");

    initialized_ = true;
    return true;
}

void YaverApp::restore_history_to_tui() {
    if (!memory_) return;
    const auto recent = memory_->get_recent_turns(30);
    for (const auto& t : recent) {
        tui::ChatMessage msg;
        if (t.role == "user") {
            msg.role = tui::MessageRole::USER;
            msg.title = "You";
        } else if (t.role == "assistant") {
            msg.role = tui::MessageRole::ASSISTANT;
            msg.title = "YAVER";
        } else if (t.role == "system") {
            msg.role = tui::MessageRole::SYSTEM;
            msg.title = "System";
        } else {
            msg.role = tui::MessageRole::TOOL_RESPONSE;
            msg.title = t.role;
        }
        msg.content = sanitize_for_display(t.content);
        msg.timestamp = format_duration_ts(t.ts);
        tui_.add_message(std::move(msg));
    }
}

void YaverApp::update_sandbox_counts(uint32_t& sandbox_files, uint32_t& bridged_files) const {
    sandbox_files = 0;
    bridged_files = 0;
    if (!tools_) return;
    std::error_code ec;
    const fs::path sdir = tools_->sandbox_dir();
    if (fs::is_directory(sdir, ec)) {
        for (const auto& entry : fs::recursive_directory_iterator(
                 sdir, fs::directory_options::skip_permission_denied, ec)) {
            if (ec) break;
            if (entry.is_regular_file(ec)) ++sandbox_files;
        }
    }
    const std::string manifest_raw = read_small_file((sdir / "manifest.json").string());
    if (!manifest_raw.empty()) {
        json::Value m;
        if (json::parse(manifest_raw, m, nullptr) && m.is_object()) {
            const auto& entries = m.at("entries");
            if (entries.is_object()) {
                bridged_files = static_cast<uint32_t>(entries.as_object().size());
            } else {
                bridged_files = static_cast<uint32_t>(m.as_object().size());
            }
        }
    }
}

void YaverApp::refresh_telemetry(tui::MascotState mascot_state, std::string_view status_note) {
    tui::TuiTelemetry t = tui_.telemetry();
    t.online = connectivity_.is_online();
    t.voice_enabled = tts_.is_enabled();
    t.voice_speaking = tts_.is_speaking();
    t.voice_level = tts_.current_level();
    t.mascot_state = mascot_state;

    const auto et = engine_.telemetry();
    t.tokens_per_sec = static_cast<float>(et.decode_tok_per_sec);
    t.loop_pass = (force_loop_depth_ == 2) ? 2
                : (force_loop_depth_ == 1) ? 1
                : std::max(1, et.active_loop_depth);
    t.kv_used = et.kv_used;
    t.kv_cap = et.kv_capacity > 0 ? et.kv_capacity : (engine_.is_ready() ? engine_.header().max_context : 4096u);
    t.kv_sinks = et.kv_sink_len > 0 ? et.kv_sink_len : (engine_.is_ready() ? engine_.header().sink_tokens : 64u);
    t.temperature = et.effective_temperature > 0.0f ? et.effective_temperature : 0.65f;
    t.top_p = et.effective_top_p > 0.0f ? et.effective_top_p : 0.90f;
    t.chaos_score = et.ml_out.chaos_score;

    const auto slot_w = engine_.loras().get_router_slot_weights();
    t.lora_weights = slot_w;

    const auto ml_stats = engine_.dynamic_ml().statuses();
    for (size_t i = 0; i < ml_stats.size() && i < t.ml_plugin_active.size(); ++i) {
        t.ml_plugin_active[i] = ml_stats[i].enabled;
        t.ml_plugin_names[i] = ml_stats[i].name;
    }

    if (memory_) {
        t.total_turns = static_cast<uint64_t>(std::max<int64_t>(0, memory_->lifetime_turns()));
        t.living_docs = static_cast<uint32_t>(memory_->doc_list().size());
    }
    update_sandbox_counts(t.sandbox_files, t.bridged_files);
    if (!status_note.empty()) {
        t.status_note = std::string(status_note);
    }
    tui_.set_telemetry(t);
}

void YaverApp::save_bandit_state() const {
    if (!memory_) return;
    engine_.dynamic_ml().bandit().save_state(memory_->bandit_state_path());
}

void YaverApp::shutdown() {
    if (shutdown_done_) return;
    shutdown_done_ = true;

    tts_.stop_speaking();
    if (tui_.is_running()) {
        tui_.stop();
    }
    if (memory_) {
        save_bandit_state();
        if (engine_.is_ready()) {
            memory_->set_kv_cursor(engine_.kv_ring().total_pushed(0, 0));
        }
        memory_->checkpoint();
    }
    connectivity_.stop();
    restore_signal_handlers();
}

std::string YaverApp::run_self_check() {
    const auto info = engine_.inspect();
    const auto ml_stats = engine_.dynamic_ml().statuses();
    size_t ml_on = 0;
    for (const auto& s : ml_stats) {
        if (s.enabled) ++ml_on;
    }
    const auto docs = memory_ ? memory_->doc_list() : std::vector<std::string>{};
    const bool bwrap = tools_ ? tools_->is_bwrap_available() : false;
    const auto tts_st = tts_.stats();
    const std::string sample_frame = tui_.render_snapshot_ansi(110, 28);

    std::ostringstream oss;
    oss << "YAVER self-check\n"
        << "  model:        " << engine_state_label(info.state)
        << (info.model_path.empty() ? " (no .yvr discovered)" : " (" + info.model_path + ")") << "\n"
        << "  loras:        " << engine_.loras().adapter_count()
        << (resolved_loras_dir_.empty() ? "" : " (dir: " + resolved_loras_dir_ + ")") << "\n"
        << "  dynamic_ml:   " << ml_on << "/" << ml_stats.size() << " plugins enabled"
        << " (bandit_updates=" << engine_.dynamic_ml().bandit().total_updates() << ")\n"
        << "  memory:       " << (memory_ && memory_->is_open() ? "OK" : "ERROR")
        << " (turns=" << (memory_ ? memory_->lifetime_turns() : 0)
        << ", docs=" << docs.size()
        << ", dir=" << (memory_ ? memory_->data_dir() : "") << ")\n"
        << "  connectivity: " << connectivity_.status_label() << "\n"
        << "  tools:        " << tools::ToolRuntime::kToolCount << " registered"
        << " (bwrap=" << (bwrap ? "yes" : "fallback-rlimit") << ")\n"
        << "  tts:          " << (tts_.is_enabled() ? "ON" : "OFF")
        << " (audio_out=" << (tts_.audio_output_enabled() ? "on" : "muted")
        << ", sr=" << tts::RoboticTTS::kSampleRate << "Hz"
        << ", queued=" << tts_st.clauses_enqueued << ")\n"
        << "  tui:          OK (offscreen_bytes=" << sample_frame.size() << ")\n";
    return oss.str();
}

int YaverApp::run_prompt_mode() {
    interactive_ = false;
    const std::string reply = process_input(opts_.prompt);
    if (!reply.empty()) {
        std::cout << reply;
        if (reply.back() != '\n') std::cout << '\n';
        std::cout.flush();
    }
    tts_.wait_idle(1500);
    shutdown();
    return 0;
}

int YaverApp::run_interactive_tui() {
    interactive_ = true;
    tui::TuiCallbacks cbs;
    cbs.on_submit = [this](const std::string& text) {
        if (busy_) {
            pending_inputs_.push_back(text);
            return;
        }
        busy_ = true;
        interrupted_.store(false, std::memory_order_release);
        (void)process_input(text);
        busy_ = false;
    };
    cbs.on_interrupt = [this]() {
        interrupted_.store(true, std::memory_order_release);
        tts_.stop_speaking();
        refresh_telemetry(tui::MascotState::IDLE, "INTERRUPTED");
    };
    cbs.on_quit = [this]() {
        quit_requested_ = true;
        tts_.stop_speaking();
    };
    tui_.set_callbacks(std::move(cbs));

    if (!tui_.start()) {
        std::cerr << "[YAVER] Interactive TTY unavailable. Use --prompt \"...\" or --check-self.\n";
        shutdown();
        return 1;
    }

    auto last_refresh = std::chrono::steady_clock::now();
    while (!quit_requested_ && !g_stop_signal && tui_.is_running()) {
        if (!pending_inputs_.empty() && !busy_) {
            std::string next = std::move(pending_inputs_.front());
            pending_inputs_.pop_front();
            busy_ = true;
            interrupted_.store(false, std::memory_order_release);
            (void)process_input(next);
            busy_ = false;
        }

        const bool alive = tui_.poll_once(60);
        if (!alive) break;

        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_refresh).count() >= 120) {
            last_refresh = now;
            tui::MascotState m = tui::MascotState::IDLE;
            if (tts_.is_speaking()) {
                m = tui::MascotState::SPEAKING;
            } else if (sticky_mascot_ticks_ > 0) {
                --sticky_mascot_ticks_;
                m = sticky_mascot_;
            }
            refresh_telemetry(m);
        }
    }

    shutdown();
    return 0;
}

int YaverApp::run() {
    if (opts_.show_help) {
        std::cout << usage_text();
        return 0;
    }
    if (!initialized_) {
        std::string err;
        if (!init(&err)) {
            std::cerr << "[YAVER] Init failed: " << err << "\n";
            return 1;
        }
    }
    if (opts_.check_self) {
        std::cout << run_self_check();
        shutdown();
        return 0;
    }
    if (!opts_.prompt.empty()) {
        return run_prompt_mode();
    }
    return run_interactive_tui();
}

bool YaverApp::handle_permission_request(const tools::PermissionRequest& req) {
    // Non-interactive mode is strictly fail-closed.
    if (!interactive_ || !tui_.is_running()) {
        tui::ChatMessage m;
        m.role = tui::MessageRole::SYSTEM;
        m.title = "Permission Denied (non-interactive)";
        m.content = req.action_type + " on " + req.target + " denied (fail-closed mode).";
        m.timestamp = now_hhmm();
        tui_.add_message(std::move(m));
        return false;
    }

    std::optional<bool> decision;
    tui::TuiCallbacks saved_cb;
    tui::PermissionRequest ui_req;
    ui_req.active = true;
    ui_req.action_type = req.action_type;
    ui_req.target_path = req.target;
    ui_req.preview = req.preview_diff_or_cmd;
    if (!req.risk_reason.empty()) {
        ui_req.preview = "[" + req.risk_reason + "]\n" + ui_req.preview;
    }

    tui_.set_permission_request(ui_req);
    refresh_telemetry(tui::MascotState::PERMISSION_WAIT, "AWAITING APPROVAL");
    tui_.render_now();

    tui::TuiCallbacks wait_cb;
    wait_cb.on_permission_decision = [&decision](bool allowed) {
        decision = allowed;
    };
    wait_cb.on_interrupt = [this, &decision]() {
        interrupted_.store(true, std::memory_order_release);
        decision = false;
    };
    wait_cb.on_quit = [this, &decision]() {
        quit_requested_ = true;
        decision = false;
    };

    // Swap callbacks cleanly while modal is active, then restore normal interactive callbacks.
    tui_.set_callbacks(std::move(wait_cb));
    while (!decision.has_value() && !quit_requested_ && !g_stop_signal && tui_.is_running()) {
        if (!tui_.poll_once(40)) {
            decision = false;
            break;
        }
        refresh_telemetry(tui::MascotState::PERMISSION_WAIT);
    }
    tui_.clear_permission_request();

    tui::TuiCallbacks restore;
    restore.on_submit = [this](const std::string& text) {
        if (busy_) {
            pending_inputs_.push_back(text);
            return;
        }
        busy_ = true;
        interrupted_.store(false, std::memory_order_release);
        (void)process_input(text);
        busy_ = false;
    };
    restore.on_interrupt = [this]() {
        interrupted_.store(true, std::memory_order_release);
        tts_.stop_speaking();
        refresh_telemetry(tui::MascotState::IDLE, "INTERRUPTED");
    };
    restore.on_quit = [this]() {
        quit_requested_ = true;
        tts_.stop_speaking();
    };
    tui_.set_callbacks(std::move(restore));

    const bool allowed = decision.value_or(false);
    refresh_telemetry(tui::MascotState::TOOL_EXEC, allowed ? "APPROVED" : "DENIED");
    return allowed;
}

std::string YaverApp::process_input(std::string_view input) {
    const std::string trimmed = trim(input);
    if (trimmed.empty()) return "";
    if (!initialized_) {
        std::string err;
        if (!init(&err)) return "[ERROR] " + err;
    }

    if (trimmed.front() == '/') {
        return handle_slash_command(trimmed);
    }
    return run_agent_turn(trimmed);
}

std::string YaverApp::handle_slash_command(std::string_view raw) {
    const auto [cmd_raw, arg] = split_first_word(raw);
    const std::string cmd = lower_ascii(cmd_raw);

    tui::ChatMessage umsg;
    umsg.role = tui::MessageRole::USER;
    umsg.title = "You";
    umsg.content = std::string(raw);
    umsg.timestamp = now_hhmm();
    tui_.add_message(std::move(umsg));

    std::string reply;
    bool push_system_card = true;

    if (cmd == "/help") {
        reply = cmd_help();
    } else if (cmd == "/voice") {
        reply = cmd_voice(arg);
    } else if (cmd == "/loop") {
        reply = cmd_loop(arg);
    } else if (cmd == "/lora") {
        reply = cmd_lora(arg);
    } else if (cmd == "/ml") {
        reply = cmd_ml(arg);
    } else if (cmd == "/docs") {
        reply = cmd_docs(arg);
    } else if (cmd == "/memory") {
        reply = cmd_memory(arg);
    } else if (cmd == "/sandbox") {
        reply = cmd_sandbox(arg);
        if (reply.find("DELETE BLOCKED") != std::string::npos) {
            push_system_card = false; // Delete-Shield card already pushed
        }
    } else if (cmd == "/bridge") {
        reply = cmd_bridge(arg);
        if (reply.find("DELETE BLOCKED") != std::string::npos) {
            push_system_card = false;
        }
    } else if (cmd == "/net") {
        reply = cmd_net();
    } else if (cmd == "/status") {
        reply = cmd_status();
    } else if (cmd == "/hud") {
        tui_.toggle_hud();
        reply = std::string("HUD rail ") + (tui_.hud_visible() ? "shown." : "hidden.");
    } else if (cmd == "/quit" || cmd == "/exit") {
        quit_requested_ = true;
        tts_.stop_speaking();
        reply = "Flushing continuous Jarvis memory and exiting.";
    } else {
        reply = "Unknown command: " + cmd + ". Type /help for available commands.";
    }

    if (push_system_card && !reply.empty()) {
        tui::ChatMessage smsg;
        smsg.role = tui::MessageRole::SYSTEM;
        smsg.title = cmd;
        smsg.content = sanitize_for_display(reply);
        smsg.timestamp = now_hhmm();
        tui_.add_message(std::move(smsg));
    }

    refresh_telemetry(sticky_mascot_ticks_ > 0 ? sticky_mascot_ : tui::MascotState::IDLE);
    if (interactive_) tui_.render_now();
    return reply;
}

std::string YaverApp::cmd_help() const {
    return
        "YAVER Commands (single continuous entity — no new/switch session):\n"
        "  /help                                  Show this command list\n"
        "  /voice [on|off|status]                 Control robotic English streaming TTS\n"
        "  /loop [auto|1|2]                       Control Looped Latent Core depth\n"
        "  /lora list|auto|set <name> <w>|\n"
        "        load <path>|unload <name>        Manage Dynamic LoRA adapters\n"
        "  /ml list|enable <name|id>|\n"
        "      disable <name|id>                  Manage 6 parallel DynamicML plugins\n"
        "  /docs [list|read <name>]               Inspect living Markdown knowledge docs\n"
        "  /memory [stats|search <query>]         Inspect/search continuous Jarvis memory\n"
        "  /sandbox [status|run <cmd>]            Run command in sandbox (delete-shielded)\n"
        "  /bridge [list|stage <path>|\n"
        "           diff <id>|apply <id>]         Stage, diff, or apply bridged changes\n"
        "  /net                                   Probe internet connectivity now\n"
        "  /status                                Show full runtime telemetry\n"
        "  /hud                                   Toggle right-hand HUD rail\n"
        "  /quit | /exit                          Flush memory & exit cleanly\n"
        "Keys: Ctrl+Q quit · Ctrl+C interrupt · Tab autocomplete · Up/Down history · PgUp/PgDn scroll";
}

std::string YaverApp::cmd_voice(std::string_view arg) {
    const std::string sub = lower_ascii(trim(arg));
    if (sub == "on") {
        tts_.set_enabled(true);
        if (memory_) memory_->set_voice_enabled(true);
        return "Voice enabled (robotic English streaming TTS ON, persisted).";
    }
    if (sub == "off") {
        tts_.set_enabled(false);
        if (memory_) memory_->set_voice_enabled(false);
        return "Voice disabled (persisted).";
    }
    if (sub.empty() || sub == "status") {
        const auto st = tts_.stats();
        return std::string("Voice: ") + (tts_.is_enabled() ? "ON" : "OFF") +
               " | audio_output: " + (tts_.audio_output_enabled() ? "ON" : "MUTED") +
               " | speaking: " + (tts_.is_speaking() ? "yes" : "no") +
               " | synthesized: " + std::to_string(st.clauses_synthesized) + " clauses";
    }
    return "Usage: /voice [on|off|status]";
}

std::string YaverApp::cmd_loop(std::string_view arg) {
    const std::string sub = lower_ascii(trim(arg));
    if (sub.empty()) {
        return std::string("Loop depth mode: ") +
               (force_loop_depth_ == 0 ? "auto" : std::to_string(force_loop_depth_));
    }
    if (sub == "auto") {
        force_loop_depth_ = 0;
        if (memory_) memory_->set_state("loop_mode", "auto");
        return "Loop depth set to auto (NeuralEngine + ChaosDetector).";
    }
    if (sub == "1") {
        force_loop_depth_ = 1;
        if (memory_) memory_->set_state("loop_mode", "1");
        return "Loop depth forced to L1 (single pass).";
    }
    if (sub == "2") {
        force_loop_depth_ = 2;
        if (memory_) memory_->set_state("loop_mode", "2");
        return "Loop depth forced to L2 (double recurrent pass).";
    }
    return "Usage: /loop auto|1|2";
}

std::string YaverApp::cmd_lora(std::string_view arg) {
    const auto [sub_raw, rest] = split_first_word(arg);
    const std::string sub = lower_ascii(sub_raw);

    if (sub.empty() || sub == "list") {
        const auto list = engine_.loras().snapshot();
        if (list.empty()) return "No .ylora adapters loaded.";
        std::ostringstream oss;
        oss << "Loaded Dynamic LoRA adapters (" << list.size() << "):\n";
        for (const auto& l : list) {
            oss << "  - " << l.name << " (r=" << l.rank << ", w=" << l.weight
                << (l.overridden ? " [manual]" : " [auto]") << ") " << l.path << "\n";
        }
        return oss.str();
    }
    if (sub == "auto") {
        engine_.loras().clear_all_overrides();
        return "All Dynamic LoRA overrides cleared; returned to auto router+bandit mixing.";
    }
    if (sub == "set") {
        const auto [name, w_str] = split_first_word(rest);
        float w = 0.0f;
        if (name.empty() || !parse_float_arg(w_str, w)) {
            return "Usage: /lora set <name> <weight>";
        }
        if (!engine_.loras().set_override(name, std::clamp(w, 0.0f, 2.0f))) {
            return "LoRA adapter not found: " + name;
        }
        return "Set LoRA '" + name + "' override weight to " + std::to_string(std::clamp(w, 0.0f, 2.0f)) + ".";
    }
    if (sub == "load") {
        if (rest.empty()) return "Usage: /lora load <path>";
        std::string err;
        if (!engine_.loras().load_adapter(rest, &err)) {
            return "Failed to load LoRA: " + err;
        }
        return "Loaded LoRA adapter from: " + rest;
    }
    if (sub == "unload") {
        if (rest.empty()) return "Usage: /lora unload <name>";
        if (!engine_.loras().unload_adapter(rest)) {
            return "LoRA adapter not found: " + rest;
        }
        return "Unloaded LoRA adapter: " + rest;
    }
    return "Usage: /lora list|auto|set <name> <w>|load <path>|unload <name>";
}

std::string YaverApp::cmd_ml(std::string_view arg) {
    const auto [sub_raw, rest] = split_first_word(arg);
    const std::string sub = lower_ascii(sub_raw);

    if (sub.empty() || sub == "list") {
        const auto list = engine_.dynamic_ml().statuses();
        std::ostringstream oss;
        oss << "DynamicML Plugins (" << list.size() << "):\n";
        for (const auto& s : list) {
            oss << "  [" << s.id << "] " << s.name << " — "
                << (s.enabled ? "ON " : "OFF")
                << " (calls=" << s.calls << ", gate=" << s.last_gate
                << ", last=" << s.last_latency_us << "us)\n";
        }
        return oss.str();
    }
    if (sub == "enable" || sub == "disable") {
        if (rest.empty()) return "Usage: /ml " + sub + " <name|id>";
        const bool on = (sub == "enable");
        int id = -1;
        bool ok = false;
        if (parse_int_arg(rest, id)) {
            ok = engine_.dynamic_ml().set_enabled(id, on);
        } else {
            ok = engine_.dynamic_ml().set_enabled(rest, on);
        }
        if (!ok) return "DynamicML plugin not found: " + rest;
        return "DynamicML plugin '" + rest + "' " + (on ? "enabled." : "disabled.");
    }
    return "Usage: /ml list|enable <name|id>|disable <name|id>";
}

std::string YaverApp::cmd_docs(std::string_view arg) {
    if (!memory_) return "JarvisMemory unavailable.";
    const auto [sub_raw, rest] = split_first_word(arg);
    const std::string sub = lower_ascii(sub_raw);

    if (sub.empty() || sub == "list") {
        const auto docs = memory_->doc_list();
        std::ostringstream oss;
        oss << "Living Markdown docs (" << docs.size() << " in " << memory_->docs_dir() << "):\n";
        for (const auto& d : docs) oss << "  - " << d << "\n";
        return oss.str();
    }
    if (sub == "read") {
        if (rest.empty()) return "Usage: /docs read <name>";
        std::string content;
        std::string err;
        if (!memory_->doc_read(rest, content, &err)) {
            return "Failed to read doc '" + rest + "': " + err;
        }
        return truncate_preview(content, 8192);
    }
    return "Usage: /docs [list|read <name>]";
}

std::string YaverApp::cmd_memory(std::string_view arg) {
    if (!memory_) return "JarvisMemory unavailable.";
    const auto [sub_raw, rest] = split_first_word(arg);
    const std::string sub = lower_ascii(sub_raw);

    if (sub.empty() || sub == "stats") {
        const auto facts = memory_->get_facts(1000);
        const auto docs = memory_->doc_list();
        std::ostringstream oss;
        oss << "Continuous Jarvis Memory Stats:\n"
            << "  data_dir:        " << memory_->data_dir() << "\n"
            << "  lifetime_turns:  " << memory_->lifetime_turns() << "\n"
            << "  stored_facts:    " << facts.size() << "\n"
            << "  living_docs:     " << docs.size() << "\n"
            << "  voice_enabled:   " << (memory_->voice_enabled() ? "ON" : "OFF") << "\n"
            << "  kv_cursor:       " << memory_->kv_cursor() << "\n"
            << "  bandit_updates:  " << engine_.dynamic_ml().bandit().total_updates();
        return oss.str();
    }
    if (sub == "search") {
        if (rest.empty()) return "Usage: /memory search <query>";
        const auto hits = memory_->search_memory(rest, {}, 8);
        if (hits.empty()) return "No memory hits for: " + rest;
        std::ostringstream oss;
        oss << "Memory hits (" << hits.size() << "):\n";
        for (const auto& h : hits) {
            oss << "  [" << h.source << "#" << h.id << " score=" << h.score << "] "
                << h.label << ": " << truncate_preview(h.content, 200) << "\n";
        }
        return oss.str();
    }
    return "Usage: /memory [stats|search <query>]";
}

std::string YaverApp::cmd_sandbox(std::string_view arg) {
    if (!tools_) return "ToolRuntime unavailable.";
    const auto [sub_raw, rest] = split_first_word(arg);
    const std::string sub = lower_ascii(sub_raw);

    if (sub.empty() || sub == "status") {
        uint32_t sf = 0, bf = 0;
        update_sandbox_counts(sf, bf);
        std::ostringstream oss;
        oss << "Sandbox Status:\n"
            << "  dir:           " << tools_->sandbox_dir() << "\n"
            << "  bwrap:         " << (tools_->is_bwrap_available() ? "available" : "fallback (rlimit)") << "\n"
            << "  sandbox_files: " << sf << "\n"
            << "  bridged_items: " << bf;
        return oss.str();
    }
    if (sub == "run") {
        if (rest.empty()) return "Usage: /sandbox run <cmd>";
        json::Value args = json::Value::make_object();
        args["command"] = rest;
        const auto tr = tools_->execute("sandbox_exec", args);
        if (tr.blocked_delete) {
            sticky_mascot_ = tui::MascotState::DELETE_BLOCKED;
            sticky_mascot_ticks_ = 30;
            tui::ChatMessage shield;
            shield.role = tui::MessageRole::DELETE_SHIELD;
            shield.title = "DELETE BLOCKED · Delete-Shield";
            shield.content = sanitize_for_display(tr.output);
            shield.manual_command = tr.manual_command;
            shield.timestamp = now_hhmm();
            tui_.add_message(std::move(shield));
            return "DELETE BLOCKED: " + tr.output +
                   (tr.manual_command.empty() ? "" : "\nManual command: " + tr.manual_command);
        }
        return sanitize_for_display(tr.output);
    }
    return "Usage: /sandbox [status|run <cmd>]";
}

std::string YaverApp::cmd_bridge(std::string_view arg) {
    if (!tools_) return "ToolRuntime unavailable.";
    const auto [sub_raw, rest] = split_first_word(arg);
    const std::string sub = lower_ascii(sub_raw);

    if (sub.empty() || sub == "list") {
        const std::string mpath = (fs::path(tools_->sandbox_dir()) / "manifest.json").string();
        const std::string raw = read_small_file(mpath);
        if (raw.empty()) return "No staged bridge items.";
        json::Value m;
        if (!json::parse(raw, m, nullptr) || !m.is_object()) {
            return "Bridge manifest unreadable.";
        }
        const json::Value& entries = m.contains("entries") ? m.at("entries") : m;
        if (!entries.is_object() || entries.as_object().empty()) {
            return "No staged bridge items.";
        }
        std::ostringstream oss;
        oss << "Staged bridge items (" << entries.as_object().size() << "):\n";
        for (const auto& [k, v] : entries.as_object()) {
            oss << "  - " << k << " -> " << v.get_string("host_path", "?")
                << " (" << v.get_string("status", "staged") << ")\n";
        }
        return oss.str();
    }
    if (sub == "stage") {
        if (rest.empty()) return "Usage: /bridge stage <path>";
        json::Value args = json::Value::make_object();
        args["path"] = rest;
        const auto tr = tools_->execute("bridge_stage", args);
        return sanitize_for_display(tr.output);
    }
    if (sub == "diff") {
        if (rest.empty()) return "Usage: /bridge diff <stage_id_or_path>";
        json::Value args = json::Value::make_object();
        args["stage_id"] = rest;
        args["path"] = rest;
        const auto tr = tools_->execute("bridge_diff", args);
        return sanitize_for_display(tr.output);
    }
    if (sub == "apply") {
        if (rest.empty()) return "Usage: /bridge apply <stage_id_or_path>";
        json::Value args = json::Value::make_object();
        args["stage_id"] = rest;
        args["path"] = rest;
        const auto tr = tools_->execute("bridge_apply", args);
        if (tr.blocked_delete) {
            sticky_mascot_ = tui::MascotState::DELETE_BLOCKED;
            sticky_mascot_ticks_ = 30;
            tui::ChatMessage shield;
            shield.role = tui::MessageRole::DELETE_SHIELD;
            shield.title = "DELETE BLOCKED · Delete-Shield";
            shield.content = sanitize_for_display(tr.output);
            shield.manual_command = tr.manual_command;
            shield.timestamp = now_hhmm();
            tui_.add_message(std::move(shield));
            return "DELETE BLOCKED: " + tr.output +
                   (tr.manual_command.empty() ? "" : "\nManual command: " + tr.manual_command);
        }
        return sanitize_for_display(tr.output);
    }
    return "Usage: /bridge [list|stage <path>|diff <name>|apply <name>]";
}

std::string YaverApp::cmd_net() {
    const bool online = connectivity_.probe_now();
    refresh_telemetry(tui::MascotState::IDLE, online ? "ONLINE" : "OFFLINE");
    return "Connectivity: " + connectivity_.status_label();
}

std::string YaverApp::cmd_status() const {
    const auto info = engine_.inspect();
    const auto et = engine_.telemetry();
    const auto ml_stats = engine_.dynamic_ml().statuses();
    size_t ml_on = 0;
    for (const auto& s : ml_stats) {
        if (s.enabled) ++ml_on;
    }
    uint32_t sf = 0, bf = 0;
    update_sandbox_counts(sf, bf);

    std::ostringstream oss;
    oss << "YAVER Status:\n"
        << "  engine:        " << engine_state_label(info.state)
        << (info.model_path.empty() ? " (no .yvr loaded)" : " (" + info.model_path + ")") << "\n";
    if (info.state == EngineState::READY) {
        oss << "  arch:          layers=" << info.num_layers
            << " hidden=" << info.hidden_size
            << " loop=" << info.loop_start_layer << ".." << info.loop_end_layer
            << " (max T=" << info.max_loop_steps << ")\n"
            << "  kv_ring:       " << et.kv_used << "/" << et.kv_capacity
            << " (sinks=" << et.kv_sink_len << ", evicted=" << et.kv_evicted << ")\n";
    }
    oss << "  loop_mode:     " << (force_loop_depth_ == 0 ? "auto" : std::to_string(force_loop_depth_)) << "\n"
        << "  loras:         " << engine_.loras().adapter_count() << " loaded\n"
        << "  dynamic_ml:    " << ml_on << "/" << ml_stats.size()
        << " active (bandit_updates=" << engine_.dynamic_ml().bandit().total_updates() << ")\n"
        << "  connectivity:  " << connectivity_.status_label() << "\n"
        << "  voice:         " << (tts_.is_enabled() ? "ON" : "OFF") << "\n"
        << "  memory:        " << (memory_ ? memory_->lifetime_turns() : 0)
        << " turns @ " << (memory_ ? memory_->data_dir() : "") << "\n"
        << "  sandbox:       " << sf << " files, " << bf << " bridged, bwrap="
        << (tools_ && tools_->is_bwrap_available() ? "yes" : "fallback");
    return oss.str();
}

std::string YaverApp::build_system_prompt(std::string_view user_text) const {
    const std::string recall = memory_ ? memory_->build_recall_context(user_text, {}, 2400) : "";
    std::string docs_line;
    if (memory_) {
        const auto docs = memory_->doc_list();
        for (size_t i = 0; i < docs.size(); ++i) {
            if (i > 0) docs_line += ", ";
            docs_line += docs[i];
        }
    }

    std::ostringstream oss;
    oss << "You are YAVER (Yunus's Agent for Verification, Execution and Research), "
        << "a single continuous local AI entity running offline-first on Linux.\n"
        << "Connectivity: " << connectivity_.status_label()
        << " | Voice: " << (tts_.is_enabled() ? "ON" : "OFF")
        << " | Loop: " << (force_loop_depth_ == 0 ? "auto" : ("L" + std::to_string(force_loop_depth_)))
        << " | Lifetime turns: " << (memory_ ? memory_->lifetime_turns() : 0) << "\n"
        << "Safety rules: NEVER delete files or directories (blocked deletes become safe manual commands). "
        << "Respect explicit user approval for file writes, edits, bridge applies, and mutating commands.\n"
        << "Tools: emit <tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>. "
        << "Available tools: ";
    const auto& names = tools::ToolRuntime::tool_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << names[i];
    }
    oss << ".\n";
    if (!docs_line.empty()) {
        oss << "Living docs: " << docs_line << "\n";
    }
    if (!recall.empty()) {
        oss << "Continuous Memory Recall:\n" << recall << "\n";
    }
    return oss.str();
}

std::string YaverApp::run_agent_turn(std::string_view user_text) {
    // Add user message to TUI immediately
    tui::ChatMessage umsg;
    umsg.role = tui::MessageRole::USER;
    umsg.title = "You";
    umsg.content = std::string(user_text);
    umsg.timestamp = now_hhmm();
    tui_.add_message(std::move(umsg));

    // Persist user turn atomically right away (single continuous entity)
    if (memory_) {
        memory_->record_turn_and_persist("user", user_text);
    }

    // Graceful no-weights informational mode
    if (!engine_.is_ready()) {
        const std::string info =
            "YAVER is running in no-weights mode (" + engine_state_label(engine_.state()) +
            "). No .yvr model is loaded yet.\n"
            "Model auto-discovery checks: --model <path>, $YAVER_MODEL, <exe_dir>/../models/, "
            "./models/, ~/.local/share/yaver/models/.\n"
            "Your turn was saved to continuous memory (lifetime turns: " +
            std::to_string(memory_ ? memory_->lifetime_turns() : 0) +
            "). All slash commands (/docs, /memory, /sandbox, /bridge, /voice, /net, /status) are active.";

        tui::ChatMessage amsg;
        amsg.role = tui::MessageRole::ASSISTANT;
        amsg.title = "YAVER (no weights)";
        amsg.content = info;
        amsg.timestamp = now_hhmm();
        tui_.add_message(std::move(amsg));
        if (memory_) {
            memory_->record_turn_and_persist("assistant", info);
            memory_->checkpoint();
        }
        refresh_telemetry(tui::MascotState::IDLE, "NO WEIGHTS");
        if (interactive_) tui_.render_now();
        return info;
    }

    // Build SmolLM3 ChatML prompt with pre-turn recall + connectivity + living docs
    const std::string sys_prompt = build_system_prompt(user_text);
    std::string hop_prompt =
        "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n"
        "<|im_start|>user\n" + std::string(user_text) + "<|im_end|>\n"
        "<|im_start|>assistant\n";

    std::string combined_output;
    std::string final_text;
    json::Value tool_log = json::Value::make_array();
    bool had_tool_call = false;
    bool all_tools_ok = true;
    bool saw_delete_block = false;
    bool aborted = false;
    int last_bandit_arm = 0;
    std::array<float, NeuralEngines::NUM_FEATURES> last_feats{};
    bool have_bandit_ctx = false;

    const auto turn_count = memory_ ? static_cast<int>(memory_->lifetime_turns()) : 0;

    for (int hop = 0; hop < kMaxToolHops; ++hop) {
        if (g_stop_signal || quit_requested_ || interrupted_.load(std::memory_order_acquire)) {
            aborted = true;
            break;
        }

        // Prepare live streaming assistant card
        tui::ChatMessage amsg;
        amsg.role = tui::MessageRole::ASSISTANT;
        amsg.title = (hop == 0) ? "YAVER" : ("YAVER (hop " + std::to_string(hop + 1) + ")");
        amsg.content = "";
        amsg.timestamp = now_hhmm();
        tui_.add_message(std::move(amsg));

        const tui::MascotState start_mascot =
            (force_loop_depth_ == 2) ? tui::MascotState::LOOPING_L2 : tui::MascotState::THINKING;
        refresh_telemetry(start_mascot, hop == 0 ? "THINKING" : "REASONING");
        if (interactive_) tui_.render_now();

        TelemetryContext tctx;
        tctx.prompt_text = user_text;
        tctx.is_online = connectivity_.is_online();
        tctx.last_tool_ok = last_tool_ok_;
        tctx.error_streak = error_streak_;
        tctx.context_pressure = (engine_.kv_ring().total_slot_capacity() > 0)
                                    ? (static_cast<float>(engine_.kv_ring().active_len(0, 0)) /
                                       static_cast<float>(engine_.kv_ring().total_slot_capacity()))
                                    : 0.0f;
        tctx.avg_token_entropy = engine_.telemetry().avg_token_entropy;
        tctx.turn_count = turn_count;
        last_feats = NeuralEngines::build_features(tctx);
        have_bandit_ctx = true;

        GenerateRequest req;
        req.prompt_text = hop_prompt;
        req.user_text = user_text;
        req.is_online = connectivity_.is_online();
        req.last_tool_ok = last_tool_ok_;
        req.error_streak = error_streak_;
        req.turn_count = turn_count;
        req.now_unix_sec = now_unix_sec();
        req.sampling.force_loop_depth = force_loop_depth_;

        auto last_render = std::chrono::steady_clock::now();
        req.on_token = [&](std::string_view utf8_chunk, int32_t /*token_id*/) -> bool {
            if (g_stop_signal || quit_requested_ || interrupted_.load(std::memory_order_acquire)) {
                return false;
            }
            if (!utf8_chunk.empty()) {
                const std::string clean = sanitize_for_display(utf8_chunk);
                if (!clean.empty()) {
                    tui_.append_to_last_assistant(clean);
                }
                if (tts_.is_enabled()) {
                    tts_.feed_token(utf8_chunk);
                }
            }
            if (interactive_) {
                const auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_render).count() >= 50) {
                    last_render = now;
                    tui_.poll_once(0);
                    if (g_stop_signal || quit_requested_ || interrupted_.load(std::memory_order_acquire)) {
                        return false;
                    }
                    tui::MascotState ms = tui::MascotState::THINKING;
                    if (tts_.is_speaking()) {
                        ms = tui::MascotState::SPEAKING;
                    } else if (force_loop_depth_ == 2) {
                        ms = tui::MascotState::LOOPING_L2;
                    }
                    refresh_telemetry(ms);
                    tui_.render_now();
                }
            }
            return true;
        };

        const GenerateResult gr = engine_.generate(req);
        tts_.flush();

        last_bandit_arm = gr.telemetry.ml_out.selected_arm;
        aborted = aborted || gr.aborted;

        const std::string hop_text = sanitize_for_display(gr.text);
        if (!combined_output.empty() && !hop_text.empty()) combined_output.push_back('\n');
        combined_output += hop_text;
        final_text = hop_text;

        const tui::MascotState post_mascot =
            (gr.telemetry.active_loop_depth >= 2) ? tui::MascotState::LOOPING_L2 : tui::MascotState::IDLE;
        refresh_telemetry(post_mascot);
        if (interactive_) tui_.render_now();

        if (aborted) break;

        // Parse and execute any <tool_call>...</tool_call> requests
        std::vector<std::string> parse_errs;
        const auto calls = tools::ToolRuntime::parse_tool_calls(gr.text, &parse_errs);
        if (calls.empty()) break;

        had_tool_call = true;
        std::ostringstream resp_prompt;
        resp_prompt << "<|im_start|>tool\n";

        for (const auto& tc : calls) {
            tui::ChatMessage cmsg;
            cmsg.role = tui::MessageRole::TOOL_CALL;
            cmsg.title = "Tool Call · " + tc.name;
            cmsg.content = sanitize_for_display(tc.raw_json.empty() ? json::dump(tc.arguments) : tc.raw_json);
            cmsg.timestamp = now_hhmm();
            tui_.add_message(std::move(cmsg));

            refresh_telemetry(tui::MascotState::TOOL_EXEC, "TOOL: " + tc.name);
            if (interactive_) tui_.render_now();

            const tools::ToolResult tr = tools_->execute(tc);
            last_tool_ok_ = tr.ok;
            error_streak_ = tr.ok ? 0 : (error_streak_ + 1);
            if (!tr.ok && !tr.blocked_delete) {
                all_tools_ok = false;
            }

            json::Value entry = json::Value::make_object();
            entry["name"] = tc.name;
            entry["ok"] = tr.ok;
            entry["blocked_delete"] = tr.blocked_delete;
            entry["denied"] = tr.denied;
            tool_log.push_back(std::move(entry));

            if (tr.blocked_delete) {
                saw_delete_block = true;
                sticky_mascot_ = tui::MascotState::DELETE_BLOCKED;
                sticky_mascot_ticks_ = 30;
                tui::ChatMessage shield;
                shield.role = tui::MessageRole::DELETE_SHIELD;
                shield.title = "DELETE BLOCKED · Delete-Shield";
                shield.content = sanitize_for_display(tr.output);
                shield.manual_command = tr.manual_command;
                shield.timestamp = now_hhmm();
                tui_.add_message(std::move(shield));
            } else {
                tui::ChatMessage rmsg;
                rmsg.role = tui::MessageRole::TOOL_RESPONSE;
                rmsg.title = "Tool Result · " + tc.name + (tr.ok ? " [OK]" : " [ERR]");
                rmsg.content = sanitize_for_display(truncate_preview(tr.output, 4096));
                rmsg.timestamp = now_hhmm();
                tui_.add_message(std::move(rmsg));
            }

            resp_prompt << "<tool_response>" << tr.to_json_string() << "</tool_response>\n";
            if (interactive_) tui_.render_now();
        }

        resp_prompt << "<|im_end|>\n<|im_start|>assistant\n";
        hop_prompt = resp_prompt.str();
    }

    // Post-turn hook: feed verified outcome reward into LinUCB bandit & persist atomically
    if (have_bandit_ctx) {
        float reward = 0.50f;
        if (!aborted && !combined_output.empty()) reward += 0.25f;
        if (had_tool_call) reward += all_tools_ok ? 0.20f : -0.25f;
        if (saw_delete_block) reward += 0.10f; // Delete-shield working as intended
        reward = std::clamp(reward, -1.0f, 1.0f);
        engine_.dynamic_ml().bandit().update(last_bandit_arm, last_feats, reward);
        save_bandit_state();
    }

    if (memory_) {
        json::Value meta = json::Value::make_object();
        meta["loop_depth"] = engine_.telemetry().active_loop_depth;
        meta["tok_per_sec"] = engine_.telemetry().decode_tok_per_sec;
        meta["aborted"] = aborted;
        const std::string tool_json = tool_log.as_array().empty() ? "" : json::dump(tool_log);
        memory_->record_turn_and_persist("assistant", combined_output, tool_json, json::dump(meta));
        memory_->set_kv_cursor(engine_.kv_ring().total_pushed(0, 0));
        memory_->checkpoint();
    }

    const tui::MascotState end_mascot =
        saw_delete_block ? tui::MascotState::DELETE_BLOCKED
        : (tts_.is_speaking() ? tui::MascotState::SPEAKING : tui::MascotState::IDLE);
    refresh_telemetry(end_mascot, aborted ? "ABORTED" : "READY");
    if (interactive_) tui_.render_now();

    return final_text.empty() ? combined_output : final_text;
}

} // namespace yaver::app
