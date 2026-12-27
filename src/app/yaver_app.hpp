#pragma once

#include "memory/jarvis_memory.hpp"
#include "model/engine.hpp"
#include "tools/connectivity.hpp"
#include "tools/tool_runtime.hpp"
#include "tts/robotic_tts.hpp"
#include "tui/tui.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <string_view>

namespace yaver::app {

struct AppOptions {
    std::string model_path;      // --model <path>
    std::string loras_dir;       // --loras <dir>
    std::string data_dir;        // --data-dir <dir> (default ~/.local/share/yaver)
    std::string workspace_root;  // defaults to current working directory
    std::string prompt;          // --prompt "<text>" (non-interactive single turn)
    int num_threads = 6;         // --threads <N> (clamped 1..6)
    bool no_voice = false;       // --no-voice
    bool disable_audio = false;  // disable pw-cat/aplay subprocess output (tests)
    bool check_self = false;     // --check-self
    bool show_help = false;      // --help
};

// Single Continuous Entity ("Jarvis") application orchestrator wiring:
//   YaverModelEngine + DynamicMLManager + DynamicLoraBank + JarvisMemory +
//   ConnectivityMonitor + ToolRuntime + RoboticTTS + YaverTui.
// By design, there is NO "new session" or "switch session" command or mode.
class YaverApp {
public:
    static constexpr int kMaxToolHops = 6;

    static bool parse_cli(int argc, char** argv, AppOptions& out, std::string* err = nullptr);
    static std::string usage_text();

    explicit YaverApp(AppOptions opts = {});
    ~YaverApp();

    YaverApp(const YaverApp&) = delete;
    YaverApp& operator=(const YaverApp&) = delete;

    // Initializes memory, bandit state, connectivity monitor, model discovery/load,
    // ToolRuntime, TTS, TUI history restoration, and POSIX signal handlers.
    bool init(std::string* err = nullptr);

    // Executes CLI mode (--help / --check-self / --prompt / interactive TUI).
    int run();

    // Processes a single user submission (slash command or agentic model turn).
    // Safe to call directly in headless end-to-end tests.
    std::string process_input(std::string_view input);

    // Idempotent shutdown: stops TTS, persists bandit state, checkpoints JarvisMemory,
    // stops ConnectivityMonitor, stops TUI, and restores prior signal handlers.
    void shutdown();

    bool is_initialized() const noexcept { return initialized_; }
    bool is_interactive() const noexcept { return interactive_; }
    bool quit_requested() const noexcept { return quit_requested_; }
    int force_loop_depth() const noexcept { return force_loop_depth_; }
    const std::string& resolved_model_path() const noexcept { return resolved_model_path_; }
    const std::string& resolved_loras_dir() const noexcept { return resolved_loras_dir_; }

    memory::JarvisMemory* memory() noexcept { return memory_.get(); }
    const memory::JarvisMemory* memory() const noexcept { return memory_.get(); }
    YaverModelEngine& engine() noexcept { return engine_; }
    const YaverModelEngine& engine() const noexcept { return engine_; }
    tools::ToolRuntime* tools() noexcept { return tools_.get(); }
    const tools::ToolRuntime* tools() const noexcept { return tools_.get(); }
    tts::RoboticTTS& tts() noexcept { return tts_; }
    const tts::RoboticTTS& tts() const noexcept { return tts_; }
    tui::YaverTui& tui() noexcept { return tui_; }
    const tui::YaverTui& tui() const noexcept { return tui_; }
    tools::ConnectivityMonitor& connectivity() noexcept { return connectivity_; }
    const tools::ConnectivityMonitor& connectivity() const noexcept { return connectivity_; }

private:
    std::string discover_model_path() const;
    std::string discover_loras_dir(const std::string& model_path) const;
    std::string run_self_check();
    int run_prompt_mode();
    int run_interactive_tui();

    std::string handle_slash_command(std::string_view raw);
    std::string cmd_help() const;
    std::string cmd_voice(std::string_view arg);
    std::string cmd_loop(std::string_view arg);
    std::string cmd_lora(std::string_view arg);
    std::string cmd_ml(std::string_view arg);
    std::string cmd_docs(std::string_view arg);
    std::string cmd_memory(std::string_view arg);
    std::string cmd_sandbox(std::string_view arg);
    std::string cmd_bridge(std::string_view arg);
    std::string cmd_net();
    std::string cmd_status() const;

    std::string run_agent_turn(std::string_view user_text);
    std::string build_system_prompt(std::string_view user_text) const;
    bool handle_permission_request(const tools::PermissionRequest& req);
    void refresh_telemetry(tui::MascotState mascot_state, std::string_view status_note = "");
    void restore_history_to_tui();
    void update_sandbox_counts(uint32_t& sandbox_files, uint32_t& bridged_files) const;
    void save_bandit_state() const;

    void install_signal_handlers();
    void restore_signal_handlers();

    AppOptions opts_;
    bool initialized_ = false;
    bool shutdown_done_ = false;
    bool interactive_ = false;
    bool quit_requested_ = false;
    bool busy_ = false;
    std::atomic<bool> interrupted_{false};

    std::string resolved_model_path_;
    std::string resolved_loras_dir_;
    int force_loop_depth_ = 0; // 0 = auto, 1 = L1, 2 = L2
    bool last_tool_ok_ = true;
    int error_streak_ = 0;
    tui::MascotState sticky_mascot_ = tui::MascotState::IDLE;
    int sticky_mascot_ticks_ = 0;
    std::deque<std::string> pending_inputs_;

    std::unique_ptr<memory::JarvisMemory> memory_;
    YaverModelEngine engine_;
    tools::ConnectivityMonitor connectivity_;
    std::unique_ptr<tools::ToolRuntime> tools_;
    tts::RoboticTTS tts_;
    tui::YaverTui tui_;

    bool signals_installed_ = false;
};

} // namespace yaver::app
