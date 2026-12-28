#pragma once

#include "cognition/pillar_c_facade.hpp"
#include "knowledge/bg_ml_supervisor.hpp"
#include "knowledge/cognitive_controller.hpp"
#include "knowledge/knowledge_ml.hpp"
#include "knowledge/library04k.hpp"
#include "knowledge/popup_templates.hpp"
#include "knowledge/yun_bridge.hpp"
#include "memory/jarvis_memory.hpp"
#include "model/compute_pool.hpp"
#include "model/engine.hpp"
#include "popup/popup_manager.hpp"
#include "tools/connectivity.hpp"
#include "tools/tool_runtime.hpp"
#include "tts/robotic_tts.hpp"
#include "tui/tui.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace yaver::app {

struct AppOptions {
    std::string model_path;               // --model <path>
    std::string loras_dir;                // --loras <dir>
    std::string data_dir;                 // --data-dir <dir> (default ~/.local/share/yaver)
    std::string kb_path;                  // --kb <path> (library04Kn0wledge.ykb)
    std::string workspace_root;           // defaults to current working directory
    std::string prompt;                   // --prompt "<text>" (non-interactive single turn)
    int num_threads = 6;                  // --threads <N> (clamped 1..6)
    CpuMode cpu_mode = CpuMode::BALANCED; // --cpu-mode <eco|balanced|turbo>
    bool no_voice = false;                // --no-voice
    bool disable_audio = false;           // disable pw-cat/aplay subprocess output (tests)
    bool check_self = false;              // --check-self
    bool show_help = false;               // --help
};

// Single Continuous Entity ("Jarvis") application orchestrator wiring:
//   YaverModelEngine + DynamicMLManager + DynamicLoraBank + JarvisMemory +
//   Library04K + KnowledgeRerankerMLP + BackgroundMLSupervisor + PopupManager +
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

    // Initializes memory, knowledge, background ML, popups, bandit state,
    // connectivity monitor, model discovery/load, ToolRuntime, TTS, TUI history
    // restoration, and POSIX signal handlers.
    bool init(std::string* err = nullptr);

    // Executes CLI mode (--help / --check-self / --prompt / interactive TUI).
    int run();

    // Processes a single user submission (slash command or agentic model turn).
    // Safe to call directly in headless end-to-end tests.
    std::string process_input(std::string_view input);

    // Non-blocking live follow-up steering while a turn is actively running.
    // Persists to JarvisMemory, displays a LIVE_MERGE card, and triggers KV-preserving pivot.
    void submit_live_followup(std::string_view text);

    // Idempotent shutdown: signals stop, joins turn thread, stops background ML,
    // persists reranker/bg_ml/bandit state, closes popups, checkpoints JarvisMemory,
    // stops ConnectivityMonitor, stops TUI, and restores prior signal handlers.
    void shutdown();

    bool is_initialized() const noexcept { return initialized_; }
    bool is_interactive() const noexcept { return interactive_; }
    bool quit_requested() const noexcept { return quit_requested_.load(std::memory_order_acquire); }
    bool is_busy() const noexcept { return busy_.load(std::memory_order_acquire); }
    int force_loop_depth() const noexcept { return force_loop_depth_.load(std::memory_order_acquire); }
    const std::string& resolved_model_path() const noexcept { return resolved_model_path_; }
    const std::string& resolved_loras_dir() const noexcept { return resolved_loras_dir_; }
    const std::string& resolved_popup_helper() const noexcept { return resolved_popup_helper_; }

    CpuMode cpu_mode() const noexcept { return cpu_mode_.load(std::memory_order_acquire); }
    void set_cpu_mode(CpuMode mode) noexcept;

    memory::JarvisMemory* memory() noexcept { return memory_.get(); }
    const memory::JarvisMemory* memory() const noexcept { return memory_.get(); }
    YaverModelEngine& engine() noexcept { return engine_; }
    const YaverModelEngine& engine() const noexcept { return engine_; }
    knowledge::Library04K& knowledge() noexcept { return kb_; }
    const knowledge::Library04K& knowledge() const noexcept { return kb_; }
    knowledge::YunLiveBridge& yun_bridge() noexcept { return yun_bridge_; }
    const knowledge::YunLiveBridge& yun_bridge() const noexcept { return yun_bridge_; }
    knowledge::CognitiveController& cognitive() noexcept { return cognitive_; }
    const knowledge::CognitiveController& cognitive() const noexcept { return cognitive_; }
    cognition::PillarCOrchestrator& pillar_c() noexcept { return pillar_c_; }
    const cognition::PillarCOrchestrator& pillar_c() const noexcept { return pillar_c_; }
    knowledge::BackgroundMLSupervisor& bg_ml() noexcept { return bg_ml_; }
    const knowledge::BackgroundMLSupervisor& bg_ml() const noexcept { return bg_ml_; }
    knowledge::PopupTemplateEngine& popup_templates() noexcept { return popup_templates_; }
    const knowledge::PopupTemplateEngine& popup_templates() const noexcept { return popup_templates_; }
    popup::PopupManager& popups() noexcept { return popups_; }
    const popup::PopupManager& popups() const noexcept { return popups_; }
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
    std::string cmd_cpu(std::string_view arg);
    std::string cmd_kb(std::string_view arg);
    std::string cmd_yun(std::string_view arg);
    std::string cmd_popup(std::string_view arg);
    std::string cmd_lora(std::string_view arg);
    std::string cmd_feedback(std::string_view arg);
    std::string cmd_ml(std::string_view arg);
    std::string cmd_docs(std::string_view arg);
    std::string cmd_memory(std::string_view arg);
    std::string cmd_sandbox(std::string_view arg);
    std::string cmd_bridge(std::string_view arg);
    std::string cmd_net();
    std::string cmd_status() const;

    std::string run_agent_turn(std::string_view user_text);
    bool enqueue_followup(std::string text, bool require_busy);
    std::string drain_live_followups();
    bool cancelled() const noexcept;
    void maybe_open_assisted_popup(std::string_view active_user_text,
                                   std::string_view assistant_output,
                                   bool wants_file_save,
                                   bool prefer_report_popup = false);
    std::string build_system_prompt() const;
    std::vector<float> memory_embedding(std::string_view text) const;
    std::deque<std::string> pending_personal_queries_;
    bool handle_permission_request(const tools::PermissionRequest& req);
    void refresh_telemetry(tui::MascotState mascot_state, std::string_view status_note = "");
    void capture_engine_telemetry();
    void restore_history_to_tui();
    void refresh_sandbox_counts_cache();
    void update_sandbox_counts(uint32_t& sandbox_files, uint32_t& bridged_files) const;
    memory::LearningState capture_learning() const;
    bool restore_learning(const memory::LearningState& state);
    bool refresh_learning();
    bool save_learning(const memory::TurnRecord* expected = nullptr, std::string_view metadata = {});
    int64_t learning_revision_ = 0;
    uint64_t saved_bandit_updates_ = 0;
    uint64_t saved_reranker_updates_ = 0;
    uint64_t saved_observations_ = 0;
    uint64_t saved_evolutions_ = 0;
    uint64_t saved_heals_ = 0;

    void install_signal_handlers();
    void restore_signal_handlers();

    AppOptions opts_;
    std::atomic<bool> initialized_{false};
    std::atomic<bool> shutdown_done_{false};
    std::atomic<bool> interactive_{false};
    std::atomic<bool> quit_requested_{false};
    std::atomic<bool> busy_{false};
    std::atomic<bool> interrupted_{false};
    std::atomic<CpuMode> cpu_mode_{CpuMode::BALANCED};

    std::string resolved_model_path_;
    std::string resolved_loras_dir_;
    std::string resolved_popup_helper_;
    std::atomic<int> force_loop_depth_{0}; // 0 = auto, 1..4 = forced
    bool last_tool_ok_ = true;
    int error_streak_ = 0;
    std::atomic<tui::MascotState> sticky_mascot_{tui::MascotState::IDLE};
    std::atomic<int> sticky_mascot_ticks_{0};

    // Cached sandbox/bridge counts (primed at startup, refreshed only on mutating/sandbox/bridge tools)
    std::atomic<uint32_t> sandbox_files_{0};
    std::atomic<uint32_t> bridged_files_{0};

    // Cached scalar engine telemetry (lock-free read from TUI thread while turn_thread_ runs)
    std::atomic<double> cached_tok_per_sec_{0.0};
    std::atomic<int> cached_active_loop_depth_{1};
    std::atomic<uint32_t> cached_kv_used_{0};
    std::atomic<uint32_t> cached_kv_cap_{4096};
    std::atomic<uint32_t> cached_kv_sinks_{64};
    std::atomic<float> cached_eff_temp_{0.65f};
    std::atomic<float> cached_eff_top_p_{0.90f};
    std::atomic<float> cached_chaos_score_{0.0f};
    std::array<std::atomic<bool>, 6> cached_ml_active_{};

    // Dedicated background turn worker + LiveSteeringChannel
    std::thread::id ui_thread_id_{};
    std::thread turn_thread_;
    std::mutex live_mu_;
    std::deque<std::string> live_followups_;
    std::atomic<bool> has_live_followup_{false};

    // Thread-safe Permission Modal bridge (turn_thread_ waits, main TUI thread decides)
    std::mutex perm_mu_;
    std::condition_variable perm_cv_;
    bool perm_pending_ = false;
    bool perm_decided_ = false;
    bool perm_allowed_ = false;

    std::unique_ptr<memory::JarvisMemory> memory_;
    YaverModelEngine engine_;
    knowledge::Library04K kb_;
    knowledge::YunLiveBridge yun_bridge_;
    knowledge::CognitiveController cognitive_;
    cognition::PillarCOrchestrator pillar_c_;
    knowledge::KnowledgeRerankerMLP kb_reranker_;
    knowledge::PopupTemplateEngine popup_templates_;
    knowledge::BackgroundMLSupervisor bg_ml_;
    popup::PopupManager popups_;
    tools::ConnectivityMonitor connectivity_;
    std::unique_ptr<tools::ToolRuntime> tools_;
    tts::RoboticTTS tts_;
    tui::YaverTui tui_;

    bool signals_installed_ = false;
};

} // namespace yaver::app
