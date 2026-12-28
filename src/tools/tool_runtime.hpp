#pragma once

#include "knowledge/library04k.hpp"
#include "knowledge/popup_templates.hpp"
#include "knowledge/yun_bridge.hpp"
#include "memory/jarvis_memory.hpp"
#include "popup/popup_manager.hpp"
#include "tools/connectivity.hpp"
#include "tools/mini_json.hpp"

#include <array>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::tools {

struct PermissionRequest {
    std::string action_type;         // e.g. "write_file", "edit_file", "bridge_apply", "run_terminal", "doc_append"
    std::string target;              // path, doc name, or working dir
    std::string preview_diff_or_cmd; // unified diff or exact shell command
    std::string risk_reason;
};

using PermissionCallback = std::function<bool(const PermissionRequest&)>;

struct DeleteCheckResult {
    bool blocked = false;
    std::string reason;
    std::string manual_command;
};

class DeleteShield {
public:
    static DeleteCheckResult check_command(std::string_view command);
    static DeleteCheckResult check_tool_request(std::string_view tool_name, const json::Value& args);
};

struct ParsedToolCall {
    std::string name;
    json::Value arguments; // JSON Object
    std::string raw_json;
};

struct ToolResult {
    bool ok = false;
    std::string tool_name;
    std::string output;
    json::Value data = json::Value::make_object();
    bool blocked_delete = false;
    bool denied = false;
    bool offline = false;
    std::string manual_command;

    std::string to_json_string() const;
};

struct ToolRuntimeConfig {
    std::string workspace_root = ".";
    std::string data_dir; // defaults to memory->data_dir() or JarvisMemory::default_data_dir()
    memory::JarvisMemory* memory = nullptr;
    const ConnectivityMonitor* connectivity = nullptr;
    const knowledge::Library04K* knowledge = nullptr;
    const knowledge::YunLiveBridge* yun_bridge = nullptr;
    const knowledge::PopupTemplateEngine* popup_templates = nullptr;
    popup::PopupManager* popups = nullptr;
    PermissionCallback permission_cb;
};

class ToolRuntime {
public:
    static constexpr size_t kToolCount = 27;
    static const std::array<std::string_view, kToolCount>& tool_names() noexcept;

    explicit ToolRuntime(ToolRuntimeConfig cfg);

    void set_permission_callback(PermissionCallback cb);
    const std::string& sandbox_dir() const noexcept { return sandbox_dir_; }
    const std::string& workspace_root() const noexcept { return workspace_root_; }

    // Parses <tool_call>{...}</tool_call> blocks outside <think>...</think> ranges.
    static std::vector<ParsedToolCall> parse_tool_calls(std::string_view assistant_text,
                                                        std::vector<std::string>* errors = nullptr);

    // Executes a named tool with JSON arguments.
    ToolResult execute(std::string_view tool_name, const json::Value& args);
    ToolResult execute(const ParsedToolCall& call);

    // Safe read-only classifier used by run_terminal permission gate.
    static bool is_read_only_command(std::string_view command);

    // Real unified diff generator (bounded memory for large files).
    static std::string make_unified_diff(std::string_view old_label,
                                         std::string_view new_label,
                                         std::string_view old_text,
                                         std::string_view new_text);

    bool is_bwrap_available() const;

private:
    ToolResult tool_web_search(const json::Value& args);
    ToolResult tool_web_fetch(const json::Value& args);
    ToolResult tool_read_document(const json::Value& args);
    ToolResult tool_read_file(const json::Value& args);
    ToolResult tool_list_dir(const json::Value& args);
    ToolResult tool_find_files(const json::Value& args);
    ToolResult tool_grep_text(const json::Value& args);
    ToolResult tool_computer_search(const json::Value& args);
    ToolResult tool_write_file(const json::Value& args);
    ToolResult tool_edit_file(const json::Value& args);
    ToolResult tool_run_terminal(const json::Value& args);
    ToolResult tool_sandbox_exec(const json::Value& args);
    ToolResult tool_bridge_stage(const json::Value& args);
    ToolResult tool_bridge_diff(const json::Value& args);
    ToolResult tool_bridge_apply(const json::Value& args);
    ToolResult tool_memory_search(const json::Value& args);
    ToolResult tool_memory_save_fact(const json::Value& args);
    ToolResult tool_doc_read(const json::Value& args);
    ToolResult tool_doc_append(const json::Value& args);
    ToolResult tool_doc_list(const json::Value& args);
    ToolResult tool_knowledge_search(const json::Value& args);
    ToolResult tool_knowledge_read(const json::Value& args);
    ToolResult tool_yun_search(const json::Value& args);
    ToolResult tool_yun_read(const json::Value& args);
    ToolResult tool_popup_open(const json::Value& args);
    ToolResult tool_popup_update(const json::Value& args);
    ToolResult tool_popup_list(const json::Value& args);

    std::string resolve_path(std::string_view p) const;
    bool request_permission(const PermissionRequest& req) const;
    bool is_online() const noexcept;
    bool create_backup_if_exists(const std::string& path, std::string& out_backup, std::string* err) const;

    json::Value load_manifest_locked() const;
    bool save_manifest_locked(const json::Value& manifest, std::string* err) const;
    static bool is_valid_stage_id(std::string_view id) noexcept;
    std::string find_stage_id_locked(const json::Value& manifest,
                                     const std::string& stage_id,
                                     const std::string& path_hint) const;
    bool ensure_bwrap_probed() const;

    std::string workspace_root_;
    std::string data_dir_;
    std::string sandbox_dir_;
    std::string staged_root_;
    std::string manifest_path_;
    memory::JarvisMemory* memory_ = nullptr;
    const ConnectivityMonitor* connectivity_ = nullptr;
    const knowledge::Library04K* knowledge_ = nullptr;
    const knowledge::YunLiveBridge* yun_bridge_ = nullptr;
    const knowledge::PopupTemplateEngine* popup_templates_ = nullptr;
    popup::PopupManager* popups_ = nullptr;
    mutable std::mutex perm_mu_;
    PermissionCallback permission_cb_;
    mutable std::mutex bridge_mu_;
    mutable std::mutex bwrap_mu_;
    mutable bool bwrap_probed_ = false;
    mutable bool bwrap_ok_ = false;
};

} // namespace yaver::tools
