#pragma once

#include "knowledge/library04k.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace yaver::knowledge {

class YunLiveBridge;

struct PopupRenderPlan {
    bool matched = false;
    std::string template_id;
    std::string title;
    std::string html;
    int width = 860;
    int height = 640;
    std::string summary;
    std::string source_origin; // "curated", "yuncomponents", "library04k", "hybrid", "report"
    std::vector<std::string> reference_ids;
};

struct CuratedTemplateInfo {
    std::string id;
    std::string title;
    std::string category;
    std::string summary;
    std::vector<std::string> keywords;
    int width = 860;
    int height = 640;
};

// Ranks curated offline micro-tool templates + live YunLiveBridge (~/.yuncomponents)
// + Library04K HTML/CSS/JS templates and produces hardened ephemeral HTML payloads
// plus live EVAL_JS patch snippets for mid-chat popup tweaks.
class PopupTemplateEngine {
public:
    PopupTemplateEngine() = default;

    // Plans an ephemeral rendered HTML popup for a user prompt.
    // Checks curated interactive tools first, then optional live YunLiveBridge components,
    // then Library04K HTML templates, and finally the clean studio scratchpad shell.
    PopupRenderPlan plan_popup(std::string_view prompt,
                               const Library04K* lib = nullptr,
                               const YunLiveBridge* yun_bridge = nullptr) const;

    bool get_curated_template(std::string_view template_id, PopupRenderPlan& out) const;
    std::vector<CuratedTemplateInfo> list_curated_templates() const;

    // Generates a safe self-contained JS snippet for EVAL_JS live updates to an open popup.
    // Returns a compact status string so bidirectional EVAL_RESULT confirms what changed.
    static std::string build_eval_js_patch(std::string_view tweak_instruction);

    // Renders any answer, web search result, or local search result as a crisp interactive
    // offline report popup with live search, section TOC, copyable code blocks, and print view.
    static std::string build_report_popup_html(std::string_view title,
                                               std::string_view markdown_or_sections,
                                               std::string_view subtitle = "");

    // Wraps or hardens HTML for ephemeral WebKitGTK rendering:
    // enforces popup::kStrictOfflineCspMeta, strips remote URIs (including srcset, CSS url(),
    // and form action/formaction), and ensures viewport & document shell.
    static std::string harden_ephemeral_html(std::string_view raw_html,
                                             std::string_view title = "YAVER Ephemeral Tool");

    // Extracts initial quoted or inline sample text from a prompt (if any) for pre-populating micro-tools.
    static std::string extract_sample_text(std::string_view prompt);
};

} // namespace yaver::knowledge
