#pragma once

#include "knowledge/library04k.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace yaver::knowledge {

struct PopupRenderPlan {
    bool matched = false;
    std::string template_id;
    std::string title;
    std::string html;
    int width = 860;
    int height = 640;
    std::string summary;
    std::string source_origin; // "curated", "library04k", "hybrid"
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

// Ranks curated offline micro-tool templates + Library04K HTML/CSS/JS templates
// (from yuncomponents, yunskills, yunwiki) and produces hardened ephemeral HTML payloads
// plus live EVAL_JS patch snippets for mid-chat popup tweaks.
class PopupTemplateEngine {
public:
    PopupTemplateEngine() = default;

    // Plans an ephemeral rendered HTML popup for a user prompt.
    // Combines curated zero-dependency interactive tools with Library04K HTML components/templates.
    PopupRenderPlan plan_popup(std::string_view prompt,
                               const Library04K* lib = nullptr) const;

    bool get_curated_template(std::string_view template_id, PopupRenderPlan& out) const;
    std::vector<CuratedTemplateInfo> list_curated_templates() const;

    // Generates a safe self-contained JS snippet for EVAL_JS live updates to an open popup
    // (e.g. theme/color change, font scaling, sample text injection, filter toggles).
    static std::string build_eval_js_patch(std::string_view tweak_instruction);

    // Wraps or hardens HTML for ephemeral WebKitGTK rendering:
    // enforces offline CSP meta, strips remote script/base/file URIs, ensures viewport & document shell.
    static std::string harden_ephemeral_html(std::string_view raw_html,
                                             std::string_view title = "YAVER Ephemeral Tool");

    // Extracts initial quoted or inline sample text from a prompt (if any) for pre-populating micro-tools.
    static std::string extract_sample_text(std::string_view prompt);
};

} // namespace yaver::knowledge
