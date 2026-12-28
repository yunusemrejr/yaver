#pragma once

#include "knowledge/knowledge_ml.hpp"
#include "knowledge/yun_bridge.hpp"
#include "tools/mini_json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::knowledge {

// Rolling structured snapshot of a recent turn used for anaphora/coreference
// resolution, follow-up rewriting, and multi-turn tool continuity.
struct DiscourseTurnSummary {
    std::string user_query;
    std::string rewritten_query;
    std::vector<std::string> topic_terms;  // highest-signal content terms
    std::vector<std::string> entities;     // file paths, symbols, URLs, numbered items
    std::vector<std::string> list_items;   // numbered/bulleted items from assistant reply ("the second one")
    std::string last_tool_name;
    std::string last_tool_summary;
    std::string assistant_gist;            // compact 1-sentence gist
    bool opened_popup = false;
};

struct ActivePopupState {
    uint64_t id = 0;
    std::string template_id;
    std::string title;
};

// Authoritative pre-generation execution plan computed once per turn by CognitiveController.
struct TurnPlan {
    std::string original_query;
    std::string rewritten_query;           // contextualized query for retrieval & proactive tools
    std::string discourse_hint;            // short 1-2 line prompt anchor injected only on follow-ups

    bool is_followup = false;
    bool is_turkish = false;

    // Fast verified deterministic path (standalone arithmetic / unit / base conversion)
    bool has_direct_answer = false;
    std::string direct_answer;

    // HTML Popup orchestration decisions
    bool wants_popup_patch = false;        // tweak currently open popup (normal or live follow-up)
    bool wants_popup_open = false;         // open new interactive HTML tool / chart / report popup
    bool wants_report_popup = false;       // "show this/results in a popup"
    bool cancel_popup = false;             // explicit user opt-out ("no popup", "just text")

    // Proactive fast tool pre-execution (grounded evidence before 3B generation)
    bool proactive_web_search = false;
    std::string web_query;
    bool proactive_computer_search = false;
    std::string computer_query;
    bool proactive_yun_lookup = false;
    UnifiedSearchOptions yun_opts{};

    // Authoritative single-pass intent route (prevents 3x redundant router calls)
    IntentRouteResult intent_route{};

    // Inference & mathematical decoding hints for Pillar A engine
    int recommended_loop_depth = 0;        // 0 = engine auto, 1 = fast simple, 2..4 = deep reasoning
    float recommended_dola_alpha = 0.0f;   // 0.0 for JSON/tool/code; ~0.15 for factual/reasoning
    float recommended_temp = 0.55f;        // task-calibrated base temperature
    int recommended_max_tokens = 384;      // task-calibrated decode ceiling

    // Compact subset of relevant tool names & exact schema guide for system prompt
    std::vector<std::string> relevant_tools;
    std::string compact_tool_guide;
};

// Post-generation verification & cleanup verdict.
struct ResponseVerification {
    bool ok = true;
    bool should_retry = false;
    bool trimmed_repetition = false;
    bool closed_code_fence = false;
    bool stripped_markup = false;
    std::string cleaned_text;
    std::string retry_hint;
};

// Pure-C++20 mathematical & statistical Cognitive Control Plane that orchestrates
// follow-up understanding, deterministic calculation, multi-source read-only yun*
// weighting, proactive web/computer search, compact tool schemas, and output verification.
class CognitiveController {
public:
    static constexpr size_t kMaxHistoryTurns = 5;

    CognitiveController() = default;

    // Resets in-memory short-term discourse buffer (does NOT delete JarvisMemory).
    void reset_discourse();

    // Seeds discourse context on startup from recent JarvisMemory turns so follow-ups
    // work seamlessly across restarts of the continuous Jarvis entity.
    void seed_from_turn(std::string_view user_query, std::string_view assistant_reply);

    // Produces a complete, single-pass TurnPlan for the incoming user turn.
    TurnPlan plan_turn(std::string_view user_query,
                       bool is_online,
                       const ActivePopupState& active_popup,
                       const KnowledgeSemanticEncoder* sem_enc = nullptr,
                       const std::array<float, 4>* bg_source_priors = nullptr) const;

    // Records the completed turn into rolling DiscourseState for future follow-ups.
    void record_turn(const TurnPlan& plan,
                     std::string_view assistant_reply,
                     std::string_view last_tool_name = "",
                     std::string_view last_tool_summary = "",
                     bool opened_popup = false);

    // Safe, deterministic recursive-descent math, percentage, base, and unit evaluator.
    // Returns true ONLY for clean standalone calculation/conversion requests.
    static bool try_solve_math_directly(std::string_view query, std::string& out_answer);

    // Repairs common small-model tool-call argument alias quirks before dispatch.
    static void normalize_tool_call(std::string& tool_name, json::Value& args);

    // Canonical deterministic signature for blocking duplicate tool calls within one turn.
    static std::string canonical_tool_signature(std::string_view tool_name, const json::Value& args);

    // Builds a compact (<480 char) exact parameter schema guide for the selected tools.
    static std::string build_compact_tool_guide(const std::vector<std::string>& tool_names);

    // Inspects assistant output for sentence/clause repetition loops, leaked markup, or
    // broken code fences; cleans trailing loops or requests a targeted retry if collapsed.
    static ResponseVerification verify_and_clean_response(std::string_view raw_text,
                                                          std::string_view user_query = "");

    // Returns true if text looks like a repetitive/degenerate loop (used to filter
    // poisoned historical turns out of JarvisMemory recall context).
    static bool is_repetitive_or_degenerate(std::string_view text) noexcept;

private:
    static bool detect_turkish(std::string_view text) noexcept;
    static std::vector<std::string> extract_topic_terms(std::string_view text, size_t max_terms = 10);
    static std::vector<std::string> extract_entities(std::string_view text, size_t max_items = 8);
    static std::vector<std::string> extract_list_items(std::string_view assistant_text, size_t max_items = 6);

    mutable std::mutex mu_;
    std::deque<DiscourseTurnSummary> history_;
};

} // namespace yaver::knowledge
