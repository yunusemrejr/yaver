#include "cognition/pillar_c_facade.hpp"

#include "compute/verify_repair.hpp"
#include "visual/animation_engine.hpp"
#include "visual/game_project_engine.hpp"
#include "visual/visual_engine.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace yaver::cognition {

namespace {

constexpr uint32_t kComputeBypassBudgetMs = 250;

uint64_t fnv1a_64(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t fnv1a_64_bytes(const uint8_t* data, size_t n) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex16(uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<size_t>(i)] = kHex[v & 0x0Fu];
        v >>= 4u;
    }
    return out;
}

void ensure_artifact_handle(ArtifactIR& art) {
    if (!art.handle.empty()) return;
    uint64_t h = art.binary_payload.empty()
                     ? fnv1a_64(art.text_payload.empty() ? art.title : art.text_payload)
                     : fnv1a_64_bytes(art.binary_payload.data(), art.binary_payload.size());
    if (art.sha256.empty()) {
        art.sha256 = hex16(h) + hex16(h ^ 0x9E3779B97F4A7C15ULL);
    }
    art.handle = "art://" + art.sha256.substr(0, 16);
}

std::string trim_copy(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

bool contains_any(std::string_view hay, std::initializer_list<std::string_view> needles) noexcept {
    for (std::string_view n : needles) {
        if (!n.empty() && hay.find(n) != std::string_view::npos) return true;
    }
    return false;
}

std::string truncate_str(std::string_view s, size_t max_len) {
    if (s.size() <= max_len) return std::string(s);
    size_t cut = max_len;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(s.substr(0, cut)) + "...";
}

std::string strip_math_prefixes(std::string_view prompt) {
    std::string raw = trim_copy(prompt);
    while (!raw.empty() && (raw.back() == '?' || raw.back() == '.' || raw.back() == '!')) {
        raw.pop_back();
    }
    raw = trim_copy(raw);
    const std::string lower = CompositionalPlanner::fold_utf8_lower(raw);

    static constexpr std::string_view kPrefixes[] = {
        "please calculate ", "please compute ", "please evaluate ", "please solve ",
        "calculate ", "compute ", "evaluate ", "what is ", "whats ", "find ",
        "hesapla ", "coz ", "bul ",
        "differentiate ", "derivative of ", "take the derivative of ", "turevini al ",
    };

    for (std::string_view p : kPrefixes) {
        if (lower.rfind(p, 0) == 0) {
            std::string rest = trim_copy(raw.substr(p.size()));
            if (p == "differentiate " || p == "derivative of " ||
                p == "take the derivative of " || p == "turevini al ") {
                if (rest.rfind("diff ", 0) != 0) {
                    if (rest.find(" wrt ") == std::string::npos) {
                        return "diff " + rest + " wrt x";
                    }
                    return "diff " + rest;
                }
            }
            return rest;
        }
    }

    if (lower.find("n-queens") != std::string::npos || lower.find("n queens") != std::string::npos ||
        lower.find("8-queens") != std::string::npos || lower.find("8 queens") != std::string::npos) {
        return R"({"op":"n_queens","n":8})";
    }
    return raw;
}

std::string extract_plot_expr(std::string_view prompt) {
    const std::string lower = CompositionalPlanner::fold_utf8_lower(prompt);
    static constexpr std::string_view kCandidates[] = {
        "sin(x)*cos(x)", "sin(x)", "cos(x)", "tan(x)", "exp(-x^2)",
        "x^3 - 3*x", "x^3-3*x", "x^2", "sqrt(abs(x))", "ln(abs(x)+1)",
    };
    for (std::string_view c : kCandidates) {
        if (lower.find(c) != std::string::npos) {
            std::string err;
            if (compute::parse_expr(c, &err)) return std::string(c);
        }
    }

    // Try extracting substring after "plot " or "grafik " if valid expression.
    for (std::string_view kw : {std::string_view("plot "), std::string_view("graph "),
                                std::string_view("draw "), std::string_view("ciz ")}) {
        const size_t pos = lower.find(kw);
        if (pos == std::string::npos) continue;
        std::string tail = trim_copy(prompt.substr(pos + kw.size()));
        const size_t stop = tail.find_first_of(",;!?");
        if (stop != std::string::npos) tail.resize(stop);
        tail = trim_copy(tail);
        if (!tail.empty() && tail.size() <= 48) {
            std::string err;
            if (compute::parse_expr(tail, &err)) return tail;
        }
    }
    return {};
}

std::vector<double> extract_numbers(std::string_view s) {
    std::vector<double> out;
    size_t i = 0;
    while (i < s.size() && out.size() < 64) {
        const char ch = s[i];
        const bool start_num = std::isdigit(static_cast<unsigned char>(ch)) ||
                               ((ch == '-' || ch == '+') && i + 1 < s.size() &&
                                std::isdigit(static_cast<unsigned char>(s[i + 1])));
        if (!start_num) {
            ++i;
            continue;
        }
        size_t end = i + 1;
        bool seen_dot = false;
        while (end < s.size()) {
            const char c = s[end];
            if (std::isdigit(static_cast<unsigned char>(c))) {
                ++end;
            } else if (c == '.' && !seen_dot) {
                seen_dot = true;
                ++end;
            } else {
                break;
            }
        }
        try {
            const double v = std::stod(std::string(s.substr(i, end - i)));
            if (std::isfinite(v)) out.push_back(v);
        } catch (...) {
        }
        i = end;
    }
    return out;
}

std::string format_project_bundle_text(const visual::ProjectArtifact& pa) {
    std::ostringstream oss;
    oss << "# Project: " << pa.name << " (" << pa.lang << "/" << pa.kind << ")\n"
        << "build: " << pa.build_cmd << "\n"
        << "run: " << pa.run_cmd << "\n"
        << "test: " << pa.test_cmd << "\n\n";
    for (const auto& vf : pa.files) {
        oss << "--- FILE: " << vf.rel_path << " ---\n"
            << vf.content << "\n\n";
    }
    return oss.str();
}

std::string sanitize_project_name(std::string_view prompt, const char* fallback) {
    std::string folded = CompositionalPlanner::fold_utf8_lower(prompt);
    std::string out;
    for (unsigned char c : folded) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(c));
        } else if ((c == ' ' || c == '-' || c == '_') && !out.empty() && out.back() != '_') {
            out.push_back('_');
        }
        if (out.size() >= 24) break;
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? std::string(fallback) : out;
}

} // namespace

// ============================================================================
// Private Lazy Initialization Helpers
// ============================================================================
int64_t PillarCOrchestrator::resolve_timestamp(int64_t now_ts) noexcept {
    if (now_ts > 0) return now_ts;
    return static_cast<int64_t>(std::time(nullptr));
}

CompositionalPlanner& PillarCOrchestrator::ensure_planner_unlocked() const {
    if (!planner_) planner_ = std::make_unique<CompositionalPlanner>();
    return *planner_;
}

compute::ComputeRegistry& PillarCOrchestrator::ensure_compute_unlocked() const {
    if (!compute_) compute_ = std::make_unique<compute::ComputeRegistry>();
    return *compute_;
}

memory_graph::TemporalKnowledgeGraph& PillarCOrchestrator::ensure_graph_unlocked() const {
    if (!graph_) graph_ = std::make_unique<memory_graph::TemporalKnowledgeGraph>();
    return *graph_;
}

teaching::LearnerModel& PillarCOrchestrator::ensure_learner_unlocked() const {
    if (!learner_) learner_ = std::make_unique<teaching::LearnerModel>();
    return *learner_;
}

compute::ArtifactHandleStore& PillarCOrchestrator::ensure_store_unlocked() const {
    if (!store_) store_ = std::make_unique<compute::ArtifactHandleStore>();
    return *store_;
}

teaching::DomainKnowledgePackRegistry& PillarCOrchestrator::ensure_packs_unlocked() const {
    if (!packs_) packs_ = std::make_unique<teaching::DomainKnowledgePackRegistry>();
    return *packs_;
}

teaching::YunPowersReader& PillarCOrchestrator::ensure_yunpowers_unlocked() const {
    if (!yunpowers_) yunpowers_ = std::make_unique<teaching::YunPowersReader>();
    return *yunpowers_;
}

std::shared_ptr<const compute::VocabMaskIndex> PillarCOrchestrator::get_vocab_index_unlocked(
    const yaver::YvrTokenizer* tokenizer) const {
    if (!tokenizer) {
        static const auto kEmptyVocab = std::make_shared<const compute::VocabMaskIndex>();
        return kEmptyVocab;
    }
    if (cached_vocab_ && cached_tokenizer_ == tokenizer &&
        cached_vocab_size_ == tokenizer->vocab_size() &&
        cached_merge_count_ == tokenizer->merge_count() &&
        cached_special_count_ == tokenizer->special_count()) {
        return cached_vocab_;
    }
    cached_vocab_ = std::make_shared<compute::VocabMaskIndex>(tokenizer);
    cached_tokenizer_ = tokenizer;
    cached_vocab_size_ = tokenizer->vocab_size();
    cached_merge_count_ = tokenizer->merge_count();
    cached_special_count_ = tokenizer->special_count();
    return cached_vocab_;
}

DiscourseMemorySnapshot PillarCOrchestrator::build_discourse_snapshot_unlocked() const {
    DiscourseMemorySnapshot snap;
    if (!graph_) return snap;

    const auto active = graph_->active_nodes();
    int64_t latest_topic_ts = -1;
    for (const auto& n : active) {
        switch (n.kind) {
            case memory_graph::GraphNodeKind::ARTIFACT: {
                DiscourseArtifactRef ref;
                ref.handle = n.artifact_handle.empty() ? n.id : n.artifact_handle;
                ref.title = n.label;
                auto it = n.metadata.find("kind");
                ref.kind = (it != n.metadata.end()) ? it->second : "artifact";
                ref.ts = n.valid_from_ts;
                snap.recent_artifacts.push_back(std::move(ref));
                break;
            }
            case memory_graph::GraphNodeKind::REQUIREMENT: {
                DiscourseRequirementRef req;
                req.id = n.id;
                req.key = n.key.empty() ? n.label : n.key;
                req.value = n.content;
                auto it = n.metadata.find("hard");
                req.hard = (it == n.metadata.end()) ? true : (it->second != "0" && it->second != "false");
                snap.active_requirements.push_back(std::move(req));
                break;
            }
            case memory_graph::GraphNodeKind::ENTITY: {
                ResolvedEntity ent;
                ent.surface = n.label;
                ent.canonical = n.key.empty() ? n.label : n.key;
                ent.kind = "concept";
                ent.from_history = true;
                ent.confidence = n.confidence;
                snap.recent_entities.push_back(std::move(ent));
                break;
            }
            case memory_graph::GraphNodeKind::TOPIC: {
                if (n.valid_from_ts >= latest_topic_ts) {
                    latest_topic_ts = n.valid_from_ts;
                    snap.last_topic = n.label.empty() ? n.content : n.label;
                }
                break;
            }
            default:
                break;
        }
    }
    return snap;
}

// ============================================================================
// Public Orchestration API
// ============================================================================
PillarCTurnContext PillarCOrchestrator::analyze_and_prepare_turn(
    std::string_view prompt,
    const knowledge::KnowledgeSemanticEncoder* encoder,
    bool is_online,
    int64_t now_ts) {
    const int64_t ts = resolve_timestamp(now_ts);
    PillarCTurnContext ctx;

    {
        std::lock_guard<std::mutex> lock(mu_);
        auto& planner = ensure_planner_unlocked();
        auto& graph = ensure_graph_unlocked();
        const DiscourseMemorySnapshot discourse = build_discourse_snapshot_unlocked();
        ctx.dag = planner.plan(prompt, &discourse, encoder, is_online);
        ctx.followup = graph.analyze_followup(ctx.dag, ts);
    }

    // 1. Bounded deterministic native compute bypass.
    if (ctx.dag.dominant_intent == IntentDim::COMPUTE_MATH || ctx.dag.can_bypass_llm) {
        const auto t0 = std::chrono::steady_clock::now();
        std::optional<ComputeIR> solved;
        const std::string candidate = strip_math_prefixes(prompt);

        {
            std::lock_guard<std::mutex> lock(mu_);
            auto& reg = ensure_compute_unlocked();
            solved = reg.try_solve_autonomous(candidate, kComputeBypassBudgetMs);
            if (!solved.has_value() && candidate != prompt) {
                const auto elapsed_ms = static_cast<uint32_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count());
                if (elapsed_ms < kComputeBypassBudgetMs) {
                    solved = reg.try_solve_autonomous(prompt, kComputeBypassBudgetMs - elapsed_ms);
                }
            }
        }

        if (solved.has_value() && solved->elapsed_ms <= static_cast<double>(kComputeBypassBudgetMs)) {
            const auto vres = compute::ArtifactSemanticValidator::validate_compute_ir(*solved);
            if (vres.valid && solved->verified) {
                ctx.native_compute = *solved;
                ctx.deterministic_bypass_ready = true;
                std::ostringstream oss;
                oss << solved->result_text;
                if (!solved->certificate.empty() && solved->certificate != solved->result_text) {
                    oss << "\nVerified: " << solved->certificate;
                }
                ctx.direct_response = oss.str();
            }
        }
    }

    // 2. Native visual / animation / game / project artifact preparation (in-memory only).
    const float p_vis = ctx.dag.intent_probs[static_cast<size_t>(IntentDim::VISUAL_DESIGN)];
    const float p_anim = ctx.dag.intent_probs[static_cast<size_t>(IntentDim::ANIMATION)];
    const float p_game = ctx.dag.intent_probs[static_cast<size_t>(IntentDim::GAME_DEV)];
    const float p_teach = ctx.dag.intent_probs[static_cast<size_t>(IntentDim::TEACH_ADAPTIVE)];

    const bool want_visual = (p_vis >= 0.30f) || (ctx.dag.dominant_intent == IntentDim::VISUAL_DESIGN);
    const bool want_anim = (p_anim >= 0.30f) || (ctx.dag.dominant_intent == IntentDim::ANIMATION);
    const bool want_game = (p_game >= 0.30f) || (ctx.dag.dominant_intent == IntentDim::GAME_DEV);
    const bool want_teach = (p_teach >= 0.30f) || (ctx.dag.dominant_intent == IntentDim::TEACH_ADAPTIVE);

    if (want_anim || want_visual || want_game) {
        ArtifactIR art;
        if (try_generate_visual_artifact(prompt, art)) {
            ctx.generated_artifacts.push_back(std::move(art));
        }
    }

    // 3. Native adaptive teaching lesson preparation.
    if (want_teach) {
        const bool is_tr = std::find(ctx.dag.detected_languages.begin(),
                                     ctx.dag.detected_languages.end(),
                                     "tr") != ctx.dag.detected_languages.end();
        teaching::LessonIR lesson;
        ArtifactIR lesson_html;
        if (try_generate_lesson(prompt, is_tr, fnv1a_64(prompt), lesson, &lesson_html)) {
            if (!lesson_html.text_payload.empty() && lesson_html.verified) {
                ctx.generated_artifacts.push_back(std::move(lesson_html));
            }
        }
    }

    std::ostringstream diag;
    diag << "intent=" << intent_dim_name(ctx.dag.dominant_intent)
         << " entropy=" << std::fixed << std::setprecision(2) << ctx.dag.intent_entropy
         << " followup=" << memory_graph::followup_kind_name(ctx.followup.kind)
         << " bypass=" << (ctx.deterministic_bypass_ready ? "yes" : "no")
         << " artifacts=" << ctx.generated_artifacts.size();
    ctx.diagnostic_summary = diag.str();
    return ctx;
}

std::unique_ptr<ILogitConstraint> PillarCOrchestrator::make_tool_call_constraint(
    const std::vector<std::string>& allowed_tools,
    const yaver::YvrTokenizer* tokenizer) const {
    return make_json_schema_constraint(compute::JsonSchema::tool_call_schema(allowed_tools), tokenizer);
}

std::unique_ptr<ILogitConstraint> PillarCOrchestrator::make_json_schema_constraint(
    const compute::JsonSchema& schema,
    const yaver::YvrTokenizer* tokenizer) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto vocab = get_vocab_index_unlocked(tokenizer);
    return std::make_unique<compute::JsonSchemaConstraint>(schema, std::move(vocab));
}

bool PillarCOrchestrator::try_generate_visual_artifact(std::string_view prompt,
                                                       ArtifactIR& out_artifact) {
    if (prompt.empty()) return false;
    const std::string lower = CompositionalPlanner::fold_utf8_lower(prompt);
    const bool dark = contains_any(lower, {"dark", "koyu", "night", "neon", "mascot", "maskot"});
    const visual::PaletteSpec palette = visual::generate_palette(
        dark ? "high_contrast_dark" : "scientific_blueprint", dark);

    // 1. GIF89a Animations
    if (contains_any(lower, {"gif", "animat", "animasyon", "mascot", "maskot", "alien",
                             "pendulum", "sarkac", "particle", "parcacik", "orbit", "yorunge",
                             "walk cycle", "inverse kinematics", "skeleton", "iskelet"})) {
        if (contains_any(lower, {"mascot", "maskot", "yaver", "alien", "uzayli"})) {
            out_artifact = visual::render_yaver_mascot_gif(160, 160, 16);
        } else if (contains_any(lower, {"pendulum", "sarkac", "swing"})) {
            out_artifact = visual::render_physics_pendulum_gif(200, 160, 24);
        } else if (contains_any(lower, {"particle", "parcacik", "orbit", "yorunge", "galaxy"})) {
            out_artifact = visual::render_particle_orbit_gif(200, 160, 24);
        } else {
            out_artifact = visual::render_ik_character_loop_gif(200, 160, 20);
        }
        const auto vres = compute::ArtifactSemanticValidator::validate_gif89a(out_artifact.binary_payload);
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 2. Offline HTML Presentation
    if (contains_any(lower, {"presentation", "sunum", "slides", "slayt", "deck"})) {
        std::vector<visual::SlideSpec> slides = {
            {"Overview", "Offline self-contained presentation",
             {"Zero external assets or network requests",
              "Perceptually tuned OKLCH palette with WCAG contrast"}, "", ""},
            {"Key Takeaways", "Structured summary",
             {"Generated deterministically in pure C++20",
              "Validated with offline Content-Security-Policy"}, "", ""}
        };
        const std::string html = visual::CreativeStudio::render_presentation_html(
            truncate_str(prompt, 64), slides, palette);
        const auto vres = compute::ArtifactSemanticValidator::validate_html_offline(html);
        out_artifact = ArtifactIR{};
        out_artifact.kind = "html";
        out_artifact.title = truncate_str(prompt, 64);
        out_artifact.mime_type = "text/html";
        out_artifact.text_payload = html;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 3. Offline Interactive HTML Notebook
    if (contains_any(lower, {"notebook", "defter"})) {
        std::vector<visual::NotebookSection> sections = {
            {"Introduction", "Interactive offline mathematical notebook.", "sin(x)"},
            {"Quadratic Study", "Parabolic curvature and extrema.", "x^2 - 2*x + 1"}
        };
        const std::string html = visual::CreativeStudio::render_interactive_notebook_html(
            truncate_str(prompt, 64), sections, {"sin(x)", "x^2 - 2*x + 1"}, palette);
        const auto vres = compute::ArtifactSemanticValidator::validate_html_offline(html);
        out_artifact = ArtifactIR{};
        out_artifact.kind = "html";
        out_artifact.title = truncate_str(prompt, 64);
        out_artifact.mime_type = "text/html";
        out_artifact.text_payload = html;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 4. Runnable Staged Project Bundles (C++ / Python / HTML5)
    if (contains_any(lower, {"c++ project", "cpp project", "c++20 project", "cpp app", "cmake project"})) {
        const auto pa = visual::ProjectAssembler::assemble_cpp_project(
            sanitize_project_name(prompt, "yaver_cpp_app"), "cli", {std::string(prompt), "YAVER", true, palette});
        out_artifact = pa.artifact;
        out_artifact.kind = "project";
        if (out_artifact.text_payload.empty()) out_artifact.text_payload = format_project_bundle_text(pa);
        out_artifact.title = pa.name;
        out_artifact.mime_type = "text/plain";
        out_artifact.metadata["lang"] = pa.lang;
        out_artifact.metadata["build_cmd"] = pa.build_cmd;
        out_artifact.metadata["run_cmd"] = pa.run_cmd;
        out_artifact.metadata["test_cmd"] = pa.test_cmd;
        out_artifact.verified = !pa.files.empty();
        out_artifact.verification_report = "staged cpp20 bundle (" + std::to_string(pa.files.size()) + " files)";
        out_artifact.state = out_artifact.verified ? LifecycleState::STAGED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return out_artifact.verified;
    }
    if (contains_any(lower, {"python project", "py project", "python app", "python cli"})) {
        const auto pa = visual::ProjectAssembler::assemble_python_project(
            sanitize_project_name(prompt, "yaver_py_app"), "cli", {std::string(prompt), "YAVER", true, palette});
        out_artifact = pa.artifact;
        out_artifact.kind = "project";
        if (out_artifact.text_payload.empty()) out_artifact.text_payload = format_project_bundle_text(pa);
        out_artifact.title = pa.name;
        out_artifact.mime_type = "text/plain";
        out_artifact.metadata["lang"] = pa.lang;
        out_artifact.metadata["run_cmd"] = pa.run_cmd;
        out_artifact.metadata["test_cmd"] = pa.test_cmd;
        out_artifact.verified = !pa.files.empty();
        out_artifact.verification_report = "staged python bundle (" + std::to_string(pa.files.size()) + " files)";
        out_artifact.state = out_artifact.verified ? LifecycleState::STAGED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return out_artifact.verified;
    }
    if (contains_any(lower, {"html5", "canvas app", "browser game", "oyun", "game", "platformer", "arcade"})) {
        const auto pa = visual::ProjectAssembler::assemble_html5_app(
            sanitize_project_name(prompt, "yaver_game"), "game", {std::string(prompt), "YAVER", true, palette});
        out_artifact = pa.artifact;
        std::string html = out_artifact.text_payload;
        for (const auto& vf : pa.files) {
            if (vf.rel_path.size() >= 5 &&
                vf.rel_path.compare(vf.rel_path.size() - 5, 5, ".html") == 0) {
                html = vf.content;
                break;
            }
        }
        const auto vres = compute::ArtifactSemanticValidator::validate_html_offline(html);
        out_artifact.kind = "html";
        out_artifact.title = pa.name;
        out_artifact.mime_type = "text/html";
        out_artifact.text_payload = html;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 5. Procedural Sprite
    if (contains_any(lower, {"sprite", "pixel art"})) {
        const auto sp = visual::game::generate_procedural_sprite(fnv1a_64(prompt), 16, palette);
        const auto vres = compute::ArtifactSemanticValidator::validate_svg(sp.svg);
        out_artifact = ArtifactIR{};
        out_artifact.kind = "svg";
        out_artifact.title = "Procedural Sprite";
        out_artifact.mime_type = "image/svg+xml";
        out_artifact.text_payload = sp.svg;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 6. Vector Field SVG
    if (contains_any(lower, {"vector field", "vektor alan", "streamline", "phase portrait", "gradient field"})) {
        const auto res = visual::plot_vector_field_svg(
            "-y", "x", -3.0, 3.0, -3.0, 3.0, "Vector Field", palette);
        if (!res.ok) return false;
        const auto vres = compute::ArtifactSemanticValidator::validate_svg(res.svg);
        out_artifact = res.artifact;
        out_artifact.kind = "svg";
        out_artifact.mime_type = "image/svg+xml";
        out_artifact.text_payload = res.svg;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 7. Statistical Chart SVG
    if (contains_any(lower, {"histogram", "scatter", "box plot", "boxplot", "regression", "istatistik", "statistical"})) {
        visual::StatPlotSpec spec;
        spec.palette = palette;
        auto nums = extract_numbers(prompt);
        if (contains_any(lower, {"scatter", "regression"})) {
            spec.kind = visual::StatPlotKind::SCATTER_OLS;
            spec.title = "Scatter & OLS Fit";
            spec.xs = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
            spec.ys = {2.1, 3.9, 6.2, 8.1, 9.8, 12.2};
        } else if (contains_any(lower, {"box plot", "boxplot"})) {
            spec.kind = visual::StatPlotKind::BOX_PLOT;
            spec.title = "Box Plot";
            spec.groups = {{1.0, 2.0, 2.5, 3.0, 4.5, 5.0}, {2.0, 3.2, 4.0, 4.8, 5.9, 6.8}};
            spec.group_labels = {"Group A", "Group B"};
        } else {
            spec.kind = visual::StatPlotKind::HISTOGRAM;
            spec.title = "Histogram";
            spec.xs = (nums.size() >= 4)
                          ? nums
                          : std::vector<double>{1.2, 1.8, 2.1, 2.3, 2.7, 3.0, 3.2, 3.5, 4.1, 4.8, 5.0};
            spec.bins = 6;
        }
        const auto res = visual::plot_statistical_svg(spec);
        if (!res.ok) return false;
        const auto vres = compute::ArtifactSemanticValidator::validate_svg(res.svg);
        out_artifact = res.artifact;
        out_artifact.kind = "svg";
        out_artifact.mime_type = "image/svg+xml";
        out_artifact.text_payload = res.svg;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 8. DAG / Architecture / Flowchart SVG
    if (contains_any(lower, {"dag", "diagram", "diyagram", "flowchart", "akis semasi",
                             "architecture", "mimari", "pipeline"})) {
        std::vector<visual::DagNode> nodes = {
            {"in", "Input", "Prompt / Spec"},
            {"plan", "PlanDAG", "Intent & Constraints"},
            {"exec", "Native Engine", "Compute / Visual"},
            {"ver", "Verifier", "Semantic Checks"},
            {"out", "Artifact", "Verified Delivery"}
        };
        std::vector<visual::DagEdge> edges = {
            {"in", "plan", "parse"},
            {"plan", "exec", "dispatch"},
            {"exec", "ver", "validate"},
            {"ver", "out", "commit"}
        };
        const auto res = visual::render_dag_svg(nodes, edges, "System Pipeline DAG", palette);
        if (!res.ok) return false;
        const auto vres = compute::ArtifactSemanticValidator::validate_svg(res.svg);
        out_artifact = res.artifact;
        out_artifact.kind = "svg";
        out_artifact.mime_type = "image/svg+xml";
        out_artifact.text_payload = res.svg;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    // 9. Mathematical Function Plot SVG
    if (contains_any(lower, {"plot", "grafik", "chart", "curve", "egri", "svg", "sine",
                             "sin(", "cos(", "parabola", "function"})) {
        visual::PlotSpec spec;
        spec.palette = palette;
        spec.x_min = -6.283185;
        spec.x_max = 6.283185;
        spec.auto_y = true;
        const std::string expr = extract_plot_expr(prompt);
        if (!expr.empty()) {
            spec.title = "y = " + expr;
            spec.series.push_back({expr, expr, {}, {}, {}, false, true, 2.4});
        } else {
            spec.title = "Function Comparison";
            spec.series.push_back({"sin(x)", "sin(x)", {}, {}, {}, false, true, 2.4});
            spec.series.push_back({"cos(x)", "cos(x)", {}, {}, {}, false, false, 2.0});
        }
        const auto res = visual::plot_functions_svg(spec);
        if (!res.ok) return false;
        const auto vres = compute::ArtifactSemanticValidator::validate_svg(res.svg);
        out_artifact = res.artifact;
        out_artifact.kind = "svg";
        out_artifact.mime_type = "image/svg+xml";
        out_artifact.text_payload = res.svg;
        out_artifact.verified = vres.valid;
        out_artifact.verification_report = vres.summary;
        out_artifact.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(out_artifact);
        return vres.valid;
    }

    return false;
}

bool PillarCOrchestrator::try_generate_lesson(std::string_view prompt_or_concept,
                                              bool turkish,
                                              uint64_t seed,
                                              teaching::LessonIR& out_lesson,
                                              ArtifactIR* out_html_artifact) {
    if (prompt_or_concept.empty()) return false;

    std::string concept_id;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto& pack_reg = ensure_packs_unlocked();
        auto& learner = ensure_learner_unlocked();

        if (const auto* exact = pack_reg.find(prompt_or_concept)) {
            concept_id = exact->id;
        } else {
            const auto hits = pack_reg.search_packs(prompt_or_concept, 3);
            if (hits.empty()) return false;
            concept_id = hits.front().concept_id;
        }

        learner.apply_prompt_prior(concept_id, prompt_or_concept);
        teaching::TeachingEngine engine(pack_reg);
        out_lesson = engine.generate_lesson(concept_id, learner, seed, turkish);
    }

    if (out_html_artifact && !out_lesson.interactive_html.empty()) {
        const auto vres = compute::ArtifactSemanticValidator::validate_html_offline(
            out_lesson.interactive_html);
        ArtifactIR art;
        art.kind = "lesson";
        art.title = out_lesson.title;
        art.mime_type = "text/html";
        art.text_payload = out_lesson.interactive_html;
        art.metadata["concept_id"] = out_lesson.concept_id;
        art.metadata["turkish"] = turkish ? "1" : "0";
        art.verified = vres.valid;
        art.verification_report = vres.summary;
        art.state = vres.valid ? LifecycleState::VERIFIED : LifecycleState::FAILED;
        ensure_artifact_handle(art);
        *out_html_artifact = std::move(art);
    }

    return out_lesson.consistency_verified || !out_lesson.math_representation.empty();
}

KnowledgePackLookup PillarCOrchestrator::query_offline_knowledge(std::string_view query,
                                                                 size_t top_k,
                                                                 int64_t now_ts) {
    const int64_t ts = resolve_timestamp(now_ts);
    KnowledgePackLookup out;
    if (query.empty() || top_k == 0) return out;

    const auto dq = teaching::decompose_and_expand_query(query);
    std::vector<teaching::EvidenceItem> evidence;

    {
        std::lock_guard<std::mutex> lock(mu_);
        auto& pack_reg = ensure_packs_unlocked();
        auto& yp = ensure_yunpowers_unlocked();
        auto& learner = ensure_learner_unlocked();

        const auto hits = pack_reg.search_packs(query, top_k);
        for (const auto& h : hits) {
            if (const auto* entry = pack_reg.find(h.concept_id)) {
                out.concepts.push_back(*entry);
                teaching::EvidenceItem ev;
                ev.source = "pack:" + entry->domain;
                ev.id = entry->id;
                ev.title = entry->title;
                ev.text = entry->core_definition + " " + entry->math_formula;
                ev.timestamp_sec = entry->updated_unix_ts > 0 ? entry->updated_unix_ts : ts;
                ev.reliability = 0.95;
                ev.category = teaching::KnowledgeCategory::FACTUAL;
                evidence.push_back(std::move(ev));
            }
        }

        if (yp.is_open()) {
            out.yunpowers = yp.search(query, top_k);
            for (const auto& y : out.yunpowers) {
                teaching::EvidenceItem ev;
                ev.source = "yunpowers:" + y.path;
                ev.id = "yp:" + std::to_string(y.id);
                ev.title = y.title;
                ev.text = y.snippet;
                ev.timestamp_sec = ts;
                ev.reliability = 0.85;
                ev.category = y.category;
                evidence.push_back(std::move(ev));
            }
        }

        const auto mastered = learner.mastered_concepts(0.80);
        teaching::KnowledgeDiagnostics diag;
        out.diagnostics = diag.analyze_evidence(
            query, dq.sub_queries, evidence, ts, 86400LL * 365LL, &pack_reg, &mastered);
    }

    std::ostringstream ctx;
    for (const auto& c : out.concepts) {
        ctx << "[Pack " << c.id << "] " << c.title << ": " << c.core_definition;
        if (!c.math_formula.empty()) ctx << " | Formula: " << c.math_formula;
        ctx << "\n";
    }
    for (const auto& y : out.yunpowers) {
        ctx << "[YunPowers #" << y.id << "] " << y.title << ": " << y.snippet << "\n";
    }
    if (!out.diagnostics.summary.empty()) {
        ctx << "[Diagnostics] " << out.diagnostics.summary << "\n";
    }
    out.formatted_context = ctx.str();
    return out;
}

VerificationSummary PillarCOrchestrator::verify_turn_output(
    PlanDAG& dag,
    std::string_view response_text,
    const std::vector<ArtifactIR>& artifacts) const {
    VerificationSummary sum;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto& planner = ensure_planner_unlocked();
        sum = planner.verify_completion(dag, response_text, artifacts);
    }

    for (const auto& art : artifacts) {
        compute::ValidationResult vres;
        bool checked = false;
        if (art.kind == "svg" || art.mime_type == "image/svg+xml") {
            vres = compute::ArtifactSemanticValidator::validate_svg(art.text_payload);
            checked = true;
        } else if (art.kind == "gif" || art.mime_type == "image/gif") {
            vres = compute::ArtifactSemanticValidator::validate_gif89a(art.binary_payload);
            checked = true;
        } else if (art.kind == "html" || art.kind == "lesson" || art.mime_type == "text/html") {
            vres = compute::ArtifactSemanticValidator::validate_html_offline(art.text_payload);
            checked = true;
        }
        if (checked && !vres.valid) {
            sum.all_hard_passed = false;
            sum.missing.push_back(art.title + ": " + vres.summary);
            dag.overall_state = LifecycleState::FAILED;
        }
    }
    return sum;
}

bool PillarCOrchestrator::record_turn_commit(const PlanDAG& dag,
                                             const std::vector<ArtifactIR>& artifacts,
                                             uint64_t kv_checkpoint_id,
                                             std::string_view tool_receipt,
                                             int64_t now_ts) {
    const int64_t ts = resolve_timestamp(now_ts);
    std::lock_guard<std::mutex> lock(mu_);
    auto& graph = ensure_graph_unlocked();
    auto& store = ensure_store_unlocked();

    const uint64_t tx_id = graph.begin_tx(kv_checkpoint_id);
    if (tx_id == 0) return false;

    std::vector<std::string> dep_ids;
    if (!dag.original_prompt.empty()) {
        memory_graph::TemporalNode topic;
        topic.kind = memory_graph::GraphNodeKind::TOPIC;
        topic.partition = memory_graph::MemoryPartition::EPISODIC;
        topic.key = dag.plan_id;
        topic.label = truncate_str(dag.original_prompt, 80);
        topic.content = dag.original_prompt;
        topic.valid_from_ts = ts;
        topic.tx_id = tx_id;
        std::string tid = graph.add_node(std::move(topic));
        if (!tid.empty()) dep_ids.push_back(std::move(tid));
    }

    for (const auto& c : dag.constraints) {
        if (!c.hard) continue;
        memory_graph::TemporalNode req;
        req.kind = memory_graph::GraphNodeKind::REQUIREMENT;
        req.partition = memory_graph::MemoryPartition::PREFERENCE;
        req.key = c.key;
        req.label = c.key + "=" + c.value;
        req.content = c.value;
        req.valid_from_ts = ts;
        req.tx_id = tx_id;
        req.confidence = c.confidence;
        req.metadata["hard"] = "1";
        req.metadata["negated"] = c.negated ? "1" : "0";
        std::string rid = graph.add_node(std::move(req));
        if (!rid.empty()) dep_ids.push_back(std::move(rid));
    }

    for (const auto& art_in : artifacts) {
        ArtifactIR copy = art_in;
        copy.valid_from_ts = (copy.valid_from_ts > 0) ? copy.valid_from_ts : ts;
        copy.tx_id = tx_id;
        const std::string handle = store.put(copy);
        copy.handle = handle;
        if (const auto stored = store.get(handle)) {
            copy.sha256 = stored->sha256;
        }
        graph.register_artifact(copy, dep_ids, ts);
    }

    if (!graph.commit_tx(tx_id, tool_receipt)) {
        graph.rollback_tx(tx_id);
        return false;
    }
    return true;
}

json::Value PillarCOrchestrator::export_state_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    json::Value root = json::Value::make_object();
    root["version"] = 1;
    root["temporal_graph"] = ensure_graph_unlocked().to_json();
    root["learner_model"] = ensure_learner_unlocked().to_json();
    return root;
}

bool PillarCOrchestrator::import_state_json(const json::Value& v) {
    if (!v.is_object()) return false;
    std::lock_guard<std::mutex> lock(mu_);

    bool ok = true;
    std::unique_ptr<memory_graph::TemporalKnowledgeGraph> next_graph;
    std::unique_ptr<teaching::LearnerModel> next_learner;

    if (v.contains("temporal_graph")) {
        next_graph = std::make_unique<memory_graph::TemporalKnowledgeGraph>();
        if (!next_graph->from_json(v.at("temporal_graph"))) ok = false;
    }
    if (ok && v.contains("learner_model")) {
        next_learner = std::make_unique<teaching::LearnerModel>();
        if (!next_learner->from_json(v.at("learner_model"))) ok = false;
    }
    if (!ok) return false;

    if (next_graph) graph_ = std::move(next_graph);
    if (next_learner) learner_ = std::move(next_learner);
    return true;
}

std::string PillarCOrchestrator::status_summary() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream oss;
    oss << "PillarC[graph=" << (graph_ ? (std::to_string(graph_->active_node_count()) + "/" +
                                          std::to_string(graph_->node_count()) + "nodes")
                                       : "lazy")
        << ", learner=" << (learner_ ? (std::to_string(learner_->tracked_count()) + "concepts")
                                     : "lazy")
        << ", store=" << (store_ ? (std::to_string(store_->size()) + "arts") : "lazy")
        << ", packs=" << (packs_ ? std::to_string(packs_->size()) : "lazy")
        << ", yunpowers=" << (yunpowers_ ? (yunpowers_->is_open()
                                                ? (std::to_string(yunpowers_->note_count()) + "notes")
                                                : "closed")
                                         : "lazy")
        << "]";
    return oss.str();
}

// ============================================================================
// Direct Subsystem Accessors
// ============================================================================
memory_graph::TemporalKnowledgeGraph& PillarCOrchestrator::temporal_graph() {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_graph_unlocked();
}

const memory_graph::TemporalKnowledgeGraph& PillarCOrchestrator::temporal_graph() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_graph_unlocked();
}

teaching::LearnerModel& PillarCOrchestrator::learner_model() {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_learner_unlocked();
}

const teaching::LearnerModel& PillarCOrchestrator::learner_model() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_learner_unlocked();
}

compute::ArtifactHandleStore& PillarCOrchestrator::artifact_store() {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_store_unlocked();
}

const compute::ArtifactHandleStore& PillarCOrchestrator::artifact_store() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_store_unlocked();
}

teaching::DomainKnowledgePackRegistry& PillarCOrchestrator::packs() {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_packs_unlocked();
}

const teaching::DomainKnowledgePackRegistry& PillarCOrchestrator::packs() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_packs_unlocked();
}

teaching::YunPowersReader& PillarCOrchestrator::yunpowers() {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_yunpowers_unlocked();
}

const teaching::YunPowersReader& PillarCOrchestrator::yunpowers() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_yunpowers_unlocked();
}

} // namespace yaver::cognition
