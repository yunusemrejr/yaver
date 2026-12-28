#pragma once

#include "cognition/ir.hpp"
#include "compute/math_engine.hpp"
#include "teaching/knowledge_packs.hpp"
#include "tools/mini_json.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace yaver::teaching {

// ============================================================================
// 1. Learner Knowledge & Mastery Model (BKT + Elo/IRT)
// ============================================================================
enum class MasteryLevel : uint8_t {
    NOVICE = 0,
    DEVELOPING = 1,
    PROFICIENT = 2,
    ADVANCED = 3,
};

const char* mastery_level_name(MasteryLevel lvl) noexcept;

struct BktConceptState {
    double p_known = 0.25;
    double p_learn = 0.20;
    double p_slip = 0.10;
    double p_guess = 0.20;
    uint32_t attempts = 0;
    uint32_t correct = 0;
    double elo_rating = 1200.0;
    int64_t last_seen_ts = 0;
};

class LearnerModel {
public:
    const BktConceptState& get_state(std::string_view concept_id) const noexcept;
    BktConceptState& ensure_state(std::string_view concept_id);

    // Exact Bayesian Knowledge Tracing posterior + learning transition + Elo update.
    double update_observation(std::string_view concept_id,
                              bool obs_correct,
                              int item_difficulty = 2,
                              int64_t timestamp_sec = 0);

    MasteryLevel estimate_level(std::string_view concept_id) const noexcept;
    std::unordered_set<std::string> mastered_concepts(double threshold = 0.80) const;
    size_t tracked_count() const noexcept { return states_.size(); }

    // Infers baseline familiarity prior [0.08..0.90] from learner prompt phrasing (EN/TR).
    static double estimate_initial_knowledge_from_prompt(std::string_view prompt);

    // Initializes an unseen (0-attempt) concept using estimate_initial_knowledge_from_prompt.
    void apply_prompt_prior(std::string_view concept_id, std::string_view prompt);

    yaver::json::Value to_json() const;
    bool from_json(const yaver::json::Value& root);

private:
    std::unordered_map<std::string, BktConceptState> states_;
};

// ============================================================================
// 2. Misconception Detector (Pattern + Live MathEngine Trap Verification)
// ============================================================================
struct MisconceptionDetection {
    bool detected = false;
    std::string misconception_id;
    std::string name;
    std::string diagnosis;
    std::string remediation;
    std::string counterexample;
    double confidence = 0.0;
};

MisconceptionDetection detect_misconception(
    const DomainKnowledgePackRegistry& registry,
    std::string_view concept_id,
    std::string_view learner_answer,
    const std::unordered_map<std::string, double>& context_vars = {},
    std::optional<double> expected_numeric = std::nullopt,
    std::string_view expected_expr = "");

// ============================================================================
// 3. Shared-IR Multi-Representation Lesson & Progressive Exercise Generator
// ============================================================================
enum class ExerciseTier : uint8_t {
    EASY = 1,
    MEDIUM = 2,
    HARD = 3,
    TRANSFER = 4,
};

const char* exercise_tier_name(ExerciseTier tier) noexcept;

struct ExerciseItem {
    ExerciseTier tier = ExerciseTier::EASY;
    std::string prompt;
    std::string expr;
    std::unordered_map<std::string, double> vars;
    double answer_numeric = std::numeric_limits<double>::quiet_NaN();
    std::string answer_symbolic;
    std::string units;
    std::string hint;
    int difficulty_rating = 1200;
    bool verified_by_math_engine = false;
};

struct LessonIR {
    std::string concept_id;
    std::string title;
    std::string domain;
    bool turkish = false;
    uint64_t seed = 0;
    std::vector<std::string> missing_prerequisites;
    MasteryLevel target_level = MasteryLevel::NOVICE;
    cognition::ComputeIR shared_compute_ir;
    std::string math_representation;
    std::string everyday_representation;
    std::string visual_svg;
    std::string interactive_html;
    std::vector<ExerciseItem> exercises;
    bool consistency_verified = false;
    std::string verification_note;
};

// Strict offline CSP embedded in every generated interactive HTML lesson.
inline constexpr const char* kOfflineLessonCsp =
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;";

class TeachingEngine {
public:
    explicit TeachingEngine(const DomainKnowledgePackRegistry& registry);

    LessonIR generate_lesson(std::string_view concept_id,
                             const LearnerModel& learner,
                             uint64_t seed = 42,
                             bool turkish = false) const;

private:
    const DomainKnowledgePackRegistry& registry_;
};

// ============================================================================
// 4. Explanation Quality Evaluator
// ============================================================================
struct ExplanationEvaluation {
    double accuracy_score = 0.0;
    double clarity_score = 0.0;
    double detail_appropriateness_score = 0.0;
    double prerequisite_alignment_score = 0.0;
    double overall_score = 0.0;
    std::vector<std::string> feedback_notes;
};

ExplanationEvaluation evaluate_explanation(
    const DomainKnowledgePackRegistry& registry,
    std::string_view concept_id,
    std::string_view explanation_text,
    MasteryLevel learner_level,
    const cognition::ComputeIR* shared_compute_ir = nullptr,
    const std::vector<std::string>& missing_prerequisites = {});

ExplanationEvaluation evaluate_lesson(
    const DomainKnowledgePackRegistry& registry,
    const LessonIR& lesson);

} // namespace yaver::teaching
