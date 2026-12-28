#pragma once

#include "cognition/ir.hpp"
#include "compute/math_engine.hpp"
#include "visual/visual_engine.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::visual {

// ============================================================================
// 1. Deterministic Game Primitives (namespace yaver::visual::game)
// ============================================================================
namespace game {

struct AABB {
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
};

struct Circle {
    double cx = 0.0;
    double cy = 0.0;
    double r = 0.0;
};

struct ConvexPoly2D {
    std::vector<compute::Vec2> verts; // CCW or CW convex vertices
};

struct CollisionHit {
    bool hit = false;
    double depth = 0.0;
    compute::Vec2 normal{}; // unit MTV normal pointing from A toward B
};

CollisionHit collide_aabb(const AABB& a, const AABB& b) noexcept;
CollisionHit collide_circle(const Circle& a, const Circle& b) noexcept;
// Separating Axis Theorem returning exact penetration depth & MTV normal.
CollisionHit collide_sat(const ConvexPoly2D& a, const ConvexPoly2D& b);

struct RigidBody2D {
    compute::Vec2 pos{};
    compute::Vec2 vel{};
    double mass = 1.0;
    double restitution = 0.5;
    bool is_static = false;
};

void resolve_impulse_2d(RigidBody2D& a, RigidBody2D& b, const CollisionHit& hit) noexcept;

struct GridMap {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> cells; // 0 = walkable, 1 = solid wall, 2+ = terrain cost/hazard

    bool in_bounds(int x, int y) const noexcept {
        return x >= 0 && y >= 0 && x < width && y < height;
    }
    uint8_t at(int x, int y) const noexcept {
        if (!in_bounds(x, y)) return 1;
        return cells[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
    }
    void set(int x, int y, uint8_t v) noexcept {
        if (!in_bounds(x, y)) return;
        cells[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] = v;
    }
    bool walkable(int x, int y) const noexcept {
        return in_bounds(x, y) && at(x, y) == 0;
    }
};

GridMap generate_bsp_dungeon(int w, int h, uint64_t seed);
GridMap generate_cellular_cavern(int w, int h, uint64_t seed, int steps = 5);
GridMap generate_noise_terrain(int w, int h, uint64_t seed, double scale = 0.12);

struct GridPoint {
    int x = 0;
    int y = 0;
    bool operator==(const GridPoint& o) const noexcept { return x == o.x && y == o.y; }
    bool operator!=(const GridPoint& o) const noexcept { return !(*this == o); }
};

std::vector<GridPoint> find_path_astar(const GridMap& grid,
                                       GridPoint start,
                                       GridPoint goal,
                                       bool allow_diag = true);

struct FlowField {
    int width = 0;
    int height = 0;
    std::vector<float> dist;
    std::vector<compute::Vec2> dir;
};

FlowField compute_flow_field(const GridMap& grid, GridPoint goal);

struct SpriteAsset {
    ImageRGBA image;
    std::string svg;
};

SpriteAsset generate_procedural_sprite(uint64_t seed,
                                       int size = 16,
                                       const PaletteSpec& palette = generate_palette("editorial_light"));

// Hierarchical Finite State Machine
class HFSM {
public:
    using StateFn = std::function<void(double)>;
    using HookFn = std::function<void()>;
    using GuardFn = std::function<bool()>;

    void add_state(const std::string& name,
                   const std::string& parent = "",
                   HookFn on_enter = {},
                   StateFn on_update = {},
                   HookFn on_exit = {});
    void add_transition(const std::string& from,
                        const std::string& to,
                        const std::string& event,
                        GuardFn guard = {});
    bool set_initial(const std::string& name);
    bool dispatch(const std::string& event);
    void update(double dt);
    const std::string& current_state() const noexcept { return current_; }
    bool is_in_state(std::string_view name) const;

private:
    struct StateDef {
        std::string name;
        std::string parent;
        HookFn on_enter;
        StateFn on_update;
        HookFn on_exit;
    };
    struct Transition {
        std::string from;
        std::string to;
        std::string event;
        GuardFn guard;
    };
    std::unordered_map<std::string, StateDef> states_;
    std::vector<Transition> transitions_;
    std::string current_;
    std::vector<std::string> ancestor_chain(const std::string& s) const;
};

struct SimEntity {
    int id = 0;
    double x = 0.0;
    double y = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double r = 10.0;
    double mass = 1.0;
    double restitution = 0.85;
};

class GameSimWorld {
public:
    double width = 640.0;
    double height = 400.0;
    double gravity_y = 180.0;
    uint64_t tick = 0;
    std::vector<SimEntity> entities;

    explicit GameSimWorld(uint64_t seed = 42, double w = 640.0, double h = 400.0) noexcept;
    void seed_random_entities(int count);
    void step(double dt);
    void run(int steps, double dt = 1.0 / 60.0);
    // Deterministic SHA-256 hash of canonical simulation state (replay verification).
    std::string state_hash() const;

private:
    uint64_t rng_state_ = 42;
    double next_u01() noexcept;
};

} // namespace game

// ============================================================================
// 2. Autonomous Runnable Software Project Assembler
// ============================================================================
struct VirtualFile {
    std::string rel_path;
    std::string content;
    bool executable = false;
};

struct ProjectSpec {
    std::string description = "YAVER generated project";
    std::string author = "YAVER";
    bool include_tests = true;
    PaletteSpec palette = generate_palette("editorial_light");
};

struct ProjectArtifact {
    std::string name;
    std::string lang;
    std::string kind;
    std::vector<VirtualFile> files;
    std::string build_cmd;
    std::string run_cmd;
    std::string test_cmd;
    cognition::ArtifactIR artifact;
};

class ProjectAssembler {
public:
    static ProjectArtifact assemble_cpp_project(std::string_view name,
                                                std::string_view kind = "cli",
                                                const ProjectSpec& spec = {});
    static ProjectArtifact assemble_python_project(std::string_view name,
                                                   std::string_view kind = "cli",
                                                   const ProjectSpec& spec = {});
    // Self-contained offline HTML5 Canvas app with strict offline CSP and zero external URLs.
    static ProjectArtifact assemble_html5_app(std::string_view name,
                                              std::string_view kind = "game",
                                              const ProjectSpec& spec = {});
};

// ============================================================================
// 3. Creative Writing, Poetry & Interactive Presentation Studio
// ============================================================================
struct PoetryAnalysis {
    std::string detected_form;
    int line_count = 0;
    int stanza_count = 0;
    std::vector<int> syllables_per_line;
    std::string rhyme_scheme;
    double meter_regularity = 0.0; // [0..1]
    double imagery_score = 0.0;    // [0..1]
    double diversity_score = 0.0;  // [0..1] type-token ratio
    bool form_valid = false;
    bool is_turkish = false;
    std::string notes;
};

struct SlideSpec {
    std::string title;
    std::string subtitle;
    std::vector<std::string> bullets;
    std::string svg_embed;
    std::string notes;
};

struct NotebookSection {
    std::string heading;
    std::string body;
    std::string math_expr;
};

class CreativeStudio {
public:
    static PoetryAnalysis analyze_poetry(std::string_view poem,
                                         std::string_view form = "auto");

    static std::string render_presentation_html(
        std::string_view title,
        const std::vector<SlideSpec>& slides,
        const PaletteSpec& palette = generate_palette("editorial_light"));

    static std::string render_interactive_notebook_html(
        std::string_view title,
        const std::vector<NotebookSection>& sections,
        const std::vector<std::string>& math_exprs,
        const PaletteSpec& palette = generate_palette("scientific_blueprint"));
};

} // namespace yaver::visual
