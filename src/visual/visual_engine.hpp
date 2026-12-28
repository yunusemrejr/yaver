#pragma once

#include "cognition/ir.hpp"
#include "compute/math_engine.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::visual {

// ============================================================================
// 1. Perceptual Color Science (sRGB, OKLab, OKLCH, CIELAB, CIEDE2000, WCAG, APCA)
// ============================================================================
struct Rgb {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 255;

    constexpr bool operator==(const Rgb& o) const noexcept {
        return r == o.r && g == o.g && b == o.b && a == o.a;
    }
    constexpr bool operator!=(const Rgb& o) const noexcept { return !(*this == o); }
};

struct Oklab {
    double L = 0.0;
    double a = 0.0;
    double b = 0.0;
};

struct Oklch {
    double L = 0.0;
    double C = 0.0;
    double h_deg = 0.0; // [0, 360)
};

struct Lab {
    double L = 0.0;
    double a = 0.0;
    double b = 0.0;
};

double srgb_channel_to_linear(double c) noexcept;
double linear_channel_to_srgb(double c) noexcept;

Oklab srgb_to_oklab(Rgb c) noexcept;
Rgb oklab_to_srgb(Oklab lab, uint8_t alpha = 255) noexcept;

Oklch oklab_to_oklch(Oklab lab) noexcept;
Oklab oklch_to_oklab(Oklch lch) noexcept;

Oklch srgb_to_oklch(Rgb c) noexcept;
// Preserves lightness L and hue h_deg by binary-searching chroma C into the sRGB gamut.
Rgb oklch_to_srgb(Oklch lch, uint8_t alpha = 255) noexcept;

std::string srgb_to_hex(Rgb c, bool include_alpha = false);
bool try_hex_to_srgb(std::string_view hex, Rgb& out) noexcept;
Rgb hex_to_srgb(std::string_view hex, Rgb fallback = {}) noexcept;

Lab srgb_to_cielab(Rgb c) noexcept;
double ciede2000(Lab c1, Lab c2) noexcept;

double relative_luminance(Rgb c) noexcept;
double wcag_contrast_ratio(Rgb fg, Rgb bg) noexcept;
// APCA-W3 0.0.98G-4g perceptual lightness contrast (signed Lc in ~[-108, +106]).
double apca_contrast_lc(Rgb fg, Rgb bg) noexcept;
// Adjusts OKLCH lightness L (preserving hue h_deg) to guarantee WCAG >= min_wcag_ratio.
Rgb repair_contrast_oklch(Rgb fg, Rgb bg, double min_wcag_ratio = 4.5) noexcept;

// ============================================================================
// 2. Deliberate Palette & Typography Engine
// ============================================================================
struct PaletteSpec {
    std::string name;
    Rgb bg{};
    Rgb surface{};
    Rgb ink{};
    Rgb ink_muted{};
    Rgb accent{};
    Rgb accent_2{};
    Rgb border{};
    Rgb semantic_ok{};
    Rgb semantic_warn{};
    Rgb semantic_err{};
};

// Supports named harmonies:
//   editorial_light, scientific_blueprint, botanical, architectural,
//   high_contrast_dark, complementary, split_complementary, analogous, triadic
// or any arbitrary subject string for deterministic OKLCH hue derivation.
PaletteSpec generate_palette(std::string_view subject_or_harmony, bool dark_mode = false);

enum class ScaleRatio : uint8_t {
    MINOR_THIRD = 0,    // 1.2
    PERFECT_FOURTH = 1, // 1.333
    GOLDEN = 2,         // 1.618
};

enum class FontStack : uint8_t {
    EDITORIAL = 0,
    TECHNICAL = 1,
    GEOMETRIC = 2,
    MONOSPACE_CODE = 3,
};

struct TypographyScale {
    double base_px = 16.0;
    double ratio = 1.2;
    double xs = 11.11;
    double sm = 13.33;
    double base = 16.0;
    double lg = 19.2;
    double xl = 23.04;
    double xxl = 27.65;
    double display = 33.18;
    std::string font_family;
    std::string mono_family;
};

TypographyScale make_typography_scale(FontStack stack = FontStack::EDITORIAL,
                                      ScaleRatio ratio = ScaleRatio::MINOR_THIRD,
                                      double base_px = 16.0);

// ============================================================================
// 3. Lightweight RGBA8 Image Buffer
// ============================================================================
struct ImageRGBA {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // size = width * height * 4

    ImageRGBA() = default;
    ImageRGBA(int w, int h, Rgb fill = {0, 0, 0, 255});

    bool valid() const noexcept {
        return width > 0 && height > 0 &&
               pixels.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    }

    void set_pixel(int x, int y, Rgb c) noexcept;
    Rgb get_pixel(int x, int y) const noexcept;
};

// ============================================================================
// 4. Scene Graph, Layout Optimizer, Composition Scorer & Standalone SVG
// ============================================================================
enum class SceneNodeKind : uint8_t {
    GROUP = 0,
    RECT,
    CIRCLE,
    ELLIPSE,
    LINE,
    POLYLINE,
    POLYGON,
    PATH,
    TEXT,
    ARROW,
};

struct SceneNode {
    std::string id;
    SceneNodeKind kind = SceneNodeKind::RECT;
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
    double r = 0.0;
    double rx = 0.0;
    double ry = 0.0;
    std::string path_d;
    std::string text;
    std::string font_family;
    double font_size = 14.0;
    std::string font_weight = "normal";
    std::string text_anchor = "start"; // start, middle, end
    std::vector<compute::Vec2> points;
    Rgb fill{0, 0, 0, 255};
    Rgb stroke{0, 0, 0, 255};
    double stroke_width = 1.0;
    double opacity = 1.0;
    bool has_fill = true;
    bool has_stroke = false;
    bool fixed = false;
    int z_index = 0;
    std::string role = "shape"; // bg, card, label, data, edge, title, axis, legend
};

struct SceneGraph {
    double width = 800.0;
    double height = 500.0;
    double margin = 24.0;
    std::string title;
    std::string description;
    Rgb background{250, 249, 246, 255};
    std::vector<SceneNode> nodes;
};

struct BBox2D {
    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;

    double width() const noexcept { return max_x - min_x; }
    double height() const noexcept { return max_y - min_y; }
    double cx() const noexcept { return 0.5 * (min_x + max_x); }
    double cy() const noexcept { return 0.5 * (min_y + max_y); }
    bool overlaps(const BBox2D& o, double pad = 0.0) const noexcept {
        return (min_x - pad) < o.max_x && (max_x + pad) > o.min_x &&
               (min_y - pad) < o.max_y && (max_y + pad) > o.min_y;
    }
};

BBox2D node_bbox(const SceneNode& node) noexcept;

// Deterministic repulsive force + margin clamp + grid snap to eliminate overlapping cards/labels.
// Returns the number of remaining overlapping movable pairs after convergence.
int optimize_layout_no_overlap(SceneGraph& scene, int max_iters = 40);

struct CompositionScore {
    double wcag_pass_rate = 1.0;     // [0..1]
    double overlap_penalty = 0.0;    // [0..1] (0 = no overlap)
    double alignment_score = 1.0;    // [0..1]
    double whitespace_balance = 1.0; // [0..1]
    double hierarchy_clarity = 1.0;  // [0..1]
    double overall = 1.0;            // [0..1]
};

CompositionScore score_composition(const SceneGraph& scene, const PaletteSpec& palette);

std::string xml_escape(std::string_view sv);
std::string render_scene_svg(const SceneGraph& scene);

// ============================================================================
// 5. Mathematical & Scientific SVG Plotter + DAG Diagrammer
// ============================================================================
struct PlotSeries {
    std::string name;
    std::string expr; // parsed via yaver::compute::parse_expr if xs/ys are empty
    std::vector<double> xs;
    std::vector<double> ys;
    Rgb color{};
    bool has_custom_color = false;
    bool mark_extrema = true;
    double stroke_width = 2.2;
};

struct PlotSpec {
    std::string title = "Function Plot";
    std::string x_label = "x";
    std::string y_label = "y";
    double x_min = -5.0;
    double x_max = 5.0;
    double y_min = -5.0;
    double y_max = 5.0;
    bool auto_y = true;
    int samples = 240;
    double width = 760.0;
    double height = 460.0;
    PaletteSpec palette = generate_palette("scientific_blueprint");
    std::vector<PlotSeries> series;
};

struct PlotResult {
    bool ok = false;
    std::string svg;
    cognition::ArtifactIR artifact;
    double y_min_used = 0.0;
    double y_max_used = 0.0;
    std::string error;
};

PlotResult plot_functions_svg(const PlotSpec& spec);

struct VectorFieldSpec {
    std::string title = "Vector Field";
    std::string expr_dx = "-y";
    std::string expr_dy = "x";
    double x_min = -3.0;
    double x_max = 3.0;
    double y_min = -3.0;
    double y_max = 3.0;
    int grid_nx = 13;
    int grid_ny = 13;
    int streamline_seeds = 6;
    int rk4_steps = 40;
    double rk4_dt = 0.08;
    double width = 680.0;
    double height = 520.0;
    PaletteSpec palette = generate_palette("scientific_blueprint");
};

PlotResult plot_vector_field_svg(const VectorFieldSpec& spec);
PlotResult plot_vector_field_svg(std::string_view expr_dx,
                                 std::string_view expr_dy,
                                 double x_min, double x_max,
                                 double y_min, double y_max,
                                 std::string_view title = "Vector Field",
                                 const PaletteSpec& palette = generate_palette("scientific_blueprint"));

enum class StatPlotKind : uint8_t {
    HISTOGRAM = 0,
    SCATTER_OLS = 1,
    BOX_PLOT = 2,
};

struct StatPlotSpec {
    StatPlotKind kind = StatPlotKind::HISTOGRAM;
    std::string title = "Statistical Plot";
    std::string x_label = "x";
    std::string y_label = "value";
    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<std::vector<double>> groups;
    std::vector<std::string> group_labels;
    int bins = 10;
    double width = 720.0;
    double height = 440.0;
    PaletteSpec palette = generate_palette("editorial_light");
};

PlotResult plot_statistical_svg(const StatPlotSpec& spec);

struct DagNode {
    std::string id;
    std::string label;
    std::string subtitle;
};

struct DagEdge {
    std::string from;
    std::string to;
    std::string label;
};

PlotResult render_dag_svg(const std::vector<DagNode>& nodes,
                          const std::vector<DagEdge>& edges,
                          std::string_view title = "Directed Acyclic Graph",
                          const PaletteSpec& palette = generate_palette("architectural"));

// ============================================================================
// 6. Image Similarity, Asset Ranking & Aesthetic Diversity
// ============================================================================
uint64_t compute_phash64(const ImageRGBA& img);
int hamming_distance64(uint64_t a, uint64_t b) noexcept;
double oklab_histogram_similarity(const ImageRGBA& a, const ImageRGBA& b);

struct AssetCandidate {
    std::string id;
    double quality_score = 0.0;
    ImageRGBA image;
};

struct RankedAsset {
    size_t original_index = 0;
    std::string id;
    double mmr_score = 0.0;
    double quality_score = 0.0;
    double max_sim_to_selected = 0.0;
};

std::vector<RankedAsset> rank_assets_mmr_diverse(const std::vector<AssetCandidate>& candidates,
                                                 size_t top_k,
                                                 double lambda = 0.7);

} // namespace yaver::visual
