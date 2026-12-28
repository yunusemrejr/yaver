#pragma once

#include "cognition/ir.hpp"
#include "visual/visual_engine.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::visual {

// ============================================================================
// 1. 2D Skeletal Rig & Inverse Kinematics (FK, FABRIK, CCD with Joint Limits)
// ============================================================================
struct Bone2D {
    std::string name;
    int parent = -1;
    double length = 0.0;
    double local_angle = 0.0;
    double min_angle = -3.14159265358979323846;
    double max_angle = 3.14159265358979323846;
    // Computed world transform
    double start_x = 0.0;
    double start_y = 0.0;
    double end_x = 0.0;
    double end_y = 0.0;
    double world_angle = 0.0;
};

struct Skeleton2D {
    double root_x = 0.0;
    double root_y = 0.0;
    std::vector<Bone2D> bones;

    void solve_fk() noexcept;
    // FABRIK with angular limit enforcement along chain_indices (ordered root -> effector).
    bool solve_ik_fabrik(const std::vector<int>& chain_indices,
                         double target_x, double target_y,
                         int max_iters = 20, double tol = 0.5);
    // Cyclic Coordinate Descent with angular limits along chain_indices (ordered root -> effector).
    bool solve_ik_ccd(const std::vector<int>& chain_indices,
                      double target_x, double target_y,
                      int max_iters = 25, double tol = 0.5);
};

// ============================================================================
// 2. Keyframe Interpolation, Easing & Seamless Looping
// ============================================================================
enum class EasingKind : uint8_t {
    LINEAR = 0,
    EASE_IN_QUAD,
    EASE_OUT_QUAD,
    EASE_IN_OUT_CUBIC,
    EASE_OUT_BACK,
    EASE_OUT_BOUNCE,
    EASE_OUT_ELASTIC,
    SPRING,
    CUBIC_BEZIER,
};

double eval_easing(EasingKind kind, double t,
                   double p1 = 0.42, double p2 = 0.0,
                   double p3 = 0.58, double p4 = 1.0) noexcept;

struct Keyframe {
    double time = 0.0;
    double value = 0.0;
    EasingKind easing = EasingKind::EASE_IN_OUT_CUBIC;
    double p1 = 0.42;
    double p2 = 0.0;
    double p3 = 0.58;
    double p4 = 1.0;
};

class KeyframeTrack {
public:
    double duration = 1.0;
    bool loop = true;
    std::vector<Keyframe> keys;

    void add_key(double time, double value, EasingKind easing = EasingKind::EASE_IN_OUT_CUBIC);
    void sort_keys();
    // Seamless wrap when loop == true (f(0) == f(duration)).
    double sample(double t) const noexcept;
};

// ============================================================================
// 3. Verlet Physical Constraints & Deterministic Particle System
// ============================================================================
struct VerletPoint {
    double x = 0.0;
    double y = 0.0;
    double old_x = 0.0;
    double old_y = 0.0;
    double radius = 2.0;
    bool pinned = false;
};

struct StickConstraint {
    int a = 0;
    int b = 0;
    double rest_length = 0.0;
    double stiffness = 1.0;
};

struct VerletSystem2D {
    std::vector<VerletPoint> points;
    std::vector<StickConstraint> sticks;
    double gravity_x = 0.0;
    double gravity_y = 480.0;
    double damping = 0.995;
    double bounce = 0.55;
    double bounds_w = 0.0; // >0 enables floor/wall collisions
    double bounds_h = 0.0;

    int add_point(double x, double y, bool pinned = false, double radius = 2.0);
    void add_stick(int a, int b, double stiffness = 1.0);
    void step(double dt, int iterations = 8);
};

struct Particle2D {
    double x = 0.0;
    double y = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double age = 0.0;
    double lifetime = 1.0;
    double r_start = 4.0;
    double r_end = 0.5;
    Rgb c_start{255, 180, 60, 255};
    Rgb c_end{200, 60, 30, 0};
};

class ParticleSystem2D {
public:
    double gravity_x = 0.0;
    double gravity_y = 0.0;
    double drag = 0.98;
    std::vector<Particle2D> particles;

    explicit ParticleSystem2D(uint64_t seed = 0xC0FFEE12345ULL) noexcept;

    void seed(uint64_t s) noexcept;
    void emit_burst(double x, double y, int count,
                    double angle_rad, double spread_rad,
                    double speed_min, double speed_max,
                    double life_min, double life_max,
                    double r_start, double r_end,
                    Rgb c_start, Rgb c_end);
    void step(double dt);

private:
    uint64_t rng_state_ = 0xC0FFEE12345ULL;
    double next_u01() noexcept;
};

// ============================================================================
// 4. Anti-Aliased Software RGBA Frame Rasterizer
// ============================================================================
struct Rasterizer {
    static void clear(ImageRGBA& img, Rgb c) noexcept;
    static void blend_pixel(ImageRGBA& img, int x, int y, Rgb c, double alpha_mul = 1.0) noexcept;
    static void fill_circle_aa(ImageRGBA& img, double cx, double cy, double r, Rgb c) noexcept;
    static void draw_circle_stroke_aa(ImageRGBA& img, double cx, double cy, double r,
                                      double stroke_w, Rgb c) noexcept;
    static void draw_capsule_aa(ImageRGBA& img, double x0, double y0, double x1, double y1,
                                double r, Rgb c) noexcept;
    static void fill_rounded_rect_aa(ImageRGBA& img, double x, double y, double w, double h,
                                     double radius, Rgb c) noexcept;
    static void draw_line_aa(ImageRGBA& img, double x0, double y0, double x1, double y1,
                             double width, Rgb c) noexcept;
    static void draw_bezier_aa(ImageRGBA& img, double x0, double y0,
                               double cx1, double cy1, double cx2, double cy2,
                               double x1, double y1, double width, Rgb c,
                               int segments = 32) noexcept;
    static void fill_polygon(ImageRGBA& img, const std::vector<compute::Vec2>& pts, Rgb c);
    static void blit_sprite(ImageRGBA& dst, const ImageRGBA& src, int dx, int dy, int scale = 1) noexcept;
    static void draw_text_5x7(ImageRGBA& img, int x, int y, std::string_view text,
                              Rgb c, int scale = 1) noexcept;
    static void draw_skeleton(ImageRGBA& img, const Skeleton2D& skel,
                              Rgb bone_color, Rgb joint_color, double limb_radius = 4.0) noexcept;
};

// ============================================================================
// 5. Median-Cut Quantization & Pure-C++ Animated GIF89a Encoder / Validator
// ============================================================================
struct QuantizedAnimation {
    int width = 0;
    int height = 0;
    std::vector<Rgb> palette;                  // size = 2^k, up to 256
    std::vector<std::vector<uint8_t>> indices; // one width*height vector per frame
};

QuantizedAnimation quantize_median_cut(const std::vector<ImageRGBA>& frames,
                                       int max_colors = 256,
                                       bool bayer_dither = true);

std::vector<uint8_t> encode_gif89a(const std::vector<ImageRGBA>& frames,
                                   int delay_cs = 5,
                                   bool loop_forever = true,
                                   bool bayer_dither = true);

bool validate_gif89a_bytes(const std::vector<uint8_t>& bytes,
                           int* out_width = nullptr,
                           int* out_height = nullptr,
                           int* out_frames = nullptr,
                           std::string* out_error = nullptr);

// High-level ready-to-use animation generators returning verified ArtifactIR
cognition::ArtifactIR render_ik_character_loop_gif(int width = 200, int height = 160, int frames = 24);
cognition::ArtifactIR render_physics_pendulum_gif(int width = 200, int height = 160, int frames = 30);
cognition::ArtifactIR render_particle_orbit_gif(int width = 200, int height = 160, int frames = 24);
// Features YAVER's punk pink (#FF2A9D) spiky hair, neon green (#39FF14) body, glowing orange (#FF7A00) eye.
cognition::ArtifactIR render_yaver_mascot_gif(int width = 160, int height = 160, int frames = 16);

} // namespace yaver::visual
