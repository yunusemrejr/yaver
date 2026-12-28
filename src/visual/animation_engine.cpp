#include "visual/animation_engine.hpp"

#include "tools/proc_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>

namespace yaver::visual {

namespace {

constexpr double kPi = 3.14159265358979323846;

double clamp01(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}

double wrap_pi(double a) noexcept {
    a = std::fmod(a + kPi, 2.0 * kPi);
    if (a < 0.0) a += 2.0 * kPi;
    return a - kPi;
}

double smoothstep(double e0, double e1, double x) noexcept {
    const double t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 4x4 ordered Bayer threshold matrix normalized to [-0.5, +0.5]
constexpr double kBayer4x4[4][4] = {
    { 0.0 / 16.0 - 0.5,  8.0 / 16.0 - 0.5,  2.0 / 16.0 - 0.5, 10.0 / 16.0 - 0.5},
    {12.0 / 16.0 - 0.5,  4.0 / 16.0 - 0.5, 14.0 / 16.0 - 0.5,  6.0 / 16.0 - 0.5},
    { 3.0 / 16.0 - 0.5, 11.0 / 16.0 - 0.5,  1.0 / 16.0 - 0.5,  9.0 / 16.0 - 0.5},
    {15.0 / 16.0 - 0.5,  7.0 / 16.0 - 0.5, 13.0 / 16.0 - 0.5,  5.0 / 16.0 - 0.5},
};

// Crisp 5x7 ASCII bitmap font (32..126), 7 rows of 5 bits (MSB left)
static std::array<uint8_t, 7> glyph_5x7(char ch) noexcept {
    switch (ch) {
        case ' ': return {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
        case '!': return {0x04,0x04,0x04,0x04,0x04,0x00,0x04};
        case '"': return {0x0A,0x0A,0x0A,0x00,0x00,0x00,0x00};
        case '#': return {0x0A,0x0A,0x1F,0x0A,0x1F,0x0A,0x0A};
        case '$': return {0x04,0x0F,0x14,0x0E,0x05,0x1E,0x04};
        case '%': return {0x18,0x19,0x02,0x04,0x08,0x13,0x03};
        case '&': return {0x0C,0x12,0x14,0x08,0x15,0x12,0x0D};
        case '\'':return {0x06,0x04,0x08,0x00,0x00,0x00,0x00};
        case '(': return {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
        case ')': return {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
        case '*': return {0x00,0x04,0x15,0x0E,0x15,0x04,0x00};
        case '+': return {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
        case ',': return {0x00,0x00,0x00,0x00,0x06,0x04,0x08};
        case '-': return {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
        case '.': return {0x00,0x00,0x00,0x00,0x00,0x06,0x06};
        case '/': return {0x01,0x01,0x02,0x04,0x08,0x10,0x10};
        case '0': return {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
        case '1': return {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
        case '2': return {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F};
        case '3': return {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E};
        case '4': return {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
        case '5': return {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
        case '6': return {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
        case '7': return {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
        case '8': return {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
        case '9': return {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
        case ':': return {0x00,0x06,0x06,0x00,0x06,0x06,0x00};
        case ';': return {0x00,0x06,0x06,0x00,0x06,0x04,0x08};
        case '<': return {0x02,0x04,0x08,0x10,0x08,0x04,0x02};
        case '=': return {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00};
        case '>': return {0x08,0x04,0x02,0x01,0x02,0x04,0x08};
        case '?': return {0x0E,0x11,0x01,0x02,0x04,0x00,0x04};
        case '@': return {0x0E,0x11,0x01,0x0D,0x15,0x15,0x0E};
        case 'A': return {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'B': return {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
        case 'C': return {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
        case 'D': return {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C};
        case 'E': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
        case 'F': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
        case 'G': return {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F};
        case 'H': return {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'I': return {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
        case 'J': return {0x07,0x02,0x02,0x02,0x02,0x12,0x0C};
        case 'K': return {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
        case 'L': return {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
        case 'M': return {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
        case 'N': return {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
        case 'O': return {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'P': return {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
        case 'Q': return {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
        case 'R': return {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
        case 'S': return {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
        case 'T': return {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
        case 'U': return {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'V': return {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
        case 'W': return {0x11,0x11,0x11,0x15,0x15,0x15,0x0A};
        case 'X': return {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
        case 'Y': return {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
        case 'Z': return {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
        case '[': return {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E};
        case '\\':return {0x10,0x10,0x08,0x04,0x02,0x01,0x01};
        case ']': return {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E};
        case '^': return {0x04,0x0A,0x11,0x00,0x00,0x00,0x00};
        case '_': return {0x00,0x00,0x00,0x00,0x00,0x00,0x1F};
        case '`': return {0x08,0x04,0x02,0x00,0x00,0x00,0x00};
        case '{': return {0x02,0x04,0x04,0x08,0x04,0x04,0x02};
        case '|': return {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
        case '}': return {0x08,0x04,0x04,0x02,0x04,0x04,0x08};
        case '~': return {0x00,0x00,0x08,0x15,0x02,0x00,0x00};
        default:
            if (ch >= 'a' && ch <= 'z') {
                switch (ch) {
                    case 'a': return {0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F};
                    case 'b': return {0x10,0x10,0x1E,0x11,0x11,0x11,0x1E};
                    case 'c': return {0x00,0x00,0x0E,0x11,0x10,0x11,0x0E};
                    case 'd': return {0x01,0x01,0x0F,0x11,0x11,0x11,0x0F};
                    case 'e': return {0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E};
                    case 'f': return {0x06,0x09,0x08,0x1E,0x08,0x08,0x08};
                    case 'g': return {0x00,0x0F,0x11,0x11,0x0F,0x01,0x0E};
                    case 'h': return {0x10,0x10,0x1E,0x11,0x11,0x11,0x11};
                    case 'i': return {0x04,0x00,0x0C,0x04,0x04,0x04,0x0E};
                    case 'j': return {0x02,0x00,0x06,0x02,0x02,0x12,0x0C};
                    case 'k': return {0x10,0x10,0x12,0x14,0x18,0x14,0x12};
                    case 'l': return {0x0C,0x04,0x04,0x04,0x04,0x04,0x0E};
                    case 'm': return {0x00,0x00,0x1A,0x15,0x15,0x11,0x11};
                    case 'n': return {0x00,0x00,0x1E,0x11,0x11,0x11,0x11};
                    case 'o': return {0x00,0x00,0x0E,0x11,0x11,0x11,0x0E};
                    case 'p': return {0x00,0x00,0x1E,0x11,0x1E,0x10,0x10};
                    case 'q': return {0x00,0x00,0x0F,0x11,0x0F,0x01,0x01};
                    case 'r': return {0x00,0x00,0x16,0x19,0x10,0x10,0x10};
                    case 's': return {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E};
                    case 't': return {0x08,0x08,0x1E,0x08,0x08,0x09,0x06};
                    case 'u': return {0x00,0x00,0x11,0x11,0x11,0x13,0x0D};
                    case 'v': return {0x00,0x00,0x11,0x11,0x11,0x0A,0x04};
                    case 'w': return {0x00,0x00,0x11,0x11,0x15,0x15,0x0A};
                    case 'x': return {0x00,0x00,0x11,0x0A,0x04,0x0A,0x11};
                    case 'y': return {0x00,0x00,0x11,0x11,0x0F,0x01,0x0E};
                    case 'z': return {0x00,0x00,0x1F,0x02,0x04,0x08,0x1F};
                    default: break;
                }
            }
            return {0x1F,0x11,0x11,0x11,0x11,0x11,0x1F};
    }
}

void write_le16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

cognition::ArtifactIR make_gif_artifact(std::string_view title,
                                        std::vector<uint8_t> bytes,
                                        int width, int height, int frames,
                                        std::string_view generator) {
    cognition::ArtifactIR art;
    const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    art.sha256 = util::sha256_hex(sv);
    art.handle = "art://" + art.sha256.substr(0, 16);
    art.kind = "gif";
    art.title = std::string(title);
    art.mime_type = "image/gif";
    art.state = cognition::LifecycleState::GENERATED;
    art.valid_from_ts = util::unix_now_sec();
    art.metadata["generator"] = std::string(generator);
    art.metadata["width"] = std::to_string(width);
    art.metadata["height"] = std::to_string(height);
    art.metadata["frames"] = std::to_string(frames);

    int vw = 0, vh = 0, vf = 0;
    std::string verr;
    art.verified = validate_gif89a_bytes(bytes, &vw, &vh, &vf, &verr) &&
                   vw == width && vh == height && vf == frames;
    art.verification_report = art.verified
        ? ("gif89a_ok:" + std::to_string(vw) + "x" + std::to_string(vh) + "x" + std::to_string(vf))
        : ("gif89a_fail:" + verr);
    art.binary_payload = std::move(bytes);
    return art;
}

} // namespace

// ============================================================================
// 1. 2D Skeletal Rig & Inverse Kinematics
// ============================================================================
void Skeleton2D::solve_fk() noexcept {
    const size_t n = bones.size();
    for (size_t i = 0; i < n; ++i) {
        auto& b = bones[i];
        b.local_angle = std::clamp(b.local_angle, b.min_angle, b.max_angle);
        if (b.parent >= 0 && static_cast<size_t>(b.parent) < i) {
            const auto& p = bones[static_cast<size_t>(b.parent)];
            b.start_x = p.end_x;
            b.start_y = p.end_y;
            b.world_angle = p.world_angle + b.local_angle;
        } else {
            b.start_x = root_x;
            b.start_y = root_y;
            b.world_angle = b.local_angle;
        }
        b.end_x = b.start_x + b.length * std::cos(b.world_angle);
        b.end_y = b.start_y + b.length * std::sin(b.world_angle);
    }
}

bool Skeleton2D::solve_ik_fabrik(const std::vector<int>& chain_indices,
                                 double target_x, double target_y,
                                 int max_iters, double tol) {
    if (chain_indices.empty()) return false;
    for (int idx : chain_indices) {
        if (idx < 0 || static_cast<size_t>(idx) >= bones.size()) return false;
    }
    solve_fk();

    const size_t m = chain_indices.size();
    std::vector<double> px(m + 1, 0.0), py(m + 1, 0.0), lengths(m, 0.0);
    double total_len = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const auto& b = bones[static_cast<size_t>(chain_indices[i])];
        px[i] = b.start_x;
        py[i] = b.start_y;
        lengths[i] = std::max(1e-6, b.length);
        total_len += lengths[i];
    }
    const auto& tip = bones[static_cast<size_t>(chain_indices.back())];
    px[m] = tip.end_x;
    py[m] = tip.end_y;

    const double base_x = px[0];
    const double base_y = py[0];
    const double root_parent_angle = (bones[static_cast<size_t>(chain_indices[0])].parent >= 0 &&
                                      static_cast<size_t>(bones[static_cast<size_t>(chain_indices[0])].parent) < bones.size())
        ? bones[static_cast<size_t>(bones[static_cast<size_t>(chain_indices[0])].parent)].world_angle
        : 0.0;

    bool converged = false;
    for (int iter = 0; iter < std::max(1, max_iters); ++iter) {
        // Forward reaching: pull end-effector to target
        px[m] = target_x;
        py[m] = target_y;
        for (size_t i = m; i-- > 0;) {
            const double dx = px[i] - px[i + 1];
            const double dy = py[i] - py[i + 1];
            const double dist = std::hypot(dx, dy);
            const double scale = (dist > 1e-9) ? (lengths[i] / dist) : 0.0;
            px[i] = px[i + 1] + dx * scale;
            py[i] = py[i + 1] + dy * scale;
        }

        // Backward reaching: pin root and enforce joint angular limits
        px[0] = base_x;
        py[0] = base_y;
        double parent_angle = root_parent_angle;
        for (size_t i = 0; i < m; ++i) {
            auto& b = bones[static_cast<size_t>(chain_indices[i])];
            const double raw_world = std::atan2(py[i + 1] - py[i], px[i + 1] - px[i]);
            double local = wrap_pi(raw_world - parent_angle);
            local = std::clamp(local, b.min_angle, b.max_angle);
            const double world = parent_angle + local;
            px[i + 1] = px[i] + lengths[i] * std::cos(world);
            py[i + 1] = py[i] + lengths[i] * std::sin(world);
            b.local_angle = local;
            parent_angle = world;
        }

        const double err = std::hypot(px[m] - target_x, py[m] - target_y);
        if (err <= tol) {
            converged = true;
            break;
        }
        // If unreachable beyond total_len and angle-limited, still iterate a few times.
        if (std::hypot(target_x - base_x, target_y - base_y) > total_len && iter >= 4) {
            break;
        }
    }

    solve_fk();
    const auto& end_b = bones[static_cast<size_t>(chain_indices.back())];
    return converged || std::hypot(end_b.end_x - target_x, end_b.end_y - target_y) <= tol;
}

bool Skeleton2D::solve_ik_ccd(const std::vector<int>& chain_indices,
                              double target_x, double target_y,
                              int max_iters, double tol) {
    if (chain_indices.empty()) return false;
    for (int idx : chain_indices) {
        if (idx < 0 || static_cast<size_t>(idx) >= bones.size()) return false;
    }
    solve_fk();
    const int eff_idx = chain_indices.back();

    for (int iter = 0; iter < std::max(1, max_iters); ++iter) {
        for (size_t k = chain_indices.size(); k-- > 0;) {
            const int b_idx = chain_indices[k];
            auto& b = bones[static_cast<size_t>(b_idx)];
            const auto& eff = bones[static_cast<size_t>(eff_idx)];

            const double cur_dx = eff.end_x - b.start_x;
            const double cur_dy = eff.end_y - b.start_y;
            const double tgt_dx = target_x - b.start_x;
            const double tgt_dy = target_y - b.start_y;
            if (std::hypot(cur_dx, cur_dy) < 1e-9 || std::hypot(tgt_dx, tgt_dy) < 1e-9) continue;

            const double cur_a = std::atan2(cur_dy, cur_dx);
            const double tgt_a = std::atan2(tgt_dy, tgt_dx);
            const double delta = wrap_pi(tgt_a - cur_a);
            b.local_angle = std::clamp(b.local_angle + delta, b.min_angle, b.max_angle);
            solve_fk();
        }
        const auto& eff = bones[static_cast<size_t>(eff_idx)];
        if (std::hypot(eff.end_x - target_x, eff.end_y - target_y) <= tol) {
            return true;
        }
    }
    const auto& eff = bones[static_cast<size_t>(eff_idx)];
    return std::hypot(eff.end_x - target_x, eff.end_y - target_y) <= tol;
}

// ============================================================================
// 2. Keyframe Interpolation, Easing & Seamless Looping
// ============================================================================
static double eval_cubic_bezier_y(double x, double x1, double y1, double x2, double y2) noexcept {
    x = clamp01(x);
    auto sample_x = [&](double u) noexcept {
        const double inv = 1.0 - u;
        return 3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u;
    };
    auto sample_dx = [&](double u) noexcept {
        const double inv = 1.0 - u;
        return 3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2);
    };
    auto sample_y = [&](double u) noexcept {
        const double inv = 1.0 - u;
        return 3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u;
    };

    double u = x;
    for (int i = 0; i < 6; ++i) {
        const double err = sample_x(u) - x;
        const double d = sample_dx(u);
        if (std::fabs(err) < 1e-7) return sample_y(u);
        if (std::fabs(d) < 1e-6) break;
        u = clamp01(u - err / d);
    }
    double lo = 0.0, hi = 1.0;
    u = x;
    for (int i = 0; i < 16; ++i) {
        const double sx = sample_x(u);
        if (sx < x) lo = u;
        else hi = u;
        u = 0.5 * (lo + hi);
    }
    return sample_y(u);
}

double eval_easing(EasingKind kind, double t, double p1, double p2, double p3, double p4) noexcept {
    t = clamp01(t);
    switch (kind) {
        case EasingKind::LINEAR:
            return t;
        case EasingKind::EASE_IN_QUAD:
            return t * t;
        case EasingKind::EASE_OUT_QUAD:
            return 1.0 - (1.0 - t) * (1.0 - t);
        case EasingKind::EASE_IN_OUT_CUBIC:
            return t < 0.5 ? 4.0 * t * t * t : 1.0 - std::pow(-2.0 * t + 2.0, 3.0) * 0.5;
        case EasingKind::EASE_OUT_BACK: {
            constexpr double c1 = 1.70158;
            constexpr double c3 = c1 + 1.0;
            return 1.0 + c3 * std::pow(t - 1.0, 3.0) + c1 * std::pow(t - 1.0, 2.0);
        }
        case EasingKind::EASE_OUT_BOUNCE: {
            constexpr double n1 = 7.5625;
            constexpr double d1 = 2.75;
            if (t < 1.0 / d1) return n1 * t * t;
            if (t < 2.0 / d1) { const double u = t - 1.5 / d1; return n1 * u * u + 0.75; }
            if (t < 2.5 / d1) { const double u = t - 2.25 / d1; return n1 * u * u + 0.9375; }
            const double u = t - 2.625 / d1;
            return n1 * u * u + 0.984375;
        }
        case EasingKind::EASE_OUT_ELASTIC: {
            if (t <= 0.0) return 0.0;
            if (t >= 1.0) return 1.0;
            constexpr double c4 = (2.0 * kPi) / 3.0;
            return std::pow(2.0, -10.0 * t) * std::sin((t * 10.0 - 0.75) * c4) + 1.0;
        }
        case EasingKind::SPRING: {
            if (t <= 0.0) return 0.0;
            if (t >= 1.0) return 1.0;
            return 1.0 - std::exp(-6.0 * t) * std::cos(12.0 * t);
        }
        case EasingKind::CUBIC_BEZIER:
            return eval_cubic_bezier_y(t, p1, p2, p3, p4);
    }
    return t;
}

void KeyframeTrack::add_key(double time, double value, EasingKind easing) {
    Keyframe k;
    k.time = time;
    k.value = value;
    k.easing = easing;
    keys.push_back(k);
    sort_keys();
}

void KeyframeTrack::sort_keys() {
    std::stable_sort(keys.begin(), keys.end(), [](const Keyframe& a, const Keyframe& b) {
        return a.time < b.time;
    });
}

double KeyframeTrack::sample(double t) const noexcept {
    if (keys.empty()) return 0.0;
    if (keys.size() == 1) return keys[0].value;

    const double dur = std::max(1e-9, duration);
    if (loop) {
        double tw = std::fmod(t, dur);
        if (tw < 0.0) tw += dur;
        if (tw < keys.front().time) {
            const Keyframe& k0 = keys.back();
            const Keyframe& k1 = keys.front();
            const double span = (k1.time + dur) - k0.time;
            if (span <= 1e-9) return k1.value;
            const double u = (tw + dur - k0.time) / span;
            const double e = eval_easing(k0.easing, u, k0.p1, k0.p2, k0.p3, k0.p4);
            return k0.value + (k1.value - k0.value) * e;
        }
        for (size_t i = 0; i + 1 < keys.size(); ++i) {
            if (tw >= keys[i].time && tw <= keys[i + 1].time) {
                const double span = keys[i + 1].time - keys[i].time;
                if (span <= 1e-9) return keys[i + 1].value;
                const double u = (tw - keys[i].time) / span;
                const double e = eval_easing(keys[i].easing, u, keys[i].p1, keys[i].p2, keys[i].p3, keys[i].p4);
                return keys[i].value + (keys[i + 1].value - keys[i].value) * e;
            }
        }
        const Keyframe& k0 = keys.back();
        const Keyframe& k1 = keys.front();
        const double span = (k1.time + dur) - k0.time;
        if (span <= 1e-9) return k1.value;
        const double u = (tw - k0.time) / span;
        const double e = eval_easing(k0.easing, u, k0.p1, k0.p2, k0.p3, k0.p4);
        return k0.value + (k1.value - k0.value) * e;
    }

    if (t <= keys.front().time) return keys.front().value;
    if (t >= keys.back().time) return keys.back().value;
    for (size_t i = 0; i + 1 < keys.size(); ++i) {
        if (t >= keys[i].time && t <= keys[i + 1].time) {
            const double span = keys[i + 1].time - keys[i].time;
            if (span <= 1e-9) return keys[i + 1].value;
            const double u = (t - keys[i].time) / span;
            const double e = eval_easing(keys[i].easing, u, keys[i].p1, keys[i].p2, keys[i].p3, keys[i].p4);
            return keys[i].value + (keys[i + 1].value - keys[i].value) * e;
        }
    }
    return keys.back().value;
}

// ============================================================================
// 3. Verlet Physics & Deterministic Particle System
// ============================================================================
int VerletSystem2D::add_point(double x, double y, bool pinned, double radius) {
    points.push_back({x, y, x, y, radius, pinned});
    return static_cast<int>(points.size()) - 1;
}

void VerletSystem2D::add_stick(int a, int b, double stiffness) {
    if (a < 0 || b < 0 || static_cast<size_t>(a) >= points.size() || static_cast<size_t>(b) >= points.size()) return;
    const double len = std::hypot(points[static_cast<size_t>(b)].x - points[static_cast<size_t>(a)].x,
                                  points[static_cast<size_t>(b)].y - points[static_cast<size_t>(a)].y);
    sticks.push_back({a, b, len, std::clamp(stiffness, 0.0, 1.0)});
}

void VerletSystem2D::step(double dt, int iterations) {
    const double dt2 = dt * dt;
    for (auto& p : points) {
        if (p.pinned) continue;
        const double vx = (p.x - p.old_x) * damping;
        const double vy = (p.y - p.old_y) * damping;
        p.old_x = p.x;
        p.old_y = p.y;
        p.x += vx + gravity_x * dt2;
        p.y += vy + gravity_y * dt2;
    }

    for (int it = 0; it < std::max(1, iterations); ++it) {
        for (const auto& st : sticks) {
            auto& pa = points[static_cast<size_t>(st.a)];
            auto& pb = points[static_cast<size_t>(st.b)];
            const double dx = pb.x - pa.x;
            const double dy = pb.y - pa.y;
            const double dist = std::hypot(dx, dy);
            if (dist < 1e-9) continue;
            const double diff = ((dist - st.rest_length) / dist) * st.stiffness;
            if (!pa.pinned && !pb.pinned) {
                pa.x += dx * 0.5 * diff;
                pa.y += dy * 0.5 * diff;
                pb.x -= dx * 0.5 * diff;
                pb.y -= dy * 0.5 * diff;
            } else if (pa.pinned && !pb.pinned) {
                pb.x -= dx * diff;
                pb.y -= dy * diff;
            } else if (!pa.pinned && pb.pinned) {
                pa.x += dx * diff;
                pa.y += dy * diff;
            }
        }
        if (bounds_w > 0.0 && bounds_h > 0.0) {
            for (auto& p : points) {
                if (p.pinned) continue;
                const double vx = p.x - p.old_x;
                const double vy = p.y - p.old_y;
                if (p.x < p.radius) { p.x = p.radius; p.old_x = p.x + vx * bounce; }
                if (p.x > bounds_w - p.radius) { p.x = bounds_w - p.radius; p.old_x = p.x + vx * bounce; }
                if (p.y < p.radius) { p.y = p.radius; p.old_y = p.y + vy * bounce; }
                if (p.y > bounds_h - p.radius) { p.y = bounds_h - p.radius; p.old_y = p.y + vy * bounce; }
            }
        }
    }
}

ParticleSystem2D::ParticleSystem2D(uint64_t seed_val) noexcept : rng_state_(seed_val) {}

void ParticleSystem2D::seed(uint64_t s) noexcept { rng_state_ = s; }

double ParticleSystem2D::next_u01() noexcept {
    return static_cast<double>(splitmix64(rng_state_) >> 11) * (1.0 / 9007199254740992.0);
}

void ParticleSystem2D::emit_burst(double x, double y, int count,
                                  double angle_rad, double spread_rad,
                                  double speed_min, double speed_max,
                                  double life_min, double life_max,
                                  double r_start, double r_end,
                                  Rgb c_start, Rgb c_end) {
    for (int i = 0; i < count; ++i) {
        const double ang = angle_rad + (next_u01() - 0.5) * spread_rad;
        const double spd = speed_min + (speed_max - speed_min) * next_u01();
        const double life = std::max(0.05, life_min + (life_max - life_min) * next_u01());
        particles.push_back({x, y, spd * std::cos(ang), spd * std::sin(ang),
                             0.0, life, r_start, r_end, c_start, c_end});
    }
}

void ParticleSystem2D::step(double dt) {
    size_t out = 0;
    for (size_t i = 0; i < particles.size(); ++i) {
        Particle2D p = particles[i];
        p.age += dt;
        if (p.age >= p.lifetime) continue;
        p.vx = p.vx * drag + gravity_x * dt;
        p.vy = p.vy * drag + gravity_y * dt;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        particles[out++] = p;
    }
    particles.resize(out);
}

// ============================================================================
// 4. Software RGBA Frame Rasterizer
// ============================================================================
void Rasterizer::clear(ImageRGBA& img, Rgb c) noexcept {
    if (!img.valid()) return;
    const size_t n = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
    for (size_t i = 0; i < n; ++i) {
        img.pixels[i * 4u + 0] = c.r;
        img.pixels[i * 4u + 1] = c.g;
        img.pixels[i * 4u + 2] = c.b;
        img.pixels[i * 4u + 3] = c.a;
    }
}

void Rasterizer::blend_pixel(ImageRGBA& img, int x, int y, Rgb c, double alpha_mul) noexcept {
    if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
    const double sa = clamp01((static_cast<double>(c.a) / 255.0) * alpha_mul);
    if (sa <= 1e-4) return;
    const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(img.width) + static_cast<size_t>(x)) * 4u;
    if (sa >= 0.999) {
        img.pixels[idx + 0] = c.r;
        img.pixels[idx + 1] = c.g;
        img.pixels[idx + 2] = c.b;
        img.pixels[idx + 3] = 255;
        return;
    }
    const double da = static_cast<double>(img.pixels[idx + 3]) / 255.0;
    const double out_a = sa + da * (1.0 - sa);
    if (out_a <= 1e-6) return;
    const double r = (static_cast<double>(c.r) * sa + static_cast<double>(img.pixels[idx + 0]) * da * (1.0 - sa)) / out_a;
    const double g = (static_cast<double>(c.g) * sa + static_cast<double>(img.pixels[idx + 1]) * da * (1.0 - sa)) / out_a;
    const double b = (static_cast<double>(c.b) * sa + static_cast<double>(img.pixels[idx + 2]) * da * (1.0 - sa)) / out_a;
    img.pixels[idx + 0] = static_cast<uint8_t>(std::clamp(r + 0.5, 0.0, 255.0));
    img.pixels[idx + 1] = static_cast<uint8_t>(std::clamp(g + 0.5, 0.0, 255.0));
    img.pixels[idx + 2] = static_cast<uint8_t>(std::clamp(b + 0.5, 0.0, 255.0));
    img.pixels[idx + 3] = static_cast<uint8_t>(std::clamp(out_a * 255.0 + 0.5, 0.0, 255.0));
}

void Rasterizer::fill_circle_aa(ImageRGBA& img, double cx, double cy, double r, Rgb c) noexcept {
    if (!img.valid() || r <= 0.0) return;
    const int x0 = std::max(0, static_cast<int>(std::floor(cx - r - 2.0)));
    const int x1 = std::min(img.width - 1, static_cast<int>(std::ceil(cx + r + 2.0)));
    const int y0 = std::max(0, static_cast<int>(std::floor(cy - r - 2.0)));
    const int y1 = std::min(img.height - 1, static_cast<int>(std::ceil(cy + r + 2.0)));
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const double d = std::hypot(static_cast<double>(x) + 0.5 - cx,
                                        static_cast<double>(y) + 0.5 - cy) - r;
            const double cov = 1.0 - smoothstep(-0.6, 0.6, d);
            if (cov > 0.0) blend_pixel(img, x, y, c, cov);
        }
    }
}

void Rasterizer::draw_circle_stroke_aa(ImageRGBA& img, double cx, double cy, double r,
                                       double stroke_w, Rgb c) noexcept {
    if (!img.valid() || r <= 0.0 || stroke_w <= 0.0) return;
    const double hw = 0.5 * stroke_w;
    const int x0 = std::max(0, static_cast<int>(std::floor(cx - r - hw - 2.0)));
    const int x1 = std::min(img.width - 1, static_cast<int>(std::ceil(cx + r + hw + 2.0)));
    const int y0 = std::max(0, static_cast<int>(std::floor(cy - r - hw - 2.0)));
    const int y1 = std::min(img.height - 1, static_cast<int>(std::ceil(cy + r + hw + 2.0)));
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const double d = std::fabs(std::hypot(static_cast<double>(x) + 0.5 - cx,
                                                  static_cast<double>(y) + 0.5 - cy) - r) - hw;
            const double cov = 1.0 - smoothstep(-0.6, 0.6, d);
            if (cov > 0.0) blend_pixel(img, x, y, c, cov);
        }
    }
}

void Rasterizer::draw_capsule_aa(ImageRGBA& img, double x0, double y0, double x1, double y1,
                                 double r, Rgb c) noexcept {
    if (!img.valid() || r <= 0.0) return;
    const int bx0 = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - r - 2.0)));
    const int bx1 = std::min(img.width - 1, static_cast<int>(std::ceil(std::max(x0, x1) + r + 2.0)));
    const int by0 = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - r - 2.0)));
    const int by1 = std::min(img.height - 1, static_cast<int>(std::ceil(std::max(y0, y1) + r + 2.0)));
    const double vx = x1 - x0;
    const double vy = y1 - y0;
    const double vv = vx * vx + vy * vy;
    for (int y = by0; y <= by1; ++y) {
        const double py = static_cast<double>(y) + 0.5;
        for (int x = bx0; x <= bx1; ++x) {
            const double px = static_cast<double>(x) + 0.5;
            const double t = (vv > 1e-9) ? clamp01(((px - x0) * vx + (py - y0) * vy) / vv) : 0.0;
            const double dx = px - (x0 + vx * t);
            const double dy = py - (y0 + vy * t);
            const double d = std::hypot(dx, dy) - r;
            const double cov = 1.0 - smoothstep(-0.6, 0.6, d);
            if (cov > 0.0) blend_pixel(img, x, y, c, cov);
        }
    }
}

void Rasterizer::fill_rounded_rect_aa(ImageRGBA& img, double x, double y, double w, double h,
                                      double radius, Rgb c) noexcept {
    if (!img.valid() || w <= 0.0 || h <= 0.0) return;
    const double rad = std::clamp(radius, 0.0, 0.5 * std::min(w, h));
    const double cx = x + 0.5 * w;
    const double cy = y + 0.5 * h;
    const double hw = 0.5 * w - rad;
    const double hh = 0.5 * h - rad;
    const int bx0 = std::max(0, static_cast<int>(std::floor(x - 2.0)));
    const int bx1 = std::min(img.width - 1, static_cast<int>(std::ceil(x + w + 2.0)));
    const int by0 = std::max(0, static_cast<int>(std::floor(y - 2.0)));
    const int by1 = std::min(img.height - 1, static_cast<int>(std::ceil(y + h + 2.0)));
    for (int py_i = by0; py_i <= by1; ++py_i) {
        const double qy = std::fabs(static_cast<double>(py_i) + 0.5 - cy) - hh;
        for (int px_i = bx0; px_i <= bx1; ++px_i) {
            const double qx = std::fabs(static_cast<double>(px_i) + 0.5 - cx) - hw;
            const double out_d = std::hypot(std::max(qx, 0.0), std::max(qy, 0.0));
            const double in_d = std::min(std::max(qx, qy), 0.0);
            const double sdf = out_d + in_d - rad;
            const double cov = 1.0 - smoothstep(-0.6, 0.6, sdf);
            if (cov > 0.0) blend_pixel(img, px_i, py_i, c, cov);
        }
    }
}

void Rasterizer::draw_line_aa(ImageRGBA& img, double x0, double y0, double x1, double y1,
                              double width, Rgb c) noexcept {
    draw_capsule_aa(img, x0, y0, x1, y1, std::max(0.4, 0.5 * width), c);
}

void Rasterizer::draw_bezier_aa(ImageRGBA& img, double x0, double y0,
                                double cx1, double cy1, double cx2, double cy2,
                                double x1, double y1, double width, Rgb c,
                                int segments) noexcept {
    const int n = std::clamp(segments, 4, 128);
    double px = x0, py = y0;
    for (int i = 1; i <= n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n);
        const double inv = 1.0 - t;
        const double qx = inv * inv * inv * x0 + 3.0 * inv * inv * t * cx1 +
                          3.0 * inv * t * t * cx2 + t * t * t * x1;
        const double qy = inv * inv * inv * y0 + 3.0 * inv * inv * t * cy1 +
                          3.0 * inv * t * t * cy2 + t * t * t * y1;
        draw_line_aa(img, px, py, qx, qy, width, c);
        px = qx;
        py = qy;
    }
}

void Rasterizer::fill_polygon(ImageRGBA& img, const std::vector<compute::Vec2>& pts, Rgb c) {
    if (!img.valid() || pts.size() < 3) return;
    double minx = pts[0].x, maxx = pts[0].x, miny = pts[0].y, maxy = pts[0].y;
    for (const auto& p : pts) {
        minx = std::min(minx, p.x); maxx = std::max(maxx, p.x);
        miny = std::min(miny, p.y); maxy = std::max(maxy, p.y);
    }
    const int x0 = std::max(0, static_cast<int>(std::floor(minx)));
    const int x1 = std::min(img.width - 1, static_cast<int>(std::ceil(maxx)));
    const int y0 = std::max(0, static_cast<int>(std::floor(miny)));
    const int y1 = std::min(img.height - 1, static_cast<int>(std::ceil(maxy)));

    std::vector<double> xs;
    xs.reserve(pts.size());
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            // 2x2 supersample for clean antialiased edges
            int hits = 0;
            for (int sy = 0; sy < 2; ++sy) {
                const double py = static_cast<double>(y) + (sy == 0 ? 0.25 : 0.75);
                for (int sx = 0; sx < 2; ++sx) {
                    const double px = static_cast<double>(x) + (sx == 0 ? 0.25 : 0.75);
                    bool inside = false;
                    for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
                        if (((pts[i].y > py) != (pts[j].y > py)) &&
                            (px < (pts[j].x - pts[i].x) * (py - pts[i].y) / (pts[j].y - pts[i].y + 1e-12) + pts[i].x)) {
                            inside = !inside;
                        }
                    }
                    if (inside) ++hits;
                }
            }
            if (hits > 0) blend_pixel(img, x, y, c, static_cast<double>(hits) * 0.25);
        }
    }
}

void Rasterizer::blit_sprite(ImageRGBA& dst, const ImageRGBA& src, int dx, int dy, int scale) noexcept {
    if (!dst.valid() || !src.valid() || scale <= 0) return;
    for (int sy = 0; sy < src.height; ++sy) {
        for (int sx = 0; sx < src.width; ++sx) {
            const Rgb p = src.get_pixel(sx, sy);
            if (p.a == 0) continue;
            for (int oy = 0; oy < scale; ++oy) {
                for (int ox = 0; ox < scale; ++ox) {
                    blend_pixel(dst, dx + sx * scale + ox, dy + sy * scale + oy, p, 1.0);
                }
            }
        }
    }
}

void Rasterizer::draw_text_5x7(ImageRGBA& img, int x, int y, std::string_view text,
                               Rgb c, int scale) noexcept {
    if (!img.valid() || scale <= 0) return;
    int cx = x;
    for (char ch : text) {
        const auto rows = glyph_5x7(ch);
        for (int ry = 0; ry < 7; ++ry) {
            for (int rx = 0; rx < 5; ++rx) {
                if ((rows[static_cast<size_t>(ry)] >> (4 - rx)) & 1u) {
                    for (int sy = 0; sy < scale; ++sy) {
                        for (int sx = 0; sx < scale; ++sx) {
                            blend_pixel(img, cx + rx * scale + sx, y + ry * scale + sy, c, 1.0);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void Rasterizer::draw_skeleton(ImageRGBA& img, const Skeleton2D& skel,
                               Rgb bone_color, Rgb joint_color, double limb_radius) noexcept {
    for (const auto& b : skel.bones) {
        draw_capsule_aa(img, b.start_x, b.start_y, b.end_x, b.end_y, limb_radius, bone_color);
    }
    fill_circle_aa(img, skel.root_x, skel.root_y, limb_radius * 1.15, joint_color);
    for (const auto& b : skel.bones) {
        fill_circle_aa(img, b.end_x, b.end_y, limb_radius * 0.95, joint_color);
    }
}

// ============================================================================
// 5. Median-Cut Quantization & Pure-C++ Animated GIF89a Encoder / Validator
// ============================================================================
QuantizedAnimation quantize_median_cut(const std::vector<ImageRGBA>& frames,
                                       int max_colors,
                                       bool bayer_dither) {
    QuantizedAnimation qa;
    if (frames.empty() || !frames[0].valid()) return qa;
    qa.width = frames[0].width;
    qa.height = frames[0].height;
    const int cap = std::clamp(max_colors, 2, 256);

    struct Px { uint8_t r, g, b; };
    std::vector<Px> samples;
    const size_t total_px = static_cast<size_t>(qa.width) * static_cast<size_t>(qa.height) * frames.size();
    const size_t stride = std::max<size_t>(1, total_px / 131072u);
    samples.reserve(std::min<size_t>(total_px, 131072u));

    size_t counter = 0;
    for (const auto& f : frames) {
        if (f.width != qa.width || f.height != qa.height || !f.valid()) continue;
        const size_t n = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
        for (size_t i = 0; i < n; ++i) {
            if ((counter++ % stride) == 0) {
                samples.push_back({f.pixels[i * 4u + 0], f.pixels[i * 4u + 1], f.pixels[i * 4u + 2]});
            }
        }
    }
    if (samples.empty()) samples.push_back({0, 0, 0});

    struct Box { size_t begin, end; int range_r, range_g, range_b; int max_range; };
    auto make_box = [&](size_t b, size_t e) -> Box {
        uint8_t rmin = 255, rmax = 0, gmin = 255, gmax = 0, bmin = 255, bmax = 0;
        for (size_t i = b; i < e; ++i) {
            rmin = std::min(rmin, samples[i].r); rmax = std::max(rmax, samples[i].r);
            gmin = std::min(gmin, samples[i].g); gmax = std::max(gmax, samples[i].g);
            bmin = std::min(bmin, samples[i].b); bmax = std::max(bmax, samples[i].b);
        }
        const int rr = rmax - rmin, rg = gmax - gmin, rb = bmax - bmin;
        return {b, e, rr, rg, rb, std::max({rr, rg, rb})};
    };

    std::vector<Box> boxes;
    boxes.push_back(make_box(0, samples.size()));
    while (static_cast<int>(boxes.size()) < cap) {
        size_t best_idx = 0;
        int best_score = -1;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].end - boxes[i].begin <= 1 || boxes[i].max_range == 0) continue;
            if (boxes[i].max_range > best_score) {
                best_score = boxes[i].max_range;
                best_idx = i;
            }
        }
        if (best_score <= 0) break;

        Box bx = boxes[best_idx];
        const size_t mid = bx.begin + (bx.end - bx.begin) / 2;
        if (bx.range_r >= bx.range_g && bx.range_r >= bx.range_b) {
            std::nth_element(samples.begin() + static_cast<std::ptrdiff_t>(bx.begin),
                             samples.begin() + static_cast<std::ptrdiff_t>(mid),
                             samples.begin() + static_cast<std::ptrdiff_t>(bx.end),
                             [](const Px& a, const Px& b) { return a.r < b.r; });
        } else if (bx.range_g >= bx.range_b) {
            std::nth_element(samples.begin() + static_cast<std::ptrdiff_t>(bx.begin),
                             samples.begin() + static_cast<std::ptrdiff_t>(mid),
                             samples.begin() + static_cast<std::ptrdiff_t>(bx.end),
                             [](const Px& a, const Px& b) { return a.g < b.g; });
        } else {
            std::nth_element(samples.begin() + static_cast<std::ptrdiff_t>(bx.begin),
                             samples.begin() + static_cast<std::ptrdiff_t>(mid),
                             samples.begin() + static_cast<std::ptrdiff_t>(bx.end),
                             [](const Px& a, const Px& b) { return a.b < b.b; });
        }
        boxes[best_idx] = make_box(bx.begin, mid);
        boxes.push_back(make_box(mid, bx.end));
    }

    qa.palette.reserve(boxes.size());
    for (const auto& bx : boxes) {
        uint64_t sr = 0, sg = 0, sb = 0;
        const uint64_t cnt = std::max<uint64_t>(1, bx.end - bx.begin);
        for (size_t i = bx.begin; i < bx.end; ++i) {
            sr += samples[i].r;
            sg += samples[i].g;
            sb += samples[i].b;
        }
        qa.palette.push_back({static_cast<uint8_t>(sr / cnt),
                              static_cast<uint8_t>(sg / cnt),
                              static_cast<uint8_t>(sb / cnt), 255});
    }

    // Pad palette to power of 2 (>=2, <=256)
    size_t gct_size = 2;
    while (gct_size < qa.palette.size() && gct_size < 256) gct_size <<= 1;
    while (qa.palette.size() < gct_size) qa.palette.push_back({0, 0, 0, 255});

    const size_t pal_n = qa.palette.size();
    auto nearest = [&](int r, int g, int b) -> uint8_t {
        int best_d = std::numeric_limits<int>::max();
        size_t best_i = 0;
        for (size_t i = 0; i < pal_n; ++i) {
            const int dr = r - static_cast<int>(qa.palette[i].r);
            const int dg = g - static_cast<int>(qa.palette[i].g);
            const int db = b - static_cast<int>(qa.palette[i].b);
            // Weighted Euclidean approximates perceptual importance cheaply.
            const int d = 3 * dr * dr + 4 * dg * dg + 2 * db * db;
            if (d < best_d) {
                best_d = d;
                best_i = i;
                if (d == 0) break;
            }
        }
        return static_cast<uint8_t>(best_i);
    };

    qa.indices.reserve(frames.size());
    for (const auto& f : frames) {
        if (f.width != qa.width || f.height != qa.height || !f.valid()) continue;
        std::vector<uint8_t> idx(static_cast<size_t>(qa.width) * static_cast<size_t>(qa.height));
        for (int y = 0; y < qa.height; ++y) {
            for (int x = 0; x < qa.width; ++x) {
                const size_t p = static_cast<size_t>(y) * static_cast<size_t>(qa.width) + static_cast<size_t>(x);
                const double dth = bayer_dither ? (kBayer4x4[y & 3][x & 3] * 18.0) : 0.0;
                const int r = std::clamp(static_cast<int>(std::lround(static_cast<double>(f.pixels[p * 4u + 0]) + dth)), 0, 255);
                const int g = std::clamp(static_cast<int>(std::lround(static_cast<double>(f.pixels[p * 4u + 1]) + dth)), 0, 255);
                const int b = std::clamp(static_cast<int>(std::lround(static_cast<double>(f.pixels[p * 4u + 2]) + dth)), 0, 255);
                idx[p] = nearest(r, g, b);
            }
        }
        qa.indices.push_back(std::move(idx));
    }
    return qa;
}

namespace {

class LzwBitWriter {
public:
    explicit LzwBitWriter(std::vector<uint8_t>& out) : out_(out) {
        sub_.reserve(256);
    }

    void write_code(uint16_t code, int bits) {
        acc_ |= (static_cast<uint32_t>(code) << acc_bits_);
        acc_bits_ += bits;
        while (acc_bits_ >= 8) {
            sub_.push_back(static_cast<uint8_t>(acc_ & 0xFFu));
            acc_ >>= 8;
            acc_bits_ -= 8;
            if (sub_.size() == 255) flush_sub();
        }
    }

    void finish() {
        if (acc_bits_ > 0) {
            sub_.push_back(static_cast<uint8_t>(acc_ & 0xFFu));
            acc_ = 0;
            acc_bits_ = 0;
        }
        flush_sub();
        out_.push_back(0x00); // Block terminator
    }

private:
    std::vector<uint8_t>& out_;
    std::vector<uint8_t> sub_;
    uint32_t acc_ = 0;
    int acc_bits_ = 0;

    void flush_sub() {
        if (sub_.empty()) return;
        out_.push_back(static_cast<uint8_t>(sub_.size()));
        out_.insert(out_.end(), sub_.begin(), sub_.end());
        sub_.clear();
    }
};

void encode_lzw_stream(std::vector<uint8_t>& out, const std::vector<uint8_t>& pixels, uint8_t min_code_size) {
    out.push_back(min_code_size);
    const uint16_t clear_code = static_cast<uint16_t>(1u << min_code_size);
    const uint16_t eoi_code = static_cast<uint16_t>(clear_code + 1u);
    int code_size = static_cast<int>(min_code_size) + 1;
    uint16_t next_code = static_cast<uint16_t>(eoi_code + 1u);

    // Open-addressed hash table (size 8192 = 2x max 4096 entries) for O(1) zero-alloc LZW lookup
    constexpr size_t kTableSize = 8192;
    constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;
    std::array<uint32_t, kTableSize> keys;
    std::array<uint16_t, kTableSize> vals;
    keys.fill(kEmptyKey);

    auto clear_table = [&]() {
        keys.fill(kEmptyKey);
        code_size = static_cast<int>(min_code_size) + 1;
        next_code = static_cast<uint16_t>(eoi_code + 1u);
    };

    auto lookup = [&](uint16_t prefix, uint8_t k, bool& found) -> uint16_t {
        const uint32_t key = (static_cast<uint32_t>(prefix) << 8) | static_cast<uint32_t>(k);
        size_t h = ((key >> 12) ^ (key * 2654435761u)) & (kTableSize - 1u);
        while (keys[h] != kEmptyKey) {
            if (keys[h] == key) { found = true; return vals[h]; }
            h = (h + 1u) & (kTableSize - 1u);
        }
        found = false;
        return 0;
    };

    auto insert = [&](uint16_t prefix, uint8_t k, uint16_t code) {
        const uint32_t key = (static_cast<uint32_t>(prefix) << 8) | static_cast<uint32_t>(k);
        size_t h = ((key >> 12) ^ (key * 2654435761u)) & (kTableSize - 1u);
        while (keys[h] != kEmptyKey) h = (h + 1u) & (kTableSize - 1u);
        keys[h] = key;
        vals[h] = code;
    };

    LzwBitWriter bw(out);
    bw.write_code(clear_code, code_size);

    if (pixels.empty()) {
        bw.write_code(eoi_code, code_size);
        bw.finish();
        return;
    }

    uint16_t prefix = pixels[0];
    for (size_t i = 1; i < pixels.size(); ++i) {
        const uint8_t k = pixels[i];
        bool found = false;
        const uint16_t hit = lookup(prefix, k, found);
        if (found) {
            prefix = hit;
        } else {
            bw.write_code(prefix, code_size);
            if (next_code < 4096u) {
                insert(prefix, k, next_code);
                if (next_code == static_cast<uint16_t>(1u << code_size) && code_size < 12) {
                    ++code_size;
                }
                ++next_code;
            } else {
                bw.write_code(clear_code, code_size);
                clear_table();
            }
            prefix = k;
        }
    }

    bw.write_code(prefix, code_size);
    bw.write_code(eoi_code, code_size);
    bw.finish();
}

} // namespace

std::vector<uint8_t> encode_gif89a(const std::vector<ImageRGBA>& frames,
                                   int delay_cs,
                                   bool loop_forever,
                                   bool bayer_dither) {
    if (frames.empty() || !frames[0].valid()) return {};
    const auto qa = quantize_median_cut(frames, 256, bayer_dither);
    if (qa.indices.empty() || qa.width <= 0 || qa.height <= 0 ||
        qa.width > 65535 || qa.height > 65535) {
        return {};
    }

    int gct_bits = 1;
    while ((1u << gct_bits) < qa.palette.size() && gct_bits < 8) ++gct_bits;
    const uint8_t min_code_size = static_cast<uint8_t>(std::max(2, gct_bits));
    const size_t gct_entries = 1u << gct_bits;

    std::vector<uint8_t> out;
    out.reserve(qa.indices.size() * qa.indices[0].size() / 2 + 1024);

    // Header
    out.insert(out.end(), {'G', 'I', 'F', '8', '9', 'a'});
    // Logical Screen Descriptor
    write_le16(out, static_cast<uint16_t>(qa.width));
    write_le16(out, static_cast<uint16_t>(qa.height));
    const uint8_t packed = static_cast<uint8_t>(0x80u | (7u << 4) | static_cast<unsigned>(gct_bits - 1));
    out.push_back(packed);
    out.push_back(0x00); // background color index
    out.push_back(0x00); // pixel aspect ratio

    // Global Color Table
    for (size_t i = 0; i < gct_entries; ++i) {
        const Rgb c = i < qa.palette.size() ? qa.palette[i] : Rgb{0, 0, 0, 255};
        out.push_back(c.r);
        out.push_back(c.g);
        out.push_back(c.b);
    }

    // Netscape 2.0 Application Extension for infinite looping
    if (loop_forever && qa.indices.size() > 1) {
        out.insert(out.end(), {
            0x21, 0xFF, 0x0B,
            'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0',
            0x03, 0x01, 0x00, 0x00, 0x00
        });
    }

    const uint16_t clamped_delay = static_cast<uint16_t>(std::clamp(delay_cs, 1, 65535));
    for (const auto& frame_px : qa.indices) {
        // Graphic Control Extension (disposal 1 = leave in place for flicker-free full frames)
        out.push_back(0x21);
        out.push_back(0xF9);
        out.push_back(0x04);
        out.push_back(0x04); // disposal = 1, no transparency
        write_le16(out, clamped_delay);
        out.push_back(0x00); // transparent index (unused)
        out.push_back(0x00); // terminator

        // Image Descriptor
        out.push_back(0x2C);
        write_le16(out, 0);
        write_le16(out, 0);
        write_le16(out, static_cast<uint16_t>(qa.width));
        write_le16(out, static_cast<uint16_t>(qa.height));
        out.push_back(0x00); // no local color table, not interlaced

        encode_lzw_stream(out, frame_px, min_code_size);
    }

    out.push_back(0x3B); // GIF Trailer
    return out;
}

bool validate_gif89a_bytes(const std::vector<uint8_t>& bytes,
                           int* out_width,
                           int* out_height,
                           int* out_frames,
                           std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error) *out_error = msg;
        return false;
    };

    if (bytes.size() < 14) return fail("buffer too short for GIF89a header");
    if (std::memcmp(bytes.data(), "GIF89a", 6) != 0) return fail("invalid signature (expected GIF89a)");

    const uint16_t lsd_w = static_cast<uint16_t>(bytes[6] | (bytes[7] << 8));
    const uint16_t lsd_h = static_cast<uint16_t>(bytes[8] | (bytes[9] << 8));
    const uint8_t lsd_packed = bytes[10];
    size_t pos = 13;
    if (lsd_packed & 0x80u) {
        const size_t gct_entries = 1u << ((lsd_packed & 0x07u) + 1u);
        if (pos + gct_entries * 3u > bytes.size()) return fail("truncated global color table");
        pos += gct_entries * 3u;
    }

    int frames = 0;
    bool saw_trailer = false;

    while (pos < bytes.size()) {
        const uint8_t intro = bytes[pos++];
        if (intro == 0x3B) {
            saw_trailer = true;
            break;
        }
        if (intro == 0x21) {
            if (pos >= bytes.size()) return fail("truncated extension block");
            ++pos; // label
            for (;;) {
                if (pos >= bytes.size()) return fail("truncated extension sub-block");
                const uint8_t sz = bytes[pos++];
                if (sz == 0) break;
                if (pos + sz > bytes.size()) return fail("extension sub-block overrun");
                pos += sz;
            }
            continue;
        }
        if (intro == 0x2C) {
            if (pos + 9 > bytes.size()) return fail("truncated image descriptor");
            const uint16_t iw = static_cast<uint16_t>(bytes[pos + 4] | (bytes[pos + 5] << 8));
            const uint16_t ih = static_cast<uint16_t>(bytes[pos + 6] | (bytes[pos + 7] << 8));
            const uint8_t ipacked = bytes[pos + 8];
            pos += 9;
            if (ipacked & 0x80u) {
                const size_t lct_entries = 1u << ((ipacked & 0x07u) + 1u);
                if (pos + lct_entries * 3u > bytes.size()) return fail("truncated local color table");
                pos += lct_entries * 3u;
            }
            if (pos >= bytes.size()) return fail("missing LZW min code size");
            const uint8_t min_cs = bytes[pos++];
            if (min_cs < 2 || min_cs > 8) return fail("invalid LZW min code size");

            // Collect compressed sub-blocks
            std::vector<uint8_t> stream;
            for (;;) {
                if (pos >= bytes.size()) return fail("truncated image data sub-block");
                const uint8_t sz = bytes[pos++];
                if (sz == 0) break;
                if (pos + sz > bytes.size()) return fail("image data sub-block overrun");
                stream.insert(stream.end(), bytes.begin() + static_cast<std::ptrdiff_t>(pos),
                              bytes.begin() + static_cast<std::ptrdiff_t>(pos + sz));
                pos += sz;
            }

            // Full LZW decompression integrity check
            const uint16_t clear_code = static_cast<uint16_t>(1u << min_cs);
            const uint16_t eoi_code = static_cast<uint16_t>(clear_code + 1u);
            int code_size = static_cast<int>(min_cs) + 1;
            uint16_t next_code = static_cast<uint16_t>(eoi_code + 1u);

            std::array<int32_t, 4096> prefix_tbl;
            std::array<uint8_t, 4096> first_char;
            std::array<uint16_t, 4096> len_tbl;
            prefix_tbl.fill(-1);
            len_tbl.fill(0);
            for (uint16_t c = 0; c < clear_code; ++c) {
                first_char[c] = static_cast<uint8_t>(c);
                len_tbl[c] = 1;
            }

            size_t byte_i = 0;
            uint32_t bit_buf = 0;
            int bit_cnt = 0;
            auto read_code = [&](uint16_t& code_out) -> bool {
                while (bit_cnt < code_size) {
                    if (byte_i >= stream.size()) return false;
                    bit_buf |= static_cast<uint32_t>(stream[byte_i++]) << bit_cnt;
                    bit_cnt += 8;
                }
                code_out = static_cast<uint16_t>(bit_buf & ((1u << code_size) - 1u));
                bit_buf >>= code_size;
                bit_cnt -= code_size;
                return true;
            };

            size_t pixel_count = 0;
            const size_t expected_px = static_cast<size_t>(iw) * static_cast<size_t>(ih);
            int32_t prev_code = -1;
            bool saw_eoi = false;

            while (true) {
                uint16_t code = 0;
                if (!read_code(code)) return fail("unexpected EOF inside LZW stream");
                if (code == clear_code) {
                    code_size = static_cast<int>(min_cs) + 1;
                    next_code = static_cast<uint16_t>(eoi_code + 1u);
                    prev_code = -1;
                    continue;
                }
                if (code == eoi_code) {
                    saw_eoi = true;
                    break;
                }
                if (code > next_code || code >= 4096u) {
                    return fail("invalid LZW code reference");
                }
                uint16_t entry_len = 0;
                uint8_t fc = 0;
                if (code < next_code) {
                    entry_len = len_tbl[code];
                    fc = first_char[code];
                } else {
                    if (prev_code < 0) return fail("invalid KwKwK code at stream start");
                    entry_len = static_cast<uint16_t>(len_tbl[static_cast<size_t>(prev_code)] + 1u);
                    fc = first_char[static_cast<size_t>(prev_code)];
                }
                pixel_count += entry_len;
                if (prev_code >= 0 && next_code < 4096u) {
                    prefix_tbl[next_code] = prev_code;
                    first_char[next_code] = first_char[static_cast<size_t>(prev_code)];
                    len_tbl[next_code] = static_cast<uint16_t>(len_tbl[static_cast<size_t>(prev_code)] + 1u);
                    ++next_code;
                    if (next_code == static_cast<uint16_t>(1u << code_size) && code_size < 12) {
                        ++code_size;
                    }
                }
                (void)fc;
                prev_code = code;
            }
            if (!saw_eoi) return fail("missing LZW EOI code");
            if (pixel_count != expected_px) {
                return fail("LZW pixel count mismatch: got " + std::to_string(pixel_count) +
                            " expected " + std::to_string(expected_px));
            }
            ++frames;
            continue;
        }
        return fail("unexpected GIF block introducer byte");
    }

    if (!saw_trailer) return fail("missing GIF trailer 0x3B");
    if (frames <= 0) return fail("GIF contains zero frames");
    if (out_width) *out_width = lsd_w;
    if (out_height) *out_height = lsd_h;
    if (out_frames) *out_frames = frames;
    return true;
}

// ============================================================================
// High-Level Animation Generators
// ============================================================================
cognition::ArtifactIR render_ik_character_loop_gif(int width, int height, int frames) {
    width = std::clamp(width, 64, 640);
    height = std::clamp(height, 64, 480);
    frames = std::clamp(frames, 4, 60);

    const PaletteSpec pal = generate_palette("editorial_light");
    std::vector<ImageRGBA> imgs;
    imgs.reserve(static_cast<size_t>(frames));

    for (int f = 0; f < frames; ++f) {
        const double phase = (static_cast<double>(f) / static_cast<double>(frames)) * 2.0 * kPi;
        ImageRGBA img(width, height, pal.bg);
        const double floor_y = height * 0.80;
        Rasterizer::draw_line_aa(img, width * 0.1, floor_y, width * 0.9, floor_y, 2.0, pal.border);

        const double hip_x = width * 0.50;
        const double hip_y = height * 0.50 + std::sin(phase * 2.0) * 4.0;
        const double shoulder_y = hip_y - height * 0.20;

        // Torso & head
        Rasterizer::draw_capsule_aa(img, hip_x, hip_y, hip_x, shoulder_y, 7.0, pal.accent_2);
        Rasterizer::fill_circle_aa(img, hip_x, shoulder_y - 13.0, 10.5, pal.ink);
        Rasterizer::fill_circle_aa(img, hip_x + 4.0, shoulder_y - 14.0, 2.3, pal.bg);

        // Two-bone IK arms reaching along smooth circular trajectories
        auto draw_arm = [&](double sign, double ph_off) {
            Skeleton2D arm;
            arm.root_x = hip_x;
            arm.root_y = shoulder_y + 3.0;
            arm.bones.push_back({"upper", -1, height * 0.14, sign * 0.5, -2.5, 2.5, 0,0,0,0,0});
            arm.bones.push_back({"fore", 0, height * 0.13, sign * 0.5, -2.5, 2.5, 0,0,0,0,0});
            const double tx = hip_x + sign * (width * 0.15 + std::cos(phase + ph_off) * 14.0);
            const double ty = shoulder_y + 16.0 + std::sin(phase + ph_off) * 12.0;
            arm.solve_ik_fabrik({0, 1}, tx, ty, 18, 0.5);
            Rasterizer::draw_skeleton(img, arm, pal.accent, pal.ink, 3.2);
        };
        draw_arm(1.0, 0.0);
        draw_arm(-1.0, kPi);

        // Two-bone IK legs stepping along elliptical path
        auto draw_leg = [&](double ph_off) {
            Skeleton2D leg;
            leg.root_x = hip_x;
            leg.root_y = hip_y;
            leg.bones.push_back({"thigh", -1, height * 0.17, 1.4, 0.2, 2.9, 0,0,0,0,0});
            leg.bones.push_back({"shin", 0, height * 0.16, 0.2, -1.8, 1.8, 0,0,0,0,0});
            const double tx = hip_x + std::cos(phase + ph_off) * 20.0;
            const double ty = floor_y - 3.0 - std::max(0.0, std::sin(phase + ph_off)) * 12.0;
            leg.solve_ik_ccd({0, 1}, tx, ty, 20, 0.5);
            Rasterizer::draw_skeleton(img, leg, pal.ink_muted, pal.accent, 3.8);
        };
        draw_leg(0.0);
        draw_leg(kPi);

        Rasterizer::draw_text_5x7(img, 8, 8, "IK LOOP", pal.ink_muted, 1);
        imgs.push_back(std::move(img));
    }
    return make_gif_artifact("IK Character Loop", encode_gif89a(imgs, 5, true, false),
                             width, height, frames, "render_ik_character_loop_gif");
}

cognition::ArtifactIR render_physics_pendulum_gif(int width, int height, int frames) {
    width = std::clamp(width, 64, 640);
    height = std::clamp(height, 64, 480);
    frames = std::clamp(frames, 4, 60);

    const PaletteSpec pal = generate_palette("scientific_blueprint");
    VerletSystem2D sim;
    sim.bounds_w = static_cast<double>(width);
    sim.bounds_h = static_cast<double>(height);
    sim.gravity_y = 620.0;
    sim.damping = 0.998;
    const double cx = width * 0.5;
    const double cy = height * 0.18;
    const int p0 = sim.add_point(cx, cy, true, 4.0);
    const int p1 = sim.add_point(cx + width * 0.24, cy + height * 0.08, false, 6.0);
    const int p2 = sim.add_point(cx + width * 0.34, cy + height * 0.30, false, 9.0);
    sim.add_stick(p0, p1, 1.0);
    sim.add_stick(p1, p2, 1.0);

    std::vector<compute::Vec2> trail;
    std::vector<ImageRGBA> imgs;
    imgs.reserve(static_cast<size_t>(frames));

    for (int f = 0; f < frames; ++f) {
        for (int sub = 0; sub < 3; ++sub) sim.step(1.0 / 60.0, 10);
        trail.push_back({sim.points[static_cast<size_t>(p2)].x, sim.points[static_cast<size_t>(p2)].y});
        if (trail.size() > 18) trail.erase(trail.begin());

        ImageRGBA img(width, height, pal.bg);
        Rasterizer::fill_rounded_rect_aa(img, cx - 22.0, cy - 8.0, 44.0, 10.0, 3.0, pal.border);
        for (size_t i = 1; i < trail.size(); ++i) {
            const double a = static_cast<double>(i) / static_cast<double>(trail.size());
            Rgb tc = pal.accent_2;
            tc.a = static_cast<uint8_t>(a * 170.0);
            Rasterizer::draw_line_aa(img, trail[i - 1].x, trail[i - 1].y, trail[i].x, trail[i].y, 2.0, tc);
        }
        const auto& a = sim.points[static_cast<size_t>(p0)];
        const auto& b = sim.points[static_cast<size_t>(p1)];
        const auto& c = sim.points[static_cast<size_t>(p2)];
        Rasterizer::draw_capsule_aa(img, a.x, a.y, b.x, b.y, 2.2, pal.ink_muted);
        Rasterizer::draw_capsule_aa(img, b.x, b.y, c.x, c.y, 2.2, pal.ink_muted);
        Rasterizer::fill_circle_aa(img, a.x, a.y, 4.5, pal.ink);
        Rasterizer::fill_circle_aa(img, b.x, b.y, 6.5, pal.accent_2);
        Rasterizer::fill_circle_aa(img, c.x, c.y, 9.5, pal.accent);
        Rasterizer::draw_text_5x7(img, 8, 8, "VERLET", pal.ink_muted, 1);
        imgs.push_back(std::move(img));
    }
    return make_gif_artifact("Physics Double Pendulum", encode_gif89a(imgs, 5, true, false),
                             width, height, frames, "render_physics_pendulum_gif");
}

cognition::ArtifactIR render_particle_orbit_gif(int width, int height, int frames) {
    width = std::clamp(width, 64, 640);
    height = std::clamp(height, 64, 480);
    frames = std::clamp(frames, 4, 60);

    const PaletteSpec pal = generate_palette("architectural");
    const double cx = width * 0.5;
    const double cy = height * 0.5;
    std::vector<ImageRGBA> imgs;
    imgs.reserve(static_cast<size_t>(frames));

    for (int f = 0; f < frames; ++f) {
        const double t = static_cast<double>(f) / static_cast<double>(frames);
        const double angle = t * 2.0 * kPi;
        ImageRGBA img(width, height, pal.bg);

        Rasterizer::draw_circle_stroke_aa(img, cx, cy, std::min(width, height) * 0.30, 1.2, pal.border);
        Rasterizer::draw_circle_stroke_aa(img, cx, cy, std::min(width, height) * 0.19, 1.0, pal.border);
        Rasterizer::fill_circle_aa(img, cx, cy, 11.0, pal.accent);

        for (int i = 0; i < 12; ++i) {
            const double off = (static_cast<double>(i) / 12.0) * 2.0 * kPi;
            const double r = (i % 2 == 0) ? (std::min(width, height) * 0.30) : (std::min(width, height) * 0.19);
            const double dir = (i % 2 == 0) ? 1.0 : -1.0;
            const double px = cx + r * std::cos(dir * angle + off);
            const double py = cy + r * std::sin(dir * angle + off);
            Rasterizer::fill_circle_aa(img, px, py, (i % 2 == 0) ? 4.5 : 3.2,
                                       (i % 2 == 0) ? pal.accent_2 : pal.ink);
        }
        Rasterizer::draw_text_5x7(img, 8, 8, "ORBIT", pal.ink_muted, 1);
        imgs.push_back(std::move(img));
    }
    return make_gif_artifact("Particle Orbit", encode_gif89a(imgs, 5, true, false),
                             width, height, frames, "render_particle_orbit_gif");
}

cognition::ArtifactIR render_yaver_mascot_gif(int width, int height, int frames) {
    width = std::clamp(width, 64, 512);
    height = std::clamp(height, 64, 512);
    frames = std::clamp(frames, 4, 48);

    // YAVER signature mascot colors from project contract
    const Rgb bg = hex_to_srgb("#111317");
    const Rgb body_green = hex_to_srgb("#39FF14");
    const Rgb body_shade = hex_to_srgb("#22B80E");
    const Rgb hair_pink = hex_to_srgb("#FF2A9D");
    const Rgb eye_orange = hex_to_srgb("#FF7A00");
    const Rgb eye_core = hex_to_srgb("#FFD8A8");
    const Rgb pupil = hex_to_srgb("#140E0B");
    const Rgb shadow = {0, 0, 0, 110};

    std::vector<ImageRGBA> imgs;
    imgs.reserve(static_cast<size_t>(frames));

    for (int f = 0; f < frames; ++f) {
        const double t = static_cast<double>(f) / static_cast<double>(frames);
        const double ph = t * 2.0 * kPi;
        const double bob = std::sin(ph) * (height * 0.045);
        const double cx = width * 0.5;
        const double cy = height * 0.56 + bob;
        const double unit = std::min(width, height) / 160.0;

        ImageRGBA img(width, height, bg);

        // Ground shadow shrinks as mascot rises
        const double sh_scale = 1.0 - 0.16 * std::sin(ph);
        Rasterizer::fill_rounded_rect_aa(img, cx - 32.0 * unit * sh_scale,
                                         height * 0.84, 64.0 * unit * sh_scale,
                                         10.0 * unit, 5.0 * unit, shadow);

        // Little neon green feet
        const double foot_off = std::sin(ph * 2.0) * 3.0 * unit;
        Rasterizer::fill_circle_aa(img, cx - 16.0 * unit, cy + 34.0 * unit + foot_off, 8.0 * unit, body_shade);
        Rasterizer::fill_circle_aa(img, cx + 16.0 * unit, cy + 34.0 * unit - foot_off, 8.0 * unit, body_shade);

        // Alien body (#39FF14)
        Rasterizer::fill_rounded_rect_aa(img, cx - 34.0 * unit, cy - 30.0 * unit,
                                         68.0 * unit, 64.0 * unit, 28.0 * unit, body_green);
        // Subtle inner rim highlight
        Rasterizer::fill_rounded_rect_aa(img, cx - 26.0 * unit, cy - 22.0 * unit,
                                         20.0 * unit, 10.0 * unit, 5.0 * unit, {145, 255, 130, 120});

        // Punk pink spiky hair (#FF2A9D)
        const double sway = std::sin(ph) * 3.5 * unit;
        const std::vector<compute::Vec2> spike_l = {
            {cx - 24.0 * unit, cy - 22.0 * unit},
            {cx - 32.0 * unit + sway * 0.6, cy - 52.0 * unit},
            {cx - 8.0 * unit, cy - 29.0 * unit},
        };
        const std::vector<compute::Vec2> spike_m = {
            {cx - 12.0 * unit, cy - 28.0 * unit},
            {cx + sway, cy - 64.0 * unit},
            {cx + 12.0 * unit, cy - 28.0 * unit},
        };
        const std::vector<compute::Vec2> spike_r = {
            {cx + 8.0 * unit, cy - 29.0 * unit},
            {cx + 30.0 * unit + sway * 0.7, cy - 54.0 * unit},
            {cx + 24.0 * unit, cy - 22.0 * unit},
        };
        Rasterizer::fill_polygon(img, spike_l, hair_pink);
        Rasterizer::fill_polygon(img, spike_m, hair_pink);
        Rasterizer::fill_polygon(img, spike_r, hair_pink);

        // One glowing orange eye (#FF7A00) with blink near t = 0.75
        const double eye_y = cy - 4.0 * unit;
        const bool blinking = (t > 0.72 && t < 0.84);
        if (blinking) {
            Rasterizer::draw_capsule_aa(img, cx - 16.0 * unit, eye_y,
                                        cx + 16.0 * unit, eye_y, 3.2 * unit, eye_orange);
        } else {
            Rasterizer::fill_circle_aa(img, cx, eye_y, 20.0 * unit, {255, 122, 0, 80});
            Rasterizer::fill_circle_aa(img, cx, eye_y, 16.0 * unit, eye_orange);
            const double look_x = std::cos(ph) * 4.0 * unit;
            const double look_y = std::sin(ph * 2.0) * 1.8 * unit;
            Rasterizer::fill_circle_aa(img, cx + look_x, eye_y + look_y, 7.2 * unit, pupil);
            Rasterizer::fill_circle_aa(img, cx + look_x - 3.0 * unit, eye_y + look_y - 3.0 * unit, 2.5 * unit, eye_core);
        }

        // Small cheeky smirk
        Rasterizer::draw_bezier_aa(img,
                                   cx - 10.0 * unit, cy + 18.0 * unit,
                                   cx - 3.0 * unit, cy + 23.0 * unit,
                                   cx + 4.0 * unit, cy + 23.0 * unit,
                                   cx + 10.0 * unit, cy + 17.0 * unit,
                                   2.4 * unit, pupil, 14);

        Rasterizer::draw_text_5x7(img, std::max(4, width / 2 - 15), 6, "YAVER", hair_pink, 1);
        imgs.push_back(std::move(img));
    }
    return make_gif_artifact("YAVER Mascot Loop", encode_gif89a(imgs, 6, true, false),
                             width, height, frames, "render_yaver_mascot_gif");
}

} // namespace yaver::visual
