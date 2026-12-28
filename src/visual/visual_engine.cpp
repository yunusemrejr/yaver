#include "visual/visual_engine.hpp"

#include "tools/proc_util.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace yaver::visual {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

double clamp01(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}

uint8_t to_u8(double v) noexcept {
    const double c = clamp01(v) * 255.0 + 0.5;
    if (c <= 0.0) return 0;
    if (c >= 255.0) return 255;
    return static_cast<uint8_t>(c);
}

std::string fmt_num(double v, int prec = 2) {
    if (!std::isfinite(v)) return "0";
    if (std::fabs(v) < 1e-12) v = 0.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    std::string s = oss.str();
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    return s;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

uint64_t fnv1a_64(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

double wrap_deg360(double deg) noexcept {
    double d = std::fmod(deg, 360.0);
    if (d < 0.0) d += 360.0;
    return d;
}

struct LinRgb {
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
};

LinRgb oklab_to_linear_rgb(Oklab lab) noexcept {
    const double l_ = lab.L + 0.3963377774 * lab.a + 0.2158037573 * lab.b;
    const double m_ = lab.L - 0.1055613458 * lab.a - 0.0638541728 * lab.b;
    const double s_ = lab.L - 0.0894841775 * lab.a - 1.2914855480 * lab.b;

    const double l = l_ * l_ * l_;
    const double m = m_ * m_ * m_;
    const double s = s_ * s_ * s_;

    return {
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    };
}

bool in_linear_srgb_gamut(const LinRgb& c, double eps = 1e-6) noexcept {
    return c.r >= -eps && c.r <= 1.0 + eps &&
           c.g >= -eps && c.g <= 1.0 + eps &&
           c.b >= -eps && c.b <= 1.0 + eps;
}

cognition::ArtifactIR make_svg_artifact(std::string_view title,
                                        std::string_view svg,
                                        std::string_view kind_tag) {
    cognition::ArtifactIR art;
    art.sha256 = util::sha256_hex(svg);
    art.handle = "art://" + art.sha256.substr(0, 16);
    art.kind = "svg";
    art.title = std::string(title);
    art.mime_type = "image/svg+xml";
    art.text_payload = std::string(svg);
    art.state = cognition::LifecycleState::GENERATED;
    art.valid_from_ts = util::unix_now_sec();
    art.metadata["generator"] = std::string(kind_tag);
    art.verified = (svg.find("<svg") != std::string_view::npos &&
                    svg.find("</svg>") != std::string_view::npos);
    art.verification_report = art.verified ? "svg_well_formed_tags" : "svg_missing_tags";
    return art;
}

std::vector<double> nice_ticks(double v_min, double v_max, int target_count = 6) {
    std::vector<double> ticks;
    if (!std::isfinite(v_min) || !std::isfinite(v_max)) return {0.0};
    if (v_max <= v_min) {
        v_min -= 1.0;
        v_max += 1.0;
    }
    const double raw_range = v_max - v_min;
    const int n = std::max(2, target_count);
    const double rough_step = raw_range / static_cast<double>(n - 1);
    const double mag = std::pow(10.0, std::floor(std::log10(rough_step)));
    const double norm = rough_step / mag;
    double nice_norm = 1.0;
    if (norm < 1.5) nice_norm = 1.0;
    else if (norm < 3.0) nice_norm = 2.0;
    else if (norm < 7.0) nice_norm = 5.0;
    else nice_norm = 10.0;
    const double step = nice_norm * mag;
    const double start = std::ceil(v_min / step - 1e-9) * step;
    for (double t = start; t <= v_max + step * 1e-6; t += step) {
        ticks.push_back(std::fabs(t) < step * 1e-9 ? 0.0 : t);
        if (ticks.size() >= 32) break;
    }
    if (ticks.empty()) {
        ticks.push_back(v_min);
        ticks.push_back(v_max);
    }
    return ticks;
}

std::vector<Rgb> series_palette(const PaletteSpec& p) {
    std::vector<Rgb> cols;
    cols.push_back(p.accent);
    cols.push_back(p.accent_2);
    cols.push_back(p.semantic_ok);
    cols.push_back(p.semantic_warn);
    cols.push_back(p.semantic_err);
    const Oklch base = srgb_to_oklch(p.accent);
    const double base_l = relative_luminance(p.bg) > 0.4 ? 0.50 : 0.72;
    cols.push_back(repair_contrast_oklch(oklch_to_srgb({base_l, 0.14, wrap_deg360(base.h_deg + 145.0)}), p.bg, 3.0));
    cols.push_back(repair_contrast_oklch(oklch_to_srgb({base_l, 0.13, wrap_deg360(base.h_deg + 260.0)}), p.bg, 3.0));
    return cols;
}

std::string svg_attr_color(Rgb c) {
    return srgb_to_hex(c, false);
}

void push_line_node(SceneGraph& sg,
                    double x1, double y1, double x2, double y2,
                    Rgb stroke, double sw, double opacity,
                    int z, const std::string& role,
                    bool is_arrow = false) {
    SceneNode n;
    n.kind = is_arrow ? SceneNodeKind::ARROW : SceneNodeKind::LINE;
    n.x = x1; n.y = y1; n.x2 = x2; n.y2 = y2;
    n.stroke = stroke; n.stroke_width = sw;
    n.has_fill = false; n.has_stroke = true;
    n.opacity = opacity; n.z_index = z;
    n.role = role; n.fixed = true;
    sg.nodes.push_back(std::move(n));
}

void push_text_node(SceneGraph& sg,
                    double x, double y,
                    const std::string& txt,
                    Rgb fill, double font_size,
                    const std::string& anchor,
                    const std::string& weight,
                    const std::string& family,
                    int z, const std::string& role,
                    bool fixed = true) {
    SceneNode n;
    n.kind = SceneNodeKind::TEXT;
    n.x = x; n.y = y;
    n.text = txt;
    n.fill = fill; n.font_size = font_size;
    n.text_anchor = anchor;
    n.font_weight = weight;
    n.font_family = family;
    n.has_fill = true; n.has_stroke = false;
    n.z_index = z; n.role = role; n.fixed = fixed;
    sg.nodes.push_back(std::move(n));
}

} // namespace

// ============================================================================
// 1. Perceptual Color Science
// ============================================================================
double srgb_channel_to_linear(double c) noexcept {
    c = clamp01(c);
    if (c <= 0.04045) return c / 12.92;
    return std::pow((c + 0.055) / 1.055, 2.4);
}

double linear_channel_to_srgb(double c) noexcept {
    c = clamp01(c);
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

Oklab srgb_to_oklab(Rgb c) noexcept {
    const double r = srgb_channel_to_linear(static_cast<double>(c.r) / 255.0);
    const double g = srgb_channel_to_linear(static_cast<double>(c.g) / 255.0);
    const double b = srgb_channel_to_linear(static_cast<double>(c.b) / 255.0);

    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    const double l_ = std::cbrt(l);
    const double m_ = std::cbrt(m);
    const double s_ = std::cbrt(s);

    return {
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    };
}

Rgb oklab_to_srgb(Oklab lab, uint8_t alpha) noexcept {
    const LinRgb lr = oklab_to_linear_rgb(lab);
    return {
        to_u8(linear_channel_to_srgb(lr.r)),
        to_u8(linear_channel_to_srgb(lr.g)),
        to_u8(linear_channel_to_srgb(lr.b)),
        alpha
    };
}

Oklch oklab_to_oklch(Oklab lab) noexcept {
    const double C = std::hypot(lab.a, lab.b);
    double h = 0.0;
    if (C > 1e-10) {
        h = wrap_deg360(std::atan2(lab.b, lab.a) * kRadToDeg);
    }
    return {lab.L, C, h};
}

Oklab oklch_to_oklab(Oklch lch) noexcept {
    const double h = lch.h_deg * kDegToRad;
    return {lch.L, lch.C * std::cos(h), lch.C * std::sin(h)};
}

Oklch srgb_to_oklch(Rgb c) noexcept {
    return oklab_to_oklch(srgb_to_oklab(c));
}

Rgb oklch_to_srgb(Oklch lch, uint8_t alpha) noexcept {
    lch.L = clamp01(lch.L);
    lch.C = std::max(0.0, lch.C);
    lch.h_deg = wrap_deg360(lch.h_deg);

    if (lch.L <= 0.0) return {0, 0, 0, alpha};
    if (lch.L >= 1.0) return {255, 255, 255, alpha};

    LinRgb lr = oklab_to_linear_rgb(oklch_to_oklab(lch));
    if (!in_linear_srgb_gamut(lr)) {
        // Binary search maximum in-gamut chroma while holding L and h_deg fixed.
        double lo = 0.0;
        double hi = lch.C;
        for (int i = 0; i < 20; ++i) {
            const double mid = 0.5 * (lo + hi);
            const LinRgb test = oklab_to_linear_rgb(oklch_to_oklab({lch.L, mid, lch.h_deg}));
            if (in_linear_srgb_gamut(test)) {
                lo = mid;
                lr = test;
            } else {
                hi = mid;
            }
        }
        lr = oklab_to_linear_rgb(oklch_to_oklab({lch.L, lo, lch.h_deg}));
    }
    return {
        to_u8(linear_channel_to_srgb(lr.r)),
        to_u8(linear_channel_to_srgb(lr.g)),
        to_u8(linear_channel_to_srgb(lr.b)),
        alpha
    };
}

std::string srgb_to_hex(Rgb c, bool include_alpha) {
    char buf[16];
    if (include_alpha) {
        std::snprintf(buf, sizeof(buf), "#%02X%02X%02X%02X", c.r, c.g, c.b, c.a);
    } else {
        std::snprintf(buf, sizeof(buf), "#%02X%02X%02X", c.r, c.g, c.b);
    }
    return std::string(buf);
}

static int hex_digit(char ch) noexcept {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
    return -1;
}

bool try_hex_to_srgb(std::string_view hex, Rgb& out) noexcept {
    if (!hex.empty() && hex.front() == '#') hex.remove_prefix(1);
    if (hex.size() == 3) {
        const int r = hex_digit(hex[0]);
        const int g = hex_digit(hex[1]);
        const int b = hex_digit(hex[2]);
        if (r < 0 || g < 0 || b < 0) return false;
        out = {
            static_cast<uint8_t>(r * 17),
            static_cast<uint8_t>(g * 17),
            static_cast<uint8_t>(b * 17),
            255
        };
        return true;
    }
    if (hex.size() == 6 || hex.size() == 8) {
        int vals[4] = {0, 0, 0, 255};
        const size_t pairs = hex.size() / 2;
        for (size_t i = 0; i < pairs; ++i) {
            const int hi = hex_digit(hex[2 * i]);
            const int lo = hex_digit(hex[2 * i + 1]);
            if (hi < 0 || lo < 0) return false;
            vals[i] = (hi << 4) | lo;
        }
        out = {
            static_cast<uint8_t>(vals[0]),
            static_cast<uint8_t>(vals[1]),
            static_cast<uint8_t>(vals[2]),
            static_cast<uint8_t>(vals[3])
        };
        return true;
    }
    return false;
}

Rgb hex_to_srgb(std::string_view hex, Rgb fallback) noexcept {
    Rgb out{};
    return try_hex_to_srgb(hex, out) ? out : fallback;
}

Lab srgb_to_cielab(Rgb c) noexcept {
    const double r = srgb_channel_to_linear(static_cast<double>(c.r) / 255.0);
    const double g = srgb_channel_to_linear(static_cast<double>(c.g) / 255.0);
    const double b = srgb_channel_to_linear(static_cast<double>(c.b) / 255.0);

    // D65 sRGB -> XYZ
    const double x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    const double y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000;
    const double z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    auto f = [](double t) noexcept -> double {
        constexpr double delta = 6.0 / 29.0;
        if (t > delta * delta * delta) return std::cbrt(t);
        return t / (3.0 * delta * delta) + 4.0 / 29.0;
    };
    const double fx = f(x);
    const double fy = f(y);
    const double fz = f(z);
    return {116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)};
}

double ciede2000(Lab c1, Lab c2) noexcept {
    // Sharma, Wu, Dalal (2005) implementation
    const double C1 = std::hypot(c1.a, c1.b);
    const double C2 = std::hypot(c2.a, c2.b);
    const double C_bar = 0.5 * (C1 + C2);
    const double C_bar7 = std::pow(C_bar, 7.0);
    constexpr double k25_7 = 6103515625.0; // 25^7
    const double G = 0.5 * (1.0 - std::sqrt(C_bar7 / (C_bar7 + k25_7)));

    const double a1p = (1.0 + G) * c1.a;
    const double a2p = (1.0 + G) * c2.a;
    const double C1p = std::hypot(a1p, c1.b);
    const double C2p = std::hypot(a2p, c2.b);

    auto hp_deg = [](double ap, double b) noexcept -> double {
        if (std::fabs(ap) < 1e-15 && std::fabs(b) < 1e-15) return 0.0;
        return wrap_deg360(std::atan2(b, ap) * kRadToDeg);
    };
    const double h1p = hp_deg(a1p, c1.b);
    const double h2p = hp_deg(a2p, c2.b);

    const double dLp = c2.L - c1.L;
    const double dCp = C2p - C1p;

    double dhp = 0.0;
    if (C1p * C2p > 1e-15) {
        dhp = h2p - h1p;
        if (dhp > 180.0) dhp -= 360.0;
        else if (dhp < -180.0) dhp += 360.0;
    }
    const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(0.5 * dhp * kDegToRad);

    const double Lp_bar = 0.5 * (c1.L + c2.L);
    const double Cp_bar = 0.5 * (C1p + C2p);

    double hp_bar = h1p + h2p;
    if (C1p * C2p > 1e-15) {
        if (std::fabs(h1p - h2p) <= 180.0) hp_bar = 0.5 * (h1p + h2p);
        else if (h1p + h2p < 360.0) hp_bar = 0.5 * (h1p + h2p + 360.0);
        else hp_bar = 0.5 * (h1p + h2p - 360.0);
    }

    const double T = 1.0
        - 0.17 * std::cos((hp_bar - 30.0) * kDegToRad)
        + 0.24 * std::cos((2.0 * hp_bar) * kDegToRad)
        + 0.32 * std::cos((3.0 * hp_bar + 6.0) * kDegToRad)
        - 0.20 * std::cos((4.0 * hp_bar - 63.0) * kDegToRad);

    const double d_theta = 30.0 * std::exp(-std::pow((hp_bar - 275.0) / 25.0, 2.0));
    const double Cp_bar7 = std::pow(Cp_bar, 7.0);
    const double R_C = 2.0 * std::sqrt(Cp_bar7 / (Cp_bar7 + k25_7));
    const double lm50_sq = (Lp_bar - 50.0) * (Lp_bar - 50.0);
    const double S_L = 1.0 + (0.015 * lm50_sq) / std::sqrt(20.0 + lm50_sq);
    const double S_C = 1.0 + 0.045 * Cp_bar;
    const double S_H = 1.0 + 0.015 * Cp_bar * T;
    const double R_T = -std::sin(2.0 * d_theta * kDegToRad) * R_C;

    const double l_term = dLp / S_L;
    const double c_term = dCp / S_C;
    const double h_term = dHp / S_H;
    return std::sqrt(std::max(0.0, l_term * l_term + c_term * c_term + h_term * h_term + R_T * c_term * h_term));
}

double relative_luminance(Rgb c) noexcept {
    const double r = srgb_channel_to_linear(static_cast<double>(c.r) / 255.0);
    const double g = srgb_channel_to_linear(static_cast<double>(c.g) / 255.0);
    const double b = srgb_channel_to_linear(static_cast<double>(c.b) / 255.0);
    return 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
}

double wcag_contrast_ratio(Rgb fg, Rgb bg) noexcept {
    const double l1 = relative_luminance(fg);
    const double l2 = relative_luminance(bg);
    const double hi = std::max(l1, l2);
    const double lo = std::min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
}

double apca_contrast_lc(Rgb fg, Rgb bg) noexcept {
    // APCA-W3 0.0.98G-4g constants
    constexpr double mainTRC = 2.4;
    constexpr double sRco = 0.2126729;
    constexpr double sGco = 0.7151522;
    constexpr double sBco = 0.0721750;
    constexpr double normBG = 0.56;
    constexpr double normTXT = 0.57;
    constexpr double revTXT = 0.62;
    constexpr double revBG = 0.65;
    constexpr double blkThrs = 0.022;
    constexpr double blkClmp = 1.414;
    constexpr double scaleBoW = 1.14;
    constexpr double scaleWoB = 1.14;
    constexpr double loBoWoffset = 0.027;
    constexpr double loWoBoffset = 0.027;
    constexpr double loClip = 0.1;
    constexpr double deltaYmin = 0.0005;

    auto lum_apca = [](Rgb c) noexcept -> double {
        double y = sRco * std::pow(static_cast<double>(c.r) / 255.0, mainTRC)
                 + sGco * std::pow(static_cast<double>(c.g) / 255.0, mainTRC)
                 + sBco * std::pow(static_cast<double>(c.b) / 255.0, mainTRC);
        if (y < blkThrs) y += std::pow(blkThrs - y, blkClmp);
        return y;
    };

    const double txtY = lum_apca(fg);
    const double bgY = lum_apca(bg);
    if (std::fabs(bgY - txtY) < deltaYmin) return 0.0;

    if (bgY > txtY) {
        const double sapc = (std::pow(bgY, normBG) - std::pow(txtY, normTXT)) * scaleBoW;
        return (sapc < loClip ? 0.0 : sapc - loBoWoffset) * 100.0;
    }
    const double sapc = (std::pow(bgY, revBG) - std::pow(txtY, revTXT)) * scaleWoB;
    return (sapc > -loClip ? 0.0 : sapc + loWoBoffset) * 100.0;
}

Rgb repair_contrast_oklch(Rgb fg, Rgb bg, double min_wcag_ratio) noexcept {
    if (wcag_contrast_ratio(fg, bg) >= min_wcag_ratio) return fg;
    const Oklch base = srgb_to_oklch(fg);

    auto search_dir = [&](bool go_darker, bool& ok_out, Rgb& candidate_out) noexcept {
        double lo = go_darker ? 0.0 : base.L;
        double hi = go_darker ? base.L : 1.0;
        const Rgb extreme = oklch_to_srgb({go_darker ? 0.0 : 1.0, base.C, base.h_deg}, fg.a);
        if (wcag_contrast_ratio(extreme, bg) < min_wcag_ratio) {
            ok_out = false;
            candidate_out = extreme;
            return std::fabs((go_darker ? 0.0 : 1.0) - base.L);
        }
        Rgb best = extreme;
        double best_l = go_darker ? 0.0 : 1.0;
        for (int i = 0; i < 24; ++i) {
            const double mid = 0.5 * (lo + hi);
            const Rgb c = oklch_to_srgb({mid, base.C, base.h_deg}, fg.a);
            if (wcag_contrast_ratio(c, bg) >= min_wcag_ratio) {
                best = c;
                best_l = mid;
                if (go_darker) lo = mid;
                else hi = mid;
            } else {
                if (go_darker) hi = mid;
                else lo = mid;
            }
        }
        ok_out = true;
        candidate_out = best;
        return std::fabs(best_l - base.L);
    };

    bool ok_dark = false, ok_light = false;
    Rgb c_dark{}, c_light{};
    const double d_dark = search_dir(true, ok_dark, c_dark);
    const double d_light = search_dir(false, ok_light, c_light);

    if (ok_dark && ok_light) return d_dark <= d_light ? c_dark : c_light;
    if (ok_dark) return c_dark;
    if (ok_light) return c_light;

    const Rgb black{0, 0, 0, fg.a};
    const Rgb white{255, 255, 255, fg.a};
    return wcag_contrast_ratio(black, bg) >= wcag_contrast_ratio(white, bg) ? black : white;
}

// ============================================================================
// 2. Deliberate Palette & Typography Engine
// ============================================================================
static PaletteSpec enforce_palette_contrast(PaletteSpec p) noexcept {
    // Guarantee WCAG AA (>= 4.5:1) against both bg and surface for all foreground/text roles.
    p.ink = repair_contrast_oklch(p.ink, p.bg, 7.0);
    p.ink = repair_contrast_oklch(p.ink, p.surface, 7.0);

    p.ink_muted = repair_contrast_oklch(p.ink_muted, p.bg, 4.6);
    p.ink_muted = repair_contrast_oklch(p.ink_muted, p.surface, 4.6);

    p.accent = repair_contrast_oklch(p.accent, p.bg, 4.5);
    p.accent = repair_contrast_oklch(p.accent, p.surface, 4.5);

    p.accent_2 = repair_contrast_oklch(p.accent_2, p.bg, 4.5);
    p.accent_2 = repair_contrast_oklch(p.accent_2, p.surface, 4.5);

    p.semantic_ok = repair_contrast_oklch(p.semantic_ok, p.bg, 4.5);
    p.semantic_ok = repair_contrast_oklch(p.semantic_ok, p.surface, 4.5);

    p.semantic_warn = repair_contrast_oklch(p.semantic_warn, p.bg, 4.5);
    p.semantic_warn = repair_contrast_oklch(p.semantic_warn, p.surface, 4.5);

    p.semantic_err = repair_contrast_oklch(p.semantic_err, p.bg, 4.5);
    p.semantic_err = repair_contrast_oklch(p.semantic_err, p.surface, 4.5);
    return p;
}

PaletteSpec generate_palette(std::string_view subject_or_harmony, bool dark_mode) {
    const std::string key = to_lower_ascii(subject_or_harmony);
    PaletteSpec p;
    p.name = std::string(subject_or_harmony.empty() ? "editorial_light" : subject_or_harmony);

    if (key == "editorial_light" || (key.empty() && !dark_mode)) {
        p.bg = hex_to_srgb("#FAF8F4");
        p.surface = hex_to_srgb("#F1EDE4");
        p.ink = hex_to_srgb("#1F2328");
        p.ink_muted = hex_to_srgb("#596069");
        p.accent = hex_to_srgb("#B03A2E");
        p.accent_2 = hex_to_srgb("#1F5A6E");
        p.border = hex_to_srgb("#D6CFC2");
        p.semantic_ok = hex_to_srgb("#216E39");
        p.semantic_warn = hex_to_srgb("#9A5B00");
        p.semantic_err = hex_to_srgb("#A4262C");
        if (dark_mode) {
            p.bg = hex_to_srgb("#181A1D");
            p.surface = hex_to_srgb("#22262B");
            p.ink = hex_to_srgb("#ECE8DF");
            p.ink_muted = hex_to_srgb("#A8B0B8");
            p.border = hex_to_srgb("#373D45");
        }
        return enforce_palette_contrast(p);
    }

    if (key == "scientific_blueprint") {
        p.bg = dark_mode ? hex_to_srgb("#0E1A2B") : hex_to_srgb("#F6F8FA");
        p.surface = dark_mode ? hex_to_srgb("#15263D") : hex_to_srgb("#EBF0F5");
        p.ink = dark_mode ? hex_to_srgb("#E6EEF7") : hex_to_srgb("#132238");
        p.ink_muted = dark_mode ? hex_to_srgb("#9EB3C8") : hex_to_srgb("#4A6078");
        p.accent = dark_mode ? hex_to_srgb("#6BB0FF") : hex_to_srgb("#0B4F8A");
        p.accent_2 = dark_mode ? hex_to_srgb("#F2A65A") : hex_to_srgb("#B85000");
        p.border = dark_mode ? hex_to_srgb("#2B4362") : hex_to_srgb("#C9D5E2");
        p.semantic_ok = hex_to_srgb("#1D7044");
        p.semantic_warn = hex_to_srgb("#9E5E00");
        p.semantic_err = hex_to_srgb("#B42318");
        return enforce_palette_contrast(p);
    }

    if (key == "botanical") {
        p.bg = dark_mode ? hex_to_srgb("#141B16") : hex_to_srgb("#F7F9F4");
        p.surface = dark_mode ? hex_to_srgb("#1D2720") : hex_to_srgb("#EBF0E6");
        p.ink = dark_mode ? hex_to_srgb("#E6ECE2") : hex_to_srgb("#1E2A22");
        p.ink_muted = dark_mode ? hex_to_srgb("#9FAEA2") : hex_to_srgb("#4E5F52");
        p.accent = hex_to_srgb("#2D6A4F");
        p.accent_2 = hex_to_srgb("#9C4A2D");
        p.border = dark_mode ? hex_to_srgb("#334438") : hex_to_srgb("#CBD5C4");
        p.semantic_ok = hex_to_srgb("#1B6B45");
        p.semantic_warn = hex_to_srgb("#8C5A00");
        p.semantic_err = hex_to_srgb("#9E2A2B");
        return enforce_palette_contrast(p);
    }

    if (key == "architectural") {
        p.bg = dark_mode ? hex_to_srgb("#1A1918") : hex_to_srgb("#F5F4F1");
        p.surface = dark_mode ? hex_to_srgb("#252321") : hex_to_srgb("#EAE7E1");
        p.ink = dark_mode ? hex_to_srgb("#EFEDE8") : hex_to_srgb("#1E1D1B");
        p.ink_muted = dark_mode ? hex_to_srgb("#ABA69E") : hex_to_srgb("#57534E");
        p.accent = hex_to_srgb("#2E4A62");
        p.accent_2 = hex_to_srgb("#A65E2E");
        p.border = dark_mode ? hex_to_srgb("#3E3B37") : hex_to_srgb("#CFCCC5");
        p.semantic_ok = hex_to_srgb("#2A6F4E");
        p.semantic_warn = hex_to_srgb("#915C08");
        p.semantic_err = hex_to_srgb("#9A2B2B");
        return enforce_palette_contrast(p);
    }

    if (key == "high_contrast_dark") {
        p.bg = hex_to_srgb("#0D0F12");
        p.surface = hex_to_srgb("#171B20");
        p.ink = hex_to_srgb("#F7F8FA");
        p.ink_muted = hex_to_srgb("#C2C8D0");
        p.accent = hex_to_srgb("#FFB703");
        p.accent_2 = hex_to_srgb("#4CC9F0");
        p.border = hex_to_srgb("#3A424D");
        p.semantic_ok = hex_to_srgb("#52E08A");
        p.semantic_warn = hex_to_srgb("#FFD166");
        p.semantic_err = hex_to_srgb("#FF6B6B");
        return enforce_palette_contrast(p);
    }

    // Algorithmic OKLCH harmony derivation (avoids purple-blue default slop).
    const uint64_t seed = fnv1a_64(key);
    // Map hash into curated editorial hues avoiding oversaturated indigo/violet defaults.
    double h1 = std::fmod(static_cast<double>(seed % 360ULL), 360.0);
    if (key == "complementary") h1 = 215.0;
    else if (key == "split_complementary") h1 = 152.0;
    else if (key == "analogous") h1 = 38.0;
    else if (key == "triadic") h1 = 18.0;
    else if (h1 > 250.0 && h1 < 305.0) h1 = wrap_deg360(h1 + 85.0);

    double h2 = wrap_deg360(h1 + 180.0);
    if (key == "split_complementary") h2 = wrap_deg360(h1 + 150.0);
    else if (key == "analogous") h2 = wrap_deg360(h1 + 32.0);
    else if (key == "triadic") h2 = wrap_deg360(h1 + 120.0);

    if (dark_mode) {
        p.bg = oklch_to_srgb({0.17, 0.012, h1});
        p.surface = oklch_to_srgb({0.22, 0.016, h1});
        p.ink = oklch_to_srgb({0.93, 0.008, h1});
        p.ink_muted = oklch_to_srgb({0.74, 0.014, h1});
        p.border = oklch_to_srgb({0.33, 0.018, h1});
        p.accent = oklch_to_srgb({0.74, 0.125, h1});
        p.accent_2 = oklch_to_srgb({0.72, 0.115, h2});
    } else {
        p.bg = oklch_to_srgb({0.975, 0.008, h1});
        p.surface = oklch_to_srgb({0.935, 0.012, h1});
        p.ink = oklch_to_srgb({0.20, 0.015, h1});
        p.ink_muted = oklch_to_srgb({0.44, 0.018, h1});
        p.border = oklch_to_srgb({0.84, 0.016, h1});
        p.accent = oklch_to_srgb({0.46, 0.13, h1});
        p.accent_2 = oklch_to_srgb({0.46, 0.12, h2});
    }
    p.semantic_ok = oklch_to_srgb({dark_mode ? 0.74 : 0.45, 0.12, 148.0});
    p.semantic_warn = oklch_to_srgb({dark_mode ? 0.80 : 0.50, 0.12, 68.0});
    p.semantic_err = oklch_to_srgb({dark_mode ? 0.72 : 0.46, 0.14, 24.0});
    return enforce_palette_contrast(p);
}

TypographyScale make_typography_scale(FontStack stack, ScaleRatio ratio, double base_px) {
    TypographyScale t;
    t.base_px = (std::isfinite(base_px) && base_px > 6.0) ? base_px : 16.0;
    switch (ratio) {
        case ScaleRatio::MINOR_THIRD:    t.ratio = 1.2; break;
        case ScaleRatio::PERFECT_FOURTH: t.ratio = 1.333; break;
        case ScaleRatio::GOLDEN:         t.ratio = 1.618; break;
    }
    t.xs = t.base_px / (t.ratio * t.ratio);
    t.sm = t.base_px / t.ratio;
    t.base = t.base_px;
    t.lg = t.base_px * t.ratio;
    t.xl = t.lg * t.ratio;
    t.xxl = t.xl * t.ratio;
    t.display = t.xxl * t.ratio;

    t.mono_family = "'JetBrains Mono', 'IBM Plex Mono', 'SFMono-Regular', Menlo, Consolas, monospace";
    switch (stack) {
        case FontStack::EDITORIAL:
            t.font_family = "Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Times New Roman', serif";
            break;
        case FontStack::TECHNICAL:
            t.font_family = "'IBM Plex Sans', 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
            break;
        case FontStack::GEOMETRIC:
            t.font_family = "'Avenir Next', 'Futura', 'Helvetica Neue', Arial, sans-serif";
            break;
        case FontStack::MONOSPACE_CODE:
            t.font_family = t.mono_family;
            break;
    }
    return t;
}

// ============================================================================
// 3. Lightweight RGBA8 Image Buffer
// ============================================================================
ImageRGBA::ImageRGBA(int w, int h, Rgb fill) : width(w), height(h) {
    if (w > 0 && h > 0) {
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        pixels.resize(n * 4u);
        for (size_t i = 0; i < n; ++i) {
            pixels[i * 4u + 0] = fill.r;
            pixels[i * 4u + 1] = fill.g;
            pixels[i * 4u + 2] = fill.b;
            pixels[i * 4u + 3] = fill.a;
        }
    }
}

void ImageRGBA::set_pixel(int x, int y, Rgb c) noexcept {
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
    if (idx + 3 >= pixels.size()) return;
    pixels[idx + 0] = c.r;
    pixels[idx + 1] = c.g;
    pixels[idx + 2] = c.b;
    pixels[idx + 3] = c.a;
}

Rgb ImageRGBA::get_pixel(int x, int y) const noexcept {
    if (x < 0 || y < 0 || x >= width || y >= height) return {};
    const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
    if (idx + 3 >= pixels.size()) return {};
    return {pixels[idx + 0], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]};
}

// ============================================================================
// 4. Scene Graph, Layout Optimizer, Composition Scorer & SVG Renderer
// ============================================================================
BBox2D node_bbox(const SceneNode& n) noexcept {
    switch (n.kind) {
        case SceneNodeKind::RECT:
        case SceneNodeKind::GROUP:
            return {n.x, n.y, n.x + std::max(0.0, n.w), n.y + std::max(0.0, n.h)};
        case SceneNodeKind::CIRCLE:
            return {n.x - n.r, n.y - n.r, n.x + n.r, n.y + n.r};
        case SceneNodeKind::ELLIPSE:
            return {n.x - n.rx, n.y - n.ry, n.x + n.rx, n.y + n.ry};
        case SceneNodeKind::LINE:
        case SceneNodeKind::ARROW:
            return {std::min(n.x, n.x2), std::min(n.y, n.y2),
                    std::max(n.x, n.x2), std::max(n.y, n.y2)};
        case SceneNodeKind::POLYLINE:
        case SceneNodeKind::POLYGON: {
            if (n.points.empty()) return {n.x, n.y, n.x, n.y};
            double minx = n.points[0].x, maxx = n.points[0].x;
            double miny = n.points[0].y, maxy = n.points[0].y;
            for (const auto& pt : n.points) {
                minx = std::min(minx, pt.x); maxx = std::max(maxx, pt.x);
                miny = std::min(miny, pt.y); maxy = std::max(maxy, pt.y);
            }
            return {minx, miny, maxx, maxy};
        }
        case SceneNodeKind::TEXT: {
            const double est_w = (n.w > 0.0) ? n.w : (static_cast<double>(n.text.size()) * n.font_size * 0.58);
            const double est_h = (n.h > 0.0) ? n.h : (n.font_size * 1.25);
            double x0 = n.x;
            if (n.text_anchor == "middle") x0 = n.x - 0.5 * est_w;
            else if (n.text_anchor == "end") x0 = n.x - est_w;
            return {x0, n.y - est_h * 0.85, x0 + est_w, n.y + est_h * 0.25};
        }
        case SceneNodeKind::PATH:
            return {n.x, n.y, n.x + std::max(0.0, n.w), n.y + std::max(0.0, n.h)};
    }
    return {n.x, n.y, n.x, n.y};
}

int optimize_layout_no_overlap(SceneGraph& scene, int max_iters) {
    const double pad = 6.0;
    std::vector<size_t> movable;
    movable.reserve(scene.nodes.size());
    for (size_t i = 0; i < scene.nodes.size(); ++i) {
        const auto& nd = scene.nodes[i];
        if (!nd.fixed && nd.role != "bg" &&
            (nd.kind == SceneNodeKind::RECT || nd.kind == SceneNodeKind::CIRCLE ||
             nd.kind == SceneNodeKind::ELLIPSE || nd.kind == SceneNodeKind::TEXT ||
             nd.kind == SceneNodeKind::GROUP)) {
            movable.push_back(i);
        }
    }

    auto clamp_to_canvas = [&](SceneNode& nd) {
        const BBox2D b = node_bbox(nd);
        double dx = 0.0, dy = 0.0;
        const double m = scene.margin;
        if (b.min_x < m) dx += (m - b.min_x);
        if (b.max_x > scene.width - m) dx -= (b.max_x - (scene.width - m));
        if (b.min_y < m) dy += (m - b.min_y);
        if (b.max_y > scene.height - m) dy -= (b.max_y - (scene.height - m));
        nd.x += dx;
        nd.y += dy;
    };

    for (int iter = 0; iter < std::max(1, max_iters); ++iter) {
        std::vector<compute::Vec2> disp(movable.size(), {0.0, 0.0});
        bool any_overlap = false;

        for (size_t i = 0; i < movable.size(); ++i) {
            const BBox2D bi = node_bbox(scene.nodes[movable[i]]);
            for (size_t j = i + 1; j < movable.size(); ++j) {
                const BBox2D bj = node_bbox(scene.nodes[movable[j]]);
                if (!bi.overlaps(bj, pad)) continue;
                any_overlap = true;

                const double ox = std::min(bi.max_x + pad, bj.max_x + pad) - std::max(bi.min_x, bj.min_x);
                const double oy = std::min(bi.max_y + pad, bj.max_y + pad) - std::max(bi.min_y, bj.min_y);
                double dx = bj.cx() - bi.cx();
                double dy = bj.cy() - bi.cy();
                if (std::fabs(dx) < 1e-6 && std::fabs(dy) < 1e-6) {
                    // Deterministic tie-break so stacked nodes always separate cleanly.
                    dx = 0.5 * ((static_cast<int>(i + j) % 2 == 0) ? 1.0 : -1.0);
                    dy = 1.0;
                }
                // Separate along minimum-penetration axis for crisp layout stability.
                if (ox < oy) {
                    const double push = 0.55 * ox * (dx >= 0.0 ? 1.0 : -1.0);
                    disp[i].x -= push;
                    disp[j].x += push;
                } else {
                    const double push = 0.55 * oy * (dy >= 0.0 ? 1.0 : -1.0);
                    disp[i].y -= push;
                    disp[j].y += push;
                }
            }
        }

        if (!any_overlap) break;
        for (size_t i = 0; i < movable.size(); ++i) {
            auto& nd = scene.nodes[movable[i]];
            nd.x += disp[i].x;
            nd.y += disp[i].y;
            clamp_to_canvas(nd);
        }
    }

    // Subtle 2px grid snap if it does not introduce overlaps.
    for (size_t idx : movable) {
        auto& nd = scene.nodes[idx];
        const double ox = nd.x, oy = nd.y;
        nd.x = std::round(nd.x * 0.5) * 2.0;
        nd.y = std::round(nd.y * 0.5) * 2.0;
        clamp_to_canvas(nd);
        const BBox2D bn = node_bbox(nd);
        bool caused_hit = false;
        for (size_t jdx : movable) {
            if (jdx == idx) continue;
            if (bn.overlaps(node_bbox(scene.nodes[jdx]), 1.0)) {
                caused_hit = true;
                break;
            }
        }
        if (caused_hit) {
            nd.x = ox;
            nd.y = oy;
        }
    }

    int remaining = 0;
    for (size_t i = 0; i < movable.size(); ++i) {
        const BBox2D bi = node_bbox(scene.nodes[movable[i]]);
        for (size_t j = i + 1; j < movable.size(); ++j) {
            if (bi.overlaps(node_bbox(scene.nodes[movable[j]]), 0.5)) ++remaining;
        }
    }
    return remaining;
}

CompositionScore score_composition(const SceneGraph& scene, const PaletteSpec& palette) {
    CompositionScore s;
    int text_checked = 0;
    int text_passed = 0;
    double max_font = 0.0;
    double min_font = 1e9;
    std::vector<BBox2D> boxes;
    std::vector<double> left_edges;
    double covered_area = 0.0;

    for (const auto& nd : scene.nodes) {
        if (nd.role == "bg") continue;
        if (nd.kind == SceneNodeKind::TEXT && nd.has_fill) {
            ++text_checked;
            if (wcag_contrast_ratio(nd.fill, scene.background) >= 4.5 ||
                wcag_contrast_ratio(nd.fill, palette.surface) >= 4.5) {
                ++text_passed;
            }
            max_font = std::max(max_font, nd.font_size);
            min_font = std::min(min_font, nd.font_size);
        }
        if (nd.kind == SceneNodeKind::RECT || nd.kind == SceneNodeKind::CIRCLE ||
            nd.kind == SceneNodeKind::TEXT) {
            const BBox2D b = node_bbox(nd);
            boxes.push_back(b);
            left_edges.push_back(b.min_x);
            covered_area += std::max(0.0, b.width()) * std::max(0.0, b.height());
        }
    }

    s.wcag_pass_rate = text_checked > 0
        ? static_cast<double>(text_passed) / static_cast<double>(text_checked)
        : (wcag_contrast_ratio(palette.ink, palette.bg) >= 4.5 ? 1.0 : 0.0);

    int overlaps = 0;
    int pairs = 0;
    for (size_t i = 0; i < boxes.size(); ++i) {
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            ++pairs;
            if (boxes[i].overlaps(boxes[j], -1.0)) ++overlaps;
        }
    }
    s.overlap_penalty = pairs > 0 ? clamp01(static_cast<double>(overlaps) / static_cast<double>(pairs) * 4.0) : 0.0;

    if (left_edges.size() >= 2) {
        int aligned = 0;
        for (size_t i = 0; i < left_edges.size(); ++i) {
            bool shares = false;
            for (size_t j = 0; j < left_edges.size(); ++j) {
                if (i != j && std::fabs(left_edges[i] - left_edges[j]) <= 4.0) {
                    shares = true;
                    break;
                }
            }
            if (shares) ++aligned;
        }
        s.alignment_score = static_cast<double>(aligned) / static_cast<double>(left_edges.size());
    }

    const double canvas_area = std::max(1.0, scene.width * scene.height);
    const double fill_ratio = clamp01(covered_area / canvas_area);
    // Ideal editorial coverage is roughly 20%-58%.
    if (fill_ratio >= 0.20 && fill_ratio <= 0.58) {
        s.whitespace_balance = 1.0;
    } else if (fill_ratio < 0.20) {
        s.whitespace_balance = clamp01(fill_ratio / 0.20);
    } else {
        s.whitespace_balance = clamp01(1.0 - (fill_ratio - 0.58) / 0.42);
    }

    if (text_checked >= 2 && min_font > 0.0) {
        const double ratio = max_font / min_font;
        s.hierarchy_clarity = clamp01((ratio - 1.0) / 0.8);
    } else {
        s.hierarchy_clarity = text_checked == 1 ? 0.75 : 0.6;
    }

    s.overall = clamp01(
        0.30 * s.wcag_pass_rate +
        0.25 * (1.0 - s.overlap_penalty) +
        0.15 * s.alignment_score +
        0.15 * s.whitespace_balance +
        0.15 * s.hierarchy_clarity
    );
    return s;
}

std::string xml_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    for (char c : sv) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

std::string render_scene_svg(const SceneGraph& scene) {
    std::vector<const SceneNode*> sorted;
    sorted.reserve(scene.nodes.size());
    bool has_arrow = false;
    for (const auto& nd : scene.nodes) {
        sorted.push_back(&nd);
        if (nd.kind == SceneNodeKind::ARROW) has_arrow = true;
    }
    std::stable_sort(sorted.begin(), sorted.end(), [](const SceneNode* a, const SceneNode* b) {
        return a->z_index < b->z_index;
    });

    std::ostringstream out;
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 "
        << fmt_num(scene.width, 1) << " " << fmt_num(scene.height, 1)
        << "\" width=\"" << fmt_num(scene.width, 0)
        << "\" height=\"" << fmt_num(scene.height, 0) << "\">\n";
    if (!scene.title.empty()) {
        out << "  <title>" << xml_escape(scene.title) << "</title>\n";
    }
    if (!scene.description.empty()) {
        out << "  <desc>" << xml_escape(scene.description) << "</desc>\n";
    }
    if (has_arrow) {
        out << "  <defs>\n"
            << "    <marker id=\"yaver-arrow\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" "
            << "markerWidth=\"6.5\" markerHeight=\"6.5\" orient=\"auto-start-reverse\">\n"
            << "      <path d=\"M 0 1.2 L 9 5 L 0 8.8 z\" fill=\"context-stroke\"/>\n"
            << "    </marker>\n"
            << "  </defs>\n";
    }
    out << "  <rect x=\"0\" y=\"0\" width=\"" << fmt_num(scene.width, 1)
        << "\" height=\"" << fmt_num(scene.height, 1)
        << "\" fill=\"" << svg_attr_color(scene.background) << "\"/>\n";

    auto style_attrs = [&](const SceneNode& nd) {
        if (!nd.id.empty()) out << " id=\"" << xml_escape(nd.id) << "\"";
        out << " fill=\"" << (nd.has_fill ? svg_attr_color(nd.fill) : "none") << "\"";
        if (nd.has_stroke) {
            out << " stroke=\"" << svg_attr_color(nd.stroke) << "\""
                << " stroke-width=\"" << fmt_num(nd.stroke_width, 2) << "\"";
        }
        if (nd.opacity < 0.999) {
            out << " opacity=\"" << fmt_num(clamp01(nd.opacity), 3) << "\"";
        }
    };

    for (const SceneNode* ptr : sorted) {
        const SceneNode& nd = *ptr;
        switch (nd.kind) {
            case SceneNodeKind::GROUP:
                continue;
            case SceneNodeKind::RECT:
                out << "  <rect x=\"" << fmt_num(nd.x, 2) << "\" y=\"" << fmt_num(nd.y, 2)
                    << "\" width=\"" << fmt_num(std::max(0.0, nd.w), 2)
                    << "\" height=\"" << fmt_num(std::max(0.0, nd.h), 2) << "\"";
                if (nd.rx > 0.0) out << " rx=\"" << fmt_num(nd.rx, 2) << "\"";
                style_attrs(nd);
                out << "/>\n";
                break;
            case SceneNodeKind::CIRCLE:
                out << "  <circle cx=\"" << fmt_num(nd.x, 2) << "\" cy=\"" << fmt_num(nd.y, 2)
                    << "\" r=\"" << fmt_num(std::max(0.0, nd.r), 2) << "\"";
                style_attrs(nd);
                out << "/>\n";
                break;
            case SceneNodeKind::ELLIPSE:
                out << "  <ellipse cx=\"" << fmt_num(nd.x, 2) << "\" cy=\"" << fmt_num(nd.y, 2)
                    << "\" rx=\"" << fmt_num(std::max(0.0, nd.rx), 2)
                    << "\" ry=\"" << fmt_num(std::max(0.0, nd.ry), 2) << "\"";
                style_attrs(nd);
                out << "/>\n";
                break;
            case SceneNodeKind::LINE:
            case SceneNodeKind::ARROW:
                out << "  <line x1=\"" << fmt_num(nd.x, 2) << "\" y1=\"" << fmt_num(nd.y, 2)
                    << "\" x2=\"" << fmt_num(nd.x2, 2) << "\" y2=\"" << fmt_num(nd.y2, 2) << "\"";
                style_attrs(nd);
                out << " stroke-linecap=\"round\"";
                if (nd.kind == SceneNodeKind::ARROW) {
                    out << " marker-end=\"url(#yaver-arrow)\"";
                }
                out << "/>\n";
                break;
            case SceneNodeKind::POLYLINE:
            case SceneNodeKind::POLYGON: {
                if (nd.points.empty()) break;
                const char* tag = (nd.kind == SceneNodeKind::POLYLINE) ? "polyline" : "polygon";
                out << "  <" << tag << " points=\"";
                for (size_t i = 0; i < nd.points.size(); ++i) {
                    if (i > 0) out << ' ';
                    out << fmt_num(nd.points[i].x, 2) << ',' << fmt_num(nd.points[i].y, 2);
                }
                out << "\"";
                style_attrs(nd);
                out << " stroke-linejoin=\"round\" stroke-linecap=\"round\"/>\n";
                break;
            }
            case SceneNodeKind::PATH:
                if (nd.path_d.empty()) break;
                out << "  <path d=\"" << xml_escape(nd.path_d) << "\"";
                style_attrs(nd);
                out << " stroke-linejoin=\"round\" stroke-linecap=\"round\"/>\n";
                break;
            case SceneNodeKind::TEXT:
                out << "  <text x=\"" << fmt_num(nd.x, 2) << "\" y=\"" << fmt_num(nd.y, 2) << "\""
                    << " font-size=\"" << fmt_num(nd.font_size, 1) << "\""
                    << " font-weight=\"" << xml_escape(nd.font_weight) << "\""
                    << " text-anchor=\"" << xml_escape(nd.text_anchor) << "\"";
                if (!nd.font_family.empty()) {
                    out << " font-family=\"" << xml_escape(nd.font_family) << "\"";
                }
                style_attrs(nd);
                out << ">" << xml_escape(nd.text) << "</text>\n";
                break;
        }
    }
    out << "</svg>\n";
    return out.str();
}

// ============================================================================
// 5. Mathematical & Scientific SVG Plotter + DAG Diagrammer
// ============================================================================
PlotResult plot_functions_svg(const PlotSpec& spec) {
    PlotResult res;
    if (spec.x_max <= spec.x_min || !std::isfinite(spec.x_min) || !std::isfinite(spec.x_max)) {
        res.error = "invalid x domain";
        return res;
    }
    if (spec.series.empty()) {
        res.error = "no plot series provided";
        return res;
    }

    const int n_samples = std::clamp(spec.samples, 16, 2000);
    struct SampledSeries {
        std::string name;
        std::vector<double> xs;
        std::vector<double> ys;
        Rgb color{};
        bool mark_extrema = true;
        double stroke_width = 2.2;
    };

    const auto cols = series_palette(spec.palette);
    std::vector<SampledSeries> sampled;
    double y_lo = std::numeric_limits<double>::infinity();
    double y_hi = -std::numeric_limits<double>::infinity();

    for (size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        SampledSeries ss;
        ss.name = s.name.empty() ? (s.expr.empty() ? ("series_" + std::to_string(si + 1)) : s.expr) : s.name;
        ss.color = s.has_custom_color ? s.color : cols[si % cols.size()];
        ss.mark_extrema = s.mark_extrema;
        ss.stroke_width = s.stroke_width;

        if (!s.xs.empty() && s.xs.size() == s.ys.size()) {
            ss.xs = s.xs;
            ss.ys = s.ys;
        } else if (!s.expr.empty()) {
            std::string perr;
            const auto ast = compute::parse_expr(s.expr, &perr);
            if (!ast) {
                res.error = "failed to parse expr '" + s.expr + "': " + perr;
                return res;
            }
            ss.xs.reserve(static_cast<size_t>(n_samples));
            ss.ys.reserve(static_cast<size_t>(n_samples));
            std::unordered_map<std::string, double> env;
            for (int i = 0; i < n_samples; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(n_samples - 1);
                const double x = spec.x_min + t * (spec.x_max - spec.x_min);
                env["x"] = x;
                std::string eerr;
                const double y = compute::eval(ast, env, &eerr);
                ss.xs.push_back(x);
                ss.ys.push_back((eerr.empty() && std::isfinite(y) && std::fabs(y) < 1e9)
                                ? y
                                : std::numeric_limits<double>::quiet_NaN());
            }
        }
        for (double y : ss.ys) {
            if (std::isfinite(y)) {
                y_lo = std::min(y_lo, y);
                y_hi = std::max(y_hi, y);
            }
        }
        sampled.push_back(std::move(ss));
    }

    double y_min = spec.y_min;
    double y_max = spec.y_max;
    if (spec.auto_y) {
        if (!std::isfinite(y_lo) || !std::isfinite(y_hi)) {
            y_min = -1.0; y_max = 1.0;
        } else if (std::fabs(y_hi - y_lo) < 1e-9) {
            y_min = y_lo - 1.0; y_max = y_hi + 1.0;
        } else {
            const double pad = 0.09 * (y_hi - y_lo);
            y_min = y_lo - pad;
            y_max = y_hi + pad;
        }
    }
    res.y_min_used = y_min;
    res.y_max_used = y_max;

    const auto typo = make_typography_scale(FontStack::TECHNICAL, ScaleRatio::MINOR_THIRD, 13.0);
    SceneGraph sg;
    sg.width = std::max(320.0, spec.width);
    sg.height = std::max(240.0, spec.height);
    sg.margin = 16.0;
    sg.title = spec.title;
    sg.background = spec.palette.bg;

    const double pad_l = 66.0, pad_r = 28.0, pad_t = 52.0, pad_b = 54.0;
    const double pw = sg.width - pad_l - pad_r;
    const double ph = sg.height - pad_t - pad_b;
    auto map_x = [&](double x) { return pad_l + (x - spec.x_min) / (spec.x_max - spec.x_min) * pw; };
    auto map_y = [&](double y) { return pad_t + (y_max - y) / (y_max - y_min) * ph; };

    // Plot surface frame
    SceneNode frame;
    frame.kind = SceneNodeKind::RECT;
    frame.x = pad_l; frame.y = pad_t; frame.w = pw; frame.h = ph;
    frame.fill = spec.palette.surface; frame.stroke = spec.palette.border;
    frame.stroke_width = 1.0; frame.has_fill = true; frame.has_stroke = true;
    frame.z_index = 1; frame.role = "bg"; frame.fixed = true;
    sg.nodes.push_back(std::move(frame));

    push_text_node(sg, pad_l, 30.0, spec.title, spec.palette.ink, typo.lg,
                   "start", "bold", typo.font_family, 10, "title");

    // Grid & ticks
    const auto x_ticks = nice_ticks(spec.x_min, spec.x_max, 7);
    const auto y_ticks = nice_ticks(y_min, y_max, 6);
    for (double tx : x_ticks) {
        const double px = map_x(tx);
        push_line_node(sg, px, pad_t, px, pad_t + ph, spec.palette.border, 0.8, 0.7, 2, "axis");
        push_text_node(sg, px, pad_t + ph + 18.0, fmt_num(tx, 2), spec.palette.ink_muted,
                       11.0, "middle", "normal", typo.mono_family, 5, "axis");
    }
    for (double ty : y_ticks) {
        const double py = map_y(ty);
        push_line_node(sg, pad_l, py, pad_l + pw, py, spec.palette.border, 0.8, 0.7, 2, "axis");
        push_text_node(sg, pad_l - 8.0, py + 4.0, fmt_num(ty, 2), spec.palette.ink_muted,
                       11.0, "end", "normal", typo.mono_family, 5, "axis");
    }

    // Zero axes when in view
    if (spec.x_min <= 0.0 && spec.x_max >= 0.0) {
        const double zx = map_x(0.0);
        push_line_node(sg, zx, pad_t, zx, pad_t + ph, spec.palette.ink_muted, 1.3, 0.9, 3, "axis");
    }
    if (y_min <= 0.0 && y_max >= 0.0) {
        const double zy = map_y(0.0);
        push_line_node(sg, pad_l, zy, pad_l + pw, zy, spec.palette.ink_muted, 1.3, 0.9, 3, "axis");
    }

    // Axis labels
    push_text_node(sg, pad_l + 0.5 * pw, sg.height - 14.0, spec.x_label,
                   spec.palette.ink, 12.0, "middle", "bold", typo.font_family, 6, "axis");
    push_text_node(sg, 14.0, pad_t - 10.0, spec.y_label,
                   spec.palette.ink_muted, 11.5, "start", "bold", typo.font_family, 6, "axis");

    // Plot curves split on discontinuities / NaNs
    for (const auto& ss : sampled) {
        std::ostringstream pd;
        bool pen_down = false;
        double prev_y = 0.0;
        const double jump_limit = (y_max - y_min) * 1.6;
        for (size_t i = 0; i < ss.xs.size(); ++i) {
            const double y = ss.ys[i];
            if (!std::isfinite(y) || y < y_min - 0.5 * (y_max - y_min) || y > y_max + 0.5 * (y_max - y_min)) {
                pen_down = false;
                continue;
            }
            if (pen_down && std::fabs(y - prev_y) > jump_limit) {
                pen_down = false;
            }
            const double px = map_x(ss.xs[i]);
            const double py = std::clamp(map_y(y), pad_t, pad_t + ph);
            pd << (pen_down ? " L " : "M ") << fmt_num(px, 2) << ' ' << fmt_num(py, 2);
            pen_down = true;
            prev_y = y;
        }
        if (!pd.str().empty()) {
            SceneNode path;
            path.kind = SceneNodeKind::PATH;
            path.path_d = pd.str();
            path.stroke = ss.color;
            path.stroke_width = ss.stroke_width;
            path.has_fill = false; path.has_stroke = true;
            path.z_index = 6; path.role = "data"; path.fixed = true;
            sg.nodes.push_back(std::move(path));
        }

        if (ss.mark_extrema && ss.ys.size() >= 3) {
            int extrema_drawn = 0;
            for (size_t i = 1; i + 1 < ss.ys.size() && extrema_drawn < 6; ++i) {
                const double y0 = ss.ys[i - 1], y1 = ss.ys[i], y2 = ss.ys[i + 1];
                if (!std::isfinite(y0) || !std::isfinite(y1) || !std::isfinite(y2)) continue;
                const bool is_peak = (y1 > y0 && y1 > y2);
                const bool is_trough = (y1 < y0 && y1 < y2);
                if ((is_peak || is_trough) && y1 >= y_min && y1 <= y_max) {
                    SceneNode dot;
                    dot.kind = SceneNodeKind::CIRCLE;
                    dot.x = map_x(ss.xs[i]); dot.y = map_y(y1); dot.r = 3.2;
                    dot.fill = ss.color; dot.stroke = spec.palette.bg; dot.stroke_width = 1.2;
                    dot.has_fill = true; dot.has_stroke = true;
                    dot.z_index = 8; dot.role = "data"; dot.fixed = true;
                    sg.nodes.push_back(std::move(dot));
                    ++extrema_drawn;
                }
            }
        }
    }

    // Non-overlapping horizontal legend bar in top-right header area
    double lx = sg.width - pad_r;
    for (int i = static_cast<int>(sampled.size()) - 1; i >= 0; --i) {
        const auto& ss = sampled[static_cast<size_t>(i)];
        const double text_w = static_cast<double>(ss.name.size()) * 6.5 + 24.0;
        lx -= text_w;
        if (lx < pad_l + 180.0 && i < static_cast<int>(sampled.size()) - 1) break;
        push_line_node(sg, lx, 26.0, lx + 14.0, 26.0, ss.color, 2.8, 1.0, 11, "legend");
        push_text_node(sg, lx + 18.0, 30.0, ss.name, spec.palette.ink_muted,
                       11.0, "start", "normal", typo.mono_family, 11, "legend");
        lx -= 12.0;
    }

    res.svg = render_scene_svg(sg);
    res.artifact = make_svg_artifact(spec.title, res.svg, "plot_functions_svg");
    res.ok = true;
    return res;
}

PlotResult plot_vector_field_svg(const VectorFieldSpec& spec) {
    PlotResult res;
    std::string err1, err2;
    const auto fx = compute::parse_expr(spec.expr_dx, &err1);
    const auto fy = compute::parse_expr(spec.expr_dy, &err2);
    if (!fx || !fy) {
        res.error = "failed to parse vector field: " + err1 + " " + err2;
        return res;
    }
    if (spec.x_max <= spec.x_min || spec.y_max <= spec.y_min) {
        res.error = "invalid vector field bounds";
        return res;
    }

    auto eval_vec = [&](double x, double y) -> compute::Vec2 {
        std::unordered_map<std::string, double> env{{"x", x}, {"y", y}};
        std::string e1, e2;
        const double vx = compute::eval(fx, env, &e1);
        const double vy = compute::eval(fy, env, &e2);
        if (!e1.empty() || !e2.empty() || !std::isfinite(vx) || !std::isfinite(vy)) return {0.0, 0.0};
        return {vx, vy};
    };

    const auto typo = make_typography_scale(FontStack::TECHNICAL, ScaleRatio::MINOR_THIRD, 13.0);
    SceneGraph sg;
    sg.width = std::max(360.0, spec.width);
    sg.height = std::max(300.0, spec.height);
    sg.title = spec.title;
    sg.background = spec.palette.bg;

    const double pad_l = 60.0, pad_r = 28.0, pad_t = 50.0, pad_b = 48.0;
    const double pw = sg.width - pad_l - pad_r;
    const double ph = sg.height - pad_t - pad_b;
    auto map_x = [&](double x) { return pad_l + (x - spec.x_min) / (spec.x_max - spec.x_min) * pw; };
    auto map_y = [&](double y) { return pad_t + (spec.y_max - y) / (spec.y_max - spec.y_min) * ph; };

    SceneNode bg_rect;
    bg_rect.kind = SceneNodeKind::RECT;
    bg_rect.x = pad_l; bg_rect.y = pad_t; bg_rect.w = pw; bg_rect.h = ph;
    bg_rect.fill = spec.palette.surface; bg_rect.stroke = spec.palette.border;
    bg_rect.has_fill = true; bg_rect.has_stroke = true;
    bg_rect.z_index = 1; bg_rect.role = "bg"; bg_rect.fixed = true;
    sg.nodes.push_back(std::move(bg_rect));

    push_text_node(sg, pad_l, 30.0, spec.title, spec.palette.ink, typo.lg,
                   "start", "bold", typo.font_family, 10, "title");

    const int nx = std::clamp(spec.grid_nx, 5, 25);
    const int ny = std::clamp(spec.grid_ny, 5, 25);
    double max_mag = 1e-6;
    struct GridVec { double x, y, vx, vy, mag; };
    std::vector<GridVec> gvecs;
    gvecs.reserve(static_cast<size_t>(nx * ny));
    for (int iy = 0; iy < ny; ++iy) {
        const double y = spec.y_min + (static_cast<double>(iy) + 0.5) / static_cast<double>(ny) * (spec.y_max - spec.y_min);
        for (int ix = 0; ix < nx; ++ix) {
            const double x = spec.x_min + (static_cast<double>(ix) + 0.5) / static_cast<double>(nx) * (spec.x_max - spec.x_min);
            const auto v = eval_vec(x, y);
            const double m = v.norm();
            max_mag = std::max(max_mag, m);
            gvecs.push_back({x, y, v.x, v.y, m});
        }
    }

    const Oklch c_lo = srgb_to_oklch(spec.palette.accent_2);
    const Oklch c_hi = srgb_to_oklch(spec.palette.accent);
    const double cell_len = std::min(pw / nx, ph / ny) * 0.72;

    for (const auto& gv : gvecs) {
        if (gv.mag < 1e-9) continue;
        const double t = clamp01(gv.mag / max_mag);
        const Oklch mix{c_lo.L + (c_hi.L - c_lo.L) * t,
                        c_lo.C + (c_hi.C - c_lo.C) * t,
                        c_lo.h_deg + (c_hi.h_deg - c_lo.h_deg) * t};
        const Rgb col = oklch_to_srgb(mix);
        const double ux = gv.vx / gv.mag;
        const double uy = -gv.vy / gv.mag; // SVG y points down
        const double len = cell_len * (0.42 + 0.58 * t);
        const double cx = map_x(gv.x);
        const double cy = map_y(gv.y);
        push_line_node(sg, cx - 0.45 * len * ux, cy - 0.45 * len * uy,
                       cx + 0.55 * len * ux, cy + 0.55 * len * uy,
                       col, 1.35, 0.85, 4, "data", true);
    }

    // RK4 streamlines
    const int n_seeds = std::clamp(spec.streamline_seeds, 0, 16);
    for (int si = 0; si < n_seeds; ++si) {
        const double frac = (static_cast<double>(si) + 0.5) / static_cast<double>(std::max(1, n_seeds));
        const double sx = spec.x_min + (0.2 + 0.6 * frac) * (spec.x_max - spec.x_min);
        const double sy = spec.y_min + (0.5 + 0.25 * std::sin(frac * kPi * 2.0)) * (spec.y_max - spec.y_min);
        double x = sx, y = sy;
        std::ostringstream pd;
        pd << "M " << fmt_num(map_x(x), 2) << ' ' << fmt_num(map_y(y), 2);
        for (int step = 0; step < spec.rk4_steps; ++step) {
            const auto k1 = eval_vec(x, y);
            const auto k2 = eval_vec(x + 0.5 * spec.rk4_dt * k1.x, y + 0.5 * spec.rk4_dt * k1.y);
            const auto k3 = eval_vec(x + 0.5 * spec.rk4_dt * k2.x, y + 0.5 * spec.rk4_dt * k2.y);
            const auto k4 = eval_vec(x + spec.rk4_dt * k3.x, y + spec.rk4_dt * k3.y);
            x += (spec.rk4_dt / 6.0) * (k1.x + 2.0 * k2.x + 2.0 * k3.x + k4.x);
            y += (spec.rk4_dt / 6.0) * (k1.y + 2.0 * k2.y + 2.0 * k3.y + k4.y);
            if (x < spec.x_min || x > spec.x_max || y < spec.y_min || y > spec.y_max) break;
            pd << " L " << fmt_num(map_x(x), 2) << ' ' << fmt_num(map_y(y), 2);
        }
        SceneNode sp;
        sp.kind = SceneNodeKind::PATH;
        sp.path_d = pd.str();
        sp.stroke = spec.palette.ink;
        sp.stroke_width = 1.6;
        sp.opacity = 0.65;
        sp.has_fill = false; sp.has_stroke = true;
        sp.z_index = 6; sp.role = "data"; sp.fixed = true;
        sg.nodes.push_back(std::move(sp));
    }

    for (double tx : nice_ticks(spec.x_min, spec.x_max, 5)) {
        push_text_node(sg, map_x(tx), pad_t + ph + 18.0, fmt_num(tx, 1),
                       spec.palette.ink_muted, 11.0, "middle", "normal", typo.mono_family, 5, "axis");
    }
    for (double ty : nice_ticks(spec.y_min, spec.y_max, 5)) {
        push_text_node(sg, pad_l - 8.0, map_y(ty) + 4.0, fmt_num(ty, 1),
                       spec.palette.ink_muted, 11.0, "end", "normal", typo.mono_family, 5, "axis");
    }

    res.svg = render_scene_svg(sg);
    res.artifact = make_svg_artifact(spec.title, res.svg, "plot_vector_field_svg");
    res.ok = true;
    return res;
}

PlotResult plot_vector_field_svg(std::string_view expr_dx,
                                 std::string_view expr_dy,
                                 double x_min, double x_max,
                                 double y_min, double y_max,
                                 std::string_view title,
                                 const PaletteSpec& palette) {
    VectorFieldSpec s;
    s.expr_dx = std::string(expr_dx);
    s.expr_dy = std::string(expr_dy);
    s.x_min = x_min; s.x_max = x_max;
    s.y_min = y_min; s.y_max = y_max;
    s.title = std::string(title);
    s.palette = palette;
    return plot_vector_field_svg(s);
}

PlotResult plot_statistical_svg(const StatPlotSpec& spec) {
    PlotResult res;
    const auto typo = make_typography_scale(FontStack::TECHNICAL, ScaleRatio::MINOR_THIRD, 13.0);
    SceneGraph sg;
    sg.width = std::max(360.0, spec.width);
    sg.height = std::max(260.0, spec.height);
    sg.title = spec.title;
    sg.background = spec.palette.bg;

    const double pad_l = 64.0, pad_r = 26.0, pad_t = 52.0, pad_b = 52.0;
    const double pw = sg.width - pad_l - pad_r;
    const double ph = sg.height - pad_t - pad_b;

    SceneNode frame;
    frame.kind = SceneNodeKind::RECT;
    frame.x = pad_l; frame.y = pad_t; frame.w = pw; frame.h = ph;
    frame.fill = spec.palette.surface; frame.stroke = spec.palette.border;
    frame.has_fill = true; frame.has_stroke = true;
    frame.z_index = 1; frame.role = "bg"; frame.fixed = true;
    sg.nodes.push_back(std::move(frame));

    push_text_node(sg, pad_l, 30.0, spec.title, spec.palette.ink, typo.lg,
                   "start", "bold", typo.font_family, 10, "title");

    if (spec.kind == StatPlotKind::HISTOGRAM) {
        const auto& vals = spec.xs.empty() ? spec.ys : spec.xs;
        if (vals.empty()) { res.error = "empty histogram data"; return res; }
        const auto st = compute::describe_sample(vals);
        const int nbins = std::clamp(spec.bins, 2, 60);
        const double lo = st.min;
        const double hi = (st.max > st.min) ? st.max : (st.min + 1.0);
        std::vector<int> counts(static_cast<size_t>(nbins), 0);
        int max_c = 1;
        for (double v : vals) {
            if (!std::isfinite(v)) continue;
            int bi = static_cast<int>((v - lo) / (hi - lo) * static_cast<double>(nbins));
            bi = std::clamp(bi, 0, nbins - 1);
            max_c = std::max(max_c, ++counts[static_cast<size_t>(bi)]);
        }
        const double bar_w = pw / static_cast<double>(nbins);
        for (int i = 0; i < nbins; ++i) {
            const double h = static_cast<double>(counts[static_cast<size_t>(i)]) / static_cast<double>(max_c) * ph * 0.92;
            SceneNode bar;
            bar.kind = SceneNodeKind::RECT;
            bar.x = pad_l + i * bar_w + 1.5;
            bar.y = pad_t + ph - h;
            bar.w = std::max(1.0, bar_w - 3.0);
            bar.h = h;
            bar.rx = 2.0;
            bar.fill = spec.palette.accent;
            bar.has_fill = true; bar.has_stroke = false;
            bar.z_index = 4; bar.role = "data"; bar.fixed = true;
            sg.nodes.push_back(std::move(bar));
        }
        const double mean_x = pad_l + (st.mean - lo) / (hi - lo) * pw;
        push_line_node(sg, mean_x, pad_t, mean_x, pad_t + ph, spec.palette.accent_2, 2.0, 0.9, 6, "data");
        push_text_node(sg, sg.width - pad_r, 30.0,
                       "n=" + std::to_string(st.count) + "  mean=" + fmt_num(st.mean, 2) +
                       "  sd=" + fmt_num(st.stddev, 2),
                       spec.palette.ink_muted, 11.0, "end", "normal", typo.mono_family, 10, "legend");
    } else if (spec.kind == StatPlotKind::SCATTER_OLS) {
        if (spec.xs.size() < 2 || spec.xs.size() != spec.ys.size()) {
            res.error = "scatter requires equal-length xs and ys (>=2)";
            return res;
        }
        const auto sx = compute::describe_sample(spec.xs);
        const auto sy = compute::describe_sample(spec.ys);
        const double x_pad = std::max(1e-6, 0.08 * (sx.max - sx.min));
        const double y_pad = std::max(1e-6, 0.08 * (sy.max - sy.min));
        const double xmin = sx.min - x_pad, xmax = sx.max + x_pad;
        const double ymin = sy.min - y_pad, ymax = sy.max + y_pad;
        auto mx = [&](double x) { return pad_l + (x - xmin) / (xmax - xmin) * pw; };
        auto my = [&](double y) { return pad_t + (ymax - y) / (ymax - ymin) * ph; };

        for (size_t i = 0; i < spec.xs.size(); ++i) {
            SceneNode pt;
            pt.kind = SceneNodeKind::CIRCLE;
            pt.x = mx(spec.xs[i]); pt.y = my(spec.ys[i]); pt.r = 4.0;
            pt.fill = spec.palette.accent; pt.opacity = 0.85;
            pt.has_fill = true; pt.has_stroke = false;
            pt.z_index = 5; pt.role = "data"; pt.fixed = true;
            sg.nodes.push_back(std::move(pt));
        }
        const auto ols = compute::ols_linear_regression(spec.xs, spec.ys);
        if (ols.ok) {
            const double y0 = ols.slope * xmin + ols.intercept;
            const double y1 = ols.slope * xmax + ols.intercept;
            push_line_node(sg, mx(xmin), std::clamp(my(y0), pad_t, pad_t + ph),
                           mx(xmax), std::clamp(my(y1), pad_t, pad_t + ph),
                           spec.palette.accent_2, 2.2, 0.95, 6, "data");
            push_text_node(sg, sg.width - pad_r, 30.0,
                           "y=" + fmt_num(ols.slope, 3) + "x+" + fmt_num(ols.intercept, 2) +
                           "  R2=" + fmt_num(ols.r2, 3),
                           spec.palette.ink_muted, 11.0, "end", "normal", typo.mono_family, 10, "legend");
        }
    } else {
        // BOX_PLOT
        if (spec.groups.empty()) { res.error = "empty box plot groups"; return res; }
        double glo = std::numeric_limits<double>::infinity();
        double ghi = -std::numeric_limits<double>::infinity();
        std::vector<compute::SampleStats> stats;
        stats.reserve(spec.groups.size());
        for (const auto& g : spec.groups) {
            const auto st = compute::describe_sample(g);
            if (st.count == 0) { stats.push_back(st); continue; }
            glo = std::min(glo, st.min);
            ghi = std::max(ghi, st.max);
            stats.push_back(st);
        }
        if (!std::isfinite(glo) || !std::isfinite(ghi)) { res.error = "no valid box plot data"; return res; }
        if (ghi <= glo) { glo -= 1.0; ghi += 1.0; }
        const double pad_v = 0.1 * (ghi - glo);
        glo -= pad_v; ghi += pad_v;
        auto my = [&](double y) { return pad_t + (ghi - y) / (ghi - glo) * ph; };
        const double slot = pw / static_cast<double>(stats.size());
        const double bw = std::min(56.0, slot * 0.5);
        for (size_t i = 0; i < stats.size(); ++i) {
            const auto& st = stats[i];
            if (st.count == 0) continue;
            const double cx = pad_l + (static_cast<double>(i) + 0.5) * slot;
            push_line_node(sg, cx, my(st.min), cx, my(st.max), spec.palette.ink_muted, 1.5, 1.0, 3, "data");
            SceneNode box;
            box.kind = SceneNodeKind::RECT;
            box.x = cx - 0.5 * bw; box.y = my(st.q75);
            box.w = bw; box.h = std::max(2.0, my(st.q25) - my(st.q75));
            box.fill = spec.palette.accent; box.opacity = 0.35;
            box.stroke = spec.palette.accent; box.stroke_width = 1.8;
            box.has_fill = true; box.has_stroke = true;
            box.z_index = 4; box.role = "data"; box.fixed = true;
            sg.nodes.push_back(std::move(box));
            push_line_node(sg, cx - 0.5 * bw, my(st.median), cx + 0.5 * bw, my(st.median),
                           spec.palette.ink, 2.2, 1.0, 5, "data");
            const std::string lbl = i < spec.group_labels.size() ? spec.group_labels[i] : ("G" + std::to_string(i + 1));
            push_text_node(sg, cx, pad_t + ph + 20.0, lbl, spec.palette.ink_muted,
                           11.0, "middle", "normal", typo.font_family, 5, "axis");
        }
    }

    res.svg = render_scene_svg(sg);
    res.artifact = make_svg_artifact(spec.title, res.svg, "plot_statistical_svg");
    res.ok = true;
    return res;
}

PlotResult render_dag_svg(const std::vector<DagNode>& nodes,
                          const std::vector<DagEdge>& edges,
                          std::string_view title,
                          const PaletteSpec& palette) {
    PlotResult res;
    if (nodes.empty()) {
        res.error = "empty DAG";
        return res;
    }

    std::unordered_map<std::string, size_t> id_to_idx;
    for (size_t i = 0; i < nodes.size(); ++i) id_to_idx[nodes[i].id] = i;

    const size_t N = nodes.size();
    std::vector<std::vector<size_t>> adj(N);
    std::vector<int> indeg(N, 0);
    for (const auto& e : edges) {
        auto iu = id_to_idx.find(e.from);
        auto iv = id_to_idx.find(e.to);
        if (iu == id_to_idx.end() || iv == id_to_idx.end() || iu->second == iv->second) continue;
        adj[iu->second].push_back(iv->second);
        ++indeg[iv->second];
    }

    // Kahn topological layering
    std::vector<int> layer(N, 0);
    std::queue<size_t> q;
    for (size_t i = 0; i < N; ++i) {
        if (indeg[i] == 0) q.push(i);
    }
    size_t visited = 0;
    while (!q.empty()) {
        const size_t u = q.front();
        q.pop();
        ++visited;
        for (size_t v : adj[u]) {
            layer[v] = std::max(layer[v], layer[u] + 1);
            if (--indeg[v] == 0) q.push(v);
        }
    }
    if (visited < N) {
        // Handle residual cycles gracefully by assigning sequential layers.
        for (size_t i = 0; i < N; ++i) {
            if (indeg[i] > 0) layer[i] = static_cast<int>(i % 4);
        }
    }

    int max_layer = 0;
    for (int l : layer) max_layer = std::max(max_layer, l);
    std::vector<std::vector<size_t>> layers(static_cast<size_t>(max_layer + 1));
    for (size_t i = 0; i < N; ++i) layers[static_cast<size_t>(layer[i])].push_back(i);

    size_t max_cols = 1;
    for (const auto& lv : layers) max_cols = std::max(max_cols, lv.size());

    const double node_w = 156.0, node_h = 58.0;
    const double gap_x = 34.0, gap_y = 66.0;
    const double pad_x = 40.0, pad_top = 64.0, pad_bot = 36.0;

    SceneGraph sg;
    sg.width = std::max(420.0, 2.0 * pad_x + static_cast<double>(max_cols) * node_w +
                               static_cast<double>(max_cols > 1 ? max_cols - 1 : 0) * gap_x);
    sg.height = std::max(240.0, pad_top + pad_bot + static_cast<double>(layers.size()) * node_h +
                                static_cast<double>(layers.size() > 1 ? layers.size() - 1 : 0) * gap_y);
    sg.title = std::string(title);
    sg.background = palette.bg;

    const auto typo = make_typography_scale(FontStack::TECHNICAL, ScaleRatio::MINOR_THIRD, 13.0);
    push_text_node(sg, pad_x, 34.0, std::string(title), palette.ink, typo.lg,
                   "start", "bold", typo.font_family, 10, "title");

    std::vector<double> nx(N, 0.0), ny(N, 0.0);
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& lv = layers[l];
        const double row_w = static_cast<double>(lv.size()) * node_w +
                             static_cast<double>(lv.size() > 1 ? lv.size() - 1 : 0) * gap_x;
        const double start_x = 0.5 * (sg.width - row_w);
        const double y = pad_top + static_cast<double>(l) * (node_h + gap_y);
        for (size_t c = 0; c < lv.size(); ++c) {
            const size_t idx = lv[c];
            nx[idx] = start_x + static_cast<double>(c) * (node_w + gap_x);
            ny[idx] = y;
        }
    }

    // Bezier arrows
    for (const auto& e : edges) {
        auto iu = id_to_idx.find(e.from);
        auto iv = id_to_idx.find(e.to);
        if (iu == id_to_idx.end() || iv == id_to_idx.end() || iu->second == iv->second) continue;
        const size_t u = iu->second, v = iv->second;
        const double x1 = nx[u] + 0.5 * node_w;
        const double y1 = ny[u] + node_h;
        const double x2 = nx[v] + 0.5 * node_w;
        const double y2 = ny[v];
        const double mid_y = 0.5 * (y1 + y2);
        std::ostringstream d;
        d << "M " << fmt_num(x1, 2) << ' ' << fmt_num(y1, 2)
          << " C " << fmt_num(x1, 2) << ' ' << fmt_num(mid_y, 2) << ", "
          << fmt_num(x2, 2) << ' ' << fmt_num(mid_y, 2) << ", "
          << fmt_num(x2, 2) << ' ' << fmt_num(y2 - 3.0, 2);
        SceneNode ep;
        ep.kind = SceneNodeKind::PATH;
        ep.path_d = d.str();
        ep.stroke = palette.ink_muted; ep.stroke_width = 1.6;
        ep.has_fill = false; ep.has_stroke = true;
        ep.z_index = 2; ep.role = "edge"; ep.fixed = true;
        sg.nodes.push_back(std::move(ep));
        // Short arrowhead line tip for clean arrow marker rendering
        push_line_node(sg, x2, y2 - 8.0, x2, y2 - 1.5, palette.ink_muted, 1.6, 1.0, 3, "edge", true);
        if (!e.label.empty()) {
            push_text_node(sg, 0.5 * (x1 + x2), mid_y - 4.0, e.label,
                           palette.ink_muted, 10.0, "middle", "normal", typo.mono_family, 4, "label");
        }
    }

    // Nodes
    for (size_t i = 0; i < N; ++i) {
        SceneNode card;
        card.kind = SceneNodeKind::RECT;
        card.x = nx[i]; card.y = ny[i]; card.w = node_w; card.h = node_h; card.rx = 6.0;
        card.fill = palette.surface; card.stroke = palette.accent; card.stroke_width = 1.5;
        card.has_fill = true; card.has_stroke = true;
        card.z_index = 5; card.role = "card"; card.fixed = true;
        sg.nodes.push_back(std::move(card));

        const std::string lbl = nodes[i].label.empty() ? nodes[i].id : nodes[i].label;
        const double title_y = nodes[i].subtitle.empty() ? (ny[i] + 34.0) : (ny[i] + 25.0);
        push_text_node(sg, nx[i] + 0.5 * node_w, title_y, lbl, palette.ink,
                       13.0, "middle", "bold", typo.font_family, 6, "label");
        if (!nodes[i].subtitle.empty()) {
            push_text_node(sg, nx[i] + 0.5 * node_w, ny[i] + 44.0, nodes[i].subtitle,
                           palette.ink_muted, 10.5, "middle", "normal", typo.mono_family, 6, "label");
        }
    }

    res.svg = render_scene_svg(sg);
    res.artifact = make_svg_artifact(title, res.svg, "render_dag_svg");
    res.ok = true;
    return res;
}

// ============================================================================
// 6. Image Similarity, Asset Ranking & Aesthetic Diversity
// ============================================================================
uint64_t compute_phash64(const ImageRGBA& img) {
    if (!img.valid()) return 0;
    std::array<double, 32 * 32> gray{};
    for (int y = 0; y < 32; ++y) {
        const int sy = (y * img.height) / 32;
        for (int x = 0; x < 32; ++x) {
            const int sx = (x * img.width) / 32;
            const Rgb p = img.get_pixel(sx, sy);
            gray[static_cast<size_t>(y * 32 + x)] =
                0.299 * static_cast<double>(p.r) +
                0.587 * static_cast<double>(p.g) +
                0.114 * static_cast<double>(p.b);
        }
    }

    // Separable 2D DCT (top-left 8x8 coefficients)
    std::array<double, 8 * 32> tmp{};
    for (int y = 0; y < 32; ++y) {
        for (int u = 0; u < 8; ++u) {
            double sum = 0.0;
            for (int x = 0; x < 32; ++x) {
                sum += gray[static_cast<size_t>(y * 32 + x)] *
                       std::cos((kPi / 32.0) * (static_cast<double>(x) + 0.5) * static_cast<double>(u));
            }
            tmp[static_cast<size_t>(y * 8 + u)] = sum;
        }
    }

    std::array<double, 64> dct{};
    double sum_ac = 0.0;
    for (int v = 0; v < 8; ++v) {
        for (int u = 0; u < 8; ++u) {
            double sum = 0.0;
            for (int y = 0; y < 32; ++y) {
                sum += tmp[static_cast<size_t>(y * 8 + u)] *
                       std::cos((kPi / 32.0) * (static_cast<double>(y) + 0.5) * static_cast<double>(v));
            }
            dct[static_cast<size_t>(v * 8 + u)] = sum;
            if (u != 0 || v != 0) sum_ac += sum;
        }
    }
    const double mean_ac = sum_ac / 63.0;
    uint64_t hash = 0;
    for (size_t i = 0; i < 64; ++i) {
        if (dct[i] > mean_ac) hash |= (1ULL << i);
    }
    return hash;
}

int hamming_distance64(uint64_t a, uint64_t b) noexcept {
    return std::popcount(a ^ b);
}

static std::array<double, 288> build_oklab_hist(const ImageRGBA& img) {
    // 8 L bins x 6 a bins x 6 b bins = 288 bins
    std::array<double, 288> hist{};
    if (!img.valid()) return hist;
    const int step_x = std::max(1, img.width / 64);
    const int step_y = std::max(1, img.height / 64);
    double total = 0.0;
    for (int y = 0; y < img.height; y += step_y) {
        for (int x = 0; x < img.width; x += step_x) {
            const Oklab lab = srgb_to_oklab(img.get_pixel(x, y));
            const int lbin = std::clamp(static_cast<int>(lab.L * 8.0), 0, 7);
            const int abin = std::clamp(static_cast<int>((lab.a + 0.35) / 0.70 * 6.0), 0, 5);
            const int bbin = std::clamp(static_cast<int>((lab.b + 0.35) / 0.70 * 6.0), 0, 5);
            hist[static_cast<size_t>((lbin * 6 + abin) * 6 + bbin)] += 1.0;
            total += 1.0;
        }
    }
    if (total > 0.0) {
        for (double& h : hist) h /= total;
    }
    return hist;
}

double oklab_histogram_similarity(const ImageRGBA& a, const ImageRGBA& b) {
    if (!a.valid() || !b.valid()) return 0.0;
    const auto ha = build_oklab_hist(a);
    const auto hb = build_oklab_hist(b);
    double bc = 0.0;
    for (size_t i = 0; i < ha.size(); ++i) {
        bc += std::sqrt(ha[i] * hb[i]);
    }
    return clamp01(bc);
}

std::vector<RankedAsset> rank_assets_mmr_diverse(const std::vector<AssetCandidate>& candidates,
                                                 size_t top_k,
                                                 double lambda) {
    std::vector<RankedAsset> ranked;
    if (candidates.empty() || top_k == 0) return ranked;
    lambda = clamp01(lambda);
    const size_t n = candidates.size();
    const size_t k = std::min(top_k, n);

    std::vector<uint64_t> hashes(n, 0);
    std::vector<std::array<double, 288>> hists(n);
    for (size_t i = 0; i < n; ++i) {
        hashes[i] = compute_phash64(candidates[i].image);
        hists[i] = build_oklab_hist(candidates[i].image);
    }

    auto pair_sim = [&](size_t i, size_t j) -> double {
        const double ph_sim = 1.0 - static_cast<double>(hamming_distance64(hashes[i], hashes[j])) / 64.0;
        double bc = 0.0;
        for (size_t b = 0; b < 288; ++b) bc += std::sqrt(hists[i][b] * hists[j][b]);
        return 0.55 * ph_sim + 0.45 * clamp01(bc);
    };

    std::vector<bool> used(n, false);
    std::vector<size_t> selected;
    selected.reserve(k);

    for (size_t step = 0; step < k; ++step) {
        size_t best_i = n;
        double best_mmr = -std::numeric_limits<double>::infinity();
        double best_max_sim = 0.0;

        for (size_t i = 0; i < n; ++i) {
            if (used[i]) continue;
            double max_sim = 0.0;
            for (size_t s : selected) {
                max_sim = std::max(max_sim, pair_sim(i, s));
            }
            const double mmr = (step == 0)
                ? candidates[i].quality_score
                : (lambda * candidates[i].quality_score - (1.0 - lambda) * max_sim);
            if (mmr > best_mmr) {
                best_mmr = mmr;
                best_i = i;
                best_max_sim = max_sim;
            }
        }
        if (best_i == n) break;
        used[best_i] = true;
        selected.push_back(best_i);
        ranked.push_back({best_i, candidates[best_i].id, best_mmr,
                          candidates[best_i].quality_score, best_max_sim});
    }
    return ranked;
}

} // namespace yaver::visual
