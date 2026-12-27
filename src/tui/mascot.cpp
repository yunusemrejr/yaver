#include "tui/mascot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace yaver::tui {

namespace {

using Canvas = std::array<std::array<Rgb, MascotRenderer::kPixelWidth>, MascotRenderer::kPixelHeight>;

inline void put_px(Canvas& c, int x, int y, Rgb col) noexcept {
    if (x >= 0 && x < MascotRenderer::kPixelWidth && y >= 0 && y < MascotRenderer::kPixelHeight) {
        c[static_cast<size_t>(y)][static_cast<size_t>(x)] = col;
    }
}

void fill_ellipse(Canvas& c, float cx, float cy, float rx, float ry, Rgb col) noexcept {
    for (int y = 0; y < MascotRenderer::kPixelHeight; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f - cy) / ry;
        for (int x = 0; x < MascotRenderer::kPixelWidth; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f - cx) / rx;
            if (dx * dx + dy * dy <= 1.0f) {
                put_px(c, x, y, col);
            }
        }
    }
}

void draw_rounded_badge(Canvas& c, Rgb bg, Rgb border) noexcept {
    for (int y = 0; y < MascotRenderer::kPixelHeight; ++y) {
        for (int x = 0; x < MascotRenderer::kPixelWidth; ++x) {
            const bool corner_cut =
                (x == 0 && (y == 0 || y == 1 || y == 22 || y == 23)) ||
                (x == 1 && (y == 0 || y == 23)) ||
                (x == 22 && (y == 0 || y == 23)) ||
                (x == 23 && (y == 0 || y == 1 || y == 22 || y == 23));
            if (corner_cut) {
                put_px(c, x, y, Rgb{10, 14, 19});
                continue;
            }
            const bool is_edge =
                x == 0 || x == 23 || y == 0 || y == 23 ||
                (x == 1 && (y == 1 || y == 22)) ||
                (x == 22 && (y == 1 || y == 22));
            if (is_edge) {
                put_px(c, x, y, border);
            } else {
                // Subtle CRT scanline texture inside badge
                const Rgb scan = (y % 4 == 0)
                    ? Rgb{static_cast<uint8_t>(bg.r + 4),
                          static_cast<uint8_t>(bg.g + 6),
                          static_cast<uint8_t>(bg.b + 6)}
                    : bg;
                put_px(c, x, y, scan);
            }
        }
    }
}

void draw_punk_spike(Canvas& c, int base_x, int base_y, int tip_x, int tip_y,
                     int half_w, Rgb fill, Rgb hi, Rgb dark) noexcept {
    const int steps = std::max(std::abs(tip_y - base_y), std::abs(tip_x - base_x)) + 1;
    for (int s = 0; s <= steps; ++s) {
        const float t = (steps > 0) ? static_cast<float>(s) / static_cast<float>(steps) : 0.0f;
        const float cx = static_cast<float>(base_x) + static_cast<float>(tip_x - base_x) * t;
        const float cy = static_cast<float>(base_y) + static_cast<float>(tip_y - base_y) * t;
        const int w = std::max(0, static_cast<int>(std::lround(static_cast<float>(half_w) * (1.0f - t))));
        const int iy = static_cast<int>(std::lround(cy));
        for (int dx = -w; dx <= w; ++dx) {
            const int ix = static_cast<int>(std::lround(cx)) + dx;
            Rgb col = fill;
            if (dx == -w && t > 0.25f) col = hi;
            else if (dx == w) col = dark;
            put_px(c, ix, iy, col);
        }
    }
}

void append_sgr_fg(std::string& out, Rgb c) {
    char buf[24];
    const int n = std::snprintf(buf, sizeof(buf), "\x1b[38;2;%u;%u;%um", c.r, c.g, c.b);
    if (n > 0) out.append(buf, static_cast<size_t>(n));
}

void append_sgr_fg_bg(std::string& out, Rgb fg, Rgb bg) {
    char buf[44];
    const int n = std::snprintf(buf, sizeof(buf), "\x1b[38;2;%u;%u;%u;48;2;%u;%u;%um",
                                fg.r, fg.g, fg.b, bg.r, bg.g, bg.b);
    if (n > 0) out.append(buf, static_cast<size_t>(n));
}

} // namespace

std::string_view MascotRenderer::state_caption(MascotState state) noexcept {
    switch (state) {
        case MascotState::IDLE:            return "IDLE · READY";
        case MascotState::THINKING:        return "THINKING...";
        case MascotState::LOOPING_L2:      return "LOOP L2 · DEEP";
        case MascotState::SPEAKING:        return "SPEAKING";
        case MascotState::TOOL_EXEC:       return "TOOL EXEC";
        case MascotState::PERMISSION_WAIT: return "AWAIT APPROVAL";
        case MascotState::DELETE_BLOCKED:  return "DELETE BLOCKED";
    }
    return "IDLE";
}

std::vector<std::string> MascotRenderer::render_frame(uint64_t tick, float voice_level, MascotState state) {
    Canvas canvas{};
    const float lvl = std::clamp(voice_level, 0.0f, 1.0f);
    const double t = static_cast<double>(tick);

    // Choose badge border based on mascot state
    Rgb border = kNeonGreenDark;
    if (state == MascotState::LOOPING_L2) {
        border = ((tick / 3u) % 2u == 0u) ? kPunkPink : kNeonGreen;
    } else if (state == MascotState::PERMISSION_WAIT) {
        border = ((tick / 4u) % 2u == 0u) ? kAlertAmber : Rgb{180, 120, 0};
    } else if (state == MascotState::DELETE_BLOCKED) {
        border = ((tick / 2u) % 2u == 0u) ? kShieldRed : kShieldDark;
    } else if (state == MascotState::TOOL_EXEC) {
        border = Rgb{0, 220, 180};
    } else if (state == MascotState::SPEAKING && lvl > 0.15f) {
        border = kNeonGreen;
    }

    draw_rounded_badge(canvas, kBadgeBg, border);

    // Gentle breathing bob
    int bob = 0;
    if (state == MascotState::IDLE) {
        bob = ((tick / 18u) % 2u == 0u) ? 0 : 1;
    } else if (state == MascotState::SPEAKING && lvl > 0.45f) {
        bob = ((tick / 3u) % 2u == 0u) ? -1 : 0;
    } else if (state == MascotState::LOOPING_L2) {
        bob = ((tick / 4u) % 2u == 0u) ? 0 : -1;
    }

    // Animated punk spike sway (-1, 0, +1)
    int sway = static_cast<int>(std::lround(std::sin(t * 0.25)));
    if (state == MascotState::THINKING) {
        sway = static_cast<int>(std::lround(std::sin(t * 0.45)));
    } else if (state == MascotState::LOOPING_L2 || state == MascotState::SPEAKING) {
        sway = ((tick / 2u) % 2u == 0u) ? 1 : -1;
    }

    // 1. Back dark punk hair spikes for silhouette depth
    draw_punk_spike(canvas, 7, 9 + bob, 3 + sway, 4 + bob, 2, kPunkPinkDark, kPunkPink, kOutline);
    draw_punk_spike(canvas, 16, 9 + bob, 20 + sway, 4 + bob, 2, kPunkPinkDark, kPunkPink, kOutline);

    // 2. Front bright punk pink spiky mohawk (#FF2A9D / #FF78C9 / #C4006E)
    draw_punk_spike(canvas, 8, 9 + bob, 6 + sway, 2 + bob, 2, kPunkPink, kPunkPinkHi, kPunkPinkDark);
    draw_punk_spike(canvas, 12, 8 + bob, 12 + sway, 1 + bob, 2, kPunkPink, kPunkPinkHi, kPunkPinkDark);
    draw_punk_spike(canvas, 15, 9 + bob, 17 + sway, 2 + bob, 2, kPunkPink, kPunkPinkHi, kPunkPinkDark);

    // Ensure canonical punk pink hair base band is crisp
    for (int x = 7; x <= 16; ++x) {
        put_px(canvas, x, 7 + bob, kPunkPink);
        put_px(canvas, x, 8 + bob, (x >= 10 && x <= 13) ? kPunkPinkHi : kPunkPink);
    }

    // 3. Alien ear nubs
    put_px(canvas, 3, 12 + bob, kNeonGreenDark);
    put_px(canvas, 3, 13 + bob, kNeonGreen);
    put_px(canvas, 4, 12 + bob, kNeonGreen);
    put_px(canvas, 4, 13 + bob, kNeonGreen);
    put_px(canvas, 19, 12 + bob, kNeonGreen);
    put_px(canvas, 19, 13 + bob, kNeonGreen);
    put_px(canvas, 20, 12 + bob, kNeonGreenDark);
    put_px(canvas, 20, 13 + bob, kNeonGreen);

    // 4. Neon green alien head & body (#39FF14 / #7CFF4F / #16B800)
    fill_ellipse(canvas, 12.0f, 13.5f + static_cast<float>(bob), 7.6f, 6.9f, kOutline);
    fill_ellipse(canvas, 12.0f, 13.5f + static_cast<float>(bob), 6.9f, 6.3f, kNeonGreen);

    // Shading: bright top-left rim highlight, deeper green bottom-right contour
    for (int y = 7; y <= 20; ++y) {
        for (int x = 5; x <= 19; ++x) {
            if (canvas[static_cast<size_t>(y)][static_cast<size_t>(x)] == kNeonGreen) {
                if (y <= 8 + bob && x >= 8 && x <= 14) {
                    put_px(canvas, x, y, kNeonGreenHi);
                } else if (y >= 17 + bob || x >= 17) {
                    put_px(canvas, x, y, kNeonGreenDark);
                }
            }
        }
    }

    // Guarantee solid canonical neon green pixels on cheeks/temples
    put_px(canvas, 6, 11 + bob, kNeonGreen);
    put_px(canvas, 6, 12 + bob, kNeonGreen);
    put_px(canvas, 7, 16 + bob, kNeonGreen);
    put_px(canvas, 16, 16 + bob, kNeonGreen);

    // 5. Giant single cyclops eye socket
    const bool is_blinking = (state == MascotState::IDLE) && ((tick % 60u) >= 58u);
    int pupil_dx = 0;
    if (state == MascotState::THINKING) {
        pupil_dx = static_cast<int>(std::lround(std::sin(t * 0.55) * 1.4));
    } else if (state == MascotState::LOOPING_L2) {
        pupil_dx = static_cast<int>(std::lround(std::cos(t * 0.9) * 1.6));
    }

    const float eye_cy = 12.8f + static_cast<float>(bob);
    if (is_blinking) {
        // Confident closed eyelid line with subtle glowing orange slit
        fill_ellipse(canvas, 12.0f, eye_cy, 5.2f, 3.8f, kNeonGreen);
        for (int x = 7; x <= 16; ++x) {
            put_px(canvas, x, 13 + bob, kOutline);
        }
        put_px(canvas, 11, 13 + bob, kEyeOrange);
        put_px(canvas, 12, 13 + bob, kEyeOrange);
    } else {
        // Outer eye rim (flashes amber on permission wait, crimson on delete block)
        Rgb socket_rim = kOutline;
        if (state == MascotState::PERMISSION_WAIT) {
            socket_rim = ((tick / 3u) % 2u == 0u) ? kAlertAmber : kOutline;
        } else if (state == MascotState::DELETE_BLOCKED) {
            socket_rim = ((tick / 2u) % 2u == 0u) ? kShieldRed : kOutline;
        }
        fill_ellipse(canvas, 12.0f, eye_cy, 5.2f, 4.1f, socket_rim);
        fill_ellipse(canvas, 12.0f, eye_cy, 4.5f, 3.5f, kSclera);

        // Glowing orange iris (#FF7A00 / #FFD166 / #E04E00)
        const float iris_r = (state == MascotState::SPEAKING) ? (2.5f + lvl * 0.45f) : 2.55f;
        const float ix = 12.0f + static_cast<float>(pupil_dx);
        fill_ellipse(canvas, ix, eye_cy, iris_r, iris_r, kEyeDeep);
        fill_ellipse(canvas, ix, eye_cy, iris_r - 0.35f, iris_r - 0.35f, kEyeOrange);
        // Gold inner glow ring
        put_px(canvas, static_cast<int>(ix), static_cast<int>(eye_cy) - 1, kEyeGold);
        // Guarantee exact #FF7A00 on iris cardinal pixels
        put_px(canvas, static_cast<int>(ix) - 1, static_cast<int>(eye_cy), kEyeOrange);
        put_px(canvas, static_cast<int>(ix) + 1, static_cast<int>(eye_cy), kEyeOrange);
        put_px(canvas, static_cast<int>(ix), static_cast<int>(eye_cy) + 1, kEyeOrange);
        // Sharp alien pupil
        put_px(canvas, static_cast<int>(ix), static_cast<int>(eye_cy), kOutline);
        // Crisp white specular catchlight
        put_px(canvas, static_cast<int>(ix) - 1, static_cast<int>(eye_cy) - 1, Rgb{255, 255, 255});

        // TOOL_EXEC visor scanline across eye
        if (state == MascotState::TOOL_EXEC) {
            const int scan_x = 8 + static_cast<int>(tick % 9u);
            for (int y = 10 + bob; y <= 15 + bob; ++y) {
                put_px(canvas, scan_x, y, Rgb{57, 255, 20});
            }
        }
    }

    // Expressive alien brow
    if (state == MascotState::DELETE_BLOCKED) {
        // Fierce angled shield brow
        put_px(canvas, 8, 8 + bob, kOutline);
        put_px(canvas, 9, 9 + bob, kOutline);
        put_px(canvas, 14, 9 + bob, kOutline);
        put_px(canvas, 15, 8 + bob, kOutline);
    } else if (state == MascotState::PERMISSION_WAIT) {
        // Raised alert brow
        for (int x = 9; x <= 14; ++x) put_px(canvas, x, 8 + bob, kAlertAmber);
    }

    // 6. Mouth / Voice Equalizer
    if (state == MascotState::SPEAKING) {
        const int open_h = (lvl > 0.55f) ? 2 : 1;
        for (int x = 9; x <= 14; ++x) {
            put_px(canvas, x, 17 + bob, kOutline);
            if (open_h >= 2) put_px(canvas, x, 18 + bob, kOutline);
        }
        // Live glowing equalizer bars inside mouth
        for (int x = 9; x <= 14; ++x) {
            const float wave = 0.5f + 0.5f * std::sin(t * 0.9 + static_cast<double>(x) * 1.1);
            const float bar = lvl * wave;
            if (bar > 0.25f) {
                put_px(canvas, x, 17 + bob, (bar > 0.62f) ? kEyeGold : kEyeOrange);
            }
            if (open_h >= 2 && bar > 0.45f) {
                put_px(canvas, x, 18 + bob, kNeonGreen);
            }
        }
    } else if (state == MascotState::DELETE_BLOCKED) {
        for (int x = 9; x <= 14; ++x) put_px(canvas, x, 18 + bob, kOutline);
        put_px(canvas, 10, 17 + bob, kShieldRed);
        put_px(canvas, 13, 17 + bob, kShieldRed);
    } else {
        // Mischievous robotic grin matching assets/yaver.svg
        put_px(canvas, 9, 17 + bob, kOutline);
        put_px(canvas, 10, 18 + bob, kOutline);
        put_px(canvas, 11, 18 + bob, kOutline);
        put_px(canvas, 12, 18 + bob, kOutline);
        put_px(canvas, 13, 18 + bob, kOutline);
        put_px(canvas, 14, 17 + bob, kOutline);
    }

    // 7. Collar tech vents + canonical brand LEDs (pink #FF2A9D, green #39FF14, orange #FF7A00)
    for (int y = 20; y <= 22; ++y) {
        for (int x = 5; x <= 18; ++x) {
            put_px(canvas, x, y, kCollarBg);
        }
    }
    const int chase = static_cast<int>(tick % 4u);
    for (int x = 9; x <= 14; ++x) {
        Rgb vent = kNeonGreen;
        if (state == MascotState::TOOL_EXEC && (x - 9) % 4 == chase) {
            vent = kNeonGreenHi;
        } else if (state == MascotState::DELETE_BLOCKED) {
            vent = kShieldRed;
        }
        put_px(canvas, x, 21, vent);
    }
    put_px(canvas, 7, 21, kPunkPink);    // exact #FF2A9D
    put_px(canvas, 16, 21, kEyeOrange);  // exact #FF7A00

    // State accent overlays
    if (state == MascotState::THINKING) {
        // Orbiting thought spark
        const int sx = (tick % 4u < 2u) ? 20 : 21;
        const int sy = ((tick / 2u) % 2u == 0u) ? 3 : 4;
        put_px(canvas, sx, sy, kEyeGold);
        put_px(canvas, 20, 5, kEyeOrange);
    } else if (state == MascotState::LOOPING_L2) {
        // Dual-pass pulsing corner sparks
        const Rgb c1 = ((tick / 2u) % 2u == 0u) ? kPunkPink : kEyeGold;
        put_px(canvas, 2, 2, c1);
        put_px(canvas, 21, 2, c1);
        put_px(canvas, 2, 21, kNeonGreen);
        put_px(canvas, 21, 21, kNeonGreen);
    } else if (state == MascotState::DELETE_BLOCKED) {
        // Crimson shield rim brackets
        const Rgb sh = ((tick / 2u) % 2u == 0u) ? kShieldRed : Rgb{200, 20, 48};
        for (int y = 4; y <= 19; ++y) {
            put_px(canvas, 1, y, sh);
            put_px(canvas, 22, y, sh);
        }
        for (int x = 3; x <= 20; ++x) {
            put_px(canvas, x, 1, sh);
        }
    }

    // Encode 24x24 pixel canvas into 12 rows of 24 UTF-8 half-block chars
    std::vector<std::string> rows;
    rows.reserve(kCharRows);
    for (int r = 0; r < kCharRows; ++r) {
        std::string line;
        line.reserve(kCols * 24);
        const int yt = r * 2;
        const int yb = r * 2 + 1;
        bool has_prev = false;
        Rgb prev_fg{}, prev_bg{};
        bool prev_solid = false;

        for (int x = 0; x < kCols; ++x) {
            const Rgb top = canvas[static_cast<size_t>(yt)][static_cast<size_t>(x)];
            const Rgb bot = canvas[static_cast<size_t>(yb)][static_cast<size_t>(x)];
            if (top == bot) {
                if (!has_prev || !prev_solid || prev_fg != top) {
                    append_sgr_fg(line, top);
                    prev_fg = top;
                    prev_solid = true;
                    has_prev = true;
                }
                line.append("\xE2\x96\x88"); // █
            } else {
                if (!has_prev || prev_solid || prev_fg != top || prev_bg != bot) {
                    append_sgr_fg_bg(line, top, bot);
                    prev_fg = top;
                    prev_bg = bot;
                    prev_solid = false;
                    has_prev = true;
                }
                line.append("\xE2\x96\x80"); // ▀
            }
        }
        line.append("\x1b[0m");
        rows.push_back(std::move(line));
    }

    return rows;
}

} // namespace yaver::tui
