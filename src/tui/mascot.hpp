#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::tui {

enum class MascotState : uint8_t {
    IDLE = 0,
    THINKING = 1,
    LOOPING_L2 = 2,
    SPEAKING = 3,
    TOOL_EXEC = 4,
    PERMISSION_WAIT = 5,
    DELETE_BLOCKED = 6,
};

struct Rgb {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;

    constexpr bool operator==(const Rgb& o) const noexcept {
        return r == o.r && g == o.g && b == o.b;
    }
    constexpr bool operator!=(const Rgb& o) const noexcept {
        return !(*this == o);
    }
};

class MascotRenderer {
public:
    static constexpr int kPixelWidth = 24;
    static constexpr int kPixelHeight = 24;
    static constexpr int kCols = 24;
    static constexpr int kCharRows = 12;

    // Exact canonical YAVER mascot colors (matches assets/yaver.svg)
    static constexpr Rgb kPunkPink{255, 42, 157};      // #FF2A9D
    static constexpr Rgb kPunkPinkHi{255, 120, 201};   // #FF78C9
    static constexpr Rgb kPunkPinkDark{196, 0, 110};   // #C4006E

    static constexpr Rgb kNeonGreen{57, 255, 20};      // #39FF14
    static constexpr Rgb kNeonGreenHi{124, 255, 79};   // #7CFF4F
    static constexpr Rgb kNeonGreenDark{22, 184, 0};   // #16B800

    static constexpr Rgb kEyeOrange{255, 122, 0};      // #FF7A00
    static constexpr Rgb kEyeGold{255, 209, 102};      // #FFD166
    static constexpr Rgb kEyeDeep{224, 78, 0};         // #E04E00

    static constexpr Rgb kSclera{255, 248, 238};       // #FFF8EE
    static constexpr Rgb kOutline{13, 17, 23};         // #0D1117
    static constexpr Rgb kBadgeBg{17, 22, 29};         // #11161D
    static constexpr Rgb kCollarBg{21, 32, 40};        // #152028
    static constexpr Rgb kAlertAmber{255, 183, 3};     // #FFB703
    static constexpr Rgb kShieldRed{255, 36, 66};      // #FF2442
    static constexpr Rgb kShieldDark{139, 0, 24};      // #8B0018

    static std::string_view state_caption(MascotState state) noexcept;

    // Returns kCharRows (12) strings, each kCols (24) visible cells using UTF-8
    // half-block characters (▀, █) with 24-bit TrueColor ANSI escape sequences.
    static std::vector<std::string> render_frame(uint64_t tick, float voice_level, MascotState state);
};

} // namespace yaver::tui
