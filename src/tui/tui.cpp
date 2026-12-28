#include "tui/tui.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace yaver::tui {

namespace {

volatile sig_atomic_t g_sigwinch = 0;
volatile sig_atomic_t g_tty_active = 0;
termios g_saved_termios{};
bool g_atexit_registered = false;
bool g_sigterm_installed = false;
bool g_sighup_installed = false;
struct sigaction g_prev_sigterm{};
struct sigaction g_prev_sighup{};

constexpr const char kExitSeq[] = "\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[0m\x1b[?1049l";
constexpr size_t kExitSeqLen = sizeof(kExitSeq) - 1;

void handle_sigwinch(int) noexcept {
    g_sigwinch = 1;
}

void restore_tty_async_safe() noexcept {
    if (!g_tty_active) return;
    g_tty_active = 0;
    std::atomic_signal_fence(std::memory_order_seq_cst);

    size_t rem = kExitSeqLen;
    const char* p = kExitSeq;
    while (rem > 0) {
        const ssize_t w = ::write(STDOUT_FILENO, p, rem);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        p += w;
        rem -= static_cast<size_t>(w);
    }
    ::tcsetattr(STDIN_FILENO, TCSANOW, &g_saved_termios);
}

void restore_tty_atexit() noexcept {
    restore_tty_async_safe();
}

void handle_fatal_term_signal(int sig) noexcept {
    const int saved_errno = errno;
    restore_tty_async_safe();

    const struct sigaction* prev = (sig == SIGTERM && g_sigterm_installed) ? &g_prev_sigterm :
                                   (sig == SIGHUP  && g_sighup_installed)  ? &g_prev_sighup  : nullptr;
    if (prev && !(prev->sa_flags & SA_SIGINFO) &&
        prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN &&
        prev->sa_handler != handle_fatal_term_signal) {
        prev->sa_handler(sig);
        errno = saved_errno;
        return;
    }

    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    ::sigaction(sig, &dfl, nullptr);
    ::raise(sig);
    errno = saved_errno;
}

void install_tty_safety_handlers() noexcept {
    if (!g_atexit_registered) {
        if (std::atexit(restore_tty_atexit) == 0) {
            g_atexit_registered = true;
        }
    }

    struct sigaction old_act{};
    struct sigaction new_act{};
    new_act.sa_handler = handle_fatal_term_signal;
    sigemptyset(&new_act.sa_mask);
    new_act.sa_flags = 0;

    if (!g_sigterm_installed && ::sigaction(SIGTERM, nullptr, &old_act) == 0 &&
        old_act.sa_handler != SIG_IGN) {
        if (::sigaction(SIGTERM, &new_act, &g_prev_sigterm) == 0) {
            g_sigterm_installed = true;
        }
    }
    if (!g_sighup_installed && ::sigaction(SIGHUP, nullptr, &old_act) == 0 &&
        old_act.sa_handler != SIG_IGN) {
        if (::sigaction(SIGHUP, &new_act, &g_prev_sighup) == 0) {
            g_sighup_installed = true;
        }
    }
}

void remove_tty_safety_handlers() noexcept {
    if (g_sigterm_installed) {
        ::sigaction(SIGTERM, &g_prev_sigterm, nullptr);
        g_sigterm_installed = false;
    }
    if (g_sighup_installed) {
        ::sigaction(SIGHUP, &g_prev_sighup, nullptr);
        g_sighup_installed = false;
    }
}

// Palette (matches assets/yaver.svg & canonical brand colors)
constexpr const char* kReset = "\x1b[0m";
constexpr const char* kBold = "\x1b[1m";
constexpr const char* kDim = "\x1b[2m";

constexpr const char* kFgGreen = "\x1b[38;2;57;255;20m";       // #39FF14
constexpr const char* kFgGreenSoft = "\x1b[38;2;124;255;79m"; // #7CFF4F
constexpr const char* kFgPink = "\x1b[38;2;255;42;157m";      // #FF2A9D
constexpr const char* kFgPinkSoft = "\x1b[38;2;255;120;201m"; // #FF78C9
constexpr const char* kFgOrange = "\x1b[38;2;255;122;0m";     // #FF7A00
constexpr const char* kFgAmber = "\x1b[38;2;255;183;3m";      // #FFB703
constexpr const char* kFgGold = "\x1b[38;2;255;209;102m";     // #FFD166
constexpr const char* kFgCyan = "\x1b[38;2;86;212;255m";      // #56D4FF
constexpr const char* kFgRed = "\x1b[38;2;255;36;66m";        // #FF2442
constexpr const char* kFgText = "\x1b[38;2;230;237;243m";     // #E6EDF3
constexpr const char* kFgMuted = "\x1b[38;2;139;148;158m";    // #8B949E
constexpr const char* kFgBorder = "\x1b[38;2;48;64;78m";      // #30404E
constexpr const char* kFgDark = "\x1b[38;2;13;17;23m";        // #0D1117

constexpr const char* kBgPlate = "\x1b[48;2;17;22;29m";       // #11161D
constexpr const char* kBgHeader = "\x1b[48;2;19;26;35m";      // #131A23
constexpr const char* kBgPinkBadge = "\x1b[48;2;255;42;157m"; // #FF2A9D
constexpr const char* kBgGreenTint = "\x1b[48;2;18;46;24m";   // #122E18
constexpr const char* kBgRedTint = "\x1b[48;2;56;18;24m";     // #381218
constexpr const char* kBgShield = "\x1b[48;2;46;10;18m";      // #2E0A12
constexpr const char* kBgCode = "\x1b[48;2;22;28;36m";        // #161C24
constexpr const char* kBgModal = "\x1b[48;2;20;27;36m";       // #141B24
constexpr const char* kBgComposer = "\x1b[48;2;22;30;40m";    // #161E28

constexpr std::array<const char*, 16> kSlashCommands = {
    "/help", "/kb", "/popup", "/cpu", "/voice", "/loop", "/lora", "/ml",
    "/docs", "/memory", "/sandbox", "/bridge", "/net", "/status", "/quit", "/feedback"
};

// Advance one UTF-8 character byte count (minimum 1)
size_t utf8_char_len(std::string_view s, size_t pos) noexcept {
    if (pos >= s.size()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) return 2;
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) return 3;
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) return 4;
    return 1;
}

uint32_t decode_utf8(std::string_view s, size_t pos, size_t len) noexcept {
    if (len == 1) return static_cast<unsigned char>(s[pos]);
    if (len == 2) {
        return ((static_cast<unsigned char>(s[pos]) & 0x1Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
    }
    if (len == 3) {
        return ((static_cast<unsigned char>(s[pos]) & 0x0Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
    }
    if (len == 4) {
        return ((static_cast<unsigned char>(s[pos]) & 0x07u) << 18) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
    }
    return 0;
}

// Terminal column width of a Unicode codepoint (Turkish diacritics = 1, box/blocks = 1, CJK/emoji = 2)
int cp_width(uint32_t cp) noexcept {
    if (cp == 0 || cp < 0x20 || cp == 0x7F) return 0;
    if (cp >= 0x0300 && cp <= 0x036F) return 0; // combining diacritics
    if (cp >= 0x1100 && (cp <= 0x115F ||
        (cp >= 0x2E80 && cp <= 0xA4CF && cp != 0x303F) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE10 && cp <= 0xFE19) ||
        (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) ||
        (cp >= 0x1F300 && cp <= 0x1FAFF))) {
        return 2;
    }
    return 1;
}

// Split plain text into lines on '\n' (stripping '\r')
std::vector<std::string_view> split_lines(std::string_view s) {
    std::vector<std::string_view> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t nl = s.find('\n', pos);
        if (nl == std::string_view::npos) {
            std::string_view ln = s.substr(pos);
            if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
            out.push_back(ln);
            break;
        }
        std::string_view ln = s.substr(pos, nl - pos);
        if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
        out.push_back(ln);
        pos = nl + 1;
    }
    return out;
}

// UTF-8 aware greedy word-wrap for plain text
std::vector<std::string> wrap_utf8(std::string_view text, int max_cols) {
    std::vector<std::string> out;
    max_cols = std::max(4, max_cols);

    for (std::string_view raw_line : split_lines(text)) {
        if (raw_line.empty()) {
            out.emplace_back();
            continue;
        }
        size_t pos = 0;
        while (pos < raw_line.size()) {
            int col = 0;
            size_t end = pos;
            size_t last_space = std::string_view::npos;
            while (end < raw_line.size()) {
                const size_t clen = utf8_char_len(raw_line, end);
                const uint32_t cp = decode_utf8(raw_line, end, clen);
                const int w = cp_width(cp);
                if (col + w > max_cols) break;
                if (cp == ' ' || cp == '\t') last_space = end;
                col += w;
                end += clen;
            }
            if (end == pos) {
                // Force forward progress on wide char
                const size_t clen = utf8_char_len(raw_line, end);
                out.emplace_back(raw_line.substr(pos, clen));
                pos += clen;
                continue;
            }
            if (end < raw_line.size() && last_space != std::string_view::npos && last_space > pos) {
                out.emplace_back(raw_line.substr(pos, last_space - pos));
                pos = last_space + 1;
            } else {
                out.emplace_back(raw_line.substr(pos, end - pos));
                pos = end;
            }
        }
    }
    return out;
}

// Lightweight syntax highlighter for code fences (C++, Python, Bash, JSON)
std::string highlight_code_line(std::string_view line) {
    const std::string_view trimmed = [&]() {
        size_t s = 0;
        while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
        return line.substr(s);
    }();
    if (trimmed.starts_with("//") || trimmed.starts_with("#")) {
        return std::string(kFgMuted) + std::string(line) + kReset;
    }

    static constexpr std::array<std::string_view, 28> kKeywords = {
        "int", "float", "double", "void", "bool", "char", "auto", "const", "constexpr",
        "class", "struct", "enum", "return", "if", "else", "for", "while", "switch",
        "case", "break", "continue", "namespace", "using", "def", "import", "from",
        "true", "false"
    };

    std::string out;
    out.reserve(line.size() + 32);
    size_t i = 0;
    while (i < line.size()) {
        const char c = line[i];
        if (c == '"' || c == '\'') {
            const char q = c;
            size_t j = i + 1;
            while (j < line.size()) {
                if (line[j] == '\\' && j + 1 < line.size()) { j += 2; continue; }
                if (line[j] == q) { ++j; break; }
                ++j;
            }
            out.append(kFgGold);
            out.append(line.substr(i, j - i));
            out.append(kFgText);
            i = j;
            continue;
        }
        if (c == '/' && i + 1 < line.size() && line[i + 1] == '/') {
            out.append(kFgMuted);
            out.append(line.substr(i));
            break;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) &&
            (i == 0 || !std::isalnum(static_cast<unsigned char>(line[i - 1])))) {
            size_t j = i;
            while (j < line.size() && (std::isalnum(static_cast<unsigned char>(line[j])) || line[j] == '.')) ++j;
            out.append(kFgOrange);
            out.append(line.substr(i, j - i));
            out.append(kFgText);
            i = j;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t j = i;
            while (j < line.size() && (std::isalnum(static_cast<unsigned char>(line[j])) || line[j] == '_')) ++j;
            const std::string_view word = line.substr(i, j - i);
            bool is_kw = false;
            for (const auto kw : kKeywords) {
                if (word == kw) { is_kw = true; break; }
            }
            if (is_kw) {
                out.append(kFgPinkSoft);
                out.append(word);
                out.append(kFgText);
            } else {
                out.append(word);
            }
            i = j;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

std::string render_bar(float value, int width, const char* active_sgr, const char* empty_sgr) {
    value = std::clamp(value, 0.0f, 1.0f);
    const int filled = std::clamp(static_cast<int>(std::lround(value * static_cast<float>(width))), 0, width);
    std::string out;
    out.reserve(static_cast<size_t>(width) * 16 + 32);
    out.append(active_sgr);
    for (int i = 0; i < filled; ++i) out.append("\xE2\x96\x88"); // █
    out.append(empty_sgr);
    for (int i = filled; i < width; ++i) out.append("\xE2\x96\x91"); // ░
    out.append(kReset);
    return out;
}

std::string repeat_str(std::string_view s, int count) {
    if (count <= 0) return {};
    std::string out;
    out.reserve(s.size() * static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) out.append(s);
    return out;
}

void write_all_stdout(const char* data, size_t len) noexcept {
    size_t rem = len;
    const char* p = data;
    while (rem > 0) {
        const ssize_t w = ::write(STDOUT_FILENO, p, rem);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        p += w;
        rem -= static_cast<size_t>(w);
    }
}

} // namespace

YaverTui::YaverTui()
    : last_anim_tp_(std::chrono::steady_clock::now()) {
    wakeup_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
}

YaverTui::~YaverTui() {
    stop();
    if (wakeup_fd_ >= 0) {
        ::close(wakeup_fd_);
        wakeup_fd_ = -1;
    }
}

void YaverTui::wake() noexcept {
    if (wakeup_fd_ >= 0) {
        const uint64_t one = 1;
        const ssize_t r = ::write(wakeup_fd_, &one, sizeof(one));
        (void)r;
    }
}

int YaverTui::utf8_visual_width(std::string_view text) noexcept {
    int width = 0;
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
            i += 2;
            while (i < text.size() && !(text[i] >= 0x40 && text[i] <= 0x7E)) ++i;
            if (i < text.size()) ++i;
            continue;
        }
        const size_t clen = utf8_char_len(text, i);
        const uint32_t cp = decode_utf8(text, i, clen);
        width += cp_width(cp);
        i += clen;
    }
    return width;
}

std::string YaverTui::pad_or_clip_ansi(std::string_view s, int target_cols) {
    if (target_cols <= 0) return {};
    std::string out;
    out.reserve(s.size() + static_cast<size_t>(target_cols) + 16);

    int col = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            const size_t start = i;
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
            if (i < s.size()) ++i;
            out.append(s.substr(start, i - start));
            continue;
        }
        const size_t clen = utf8_char_len(s, i);
        const uint32_t cp = decode_utf8(s, i, clen);
        const int w = cp_width(cp);
        if (col + w > target_cols) break;
        out.append(s.substr(i, clen));
        col += w;
        i += clen;
    }

    if (col < target_cols) {
        out.append(kReset);
        out.append(static_cast<size_t>(target_cols - col), ' ');
    }
    out.append(kReset);
    return out;
}

void YaverTui::query_terminal_size(int& cols, int& rows) const noexcept {
    cols = 120;
    rows = 36;
    struct winsize ws{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    }
}

bool YaverTui::start() {
    if (active_) return true;
    if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) return false;

    if (!orig_termios_) orig_termios_ = new termios{};
    if (::tcgetattr(STDIN_FILENO, orig_termios_) != 0) return false;

    termios raw = *orig_termios_;
    raw.c_iflag &= static_cast<tcflag_t>(~(BRKINT | ICRNL | INPCK | ISTRIP | IXON));
    raw.c_oflag &= static_cast<tcflag_t>(~(OPOST));
    raw.c_cflag |= static_cast<tcflag_t>(CS8);
    raw.c_lflag &= static_cast<tcflag_t>(~(ECHO | ICANON | IEXTEN | ISIG));
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;

    if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return false;

    has_orig_termios_ = true;
    g_saved_termios = *orig_termios_;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    g_tty_active = 1;
    install_tty_safety_handlers();

    struct sigaction sa{};
    sa.sa_handler = handle_sigwinch;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGWINCH, &sa, nullptr);

    // Enter alternate screen buffer, hide cursor, enable SGR mouse wheel reporting
    const char* init_seq = "\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h\x1b[2J\x1b[H";
    write_all_stdout(init_seq, std::strlen(init_seq));

    active_ = true;
    dirty_ = true;
    prev_rows_.clear();
    last_cols_ = 0;
    last_rows_ = 0;
    render_now();
    return true;
}

void YaverTui::stop() {
    // Ctrl-Q ends polling before shutdown restores the terminal.
    if (!has_orig_termios_) {
        if (orig_termios_) {
            delete orig_termios_;
            orig_termios_ = nullptr;
        }
        return;
    }
    g_tty_active = 0;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    write_all_stdout(kExitSeq, kExitSeqLen);

    if (has_orig_termios_ && orig_termios_) {
        ::tcsetattr(STDIN_FILENO, TCSAFLUSH, orig_termios_);
        has_orig_termios_ = false;
    }
    remove_tty_safety_handlers();
    delete orig_termios_;
    orig_termios_ = nullptr;
    active_ = false;
    prev_rows_.clear();
}

void YaverTui::set_telemetry(const TuiTelemetry& t) {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        telemetry_ = t;
    }
    dirty_.store(true, std::memory_order_release);
    wake();
}

TuiTelemetry YaverTui::telemetry() const {
    std::lock_guard<std::mutex> lock(state_mu_);
    return telemetry_;
}

void YaverTui::add_message(ChatMessage msg) {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        messages_.push_back(std::move(msg));
    }
    dirty_.store(true, std::memory_order_release);
    wake();
}

void YaverTui::append_to_last_assistant(std::string_view delta) {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (messages_.empty() || messages_.back().role != MessageRole::ASSISTANT) {
            messages_.push_back({MessageRole::ASSISTANT, "YAVER", std::string(delta), {}, false, {}});
        } else {
            if (cached_message_count_ == messages_.size()) {
                cached_chat_lines_.resize(cached_tail_start_);
                --cached_message_count_;
            }
            messages_.back().content.append(delta);
        }
    }
    dirty_.store(true, std::memory_order_release);
    wake();
}

void YaverTui::toggle_think_blocks() {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        for (auto& m : messages_) {
            if (m.role == MessageRole::THINK) m.collapsed = !m.collapsed;
        }
        cached_chat_width_ = 0;
    }
    dirty_.store(true, std::memory_order_release);
    wake();
}

void YaverTui::clear_messages() {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        messages_.clear();
        cached_chat_width_ = 0;
    }
    scroll_offset_ = 0;
    dirty_.store(true, std::memory_order_release);
    wake();
}

void YaverTui::set_permission_request(const PermissionRequest& req) {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        ++permission_generation_;
        permission_ = req;
    }
    dirty_.store(true, std::memory_order_release);
    wake();
}

void YaverTui::clear_permission_request() {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        permission_ = {};
    }
    dirty_.store(true, std::memory_order_release);
    wake();
}

PermissionRequest YaverTui::permission_request() const {
    std::lock_guard<std::mutex> lock(state_mu_);
    return permission_;
}

void YaverTui::scroll_by(int delta_lines) noexcept {
    scroll_offset_ = std::clamp(scroll_offset_ + delta_lines, 0, last_chat_max_scroll_);
    dirty_.store(true, std::memory_order_release);
}

void YaverTui::set_input_text(std::string text) {
    input_buf_ = std::move(text);
    cursor_byte_ = input_buf_.size();
    dirty_.store(true, std::memory_order_release);
}

bool YaverTui::poll_once(int timeout_ms) {
    if (!active_.load(std::memory_order_acquire)) return false;
    using namespace std::chrono;
    int cadence_ms;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        const bool idle = !permission_.active && telemetry_.mascot_state == MascotState::IDLE &&
                          !telemetry_.busy_streaming && !telemetry_.voice_speaking;
        cadence_ms = idle ? 650 : 110;
    }
    const auto next_frame = last_anim_tp_ + milliseconds(cadence_ms);
    const auto until_frame = ceil<milliseconds>(next_frame - steady_clock::now()).count();
    int clamped_ms = std::min(std::clamp(timeout_ms, 0, 1000),
                              static_cast<int>(std::max<int64_t>(0, until_frame)));

    if (!esc_buf_.empty()) {
        const auto remaining = ceil<milliseconds>(esc_deadline_ - steady_clock::now()).count();
        clamped_ms = std::min(clamped_ms, static_cast<int>(std::max<int64_t>(0, remaining)));
    }
    struct pollfd pfds[2]{};
    nfds_t nfds = 1;
    pfds[0].fd = STDIN_FILENO;
    pfds[0].events = POLLIN;
    if (wakeup_fd_ >= 0) {
        pfds[1].fd = wakeup_fd_;
        pfds[1].events = POLLIN;
        nfds = 2;
    }

    const int pr = ::poll(pfds, nfds, clamped_ms);
    if (pr > 0) {
        if (pfds[0].revents & POLLIN) {
            char buf[256];
            const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
            if (n > 0) handle_input_bytes(buf, static_cast<size_t>(n));
        }
        if (nfds == 2 && (pfds[1].revents & POLLIN)) {
            uint64_t drained = 0;
            const ssize_t r = ::read(wakeup_fd_, &drained, sizeof(drained));
            (void)r;
        }
    }

    if (!esc_buf_.empty() && steady_clock::now() >= esc_deadline_) {
        if (esc_buf_.size() == 1) deny_pending_escape();
        esc_buf_.clear();
    }

    if (g_sigwinch) {
        g_sigwinch = 0;
        dirty_.store(true, std::memory_order_release);
    }

    const auto now = steady_clock::now();
    const bool anim_ticked = now >= next_frame;
    if (anim_ticked) {
        last_anim_tp_ = now;
        ++tick_;
    }

    if (dirty_.load(std::memory_order_acquire) || anim_ticked) {
        render_now();
    }
    return active_.load(std::memory_order_acquire);
}

void YaverTui::render_now() {
    if (!active_.load(std::memory_order_acquire)) return;
    int cols = 120, rows = 36;
    query_terminal_size(cols, rows);
    cols = std::max(24, cols);
    rows = std::max(8, rows);

    const bool resized = (cols != last_cols_ || rows != last_rows_);
    // Updates arriving after this point must survive the current flush.
    dirty_.store(false, std::memory_order_release);
    std::vector<std::string> curr = render_lines(cols, rows);

    std::string frame;
    frame.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows) * 4);
    if (resized) {
        frame.append("\x1b[2J\x1b[H");
        prev_rows_.clear();
        last_cols_ = cols;
        last_rows_ = rows;
    }

    // Differential per-row flush (zero flicker, zero redundant bytes!)
    for (int r = 0; r < rows && r < static_cast<int>(curr.size()); ++r) {
        const bool changed = (static_cast<size_t>(r) >= prev_rows_.size()) ||
                             (prev_rows_[static_cast<size_t>(r)] != curr[static_cast<size_t>(r)]);
        if (changed) {
            char pos[24];
            const int pn = std::snprintf(pos, sizeof(pos), "\x1b[%d;1H", r + 1);
            if (pn > 0) frame.append(pos, static_cast<size_t>(pn));
            frame.append(curr[static_cast<size_t>(r)]);
            frame.append("\x1b[K");
        }
    }

    bool perm_active = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        perm_active = permission_.active;
    }

    if (!perm_active && rows >= 6 && (!frame.empty() || last_cursor_col_ != composer_cursor_col_)) {
        const int cur_col = composer_cursor_col_;
        last_cursor_col_ = cur_col;
        char cpos[40];
        const int cn = std::snprintf(cpos, sizeof(cpos), "\x1b[%d;%dH\x1b[?25h", rows - 1, cur_col);
        if (cn > 0) frame.append(cpos, static_cast<size_t>(cn));
    } else if (perm_active && !frame.empty()) {
        frame.append("\x1b[?25l");
    }

    if (!frame.empty()) {
        write_all_stdout(frame.data(), frame.size());
    }

    prev_rows_ = std::move(curr);
}

void YaverTui::deny_pending_escape() {
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        if (!permission_.active || permission_generation_ != esc_request_) return;
        permission_ = {};
    }
    dirty_ = true;
    if (callbacks_.on_permission_decision) callbacks_.on_permission_decision(false);
}

void YaverTui::handle_input_bytes(const char* buf, size_t n) {
    const std::string before = input_buf_;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        if (!partial_utf8_.empty() && (c & 0xc0) != 0x80) partial_utf8_.clear();
        if (c == 0x03 || c == 0x11) esc_buf_.clear();
        if (!esc_buf_.empty()) {
            esc_buf_.push_back(static_cast<char>(c));
            // Complete CSI sequence when final byte in 0x40..0x7E arrives
            if (esc_buf_.size() >= 3 && esc_buf_[1] == '[') {
                if (c >= 0x40 && c <= 0x7E) {
                    handle_escape_seq(esc_buf_);
                    esc_buf_.clear();
                } else if (esc_buf_.size() > 32) {
                    esc_buf_.clear();
                }
                continue;
            }
            // SS3 function keys (e.g. F2 -> \x1bOQ)
            if (esc_buf_.size() == 3 && esc_buf_[1] == 'O') {
                handle_escape_seq(esc_buf_);
                esc_buf_.clear();
                continue;
            }
            if (esc_buf_.size() >= 2 && esc_buf_[1] != '[' && esc_buf_[1] != 'O') {
                esc_buf_.clear();
                if (esc_request_ != 0) deny_pending_escape();
                else if (!permission_request().active) handle_key_byte(c);
            }
            continue;
        }
        if (c == 0x1b) {
            esc_buf_.push_back('\x1b');
            // A fragmented arrow sequence can start with a read containing only Escape.
            std::lock_guard<std::mutex> lock(state_mu_);
            esc_request_ = permission_.active ? permission_generation_ : 0;
            esc_deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            continue;
        }
        if (c >= 0x80) {
            if (c >= 0xc2 && c <= 0xf4) {
                partial_utf8_.assign(1, static_cast<char>(c));
            } else if (!partial_utf8_.empty() && (c & 0xc0) == 0x80) {
                partial_utf8_.push_back(static_cast<char>(c));
                const auto lead = static_cast<unsigned char>(partial_utf8_[0]);
                const size_t need = lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4);
                if (partial_utf8_.size() == need) {
                    const auto cp = decode_utf8(partial_utf8_, 0, need);
                    if ((need != 3 || cp >= 0x800) && (need != 4 || cp >= 0x10000) &&
                        !(cp >= 0xd800 && cp <= 0xdfff) && cp <= 0x10ffff &&
                        !permission_request().active) {
                        handle_utf8_insert(partial_utf8_);
                    }
                    partial_utf8_.clear();
                }
            }
            continue;
        }
        handle_key_byte(c);
        if (!active_) break;
    }
    if (input_buf_ != before && callbacks_.on_input_change) callbacks_.on_input_change(input_buf_);
}

void YaverTui::handle_escape_seq(std::string_view seq) {
    if (permission_request().active) return;
    // SGR mouse wheel: \x1b[<64;x;yM (up) / \x1b[<65;x;yM (down)
    if (seq.starts_with("\x1b[<64;")) {
        scroll_by(3);
        return;
    }
    if (seq.starts_with("\x1b[<65;")) {
        scroll_by(-3);
        return;
    }
    if (seq == "\x1b[A") { history_prev(); return; }
    if (seq == "\x1b[B") { history_next(); return; }
    if (seq == "\x1b[C") { move_cursor_right(); return; }
    if (seq == "\x1b[D") { move_cursor_left(); return; }
    if (seq == "\x1b[H" || seq == "\x1b[1~" || seq == "\x1bOH") {
        cursor_byte_ = 0; dirty_ = true; return;
    }
    if (seq == "\x1b[F" || seq == "\x1b[4~" || seq == "\x1bOF") {
        cursor_byte_ = input_buf_.size(); dirty_ = true; return;
    }
    if (seq == "\x1b[3~") { delete_curr_char(); return; }
    if (seq == "\x1b[5~") { scroll_by(8); return; }
    if (seq == "\x1b[6~") { scroll_by(-8); return; }
    if (seq == "\x1bOQ" || seq == "\x1b[12~") {
        toggle_hud();
        dirty_ = true;
        return;
    }
}

void YaverTui::handle_key_byte(unsigned char c) {
    // Permission modal intercepts single-key decisions (thread-safe snapshot)
    bool modal_open = false;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        modal_open = permission_.active;
    }
    if (modal_open) {
        if (c == 'a' || c == 'A') {
            clear_permission_request();
            if (callbacks_.on_permission_decision) callbacks_.on_permission_decision(true);
            return;
        }
        if (c == 'd' || c == 'D' || c == 0x1b) {
            clear_permission_request();
            if (callbacks_.on_permission_decision) callbacks_.on_permission_decision(false);
            return;
        }
        if (c == 0x03) { // Ctrl+C denies modal and interrupts cleanly
            clear_permission_request();
            if (callbacks_.on_permission_decision) callbacks_.on_permission_decision(false);
            if (callbacks_.on_interrupt) callbacks_.on_interrupt();
            return;
        }
        if (c == 0x11) { // Ctrl+Q denies modal and quits cleanly
            clear_permission_request();
            active_.store(false, std::memory_order_release);
            if (callbacks_.on_permission_decision) callbacks_.on_permission_decision(false);
            if (callbacks_.on_quit) callbacks_.on_quit();
            return;
        }
        return;
    }

    switch (c) {
        case 0x01: cursor_byte_ = 0; dirty_.store(true, std::memory_order_release); break;                        // Ctrl+A
        case 0x05: cursor_byte_ = input_buf_.size(); dirty_.store(true, std::memory_order_release); break;        // Ctrl+E
        case 0x15: input_buf_.erase(0, cursor_byte_); cursor_byte_ = 0; dirty_.store(true, std::memory_order_release); break; // Ctrl+U
        case 0x0B: input_buf_.erase(cursor_byte_); dirty_.store(true, std::memory_order_release); break;          // Ctrl+K
        case 0x17: delete_prev_word(); break;                                     // Ctrl+W
        case 0x03:                                                                // Ctrl+C
            if (!input_buf_.empty()) {
                input_buf_.clear();
                cursor_byte_ = 0;
                dirty_.store(true, std::memory_order_release);
            } else if (callbacks_.on_interrupt) {
                callbacks_.on_interrupt();
            }
            break;
        case 0x11:                                                                // Ctrl+Q
            active_.store(false, std::memory_order_release);
            if (callbacks_.on_quit) callbacks_.on_quit();
            break;
        case 0x09: autocomplete_slash(); break;                                   // Tab
        case 0x7f:
        case 0x08: delete_prev_char(); break;                                     // Backspace
        case '\r':
        case '\n': {
            if (!input_buf_.empty()) {
                std::string submitted = input_buf_;
                history_.push_back(submitted);
                history_index_ = -1;
                history_draft_.clear();
                input_buf_.clear();
                cursor_byte_ = 0;
                scroll_offset_ = 0;
                dirty_.store(true, std::memory_order_release);
                if (callbacks_.on_submit) callbacks_.on_submit(submitted);
            }
            break;
        }
        default:
            if (c >= 0x20 && c < 0x7f) {
                const char ch = static_cast<char>(c);
                handle_utf8_insert(std::string_view(&ch, 1));
            }
            break;
    }
}

void YaverTui::handle_utf8_insert(std::string_view utf8_bytes) {
    if (utf8_bytes.empty()) return;
    if (cursor_byte_ > input_buf_.size()) cursor_byte_ = input_buf_.size();
    input_buf_.insert(cursor_byte_, utf8_bytes);
    cursor_byte_ += utf8_bytes.size();
    dirty_.store(true, std::memory_order_release);
}

void YaverTui::move_cursor_left() {
    if (cursor_byte_ == 0) return;
    size_t i = cursor_byte_ - 1;
    while (i > 0 && (static_cast<unsigned char>(input_buf_[i]) & 0xC0) == 0x80) --i;
    cursor_byte_ = i;
    dirty_ = true;
}

void YaverTui::move_cursor_right() {
    if (cursor_byte_ >= input_buf_.size()) return;
    cursor_byte_ += utf8_char_len(input_buf_, cursor_byte_);
    dirty_ = true;
}

void YaverTui::delete_prev_char() {
    if (cursor_byte_ == 0) return;
    size_t i = cursor_byte_ - 1;
    while (i > 0 && (static_cast<unsigned char>(input_buf_[i]) & 0xC0) == 0x80) --i;
    input_buf_.erase(i, cursor_byte_ - i);
    cursor_byte_ = i;
    dirty_ = true;
}

void YaverTui::delete_curr_char() {
    if (cursor_byte_ >= input_buf_.size()) return;
    const size_t len = utf8_char_len(input_buf_, cursor_byte_);
    input_buf_.erase(cursor_byte_, len);
    dirty_ = true;
}

void YaverTui::delete_prev_word() {
    if (cursor_byte_ == 0) return;
    size_t start = cursor_byte_;
    while (start > 0 && input_buf_[start - 1] == ' ') --start;
    while (start > 0 && input_buf_[start - 1] != ' ') --start;
    while (start > 0 && (static_cast<unsigned char>(input_buf_[start]) & 0xC0) == 0x80) --start;
    input_buf_.erase(start, cursor_byte_ - start);
    cursor_byte_ = start;
    dirty_ = true;
}

void YaverTui::history_prev() {
    if (history_.empty()) return;
    if (history_index_ == -1) {
        history_draft_ = input_buf_;
        history_index_ = static_cast<int>(history_.size()) - 1;
    } else if (history_index_ > 0) {
        --history_index_;
    }
    input_buf_ = history_[static_cast<size_t>(history_index_)];
    cursor_byte_ = input_buf_.size();
    dirty_ = true;
}

void YaverTui::history_next() {
    if (history_index_ == -1) return;
    if (history_index_ + 1 < static_cast<int>(history_.size())) {
        ++history_index_;
        input_buf_ = history_[static_cast<size_t>(history_index_)];
    } else {
        history_index_ = -1;
        input_buf_ = history_draft_;
    }
    cursor_byte_ = input_buf_.size();
    dirty_ = true;
}

void YaverTui::autocomplete_slash() {
    if (!input_buf_.starts_with("/") || input_buf_.find(' ') != std::string::npos) return;
    for (const char* cmd : kSlashCommands) {
        if (std::string_view(cmd).starts_with(input_buf_)) {
            input_buf_ = std::string(cmd) + " ";
            cursor_byte_ = input_buf_.size();
            dirty_ = true;
            return;
        }
    }
}

std::vector<std::string> YaverTui::build_header(int cols, const TuiTelemetry& tel) const {
    std::vector<std::string> rows;
    rows.reserve(2);

    std::string badges;
    badges += tel.online
        ? std::string(kBgHeader) + kBold + kFgGreen + "[ONLINE]" + kReset
        : std::string(kBgHeader) + kFgAmber + "[OFFLINE]" + kReset;
    badges += " ";
    badges += tel.voice_enabled
        ? std::string(kBgHeader) + kFgGreenSoft + "[VOICE ON]" + kReset
        : std::string(kBgHeader) + kFgMuted + "[VOICE OFF]" + kReset;
    badges += " ";
    badges += (tel.loop_pass >= 2)
        ? std::string(kBgHeader) + kBold + kFgPink + "[LOOP L2]" + kReset
        : std::string(kBgHeader) + kFgCyan + "[LOOP L1]" + kReset;

    char mem_tok[80];
    std::snprintf(mem_tok, sizeof(mem_tok), " [CPU:%s] [MEM %llu] [%.1f t/s]",
                  tel.cpu_mode.empty() ? "bal" : tel.cpu_mode.c_str(),
                  static_cast<unsigned long long>(tel.total_turns),
                  static_cast<double>(tel.tokens_per_sec));
    badges += std::string(kBgHeader) + kFgMuted + mem_tok + kReset;

    std::string left = std::string(kBgHeader) + " " + kBold + kFgGreen + "YAVER" + kReset;
    const std::string tagline = " Yunus's Agent for Verification, Execution and Research";
    const int left_w = utf8_visual_width(left);
    const int badges_w = utf8_visual_width(badges);
    const int tag_w = utf8_visual_width(tagline);
    const int avail_tag = cols - left_w - badges_w - 2;

    std::string top;
    if (avail_tag >= tag_w) {
        const int gap = cols - (left_w + tag_w + badges_w) - 1;
        top = left + kBgHeader + kFgMuted + tagline + repeat_str(" ", gap) + badges + kBgHeader + " " + kReset;
    } else if (avail_tag >= 12) {
        const std::string clipped_tag = tagline.substr(0, static_cast<size_t>(avail_tag - 1)) + "\xE2\x80\xA6";
        const int cw = utf8_visual_width(clipped_tag);
        const int gap = std::max(1, cols - (left_w + cw + badges_w) - 1);
        top = left + kBgHeader + kFgMuted + clipped_tag + repeat_str(" ", gap) + badges + kBgHeader + " " + kReset;
    } else if (left_w + badges_w + 2 <= cols) {
        const int gap = cols - (left_w + badges_w) - 1;
        top = left + kBgHeader + repeat_str(" ", gap) + badges + kBgHeader + " " + kReset;
    } else {
        top = left + kBgHeader + " " + badges;
    }
    rows.push_back(pad_or_clip_ansi(top, cols));

    // Subtle colored hairline separator under header
    const std::string sep = std::string(kFgPink) + repeat_str("━", std::min(12, cols)) +
                            kFgGreen + repeat_str("─", std::max(0, cols - 12)) + kReset;
    rows.push_back(pad_or_clip_ansi(sep, cols));
    return rows;
}

std::vector<std::string> YaverTui::build_hud_rail(int inner_h, const TuiTelemetry& tel, bool perm_active) const {
    constexpr int W = kHudWidth;     // 30 total columns
    constexpr int IW = W - 2;        // 28 inner columns
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(std::max(1, inner_h)));

    auto box_row = [&](std::string_view content) {
        std::string ln = std::string(kFgBorder) + "│" + kReset + kBgPlate +
                         pad_or_clip_ansi(content, IW) + kFgBorder + "│" + kReset;
        out.push_back(pad_or_clip_ansi(ln, W));
    };

    auto divider = [&](std::string_view label, const char* col) {
        const int lw = utf8_visual_width(label);
        const int dashes = std::max(0, IW - lw - 3);
        std::string ln = std::string(kFgBorder) + "├─" + col + kBold + std::string(label) +
                         kReset + kFgBorder + repeat_str("─", dashes) + "─┤" + kReset;
        out.push_back(pad_or_clip_ansi(ln, W));
    };

    // Top border
    out.push_back(pad_or_clip_ansi(std::string(kFgBorder) + "┌─" + kFgPink + kBold + "MASCOT" +
                                   kReset + kFgBorder + repeat_str("─", IW - 8) + "─┐" + kReset, W));

    // 1. Animated 24x24 One-Eyed Punk Alien Mascot (12 rows, frame-cached!)
    const MascotState effective_state = perm_active
        ? MascotState::PERMISSION_WAIT
        : tel.mascot_state;
    const float vlevel = tel.voice_speaking ? tel.voice_level : 0.0f;
    const int vbucket = static_cast<int>(std::lround(std::clamp(vlevel, 0.0f, 1.0f) * 8.0f));
    if (cached_mascot_rows_.empty() ||
        cached_mascot_tick_ != tick_ ||
        cached_mascot_state_ != effective_state ||
        cached_mascot_voice_bucket_ != vbucket) {
        cached_mascot_rows_ = MascotRenderer::render_frame(tick_, vlevel, effective_state);
        cached_mascot_tick_ = tick_;
        cached_mascot_state_ = effective_state;
        cached_mascot_voice_bucket_ = vbucket;
    }
    for (const auto& mr : cached_mascot_rows_) {
        box_row(std::string("  ") + mr + "  ");
    }

    // State caption & live voice equalizer
    const std::string_view cap = MascotRenderer::state_caption(effective_state);
    const char* cap_col = kFgGreen;
    if (effective_state == MascotState::DELETE_BLOCKED) cap_col = kFgRed;
    else if (effective_state == MascotState::PERMISSION_WAIT) cap_col = kFgAmber;
    else if (effective_state == MascotState::LOOPING_L2) cap_col = kFgPink;
    else if (effective_state == MascotState::SPEAKING) cap_col = kFgOrange;
    box_row(std::string(" ") + cap_col + kBold + std::string(cap) + kReset);

    const std::string voice_bar = render_bar(vlevel, 16, kFgOrange, kFgBorder);
    box_row(std::string(" ") + kFgMuted + "VOX " + kReset + voice_bar);

    // 2. Dynamic LoRA Mix (4 horizontal truecolor bars)
    divider("DYNAMIC LoRA", kFgPinkSoft);
    static constexpr std::array<const char*, 4> kLoraLabels = {"tools ", "code  ", "tr-en ", "verify"};
    static constexpr std::array<const char*, 4> kLoraCols = {kFgCyan, kFgGreen, kFgPink, kFgOrange};
    for (size_t i = 0; i < 4; ++i) {
        const float w = std::clamp(tel.lora_weights[i], 0.0f, 1.0f);
        char pct[16];
        std::snprintf(pct, sizeof(pct), "%3d%%", static_cast<int>(std::lround(w * 100.0f)));
        box_row(std::string(" ") + kFgText + kLoraLabels[i] + " " +
                render_bar(w, 14, kLoraCols[i], kFgBorder) + " " + kFgMuted + pct + kReset);
    }

    // 3. Parallel DynamicML (6 plugin indicators + chaos score)
    divider("DYNAMIC ML", kFgGreenSoft);
    for (size_t i = 0; i < 6; i += 2) {
        auto cell = [&](size_t idx) {
            const bool on = tel.ml_plugin_active[idx];
            std::string name = tel.ml_plugin_names[idx];
            if (name.size() > 10) name.resize(10);
            while (name.size() < 10) name.push_back(' ');
            return std::string(on ? kFgGreen : kFgMuted) + (on ? "●" : "○") + " " +
                   std::string(on ? kFgText : kFgMuted) + name + kReset;
        };
        box_row(std::string(" ") + cell(i) + " " + cell(i + 1));
    }
    char chaos_txt[24];
    std::snprintf(chaos_txt, sizeof(chaos_txt), "%.2f", static_cast<double>(tel.chaos_score));
    const char* chaos_col = (tel.chaos_score > 0.7f) ? kFgRed :
                            (tel.chaos_score > 0.4f ? kFgAmber : kFgGreen);
    box_row(std::string(" ") + kFgMuted + "chaos " + render_bar(tel.chaos_score, 14, chaos_col, kFgBorder) +
            " " + chaos_col + chaos_txt + kReset);

    // 4. Continuous Context & Knowledge / Popups
    divider("CONTEXT", kFgOrange);
    const float kv_frac = (tel.kv_cap > 0)
        ? std::clamp(static_cast<float>(tel.kv_used) / static_cast<float>(tel.kv_cap), 0.0f, 1.0f)
        : 0.0f;
    char kv_line[40];
    std::snprintf(kv_line, sizeof(kv_line), " KV %u/%u +%u",
                  tel.kv_used, tel.kv_cap, tel.kv_sinks);
    box_row(std::string(kFgText) + kv_line + kReset);
    box_row(std::string(" ") + render_bar(kv_frac, IW - 2, kFgCyan, kFgBorder));

    char stats1[48];
    std::snprintf(stats1, sizeof(stats1), " turns:%llu  T:%.2f p:%.2f",
                  static_cast<unsigned long long>(tel.total_turns),
                  static_cast<double>(tel.temperature),
                  static_cast<double>(tel.top_p));
    box_row(std::string(kFgMuted) + stats1 + kReset);

    char stats2[48];
    std::snprintf(stats2, sizeof(stats2), " kb:%u pop:%u bg:%llu",
                  tel.kb_docs, tel.open_popups,
                  static_cast<unsigned long long>(tel.bg_ml_ticks));
    box_row(std::string(kFgMuted) + stats2 + kReset);

    char stats3[48];
    std::snprintf(stats3, sizeof(stats3), " sbx:%u brg:%u docs:%u",
                  tel.sandbox_files, tel.bridged_files, tel.living_docs);
    box_row(std::string(kFgMuted) + stats3 + kReset);

    // Fit strictly to inner_h with clean bottom border
    if (inner_h <= 1) {
        return {pad_or_clip_ansi(std::string(kFgBorder) + "└" + repeat_str("─", IW) + "┘" + kReset, W)};
    }
    if (static_cast<int>(out.size()) >= inner_h) {
        out.resize(static_cast<size_t>(inner_h - 1));
    } else {
        while (static_cast<int>(out.size()) < inner_h - 1) {
            box_row("");
        }
    }
    out.push_back(pad_or_clip_ansi(std::string(kFgBorder) + "└" + repeat_str("─", IW) + "┘" + kReset, W));
    return out;
}

const std::vector<std::string>& YaverTui::get_cached_chat_lines_locked(int width) const {
    auto& lines = cached_chat_lines_;
    if (cached_chat_width_ != width) {
        cached_chat_width_ = width;
        cached_message_count_ = 0;
        lines.clear();
    }
    if (cached_message_count_ == messages_.size() && !lines.empty()) return lines;
    if (cached_message_count_ == 0) lines.clear(); // discard the welcome message
    const int content_w = std::max(8, width - 4);

    if (messages_.empty()) {
        lines.push_back(pad_or_clip_ansi("", width));
        lines.push_back(pad_or_clip_ansi(std::string("  ") + kFgGreen + kBold +
            "YAVER Continuous Entity Online." + kReset, width));
        lines.push_back(pad_or_clip_ansi(std::string("  ") + kFgMuted +
            "Type a prompt in English or Turkish, or try /help." + kReset, width));
        return lines;
    }

    for (; cached_message_count_ < messages_.size(); ++cached_message_count_) {
        cached_tail_start_ = lines.size();
        const auto& msg = messages_[cached_message_count_];
        switch (msg.role) {
            case MessageRole::USER: {
                const std::string hdr = std::string(kFgCyan) + "▎ " + kBold +
                    (msg.title.empty() ? "YOU" : msg.title) + kReset +
                    (msg.timestamp.empty() ? "" : std::string("  ") + kFgMuted + msg.timestamp + kReset);
                lines.push_back(pad_or_clip_ansi(hdr, width));
                for (const auto& wl : wrap_utf8(msg.content, content_w)) {
                    lines.push_back(pad_or_clip_ansi(std::string(kFgCyan) + "▎ " + kFgText + wl + kReset, width));
                }
                lines.push_back(pad_or_clip_ansi("", width));
                break;
            }
            case MessageRole::ASSISTANT: {
                const std::string hdr = std::string(kFgGreen) + "┃ " + kBold +
                    (msg.title.empty() ? "YAVER" : msg.title) + kReset +
                    (msg.timestamp.empty() ? "" : std::string("  ") + kFgMuted + msg.timestamp + kReset);
                lines.push_back(pad_or_clip_ansi(hdr, width));

                bool in_code = false;
                for (std::string_view raw : split_lines(msg.content)) {
                    if (raw.starts_with("```")) {
                        in_code = !in_code;
                        const std::string_view lang = in_code ? raw.substr(3) : "";
                        const std::string fence_lbl = in_code
                            ? (std::string("┌─ ") + (lang.empty() ? "code" : std::string(lang)) + " ")
                            : "└────────────────────";
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgGreen) + "┃ " + kFgMuted + fence_lbl + kReset, width));
                        continue;
                    }
                    if (in_code) {
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgGreen) + "┃ " + kBgCode + kFgText + " " +
                            highlight_code_line(raw) + kReset, width));
                        continue;
                    }
                    // Unified diff line highlighting inside assistant prose
                    if (raw.starts_with("+++") || raw.starts_with("---")) {
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgGreen) + "┃ " + kBold + kFgCyan + std::string(raw) + kReset, width));
                    } else if (raw.starts_with("@@")) {
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgGreen) + "┃ " + kFgAmber + std::string(raw) + kReset, width));
                    } else if (raw.starts_with("+")) {
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgGreen) + "┃ " + kBgGreenTint + kFgGreenSoft + std::string(raw) + kReset, width));
                    } else if (raw.starts_with("-")) {
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgGreen) + "┃ " + kBgRedTint + kFgRed + std::string(raw) + kReset, width));
                    } else {
                        for (const auto& wl : wrap_utf8(raw, content_w)) {
                            lines.push_back(pad_or_clip_ansi(
                                std::string(kFgGreen) + "┃ " + kFgText + wl + kReset, width));
                        }
                    }
                }
                lines.push_back(pad_or_clip_ansi("", width));
                break;
            }
            case MessageRole::THINK: {
                if (msg.collapsed) {
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgMuted) + "┆ [think] (collapsed — " +
                        std::to_string(msg.content.size()) + " bytes)" + kReset, width));
                } else {
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgMuted) + "┌─ think ──────────────────" + kReset, width));
                    for (const auto& wl : wrap_utf8(msg.content, content_w - 1)) {
                        lines.push_back(pad_or_clip_ansi(
                            std::string(kFgMuted) + "│ " + kDim + wl + kReset, width));
                    }
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgMuted) + "└──────────────────────────" + kReset, width));
                }
                break;
            }
            case MessageRole::TOOL_CALL:
            case MessageRole::TOOL_RESPONSE: {
                const bool is_call = (msg.role == MessageRole::TOOL_CALL);
                const char* col = is_call ? kFgOrange : kFgCyan;
                const std::string tag = is_call ? "TOOL CALL" : "TOOL RESULT";
                const std::string hdr = msg.title.empty() ? tag : (tag + ": " + msg.title);
                const int bw = std::max(8, width - 2);
                const int dashes = std::max(0, bw - utf8_visual_width(hdr) - 3);
                lines.push_back(pad_or_clip_ansi(
                    std::string(col) + "╭─ " + kBold + hdr + kReset + col + " " + repeat_str("─", dashes) + "╮" + kReset, width));
                for (const auto& wl : wrap_utf8(msg.content, std::max(6, bw - 2))) {
                    lines.push_back(pad_or_clip_ansi(
                        std::string(col) + "│ " + kReset + pad_or_clip_ansi(std::string(kFgText) + wl, bw - 2) +
                        col + " │" + kReset, width));
                }
                lines.push_back(pad_or_clip_ansi(
                    std::string(col) + "╰" + repeat_str("─", bw) + "╯" + kReset, width));
                lines.push_back(pad_or_clip_ansi("", width));
                break;
            }
            case MessageRole::DELETE_SHIELD: {
                const int bw = std::max(10, width - 2);
                const std::string raw_hdr = msg.title.empty() ? "DELETE SHIELD — HARD BLOCKED" : msg.title;
                const int max_hdr_w = std::max(1, bw - 3);
                const std::string hdr = (utf8_visual_width(raw_hdr) > max_hdr_w)
                    ? pad_or_clip_ansi(raw_hdr, max_hdr_w)
                    : raw_hdr;
                const int dashes = std::max(0, bw - utf8_visual_width(hdr) - 3);
                lines.push_back(pad_or_clip_ansi(
                    std::string(kFgRed) + kBold + "┏━ " + hdr + " " + repeat_str("━", dashes) + "┓" + kReset, width));
                for (const auto& wl : wrap_utf8(msg.content, std::max(6, bw - 2))) {
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgRed) + "┃" + kBgShield + " " +
                        pad_or_clip_ansi(std::string(kBgShield) + kFgText + wl, bw - 2) +
                        kBgShield + " " + kReset + kFgRed + "┃" + kReset, width));
                }
                if (!msg.manual_command.empty()) {
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgRed) + "┃" + kBgShield + " " +
                        pad_or_clip_ansi(std::string(kBgShield) + kFgAmber + kBold + "Copy & run manually:", bw - 2) +
                        kBgShield + " " + kReset + kFgRed + "┃" + kReset, width));
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgRed) + "┃" + kBgCode + " " +
                        pad_or_clip_ansi(std::string(kBgCode) + kFgGold + "$ " + msg.manual_command, bw - 2) +
                        kBgCode + " " + kReset + kFgRed + "┃" + kReset, width));
                }
                lines.push_back(pad_or_clip_ansi(
                    std::string(kFgRed) + kBold + "┗" + repeat_str("━", bw) + "┛" + kReset, width));
                lines.push_back(pad_or_clip_ansi("", width));
                break;
            }
            case MessageRole::SYSTEM: {
                for (const auto& wl : wrap_utf8(msg.content, content_w)) {
                    lines.push_back(pad_or_clip_ansi(std::string(kFgMuted) + "· " + wl + kReset, width));
                }
                break;
            }
            case MessageRole::LIVE_MERGE: {
                const std::string hdr = std::string(kFgPink) + "↳ " + kBold +
                    (msg.title.empty() ? "LIVE FOLLOW-UP MERGED" : msg.title) + kReset +
                    (msg.timestamp.empty() ? "" : std::string("  ") + kFgMuted + msg.timestamp + kReset);
                lines.push_back(pad_or_clip_ansi(hdr, width));
                for (const auto& wl : wrap_utf8(msg.content, content_w)) {
                    lines.push_back(pad_or_clip_ansi(
                        std::string(kFgPink) + "↳ " + kFgCyan + wl + kReset, width));
                }
                lines.push_back(pad_or_clip_ansi("", width));
                break;
            }
        }
    }
    return lines;
}

std::vector<std::string> YaverTui::build_composer(int cols, const TuiTelemetry& tel) const {
    std::vector<std::string> rows;
    rows.reserve(3);

    // Top separator line (shows live merge readiness while streaming!)
    if (tel.busy_streaming) {
        const std::string live_lbl = " ⚡ LIVE STEERING READY — type follow-up & Enter to merge directly into active task ";
        const int lw = utf8_visual_width(live_lbl);
        const int rem = std::max(0, cols - lw);
        rows.push_back(pad_or_clip_ansi(
            std::string(kFgPink) + kBold + live_lbl + kReset + kFgBorder + repeat_str("─", rem) + kReset, cols));
    } else {
        rows.push_back(pad_or_clip_ansi(
            std::string(kFgBorder) + repeat_str("─", cols) + kReset, cols));
    }

    // Active input line (UTF-8 safe display slice around cursor)
    const int max_input_w = std::max(8, cols - 7);
    std::string_view display_input = input_buf_;
    if (utf8_visual_width(display_input) > max_input_w) {
        // Show tail ending near cursor
        size_t end = std::min(cursor_byte_, input_buf_.size());
        size_t start = end;
        int w = 0;
        while (start > 0) {
            size_t prev = start - 1;
            while (prev > 0 && (static_cast<unsigned char>(input_buf_[prev]) & 0xC0) == 0x80) --prev;
            const uint32_t cp = decode_utf8(input_buf_, prev, start - prev);
            const int cw = cp_width(cp);
            if (w + cw > max_input_w) break;
            w += cw;
            start = prev;
        }
        display_input = std::string_view(input_buf_.data() + start, end - start);
    }

    const std::string prompt_glyph = tel.busy_streaming
        ? (std::string(kBold) + kFgPink + "⚡❯ ")
        : (std::string(kBold) + kFgGreen + "❯ ");
    const size_t start_byte = static_cast<size_t>(display_input.data() - input_buf_.data());
    const auto before_cursor = display_input.substr(0, cursor_byte_ - start_byte);
    composer_cursor_col_ = std::min(cols, 2 + utf8_visual_width(prompt_glyph) + utf8_visual_width(before_cursor));
    const std::string prompt_line = std::string(kBgComposer) + " " + prompt_glyph +
                                    kReset + kBgComposer + kFgText + std::string(display_input) + kReset;
    rows.push_back(pad_or_clip_ansi(prompt_line, cols));

    // Slash command hint bar (highlights matching prefix)
    std::string hints = std::string(kBgHeader) + " ";
    const bool filtering = input_buf_.starts_with("/") && input_buf_.find(' ') == std::string::npos;
    for (const char* cmd : kSlashCommands) {
        const bool hit = filtering && std::string_view(cmd).starts_with(input_buf_);
        hints += hit
            ? (std::string(kBgHeader) + kBold + kFgPink + cmd + kReset + kBgHeader + " ")
            : (std::string(kBgHeader) + kFgMuted + cmd + kReset + kBgHeader + " ");
    }
    rows.push_back(pad_or_clip_ansi(hints, cols));
    return rows;
}

void YaverTui::overlay_permission_modal(std::vector<std::string>& frame, int cols, int rows,
                                        const PermissionRequest& perm) const {
    if (!perm.active || cols < 24 || rows < 10) return;

    const int modal_w = std::min(cols - 4, 72);
    const int inner_w = modal_w - 4;
    std::vector<std::string> box;

    const std::string title = " PERMISSION REQUIRED · " + perm.action_type + " ";
    const int td = std::max(0, modal_w - 2 - utf8_visual_width(title) - 1);
    box.push_back(pad_or_clip_ansi(
        std::string(kBgModal) + kBold + kFgAmber + "┏━" + title + repeat_str("━", td) + "┓" + kReset, modal_w));

    auto mrow = [&](std::string_view text) {
        box.push_back(pad_or_clip_ansi(
            std::string(kBgModal) + kFgAmber + "┃ " + kReset +
            kBgModal + pad_or_clip_ansi(text, inner_w) +
            kBgModal + kFgAmber + " ┃" + kReset, modal_w));
    };

    mrow(std::string(kBgModal) + kFgMuted + "Target: " + kFgText + kBold + perm.target_path);
    mrow(std::string(kBgModal) + kFgBorder + repeat_str("─", inner_w));

    const int max_prev_lines = std::max(2, std::min(10, rows - 10));
    int shown = 0;
    for (std::string_view pl : split_lines(perm.preview)) {
        if (shown >= max_prev_lines) {
            mrow(std::string(kBgModal) + kFgMuted + "... (preview truncated)");
            break;
        }
        if (pl.starts_with("+")) {
            mrow(std::string(kBgGreenTint) + kFgGreenSoft + std::string(pl));
        } else if (pl.starts_with("-")) {
            mrow(std::string(kBgRedTint) + kFgRed + std::string(pl));
        } else if (pl.starts_with("@@")) {
            mrow(std::string(kBgModal) + kFgCyan + std::string(pl));
        } else {
            mrow(std::string(kBgModal) + kFgText + std::string(pl));
        }
        ++shown;
    }

    mrow(std::string(kBgModal) + kFgBorder + repeat_str("─", inner_w));
    mrow(std::string(kBgModal) + kBold + kFgGreen + "[A] Allow Once" + kReset +
         kBgModal + "    " + kBold + kFgRed + "[D] Deny" + kReset +
         kBgModal + kFgMuted + "    (single key)" + kReset);
    box.push_back(pad_or_clip_ansi(
        std::string(kBgModal) + kBold + kFgAmber + "┗" + repeat_str("━", modal_w - 2) + "┛" + kReset, modal_w));

    const int start_row = std::max(2, (rows - static_cast<int>(box.size())) / 2);
    const int start_col = std::max(0, (cols - modal_w) / 2);

    // Paint centered modal rows cleanly over the frame (preserving right/left margins cleanly)
    for (size_t i = 0; i < box.size(); ++i) {
        const int fr = start_row + static_cast<int>(i);
        if (fr < 0 || fr >= rows || fr >= static_cast<int>(frame.size())) break;
        const std::string left_pad = std::string(static_cast<size_t>(start_col), ' ');
        const int right_w = std::max(0, cols - start_col - modal_w);
        const std::string right_pad = std::string(static_cast<size_t>(right_w), ' ');
        frame[static_cast<size_t>(fr)] = pad_or_clip_ansi(
            std::string(kBgPlate) + left_pad + box[i] + kBgPlate + right_pad + kReset, cols);
    }
}

std::vector<std::string> YaverTui::render_lines(int cols, int rows) const {
    cols = std::max(20, cols);
    rows = std::max(6, rows);

    TuiTelemetry tel;
    PermissionRequest perm;
    std::vector<std::string> visible_chat;
    int total_chat = 0;
    int start_idx = 0;

    const bool show_hud = hud_visible_ && (cols >= kHudMinWidth);
    const int chat_w = show_hud ? std::max(20, cols - kHudWidth - 1) : cols;
    const int body_h = std::max(1, rows - 5); // 2 header + 3 composer

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        tel = telemetry_;
        perm = permission_;
        const auto& all_chat = get_cached_chat_lines_locked(chat_w);
        total_chat = static_cast<int>(all_chat.size());
        const int max_scroll = std::max(0, total_chat - body_h);
        last_chat_max_scroll_ = max_scroll;
        const int eff_scroll = std::clamp(scroll_offset_, 0, max_scroll);
        const int end_idx = total_chat - eff_scroll;
        start_idx = std::max(0, end_idx - body_h);
        visible_chat.reserve(static_cast<size_t>(body_h));
        for (int r = 0; r < body_h; ++r) {
            const int ci = start_idx + r;
            if (ci >= 0 && ci < total_chat) {
                visible_chat.push_back(all_chat[static_cast<size_t>(ci)]);
            } else {
                visible_chat.push_back(pad_or_clip_ansi("", chat_w));
            }
        }
    }

    const std::vector<std::string> header = build_header(cols, tel);
    const std::vector<std::string> composer = build_composer(cols, tel);
    std::vector<std::string> hud = show_hud ? build_hud_rail(body_h, tel, perm.active) : std::vector<std::string>{};

    std::vector<std::string> frame;
    frame.reserve(static_cast<size_t>(rows));

    for (const auto& h : header) frame.push_back(h);

    for (int r = 0; r < body_h; ++r) {
        const std::string& chat_ln = visible_chat[static_cast<size_t>(r)];
        if (show_hud) {
            const std::string hud_ln = (r < static_cast<int>(hud.size()))
                ? hud[static_cast<size_t>(r)]
                : pad_or_clip_ansi("", kHudWidth);
            frame.push_back(pad_or_clip_ansi(chat_ln + " " + hud_ln, cols));
        } else {
            frame.push_back(pad_or_clip_ansi(chat_ln, cols));
        }
    }

    for (const auto& c : composer) frame.push_back(c);

    // Guarantee exact row count
    while (static_cast<int>(frame.size()) < rows) frame.push_back(pad_or_clip_ansi("", cols));
    if (static_cast<int>(frame.size()) > rows) frame.resize(static_cast<size_t>(rows));

    if (perm.active) {
        overlay_permission_modal(frame, cols, rows, perm);
    }

    return frame;
}

std::string YaverTui::render_snapshot_ansi(int cols, int rows) const {
    const auto lines = render_lines(cols, rows);
    std::string out;
    size_t est = 0;
    for (const auto& ln : lines) est += ln.size() + 1;
    out.reserve(est);
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) out.push_back('\n');
        out.append(lines[i]);
    }
    return out;
}

} // namespace yaver::tui
