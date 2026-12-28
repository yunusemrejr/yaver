#include "tools/tool_runtime.hpp"

#include "tools/doc_reader.hpp"
#include "tools/proc_util.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fnmatch.h>
#include <fstream>
#include <list>
#include <netdb.h>
#include <netinet/in.h>
#include <regex>
#include <set>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unordered_map>

namespace yaver::tools {

namespace fs = std::filesystem;

namespace {

constexpr uint64_t kSandboxCpuSec = 15;
constexpr uint64_t kSandboxAsBytes = 1024ULL * 1024ULL * 1024ULL; // 1 GiB
constexpr uint64_t kSandboxFsizeBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB
constexpr int kSandboxMaxTimeoutSec = 20;

std::string lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
    }
    return out;
}

std::string trim_sv(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

std::string basename_str(std::string_view path) {
    const size_t slash = path.find_last_of('/');
    return std::string(slash == std::string_view::npos ? path : path.substr(slash + 1));
}

bool read_file_all(const std::string& path, std::string& out, size_t max_bytes = 4 * 1024 * 1024) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.clear();
    char buf[8192];
    while (in && out.size() < max_bytes) {
        const size_t want = std::min(sizeof(buf), max_bytes - out.size());
        in.read(buf, static_cast<std::streamsize>(want));
        const auto got = in.gcount();
        if (got <= 0) break;
        out.append(buf, static_cast<size_t>(got));
    }
    return true;
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        const size_t nl = text.find('\n', start);
        if (nl == std::string_view::npos) {
            lines.emplace_back(text.substr(start));
            break;
        }
        lines.emplace_back(text.substr(start, nl - start));
        start = nl + 1;
    }
    return lines;
}

// Splits a shell command into pipeline/sequence segments while respecting quotes.
std::vector<std::string> split_shell_segments(std::string_view cmd) {
    std::vector<std::string> segs;
    std::string cur;
    bool in_s = false;
    bool in_d = false;
    bool esc = false;
    auto flush = [&]() {
        const std::string t = trim_sv(cur);
        if (!t.empty()) segs.push_back(t);
        cur.clear();
    };
    for (size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (esc) {
            cur.push_back(c);
            esc = false;
            continue;
        }
        if (c == '\\' && !in_s) {
            cur.push_back(c);
            esc = true;
            continue;
        }
        if (c == '\'' && !in_d) {
            in_s = !in_s;
            cur.push_back(c);
            continue;
        }
        if (c == '"' && !in_s) {
            in_d = !in_d;
            cur.push_back(c);
            continue;
        }
        if (!in_s && !in_d) {
            if (c == ';' || c == '\n') {
                flush();
                continue;
            }
            if (c == '|') {
                flush();
                if (i + 1 < cmd.size() && cmd[i + 1] == '|') ++i;
                continue;
            }
            if (c == '&') {
                if (i + 1 < cmd.size() && cmd[i + 1] == '&') {
                    flush();
                    ++i;
                    continue;
                }
                flush();
                continue;
            }
        }
        cur.push_back(c);
    }
    flush();
    return segs;
}

// Tokenizes one shell segment into unquoted argv words.
std::vector<std::string> tokenize_shell_words(std::string_view seg) {
    std::vector<std::string> words;
    std::string cur;
    bool in_tok = false;
    bool in_s = false;
    bool in_d = false;
    bool esc = false;
    for (size_t i = 0; i < seg.size(); ++i) {
        const char c = seg[i];
        if (esc) {
            cur.push_back(c);
            esc = false;
            in_tok = true;
            continue;
        }
        if (c == '\\' && !in_s) {
            esc = true;
            in_tok = true;
            continue;
        }
        if (c == '\'' && !in_d) {
            in_s = !in_s;
            in_tok = true;
            continue;
        }
        if (c == '"' && !in_s) {
            in_d = !in_d;
            in_tok = true;
            continue;
        }
        if (!in_s && !in_d && std::isspace(static_cast<unsigned char>(c))) {
            if (in_tok) {
                words.push_back(std::move(cur));
                cur.clear();
                in_tok = false;
            }
            continue;
        }
        cur.push_back(c);
        in_tok = true;
    }
    if (in_tok) words.push_back(std::move(cur));
    return words;
}

// Extracts $(...) and `...` command substitutions outside single quotes.
std::vector<std::string> extract_command_subs(std::string_view cmd) {
    std::vector<std::string> subs;
    bool in_s = false;
    bool esc = false;
    for (size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (esc) { esc = false; continue; }
        if (c == '\\' && !in_s) { esc = true; continue; }
        if (c == '\'') { in_s = !in_s; continue; }
        if (in_s) continue;
        if (c == '$' && i + 1 < cmd.size() && cmd[i + 1] == '(') {
            int depth = 1;
            size_t j = i + 2;
            while (j < cmd.size() && depth > 0) {
                if (cmd[j] == '(') ++depth;
                else if (cmd[j] == ')') --depth;
                ++j;
            }
            if (j > i + 2) {
                subs.emplace_back(cmd.substr(i + 2, j - i - 2 - (depth == 0 ? 1 : 0)));
            }
        } else if (c == '`') {
            const size_t end = cmd.find('`', i + 1);
            if (end != std::string_view::npos) {
                subs.emplace_back(cmd.substr(i + 1, end - i - 1));
                i = end;
            }
        }
    }
    return subs;
}

bool is_env_assignment(std::string_view w) {
    const size_t eq = w.find('=');
    if (eq == std::string_view::npos || eq == 0) return false;
    if (!(std::isalpha(static_cast<unsigned char>(w[0])) || w[0] == '_')) return false;
    for (size_t i = 1; i < eq; ++i) {
        const unsigned char c = static_cast<unsigned char>(w[i]);
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

size_t skip_command_wrappers(const std::vector<std::string>& words) {
    size_t idx = 0;
    while (idx < words.size()) {
        if (is_env_assignment(words[idx])) {
            ++idx;
            continue;
        }
        const std::string cmd = lower_ascii(basename_str(words[idx]));
        if (cmd == "sudo" || cmd == "env" || cmd == "command" || cmd == "builtin" ||
            cmd == "exec" || cmd == "nohup" || cmd == "nice" || cmd == "ionice" ||
            cmd == "time" || cmd == "stdbuf" || cmd == "setsid") {
            ++idx;
            while (idx < words.size() && !words[idx].empty() && words[idx][0] == '-') {
                const std::string& flag = words[idx];
                if (flag == "--") { ++idx; break; }
                // Skip single option argument for common wrapper flags (-u user, -n 10, -i, etc.).
                if (flag == "-u" || flag == "-g" || flag == "-C" || flag == "-n" || flag == "-o" || flag == "-e") {
                    ++idx;
                }
                ++idx;
            }
            continue;
        }
        if (cmd == "timeout") {
            ++idx;
            while (idx < words.size() && !words[idx].empty() && words[idx][0] == '-') ++idx;
            if (idx < words.size()) ++idx; // duration arg
            continue;
        }
        break;
    }
    return idx;
}

bool has_word(std::string_view hay, std::string_view word) {
    size_t pos = 0;
    while ((pos = hay.find(word, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || !(std::isalnum(static_cast<unsigned char>(hay[pos - 1])) || hay[pos - 1] == '_');
        const size_t end = pos + word.size();
        const bool right_ok = (end == hay.size()) || !(std::isalnum(static_cast<unsigned char>(hay[end])) || hay[end] == '_');
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

bool contains_script_delete(std::string_view code) {
    const std::string low = lower_ascii(code);
    if (has_word(low, "unlink") || has_word(low, "rmdir") || has_word(low, "rmtree") ||
        has_word(low, "remove_tree") || has_word(low, "removedirs") || has_word(low, "remove_all")) {
        return true;
    }
    static constexpr const char* kPatterns[] = {
        "os.remove", "shutil.rmtree", "file::path",
        "fs.rm(", "fs.rmsync", "fs.promises.rm",
        "file.delete", "fileutils.rm", "std::filesystem::remove",
        "std::remove(", "import remove", "subprocess", "os.system",
    };
    for (const char* p : kPatterns) {
        if (low.find(p) != std::string::npos) {
            if (std::string_view(p) == "subprocess" || std::string_view(p) == "os.system") {
                // Only block subprocess/os.system when paired with delete keywords.
                if (low.find("rm ") != std::string::npos || low.find("'rm'") != std::string::npos ||
                    low.find("\"rm\"") != std::string::npos || low.find("shred") != std::string::npos ||
                    low.find("git clean") != std::string::npos || low.find("reset --hard") != std::string::npos) {
                    return true;
                }
                continue;
            }
            return true;
        }
    }
    return false;
}

bool check_command_recursive(std::string_view command, int depth, std::string& reason_out) {
    if (depth > 4) {
        reason_out = "Blocked overly nested shell command (exceeded DeleteShield recursion depth limit)";
        return true;
    }
    const std::string trimmed = trim_sv(command);
    if (trimmed.empty()) return false;

    // Inspect command substitutions $(...) and `...` recursively.
    for (const auto& sub : extract_command_subs(trimmed)) {
        if (check_command_recursive(sub, depth + 1, reason_out)) return true;
    }

    const auto segs = split_shell_segments(trimmed);
    for (const auto& seg : segs) {
        const auto words = tokenize_shell_words(seg);
        if (words.empty()) continue;

        const size_t ci = skip_command_wrappers(words);
        if (ci >= words.size()) {
            // Bare truncation idiom like `: > file` or `> file` handled below.
            continue;
        }

        const std::string base = lower_ascii(basename_str(words[ci]));

        // Block direct destructive binaries unconditionally.
        static const std::set<std::string> kBlockedBins = {
            "rm", "unlink", "rmdir", "shred", "wipe", "srm", "truncate",
            "wipefs", "fdisk", "sfdisk", "parted", "gdisk", "blkdiscard",
        };
        if (kBlockedBins.find(base) != kBlockedBins.end() || base.rfind("mkfs", 0) == 0) {
            reason_out = "Blocked destructive command '" + base + "'";
            return true;
        }

        // Check `xargs ... rm/unlink/rmdir/shred/truncate`.
        if (base == "xargs") {
            for (size_t j = ci + 1; j < words.size(); ++j) {
                const std::string arg_base = lower_ascii(basename_str(words[j]));
                if (kBlockedBins.find(arg_base) != kBlockedBins.end()) {
                    reason_out = "Blocked destructive xargs target '" + arg_base + "'";
                    return true;
                }
            }
        }

        // Check `find ... -delete` or `-exec rm`.
        if (base == "find") {
            for (size_t j = ci + 1; j < words.size(); ++j) {
                const std::string low_a = lower_ascii(words[j]);
                if (low_a == "-delete") {
                    reason_out = "Blocked destructive 'find -delete'";
                    return true;
                }
                if ((low_a == "-exec" || low_a == "-execdir" || low_a == "-ok" || low_a == "-okdir") &&
                    j + 1 < words.size()) {
                    const std::string target = lower_ascii(basename_str(words[j + 1]));
                    if (kBlockedBins.find(target) != kBlockedBins.end()) {
                        reason_out = "Blocked destructive 'find " + low_a + " " + target + "'";
                        return true;
                    }
                }
            }
        }

        // Check `git clean`, `git reset --hard`, `git rm`, `git branch -D`.
        if (base == "git") {
            size_t sub_i = ci + 1;
            while (sub_i < words.size() && !words[sub_i].empty() && words[sub_i][0] == '-') {
                if (words[sub_i] == "-C" || words[sub_i] == "-c") ++sub_i;
                ++sub_i;
            }
            if (sub_i < words.size()) {
                const std::string gsub = lower_ascii(words[sub_i]);
                if (gsub == "clean" || gsub == "rm") {
                    reason_out = "Blocked destructive 'git " + gsub + "'";
                    return true;
                }
                if (gsub == "reset") {
                    for (size_t j = sub_i + 1; j < words.size(); ++j) {
                        if (words[j] == "--hard") {
                            reason_out = "Blocked destructive 'git reset --hard'";
                            return true;
                        }
                    }
                }
                if (gsub == "branch") {
                    for (size_t j = sub_i + 1; j < words.size(); ++j) {
                        if (words[j] == "-D") {
                            reason_out = "Blocked destructive 'git branch -D'";
                            return true;
                        }
                    }
                }
            }
        }

        // Check `dd ... of=...`.
        if (base == "dd") {
            for (size_t j = ci + 1; j < words.size(); ++j) {
                if (lower_ascii(words[j]).rfind("of=", 0) == 0) {
                    reason_out = "Blocked destructive 'dd of='";
                    return true;
                }
            }
        }

        // Check `cp /dev/null <target>` truncation idiom.
        if (base == "cp" && ci + 2 < words.size() && words[ci + 1] == "/dev/null") {
            reason_out = "Blocked destructive truncation via 'cp /dev/null'";
            return true;
        }

        // Check nested shell invocations (`bash -c "..."`, `sh -c '...'`, `eval ...`).
        if (base == "sh" || base == "bash" || base == "dash" || base == "zsh" || base == "ash") {
            for (size_t j = ci + 1; j < words.size(); ++j) {
                if ((words[j] == "-c" || words[j] == "-lc") && j + 1 < words.size()) {
                    if (check_command_recursive(words[j + 1], depth + 1, reason_out)) return true;
                    break;
                }
            }
        }
        if (base == "eval") {
            std::string joined;
            for (size_t j = ci + 1; j < words.size(); ++j) {
                if (!joined.empty()) joined.push_back(' ');
                joined += words[j];
            }
            if (check_command_recursive(joined, depth + 1, reason_out)) return true;
        }

        // Check scripted delete calls inside interpreter invocations.
        if (base == "python" || base == "python3" || base == "perl" || base == "ruby" ||
            base == "node" || base == "php" || base == "lua") {
            if (contains_script_delete(seg)) {
                reason_out = "Blocked scripted delete inside '" + base + "'";
                return true;
            }
        }
    }

    // Check bare truncation `: > file` or `cat /dev/null > file`.
    const std::string low = lower_ascii(trimmed);
    if (low.find("cat /dev/null >") != std::string::npos ||
        low.find(": >") != std::string::npos ||
        low.find(":>") != std::string::npos) {
        reason_out = "Blocked file truncation redirection idiom";
        return true;
    }
    return false;
}

bool has_unsafe_redirection(std::string_view cmd) {
    bool in_s = false;
    bool in_d = false;
    bool esc = false;
    for (size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (esc) { esc = false; continue; }
        if (c == '\\' && !in_s) { esc = true; continue; }
        if (c == '\'' && !in_d) { in_s = !in_s; continue; }
        if (c == '"' && !in_s) { in_d = !in_d; continue; }
        if (in_s) continue;
        // Backticks and $(...) execute inside double quotes too.
        if (c == '`') return true;
        if (c == '$' && i + 1 < cmd.size() && cmd[i + 1] == '(') return true;
        if (in_d) continue;
        if ((c == '<' || c == '>') && i + 1 < cmd.size() && cmd[i + 1] == '(') return true;
        if (c == '>') {
            // Allow benign `2>&1` and `2>/dev/null` only when terminated by whitespace, delimiter, or EOF.
            if (i > 0 && cmd[i - 1] == '2') {
                const bool left_ok = (i == 1) || std::isspace(static_cast<unsigned char>(cmd[i - 2])) ||
                                     cmd[i - 2] == ';' || cmd[i - 2] == '|' || cmd[i - 2] == '&';
                if (left_ok) {
                    auto is_end_delim = [](char ch) {
                        return std::isspace(static_cast<unsigned char>(ch)) ||
                               ch == ';' || ch == '|' || ch == '&';
                    };
                    const std::string_view tail = cmd.substr(i + 1);
                    if (tail.rfind("&1", 0) == 0 && (tail.size() == 2 || is_end_delim(tail[2]))) {
                        i += 2;
                        continue;
                    }
                    const size_t sp = (tail.rfind(" /dev/null", 0) == 0) ? 1 : 0;
                    if (tail.substr(sp).rfind("/dev/null", 0) == 0) {
                        const size_t after = sp + 9; // strlen("/dev/null")
                        if (after == tail.size() || is_end_delim(tail[after])) {
                            i += after;
                            continue;
                        }
                    }
                }
            }
            return true;
        }
    }
    return false;
}

inline char ascii_lower_ch(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') ? static_cast<char>(u - 'A' + 'a') : static_cast<char>(u);
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower_ch(a[i]) != ascii_lower_ch(b[i])) return false;
    }
    return true;
}

inline bool icontains_ascii(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (needle.size() > hay.size()) return false;
    const size_t limit = hay.size() - needle.size();
    for (size_t i = 0; i <= limit; ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (ascii_lower_ch(hay[i + j]) != ascii_lower_ch(needle[j])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

inline size_t find_html_tag_gt(std::string_view html, size_t start) noexcept {
    char quote = 0;
    for (size_t j = start; j < html.size(); ++j) {
        const char c = html[j];
        if (quote != 0) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return j;
        }
    }
    return html.find('>', start);
}

inline bool istarts_with_close_tag(std::string_view html, size_t pos, std::string_view tag_low) noexcept {
    if (pos + 2 + tag_low.size() > html.size()) return false;
    if (html[pos] != '<' || html[pos + 1] != '/') return false;
    for (size_t k = 0; k < tag_low.size(); ++k) {
        if (ascii_lower_ch(html[pos + 2 + k]) != tag_low[k]) return false;
    }
    if (pos + 2 + tag_low.size() == html.size()) return true;
    const unsigned char next = static_cast<unsigned char>(html[pos + 2 + tag_low.size()]);
    return next == '>' || next == '/' || std::isspace(next) != 0;
}

inline bool istarts_with_open_tag(std::string_view html, size_t pos, std::string_view tag_low) noexcept {
    if (pos + 1 + tag_low.size() > html.size()) return false;
    if (html[pos] != '<') return false;
    for (size_t k = 0; k < tag_low.size(); ++k) {
        if (ascii_lower_ch(html[pos + 1 + k]) != tag_low[k]) return false;
    }
    if (pos + 1 + tag_low.size() == html.size()) return true;
    const unsigned char next = static_cast<unsigned char>(html[pos + 1 + tag_low.size()]);
    return next == '>' || next == '/' || std::isspace(next) != 0;
}

std::string decode_basic_html_entities(std::string_view s) {
    if (s.find('&') == std::string_view::npos) return std::string(s);
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            const size_t semi = s.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 10) {
                const std::string_view ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp") { out.push_back('&'); i = semi; continue; }
                if (ent == "lt") { out.push_back('<'); i = semi; continue; }
                if (ent == "gt") { out.push_back('>'); i = semi; continue; }
                if (ent == "quot") { out.push_back('"'); i = semi; continue; }
                if (ent == "apos" || ent == "#39" || ent == "#x27") { out.push_back('\''); i = semi; continue; }
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string extract_html_attr(std::string_view tag, std::string_view attr) {
    const std::string key = lower_ascii(attr);
    size_t i = 0;
    const size_t n = tag.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
        const size_t kstart = i;
        while (i < n && tag[i] != '=' && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '/') ++i;
        const std::string_view kname = tag.substr(kstart, i - kstart);
        while (i < n && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
        if (i >= n || tag[i] != '=') continue;
        ++i;
        while (i < n && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
        if (i >= n) return "";
        std::string_view val;
        if (tag[i] == '"' || tag[i] == '\'') {
            const char q = tag[i++];
            const size_t vstart = i;
            const size_t vend = tag.find(q, vstart);
            if (vend == std::string_view::npos) return "";
            val = tag.substr(vstart, vend - vstart);
            i = vend + 1;
        } else {
            const size_t vstart = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '>') ++i;
            val = tag.substr(vstart, i - vstart);
        }
        if (iequals_ascii(kname, key)) {
            return decode_basic_html_entities(val);
        }
    }
    return "";
}

bool has_class_token(std::string_view cls, std::string_view token) noexcept {
    size_t i = 0;
    const size_t n = cls.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(cls[i]))) ++i;
        const size_t s = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(cls[i]))) ++i;
        if (i > s && cls.substr(s, i - s) == token) return true;
    }
    return false;
}

bool is_blocked_ipv4_host_order(uint32_t ip) noexcept {
    if ((ip & 0xFF000000u) == 0x00000000u) return true; // 0.0.0.0/8
    if ((ip & 0xFF000000u) == 0x0A000000u) return true; // 10.0.0.0/8
    if ((ip & 0xFF000000u) == 0x7F000000u) return true; // 127.0.0.0/8
    if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return true; // 169.254.0.0/16 (link-local/metadata)
    if ((ip & 0xFFF00000u) == 0xAC100000u) return true; // 172.16.0.0/12
    if ((ip & 0xFFFF0000u) == 0xC0A80000u) return true; // 192.168.0.0/16
    return false;
}

bool is_blocked_ipv6(const struct in6_addr& a) noexcept {
    const uint8_t* b = a.s6_addr;
    bool all_zero = true;
    for (int i = 0; i < 16; ++i) {
        if (b[i] != 0) { all_zero = false; break; }
    }
    if (all_zero) return true; // ::
    bool is_loopback = true;
    for (int i = 0; i < 15; ++i) {
        if (b[i] != 0) { is_loopback = false; break; }
    }
    if (is_loopback && b[15] == 1) return true; // ::1
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return true; // fe80::/10
    if ((b[0] & 0xFEu) == 0xFCu) return true; // fc00::/7 (unique local)
    // IPv4-mapped IPv6 ::ffff:a.b.c.d
    bool v4_mapped = true;
    for (int i = 0; i < 10; ++i) {
        if (b[i] != 0) { v4_mapped = false; break; }
    }
    if (v4_mapped && b[10] == 0xFFu && b[11] == 0xFFu) {
        const uint32_t ip = (static_cast<uint32_t>(b[12]) << 24) |
                            (static_cast<uint32_t>(b[13]) << 16) |
                            (static_cast<uint32_t>(b[14]) << 8) |
                            static_cast<uint32_t>(b[15]);
        return is_blocked_ipv4_host_order(ip);
    }
    return false;
}

bool is_blocked_sockaddr(const struct sockaddr* sa) noexcept {
    if (sa == nullptr) return true;
    if (sa->sa_family == AF_INET) {
        const auto* sin = reinterpret_cast<const struct sockaddr_in*>(sa);
        return is_blocked_ipv4_host_order(ntohl(sin->sin_addr.s_addr));
    }
    if (sa->sa_family == AF_INET6) {
        const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(sa);
        return is_blocked_ipv6(sin6->sin6_addr);
    }
    return false;
}

bool is_basic_http_url(std::string_view url) {
    if (url.size() < 8 || url.size() > 2048) return false;
    if (url.rfind("https://", 0) != 0 && url.rfind("http://", 0) != 0) return false;
    for (unsigned char c : url) {
        if (c <= 0x20u || c == 0x7Fu) return false;
    }
    return true;
}

std::string extract_url_host(std::string_view url) {
    const size_t scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos) return "";
    std::string_view rest = url.substr(scheme_end + 3);
    const size_t auth_end = rest.find_first_of("/?#");
    std::string_view authority = (auth_end == std::string_view::npos) ? rest : rest.substr(0, auth_end);
    const size_t at_pos = authority.rfind('@');
    if (at_pos != std::string_view::npos) {
        authority.remove_prefix(at_pos + 1);
    }
    if (authority.empty()) return "";
    std::string_view host;
    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string_view::npos || rb == 1) return "";
        host = authority.substr(1, rb - 1);
    } else {
        const size_t colon = authority.rfind(':');
        host = (colon == std::string_view::npos) ? authority : authority.substr(0, colon);
    }
    while (!host.empty() && host.back() == '.') host.remove_suffix(1);
    return lower_ascii(host);
}

bool is_safe_url(std::string_view url) {
    if (!is_basic_http_url(url)) return false;
    const std::string host = extract_url_host(url);
    if (host.empty()) return false;

    auto ends_with = [](std::string_view s, std::string_view suf) noexcept {
        return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
    };
    if (host == "localhost" || ends_with(host, ".localhost") ||
        ends_with(host, ".local") || ends_with(host, ".internal")) {
        return false;
    }

    // Check IPv4 (including octal/hex/decimal integer notations via inet_aton).
    struct in_addr v4{};
    if (::inet_aton(host.c_str(), &v4) != 0) {
        if (is_blocked_ipv4_host_order(ntohl(v4.s_addr))) return false;
        return true;
    }
    // Check IPv6 literal.
    struct in6_addr v6{};
    if (::inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
        if (is_blocked_ipv6(v6)) return false;
        return true;
    }

    // Resolve hostname and reject if any resolved address falls in a blocked range.
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) == 0 && res != nullptr) {
        bool blocked = false;
        for (const struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
            if (is_blocked_sockaddr(ai->ai_addr)) {
                blocked = true;
                break;
            }
        }
        ::freeaddrinfo(res);
        if (blocked) return false;
    }
    return true;
}

// Thread-safe in-memory LRU+TTL cache for web_search and web_fetch (5 min TTL, max 64 entries).
class WebTtlCache {
public:
    static constexpr size_t kMaxEntries = 64;
    static constexpr auto kTtl = std::chrono::minutes(5);

    struct Entry {
        std::string output;
        json::Value data;
        std::chrono::steady_clock::time_point expires_at;
    };

    bool get(const std::string& key, std::string& out_output, json::Value& out_data) {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        if (now >= it->second->second.expires_at) {
            lru_.erase(it->second);
            map_.erase(it);
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out_output = it->second->second.output;
        out_data = it->second->second.data;
        return true;
    }

    void put(const std::string& key, const std::string& output, const json::Value& data) {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mu_);
        // Evict expired entries first.
        for (auto it = lru_.begin(); it != lru_.end();) {
            if (now >= it->second.expires_at) {
                map_.erase(it->first);
                it = lru_.erase(it);
            } else {
                ++it;
            }
        }
        auto existing = map_.find(key);
        if (existing != map_.end()) {
            existing->second->second.output = output;
            existing->second->second.data = data;
            existing->second->second.expires_at = now + kTtl;
            lru_.splice(lru_.begin(), lru_, existing->second);
            return;
        }
        while (lru_.size() >= kMaxEntries) {
            map_.erase(lru_.back().first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, Entry{output, data, now + kTtl});
        map_[key] = lru_.begin();
    }

private:
    std::mutex mu_;
    std::list<std::pair<std::string, Entry>> lru_;
    std::unordered_map<std::string, decltype(lru_)::iterator> map_;
};

WebTtlCache& web_cache() {
    static WebTtlCache cache;
    return cache;
}

struct HttpResponse {
    bool spawned = false;
    bool timed_out = false;
    bool truncated = false;
    int curl_exit = -1;
    int http_status = 0;
    std::string content_type;
    std::string body;
    std::string error;
};

HttpResponse curl_http_get(const std::string& url,
                           bool want_content_type = false,
                           std::string_view user_agent = "YAVER/1.0") {
    HttpResponse resp;
    util::ExecOptions eo;
    eo.timeout_ms = 8000;
    eo.max_stdout_bytes = 524288 + 1024;
    eo.max_stderr_bytes = 4096;
    const std::string write_fmt = want_content_type ? "\n%{http_code}\n%{content_type}" : "\n%{http_code}";
    const auto pr = util::run_exec_capture(
        {"curl", "-sSL", "--max-time", "6", "--max-filesize", "524288",
         "--max-redirs", "5", "--proto", "=http,https", "--proto-redir", "=http,https",
         "-A", std::string(user_agent), "-w", write_fmt, "--", url},
        eo);
    resp.spawned = pr.spawned;
    resp.timed_out = pr.timed_out;
    resp.truncated = pr.stdout_truncated;
    resp.curl_exit = pr.exit_code;
    resp.error = trim_sv(pr.stderr_data);

    std::string raw = pr.stdout_data;
    auto parse_code = [](std::string_view s) noexcept -> int {
        if (s.size() != 3) return 0;
        if (!std::isdigit(static_cast<unsigned char>(s[0])) ||
            !std::isdigit(static_cast<unsigned char>(s[1])) ||
            !std::isdigit(static_cast<unsigned char>(s[2]))) {
            return 0;
        }
        return (s[0] - '0') * 100 + (s[1] - '0') * 10 + (s[2] - '0');
    };

    if (!pr.stdout_truncated) {
        if (want_content_type) {
            const size_t nl2 = raw.rfind('\n');
            if (nl2 != std::string::npos) {
                const std::string ct = trim_sv(std::string_view(raw).substr(nl2 + 1));
                const size_t nl1 = raw.rfind('\n', nl2 == 0 ? 0 : nl2 - 1);
                if (nl1 != std::string::npos && nl1 < nl2) {
                    const int code = parse_code(std::string_view(raw).substr(nl1 + 1, nl2 - nl1 - 1));
                    if (code >= 100 && code <= 599) {
                        resp.http_status = code;
                        resp.content_type = ct;
                        raw.resize(nl1);
                    }
                }
            }
        } else {
            const size_t nl = raw.rfind('\n');
            if (nl != std::string::npos) {
                const int code = parse_code(std::string_view(raw).substr(nl + 1));
                if (code >= 100 && code <= 599) {
                    resp.http_status = code;
                    raw.resize(nl);
                }
            }
        }
    }
    resp.body = std::move(raw);
    return resp;
}

std::string detect_ddg_block(int http_status, std::string_view body) {
    if (http_status == 429) return "DuckDuckGo returned HTTP 429 (rate limited)";
    if (http_status == 403) return "DuckDuckGo returned HTTP 403 (forbidden / anti-bot block)";
    if (http_status == 503) return "DuckDuckGo returned HTTP 503 (service unavailable / challenge)";
    if (http_status >= 400) return "DuckDuckGo returned HTTP " + std::to_string(http_status);

    if (icontains_ascii(body, "anomaly-modal") ||
        icontains_ascii(body, "challenge-form") ||
        icontains_ascii(body, "cc=botnet") ||
        icontains_ascii(body, "bots use duckduckgo") ||
        icontains_ascii(body, "please complete the following challenge") ||
        icontains_ascii(body, "unusual traffic") ||
        icontains_ascii(body, "are you a robot") ||
        (icontains_ascii(body, "captcha") && icontains_ascii(body, "duckduckgo"))) {
        return "DuckDuckGo returned an anti-bot CAPTCHA / challenge page";
    }
    return "";
}

struct WebSearchHit {
    std::string title;
    std::string url;
    std::string snippet;
};

std::string url_encode(std::string_view s) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        const bool safe = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                          (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~';
        if (safe) out.push_back(static_cast<char>(c));
        else if (c == ' ') out.push_back('+');
        else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        }
    }
    return out;
}

std::string url_decode(std::string_view s) {
    auto hex = [](unsigned char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + c - 'a';
        if (c >= 'A' && c <= 'F') return 10 + c - 'A';
        return -1;
    };
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size()) {
            const int h = hex(static_cast<unsigned char>(s[i + 1]));
            const int l = hex(static_cast<unsigned char>(s[i + 2]));
            if (h >= 0 && l >= 0) {
                out.push_back(static_cast<char>((h << 4) | l));
                i += 2;
                continue;
            }
            out.push_back(s[i]);
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::string unwrap_ddg_href(std::string href) {
    href = decode_basic_html_entities(href);
    const size_t q = href.find("uddg=");
    if (q != std::string::npos) {
        const size_t start = q + 5;
        const size_t end = href.find('&', start);
        return url_decode(href.substr(start, end == std::string::npos ? std::string::npos : end - start));
    }
    if (href.rfind("//", 0) == 0) return "https:" + href;
    return href;
}

std::vector<WebSearchHit> parse_ddg_results(std::string_view html, int max_results) {
    // Collect start offsets of each per-result container block (`result__body` preferred,
    // falling back to `result` class token excluding `results`/`result--ad`).
    std::vector<size_t> block_starts;
    bool found_body = false;

    auto collect_blocks = [&](bool require_body) {
        block_starts.clear();
        size_t pos = 0;
        while (pos < html.size()) {
            const size_t lt = html.find('<', pos);
            if (lt == std::string_view::npos) break;
            if (istarts_with_open_tag(html, lt, "div")) {
                const size_t gt = find_html_tag_gt(html, lt + 4);
                if (gt == std::string_view::npos) break;
                const std::string_view attrs = html.substr(lt + 4, gt - (lt + 4));
                const std::string cls = extract_html_attr(attrs, "class");
                if (require_body) {
                    if (has_class_token(cls, "result__body")) {
                        block_starts.push_back(lt);
                    }
                } else if (has_class_token(cls, "result") && !has_class_token(cls, "result--ad") &&
                           !has_class_token(cls, "results")) {
                    block_starts.push_back(lt);
                }
                pos = gt + 1;
            } else {
                pos = lt + 1;
            }
        }
    };

    collect_blocks(true);
    if (!block_starts.empty()) {
        found_body = true;
    } else {
        collect_blocks(false);
    }
    (void)found_body;

    std::vector<WebSearchHit> hits;
    for (size_t bi = 0; bi < block_starts.size() && static_cast<int>(hits.size()) < max_results; ++bi) {
        const size_t bstart = block_starts[bi];
        const size_t bend = (bi + 1 < block_starts.size()) ? block_starts[bi + 1] : html.size();
        const std::string_view block = html.substr(bstart, bend - bstart);

        if (icontains_ascii(block.substr(0, std::min<size_t>(block.size(), 256)), "result--ad")) {
            continue;
        }

        std::string title;
        std::string url;
        std::string snippet;

        size_t pos = 0;
        while (pos < block.size()) {
            const size_t lt = block.find('<', pos);
            if (lt == std::string_view::npos) break;

            if (istarts_with_open_tag(block, lt, "a")) {
                const size_t gt = find_html_tag_gt(block, lt + 2);
                if (gt == std::string_view::npos) break;
                const std::string_view attrs = block.substr(lt + 2, gt - (lt + 2));
                const std::string cls = extract_html_attr(attrs, "class");
                const size_t close = block.find("</a>", gt + 1);
                if (close == std::string_view::npos) {
                    pos = gt + 1;
                    continue;
                }
                const std::string_view inner = block.substr(gt + 1, close - (gt + 1));
                pos = close + 4;

                if (url.empty() && has_class_token(cls, "result__a")) {
                    const std::string href = unwrap_ddg_href(extract_html_attr(attrs, "href"));
                    if (href.find("duckduckgo.com/y.js") != std::string::npos) {
                        url.clear();
                        break; // Skip sponsored ad redirect inside container.
                    }
                    if (is_safe_url(href)) {
                        url = href;
                        title = trim_sv(DocReader::strip_html_to_text(inner));
                    }
                } else if (snippet.empty() && has_class_token(cls, "result__snippet")) {
                    snippet = trim_sv(DocReader::strip_html_to_text(inner));
                }
            } else if (snippet.empty() &&
                       (istarts_with_open_tag(block, lt, "div") || istarts_with_open_tag(block, lt, "span"))) {
                const bool is_div = istarts_with_open_tag(block, lt, "div");
                const std::string_view tname = is_div ? "div" : "span";
                const size_t gt = find_html_tag_gt(block, lt + 1 + tname.size());
                if (gt == std::string_view::npos) break;
                const std::string_view attrs = block.substr(lt + 1 + tname.size(), gt - (lt + 1 + tname.size()));
                const std::string cls = extract_html_attr(attrs, "class");
                if (has_class_token(cls, "result__snippet")) {
                    size_t scan = gt + 1;
                    int depth = 1;
                    size_t end_pos = block.size();
                    while (scan < block.size() && depth > 0) {
                        const size_t nlt = block.find('<', scan);
                        if (nlt == std::string_view::npos) break;
                        if (istarts_with_close_tag(block, nlt, tname)) {
                            --depth;
                            if (depth == 0) { end_pos = nlt; break; }
                            const size_t ngt = find_html_tag_gt(block, nlt + 2 + tname.size());
                            scan = (ngt == std::string_view::npos) ? block.size() : ngt + 1;
                        } else if (istarts_with_open_tag(block, nlt, tname)) {
                            const size_t ngt = find_html_tag_gt(block, nlt + 1 + tname.size());
                            if (ngt == std::string_view::npos) break;
                            if (block[ngt - 1] != '/') ++depth;
                            scan = ngt + 1;
                        } else {
                            scan = nlt + 1;
                        }
                    }
                    snippet = trim_sv(DocReader::strip_html_to_text(block.substr(gt + 1, end_pos - (gt + 1))));
                    pos = std::min(block.size(), end_pos + 2 + tname.size());
                } else {
                    pos = gt + 1;
                }
            } else {
                pos = lt + 1;
            }
        }

        if (!url.empty()) {
            hits.push_back(WebSearchHit{std::move(title), std::move(url), std::move(snippet)});
        }
    }
    return hits;
}

bool is_turkish_query(std::string_view q) {
    // Detect UTF-8 Turkish diacritics: ç Ç ğ Ğ ı İ ö Ö ş Ş ü Ü
    static constexpr const char* kTrChars[] = {
        "\xc3\xa7", "\xc3\x87", "\xc4\x9f", "\xc4\x9e",
        "\xc4\xb1", "\xc4\xb0", "\xc3\xb6", "\xc3\x96",
        "\xc5\x9f", "\xc5\x9e", "\xc3\xbc", "\xc3\x9c",
    };
    for (const char* ch : kTrChars) {
        if (q.find(ch) != std::string_view::npos) return true;
    }
    const std::string low = lower_ascii(q);
    static constexpr const char* kTrWords[] = {
        "nedir", "nasil", "kimdir", "nerede", "neden", "hangi", "hakkinda",
        "turkiye", "istanbul", "ankara", "ornek", "ne zaman", "veya", "icin",
    };
    for (const char* w : kTrWords) {
        if (has_word(low, w)) return true;
    }
    return false;
}

std::vector<WebSearchHit> fetch_wikipedia_opensearch(const std::string& query,
                                                     int max_results,
                                                     bool turkish,
                                                     std::string& out_provider) {
    const int limit = std::clamp(max_results, 1, 10);
    const std::string lang = turkish ? "tr" : "en";
    out_provider = lang + ".wikipedia";
    const std::string url = "https://" + lang +
                            ".wikipedia.org/w/api.php?action=opensearch&limit=" +
                            std::to_string(limit) + "&format=json&search=" + url_encode(query);
    const auto resp = curl_http_get(url, false, "YAVER/1.0 (https://github.com/yunusemrejr/yaver)");
    if (!resp.spawned || resp.curl_exit != 0 || resp.http_status >= 400 || resp.body.empty()) {
        return {};
    }
    json::Value root;
    if (!json::parse(resp.body, root, nullptr) || !root.is_array() || root.as_array().size() < 4) {
        return {};
    }
    const auto& titles = root.as_array()[1];
    const auto& descs = root.as_array()[2];
    const auto& urls = root.as_array()[3];
    if (!titles.is_array() || !urls.is_array()) return {};

    std::vector<WebSearchHit> hits;
    const size_t n = std::min({titles.as_array().size(), urls.as_array().size(), static_cast<size_t>(limit)});
    for (size_t i = 0; i < n; ++i) {
        if (!titles.as_array()[i].is_string() || !urls.as_array()[i].is_string()) continue;
        const std::string u = urls.as_array()[i].as_string();
        if (!is_safe_url(u)) continue;
        std::string desc;
        if (descs.is_array() && i < descs.as_array().size() && descs.as_array()[i].is_string()) {
            desc = descs.as_array()[i].as_string();
        }
        hits.push_back(WebSearchHit{titles.as_array()[i].as_string(), u, std::move(desc)});
    }
    return hits;
}

std::vector<WebSearchHit> fetch_searxng_search(std::string base_url,
                                               const std::string& query,
                                               int max_results,
                                               bool& out_attempted) {
    out_attempted = false;
    base_url = trim_sv(base_url);
    if (base_url.empty() || !is_basic_http_url(base_url)) return {};
    while (!base_url.empty() && base_url.back() == '/') base_url.pop_back();
    out_attempted = true;

    const std::string url = base_url + "/search?q=" + url_encode(query) + "&format=json";
    const auto resp = curl_http_get(url, false, "YAVER/1.0");
    if (!resp.spawned || resp.curl_exit != 0 || resp.http_status >= 400 || resp.body.empty()) {
        return {};
    }
    json::Value root;
    if (!json::parse(resp.body, root, nullptr) || !root.is_object() || !root.contains("results")) {
        return {};
    }
    const auto& arr = root["results"];
    if (!arr.is_array()) return {};

    std::vector<WebSearchHit> hits;
    for (const auto& item : arr.as_array()) {
        if (static_cast<int>(hits.size()) >= max_results) break;
        if (!item.is_object()) continue;
        const std::string u = item.get_string("url");
        if (!is_safe_url(u)) continue;
        std::string title = trim_sv(item.get_string("title"));
        std::string content = trim_sv(DocReader::strip_html_to_text(item.get_string("content")));
        hits.push_back(WebSearchHit{std::move(title), u, std::move(content)});
    }
    return hits;
}

// Removes boilerplate/noise elements and prefers <article> or <main> content.
std::string extract_readable_html(std::string_view html) {
    auto strip_boilerplate_tags = [](std::string_view src) -> std::string {
        static constexpr std::array<std::string_view, 9> kNoiseTags = {
            "script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form"
        };
        std::string out;
        out.reserve(src.size());
        size_t i = 0;
        const size_t n = src.size();
        while (i < n) {
            const size_t lt = src.find('<', i);
            if (lt == std::string_view::npos) {
                out.append(src.substr(i));
                break;
            }
            out.append(src.substr(i, lt - i));
            if (lt + 4 <= n && src.substr(lt, 4) == "<!--") {
                const size_t end = src.find("-->", lt + 4);
                i = (end == std::string_view::npos) ? n : end + 3;
                continue;
            }
            std::string_view matched_tag;
            for (std::string_view t : kNoiseTags) {
                if (istarts_with_open_tag(src, lt, t)) {
                    matched_tag = t;
                    break;
                }
            }
            if (!matched_tag.empty()) {
                const size_t gt = find_html_tag_gt(src, lt + 1 + matched_tag.size());
                if (gt == std::string_view::npos) break;
                if (gt > lt && src[gt - 1] == '/') {
                    i = gt + 1;
                    continue;
                }
                int depth = 1;
                size_t scan = gt + 1;
                while (scan < n && depth > 0) {
                    const size_t nlt = src.find('<', scan);
                    if (nlt == std::string_view::npos) { scan = n; break; }
                    if (istarts_with_close_tag(src, nlt, matched_tag)) {
                        --depth;
                        const size_t ngt = find_html_tag_gt(src, nlt + 2 + matched_tag.size());
                        scan = (ngt == std::string_view::npos) ? n : ngt + 1;
                    } else if (istarts_with_open_tag(src, nlt, matched_tag)) {
                        const size_t ngt = find_html_tag_gt(src, nlt + 1 + matched_tag.size());
                        if (ngt == std::string_view::npos) { scan = n; break; }
                        if (ngt > nlt && src[ngt - 1] != '/') ++depth;
                        scan = ngt + 1;
                    } else {
                        scan = nlt + 1;
                    }
                }
                out.push_back('\n');
                i = scan;
                continue;
            }
            const size_t gt = find_html_tag_gt(src, lt + 1);
            if (gt == std::string_view::npos) {
                out.append(src.substr(lt));
                break;
            }
            out.append(src.substr(lt, gt - lt + 1));
            i = gt + 1;
        }
        return out;
    };

    auto pick_best_tag_text = [&](std::string_view cleaned, std::string_view tag_name) -> std::string {
        std::string best_text;
        size_t pos = 0;
        const size_t n = cleaned.size();
        while (pos < n) {
            const size_t lt = cleaned.find('<', pos);
            if (lt == std::string_view::npos) break;
            if (!istarts_with_open_tag(cleaned, lt, tag_name)) {
                pos = lt + 1;
                continue;
            }
            const size_t gt = find_html_tag_gt(cleaned, lt + 1 + tag_name.size());
            if (gt == std::string_view::npos) break;
            if (gt > lt && cleaned[gt - 1] == '/') {
                pos = gt + 1;
                continue;
            }
            int depth = 1;
            size_t scan = gt + 1;
            size_t content_end = n;
            while (scan < n && depth > 0) {
                const size_t nlt = cleaned.find('<', scan);
                if (nlt == std::string_view::npos) break;
                if (istarts_with_close_tag(cleaned, nlt, tag_name)) {
                    --depth;
                    if (depth == 0) {
                        content_end = nlt;
                        const size_t ngt = find_html_tag_gt(cleaned, nlt + 2 + tag_name.size());
                        scan = (ngt == std::string_view::npos) ? n : ngt + 1;
                        break;
                    }
                    const size_t ngt = find_html_tag_gt(cleaned, nlt + 2 + tag_name.size());
                    scan = (ngt == std::string_view::npos) ? n : ngt + 1;
                } else if (istarts_with_open_tag(cleaned, nlt, tag_name)) {
                    const size_t ngt = find_html_tag_gt(cleaned, nlt + 1 + tag_name.size());
                    if (ngt == std::string_view::npos) break;
                    if (ngt > nlt && cleaned[ngt - 1] != '/') ++depth;
                    scan = ngt + 1;
                } else {
                    scan = nlt + 1;
                }
            }
            std::string candidate = DocReader::strip_html_to_text(cleaned.substr(gt + 1, content_end - (gt + 1)));
            if (candidate.size() > best_text.size()) {
                best_text = std::move(candidate);
            }
            pos = scan;
        }
        return best_text;
    };

    const std::string cleaned = strip_boilerplate_tags(html);
    std::string art = pick_best_tag_text(cleaned, "article");
    if (art.size() >= 160) return art;
    std::string main_sec = pick_best_tag_text(cleaned, "main");
    if (main_sec.size() >= 160) return main_sec;
    std::string body_sec = pick_best_tag_text(cleaned, "body");
    if (!body_sec.empty()) return body_sec;
    return DocReader::strip_html_to_text(cleaned);
}

const std::array<std::string_view, 12>& noise_dir_names() noexcept {
    static constexpr std::array<std::string_view, 12> kNoise = {
        ".git", "node_modules", "build", "dist", "target", "__pycache__",
        ".venv", ".cache", ".pytest_cache", ".ruff_cache", ".next", "vendor"
    };
    return kNoise;
}

bool is_noise_dir(std::string_view name) noexcept {
    for (std::string_view d : noise_dir_names()) {
        if (name == d) return true;
    }
    return false;
}

std::set<std::string> noise_dirs_in_path(std::string_view path) {
    std::set<std::string> active;
    std::error_code ec;
    fs::path fp(path);
    for (const auto& part : fp) {
        const std::string s = part.string();
        if (is_noise_dir(s)) active.insert(s);
    }
    return active;
}

const std::string& find_fdfind_bin() {
    static const std::string kBin = []() -> std::string {
        for (const char* p : {"/usr/bin/fdfind", "/usr/local/bin/fdfind", "/usr/bin/fd", "/usr/local/bin/fd"}) {
            if (::access(p, X_OK) == 0) return p;
        }
        return "";
    }();
    return kBin;
}

const std::string& find_rg_bin() {
    static const std::string kBin = []() -> std::string {
        for (const char* p : {"/usr/bin/rg", "/usr/local/bin/rg"}) {
            if (::access(p, X_OK) == 0) return p;
        }
        return "";
    }();
    return kBin;
}

bool has_glob_meta(std::string_view pat) noexcept {
    return pat.find_first_of("*?[") != std::string_view::npos;
}

std::vector<std::string> split_query_tokens(std::string_view q) {
    std::vector<std::string> toks;
    std::string cur;
    for (unsigned char c : q) {
        if (std::isalnum(c)) {
            cur.push_back(static_cast<char>(ascii_lower_ch(static_cast<char>(c))));
        } else if (!cur.empty()) {
            toks.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) toks.push_back(std::move(cur));
    return toks;
}

int fuzzy_subsequence_score(std::string_view needle, std::string_view hay) noexcept {
    if (needle.empty() || hay.empty()) return 0;
    size_t ni = 0;
    int score = 0;
    int consec = 0;
    for (size_t hi = 0; hi < hay.size() && ni < needle.size(); ++hi) {
        if (hay[hi] == needle[ni]) {
            score += 4 + consec * 3;
            if (hi == 0 || hay[hi - 1] == '/' || hay[hi - 1] == '_' || hay[hi - 1] == '-' || hay[hi - 1] == '.') {
                score += 6;
            }
            ++consec;
            ++ni;
        } else {
            consec = 0;
        }
    }
    if (ni < needle.size()) return 0;
    return std::min(score, 180);
}

double score_file_hit(const std::string& full_path,
                      const std::string& root,
                      const std::string& pat_low,
                      const std::vector<std::string>& tokens,
                      int64_t mtime_sec,
                      int64_t now_sec) {
    std::string rel = full_path;
    if (!root.empty() && full_path.rfind(root, 0) == 0) {
        rel = full_path.substr(root.size());
        if (!rel.empty() && rel[0] == '/') rel.erase(0, 1);
    }
    const std::string base_low = lower_ascii(basename_str(full_path));
    const std::string rel_low = lower_ascii(rel);
    const size_t dot = base_low.rfind('.');
    const std::string_view stem_low = (dot != std::string::npos && dot > 0)
                                          ? std::string_view(base_low).substr(0, dot)
                                          : std::string_view(base_low);

    double score = 0.0;
    if (!pat_low.empty() && pat_low != "*") {
        // Strip leading/trailing glob wildcards for similarity scoring.
        std::string_view core = pat_low;
        while (!core.empty() && core.front() == '*') core.remove_prefix(1);
        while (!core.empty() && core.back() == '*') core.remove_suffix(1);
        if (!core.empty()) {
            if (base_low == core) score += 1000.0;
            else if (stem_low == core) score += 850.0;
            else if (base_low.rfind(core, 0) == 0) score += 600.0;
            else if (base_low.find(core) != std::string::npos) score += 400.0;
            else if (rel_low.find(core) != std::string::npos) score += 200.0;
            score += static_cast<double>(fuzzy_subsequence_score(core, base_low));
        }
    }

    if (!tokens.empty()) {
        size_t matched = 0;
        for (const auto& t : tokens) {
            if (base_low.find(t) != std::string::npos) {
                score += 40.0;
                ++matched;
            } else if (rel_low.find(t) != std::string::npos) {
                score += 20.0;
                ++matched;
            }
        }
        score += 250.0 * (static_cast<double>(matched) / static_cast<double>(tokens.size()));
    }

    // Recency bonus (0..30 decaying over 30 days).
    if (mtime_sec > 0 && now_sec >= mtime_sec) {
        const double age_days = static_cast<double>(now_sec - mtime_sec) / 86400.0;
        if (age_days < 30.0) {
            score += 30.0 * (1.0 - age_days / 30.0);
        }
    }

    // Prefer shallower/shorter paths slightly on ties.
    score -= std::min(15.0, static_cast<double>(rel.size()) * 0.05);
    return score;
}

int64_t file_mtime_sec(const std::string& path) noexcept {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return 0;
    return static_cast<int64_t>(st.st_mtime);
}

std::string strip_markdown_fence(std::string_view sv) {
    std::string t = trim_sv(sv);
    if (t.size() >= 6 && t.rfind("```", 0) == 0) {
        const size_t nl = t.find('\n');
        if (nl != std::string::npos) {
            const size_t close = t.rfind("```");
            if (close != std::string::npos && close > nl) {
                return trim_sv(std::string_view(t).substr(nl + 1, close - (nl + 1)));
            }
        }
    }
    return t;
}

// Repairs common 3B model JSON quirks inside <tool_call> payloads:
//  - wrapping markdown code fences
//  - unescaped newlines / tabs / CR / control chars inside quoted strings
//  - trailing commas before '}' or ']'
std::string repair_tool_call_json(std::string_view raw) {
    const std::string unfenced = strip_markdown_fence(raw);
    std::string s1;
    s1.reserve(unfenced.size() + 16);
    bool in_str = false;
    bool esc = false;
    for (size_t i = 0; i < unfenced.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(unfenced[i]);
        if (in_str) {
            if (esc) {
                s1.push_back(static_cast<char>(c));
                esc = false;
            } else if (c == '\\') {
                s1.push_back('\\');
                esc = true;
            } else if (c == '"') {
                s1.push_back('"');
                in_str = false;
            } else if (c == '\n') {
                s1 += "\\n";
            } else if (c == '\r') {
                s1 += "\\r";
            } else if (c == '\t') {
                s1 += "\\t";
            } else if (c < 0x20u) {
                static constexpr char kHex[] = "0123456789abcdef";
                s1 += "\\u00";
                s1.push_back(kHex[(c >> 4) & 0xFu]);
                s1.push_back(kHex[c & 0xFu]);
            } else {
                s1.push_back(static_cast<char>(c));
            }
        } else {
            if (c == '"') in_str = true;
            s1.push_back(static_cast<char>(c));
        }
    }

    // Second pass: drop trailing commas before '}' or ']' outside strings.
    std::string s2;
    s2.reserve(s1.size());
    in_str = false;
    esc = false;
    for (size_t i = 0; i < s1.size(); ++i) {
        const char c = s1[i];
        if (in_str) {
            s2.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') {
            in_str = true;
            s2.push_back(c);
            continue;
        }
        if (c == ',') {
            size_t j = i + 1;
            while (j < s1.size() && std::isspace(static_cast<unsigned char>(s1[j]))) ++j;
            if (j < s1.size() && (s1[j] == '}' || s1[j] == ']')) {
                continue; // Drop trailing comma.
            }
        }
        s2.push_back(c);
    }
    return s2;
}

bool match_file_type_ext(const std::string& path, std::string_view ft) {
    const std::string ext = lower_ascii(fs::path(path).extension().string());
    if (ft == "cpp" || ft == "c++") return ext == ".cpp" || ext == ".cc" || ext == ".cxx" || ext == ".hpp" || ext == ".hh" || ext == ".h";
    if (ft == "c") return ext == ".c" || ext == ".h";
    if (ft == "py" || ft == "python") return ext == ".py" || ext == ".pyi";
    if (ft == "js" || ft == "javascript") return ext == ".js" || ext == ".jsx" || ext == ".mjs" || ext == ".cjs";
    if (ft == "ts" || ft == "typescript") return ext == ".ts" || ext == ".tsx" || ext == ".mts" || ext == ".cts";
    if (ft == "rs" || ft == "rust") return ext == ".rs";
    if (ft == "go") return ext == ".go";
    if (ft == "md" || ft == "markdown") return ext == ".md" || ext == ".markdown";
    if (ft == "json") return ext == ".json" || ext == ".jsonl";
    if (ft == "yaml" || ft == "yml") return ext == ".yaml" || ext == ".yml";
    if (ft == "html") return ext == ".html" || ext == ".htm";
    if (ft == "css") return ext == ".css";
    if (ft == "sh" || ft == "bash") return ext == ".sh" || ext == ".bash";
    return ext == ("." + lower_ascii(ft));
}

std::vector<std::string> sandbox_env(const std::string& sandbox_dir) {
    return {
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "HOME=" + sandbox_dir,
        "TMPDIR=/tmp",
        "LANG=C.UTF-8",
        "LC_ALL=C.UTF-8",
        "TERM=dumb",
        "PYTHONDONTWRITEBYTECODE=1",
    };
}

void append_bwrap_mounts(std::vector<std::string>& argv) {
    argv.push_back("--ro-bind");
    argv.push_back("/usr");
    argv.push_back("/usr");

    for (const char* link_dir : {"/bin", "/lib", "/lib64"}) {
        std::error_code ec;
        if (fs::is_symlink(link_dir, ec)) {
            const auto target = fs::read_symlink(link_dir, ec);
            if (!ec) {
                argv.push_back("--symlink");
                argv.push_back(target.string());
                argv.push_back(link_dir);
            }
        } else if (fs::exists(link_dir, ec)) {
            argv.push_back("--ro-bind");
            argv.push_back(link_dir);
            argv.push_back(link_dir);
        }
    }
    std::error_code ec;
    if (fs::exists("/etc", ec)) {
        argv.push_back("--ro-bind");
        argv.push_back("/etc");
        argv.push_back("/etc");
    }
    argv.push_back("--proc");
    argv.push_back("/proc");
    argv.push_back("--dev");
    argv.push_back("/dev");
    argv.push_back("--tmpfs");
    argv.push_back("/tmp");
}

} // namespace

// ---------- DeleteShield ----------

DeleteCheckResult DeleteShield::check_command(std::string_view command) {
    DeleteCheckResult res;
    std::string reason;
    if (check_command_recursive(command, 0, reason)) {
        res.blocked = true;
        res.reason = std::move(reason);
        res.manual_command = trim_sv(command);
    }
    return res;
}

DeleteCheckResult DeleteShield::check_tool_request(std::string_view tool_name, const json::Value& args) {
    DeleteCheckResult res;
    const std::string t = lower_ascii(tool_name);
    if (t == "delete_file" || t == "remove_file" || t == "rm" || t == "unlink" ||
        t == "rmdir" || t == "shred" || t == "truncate_file") {
        const std::string path = args.get_string("path", "<target>");
        res.blocked = true;
        res.reason = "Tool '" + std::string(tool_name) + "' is forbidden by YAVER's Never-Delete invariant";
        res.manual_command = "rm -i -- '" + path + "'";
        return res;
    }
    if (t == "run_terminal" || t == "sandbox_exec") {
        return check_command(args.get_string("command"));
    }
    return res;
}

// ---------- ToolResult ----------

std::string ToolResult::to_json_string() const {
    json::Value obj = json::Value::make_object();
    obj["ok"] = ok;
    obj["tool"] = tool_name;
    obj["output"] = output;
    if (blocked_delete) {
        obj["blocked_delete"] = true;
        obj["manual_command"] = manual_command;
    }
    if (denied) obj["denied"] = true;
    if (offline) obj["offline"] = true;
    if (data.is_object() && !data.as_object().empty()) {
        obj["data"] = data;
    }
    return json::dump(obj);
}

// ---------- ToolRuntime ----------

const std::array<std::string_view, ToolRuntime::kToolCount>& ToolRuntime::tool_names() noexcept {
    static constexpr std::array<std::string_view, kToolCount> kNames = {
        "web_search",
        "web_fetch",
        "read_document",
        "read_file",
        "list_dir",
        "find_files",
        "grep_text",
        "computer_search",
        "write_file",
        "edit_file",
        "run_terminal",
        "sandbox_exec",
        "bridge_stage",
        "bridge_diff",
        "bridge_apply",
        "memory_search",
        "memory_save_fact",
        "doc_read",
        "doc_append",
        "doc_list",
        "knowledge_search",
        "knowledge_read",
        "yun_search",
        "yun_read",
        "popup_open",
        "popup_update",
        "popup_list",
    };
    return kNames;
}

ToolRuntime::ToolRuntime(ToolRuntimeConfig cfg)
    : memory_(cfg.memory),
      connectivity_(cfg.connectivity),
      knowledge_(cfg.knowledge),
      yun_bridge_(cfg.yun_bridge),
      popup_templates_(cfg.popup_templates),
      popups_(cfg.popups),
      permission_cb_(std::move(cfg.permission_cb)) {
    std::error_code ec;
    const fs::path ws = fs::absolute(cfg.workspace_root.empty() ? "." : cfg.workspace_root, ec);
    workspace_root_ = ec ? cfg.workspace_root : ws.lexically_normal().string();

    if (!cfg.data_dir.empty()) {
        data_dir_ = cfg.data_dir;
    } else if (memory_ != nullptr) {
        data_dir_ = memory_->data_dir();
    } else {
        data_dir_ = memory::JarvisMemory::default_data_dir();
    }
    sandbox_dir_ = (fs::path(data_dir_) / "sandbox").string();
    staged_root_ = (fs::path(sandbox_dir_) / "staged").string();
    const fs::path bridge_dir = fs::path(data_dir_) / "bridge";
    manifest_path_ = (bridge_dir / "manifest.json").string();

    fs::create_directories(sandbox_dir_, ec);
    fs::create_directories(staged_root_, ec);
    fs::create_directories(bridge_dir, ec);
    (void)::chmod(sandbox_dir_.c_str(), 0700);
    (void)::chmod(staged_root_.c_str(), 0700);
    (void)::chmod(bridge_dir.c_str(), 0700);
}

void ToolRuntime::set_permission_callback(PermissionCallback cb) {
    std::lock_guard<std::mutex> lock(perm_mu_);
    permission_cb_ = std::move(cb);
}

bool ToolRuntime::request_permission(const PermissionRequest& req) const {
    PermissionCallback cb;
    {
        std::lock_guard<std::mutex> lock(perm_mu_);
        cb = permission_cb_;
    }
    if (!cb) return false; // Fail-closed: missing callback always denies mutations.
    return cb(req);
}

bool ToolRuntime::is_online() const noexcept {
    return connectivity_ != nullptr && connectivity_->is_online();
}

std::string ToolRuntime::resolve_path(std::string_view p) const {
    if (p.empty()) return workspace_root_;
    fs::path fp(p);
    if (fp.is_relative()) {
        fp = fs::path(workspace_root_) / fp;
    }
    return fp.lexically_normal().string();
}

bool ToolRuntime::create_backup_if_exists(const std::string& path,
                                          std::string& out_backup,
                                          std::string* err) const {
    out_backup.clear();
    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) return true;
    std::string old_bytes;
    if (!read_file_all(path, old_bytes, 64 * 1024 * 1024)) {
        if (err) *err = "failed to read existing file for backup: " + path;
        return false;
    }
    const std::string bak_path = path + ".yaver.bak";
    struct stat st{};
    const mode_t mode = (::stat(path.c_str(), &st) == 0) ? (st.st_mode & 0777) : 0644;
    if (!util::atomic_write_file(bak_path, old_bytes, err, mode)) {
        return false;
    }
    out_backup = bak_path;
    return true;
}

std::vector<ParsedToolCall> ToolRuntime::parse_tool_calls(std::string_view text,
                                                          std::vector<std::string>* errors) {
    static constexpr std::string_view kThinkOpen = "<think>";
    static constexpr std::string_view kThinkClose = "</think>";
    static constexpr std::string_view kOpen = "<tool_call>";
    static constexpr std::string_view kClose = "</tool_call>";

    // Mask out <think>...</think> blocks so example tags in reasoning are not executed.
    std::string filtered;
    filtered.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t t0 = text.find(kThinkOpen, pos);
        if (t0 == std::string_view::npos) {
            filtered.append(text.substr(pos));
            break;
        }
        filtered.append(text.substr(pos, t0 - pos));
        const size_t t1 = text.find(kThinkClose, t0 + kThinkOpen.size());
        if (t1 == std::string_view::npos) {
            break; // Unclosed think block: ignore trailing reasoning.
        }
        pos = t1 + kThinkClose.size();
    }

    std::vector<ParsedToolCall> calls;
    size_t cursor = 0;
    while (cursor < filtered.size()) {
        const size_t s = filtered.find(kOpen, cursor);
        if (s == std::string_view::npos) break;
        const size_t body_start = s + kOpen.size();
        const size_t e = filtered.find(kClose, body_start);
        if (e == std::string_view::npos) {
            if (errors) errors->push_back("unterminated <tool_call> block");
            break;
        }
        const std::string raw = trim_sv(std::string_view(filtered).substr(body_start, e - body_start));
        cursor = e + kClose.size();

        json::Value val;
        std::string jerr;
        if (!json::parse(raw, val, &jerr) || !val.is_object()) {
            const std::string repaired = repair_tool_call_json(raw);
            std::string jerr2;
            if (!json::parse(repaired, val, &jerr2) || !val.is_object()) {
                if (errors) errors->push_back("invalid JSON inside <tool_call>: " + jerr);
                continue;
            }
        }
        const std::string name = val.get_string("name");
        if (name.empty()) {
            if (errors) errors->push_back("<tool_call> missing string field 'name'");
            continue;
        }
        json::Value args = json::Value::make_object();
        if (val.contains("arguments") || val.contains("args")) {
            const auto& a = val.at(val.contains("arguments") ? "arguments" : "args");
            if (a.is_object()) {
                args = a;
            } else if (!a.is_string() ||
                       !(json::parse(a.as_string(), args, nullptr) ||
                         json::parse(repair_tool_call_json(a.as_string()), args, nullptr)) ||
                       !args.is_object()) {
                if (errors) errors->push_back("<tool_call> arguments must be a JSON object");
                continue;
            }
        }
        ParsedToolCall tc;
        tc.name = name;
        tc.arguments = std::move(args);
        tc.raw_json = raw;
        calls.push_back(std::move(tc));
    }
    return calls;
}

bool ToolRuntime::is_read_only_command(std::string_view command) {
    if (DeleteShield::check_command(command).blocked) return false;
    const std::string trimmed = trim_sv(command);
    if (trimmed.empty()) return false;
    if (has_unsafe_redirection(trimmed)) return false;

    static const std::set<std::string> kSafeBins = {
        "ls", "ll", "la", "dir", "pwd", "whoami", "id", "uname", "date", "uptime",
        "hostname", "arch", "nproc", "free", "df", "du", "stat", "file", "readlink",
        "realpath", "basename", "dirname", "wc", "head", "tail", "cat", "nl", "tac",
        "less", "more", "od", "xxd", "hexdump", "strings", "md5sum", "sha1sum",
        "sha256sum", "sha512sum", "cksum", "diff", "cmp", "comm", "uniq", "cut",
        "tr", "paste", "fold", "fmt", "column", "grep", "egrep", "fgrep", "ag",
        "jq", "echo", "printf", "true", "false", "test", "[", "which", "type",
        "printenv", "ps", "pgrep", "ss", "lscpu", "lsblk", "lsusb",
    };

    const auto segs = split_shell_segments(trimmed);
    if (segs.empty()) return false;
    for (const auto& seg : segs) {
        const auto words = tokenize_shell_words(seg);
        if (words.empty()) return false;
        size_t ci = 0;
        while (ci < words.size() && is_env_assignment(words[ci])) ++ci;
        if (ci >= words.size()) return false;

        const std::string base = lower_ascii(basename_str(words[ci]));
        if (kSafeBins.find(base) != kSafeBins.end()) continue;

        if (base == "env") {
            if (ci + 1 == words.size()) continue;
            return false;
        }
        if (base == "command") {
            if (ci + 2 < words.size() && (words[ci + 1] == "-v" || words[ci + 1] == "-V")) continue;
            return false;
        }
        if (base == "rg") {
            bool unsafe = false;
            for (size_t j = ci + 1; j < words.size(); ++j) {
                const std::string& w = words[j];
                if (w == "--") break;
                if (w == "--pre" || w.rfind("--pre=", 0) == 0 ||
                    w == "--pre-glob" || w.rfind("--pre-glob=", 0) == 0) {
                    unsafe = true;
                    break;
                }
            }
            if (!unsafe) continue;
            return false;
        }
        if (base == "sort") {
            bool unsafe = false;
            for (size_t j = ci + 1; j < words.size(); ++j) {
                const std::string& w = words[j];
                if (w == "--") break;
                if (w == "-o" || w.rfind("--output", 0) == 0) {
                    unsafe = true;
                    break;
                }
                if (w.size() >= 2 && w[0] == '-' && w[1] != '-' &&
                    w.find('o', 1) != std::string::npos) {
                    unsafe = true;
                    break;
                }
            }
            if (!unsafe) continue;
            return false;
        }
        if (base == "find") {
            bool unsafe = false;
            for (size_t j = ci + 1; j < words.size(); ++j) {
                const std::string a = lower_ascii(words[j]);
                if (a == "-exec" || a == "-execdir" || a == "-ok" || a == "-okdir" ||
                    a == "-delete" || a == "-fprint" || a == "-fprintf" || a == "-fls") {
                    unsafe = true;
                    break;
                }
            }
            if (!unsafe) continue;
            return false;
        }
        if (base == "git") {
            size_t sub_i = ci + 1;
            bool unsafe = false;
            while (sub_i < words.size() && !words[sub_i].empty() && words[sub_i][0] == '-') {
                const std::string& w = words[sub_i];
                if (w == "-c" || w.rfind("-c", 0) == 0 ||
                    w == "--config-env" || w.rfind("--config-env=", 0) == 0) {
                    unsafe = true;
                    break;
                }
                if (w == "-C") ++sub_i;
                ++sub_i;
            }
            if (unsafe || sub_i >= words.size()) return false;
            const std::string sub = lower_ascii(words[sub_i]);
            if (sub == "status" || sub == "diff" || sub == "log" || sub == "show" ||
                sub == "rev-parse" || sub == "describe" || sub == "ls-files" ||
                sub == "ls-tree" || sub == "blame" || sub == "shortlog" || sub == "grep") {
                continue;
            }
            if (sub == "branch") {
                bool mut = false;
                for (size_t j = sub_i + 1; j < words.size(); ++j) {
                    const auto& w = words[j];
                    if (w == "-d" || w == "-D" || w == "-m" || w == "-M" || w == "-c" || w == "-C" ||
                        w == "--delete" || w == "--move" || w == "--copy" || w == "--set-upstream-to" ||
                        w == "--unset-upstream") {
                        mut = true;
                        break;
                    }
                    if (!w.empty() && w[0] != '-') { mut = true; break; }
                }
                if (!mut) continue;
                return false;
            }
            if (sub == "tag") {
                bool ro = (sub_i + 1 == words.size());
                if (!ro && (words[sub_i + 1] == "-l" || words[sub_i + 1] == "--list")) ro = true;
                if (ro) continue;
                return false;
            }
            if (sub == "remote" && sub_i + 1 < words.size() && words[sub_i + 1] == "-v") {
                continue;
            }
            if (sub == "config" && sub_i + 1 < words.size() &&
                (words[sub_i + 1] == "--get" || words[sub_i + 1] == "--list" || words[sub_i + 1] == "-l")) {
                continue;
            }
            return false;
        }
        if (base == "curl") {
            bool unsafe = false;
            for (size_t j = ci + 1; j < words.size(); ++j) {
                const std::string& w = words[j];
                if (w == "--") break;
                if (w == "-X" || w == "--request") {
                    if (j + 1 >= words.size()) { unsafe = true; break; }
                    const std::string m = lower_ascii(words[++j]);
                    if (m != "get" && m != "head") { unsafe = true; break; }
                } else if (w.rfind("--request=", 0) == 0) {
                    const std::string m = lower_ascii(w.substr(10));
                    if (m != "get" && m != "head") { unsafe = true; break; }
                } else if (w.rfind("--output", 0) == 0 ||
                           w.rfind("--data", 0) == 0 ||
                           w.rfind("--form", 0) == 0 ||
                           w.rfind("--upload-file", 0) == 0 ||
                           w.rfind("--remote-name", 0) == 0 ||
                           w.rfind("--remote-header-name", 0) == 0 ||
                           w.rfind("--dump-header", 0) == 0 ||
                           w.rfind("--cookie-jar", 0) == 0 ||
                           w.rfind("--config", 0) == 0 ||
                           w.rfind("--json", 0) == 0) {
                    unsafe = true;
                    break;
                } else if (w.size() >= 2 && w[0] == '-' && w[1] != '-') {
                    for (size_t k = 1; k < w.size(); ++k) {
                        const char fc = w[k];
                        if (fc == 'o' || fc == 'O' || fc == 'd' || fc == 'F' || fc == 'T' ||
                            fc == 'D' || fc == 'c' || fc == 'K' || fc == 'J') {
                            unsafe = true;
                            break;
                        }
                        if (fc == 'X') {
                            std::string m;
                            if (k + 1 < w.size()) {
                                m = lower_ascii(w.substr(k + 1));
                            } else if (j + 1 < words.size()) {
                                m = lower_ascii(words[++j]);
                            }
                            if (m != "get" && m != "head") {
                                unsafe = true;
                            }
                            break;
                        }
                    }
                    if (unsafe) break;
                }
            }
            if (!unsafe) continue;
            return false;
        }
        return false;
    }
    return true;
}

std::string ToolRuntime::make_unified_diff(std::string_view old_label,
                                           std::string_view new_label,
                                           std::string_view old_text,
                                           std::string_view new_text) {
    if (old_text == new_text) {
        return "";
    }
    const auto a = split_lines(old_text);
    const auto b = split_lines(new_text);

    std::ostringstream oss;
    oss << "--- a/" << old_label << "\n";
    oss << "+++ b/" << new_label << "\n";

    // Trim shared prefix and suffix for crisp compact hunks.
    size_t prefix = 0;
    while (prefix < a.size() && prefix < b.size() && a[prefix] == b[prefix]) ++prefix;
    size_t suffix = 0;
    while (suffix < a.size() - prefix && suffix < b.size() - prefix &&
           a[a.size() - 1 - suffix] == b[b.size() - 1 - suffix]) {
        ++suffix;
    }

    const size_t a_mid = a.size() - prefix - suffix;
    const size_t b_mid = b.size() - prefix - suffix;
    const size_t ctx = 3;
    const size_t ctx_start = prefix > ctx ? prefix - ctx : 0;
    const size_t ctx_end_a = std::min(a.size(), a.size() - suffix + ctx);
    const size_t ctx_end_b = std::min(b.size(), b.size() - suffix + ctx);

    const size_t old_count = ctx_end_a - ctx_start;
    const size_t new_count = ctx_end_b - ctx_start;
    oss << "@@ -" << (ctx_start + 1) << "," << old_count
        << " +" << (ctx_start + 1) << "," << new_count << " @@\n";

    for (size_t i = ctx_start; i < prefix; ++i) oss << " " << a[i] << "\n";

    if (a_mid <= 400 && b_mid <= 400 && (a_mid * b_mid) <= 120000) {
        // Exact LCS diff on the changed middle region.
        const size_t m = a_mid;
        const size_t n = b_mid;
        std::vector<uint16_t> dp((m + 1) * (n + 1), 0);
        auto at = [&](size_t r, size_t c) -> uint16_t& { return dp[r * (n + 1) + c]; };
        for (size_t i = m; i-- > 0;) {
            for (size_t j = n; j-- > 0;) {
                if (a[prefix + i] == b[prefix + j]) at(i, j) = static_cast<uint16_t>(1 + at(i + 1, j + 1));
                else at(i, j) = std::max(at(i + 1, j), at(i, j + 1));
            }
        }
        size_t i = 0;
        size_t j = 0;
        while (i < m && j < n) {
            if (a[prefix + i] == b[prefix + j]) {
                oss << " " << a[prefix + i] << "\n";
                ++i;
                ++j;
            } else if (at(i + 1, j) >= at(i, j + 1)) {
                oss << "-" << a[prefix + i] << "\n";
                ++i;
            } else {
                oss << "+" << b[prefix + j] << "\n";
                ++j;
            }
        }
        while (i < m) { oss << "-" << a[prefix + i++] << "\n"; }
        while (j < n) { oss << "+" << b[prefix + j++] << "\n"; }
    } else {
        for (size_t i = 0; i < a_mid; ++i) oss << "-" << a[prefix + i] << "\n";
        for (size_t j = 0; j < b_mid; ++j) oss << "+" << b[prefix + j] << "\n";
    }

    const size_t suf_start_a = a.size() - suffix;
    for (size_t i = suf_start_a; i < ctx_end_a; ++i) oss << " " << a[i] << "\n";
    return oss.str();
}

bool ToolRuntime::ensure_bwrap_probed() const {
    std::lock_guard<std::mutex> lock(bwrap_mu_);
    if (bwrap_probed_) return bwrap_ok_;
    bwrap_probed_ = true;

    std::error_code ec;
    if (!fs::exists("/usr/bin/bwrap", ec)) {
        bwrap_ok_ = false;
        return false;
    }

    std::vector<std::string> argv = {"/usr/bin/bwrap"};
    append_bwrap_mounts(argv);
    argv.push_back("--bind");
    argv.push_back(sandbox_dir_);
    argv.push_back(sandbox_dir_);
    argv.push_back("--chdir");
    argv.push_back(sandbox_dir_);
    argv.push_back("--unshare-net");
    argv.push_back("--unshare-pid");
    argv.push_back("--unshare-ipc");
    argv.push_back("--unshare-uts");
    argv.push_back("--die-with-parent");
    argv.push_back("--new-session");
    argv.push_back("--");
    argv.push_back("/bin/true");

    util::ExecOptions eo;
    eo.timeout_ms = 3000;
    eo.env_override = sandbox_env(sandbox_dir_);
    const auto r = util::run_exec_capture(argv, eo);
    bwrap_ok_ = (r.spawned && r.exit_code == 0);
    return bwrap_ok_;
}

bool ToolRuntime::is_bwrap_available() const {
    return ensure_bwrap_probed();
}

ToolResult ToolRuntime::execute(const ParsedToolCall& call) {
    return execute(call.name, call.arguments);
}

ToolResult ToolRuntime::execute(std::string_view tool_name, const json::Value& args) {
    const auto shield = DeleteShield::check_tool_request(tool_name, args);
    if (shield.blocked) {
        ToolResult r;
        r.ok = false;
        r.tool_name = std::string(tool_name);
        r.blocked_delete = true;
        r.manual_command = shield.manual_command;
        r.output = "YAVER never deletes files. Review and run this command yourself if intended: " +
                   shield.manual_command;
        r.data["reason"] = shield.reason;
        r.data["manual_command"] = shield.manual_command;
        return r;
    }

    if (tool_name == "web_search") return tool_web_search(args);
    if (tool_name == "web_fetch") return tool_web_fetch(args);
    if (tool_name == "read_document") return tool_read_document(args);
    if (tool_name == "read_file") return tool_read_file(args);
    if (tool_name == "list_dir") return tool_list_dir(args);
    if (tool_name == "find_files") return tool_find_files(args);
    if (tool_name == "grep_text") return tool_grep_text(args);
    if (tool_name == "computer_search") return tool_computer_search(args);
    if (tool_name == "write_file") return tool_write_file(args);
    if (tool_name == "edit_file") return tool_edit_file(args);
    if (tool_name == "run_terminal") return tool_run_terminal(args);
    if (tool_name == "sandbox_exec") return tool_sandbox_exec(args);
    if (tool_name == "bridge_stage") return tool_bridge_stage(args);
    if (tool_name == "bridge_diff") return tool_bridge_diff(args);
    if (tool_name == "bridge_apply") return tool_bridge_apply(args);
    if (tool_name == "memory_search") return tool_memory_search(args);
    if (tool_name == "memory_save_fact") return tool_memory_save_fact(args);
    if (tool_name == "doc_read") return tool_doc_read(args);
    if (tool_name == "doc_append") return tool_doc_append(args);
    if (tool_name == "doc_list") return tool_doc_list(args);
    if (tool_name == "knowledge_search") return tool_knowledge_search(args);
    if (tool_name == "knowledge_read") return tool_knowledge_read(args);
    if (tool_name == "yun_search") return tool_yun_search(args);
    if (tool_name == "yun_read") return tool_yun_read(args);
    if (tool_name == "popup_open") return tool_popup_open(args);
    if (tool_name == "popup_update") return tool_popup_update(args);
    if (tool_name == "popup_list") return tool_popup_list(args);

    ToolResult r;
    r.ok = false;
    r.tool_name = std::string(tool_name);
    r.output = "Unknown tool: " + std::string(tool_name);
    return r;
}

// ---------- Individual tool implementations ----------

ToolResult ToolRuntime::tool_web_search(const json::Value& args) {
    ToolResult r;
    r.tool_name = "web_search";
    const std::string query = trim_sv(args.get_string("query"));
    const int max_results = static_cast<int>(std::clamp<int64_t>(args.get_int("max_results", 5), 1, 15));
    if (query.empty()) {
        r.output = "web_search requires non-empty 'query'";
        return r;
    }
    if (!is_online()) {
        r.offline = true;
        r.output = "OFFLINE: No internet connectivity detected. Skipped web_search for '" + query +
                   "'. Use local memory_search, grep_text, or read_document instead.";
        r.data["offline"] = true;
        return r;
    }

    const std::string cache_key = "S:" + query + "\n" + std::to_string(max_results);
    {
        std::string cached_out;
        json::Value cached_data;
        if (web_cache().get(cache_key, cached_out, cached_data)) {
            r.ok = true;
            r.output = std::move(cached_out);
            r.data = std::move(cached_data);
            r.data["cached"] = true;
            return r;
        }
    }

    std::vector<WebSearchHit> hits;
    std::string provider = "duckduckgo";
    bool ddg_blocked = false;
    std::string block_reason;
    int http_status = 0;

    // 1. Optional user-configured SearXNG JSON API.
    if (const char* searx_env = std::getenv("YAVER_SEARXNG_URL"); searx_env != nullptr && searx_env[0] != '\0') {
        bool attempted = false;
        auto sx_hits = fetch_searxng_search(searx_env, query, max_results, attempted);
        if (attempted && !sx_hits.empty()) {
            hits = std::move(sx_hits);
            provider = "searxng";
        }
    }

    // 2. Primary DuckDuckGo HTML search with per-container parsing & honest block detection.
    if (hits.empty()) {
        const std::string url = "https://html.duckduckgo.com/html/?q=" + url_encode(query);
        const auto resp = curl_http_get(url, false, "YAVER/1.0");
        http_status = resp.http_status;
        if (!resp.spawned || resp.curl_exit != 0) {
            block_reason = "curl failed (exit " + std::to_string(resp.curl_exit) + ")" +
                           (resp.timed_out ? " [timeout]" : "") +
                           (resp.error.empty() ? "" : (": " + resp.error));
        } else {
            block_reason = detect_ddg_block(resp.http_status, resp.body);
            if (!block_reason.empty()) {
                ddg_blocked = true;
            } else {
                hits = parse_ddg_results(resp.body, max_results);
            }
        }
    }

    // 3. Clean public Wikipedia OpenSearch fallback when DDG is empty, blocked, or failed.
    if (hits.empty()) {
        std::string wiki_provider;
        auto wiki_hits = fetch_wikipedia_opensearch(query, max_results, is_turkish_query(query), wiki_provider);
        if (!wiki_hits.empty()) {
            hits = std::move(wiki_hits);
            provider = wiki_provider;
        }
    }

    if (hits.empty() && (!block_reason.empty() || ddg_blocked)) {
        r.ok = false;
        r.data["ddg_blocked"] = ddg_blocked;
        r.data["http_status"] = http_status;
        r.data["block_reason"] = block_reason;
        r.data["provider"] = provider;
        r.output = "web_search unavailable: " + block_reason +
                   " (Wikipedia fallback returned no hits).";
        return r;
    }

    json::Value results = json::Value::make_array();
    std::ostringstream oss;
    if (ddg_blocked && !hits.empty()) {
        oss << "[Note: " << block_reason << "; served via " << provider << " fallback]\n";
    }
    for (size_t i = 0; i < hits.size(); ++i) {
        json::Value item = json::Value::make_object();
        item["title"] = hits[i].title;
        item["url"] = hits[i].url;
        item["snippet"] = hits[i].snippet;
        results.push_back(std::move(item));
        oss << (i + 1) << ". " << hits[i].title << "\n   " << hits[i].url << "\n";
        if (!hits[i].snippet.empty()) oss << "   " << hits[i].snippet << "\n";
    }

    r.ok = true;
    r.data["provider"] = provider;
    r.data["http_status"] = http_status;
    r.data["ddg_blocked"] = ddg_blocked;
    if (!block_reason.empty()) r.data["fallback_reason"] = block_reason;
    r.data["results"] = std::move(results);
    r.data["cached"] = false;
    r.output = hits.empty() ? ("No search results found for: " + query) : oss.str();

    if (!hits.empty()) {
        web_cache().put(cache_key, r.output, r.data);
    }
    return r;
}

ToolResult ToolRuntime::tool_web_fetch(const json::Value& args) {
    ToolResult r;
    r.tool_name = "web_fetch";
    const std::string url = trim_sv(args.get_string("url"));
    const size_t max_bytes = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_bytes", 16384), 256, 262144));
    if (!is_safe_url(url)) {
        r.output = "web_fetch rejected invalid, non-http(s), or private/internal URL";
        return r;
    }
    if (!is_online()) {
        r.offline = true;
        r.output = "OFFLINE: No internet connectivity detected. Skipped web_fetch for '" + url + "'.";
        r.data["offline"] = true;
        return r;
    }

    const std::string cache_key = "F:" + url + "\n" + std::to_string(max_bytes);
    {
        std::string cached_out;
        json::Value cached_data;
        if (web_cache().get(cache_key, cached_out, cached_data)) {
            r.ok = true;
            r.output = std::move(cached_out);
            r.data = std::move(cached_data);
            r.data["cached"] = true;
            return r;
        }
    }

    const auto resp = curl_http_get(url, true, "YAVER/1.0");
    if (!resp.spawned || resp.curl_exit != 0) {
        r.output = "web_fetch curl failed (exit " + std::to_string(resp.curl_exit) + ")" +
                   (resp.timed_out ? " [timeout]" : "") +
                   (resp.error.empty() ? "" : (": " + resp.error));
        return r;
    }

    r.data["url"] = url;
    r.data["http_status"] = resp.http_status;
    if (!resp.content_type.empty()) r.data["content_type"] = resp.content_type;

    if (resp.http_status >= 400) {
        r.ok = false;
        r.output = "web_fetch HTTP " + std::to_string(resp.http_status) + " for " + url;
        return r;
    }

    const std::string low_ct = lower_ascii(resp.content_type);
    const bool is_binary_ct =
        low_ct.rfind("image/", 0) == 0 || low_ct.rfind("audio/", 0) == 0 ||
        low_ct.rfind("video/", 0) == 0 || low_ct.find("application/octet-stream") != std::string::npos ||
        low_ct.find("application/pdf") != std::string::npos || low_ct.find("application/zip") != std::string::npos;
    if (is_binary_ct) {
        r.ok = false;
        r.output = "web_fetch skipped binary Content-Type '" + resp.content_type + "' at " + url;
        return r;
    }

    const std::string_view head = std::string_view(resp.body).substr(0, std::min<size_t>(resp.body.size(), 512));
    const bool looks_html =
        low_ct.find("text/html") != std::string::npos ||
        low_ct.find("application/xhtml+xml") != std::string::npos ||
        icontains_ascii(head, "<!doctype html") ||
        icontains_ascii(head, "<html") ||
        icontains_ascii(head, "<head") ||
        icontains_ascii(head, "<body") ||
        icontains_ascii(head, "<article") ||
        icontains_ascii(head, "<main");

    std::string body = looks_html ? extract_readable_html(resp.body) : resp.body;
    bool trunc = resp.truncated;
    if (body.size() > max_bytes) {
        body.resize(max_bytes);
        trunc = true;
    }
    r.ok = true;
    r.output = std::move(body);
    r.data["is_html"] = looks_html;
    r.data["truncated"] = trunc;
    r.data["cached"] = false;
    web_cache().put(cache_key, r.output, r.data);
    return r;
}

ToolResult ToolRuntime::tool_read_document(const json::Value& args) {
    ToolResult r;
    r.tool_name = "read_document";
    const std::string raw_path = args.get_string("path");
    if (raw_path.empty()) {
        r.output = "read_document requires 'path'";
        return r;
    }
    DocReadOptions opts;
    opts.max_bytes = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_bytes", 65536), 256, 524288));
    opts.page = static_cast<int>(std::max<int64_t>(0, args.get_int("page", 0)));
    const auto doc = DocReader::read(resolve_path(raw_path), opts);
    r.ok = doc.ok;
    r.output = doc.ok ? doc.content : doc.error;
    r.data["format"] = doc.format;
    r.data["metadata"] = doc.metadata;
    r.data["truncated"] = doc.truncated;
    if (!doc.ok) r.data["error"] = doc.error;
    return r;
}

ToolResult ToolRuntime::tool_read_file(const json::Value& args) {
    ToolResult r;
    r.tool_name = "read_file";
    const std::string raw_path = args.get_string("path");
    if (raw_path.empty()) {
        r.output = "read_file requires 'path'";
        return r;
    }
    const std::string path = resolve_path(raw_path);
    std::string content;
    if (!read_file_all(path, content, 2 * 1024 * 1024)) {
        r.output = "Failed to read file: " + path;
        return r;
    }
    const auto lines = split_lines(content);
    const int64_t start_line = std::max<int64_t>(1, args.get_int("start_line", 1));
    const int64_t end_req = args.get_int("end_line", 0);
    const size_t sidx = static_cast<size_t>(start_line - 1);
    const size_t eidx = (end_req <= 0) ? lines.size() : std::min(lines.size(), static_cast<size_t>(end_req));

    std::ostringstream oss;
    size_t out_bytes = 0;
    bool trunc = false;
    for (size_t i = sidx; i < eidx; ++i) {
        const std::string line = std::to_string(i + 1) + ": " + lines[i] + "\n";
        if (out_bytes + line.size() > 65536) {
            trunc = true;
            break;
        }
        oss << line;
        out_bytes += line.size();
    }
    r.ok = true;
    r.output = oss.str();
    r.data["path"] = path;
    r.data["total_lines"] = static_cast<int>(lines.size());
    r.data["truncated"] = trunc;
    return r;
}

ToolResult ToolRuntime::tool_list_dir(const json::Value& args) {
    ToolResult r;
    r.tool_name = "list_dir";
    const std::string path = resolve_path(args.get_string("path", "."));
    const size_t max_entries = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_entries", 200), 1, 1000));
    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_directory(path, ec)) {
        r.output = "Directory not found: " + path;
        return r;
    }
    std::vector<std::string> entries;
    for (const auto& ent : fs::directory_iterator(path, fs::directory_options::skip_permission_denied, ec)) {
        std::string label = ent.path().filename().string();
        if (ent.is_directory(ec)) label.push_back('/');
        entries.push_back(std::move(label));
    }
    std::sort(entries.begin(), entries.end());
    const bool trunc = entries.size() > max_entries;
    if (trunc) entries.resize(max_entries);

    json::Value arr = json::Value::make_array();
    std::ostringstream oss;
    for (const auto& e : entries) {
        arr.push_back(e);
        oss << e << "\n";
    }
    r.ok = true;
    r.output = oss.str();
    r.data["path"] = path;
    r.data["entries"] = std::move(arr);
    r.data["truncated"] = trunc;
    return r;
}

ToolResult ToolRuntime::tool_find_files(const json::Value& args) {
    ToolResult r;
    r.tool_name = "find_files";
    const std::string root_arg = args.contains("root") ? args.get_string("root", ".") : args.get_string("path", ".");
    const std::string root = resolve_path(root_arg);
    const std::string pattern = trim_sv(args.get_string("pattern", "*"));
    const size_t max_results = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_results", 200), 1, 1000));

    std::error_code ec;
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        r.output = "Root directory not found: " + root;
        return r;
    }

    const auto explicit_noise = noise_dirs_in_path(root);
    const bool is_all = pattern.empty() || pattern == "*";
    const bool is_glob = !is_all && has_glob_meta(pattern);
    const size_t fetch_cap = std::clamp<size_t>(max_results * 4, 200, 2000);

    std::vector<std::string> raw_hits;
    bool trunc = false;
    bool used_fd = false;

    const std::string& fd_bin = find_fdfind_bin();
    if (!fd_bin.empty()) {
        std::vector<std::string> argv = {fd_bin, "--type", "f", "--color", "never", "--ignore-case"};
        if (!explicit_noise.empty()) {
            argv.push_back("--no-ignore");
            argv.push_back("--hidden");
        }
        for (std::string_view d : noise_dir_names()) {
            if (explicit_noise.find(std::string(d)) == explicit_noise.end()) {
                argv.push_back("--exclude");
                argv.push_back(std::string(d));
            }
        }
        argv.push_back("--max-results");
        argv.push_back(std::to_string(fetch_cap + 1));
        if (is_glob) {
            argv.push_back("--glob");
        } else if (!is_all) {
            argv.push_back("--fixed-strings");
        }
        argv.push_back("--");
        argv.push_back(is_all ? "" : pattern);
        argv.push_back(util::safe_cli_path(root));

        util::ExecOptions eo;
        eo.timeout_ms = 6000;
        eo.max_stdout_bytes = 512 * 1024;
        eo.max_stderr_bytes = 4096;
        const auto pr = util::run_exec_capture(argv, eo);
        if (pr.spawned && !pr.timed_out && (pr.exit_code == 0 || pr.exit_code == 1)) {
            used_fd = true;
            if (pr.stdout_truncated) trunc = true;
            for (const auto& line : split_lines(pr.stdout_data)) {
                const std::string t = trim_sv(line);
                if (t.empty()) continue;
                raw_hits.push_back(t);
            }
            if (raw_hits.size() > fetch_cap) {
                trunc = true;
                raw_hits.resize(fetch_cap);
            }
        }
    }

    if (!used_fd) {
        const std::string pat_low = lower_ascii(pattern);
        const auto qtoks = is_all ? std::vector<std::string>{} : split_query_tokens(pattern);
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
        fs::recursive_directory_iterator end;
        for (; it != end; it.increment(ec)) {
            if (ec) { ec.clear(); continue; }
            const std::string name = it->path().filename().string();
            if (it->is_directory(ec)) {
                if (is_noise_dir(name) && explicit_noise.find(name) == explicit_noise.end()) {
                    it.disable_recursion_pending();
                }
                continue;
            }
            if (!it->is_regular_file(ec)) continue;
            const std::string full = it->path().string();
            bool matched = false;
            if (is_all) {
                matched = true;
            } else if (is_glob) {
                matched = (::fnmatch(pattern.c_str(), name.c_str(), FNM_CASEFOLD) == 0 ||
                           ::fnmatch(pattern.c_str(), full.c_str(), FNM_CASEFOLD) == 0);
            } else {
                const std::string name_low = lower_ascii(name);
                const std::string full_low = lower_ascii(full);
                if (name_low.find(pat_low) != std::string::npos ||
                    full_low.find(pat_low) != std::string::npos) {
                    matched = true;
                } else if (fuzzy_subsequence_score(pat_low, name_low) > 0) {
                    matched = true;
                } else if (!qtoks.empty()) {
                    bool all_toks = true;
                    for (const auto& t : qtoks) {
                        if (full_low.find(t) == std::string::npos) { all_toks = false; break; }
                    }
                    matched = all_toks;
                }
            }
            if (matched) {
                if (raw_hits.size() >= fetch_cap) {
                    trunc = true;
                    break;
                }
                raw_hits.push_back(full);
            }
        }
    }

    // Smart relevance ranking: exact basename > stem > prefix > token overlap > fuzzy > recency.
    const std::string pat_low = lower_ascii(pattern);
    const auto qtoks = is_all ? std::vector<std::string>{} : split_query_tokens(pattern);
    const int64_t now_sec = util::unix_now_sec();

    struct RankedFile {
        std::string path;
        double score = 0.0;
    };
    std::vector<RankedFile> ranked;
    ranked.reserve(raw_hits.size());
    for (auto& h : raw_hits) {
        const double sc = score_file_hit(h, root, pat_low, qtoks, file_mtime_sec(h), now_sec);
        ranked.push_back(RankedFile{std::move(h), sc});
    }
    std::sort(ranked.begin(), ranked.end(), [](const RankedFile& a, const RankedFile& b) {
        if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
        return a.path < b.path;
    });

    if (ranked.size() > max_results) {
        trunc = true;
        ranked.resize(max_results);
    }

    json::Value arr = json::Value::make_array();
    std::ostringstream oss;
    for (const auto& rf : ranked) {
        arr.push_back(rf.path);
        oss << rf.path << "\n";
    }
    r.ok = true;
    r.output = oss.str();
    r.data["files"] = std::move(arr);
    r.data["engine"] = used_fd ? "fdfind" : "cpp";
    r.data["truncated"] = trunc;
    return r;
}

ToolResult ToolRuntime::tool_grep_text(const json::Value& args) {
    ToolResult r;
    r.tool_name = "grep_text";
    const std::string path = resolve_path(args.get_string("path", "."));
    const std::string pattern = args.get_string("pattern");
    if (pattern.empty()) {
        r.output = "grep_text requires non-empty 'pattern'";
        return r;
    }
    const size_t max_results = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_results", 50), 1, 500));
    const bool has_ci = args.contains("case_insensitive");
    const bool ci = args.get_bool("case_insensitive", false);
    const bool use_regex = args.get_bool("regex", false);
    const int context_lines = static_cast<int>(std::clamp<int64_t>(args.get_int("context_lines", 0), 0, 3));
    const std::string glob_filter = trim_sv(args.get_string("glob"));
    const std::string file_type = trim_sv(args.get_string("file_type"));

    std::error_code ec;
    const bool is_file = fs::is_regular_file(path, ec);
    const bool is_dir = !is_file && fs::is_directory(path, ec);
    if (!is_file && !is_dir) {
        r.output = "Path not found: " + path;
        return r;
    }

    const auto explicit_noise = noise_dirs_in_path(path);
    json::Value matches = json::Value::make_array();
    std::ostringstream oss;
    size_t count = 0;
    bool trunc = false;
    bool file_limit_hit = false;
    bool used_rg = false;

    const std::string& rg_bin = find_rg_bin();
    if (!rg_bin.empty()) {
        std::vector<std::string> argv = {
            rg_bin, "--no-heading", "--line-number", "--column",
            "--max-filesize", "2M", "--color", "never"
        };
        if (has_ci) {
            argv.push_back(ci ? "--ignore-case" : "--case-sensitive");
        } else {
            argv.push_back("--smart-case");
        }
        if (!use_regex) argv.push_back("--fixed-strings");
        if (context_lines > 0) {
            argv.push_back("-C");
            argv.push_back(std::to_string(context_lines));
        }
        argv.push_back("--max-count");
        argv.push_back(std::to_string(max_results));
        if (!explicit_noise.empty()) {
            argv.push_back("--no-ignore");
            argv.push_back("--hidden");
        }
        for (std::string_view d : noise_dir_names()) {
            if (explicit_noise.find(std::string(d)) == explicit_noise.end()) {
                argv.push_back("--glob");
                argv.push_back("!**/" + std::string(d) + "/**");
                argv.push_back("--glob");
                argv.push_back("!" + std::string(d) + "/**");
            }
        }
        if (!glob_filter.empty()) {
            argv.push_back("--glob");
            argv.push_back(glob_filter);
        }
        if (!file_type.empty()) {
            argv.push_back("--type");
            argv.push_back(file_type);
        }
        argv.push_back("--");
        argv.push_back(pattern);
        argv.push_back(util::safe_cli_path(path));

        util::ExecOptions eo;
        eo.timeout_ms = 8000;
        eo.max_stdout_bytes = 512 * 1024;
        eo.max_stderr_bytes = 4096;
        const auto pr = util::run_exec_capture(argv, eo);
        if (pr.spawned && !pr.timed_out && pr.exit_code == 2 && use_regex) {
            r.output = "grep_text invalid regex or ripgrep error: " + trim_sv(pr.stderr_data);
            return r;
        }
        if (pr.spawned && !pr.timed_out && (pr.exit_code == 0 || pr.exit_code == 1)) {
            used_rg = true;
            if (pr.stdout_truncated) trunc = true;

            auto parse_rg_match_line = [](const std::string& line,
                                          std::string& out_file,
                                          int& out_ln,
                                          int& out_col,
                                          std::string& out_text) -> bool {
                // Match format: <file>:<line>:<col>:<text>
                size_t p = 0;
                while ((p = line.find(':', p)) != std::string::npos) {
                    size_t ln_end = p + 1;
                    while (ln_end < line.size() && std::isdigit(static_cast<unsigned char>(line[ln_end]))) ++ln_end;
                    if (ln_end > p + 1 && ln_end < line.size() && line[ln_end] == ':') {
                        size_t col_end = ln_end + 1;
                        while (col_end < line.size() && std::isdigit(static_cast<unsigned char>(line[col_end]))) ++col_end;
                        if (col_end > ln_end + 1 && col_end < line.size() && line[col_end] == ':') {
                            out_file = line.substr(0, p);
                            out_ln = std::atoi(line.substr(p + 1, ln_end - (p + 1)).c_str());
                            out_col = std::atoi(line.substr(ln_end + 1, col_end - (ln_end + 1)).c_str());
                            out_text = line.substr(col_end + 1);
                            return true;
                        }
                    }
                    ++p;
                }
                return false;
            };

            size_t out_lines = 0;
            for (const auto& line : split_lines(pr.stdout_data)) {
                if (line.empty()) continue;
                if (line == "--") {
                    if (context_lines > 0 && count > 0 && count < max_results) oss << "--\n";
                    continue;
                }
                std::string file;
                int ln = 0;
                int col = 0;
                std::string txt;
                if (parse_rg_match_line(line, file, ln, col, txt)) {
                    if (count >= max_results) {
                        trunc = true;
                        break;
                    }
                    const std::string snippet = txt.size() > 240 ? txt.substr(0, 240) : txt;
                    json::Value m = json::Value::make_object();
                    m["file"] = file;
                    m["line"] = ln;
                    m["column"] = col;
                    m["text"] = snippet;
                    matches.push_back(std::move(m));
                    oss << file << ":" << ln << ":" << col << ": " << snippet << "\n";
                    ++count;
                } else if (context_lines > 0 && out_lines < max_results * 8) {
                    const std::string snippet = line.size() > 240 ? line.substr(0, 240) : line;
                    oss << snippet << "\n";
                    ++out_lines;
                }
            }
        }
    }

    if (!used_rg) {
        std::vector<std::string> targets;
        if (is_file) {
            targets.push_back(path);
        } else {
            fs::recursive_directory_iterator it(path, fs::directory_options::skip_permission_denied, ec);
            fs::recursive_directory_iterator end;
            for (; it != end; it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                const std::string name = it->path().filename().string();
                if (it->is_directory(ec)) {
                    if (is_noise_dir(name) && explicit_noise.find(name) == explicit_noise.end()) {
                        it.disable_recursion_pending();
                    }
                    continue;
                }
                if (it->is_regular_file(ec)) {
                    const std::string fp = it->path().string();
                    if (!glob_filter.empty() &&
                        ::fnmatch(glob_filter.c_str(), name.c_str(), FNM_CASEFOLD) != 0 &&
                        ::fnmatch(glob_filter.c_str(), fp.c_str(), FNM_CASEFOLD) != 0) {
                        continue;
                    }
                    if (!file_type.empty() && !match_file_type_ext(fp, file_type)) {
                        continue;
                    }
                    const auto sz = it->file_size(ec);
                    if (!ec && sz <= 2 * 1024 * 1024) targets.push_back(fp);
                }
                if (targets.size() >= 4000) {
                    file_limit_hit = true;
                    trunc = true;
                    break;
                }
            }
        }

        const bool smart_ci = has_ci ? ci : std::none_of(pattern.begin(), pattern.end(), [](unsigned char c) {
            return c >= 'A' && c <= 'Z';
        });
        std::regex re;
        if (use_regex) {
            try {
                auto flags = std::regex_constants::ECMAScript;
                if (smart_ci) flags |= std::regex_constants::icase;
                re.assign(pattern, flags);
            } catch (const std::regex_error& e) {
                r.output = std::string("grep_text invalid regex: ") + e.what();
                return r;
            }
        }
        const std::string needle = smart_ci ? lower_ascii(pattern) : pattern;

        for (const auto& file : targets) {
            if (count >= max_results) { trunc = true; break; }
            std::string content;
            if (!read_file_all(file, content, 2 * 1024 * 1024)) continue;
            const size_t probe_len = std::min<size_t>(content.size(), 1024);
            if (content.find('\0') < probe_len) continue;
            const auto lines = split_lines(content);
            for (size_t li = 0; li < lines.size(); ++li) {
                const std::string& line = lines[li];
                bool matched = false;
                if (use_regex) {
                    matched = std::regex_search(line, re);
                } else {
                    const std::string hay = smart_ci ? lower_ascii(line) : line;
                    matched = (hay.find(needle) != std::string::npos);
                }
                if (matched) {
                    if (count >= max_results) { trunc = true; break; }
                    const std::string snippet = line.size() > 240 ? line.substr(0, 240) : line;
                    json::Value m = json::Value::make_object();
                    m["file"] = file;
                    m["line"] = static_cast<int>(li + 1);
                    m["text"] = snippet;
                    if (context_lines > 0) {
                        const size_t ctx_lo = li > static_cast<size_t>(context_lines)
                                                  ? li - static_cast<size_t>(context_lines)
                                                  : 0;
                        const size_t ctx_hi = std::min(lines.size(), li + 1 + static_cast<size_t>(context_lines));
                        json::Value ctx_arr = json::Value::make_array();
                        for (size_t ci_idx = ctx_lo; ci_idx < ctx_hi; ++ci_idx) {
                            const std::string cs = lines[ci_idx].size() > 240 ? lines[ci_idx].substr(0, 240) : lines[ci_idx];
                            ctx_arr.push_back(std::to_string(ci_idx + 1) + ": " + cs);
                            if (ci_idx == li) {
                                oss << file << ":" << (ci_idx + 1) << ": " << cs << "\n";
                            } else {
                                oss << file << "-" << (ci_idx + 1) << "- " << cs << "\n";
                            }
                        }
                        m["context"] = std::move(ctx_arr);
                        oss << "--\n";
                    } else {
                        oss << file << ":" << (li + 1) << ": " << snippet << "\n";
                    }
                    matches.push_back(std::move(m));
                    ++count;
                }
            }
        }
    }

    r.ok = true;
    r.output = count > 0 ? oss.str() : "No matches found.";
    r.data["matches"] = std::move(matches);
    r.data["engine"] = used_rg ? "rg" : "cpp";
    r.data["truncated"] = trunc;
    if (file_limit_hit) r.data["file_limit_hit"] = true;
    return r;
}

ToolResult ToolRuntime::tool_computer_search(const json::Value& args) {
    ToolResult r;
    r.tool_name = "computer_search";
    const std::string query = trim_sv(args.get_string("query"));
    if (query.empty()) {
        r.output = "computer_search requires non-empty 'query'";
        return r;
    }
    const std::string path = args.get_string("path", ".");
    const int max_results = static_cast<int>(std::clamp<int64_t>(args.get_int("max_results", 20), 1, 100));

    const int file_cap = std::max(5, max_results / 2);
    const int grep_cap = max_results;

    json::Value fargs = json::Value::make_object();
    fargs["path"] = path;
    fargs["pattern"] = query;
    fargs["max_results"] = file_cap;
    const ToolResult fres = tool_find_files(fargs);

    json::Value gargs = json::Value::make_object();
    gargs["path"] = path;
    gargs["pattern"] = query;
    gargs["max_results"] = grep_cap;
    const ToolResult gres = tool_grep_text(gargs);

    json::Value file_hits = json::Value::make_array();
    json::Value content_hits = json::Value::make_array();
    std::set<std::string> seen_files;
    std::set<std::string> seen_file_lines;

    if (fres.ok && fres.data.contains("files") && fres.data["files"].is_array()) {
        for (const auto& v : fres.data["files"].as_array()) {
            if (!v.is_string()) continue;
            const std::string& p = v.as_string();
            if (seen_files.insert(p).second) {
                file_hits.push_back(p);
            }
        }
    }

    int total = static_cast<int>(file_hits.as_array().size());
    std::ostringstream oss;
    oss << "computer_search for \"" << query << "\" in " << resolve_path(path) << ":\n";

    if (!file_hits.as_array().empty()) {
        oss << "Files (" << file_hits.as_array().size() << "):\n";
        for (const auto& v : file_hits.as_array()) {
            oss << "  [file] " << v.as_string() << "\n";
        }
    }

    if (gres.ok && gres.data.contains("matches") && gres.data["matches"].is_array()) {
        for (const auto& m : gres.data["matches"].as_array()) {
            if (total >= max_results) break;
            if (!m.is_object()) continue;
            const std::string f = m.get_string("file");
            const int64_t ln = m.get_int("line", 0);
            const std::string key = f + ":" + std::to_string(ln);
            if (!seen_file_lines.insert(key).second) continue;
            content_hits.push_back(m);
            ++total;
        }
    }

    if (!content_hits.as_array().empty()) {
        oss << "Content matches (" << content_hits.as_array().size() << "):\n";
        for (const auto& m : content_hits.as_array()) {
            oss << "  " << m.get_string("file") << ":" << m.get_int("line", 0)
                << ": " << m.get_string("text") << "\n";
        }
    }

    const bool truncated = fres.data.get_bool("truncated", false) ||
                           gres.data.get_bool("truncated", false) ||
                           (total >= max_results);

    r.ok = true;
    r.output = (total > 0) ? oss.str() : ("No file or content matches for: " + query);
    r.data["query"] = query;
    r.data["file_hits"] = std::move(file_hits);
    r.data["content_hits"] = std::move(content_hits);
    r.data["total_hits"] = total;
    r.data["truncated"] = truncated;
    return r;
}

ToolResult ToolRuntime::tool_write_file(const json::Value& args) {
    ToolResult r;
    r.tool_name = "write_file";
    const std::string raw_path = args.get_string("path");
    if (raw_path.empty() || raw_path.find('\0') != std::string::npos) {
        r.output = "write_file requires a valid 'path'";
        return r;
    }
    const std::string path = resolve_path(raw_path);
    const std::string content = args.get_string("content");

    std::error_code ec;
    const bool existed = fs::exists(path, ec);
    std::string old_content;
    if (existed) {
        if (fs::is_directory(path, ec)) {
            r.output = "Target path is a directory: " + path;
            return r;
        }
        (void)read_file_all(path, old_content);
    }

    const std::string diff = make_unified_diff(path, path, old_content, content);
    PermissionRequest req;
    req.action_type = "write_file";
    req.target = path;
    req.preview_diff_or_cmd = diff.empty() ? "(no changes)" : diff;
    req.risk_reason = existed ? "Overwrite existing host file (backup .yaver.bak will be created)"
                              : "Create new host file";

    if (!request_permission(req)) {
        r.denied = true;
        r.output = "Permission denied for write_file on: " + path;
        return r;
    }

    std::string backup_path;
    std::string err;
    if (existed && !create_backup_if_exists(path, backup_path, &err)) {
        r.output = "Backup failed: " + err;
        return r;
    }
    if (!util::atomic_write_file(path, content, &err, 0644)) {
        r.output = "Write failed: " + err;
        return r;
    }

    r.ok = true;
    r.output = "Wrote " + std::to_string(content.size()) + " bytes to " + path +
               (backup_path.empty() ? "" : " (backup: " + backup_path + ")");
    r.data["path"] = path;
    r.data["bytes_written"] = static_cast<int>(content.size());
    r.data["diff"] = diff;
    if (!backup_path.empty()) r.data["backup_path"] = backup_path;
    return r;
}

ToolResult ToolRuntime::tool_edit_file(const json::Value& args) {
    ToolResult r;
    r.tool_name = "edit_file";
    const std::string raw_path = args.get_string("path");
    const std::string old_text = args.get_string("old_text");
    const std::string new_text = args.get_string("new_text");
    const bool replace_all = args.get_bool("replace_all", false);

    if (raw_path.empty() || old_text.empty()) {
        r.output = "edit_file requires non-empty 'path' and 'old_text'";
        return r;
    }
    const std::string path = resolve_path(raw_path);
    std::string current;
    if (!read_file_all(path, current)) {
        r.output = "Failed to read file for edit: " + path;
        return r;
    }

    std::string updated;
    size_t replacements = 0;
    if (replace_all) {
        size_t pos = 0;
        size_t hit = 0;
        while ((hit = current.find(old_text, pos)) != std::string::npos) {
            updated.append(current, pos, hit - pos);
            updated.append(new_text);
            pos = hit + old_text.size();
            ++replacements;
        }
        updated.append(current, pos, std::string::npos);
    } else {
        const size_t hit = current.find(old_text);
        if (hit != std::string::npos) {
            updated = current;
            updated.replace(hit, old_text.size(), new_text);
            replacements = 1;
        }
    }
    if (replacements == 0) {
        r.output = "old_text not found in: " + path;
        return r;
    }

    const std::string diff = make_unified_diff(path, path, current, updated);
    PermissionRequest req;
    req.action_type = "edit_file";
    req.target = path;
    req.preview_diff_or_cmd = diff;
    req.risk_reason = "Modify existing host file (" + std::to_string(replacements) +
                      " replacement(s); backup .yaver.bak will be created)";

    if (!request_permission(req)) {
        r.denied = true;
        r.output = "Permission denied for edit_file on: " + path;
        return r;
    }

    std::string backup_path;
    std::string err;
    if (!create_backup_if_exists(path, backup_path, &err)) {
        r.output = "Backup failed: " + err;
        return r;
    }
    if (!util::atomic_write_file(path, updated, &err, 0644)) {
        r.output = "Write failed: " + err;
        return r;
    }

    r.ok = true;
    r.output = "Edited " + path + " (" + std::to_string(replacements) + " replacement(s), backup: " + backup_path + ")";
    r.data["path"] = path;
    r.data["replacements"] = static_cast<int>(replacements);
    r.data["backup_path"] = backup_path;
    r.data["diff"] = diff;
    return r;
}

ToolResult ToolRuntime::tool_run_terminal(const json::Value& args) {
    ToolResult r;
    r.tool_name = "run_terminal";
    const std::string cmd = args.get_string("command");
    if (cmd.empty()) {
        r.output = "run_terminal requires non-empty 'command'";
        return r;
    }
    // DeleteShield was already run in execute(), double-check here for direct defense-in-depth.
    const auto shield = DeleteShield::check_command(cmd);
    if (shield.blocked) {
        r.blocked_delete = true;
        r.manual_command = shield.manual_command;
        r.output = "YAVER never deletes files. Review and run this command yourself if intended: " +
                   shield.manual_command;
        return r;
    }

    const int timeout_sec = static_cast<int>(std::clamp<int64_t>(args.get_int("timeout_sec", 15), 1, 60));
    const std::string cwd = args.contains("cwd") ? resolve_path(args.get_string("cwd")) : workspace_root_;
    const bool read_only = is_read_only_command(cmd);

    if (!read_only) {
        PermissionRequest req;
        req.action_type = "run_terminal";
        req.target = cwd;
        req.preview_diff_or_cmd = cmd;
        req.risk_reason = "Command is not classified as strictly read-only; explicit user approval required";
        if (!request_permission(req)) {
            r.denied = true;
            r.output = "Permission denied for run_terminal command: " + cmd;
            return r;
        }
    }

    util::ExecOptions eo;
    eo.cwd = cwd;
    eo.timeout_ms = timeout_sec * 1000;
    eo.max_stdout_bytes = 65536;
    eo.max_stderr_bytes = 16384;
    const auto pr = util::run_exec_capture({"/bin/sh", "-c", cmd}, eo);
    r.ok = (pr.spawned && !pr.timed_out && pr.exit_code == 0);
    std::ostringstream oss;
    if (!pr.stdout_data.empty()) oss << pr.stdout_data;
    if (!pr.stderr_data.empty()) {
        if (!pr.stdout_data.empty() && pr.stdout_data.back() != '\n') oss << "\n";
        oss << "[stderr]\n" << pr.stderr_data;
    }
    if (pr.timed_out) oss << "\n[timeout after " << timeout_sec << "s]";
    r.output = oss.str();
    r.data["exit_code"] = pr.exit_code;
    r.data["timed_out"] = pr.timed_out;
    r.data["read_only"] = read_only;
    r.data["stdout_truncated"] = pr.stdout_truncated;
    return r;
}

ToolResult ToolRuntime::tool_sandbox_exec(const json::Value& args) {
    ToolResult r;
    r.tool_name = "sandbox_exec";
    const std::string cmd = args.get_string("command");
    if (cmd.empty()) {
        r.output = "sandbox_exec requires non-empty 'command'";
        return r;
    }
    const auto shield = DeleteShield::check_command(cmd);
    if (shield.blocked) {
        r.blocked_delete = true;
        r.manual_command = shield.manual_command;
        r.output = "YAVER never deletes files. Review and run this command yourself if intended: " +
                   shield.manual_command;
        return r;
    }

    std::error_code ec;
    fs::create_directories(sandbox_dir_, ec);
    const int timeout_sec = static_cast<int>(std::clamp<int64_t>(args.get_int("timeout_sec", kSandboxMaxTimeoutSec), 1, kSandboxMaxTimeoutSec));
    const bool use_bwrap = ensure_bwrap_probed();

    util::ExecOptions eo;
    eo.cwd = sandbox_dir_;
    eo.env_override = sandbox_env(sandbox_dir_);
    eo.timeout_ms = timeout_sec * 1000;
    eo.max_stdout_bytes = 65536;
    eo.max_stderr_bytes = 16384;
    eo.rlimit_cpu_sec = kSandboxCpuSec;
    eo.rlimit_as_bytes = kSandboxAsBytes;
    eo.rlimit_fsize_bytes = kSandboxFsizeBytes;

    std::vector<std::string> argv;
    if (use_bwrap) {
        argv = {"/usr/bin/bwrap"};
        append_bwrap_mounts(argv);
        argv.push_back("--bind");
        argv.push_back(sandbox_dir_);
        argv.push_back(sandbox_dir_);
        argv.push_back("--chdir");
        argv.push_back(sandbox_dir_);
        argv.push_back("--unshare-net");
        argv.push_back("--unshare-pid");
        argv.push_back("--unshare-ipc");
        argv.push_back("--unshare-uts");
        argv.push_back("--die-with-parent");
        argv.push_back("--new-session");
        argv.push_back("--");
        argv.push_back("/bin/sh");
        argv.push_back("-c");
        argv.push_back(cmd);
    } else {
        PermissionRequest req;
        req.action_type = "sandbox_exec";
        req.target = sandbox_dir_;
        req.preview_diff_or_cmd = cmd;
        req.risk_reason = "Bubblewrap (bwrap) unavailable; rlimit_fallback runs host /bin/sh -c without filesystem or network isolation";
        if (!request_permission(req)) {
            r.denied = true;
            r.output = "Permission denied for unisolated sandbox_exec (rlimit_fallback): " + cmd;
            r.data["sandbox_mode"] = "rlimit_fallback";
            r.data["sandbox_dir"] = sandbox_dir_;
            return r;
        }
        argv = {"/bin/sh", "-c", cmd};
    }

    const auto pr = util::run_exec_capture(argv, eo);
    r.ok = (pr.spawned && !pr.timed_out && pr.exit_code == 0);
    std::ostringstream oss;
    if (!pr.stdout_data.empty()) oss << pr.stdout_data;
    if (!pr.stderr_data.empty()) {
        if (!pr.stdout_data.empty() && pr.stdout_data.back() != '\n') oss << "\n";
        oss << "[stderr]\n" << pr.stderr_data;
    }
    if (pr.timed_out) oss << "\n[sandbox timeout after " << timeout_sec << "s]";
    r.output = oss.str();
    r.data["exit_code"] = pr.exit_code;
    r.data["timed_out"] = pr.timed_out;
    r.data["sandbox_mode"] = use_bwrap ? "bwrap" : "rlimit_fallback";
    r.data["sandbox_dir"] = sandbox_dir_;
    return r;
}

bool ToolRuntime::is_valid_stage_id(std::string_view id) noexcept {
    if (id.empty() || id.size() > 64) return false;
    for (unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

json::Value ToolRuntime::load_manifest_locked() const {
    std::string raw;
    if (!read_file_all(manifest_path_, raw, 4 * 1024 * 1024)) {
        return json::Value::make_object();
    }
    json::Value v;
    if (!json::parse(raw, v, nullptr) || !v.is_object()) {
        return json::Value::make_object();
    }
    return v;
}

bool ToolRuntime::save_manifest_locked(const json::Value& manifest, std::string* err) const {
    return util::atomic_write_file(manifest_path_, json::dump(manifest, 2), err, 0600);
}

std::string ToolRuntime::find_stage_id_locked(const json::Value& manifest,
                                              const std::string& stage_id,
                                              const std::string& path_hint) const {
    if (!stage_id.empty()) {
        return manifest.contains(stage_id) ? stage_id : "";
    }
    if (path_hint.empty()) return "";
    const std::string resolved = resolve_path(path_hint);
    std::string best_id;
    int64_t best_ts = -1;
    for (const auto& [k, v] : manifest.as_object()) {
        if (!v.is_object()) continue;
        if (v.get_string("host_path") == resolved) {
            const int64_t ts = v.get_int("staged_ts", 0);
            if (ts >= best_ts) {
                best_ts = ts;
                best_id = k;
            }
        }
    }
    return best_id;
}

ToolResult ToolRuntime::tool_bridge_stage(const json::Value& args) {
    ToolResult r;
    r.tool_name = "bridge_stage";
    const std::string raw_path = args.get_string("path");
    if (raw_path.empty()) {
        r.output = "bridge_stage requires 'path'";
        return r;
    }
    const std::string host_path = resolve_path(raw_path);
    std::error_code ec;
    const bool host_exists = fs::exists(host_path, ec);
    if (host_exists && fs::is_directory(host_path, ec)) {
        r.output = "Cannot stage a directory: " + host_path;
        return r;
    }

    std::string original_content;
    if (host_exists) {
        if (!read_file_all(host_path, original_content, 16 * 1024 * 1024)) {
            r.output = "Failed to read host file: " + host_path;
            return r;
        }
    } else if (!args.contains("content")) {
        r.output = "Host file does not exist (and no 'content' provided): " + host_path;
        return r;
    }

    std::string staged_content = original_content;
    if (args.contains("content")) {
        staged_content = args.get_string("content");
    } else if (args.contains("old_text")) {
        const std::string old_t = args.get_string("old_text");
        const std::string new_t = args.get_string("new_text");
        const size_t hit = staged_content.find(old_t);
        if (old_t.empty() || hit == std::string::npos) {
            r.output = "old_text not found in host file: " + host_path;
            return r;
        }
        staged_content.replace(hit, old_t.size(), new_t);
    }

    std::lock_guard<std::mutex> lock(bridge_mu_);
    json::Value manifest = load_manifest_locked();

    std::string stage_id = args.get_string("stage_id");
    if (!stage_id.empty()) {
        if (!is_valid_stage_id(stage_id)) {
            r.output = "Invalid stage_id (use [a-zA-Z0-9_-]{1,64})";
            return r;
        }
    } else {
        uint64_t next = static_cast<uint64_t>(manifest.as_object().size()) + 1;
        do {
            stage_id = "stg_" + std::to_string(next++);
        } while (manifest.contains(stage_id));
    }

    const fs::path stage_dir = fs::path(staged_root_) / stage_id;
    const fs::path staged_path = stage_dir / basename_str(host_path);
    std::string err;
    if (!util::atomic_write_file(staged_path, staged_content, &err, 0600)) {
        r.output = "Failed to write staged file: " + err;
        return r;
    }

    const std::string orig_sha = host_exists ? util::sha256_hex(original_content) : "";
    const std::string staged_sha = util::sha256_hex(staged_content);

    json::Value entry = json::Value::make_object();
    entry["stage_id"] = stage_id;
    entry["host_path"] = host_path;
    entry["staged_path"] = staged_path.string();
    entry["host_existed"] = host_exists;
    entry["original_size"] = static_cast<int>(original_content.size());
    entry["original_sha256"] = orig_sha;
    entry["staged_size"] = static_cast<int>(staged_content.size());
    entry["staged_sha256"] = staged_sha;
    entry["staged_ts"] = static_cast<double>(util::unix_now_sec());
    manifest[stage_id] = entry;

    if (!save_manifest_locked(manifest, &err)) {
        r.output = "Failed to update bridge manifest: " + err;
        return r;
    }

    r.ok = true;
    r.output = "Staged " + host_path + " as " + stage_id + " -> " + staged_path.string();
    r.data = std::move(entry);
    return r;
}

ToolResult ToolRuntime::tool_bridge_diff(const json::Value& args) {
    ToolResult r;
    r.tool_name = "bridge_diff";
    std::lock_guard<std::mutex> lock(bridge_mu_);
    const json::Value manifest = load_manifest_locked();
    const std::string stage_id = find_stage_id_locked(
        manifest, args.get_string("stage_id"), args.get_string("path"));
    if (stage_id.empty()) {
        r.output = "No staged bridge entry found.";
        return r;
    }
    const auto& entry = manifest[stage_id];
    const std::string host_path = entry.get_string("host_path");
    const std::string staged_path = entry.get_string("staged_path");

    std::string host_content;
    std::string staged_content;
    std::error_code ec;
    const bool host_exists = fs::exists(host_path, ec);
    if (host_exists) (void)read_file_all(host_path, host_content, 16 * 1024 * 1024);
    if (!read_file_all(staged_path, staged_content, 16 * 1024 * 1024)) {
        r.output = "Failed to read staged file: " + staged_path;
        return r;
    }

    const std::string cur_sha = host_exists ? util::sha256_hex(host_content) : "";
    const bool drifted = (cur_sha != entry.get_string("original_sha256"));
    const std::string diff = make_unified_diff(host_path, staged_path, host_content, staged_content);

    r.ok = true;
    r.output = diff.empty() ? "(no differences)" : diff;
    r.data["stage_id"] = stage_id;
    r.data["host_path"] = host_path;
    r.data["staged_path"] = staged_path;
    r.data["host_modified_since_stage"] = drifted;
    r.data["diff"] = diff;
    return r;
}

ToolResult ToolRuntime::tool_bridge_apply(const json::Value& args) {
    ToolResult r;
    r.tool_name = "bridge_apply";

    std::string stage_id;
    std::string host_path;
    std::string staged_path;
    std::string orig_sha;
    {
        std::lock_guard<std::mutex> lock(bridge_mu_);
        const json::Value manifest = load_manifest_locked();
        stage_id = find_stage_id_locked(
            manifest, args.get_string("stage_id"), args.get_string("path"));
        if (stage_id.empty()) {
            r.output = "No staged bridge entry found.";
            return r;
        }
        const auto& entry = manifest[stage_id];
        host_path = entry.get_string("host_path");
        staged_path = entry.get_string("staged_path");
        orig_sha = entry.get_string("original_sha256");
    }

    std::string host_content;
    std::string staged_content;
    std::error_code ec;
    const bool host_exists = fs::exists(host_path, ec);
    if (host_exists) (void)read_file_all(host_path, host_content, 16 * 1024 * 1024);
    if (!read_file_all(staged_path, staged_content, 16 * 1024 * 1024)) {
        r.output = "Failed to read staged file: " + staged_path;
        return r;
    }

    const std::string cur_sha = host_exists ? util::sha256_hex(host_content) : "";
    const bool drifted = (cur_sha != orig_sha);
    const std::string diff = make_unified_diff(host_path, host_path, host_content, staged_content);

    PermissionRequest req;
    req.action_type = "bridge_apply";
    req.target = host_path;
    req.preview_diff_or_cmd = diff.empty() ? "(no differences)" : diff;
    req.risk_reason = drifted
        ? "WARNING: host file changed since bridge_stage! Backup .yaver.bak will be created before apply."
        : "Apply staged sandbox file back to host (backup .yaver.bak will be created).";

    if (!request_permission(req)) {
        r.denied = true;
        r.output = "Permission denied for bridge_apply on: " + host_path;
        return r;
    }

    std::string backup_path;
    std::string err;
    if (host_exists && !create_backup_if_exists(host_path, backup_path, &err)) {
        r.output = "Backup failed: " + err;
        return r;
    }
    if (!util::atomic_write_file(host_path, staged_content, &err, 0644)) {
        r.output = "Apply failed: " + err;
        return r;
    }

    r.ok = true;
    r.output = "Applied staged " + stage_id + " -> " + host_path +
               (backup_path.empty() ? "" : " (backup: " + backup_path + ")");
    r.data["stage_id"] = stage_id;
    r.data["host_path"] = host_path;
    r.data["bytes_written"] = static_cast<int>(staged_content.size());
    r.data["host_modified_since_stage"] = drifted;
    if (!backup_path.empty()) r.data["backup_path"] = backup_path;
    r.data["diff"] = diff;
    return r;
}

ToolResult ToolRuntime::tool_memory_search(const json::Value& args) {
    ToolResult r;
    r.tool_name = "memory_search";
    if (!memory_ || !memory_->is_open()) {
        r.output = "JarvisMemory is not attached or not open.";
        return r;
    }
    const std::string query = args.get_string("query");
    const size_t top_k = static_cast<size_t>(std::clamp<int64_t>(args.get_int("top_k", 6), 1, 50));
    const auto hits = memory_->search_memory(query, {}, top_k);

    json::Value arr = json::Value::make_array();
    std::ostringstream oss;
    for (const auto& h : hits) {
        json::Value item = json::Value::make_object();
        item["source"] = h.source;
        item["id"] = static_cast<double>(h.id);
        item["label"] = h.label;
        item["content"] = h.content;
        item["score"] = h.score;
        arr.push_back(std::move(item));
        oss << "[" << h.source << "#" << h.id << " " << h.label << " score=" << h.score << "] "
            << h.content << "\n";
    }
    r.ok = true;
    r.data["hits"] = std::move(arr);
    r.output = hits.empty() ? "No memory hits." : oss.str();
    return r;
}

ToolResult ToolRuntime::tool_memory_save_fact(const json::Value& args) {
    ToolResult r;
    r.tool_name = "memory_save_fact";
    if (!memory_ || !memory_->is_open()) {
        r.output = "JarvisMemory is not attached or not open.";
        return r;
    }
    const std::string key = args.get_string("key");
    const std::string val = args.contains("value") ? args.get_string("value") : args.get_string("fact");
    std::string category = args.get_string("category", "general");
    if (category == "general" && args.contains("tags") && args["tags"].is_array() &&
        !args["tags"].as_array().empty() && args["tags"][0].is_string()) {
        category = args["tags"][0].as_string();
    }
    const double confidence = args.get_double("confidence", 0.9);
    if (key.empty() || val.empty()) {
        r.output = "memory_save_fact requires non-empty 'key' and 'value'/'fact'";
        return r;
    }
    const bool ok = memory_->save_fact(key, val, category, confidence);
    r.ok = ok;
    r.output = ok ? ("Saved fact '" + key + "'") : ("Failed to save fact: " + memory_->last_error());
    r.data["key"] = key;
    r.data["category"] = category;
    return r;
}

ToolResult ToolRuntime::tool_doc_read(const json::Value& args) {
    ToolResult r;
    r.tool_name = "doc_read";
    if (!memory_ || !memory_->is_open()) {
        r.output = "JarvisMemory is not attached or not open.";
        return r;
    }
    const std::string name = args.get_string("name");
    std::string content;
    std::string err;
    const bool ok = memory_->doc_read(name, content, &err);
    r.ok = ok;
    r.output = ok ? content : err;
    r.data["name"] = name;
    return r;
}

ToolResult ToolRuntime::tool_doc_append(const json::Value& args) {
    ToolResult r;
    r.tool_name = "doc_append";
    if (!memory_ || !memory_->is_open()) {
        r.output = "JarvisMemory is not attached or not open.";
        return r;
    }
    const std::string name = args.get_string("name");
    const std::string text = args.contains("text") ? args.get_string("text") : args.get_string("content");
    if (name.empty() || text.empty()) {
        r.output = "doc_append requires non-empty 'name' and 'text'/'content'";
        return r;
    }
    PermissionRequest req;
    req.action_type = "doc_append";
    req.target = memory_->docs_dir() + "/" + name;
    req.preview_diff_or_cmd = "+ " + text;
    req.risk_reason = "Append entry to living Markdown knowledge doc";
    if (!request_permission(req)) {
        r.denied = true;
        r.output = "Permission denied for doc_append on: " + name;
        return r;
    }
    std::string err;
    const bool ok = memory_->doc_append(name, text, &err);
    r.ok = ok;
    r.output = ok ? ("Appended to " + name) : err;
    r.data["name"] = name;
    return r;
}

ToolResult ToolRuntime::tool_doc_list(const json::Value&) {
    ToolResult r;
    r.tool_name = "doc_list";
    if (!memory_ || !memory_->is_open()) {
        r.output = "JarvisMemory is not attached or not open.";
        return r;
    }
    const auto docs = memory_->doc_list();
    json::Value arr = json::Value::make_array();
    std::ostringstream oss;
    for (const auto& d : docs) {
        arr.push_back(d);
        oss << d << "\n";
    }
    r.ok = true;
    r.data["docs"] = std::move(arr);
    r.output = oss.str();
    return r;
}

ToolResult ToolRuntime::tool_knowledge_search(const json::Value& args) {
    ToolResult r;
    r.tool_name = "knowledge_search";
    if (!knowledge_ || !knowledge_->is_loaded()) {
        r.output = "library04Kn0wledge is not loaded.";
        return r;
    }
    const std::string query = trim_sv(args.get_string("query"));
    if (query.empty()) {
        r.output = "knowledge_search requires non-empty 'query'";
        return r;
    }

    knowledge::SearchOptions opts;
    opts.top_k = static_cast<size_t>(std::clamp<int64_t>(args.get_int("top_k", 5), 1, 12));
    opts.templates_only = args.get_bool("templates_only", false);
    opts.include_snippet = true;

    const std::string source_str = trim_sv(args.get_string("source"));
    if (!source_str.empty()) {
        knowledge::SourceKind kind;
        if (!knowledge::parse_source_kind(source_str, kind)) {
            r.output = "Invalid 'source' filter '" + source_str +
                       "' (expected wiki, skill, component, or template)";
            return r;
        }
        opts.source_filter = static_cast<int>(kind);
    }

    const auto hits = knowledge_->search(query, opts);
    json::Value arr = json::Value::make_array();
    std::ostringstream oss;
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& h = hits[i];
        const char* src = knowledge::source_kind_name(h.source);
        json::Value scores = json::Value::make_object();
        scores["bm25"] = h.bm25_score;
        scores["semantic"] = h.semantic_score;
        scores["rerank"] = h.rerank_score;
        scores["final"] = h.final_score;

        json::Value item = json::Value::make_object();
        item["id"] = h.id;
        item["title"] = h.title;
        item["source"] = src;
        item["category"] = h.category;
        item["summary"] = h.summary;
        item["tags"] = h.tags;
        item["language"] = h.language;
        item["snippet"] = h.snippet;
        item["raw_bytes"] = static_cast<int>(h.raw_bytes);
        item["is_html_template"] = h.is_html_template;
        item["scores"] = scores;
        item["bm25"] = h.bm25_score;
        item["semantic"] = h.semantic_score;
        item["rerank"] = h.rerank_score;
        item["final"] = h.final_score;
        arr.push_back(std::move(item));

        oss << (i + 1) << ". [" << src << "] " << h.id << " — " << h.title
            << " (bm25=" << h.bm25_score
            << ", semantic=" << h.semantic_score
            << ", rerank=" << h.rerank_score
            << ", final=" << h.final_score << ")\n";
        if (!h.summary.empty()) {
            oss << "   " << h.summary << "\n";
        } else if (!h.snippet.empty()) {
            oss << "   " << h.snippet << "\n";
        }
    }

    r.ok = true;
    r.data["query"] = query;
    r.data["count"] = static_cast<int>(hits.size());
    r.data["hits"] = std::move(arr);
    r.output = hits.empty() ? ("No library04Kn0wledge hits for: " + query) : oss.str();

    // Enrich unrestricted searches with live read-only yun* hits when attached,
    // without modifying Library04K's backward-compatible hits/count fields.
    if (yun_bridge_ != nullptr && source_str.empty() && !opts.templates_only) {
        knowledge::UnifiedSearchOptions uopts;
        uopts.top_k = opts.top_k;
        uopts.include_library04k = false;
        uopts.is_online = is_online();
        uopts.allow_online_cli = false;
        uopts.workspace_override = workspace_root_;
        const auto uhits = yun_bridge_->search(query, uopts);
        if (!uhits.empty()) {
            json::Value uarr = json::Value::make_array();
            std::ostringstream uoss;
            uoss << "\n[Live read-only yun* enrichment]\n";
            for (size_t i = 0; i < uhits.size(); ++i) {
                const auto& uh = uhits[i];
                json::Value item = json::Value::make_object();
                item["source"] = knowledge::yun_source_name(uh.source);
                item["id"] = uh.id;
                item["title"] = uh.title;
                item["snippet"] = uh.snippet;
                item["score"] = uh.final_score;
                item["is_live"] = uh.is_live;
                if (!uh.file_path.empty()) item["file_path"] = uh.file_path;
                uarr.push_back(std::move(item));
                uoss << (i + 1) << ". [" << knowledge::yun_source_name(uh.source) << "] "
                     << uh.id << " — " << uh.title << "\n";
            }
            r.data["unified_hits"] = std::move(uarr);
            r.output += uoss.str();
        }
    }
    return r;
}

ToolResult ToolRuntime::tool_knowledge_read(const json::Value& args) {
    ToolResult r;
    r.tool_name = "knowledge_read";
    if (!knowledge_ || !knowledge_->is_loaded()) {
        r.output = "library04Kn0wledge is not loaded.";
        return r;
    }
    const std::string id = trim_sv(args.get_string("id"));
    if (id.empty()) {
        r.output = "knowledge_read requires non-empty 'id'";
        return r;
    }
    const size_t max_bytes = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_bytes", 16384), 512, 65536));

    std::string content;
    knowledge::KnowledgeHit meta;
    if (!knowledge_->read_doc(id, content, &meta, max_bytes)) {
        r.output = "Knowledge document not found: " + id;
        return r;
    }

    const char* src = knowledge::source_kind_name(meta.source);
    const bool truncated = meta.raw_bytes > content.size();
    r.ok = true;
    r.data["id"] = meta.id.empty() ? id : meta.id;
    r.data["title"] = meta.title;
    r.data["source"] = src;
    r.data["category"] = meta.category;
    r.data["summary"] = meta.summary;
    r.data["tags"] = meta.tags;
    r.data["language"] = meta.language;
    r.data["raw_bytes"] = static_cast<int>(meta.raw_bytes);
    r.data["is_html_template"] = meta.is_html_template;
    r.data["truncated"] = truncated;

    std::ostringstream oss;
    oss << "[" << src << "] " << (meta.id.empty() ? id : meta.id);
    if (!meta.title.empty()) oss << " — " << meta.title;
    oss << "\n";
    if (!meta.category.empty()) oss << "category: " << meta.category << "\n";
    if (!meta.language.empty()) oss << "language: " << meta.language << "\n";
    if (!meta.tags.empty()) oss << "tags: " << meta.tags << "\n";
    if (truncated) oss << "truncated: true (" << content.size() << "/" << meta.raw_bytes << " bytes)\n";
    oss << "\n" << content;
    r.output = oss.str();
    return r;
}

ToolResult ToolRuntime::tool_yun_search(const json::Value& args) {
    ToolResult r;
    r.tool_name = "yun_search";
    if (!yun_bridge_) {
        r.output = "YunLiveBridge is not attached.";
        return r;
    }
    const std::string query = trim_sv(args.get_string("query"));
    if (query.empty()) {
        r.output = "yun_search requires non-empty 'query'";
        return r;
    }

    knowledge::UnifiedSearchOptions opts;
    opts.top_k = static_cast<size_t>(std::clamp<int64_t>(args.get_int("top_k", 6), 1, 20));
    opts.workspace_override = workspace_root_;
    const bool online_now = is_online();
    const bool req_online = args.get_bool("online", false);
    opts.is_online = online_now;
    opts.allow_online_cli = req_online && online_now;

    const std::string source_str = trim_sv(args.get_string("source", "all"));
    if (!source_str.empty() && lower_ascii(source_str) != "all") {
        knowledge::YunSource src;
        if (!knowledge::parse_yun_source(source_str, src)) {
            r.output = "Invalid 'source' '" + source_str +
                       "' (expected all|library04k|yuncontext|yuncontext-card|yunusnotes|yunwiki|yuncomponents|yunskills)";
            return r;
        }
        opts.source_filter = static_cast<int>(src);
        if (src == knowledge::YunSource::YUNWIKI_LIVE) {
            opts.include_yunwiki_cli = true;
        }
    } else if (opts.allow_online_cli) {
        opts.include_yunwiki_cli = true;
    }

    const auto hits = yun_bridge_->search(query, opts);
    json::Value arr = json::Value::make_array();
    std::ostringstream oss;
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& h = hits[i];
        const char* src_name = knowledge::yun_source_name(h.source);
        json::Value item = json::Value::make_object();
        item["source"] = src_name;
        item["source_label"] = h.source_label;
        item["id"] = h.id;
        item["title"] = h.title;
        item["category"] = h.category;
        item["snippet"] = h.snippet;
        item["metadata"] = h.metadata;
        if (!h.file_path.empty()) item["file_path"] = h.file_path;
        item["score"] = h.final_score;
        item["is_live"] = h.is_live;
        arr.push_back(std::move(item));

        oss << (i + 1) << ". [" << src_name << "] " << h.id << " — " << h.title
            << " (score=" << h.final_score << ")\n";
        if (!h.metadata.empty()) oss << "   meta: " << h.metadata << "\n";
        if (!h.snippet.empty()) oss << "   " << h.snippet << "\n";
    }

    r.ok = true;
    r.data["query"] = query;
    r.data["source"] = source_str.empty() ? "all" : source_str;
    r.data["count"] = static_cast<int>(hits.size());
    r.data["offline"] = !online_now;
    r.data["online_cli_used"] = opts.allow_online_cli;
    r.data["read_only"] = true;
    r.data["hits"] = std::move(arr);
    r.output = hits.empty() ? ("No read-only yun* hits for: " + query) : oss.str();
    return r;
}

ToolResult ToolRuntime::tool_yun_read(const json::Value& args) {
    ToolResult r;
    r.tool_name = "yun_read";
    if (!yun_bridge_) {
        r.output = "YunLiveBridge is not attached.";
        return r;
    }
    const std::string source_str = trim_sv(args.get_string("source"));
    const std::string ref = trim_sv(args.contains("ref") ? args.get_string("ref") : args.get_string("id"));
    if (source_str.empty() || ref.empty()) {
        r.output = "yun_read requires non-empty 'source' and 'ref' (or 'id')";
        return r;
    }
    knowledge::YunSource src;
    if (!knowledge::parse_yun_source(source_str, src)) {
        r.output = "Invalid 'source' '" + source_str +
                   "' (expected library04k|yuncontext|yuncontext-card|yunusnotes|yunwiki|yuncomponents|yunskills)";
        return r;
    }
    const size_t max_bytes = static_cast<size_t>(std::clamp<int64_t>(args.get_int("max_bytes", 16384), 512, 65536));

    std::string content;
    if (!yun_bridge_->read_item(src, ref, content, max_bytes, is_online())) {
        r.output = "Item not found in " + std::string(knowledge::yun_source_name(src)) + ": " + ref;
        return r;
    }

    r.ok = true;
    r.data["source"] = knowledge::yun_source_name(src);
    r.data["ref"] = ref;
    r.data["bytes"] = static_cast<int>(content.size());
    r.data["read_only"] = true;
    r.output = std::move(content);
    return r;
}

ToolResult ToolRuntime::tool_popup_open(const json::Value& args) {
    ToolResult r;
    r.tool_name = "popup_open";

    std::string title = args.get_string("title");
    const std::string raw_html = args.get_string("html");
    const std::string template_id_arg = trim_sv(args.get_string("template_id"));
    const std::string prompt = args.get_string("prompt");
    const bool has_width = args.contains("width") && args["width"].is_number();
    const bool has_height = args.contains("height") && args["height"].is_number();
    int width = static_cast<int>(std::clamp<int64_t>(args.get_int("width", 900), 360, 1600));
    int height = static_cast<int>(std::clamp<int64_t>(args.get_int("height", 640), 260, 1100));

    std::string resolved_template_id = template_id_arg;
    std::string source_origin;
    std::string final_html;

    if (!raw_html.empty()) {
        if (title.empty()) title = "YAVER Ephemeral Tool";
        final_html = knowledge::PopupTemplateEngine::harden_ephemeral_html(raw_html, title);
        source_origin = "inline_html";
    } else if (!template_id_arg.empty()) {
        bool loaded = false;
        if (popup_templates_) {
            knowledge::PopupRenderPlan plan;
            if (popup_templates_->get_curated_template(template_id_arg, plan) && !plan.html.empty()) {
                if (title.empty()) title = plan.title.empty() ? template_id_arg : plan.title;
                if (!has_width && plan.width > 0) width = std::clamp(plan.width, 360, 1600);
                if (!has_height && plan.height > 0) height = std::clamp(plan.height, 260, 1100);
                resolved_template_id = plan.template_id.empty() ? template_id_arg : plan.template_id;
                source_origin = plan.source_origin.empty() ? "curated" : plan.source_origin;
                final_html = std::move(plan.html);
                loaded = true;
            }
        }
        if (!loaded && knowledge_ && knowledge_->is_loaded()) {
            std::string doc_html;
            knowledge::KnowledgeHit meta;
            if (knowledge_->read_doc(template_id_arg, doc_html, &meta, 262144) && !doc_html.empty()) {
                if (title.empty()) title = meta.title.empty() ? template_id_arg : meta.title;
                resolved_template_id = meta.id.empty() ? template_id_arg : meta.id;
                source_origin = "library04k";
                final_html = knowledge::PopupTemplateEngine::harden_ephemeral_html(doc_html, title);
                loaded = true;
            }
        }
        if (!loaded) {
            r.output = "Popup template not found: " + template_id_arg;
            return r;
        }
    } else {
        const std::string prompt_or_title = !prompt.empty() ? prompt : title;
        if (prompt_or_title.empty()) {
            r.output = "popup_open requires at least one of 'html', 'template_id', 'prompt', or 'title'";
            return r;
        }
        if (!popup_templates_) {
            r.output = "PopupTemplateEngine is not attached.";
            return r;
        }
        knowledge::PopupRenderPlan plan = popup_templates_->plan_popup(prompt_or_title, knowledge_);
        if (plan.html.empty()) {
            r.output = "Could not plan ephemeral popup HTML for: " + prompt_or_title;
            return r;
        }
        if (title.empty()) title = plan.title.empty() ? "YAVER Ephemeral Tool" : plan.title;
        if (!has_width && plan.width > 0) width = std::clamp(plan.width, 360, 1600);
        if (!has_height && plan.height > 0) height = std::clamp(plan.height, 260, 1100);
        resolved_template_id = std::move(plan.template_id);
        source_origin = plan.source_origin.empty() ? "planned" : std::move(plan.source_origin);
        final_html = std::move(plan.html);
    }

    if (title.empty()) title = "YAVER Ephemeral Tool";

    int64_t history_id = 0;
    auto record_history = [&]() {
        if (memory_ && memory_->is_open() && history_id == 0) {
            history_id = memory_->record_popup_history(title, resolved_template_id, prompt, final_html, "");
        }
    };

    r.data["title"] = title;
    r.data["template_id"] = resolved_template_id;
    r.data["source_origin"] = source_origin;
    r.data["width"] = width;
    r.data["height"] = height;
    r.data["ephemeral"] = true;
    r.data["html_bytes"] = static_cast<int>(final_html.size());

    if (!popups_) {
        record_history();
        if (history_id > 0) r.data["history_id"] = static_cast<double>(history_id);
        r.output = "PopupManager is not attached (popup code saved to Jarvis memory history).";
        return r;
    }

    std::string err;
    const uint64_t popup_id = popups_->open_popup(title, final_html, width, height, resolved_template_id, &err);
    record_history();
    if (history_id > 0) r.data["history_id"] = static_cast<double>(history_id);

    if (popup_id == 0) {
        r.data["popup_id"] = 0;
        r.data["recorded_in_memory"] = (history_id > 0);
        r.output = "Failed to open ephemeral popup: " + (err.empty() ? "unknown error" : err) +
                   (history_id > 0 ? " (code preserved in Jarvis memory)" : "");
        return r;
    }

    r.ok = true;
    r.data["popup_id"] = static_cast<double>(popup_id);
    r.data["recorded_in_memory"] = (history_id > 0);
    std::ostringstream oss;
    oss << "Opened ephemeral popup #" << popup_id << " \"" << title << "\" ("
        << width << "x" << height << ", " << final_html.size() << " bytes, zero disk files)";
    if (!resolved_template_id.empty()) oss << " [template=" << resolved_template_id << "]";
    if (history_id > 0) oss << " [memory#" << history_id << "]";
    r.output = oss.str();
    return r;
}

ToolResult ToolRuntime::tool_popup_update(const json::Value& args) {
    ToolResult r;
    r.tool_name = "popup_update";
    if (!popups_) {
        r.output = "PopupManager is not attached.";
        return r;
    }

    const int64_t raw_id = args.get_int("popup_id", 0);
    const uint64_t popup_id = raw_id > 0 ? static_cast<uint64_t>(raw_id) : popups_->latest_open_id();
    if (popup_id == 0) {
        r.output = "No open ephemeral popup to update.";
        return r;
    }

    const std::string raw_html = args.get_string("html");
    const std::string js = args.get_string("js");
    const std::string tweak = args.get_string("tweak");
    std::string title = args.get_string("title");

    if (raw_html.empty() && js.empty() && tweak.empty()) {
        r.output = "popup_update requires at least one of 'js', 'tweak', or 'html'";
        return r;
    }

    json::Value applied = json::Value::make_array();
    std::ostringstream oss;
    oss << "Updated popup #" << popup_id << ":";
    std::string err;

    if (!raw_html.empty()) {
        if (title.empty()) {
            const auto open = popups_->list_open();
            for (const auto& info : open) {
                if (info.id == popup_id && !info.title.empty()) {
                    title = info.title;
                    break;
                }
            }
            if (title.empty()) title = "YAVER Ephemeral Tool";
        }
        const std::string hardened = knowledge::PopupTemplateEngine::harden_ephemeral_html(raw_html, title);
        if (!popups_->update_popup_html(popup_id, title, hardened, 0, 0, &err)) {
            r.output = "popup_update html reload failed for #" + std::to_string(popup_id) + ": " + err;
            return r;
        }
        applied.push_back("html");
        oss << " html(" << hardened.size() << "B)";
        r.data["title"] = title;
    }

    if (!js.empty()) {
        if (!popups_->patch_popup_js(popup_id, js, &err)) {
            r.output = "popup_update js patch failed for #" + std::to_string(popup_id) + ": " + err;
            return r;
        }
        applied.push_back("js");
        oss << " js(" << js.size() << "B)";
    }

    if (!tweak.empty()) {
        const std::string patch_js = knowledge::PopupTemplateEngine::build_eval_js_patch(tweak);
        if (patch_js.empty()) {
            r.output = "popup_update could not synthesize JS patch for tweak: " + tweak;
            return r;
        }
        if (!popups_->patch_popup_js(popup_id, patch_js, &err)) {
            r.output = "popup_update tweak patch failed for #" + std::to_string(popup_id) + ": " + err;
            return r;
        }
        applied.push_back("tweak");
        oss << " tweak(\"" << tweak << "\")";
    }

    r.ok = true;
    r.data["popup_id"] = static_cast<double>(popup_id);
    r.data["applied"] = std::move(applied);
    r.output = oss.str();
    return r;
}

ToolResult ToolRuntime::tool_popup_list(const json::Value&) {
    ToolResult r;
    r.tool_name = "popup_list";

    json::Value open_arr = json::Value::make_array();
    json::Value hist_arr = json::Value::make_array();
    std::ostringstream oss;

    if (popups_) {
        const auto open = popups_->list_open();
        oss << "Open ephemeral popups (" << open.size() << "):\n";
        for (const auto& info : open) {
            json::Value item = json::Value::make_object();
            item["id"] = static_cast<double>(info.id);
            item["title"] = info.title;
            item["template_id"] = info.template_id;
            item["width"] = info.width;
            item["height"] = info.height;
            item["pid"] = info.pid;
            item["alive"] = info.alive;
            item["opened_ts"] = static_cast<double>(info.opened_ts);
            open_arr.push_back(std::move(item));

            oss << "  #" << info.id << " \"" << info.title << "\" ("
                << info.width << "x" << info.height << ", alive=" << (info.alive ? "true" : "false") << ")";
            if (!info.template_id.empty()) oss << " [template=" << info.template_id << "]";
            oss << "\n";
        }
    } else {
        oss << "Open ephemeral popups: PopupManager not attached.\n";
    }

    if (memory_ && memory_->is_open()) {
        const auto hist = memory_->get_recent_popups(10);
        oss << "Recent popup history (" << hist.size() << "):\n";
        for (const auto& rec : hist) {
            json::Value item = json::Value::make_object();
            item["id"] = static_cast<double>(rec.id);
            item["ts"] = static_cast<double>(rec.ts);
            item["title"] = rec.title;
            item["template_id"] = rec.template_id;
            item["prompt"] = rec.prompt;
            item["html_bytes"] = static_cast<int>(rec.html_code.size());
            item["saved_path"] = rec.saved_path;
            hist_arr.push_back(std::move(item));

            oss << "  [mem#" << rec.id << "] \"" << rec.title << "\" ("
                << rec.html_code.size() << "B";
            if (!rec.template_id.empty()) oss << ", template=" << rec.template_id;
            oss << ")\n";
        }
    } else {
        oss << "Recent popup history: JarvisMemory not attached or not open.\n";
    }

    r.ok = true;
    r.data["open"] = std::move(open_arr);
    r.data["history"] = std::move(hist_arr);
    r.output = oss.str();
    return r;
}

} // namespace yaver::tools
