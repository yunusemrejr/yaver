#include "compute/verify_repair.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unistd.h>

namespace yaver::compute {

namespace {

namespace fs = std::filesystem;

std::string make_staging_subdir(std::string_view base_dir, const char* prefix) {
    static std::atomic<uint64_t> seq{0};
    fs::path root = base_dir.empty() ? fs::path("/tmp") : fs::path(base_dir);
    std::string sub = std::string(prefix) + "_" +
                      std::to_string(static_cast<long>(::getpid())) + "_" +
                      std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    fs::path dir = root / sub;
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir.string();
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start <= text.size()) {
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

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) out.push_back('\n');
        out += lines[i];
    }
    return out;
}

std::string trim_copy(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

std::string lower_copy(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

const std::map<std::string, std::string>& header_map() {
    static const std::map<std::string, std::string> kMap = {
        {"cout", "<iostream>"}, {"cin", "<iostream>"}, {"cerr", "<iostream>"},
        {"endl", "<iostream>"}, {"ostream", "<iostream>"}, {"istream", "<iostream>"},
        {"vector", "<vector>"}, {"string", "<string>"}, {"string_view", "<string_view>"},
        {"to_string", "<string>"}, {"stoi", "<string>"}, {"stod", "<string>"},
        {"sqrt", "<cmath>"}, {"sin", "<cmath>"}, {"cos", "<cmath>"}, {"tan", "<cmath>"},
        {"pow", "<cmath>"}, {"exp", "<cmath>"}, {"log", "<cmath>"}, {"floor", "<cmath>"},
        {"ceil", "<cmath>"}, {"fabs", "<cmath>"}, {"abs", "<cmath>"},
        {"sort", "<algorithm>"}, {"min", "<algorithm>"}, {"max", "<algorithm>"},
        {"find", "<algorithm>"}, {"reverse", "<algorithm>"}, {"count", "<algorithm>"},
        {"lower_bound", "<algorithm>"}, {"upper_bound", "<algorithm>"},
        {"accumulate", "<numeric>"}, {"iota", "<numeric>"}, {"gcd", "<numeric>"}, {"lcm", "<numeric>"},
        {"map", "<map>"}, {"multimap", "<map>"},
        {"unordered_map", "<unordered_map>"}, {"unordered_set", "<unordered_set>"},
        {"set", "<set>"}, {"array", "<array>"}, {"queue", "<queue>"}, {"stack", "<stack>"},
        {"pair", "<utility>"}, {"move", "<utility>"}, {"swap", "<utility>"},
        {"unique_ptr", "<memory>"}, {"shared_ptr", "<memory>"},
        {"make_unique", "<memory>"}, {"make_shared", "<memory>"},
        {"stringstream", "<sstream>"}, {"istringstream", "<sstream>"}, {"ostringstream", "<sstream>"},
        {"setprecision", "<iomanip>"}, {"setw", "<iomanip>"}, {"fixed", "<iomanip>"},
        {"int8_t", "<cstdint>"}, {"int16_t", "<cstdint>"}, {"int32_t", "<cstdint>"}, {"int64_t", "<cstdint>"},
        {"uint8_t", "<cstdint>"}, {"uint16_t", "<cstdint>"}, {"uint32_t", "<cstdint>"}, {"uint64_t", "<cstdint>"},
        {"size_t", "<cstddef>"}, {"printf", "<cstdio>"}, {"fprintf", "<cstdio>"}, {"snprintf", "<cstdio>"},
        {"assert", "<cassert>"}
    };
    return kMap;
}

bool has_include(std::string_view src, std::string_view header) {
    return src.find("#include " + std::string(header)) != std::string_view::npos ||
           src.find("#include" + std::string(header)) != std::string_view::npos;
}

std::string insert_include(const std::string& src, const std::string& header) {
    if (has_include(src, header)) return src;
    return "#include " + header + "\n" + src;
}

bool is_ident_char(unsigned char c) noexcept {
    return std::isalnum(c) || c == '_';
}

bool replace_bare_symbol_with_std(std::string& line, const std::string& sym) {
    std::string out;
    bool changed = false;
    size_t i = 0;
    while (i < line.size()) {
        const size_t pos = line.find(sym, i);
        if (pos == std::string::npos) {
            out.append(line, i, line.size() - i);
            break;
        }
        const bool left_ok = (pos == 0) || !is_ident_char(static_cast<unsigned char>(line[pos - 1]));
        const bool right_ok = (pos + sym.size() == line.size()) ||
                              !is_ident_char(static_cast<unsigned char>(line[pos + sym.size()]));
        const bool already_std = (pos >= 5 && line.compare(pos - 5, 5, "std::") == 0);
        const bool after_dot = (pos > 0 && (line[pos - 1] == '.' || (pos >= 2 && line.compare(pos - 2, 2, "->") == 0)));
        if (left_ok && right_ok && !already_std && !after_dot) {
            out.append(line, i, pos - i);
            out += "std::" + sym;
            i = pos + sym.size();
            changed = true;
        } else {
            out.append(line, i, pos + sym.size() - i);
            i = pos + sym.size();
        }
    }
    if (changed) line = std::move(out);
    return changed;
}

bool insert_missing_semicolon(std::vector<std::string>& lines, int diag_line) {
    // GCC often points to the line AFTER the missing semicolon or the line containing '}'.
    for (int delta : {-1, 0, -2}) {
        const int idx = diag_line - 1 + delta;
        if (idx < 0 || static_cast<size_t>(idx) >= lines.size()) continue;
        std::string& ln = lines[static_cast<size_t>(idx)];
        std::string trimmed = trim_copy(ln);
        if (trimmed.empty()) continue;
        if (trimmed.front() == '#' || trimmed.rfind("//", 0) == 0) continue;
        const char back = trimmed.back();
        if (back == ';' || back == '{' || back == '}' || back == ':' || back == ',' || back == '\\') {
            continue;
        }
        // Handle trailing inline comment
        const size_t cmt = ln.find("//");
        if (cmt != std::string::npos) {
            size_t end = cmt;
            while (end > 0 && std::isspace(static_cast<unsigned char>(ln[end - 1]))) --end;
            if (end > 0 && ln[end - 1] != ';' && ln[end - 1] != '{' && ln[end - 1] != '}') {
                ln.insert(end, ";");
                return true;
            }
            continue;
        }
        size_t end = ln.size();
        while (end > 0 && std::isspace(static_cast<unsigned char>(ln[end - 1]))) --end;
        ln.insert(end, ";");
        return true;
    }
    return false;
}

} // namespace

// ============================================================================
// CompilerRepairEngine
// ============================================================================
std::string normalize_quotes(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (i + 2 < sv.size() &&
            static_cast<unsigned char>(sv[i]) == 0xE2 &&
            static_cast<unsigned char>(sv[i + 1]) == 0x80 &&
            (static_cast<unsigned char>(sv[i + 2]) == 0x98 ||
             static_cast<unsigned char>(sv[i + 2]) == 0x99)) {
            out.push_back('\'');
            i += 2;
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

std::string strip_ansi(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '\x1b' && i + 1 < sv.size() && sv[i + 1] == '[') {
            i += 2;
            while (i < sv.size() && !(sv[i] >= '@' && sv[i] <= '~')) ++i;
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

std::vector<CompilerDiagnostic> CompilerRepairEngine::parse_gcc_diagnostics(std::string_view stderr_text) {
    std::vector<CompilerDiagnostic> out;
    const std::string clean = normalize_quotes(strip_ansi(stderr_text));
    static const std::regex re(R"(^([^:\n]+):(\d+):(\d+):\s*(error|warning|fatal error|note):\s*(.+)$)");
    for (const auto& line : split_lines(clean)) {
        std::smatch m;
        if (std::regex_match(line, m, re)) {
            CompilerDiagnostic d;
            d.file = m[1].str();
            d.line = std::stoi(m[2].str());
            d.col = std::stoi(m[3].str());
            d.severity = (m[4].str() == "fatal error") ? "error" : m[4].str();
            d.message = m[5].str();
            out.push_back(std::move(d));
        }
    }
    return out;
}

std::vector<CompilerDiagnostic> CompilerRepairEngine::parse_python_diagnostics(std::string_view stderr_text) {
    std::vector<CompilerDiagnostic> out;
    static const std::regex file_re(R"(^\s*File \"([^\"]+)\", line (\d+))");
    static const std::regex err_re(R"(^(SyntaxError|IndentationError|TabError):\s*(.+)$)");
    std::string last_file;
    int last_line = 0;
    for (const auto& line : split_lines(stderr_text)) {
        std::smatch m;
        if (std::regex_search(line, m, file_re)) {
            last_file = m[1].str();
            last_line = std::stoi(m[2].str());
        } else if (std::regex_match(line, m, err_re)) {
            CompilerDiagnostic d;
            d.file = last_file;
            d.line = last_line;
            d.severity = "error";
            d.message = m[1].str() + ": " + m[2].str();
            out.push_back(std::move(d));
        }
    }
    return out;
}

std::vector<CompilerDiagnostic> CompilerRepairEngine::parse_node_diagnostics(std::string_view stderr_text) {
    std::vector<CompilerDiagnostic> out;
    static const std::regex loc_re(R"(^([^:\n]+):(\d+)$)");
    static const std::regex err_re(R"(^(SyntaxError|ReferenceError|TypeError):\s*(.+)$)");
    std::string last_file;
    int last_line = 0;
    for (const auto& line : split_lines(stderr_text)) {
        std::smatch m;
        if (std::regex_match(line, m, loc_re)) {
            last_file = m[1].str();
            last_line = std::stoi(m[2].str());
        } else if (std::regex_match(line, m, err_re)) {
            CompilerDiagnostic d;
            d.file = last_file;
            d.line = last_line;
            d.severity = "error";
            d.message = m[1].str() + ": " + m[2].str();
            out.push_back(std::move(d));
        }
    }
    return out;
}

RepairResult CompilerRepairEngine::repair_cpp_source(std::string_view source,
                                                     std::string_view compiler_bin,
                                                     int max_rounds,
                                                     std::string_view staging_dir,
                                                     bool run_binary,
                                                     int timeout_ms) {
    RepairResult res;
    res.final_source = std::string(source);
    res.staging_dir = make_staging_subdir(staging_dir, "yaver_cpp_verify");
    const std::string src_path = (fs::path(res.staging_dir) / "candidate.cpp").string();
    const std::string bin_path = (fs::path(res.staging_dir) / "candidate.out").string();
    res.source_path = src_path;
    res.binary_path = bin_path;

    const auto& hmap = header_map();

    for (int round = 0; round <= max_rounds; ++round) {
        std::string werr;
        if (!util::atomic_write_file(src_path, res.final_source, &werr)) {
            res.note = "failed to write staged source: " + werr;
            return res;
        }
        util::ExecOptions copts;
        copts.cwd = res.staging_dir;
        copts.timeout_ms = timeout_ms;
        copts.rlimit_cpu_sec = 10;
        copts.rlimit_as_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        copts.rlimit_fsize_bytes = 64ULL * 1024ULL * 1024ULL;

        res.compile_exec = util::run_exec_capture(
            {std::string(compiler_bin), "-std=c++20", "-O2", "-Wall", "-Wextra",
             "-fdiagnostics-color=never", src_path, "-o", bin_path},
            copts);
        res.diagnostics = parse_gcc_diagnostics(res.compile_exec.stderr_data);
        res.rounds_used = round;

        if (res.compile_exec.spawned && !res.compile_exec.timed_out && res.compile_exec.exit_code == 0) {
            res.ok = true;
            if (run_binary) {
                util::ExecOptions ropts;
                ropts.cwd = res.staging_dir;
                ropts.timeout_ms = timeout_ms;
                ropts.rlimit_cpu_sec = 5;
                ropts.rlimit_as_bytes = 512ULL * 1024ULL * 1024ULL;
                ropts.rlimit_fsize_bytes = 16ULL * 1024ULL * 1024ULL;
                res.run_exec = util::run_exec_capture({bin_path}, ropts);
            }
            return res;
        }

        if (round == max_rounds) break;

        bool changed = false;
        std::vector<std::string> lines = split_lines(res.final_source);
        std::set<std::string> headers_to_add;

        for (const auto& d : res.diagnostics) {
            if (d.severity != "error") continue;
            // 1) Missing header / undeclared identifier
            {
                static const std::regex undef_re(R"('(?:std::)?([A-Za-z_][A-Za-z0-9_]*)' (?:was not declared|has not been declared|is not a member of 'std'|does not name a type|incomplete type))");
                std::smatch m;
                if (std::regex_search(d.message, m, undef_re)) {
                    const std::string sym = m[1].str();
                    auto hit = hmap.find(sym);
                    if (hit != hmap.end() && !has_include(res.final_source, hit->second)) {
                        headers_to_add.insert(hit->second);
                    }
                    // Check if missing std:: prefix
                    if (d.message.find("was not declared") != std::string::npos ||
                        d.message.find("does not name a type") != std::string::npos) {
                        if (hit != hmap.end() && d.line > 0 && static_cast<size_t>(d.line) <= lines.size()) {
                            if (replace_bare_symbol_with_std(lines[static_cast<size_t>(d.line - 1)], sym)) {
                                res.applied_fixes.push_back("added std:: prefix for " + sym + " on line " + std::to_string(d.line));
                                changed = true;
                            }
                        }
                    }
                }
                // Explicit GCC hint: "did you mean 'std::foo'?"
                static const std::regex hint_re(R"(did you mean 'std::([A-Za-z_][A-Za-z0-9_]*)'\?)");
                if (std::regex_search(d.message, m, hint_re)) {
                    const std::string sym = m[1].str();
                    if (d.line > 0 && static_cast<size_t>(d.line) <= lines.size()) {
                        if (replace_bare_symbol_with_std(lines[static_cast<size_t>(d.line - 1)], sym)) {
                            res.applied_fixes.push_back("applied std::" + sym + " hint on line " + std::to_string(d.line));
                            changed = true;
                        }
                    }
                }
                // Explicit GCC hint: "is defined in header '<xxx>'"
                static const std::regex hdr_hint_re(R"(header '(<[^>]+>)')");
                if (std::regex_search(d.message, m, hdr_hint_re)) {
                    const std::string h = m[1].str();
                    if (!has_include(res.final_source, h)) headers_to_add.insert(h);
                }
            }

            // 2) Missing semicolon
            if (d.message.find("expected ';'") != std::string::npos ||
                d.message.find("expected ',' or ';'") != std::string::npos) {
                if (insert_missing_semicolon(lines, d.line)) {
                    res.applied_fixes.push_back("inserted missing ';' near line " + std::to_string(d.line));
                    changed = true;
                }
            }

            // 3) Missing closing brace at EOF
            if (d.message.find("expected '}' at end of input") != std::string::npos) {
                lines.emplace_back("}");
                res.applied_fixes.push_back("appended missing '}' at EOF");
                changed = true;
            }
            // 4) Unmatched closing brace
            if (d.message.find("expected declaration before '}' token") != std::string::npos &&
                d.line > 0 && static_cast<size_t>(d.line) <= lines.size()) {
                std::string& ln = lines[static_cast<size_t>(d.line - 1)];
                const size_t bp = ln.rfind('}');
                if (bp != std::string::npos) {
                    ln.erase(bp, 1);
                    res.applied_fixes.push_back("removed unmatched '}' on line " + std::to_string(d.line));
                    changed = true;
                }
            }
        }

        std::string updated = join_lines(lines);
        for (const auto& hdr : headers_to_add) {
            updated = insert_include(updated, hdr);
            res.applied_fixes.push_back("inserted #include " + hdr);
            changed = true;
        }
        if (!changed) {
            res.note = "no further deterministic repairs applicable";
            break;
        }
        res.final_source = std::move(updated);
    }

    if (!res.ok && res.note.empty()) res.note = "max repair rounds reached";
    return res;
}

RepairResult CompilerRepairEngine::repair_python_source(std::string_view source,
                                                        std::string_view python_bin,
                                                        int max_rounds,
                                                        std::string_view staging_dir,
                                                        int timeout_ms) {
    RepairResult res;
    res.final_source = std::string(source);
    res.staging_dir = make_staging_subdir(staging_dir, "yaver_py_verify");
    const std::string src_path = (fs::path(res.staging_dir) / "candidate.py").string();
    res.source_path = src_path;

    for (int round = 0; round <= max_rounds; ++round) {
        std::string werr;
        if (!util::atomic_write_file(src_path, res.final_source, &werr)) {
            res.note = "failed to write staged python: " + werr;
            return res;
        }
        util::ExecOptions opts;
        opts.cwd = res.staging_dir;
        opts.timeout_ms = timeout_ms;
        opts.rlimit_cpu_sec = 5;
        opts.rlimit_as_bytes = 512ULL * 1024ULL * 1024ULL;
        res.compile_exec = util::run_exec_capture(
            {std::string(python_bin), "-m", "py_compile", src_path}, opts);
        res.diagnostics = parse_python_diagnostics(res.compile_exec.stderr_data);
        res.rounds_used = round;

        if (res.compile_exec.spawned && !res.compile_exec.timed_out && res.compile_exec.exit_code == 0) {
            res.ok = true;
            return res;
        }
        if (round == max_rounds) break;

        bool changed = false;
        std::vector<std::string> lines = split_lines(res.final_source);
        // Normalize tabs to 4 spaces on TabError
        for (const auto& d : res.diagnostics) {
            if (d.message.find("TabError") != std::string::npos) {
                for (auto& ln : lines) {
                    size_t p = 0;
                    while ((p = ln.find('\t', p)) != std::string::npos) {
                        ln.replace(p, 1, "    ");
                        p += 4;
                        changed = true;
                    }
                }
                if (changed) res.applied_fixes.push_back("normalized tabs to 4 spaces");
            }
            if (d.message.find("expected ':'") != std::string::npos &&
                d.line > 0 && static_cast<size_t>(d.line) <= lines.size()) {
                std::string& ln = lines[static_cast<size_t>(d.line - 1)];
                const std::string tr = trim_copy(ln);
                if (!tr.empty() && tr.back() != ':') {
                    ln += ":";
                    res.applied_fixes.push_back("added missing ':' on line " + std::to_string(d.line));
                    changed = true;
                }
            }
        }
        if (!changed) {
            res.note = "no further deterministic Python repairs applicable";
            break;
        }
        res.final_source = join_lines(lines);
    }
    return res;
}

// ============================================================================
// ExecutionVerifier
// ============================================================================
util::ExecOptions ExecutionVerifier::default_opts() noexcept {
    util::ExecOptions opts;
    opts.timeout_ms = 5000;
    opts.max_stdout_bytes = 262144;
    opts.max_stderr_bytes = 65536;
    opts.rlimit_cpu_sec = 5;
    opts.rlimit_as_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.rlimit_fsize_bytes = 16ULL * 1024ULL * 1024ULL;
    return opts;
}

SandboxRunResult ExecutionVerifier::run_sandboxed(const std::vector<std::string>& argv,
                                                  const util::ExecOptions& opts) {
    SandboxRunResult res;
    util::ExecOptions eff = opts;
    if (eff.cwd.empty()) {
        eff.cwd = make_staging_subdir("/tmp", "yaver_sandbox_run");
    }
    const auto t0 = std::chrono::steady_clock::now();
    res.exec = util::run_exec_capture(argv, eff);
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.stdout_sha256 = util::sha256_hex(res.exec.stdout_data);
    res.ok = res.exec.spawned && !res.exec.timed_out && res.exec.exit_code == 0;
    return res;
}

ReplayResult ExecutionVerifier::verify_deterministic_replay(const std::vector<std::string>& argv,
                                                            int runs,
                                                            const util::ExecOptions& opts) {
    ReplayResult rr;
    if (runs < 1) runs = 1;
    rr.all_succeeded = true;
    rr.deterministic = true;
    for (int i = 0; i < runs; ++i) {
        auto r = run_sandboxed(argv, opts);
        if (!r.ok) rr.all_succeeded = false;
        if (!rr.hashes.empty() && rr.hashes[0] != r.stdout_sha256) rr.deterministic = false;
        rr.hashes.push_back(r.stdout_sha256);
        rr.runs.push_back(std::move(r));
    }
    return rr;
}

// ============================================================================
// PropertyTestHarness
// ============================================================================
PropertyResult PropertyTestHarness::check_int_property(const std::function<bool(int64_t)>& prop,
                                                       int trials,
                                                       int64_t min_val,
                                                       int64_t max_val,
                                                       uint64_t seed) {
    PropertyResult res;
    res.seed = seed;
    Rng64 rng(seed);
    for (int t = 1; t <= trials; ++t) {
        res.trials_run = t;
        const int64_t x = rng.next_int(min_val, max_val);
        if (!prop(x)) {
            int64_t bad = x;
            // Binary shrink toward 0
            int64_t lo = 0, hi = bad;
            for (int s = 0; s < 64 && lo != hi; ++s) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (mid == hi) break;
                ++res.shrink_steps;
                if (!prop(mid)) { bad = mid; hi = mid; }
                else { lo = mid + (hi > lo ? 1 : -1); }
            }
            res.passed = false;
            res.counterexample = std::to_string(bad);
            res.note = "property failed and shrunk";
            return res;
        }
    }
    res.passed = true;
    res.note = "all trials passed";
    return res;
}

PropertyResult PropertyTestHarness::check_double_property(const std::function<bool(double)>& prop,
                                                          int trials,
                                                          double min_val,
                                                          double max_val,
                                                          uint64_t seed) {
    PropertyResult res;
    res.seed = seed;
    Rng64 rng(seed);
    for (int t = 1; t <= trials; ++t) {
        res.trials_run = t;
        const double x = rng.next_double(min_val, max_val);
        if (!prop(x)) {
            double bad = x;
            double lo = 0.0, hi = bad;
            for (int s = 0; s < 40; ++s) {
                const double mid = 0.5 * (lo + hi);
                ++res.shrink_steps;
                if (!prop(mid)) { bad = mid; hi = mid; }
                else { lo = mid; }
            }
            res.passed = false;
            std::ostringstream oss;
            oss << bad;
            res.counterexample = oss.str();
            res.note = "property failed and shrunk";
            return res;
        }
    }
    res.passed = true;
    res.note = "all trials passed";
    return res;
}

PropertyResult PropertyTestHarness::check_differential(const std::function<double(double)>& ref_fn,
                                                       const std::function<double(double)>& cand_fn,
                                                       int trials,
                                                       double min_val,
                                                       double max_val,
                                                       double tol,
                                                       uint64_t seed) {
    return check_double_property([&](double x) {
        const double a = ref_fn(x);
        const double b = cand_fn(x);
        if (std::isnan(a) && std::isnan(b)) return true;
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        return std::abs(a - b) <= tol * std::max(1.0, std::abs(a));
    }, trials, min_val, max_val, seed);
}

// ============================================================================
// ArtifactSemanticValidator
// ============================================================================
ValidationResult ArtifactSemanticValidator::validate_svg(std::string_view svg) {
    ValidationResult res;
    if (svg.find("<svg") == std::string_view::npos || svg.find("</svg>") == std::string_view::npos) {
        res.errors.push_back("missing <svg>...</svg> root wrapper");
        return res;
    }

    // Check viewBox has 4 finite numbers and positive w, h
    {
        static const std::regex vb_re(R"xxx(viewBox\s*=\s*["']([^"']+)["'])xxx");
        std::smatch m;
        const std::string s(svg);
        if (std::regex_search(s, m, vb_re)) {
            std::istringstream iss(m[1].str());
            double vx = 0, vy = 0, vw = 0, vh = 0;
            if (!(iss >> vx >> vy >> vw >> vh) || vw <= 0.0 || vh <= 0.0) {
                res.errors.push_back("invalid numeric viewBox (requires 4 numbers with w,h > 0)");
            }
        } else {
            res.warnings.push_back("missing viewBox attribute");
        }
    }

    static const std::set<std::string> kPrimitives = {
        "path", "circle", "ellipse", "rect", "line", "polyline", "polygon", "text", "image", "g"
    };

    std::vector<std::string> stack;
    int primitive_count = 0;
    size_t i = 0;
    while (i < svg.size()) {
        const size_t lt = svg.find('<', i);
        if (lt == std::string_view::npos) break;
        if (svg.substr(lt, 4) == "<!--") {
            const size_t end = svg.find("-->", lt + 4);
            if (end == std::string_view::npos) { res.errors.push_back("unterminated XML comment"); break; }
            i = end + 3;
            continue;
        }
        if (svg.substr(lt, 2) == "<?") {
            const size_t end = svg.find("?>", lt + 2);
            if (end == std::string_view::npos) { res.errors.push_back("unterminated XML PI"); break; }
            i = end + 2;
            continue;
        }
        // Scan tag end respecting quotes
        size_t p = lt + 1;
        char in_q = '\0';
        while (p < svg.size()) {
            const char c = svg[p];
            if (in_q) { if (c == in_q) in_q = '\0'; }
            else if (c == '"' || c == '\'') in_q = c;
            else if (c == '>') break;
            ++p;
        }
        if (p >= svg.size() || in_q != '\0') {
            res.errors.push_back("unterminated tag or attribute quote");
            break;
        }
        std::string_view tag_body = svg.substr(lt + 1, p - lt - 1);
        i = p + 1;
        if (tag_body.empty()) continue;

        const bool is_close = (tag_body.front() == '/');
        if (is_close) tag_body.remove_prefix(1);
        const bool self_close = (!is_close && !tag_body.empty() && tag_body.back() == '/');
        if (self_close) tag_body.remove_suffix(1);

        size_t nend = 0;
        while (nend < tag_body.size() && !std::isspace(static_cast<unsigned char>(tag_body[nend]))) ++nend;
        const std::string tname(tag_body.substr(0, nend));
        if (tname.empty()) continue;

        if (is_close) {
            if (stack.empty() || stack.back() != tname) {
                res.errors.push_back("mismatched closing tag </" + tname + ">");
            } else {
                stack.pop_back();
            }
        } else {
            if (kPrimitives.count(tname)) ++primitive_count;
            if (!self_close) stack.push_back(tname);
        }
    }

    if (!stack.empty()) res.errors.push_back("unclosed XML tag <" + stack.back() + ">");
    if (primitive_count == 0) res.errors.push_back("SVG contains no drawing primitives");
    res.valid = res.errors.empty();
    res.summary = res.valid ? ("valid SVG (" + std::to_string(primitive_count) + " primitives)")
                            : res.errors.front();
    return res;
}

ValidationResult ArtifactSemanticValidator::validate_html_offline(std::string_view html) {
    ValidationResult res;
    const std::string low = lower_copy(html);
    if (low.find("<html") == std::string::npos || low.find("</html>") == std::string::npos) {
        res.warnings.push_back("missing <html>...</html> wrapper");
    }
    // Check for external network references
    static const std::regex ext_attr_re(R"xxx((?:src|href|action|poster)\s*=\s*["']\s*https?://)xxx", std::regex::icase);
    static const std::regex ext_js_re(R"((?:fetch|XMLHttpRequest|WebSocket|EventSource)\s*\()", std::regex::icase);
    static const std::regex ext_css_re(R"(@import\s+(?:url\s*\()?\s*["']?\s*https?://)", std::regex::icase);
    const std::string s(html);
    if (std::regex_search(s, ext_attr_re)) res.errors.push_back("external http(s) URL in HTML attribute");
    if (std::regex_search(s, ext_css_re)) res.errors.push_back("external @import URL in CSS");
    if (std::regex_search(s, ext_js_re) && low.find("https://") != std::string::npos) {
        res.errors.push_back("network fetch/XHR referencing external https:// URL");
    }
    if (low.find("http://") != std::string::npos || low.find("https://") != std::string::npos) {
        // Allow W3C SVG XMLNS only; flag anything else in script/link/img
        if (low.find("<script") != std::string::npos &&
            std::regex_search(s, std::regex(R"(<script[^>]+https?://)", std::regex::icase))) {
            res.errors.push_back("external <script> URL forbidden offline");
        }
    }
    if (low.find("content-security-policy") == std::string::npos) {
        res.warnings.push_back("missing Content-Security-Policy meta tag");
    }
    res.valid = res.errors.empty();
    res.summary = res.valid ? "offline-clean HTML" : res.errors.front();
    return res;
}

ValidationResult ArtifactSemanticValidator::validate_gif89a(const std::vector<uint8_t>& data) {
    ValidationResult res;
    if (data.size() < 14) {
        res.errors.push_back("GIF data too short (< 14 bytes)");
        return res;
    }
    if (!(data[0]=='G' && data[1]=='I' && data[2]=='F' && data[3]=='8' && data[4]=='9' && data[5]=='a')) {
        res.errors.push_back("invalid GIF89a magic header");
        return res;
    }
    const uint16_t width = static_cast<uint16_t>(data[6] | (data[7] << 8));
    const uint16_t height = static_cast<uint16_t>(data[8] | (data[9] << 8));
    if (width == 0 || height == 0) {
        res.errors.push_back("invalid GIF logical screen dimensions");
        return res;
    }
    const uint8_t packed = data[10];
    size_t pos = 13;
    if (packed & 0x80u) {
        const size_t gct_size = size_t{3} * (size_t{1} << ((packed & 0x07u) + 1u));
        if (pos + gct_size > data.size()) {
            res.errors.push_back("truncated global color table");
            return res;
        }
        pos += gct_size;
    }

    auto skip_subblocks = [&]() -> bool {
        while (pos < data.size()) {
            const uint8_t sz = data[pos++];
            if (sz == 0) return true;
            if (pos + sz > data.size()) return false;
            pos += sz;
        }
        return false;
    };

    bool saw_trailer = false;
    while (pos < data.size()) {
        const uint8_t intro = data[pos++];
        if (intro == 0x3Bu) {
            saw_trailer = true;
            break;
        } else if (intro == 0x21u) {
            if (pos >= data.size()) { res.errors.push_back("truncated extension block"); return res; }
            ++pos; // label
            if (!skip_subblocks()) { res.errors.push_back("truncated extension sub-block"); return res; }
        } else if (intro == 0x2Cu) {
            if (pos + 9 > data.size()) { res.errors.push_back("truncated image descriptor"); return res; }
            const uint8_t lpacked = data[pos + 8];
            pos += 9;
            if (lpacked & 0x80u) {
                const size_t lct_size = size_t{3} * (size_t{1} << ((lpacked & 0x07u) + 1u));
                if (pos + lct_size > data.size()) { res.errors.push_back("truncated local color table"); return res; }
                pos += lct_size;
            }
            if (pos >= data.size()) { res.errors.push_back("missing LZW min code size"); return res; }
            const uint8_t lzw_min = data[pos++];
            if (lzw_min < 2 || lzw_min > 8) {
                res.errors.push_back("invalid LZW minimum code size");
                return res;
            }
            if (!skip_subblocks()) { res.errors.push_back("truncated LZW image sub-blocks"); return res; }
            ++res.frame_count;
        } else {
            res.errors.push_back("unexpected GIF block introducer byte");
            return res;
        }
    }

    if (!saw_trailer) res.errors.push_back("missing GIF 0x3B trailer");
    if (res.frame_count <= 0) res.errors.push_back("GIF contains zero image frames");
    res.valid = res.errors.empty();
    res.summary = res.valid ? ("valid GIF89a " + std::to_string(width) + "x" + std::to_string(height) +
                               " frames=" + std::to_string(res.frame_count))
                            : res.errors.front();
    return res;
}

ValidationResult ArtifactSemanticValidator::validate_json_schema(std::string_view json_str,
                                                                 const JsonSchema& schema) {
    ValidationResult res;
    yaver::json::Value val;
    std::string err;
    if (!yaver::json::parse(json_str, val, &err)) {
        res.errors.push_back("invalid JSON: " + err);
        res.summary = res.errors.front();
        return res;
    }
    if (!DeterministicToolBuilder::validate_against_schema(val, schema, &err)) {
        res.errors.push_back("schema mismatch: " + err);
        res.summary = res.errors.front();
        return res;
    }
    res.valid = true;
    res.summary = "valid JSON matching schema";
    return res;
}

ValidationResult ArtifactSemanticValidator::validate_compute_ir(const cognition::ComputeIR& ir,
                                                                double max_residual) {
    ValidationResult res;
    if (!ir.verified) res.errors.push_back("ComputeIR verified flag is false");
    if (ir.result_text.empty()) res.errors.push_back("ComputeIR result_text is empty");
    if (!std::isfinite(ir.residual_error) || ir.residual_error > max_residual) {
        res.errors.push_back("ComputeIR residual_error exceeds tolerance");
    }
    res.valid = res.errors.empty();
    res.summary = res.valid ? "verified ComputeIR certificate" : res.errors.front();
    return res;
}

} // namespace yaver::compute
