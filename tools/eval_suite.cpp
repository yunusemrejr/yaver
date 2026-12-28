#include "eval/eval_harness.hpp"
#include "tools/proc_util.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --quick            Run faster reduced-trial evaluation + ablations\n"
        << "  --ablations-only   Run only the 8 controlled ablation studies\n"
        << "  --json <path>      Atomically write full JSON report to <path>\n"
        << "  --md <path>        Atomically write Markdown report to <path>\n"
        << "  --seed <N>         Set fixed deterministic PRNG seed (uint64)\n"
        << "  --help             Show this help message and exit\n";
}

bool parse_u64(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    errno = 0;
    const unsigned long long val = std::strtoull(tmp.c_str(), &end, 0);
    if (errno != 0 || end == tmp.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    yaver::eval::EvalConfig cfg;
    std::string json_path;
    std::string md_path;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--quick") {
            cfg.quick = true;
        } else if (arg == "--ablations-only") {
            cfg.run_dimensions = false;
            cfg.run_ablations = true;
        } else if (arg == "--json") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --json requires a file path\n";
                return 2;
            }
            json_path = argv[++i];
        } else if (arg == "--md") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --md requires a file path\n";
                return 2;
            }
            md_path = argv[++i];
        } else if (arg == "--seed") {
            if (i + 1 >= argc || !parse_u64(argv[++i], cfg.seed)) {
                std::cerr << "Error: --seed requires a valid unsigned integer\n";
                return 2;
            }
        } else {
            std::cerr << "Error: unknown option '" << arg << "'\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    const yaver::eval::EvalReport report = yaver::eval::OfflineEvalSuite::run(cfg);
    const std::string md = report.to_markdown();
    std::cout << md;

    if (!json_path.empty()) {
        std::string err;
        const std::string payload = yaver::json::dump(report.to_json(), 2) + "\n";
        if (!yaver::util::atomic_write_file(json_path, payload, &err)) {
            std::cerr << "Error writing JSON report to '" << json_path << "': " << err << "\n";
            return 1;
        }
    }
    if (!md_path.empty()) {
        std::string err;
        if (!yaver::util::atomic_write_file(md_path, md, &err)) {
            std::cerr << "Error writing Markdown report to '" << md_path << "': " << err << "\n";
            return 1;
        }
    }

    return report.all_passed() ? 0 : 1;
}
