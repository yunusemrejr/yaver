#pragma once

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <signal.h>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace yaver::util {

namespace fs = std::filesystem;

inline int64_t unix_now_sec() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// Crash-safe atomic write: writes temp file in target directory, fsyncs file,
// atomically renames over target, and fsyncs parent directory. Never leaves
// partially written files and never deletes the target file.
inline bool atomic_write_file(const fs::path& target,
                              std::string_view content,
                              std::string* err = nullptr,
                              mode_t mode = 0644) {
    static std::atomic<uint64_t> seq{0};
    std::error_code ec;
    const fs::path parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
    fs::create_directories(parent, ec);
    if (ec) {
        if (err) *err = "failed to create parent directory: " + ec.message();
        return false;
    }

    const std::string tmp_name = target.filename().string() + ".tmp." +
                                 std::to_string(static_cast<long>(::getpid())) + "." +
                                 std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    const fs::path tmp_path = parent / tmp_name;

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
    if (fd < 0) {
        if (err) *err = std::string("open temp failed: ") + std::strerror(errno);
        return false;
    }

    size_t written = 0;
    while (written < content.size()) {
        const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("write failed: ") + std::strerror(errno);
            ::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }

    if (::fsync(fd) != 0) {
        if (err) *err = std::string("fsync failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    if (::close(fd) != 0) {
        if (err) *err = std::string("close failed: ") + std::strerror(errno);
        return false;
    }

    if (::rename(tmp_path.c_str(), target.c_str()) != 0) {
        if (err) *err = std::string("rename failed: ") + std::strerror(errno);
        return false;
    }

    const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
    return true;
}

// Prefix relative paths beginning with '-' so external tools never parse them as flags.
inline std::string safe_cli_path(const std::string& path) {
    if (!path.empty() && path[0] == '-') return "./" + path;
    return path;
}

// Compact FIPS 180-4 SHA-256 hex digest (zero external dependencies).
inline std::string sha256_hex(std::string_view data) {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); };

    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8u;
    std::string msg;
    msg.reserve(data.size() + 72);
    msg.append(data);
    msg.push_back(static_cast<char>(0x80));
    while ((msg.size() % 64u) != 56u) msg.push_back('\0');
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xFFu));
    }

    for (size_t offset = 0; offset < msg.size(); offset += 64u) {
        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(msg.data() + offset + i * 4);
            w[i] = (static_cast<uint32_t>(p[0]) << 24) |
                   (static_cast<uint32_t>(p[1]) << 16) |
                   (static_cast<uint32_t>(p[2]) << 8) |
                   static_cast<uint32_t>(p[3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.resize(64);
    for (size_t i = 0; i < 8; ++i) {
        for (int j = 7; j >= 0; --j) {
            hex[i * 8 + static_cast<size_t>(7 - j)] = kHex[(h[i] >> (j * 4)) & 0xFu];
        }
    }
    return hex;
}

struct ExecOptions {
    std::string cwd;
    std::vector<std::string> env_override; // empty = inherit current env
    int timeout_ms = 10000;
    size_t max_stdout_bytes = 65536;
    size_t max_stderr_bytes = 16384;
    uint64_t rlimit_cpu_sec = 0;
    uint64_t rlimit_as_bytes = 0;
    uint64_t rlimit_fsize_bytes = 0;
};

struct ExecResult {
    bool spawned = false;
    bool timed_out = false;
    bool stdout_truncated = false;
    bool stderr_truncated = false;
    int exit_code = -1;
    int term_signal = 0;
    std::string stdout_data;
    std::string stderr_data;
    std::string error;
};

// Safe fork/execvp runner with non-blocking pipe capture, hard output cap,
// monotonic wall-clock timeout (SIGTERM -> SIGKILL), optional RLIMITs, and no shell.
inline ExecResult run_exec_capture(const std::vector<std::string>& argv,
                                   const ExecOptions& opts = {}) {
    ExecResult res;
    if (argv.empty()) {
        res.error = "empty argv";
        return res;
    }

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe2(out_pipe, O_CLOEXEC) != 0) {
        res.error = std::string("pipe2 stdout failed: ") + std::strerror(errno);
        return res;
    }
    if (::pipe2(err_pipe, O_CLOEXEC) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        res.error = std::string("pipe2 stderr failed: ") + std::strerror(errno);
        return res;
    }

    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
    c_argv.push_back(nullptr);

    std::vector<char*> c_env;
    if (!opts.env_override.empty()) {
        c_env.reserve(opts.env_override.size() + 1);
        for (const auto& e : opts.env_override) c_env.push_back(const_cast<char*>(e.c_str()));
        c_env.push_back(nullptr);
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        res.error = std::string("fork failed: ") + std::strerror(errno);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        return res;
    }

    if (pid == 0) {
        // Put child in its own process group so timeout kills descendants too.
        (void)::setpgid(0, 0);

        const int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (devnull >= 0) {
            (void)::dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        (void)::dup2(out_pipe[1], STDOUT_FILENO);
        (void)::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);

        if (!opts.cwd.empty()) {
            if (::chdir(opts.cwd.c_str()) != 0) _exit(126);
        }

        if (opts.rlimit_cpu_sec > 0) {
            struct rlimit rl{};
            rl.rlim_cur = static_cast<rlim_t>(opts.rlimit_cpu_sec);
            rl.rlim_max = static_cast<rlim_t>(opts.rlimit_cpu_sec);
            (void)::setrlimit(RLIMIT_CPU, &rl);
        }
        if (opts.rlimit_as_bytes > 0) {
            struct rlimit rl{};
            rl.rlim_cur = static_cast<rlim_t>(opts.rlimit_as_bytes);
            rl.rlim_max = static_cast<rlim_t>(opts.rlimit_as_bytes);
            (void)::setrlimit(RLIMIT_AS, &rl);
        }
        if (opts.rlimit_fsize_bytes > 0) {
            struct rlimit rl{};
            rl.rlim_cur = static_cast<rlim_t>(opts.rlimit_fsize_bytes);
            rl.rlim_max = static_cast<rlim_t>(opts.rlimit_fsize_bytes);
            (void)::setrlimit(RLIMIT_FSIZE, &rl);
        }

        if (!c_env.empty()) {
            ::environ = c_env.data();
        }
        ::execvp(c_argv[0], c_argv.data());
        _exit(127);
    }

    res.spawned = true;
    (void)::setpgid(pid, pid); // Eliminate race before timeout kill(-pid, ...)
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    (void)::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    (void)::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(opts.timeout_ms > 0 ? opts.timeout_ms : 10000);

    bool out_open = true;
    bool err_open = true;
    char buf[8192];

    while (out_open || err_open) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(-pid, SIGTERM);
            // Brief grace period before SIGKILL.
            usleep(100000);
            ::kill(-pid, SIGKILL);
            break;
        }
        const int remain_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());

        struct pollfd fds[2]{};
        nfds_t nfds = 0;
        if (out_open) {
            fds[nfds].fd = out_pipe[0];
            fds[nfds].events = POLLIN | POLLHUP;
            ++nfds;
        }
        if (err_open) {
            fds[nfds].fd = err_pipe[0];
            fds[nfds].events = POLLIN | POLLHUP;
            ++nfds;
        }
        const int pr = ::poll(fds, nfds, remain_ms > 50 ? 50 : remain_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (nfds_t i = 0; i < nfds; ++i) {
            const bool is_out = (fds[i].fd == out_pipe[0]);
            if (fds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                for (;;) {
                    const ssize_t n = ::read(fds[i].fd, buf, sizeof(buf));
                    if (n > 0) {
                        std::string& dst = is_out ? res.stdout_data : res.stderr_data;
                        const size_t cap = is_out ? opts.max_stdout_bytes : opts.max_stderr_bytes;
                        if (dst.size() < cap) {
                            const size_t take = std::min(static_cast<size_t>(n), cap - dst.size());
                            dst.append(buf, take);
                            if (take < static_cast<size_t>(n)) {
                                if (is_out) res.stdout_truncated = true;
                                else res.stderr_truncated = true;
                            }
                        } else {
                            if (is_out) res.stdout_truncated = true;
                            else res.stderr_truncated = true;
                            // Stop draining runaway bombs immediately on stdout cap.
                            if (is_out && dst.size() >= cap) {
                                ::kill(-pid, SIGTERM);
                                const auto short_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
                                if (short_dl < deadline) deadline = short_dl;
                                out_open = false;
                                break;
                            }
                        }
                    } else if (n == 0) {
                        if (is_out) out_open = false;
                        else err_open = false;
                        break;
                    } else {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        if (errno == EINTR) continue;
                        if (is_out) out_open = false;
                        else err_open = false;
                        break;
                    }
                }
            }
        }
    }

    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    for (;;) {
        const pid_t wr = ::waitpid(pid, &status, 0);
        if (wr < 0 && errno == EINTR) continue;
        if (wr == pid) {
            if (WIFEXITED(status)) {
                res.exit_code = WEXITSTATUS(status);
            } else if (WIFSIGNALED(status)) {
                res.term_signal = WTERMSIG(status);
                res.exit_code = 128 + res.term_signal;
            }
        }
        break;
    }
    return res;
}

} // namespace yaver::util
