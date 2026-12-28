#include "visual/game_project_engine.hpp"

#include "tools/mini_json.hpp"
#include "tools/proc_util.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace yaver::visual {

namespace {

constexpr char kOfflineCsp[] =
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;";

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double rand_u01(uint64_t& state) noexcept {
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

std::string sanitize_ident(std::string_view raw, std::string_view fallback = "yaver_project") {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c)) out.push_back(static_cast<char>(std::tolower(c)));
        else if (c == '_' || c == '-' || c == ' ') {
            if (!out.empty() && out.back() != '_') out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    if (out.empty()) out = std::string(fallback);
    if (std::isdigit(static_cast<unsigned char>(out.front()))) out.insert(out.begin(), 'p');
    return out;
}

std::string html_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 16);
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

std::string sanitize_svg_embed(std::string_view svg) {
    if (svg.empty()) return "";
    // Reject non-SVG or anything containing scripts, event handlers, or external URLs.
    std::string lower;
    lower.reserve(svg.size());
    for (unsigned char c : svg) lower.push_back(static_cast<char>(std::tolower(c)));
    if (lower.find("<svg") == std::string::npos || lower.find("</svg>") == std::string::npos) return "";
    if (lower.find("<script") != std::string::npos ||
        lower.find("javascript:") != std::string::npos ||
        lower.find("http://") != std::string::npos ||
        lower.find("https://") != std::string::npos ||
        lower.find("onload=") != std::string::npos ||
        lower.find("onerror=") != std::string::npos ||
        lower.find("onclick=") != std::string::npos ||
        lower.find("<foreignobject") != std::string::npos) {
        return "";
    }
    return std::string(svg);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

cognition::ArtifactIR make_text_artifact(std::string_view kind,
                                         std::string_view title,
                                         std::string_view mime,
                                         std::string_view payload,
                                         bool verified = true,
                                         std::string_view report = "ok") {
    cognition::ArtifactIR art;
    art.sha256 = util::sha256_hex(payload);
    art.handle = "art://" + art.sha256.substr(0, 16);
    art.kind = std::string(kind);
    art.title = std::string(title);
    art.mime_type = std::string(mime);
    art.text_payload = std::string(payload);
    art.state = cognition::LifecycleState::STAGED;
    art.valid_from_ts = util::unix_now_sec();
    art.verified = verified;
    art.verification_report = std::string(report);
    return art;
}

// Decode next UTF-8 codepoint from sv starting at pos; advances pos.
uint32_t next_utf8_cp(std::string_view sv, size_t& pos) noexcept {
    if (pos >= sv.size()) return 0;
    const unsigned char c0 = static_cast<unsigned char>(sv[pos]);
    if (c0 < 0x80u) { ++pos; return c0; }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1 < sv.size()) {
        const unsigned char c1 = static_cast<unsigned char>(sv[pos + 1]);
        pos += 2;
        return ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2 < sv.size()) {
        const unsigned char c1 = static_cast<unsigned char>(sv[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(sv[pos + 2]);
        pos += 3;
        return ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3 < sv.size()) {
        const unsigned char c1 = static_cast<unsigned char>(sv[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(sv[pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(sv[pos + 3]);
        pos += 4;
        return ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
    }
    ++pos;
    return c0;
}

bool is_turkish_vowel(uint32_t cp) noexcept {
    switch (cp) {
        case 'a': case 'A':
        case 'e': case 'E':
        case 'i': case 'I':
        case 'o': case 'O':
        case 'u': case 'U':
        case 0x0131: // ı
        case 0x0130: // İ
        case 0x00F6: // ö
        case 0x00D6: // Ö
        case 0x00FC: // ü
        case 0x00DC: // Ü
        case 0x00E2: case 0x00C2: // â Â
        case 0x00EE: case 0x00CE: // î Î
        case 0x00FB: case 0x00DB: // û Û
            return true;
        default:
            return false;
    }
}

bool is_turkish_specific_cp(uint32_t cp) noexcept {
    switch (cp) {
        case 0x0131: case 0x0130: // ı İ
        case 0x011F: case 0x011E: // ğ Ğ
        case 0x015F: case 0x015E: // ş Ş
        case 0x00E7: case 0x00C7: // ç Ç
        case 0x00F6: case 0x00D6: // ö Ö
        case 0x00FC: case 0x00DC: // ü Ü
            return true;
        default:
            return false;
    }
}

uint32_t lower_cp(uint32_t cp) noexcept {
    if (cp >= 'A' && cp <= 'Z') {
        if (cp == 'I') return 'i';
        return cp + 32;
    }
    if (cp == 0x0130) return 'i';
    if (cp == 0x011E) return 0x011F;
    if (cp == 0x015E) return 0x015F;
    if (cp == 0x00C7) return 0x00E7;
    if (cp == 0x00D6) return 0x00F6;
    if (cp == 0x00DC) return 0x00FC;
    return cp;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool is_word_cp(uint32_t cp) noexcept {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    return cp >= 0x00C0 && cp <= 0x017F;
}

int count_english_syllables(std::string_view word) {
    std::string w;
    w.reserve(word.size());
    for (unsigned char c : word) {
        if (std::isalpha(c)) w.push_back(static_cast<char>(std::tolower(c)));
    }
    if (w.empty()) return 0;
    if (w.size() <= 2) return 1;

    auto is_v = [](char c) noexcept {
        return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
    };

    int count = 0;
    bool prev_v = false;
    for (char c : w) {
        const bool v = is_v(c);
        if (v && !prev_v) ++count;
        prev_v = v;
    }
    if (w.size() >= 3 && w.back() == 'e') {
        const char prev = w[w.size() - 2];
        const char prev2 = w[w.size() - 3];
        const bool is_le = (prev == 'l' && !is_v(prev2));
        if (!is_le && !is_v(prev)) --count;
    }
    // Common diphthongs/suffixes like -es/-ed after non-sibilant/non-dental
    if (w.size() >= 4 && w.substr(w.size() - 2) == "ed") {
        const char c3 = w[w.size() - 3];
        if (c3 != 't' && c3 != 'd' && !is_v(c3)) --count;
    }
    return std::max(1, count);
}

int count_turkish_syllables(std::string_view word) {
    int vowels = 0;
    size_t pos = 0;
    while (pos < word.size()) {
        const uint32_t cp = next_utf8_cp(word, pos);
        if (is_turkish_vowel(cp)) ++vowels;
    }
    return vowels;
}

} // namespace

// ============================================================================
// 1. Deterministic Game Primitives (namespace yaver::visual::game)
// ============================================================================
namespace game {

CollisionHit collide_aabb(const AABB& a, const AABB& b) noexcept {
    CollisionHit hit;
    const double ox = std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x);
    const double oy = std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y);
    if (ox <= 0.0 || oy <= 0.0) return hit;
    hit.hit = true;
    const double acx = a.x + 0.5 * a.w, acy = a.y + 0.5 * a.h;
    const double bcx = b.x + 0.5 * b.w, bcy = b.y + 0.5 * b.h;
    if (ox < oy) {
        hit.depth = ox;
        hit.normal = {(bcx >= acx) ? 1.0 : -1.0, 0.0};
    } else {
        hit.depth = oy;
        hit.normal = {0.0, (bcy >= acy) ? 1.0 : -1.0};
    }
    return hit;
}

CollisionHit collide_circle(const Circle& a, const Circle& b) noexcept {
    CollisionHit hit;
    const double dx = b.cx - a.cx;
    const double dy = b.cy - a.cy;
    const double rsum = a.r + b.r;
    const double d2 = dx * dx + dy * dy;
    if (d2 >= rsum * rsum) return hit;
    const double d = std::sqrt(d2);
    hit.hit = true;
    hit.depth = rsum - d;
    if (d > 1e-9) hit.normal = {dx / d, dy / d};
    else hit.normal = {1.0, 0.0};
    return hit;
}

CollisionHit collide_sat(const ConvexPoly2D& a, const ConvexPoly2D& b) {
    CollisionHit hit;
    if (a.verts.size() < 3 || b.verts.size() < 3) return hit;

    double min_overlap = std::numeric_limits<double>::infinity();
    compute::Vec2 best_axis{0.0, 0.0};

    auto project = [](const ConvexPoly2D& p, compute::Vec2 axis, double& lo, double& hi) {
        lo = hi = p.verts[0].dot(axis);
        for (size_t i = 1; i < p.verts.size(); ++i) {
            const double d = p.verts[i].dot(axis);
            if (d < lo) lo = d;
            if (d > hi) hi = d;
        }
    };

    auto test_axes = [&](const ConvexPoly2D& poly) -> bool {
        const size_t n = poly.verts.size();
        for (size_t i = 0; i < n; ++i) {
            const compute::Vec2 p0 = poly.verts[i];
            const compute::Vec2 p1 = poly.verts[(i + 1) % n];
            const compute::Vec2 edge = p1 - p0;
            const double len = edge.norm();
            if (len < 1e-12) continue;
            const compute::Vec2 axis{-edge.y / len, edge.x / len};
            double a_lo, a_hi, b_lo, b_hi;
            project(a, axis, a_lo, a_hi);
            project(b, axis, b_lo, b_hi);
            const double overlap = std::min(a_hi, b_hi) - std::max(a_lo, b_lo);
            if (overlap <= 0.0) return false;
            if (overlap < min_overlap) {
                min_overlap = overlap;
                best_axis = axis;
            }
        }
        return true;
    };

    if (!test_axes(a) || !test_axes(b)) return hit;

    auto centroid = [](const ConvexPoly2D& p) {
        compute::Vec2 c{0.0, 0.0};
        for (const auto& v : p.verts) c = c + v;
        return c / static_cast<double>(p.verts.size());
    };
    const compute::Vec2 dir = centroid(b) - centroid(a);
    if (dir.dot(best_axis) < 0.0) best_axis = best_axis * -1.0;

    hit.hit = true;
    hit.depth = min_overlap;
    hit.normal = best_axis;
    return hit;
}

void resolve_impulse_2d(RigidBody2D& a, RigidBody2D& b, const CollisionHit& hit) noexcept {
    if (!hit.hit) return;
    const double inv_a = a.is_static ? 0.0 : (a.mass > 1e-9 ? 1.0 / a.mass : 0.0);
    const double inv_b = b.is_static ? 0.0 : (b.mass > 1e-9 ? 1.0 / b.mass : 0.0);
    const double inv_sum = inv_a + inv_b;
    if (inv_sum <= 1e-12) return;

    // Positional correction
    const compute::Vec2 corr = hit.normal * (hit.depth / inv_sum);
    a.pos = a.pos - corr * inv_a;
    b.pos = b.pos + corr * inv_b;

    const compute::Vec2 rv = b.vel - a.vel;
    const double vel_along_n = rv.dot(hit.normal);
    if (vel_along_n > 0.0) return;

    const double e = std::min(a.restitution, b.restitution);
    const double j = -(1.0 + e) * vel_along_n / inv_sum;
    const compute::Vec2 impulse = hit.normal * j;
    a.vel = a.vel - impulse * inv_a;
    b.vel = b.vel + impulse * inv_b;
}

GridMap generate_bsp_dungeon(int w, int h, uint64_t seed) {
    w = std::clamp(w, 12, 160);
    h = std::clamp(h, 12, 160);
    GridMap gm{w, h, std::vector<uint8_t>(static_cast<size_t>(w) * static_cast<size_t>(h), 1)};
    uint64_t rng = seed ? seed : 1337ULL;

    struct Rect { int x, y, w, h; };
    std::vector<Rect> leaves;
    leaves.push_back({1, 1, w - 2, h - 2});

    for (int iter = 0; iter < 5; ++iter) {
        std::vector<Rect> next;
        for (const auto& r : leaves) {
            const bool split_h = (r.h > r.w * 1.15) ? true : (r.w > r.h * 1.15 ? false : (splitmix64(rng) & 1u) != 0);
            if (split_h && r.h >= 12) {
                const int cut = 5 + static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(r.h - 9));
                next.push_back({r.x, r.y, r.w, cut});
                next.push_back({r.x, r.y + cut, r.w, r.h - cut});
            } else if (!split_h && r.w >= 12) {
                const int cut = 5 + static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(r.w - 9));
                next.push_back({r.x, r.y, cut, r.h});
                next.push_back({r.x + cut, r.y, r.w - cut, r.h});
            } else {
                next.push_back(r);
            }
        }
        leaves = std::move(next);
    }

    std::vector<GridPoint> centers;
    centers.reserve(leaves.size());
    for (const auto& l : leaves) {
        const int rw = std::max(3, l.w - 2 - static_cast<int>(splitmix64(rng) % 2));
        const int rh = std::max(3, l.h - 2 - static_cast<int>(splitmix64(rng) % 2));
        const int rx = l.x + 1;
        const int ry = l.y + 1;
        for (int y = ry; y < std::min(h - 1, ry + rh); ++y) {
            for (int x = rx; x < std::min(w - 1, rx + rw); ++x) {
                gm.set(x, y, 0);
            }
        }
        centers.push_back({rx + rw / 2, ry + rh / 2});
    }

    // Carve L-corridors connecting consecutive room centers
    for (size_t i = 1; i < centers.size(); ++i) {
        int x = centers[i - 1].x, y = centers[i - 1].y;
        const int tx = centers[i].x, ty = centers[i].y;
        while (x != tx) { gm.set(x, y, 0); x += (tx > x) ? 1 : -1; }
        while (y != ty) { gm.set(x, y, 0); y += (ty > y) ? 1 : -1; }
        gm.set(tx, ty, 0);
    }
    return gm;
}

GridMap generate_cellular_cavern(int w, int h, uint64_t seed, int steps) {
    w = std::clamp(w, 8, 160);
    h = std::clamp(h, 8, 160);
    GridMap gm{w, h, std::vector<uint8_t>(static_cast<size_t>(w) * static_cast<size_t>(h), 1)};
    uint64_t rng = seed ? seed : 2025ULL;
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            gm.set(x, y, rand_u01(rng) < 0.45 ? 1 : 0);
        }
    }
    GridMap tmp = gm;
    for (int s = 0; s < std::clamp(steps, 1, 12); ++s) {
        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                int walls = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        if (gm.at(x + dx, y + dy) != 0) ++walls;
                    }
                }
                if (walls >= 5) tmp.set(x, y, 1);
                else if (walls <= 3) tmp.set(x, y, 0);
                else tmp.set(x, y, gm.at(x, y));
            }
        }
        gm = tmp;
    }
    return gm;
}

static double hash_noise_2d(int x, int y, uint64_t seed) noexcept {
    uint64_t h = seed ^ (static_cast<uint64_t>(x) * 374761393ULL) ^
                 (static_cast<uint64_t>(y) * 668265263ULL);
    return rand_u01(h);
}

static double smooth_value_noise(double x, double y, uint64_t seed) noexcept {
    const int xi = static_cast<int>(std::floor(x));
    const int yi = static_cast<int>(std::floor(y));
    const double fx = x - xi;
    const double fy = y - yi;
    const double ux = fx * fx * (3.0 - 2.0 * fx);
    const double uy = fy * fy * (3.0 - 2.0 * fy);
    const double n00 = hash_noise_2d(xi, yi, seed);
    const double n10 = hash_noise_2d(xi + 1, yi, seed);
    const double n01 = hash_noise_2d(xi, yi + 1, seed);
    const double n11 = hash_noise_2d(xi + 1, yi + 1, seed);
    const double nx0 = n00 + (n10 - n00) * ux;
    const double nx1 = n01 + (n11 - n01) * ux;
    return nx0 + (nx1 - nx0) * uy;
}

GridMap generate_noise_terrain(int w, int h, uint64_t seed, double scale) {
    w = std::clamp(w, 8, 160);
    h = std::clamp(h, 8, 160);
    scale = (std::isfinite(scale) && scale > 0.005) ? scale : 0.12;
    GridMap gm{w, h, std::vector<uint8_t>(static_cast<size_t>(w) * static_cast<size_t>(h), 0)};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double fbm =
                0.60 * smooth_value_noise(x * scale, y * scale, seed) +
                0.28 * smooth_value_noise(x * scale * 2.0, y * scale * 2.0, seed + 17) +
                0.12 * smooth_value_noise(x * scale * 4.0, y * scale * 4.0, seed + 53);
            if (fbm < 0.34) gm.set(x, y, 2);      // water
            else if (fbm > 0.68) gm.set(x, y, 1); // mountain/wall
            else gm.set(x, y, 0);                 // walkable ground
        }
    }
    return gm;
}

std::vector<GridPoint> find_path_astar(const GridMap& grid,
                                       GridPoint start,
                                       GridPoint goal,
                                       bool allow_diag) {
    if (!grid.walkable(start.x, start.y) || !grid.walkable(goal.x, goal.y)) return {};
    if (start == goal) return {start};

    const int W = grid.width;
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(grid.height);
    auto idx = [W](int x, int y) noexcept -> size_t {
        return static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    };

    auto heuristic = [&](int x, int y) noexcept -> double {
        const double dx = std::abs(goal.x - x);
        const double dy = std::abs(goal.y - y);
        if (!allow_diag) return dx + dy;
        const double dmin = std::min(dx, dy);
        return (dx + dy) + (1.4142135623730951 - 2.0) * dmin;
    };

    std::vector<double> g_score(N, std::numeric_limits<double>::infinity());
    std::vector<int> parent(N, -1);
    std::vector<bool> closed(N, false);

    struct Node { double f; int x; int y; };
    struct Cmp { bool operator()(const Node& a, const Node& b) const noexcept { return a.f > b.f; } };
    std::priority_queue<Node, std::vector<Node>, Cmp> open;

    const size_t si = idx(start.x, start.y);
    const size_t gi = idx(goal.x, goal.y);
    g_score[si] = 0.0;
    open.push({heuristic(start.x, start.y), start.x, start.y});

    constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    constexpr int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int n_dirs = allow_diag ? 8 : 4;

    while (!open.empty()) {
        const Node cur = open.top();
        open.pop();
        const size_t ci = idx(cur.x, cur.y);
        if (closed[ci]) continue;
        closed[ci] = true;
        if (ci == gi) break;

        for (int d = 0; d < n_dirs; ++d) {
            const int nx = cur.x + kDx[d];
            const int ny = cur.y + kDy[d];
            if (!grid.walkable(nx, ny)) continue;
            // Prevent diagonal corner cutting through solid walls
            if (d >= 4 && (!grid.walkable(cur.x + kDx[d], cur.y) || !grid.walkable(cur.x, cur.y + kDy[d]))) {
                continue;
            }
            const size_t ni = idx(nx, ny);
            const double step_cost = (d >= 4) ? 1.4142135623730951 : 1.0;
            const double tent_g = g_score[ci] + step_cost;
            if (tent_g < g_score[ni]) {
                g_score[ni] = tent_g;
                parent[ni] = static_cast<int>(ci);
                open.push({tent_g + heuristic(nx, ny), nx, ny});
            }
        }
    }

    if (parent[gi] < 0) return {};
    std::vector<GridPoint> path;
    for (int cur = static_cast<int>(gi); cur >= 0; cur = parent[static_cast<size_t>(cur)]) {
        path.push_back({cur % W, cur / W});
        if (static_cast<size_t>(cur) == si) break;
    }
    std::reverse(path.begin(), path.end());
    return path;
}

FlowField compute_flow_field(const GridMap& grid, GridPoint goal) {
    FlowField ff;
    ff.width = grid.width;
    ff.height = grid.height;
    const size_t N = static_cast<size_t>(grid.width) * static_cast<size_t>(grid.height);
    ff.dist.assign(N, std::numeric_limits<float>::infinity());
    ff.dir.assign(N, {0.0, 0.0});
    if (!grid.walkable(goal.x, goal.y)) return ff;

    auto idx = [&](int x, int y) noexcept -> size_t {
        return static_cast<size_t>(y) * static_cast<size_t>(grid.width) + static_cast<size_t>(x);
    };

    using QItem = std::pair<float, GridPoint>;
    auto cmp = [](const QItem& a, const QItem& b) { return a.first > b.first; };
    std::priority_queue<QItem, std::vector<QItem>, decltype(cmp)> pq(cmp);
    ff.dist[idx(goal.x, goal.y)] = 0.0f;
    pq.push({0.0f, goal});

    constexpr int kDx[4] = {1, -1, 0, 0};
    constexpr int kDy[4] = {0, 0, 1, -1};
    while (!pq.empty()) {
        const auto [d, p] = pq.top();
        pq.pop();
        const size_t ci = idx(p.x, p.y);
        if (d > ff.dist[ci]) continue;
        for (int k = 0; k < 4; ++k) {
            const int nx = p.x + kDx[k];
            const int ny = p.y + kDy[k];
            if (!grid.walkable(nx, ny)) continue;
            const size_t ni = idx(nx, ny);
            if (d + 1.0f < ff.dist[ni]) {
                ff.dist[ni] = d + 1.0f;
                pq.push({d + 1.0f, {nx, ny}});
            }
        }
    }

    for (int y = 0; y < grid.height; ++y) {
        for (int x = 0; x < grid.width; ++x) {
            const size_t ci = idx(x, y);
            if (!std::isfinite(ff.dist[ci])) continue;
            float best_d = ff.dist[ci];
            compute::Vec2 best_v{0.0, 0.0};
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int nx = x + dx, ny = y + dy;
                    if (!grid.walkable(nx, ny)) continue;
                    const float nd = ff.dist[idx(nx, ny)];
                    if (nd < best_d) {
                        best_d = nd;
                        const double len = std::hypot(dx, dy);
                        best_v = {dx / len, dy / len};
                    }
                }
            }
            ff.dir[ci] = best_v;
        }
    }
    return ff;
}

SpriteAsset generate_procedural_sprite(uint64_t seed, int size, const PaletteSpec& palette) {
    size = std::clamp(size, 8, 32);
    SpriteAsset asset;
    asset.image = ImageRGBA(size, size, {0, 0, 0, 0});
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;

    const int half = (size + 1) / 2;
    std::vector<uint8_t> mask(static_cast<size_t>(size) * static_cast<size_t>(size), 0);
    for (int y = 1; y < size - 1; ++y) {
        const double dy = std::fabs((static_cast<double>(y) + 0.5) / size - 0.5) * 2.0;
        for (int x = 1; x < half; ++x) {
            const double dx = 1.0 - (static_cast<double>(x) / static_cast<double>(half));
            const double p = 0.65 - 0.45 * std::hypot(dx, dy);
            if (rand_u01(rng) < p) {
                const uint8_t val = (rand_u01(rng) < 0.72) ? 1 : 2;
                mask[static_cast<size_t>(y * size + x)] = val;
                mask[static_cast<size_t>(y * size + (size - 1 - x))] = val;
            }
        }
    }

    // 1-pixel dark outline around filled pixels for crisp silhouette readability
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const size_t i = static_cast<size_t>(y * size + x);
            if (mask[i] != 0) continue;
            bool touch = false;
            if (x > 0 && mask[i - 1] > 0 && mask[i - 1] != 3) touch = true;
            if (x + 1 < size && mask[i + 1] > 0 && mask[i + 1] != 3) touch = true;
            if (y > 0 && mask[i - static_cast<size_t>(size)] > 0 && mask[i - static_cast<size_t>(size)] != 3) touch = true;
            if (y + 1 < size && mask[i + static_cast<size_t>(size)] > 0 && mask[i + static_cast<size_t>(size)] != 3) touch = true;
            if (touch) mask[i] = 3;
        }
    }

    std::ostringstream svg;
    svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << size << " " << size
        << "\" width=\"" << (size * 8) << "\" height=\"" << (size * 8) << "\" shape-rendering=\"crispEdges\">\n";
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const uint8_t m = mask[static_cast<size_t>(y * size + x)];
            if (m == 0) continue;
            const Rgb c = (m == 1) ? palette.accent : (m == 2 ? palette.accent_2 : palette.ink);
            asset.image.set_pixel(x, y, c);
            svg << "  <rect x=\"" << x << "\" y=\"" << y << "\" width=\"1\" height=\"1\" fill=\""
                << srgb_to_hex(c) << "\"/>\n";
        }
    }
    svg << "</svg>\n";
    asset.svg = svg.str();
    return asset;
}

void HFSM::add_state(const std::string& name, const std::string& parent,
                     HookFn on_enter, StateFn on_update, HookFn on_exit) {
    states_[name] = {name, parent, std::move(on_enter), std::move(on_update), std::move(on_exit)};
}

void HFSM::add_transition(const std::string& from, const std::string& to,
                          const std::string& event, GuardFn guard) {
    transitions_.push_back({from, to, event, std::move(guard)});
}

std::vector<std::string> HFSM::ancestor_chain(const std::string& s) const {
    std::vector<std::string> chain;
    std::unordered_set<std::string> seen;
    std::string cur = s;
    while (!cur.empty() && seen.insert(cur).second) {
        auto it = states_.find(cur);
        if (it == states_.end()) break;
        chain.push_back(cur);
        cur = it->second.parent;
    }
    return chain;
}

bool HFSM::set_initial(const std::string& name) {
    if (states_.find(name) == states_.end()) return false;
    current_ = name;
    auto chain = ancestor_chain(current_);
    std::reverse(chain.begin(), chain.end());
    for (const auto& st : chain) {
        if (states_[st].on_enter) states_[st].on_enter();
    }
    return true;
}

bool HFSM::is_in_state(std::string_view name) const {
    for (const auto& st : ancestor_chain(current_)) {
        if (st == name) return true;
    }
    return false;
}

bool HFSM::dispatch(const std::string& event) {
    if (current_.empty()) return false;
    const auto active = ancestor_chain(current_);
    for (const auto& st_name : active) {
        for (const auto& tr : transitions_) {
            if (tr.from == st_name && tr.event == event) {
                if (tr.guard && !tr.guard()) continue;
                if (states_.find(tr.to) == states_.end()) return false;
                for (const auto& ex : active) {
                    if (states_[ex].on_exit) states_[ex].on_exit();
                }
                current_ = tr.to;
                auto enter_chain = ancestor_chain(current_);
                std::reverse(enter_chain.begin(), enter_chain.end());
                for (const auto& en : enter_chain) {
                    if (states_[en].on_enter) states_[en].on_enter();
                }
                return true;
            }
        }
    }
    return false;
}

void HFSM::update(double dt) {
    if (current_.empty()) return;
    auto chain = ancestor_chain(current_);
    std::reverse(chain.begin(), chain.end());
    for (const auto& st : chain) {
        if (states_[st].on_update) states_[st].on_update(dt);
    }
}

GameSimWorld::GameSimWorld(uint64_t seed, double w, double h) noexcept
    : width(w), height(h), rng_state_(seed ? seed : 42ULL) {}

double GameSimWorld::next_u01() noexcept {
    return rand_u01(rng_state_);
}

void GameSimWorld::seed_random_entities(int count) {
    const int n = std::clamp(count, 1, 64);
    for (int i = 0; i < n; ++i) {
        SimEntity e;
        e.id = static_cast<int>(entities.size());
        e.r = 8.0 + next_u01() * 10.0;
        e.x = e.r + next_u01() * std::max(10.0, width - 2.0 * e.r);
        e.y = e.r + next_u01() * std::max(10.0, height * 0.6 - 2.0 * e.r);
        e.vx = (next_u01() - 0.5) * 200.0;
        e.vy = (next_u01() - 0.5) * 120.0;
        e.mass = e.r * e.r;
        entities.push_back(e);
    }
}

void GameSimWorld::step(double dt) {
    for (auto& e : entities) {
        e.vy += gravity_y * dt;
        e.x += e.vx * dt;
        e.y += e.vy * dt;
        if (e.x < e.r) { e.x = e.r; e.vx = std::fabs(e.vx) * e.restitution; }
        if (e.x > width - e.r) { e.x = width - e.r; e.vx = -std::fabs(e.vx) * e.restitution; }
        if (e.y < e.r) { e.y = e.r; e.vy = std::fabs(e.vy) * e.restitution; }
        if (e.y > height - e.r) { e.y = height - e.r; e.vy = -std::fabs(e.vy) * e.restitution; }
    }
    for (size_t i = 0; i < entities.size(); ++i) {
        for (size_t j = i + 1; j < entities.size(); ++j) {
            const auto hit = collide_circle({entities[i].x, entities[i].y, entities[i].r},
                                            {entities[j].x, entities[j].y, entities[j].r});
            if (!hit.hit) continue;
            RigidBody2D a{{entities[i].x, entities[i].y}, {entities[i].vx, entities[i].vy},
                          entities[i].mass, entities[i].restitution, false};
            RigidBody2D b{{entities[j].x, entities[j].y}, {entities[j].vx, entities[j].vy},
                          entities[j].mass, entities[j].restitution, false};
            resolve_impulse_2d(a, b, hit);
            entities[i].x = a.pos.x; entities[i].y = a.pos.y;
            entities[i].vx = a.vel.x; entities[i].vy = a.vel.y;
            entities[j].x = b.pos.x; entities[j].y = b.pos.y;
            entities[j].vx = b.vel.x; entities[j].vy = b.vel.y;
        }
    }
    ++tick;
}

void GameSimWorld::run(int steps, double dt) {
    for (int i = 0; i < std::max(0, steps); ++i) step(dt);
}

std::string GameSimWorld::state_hash() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << tick << '|' << entities.size();
    for (const auto& e : entities) {
        oss << '|' << e.id << ',' << e.x << ',' << e.y << ',' << e.vx << ',' << e.vy;
    }
    return util::sha256_hex(oss.str());
}

} // namespace game

// ============================================================================
// 2. Autonomous Runnable Software Project Assembler
// ============================================================================
ProjectArtifact ProjectAssembler::assemble_cpp_project(std::string_view name,
                                                       std::string_view kind,
                                                       const ProjectSpec& spec) {
    ProjectArtifact pa;
    pa.name = sanitize_ident(name, "yaver_cpp_app");
    pa.lang = "cpp20";
    pa.kind = std::string(kind.empty() ? "cli" : kind);

    std::string header =
        "#pragma once\n"
        "#include <cmath>\n"
        "#include <numeric>\n"
        "#include <string>\n"
        "#include <vector>\n\n"
        "namespace " + pa.name + " {\n\n"
        "struct Summary {\n"
        "    double sum = 0.0;\n"
        "    double mean = 0.0;\n"
        "    double rms = 0.0;\n"
        "};\n\n"
        "inline Summary summarize(const std::vector<double>& xs) {\n"
        "    Summary s;\n"
        "    if (xs.empty()) return s;\n"
        "    double sq = 0.0;\n"
        "    for (double v : xs) { s.sum += v; sq += v * v; }\n"
        "    const double n = static_cast<double>(xs.size());\n"
        "    s.mean = s.sum / n;\n"
        "    s.rms = std::sqrt(sq / n);\n"
        "    return s;\n"
        "}\n\n"
        "} // namespace " + pa.name + "\n";

    std::string main_cpp =
        "#include \"" + pa.name + ".hpp\"\n"
        "#include <iostream>\n"
        "#include <vector>\n\n"
        "int main() {\n"
        "    const std::vector<double> sample{1.0, 2.0, 3.0, 4.0, 5.0};\n"
        "    const auto s = " + pa.name + "::summarize(sample);\n"
        "    std::cout << \"" + pa.name + " sum=\" << s.sum << \" mean=\" << s.mean << \" rms=\" << s.rms << '\\n';\n"
        "    return 0;\n"
        "}\n";

    std::string test_cpp =
        "#include \"" + pa.name + ".hpp\"\n"
        "#include <cassert>\n"
        "#include <cmath>\n"
        "#include <iostream>\n\n"
        "int main() {\n"
        "    const auto s = " + pa.name + "::summarize({3.0, 4.0});\n"
        "    assert(std::fabs(s.sum - 7.0) < 1e-9);\n"
        "    assert(std::fabs(s.mean - 3.5) < 1e-9);\n"
        "    assert(std::fabs(s.rms - std::sqrt(12.5)) < 1e-9);\n"
        "    const auto empty = " + pa.name + "::summarize({});\n"
        "    assert(empty.sum == 0.0 && empty.mean == 0.0);\n"
        "    std::cout << \"PASS " + pa.name + "_test\\n\";\n"
        "    return 0;\n"
        "}\n";

    std::string makefile =
        "CXX := g++\n"
        "CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Werror\n\n"
        "all: " + pa.name + "\n\n"
        + pa.name + ": main.cpp " + pa.name + ".hpp\n"
        "\t$(CXX) $(CXXFLAGS) main.cpp -o " + pa.name + "\n\n"
        "test: test_main.cpp " + pa.name + ".hpp\n"
        "\t$(CXX) $(CXXFLAGS) test_main.cpp -o " + pa.name + "_test && ./" + pa.name + "_test\n";

    std::string readme = "# " + pa.name + "\n\n" + spec.description +
                         "\n\nBuild: `make`\nRun: `./" + pa.name + "`\nTest: `make test`\n";

    pa.files.push_back({pa.name + ".hpp", header, false});
    pa.files.push_back({"main.cpp", main_cpp, false});
    if (spec.include_tests) pa.files.push_back({"test_main.cpp", test_cpp, false});
    pa.files.push_back({"Makefile", makefile, false});
    pa.files.push_back({"README.md", readme, false});

    pa.build_cmd = "g++ -std=c++20 -O2 -Wall -Wextra -Werror main.cpp -o " + pa.name;
    pa.run_cmd = "./" + pa.name;
    pa.test_cmd = "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_main.cpp -o " + pa.name + "_test && ./" + pa.name + "_test";
    pa.artifact = make_text_artifact("project", pa.name, "application/x-yaver-project",
                                     makefile + "\n---\n" + main_cpp, true, "cpp20_project_staged");
    return pa;
}

ProjectArtifact ProjectAssembler::assemble_python_project(std::string_view name,
                                                          std::string_view kind,
                                                          const ProjectSpec& spec) {
    ProjectArtifact pa;
    pa.name = sanitize_ident(name, "yaver_py_app");
    pa.lang = "python3";
    pa.kind = std::string(kind.empty() ? "cli" : kind);

    std::string mod =
        "\"\"\"" + spec.description + "\"\"\"\n\n"
        "from __future__ import annotations\n"
        "import math\n"
        "from typing import Sequence\n\n\n"
        "def summarize(values: Sequence[float]) -> dict[str, float]:\n"
        "    if not values:\n"
        "        return {\"sum\": 0.0, \"mean\": 0.0, \"rms\": 0.0}\n"
        "    total = sum(values)\n"
        "    sq = sum(v * v for v in values)\n"
        "    n = float(len(values))\n"
        "    return {\"sum\": total, \"mean\": total / n, \"rms\": math.sqrt(sq / n)}\n\n\n"
        "def main() -> None:\n"
        "    data = [1.0, 2.0, 3.0, 4.0, 5.0]\n"
        "    print(\"" + pa.name + "\", summarize(data))\n\n\n"
        "if __name__ == \"__main__\":\n"
        "    main()\n";

    std::string tests =
        "import math\n"
        "import unittest\n"
        "from " + pa.name + " import summarize\n\n\n"
        "class TestModule(unittest.TestCase):\n"
        "    def test_summarize(self) -> None:\n"
        "        res = summarize([3.0, 4.0])\n"
        "        self.assertAlmostEqual(res[\"sum\"], 7.0)\n"
        "        self.assertAlmostEqual(res[\"mean\"], 3.5)\n"
        "        self.assertAlmostEqual(res[\"rms\"], math.sqrt(12.5))\n\n"
        "    def test_empty(self) -> None:\n"
        "        self.assertEqual(summarize([])[\"sum\"], 0.0)\n\n\n"
        "if __name__ == \"__main__\":\n"
        "    unittest.main()\n";

    pa.files.push_back({pa.name + ".py", mod, true});
    if (spec.include_tests) pa.files.push_back({"test_" + pa.name + ".py", tests, false});
    pa.build_cmd = "python3 -m py_compile " + pa.name + ".py";
    pa.run_cmd = "python3 " + pa.name + ".py";
    pa.test_cmd = "python3 -m unittest test_" + pa.name + ".py";
    pa.artifact = make_text_artifact("project", pa.name, "text/x-python", mod, true, "python3_project_staged");
    return pa;
}

ProjectArtifact ProjectAssembler::assemble_html5_app(std::string_view name,
                                                     std::string_view kind,
                                                     const ProjectSpec& spec) {
    ProjectArtifact pa;
    pa.name = sanitize_ident(name, "yaver_html5_app");
    pa.lang = "html5";
    pa.kind = std::string(kind.empty() ? "game" : kind);
    const PaletteSpec& p = spec.palette;
    const std::string title_esc = html_escape(name.empty() ? "YAVER Interactive App" : name);
    const std::string desc_esc = html_escape(spec.description);

    const std::string mode = to_lower_ascii(pa.kind);
    std::string sim_js;
    if (mode == "sim" || mode == "physics" || mode == "pendulum") {
        sim_js = R"JS(
const g = 9.81, L1 = 120, L2 = 100;
let a1 = 1.9, a2 = 2.4, w1 = 0, w2 = 0;
let trail = [];
function resetSim() { a1 = 1.9; a2 = 2.4; w1 = 0; w2 = 0; trail = []; }
function stepSim(dt) {
  const m1 = 1.2, m2 = 1.0;
  const num1 = -g*(2*m1+m2)*Math.sin(a1) - m2*g*Math.sin(a1-2*a2) - 2*Math.sin(a1-a2)*m2*(w2*w2*L2+w1*w1*L1*Math.cos(a1-a2));
  const den1 = L1*(2*m1+m2-m2*Math.cos(2*a1-2*a2));
  const num2 = 2*Math.sin(a1-a2)*(w1*w1*L1*(m1+m2)+g*(m1+m2)*Math.cos(a1)+w2*w2*L2*m2*Math.cos(a1-a2));
  const den2 = L2*(2*m1+m2-m2*Math.cos(2*a1-2*a2));
  w1 += (num1/den1)*dt; w2 += (num2/den2)*dt;
  w1 *= 0.9994; w2 *= 0.9994;
  a1 += w1*dt; a2 += w2*dt;
}
function drawSim() {
  ctx.fillStyle = PAL.bg; ctx.fillRect(0, 0, W, H);
  const ox = W/2, oy = 95;
  const x1 = ox + L1*Math.sin(a1), y1 = oy + L1*Math.cos(a1);
  const x2 = x1 + L2*Math.sin(a2), y2 = y1 + L2*Math.cos(a2);
  trail.push([x2, y2]); if (trail.length > 140) trail.shift();
  ctx.beginPath(); ctx.strokeStyle = PAL.accent2; ctx.lineWidth = 1.8;
  for (let i = 0; i < trail.length; i++) { if (i===0) ctx.moveTo(trail[i][0], trail[i][1]); else ctx.lineTo(trail[i][0], trail[i][1]); }
  ctx.stroke();
  ctx.strokeStyle = PAL.ink; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.fillStyle = PAL.ink; ctx.beginPath(); ctx.arc(ox, oy, 5, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = PAL.accent2; ctx.beginPath(); ctx.arc(x1, y1, 8, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = PAL.accent; ctx.beginPath(); ctx.arc(x2, y2, 11, 0, Math.PI*2); ctx.fill();
  statusEl.textContent = "Double Pendulum  a1=" + a1.toFixed(2) + "  a2=" + a2.toFixed(2);
}
)JS";
    } else {
        sim_js = R"JS(
let px = W/2, py = H - 46, score = 0, speed = 220, items = [], keys = {};
document.addEventListener("keydown", (e) => { keys[e.key] = true; });
document.addEventListener("keyup", (e) => { keys[e.key] = false; });
function spawnItem() {
  items.push({x: 36 + Math.random()*(W-72), y: -12, r: 9, vy: 95 + Math.random()*90, good: Math.random() > 0.25});
}
function resetSim() { px = W/2; py = H - 46; score = 0; items = []; }
let spawnAcc = 0;
function stepSim(dt) {
  if (keys["ArrowLeft"] || keys["a"]) px -= speed * dt;
  if (keys["ArrowRight"] || keys["d"]) px += speed * dt;
  px = Math.max(28, Math.min(W - 28, px));
  spawnAcc += dt; if (spawnAcc > 0.55) { spawnAcc = 0; spawnItem(); }
  for (let i = items.length - 1; i >= 0; i--) {
    const it = items[i]; it.y += it.vy * dt;
    if (Math.hypot(it.x - px, it.y - py) < it.r + 22) {
      score += it.good ? 10 : -15; items.splice(i, 1); continue;
    }
    if (it.y > H + 20) items.splice(i, 1);
  }
}
function drawSim() {
  ctx.fillStyle = PAL.bg; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = PAL.border; ctx.lineWidth = 1;
  for (let gx = 40; gx < W; gx += 40) { ctx.beginPath(); ctx.moveTo(gx,0); ctx.lineTo(gx,H); ctx.stroke(); }
  for (let gy = 40; gy < H; gy += 40) { ctx.beginPath(); ctx.moveTo(0,gy); ctx.lineTo(W,gy); ctx.stroke(); }
  for (const it of items) {
    ctx.fillStyle = it.good ? PAL.accent : PAL.err;
    ctx.beginPath(); ctx.arc(it.x, it.y, it.r, 0, Math.PI*2); ctx.fill();
  }
  ctx.fillStyle = PAL.ink;
  ctx.fillRect(px - 26, py - 8, 52, 16);
  statusEl.textContent = "Score: " + score + "  |  Arrows / A-D to move  |  Space pause  |  R reset";
}
)JS";
    }

    std::ostringstream html;
    html << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
         << "<meta charset=\"utf-8\">\n"
         << "<meta http-equiv=\"Content-Security-Policy\" content=\"" << kOfflineCsp << "\">\n"
         << "<title>" << title_esc << "</title>\n"
         << "<style>\n"
         << "body{margin:0;padding:24px;background:" << srgb_to_hex(p.bg)
         << ";color:" << srgb_to_hex(p.ink)
         << ";font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;display:flex;flex-direction:column;align-items:center;gap:12px;}\n"
         << "h1{margin:0;font-size:20px;font-weight:700;letter-spacing:-0.01em;}\n"
         << "p.sub{margin:0;font-size:13px;color:" << srgb_to_hex(p.ink_muted) << ";}\n"
         << "canvas{border:1px solid " << srgb_to_hex(p.border) << ";border-radius:6px;background:" << srgb_to_hex(p.surface) << ";max-width:100%;}\n"
         << ".bar{display:flex;gap:10px;align-items:center;font-size:13px;color:" << srgb_to_hex(p.ink_muted) << ";}\n"
         << "button{padding:6px 12px;border:1px solid " << srgb_to_hex(p.border) << ";background:" << srgb_to_hex(p.surface)
         << ";color:" << srgb_to_hex(p.ink) << ";border-radius:4px;cursor:pointer;font-size:12px;}\n"
         << "</style>\n</head>\n<body>\n"
         << "<h1>" << title_esc << "</h1>\n"
         << "<p class=\"sub\">" << desc_esc << "</p>\n"
         << "<canvas id=\"c\" width=\"720\" height=\"420\"></canvas>\n"
         << "<div class=\"bar\"><button id=\"btnPause\">Pause</button><button id=\"btnReset\">Reset</button><span id=\"status\">Ready</span></div>\n"
         << "<script>\n"
         << "const PAL={bg:" << json::dump(srgb_to_hex(p.bg))
         << ",surface:" << json::dump(srgb_to_hex(p.surface))
         << ",ink:" << json::dump(srgb_to_hex(p.ink))
         << ",accent:" << json::dump(srgb_to_hex(p.accent))
         << ",accent2:" << json::dump(srgb_to_hex(p.accent_2))
         << ",border:" << json::dump(srgb_to_hex(p.border))
         << ",err:" << json::dump(srgb_to_hex(p.semantic_err)) << "};\n"
         << "const c=document.getElementById('c'),ctx=c.getContext('2d'),W=c.width,H=c.height;\n"
         << "const statusEl=document.getElementById('status');\n"
         << "let paused=false,last=performance.now();\n"
         << sim_js << "\n"
         << "document.getElementById('btnPause').onclick=()=>{paused=!paused;};\n"
         << "document.getElementById('btnReset').onclick=()=>{resetSim();};\n"
         << "document.addEventListener('keydown',(e)=>{if(e.key===' ')paused=!paused;if(e.key==='r'||e.key==='R')resetSim();});\n"
         << "function loop(now){const dt=Math.min(0.04,(now-last)/1000);last=now;if(!paused)stepSim(dt);drawSim();requestAnimationFrame(loop);}\n"
         << "requestAnimationFrame(loop);\n"
         << "</script>\n</body>\n</html>\n";

    const std::string html_str = html.str();
    pa.files.push_back({"index.html", html_str, false});
    pa.run_cmd = "xdg-open index.html";
    pa.artifact = make_text_artifact("html", pa.name, "text/html; charset=utf-8",
                                     html_str, true, "offline_html5_csp_verified");
    return pa;
}

// ============================================================================
// 3. Creative Writing, Poetry & Interactive Presentation Studio
// ============================================================================
static std::string extract_rhyme_key(std::string_view line, bool is_turkish) {
    // Extract last alphabetic word, normalize lowercase, take suffix from last 2 chars / vowel
    std::string last_word;
    std::string cur;
    size_t pos = 0;
    while (pos < line.size()) {
        const uint32_t cp = next_utf8_cp(line, pos);
        if (is_word_cp(cp)) {
            append_utf8_cp(cur, lower_cp(cp));
        } else if (!cur.empty()) {
            last_word = std::move(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) last_word = std::move(cur);
    if (last_word.empty()) return "";

    // Split into UTF-8 codepoints
    std::vector<uint32_t> cps;
    size_t p = 0;
    while (p < last_word.size()) cps.push_back(next_utf8_cp(last_word, p));

    // Find start of last vowel (or second-to-last for Turkish/multisyllabic feminine rhymes)
    int v_seen = 0;
    size_t cut = cps.size() > 2 ? cps.size() - 2 : 0;
    for (size_t i = cps.size(); i-- > 0;) {
        const bool is_v = is_turkish ? is_turkish_vowel(cps[i])
                                     : (cps[i] == 'a' || cps[i] == 'e' || cps[i] == 'i' ||
                                        cps[i] == 'o' || cps[i] == 'u' || cps[i] == 'y');
        if (is_v) {
            cut = i;
            ++v_seen;
            if (v_seen >= 1 && cps.size() - i >= 2) break;
        }
    }
    std::string key;
    for (size_t i = cut; i < cps.size(); ++i) append_utf8_cp(key, cps[i]);
    return key;
}

PoetryAnalysis CreativeStudio::analyze_poetry(std::string_view poem, std::string_view form) {
    PoetryAnalysis pa;
    std::vector<std::string> lines;
    int stanzas = 0;
    bool in_stanza = false;

    size_t start = 0;
    while (start <= poem.size()) {
        const size_t nl = poem.find('\n', start);
        std::string_view raw = (nl == std::string_view::npos) ? poem.substr(start) : poem.substr(start, nl - start);
        // Trim whitespace
        while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r')) raw.remove_prefix(1);
        while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r')) raw.remove_suffix(1);
        if (raw.empty()) {
            in_stanza = false;
        } else {
            if (!in_stanza) { ++stanzas; in_stanza = true; }
            lines.emplace_back(raw);
        }
        if (nl == std::string_view::npos) break;
        start = nl + 1;
    }

    pa.line_count = static_cast<int>(lines.size());
    pa.stanza_count = stanzas;
    if (lines.empty()) {
        pa.detected_form = "empty";
        pa.notes = "no poem lines provided";
        return pa;
    }

    // Detect Turkish via diacritics or common Turkish function words
    int tr_signals = 0;
    size_t scan = 0;
    while (scan < poem.size()) {
        if (is_turkish_specific_cp(next_utf8_cp(poem, scan))) ++tr_signals;
    }
    pa.is_turkish = (tr_signals > 0);
    if (!pa.is_turkish) {
        const std::string low = to_lower_ascii(poem);
        if (low.find(" ve ") != std::string::npos || low.find(" bir ") != std::string::npos ||
            low.find(" ile ") != std::string::npos || low.find(" gibi ") != std::string::npos ||
            low.find(" ben ") != std::string::npos || low.find(" sen ") != std::string::npos) {
            pa.is_turkish = true;
        }
    }

    // Tokenize words + count syllables per line
    std::vector<std::string> all_words;
    std::unordered_set<std::string> unique_words;
    pa.syllables_per_line.reserve(lines.size());

    for (const auto& line : lines) {
        int line_syl = 0;
        std::string word;
        size_t pos = 0;
        auto flush_word = [&]() {
            if (word.empty()) return;
            line_syl += pa.is_turkish ? count_turkish_syllables(word) : count_english_syllables(word);
            all_words.push_back(word);
            unique_words.insert(word);
            word.clear();
        };
        while (pos < line.size()) {
            const uint32_t cp = next_utf8_cp(line, pos);
            if (is_word_cp(cp)) append_utf8_cp(word, lower_cp(cp));
            else flush_word();
        }
        flush_word();
        pa.syllables_per_line.push_back(line_syl);
    }

    // Rhyme scheme
    std::unordered_map<std::string, char> rhyme_map;
    char next_label = 'A';
    for (const auto& line : lines) {
        const std::string rk = extract_rhyme_key(line, pa.is_turkish);
        if (rk.empty()) {
            pa.rhyme_scheme.push_back('-');
            continue;
        }
        auto it = rhyme_map.find(rk);
        if (it == rhyme_map.end()) {
            rhyme_map[rk] = next_label;
            pa.rhyme_scheme.push_back(next_label);
            if (next_label < 'Z') ++next_label;
        } else {
            pa.rhyme_scheme.push_back(it->second);
        }
    }

    // Meter regularity (1 - coefficient of variation)
    double mean_s = 0.0;
    for (int s : pa.syllables_per_line) mean_s += s;
    mean_s /= static_cast<double>(pa.syllables_per_line.size());
    double var_s = 0.0;
    for (int s : pa.syllables_per_line) var_s += (s - mean_s) * (s - mean_s);
    var_s /= static_cast<double>(pa.syllables_per_line.size());
    pa.meter_regularity = (mean_s > 1e-6) ? std::clamp(1.0 - std::sqrt(var_s) / mean_s, 0.0, 1.0) : 0.0;

    // Lexical diversity (TTR) & imagery richness proxy
    pa.diversity_score = !all_words.empty()
        ? static_cast<double>(unique_words.size()) / static_cast<double>(all_words.size())
        : 0.0;
    static const std::unordered_set<std::string> kImagery = {
        "light","shadow","wind","rain","sea","moon","sun","night","dawn","fire","snow","leaf",
        "gold","silver","river","sky","star","stone","silent","whisper","bloom","winter","autumn",
        "isik","golge","ruzgar","yagmur","deniz","ay","gunes","gece","safak","ates","kar","yaprak",
        "nehir","gokyuzu","yildiz","tas","sessiz","cicek","kis","sonbahar","dag","yol","su","duman"
    };
    int img_hits = 0;
    for (const auto& w : unique_words) {
        if (kImagery.count(w)) ++img_hits;
    }
    pa.imagery_score = std::clamp(static_cast<double>(img_hits) / 4.0 + 0.35 * pa.diversity_score, 0.0, 1.0);

    auto all_eq = [&](int target) {
        for (int s : pa.syllables_per_line) if (s != target) return false;
        return !pa.syllables_per_line.empty();
    };

    const std::string req = to_lower_ascii(form);
    const bool is_haiku = (pa.line_count == 3 &&
                           pa.syllables_per_line[0] == 5 &&
                           pa.syllables_per_line[1] == 7 &&
                           pa.syllables_per_line[2] == 5);
    const bool is_limerick = (pa.line_count == 5 && pa.rhyme_scheme == "AABBA");
    const bool is_sonnet = (pa.line_count == 14);
    const bool is_hece7 = all_eq(7);
    const bool is_hece8 = all_eq(8);
    const bool is_hece11 = all_eq(11);
    const bool is_hece14 = all_eq(14);

    if (req == "haiku") {
        pa.detected_form = "haiku";
        pa.form_valid = is_haiku;
        pa.notes = is_haiku ? "exact 5-7-5 haiku" : "expected 3 lines with 5-7-5 syllables";
    } else if (req == "sonnet") {
        pa.detected_form = "sonnet";
        pa.form_valid = is_sonnet;
        pa.notes = is_sonnet ? "14-line sonnet structure" : "expected 14 lines";
    } else if (req == "limerick") {
        pa.detected_form = "limerick";
        pa.form_valid = is_limerick;
        pa.notes = is_limerick ? "valid AABBA limerick" : "expected 5 lines with AABBA rhyme";
    } else if (req == "hece_7") {
        pa.detected_form = "hece_7"; pa.form_valid = is_hece7;
    } else if (req == "hece_8") {
        pa.detected_form = "hece_8"; pa.form_valid = is_hece8;
    } else if (req == "hece_11") {
        pa.detected_form = "hece_11"; pa.form_valid = is_hece11;
    } else if (req == "hece_14") {
        pa.detected_form = "hece_14"; pa.form_valid = is_hece14;
    } else {
        if (is_haiku) { pa.detected_form = "haiku"; pa.form_valid = true; }
        else if (is_limerick) { pa.detected_form = "limerick"; pa.form_valid = true; }
        else if (is_sonnet) { pa.detected_form = "sonnet"; pa.form_valid = true; }
        else if (is_hece11) { pa.detected_form = "hece_11"; pa.form_valid = true; }
        else if (is_hece8) { pa.detected_form = "hece_8"; pa.form_valid = true; }
        else if (is_hece7) { pa.detected_form = "hece_7"; pa.form_valid = true; }
        else if (is_hece14) { pa.detected_form = "hece_14"; pa.form_valid = true; }
        else { pa.detected_form = "free_verse"; pa.form_valid = true; }
        pa.notes = "auto-detected " + pa.detected_form;
    }
    return pa;
}

std::string CreativeStudio::render_presentation_html(std::string_view title,
                                                       const std::vector<SlideSpec>& slides,
                                                       const PaletteSpec& palette) {
    std::ostringstream out;
    out << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        << "<meta charset=\"utf-8\">\n"
        << "<meta http-equiv=\"Content-Security-Policy\" content=\"" << kOfflineCsp << "\">\n"
        << "<title>" << html_escape(title) << "</title>\n"
        << "<style>\n"
        << "*{box-sizing:border-box;}\n"
        << "body{margin:0;background:" << srgb_to_hex(palette.bg)
        << ";color:" << srgb_to_hex(palette.ink)
        << ";font-family:Georgia,'Iowan Old Style',serif;min-height:100vh;display:flex;flex-direction:column;}\n"
        << ".slide{display:none;flex:1;padding:64px 8vw;flex-direction:column;justify-content:center;gap:20px;}\n"
        << ".slide.active{display:flex;}\n"
        << "h1{margin:0;font-size:clamp(28px,4vw,48px);line-height:1.15;color:" << srgb_to_hex(palette.ink) << ";}\n"
        << ".subtitle{font-size:19px;color:" << srgb_to_hex(palette.ink_muted) << ";margin:0;}\n"
        << "ul{margin:0;padding-left:24px;font-size:20px;line-height:1.6;font-family:system-ui,-apple-system,sans-serif;}\n"
        << ".svg-box{background:" << srgb_to_hex(palette.surface) << ";border:1px solid " << srgb_to_hex(palette.border)
        << ";border-radius:8px;padding:16px;max-width:780px;}\n"
        << ".svg-box svg{width:100%;height:auto;display:block;}\n"
        << ".chrome{display:flex;justify-content:space-between;align-items:center;padding:12px 24px;"
        << "border-top:1px solid " << srgb_to_hex(palette.border) << ";font-family:system-ui,sans-serif;font-size:13px;"
        << "color:" << srgb_to_hex(palette.ink_muted) << ";}\n"
        << ".prog{height:4px;background:" << srgb_to_hex(palette.border) << ";width:100%;}\n"
        << ".prog>div{height:100%;background:" << srgb_to_hex(palette.accent) << ";transition:width 180ms ease;}\n"
        << "button{padding:6px 12px;border:1px solid " << srgb_to_hex(palette.border)
        << ";background:" << srgb_to_hex(palette.surface) << ";color:" << srgb_to_hex(palette.ink)
        << ";border-radius:4px;cursor:pointer;}\n"
        << "</style>\n</head>\n<body>\n";

    for (size_t i = 0; i < slides.size(); ++i) {
        const auto& sl = slides[i];
        out << "<section class=\"slide" << (i == 0 ? " active" : "") << "\">\n"
            << "  <h1>" << html_escape(sl.title) << "</h1>\n";
        if (!sl.subtitle.empty()) {
            out << "  <p class=\"subtitle\">" << html_escape(sl.subtitle) << "</p>\n";
        }
        if (!sl.bullets.empty()) {
            out << "  <ul>\n";
            for (const auto& b : sl.bullets) out << "    <li>" << html_escape(b) << "</li>\n";
            out << "  </ul>\n";
        }
        const std::string clean_svg = sanitize_svg_embed(sl.svg_embed);
        if (!clean_svg.empty()) {
            out << "  <div class=\"svg-box\">" << clean_svg << "</div>\n";
        }
        out << "</section>\n";
    }
    if (slides.empty()) {
        out << "<section class=\"slide active\"><h1>" << html_escape(title) << "</h1></section>\n";
    }

    out << "<div class=\"prog\"><div id=\"bar\" style=\"width:0%\"></div></div>\n"
        << "<div class=\"chrome\"><div>" << html_escape(title) << "</div>"
        << "<div><button id=\"prev\">Prev</button> <span id=\"idx\">1/1</span> <button id=\"next\">Next</button></div></div>\n"
        << "<script>\n"
        << "const slides=[...document.querySelectorAll('.slide')];let i=0;\n"
        << "function show(n){i=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,k)=>s.classList.toggle('active',k===i));"
        << "document.getElementById('idx').textContent=(i+1)+'/'+slides.length;"
        << "document.getElementById('bar').style.width=((i+1)/slides.length*100)+'%';}\n"
        << "document.getElementById('prev').onclick=()=>show(i-1);\n"
        << "document.getElementById('next').onclick=()=>show(i+1);\n"
        << "document.addEventListener('keydown',(e)=>{if(e.key==='ArrowRight'||e.key===' ')show(i+1);if(e.key==='ArrowLeft')show(i-1);});\n"
        << "show(0);\n</script>\n</body>\n</html>\n";
    return out.str();
}

std::string CreativeStudio::render_interactive_notebook_html(
    std::string_view title,
    const std::vector<NotebookSection>& sections,
    const std::vector<std::string>& math_exprs,
    const PaletteSpec& palette) {

    json::Value expr_arr = json::Value::make_array();
    for (const auto& e : math_exprs) expr_arr.push_back(e);

    std::ostringstream out;
    out << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        << "<meta charset=\"utf-8\">\n"
        << "<meta http-equiv=\"Content-Security-Policy\" content=\"" << kOfflineCsp << "\">\n"
        << "<title>" << html_escape(title) << "</title>\n"
        << "<style>\n"
        << "body{margin:0 auto;max-width:860px;padding:32px 24px;background:" << srgb_to_hex(palette.bg)
        << ";color:" << srgb_to_hex(palette.ink)
        << ";font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;line-height:1.55;}\n"
        << "h1{margin:0 0 8px 0;font-size:28px;}\n"
        << "section{background:" << srgb_to_hex(palette.surface) << ";border:1px solid " << srgb_to_hex(palette.border)
        << ";border-radius:8px;padding:18px 20px;margin:16px 0;}\n"
        << "h2{margin:0 0 8px 0;font-size:18px;color:" << srgb_to_hex(palette.accent) << ";}\n"
        << "code{font-family:Menlo,Consolas,monospace;background:" << srgb_to_hex(palette.bg)
        << ";padding:2px 6px;border-radius:4px;font-size:13px;}\n"
        << ".controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px;}\n"
        << "input,select{padding:6px 10px;border:1px solid " << srgb_to_hex(palette.border)
        << ";border-radius:4px;background:" << srgb_to_hex(palette.bg) << ";color:" << srgb_to_hex(palette.ink) << ";}\n"
        << "canvas{width:100%;height:auto;border:1px solid " << srgb_to_hex(palette.border)
        << ";border-radius:6px;background:" << srgb_to_hex(palette.bg) << ";}\n"
        << "</style>\n</head>\n<body>\n"
        << "<h1>" << html_escape(title) << "</h1>\n";

    for (const auto& s : sections) {
        out << "<section><h2>" << html_escape(s.heading) << "</h2><p>" << html_escape(s.body) << "</p>";
        if (!s.math_expr.empty()) out << "<code>f(x) = " << html_escape(s.math_expr) << "</code>";
        out << "</section>\n";
    }

    const std::string init_expr = math_exprs.empty() ? "sin(x)" : math_exprs.front();
    out << "<section><h2>Interactive Offline Plotter</h2>\n"
        << "<div class=\"controls\">"
        << "<label>f(x)= <input id=\"expr\" type=\"text\" value=\"" << html_escape(init_expr) << "\" size=\"24\"></label>"
        << "<label>x min <input id=\"xmin\" type=\"number\" value=\"-6\" step=\"1\" style=\"width:72px\"></label>"
        << "<label>x max <input id=\"xmax\" type=\"number\" value=\"6\" step=\"1\" style=\"width:72px\"></label>"
        << "<button id=\"plotBtn\">Plot</button></div>\n"
        << "<canvas id=\"plot\" width=\"780\" height=\"360\"></canvas>\n"
        << "<div id=\"err\" style=\"color:" << srgb_to_hex(palette.semantic_err) << ";font-size:13px;margin-top:6px;\"></div>\n"
        << "</section>\n"
        << "<script>\n"
        << "const PRESETS=" << json::dump(expr_arr) << ";\n"
        << "const COL={bg:" << json::dump(srgb_to_hex(palette.bg))
        << ",grid:" << json::dump(srgb_to_hex(palette.border))
        << ",axis:" << json::dump(srgb_to_hex(palette.ink_muted))
        << ",curve:" << json::dump(srgb_to_hex(palette.accent)) << "};\n"
        // Safe recursive-descent math parser (no eval / no unsafe-eval required under strict CSP)
        << R"JS(
function evalMath(src, xVal) {
  let i = 0; const s = src.replace(/\s+/g, '');
  function peek() { return s[i] || ''; }
  function parseExpr() {
    let v = parseTerm();
    while (peek() === '+' || peek() === '-') {
      const op = s[i++]; const r = parseTerm(); v = op === '+' ? v + r : v - r;
    }
    return v;
  }
  function parseTerm() {
    let v = parsePow();
    while (peek() === '*' || peek() === '/') {
      const op = s[i++]; const r = parsePow(); v = op === '*' ? v * r : v / r;
    }
    return v;
  }
  function parsePow() {
    let v = parseUnary();
    if (peek() === '^') { i++; v = Math.pow(v, parsePow()); }
    return v;
  }
  function parseUnary() {
    if (peek() === '-') { i++; return -parseUnary(); }
    if (peek() === '+') { i++; return parseUnary(); }
    return parsePrimary();
  }
  function parsePrimary() {
    if (peek() === '(') { i++; const v = parseExpr(); if (s[i] !== ')') throw new Error('Expected )'); i++; return v; }
    const numM = s.slice(i).match(/^(?:\d+\.?\d*|\.\d+)/);
    if (numM) { i += numM[0].length; return parseFloat(numM[0]); }
    const idM = s.slice(i).match(/^[a-zA-Z_][a-zA-Z0-9_]*/);
    if (idM) {
      const id = idM[0].toLowerCase(); i += id.length;
      if (peek() === '(') {
        i++; const arg = parseExpr(); if (s[i] !== ')') throw new Error('Expected )'); i++;
        const fn = {sin:Math.sin,cos:Math.cos,tan:Math.tan,exp:Math.exp,ln:Math.log,log:Math.log,sqrt:Math.sqrt,abs:Math.abs}[id];
        if (!fn) throw new Error('Unknown fn: ' + id);
        return fn(arg);
      }
      if (id === 'x') return xVal;
      if (id === 'pi') return Math.PI;
      if (id === 'e') return Math.E;
      throw new Error('Unknown symbol: ' + id);
    }
    throw new Error('Syntax error at ' + i);
  }
  const out = parseExpr();
  if (i !== s.length) throw new Error('Unexpected trailing input');
  return out;
}
function drawPlot() {
  const c = document.getElementById('plot'), ctx = c.getContext('2d'), W = c.width, H = c.height;
  const errEl = document.getElementById('err'); errEl.textContent = '';
  const expr = document.getElementById('expr').value || 'sin(x)';
  const xmin = parseFloat(document.getElementById('xmin').value);
  const xmax = parseFloat(document.getElementById('xmax').value);
  if (!isFinite(xmin) || !isFinite(xmax) || xmax <= xmin) { errEl.textContent = 'Invalid domain'; return; }
  const N = 320, xs = [], ys = [];
  let ylo = Infinity, yhi = -Infinity;
  try {
    for (let k = 0; k < N; k++) {
      const x = xmin + (k / (N - 1)) * (xmax - xmin);
      const y = evalMath(expr, x);
      xs.push(x); ys.push(isFinite(y) && Math.abs(y) < 1e6 ? y : NaN);
      if (isFinite(ys[k])) { ylo = Math.min(ylo, ys[k]); yhi = Math.max(yhi, ys[k]); }
    }
  } catch (e) { errEl.textContent = e.message; return; }
  if (!isFinite(ylo) || !isFinite(yhi)) { ylo = -1; yhi = 1; }
  if (Math.abs(yhi - ylo) < 1e-6) { ylo -= 1; yhi += 1; }
  const pad = 0.1 * (yhi - ylo); ylo -= pad; yhi += pad;
  const pl = 48, pr = 18, pt = 18, pb = 30, pw = W - pl - pr, ph = H - pt - pb;
  const mx = x => pl + (x - xmin) / (xmax - xmin) * pw;
  const my = y => pt + (yhi - y) / (yhi - ylo) * ph;
  ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = COL.grid; ctx.lineWidth = 1; ctx.strokeRect(pl, pt, pw, ph);
  if (xmin <= 0 && xmax >= 0) { const zx = mx(0); ctx.strokeStyle = COL.axis; ctx.beginPath(); ctx.moveTo(zx, pt); ctx.lineTo(zx, pt+ph); ctx.stroke(); }
  if (ylo <= 0 && yhi >= 0) { const zy = my(0); ctx.strokeStyle = COL.axis; ctx.beginPath(); ctx.moveTo(pl, zy); ctx.lineTo(pl+pw, zy); ctx.stroke(); }
  ctx.strokeStyle = COL.curve; ctx.lineWidth = 2.4; ctx.beginPath();
  let down = false;
  for (let k = 0; k < N; k++) {
    if (!isFinite(ys[k])) { down = false; continue; }
    const px = mx(xs[k]), py = my(ys[k]);
    if (!down) { ctx.moveTo(px, py); down = true; } else ctx.lineTo(px, py);
  }
  ctx.stroke();
}
document.getElementById('plotBtn').onclick = drawPlot;
drawPlot();
</script>
</body>
</html>
)JS";
    return out.str();
}

} // namespace yaver::visual
