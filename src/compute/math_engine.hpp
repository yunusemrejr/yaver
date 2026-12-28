#pragma once

#include "cognition/ir.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace yaver::compute {

// ============================================================================
// 1. Exact Rational Arithmetic (overflow-safe, gcd-normalized, den > 0)
// ============================================================================
struct Rational {
    int64_t num = 0;
    int64_t den = 1;

    Rational() noexcept = default;
    Rational(int64_t n, int64_t d = 1);

    static bool checked_add(const Rational& a, const Rational& b, Rational& out) noexcept;
    static bool checked_sub(const Rational& a, const Rational& b, Rational& out) noexcept;
    static bool checked_mul(const Rational& a, const Rational& b, Rational& out) noexcept;
    static bool checked_div(const Rational& a, const Rational& b, Rational& out) noexcept;
    static bool checked_pow(const Rational& a, int64_t exp, Rational& out) noexcept;

    Rational operator-() const;
    Rational operator+(const Rational& o) const;
    Rational operator-(const Rational& o) const;
    Rational operator*(const Rational& o) const;
    Rational operator/(const Rational& o) const;

    bool operator==(const Rational& o) const noexcept { return num == o.num && den == o.den; }
    bool operator!=(const Rational& o) const noexcept { return !(*this == o); }
    bool operator<(const Rational& o) const noexcept;
    bool operator<=(const Rational& o) const noexcept { return !(o < *this); }
    bool operator>(const Rational& o) const noexcept { return o < *this; }
    bool operator>=(const Rational& o) const noexcept { return !(*this < o); }

    bool is_zero() const noexcept { return num == 0; }
    bool is_one() const noexcept { return num == 1 && den == 1; }
    bool is_int() const noexcept { return den == 1; }
    double to_double() const noexcept { return static_cast<double>(num) / static_cast<double>(den); }
    std::string to_string() const;
    std::string to_latex() const;
};

// ============================================================================
// 2. Expression Tree CAS
// ============================================================================
struct ExprNode;
using ExprPtr = std::shared_ptr<const ExprNode>;

enum class UnaryOp : uint8_t {
    Neg = 0,
    Sin, Cos, Tan,
    Asin, Acos, Atan,
    Sinh, Cosh, Tanh,
    Exp, Ln, Log10,
    Sqrt, Abs, Floor, Ceil
};

enum class BinaryOp : uint8_t {
    Add = 0, Sub, Mul, Div, Pow
};

struct ExprNode {
    enum class Kind : uint8_t {
        Number = 0,
        Rat,
        Symbol,
        Unary,
        Binary,
        Call
    };

    Kind kind = Kind::Number;
    double num_val = 0.0;
    Rational rat_val{};
    std::string name;
    UnaryOp unary_op = UnaryOp::Neg;
    BinaryOp binary_op = BinaryOp::Add;
    std::vector<ExprPtr> args;
};

ExprPtr make_number(double v);
ExprPtr make_rat(Rational r);
ExprPtr make_rat(int64_t n, int64_t d = 1);
ExprPtr make_symbol(std::string name);
ExprPtr make_unary(UnaryOp op, ExprPtr arg);
ExprPtr make_binary(BinaryOp op, ExprPtr lhs, ExprPtr rhs);
ExprPtr make_call(std::string name, std::vector<ExprPtr> args);

ExprPtr parse_expr(std::string_view input, std::string* err = nullptr);
ExprPtr simplify(const ExprPtr& expr);
ExprPtr expand(const ExprPtr& expr);
ExprPtr substitute(const ExprPtr& expr, std::string_view var, const ExprPtr& val_expr);
double eval(const ExprPtr& expr,
            const std::unordered_map<std::string, double>& env = {},
            std::string* err = nullptr);
std::string to_string(const ExprPtr& expr);
std::string to_latex(const ExprPtr& expr);
bool is_constant_expr(const ExprPtr& expr, double* out_val = nullptr) noexcept;
bool contains_symbol(const ExprPtr& expr, std::string_view var) noexcept;

// Symbolic differentiation
ExprPtr differentiate(const ExprPtr& expr, std::string_view var, int order = 1);

// ============================================================================
// 3. Forward-Mode Dual & Reverse-Mode Tape Automatic Differentiation
// ============================================================================
struct Dual {
    double val = 0.0;
    double deriv = 0.0;

    constexpr Dual() noexcept = default;
    constexpr Dual(double v, double d = 0.0) noexcept : val(v), deriv(d) {}

    constexpr Dual operator-() const noexcept { return {-val, -deriv}; }
    constexpr Dual operator+(const Dual& o) const noexcept { return {val + o.val, deriv + o.deriv}; }
    constexpr Dual operator-(const Dual& o) const noexcept { return {val - o.val, deriv - o.deriv}; }
    constexpr Dual operator*(const Dual& o) const noexcept { return {val * o.val, deriv * o.val + val * o.deriv}; }
    constexpr Dual operator/(const Dual& o) const noexcept {
        const double inv = 1.0 / o.val;
        return {val * inv, (deriv * o.val - val * o.deriv) * (inv * inv)};
    }
};

inline constexpr Dual operator+(double s, const Dual& d) noexcept { return Dual(s) + d; }
inline constexpr Dual operator+(const Dual& d, double s) noexcept { return d + Dual(s); }
inline constexpr Dual operator-(double s, const Dual& d) noexcept { return Dual(s) - d; }
inline constexpr Dual operator-(const Dual& d, double s) noexcept { return d - Dual(s); }
inline constexpr Dual operator*(double s, const Dual& d) noexcept { return Dual(s) * d; }
inline constexpr Dual operator*(const Dual& d, double s) noexcept { return d * Dual(s); }
inline constexpr Dual operator/(double s, const Dual& d) noexcept { return Dual(s) / d; }
inline constexpr Dual operator/(const Dual& d, double s) noexcept { return d / Dual(s); }

Dual sin(const Dual& x) noexcept;
Dual cos(const Dual& x) noexcept;
Dual tan(const Dual& x) noexcept;
Dual asin(const Dual& x) noexcept;
Dual acos(const Dual& x) noexcept;
Dual atan(const Dual& x) noexcept;
Dual sinh(const Dual& x) noexcept;
Dual cosh(const Dual& x) noexcept;
Dual tanh(const Dual& x) noexcept;
Dual exp(const Dual& x) noexcept;
Dual ln(const Dual& x) noexcept;
Dual log10(const Dual& x) noexcept;
Dual sqrt(const Dual& x) noexcept;
Dual abs(const Dual& x) noexcept;
Dual pow(const Dual& a, const Dual& b) noexcept;
Dual pow(const Dual& a, double b) noexcept;

Dual eval_dual(const ExprPtr& expr,
               const std::unordered_map<std::string, Dual>& env,
               std::string* err = nullptr);

class AutodiffTape {
public:
    void reset() noexcept { nodes_.clear(); }
    size_t size() const noexcept { return nodes_.size(); }

    int var(double val);
    int constant(double val);
    int neg(int a);
    int add(int a, int b);
    int sub(int a, int b);
    int mul(int a, int b);
    int div(int a, int b);
    int pow(int a, int b);
    int sin(int a);
    int cos(int a);
    int tan(int a);
    int asin(int a);
    int acos(int a);
    int atan(int a);
    int sinh(int a);
    int cosh(int a);
    int tanh(int a);
    int exp(int a);
    int ln(int a);
    int log10(int a);
    int sqrt(int a);
    int abs(int a);

    // Build tape from ExprPtr using variable nodes mapped by name.
    int build(const ExprPtr& expr,
              const std::unordered_map<std::string, int>& var_nodes,
              std::string* err = nullptr);

    void backward(int out_node);
    double value(int node) const noexcept;
    double grad(int node) const noexcept;

private:
    enum class TapeOp : uint8_t {
        Const = 0, Var, Neg,
        Add, Sub, Mul, Div, Pow,
        Sin, Cos, Tan, Asin, Acos, Atan,
        Sinh, Cosh, Tanh, Exp, Ln, Log10, Sqrt, Abs
    };

    struct Node {
        TapeOp op = TapeOp::Const;
        int a = -1;
        int b = -1;
        double val = 0.0;
        double grad = 0.0;
    };

    std::vector<Node> nodes_;
    int push(TapeOp op, int a, int b, double val);
};

// ============================================================================
// 4. Equations, Linear Algebra, Numerical Integration & ODE Solvers
// ============================================================================
struct PolyRootsResult {
    bool converged = false;
    std::vector<std::complex<double>> roots;
    std::vector<double> real_roots;
    double max_residual = 0.0;
    std::string note;
};

// Solve a x^2 + b x + c = 0 (handles linear & degenerate cases).
PolyRootsResult solve_linear_quadratic(double a, double b, double c);
// Solve c[0] x^n + c[1] x^{n-1} + ... + c[n] = 0 via Durand-Kerner + Newton polish.
PolyRootsResult solve_polynomial_roots(const std::vector<double>& coeffs,
                                       double tol = 1e-12,
                                       int max_iter = 500);

struct RootResult {
    bool converged = false;
    double root = 0.0;
    double residual = 0.0;
    int iterations = 0;
    std::string note;
};

RootResult find_root_brent(const std::function<double(double)>& fn,
                           double a, double b,
                           double tol = 1e-12,
                           int max_iter = 100);

RootResult find_root_newton(const ExprPtr& expr,
                            std::string_view var,
                            double x0,
                            double tol = 1e-12,
                            int max_iter = 80);

struct Matrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(size_t r, size_t c, double init = 0.0) : rows(r), cols(c), data(r * c, init) {}

    static Matrix identity(size_t n);
    static Matrix zeros(size_t r, size_t c) { return Matrix(r, c, 0.0); }

    double& operator()(size_t r, size_t c) noexcept { return data[r * cols + c]; }
    double operator()(size_t r, size_t c) const noexcept { return data[r * cols + c]; }

    bool empty() const noexcept { return rows == 0 || cols == 0; }
    bool is_square() const noexcept { return rows == cols && rows > 0; }
    double frobenius_norm() const noexcept;
};

Matrix transpose(const Matrix& A);
Matrix matmul(const Matrix& A, const Matrix& B);
std::vector<double> matvec(const Matrix& A, const std::vector<double>& x);

struct LinearSolveResult {
    bool ok = false;
    std::vector<double> x;
    double residual = 0.0;
    std::string note;
};

struct MatrixResult {
    bool ok = false;
    Matrix matrix;
    std::string note;
};

struct QrResult {
    bool ok = false;
    Matrix Q;
    Matrix R;
    double orthogonality_error = 0.0;
    double reconstruction_error = 0.0;
};

struct EigenResult {
    bool converged = false;
    std::vector<double> values; // sorted ascending
    Matrix vectors;             // columns are eigenvectors
    double max_residual = 0.0;
    double orthogonality_error = 0.0;
    int sweeps = 0;
};

LinearSolveResult solve_lu(const Matrix& A, const std::vector<double>& b);
bool determinant(const Matrix& A, double& out_det);
MatrixResult inverse(const Matrix& A);
QrResult qr_decompose(const Matrix& A);
LinearSolveResult least_squares(const Matrix& A, const std::vector<double>& b);
EigenResult jacobi_eigen_symmetric(const Matrix& A, double tol = 1e-12, int max_sweeps = 100);

struct IntegralResult {
    bool converged = false;
    double value = 0.0;
    double error_est = 0.0;
    int evals = 0;
};

IntegralResult integrate_adaptive_simpson(const std::function<double(double)>& fn,
                                          double a, double b,
                                          double tol = 1e-10,
                                          int max_depth = 16);
IntegralResult integrate_gauss_legendre_8(const std::function<double(double)>& fn,
                                          double a, double b,
                                          int panels = 1);

using OdeRhs = std::function<std::vector<double>(double, const std::vector<double>&)>;

struct OdeResult {
    bool ok = false;
    std::vector<double> ts;
    std::vector<std::vector<double>> ys;
    int steps_taken = 0;
    int evals = 0;
    double max_error_est = 0.0;
    std::string note;
};

OdeResult solve_ode_rk4(const OdeRhs& f, double t0, double t1,
                        const std::vector<double>& y0, int steps);
OdeResult solve_ode_rk45(const OdeRhs& f, double t0, double t1,
                         const std::vector<double>& y0,
                         double rtol = 1e-8, double atol = 1e-10,
                         int max_steps = 100000);

// ============================================================================
// 5. Dimensional Analysis (7 SI Base Exponents: [M, L, T, I, Theta, N, J])
// ============================================================================
struct DimUnit {
    std::array<int8_t, 7> exp{}; // [M, L, T, I, Theta, N, J]
    int8_t info_exp = 0;         // information dimension (bit/byte) kept distinct from SI
    double scale = 1.0;          // SI_val = value * scale + offset
    double offset = 0.0;
    bool is_affine = false;      // true for C, F temperatures
    std::string canonical;
};

bool parse_unit(std::string_view unit_str, DimUnit& out, std::string* err = nullptr);
bool are_compatible(const DimUnit& a, const DimUnit& b) noexcept;

struct UnitConvertResult {
    bool ok = false;
    double value = 0.0;
    double factor = 1.0;
    double offset_applied = 0.0;
    DimUnit from;
    DimUnit to;
    std::string certificate;
    std::string error;
};

UnitConvertResult convert_units(double val, std::string_view from_str, std::string_view to_str);

// ============================================================================
// 6. 2D / 3D Computational Geometry
// ============================================================================
struct Vec2 {
    double x = 0.0;
    double y = 0.0;
    constexpr Vec2 operator+(const Vec2& o) const noexcept { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(const Vec2& o) const noexcept { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(double s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2 operator/(double s) const noexcept { return {x / s, y / s}; }
    constexpr double dot(const Vec2& o) const noexcept { return x * o.x + y * o.y; }
    constexpr double cross(const Vec2& o) const noexcept { return x * o.y - y * o.x; }
    double norm() const noexcept;
};

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(double s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr double dot(const Vec3& o) const noexcept { return x * o.x + y * o.y + z * o.z; }
    constexpr Vec3 cross(const Vec3& o) const noexcept {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    double norm() const noexcept;
};

struct SegmentHit {
    bool hit = false;
    bool collinear_overlap = false;
    Vec2 point{};
    double t = 0.0;
    double u = 0.0;
};

struct CircleLineHit {
    int count = 0; // 0, 1, or 2
    Vec2 p1{};
    Vec2 p2{};
};

struct RayPlaneHit {
    bool hit = false;
    double t = 0.0;
    Vec3 point{};
};

SegmentHit segment_intersection(Vec2 a, Vec2 b, Vec2 c, Vec2 d, double eps = 1e-12);
CircleLineHit circle_line_intersection(Vec2 center, double radius, Vec2 p0, Vec2 p1, double eps = 1e-12);
double polygon_signed_area(const std::vector<Vec2>& poly);
Vec2 polygon_centroid(const std::vector<Vec2>& poly);
std::vector<Vec2> convex_hull_2d(std::vector<Vec2> pts);
bool point_in_polygon(Vec2 p, const std::vector<Vec2>& poly, double eps = 1e-12);
RayPlaneHit ray_plane_intersection(Vec3 origin, Vec3 dir, Vec3 plane_pt, Vec3 plane_normal, double eps = 1e-12);

// ============================================================================
// 7. Statistical Computation
// ============================================================================
struct SampleStats {
    size_t count = 0;
    double mean = 0.0;
    double variance = 0.0;
    double stddev = 0.0;
    double min = 0.0;
    double q25 = 0.0;
    double median = 0.0;
    double q75 = 0.0;
    double max = 0.0;
    double skewness = 0.0;
    double kurtosis = 0.0; // excess kurtosis
};

SampleStats describe_sample(const std::vector<double>& xs);
double pearson_corr(const std::vector<double>& xs, const std::vector<double>& ys);
double spearman_corr(const std::vector<double>& xs, const std::vector<double>& ys);

struct OlsResult {
    bool ok = false;
    double slope = 0.0;
    double intercept = 0.0;
    double r2 = 0.0;
    double residual_se = 0.0;
    double slope_se = 0.0;
    double t_stat = 0.0;
};

struct PolyRegResult {
    bool ok = false;
    std::vector<double> coeffs; // descending: coeffs[0]*x^deg + ... + coeffs[deg]
    double r2 = 0.0;
    double residual_se = 0.0;
};

OlsResult ols_linear_regression(const std::vector<double>& xs, const std::vector<double>& ys);
PolyRegResult poly_regression(const std::vector<double>& xs, const std::vector<double>& ys, size_t deg);

double normal_cdf(double x) noexcept;
double normal_inv_cdf(double p) noexcept;

struct WelchTResult {
    bool ok = false;
    double t_stat = 0.0;
    double df = 0.0;
    double p_value = 1.0; // two-sided
    double mean_diff = 0.0;
};

struct ChiSquareResult {
    bool ok = false;
    double chi2 = 0.0;
    double df = 0.0;
    double p_value = 1.0;
};

struct ConfidenceInterval {
    double point = 0.0;
    double low = 0.0;
    double high = 0.0;
};

struct BetaPosterior {
    double alpha = 1.0;
    double beta = 1.0;
    double mean = 0.5;
    double variance = 0.0;
};

struct NormalPosterior {
    double mu = 0.0;
    double var = 1.0;
    double stddev = 1.0;
};

WelchTResult welch_t_test(const std::vector<double>& a, const std::vector<double>& b);
ChiSquareResult chi_square_gof(const std::vector<double>& observed,
                               const std::vector<double>& expected);
ConfidenceInterval wilson_ci(double successes, double total, double z = 1.959963984540054);
BetaPosterior bayesian_beta_binomial_update(double alpha, double beta,
                                            double successes, double trials);
NormalPosterior bayesian_normal_update(double prior_mu, double prior_var,
                                       double obs_mean, double obs_var, size_t n);

// ============================================================================
// 8. Constraint Satisfaction (CSP: AC-3 + MRV + LCV) & Optimization
// ============================================================================
struct CspResult {
    bool solved = false;
    std::vector<int> assignment;
    size_t nodes_visited = 0;
    size_t revisions = 0;
    std::string note;
};

class CspSolver {
public:
    using BinaryPred = std::function<bool(int, int)>;

    int add_var(std::vector<int> domain);
    void add_constraint(int u, int v, BinaryPred pred);
    bool ac3(std::vector<std::vector<int>>& domains, size_t& revisions) const;
    CspResult solve(size_t max_nodes = 100000) const;

    static CspResult solve_n_queens(int n, size_t max_nodes = 200000);

private:
    struct Constraint {
        int u = 0;
        int v = 0;
        BinaryPred pred;
    };

    std::vector<std::vector<int>> init_domains_;
    std::vector<Constraint> constraints_;
    std::vector<std::vector<size_t>> adj_;
};

struct OptResult {
    bool converged = false;
    std::vector<double> x;
    double fval = 0.0;
    double grad_norm = 0.0;
    int iterations = 0;
    std::string note;
};

OptResult optimize_nelder_mead(const std::function<double(const std::vector<double>&)>& fn,
                               const std::vector<double>& x0,
                               int max_iter = 1000,
                               double tol = 1e-9);

OptResult optimize_gradient_armijo(const ExprPtr& expr,
                                   const std::vector<std::string>& vars,
                                   const std::vector<double>& x0,
                                   int max_iter = 500,
                                   double tol = 1e-9);

enum class LpStatus : uint8_t {
    OPTIMAL = 0,
    UNBOUNDED = 1,
    INFEASIBLE = 2,
    ITERATION_LIMIT = 3
};

struct LpResult {
    LpStatus status = LpStatus::INFEASIBLE;
    double objective = 0.0;
    std::vector<double> x;
    double max_constraint_violation = 0.0;
    int iterations = 0;
    std::string certificate;
};

// Maximize c^T x subject to A x <= b, x >= 0 (two-phase simplex).
LpResult solve_linear_program_simplex(const std::vector<double>& c,
                                      const Matrix& A,
                                      const std::vector<double>& b,
                                      int max_iter = 2000);

// ============================================================================
// 9. Scientific Simulations (Deterministic with Conservation Checks)
// ============================================================================
struct ProjectileResult {
    std::vector<double> ts;
    std::vector<double> xs;
    std::vector<double> ys;
    double range = 0.0;
    double max_height = 0.0;
    double flight_time = 0.0;
};

struct OscillatorResult {
    std::vector<double> ts;
    std::vector<double> xs;
    std::vector<double> vs;
    double initial_energy = 0.0;
    double final_energy = 0.0;
    double max_energy_drift_rel = 0.0;
};

struct BodyState {
    double mass = 1.0;
    Vec3 pos{};
    Vec3 vel{};
};

struct NBodyResult {
    std::vector<double> ts;
    std::vector<BodyState> final_bodies;
    double initial_energy = 0.0;
    double final_energy = 0.0;
    double energy_drift_rel = 0.0;
};

struct Heat1DResult {
    std::vector<double> u_final;
    double r_cfl = 0.0;
    bool stable = false;
    double initial_sum = 0.0;
    double final_sum = 0.0;
    double conservation_error = 0.0;
};

struct SirResult {
    std::vector<double> ts;
    std::vector<double> S;
    std::vector<double> I;
    std::vector<double> R;
    double peak_infected = 0.0;
    double peak_time = 0.0;
    double max_population_drift = 0.0;
};

ProjectileResult simulate_projectile_drag(double v0, double angle_deg,
                                          double mass, double drag_k,
                                          double dt = 0.01, double max_t = 30.0,
                                          double g = 9.80665);

OscillatorResult simulate_harmonic_oscillator(double x0, double v0,
                                              double k, double m, double damping,
                                              double dt = 0.01, int steps = 1000);

NBodyResult simulate_nbody_gravity(const std::vector<BodyState>& bodies,
                                   double G = 1.0, double dt = 0.001,
                                   int steps = 1000, double softening = 1e-3);

Heat1DResult simulate_heat_1d(const std::vector<double>& u0,
                              double alpha, double dx, double dt, int steps);

SirResult simulate_sir_epidemic(double S0, double I0, double R0,
                                double beta, double gamma,
                                double dt = 0.1, int steps = 1000);

// ============================================================================
// 10. Autonomous ComputeRegistry
// ============================================================================
class ComputeRegistry {
public:
    std::vector<std::string> list_capabilities() const;
    std::optional<cognition::ComputeIR> try_solve_autonomous(std::string_view query_or_json,
                                                             uint32_t max_budget_ms = 500) const;
};

} // namespace yaver::compute
