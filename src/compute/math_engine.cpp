#include "compute/math_engine.hpp"
#include "tools/mini_json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>

namespace yaver::compute {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kE = 2.718281828459045235360287471352662498;
constexpr double kTau = 6.283185307179586476925286766559005768;
constexpr double kPhi = 1.618033988749894848204586834365638118;
constexpr int kMaxParseDepth = 128;
constexpr int kMaxExpandNodes = 4096;

using i128 = __int128;

i128 abs128(i128 v) noexcept { return v < 0 ? -v : v; }

i128 gcd128(i128 a, i128 b) noexcept {
    a = abs128(a);
    b = abs128(b);
    while (b != 0) {
        const i128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

bool fits_i64(i128 v) noexcept {
    return v >= static_cast<i128>(std::numeric_limits<int64_t>::min()) &&
           v <= static_cast<i128>(std::numeric_limits<int64_t>::max());
}

bool normalize128(i128 n, i128 d, Rational& out) noexcept {
    if (d == 0) return false;
    if (n == 0) {
        out.num = 0;
        out.den = 1;
        return true;
    }
    if (d < 0) {
        n = -n;
        d = -d;
    }
    const i128 g = gcd128(n, d);
    n /= g;
    d /= g;
    if (!fits_i64(n) || !fits_i64(d)) return false;
    out.num = static_cast<int64_t>(n);
    out.den = static_cast<int64_t>(d);
    return true;
}

std::string format_double(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    if (std::abs(v) < 1e-15) return "0";
    std::ostringstream oss;
    oss << std::setprecision(12) << v;
    return oss.str();
}

const char* unary_name(UnaryOp op) noexcept {
    switch (op) {
        case UnaryOp::Neg:   return "-";
        case UnaryOp::Sin:   return "sin";
        case UnaryOp::Cos:   return "cos";
        case UnaryOp::Tan:   return "tan";
        case UnaryOp::Asin:  return "asin";
        case UnaryOp::Acos:  return "acos";
        case UnaryOp::Atan:  return "atan";
        case UnaryOp::Sinh:  return "sinh";
        case UnaryOp::Cosh:  return "cosh";
        case UnaryOp::Tanh:  return "tanh";
        case UnaryOp::Exp:   return "exp";
        case UnaryOp::Ln:    return "ln";
        case UnaryOp::Log10: return "log10";
        case UnaryOp::Sqrt:  return "sqrt";
        case UnaryOp::Abs:   return "abs";
        case UnaryOp::Floor: return "floor";
        case UnaryOp::Ceil:  return "ceil";
    }
    return "?";
}

bool lookup_unary(std::string_view name, UnaryOp& out) noexcept {
    if (name == "sin")   { out = UnaryOp::Sin; return true; }
    if (name == "cos")   { out = UnaryOp::Cos; return true; }
    if (name == "tan")   { out = UnaryOp::Tan; return true; }
    if (name == "asin")  { out = UnaryOp::Asin; return true; }
    if (name == "acos")  { out = UnaryOp::Acos; return true; }
    if (name == "atan")  { out = UnaryOp::Atan; return true; }
    if (name == "sinh")  { out = UnaryOp::Sinh; return true; }
    if (name == "cosh")  { out = UnaryOp::Cosh; return true; }
    if (name == "tanh")  { out = UnaryOp::Tanh; return true; }
    if (name == "exp")   { out = UnaryOp::Exp; return true; }
    if (name == "ln" || name == "log") { out = UnaryOp::Ln; return true; }
    if (name == "log10") { out = UnaryOp::Log10; return true; }
    if (name == "sqrt")  { out = UnaryOp::Sqrt; return true; }
    if (name == "abs")   { out = UnaryOp::Abs; return true; }
    if (name == "floor") { out = UnaryOp::Floor; return true; }
    if (name == "ceil")  { out = UnaryOp::Ceil; return true; }
    return false;
}

bool lookup_constant(std::string_view name, double& out) noexcept {
    if (name == "pi" || name == "PI")   { out = kPi; return true; }
    if (name == "e" || name == "E")     { out = kE; return true; }
    if (name == "tau" || name == "TAU") { out = kTau; return true; }
    if (name == "phi" || name == "PHI") { out = kPhi; return true; }
    return false;
}

double apply_unary_double(UnaryOp op, double x) noexcept {
    switch (op) {
        case UnaryOp::Neg:   return -x;
        case UnaryOp::Sin:   return std::sin(x);
        case UnaryOp::Cos:   return std::cos(x);
        case UnaryOp::Tan:   return std::tan(x);
        case UnaryOp::Asin:  return std::asin(x);
        case UnaryOp::Acos:  return std::acos(x);
        case UnaryOp::Atan:  return std::atan(x);
        case UnaryOp::Sinh:  return std::sinh(x);
        case UnaryOp::Cosh:  return std::cosh(x);
        case UnaryOp::Tanh:  return std::tanh(x);
        case UnaryOp::Exp:   return std::exp(x);
        case UnaryOp::Ln:    return std::log(x);
        case UnaryOp::Log10: return std::log10(x);
        case UnaryOp::Sqrt:  return std::sqrt(x);
        case UnaryOp::Abs:   return std::abs(x);
        case UnaryOp::Floor: return std::floor(x);
        case UnaryOp::Ceil:  return std::ceil(x);
    }
    return std::numeric_limits<double>::quiet_NaN();
}

int binary_prec(BinaryOp op) noexcept {
    switch (op) {
        case BinaryOp::Add:
        case BinaryOp::Sub: return 1;
        case BinaryOp::Mul:
        case BinaryOp::Div: return 2;
        case BinaryOp::Pow: return 3;
    }
    return 0;
}

bool expr_equal(const ExprPtr& a, const ExprPtr& b) noexcept {
    if (a.get() == b.get()) return true;
    if (!a || !b || a->kind != b->kind) return false;
    switch (a->kind) {
        case ExprNode::Kind::Number:
            return std::abs(a->num_val - b->num_val) <= 1e-15 * std::max(1.0, std::abs(a->num_val));
        case ExprNode::Kind::Rat:
            return a->rat_val == b->rat_val;
        case ExprNode::Kind::Symbol:
            return a->name == b->name;
        case ExprNode::Kind::Unary:
            return a->unary_op == b->unary_op && expr_equal(a->args[0], b->args[0]);
        case ExprNode::Kind::Binary:
            return a->binary_op == b->binary_op &&
                   expr_equal(a->args[0], b->args[0]) &&
                   expr_equal(a->args[1], b->args[1]);
        case ExprNode::Kind::Call:
            if (a->name != b->name || a->args.size() != b->args.size()) return false;
            for (size_t i = 0; i < a->args.size(); ++i) {
                if (!expr_equal(a->args[i], b->args[i])) return false;
            }
            return true;
    }
    return false;
}

bool expr_is_zero(const ExprPtr& e) noexcept {
    if (!e) return false;
    if (e->kind == ExprNode::Kind::Rat) return e->rat_val.is_zero();
    if (e->kind == ExprNode::Kind::Number) return e->num_val == 0.0;
    return false;
}

bool expr_is_one(const ExprPtr& e) noexcept {
    if (!e) return false;
    if (e->kind == ExprNode::Kind::Rat) return e->rat_val.is_one();
    if (e->kind == ExprNode::Kind::Number) return e->num_val == 1.0;
    return false;
}

bool expr_is_neg_one(const ExprPtr& e) noexcept {
    if (!e) return false;
    if (e->kind == ExprNode::Kind::Rat) return e->rat_val.num == -1 && e->rat_val.den == 1;
    if (e->kind == ExprNode::Kind::Number) return e->num_val == -1.0;
    return false;
}

bool expr_is_numeric(const ExprPtr& e) noexcept {
    return e && (e->kind == ExprNode::Kind::Rat || e->kind == ExprNode::Kind::Number);
}

double expr_numeric_val(const ExprPtr& e) noexcept {
    if (!e) return 0.0;
    if (e->kind == ExprNode::Kind::Rat) return e->rat_val.to_double();
    if (e->kind == ExprNode::Kind::Number) return e->num_val;
    return std::numeric_limits<double>::quiet_NaN();
}

ExprPtr combine_numeric_binary(BinaryOp op, const ExprPtr& a, const ExprPtr& b) {
    if (a->kind == ExprNode::Kind::Rat && b->kind == ExprNode::Kind::Rat) {
        Rational r;
        bool ok = false;
        switch (op) {
            case BinaryOp::Add: ok = Rational::checked_add(a->rat_val, b->rat_val, r); break;
            case BinaryOp::Sub: ok = Rational::checked_sub(a->rat_val, b->rat_val, r); break;
            case BinaryOp::Mul: ok = Rational::checked_mul(a->rat_val, b->rat_val, r); break;
            case BinaryOp::Div:
                if (!b->rat_val.is_zero()) ok = Rational::checked_div(a->rat_val, b->rat_val, r);
                break;
            case BinaryOp::Pow:
                if (b->rat_val.is_int() && std::abs(b->rat_val.num) <= 30) {
                    ok = Rational::checked_pow(a->rat_val, b->rat_val.num, r);
                }
                break;
        }
        if (ok) return make_rat(r);
    }
    const double av = expr_numeric_val(a);
    const double bv = expr_numeric_val(b);
    switch (op) {
        case BinaryOp::Add: return make_number(av + bv);
        case BinaryOp::Sub: return make_number(av - bv);
        case BinaryOp::Mul: return make_number(av * bv);
        case BinaryOp::Div:
            if (bv == 0.0) return nullptr;
            return make_number(av / bv);
        case BinaryOp::Pow: return make_number(std::pow(av, bv));
    }
    return nullptr;
}

std::string expr_key(const ExprPtr& e) {
    return to_string(e);
}

} // namespace

// ============================================================================
// Rational
// ============================================================================
Rational::Rational(int64_t n, int64_t d) {
    if (d == 0) throw std::domain_error("Rational denominator cannot be zero");
    if (!normalize128(static_cast<i128>(n), static_cast<i128>(d), *this)) {
        throw std::overflow_error("Rational overflow during normalization");
    }
}

bool Rational::checked_add(const Rational& a, const Rational& b, Rational& out) noexcept {
    const i128 g = gcd128(a.den, b.den);
    const i128 num = static_cast<i128>(a.num) * (static_cast<i128>(b.den) / g) +
                     static_cast<i128>(b.num) * (static_cast<i128>(a.den) / g);
    const i128 den = (static_cast<i128>(a.den) / g) * static_cast<i128>(b.den);
    return normalize128(num, den, out);
}

bool Rational::checked_sub(const Rational& a, const Rational& b, Rational& out) noexcept {
    const i128 g = gcd128(a.den, b.den);
    const i128 num = static_cast<i128>(a.num) * (static_cast<i128>(b.den) / g) -
                     static_cast<i128>(b.num) * (static_cast<i128>(a.den) / g);
    const i128 den = (static_cast<i128>(a.den) / g) * static_cast<i128>(b.den);
    return normalize128(num, den, out);
}

bool Rational::checked_mul(const Rational& a, const Rational& b, Rational& out) noexcept {
    if (a.num == 0 || b.num == 0) {
        out = Rational{};
        return true;
    }
    const i128 g1 = gcd128(a.num, b.den);
    const i128 g2 = gcd128(b.num, a.den);
    const i128 num = (static_cast<i128>(a.num) / g1) * (static_cast<i128>(b.num) / g2);
    const i128 den = (static_cast<i128>(a.den) / g2) * (static_cast<i128>(b.den) / g1);
    return normalize128(num, den, out);
}

bool Rational::checked_div(const Rational& a, const Rational& b, Rational& out) noexcept {
    if (b.num == 0) return false;
    i128 bn = b.num;
    i128 bd = b.den;
    if (bn < 0) { bn = -bn; bd = -bd; }
    const i128 g1 = gcd128(a.num, bn);
    const i128 g2 = gcd128(bd, a.den);
    const i128 num = (static_cast<i128>(a.num) / g1) * (bd / g2);
    const i128 den = (static_cast<i128>(a.den) / g2) * (bn / g1);
    return normalize128(num, den, out);
}

bool Rational::checked_pow(const Rational& a, int64_t exp, Rational& out) noexcept {
    if (exp == 0) {
        out.num = 1;
        out.den = 1;
        return true;
    }
    if (a.num == 0) {
        if (exp < 0) return false;
        out.num = 0;
        out.den = 1;
        return true;
    }
    Rational base = a;
    int64_t e = exp;
    if (e < 0) {
        if (!checked_div(Rational(1, 1), a, base)) return false;
        e = -e;
    }
    Rational res(1, 1);
    while (e > 0) {
        if (e & 1) {
            if (!checked_mul(res, base, res)) return false;
        }
        e >>= 1;
        if (e > 0) {
            if (!checked_mul(base, base, base)) return false;
        }
    }
    out = res;
    return true;
}

Rational Rational::operator-() const {
    Rational r;
    if (!normalize128(-static_cast<i128>(num), static_cast<i128>(den), r)) {
        throw std::overflow_error("Rational negation overflow");
    }
    return r;
}

Rational Rational::operator+(const Rational& o) const {
    Rational r;
    if (!checked_add(*this, o, r)) throw std::overflow_error("Rational addition overflow");
    return r;
}

Rational Rational::operator-(const Rational& o) const {
    Rational r;
    if (!checked_sub(*this, o, r)) throw std::overflow_error("Rational subtraction overflow");
    return r;
}

Rational Rational::operator*(const Rational& o) const {
    Rational r;
    if (!checked_mul(*this, o, r)) throw std::overflow_error("Rational multiplication overflow");
    return r;
}

Rational Rational::operator/(const Rational& o) const {
    Rational r;
    if (!checked_div(*this, o, r)) throw std::domain_error("Rational division by zero or overflow");
    return r;
}

bool Rational::operator<(const Rational& o) const noexcept {
    return static_cast<i128>(num) * static_cast<i128>(o.den) <
           static_cast<i128>(o.num) * static_cast<i128>(den);
}

std::string Rational::to_string() const {
    if (den == 1) return std::to_string(num);
    return std::to_string(num) + "/" + std::to_string(den);
}

std::string Rational::to_latex() const {
    if (den == 1) return std::to_string(num);
    if (num < 0) return "-\\frac{" + std::to_string(-static_cast<i128>(num) > std::numeric_limits<int64_t>::max() ? 0LL : -num) + "}{" + std::to_string(den) + "}";
    return "\\frac{" + std::to_string(num) + "}{" + std::to_string(den) + "}";
}

// ============================================================================
// ExprNode Constructors
// ============================================================================
ExprPtr make_number(double v) {
    auto n = std::make_shared<ExprNode>();
    n->kind = ExprNode::Kind::Number;
    n->num_val = v;
    return n;
}

ExprPtr make_rat(Rational r) {
    auto n = std::make_shared<ExprNode>();
    n->kind = ExprNode::Kind::Rat;
    n->rat_val = r;
    return n;
}

ExprPtr make_rat(int64_t num, int64_t den) {
    return make_rat(Rational(num, den));
}

ExprPtr make_symbol(std::string name) {
    auto n = std::make_shared<ExprNode>();
    n->kind = ExprNode::Kind::Symbol;
    n->name = std::move(name);
    return n;
}

ExprPtr make_unary(UnaryOp op, ExprPtr arg) {
    auto n = std::make_shared<ExprNode>();
    n->kind = ExprNode::Kind::Unary;
    n->unary_op = op;
    n->args.push_back(std::move(arg));
    return n;
}

ExprPtr make_binary(BinaryOp op, ExprPtr lhs, ExprPtr rhs) {
    auto n = std::make_shared<ExprNode>();
    n->kind = ExprNode::Kind::Binary;
    n->binary_op = op;
    n->args.push_back(std::move(lhs));
    n->args.push_back(std::move(rhs));
    return n;
}

ExprPtr make_call(std::string name, std::vector<ExprPtr> args) {
    auto n = std::make_shared<ExprNode>();
    n->kind = ExprNode::Kind::Call;
    n->name = std::move(name);
    n->args = std::move(args);
    return n;
}

// ============================================================================
// Recursive-Descent Parser with Implicit Multiplication
// ============================================================================
namespace {

class ExprParser {
public:
    explicit ExprParser(std::string_view s) noexcept : s_(s) {}

    ExprPtr parse(std::string* err) {
        skip_ws();
        if (pos_ >= s_.size()) {
            set_err(err, "empty expression");
            return nullptr;
        }
        ExprPtr e = parse_add(0, err);
        if (!e) return nullptr;
        skip_ws();
        if (pos_ != s_.size()) {
            set_err(err, std::string("unexpected token at byte ") + std::to_string(pos_));
            return nullptr;
        }
        return e;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    static void set_err(std::string* err, std::string msg) {
        if (err) *err = std::move(msg);
    }

    void skip_ws() noexcept {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool starts_implicit_mul() const noexcept {
        if (pos_ >= s_.size()) return false;
        const unsigned char c = static_cast<unsigned char>(s_[pos_]);
        return c == '(' || std::isalpha(c) || c == '_';
    }

    ExprPtr parse_add(int depth, std::string* err) {
        if (depth > kMaxParseDepth) { set_err(err, "max parse depth exceeded"); return nullptr; }
        ExprPtr lhs = parse_mul(depth + 1, err);
        if (!lhs) return nullptr;
        for (;;) {
            skip_ws();
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
                const BinaryOp op = (s_[pos_++] == '+') ? BinaryOp::Add : BinaryOp::Sub;
                ExprPtr rhs = parse_mul(depth + 1, err);
                if (!rhs) return nullptr;
                lhs = make_binary(op, std::move(lhs), std::move(rhs));
            } else {
                break;
            }
        }
        return lhs;
    }

    ExprPtr parse_mul(int depth, std::string* err) {
        if (depth > kMaxParseDepth) { set_err(err, "max parse depth exceeded"); return nullptr; }
        ExprPtr lhs = parse_unary(depth + 1, err);
        if (!lhs) return nullptr;
        for (;;) {
            skip_ws();
            if (pos_ >= s_.size()) break;
            if (s_[pos_] == '*' || s_[pos_] == '/') {
                const BinaryOp op = (s_[pos_++] == '*') ? BinaryOp::Mul : BinaryOp::Div;
                ExprPtr rhs = parse_unary(depth + 1, err);
                if (!rhs) return nullptr;
                lhs = make_binary(op, std::move(lhs), std::move(rhs));
            } else if (starts_implicit_mul()) {
                ExprPtr rhs = parse_pow(depth + 1, err);
                if (!rhs) return nullptr;
                lhs = make_binary(BinaryOp::Mul, std::move(lhs), std::move(rhs));
            } else {
                break;
            }
        }
        return lhs;
    }

    ExprPtr parse_unary(int depth, std::string* err) {
        if (depth > kMaxParseDepth) { set_err(err, "max parse depth exceeded"); return nullptr; }
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '+') {
            ++pos_;
            return parse_unary(depth + 1, err);
        }
        if (pos_ < s_.size() && s_[pos_] == '-') {
            ++pos_;
            ExprPtr operand = parse_unary(depth + 1, err);
            if (!operand) return nullptr;
            return make_unary(UnaryOp::Neg, std::move(operand));
        }
        return parse_pow(depth + 1, err);
    }

    ExprPtr parse_pow(int depth, std::string* err) {
        if (depth > kMaxParseDepth) { set_err(err, "max parse depth exceeded"); return nullptr; }
        ExprPtr base = parse_primary(depth + 1, err);
        if (!base) return nullptr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '^') {
            ++pos_;
            ExprPtr exp = parse_unary(depth + 1, err); // right-associative, allows x^-2
            if (!exp) return nullptr;
            return make_binary(BinaryOp::Pow, std::move(base), std::move(exp));
        }
        return base;
    }

    ExprPtr parse_primary(int depth, std::string* err) {
        if (depth > kMaxParseDepth) { set_err(err, "max parse depth exceeded"); return nullptr; }
        skip_ws();
        if (pos_ >= s_.size()) {
            set_err(err, "unexpected end of expression");
            return nullptr;
        }
        const unsigned char c = static_cast<unsigned char>(s_[pos_]);
        if (c == '(') {
            ++pos_;
            ExprPtr inner = parse_add(depth + 1, err);
            if (!inner) return nullptr;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ')') {
                set_err(err, "missing closing ')'");
                return nullptr;
            }
            ++pos_;
            return inner;
        }
        if (std::isdigit(c) || c == '.') {
            const size_t start = pos_;
            bool has_dot = false;
            bool has_exp = false;
            while (pos_ < s_.size()) {
                const char ch = s_[pos_];
                if (std::isdigit(static_cast<unsigned char>(ch))) {
                    ++pos_;
                } else if (ch == '.' && !has_dot && !has_exp) {
                    has_dot = true;
                    ++pos_;
                } else if ((ch == 'e' || ch == 'E') && !has_exp) {
                    has_exp = true;
                    ++pos_;
                    if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                } else {
                    break;
                }
            }
            const std::string num_str(s_.substr(start, pos_ - start));
            if (!has_dot && !has_exp) {
                try {
                    const long long v = std::stoll(num_str);
                    return make_rat(static_cast<int64_t>(v), 1);
                } catch (...) {
                    // Fall through to double
                }
            }
            try {
                const double dv = std::stod(num_str);
                return make_number(dv);
            } catch (...) {
                set_err(err, "invalid number literal: " + num_str);
                return nullptr;
            }
        }
        if (std::isalpha(c) || c == '_') {
            const size_t start = pos_;
            while (pos_ < s_.size()) {
                const unsigned char ch = static_cast<unsigned char>(s_[pos_]);
                if (std::isalnum(ch) || ch == '_') ++pos_;
                else break;
            }
            const std::string ident(s_.substr(start, pos_ - start));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '(') {
                UnaryOp uop{};
                if (lookup_unary(ident, uop)) {
                    ++pos_;
                    ExprPtr arg = parse_add(depth + 1, err);
                    if (!arg) return nullptr;
                    skip_ws();
                    if (pos_ >= s_.size() || s_[pos_] != ')') {
                        set_err(err, "missing ')' after function " + ident);
                        return nullptr;
                    }
                    ++pos_;
                    return make_unary(uop, std::move(arg));
                }
                // Check multi-arg known functions or generic Call
                double dummy = 0.0;
                if (!lookup_constant(ident, dummy)) {
                    ++pos_;
                    std::vector<ExprPtr> args;
                    skip_ws();
                    if (pos_ < s_.size() && s_[pos_] != ')') {
                        for (;;) {
                            ExprPtr arg = parse_add(depth + 1, err);
                            if (!arg) return nullptr;
                            args.push_back(std::move(arg));
                            skip_ws();
                            if (pos_ < s_.size() && s_[pos_] == ',') {
                                ++pos_;
                                continue;
                            }
                            break;
                        }
                    }
                    if (pos_ >= s_.size() || s_[pos_] != ')') {
                        set_err(err, "missing ')' in call to " + ident);
                        return nullptr;
                    }
                    ++pos_;
                    return make_call(ident, std::move(args));
                }
                // Constant followed by '(' => implicit multiplication (e.g., pi(x+1))
            }
            return make_symbol(ident);
        }
        set_err(err, std::string("unexpected character '") + static_cast<char>(c) + "'");
        return nullptr;
    }
};

} // namespace

ExprPtr parse_expr(std::string_view input, std::string* err) {
    ExprParser p(input);
    return p.parse(err);
}

bool is_constant_expr(const ExprPtr& expr, double* out_val) noexcept {
    if (!expr) return false;
    switch (expr->kind) {
        case ExprNode::Kind::Number:
            if (out_val) *out_val = expr->num_val;
            return true;
        case ExprNode::Kind::Rat:
            if (out_val) *out_val = expr->rat_val.to_double();
            return true;
        case ExprNode::Kind::Symbol: {
            double tmp = 0.0;
            const bool ok = lookup_constant(expr->name, tmp);
            if (ok && out_val) *out_val = tmp;
            return ok;
        }
        case ExprNode::Kind::Unary: {
            double av = 0.0;
            if (!is_constant_expr(expr->args[0], &av)) return false;
            if (out_val) *out_val = apply_unary_double(expr->unary_op, av);
            return true;
        }
        case ExprNode::Kind::Binary: {
            double a = 0.0, b = 0.0;
            if (!is_constant_expr(expr->args[0], &a) || !is_constant_expr(expr->args[1], &b)) return false;
            if (out_val) {
                switch (expr->binary_op) {
                    case BinaryOp::Add: *out_val = a + b; break;
                    case BinaryOp::Sub: *out_val = a - b; break;
                    case BinaryOp::Mul: *out_val = a * b; break;
                    case BinaryOp::Div: *out_val = a / b; break;
                    case BinaryOp::Pow: *out_val = std::pow(a, b); break;
                }
            }
            return true;
        }
        case ExprNode::Kind::Call:
            return false;
    }
    return false;
}

bool contains_symbol(const ExprPtr& expr, std::string_view var) noexcept {
    if (!expr) return false;
    if (expr->kind == ExprNode::Kind::Symbol) return expr->name == var;
    for (const auto& a : expr->args) {
        if (contains_symbol(a, var)) return true;
    }
    return false;
}

// ============================================================================
// Simplify, Expand, Substitute, Eval, Format
// ============================================================================
namespace {

void flatten_add(const ExprPtr& e, ExprPtr sign, std::vector<std::pair<ExprPtr, double>>& out,
                 std::vector<ExprPtr>& raw_terms) {
    (void)out;
    if (e->kind == ExprNode::Kind::Binary && e->binary_op == BinaryOp::Add) {
        flatten_add(e->args[0], sign, out, raw_terms);
        flatten_add(e->args[1], sign, out, raw_terms);
        return;
    }
    if (e->kind == ExprNode::Kind::Binary && e->binary_op == BinaryOp::Sub) {
        flatten_add(e->args[0], sign, out, raw_terms);
        ExprPtr neg_sign = expr_is_one(sign) ? make_rat(-1, 1) : make_rat(1, 1);
        flatten_add(e->args[1], neg_sign, out, raw_terms);
        return;
    }
    if (expr_is_neg_one(sign)) {
        raw_terms.push_back(simplify(make_unary(UnaryOp::Neg, e)));
    } else {
        raw_terms.push_back(e);
    }
}

void split_coeff_term(const ExprPtr& e, ExprPtr& coeff, ExprPtr& base) {
    if (expr_is_numeric(e)) {
        coeff = e;
        base = make_rat(1, 1);
        return;
    }
    if (e->kind == ExprNode::Kind::Unary && e->unary_op == UnaryOp::Neg) {
        ExprPtr sub_c, sub_b;
        split_coeff_term(e->args[0], sub_c, sub_b);
        coeff = combine_numeric_binary(BinaryOp::Mul, make_rat(-1, 1), sub_c);
        if (!coeff) coeff = make_number(-expr_numeric_val(sub_c));
        base = sub_b;
        return;
    }
    if (e->kind == ExprNode::Kind::Binary && e->binary_op == BinaryOp::Mul) {
        if (expr_is_numeric(e->args[0])) {
            coeff = e->args[0];
            base = e->args[1];
            return;
        }
        if (expr_is_numeric(e->args[1])) {
            coeff = e->args[1];
            base = e->args[0];
            return;
        }
    }
    coeff = make_rat(1, 1);
    base = e;
}

ExprPtr simplify_once(const ExprPtr& e, int depth) {
    if (!e || depth > 128) return e;
    switch (e->kind) {
        case ExprNode::Kind::Number:
        case ExprNode::Kind::Rat:
        case ExprNode::Kind::Symbol:
            return e;
        case ExprNode::Kind::Unary: {
            ExprPtr a = simplify_once(e->args[0], depth + 1);
            switch (e->unary_op) {
                case UnaryOp::Neg:
                    if (expr_is_zero(a)) return make_rat(0, 1);
                    if (a->kind == ExprNode::Kind::Rat) {
                        Rational r;
                        if (Rational::checked_sub(Rational(0, 1), a->rat_val, r)) return make_rat(r);
                        return make_number(-a->rat_val.to_double());
                    }
                    if (a->kind == ExprNode::Kind::Number) return make_number(-a->num_val);
                    if (a->kind == ExprNode::Kind::Unary && a->unary_op == UnaryOp::Neg) return a->args[0];
                    if (a->kind == ExprNode::Kind::Binary && a->binary_op == BinaryOp::Mul &&
                        expr_is_numeric(a->args[0])) {
                        ExprPtr nc = combine_numeric_binary(BinaryOp::Mul, make_rat(-1, 1), a->args[0]);
                        if (nc) return make_binary(BinaryOp::Mul, nc, a->args[1]);
                    }
                    return make_unary(UnaryOp::Neg, a);
                case UnaryOp::Sin:
                    if (expr_is_zero(a)) return make_rat(0, 1);
                    break;
                case UnaryOp::Cos:
                    if (expr_is_zero(a)) return make_rat(1, 1);
                    break;
                case UnaryOp::Exp:
                    if (expr_is_zero(a)) return make_rat(1, 1);
                    if (a->kind == ExprNode::Kind::Unary && a->unary_op == UnaryOp::Ln) return a->args[0];
                    break;
                case UnaryOp::Ln:
                    if (expr_is_one(a)) return make_rat(0, 1);
                    if (a->kind == ExprNode::Kind::Unary && a->unary_op == UnaryOp::Exp) return a->args[0];
                    break;
                case UnaryOp::Sqrt:
                    if (expr_is_zero(a)) return make_rat(0, 1);
                    if (expr_is_one(a)) return make_rat(1, 1);
                    break;
                case UnaryOp::Abs:
                    if (a->kind == ExprNode::Kind::Unary && a->unary_op == UnaryOp::Neg) {
                        return make_unary(UnaryOp::Abs, a->args[0]);
                    }
                    break;
                default:
                    break;
            }
            if (expr_is_numeric(a)) {
                return make_number(apply_unary_double(e->unary_op, expr_numeric_val(a)));
            }
            return make_unary(e->unary_op, a);
        }
        case ExprNode::Kind::Binary: {
            ExprPtr l = simplify_once(e->args[0], depth + 1);
            ExprPtr r = simplify_once(e->args[1], depth + 1);
            if (expr_is_numeric(l) && expr_is_numeric(r)) {
                ExprPtr folded = combine_numeric_binary(e->binary_op, l, r);
                if (folded) return folded;
            }
            switch (e->binary_op) {
                case BinaryOp::Add: {
                    if (expr_is_zero(l)) return r;
                    if (expr_is_zero(r)) return l;
                    if (expr_equal(l, r)) return simplify_once(make_binary(BinaryOp::Mul, make_rat(2, 1), l), depth + 1);
                    // Like-term combining on flattened additive terms
                    std::vector<std::pair<ExprPtr, double>> dummy;
                    std::vector<ExprPtr> terms;
                    flatten_add(make_binary(BinaryOp::Add, l, r), make_rat(1, 1), dummy, terms);
                    if (terms.size() >= 2) {
                        std::map<std::string, std::pair<ExprPtr, ExprPtr>> bucket; // key -> (coeff, base)
                        std::vector<std::string> order;
                        ExprPtr num_sum = make_rat(0, 1);
                        for (const auto& t : terms) {
                            ExprPtr c, b;
                            split_coeff_term(t, c, b);
                            if (expr_is_one(b)) {
                                ExprPtr ns = combine_numeric_binary(BinaryOp::Add, num_sum, c);
                                num_sum = ns ? ns : num_sum;
                            } else {
                                const std::string k = expr_key(b);
                                auto it = bucket.find(k);
                                if (it == bucket.end()) {
                                    order.push_back(k);
                                    bucket.emplace(k, std::make_pair(c, b));
                                } else {
                                    ExprPtr nc = combine_numeric_binary(BinaryOp::Add, it->second.first, c);
                                    if (nc) it->second.first = nc;
                                }
                            }
                        }
                        ExprPtr acc = nullptr;
                        auto push_term = [&](const ExprPtr& term) {
                            if (expr_is_zero(term)) return;
                            if (!acc) acc = term;
                            else acc = make_binary(BinaryOp::Add, acc, term);
                        };
                        for (const auto& k : order) {
                            const auto& [c, b] = bucket[k];
                            if (expr_is_zero(c)) continue;
                            if (expr_is_one(c)) push_term(b);
                            else if (expr_is_neg_one(c)) push_term(make_unary(UnaryOp::Neg, b));
                            else push_term(make_binary(BinaryOp::Mul, c, b));
                        }
                        if (!expr_is_zero(num_sum)) push_term(num_sum);
                        return acc ? acc : make_rat(0, 1);
                    }
                    return make_binary(BinaryOp::Add, l, r);
                }
                case BinaryOp::Sub:
                    if (expr_is_zero(r)) return l;
                    if (expr_is_zero(l)) return simplify_once(make_unary(UnaryOp::Neg, r), depth + 1);
                    if (expr_equal(l, r)) return make_rat(0, 1);
                    return simplify_once(
                        make_binary(BinaryOp::Add, l, make_unary(UnaryOp::Neg, r)), depth + 1);
                case BinaryOp::Mul:
                    if (expr_is_zero(l) || expr_is_zero(r)) return make_rat(0, 1);
                    if (expr_is_one(l)) return r;
                    if (expr_is_one(r)) return l;
                    if (expr_is_neg_one(l)) return simplify_once(make_unary(UnaryOp::Neg, r), depth + 1);
                    if (expr_is_neg_one(r)) return simplify_once(make_unary(UnaryOp::Neg, l), depth + 1);
                    if (expr_equal(l, r)) return make_binary(BinaryOp::Pow, l, make_rat(2, 1));
                    // Canonical numeric factor on the left
                    if (!expr_is_numeric(l) && expr_is_numeric(r)) {
                        return make_binary(BinaryOp::Mul, r, l);
                    }
                    // (c1 * x) * c2 -> (c1*c2) * x
                    if (expr_is_numeric(l) && r->kind == ExprNode::Kind::Binary &&
                        r->binary_op == BinaryOp::Mul && expr_is_numeric(r->args[0])) {
                        ExprPtr nc = combine_numeric_binary(BinaryOp::Mul, l, r->args[0]);
                        if (nc) return simplify_once(make_binary(BinaryOp::Mul, nc, r->args[1]), depth + 1);
                    }
                    // x^a * x^b -> x^(a+b)
                    {
                        ExprPtr lb = l, le = make_rat(1, 1);
                        ExprPtr rb = r, re = make_rat(1, 1);
                        if (l->kind == ExprNode::Kind::Binary && l->binary_op == BinaryOp::Pow) {
                            lb = l->args[0]; le = l->args[1];
                        }
                        if (r->kind == ExprNode::Kind::Binary && r->binary_op == BinaryOp::Pow) {
                            rb = r->args[0]; re = r->args[1];
                        }
                        if (expr_equal(lb, rb) && (lb != l || rb != r)) {
                            ExprPtr ne = simplify_once(make_binary(BinaryOp::Add, le, re), depth + 1);
                            return simplify_once(make_binary(BinaryOp::Pow, lb, ne), depth + 1);
                        }
                    }
                    return make_binary(BinaryOp::Mul, l, r);
                case BinaryOp::Div:
                    if (expr_is_zero(l) && !expr_is_zero(r)) return make_rat(0, 1);
                    if (expr_is_one(r)) return l;
                    if (expr_is_neg_one(r)) return simplify_once(make_unary(UnaryOp::Neg, l), depth + 1);
                    if (expr_equal(l, r) && !expr_is_zero(r)) return make_rat(1, 1);
                    return make_binary(BinaryOp::Div, l, r);
                case BinaryOp::Pow:
                    if (expr_is_zero(r)) return make_rat(1, 1);
                    if (expr_is_one(r)) return l;
                    if (expr_is_one(l)) return make_rat(1, 1);
                    if (expr_is_zero(l) && expr_is_numeric(r) && expr_numeric_val(r) > 0.0) {
                        return make_rat(0, 1);
                    }
                    if (l->kind == ExprNode::Kind::Binary && l->binary_op == BinaryOp::Pow) {
                        ExprPtr ne = simplify_once(make_binary(BinaryOp::Mul, l->args[1], r), depth + 1);
                        return simplify_once(make_binary(BinaryOp::Pow, l->args[0], ne), depth + 1);
                    }
                    return make_binary(BinaryOp::Pow, l, r);
            }
            break;
        }
        case ExprNode::Kind::Call: {
            std::vector<ExprPtr> na;
            na.reserve(e->args.size());
            for (const auto& a : e->args) na.push_back(simplify_once(a, depth + 1));
            return make_call(e->name, std::move(na));
        }
    }
    return e;
}

size_t count_nodes(const ExprPtr& e) noexcept {
    if (!e) return 0;
    size_t c = 1;
    for (const auto& a : e->args) c += count_nodes(a);
    return c;
}

ExprPtr expand_impl(const ExprPtr& e, int depth) {
    if (!e || depth > 64) return e;
    if (e->kind == ExprNode::Kind::Unary) {
        ExprPtr a = expand_impl(e->args[0], depth + 1);
        if (e->unary_op == UnaryOp::Neg && a->kind == ExprNode::Kind::Binary) {
            if (a->binary_op == BinaryOp::Add) {
                return make_binary(BinaryOp::Add,
                                   expand_impl(make_unary(UnaryOp::Neg, a->args[0]), depth + 1),
                                   expand_impl(make_unary(UnaryOp::Neg, a->args[1]), depth + 1));
            }
            if (a->binary_op == BinaryOp::Sub) {
                return make_binary(BinaryOp::Sub, a->args[1], a->args[0]);
            }
        }
        return make_unary(e->unary_op, a);
    }
    if (e->kind != ExprNode::Kind::Binary) return e;
    ExprPtr l = expand_impl(e->args[0], depth + 1);
    ExprPtr r = expand_impl(e->args[1], depth + 1);
    if (count_nodes(l) + count_nodes(r) > kMaxExpandNodes) {
        return make_binary(e->binary_op, l, r);
    }
    if (e->binary_op == BinaryOp::Mul) {
        if (l->kind == ExprNode::Kind::Binary && (l->binary_op == BinaryOp::Add || l->binary_op == BinaryOp::Sub)) {
            return make_binary(l->binary_op,
                               expand_impl(make_binary(BinaryOp::Mul, l->args[0], r), depth + 1),
                               expand_impl(make_binary(BinaryOp::Mul, l->args[1], r), depth + 1));
        }
        if (r->kind == ExprNode::Kind::Binary && (r->binary_op == BinaryOp::Add || r->binary_op == BinaryOp::Sub)) {
            return make_binary(r->binary_op,
                               expand_impl(make_binary(BinaryOp::Mul, l, r->args[0]), depth + 1),
                               expand_impl(make_binary(BinaryOp::Mul, l, r->args[1]), depth + 1));
        }
    }
    if (e->binary_op == BinaryOp::Pow && r->kind == ExprNode::Kind::Rat && r->rat_val.is_int() &&
        r->rat_val.num >= 2 && r->rat_val.num <= 12) {
        ExprPtr acc = l;
        for (int64_t i = 1; i < r->rat_val.num; ++i) {
            if (count_nodes(acc) > kMaxExpandNodes) break;
            acc = expand_impl(make_binary(BinaryOp::Mul, acc, l), depth + 1);
        }
        return acc;
    }
    return make_binary(e->binary_op, l, r);
}

} // namespace

ExprPtr simplify(const ExprPtr& expr) {
    if (!expr) return nullptr;
    ExprPtr cur = expr;
    for (int i = 0; i < 6; ++i) {
        ExprPtr nxt = simplify_once(cur, 0);
        if (expr_equal(cur, nxt)) return nxt;
        cur = nxt;
    }
    return cur;
}

ExprPtr expand(const ExprPtr& expr) {
    if (!expr) return nullptr;
    return simplify(expand_impl(simplify(expr), 0));
}

ExprPtr substitute(const ExprPtr& expr, std::string_view var, const ExprPtr& val_expr) {
    if (!expr) return nullptr;
    switch (expr->kind) {
        case ExprNode::Kind::Number:
        case ExprNode::Kind::Rat:
            return expr;
        case ExprNode::Kind::Symbol:
            return (expr->name == var) ? val_expr : expr;
        case ExprNode::Kind::Unary:
            return make_unary(expr->unary_op, substitute(expr->args[0], var, val_expr));
        case ExprNode::Kind::Binary:
            return make_binary(expr->binary_op,
                               substitute(expr->args[0], var, val_expr),
                               substitute(expr->args[1], var, val_expr));
        case ExprNode::Kind::Call: {
            std::vector<ExprPtr> na;
            na.reserve(expr->args.size());
            for (const auto& a : expr->args) na.push_back(substitute(a, var, val_expr));
            return make_call(expr->name, std::move(na));
        }
    }
    return expr;
}

double eval(const ExprPtr& expr,
            const std::unordered_map<std::string, double>& env,
            std::string* err) {
    if (!expr) {
        if (err) *err = "null expression";
        return std::numeric_limits<double>::quiet_NaN();
    }
    switch (expr->kind) {
        case ExprNode::Kind::Number: return expr->num_val;
        case ExprNode::Kind::Rat:    return expr->rat_val.to_double();
        case ExprNode::Kind::Symbol: {
            auto it = env.find(expr->name);
            if (it != env.end()) return it->second;
            double cval = 0.0;
            if (lookup_constant(expr->name, cval)) return cval;
            if (err) *err = "unbound symbol: " + expr->name;
            return std::numeric_limits<double>::quiet_NaN();
        }
        case ExprNode::Kind::Unary: {
            const double av = eval(expr->args[0], env, err);
            return apply_unary_double(expr->unary_op, av);
        }
        case ExprNode::Kind::Binary: {
            const double lv = eval(expr->args[0], env, err);
            const double rv = eval(expr->args[1], env, err);
            switch (expr->binary_op) {
                case BinaryOp::Add: return lv + rv;
                case BinaryOp::Sub: return lv - rv;
                case BinaryOp::Mul: return lv * rv;
                case BinaryOp::Div: return lv / rv;
                case BinaryOp::Pow: return std::pow(lv, rv);
            }
            break;
        }
        case ExprNode::Kind::Call: {
            if (expr->name == "min" && expr->args.size() == 2) {
                return std::min(eval(expr->args[0], env, err), eval(expr->args[1], env, err));
            }
            if (expr->name == "max" && expr->args.size() == 2) {
                return std::max(eval(expr->args[0], env, err), eval(expr->args[1], env, err));
            }
            if (expr->name == "pow" && expr->args.size() == 2) {
                return std::pow(eval(expr->args[0], env, err), eval(expr->args[1], env, err));
            }
            if (expr->name == "atan2" && expr->args.size() == 2) {
                return std::atan2(eval(expr->args[0], env, err), eval(expr->args[1], env, err));
            }
            if (expr->name == "hypot" && expr->args.size() == 2) {
                return std::hypot(eval(expr->args[0], env, err), eval(expr->args[1], env, err));
            }
            if (err) *err = "unknown function: " + expr->name;
            return std::numeric_limits<double>::quiet_NaN();
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

namespace {
std::string to_string_prec(const ExprPtr& e, int parent_prec, bool is_right_sub) {
    if (!e) return "";
    switch (e->kind) {
        case ExprNode::Kind::Number: return format_double(e->num_val);
        case ExprNode::Kind::Rat:    return e->rat_val.to_string();
        case ExprNode::Kind::Symbol: return e->name;
        case ExprNode::Kind::Unary:
            if (e->unary_op == UnaryOp::Neg) {
                const bool need_p = (e->args[0]->kind == ExprNode::Kind::Binary &&
                                     binary_prec(e->args[0]->binary_op) < 3);
                std::string inner = to_string_prec(e->args[0], 3, false);
                std::string res = need_p ? ("-(" + inner + ")") : ("-" + inner);
                if (parent_prec > 2) return "(" + res + ")";
                return res;
            }
            return std::string(unary_name(e->unary_op)) + "(" + to_string_prec(e->args[0], 0, false) + ")";
        case ExprNode::Kind::Binary: {
            const int prec = binary_prec(e->binary_op);
            const char* op_str = (e->binary_op == BinaryOp::Add) ? " + " :
                                 (e->binary_op == BinaryOp::Sub) ? " - " :
                                 (e->binary_op == BinaryOp::Mul) ? "*" :
                                 (e->binary_op == BinaryOp::Div) ? "/" : "^";
            const bool right_assoc = (e->binary_op == BinaryOp::Pow);
            std::string l = to_string_prec(e->args[0], right_assoc ? prec + 1 : prec, false);
            std::string r = to_string_prec(e->args[1], right_assoc ? prec : prec + (e->binary_op == BinaryOp::Sub || e->binary_op == BinaryOp::Div ? 1 : 0), true);
            std::string res = l + op_str + r;
            if (prec < parent_prec || (is_right_sub && prec == parent_prec)) {
                return "(" + res + ")";
            }
            return res;
        }
        case ExprNode::Kind::Call: {
            std::string s = e->name + "(";
            for (size_t i = 0; i < e->args.size(); ++i) {
                if (i > 0) s += ", ";
                s += to_string_prec(e->args[i], 0, false);
            }
            s += ")";
            return s;
        }
    }
    return "";
}

std::string to_latex_prec(const ExprPtr& e, int parent_prec) {
    if (!e) return "";
    switch (e->kind) {
        case ExprNode::Kind::Number: return format_double(e->num_val);
        case ExprNode::Kind::Rat:    return e->rat_val.to_latex();
        case ExprNode::Kind::Symbol:
            if (e->name == "pi" || e->name == "tau" || e->name == "phi") return "\\" + e->name;
            return e->name;
        case ExprNode::Kind::Unary:
            if (e->unary_op == UnaryOp::Neg) {
                return "-" + to_latex_prec(e->args[0], 3);
            }
            if (e->unary_op == UnaryOp::Sqrt) {
                return "\\sqrt{" + to_latex_prec(e->args[0], 0) + "}";
            }
            if (e->unary_op == UnaryOp::Abs) {
                return "\\left|" + to_latex_prec(e->args[0], 0) + "\\right|";
            }
            if (e->unary_op == UnaryOp::Exp) {
                return "e^{" + to_latex_prec(e->args[0], 0) + "}";
            }
            return std::string("\\") + unary_name(e->unary_op) + "\\left(" + to_latex_prec(e->args[0], 0) + "\\right)";
        case ExprNode::Kind::Binary: {
            if (e->binary_op == BinaryOp::Div) {
                return "\\frac{" + to_latex_prec(e->args[0], 0) + "}{" + to_latex_prec(e->args[1], 0) + "}";
            }
            if (e->binary_op == BinaryOp::Pow) {
                return to_latex_prec(e->args[0], 4) + "^{" + to_latex_prec(e->args[1], 0) + "}";
            }
            const int prec = binary_prec(e->binary_op);
            const char* op_str = (e->binary_op == BinaryOp::Add) ? " + " :
                                 (e->binary_op == BinaryOp::Sub) ? " - " : " \\cdot ";
            std::string res = to_latex_prec(e->args[0], prec) + op_str + to_latex_prec(e->args[1], prec);
            if (prec < parent_prec) return "\\left(" + res + "\\right)";
            return res;
        }
        case ExprNode::Kind::Call: {
            std::string s = "\\operatorname{" + e->name + "}\\left(";
            for (size_t i = 0; i < e->args.size(); ++i) {
                if (i > 0) s += ", ";
                s += to_latex_prec(e->args[i], 0);
            }
            s += "\\right)";
            return s;
        }
    }
    return "";
}
} // namespace

std::string to_string(const ExprPtr& expr) { return to_string_prec(expr, 0, false); }
std::string to_latex(const ExprPtr& expr) { return to_latex_prec(expr, 0); }

// ============================================================================
// Symbolic Differentiation
// ============================================================================
namespace {
ExprPtr diff_once(const ExprPtr& e, std::string_view var) {
    if (!e) return make_rat(0, 1);
    switch (e->kind) {
        case ExprNode::Kind::Number:
        case ExprNode::Kind::Rat:
            return make_rat(0, 1);
        case ExprNode::Kind::Symbol:
            return make_rat(e->name == var ? 1 : 0, 1);
        case ExprNode::Kind::Unary: {
            const ExprPtr& u = e->args[0];
            const ExprPtr du = diff_once(u, var);
            if (expr_is_zero(du)) return make_rat(0, 1);
            switch (e->unary_op) {
                case UnaryOp::Neg:   return make_unary(UnaryOp::Neg, du);
                case UnaryOp::Sin:   return make_binary(BinaryOp::Mul, make_unary(UnaryOp::Cos, u), du);
                case UnaryOp::Cos:   return make_binary(BinaryOp::Mul, make_unary(UnaryOp::Neg, make_unary(UnaryOp::Sin, u)), du);
                case UnaryOp::Tan:   return make_binary(BinaryOp::Div, du, make_binary(BinaryOp::Pow, make_unary(UnaryOp::Cos, u), make_rat(2, 1)));
                case UnaryOp::Asin:  return make_binary(BinaryOp::Div, du, make_unary(UnaryOp::Sqrt, make_binary(BinaryOp::Sub, make_rat(1, 1), make_binary(BinaryOp::Pow, u, make_rat(2, 1)))));
                case UnaryOp::Acos:  return make_unary(UnaryOp::Neg, make_binary(BinaryOp::Div, du, make_unary(UnaryOp::Sqrt, make_binary(BinaryOp::Sub, make_rat(1, 1), make_binary(BinaryOp::Pow, u, make_rat(2, 1))))));
                case UnaryOp::Atan:  return make_binary(BinaryOp::Div, du, make_binary(BinaryOp::Add, make_rat(1, 1), make_binary(BinaryOp::Pow, u, make_rat(2, 1))));
                case UnaryOp::Sinh:  return make_binary(BinaryOp::Mul, make_unary(UnaryOp::Cosh, u), du);
                case UnaryOp::Cosh:  return make_binary(BinaryOp::Mul, make_unary(UnaryOp::Sinh, u), du);
                case UnaryOp::Tanh:  return make_binary(BinaryOp::Div, du, make_binary(BinaryOp::Pow, make_unary(UnaryOp::Cosh, u), make_rat(2, 1)));
                case UnaryOp::Exp:   return make_binary(BinaryOp::Mul, e, du);
                case UnaryOp::Ln:    return make_binary(BinaryOp::Div, du, u);
                case UnaryOp::Log10: return make_binary(BinaryOp::Div, du, make_binary(BinaryOp::Mul, u, make_number(std::log(10.0))));
                case UnaryOp::Sqrt:  return make_binary(BinaryOp::Div, du, make_binary(BinaryOp::Mul, make_rat(2, 1), e));
                case UnaryOp::Abs:   return make_binary(BinaryOp::Mul, make_binary(BinaryOp::Div, u, make_unary(UnaryOp::Abs, u)), du);
                case UnaryOp::Floor:
                case UnaryOp::Ceil:  return make_rat(0, 1);
            }
            break;
        }
        case ExprNode::Kind::Binary: {
            const ExprPtr& u = e->args[0];
            const ExprPtr& v = e->args[1];
            const ExprPtr du = diff_once(u, var);
            const ExprPtr dv = diff_once(v, var);
            switch (e->binary_op) {
                case BinaryOp::Add: return make_binary(BinaryOp::Add, du, dv);
                case BinaryOp::Sub: return make_binary(BinaryOp::Sub, du, dv);
                case BinaryOp::Mul:
                    return make_binary(BinaryOp::Add,
                                       make_binary(BinaryOp::Mul, du, v),
                                       make_binary(BinaryOp::Mul, u, dv));
                case BinaryOp::Div:
                    return make_binary(BinaryOp::Div,
                                       make_binary(BinaryOp::Sub,
                                                   make_binary(BinaryOp::Mul, du, v),
                                                   make_binary(BinaryOp::Mul, u, dv)),
                                       make_binary(BinaryOp::Pow, v, make_rat(2, 1)));
                case BinaryOp::Pow: {
                    const bool u_const = !contains_symbol(u, var);
                    const bool v_const = !contains_symbol(v, var);
                    if (u_const && v_const) return make_rat(0, 1);
                    if (v_const) {
                        return make_binary(BinaryOp::Mul,
                                           make_binary(BinaryOp::Mul, v, make_binary(BinaryOp::Pow, u, make_binary(BinaryOp::Sub, v, make_rat(1, 1)))),
                                           du);
                    }
                    if (u_const) {
                        return make_binary(BinaryOp::Mul,
                                           make_binary(BinaryOp::Mul, e, make_unary(UnaryOp::Ln, u)),
                                           dv);
                    }
                    return make_binary(BinaryOp::Mul, e,
                                       make_binary(BinaryOp::Add,
                                                   make_binary(BinaryOp::Mul, dv, make_unary(UnaryOp::Ln, u)),
                                                   make_binary(BinaryOp::Div, make_binary(BinaryOp::Mul, v, du), u)));
                }
            }
            break;
        }
        case ExprNode::Kind::Call:
            return make_rat(0, 1);
    }
    return make_rat(0, 1);
}
} // namespace

ExprPtr differentiate(const ExprPtr& expr, std::string_view var, int order) {
    if (!expr || order <= 0) return expr;
    ExprPtr cur = expr;
    for (int i = 0; i < order; ++i) {
        cur = simplify(diff_once(cur, var));
    }
    return cur;
}

// ============================================================================
// Forward-Mode Dual & Reverse-Mode AutodiffTape
// ============================================================================
Dual sin(const Dual& x) noexcept { return {std::sin(x.val), std::cos(x.val) * x.deriv}; }
Dual cos(const Dual& x) noexcept { return {std::cos(x.val), -std::sin(x.val) * x.deriv}; }
Dual tan(const Dual& x) noexcept {
    const double c = std::cos(x.val);
    return {std::tan(x.val), x.deriv / (c * c)};
}
Dual asin(const Dual& x) noexcept {
    return {std::asin(x.val), x.deriv / std::sqrt(std::max(1e-30, 1.0 - x.val * x.val))};
}
Dual acos(const Dual& x) noexcept {
    return {std::acos(x.val), -x.deriv / std::sqrt(std::max(1e-30, 1.0 - x.val * x.val))};
}
Dual atan(const Dual& x) noexcept { return {std::atan(x.val), x.deriv / (1.0 + x.val * x.val)}; }
Dual sinh(const Dual& x) noexcept { return {std::sinh(x.val), std::cosh(x.val) * x.deriv}; }
Dual cosh(const Dual& x) noexcept { return {std::cosh(x.val), std::sinh(x.val) * x.deriv}; }
Dual tanh(const Dual& x) noexcept {
    const double t = std::tanh(x.val);
    return {t, (1.0 - t * t) * x.deriv};
}
Dual exp(const Dual& x) noexcept {
    const double e = std::exp(x.val);
    return {e, e * x.deriv};
}
Dual ln(const Dual& x) noexcept { return {std::log(x.val), x.deriv / x.val}; }
Dual log10(const Dual& x) noexcept { return {std::log10(x.val), x.deriv / (x.val * std::log(10.0))}; }
Dual sqrt(const Dual& x) noexcept {
    const double s = std::sqrt(x.val);
    return {s, s > 0.0 ? x.deriv / (2.0 * s) : 0.0};
}
Dual abs(const Dual& x) noexcept {
    const double sgn = (x.val > 0.0) ? 1.0 : (x.val < 0.0 ? -1.0 : 0.0);
    return {std::abs(x.val), sgn * x.deriv};
}
Dual pow(const Dual& a, const Dual& b) noexcept {
    const double val = std::pow(a.val, b.val);
    if (b.deriv == 0.0) {
        return {val, b.val == 0.0 ? 0.0 : b.val * std::pow(a.val, b.val - 1.0) * a.deriv};
    }
    const double da = (b.val == 0.0) ? 0.0 : b.val * std::pow(a.val, b.val - 1.0);
    const double db = (a.val > 0.0) ? val * std::log(a.val) : 0.0;
    return {val, da * a.deriv + db * b.deriv};
}
Dual pow(const Dual& a, double b) noexcept {
    return {std::pow(a.val, b), b == 0.0 ? 0.0 : b * std::pow(a.val, b - 1.0) * a.deriv};
}

Dual eval_dual(const ExprPtr& expr,
               const std::unordered_map<std::string, Dual>& env,
               std::string* err) {
    if (!expr) {
        if (err) *err = "null expression";
        return {};
    }
    switch (expr->kind) {
        case ExprNode::Kind::Number: return Dual(expr->num_val, 0.0);
        case ExprNode::Kind::Rat:    return Dual(expr->rat_val.to_double(), 0.0);
        case ExprNode::Kind::Symbol: {
            auto it = env.find(expr->name);
            if (it != env.end()) return it->second;
            double cval = 0.0;
            if (lookup_constant(expr->name, cval)) return Dual(cval, 0.0);
            if (err) *err = "unbound symbol: " + expr->name;
            return Dual(std::numeric_limits<double>::quiet_NaN(), 0.0);
        }
        case ExprNode::Kind::Unary: {
            const Dual a = eval_dual(expr->args[0], env, err);
            switch (expr->unary_op) {
                case UnaryOp::Neg:   return -a;
                case UnaryOp::Sin:   return sin(a);
                case UnaryOp::Cos:   return cos(a);
                case UnaryOp::Tan:   return tan(a);
                case UnaryOp::Asin:  return asin(a);
                case UnaryOp::Acos:  return acos(a);
                case UnaryOp::Atan:  return atan(a);
                case UnaryOp::Sinh:  return sinh(a);
                case UnaryOp::Cosh:  return cosh(a);
                case UnaryOp::Tanh:  return tanh(a);
                case UnaryOp::Exp:   return exp(a);
                case UnaryOp::Ln:    return ln(a);
                case UnaryOp::Log10: return log10(a);
                case UnaryOp::Sqrt:  return sqrt(a);
                case UnaryOp::Abs:   return abs(a);
                case UnaryOp::Floor: return Dual(std::floor(a.val), 0.0);
                case UnaryOp::Ceil:  return Dual(std::ceil(a.val), 0.0);
            }
            break;
        }
        case ExprNode::Kind::Binary: {
            const Dual l = eval_dual(expr->args[0], env, err);
            const Dual r = eval_dual(expr->args[1], env, err);
            switch (expr->binary_op) {
                case BinaryOp::Add: return l + r;
                case BinaryOp::Sub: return l - r;
                case BinaryOp::Mul: return l * r;
                case BinaryOp::Div: return l / r;
                case BinaryOp::Pow: return pow(l, r);
            }
            break;
        }
        case ExprNode::Kind::Call:
            if (err) *err = "unsupported call in eval_dual: " + expr->name;
            break;
    }
    return {};
}

int AutodiffTape::push(TapeOp op, int a, int b, double val) {
    Node n;
    n.op = op;
    n.a = a;
    n.b = b;
    n.val = val;
    n.grad = 0.0;
    nodes_.push_back(n);
    return static_cast<int>(nodes_.size()) - 1;
}

int AutodiffTape::var(double val)      { return push(TapeOp::Var, -1, -1, val); }
int AutodiffTape::constant(double val) { return push(TapeOp::Const, -1, -1, val); }
int AutodiffTape::neg(int a)           { return push(TapeOp::Neg, a, -1, -nodes_[a].val); }
int AutodiffTape::add(int a, int b)    { return push(TapeOp::Add, a, b, nodes_[a].val + nodes_[b].val); }
int AutodiffTape::sub(int a, int b)    { return push(TapeOp::Sub, a, b, nodes_[a].val - nodes_[b].val); }
int AutodiffTape::mul(int a, int b)    { return push(TapeOp::Mul, a, b, nodes_[a].val * nodes_[b].val); }
int AutodiffTape::div(int a, int b)    { return push(TapeOp::Div, a, b, nodes_[a].val / nodes_[b].val); }
int AutodiffTape::pow(int a, int b)    { return push(TapeOp::Pow, a, b, std::pow(nodes_[a].val, nodes_[b].val)); }
int AutodiffTape::sin(int a)           { return push(TapeOp::Sin, a, -1, std::sin(nodes_[a].val)); }
int AutodiffTape::cos(int a)           { return push(TapeOp::Cos, a, -1, std::cos(nodes_[a].val)); }
int AutodiffTape::tan(int a)           { return push(TapeOp::Tan, a, -1, std::tan(nodes_[a].val)); }
int AutodiffTape::asin(int a)          { return push(TapeOp::Asin, a, -1, std::asin(nodes_[a].val)); }
int AutodiffTape::acos(int a)          { return push(TapeOp::Acos, a, -1, std::acos(nodes_[a].val)); }
int AutodiffTape::atan(int a)          { return push(TapeOp::Atan, a, -1, std::atan(nodes_[a].val)); }
int AutodiffTape::sinh(int a)          { return push(TapeOp::Sinh, a, -1, std::sinh(nodes_[a].val)); }
int AutodiffTape::cosh(int a)          { return push(TapeOp::Cosh, a, -1, std::cosh(nodes_[a].val)); }
int AutodiffTape::tanh(int a)          { return push(TapeOp::Tanh, a, -1, std::tanh(nodes_[a].val)); }
int AutodiffTape::exp(int a)           { return push(TapeOp::Exp, a, -1, std::exp(nodes_[a].val)); }
int AutodiffTape::ln(int a)            { return push(TapeOp::Ln, a, -1, std::log(nodes_[a].val)); }
int AutodiffTape::log10(int a)         { return push(TapeOp::Log10, a, -1, std::log10(nodes_[a].val)); }
int AutodiffTape::sqrt(int a)          { return push(TapeOp::Sqrt, a, -1, std::sqrt(nodes_[a].val)); }
int AutodiffTape::abs(int a)           { return push(TapeOp::Abs, a, -1, std::abs(nodes_[a].val)); }

int AutodiffTape::build(const ExprPtr& expr,
                        const std::unordered_map<std::string, int>& var_nodes,
                        std::string* err) {
    if (!expr) {
        if (err) *err = "null expression";
        return -1;
    }
    switch (expr->kind) {
        case ExprNode::Kind::Number: return constant(expr->num_val);
        case ExprNode::Kind::Rat:    return constant(expr->rat_val.to_double());
        case ExprNode::Kind::Symbol: {
            auto it = var_nodes.find(expr->name);
            if (it != var_nodes.end()) return it->second;
            double cval = 0.0;
            if (lookup_constant(expr->name, cval)) return constant(cval);
            if (err) *err = "unbound symbol in tape: " + expr->name;
            return -1;
        }
        case ExprNode::Kind::Unary: {
            const int a = build(expr->args[0], var_nodes, err);
            if (a < 0) return -1;
            switch (expr->unary_op) {
                case UnaryOp::Neg:   return neg(a);
                case UnaryOp::Sin:   return sin(a);
                case UnaryOp::Cos:   return cos(a);
                case UnaryOp::Tan:   return tan(a);
                case UnaryOp::Asin:  return asin(a);
                case UnaryOp::Acos:  return acos(a);
                case UnaryOp::Atan:  return atan(a);
                case UnaryOp::Sinh:  return sinh(a);
                case UnaryOp::Cosh:  return cosh(a);
                case UnaryOp::Tanh:  return tanh(a);
                case UnaryOp::Exp:   return exp(a);
                case UnaryOp::Ln:    return ln(a);
                case UnaryOp::Log10: return log10(a);
                case UnaryOp::Sqrt:  return sqrt(a);
                case UnaryOp::Abs:   return abs(a);
                case UnaryOp::Floor: return constant(std::floor(nodes_[a].val));
                case UnaryOp::Ceil:  return constant(std::ceil(nodes_[a].val));
            }
            break;
        }
        case ExprNode::Kind::Binary: {
            const int a = build(expr->args[0], var_nodes, err);
            const int b = build(expr->args[1], var_nodes, err);
            if (a < 0 || b < 0) return -1;
            switch (expr->binary_op) {
                case BinaryOp::Add: return add(a, b);
                case BinaryOp::Sub: return sub(a, b);
                case BinaryOp::Mul: return mul(a, b);
                case BinaryOp::Div: return div(a, b);
                case BinaryOp::Pow: return pow(a, b);
            }
            break;
        }
        case ExprNode::Kind::Call:
            if (err) *err = "unsupported call in tape: " + expr->name;
            return -1;
    }
    return -1;
}

void AutodiffTape::backward(int out_node) {
    if (out_node < 0 || static_cast<size_t>(out_node) >= nodes_.size()) return;
    for (auto& n : nodes_) n.grad = 0.0;
    nodes_[out_node].grad = 1.0;

    for (int i = out_node; i >= 0; --i) {
        const Node n = nodes_[i];
        if (n.grad == 0.0) continue;
        switch (n.op) {
            case TapeOp::Const:
            case TapeOp::Var:   break;
            case TapeOp::Neg:   nodes_[n.a].grad -= n.grad; break;
            case TapeOp::Add:
                nodes_[n.a].grad += n.grad;
                nodes_[n.b].grad += n.grad;
                break;
            case TapeOp::Sub:
                nodes_[n.a].grad += n.grad;
                nodes_[n.b].grad -= n.grad;
                break;
            case TapeOp::Mul: {
                const double av = nodes_[n.a].val;
                const double bv = nodes_[n.b].val;
                nodes_[n.a].grad += n.grad * bv;
                nodes_[n.b].grad += n.grad * av;
                break;
            }
            case TapeOp::Div: {
                const double av = nodes_[n.a].val;
                const double bv = nodes_[n.b].val;
                const double inv = 1.0 / bv;
                nodes_[n.a].grad += n.grad * inv;
                nodes_[n.b].grad -= n.grad * av * inv * inv;
                break;
            }
            case TapeOp::Pow: {
                const double av = nodes_[n.a].val;
                const double bv = nodes_[n.b].val;
                const double da = (bv == 0.0) ? 0.0 : bv * std::pow(av, bv - 1.0);
                nodes_[n.a].grad += n.grad * da;
                if (nodes_[n.b].op != TapeOp::Const && av > 0.0) {
                    nodes_[n.b].grad += n.grad * n.val * std::log(av);
                }
                break;
            }
            case TapeOp::Sin:   nodes_[n.a].grad += n.grad * std::cos(nodes_[n.a].val); break;
            case TapeOp::Cos:   nodes_[n.a].grad -= n.grad * std::sin(nodes_[n.a].val); break;
            case TapeOp::Tan: {
                const double c = std::cos(nodes_[n.a].val);
                nodes_[n.a].grad += n.grad / (c * c);
                break;
            }
            case TapeOp::Asin:
                nodes_[n.a].grad += n.grad / std::sqrt(std::max(1e-30, 1.0 - nodes_[n.a].val * nodes_[n.a].val));
                break;
            case TapeOp::Acos:
                nodes_[n.a].grad -= n.grad / std::sqrt(std::max(1e-30, 1.0 - nodes_[n.a].val * nodes_[n.a].val));
                break;
            case TapeOp::Atan:
                nodes_[n.a].grad += n.grad / (1.0 + nodes_[n.a].val * nodes_[n.a].val);
                break;
            case TapeOp::Sinh:  nodes_[n.a].grad += n.grad * std::cosh(nodes_[n.a].val); break;
            case TapeOp::Cosh:  nodes_[n.a].grad += n.grad * std::sinh(nodes_[n.a].val); break;
            case TapeOp::Tanh:  nodes_[n.a].grad += n.grad * (1.0 - n.val * n.val); break;
            case TapeOp::Exp:   nodes_[n.a].grad += n.grad * n.val; break;
            case TapeOp::Ln:    nodes_[n.a].grad += n.grad / nodes_[n.a].val; break;
            case TapeOp::Log10: nodes_[n.a].grad += n.grad / (nodes_[n.a].val * std::log(10.0)); break;
            case TapeOp::Sqrt:
                if (n.val > 0.0) nodes_[n.a].grad += n.grad / (2.0 * n.val);
                break;
            case TapeOp::Abs: {
                const double av = nodes_[n.a].val;
                if (av > 0.0) nodes_[n.a].grad += n.grad;
                else if (av < 0.0) nodes_[n.a].grad -= n.grad;
                break;
            }
        }
    }
}

double AutodiffTape::value(int node) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return std::numeric_limits<double>::quiet_NaN();
    return nodes_[node].val;
}

double AutodiffTape::grad(int node) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return std::numeric_limits<double>::quiet_NaN();
    return nodes_[node].grad;
}

// ============================================================================
// Equations & Root Finding
// ============================================================================
PolyRootsResult solve_linear_quadratic(double a, double b, double c) {
    PolyRootsResult res;
    if (std::abs(a) <= 1e-15) {
        if (std::abs(b) <= 1e-15) {
            res.converged = (std::abs(c) <= 1e-15);
            res.note = res.converged ? "identity (0=0)" : "inconsistent (nonzero constant=0)";
            return res;
        }
        const double r = -c / b;
        res.roots.emplace_back(r, 0.0);
        res.real_roots.push_back(r);
        res.max_residual = std::abs(b * r + c);
        res.converged = true;
        res.note = "linear";
        return res;
    }
    const double disc = b * b - 4.0 * a * c;
    if (disc >= 0.0) {
        const double sd = std::sqrt(disc);
        const double q = -0.5 * (b + (b >= 0.0 ? sd : -sd));
        double r1 = 0.0, r2 = 0.0;
        if (std::abs(q) > 1e-15) {
            r1 = q / a;
            r2 = c / q;
        } else {
            r1 = (-b + sd) / (2.0 * a);
            r2 = (-b - sd) / (2.0 * a);
        }
        if (r1 > r2) std::swap(r1, r2);
        res.roots.emplace_back(r1, 0.0);
        res.roots.emplace_back(r2, 0.0);
        res.real_roots = {r1, r2};
        res.max_residual = std::max(std::abs(a * r1 * r1 + b * r1 + c),
                                    std::abs(a * r2 * r2 + b * r2 + c));
        res.converged = true;
        res.note = (disc == 0.0) ? "double real root" : "two real roots";
    } else {
        const double re = -b / (2.0 * a);
        const double im = std::sqrt(-disc) / (2.0 * std::abs(a));
        const std::complex<double> z1(re, -im), z2(re, im);
        res.roots = {z1, z2};
        res.max_residual = std::max(std::abs(a * z1 * z1 + b * z1 + c),
                                    std::abs(a * z2 * z2 + b * z2 + c));
        res.converged = true;
        res.note = "complex conjugate roots";
    }
    return res;
}

PolyRootsResult solve_polynomial_roots(const std::vector<double>& coeffs, double tol, int max_iter) {
    PolyRootsResult res;
    size_t start = 0;
    while (start < coeffs.size() && std::abs(coeffs[start]) <= 1e-15) ++start;
    if (coeffs.size() - start <= 1) {
        res.note = "constant polynomial";
        res.converged = (coeffs.size() - start == 0 || std::abs(coeffs[start]) <= 1e-15);
        return res;
    }
    const size_t deg = coeffs.size() - start - 1;
    if (deg == 1) return solve_linear_quadratic(0.0, coeffs[start], coeffs[start + 1]);
    if (deg == 2) return solve_linear_quadratic(coeffs[start], coeffs[start + 1], coeffs[start + 2]);

    std::vector<double> a(deg + 1);
    const double lead = coeffs[start];
    for (size_t i = 0; i <= deg; ++i) a[i] = coeffs[start + i] / lead;

    auto eval_poly = [&](std::complex<double> z) {
        std::complex<double> v = a[0];
        for (size_t i = 1; i <= deg; ++i) v = v * z + a[i];
        return v;
    };
    auto eval_deriv = [&](std::complex<double> z) {
        std::complex<double> v = a[0] * static_cast<double>(deg);
        for (size_t i = 1; i < deg; ++i) v = v * z + a[i] * static_cast<double>(deg - i);
        return v;
    };

    // Cauchy root radius bound
    double radius = 1.0;
    for (size_t i = 1; i <= deg; ++i) radius = std::max(radius, 1.0 + std::abs(a[i]));
    radius = std::min(radius, 100.0);

    std::vector<std::complex<double>> roots(deg);
    const double angle_offset = 0.1234567;
    for (size_t k = 0; k < deg; ++k) {
        const double ang = angle_offset + kTau * static_cast<double>(k) / static_cast<double>(deg);
        roots[k] = std::polar(radius, ang);
    }

    res.converged = false;
    for (int it = 0; it < max_iter; ++it) {
        double max_step = 0.0;
        for (size_t i = 0; i < deg; ++i) {
            std::complex<double> denom(1.0, 0.0);
            for (size_t j = 0; j < deg; ++j) {
                if (i == j) continue;
                std::complex<double> diff = roots[i] - roots[j];
                if (std::abs(diff) < 1e-18) diff = std::complex<double>(1e-12, 1e-12);
                denom *= diff;
            }
            const std::complex<double> delta = eval_poly(roots[i]) / denom;
            roots[i] -= delta;
            max_step = std::max(max_step, std::abs(delta));
        }
        if (max_step < tol) {
            res.converged = true;
            break;
        }
    }

    // Newton polish each root
    double max_res = 0.0;
    for (auto& z : roots) {
        for (int p = 0; p < 10; ++p) {
            const auto fv = eval_poly(z);
            const auto dfv = eval_deriv(z);
            if (std::abs(dfv) < 1e-16) break;
            const auto step = fv / dfv;
            z -= step;
            if (std::abs(step) < 1e-15) break;
        }
        max_res = std::max(max_res, std::abs(eval_poly(z)) * std::abs(lead));
        if (std::abs(z.imag()) <= 1e-7 * std::max(1.0, std::abs(z.real()))) {
            z = std::complex<double>(z.real(), 0.0);
            res.real_roots.push_back(z.real());
        }
    }
    std::sort(res.real_roots.begin(), res.real_roots.end());
    res.roots = std::move(roots);
    res.max_residual = max_res;
    if (!res.converged && max_res < tol * 100.0) res.converged = true;
    res.note = "durand-kerner+newton";
    return res;
}

RootResult find_root_brent(const std::function<double(double)>& fn,
                           double a, double b, double tol, int max_iter) {
    RootResult res;
    double fa = fn(a);
    double fb = fn(b);
    if (!std::isfinite(fa) || !std::isfinite(fb)) {
        res.note = "non-finite endpoint";
        return res;
    }
    if (std::abs(fa) <= tol) {
        res.converged = true; res.root = a; res.residual = std::abs(fa); return res;
    }
    if (std::abs(fb) <= tol) {
        res.converged = true; res.root = b; res.residual = std::abs(fb); return res;
    }
    if (fa * fb > 0.0) {
        res.note = "interval does not bracket a root";
        return res;
    }
    if (std::abs(fa) < std::abs(fb)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }
    double c = a, fc = fa, d = 0.0;
    bool mflag = true;
    for (int it = 1; it <= max_iter; ++it) {
        res.iterations = it;
        double s = 0.0;
        if (fa != fc && fb != fc) {
            s = (a * fb * fc) / ((fa - fb) * (fa - fc)) +
                (b * fa * fc) / ((fb - fa) * (fb - fc)) +
                (c * fa * fb) / ((fc - fa) * (fc - fb));
        } else {
            s = b - fb * (b - a) / (fb - fa);
        }
        const double cond1 = !((s > (3.0 * a + b) / 4.0 && s < b) ||
                               (s < (3.0 * a + b) / 4.0 && s > b));
        const double cond2 = mflag && (std::abs(s - b) >= std::abs(b - c) / 2.0);
        const double cond3 = !mflag && (std::abs(s - b) >= std::abs(c - d) / 2.0);
        const double cond4 = mflag && (std::abs(b - c) < tol);
        const double cond5 = !mflag && (std::abs(c - d) < tol);
        if (cond1 || cond2 || cond3 || cond4 || cond5) {
            s = 0.5 * (a + b);
            mflag = true;
        } else {
            mflag = false;
        }
        const double fs = fn(s);
        d = c; c = b; fc = fb;
        if (fa * fs < 0.0) { b = s; fb = fs; }
        else { a = s; fa = fs; }
        if (std::abs(fa) < std::abs(fb)) {
            std::swap(a, b);
            std::swap(fa, fb);
        }
        if (std::abs(fb) <= tol || std::abs(b - a) <= tol * std::max(1.0, std::abs(b))) {
            res.converged = true;
            res.root = b;
            res.residual = std::abs(fb);
            return res;
        }
    }
    res.root = b;
    res.residual = std::abs(fb);
    res.note = "max iterations reached";
    return res;
}

RootResult find_root_newton(const ExprPtr& expr, std::string_view var,
                            double x0, double tol, int max_iter) {
    RootResult res;
    if (!expr) { res.note = "null expression"; return res; }
    ExprPtr dexpr = differentiate(expr, var, 1);
    double x = x0;
    const std::string vname(var);
    for (int it = 1; it <= max_iter; ++it) {
        res.iterations = it;
        std::unordered_map<std::string, double> env{{vname, x}};
        const double fx = eval(expr, env);
        if (!std::isfinite(fx)) { res.note = "non-finite f(x)"; return res; }
        if (std::abs(fx) <= tol) {
            res.converged = true; res.root = x; res.residual = std::abs(fx); return res;
        }
        const double dfx = eval(dexpr, env);
        if (!std::isfinite(dfx) || std::abs(dfx) < 1e-16) {
            res.note = "zero or non-finite derivative";
            res.root = x;
            res.residual = std::abs(fx);
            return res;
        }
        const double step = fx / dfx;
        x -= step;
        if (std::abs(step) <= tol * std::max(1.0, std::abs(x))) {
            env[vname] = x;
            const double fx2 = eval(expr, env);
            res.converged = std::abs(fx2) <= std::max(tol * 100.0, 1e-9);
            res.root = x;
            res.residual = std::abs(fx2);
            return res;
        }
    }
    res.root = x;
    res.residual = std::abs(eval(expr, {{vname, x}}));
    res.note = "max iterations reached";
    return res;
}

// ============================================================================
// Matrix & Linear Algebra
// ============================================================================
Matrix Matrix::identity(size_t n) {
    Matrix I(n, n, 0.0);
    for (size_t i = 0; i < n; ++i) I(i, i) = 1.0;
    return I;
}

double Matrix::frobenius_norm() const noexcept {
    double s = 0.0;
    for (double v : data) s += v * v;
    return std::sqrt(s);
}

Matrix transpose(const Matrix& A) {
    Matrix T(A.cols, A.rows);
    for (size_t r = 0; r < A.rows; ++r)
        for (size_t c = 0; c < A.cols; ++c)
            T(c, r) = A(r, c);
    return T;
}

Matrix matmul(const Matrix& A, const Matrix& B) {
    if (A.cols != B.rows) throw std::invalid_argument("matmul dimension mismatch");
    Matrix C(A.rows, B.cols, 0.0);
    for (size_t i = 0; i < A.rows; ++i) {
        for (size_t k = 0; k < A.cols; ++k) {
            const double aik = A(i, k);
            for (size_t j = 0; j < B.cols; ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}

std::vector<double> matvec(const Matrix& A, const std::vector<double>& x) {
    if (A.cols != x.size()) throw std::invalid_argument("matvec dimension mismatch");
    std::vector<double> y(A.rows, 0.0);
    for (size_t r = 0; r < A.rows; ++r) {
        double s = 0.0;
        for (size_t c = 0; c < A.cols; ++c) s += A(r, c) * x[c];
        y[r] = s;
    }
    return y;
}

namespace {
bool lu_factor(const Matrix& A, Matrix& lu, std::vector<size_t>& perm, int& sign) {
    if (!A.is_square()) return false;
    const size_t n = A.rows;
    lu = A;
    perm.resize(n);
    std::iota(perm.begin(), perm.end(), 0);
    sign = 1;
    for (size_t k = 0; k < n; ++k) {
        size_t piv = k;
        double max_v = std::abs(lu(k, k));
        for (size_t i = k + 1; i < n; ++i) {
            const double v = std::abs(lu(i, k));
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v < 1e-15) return false;
        if (piv != k) {
            std::swap(perm[piv], perm[k]);
            for (size_t j = 0; j < n; ++j) std::swap(lu(piv, j), lu(k, j));
            sign = -sign;
        }
        const double diag = lu(k, k);
        for (size_t i = k + 1; i < n; ++i) {
            const double factor = lu(i, k) / diag;
            lu(i, k) = factor;
            for (size_t j = k + 1; j < n; ++j) lu(i, j) -= factor * lu(k, j);
        }
    }
    return true;
}

std::vector<double> lu_backsolve(const Matrix& lu, const std::vector<size_t>& perm,
                                 const std::vector<double>& b) {
    const size_t n = lu.rows;
    std::vector<double> y(n, 0.0), x(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = b[perm[i]];
        for (size_t j = 0; j < i; ++j) s -= lu(i, j) * y[j];
        y[i] = s;
    }
    for (size_t ii = n; ii-- > 0;) {
        double s = y[ii];
        for (size_t j = ii + 1; j < n; ++j) s -= lu(ii, j) * x[j];
        x[ii] = s / lu(ii, ii);
    }
    return x;
}
} // namespace

LinearSolveResult solve_lu(const Matrix& A, const std::vector<double>& b) {
    LinearSolveResult res;
    if (!A.is_square() || b.size() != A.rows) {
        res.note = "dimension mismatch";
        return res;
    }
    Matrix lu;
    std::vector<size_t> perm;
    int sign = 1;
    if (!lu_factor(A, lu, perm, sign)) {
        res.note = "singular matrix";
        return res;
    }
    res.x = lu_backsolve(lu, perm, b);
    double max_res = 0.0;
    const auto ax = matvec(A, res.x);
    for (size_t i = 0; i < b.size(); ++i) max_res = std::max(max_res, std::abs(ax[i] - b[i]));
    res.residual = max_res;
    res.ok = true;
    return res;
}

bool determinant(const Matrix& A, double& out_det) {
    if (!A.is_square()) return false;
    Matrix lu;
    std::vector<size_t> perm;
    int sign = 1;
    if (!lu_factor(A, lu, perm, sign)) {
        out_det = 0.0;
        return true;
    }
    double det = static_cast<double>(sign);
    for (size_t i = 0; i < A.rows; ++i) det *= lu(i, i);
    out_det = det;
    return true;
}

MatrixResult inverse(const Matrix& A) {
    MatrixResult res;
    if (!A.is_square()) { res.note = "matrix must be square"; return res; }
    Matrix lu;
    std::vector<size_t> perm;
    int sign = 1;
    if (!lu_factor(A, lu, perm, sign)) { res.note = "singular matrix"; return res; }
    const size_t n = A.rows;
    res.matrix = Matrix::zeros(n, n);
    std::vector<double> e(n, 0.0);
    for (size_t col = 0; col < n; ++col) {
        e[col] = 1.0;
        auto x = lu_backsolve(lu, perm, e);
        for (size_t r = 0; r < n; ++r) res.matrix(r, col) = x[r];
        e[col] = 0.0;
    }
    res.ok = true;
    return res;
}

QrResult qr_decompose(const Matrix& A) {
    QrResult res;
    if (A.empty()) return res;
    const size_t m = A.rows;
    const size_t n = A.cols;
    Matrix Q = Matrix::identity(m);
    Matrix R = A;
    const size_t kmax = std::min(m, n);
    for (size_t k = 0; k < kmax; ++k) {
        double norm_x = 0.0;
        for (size_t i = k; i < m; ++i) norm_x += R(i, k) * R(i, k);
        norm_x = std::sqrt(norm_x);
        if (norm_x < 1e-15) continue;
        std::vector<double> v(m - k, 0.0);
        for (size_t i = k; i < m; ++i) v[i - k] = R(i, k);
        v[0] += (R(k, k) >= 0.0 ? norm_x : -norm_x);
        double vnorm2 = 0.0;
        for (double val : v) vnorm2 += val * val;
        if (vnorm2 < 1e-30) continue;
        const double beta = 2.0 / vnorm2;
        // R = H * R
        for (size_t j = k; j < n; ++j) {
            double dot = 0.0;
            for (size_t i = k; i < m; ++i) dot += v[i - k] * R(i, j);
            for (size_t i = k; i < m; ++i) R(i, j) -= beta * v[i - k] * dot;
        }
        // Q = Q * H
        for (size_t i = 0; i < m; ++i) {
            double dot = 0.0;
            for (size_t j = k; j < m; ++j) dot += Q(i, j) * v[j - k];
            for (size_t j = k; j < m; ++j) Q(i, j) -= beta * dot * v[j - k];
        }
    }
    const Matrix QtQ = matmul(transpose(Q), Q);
    double orth_err = 0.0;
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < m; ++j)
            orth_err = std::max(orth_err, std::abs(QtQ(i, j) - (i == j ? 1.0 : 0.0)));
    const Matrix QR = matmul(Q, R);
    double rec_err = 0.0;
    for (size_t i = 0; i < A.data.size(); ++i) rec_err = std::max(rec_err, std::abs(QR.data[i] - A.data[i]));
    res.Q = std::move(Q);
    res.R = std::move(R);
    res.orthogonality_error = orth_err;
    res.reconstruction_error = rec_err;
    res.ok = true;
    return res;
}

LinearSolveResult least_squares(const Matrix& A, const std::vector<double>& b) {
    LinearSolveResult res;
    if (A.empty() || A.rows != b.size() || A.rows < A.cols) {
        res.note = "invalid dimensions for least squares";
        return res;
    }
    const QrResult qr = qr_decompose(A);
    if (!qr.ok) { res.note = "QR decomposition failed"; return res; }
    const size_t m = A.rows, n = A.cols;
    std::vector<double> qtb(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < m; ++j) s += qr.Q(j, i) * b[j];
        qtb[i] = s;
    }
    res.x.assign(n, 0.0);
    for (size_t ii = n; ii-- > 0;) {
        if (std::abs(qr.R(ii, ii)) < 1e-15) {
            res.note = "rank-deficient matrix";
            return res;
        }
        double s = qtb[ii];
        for (size_t j = ii + 1; j < n; ++j) s -= qr.R(ii, j) * res.x[j];
        res.x[ii] = s / qr.R(ii, ii);
    }
    const auto ax = matvec(A, res.x);
    double sse = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const double d = ax[i] - b[i];
        sse += d * d;
    }
    res.residual = std::sqrt(sse);
    res.ok = true;
    return res;
}

EigenResult jacobi_eigen_symmetric(const Matrix& A, double tol, int max_sweeps) {
    EigenResult res;
    if (!A.is_square()) return res;
    const size_t n = A.rows;
    Matrix S = A;
    // Symmetrize slightly to avoid numerical asymmetry
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            const double avg = 0.5 * (S(i, j) + S(j, i));
            S(i, j) = S(j, i) = avg;
        }
    Matrix V = Matrix::identity(n);
    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        res.sweeps = sweep;
        double max_off = 0.0;
        size_t p = 0, q = 1;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                const double av = std::abs(S(i, j));
                if (av > max_off) { max_off = av; p = i; q = j; }
            }
        }
        if (max_off <= tol) {
            res.converged = true;
            break;
        }
        const double app = S(p, p), aqq = S(q, q), apq = S(p, q);
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        S(p, p) = app - t * apq;
        S(q, q) = aqq + t * apq;
        S(p, q) = S(q, p) = 0.0;
        for (size_t k = 0; k < n; ++k) {
            if (k == p || k == q) continue;
            const double skp = S(k, p), skq = S(k, q);
            S(k, p) = S(p, k) = c * skp - s * skq;
            S(k, q) = S(q, k) = s * skp + c * skq;
        }
        for (size_t k = 0; k < n; ++k) {
            const double vkp = V(k, p), vkq = V(k, q);
            V(k, p) = c * vkp - s * vkq;
            V(k, q) = s * vkp + c * vkq;
        }
    }
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return S(a, a) < S(b, b); });
    res.values.resize(n);
    res.vectors = Matrix::zeros(n, n);
    for (size_t j = 0; j < n; ++j) {
        res.values[j] = S(idx[j], idx[j]);
        for (size_t i = 0; i < n; ++i) res.vectors(i, j) = V(i, idx[j]);
    }
    // Check A v = lambda v and V^T V = I
    double max_res = 0.0;
    for (size_t j = 0; j < n; ++j) {
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = res.vectors(i, j);
        const auto av = matvec(A, v);
        double err = 0.0;
        for (size_t i = 0; i < n; ++i) err = std::max(err, std::abs(av[i] - res.values[j] * v[i]));
        max_res = std::max(max_res, err);
    }
    const Matrix VtV = matmul(transpose(res.vectors), res.vectors);
    double orth_err = 0.0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            orth_err = std::max(orth_err, std::abs(VtV(i, j) - (i == j ? 1.0 : 0.0)));
    res.max_residual = max_res;
    res.orthogonality_error = orth_err;
    if (n == 1) res.converged = true;
    return res;
}

// ============================================================================
// Numerical Integration & ODE Solvers
// ============================================================================
namespace {
double simpson_rec(const std::function<double(double)>& fn,
                   double a, double b, double fa, double fm, double fb,
                   double whole, double tol, int depth, int& evals, double& err_acc) {
    const double m = 0.5 * (a + b);
    const double lm = 0.5 * (a + m);
    const double rm = 0.5 * (m + b);
    const double flm = fn(lm);
    const double frm = fn(rm);
    evals += 2;
    const double left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
    const double right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
    const double delta = left + right - whole;
    if (depth <= 0 || std::abs(delta) <= 15.0 * tol) {
        err_acc += std::abs(delta) / 15.0;
        return left + right + delta / 15.0;
    }
    return simpson_rec(fn, a, m, fa, flm, fm, left, tol * 0.5, depth - 1, evals, err_acc) +
           simpson_rec(fn, m, b, fm, frm, fb, right, tol * 0.5, depth - 1, evals, err_acc);
}
} // namespace

IntegralResult integrate_adaptive_simpson(const std::function<double(double)>& fn,
                                          double a, double b, double tol, int max_depth) {
    IntegralResult res;
    const double fa = fn(a);
    const double fb = fn(b);
    const double fm = fn(0.5 * (a + b));
    res.evals = 3;
    const double whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    res.value = simpson_rec(fn, a, b, fa, fm, fb, whole, tol, max_depth, res.evals, res.error_est);
    res.converged = std::isfinite(res.value) && res.error_est <= std::max(tol * 10.0, 1e-12);
    return res;
}

IntegralResult integrate_gauss_legendre_8(const std::function<double(double)>& fn,
                                          double a, double b, int panels) {
    static constexpr double kNodes[4] = {
        0.1834346424956498049394761,
        0.5255324099163289858177390,
        0.7966664774136267395915539,
        0.9602898564975362316835609
    };
    static constexpr double kWeights[4] = {
        0.3626837833783619829651504,
        0.3137066458778872873379622,
        0.2223810344533744705443560,
        0.1012285362903762591525314
    };
    IntegralResult res;
    if (panels < 1) panels = 1;
    const double h = (b - a) / static_cast<double>(panels);
    double total = 0.0;
    for (int p = 0; p < panels; ++p) {
        const double x0 = a + h * p;
        const double mid = x0 + 0.5 * h;
        const double half = 0.5 * h;
        double sum = 0.0;
        for (int i = 0; i < 4; ++i) {
            sum += kWeights[i] * (fn(mid - half * kNodes[i]) + fn(mid + half * kNodes[i]));
        }
        total += half * sum;
        res.evals += 8;
    }
    res.value = total;
    res.converged = std::isfinite(total);
    return res;
}

OdeResult solve_ode_rk4(const OdeRhs& f, double t0, double t1,
                        const std::vector<double>& y0, int steps) {
    OdeResult res;
    if (steps <= 0 || y0.empty()) { res.note = "invalid steps or state"; return res; }
    const size_t n = y0.size();
    const double h = (t1 - t0) / static_cast<double>(steps);
    res.ts.reserve(static_cast<size_t>(steps) + 1);
    res.ys.reserve(static_cast<size_t>(steps) + 1);
    double t = t0;
    std::vector<double> y = y0, tmp(n);
    res.ts.push_back(t);
    res.ys.push_back(y);
    for (int s = 0; s < steps; ++s) {
        const auto k1 = f(t, y);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + 0.5 * h * k1[i];
        const auto k2 = f(t + 0.5 * h, tmp);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + 0.5 * h * k2[i];
        const auto k3 = f(t + 0.5 * h, tmp);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + h * k3[i];
        const auto k4 = f(t + h, tmp);
        for (size_t i = 0; i < n; ++i) {
            y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        t = (s + 1 == steps) ? t1 : (t0 + h * (s + 1));
        res.ts.push_back(t);
        res.ys.push_back(y);
        res.evals += 4;
        ++res.steps_taken;
    }
    res.ok = true;
    return res;
}

OdeResult solve_ode_rk45(const OdeRhs& f, double t0, double t1,
                         const std::vector<double>& y0,
                         double rtol, double atol, int max_steps) {
    // Dormand-Prince 5(4) coefficients (FSAL)
    static constexpr double c2 = 1.0/5.0, c3 = 3.0/10.0, c4 = 4.0/5.0, c5 = 8.0/9.0;
    static constexpr double a21 = 1.0/5.0;
    static constexpr double a31 = 3.0/40.0, a32 = 9.0/40.0;
    static constexpr double a41 = 44.0/45.0, a42 = -56.0/15.0, a43 = 32.0/9.0;
    static constexpr double a51 = 19372.0/6561.0, a52 = -25360.0/2187.0, a53 = 64448.0/6561.0, a54 = -212.0/729.0;
    static constexpr double a61 = 9017.0/3168.0, a62 = -355.0/33.0, a63 = 46732.0/5247.0, a64 = 49.0/176.0, a65 = -5103.0/18656.0;
    static constexpr double b1 = 35.0/384.0, b3 = 500.0/1113.0, b4 = 125.0/192.0, b5 = -2187.0/6784.0, b6 = 11.0/84.0;
    static constexpr double e1 = 71.0/57600.0, e3 = -71.0/16695.0, e4 = 71.0/1920.0, e5 = -17253.0/339200.0, e6 = 22.0/525.0, e7 = -1.0/40.0;

    OdeResult res;
    if (y0.empty()) { res.note = "empty state"; return res; }
    const size_t n = y0.size();
    const double dir = (t1 >= t0) ? 1.0 : -1.0;
    double t = t0;
    std::vector<double> y = y0, tmp(n), ynew(n);
    std::vector<double> k1 = f(t, y);
    res.evals = 1;
    res.ts.push_back(t);
    res.ys.push_back(y);

    double h = dir * std::min(std::abs(t1 - t0), 0.1 * std::max(1e-3, std::abs(t1 - t0)));
    if (t1 == t0) { res.ok = true; return res; }

    for (int step = 0; step < max_steps; ++step) {
        if (dir * (t + h - t1) > 0.0) h = t1 - t;
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + h * a21 * k1[i];
        auto k2 = f(t + c2 * h, tmp);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
        auto k3 = f(t + c3 * h, tmp);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        auto k4 = f(t + c4 * h, tmp);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        auto k5 = f(t + c5 * h, tmp);
        for (size_t i = 0; i < n; ++i) tmp[i] = y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        auto k6 = f(t + h, tmp);
        for (size_t i = 0; i < n; ++i) ynew[i] = y[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i]);
        auto k7 = f(t + h, ynew);
        res.evals += 6;

        double err = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double ei = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
            const double sc = atol + rtol * std::max(std::abs(y[i]), std::abs(ynew[i]));
            err += (ei / sc) * (ei / sc);
        }
        err = std::sqrt(err / static_cast<double>(n));
        if (!std::isfinite(err)) {
            res.ok = false;
            res.note = "non-finite RHS or state in RK45 step";
            return res;
        }

        if (err <= 1.0 || std::abs(h) <= 1e-14 * std::max(1.0, std::abs(t))) {
            t += h;
            y = ynew;
            k1 = std::move(k7);
            res.ts.push_back(t);
            res.ys.push_back(y);
            res.max_error_est = std::max(res.max_error_est, err);
            ++res.steps_taken;
            if (dir * (t - t1) >= -1e-14 * std::max(1.0, std::abs(t1))) {
                res.ok = true;
                return res;
            }
        }
        const double factor = (err == 0.0) ? 5.0 : std::clamp(0.9 * std::pow(err, -0.2), 0.2, 5.0);
        h *= factor;
    }
    res.note = "max_steps exceeded";
    return res;
}

// ============================================================================
// Dimensional Analysis
// ============================================================================
namespace {
struct UnitEntry {
    const char* name;
    std::array<int8_t, 7> exp; // [M, L, T, I, Theta, N, J]
    int8_t info_exp;
    double scale;
    double offset;
    bool affine;
};

const UnitEntry kUnits[] = {
    // Length [L]
    {"m",   {0,1,0,0,0,0,0}, 0, 1.0, 0.0, false},
    {"km",  {0,1,0,0,0,0,0}, 0, 1000.0, 0.0, false},
    {"cm",  {0,1,0,0,0,0,0}, 0, 0.01, 0.0, false},
    {"mm",  {0,1,0,0,0,0,0}, 0, 0.001, 0.0, false},
    {"um",  {0,1,0,0,0,0,0}, 0, 1e-6, 0.0, false},
    {"nm",  {0,1,0,0,0,0,0}, 0, 1e-9, 0.0, false},
    {"mi",  {0,1,0,0,0,0,0}, 0, 1609.344, 0.0, false},
    {"ft",  {0,1,0,0,0,0,0}, 0, 0.3048, 0.0, false},
    {"in",  {0,1,0,0,0,0,0}, 0, 0.0254, 0.0, false},
    {"yd",  {0,1,0,0,0,0,0}, 0, 0.9144, 0.0, false},
    // Mass [M]
    {"kg",  {1,0,0,0,0,0,0}, 0, 1.0, 0.0, false},
    {"g",   {1,0,0,0,0,0,0}, 0, 0.001, 0.0, false},
    {"mg",  {1,0,0,0,0,0,0}, 0, 1e-6, 0.0, false},
    {"t",   {1,0,0,0,0,0,0}, 0, 1000.0, 0.0, false},
    {"lb",  {1,0,0,0,0,0,0}, 0, 0.45359237, 0.0, false},
    {"oz",  {1,0,0,0,0,0,0}, 0, 0.028349523125, 0.0, false},
    // Time [T]
    {"s",   {0,0,1,0,0,0,0}, 0, 1.0, 0.0, false},
    {"ms",  {0,0,1,0,0,0,0}, 0, 0.001, 0.0, false},
    {"us",  {0,0,1,0,0,0,0}, 0, 1e-6, 0.0, false},
    {"min", {0,0,1,0,0,0,0}, 0, 60.0, 0.0, false},
    {"h",   {0,0,1,0,0,0,0}, 0, 3600.0, 0.0, false},
    {"hr",  {0,0,1,0,0,0,0}, 0, 3600.0, 0.0, false},
    {"day", {0,0,1,0,0,0,0}, 0, 86400.0, 0.0, false},
    // Current, Temp, Amount, Luminosity
    {"A",   {0,0,0,1,0,0,0}, 0, 1.0, 0.0, false},
    {"mA",  {0,0,0,1,0,0,0}, 0, 0.001, 0.0, false},
    {"K",   {0,0,0,0,1,0,0}, 0, 1.0, 0.0, false},
    {"C",   {0,0,0,0,1,0,0}, 0, 1.0, 273.15, true},
    {"F",   {0,0,0,0,1,0,0}, 0, 5.0/9.0, 273.15 - 32.0*(5.0/9.0), true},
    {"mol", {0,0,0,0,0,1,0}, 0, 1.0, 0.0, false},
    {"cd",  {0,0,0,0,0,0,1}, 0, 1.0, 0.0, false},
    // Derived SI
    {"Hz",  {0,0,-1,0,0,0,0}, 0, 1.0, 0.0, false},
    {"kHz", {0,0,-1,0,0,0,0}, 0, 1e3, 0.0, false},
    {"MHz", {0,0,-1,0,0,0,0}, 0, 1e6, 0.0, false},
    {"GHz", {0,0,-1,0,0,0,0}, 0, 1e9, 0.0, false},
    {"N",   {1,1,-2,0,0,0,0}, 0, 1.0, 0.0, false},
    {"kN",  {1,1,-2,0,0,0,0}, 0, 1e3, 0.0, false},
    {"J",   {1,2,-2,0,0,0,0}, 0, 1.0, 0.0, false},
    {"kJ",  {1,2,-2,0,0,0,0}, 0, 1e3, 0.0, false},
    {"MJ",  {1,2,-2,0,0,0,0}, 0, 1e6, 0.0, false},
    {"cal", {1,2,-2,0,0,0,0}, 0, 4.184, 0.0, false},
    {"kcal",{1,2,-2,0,0,0,0}, 0, 4184.0, 0.0, false},
    {"Wh",  {1,2,-2,0,0,0,0}, 0, 3600.0, 0.0, false},
    {"kWh", {1,2,-2,0,0,0,0}, 0, 3.6e6, 0.0, false},
    {"W",   {1,2,-3,0,0,0,0}, 0, 1.0, 0.0, false},
    {"kW",  {1,2,-3,0,0,0,0}, 0, 1e3, 0.0, false},
    {"MW",  {1,2,-3,0,0,0,0}, 0, 1e6, 0.0, false},
    {"Pa",  {1,-1,-2,0,0,0,0}, 0, 1.0, 0.0, false},
    {"kPa", {1,-1,-2,0,0,0,0}, 0, 1e3, 0.0, false},
    {"MPa", {1,-1,-2,0,0,0,0}, 0, 1e6, 0.0, false},
    {"bar", {1,-1,-2,0,0,0,0}, 0, 1e5, 0.0, false},
    {"atm", {1,-1,-2,0,0,0,0}, 0, 101325.0, 0.0, false},
    {"psi", {1,-1,-2,0,0,0,0}, 0, 6894.757293168, 0.0, false},
    {"V",   {1,2,-3,-1,0,0,0}, 0, 1.0, 0.0, false},
    {"Ohm", {1,2,-3,-2,0,0,0}, 0, 1.0, 0.0, false},
    {"L",   {0,3,0,0,0,0,0}, 0, 1e-3, 0.0, false},
    {"mL",  {0,3,0,0,0,0,0}, 0, 1e-6, 0.0, false},
    // Angles (dimensionless with scale)
    {"rad", {0,0,0,0,0,0,0}, 0, 1.0, 0.0, false},
    {"deg", {0,0,0,0,0,0,0}, 0, kPi / 180.0, 0.0, false},
    // Information units (distinct info_exp)
    {"bit", {0,0,0,0,0,0,0}, 1, 0.125, 0.0, false},
    {"B",   {0,0,0,0,0,0,0}, 1, 1.0, 0.0, false},
    {"KB",  {0,0,0,0,0,0,0}, 1, 1e3, 0.0, false},
    {"MB",  {0,0,0,0,0,0,0}, 1, 1e6, 0.0, false},
    {"GB",  {0,0,0,0,0,0,0}, 1, 1e9, 0.0, false},
    {"TB",  {0,0,0,0,0,0,0}, 1, 1e12, 0.0, false},
    {"KiB", {0,0,0,0,0,0,0}, 1, 1024.0, 0.0, false},
    {"MiB", {0,0,0,0,0,0,0}, 1, 1048576.0, 0.0, false},
    {"GiB", {0,0,0,0,0,0,0}, 1, 1073741824.0, 0.0, false},
    {"TiB", {0,0,0,0,0,0,0}, 1, 1099511627776.0, 0.0, false},
};

bool lookup_unit_atom(std::string_view atom, UnitEntry& out) noexcept {
    for (const auto& u : kUnits) {
        if (atom == u.name) { out = u; return true; }
    }
    return false;
}
} // namespace

bool parse_unit(std::string_view unit_str, DimUnit& out, std::string* err) {
    out = DimUnit{};
    out.canonical = std::string(unit_str);
    size_t i = 0;
    const size_t n = unit_str.size();
    int cur_sign = 1;
    int atom_count = 0;
    bool had_affine = false;

    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(unit_str[i]))) ++i;
        if (i >= n) break;
        if (unit_str[i] == '*' || unit_str[i] == '.') { cur_sign = 1; ++i; continue; }
        if (unit_str[i] == '/') { cur_sign = -1; ++i; continue; }
        if (unit_str[i] == '1' && atom_count == 0 && (i + 1 == n || unit_str[i + 1] == '/')) {
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < n && std::isalpha(static_cast<unsigned char>(unit_str[i]))) ++i;
        if (i == start) {
            if (err) *err = std::string("unexpected char in unit: ") + unit_str[i];
            return false;
        }
        const std::string_view atom = unit_str.substr(start, i - start);
        UnitEntry ue{};
        if (!lookup_unit_atom(atom, ue)) {
            if (err) *err = "unknown unit: " + std::string(atom);
            return false;
        }
        int power = 1;
        if (i < n && unit_str[i] == '^') {
            ++i;
            int p_sign = 1;
            if (i < n && unit_str[i] == '-') { p_sign = -1; ++i; }
            else if (i < n && unit_str[i] == '+') { ++i; }
            const size_t ps = i;
            while (i < n && std::isdigit(static_cast<unsigned char>(unit_str[i]))) ++i;
            if (i == ps) {
                if (err) *err = "missing exponent after ^";
                return false;
            }
            power = p_sign * std::stoi(std::string(unit_str.substr(ps, i - ps)));
        }
        const int eff = cur_sign * power;
        for (size_t d = 0; d < 7; ++d) out.exp[d] = static_cast<int8_t>(out.exp[d] + ue.exp[d] * eff);
        out.info_exp = static_cast<int8_t>(out.info_exp + ue.info_exp * eff);
        out.scale *= std::pow(ue.scale, static_cast<double>(eff));
        if (ue.affine) {
            had_affine = true;
            out.offset = ue.offset;
        }
        ++atom_count;
    }
    if (had_affine && atom_count == 1) out.is_affine = true;
    if (had_affine && atom_count > 1) {
        if (err) *err = "affine temperature units (C/F) cannot be compounded";
        return false;
    }
    return true;
}

bool are_compatible(const DimUnit& a, const DimUnit& b) noexcept {
    return a.exp == b.exp && a.info_exp == b.info_exp;
}

UnitConvertResult convert_units(double val, std::string_view from_str, std::string_view to_str) {
    UnitConvertResult res;
    if (!parse_unit(from_str, res.from, &res.error)) return res;
    if (!parse_unit(to_str, res.to, &res.error)) return res;
    if (!are_compatible(res.from, res.to)) {
        res.error = "incompatible dimensions: " + std::string(from_str) + " vs " + std::string(to_str);
        return res;
    }
    const double si_val = res.from.is_affine ? (val * res.from.scale + res.from.offset) : (val * res.from.scale);
    res.value = res.to.is_affine ? ((si_val - res.to.offset) / res.to.scale) : (si_val / res.to.scale);
    res.factor = res.from.scale / res.to.scale;
    res.offset_applied = res.from.is_affine || res.to.is_affine ? (res.from.offset - res.to.offset) / res.to.scale : 0.0;
    res.ok = true;
    std::ostringstream oss;
    oss << std::setprecision(12) << val << " " << from_str << " = " << res.value << " " << to_str
        << " (factor=" << res.factor;
    if (res.from.is_affine || res.to.is_affine) oss << ", offset=" << res.offset_applied;
    oss << ")";
    res.certificate = oss.str();
    return res;
}

// ============================================================================
// Computational Geometry
// ============================================================================
double Vec2::norm() const noexcept { return std::hypot(x, y); }
double Vec3::norm() const noexcept { return std::sqrt(x * x + y * y + z * z); }

SegmentHit segment_intersection(Vec2 a, Vec2 b, Vec2 c, Vec2 d, double eps) {
    SegmentHit res;
    const Vec2 r = b - a;
    const Vec2 s = d - c;
    const double rxs = r.cross(s);
    const double qpxr = (c - a).cross(r);
    if (std::abs(rxs) <= eps) {
        if (std::abs(qpxr) <= eps) {
            const double rr = r.dot(r);
            if (rr <= eps) return res;
            const double t0 = (c - a).dot(r) / rr;
            const double t1 = (d - a).dot(r) / rr;
            const double lo = std::max(0.0, std::min(t0, t1));
            const double hi = std::min(1.0, std::max(t0, t1));
            if (lo <= hi + eps) {
                res.hit = true;
                res.collinear_overlap = true;
                res.t = std::clamp(lo, 0.0, 1.0);
                res.point = a + r * res.t;
            }
        }
        return res;
    }
    const double t = (c - a).cross(s) / rxs;
    const double u = qpxr / rxs;
    if (t >= -eps && t <= 1.0 + eps && u >= -eps && u <= 1.0 + eps) {
        res.hit = true;
        res.t = std::clamp(t, 0.0, 1.0);
        res.u = std::clamp(u, 0.0, 1.0);
        res.point = a + r * res.t;
    }
    return res;
}

CircleLineHit circle_line_intersection(Vec2 center, double radius, Vec2 p0, Vec2 p1, double eps) {
    CircleLineHit res;
    const Vec2 d = p1 - p0;
    const Vec2 f = p0 - center;
    const double a = d.dot(d);
    if (a <= eps) return res;
    const double b = 2.0 * f.dot(d);
    const double c = f.dot(f) - radius * radius;
    const double disc = b * b - 4.0 * a * c;
    if (disc < -eps) return res;
    if (std::abs(disc) <= eps) {
        const double t = -b / (2.0 * a);
        res.count = 1;
        res.p1 = p0 + d * t;
        return res;
    }
    const double sd = std::sqrt(disc);
    res.count = 2;
    res.p1 = p0 + d * ((-b - sd) / (2.0 * a));
    res.p2 = p0 + d * ((-b + sd) / (2.0 * a));
    return res;
}

double polygon_signed_area(const std::vector<Vec2>& poly) {
    if (poly.size() < 3) return 0.0;
    double area2 = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        area2 += poly[i].cross(poly[(i + 1) % poly.size()]);
    }
    return 0.5 * area2;
}

Vec2 polygon_centroid(const std::vector<Vec2>& poly) {
    const double a = polygon_signed_area(poly);
    if (std::abs(a) < 1e-15 || poly.empty()) return {};
    double cx = 0.0, cy = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const Vec2& p = poly[i];
        const Vec2& q = poly[(i + 1) % poly.size()];
        const double cr = p.cross(q);
        cx += (p.x + q.x) * cr;
        cy += (p.y + q.y) * cr;
    }
    return {cx / (6.0 * a), cy / (6.0 * a)};
}

std::vector<Vec2> convex_hull_2d(std::vector<Vec2> pts) {
    if (pts.size() <= 1) return pts;
    std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
        return std::abs(a.x - b.x) <= 1e-12 && std::abs(a.y - b.y) <= 1e-12;
    }), pts.end());
    if (pts.size() <= 2) return pts;

    std::vector<Vec2> h;
    h.reserve(pts.size() * 2);
    for (const auto& p : pts) {
        while (h.size() >= 2 && (h.back() - h[h.size() - 2]).cross(p - h[h.size() - 2]) <= 0.0) {
            h.pop_back();
        }
        h.push_back(p);
    }
    const size_t lower_sz = h.size();
    for (size_t i = pts.size() - 1; i-- > 0;) {
        const auto& p = pts[i];
        while (h.size() > lower_sz && (h.back() - h[h.size() - 2]).cross(p - h[h.size() - 2]) <= 0.0) {
            h.pop_back();
        }
        h.push_back(p);
    }
    h.pop_back();
    return h;
}

bool point_in_polygon(Vec2 p, const std::vector<Vec2>& poly, double eps) {
    if (poly.size() < 3) return false;
    bool inside = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const Vec2& a = poly[i];
        const Vec2& b = poly[j];
        // Boundary check
        if (std::abs((b - a).cross(p - a)) <= eps * (1.0 + (b - a).norm()) &&
            p.x >= std::min(a.x, b.x) - eps && p.x <= std::max(a.x, b.x) + eps &&
            p.y >= std::min(a.y, b.y) - eps && p.y <= std::max(a.y, b.y) + eps) {
            return true;
        }
        const bool cond = ((a.y > p.y) != (b.y > p.y)) &&
                          (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x);
        if (cond) inside = !inside;
    }
    return inside;
}

RayPlaneHit ray_plane_intersection(Vec3 origin, Vec3 dir, Vec3 plane_pt, Vec3 plane_normal, double eps) {
    RayPlaneHit res;
    const double denom = dir.dot(plane_normal);
    if (std::abs(denom) <= eps) return res;
    const double t = (plane_pt - origin).dot(plane_normal) / denom;
    if (t >= -eps) {
        res.hit = true;
        res.t = std::max(0.0, t);
        res.point = origin + dir * res.t;
    }
    return res;
}

// ============================================================================
// Statistical Computation
// ============================================================================
namespace {
double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    const double pos = q * static_cast<double>(s.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(s.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}

// Regularized lower incomplete gamma P(s, x) & upper Q(s, x) for chi-square p-value
double gamma_p(double s, double x) {
    if (x <= 0.0) return 0.0;
    if (x < s + 1.0) {
        double term = 1.0 / s;
        double sum = term;
        for (int n = 1; n < 200; ++n) {
            term *= x / (s + n);
            sum += term;
            if (std::abs(term) < std::abs(sum) * 1e-14) break;
        }
        return std::clamp(sum * std::exp(-x + s * std::log(x) - std::lgamma(s)), 0.0, 1.0);
    }
    // Lentz continued fraction for Q(s, x)
    double b = x + 1.0 - s, c = 1e30, d = 1.0 / b, h = d;
    for (int i = 1; i < 200; ++i) {
        const double an = -i * (i - s);
        b += 2.0;
        d = an * d + b; if (std::abs(d) < 1e-30) d = 1e-30;
        c = b + an / c; if (std::abs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 1e-14) break;
    }
    const double q = std::exp(-x + s * std::log(x) - std::lgamma(s)) * h;
    return std::clamp(1.0 - q, 0.0, 1.0);
}

// Regularized incomplete beta I_x(a, b) for exact Student-t p-value
double betacf(double a, double b, double x) {
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < 1e-30) d = 1e-30;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 200; ++m) {
        const double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::abs(d) < 1e-30) d = 1e-30;
        c = 1.0 + aa / c; if (std::abs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::abs(d) < 1e-30) d = 1e-30;
        c = 1.0 + aa / c; if (std::abs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 1e-14) break;
    }
    return h;
}

double beta_inc(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                               a * std::log(x) + b * std::log(1.0 - x));
    if (x < (a + 1.0) / (a + b + 2.0)) return std::clamp(bt * betacf(a, b, x) / a, 0.0, 1.0);
    return std::clamp(1.0 - bt * betacf(b, a, 1.0 - x) / b, 0.0, 1.0);
}

std::vector<double> average_ranks(const std::vector<double>& xs) {
    const size_t n = xs.size();
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return xs[a] < xs[b]; });
    std::vector<double> ranks(n, 0.0);
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && xs[idx[j + 1]] == xs[idx[i]]) ++j;
        const double avg = 0.5 * static_cast<double>(i + j) + 1.0;
        for (size_t k = i; k <= j; ++k) ranks[idx[k]] = avg;
        i = j + 1;
    }
    return ranks;
}
} // namespace

SampleStats describe_sample(const std::vector<double>& xs) {
    SampleStats st;
    st.count = xs.size();
    if (xs.empty()) return st;
    double sum = 0.0;
    for (double v : xs) sum += v;
    st.mean = sum / static_cast<double>(xs.size());
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (double v : xs) {
        const double d = v - st.mean;
        const double d2 = d * d;
        m2 += d2; m3 += d2 * d; m4 += d2 * d2;
    }
    const double nd = static_cast<double>(xs.size());
    st.variance = (xs.size() > 1) ? m2 / (nd - 1.0) : 0.0;
    st.stddev = std::sqrt(st.variance);
    if (m2 > 0.0) {
        const double s2 = m2 / nd;
        st.skewness = (m3 / nd) / std::pow(s2, 1.5);
        st.kurtosis = (m4 / nd) / (s2 * s2) - 3.0;
    }
    std::vector<double> sorted = xs;
    std::sort(sorted.begin(), sorted.end());
    st.min = sorted.front();
    st.q25 = quantile_sorted(sorted, 0.25);
    st.median = quantile_sorted(sorted, 0.50);
    st.q75 = quantile_sorted(sorted, 0.75);
    st.max = sorted.back();
    return st;
}

double pearson_corr(const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.size() != ys.size() || xs.size() < 2) return 0.0;
    double mx = 0.0, my = 0.0;
    const double n = static_cast<double>(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) { mx += xs[i]; my += ys[i]; }
    mx /= n; my /= n;
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) {
        const double dx = xs[i] - mx, dy = ys[i] - my;
        num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
    }
    const double den = std::sqrt(dx2 * dy2);
    return den > 0.0 ? num / den : 0.0;
}

double spearman_corr(const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.size() != ys.size() || xs.size() < 2) return 0.0;
    return pearson_corr(average_ranks(xs), average_ranks(ys));
}

OlsResult ols_linear_regression(const std::vector<double>& xs, const std::vector<double>& ys) {
    OlsResult res;
    if (xs.size() != ys.size() || xs.size() < 2) return res;
    const size_t n = xs.size();
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) { mx += xs[i]; my += ys[i]; }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = xs[i] - mx, dy = ys[i] - my;
        sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
    }
    if (sxx <= 1e-15) return res;
    res.slope = sxy / sxx;
    res.intercept = my - res.slope * mx;
    double sse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = ys[i] - (res.slope * xs[i] + res.intercept);
        sse += e * e;
    }
    res.r2 = (syy > 0.0) ? (1.0 - sse / syy) : 1.0;
    if (n > 2) {
        res.residual_se = std::sqrt(sse / static_cast<double>(n - 2));
        res.slope_se = res.residual_se / std::sqrt(sxx);
        res.t_stat = (res.slope_se > 0.0) ? (res.slope / res.slope_se) : 0.0;
    }
    res.ok = true;
    return res;
}

PolyRegResult poly_regression(const std::vector<double>& xs, const std::vector<double>& ys, size_t deg) {
    PolyRegResult res;
    if (xs.size() != ys.size() || xs.size() <= deg) return res;
    const size_t m = xs.size(), n = deg + 1;
    Matrix A(m, n, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double p = 1.0;
        for (size_t j = 0; j < n; ++j) {
            A(i, deg - j) = p;
            p *= xs[i];
        }
    }
    const auto ls = least_squares(A, ys);
    if (!ls.ok) return res;
    res.coeffs = ls.x;
    double my = 0.0;
    for (double y : ys) my += y;
    my /= static_cast<double>(m);
    double sst = 0.0;
    for (double y : ys) sst += (y - my) * (y - my);
    const double sse = ls.residual * ls.residual;
    res.r2 = (sst > 0.0) ? (1.0 - sse / sst) : 1.0;
    res.residual_se = (m > n) ? std::sqrt(sse / static_cast<double>(m - n)) : 0.0;
    res.ok = true;
    return res;
}

double normal_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * 0.7071067811865475244);
}

double normal_inv_cdf(double p) noexcept {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    // Peter J. Acklam's rational approximation
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    static constexpr double plow = 0.02425, phigh = 1.0 - plow;
    double x = 0.0;
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= phigh) {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
             ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
    // One Halley refinement step for full machine precision
    const double e = normal_cdf(x) - p;
    const double u = e * std::sqrt(kTau) * std::exp(0.5 * x * x);
    return x - u / (1.0 + 0.5 * x * u);
}

WelchTResult welch_t_test(const std::vector<double>& a, const std::vector<double>& b) {
    WelchTResult res;
    if (a.size() < 2 || b.size() < 2) return res;
    const auto sa = describe_sample(a);
    const auto sb = describe_sample(b);
    const double va = sa.variance / static_cast<double>(a.size());
    const double vb = sb.variance / static_cast<double>(b.size());
    const double se = std::sqrt(va + vb);
    if (se <= 1e-15) return res;
    res.mean_diff = sa.mean - sb.mean;
    res.t_stat = res.mean_diff / se;
    const double num = (va + vb) * (va + vb);
    const double den = (va * va) / static_cast<double>(a.size() - 1) +
                       (vb * vb) / static_cast<double>(b.size() - 1);
    res.df = den > 0.0 ? num / den : 1.0;
    const double x = res.df / (res.df + res.t_stat * res.t_stat);
    res.p_value = beta_inc(0.5 * res.df, 0.5, x);
    res.ok = true;
    return res;
}

ChiSquareResult chi_square_gof(const std::vector<double>& observed,
                               const std::vector<double>& expected) {
    ChiSquareResult res;
    if (observed.size() != expected.size() || observed.size() < 2) return res;
    double chi2 = 0.0;
    for (size_t i = 0; i < observed.size(); ++i) {
        if (expected[i] <= 0.0) return res;
        const double d = observed[i] - expected[i];
        chi2 += (d * d) / expected[i];
    }
    res.chi2 = chi2;
    res.df = static_cast<double>(observed.size() - 1);
    res.p_value = 1.0 - gamma_p(0.5 * res.df, 0.5 * chi2);
    res.ok = true;
    return res;
}

ConfidenceInterval wilson_ci(double successes, double total, double z) {
    ConfidenceInterval ci;
    if (total <= 0.0) return ci;
    const double p = successes / total;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / total;
    const double center = (p + z2 / (2.0 * total)) / denom;
    const double half = (z / denom) * std::sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total);
    ci.point = p;
    ci.low = std::max(0.0, center - half);
    ci.high = std::min(1.0, center + half);
    return ci;
}

BetaPosterior bayesian_beta_binomial_update(double alpha, double beta,
                                            double successes, double trials) {
    BetaPosterior post;
    post.alpha = alpha + successes;
    post.beta = beta + (trials - successes);
    const double s = post.alpha + post.beta;
    post.mean = post.alpha / s;
    post.variance = (post.alpha * post.beta) / (s * s * (s + 1.0));
    return post;
}

NormalPosterior bayesian_normal_update(double prior_mu, double prior_var,
                                       double obs_mean, double obs_var, size_t n) {
    NormalPosterior post;
    const double prior_prec = 1.0 / prior_var;
    const double like_prec = static_cast<double>(n) / obs_var;
    post.var = 1.0 / (prior_prec + like_prec);
    post.mu = post.var * (prior_prec * prior_mu + like_prec * obs_mean);
    post.stddev = std::sqrt(post.var);
    return post;
}

// ============================================================================
// CSP Solver (AC-3 + MRV + LCV) & Optimization
// ============================================================================
int CspSolver::add_var(std::vector<int> domain) {
    init_domains_.push_back(std::move(domain));
    adj_.emplace_back();
    return static_cast<int>(init_domains_.size()) - 1;
}

void CspSolver::add_constraint(int u, int v, BinaryPred pred) {
    const size_t idx = constraints_.size();
    constraints_.push_back({u, v, std::move(pred)});
    adj_[u].push_back(idx);
    adj_[v].push_back(idx);
}

bool CspSolver::ac3(std::vector<std::vector<int>>& domains, size_t& revisions) const {
    std::queue<std::pair<int, int>> q;
    for (const auto& c : constraints_) {
        q.emplace(c.u, c.v);
        q.emplace(c.v, c.u);
    }
    auto check_pair = [&](int x, int vx, int y, int vy) {
        for (size_t ci : adj_[x]) {
            const auto& c = constraints_[ci];
            if (c.u == x && c.v == y) {
                if (!c.pred(vx, vy)) return false;
            } else if (c.u == y && c.v == x) {
                if (!c.pred(vy, vx)) return false;
            }
        }
        return true;
    };
    while (!q.empty()) {
        const auto [x, y] = q.front();
        q.pop();
        bool revised = false;
        std::vector<int> kept;
        kept.reserve(domains[x].size());
        for (int vx : domains[x]) {
            bool supported = false;
            for (int vy : domains[y]) {
                if (check_pair(x, vx, y, vy)) { supported = true; break; }
            }
            if (supported) kept.push_back(vx);
            else revised = true;
        }
        if (revised) {
            ++revisions;
            domains[x] = std::move(kept);
            if (domains[x].empty()) return false;
            for (size_t ci : adj_[x]) {
                const auto& c = constraints_[ci];
                const int nb = (c.u == x) ? c.v : c.u;
                if (nb != y) q.emplace(nb, x);
            }
        }
    }
    return true;
}

CspResult CspSolver::solve(size_t max_nodes) const {
    CspResult res;
    const size_t n = init_domains_.size();
    std::vector<std::vector<int>> domains = init_domains_;
    if (!ac3(domains, res.revisions)) {
        res.note = "inconsistent after initial AC-3";
        return res;
    }

    auto pair_ok = [&](int u, int vu, int v, int vv) {
        for (size_t ci : adj_[u]) {
            const auto& c = constraints_[ci];
            if (c.u == u && c.v == v && !c.pred(vu, vv)) return false;
            if (c.u == v && c.v == u && !c.pred(vv, vu)) return false;
        }
        return true;
    };

    std::vector<int> assigned(n, 0);
    std::vector<uint8_t> has_val(n, 0);

    std::function<bool(std::vector<std::vector<int>>&)> bt = [&](std::vector<std::vector<int>>& dom) {
        if (res.nodes_visited >= max_nodes) return false;
        ++res.nodes_visited;

        // MRV + degree tie-break
        int var = -1;
        size_t best_sz = std::numeric_limits<size_t>::max();
        size_t best_deg = 0;
        for (size_t i = 0; i < n; ++i) {
            if (has_val[i]) continue;
            const size_t sz = dom[i].size();
            const size_t deg = adj_[i].size();
            if (sz < best_sz || (sz == best_sz && deg > best_deg)) {
                best_sz = sz; best_deg = deg; var = static_cast<int>(i);
            }
        }
        if (var < 0) return true;

        // LCV ordering
        std::vector<std::pair<size_t, int>> vals;
        vals.reserve(dom[var].size());
        for (int v : dom[var]) {
            size_t conflicts = 0;
            for (size_t ci : adj_[var]) {
                const auto& c = constraints_[ci];
                const int nb = (c.u == var) ? c.v : c.u;
                if (has_val[nb]) continue;
                for (int nv : dom[nb]) {
                    if (!pair_ok(var, v, nb, nv)) ++conflicts;
                }
            }
            vals.emplace_back(conflicts, v);
        }
        std::sort(vals.begin(), vals.end());

        for (const auto& [_, v] : vals) {
            bool ok = true;
            for (size_t ci : adj_[var]) {
                const auto& c = constraints_[ci];
                const int nb = (c.u == var) ? c.v : c.u;
                if (has_val[nb] && !pair_ok(var, v, nb, assigned[nb])) { ok = false; break; }
            }
            if (!ok) continue;
            assigned[var] = v;
            has_val[var] = 1;
            auto next_dom = dom;
            next_dom[var] = {v};
            // Forward checking + AC-3 on neighborhood
            if (ac3(next_dom, res.revisions) && bt(next_dom)) return true;
            has_val[var] = 0;
        }
        return false;
    };

    if (bt(domains)) {
        res.solved = true;
        res.assignment = std::move(assigned);
        res.note = "solved";
    } else {
        res.note = (res.nodes_visited >= max_nodes) ? "node budget exceeded" : "unsatisfiable";
    }
    return res;
}

CspResult CspSolver::solve_n_queens(int n, size_t max_nodes) {
    CspSolver csp;
    if (n <= 0) return {};
    std::vector<int> dom(n);
    std::iota(dom.begin(), dom.end(), 0);
    for (int r = 0; r < n; ++r) csp.add_var(dom);
    for (int r1 = 0; r1 < n; ++r1) {
        for (int r2 = r1 + 1; r2 < n; ++r2) {
            const int dr = r2 - r1;
            csp.add_constraint(r1, r2, [dr](int c1, int c2) {
                return c1 != c2 && std::abs(c1 - c2) != dr;
            });
        }
    }
    return csp.solve(max_nodes);
}

OptResult optimize_nelder_mead(const std::function<double(const std::vector<double>&)>& fn,
                               const std::vector<double>& x0, int max_iter, double tol) {
    OptResult res;
    const size_t n = x0.size();
    if (n == 0) { res.note = "empty x0"; return res; }
    std::vector<std::vector<double>> simplex(n + 1, x0);
    std::vector<double> fvals(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) {
        simplex[i + 1][i] += (std::abs(x0[i]) > 1e-6) ? 0.05 * x0[i] : 0.05;
    }
    for (size_t i = 0; i <= n; ++i) fvals[i] = fn(simplex[i]);

    std::vector<size_t> ord(n + 1);
    std::iota(ord.begin(), ord.end(), 0);
    std::vector<double> centroid(n), xr(n), xe(n), xc(n);

    for (int it = 1; it <= max_iter; ++it) {
        res.iterations = it;
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
        const size_t best = ord[0], second_worst = ord[n - 1], worst = ord[n];
        double spread = 0.0;
        for (size_t i = 1; i <= n; ++i) spread = std::max(spread, std::abs(fvals[ord[i]] - fvals[best]));
        double xspread = 0.0;
        for (size_t i = 1; i <= n; ++i)
            for (size_t j = 0; j < n; ++j)
                xspread = std::max(xspread, std::abs(simplex[ord[i]][j] - simplex[best][j]));
        if (spread < tol && xspread < tol) {
            res.converged = true;
            break;
        }
        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                centroid[j] += simplex[ord[i]][j];
        for (size_t j = 0; j < n; ++j) centroid[j] /= static_cast<double>(n);

        for (size_t j = 0; j < n; ++j) xr[j] = centroid[j] + (centroid[j] - simplex[worst][j]);
        const double fr = fn(xr);
        if (fr >= fvals[best] && fr < fvals[second_worst]) {
            simplex[worst] = xr; fvals[worst] = fr;
        } else if (fr < fvals[best]) {
            for (size_t j = 0; j < n; ++j) xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            const double fe = fn(xe);
            if (fe < fr) { simplex[worst] = xe; fvals[worst] = fe; }
            else { simplex[worst] = xr; fvals[worst] = fr; }
        } else {
            for (size_t j = 0; j < n; ++j) xc[j] = centroid[j] + 0.5 * (simplex[worst][j] - centroid[j]);
            const double fc = fn(xc);
            if (fc < fvals[worst]) {
                simplex[worst] = xc; fvals[worst] = fc;
            } else {
                for (size_t i = 1; i <= n; ++i) {
                    const size_t idx = ord[i];
                    for (size_t j = 0; j < n; ++j) {
                        simplex[idx][j] = simplex[best][j] + 0.5 * (simplex[idx][j] - simplex[best][j]);
                    }
                    fvals[idx] = fn(simplex[idx]);
                }
            }
        }
    }
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
    res.x = simplex[ord[0]];
    res.fval = fvals[ord[0]];
    return res;
}

OptResult optimize_gradient_armijo(const ExprPtr& expr,
                                   const std::vector<std::string>& vars,
                                   const std::vector<double>& x0,
                                   int max_iter, double tol) {
    OptResult res;
    if (!expr || vars.size() != x0.size() || vars.empty()) {
        res.note = "invalid inputs";
        return res;
    }
    const size_t n = vars.size();
    std::vector<double> x = x0;
    auto eval_fg = [&](const std::vector<double>& pt, std::vector<double>& g) -> double {
        AutodiffTape tape;
        std::unordered_map<std::string, int> vmap;
        std::vector<int> vnodes(n);
        for (size_t i = 0; i < n; ++i) {
            vnodes[i] = tape.var(pt[i]);
            vmap[vars[i]] = vnodes[i];
        }
        const int out = tape.build(expr, vmap);
        if (out < 0) return std::numeric_limits<double>::quiet_NaN();
        tape.backward(out);
        g.resize(n);
        for (size_t i = 0; i < n; ++i) g[i] = tape.grad(vnodes[i]);
        return tape.value(out);
    };

    std::vector<double> grad(n), gtmp(n), xtry(n);
    double fx = eval_fg(x, grad);
    for (int it = 1; it <= max_iter; ++it) {
        res.iterations = it;
        double gnorm2 = 0.0;
        for (double gi : grad) gnorm2 += gi * gi;
        const double gnorm = std::sqrt(gnorm2);
        res.grad_norm = gnorm;
        if (!std::isfinite(fx) || !std::isfinite(gnorm)) {
            res.note = "non-finite objective or gradient";
            break;
        }
        if (gnorm <= tol) {
            res.converged = true;
            break;
        }
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 40; ++ls) {
            for (size_t i = 0; i < n; ++i) xtry[i] = x[i] - alpha * grad[i];
            std::unordered_map<std::string, double> env;
            for (size_t i = 0; i < n; ++i) env[vars[i]] = xtry[i];
            const double ftry = eval(expr, env);
            if (std::isfinite(ftry) && ftry <= fx - 1e-4 * alpha * gnorm2) {
                x = xtry;
                fx = eval_fg(x, grad);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            res.converged = gnorm < tol * 100.0;
            res.note = "line search stalled";
            break;
        }
    }
    res.x = std::move(x);
    res.fval = fx;
    return res;
}

LpResult solve_linear_program_simplex(const std::vector<double>& c,
                                      const Matrix& A,
                                      const std::vector<double>& b,
                                      int max_iter) {
    LpResult res;
    const size_t m = A.rows;
    const size_t n = A.cols;
    if (c.size() != n || b.size() != m || n == 0 || m == 0) {
        res.certificate = "dimension mismatch";
        return res;
    }

    // Two-phase simplex with Bland's rule fallback
    // Variables: x_0..x_{n-1}, slack s_0..s_{m-1}, plus artificials for b_i < 0
    std::vector<size_t> art_rows;
    for (size_t i = 0; i < m; ++i) {
        if (b[i] < -1e-12) art_rows.push_back(i);
    }
    const size_t num_art = art_rows.size();
    const size_t total_vars = n + m + num_art;
    const size_t rhs_col = total_vars;

    std::vector<std::vector<double>> tab(m + 1, std::vector<double>(total_vars + 1, 0.0));
    std::vector<size_t> basis(m, 0);

    size_t art_idx = 0;
    for (size_t i = 0; i < m; ++i) {
        if (b[i] >= -1e-12) {
            for (size_t j = 0; j < n; ++j) tab[i][j] = A(i, j);
            tab[i][n + i] = 1.0;
            tab[i][rhs_col] = std::max(0.0, b[i]);
            basis[i] = n + i;
        } else {
            for (size_t j = 0; j < n; ++j) tab[i][j] = -A(i, j);
            tab[i][n + i] = -1.0;
            tab[i][n + m + art_idx] = 1.0;
            tab[i][rhs_col] = -b[i];
            basis[i] = n + m + art_idx;
            ++art_idx;
        }
    }

    auto pivot = [&](size_t pr, size_t pc) {
        const double pv = tab[pr][pc];
        for (size_t j = 0; j <= rhs_col; ++j) tab[pr][j] /= pv;
        for (size_t i = 0; i <= m; ++i) {
            if (i == pr) continue;
            const double factor = tab[i][pc];
            if (std::abs(factor) < 1e-15) continue;
            for (size_t j = 0; j <= rhs_col; ++j) tab[i][j] -= factor * tab[pr][j];
        }
        basis[pr] = pc;
    };

    auto run_phase = [&](size_t active_cols) -> LpStatus {
        for (int it = 0; it < max_iter; ++it) {
            ++res.iterations;
            size_t enter = active_cols;
            double best = -1e-9;
            for (size_t j = 0; j < active_cols; ++j) {
                if (tab[m][j] < best) {
                    best = tab[m][j];
                    enter = j;
                    if (it > max_iter / 2) break; // Bland's rule anti-cycling
                }
            }
            if (enter == active_cols) return LpStatus::OPTIMAL;
            size_t leave = m;
            double min_ratio = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; ++i) {
                if (tab[i][enter] > 1e-9) {
                    const double ratio = tab[i][rhs_col] / tab[i][enter];
                    if (ratio < min_ratio - 1e-12 ||
                        (std::abs(ratio - min_ratio) <= 1e-12 && basis[i] < basis[leave < m ? leave : i])) {
                        min_ratio = ratio;
                        leave = i;
                    }
                }
            }
            if (leave == m) return LpStatus::UNBOUNDED;
            pivot(leave, enter);
        }
        return LpStatus::ITERATION_LIMIT;
    };

    // Phase 1 if artificials exist
    if (num_art > 0) {
        for (size_t k = 0; k < num_art; ++k) tab[m][n + m + k] = 1.0;
        for (size_t i = 0; i < m; ++i) {
            if (basis[i] >= n + m) {
                for (size_t j = 0; j <= rhs_col; ++j) tab[m][j] -= tab[i][j];
            }
        }
        const LpStatus p1_status = run_phase(total_vars);
        if (p1_status != LpStatus::OPTIMAL) {
            res.status = p1_status;
            res.certificate = (p1_status == LpStatus::ITERATION_LIMIT)
                ? "Phase 1 iteration limit exceeded"
                : "Phase 1 unbounded";
            return res;
        }
        if (tab[m][rhs_col] < -1e-7) {
            res.status = LpStatus::INFEASIBLE;
            res.certificate = "Phase 1 objective > 0; no feasible point exists";
            return res;
        }
        // Pivot any remaining zero artificial vars out of basis
        for (size_t i = 0; i < m; ++i) {
            if (basis[i] >= n + m) {
                for (size_t j = 0; j < n + m; ++j) {
                    if (std::abs(tab[i][j]) > 1e-9) { pivot(i, j); break; }
                }
            }
        }
    }

    // Phase 2 objective: maximize c^T x => row m = -c^T x
    std::fill(tab[m].begin(), tab[m].end(), 0.0);
    for (size_t j = 0; j < n; ++j) tab[m][j] = -c[j];
    for (size_t i = 0; i < m; ++i) {
        if (basis[i] < n) {
            const double factor = tab[m][basis[i]];
            for (size_t j = 0; j <= n + m; ++j) tab[m][j] -= factor * tab[i][j];
            tab[m][rhs_col] -= factor * tab[i][rhs_col];
        }
    }
    res.status = run_phase(n + m);
    if (res.status == LpStatus::OPTIMAL) {
        res.x.assign(n, 0.0);
        for (size_t i = 0; i < m; ++i) {
            if (basis[i] < n) res.x[basis[i]] = std::max(0.0, tab[i][rhs_col]);
        }
        double obj = 0.0;
        for (size_t j = 0; j < n; ++j) obj += c[j] * res.x[j];
        res.objective = obj;
        double max_viol = 0.0;
        for (size_t i = 0; i < m; ++i) {
            double lhs = 0.0;
            for (size_t j = 0; j < n; ++j) lhs += A(i, j) * res.x[j];
            max_viol = std::max(max_viol, std::max(0.0, lhs - b[i]));
        }
        res.max_constraint_violation = max_viol;
        res.certificate = "Two-phase simplex optimal; max_violation=" + format_double(max_viol);
    } else if (res.status == LpStatus::ITERATION_LIMIT) {
        res.certificate = "LP iteration limit exceeded";
    } else {
        res.certificate = "LP is unbounded";
    }
    return res;
}

// ============================================================================
// Scientific Simulations
// ============================================================================
ProjectileResult simulate_projectile_drag(double v0, double angle_deg,
                                          double mass, double drag_k,
                                          double dt, double max_t, double g) {
    ProjectileResult res;
    const double rad = angle_deg * kPi / 180.0;
    OdeRhs rhs = [&](double, const std::vector<double>& y) {
        const double vx = y[2], vy = y[3];
        const double speed = std::hypot(vx, vy);
        const double inv_m = 1.0 / std::max(1e-9, mass);
        return std::vector<double>{vx, vy, -drag_k * speed * vx * inv_m, -g - drag_k * speed * vy * inv_m};
    };
    const int steps = std::max(1, static_cast<int>(max_t / dt));
    std::vector<double> y = {0.0, 0.0, v0 * std::cos(rad), v0 * std::sin(rad)};
    double t = 0.0;
    res.ts.push_back(t); res.xs.push_back(y[0]); res.ys.push_back(y[1]);
    for (int s = 0; s < steps; ++s) {
        const auto k1 = rhs(t, y);
        std::vector<double> tmp(4);
        for (size_t i = 0; i < 4; ++i) tmp[i] = y[i] + 0.5 * dt * k1[i];
        const auto k2 = rhs(t + 0.5 * dt, tmp);
        for (size_t i = 0; i < 4; ++i) tmp[i] = y[i] + 0.5 * dt * k2[i];
        const auto k3 = rhs(t + 0.5 * dt, tmp);
        for (size_t i = 0; i < 4; ++i) tmp[i] = y[i] + dt * k3[i];
        const auto k4 = rhs(t + dt, tmp);
        std::vector<double> yn(4);
        for (size_t i = 0; i < 4; ++i) yn[i] = y[i] + (dt / 6.0) * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
        res.max_height = std::max(res.max_height, yn[1]);
        if (s > 0 && yn[1] <= 0.0 && y[1] > 0.0) {
            const double frac = y[1] / (y[1] - yn[1]);
            res.flight_time = t + frac * dt;
            res.range = y[0] + frac * (yn[0] - y[0]);
            res.ts.push_back(res.flight_time);
            res.xs.push_back(res.range);
            res.ys.push_back(0.0);
            break;
        }
        y = std::move(yn);
        t += dt;
        res.ts.push_back(t); res.xs.push_back(y[0]); res.ys.push_back(y[1]);
        res.range = y[0]; res.flight_time = t;
    }
    return res;
}

OscillatorResult simulate_harmonic_oscillator(double x0, double v0,
                                              double k, double m, double damping,
                                              double dt, int steps) {
    OscillatorResult res;
    OdeRhs rhs = [&](double, const std::vector<double>& y) {
        return std::vector<double>{y[1], (-k * y[0] - damping * y[1]) / m};
    };
    const auto ode = solve_ode_rk4(rhs, 0.0, dt * steps, {x0, v0}, steps);
    res.ts = ode.ts;
    res.initial_energy = 0.5 * m * v0 * v0 + 0.5 * k * x0 * x0;
    for (const auto& y : ode.ys) {
        res.xs.push_back(y[0]);
        res.vs.push_back(y[1]);
        const double E = 0.5 * m * y[1] * y[1] + 0.5 * k * y[0] * y[0];
        if (std::abs(res.initial_energy) > 1e-15) {
            res.max_energy_drift_rel = std::max(res.max_energy_drift_rel,
                                                std::abs(E - res.initial_energy) / std::abs(res.initial_energy));
        }
        res.final_energy = E;
    }
    return res;
}

NBodyResult simulate_nbody_gravity(const std::vector<BodyState>& bodies,
                                   double G, double dt, int steps, double softening) {
    NBodyResult res;
    const size_t n = bodies.size();
    std::vector<BodyState> cur = bodies;
    const double eps2 = softening * softening;

    auto compute_acc = [&](const std::vector<BodyState>& bs) {
        std::vector<Vec3> acc(n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                const Vec3 r = bs[j].pos - bs[i].pos;
                const double dist2 = r.dot(r) + eps2;
                const double inv_d3 = 1.0 / (dist2 * std::sqrt(dist2));
                const Vec3 f = r * (G * inv_d3);
                acc[i] = acc[i] + f * bs[j].mass;
                acc[j] = acc[j] - f * bs[i].mass;
            }
        }
        return acc;
    };

    auto compute_energy = [&](const std::vector<BodyState>& bs) {
        double ke = 0.0, pe = 0.0;
        for (size_t i = 0; i < n; ++i) {
            ke += 0.5 * bs[i].mass * bs[i].vel.dot(bs[i].vel);
            for (size_t j = i + 1; j < n; ++j) {
                const Vec3 r = bs[j].pos - bs[i].pos;
                pe -= G * bs[i].mass * bs[j].mass / std::sqrt(r.dot(r) + eps2);
            }
        }
        return ke + pe;
    };

    res.initial_energy = compute_energy(cur);
    auto acc = compute_acc(cur);
    res.ts.reserve(static_cast<size_t>(steps) + 1);
    res.ts.push_back(0.0);
    // Symplectic Velocity Verlet for superior long-term energy conservation
    for (int s = 1; s <= steps; ++s) {
        for (size_t i = 0; i < n; ++i) {
            cur[i].vel = cur[i].vel + acc[i] * (0.5 * dt);
            cur[i].pos = cur[i].pos + cur[i].vel * dt;
        }
        acc = compute_acc(cur);
        for (size_t i = 0; i < n; ++i) {
            cur[i].vel = cur[i].vel + acc[i] * (0.5 * dt);
        }
        res.ts.push_back(dt * s);
    }
    res.final_energy = compute_energy(cur);
    res.energy_drift_rel = std::abs(res.final_energy - res.initial_energy) /
                           std::max(1e-12, std::abs(res.initial_energy));
    res.final_bodies = std::move(cur);
    return res;
}

Heat1DResult simulate_heat_1d(const std::vector<double>& u0,
                              double alpha, double dx, double dt, int steps) {
    Heat1DResult res;
    if (u0.size() < 3 || dx <= 0.0 || dt < 0.0 || alpha < 0.0) return res;
    res.r_cfl = alpha * dt / (dx * dx);
    res.stable = (res.r_cfl <= 0.5);
    std::vector<double> u = u0, un(u0.size());
    res.initial_sum = std::accumulate(u.begin(), u.end(), 0.0);
    // Preserve exact diffusion time scale alpha*dt/dx^2 via CFL-safe substepping
    // instead of silently clamping r (which would rescale physical time).
    const int n_sub = (res.r_cfl > 0.5)
        ? std::max(2, static_cast<int>(std::ceil(res.r_cfl / 0.45)))
        : 1;
    const double r = res.r_cfl / static_cast<double>(n_sub);
    for (int s = 0; s < steps; ++s) {
        for (int sub = 0; sub < n_sub; ++sub) {
            // Neumann (insulated) boundaries preserve total thermal energy exactly
            un[0] = u[0] + r * (u[1] - u[0]);
            for (size_t i = 1; i + 1 < u.size(); ++i) {
                un[i] = u[i] + r * (u[i + 1] - 2.0 * u[i] + u[i - 1]);
            }
            un.back() = u.back() + r * (u[u.size() - 2] - u.back());
            u.swap(un);
        }
    }
    res.final_sum = std::accumulate(u.begin(), u.end(), 0.0);
    res.conservation_error = std::abs(res.final_sum - res.initial_sum);
    res.u_final = std::move(u);
    return res;
}

SirResult simulate_sir_epidemic(double S0, double I0, double R0,
                                double beta, double gamma, double dt, int steps) {
    SirResult res;
    const double N = S0 + I0 + R0;
    if (N <= 0.0) return res;
    OdeRhs rhs = [&](double, const std::vector<double>& y) {
        const double inf = beta * y[0] * y[1] / N;
        const double rec = gamma * y[1];
        return std::vector<double>{-inf, inf - rec, rec};
    };
    const auto ode = solve_ode_rk4(rhs, 0.0, dt * steps, {S0, I0, R0}, steps);
    res.ts = ode.ts;
    for (size_t i = 0; i < ode.ys.size(); ++i) {
        const double s = ode.ys[i][0], inf = ode.ys[i][1], r = ode.ys[i][2];
        res.S.push_back(s); res.I.push_back(inf); res.R.push_back(r);
        if (inf > res.peak_infected) {
            res.peak_infected = inf;
            res.peak_time = ode.ts[i];
        }
        res.max_population_drift = std::max(res.max_population_drift, std::abs((s + inf + r) - N));
    }
    return res;
}

// ============================================================================
// Autonomous ComputeRegistry
// ============================================================================
std::vector<std::string> ComputeRegistry::list_capabilities() const {
    return {
        "expr", "rational", "simplify", "expand", "derivative",
        "autodiff_dual", "autodiff_tape", "equation", "poly_roots",
        "linear_system", "eigen", "qr", "integral", "ode_rk4", "ode_rk45",
        "units", "geometry", "stats", "csp", "lp_simplex", "optimize",
        "sim_projectile", "sim_oscillator", "sim_nbody", "sim_heat1d", "sim_sir"
    };
}

namespace {
std::string trim_sv(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}
} // namespace

std::optional<cognition::ComputeIR> ComputeRegistry::try_solve_autonomous(
    std::string_view query_or_json, uint32_t max_budget_ms) const {
    (void)max_budget_ms;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string q = trim_sv(query_or_json);
    if (q.empty()) return std::nullopt;

    auto finish = [&](cognition::ComputeIR ir) {
        const auto t1 = std::chrono::steady_clock::now();
        ir.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return std::optional<cognition::ComputeIR>(std::move(ir));
    };

    // JSON dispatch path
    if (q.front() == '{') {
        json::Value jv;
        if (!json::parse(q, jv) || !jv.is_object()) return std::nullopt;
        const std::string op = jv.get_string("op");
        cognition::ComputeIR ir;
        ir.input_expr = q;
        if (op == "units") {
            const double val = jv.get_double("value", 0.0);
            const auto res = convert_units(val, jv.get_string("from"), jv.get_string("to"));
            ir.kind = "units";
            ir.numeric_value = res.value;
            ir.units = jv.get_string("to");
            ir.verified = res.ok;
            ir.certificate = res.ok ? res.certificate : res.error;
            ir.result_text = res.ok ? (format_double(res.value) + " " + ir.units) : res.error;
            return finish(std::move(ir));
        }
        if (op == "derivative") {
            std::string err;
            auto e = parse_expr(jv.get_string("expr"), &err);
            if (!e) return std::nullopt;
            const std::string var = jv.get_string("var", "x");
            const int order = static_cast<int>(jv.get_int("order", 1));
            auto d = differentiate(e, var, order);
            ir.kind = "derivative";
            ir.canonical_expr = to_string(d);
            ir.latex_expr = to_latex(d);
            ir.result_text = ir.canonical_expr;
            ir.verified = true;
            ir.certificate = "d^" + std::to_string(order) + "/d" + var + "^" + std::to_string(order) +
                             "(" + to_string(e) + ") = " + ir.canonical_expr;
            return finish(std::move(ir));
        }
        if (op == "eval") {
            std::string err;
            auto e = parse_expr(jv.get_string("expr"), &err);
            if (!e) return std::nullopt;
            const auto se = simplify(e);
            const double v = eval(se, {}, &err);
            if (!err.empty()) return std::nullopt;
            ir.kind = "expr";
            ir.canonical_expr = to_string(se);
            ir.latex_expr = to_latex(se);
            ir.numeric_value = v;
            ir.result_text = format_double(v);
            ir.verified = std::isfinite(v);
            ir.certificate = ir.canonical_expr + " = " + ir.result_text;
            return finish(std::move(ir));
        }
        if (op == "n_queens") {
            const int n = static_cast<int>(jv.get_int("n", 8));
            const auto sol = CspSolver::solve_n_queens(n);
            ir.kind = "csp";
            ir.verified = sol.solved;
            ir.certificate = sol.note + " (nodes=" + std::to_string(sol.nodes_visited) + ")";
            std::ostringstream oss;
            oss << "[";
            for (size_t i = 0; i < sol.assignment.size(); ++i) {
                if (i > 0) oss << ",";
                oss << sol.assignment[i];
                ir.numeric_vector.push_back(static_cast<double>(sol.assignment[i]));
            }
            oss << "]";
            ir.result_text = oss.str();
            return finish(std::move(ir));
        }
        if (op == "stats" && jv.contains("values") && jv["values"].is_array()) {
            std::vector<double> xs;
            for (const auto& el : jv["values"].as_array()) xs.push_back(el.as_number());
            const auto st = describe_sample(xs);
            ir.kind = "stats";
            ir.numeric_value = st.mean;
            ir.numeric_vector = {st.mean, st.stddev, st.median, st.min, st.max};
            ir.verified = st.count > 0;
            std::ostringstream oss;
            oss << "n=" << st.count << " mean=" << format_double(st.mean)
                << " std=" << format_double(st.stddev) << " median=" << format_double(st.median);
            ir.result_text = oss.str();
            ir.certificate = ir.result_text;
            return finish(std::move(ir));
        }
        return std::nullopt;
    }

    // Natural-language / direct-expression dispatch
    // 1) Derivative: "diff <expr> wrt <var>"
    if (q.rfind("diff ", 0) == 0) {
        std::string body = q.substr(5);
        std::string var = "x";
        const size_t wp = body.find(" wrt ");
        if (wp != std::string::npos) {
            var = trim_sv(body.substr(wp + 5));
            body = trim_sv(body.substr(0, wp));
        }
        if (auto e = parse_expr(body)) {
            auto d = differentiate(e, var, 1);
            cognition::ComputeIR ir;
            ir.kind = "derivative";
            ir.input_expr = q;
            ir.canonical_expr = to_string(d);
            ir.latex_expr = to_latex(d);
            ir.result_text = ir.canonical_expr;
            ir.verified = true;
            ir.certificate = "symbolic diff wrt " + var;
            return finish(std::move(ir));
        }
    }

    // 2) Unit conversion: "convert <num> <from> to <to>" or "<num> <from> to <to>"
    {
        std::string uq = (q.rfind("convert ", 0) == 0) ? trim_sv(q.substr(8)) : q;
        const size_t to_pos = uq.find(" to ");
        if (to_pos != std::string::npos) {
            std::istringstream iss(uq.substr(0, to_pos));
            double val = 0.0;
            std::string from_u;
            std::string to_u = trim_sv(uq.substr(to_pos + 4));
            if ((iss >> val >> from_u) && !to_u.empty()) {
                const auto res = convert_units(val, from_u, to_u);
                if (res.ok) {
                    cognition::ComputeIR ir;
                    ir.kind = "units";
                    ir.input_expr = q;
                    ir.numeric_value = res.value;
                    ir.units = to_u;
                    ir.result_text = format_double(res.value) + " " + to_u;
                    ir.verified = true;
                    ir.certificate = res.certificate;
                    return finish(std::move(ir));
                }
            }
        }
    }

    // 3) Direct pure arithmetic / constant expression
    {
        std::string err;
        auto e = parse_expr(q, &err);
        if (e) {
            double v = 0.0;
            if (is_constant_expr(e, &v) && std::isfinite(v)) {
                cognition::ComputeIR ir;
                ir.kind = "expr";
                ir.input_expr = q;
                const auto se = simplify(e);
                ir.canonical_expr = to_string(se);
                ir.latex_expr = to_latex(se);
                ir.numeric_value = v;
                ir.result_text = format_double(v);
                ir.verified = true;
                ir.certificate = ir.canonical_expr + " = " + ir.result_text;
                return finish(std::move(ir));
            }
        }
    }

    return std::nullopt;
}

} // namespace yaver::compute
