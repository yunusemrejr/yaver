#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace yaver::json {

class Value {
public:
    enum class Type : uint8_t {
        Null = 0,
        Bool,
        Number,
        String,
        Array,
        Object,
    };

    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value>;

    Value() noexcept : type_(Type::Null) {}
    Value(std::nullptr_t) noexcept : type_(Type::Null) {}
    Value(bool b) noexcept : type_(Type::Bool), bool_val_(b) {}
    Value(int n) noexcept : type_(Type::Number), num_val_(static_cast<double>(n)) {}
    Value(long n) noexcept : type_(Type::Number), num_val_(static_cast<double>(n)) {}
    Value(long long n) noexcept : type_(Type::Number), num_val_(static_cast<double>(n)) {}
    Value(unsigned n) noexcept : type_(Type::Number), num_val_(static_cast<double>(n)) {}
    Value(unsigned long n) noexcept : type_(Type::Number), num_val_(static_cast<double>(n)) {}
    Value(unsigned long long n) noexcept : type_(Type::Number), num_val_(static_cast<double>(n)) {}
    Value(double d) noexcept : type_(std::isfinite(d) ? Type::Number : Type::Null),
                                num_val_(std::isfinite(d) ? d : 0.0) {}
    Value(const char* s) : type_(s ? Type::String : Type::Null), str_val_(s ? s : "") {}
    Value(std::string s) : type_(Type::String), str_val_(std::move(s)) {}
    Value(std::string_view sv) : type_(Type::String), str_val_(sv) {}
    Value(Array arr) : type_(Type::Array), arr_val_(std::move(arr)) {}
    Value(Object obj) : type_(Type::Object), obj_val_(std::move(obj)) {}

    static Value make_array() { return Value(Array{}); }
    static Value make_object() { return Value(Object{}); }

    Type type() const noexcept { return type_; }
    bool is_null() const noexcept { return type_ == Type::Null; }
    bool is_bool() const noexcept { return type_ == Type::Bool; }
    bool is_number() const noexcept { return type_ == Type::Number; }
    bool is_string() const noexcept { return type_ == Type::String; }
    bool is_array() const noexcept { return type_ == Type::Array; }
    bool is_object() const noexcept { return type_ == Type::Object; }

    bool as_bool(bool def = false) const noexcept {
        return type_ == Type::Bool ? bool_val_ : def;
    }
    double as_number(double def = 0.0) const noexcept {
        return type_ == Type::Number ? num_val_ : def;
    }
    int64_t as_int(int64_t def = 0) const noexcept {
        if (type_ != Type::Number || !std::isfinite(num_val_)) return def;
        if (num_val_ >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
            return std::numeric_limits<int64_t>::max();
        }
        if (num_val_ <= static_cast<double>(std::numeric_limits<int64_t>::min())) {
            return std::numeric_limits<int64_t>::min();
        }
        return static_cast<int64_t>(num_val_);
    }
    const std::string& as_string() const noexcept { return str_val_; }
    std::string& as_string_mut() {
        if (type_ != Type::String) {
            type_ = Type::String;
            str_val_.clear();
        }
        return str_val_;
    }
    const Array& as_array() const noexcept { return arr_val_; }
    Array& as_array_mut() {
        if (type_ != Type::Array) {
            type_ = Type::Array;
            arr_val_.clear();
        }
        return arr_val_;
    }
    const Object& as_object() const noexcept { return obj_val_; }
    Object& as_object_mut() {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_val_.clear();
        }
        return obj_val_;
    }

    void push_back(Value v) {
        if (type_ != Type::Array) {
            type_ = Type::Array;
            arr_val_.clear();
        }
        arr_val_.push_back(std::move(v));
    }

    bool contains(const std::string& key) const noexcept {
        return type_ == Type::Object && obj_val_.find(key) != obj_val_.end();
    }

    const Value& at(const std::string& key) const noexcept {
        static const Value kNull;
        if (type_ != Type::Object) return kNull;
        auto it = obj_val_.find(key);
        return it == obj_val_.end() ? kNull : it->second;
    }

    const Value& operator[](const std::string& key) const noexcept {
        return at(key);
    }

    Value& operator[](const std::string& key) {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_val_.clear();
        }
        return obj_val_[key];
    }

    Value& operator[](size_t idx) { return arr_val_.at(idx); }
    const Value& operator[](size_t idx) const {
        static const Value kNull;
        if (type_ != Type::Array || idx >= arr_val_.size()) return kNull;
        return arr_val_[idx];
    }

    std::string get_string(const std::string& key, std::string def = "") const {
        const Value& v = at(key);
        return v.is_string() ? v.str_val_ : std::move(def);
    }
    int64_t get_int(const std::string& key, int64_t def = 0) const noexcept {
        const Value& v = at(key);
        return v.is_number() ? v.as_int(def) : def;
    }
    double get_double(const std::string& key, double def = 0.0) const noexcept {
        const Value& v = at(key);
        return v.is_number() ? v.num_val_ : def;
    }
    bool get_bool(const std::string& key, bool def = false) const noexcept {
        const Value& v = at(key);
        return v.is_bool() ? v.bool_val_ : def;
    }

private:
    Type type_ = Type::Null;
    bool bool_val_ = false;
    double num_val_ = 0.0;
    std::string str_val_;
    Array arr_val_;
    Object obj_val_;
};

namespace detail {

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class Parser {
public:
    static constexpr int kMaxDepth = 128;

    explicit Parser(std::string_view input) noexcept : s_(input) {}

    bool parse_root(Value& out, std::string* err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            set_err(err, "unexpected trailing content at byte " + std::to_string(pos_));
            return false;
        }
        return true;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    static void set_err(std::string* err, const std::string& msg) {
        if (err) *err = msg;
    }

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_ + i]);
            uint32_t digit = 0;
            if (c >= '0' && c <= '9') digit = c - '0';
            else if (c >= 'a' && c <= 'f') digit = 10u + (c - 'a');
            else if (c >= 'A' && c <= 'F') digit = 10u + (c - 'A');
            else return false;
            val = (val << 4) | digit;
        }
        pos_ += 4;
        out = val;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            set_err(err, "expected '\"' at byte " + std::to_string(pos_));
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) {
                set_err(err, "unescaped control character in string at byte " + std::to_string(pos_ - 1));
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) {
                set_err(err, "unterminated escape sequence");
                return false;
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        set_err(err, "invalid \\uXXXX escape at byte " + std::to_string(pos_));
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            set_err(err, "missing low surrogate after high surrogate");
                            return false;
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                            set_err(err, "invalid low surrogate escape");
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        set_err(err, "unexpected lone low surrogate escape");
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    set_err(err, std::string("invalid escape '\\") + esc + "'");
                    return false;
            }
        }
        set_err(err, "unterminated string literal");
        return false;
    }

    bool parse_number(Value& out, std::string* err) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) {
            set_err(err, "incomplete number");
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                set_err(err, "leading zero in number");
                return false;
            }
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            set_err(err, "invalid number at byte " + std::to_string(start));
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                set_err(err, "missing fraction digits in number");
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                set_err(err, "missing exponent digits in number");
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }

        const std::string_view num_sv = s_.substr(start, pos_ - start);
        double d = 0.0;
        const auto res = std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), d);
        if (res.ec != std::errc() || res.ptr != num_sv.data() + num_sv.size() || !std::isfinite(d)) {
            set_err(err, "number out of range or invalid");
            return false;
        }
        out = Value(d);
        return true;
    }

    bool parse_value(Value& out, int depth, std::string* err) {
        if (depth > kMaxDepth) {
            set_err(err, "maximum JSON nesting depth exceeded");
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            set_err(err, "unexpected end of input");
            return false;
        }
        const char c = s_[pos_];
        if (c == 'n') {
            if (s_.substr(pos_, 4) == "null") {
                pos_ += 4;
                out = Value(nullptr);
                return true;
            }
            set_err(err, "invalid literal at byte " + std::to_string(pos_));
            return false;
        }
        if (c == 't') {
            if (s_.substr(pos_, 4) == "true") {
                pos_ += 4;
                out = Value(true);
                return true;
            }
            set_err(err, "invalid literal at byte " + std::to_string(pos_));
            return false;
        }
        if (c == 'f') {
            if (s_.substr(pos_, 5) == "false") {
                pos_ += 5;
                out = Value(false);
                return true;
            }
            set_err(err, "invalid literal at byte " + std::to_string(pos_));
            return false;
        }
        if (c == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out = Value(std::move(str));
            return true;
        }
        if (c == '[') {
            ++pos_;
            Value::Array arr;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                out = Value(std::move(arr));
                return true;
            }
            for (;;) {
                Value elem;
                if (!parse_value(elem, depth + 1, err)) return false;
                arr.push_back(std::move(elem));
                skip_ws();
                if (pos_ >= s_.size()) {
                    set_err(err, "unterminated array");
                    return false;
                }
                if (s_[pos_] == ']') {
                    ++pos_;
                    out = Value(std::move(arr));
                    return true;
                }
                if (s_[pos_] != ',') {
                    set_err(err, "expected ',' or ']' in array at byte " + std::to_string(pos_));
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '{') {
            ++pos_;
            Value::Object obj;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                out = Value(std::move(obj));
                return true;
            }
            for (;;) {
                skip_ws();
                std::string key;
                if (!parse_string(key, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') {
                    set_err(err, "expected ':' after object key at byte " + std::to_string(pos_));
                    return false;
                }
                ++pos_;
                Value val;
                if (!parse_value(val, depth + 1, err)) return false;
                obj.insert_or_assign(std::move(key), std::move(val));
                skip_ws();
                if (pos_ >= s_.size()) {
                    set_err(err, "unterminated object");
                    return false;
                }
                if (s_[pos_] == '}') {
                    ++pos_;
                    out = Value(std::move(obj));
                    return true;
                }
                if (s_[pos_] != ',') {
                    set_err(err, "expected ',' or '}' in object at byte " + std::to_string(pos_));
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        set_err(err, std::string("unexpected character '") + c + "' at byte " + std::to_string(pos_));
        return false;
    }
};

inline void escape_string(std::string& out, std::string_view sv) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (unsigned char c : sv) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0Fu]);
                    out.push_back(kHex[c & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

inline void dump_number(std::string& out, double d) {
    if (!std::isfinite(d)) {
        out += "null";
        return;
    }
    if (d == 0.0) {
        out.push_back('0');
        return;
    }
    if (d >= -9007199254740991.0 && d <= 9007199254740991.0 && std::trunc(d) == d) {
        char buf[32];
        const auto res = std::to_chars(buf, buf + sizeof(buf), static_cast<int64_t>(d));
        if (res.ec == std::errc()) {
            out.append(buf, static_cast<size_t>(res.ptr - buf));
            return;
        }
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), d);
    if (res.ec == std::errc()) {
        out.append(buf, static_cast<size_t>(res.ptr - buf));
    } else {
        out += "null";
    }
}

inline void dump_indent(std::string& out, int indent, int depth) {
    if (indent <= 0) return;
    out.push_back('\n');
    out.append(static_cast<size_t>(indent * depth), ' ');
}

inline void dump_value(std::string& out, const Value& v, int indent, int depth) {
    switch (v.type()) {
        case Value::Type::Null:
            out += "null";
            return;
        case Value::Type::Bool:
            out += v.as_bool() ? "true" : "false";
            return;
        case Value::Type::Number:
            dump_number(out, v.as_number());
            return;
        case Value::Type::String:
            escape_string(out, v.as_string());
            return;
        case Value::Type::Array: {
            const auto& arr = v.as_array();
            if (arr.empty()) {
                out += "[]";
                return;
            }
            out.push_back('[');
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_indent(out, indent, depth + 1);
                dump_value(out, arr[i], indent, depth + 1);
            }
            dump_indent(out, indent, depth);
            out.push_back(']');
            return;
        }
        case Value::Type::Object: {
            const auto& obj = v.as_object();
            if (obj.empty()) {
                out += "{}";
                return;
            }
            out.push_back('{');
            bool first = true;
            for (const auto& [k, val] : obj) {
                if (!first) out.push_back(',');
                first = false;
                dump_indent(out, indent, depth + 1);
                escape_string(out, k);
                out += (indent > 0) ? ": " : ":";
                dump_value(out, val, indent, depth + 1);
            }
            dump_indent(out, indent, depth);
            out.push_back('}');
            return;
        }
    }
}

} // namespace detail

inline bool parse(std::string_view input, Value& out, std::string* err = nullptr) {
    detail::Parser p(input);
    return p.parse_root(out, err);
}

inline Value parse_or_null(std::string_view input) {
    Value v;
    if (!parse(input, v, nullptr)) return Value(nullptr);
    return v;
}

inline std::string dump(const Value& v, int indent = 0) {
    std::string out;
    out.reserve(64);
    detail::dump_value(out, v, indent, 0);
    return out;
}

} // namespace yaver::json
