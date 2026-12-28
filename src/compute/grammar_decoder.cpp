#include "compute/grammar_decoder.hpp"
#include "tools/proc_util.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <limits>
#include <set>

namespace yaver::compute {

namespace {

inline bool is_json_ws(uint8_t c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline void bitset_set(std::array<uint64_t, 4>& b, uint8_t ch) noexcept {
    b[ch >> 6] |= (uint64_t{1} << (ch & 63));
}

inline bool bitset_get(const std::array<uint64_t, 4>& b, uint8_t ch) noexcept {
    return (b[ch >> 6] & (uint64_t{1} << (ch & 63))) != 0;
}

inline void bitset_set_range(std::array<uint64_t, 4>& b, uint8_t lo, uint8_t hi) noexcept {
    for (int c = lo; c <= hi; ++c) bitset_set(b, static_cast<uint8_t>(c));
}

inline void bitset_or(std::array<uint64_t, 4>& dst, const std::array<uint64_t, 4>& src) noexcept {
    for (size_t i = 0; i < 4; ++i) dst[i] |= src[i];
}

inline bool is_hex(uint8_t c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

} // namespace

// ============================================================================
// VocabMaskIndex
// ============================================================================
VocabMaskIndex::VocabMaskIndex(const yaver::YvrTokenizer* tokenizer) { build(tokenizer); }
VocabMaskIndex::VocabMaskIndex(const std::vector<std::string>& vocab_tokens) { build(vocab_tokens); }

uint16_t VocabMaskIndex::classify(std::string_view s, bool special) noexcept {
    if (special) return kTokSpecial;
    if (s.empty()) return kTokEmpty;
    uint16_t f = kTokNone;
    bool all_ws = true;
    bool all_digit = true;
    bool all_ident = true;
    bool str_safe = true;
    for (unsigned char c : s) {
        if (c == '{' || c == '}') f |= kTokStructBrace;
        if (c == '[' || c == ']') f |= kTokStructBrack;
        if (c == ':') f |= kTokColon;
        if (c == ',') f |= kTokComma;
        if (c == '"') f |= kTokQuote;
        if (!is_json_ws(c)) all_ws = false;
        if (!(c >= '0' && c <= '9')) all_digit = false;
        if (!(std::isalnum(c) || c == '_')) all_ident = false;
        if (c < 0x20 || c == '"' || c == '\\') str_safe = false;
    }
    if (all_ws) f |= kTokWhitespace;
    if (all_digit) f |= kTokDigit;
    if (all_ident) f |= kTokIdent;
    if (str_safe) f |= kTokStringSafe;
    return f;
}

void VocabMaskIndex::build(const yaver::YvrTokenizer* tokenizer) {
    tokens_.clear();
    flags_.clear();
    specials_.clear();
    for (auto& b : by_first_byte_) b.clear();
    if (!tokenizer || !tokenizer->is_loaded()) return;
    const uint32_t vs = tokenizer->vocab_size();
    tokens_.reserve(vs);
    flags_.reserve(vs);
    specials_.reserve(vs);
    for (uint32_t i = 0; i < vs; ++i) {
        const std::string_view sv = tokenizer->decode_token(static_cast<int32_t>(i));
        const bool sp = tokenizer->is_special_token(static_cast<int32_t>(i));
        tokens_.emplace_back(sv);
        specials_.push_back(sp ? 1 : 0);
        flags_.push_back(classify(sv, sp));
        if (!sp && !sv.empty()) {
            by_first_byte_[static_cast<uint8_t>(sv[0])].push_back(static_cast<int32_t>(i));
        }
    }
}

void VocabMaskIndex::build(const std::vector<std::string>& vocab_tokens) {
    tokens_ = vocab_tokens;
    flags_.clear();
    specials_.assign(tokens_.size(), 0);
    for (auto& b : by_first_byte_) b.clear();
    flags_.reserve(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) {
        const std::string_view sv = tokens_[i];
        flags_.push_back(classify(sv, false));
        if (!sv.empty()) {
            by_first_byte_[static_cast<uint8_t>(sv[0])].push_back(static_cast<int32_t>(i));
        }
    }
}

std::string_view VocabMaskIndex::token_bytes(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return {};
    return tokens_[static_cast<size_t>(id)];
}

uint16_t VocabMaskIndex::token_flags(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= flags_.size()) return kTokNone;
    return flags_[static_cast<size_t>(id)];
}

bool VocabMaskIndex::is_special(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= specials_.size()) return false;
    return specials_[static_cast<size_t>(id)] != 0;
}

// ============================================================================
// JsonSchema Builders
// ============================================================================
JsonSchema JsonSchema::make_object(std::vector<std::pair<std::string, JsonSchema>> props,
                                   std::vector<std::string> req, bool add_props) {
    JsonSchema s;
    s.type = Type::OBJECT;
    s.properties = std::move(props);
    s.required = std::move(req);
    s.additional_properties = add_props;
    return s;
}

JsonSchema JsonSchema::make_array(JsonSchema item_schema) {
    JsonSchema s;
    s.type = Type::ARRAY;
    s.items = std::make_shared<JsonSchema>(std::move(item_schema));
    return s;
}

JsonSchema JsonSchema::make_string(std::vector<std::string> enums) {
    JsonSchema s;
    s.type = Type::STRING;
    s.enum_values = std::move(enums);
    return s;
}

JsonSchema JsonSchema::make_number() {
    JsonSchema s;
    s.type = Type::NUMBER;
    return s;
}

JsonSchema JsonSchema::make_integer() {
    JsonSchema s;
    s.type = Type::INTEGER;
    return s;
}

JsonSchema JsonSchema::make_boolean() {
    JsonSchema s;
    s.type = Type::BOOLEAN;
    return s;
}

JsonSchema JsonSchema::make_null() {
    JsonSchema s;
    s.type = Type::NULL_TYPE;
    return s;
}

JsonSchema JsonSchema::tool_call_schema(const std::vector<std::string>& allowed_tools) {
    return make_object(
        {
            {"tool", make_string(allowed_tools)},
            {"args", make_object({}, {}, true)}
        },
        {"tool", "args"},
        false);
}

// ============================================================================
// JsonSchemaConstraint (Incremental Byte-Level PDA)
// ============================================================================
JsonSchemaConstraint::JsonSchemaConstraint(JsonSchema schema,
                                           std::shared_ptr<const VocabMaskIndex> vocab)
    : root_schema_(std::move(schema)), vocab_(std::move(vocab)) {
    compile_schema(root_schema_, -1);
    reset();
}

void JsonSchemaConstraint::compile_schema(const JsonSchema& s, int32_t parent) {
    const int32_t id = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(SchemaNode{});
    nodes_[id].schema = &s;
    nodes_[id].parent = parent;
    if (s.type == JsonSchema::Type::OBJECT) {
        for (size_t i = 0; i < s.properties.size(); ++i) {
            const int32_t child_id = static_cast<int32_t>(nodes_.size());
            nodes_[id].prop_ids[s.properties[i].first] = child_id;
            compile_schema(s.properties[i].second, id);
        }
        for (const auto& req_name : s.required) {
            for (size_t i = 0; i < s.properties.size(); ++i) {
                if (s.properties[i].first == req_name) {
                    nodes_[id].req_prop_indices.push_back(static_cast<int32_t>(i));
                    break;
                }
            }
        }
    } else if (s.type == JsonSchema::Type::ARRAY && s.items) {
        nodes_[id].item_id = static_cast<int32_t>(nodes_.size());
        compile_schema(*s.items, id);
    }
}

void JsonSchemaConstraint::reset() {
    state_ = PdaState{};
    Frame root;
    root.kind = FrameKind::ExpectValue;
    root.schema_id = 0;
    state_.stack.push_back(std::move(root));
}

bool JsonSchemaConstraint::can_close_object(const Frame& f) const noexcept {
    const SchemaNode& sn = nodes_[f.schema_id];
    for (int32_t req_idx : sn.req_prop_indices) {
        if (req_idx >= 0 && !f.is_seen(static_cast<size_t>(req_idx))) return false;
    }
    return true;
}

uint32_t JsonSchemaConstraint::count_unseen_required(const Frame& f) const noexcept {
    const SchemaNode& sn = nodes_[f.schema_id];
    uint32_t cnt = 0;
    for (int32_t req_idx : sn.req_prop_indices) {
        if (req_idx >= 0 && !f.is_seen(static_cast<size_t>(req_idx))) ++cnt;
    }
    return cnt;
}

bool JsonSchemaConstraint::is_key_allowed(const Frame& f, std::string_view key) const {
    const JsonSchema& s = *nodes_[f.schema_id].schema;
    for (size_t i = 0; i < s.properties.size(); ++i) {
        if (s.properties[i].first == key) {
            if (f.is_seen(i)) return false; // duplicate key
            return true;
        }
    }
    return s.additional_properties;
}

int32_t JsonSchemaConstraint::find_prop_schema(uint32_t obj_schema_id, std::string_view key) const {
    const SchemaNode& sn = nodes_[obj_schema_id];
    auto it = sn.prop_ids.find(std::string(key));
    if (it != sn.prop_ids.end()) return it->second;
    return -1; // additional property: unconstrained
}

bool JsonSchemaConstraint::has_prefix_match_in_enum(uint32_t schema_id,
                                                    std::string_view prefix,
                                                    bool exact) const {
    const JsonSchema& s = *nodes_[schema_id].schema;
    if (s.enum_values.empty()) return true;
    for (const auto& ev : s.enum_values) {
        if (exact) {
            if (ev == prefix) return true;
        } else {
            if (ev.size() >= prefix.size() && ev.compare(0, prefix.size(), prefix) == 0) return true;
        }
    }
    return false;
}

bool JsonSchemaConstraint::has_prefix_match_in_keys(const Frame& f,
                                                    std::string_view prefix,
                                                    bool exact) const {
    const JsonSchema& s = *nodes_[f.schema_id].schema;
    if (s.additional_properties) return true;
    for (size_t i = 0; i < s.properties.size(); ++i) {
        if (f.is_seen(i)) continue;
        const std::string& k = s.properties[i].first;
        if (exact) {
            if (k == prefix) return true;
        } else {
            if (k.size() >= prefix.size() && k.compare(0, prefix.size(), prefix) == 0) return true;
        }
    }
    return false;
}

bool JsonSchemaConstraint::advance_after_value(PdaState& st) const {
    st.stack.pop_back();
    if (st.stack.empty()) {
        st.completed = true;
        return true;
    }
    Frame& parent = st.stack.back();
    if (parent.kind == FrameKind::InObjectAfterKey) {
        // Mark property seen
        const JsonSchema& ps = *nodes_[parent.schema_id].schema;
        for (size_t i = 0; i < ps.properties.size(); ++i) {
            if (ps.properties[i].first == parent.active_key) {
                parent.mark_seen(i);
                break;
            }
        }
        parent.active_key.clear();
        parent.kind = FrameKind::InObjectAfterValue;
        return true;
    }
    if (parent.kind == FrameKind::InArrayStart) {
        parent.kind = FrameKind::InArrayAfterValue;
        return true;
    }
    if (parent.kind == FrameKind::InArrayAfterValue) {
        return true;
    }
    st.failed = true;
    return false;
}

bool JsonSchemaConstraint::step_byte(PdaState& st, uint8_t ch) const {
    if (st.failed) return false;
    if (st.completed) {
        if (is_json_ws(ch)) return true;
        st.failed = true;
        return false;
    }
    if (st.stack.empty()) { st.failed = true; return false; }

    Frame& top = st.stack.back();
    const bool is_unconstrained = (top.schema_id == UINT32_MAX);
    const JsonSchema* sc = is_unconstrained ? nullptr : nodes_[top.schema_id].schema;

    switch (top.kind) {
        case FrameKind::Done:
            if (is_json_ws(ch)) return true;
            st.failed = true;
            return false;

        case FrameKind::ExpectValue: {
            if (is_json_ws(ch)) return true;
            auto allow_type = [&](JsonSchema::Type t) { return is_unconstrained || sc->type == t; };
            if (ch == '{' && allow_type(JsonSchema::Type::OBJECT)) {
                top.kind = FrameKind::InObjectStart;
                top.seen_mask = 0;
                return true;
            }
            if (ch == '[' && allow_type(JsonSchema::Type::ARRAY)) {
                top.kind = FrameKind::InArrayStart;
                return true;
            }
            if (ch == '"' && allow_type(JsonSchema::Type::STRING)) {
                top.kind = FrameKind::InString;
                top.flags = (!is_unconstrained && !sc->enum_values.empty()) ? 4u : 0u;
                top.buf.clear();
                return true;
            }
            if ((ch == '-' || (ch >= '0' && ch <= '9')) &&
                (allow_type(JsonSchema::Type::NUMBER) || allow_type(JsonSchema::Type::INTEGER))) {
                top.kind = FrameKind::InNumber;
                top.flags = (!is_unconstrained && sc->type == JsonSchema::Type::INTEGER) ? 1u : 0u;
                if (ch == '-') top.num_phase = 1;       // after '-'
                else if (ch == '0') top.num_phase = 2;  // after leading '0'
                else top.num_phase = 3;                 // in int digits
                return true;
            }
            if ((ch == 't' || ch == 'f') && allow_type(JsonSchema::Type::BOOLEAN)) {
                top.kind = FrameKind::InLiteral;
                top.buf = (ch == 't') ? "true" : "false";
                top.sub_pos = 1;
                return true;
            }
            if (ch == 'n' && allow_type(JsonSchema::Type::NULL_TYPE)) {
                top.kind = FrameKind::InLiteral;
                top.buf = "null";
                top.sub_pos = 1;
                return true;
            }
            st.failed = true;
            return false;
        }

        case FrameKind::InObjectStart:
            if (is_json_ws(ch)) return true;
            if (ch == '}' && (is_unconstrained || can_close_object(top))) {
                return advance_after_value(st);
            }
            if (ch == '"') {
                top.kind = FrameKind::InObjectKey;
                top.buf.clear();
                return true;
            }
            st.failed = true;
            return false;

        case FrameKind::InObjectKey:
            if (ch == '"') {
                if (!is_unconstrained && !has_prefix_match_in_keys(top, top.buf, true)) {
                    st.failed = true;
                    return false;
                }
                if (!is_unconstrained && !is_key_allowed(top, top.buf)) {
                    st.failed = true;
                    return false;
                }
                top.active_key = std::move(top.buf);
                top.buf.clear();
                top.kind = FrameKind::InObjectAfterKey;
                top.sub_pos = 0; // 0 = expect ':', 1 = after ':'
                return true;
            }
            if (ch < 0x20 || ch == '\\') {
                // Keep object keys simple/un-escaped for clean matching
                st.failed = true;
                return false;
            }
            top.buf.push_back(static_cast<char>(ch));
            if (!is_unconstrained && !has_prefix_match_in_keys(top, top.buf, false)) {
                st.failed = true;
                return false;
            }
            return true;

        case FrameKind::InObjectAfterKey:
            if (is_json_ws(ch)) return true;
            if (top.sub_pos == 0) {
                if (ch != ':') { st.failed = true; return false; }
                top.sub_pos = 1;
                return true;
            }
            {
                const uint32_t child_id = is_unconstrained
                                              ? UINT32_MAX
                                              : static_cast<uint32_t>(find_prop_schema(top.schema_id, top.active_key));
                Frame val_f;
                val_f.kind = FrameKind::ExpectValue;
                val_f.schema_id = child_id;
                st.stack.push_back(std::move(val_f));
                return step_byte(st, ch);
            }

        case FrameKind::InObjectAfterValue:
            if (is_json_ws(ch)) return true;
            if (ch == '}' && (is_unconstrained || can_close_object(top))) {
                return advance_after_value(st);
            }
            if (ch == ',') {
                top.kind = FrameKind::InObjectStart; // wait for next key
                // After ',', '}' is NOT allowed! Use sub_pos flag to track
                top.sub_pos = 99;
                // Actually handle by transitioning directly to a state disallowing '}'
                st.failed = false;
                top.kind = FrameKind::InObjectKey;
                top.flags = 8u; // bit 3: expecting opening '"' of next key
                top.buf.clear();
                return true;
            }
            st.failed = true;
            return false;

        case FrameKind::InArrayStart:
            if (is_json_ws(ch)) return true;
            if (ch == ']') return advance_after_value(st);
            {
                const uint32_t item_id = (is_unconstrained || nodes_[top.schema_id].item_id < 0)
                                             ? UINT32_MAX
                                             : static_cast<uint32_t>(nodes_[top.schema_id].item_id);
                Frame val_f;
                val_f.kind = FrameKind::ExpectValue;
                val_f.schema_id = item_id;
                st.stack.push_back(std::move(val_f));
                return step_byte(st, ch);
            }

        case FrameKind::InArrayAfterValue:
            if (is_json_ws(ch)) return true;
            if (ch == ']') return advance_after_value(st);
            if (ch == ',') {
                const uint32_t item_id = (is_unconstrained || nodes_[top.schema_id].item_id < 0)
                                             ? UINT32_MAX
                                             : static_cast<uint32_t>(nodes_[top.schema_id].item_id);
                Frame val_f;
                val_f.kind = FrameKind::ExpectValue;
                val_f.schema_id = item_id;
                st.stack.push_back(std::move(val_f));
                return true;
            }
            st.failed = true;
            return false;

        case FrameKind::InString:
            if (ch == '"') {
                if ((top.flags & 4u) != 0 && !has_prefix_match_in_enum(top.schema_id, top.buf, true)) {
                    st.failed = true;
                    return false;
                }
                return advance_after_value(st);
            }
            if (ch < 0x20) { st.failed = true; return false; }
            if (ch == '\\') {
                if ((top.flags & 4u) != 0) { st.failed = true; return false; }
                top.kind = FrameKind::InStringEscape;
                return true;
            }
            if ((top.flags & 4u) != 0) {
                top.buf.push_back(static_cast<char>(ch));
                if (!has_prefix_match_in_enum(top.schema_id, top.buf, false)) {
                    st.failed = true;
                    return false;
                }
            }
            return true;

        case FrameKind::InStringEscape:
            if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' ||
                ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
                top.kind = FrameKind::InString;
                return true;
            }
            if (ch == 'u') {
                top.kind = FrameKind::InStringUnicode;
                top.sub_pos = 0;
                return true;
            }
            st.failed = true;
            return false;

        case FrameKind::InStringUnicode:
            if (!is_hex(ch)) { st.failed = true; return false; }
            if (++top.sub_pos == 4) top.kind = FrameKind::InString;
            return true;

        case FrameKind::InNumber: {
            const bool int_only = (top.flags & 1u) != 0;
            // Phases: 1=after '-', 2=after leading '0', 3=int digits, 4=after '.', 5=frac digits,
            //         6=after 'e/E', 7=after exp sign, 8=exp digits
            switch (top.num_phase) {
                case 1:
                    if (ch == '0') { top.num_phase = 2; return true; }
                    if (ch >= '1' && ch <= '9') { top.num_phase = 3; return true; }
                    st.failed = true; return false;
                case 2:
                    if (!int_only && ch == '.') { top.num_phase = 4; return true; }
                    if (!int_only && (ch == 'e' || ch == 'E')) { top.num_phase = 6; return true; }
                    break;
                case 3:
                    if (ch >= '0' && ch <= '9') return true;
                    if (!int_only && ch == '.') { top.num_phase = 4; return true; }
                    if (!int_only && (ch == 'e' || ch == 'E')) { top.num_phase = 6; return true; }
                    break;
                case 4:
                    if (ch >= '0' && ch <= '9') { top.num_phase = 5; return true; }
                    st.failed = true; return false;
                case 5:
                    if (ch >= '0' && ch <= '9') return true;
                    if (ch == 'e' || ch == 'E') { top.num_phase = 6; return true; }
                    break;
                case 6:
                    if (ch == '+' || ch == '-') { top.num_phase = 7; return true; }
                    if (ch >= '0' && ch <= '9') { top.num_phase = 8; return true; }
                    st.failed = true; return false;
                case 7:
                    if (ch >= '0' && ch <= '9') { top.num_phase = 8; return true; }
                    st.failed = true; return false;
                case 8:
                    if (ch >= '0' && ch <= '9') return true;
                    break;
                default:
                    st.failed = true; return false;
            }
            // Terminate number and replay delimiter byte on parent!
            if (!advance_after_value(st)) return false;
            return step_byte(st, ch);
        }

        case FrameKind::InLiteral:
            if (top.sub_pos < top.buf.size() && static_cast<char>(ch) == top.buf[top.sub_pos]) {
                if (++top.sub_pos == top.buf.size()) return advance_after_value(st);
                return true;
            }
            st.failed = true;
            return false;
    }
    st.failed = true;
    return false;
}

void JsonSchemaConstraint::compute_allowed_first_bytes(const PdaState& st,
                                                       std::array<uint64_t, 4>& bits) const {
    bits.fill(0);
    if (st.failed) return;
    if (st.completed) {
        bitset_set(bits, ' '); bitset_set(bits, '\t');
        bitset_set(bits, '\r'); bitset_set(bits, '\n');
        return;
    }
    if (st.stack.empty()) return;
    const Frame& top = st.stack.back();
    const bool is_unconstrained = (top.schema_id == UINT32_MAX);
    const JsonSchema* sc = is_unconstrained ? nullptr : nodes_[top.schema_id].schema;

    auto allow_ws = [&]() {
        bitset_set(bits, ' '); bitset_set(bits, '\t');
        bitset_set(bits, '\r'); bitset_set(bits, '\n');
    };

    switch (top.kind) {
        case FrameKind::Done: allow_ws(); break;
        case FrameKind::ExpectValue:
            allow_ws();
            if (is_unconstrained || sc->type == JsonSchema::Type::OBJECT) bitset_set(bits, '{');
            if (is_unconstrained || sc->type == JsonSchema::Type::ARRAY) bitset_set(bits, '[');
            if (is_unconstrained || sc->type == JsonSchema::Type::STRING) bitset_set(bits, '"');
            if (is_unconstrained || sc->type == JsonSchema::Type::NUMBER || sc->type == JsonSchema::Type::INTEGER) {
                bitset_set(bits, '-');
                bitset_set_range(bits, '0', '9');
            }
            if (is_unconstrained || sc->type == JsonSchema::Type::BOOLEAN) {
                bitset_set(bits, 't'); bitset_set(bits, 'f');
            }
            if (is_unconstrained || sc->type == JsonSchema::Type::NULL_TYPE) bitset_set(bits, 'n');
            break;
        case FrameKind::InObjectStart:
            allow_ws();
            if (is_unconstrained || can_close_object(top)) bitset_set(bits, '}');
            bitset_set(bits, '"');
            break;
        case FrameKind::InObjectKey:
            if ((top.flags & 8u) != 0) {
                allow_ws();
                bitset_set(bits, '"');
            } else {
                bitset_set_range(bits, 0x20, 0xFF);
                bits[('\\' >> 6)] &= ~(uint64_t{1} << ('\\' & 63));
            }
            break;
        case FrameKind::InObjectAfterKey:
            allow_ws();
            if (top.sub_pos == 0) bitset_set(bits, ':');
            else {
                // Delegate to value byte allowance
                PdaState tmp;
                Frame vf;
                vf.kind = FrameKind::ExpectValue;
                vf.schema_id = is_unconstrained
                                   ? UINT32_MAX
                                   : static_cast<uint32_t>(find_prop_schema(top.schema_id, top.active_key));
                tmp.stack.push_back(std::move(vf));
                compute_allowed_first_bytes(tmp, bits);
            }
            break;
        case FrameKind::InObjectAfterValue:
            allow_ws();
            if (is_unconstrained || can_close_object(top)) bitset_set(bits, '}');
            bitset_set(bits, ',');
            break;
        case FrameKind::InArrayStart: {
            allow_ws();
            bitset_set(bits, ']');
            std::array<uint64_t, 4> vb{};
            PdaState tmp;
            Frame vf;
            vf.kind = FrameKind::ExpectValue;
            vf.schema_id = (is_unconstrained || nodes_[top.schema_id].item_id < 0)
                               ? UINT32_MAX
                               : static_cast<uint32_t>(nodes_[top.schema_id].item_id);
            tmp.stack.push_back(std::move(vf));
            compute_allowed_first_bytes(tmp, vb);
            bitset_or(bits, vb);
            break;
        }
        case FrameKind::InArrayAfterValue:
            allow_ws();
            bitset_set(bits, ']');
            bitset_set(bits, ',');
            break;
        case FrameKind::InString:
            bitset_set_range(bits, 0x20, 0xFF);
            break;
        case FrameKind::InStringEscape:
            for (char ch : std::string_view("\"\\/bfnrtu")) bitset_set(bits, static_cast<uint8_t>(ch));
            break;
        case FrameKind::InStringUnicode:
            bitset_set_range(bits, '0', '9');
            bitset_set_range(bits, 'a', 'f');
            bitset_set_range(bits, 'A', 'F');
            break;
        case FrameKind::InNumber:
            bitset_set_range(bits, 0x09, 0xFF);
            break;
        case FrameKind::InLiteral:
            if (top.sub_pos < top.buf.size()) bitset_set(bits, static_cast<uint8_t>(top.buf[top.sub_pos]));
            break;
    }
}

bool JsonSchemaConstraint::is_state_complete(const PdaState& st) const noexcept {
    if (st.failed) return false;
    if (st.completed) return true;
    if (st.stack.size() == 1 && st.stack[0].kind == FrameKind::InNumber) {
        const uint32_t p = st.stack[0].num_phase;
        return p == 2 || p == 3 || p == 5 || p == 8;
    }
    return false;
}

bool JsonSchemaConstraint::can_accept_bytes(std::string_view bytes) const {
    if (bytes.empty()) return false;
    PdaState sim = state_;
    for (unsigned char ch : bytes) {
        // Handle flag 8 (post-comma expecting opening '"' of next key)
        if (!sim.stack.empty() && sim.stack.back().kind == FrameKind::InObjectKey &&
            (sim.stack.back().flags & 8u) != 0) {
            if (is_json_ws(ch)) continue;
            if (ch == '"') {
                sim.stack.back().flags &= ~8u;
                sim.stack.back().buf.clear();
                continue;
            }
            return false;
        }
        if (!step_byte(sim, ch)) return false;
    }
    return !sim.failed;
}

bool JsonSchemaConstraint::accept_bytes(std::string_view bytes) {
    if (bytes.empty()) return false;
    PdaState sim = state_;
    for (unsigned char ch : bytes) {
        if (!sim.stack.empty() && sim.stack.back().kind == FrameKind::InObjectKey &&
            (sim.stack.back().flags & 8u) != 0) {
            if (is_json_ws(ch)) continue;
            if (ch == '"') {
                sim.stack.back().flags &= ~8u;
                sim.stack.back().buf.clear();
                continue;
            }
            return false;
        }
        if (!step_byte(sim, ch)) return false;
    }
    state_ = std::move(sim);
    return true;
}

size_t JsonSchemaConstraint::mask_logits(float* logits, size_t vocab_size) const {
    if (!logits || !vocab_) return 0;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t n = std::min(vocab_size, vocab_->vocab_size());

    std::array<uint64_t, 4> allow_first{};
    compute_allowed_first_bytes(state_, allow_first);
    const bool in_free_string = !state_.stack.empty() &&
                                state_.stack.back().kind == FrameKind::InString &&
                                (state_.stack.back().flags & 4u) == 0;

    size_t allowed = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = static_cast<int32_t>(i);
        if (vocab_->is_special(tid)) {
            logits[i] = neg_inf;
            continue;
        }
        const std::string_view tok = vocab_->token_bytes(tid);
        if (tok.empty()) {
            logits[i] = neg_inf;
            continue;
        }
        const uint8_t b0 = static_cast<uint8_t>(tok[0]);
        if (!bitset_get(allow_first, b0)) {
            logits[i] = neg_inf;
            continue;
        }
        if (in_free_string && (vocab_->token_flags(tid) & kTokStringSafe) != 0) {
            ++allowed;
            continue;
        }
        if (can_accept_bytes(tok)) {
            ++allowed;
        } else {
            logits[i] = neg_inf;
        }
    }
    for (size_t i = n; i < vocab_size; ++i) {
        logits[i] = neg_inf;
    }
    return allowed;
}

std::optional<std::string> JsonSchemaConstraint::forced_next_key_or_literal() const {
    if (state_.failed || state_.completed || state_.stack.empty()) return std::nullopt;
    const Frame& top = state_.stack.back();
    if (top.kind == FrameKind::InLiteral && top.sub_pos < top.buf.size()) {
        return top.buf.substr(top.sub_pos);
    }
    if (top.kind == FrameKind::InObjectAfterKey && top.sub_pos == 0) {
        return std::string(":");
    }
    if (top.kind == FrameKind::InObjectStart && top.schema_id != UINT32_MAX) {
        const JsonSchema& s = *nodes_[top.schema_id].schema;
        if (!s.additional_properties && s.properties.size() == 1 && count_unseen_required(top) == 1) {
            return "\"" + s.properties[0].first + "\":";
        }
    }
    if (top.kind == FrameKind::ExpectValue && top.schema_id != UINT32_MAX) {
        const JsonSchema& s = *nodes_[top.schema_id].schema;
        if (s.type == JsonSchema::Type::NULL_TYPE) return std::string("null");
    }
    return std::nullopt;
}

int32_t JsonSchemaConstraint::forced_next_token() const noexcept {
    if (!vocab_ || state_.failed || state_.completed) return -1;
    try {
        // Fast path: exact forced continuation string exists in vocab
        if (auto forced = forced_next_key_or_literal()) {
            for (uint8_t b0 = static_cast<uint8_t>((*forced)[0]);;) {
                for (int32_t tid : vocab_->tokens_starting_with(b0)) {
                    if (vocab_->token_bytes(tid) == *forced) return tid;
                }
                break;
            }
        }
        // General path: check if exactly one non-whitespace token is valid
        std::array<uint64_t, 4> allow_first{};
        compute_allowed_first_bytes(state_, allow_first);
        int32_t only_tid = -1;
        for (size_t b = 0; b < 256; ++b) {
            if (!bitset_get(allow_first, static_cast<uint8_t>(b))) continue;
            if (is_json_ws(static_cast<uint8_t>(b))) continue;
            for (int32_t tid : vocab_->tokens_starting_with(static_cast<uint8_t>(b))) {
                const std::string_view tok = vocab_->token_bytes(tid);
                if (can_accept_bytes(tok)) {
                    if (only_tid >= 0) return -1;
                    only_tid = tid;
                }
            }
        }
        return only_tid;
    } catch (...) {
        return -1;
    }
}

bool JsonSchemaConstraint::accept(int32_t token_id) {
    if (!vocab_) return false;
    return accept_bytes(vocab_->token_bytes(token_id));
}

bool JsonSchemaConstraint::is_complete() const noexcept {
    return is_state_complete(state_);
}

cognition::ConstraintSnapshot JsonSchemaConstraint::snapshot() const {
    cognition::ConstraintSnapshot snap;
    snap.state_id = (state_.failed ? 1ULL : 0ULL) | (state_.completed ? 2ULL : 0ULL);
    snap.depth = static_cast<uint32_t>(state_.stack.size());
    snap.cursor = 0;
    // Serialize frames into snap.stack + snap.partial_token (length-prefixed strings)
    snap.stack.push_back(static_cast<uint32_t>(state_.stack.size()));
    for (const auto& f : state_.stack) {
        snap.stack.push_back(static_cast<uint32_t>(f.kind));
        snap.stack.push_back(f.schema_id);
        snap.stack.push_back(f.sub_pos);
        snap.stack.push_back(f.num_phase);
        snap.stack.push_back(f.flags);
        snap.stack.push_back(static_cast<uint32_t>(f.seen_mask & 0xFFFFFFFFu));
        snap.stack.push_back(static_cast<uint32_t>(f.seen_mask >> 32));
        snap.stack.push_back(static_cast<uint32_t>(f.buf.size()));
        snap.stack.push_back(static_cast<uint32_t>(f.active_key.size()));
        snap.stack.push_back(static_cast<uint32_t>(f.seen_extra.size()));
        for (uint64_t w : f.seen_extra) {
            snap.stack.push_back(static_cast<uint32_t>(w & 0xFFFFFFFFu));
            snap.stack.push_back(static_cast<uint32_t>(w >> 32));
        }
        snap.partial_token.append(f.buf);
        snap.partial_token.append(f.active_key);
    }
    return snap;
}

void JsonSchemaConstraint::restore(const cognition::ConstraintSnapshot& snap) {
    state_ = PdaState{};
    state_.failed = (snap.state_id & 1ULL) != 0;
    state_.completed = (snap.state_id & 2ULL) != 0;
    if (snap.stack.empty()) {
        reset();
        return;
    }
    const uint32_t nframes = snap.stack[0];
    size_t idx = 1;
    size_t str_pos = 0;
    state_.stack.reserve(nframes);
    for (uint32_t i = 0; i < nframes && idx + 10 <= snap.stack.size(); ++i) {
        Frame f;
        f.kind = static_cast<FrameKind>(snap.stack[idx++]);
        f.schema_id = snap.stack[idx++];
        f.sub_pos = snap.stack[idx++];
        f.num_phase = snap.stack[idx++];
        f.flags = snap.stack[idx++];
        const uint64_t lo = snap.stack[idx++];
        const uint64_t hi = snap.stack[idx++];
        f.seen_mask = lo | (hi << 32);
        const uint32_t blen = snap.stack[idx++];
        const uint32_t klen = snap.stack[idx++];
        const uint32_t n_extra = snap.stack[idx++];
        if (idx + static_cast<size_t>(n_extra) * 2 <= snap.stack.size()) {
            f.seen_extra.resize(n_extra);
            for (uint32_t w = 0; w < n_extra; ++w) {
                const uint64_t elo = snap.stack[idx++];
                const uint64_t ehi = snap.stack[idx++];
                f.seen_extra[w] = elo | (ehi << 32);
            }
        }
        if (str_pos + blen + klen <= snap.partial_token.size()) {
            f.buf = snap.partial_token.substr(str_pos, blen);
            str_pos += blen;
            f.active_key = snap.partial_token.substr(str_pos, klen);
            str_pos += klen;
        }
        state_.stack.push_back(std::move(f));
    }
}

// ============================================================================
// EbnfGrammarConstraint
// ============================================================================
namespace {
class EbnfParser {
public:
    explicit EbnfParser(std::string_view src) noexcept : s_(src) {}

    struct RawRule {
        std::string name;
        std::vector<std::vector<std::string>> dummy; // unused
    };

    bool skip_ws_comments() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { ++pos_; continue; }
            if (c == '#') {
                while (pos_ < s_.size() && s_[pos_] != '\n') ++pos_;
                continue;
            }
            if (c == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '/') {
                pos_ += 2;
                while (pos_ < s_.size() && s_[pos_] != '\n') ++pos_;
                continue;
            }
            break;
        }
        return true;
    }

    void skip_hws() noexcept {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t')) ++pos_;
    }

    bool parse_ident(std::string& out) {
        skip_hws();
        const size_t st = pos_;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (std::isalnum(c) || c == '_' || c == '-') ++pos_;
            else break;
        }
        if (pos_ == st) return false;
        out = std::string(s_.substr(st, pos_ - st));
        return true;
    }

    bool parse_terminal(std::string& out, std::string* err) {
        const char q = s_[pos_++];
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == q) return true;
            if (c == '\\' && pos_ < s_.size()) {
                char e = s_[pos_++];
                switch (e) {
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "unterminated string literal in EBNF";
        return false;
    }

    bool parse_char_class(std::array<uint64_t, 4>& bits, std::string* err) {
        ++pos_; // skip '['
        bits.fill(0);
        bool neg = false;
        if (pos_ < s_.size() && s_[pos_] == '^') { neg = true; ++pos_; }
        while (pos_ < s_.size() && s_[pos_] != ']') {
            uint8_t ch = static_cast<uint8_t>(s_[pos_++]);
            if (ch == '\\' && pos_ < s_.size()) {
                char e = s_[pos_++];
                ch = (e == 'n') ? '\n' : (e == 'r') ? '\r' : (e == 't') ? '\t' : static_cast<uint8_t>(e);
            }
            if (pos_ + 1 < s_.size() && s_[pos_] == '-' && s_[pos_ + 1] != ']') {
                ++pos_;
                uint8_t hi = static_cast<uint8_t>(s_[pos_++]);
                if (hi == '\\' && pos_ < s_.size()) hi = static_cast<uint8_t>(s_[pos_++]);
                if (ch <= hi) bitset_set_range(bits, ch, hi);
            } else {
                bitset_set(bits, ch);
            }
        }
        if (pos_ >= s_.size() || s_[pos_] != ']') {
            if (err) *err = "unterminated char class in EBNF";
            return false;
        }
        ++pos_;
        if (neg) {
            for (auto& w : bits) w = ~w;
        }
        return true;
    }

    bool eof() const noexcept { return pos_ >= s_.size(); }
    char peek() const noexcept { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    bool match(std::string_view sv) noexcept {
        if (s_.substr(pos_, sv.size()) == sv) { pos_ += sv.size(); return true; }
        return false;
    }
    size_t pos() const noexcept { return pos_; }
    std::string_view s_;
    size_t pos_ = 0;
};
} // namespace

EbnfGrammarConstraint::EbnfGrammarConstraint(std::string_view grammar_text,
                                             std::string_view start_rule,
                                             std::shared_ptr<const VocabMaskIndex> vocab,
                                             std::string* err)
    : vocab_(std::move(vocab)) {
    valid_ = parse_grammar(grammar_text, start_rule, err);
    if (valid_) reset();
}

bool EbnfGrammarConstraint::parse_grammar(std::string_view text,
                                          std::string_view start_rule,
                                          std::string* err) {
    EbnfParser p(text);
    // Forward recursive parsers for EBNF body
    std::function<bool(Expr&, int)> parse_alt;
    std::function<bool(Expr&, int)> parse_seq;
    std::function<bool(Expr&, int)> parse_atom;

    parse_atom = [&](Expr& out, int depth) -> bool {
        if (depth > 32) { if (err) *err = "EBNF nesting too deep"; return false; }
        p.skip_hws();
        if (p.eof()) return false;
        const char c = p.peek();
        if (c == '"' || c == '\'') {
            out.kind = Expr::Kind::Terminal;
            if (!p.parse_terminal(out.text, err)) return false;
        } else if (c == '[') {
            out.kind = Expr::Kind::CharClass;
            if (!p.parse_char_class(out.char_bits, err)) return false;
        } else if (c == '(') {
            ++p.pos_;
            if (!parse_alt(out, depth + 1)) return false;
            p.skip_hws();
            if (p.peek() != ')') { if (err) *err = "missing ')' in EBNF"; return false; }
            ++p.pos_;
        } else if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            // Stop if this starts a new rule definition (ident ::=)
            const size_t save = p.pos_;
            std::string name;
            if (!p.parse_ident(name)) return false;
            p.skip_hws();
            if (p.s_.substr(p.pos_, 3) == "::=") {
                p.pos_ = save;
                return false;
            }
            out.kind = Expr::Kind::NonTerm;
            out.text = std::move(name);
        } else {
            return false;
        }
        // Optional quantifier ?, *, +
        p.skip_hws();
        if (!p.eof()) {
            const char q = p.peek();
            if (q == '?' || q == '*' || q == '+') {
                ++p.pos_;
                Expr rep;
                rep.kind = Expr::Kind::Repeat;
                rep.rep_min = (q == '+') ? 1 : 0;
                rep.rep_max = (q == '?') ? 1 : -1;
                rep.children.push_back(std::move(out));
                out = std::move(rep);
            }
        }
        return true;
    };

    parse_seq = [&](Expr& out, int depth) -> bool {
        std::vector<Expr> items;
        for (;;) {
            p.skip_hws();
            if (p.eof() || p.peek() == '|' || p.peek() == ')' || p.peek() == '\n' || p.peek() == '\r') break;
            if (p.peek() == '#' || (p.peek() == '/' && p.pos_ + 1 < p.s_.size() && p.s_[p.pos_ + 1] == '/')) break;
            Expr item;
            if (!parse_atom(item, depth)) break;
            items.push_back(std::move(item));
        }
        if (items.empty()) { if (err) *err = "empty sequence in EBNF"; return false; }
        if (items.size() == 1) out = std::move(items[0]);
        else { out.kind = Expr::Kind::Seq; out.children = std::move(items); }
        return true;
    };

    parse_alt = [&](Expr& out, int depth) -> bool {
        std::vector<Expr> alts;
        for (;;) {
            Expr seq;
            if (!parse_seq(seq, depth)) return false;
            alts.push_back(std::move(seq));
            p.skip_hws();
            if (p.peek() == '|') { ++p.pos_; continue; }
            break;
        }
        if (alts.size() == 1) out = std::move(alts[0]);
        else { out.kind = Expr::Kind::Alt; out.children = std::move(alts); }
        return true;
    };

    while (!p.eof()) {
        p.skip_ws_comments();
        if (p.eof()) break;
        std::string rname;
        if (!p.parse_ident(rname)) {
            if (err) *err = "expected rule name in EBNF";
            return false;
        }
        p.skip_hws();
        if (!p.match("::=")) {
            if (err) *err = "expected '::=' after rule " + rname;
            return false;
        }
        Expr body;
        if (!parse_alt(body, 0)) return false;
        const int32_t rid = static_cast<int32_t>(rules_.size());
        rule_ids_[rname] = rid;
        rules_.push_back({std::move(rname), std::move(body)});
    }

    if (rules_.empty()) {
        if (err) *err = "no rules parsed in EBNF";
        return false;
    }

    // Resolve non-terminal references
    std::function<bool(Expr&)> resolve = [&](Expr& e) -> bool {
        if (e.kind == Expr::Kind::NonTerm) {
            auto it = rule_ids_.find(e.text);
            if (it == rule_ids_.end()) {
                if (err) *err = "undefined EBNF rule: " + e.text;
                return false;
            }
            e.rule_id = it->second;
        }
        for (auto& ch : e.children) {
            if (!resolve(ch)) return false;
        }
        return true;
    };
    for (auto& r : rules_) {
        if (!resolve(r.body)) return false;
    }

    auto sit = rule_ids_.find(std::string(start_rule));
    if (sit == rule_ids_.end()) {
        if (err) *err = "start rule not found: " + std::string(start_rule);
        return false;
    }

    // Reserve rule entry stubs & compile bytecode
    rule_pc_.assign(rules_.size(), 0);
    // Start trampoline: CALL start_rule; ACCEPT
    start_pc_ = 0;
    Inst call_start; call_start.op = Inst::Op::Call; call_start.target = 0;
    Inst acc; acc.op = Inst::Op::Accept;
    code_.push_back(call_start);
    code_.push_back(acc);

    for (size_t i = 0; i < rules_.size(); ++i) {
        rule_pc_[i] = static_cast<uint32_t>(code_.size());
        compile_expr(rules_[i].body, 0);
        Inst ret; ret.op = Inst::Op::Ret;
        code_.push_back(ret);
    }
    // Patch CALL targets
    code_[0].target = static_cast<int32_t>(rule_pc_[sit->second]);
    for (auto& inst : code_) {
        if (inst.op == Inst::Op::Call && inst.target < 0) {
            inst.target = static_cast<int32_t>(rule_pc_[static_cast<size_t>(-inst.target - 1)]);
        }
    }
    return true;
}

void EbnfGrammarConstraint::compile_expr(const Expr& e, int32_t) {
    switch (e.kind) {
        case Expr::Kind::Terminal:
            for (unsigned char ch : e.text) {
                Inst ins; ins.op = Inst::Op::MatchByte; ins.byte = ch;
                code_.push_back(ins);
            }
            break;
        case Expr::Kind::CharClass: {
            Inst ins; ins.op = Inst::Op::MatchClass; ins.char_bits = e.char_bits;
            code_.push_back(ins);
            break;
        }
        case Expr::Kind::NonTerm: {
            Inst ins; ins.op = Inst::Op::Call;
            ins.target = -(e.rule_id + 1); // patched after all rules compiled
            code_.push_back(ins);
            break;
        }
        case Expr::Kind::Seq:
            for (const auto& ch : e.children) compile_expr(ch, 0);
            break;
        case Expr::Kind::Alt: {
            std::vector<size_t> jmp_patches;
            for (size_t i = 0; i < e.children.size(); ++i) {
                if (i + 1 < e.children.size()) {
                    const size_t sp_idx = code_.size();
                    Inst sp; sp.op = Inst::Op::Split;
                    code_.push_back(sp);
                    const int32_t body_pc = static_cast<int32_t>(code_.size());
                    compile_expr(e.children[i], 0);
                    const size_t j_idx = code_.size();
                    Inst jmp; jmp.op = Inst::Op::Jump;
                    code_.push_back(jmp);
                    jmp_patches.push_back(j_idx);
                    code_[sp_idx].target = body_pc;
                    code_[sp_idx].target2 = static_cast<int32_t>(code_.size());
                } else {
                    compile_expr(e.children[i], 0);
                }
            }
            const int32_t end_pc = static_cast<int32_t>(code_.size());
            for (size_t jp : jmp_patches) code_[jp].target = end_pc;
            break;
        }
        case Expr::Kind::Repeat: {
            if (e.rep_min == 0 && e.rep_max == 1) { // ?
                const size_t sp_idx = code_.size();
                Inst sp; sp.op = Inst::Op::Split;
                code_.push_back(sp);
                code_[sp_idx].target = static_cast<int32_t>(code_.size());
                compile_expr(e.children[0], 0);
                code_[sp_idx].target2 = static_cast<int32_t>(code_.size());
            } else if (e.rep_min == 0 && e.rep_max < 0) { // *
                const size_t sp_idx = code_.size();
                Inst sp; sp.op = Inst::Op::Split;
                code_.push_back(sp);
                code_[sp_idx].target = static_cast<int32_t>(code_.size());
                compile_expr(e.children[0], 0);
                Inst jmp; jmp.op = Inst::Op::Jump; jmp.target = static_cast<int32_t>(sp_idx);
                code_.push_back(jmp);
                code_[sp_idx].target2 = static_cast<int32_t>(code_.size());
            } else if (e.rep_min == 1 && e.rep_max < 0) { // +
                const int32_t start_pc = static_cast<int32_t>(code_.size());
                compile_expr(e.children[0], 0);
                const size_t sp_idx = code_.size();
                Inst sp; sp.op = Inst::Op::Split;
                sp.target = start_pc;
                sp.target2 = static_cast<int32_t>(sp_idx + 1);
                code_.push_back(sp);
            }
            break;
        }
    }
}

void EbnfGrammarConstraint::expand_epsilon(std::vector<Thread>& frontier) const {
    std::vector<Thread> work = std::move(frontier);
    frontier.clear();
    std::vector<Thread> seen;
    auto already_seen = [&](const Thread& t) {
        for (const auto& s : seen) {
            if (s == t) return true;
        }
        return false;
    };

    size_t idx = 0;
    while (idx < work.size() && frontier.size() < kMaxFrontier && seen.size() < kMaxFrontier * 4) {
        Thread t = std::move(work[idx++]);
        if (t.pc >= code_.size() || already_seen(t)) continue;
        seen.push_back(t);
        const Inst& ins = code_[t.pc];
        switch (ins.op) {
            case Inst::Op::MatchByte:
            case Inst::Op::MatchClass:
            case Inst::Op::Accept:
                frontier.push_back(std::move(t));
                break;
            case Inst::Op::Jump:
                t.pc = static_cast<uint32_t>(ins.target);
                work.push_back(std::move(t));
                break;
            case Inst::Op::Split: {
                Thread t2 = t;
                t.pc = static_cast<uint32_t>(ins.target);
                t2.pc = static_cast<uint32_t>(ins.target2);
                work.push_back(std::move(t));
                work.push_back(std::move(t2));
                break;
            }
            case Inst::Op::Call:
                if (t.ret_stack.size() < kMaxCallDepth) {
                    t.ret_stack.push_back(t.pc + 1);
                    t.pc = static_cast<uint32_t>(ins.target);
                    work.push_back(std::move(t));
                }
                break;
            case Inst::Op::Ret:
                if (!t.ret_stack.empty()) {
                    t.pc = t.ret_stack.back();
                    t.ret_stack.pop_back();
                    work.push_back(std::move(t));
                }
                break;
        }
    }
}

bool EbnfGrammarConstraint::step_byte_frontier(const std::vector<Thread>& in, uint8_t ch,
                                               std::vector<Thread>& out) const {
    out.clear();
    for (const auto& t : in) {
        if (t.pc >= code_.size()) continue;
        const Inst& ins = code_[t.pc];
        if ((ins.op == Inst::Op::MatchByte && ins.byte == ch) ||
            (ins.op == Inst::Op::MatchClass && bitset_get(ins.char_bits, ch))) {
            Thread nt = t;
            nt.pc = t.pc + 1;
            out.push_back(std::move(nt));
            if (out.size() >= kMaxFrontier) break;
        }
    }
    if (out.empty()) return false;
    expand_epsilon(out);
    return !out.empty();
}

bool EbnfGrammarConstraint::is_accepting(const std::vector<Thread>& frontier) const noexcept {
    for (const auto& t : frontier) {
        if (t.pc < code_.size() && code_[t.pc].op == Inst::Op::Accept && t.ret_stack.empty()) {
            return true;
        }
    }
    return false;
}

void EbnfGrammarConstraint::compute_first_bytes(const std::vector<Thread>& frontier,
                                                std::array<uint64_t, 4>& bits) const {
    bits.fill(0);
    for (const auto& t : frontier) {
        if (t.pc >= code_.size()) continue;
        const Inst& ins = code_[t.pc];
        if (ins.op == Inst::Op::MatchByte) bitset_set(bits, ins.byte);
        else if (ins.op == Inst::Op::MatchClass) bitset_or(bits, ins.char_bits);
    }
}

void EbnfGrammarConstraint::reset() {
    frontier_.clear();
    cursor_ = 0;
    if (!valid_) return;
    Thread init;
    init.pc = start_pc_;
    frontier_.push_back(std::move(init));
    expand_epsilon(frontier_);
}

bool EbnfGrammarConstraint::can_accept_bytes(std::string_view bytes) const {
    if (!valid_ || bytes.empty()) return false;
    std::vector<Thread> cur = frontier_;
    std::vector<Thread> nxt;
    for (unsigned char ch : bytes) {
        if (!step_byte_frontier(cur, ch, nxt)) return false;
        cur.swap(nxt);
    }
    return !cur.empty();
}

bool EbnfGrammarConstraint::accept_bytes(std::string_view bytes) {
    if (!valid_ || bytes.empty()) return false;
    std::vector<Thread> cur = frontier_;
    std::vector<Thread> nxt;
    for (unsigned char ch : bytes) {
        if (!step_byte_frontier(cur, ch, nxt)) return false;
        cur.swap(nxt);
    }
    frontier_ = std::move(cur);
    cursor_ += static_cast<uint32_t>(bytes.size());
    return true;
}

size_t EbnfGrammarConstraint::mask_logits(float* logits, size_t vocab_size) const {
    if (!logits || !vocab_ || !valid_) return 0;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t n = std::min(vocab_size, vocab_->vocab_size());
    std::array<uint64_t, 4> allow{};
    compute_first_bytes(frontier_, allow);
    size_t allowed = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = static_cast<int32_t>(i);
        if (vocab_->is_special(tid)) { logits[i] = neg_inf; continue; }
        const std::string_view tok = vocab_->token_bytes(tid);
        if (tok.empty() || !bitset_get(allow, static_cast<uint8_t>(tok[0])) || !can_accept_bytes(tok)) {
            logits[i] = neg_inf;
        } else {
            ++allowed;
        }
    }
    for (size_t i = n; i < vocab_size; ++i) {
        logits[i] = neg_inf;
    }
    return allowed;
}

int32_t EbnfGrammarConstraint::forced_next_token() const noexcept {
    if (!vocab_ || !valid_) return -1;
    try {
        std::array<uint64_t, 4> allow{};
        compute_first_bytes(frontier_, allow);
        int32_t only = -1;
        for (size_t b = 0; b < 256; ++b) {
            if (!bitset_get(allow, static_cast<uint8_t>(b))) continue;
            for (int32_t tid : vocab_->tokens_starting_with(static_cast<uint8_t>(b))) {
                if (can_accept_bytes(vocab_->token_bytes(tid))) {
                    if (only >= 0) return -1;
                    only = tid;
                }
            }
        }
        return only;
    } catch (...) {
        return -1;
    }
}

bool EbnfGrammarConstraint::accept(int32_t token_id) {
    if (!vocab_) return false;
    return accept_bytes(vocab_->token_bytes(token_id));
}

bool EbnfGrammarConstraint::is_complete() const noexcept {
    return valid_ && is_accepting(frontier_);
}

cognition::ConstraintSnapshot EbnfGrammarConstraint::snapshot() const {
    cognition::ConstraintSnapshot snap;
    snap.state_id = valid_ ? 1ULL : 0ULL;
    snap.depth = static_cast<uint32_t>(frontier_.size());
    snap.cursor = cursor_;
    snap.stack.push_back(static_cast<uint32_t>(frontier_.size()));
    for (const auto& t : frontier_) {
        snap.stack.push_back(t.pc);
        snap.stack.push_back(static_cast<uint32_t>(t.ret_stack.size()));
        for (uint32_t r : t.ret_stack) snap.stack.push_back(r);
    }
    return snap;
}

void EbnfGrammarConstraint::restore(const cognition::ConstraintSnapshot& snap) {
    frontier_.clear();
    cursor_ = snap.cursor;
    if (snap.stack.empty()) return;
    const uint32_t n = snap.stack[0];
    size_t idx = 1;
    for (uint32_t i = 0; i < n && idx + 2 <= snap.stack.size(); ++i) {
        Thread t;
        t.pc = snap.stack[idx++];
        const uint32_t rs = snap.stack[idx++];
        for (uint32_t j = 0; j < rs && idx < snap.stack.size(); ++j) {
            t.ret_stack.push_back(snap.stack[idx++]);
        }
        frontier_.push_back(std::move(t));
    }
}

// ============================================================================
// DeterministicToolBuilder & ArtifactHandleStore
// ============================================================================
bool DeterministicToolBuilder::validate_against_schema(const yaver::json::Value& val,
                                                       const JsonSchema& schema,
                                                       std::string* err) {
    auto fail = [&](std::string msg) { if (err) *err = std::move(msg); return false; };
    switch (schema.type) {
        case JsonSchema::Type::NULL_TYPE:
            return val.is_null() ? true : fail("expected null");
        case JsonSchema::Type::BOOLEAN:
            return val.is_bool() ? true : fail("expected boolean");
        case JsonSchema::Type::NUMBER:
            return val.is_number() ? true : fail("expected number");
        case JsonSchema::Type::INTEGER: {
            if (!val.is_number()) return fail("expected integer");
            const double d = val.as_number();
            return (std::isfinite(d) && std::trunc(d) == d) ? true : fail("expected integer value");
        }
        case JsonSchema::Type::STRING:
            if (!val.is_string()) return fail("expected string");
            if (!schema.enum_values.empty()) {
                const auto& s = val.as_string();
                if (std::find(schema.enum_values.begin(), schema.enum_values.end(), s) ==
                    schema.enum_values.end()) {
                    return fail("string not in enum: " + s);
                }
            }
            return true;
        case JsonSchema::Type::ARRAY:
            if (!val.is_array()) return fail("expected array");
            if (schema.items) {
                for (const auto& el : val.as_array()) {
                    if (!validate_against_schema(el, *schema.items, err)) return false;
                }
            }
            return true;
        case JsonSchema::Type::OBJECT:
            if (!val.is_object()) return fail("expected object");
            for (const auto& req : schema.required) {
                if (!val.contains(req)) return fail("missing required key: " + req);
            }
            for (const auto& [k, v] : val.as_object()) {
                bool found = false;
                for (const auto& [pk, ps] : schema.properties) {
                    if (pk == k) {
                        found = true;
                        if (!validate_against_schema(v, ps, err)) return false;
                        break;
                    }
                }
                if (!found && !schema.additional_properties) {
                    return fail("unexpected property: " + k);
                }
            }
            return true;
    }
    return false;
}

std::optional<std::string> DeterministicToolBuilder::build_tool_call(
    std::string_view tool_name,
    const yaver::json::Value& args,
    const std::vector<std::string>& allowed_tools,
    std::string* err) {
    if (tool_name.empty()) {
        if (err) *err = "empty tool name";
        return std::nullopt;
    }
    if (!allowed_tools.empty() &&
        std::find(allowed_tools.begin(), allowed_tools.end(), std::string(tool_name)) ==
            allowed_tools.end()) {
        if (err) *err = "tool not in allowed set: " + std::string(tool_name);
        return std::nullopt;
    }
    if (!args.is_object()) {
        if (err) *err = "tool args must be a JSON object";
        return std::nullopt;
    }
    yaver::json::Value payload = yaver::json::Value::make_object();
    payload["tool"] = std::string(tool_name);
    payload["args"] = args;
    const JsonSchema schema = JsonSchema::tool_call_schema(allowed_tools);
    if (!validate_against_schema(payload, schema, err)) return std::nullopt;
    return yaver::json::dump(payload, 0);
}

std::string ArtifactHandleStore::put(cognition::ArtifactIR artifact) {
    std::string digest_input = artifact.kind + "\0" + artifact.text_payload;
    if (!artifact.binary_payload.empty()) {
        digest_input.append(reinterpret_cast<const char*>(artifact.binary_payload.data()),
                            artifact.binary_payload.size());
    }
    const std::string sha = util::sha256_hex(digest_input);
    const std::string handle = "art://" + sha.substr(0, 16);
    artifact.sha256 = sha;
    artifact.handle = handle;
    artifact.tx_id = ++tx_counter_;
    artifact.valid_from_ts = util::unix_now_sec();
    artifact.valid_to_ts = 0;

    if (!artifact.title.empty()) {
        auto& hist = title_versions_[artifact.title];
        if (!hist.empty()) {
            const std::string& prev_h = hist.back();
            if (prev_h != handle) {
                auto pit = by_handle_.find(prev_h);
                if (pit != by_handle_.end()) {
                    pit->second.valid_to_ts = artifact.valid_from_ts;
                    artifact.version = pit->second.version + 1;
                    artifact.parent_handles.push_back(prev_h);
                }
                hist.push_back(handle);
            }
        } else {
            hist.push_back(handle);
        }
    }

    if (by_handle_.find(handle) == by_handle_.end()) {
        by_handle_.emplace(handle, std::move(artifact));
    }
    return handle;
}

std::optional<cognition::ArtifactIR> ArtifactHandleStore::get(std::string_view handle) const {
    auto it = by_handle_.find(std::string(handle));
    if (it == by_handle_.end()) return std::nullopt;
    return it->second;
}

std::optional<cognition::ArtifactIR> ArtifactHandleStore::latest_by_title(std::string_view title) const {
    auto it = title_versions_.find(std::string(title));
    if (it == title_versions_.end() || it->second.empty()) return std::nullopt;
    return get(it->second.back());
}

std::vector<cognition::ArtifactIR> ArtifactHandleStore::history(std::string_view title) const {
    std::vector<cognition::ArtifactIR> out;
    auto it = title_versions_.find(std::string(title));
    if (it == title_versions_.end()) return out;
    for (const auto& h : it->second) {
        if (auto a = get(h)) out.push_back(std::move(*a));
    }
    return out;
}

bool ArtifactHandleStore::exists(std::string_view handle) const noexcept {
    return by_handle_.find(std::string(handle)) != by_handle_.end();
}

} // namespace yaver::compute
