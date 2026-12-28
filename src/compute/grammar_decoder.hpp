#pragma once

#include "cognition/ir.hpp"
#include "model/tokenizer.hpp"
#include "tools/mini_json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace yaver::compute {

// ============================================================================
// 1. VocabMaskIndex — fast token classification & prefix buckets
// ============================================================================
enum TokenClassFlags : uint16_t {
    kTokNone         = 0,
    kTokStructBrace  = 1u << 0,
    kTokStructBrack  = 1u << 1,
    kTokColon        = 1u << 2,
    kTokComma        = 1u << 3,
    kTokQuote        = 1u << 4,
    kTokDigit        = 1u << 5,
    kTokWhitespace   = 1u << 6,
    kTokIdent        = 1u << 7,
    kTokStringSafe   = 1u << 8,
    kTokSpecial      = 1u << 9,
    kTokEmpty        = 1u << 10,
};

class VocabMaskIndex {
public:
    VocabMaskIndex() = default;
    explicit VocabMaskIndex(const yaver::YvrTokenizer* tokenizer);
    explicit VocabMaskIndex(const std::vector<std::string>& vocab_tokens);

    void build(const yaver::YvrTokenizer* tokenizer);
    void build(const std::vector<std::string>& vocab_tokens);

    size_t vocab_size() const noexcept { return tokens_.size(); }
    std::string_view token_bytes(int32_t id) const noexcept;
    uint16_t token_flags(int32_t id) const noexcept;
    bool is_special(int32_t id) const noexcept;
    const std::vector<int32_t>& tokens_starting_with(uint8_t byte) const noexcept {
        return by_first_byte_[byte];
    }

private:
    static uint16_t classify(std::string_view s, bool special) noexcept;

    std::vector<std::string> tokens_;
    std::vector<uint16_t> flags_;
    std::vector<uint8_t> specials_;
    std::array<std::vector<int32_t>, 256> by_first_byte_{};
};

// ============================================================================
// 2. JsonSchema & JsonSchemaConstraint (incremental byte-level PDA)
// ============================================================================
struct JsonSchema {
    enum class Type : uint8_t {
        OBJECT = 0,
        ARRAY,
        STRING,
        NUMBER,
        INTEGER,
        BOOLEAN,
        NULL_TYPE
    };

    Type type = Type::OBJECT;
    // Ordered property list for deterministic fast-forwarding.
    std::vector<std::pair<std::string, JsonSchema>> properties;
    std::vector<std::string> required;
    bool additional_properties = true;
    std::shared_ptr<JsonSchema> items;
    std::vector<std::string> enum_values;

    static JsonSchema make_object(std::vector<std::pair<std::string, JsonSchema>> props = {},
                                  std::vector<std::string> req = {},
                                  bool add_props = false);
    static JsonSchema make_array(JsonSchema item_schema);
    static JsonSchema make_string(std::vector<std::string> enums = {});
    static JsonSchema make_number();
    static JsonSchema make_integer();
    static JsonSchema make_boolean();
    static JsonSchema make_null();

    // Schema for {"tool": "<allowed>", "args": {...}}
    static JsonSchema tool_call_schema(const std::vector<std::string>& allowed_tools);
};

class JsonSchemaConstraint : public cognition::ILogitConstraint {
public:
    JsonSchemaConstraint(JsonSchema schema, std::shared_ptr<const VocabMaskIndex> vocab);

    size_t mask_logits(float* logits, size_t vocab_size) const override;
    int32_t forced_next_token() const noexcept override;
    bool accept(int32_t token_id) override;
    bool is_complete() const noexcept override;
    void reset() override;
    cognition::ConstraintSnapshot snapshot() const override;
    void restore(const cognition::ConstraintSnapshot& snap) override;

    // Raw byte-stream stepping (used internally & for tests without vocab).
    bool accept_bytes(std::string_view bytes);
    bool can_accept_bytes(std::string_view bytes) const;
    const JsonSchema& schema() const noexcept { return root_schema_; }

private:
    struct SchemaNode {
        const JsonSchema* schema = nullptr;
        int32_t parent = -1;
        std::map<std::string, int32_t> prop_ids;
        std::vector<int32_t> req_prop_indices;
        int32_t item_id = -1;
    };

    enum class FrameKind : uint8_t {
        ExpectValue = 0,
        InObjectStart,
        InObjectKey,
        InObjectAfterKey,
        InObjectAfterValue,
        InArrayStart,
        InArrayAfterValue,
        InString,
        InStringEscape,
        InStringUnicode,
        InNumber,
        InLiteral,
        Done
    };

    struct Frame {
        FrameKind kind = FrameKind::ExpectValue;
        uint32_t schema_id = 0;
        uint32_t sub_pos = 0;      // literal/unicode/escape pos or active key index
        uint32_t num_phase = 0;    // JSON number automaton phase
        uint32_t flags = 0;        // bit 0: integer-only, bit 1: negative, bit 2: enum-string, bit 3: is_key
        uint64_t seen_mask = 0;    // bitmask of seen properties [0..63] fast path
        std::vector<uint64_t> seen_extra; // overflow bitmask words for property indices >= 64
        std::string buf;           // accumulated key/string/literal buffer
        std::string active_key;    // object key waiting for value

        bool is_seen(size_t idx) const noexcept {
            if (idx < 64) return (seen_mask & (uint64_t{1} << idx)) != 0;
            const size_t word = (idx - 64) / 64;
            const size_t bit = (idx - 64) % 64;
            return word < seen_extra.size() && (seen_extra[word] & (uint64_t{1} << bit)) != 0;
        }
        void mark_seen(size_t idx) {
            if (idx < 64) {
                seen_mask |= (uint64_t{1} << idx);
                return;
            }
            const size_t word = (idx - 64) / 64;
            const size_t bit = (idx - 64) % 64;
            if (seen_extra.size() <= word) seen_extra.resize(word + 1, 0);
            seen_extra[word] |= (uint64_t{1} << bit);
        }
    };

    struct PdaState {
        std::vector<Frame> stack;
        bool failed = false;
        bool completed = false;
    };

    void compile_schema(const JsonSchema& s, int32_t parent);
    bool step_byte(PdaState& st, uint8_t ch) const;
    void compute_allowed_first_bytes(const PdaState& st, std::array<uint64_t, 4>& bits) const;
    bool advance_after_value(PdaState& st) const;
    bool is_state_complete(const PdaState& st) const noexcept;
    bool can_close_object(const Frame& f) const noexcept;
    bool is_key_allowed(const Frame& f, std::string_view key) const;
    int32_t find_prop_schema(uint32_t obj_schema_id, std::string_view key) const;
    bool has_prefix_match_in_enum(uint32_t schema_id, std::string_view prefix, bool exact) const;
    bool has_prefix_match_in_keys(const Frame& f, std::string_view prefix, bool exact) const;
    uint32_t count_unseen_required(const Frame& f) const noexcept;
    std::optional<std::string> forced_next_key_or_literal() const;

    JsonSchema root_schema_;
    std::vector<SchemaNode> nodes_;
    std::shared_ptr<const VocabMaskIndex> vocab_;
    PdaState state_;
};

// ============================================================================
// 3. EbnfGrammarConstraint (compact EBNF parser + bounded frontier PDA)
// ============================================================================
class EbnfGrammarConstraint : public cognition::ILogitConstraint {
public:
    EbnfGrammarConstraint(std::string_view grammar_text,
                          std::string_view start_rule,
                          std::shared_ptr<const VocabMaskIndex> vocab,
                          std::string* err = nullptr);

    bool is_valid() const noexcept { return valid_; }
    size_t mask_logits(float* logits, size_t vocab_size) const override;
    int32_t forced_next_token() const noexcept override;
    bool accept(int32_t token_id) override;
    bool is_complete() const noexcept override;
    void reset() override;
    cognition::ConstraintSnapshot snapshot() const override;
    void restore(const cognition::ConstraintSnapshot& snap) override;

    bool accept_bytes(std::string_view bytes);
    bool can_accept_bytes(std::string_view bytes) const;

private:
    struct Expr {
        enum class Kind : uint8_t {
            Terminal = 0,
            CharClass,
            NonTerm,
            Seq,
            Alt,
            Repeat // min, max (-1 = inf)
        };
        Kind kind = Kind::Terminal;
        std::string text;
        std::array<uint64_t, 4> char_bits{};
        int32_t rule_id = -1;
        int32_t rep_min = 0;
        int32_t rep_max = 1;
        std::vector<Expr> children;
    };

    struct Rule {
        std::string name;
        Expr body;
    };

    // Flattened NFA-with-call-stack instructions for compact snapshot & speed.
    struct Inst {
        enum class Op : uint8_t {
            MatchByte = 0,
            MatchClass,
            Jump,
            Split,
            Call,
            Ret,
            Accept
        };
        Op op = Op::Accept;
        uint8_t byte = 0;
        int32_t target = 0;
        int32_t target2 = 0;
        std::array<uint64_t, 4> char_bits{};
    };

    struct Thread {
        uint32_t pc = 0;
        std::vector<uint32_t> ret_stack;
        bool operator==(const Thread& o) const noexcept {
            return pc == o.pc && ret_stack == o.ret_stack;
        }
    };

    static constexpr size_t kMaxFrontier = 256;
    static constexpr size_t kMaxCallDepth = 32;

    bool parse_grammar(std::string_view text, std::string_view start_rule, std::string* err);
    void compile_expr(const Expr& e, int32_t rule_entry_patch_unused);
    void expand_epsilon(std::vector<Thread>& frontier) const;
    bool step_byte_frontier(const std::vector<Thread>& in, uint8_t ch,
                            std::vector<Thread>& out) const;
    bool is_accepting(const std::vector<Thread>& frontier) const noexcept;
    void compute_first_bytes(const std::vector<Thread>& frontier,
                             std::array<uint64_t, 4>& bits) const;

    bool valid_ = false;
    std::vector<Rule> rules_;
    std::map<std::string, int32_t> rule_ids_;
    std::vector<Inst> code_;
    std::vector<uint32_t> rule_pc_;
    uint32_t start_pc_ = 0;
    std::shared_ptr<const VocabMaskIndex> vocab_;
    std::vector<Thread> frontier_;
    uint32_t cursor_ = 0;
};

// ============================================================================
// 4. DeterministicToolBuilder & ArtifactHandleStore
// ============================================================================
class DeterministicToolBuilder {
public:
    static std::optional<std::string> build_tool_call(
        std::string_view tool_name,
        const yaver::json::Value& args,
        const std::vector<std::string>& allowed_tools = {},
        std::string* err = nullptr);

    static bool validate_against_schema(const yaver::json::Value& val,
                                        const JsonSchema& schema,
                                        std::string* err = nullptr);
};

class ArtifactHandleStore {
public:
    // Content-addressed store keyed by "art://<16-hex-sha256>". Zero-delete history.
    std::string put(cognition::ArtifactIR artifact);
    std::optional<cognition::ArtifactIR> get(std::string_view handle) const;
    std::optional<cognition::ArtifactIR> latest_by_title(std::string_view title) const;
    std::vector<cognition::ArtifactIR> history(std::string_view title) const;
    bool exists(std::string_view handle) const noexcept;
    size_t size() const noexcept { return by_handle_.size(); }

private:
    std::map<std::string, cognition::ArtifactIR> by_handle_;
    std::map<std::string, std::vector<std::string>> title_versions_;
    uint64_t tx_counter_ = 0;
};

} // namespace yaver::compute
