#pragma once

#include "cumetal/ir/ir.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cumetal::metal {

enum class MslAddressSpace : std::uint8_t {
    kNone,
    kDevice,
    kConstant,
    kThreadgroup,
    kThread,
};

enum class MslTypeKind : std::uint8_t {
    kVoid,
    kBool,
    kInt,
    kUInt,
    kHalf,
    kFloat,
    kDouble,
    kVector,
    kPointer,
    kReference,
    kStruct,
};

struct MslType {
    MslTypeKind kind = MslTypeKind::kVoid;
    std::uint32_t lanes = 1;
    MslAddressSpace address_space = MslAddressSpace::kNone;
    std::shared_ptr<MslType> element;
    std::string struct_name;
    bool device_coherent = false;  // Coherence of a pointer/reference's pointee.

    static MslType void_type();
    static MslType boolean();
    static MslType sint(std::uint32_t bits = 32);
    static MslType uint(std::uint32_t bits = 32);
    static MslType floating(std::uint32_t bits = 32);
    static MslType vector(MslType element, std::uint32_t lanes);
    static MslType pointer(MslType pointee, MslAddressSpace address_space);
    static MslType reference(MslType referent, MslAddressSpace address_space);

    [[nodiscard]] std::string str() const;
    friend bool operator==(const MslType& left, const MslType& right);
};

struct MslExpression;
using MslExpr = std::shared_ptr<MslExpression>;

struct MslIdentifier {
    std::string name;
};

struct MslLiteral {
    std::string spelling;
};

struct MslUnary {
    std::string operation;
    MslExpr operand;
};

struct MslBinary {
    std::string operation;
    MslExpr left;
    MslExpr right;
};

struct MslCall {
    std::string callee;
    std::vector<MslExpr> arguments;
};

struct MslAggregateInit {
    MslType type;
    std::vector<MslExpr> elements;
};

struct MslCast {
    MslType target;
    MslExpr operand;
    bool reinterpret = false;
    bool bitcast = false;
};

struct MslSubscript {
    MslExpr base;
    MslExpr index;
};

struct MslMember {
    MslExpr base;
    std::string member;
};

struct MslConditional {
    MslExpr condition;
    MslExpr true_value;
    MslExpr false_value;
};

struct MslVoteMask {
    MslExpr vote;
};

struct MslExpression {
    MslType type;
    std::variant<MslIdentifier, MslLiteral, MslUnary, MslBinary, MslCall,
                 MslAggregateInit,
                 MslCast, MslSubscript, MslMember, MslConditional, MslVoteMask>
        value;
    ir::SourceLocation location;

    static MslExpr identifier(std::string name, MslType type);
    static MslExpr literal(std::string spelling, MslType type);
    static MslExpr unary(std::string operation, MslExpr operand, MslType type);
    static MslExpr binary(std::string operation, MslExpr left, MslExpr right, MslType type);
    static MslExpr call(std::string callee, std::vector<MslExpr> arguments, MslType type);
    static MslExpr aggregate_init(MslType type, std::vector<MslExpr> elements);
    static MslExpr cast(MslType target, MslExpr operand, bool reinterpret = false);
    static MslExpr bitcast(MslType target, MslExpr operand);
    static MslExpr subscript(MslExpr base, MslExpr index, MslType type);
    static MslExpr member(MslExpr base, std::string member, MslType type);
    static MslExpr conditional(MslExpr condition, MslExpr true_value,
                               MslExpr false_value, MslType type);
    static MslExpr vote_mask(MslExpr vote);
};

struct MslStatement;
using MslStmt = std::shared_ptr<MslStatement>;

struct MslVariableDeclaration {
    MslType type;
    std::string name;
    std::optional<MslExpr> initializer;
    bool is_const = false;
    std::uint64_t alignment = 0;
};

struct MslAssignment {
    MslExpr target;
    MslExpr value;
};

struct MslExpressionStatement {
    MslExpr expression;
};

struct MslIf {
    MslExpr condition;
    std::vector<MslStmt> then_statements;
    std::vector<MslStmt> else_statements;
};

struct MslWhile {
    MslExpr condition;
    std::vector<MslStmt> statements;
};

struct MslThreadgroupByteArray {
    std::string name;
    std::uint64_t byte_size = 0;
    std::uint64_t alignment = 1;
};

struct MslPrivateByteArray {
    std::string name;
    std::uint64_t byte_size = 0;
    std::uint64_t alignment = 1;
};

struct MslSwitchCase {
    MslExpr value;
    std::vector<MslStmt> statements;
};

struct MslSwitch {
    MslExpr selector;
    std::vector<MslSwitchCase> cases;
};

struct MslReturn {
    std::optional<MslExpr> value;
};

struct MslBreak {};
struct MslContinue {};

struct MslStatement {
    std::variant<MslVariableDeclaration, MslAssignment, MslExpressionStatement,
                 MslIf, MslWhile, MslThreadgroupByteArray, MslPrivateByteArray,
                 MslSwitch, MslReturn, MslBreak, MslContinue>
        value;
    ir::SourceLocation location;

    static MslStmt variable(MslType type, std::string name,
                            std::optional<MslExpr> initializer = std::nullopt,
                            bool is_const = false, std::uint64_t alignment = 0);
    static MslStmt assignment(MslExpr target, MslExpr value);
    static MslStmt expression(MslExpr expression);
    static MslStmt if_statement(MslExpr condition, std::vector<MslStmt> then_statements,
                                std::vector<MslStmt> else_statements = {});
    static MslStmt while_statement(MslExpr condition, std::vector<MslStmt> statements);
    static MslStmt threadgroup_byte_array(std::string name, std::uint64_t byte_size, std::uint64_t alignment = 1);
    static MslStmt private_byte_array(std::string name, std::uint64_t byte_size, std::uint64_t alignment = 1);
    static MslStmt switch_statement(MslExpr selector, std::vector<MslSwitchCase> cases);
    static MslStmt return_statement(std::optional<MslExpr> value = std::nullopt);
    static MslStmt break_statement();
    static MslStmt continue_statement();
};

struct MslAttribute {
    std::string name;
    std::optional<std::uint32_t> index;
};

struct MslParameter {
    MslType type;
    std::string name;
    std::vector<MslAttribute> attributes;
};

struct MslFunction {
    std::string name;
    MslType return_type = MslType::void_type();
    bool is_kernel = false;
    std::vector<MslParameter> parameters;
    std::vector<MslAttribute> attributes;
    std::vector<MslStmt> statements;
    // Emit `#pragma METAL fp contract(off)` at the top of the body, so no
    // operation in it is fused into an FMA even after inlining.
    bool fp_contract_off = false;
    // `static inline`: a module-private helper. Each entry of a multi-kernel
    // PTX module may be lowered to its own .metal file and linked into one
    // metallib, so an external helper defined by two of them collides.
    bool internal_linkage = false;
    // With internal_linkage, keeps the helper a real call.
    bool no_inline = false;
};

struct MslStructField {
    MslType type;
    std::string name;
};

struct MslStruct {
    std::string name;
    std::vector<MslStructField> fields;
};

struct MslGlobalByteArray {
    std::string name;
    std::vector<std::uint8_t> bytes;
    std::uint32_t alignment = 1;
};

struct MslModule {
    std::uint32_t language_major = 3;
    std::uint32_t language_minor = 1;
    std::vector<std::string> comments;
    std::vector<std::string> includes = {"metal_stdlib"};
    std::vector<MslStruct> structs;
    std::vector<MslGlobalByteArray> global_byte_arrays;
    std::vector<MslFunction> functions;
};

struct MslPrintResult {
    bool ok = false;
    std::string source;
    std::vector<std::string> errors;
};

[[nodiscard]] std::string sanitize_identifier(std::string_view name);
[[nodiscard]] MslPrintResult print_msl(const MslModule& module);

}  // namespace cumetal::metal
