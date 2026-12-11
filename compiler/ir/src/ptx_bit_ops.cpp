#include "ptx_bit_ops.h"
#include "ptx_text.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace cumetal::ir::detail {
namespace {

std::optional<std::uint64_t> immediate_bits(const Operand& operand) {
    if (operand.kind != OperandKind::kImmediate || operand.type.kind != TypeKind::kInteger)
        return std::nullopt;
    // Other constant expressions and unrecognized literals retain the generic path.
    return integer_literal_bits(operand.text);
}

}  // namespace

void lower_bit_permutation(PtxValueBuilder& values, Operation& operation,
                           std::string_view opcode, Operand a, Operand b, Operand count) {
    const bool left = opcode.starts_with("shf.l.");
    const bool permute = opcode == "prmt.b32";
    // shf.*.wrap takes the shift mod 32; shf.*.clamp saturates it at 32, where
    // the left form yields the low word and the right form the high word.
    const bool clamp = opcode.find(".clamp.") != std::string_view::npos;
    const Type u32 = Type::integer(32), u64 = Type::integer(64);
    const auto imm = [&](unsigned n) { return Operand::immediate(std::to_string(n), u32); };
    // Bind both inputs as unsigned 32-bit values before shifting, including
    // signed literals and wider PTX register containers. An operand already
    // in that form needs no conversion: emitting one costs a value and an
    // identity copy per operand, which is pure noise at thousands of sites.
    const auto bind_u32 = [&](const Operand& operand) {
        return operand.type == u32 ? operand
                                   : values.emit(OpCode::kConvert, u32, {operand});
    };
    const auto immediate = immediate_bits(count);
    if (!permute && immediate) {
        // A constant funnel shift is two 32-bit shifts and an or; the general
        // path below widens to 64 bits and costs eight values. Hash kernels
        // rotate by constants at every round, so this is the common form.
        const unsigned n = clamp ? static_cast<unsigned>(std::min<std::uint64_t>(*immediate & 0xffffffffu, 32))
                                 : static_cast<unsigned>(*immediate & 31);
        // A literal's IR type does not type its emitted C++ token (`-1 >> n`
        // would shift arithmetically), so bind literal inputs explicitly.
        const auto bind_shift_input = [&](const Operand& operand) {
            return operand.kind == OperandKind::kImmediate
                       ? values.emit(OpCode::kConvert, u32, {operand})
                       : bind_u32(operand);
        };
        a = bind_shift_input(a);
        b = bind_shift_input(b);
        operation.result_types = {u32};
        if (n == 0 || n == 32) {
            operation.opcode = OpCode::kConvert;
            operation.operands = {(n == 0) == left ? b : a};
            return;
        }
        const Operand high = values.emit(OpCode::kShiftLeft, u32, {b, imm(left ? n : 32 - n)});
        const Operand low = values.emit(OpCode::kShiftRight, u32, {a, imm(left ? 32 - n : n)});
        operation.opcode = OpCode::kBitOr;
        operation.operands = {high, low};
        return;
    }
    if (const auto selector = permute ? immediate : std::nullopt) {
        a = bind_u32(a);
        b = bind_u32(b);
        // With no nibble asking for sign replication the whole instruction is a
        // byte shuffle of the 8-byte pair, which Metal expresses directly as a
        // vector swizzle. The general arithmetic expansion below costs about
        // fifteen values per instruction; a module with thousands of immediate
        // selectors pays that in emitted source for no reason.
        bool sign_replication = false;
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (((*selector >> (lane * 4)) & 8) != 0) sign_replication = true;
        }
        if (!sign_replication) {
            operation.opcode = OpCode::kCall;
            operation.attributes["builtin"] = "true";
            operation.attributes["callee"] = "__cumetal_byte_permute";
            operation.attributes["byte_permute_selector"] =
                std::to_string(*selector & 0x7777u);
            operation.result_types = {u32};
            operation.operands = {a, b};
            return;
        }
        operation.opcode = OpCode::kCall;
        operation.attributes["builtin"] = "true";
        operation.attributes["callee"] = "__cumetal_prmt_b32";
        operation.result_types = {u32};
        operation.operands = {a, b, imm(static_cast<unsigned>(*selector & 0xffffu))};
        return;
    }
    a = bind_u32(a);
    b = bind_u32(b);
    count = bind_u32(count);
    operation.opcode = OpCode::kCall;
    operation.attributes["builtin"] = "true";
    operation.result_types = {u32};
    operation.operands = {a, b, count};
    if (permute) {
        operation.attributes["callee"] = "__cumetal_prmt_b32";
    } else if (left && clamp) {
        operation.attributes["callee"] = "__cumetal_shf_l_clamp_b32";
    } else if (left) {
        operation.attributes["callee"] = "__cumetal_shf_l_wrap_b32";
    } else if (clamp) {
        operation.attributes["callee"] = "__cumetal_shf_r_clamp_b32";
    } else {
        operation.attributes["callee"] = "__cumetal_shf_r_wrap_b32";
    }
}

void lower_bit_insert(PtxValueBuilder& values, Operation& operation, const Type& type,
                      Operand a, Operand b, Operand position, Operand length) {
    const Type u32 = Type::integer(32);
    const auto immediate_position = immediate_bits(position);
    const auto immediate_length = immediate_bits(length);
    if (immediate_position && immediate_length) {
        // Constant fields fold the mask: an and, a shift, an and and an or,
        // instead of the fifteen-value clamped general form below.
        const unsigned pos = static_cast<unsigned>(*immediate_position & 255);
        const unsigned len = static_cast<unsigned>(*immediate_length & 255);
        operation.result_types = {type};
        operation.opcode = OpCode::kConvert;
        if (len == 0 || pos >= type.bit_width) {
            operation.operands = {b};
            return;
        }
        const unsigned width = std::min(len, type.bit_width - pos);
        const std::uint64_t field =
            width == 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1);
        const std::uint64_t type_mask =
            type.bit_width == 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << type.bit_width) - 1);
        const std::uint64_t mask = (field << pos) & type_mask;
        const auto bits = [&](std::uint64_t n) {
            return Operand::immediate(std::to_string(n), type);
        };
        const auto bind = [&](const Operand& operand) {
            return operand.kind == OperandKind::kImmediate || !(operand.type == type)
                       ? values.emit(OpCode::kConvert, type, {operand})
                       : operand;
        };
        a = bind(a);
        b = bind(b);
        const Operand retained = values.emit(OpCode::kBitAnd, type, {b, bits(~mask & type_mask)});
        const Operand shifted = pos == 0 ? a : values.emit(OpCode::kShiftLeft, type, {a, bits(pos)});
        const Operand inserted = values.emit(OpCode::kBitAnd, type, {shifted, bits(mask)});
        operation.opcode = OpCode::kBitOr;
        operation.operands = {retained, inserted};
        return;
    }
    const auto bind_type = [&](const Operand& operand, const Type& target) {
        return operand.type == target ? operand : values.emit(OpCode::kConvert, target, {operand});
    };
    operation.opcode = OpCode::kCall;
    operation.attributes["builtin"] = "true";
    operation.attributes["callee"] = type.bit_width == 64 ? "__cumetal_bfi_b64" : "__cumetal_bfi_b32";
    operation.result_types = {type};
    operation.operands = {bind_type(a, type), bind_type(b, type),
                          bind_type(position, u32), bind_type(length, u32)};
}

void lower_logic3(PtxValueBuilder& values, Operation& operation,
                  const Operand inputs[3], std::uint8_t table) {
    const Type u32 = Type::integer(32);
    const Operand ones = Operand::immediate("4294967295", u32);
    // Shannon-expand the truth table one input at a time, folding constant and
    // repeated cofactors, so common tables stay a few operations: 0x96 is two
    // xors and 0xe8 (majority) five, where a sum of minterms would need dozens.
    struct Logic {
        int constant = -1;  // 0 or 1 for an all-zeros or all-ones word
        Operand value;
    };
    const auto emit = [&](bool top, OpCode opcode, std::vector<Operand> operands) {
        if (!top) return Logic{-1, values.emit(opcode, u32, std::move(operands))};
        operation.opcode = opcode;
        operation.result_types = {u32};
        operation.operands = std::move(operands);
        return Logic{};
    };
    const auto invert = [&](const Operand& x, bool top) { return emit(top, OpCode::kBitXor, {x, ones}); };
    const auto expand = [&](const auto& self, unsigned bits, unsigned vars, bool top) -> Logic {
        const unsigned size = 1u << vars;
        const unsigned mask = size == 32 ? ~0u : (1u << size) - 1;
        bits &= mask;
        if (bits == 0 || bits == mask) {
            const Logic constant{bits == 0 ? 0 : 1, {}};
            if (top) emit(true, OpCode::kConvert, {Operand::immediate(bits == 0 ? "0" : "4294967295", u32)});
            return constant;
        }
        const unsigned half = size / 2, half_mask = (1u << half) - 1;
        const unsigned low = bits & half_mask, high = bits >> half;
        if (low == high) return self(self, low, vars - 1, top);
        const Operand& x = inputs[3 - vars];
        if (high == (~low & half_mask)) {
            // f = x ? ~g : g, which is x ^ g.
            const Logic g = self(self, low, vars - 1, false);
            if (g.constant == 0) return top ? emit(true, OpCode::kConvert, {x}) : Logic{-1, x};
            if (g.constant == 1) return invert(x, top);
            return emit(top, OpCode::kBitXor, {x, g.value});
        }
        const Logic f1 = self(self, high, vars - 1, false);
        const Logic f0 = self(self, low, vars - 1, false);
        if (f1.constant == 1) return emit(top, OpCode::kBitOr, {x, f0.value});
        if (f0.constant == 0) return emit(top, OpCode::kBitAnd, {x, f1.value});
        if (f1.constant == 0) return emit(top, OpCode::kBitAnd, {invert(x, false).value, f0.value});
        if (f0.constant == 1) return emit(top, OpCode::kBitOr, {invert(x, false).value, f1.value});
        // Bit select without a complement: f0 ^ ((f0 ^ f1) & x).
        const Operand differ = values.emit(OpCode::kBitXor, u32, {f0.value, f1.value});
        const Operand chosen = values.emit(OpCode::kBitAnd, u32, {differ, x});
        return emit(top, OpCode::kBitXor, {f0.value, chosen});
    };
    expand(expand, table, 3, true);
}

}  // namespace cumetal::ir::detail
