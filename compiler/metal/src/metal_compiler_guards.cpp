#include "metal_compiler_guards.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cumetal::metal::detail {
namespace {

bool is_signed(const ir::Operation& operation) {
    const auto found = operation.attributes.find("signed");
    return found != operation.attributes.end() && found->second == "true";
}

bool affected_type(const ir::Operation& operation) {
    if (operation.operands.size() < 2 || operation.attributes.contains("fp64_mode")) return false;
    const ir::Type& type = operation.operands.front().type;
    if (type.kind != ir::TypeKind::kInteger || !type.is_scalar()) return false;
    // Narrower types are promoted to 32 bits before they reach Metal.
    return type.bit_width == 64 || type.bit_width == 32;
}

// True when an immediate dividend is provably outside the affected range.
bool immediate_is_safe(const ir::Operand& operand, bool signed_division) {
    try {
        std::size_t used = 0;
        const std::string& text = operand.text;
        const bool negative = text.starts_with("-");
        std::uint64_t value = std::stoull(negative ? text.substr(1) : text, &used, 0);
        if (used + (negative ? 1u : 0u) != text.size()) return false;
        if (negative) value = 0 - value;
        if (operand.type.bit_width == 32) value = static_cast<std::uint32_t>(value);
        const std::uint64_t sign = 1ull << (operand.type.bit_width == 32 ? 31 : 63);
        std::uint64_t magnitude = value;
        if (signed_division && (value & sign)) magnitude = 0 - value;
        if (operand.type.bit_width == 32) magnitude = static_cast<std::uint32_t>(magnitude);
        // Exact as a float, so the folded conversion cannot round.
        return magnitude < (1ull << 24);
    } catch (...) {
        return false;
    }
}

} // namespace

void mark_foldable_dividends(ir::Function& function) {
    const bool divides = std::any_of(
        function.blocks.begin(), function.blocks.end(), [](const ir::BasicBlock& block) {
            return std::any_of(block.operations.begin(), block.operations.end(),
                               [](const ir::Operation& operation) {
                                   return (operation.opcode == ir::OpCode::kDiv ||
                                           operation.opcode == ir::OpCode::kRemainder) &&
                                          affected_type(operation);
                               });
        });
    if (!divides) return;

    // Values the Metal compiler might reduce to a constant after inlining,
    // unrolling and simplification. Grown to a fixed point, so a loop-carried
    // value is foldable as soon as one of its incoming values is.
    std::unordered_set<ir::ValueId> foldable;
    if (!function.is_kernel)
        for (const ir::FunctionArgument& argument : function.arguments)
            foldable.insert(argument.value);
    const auto operand_foldable = [&](const ir::Operand& operand) {
        return operand.kind != ir::OperandKind::kValue || foldable.contains(operand.value);
    };
    std::unordered_map<ir::BlockId, const ir::BasicBlock*> blocks;
    for (const ir::BasicBlock& block : function.blocks) blocks.emplace(block.id, &block);

    const auto result_foldable = [&](const ir::Operation& operation) {
        switch (operation.opcode) {
            case ir::OpCode::kConstant:
            case ir::OpCode::kCall:
            case ir::OpCode::kIndirectCall:
                return true;
            case ir::OpCode::kLoad:
                // Stack slots are promoted, and constant tables may be read at
                // a constant index. Buffer and threadgroup contents are opaque.
                return operation.operands.empty() ||
                       (operation.operands.front().type.address_space !=
                            ir::AddressSpace::kDevice &&
                        operation.operands.front().type.address_space !=
                            ir::AddressSpace::kThreadgroup);
            case ir::OpCode::kSelect:
                return operation.operands.size() < 3 || operand_foldable(operation.operands[1]) ||
                       operand_foldable(operation.operands[2]);
            case ir::OpCode::kParameter:
            case ir::OpCode::kAdd:
            case ir::OpCode::kSub:
            case ir::OpCode::kMul:
            case ir::OpCode::kDiv:
            case ir::OpCode::kRemainder:
            case ir::OpCode::kFma:
            case ir::OpCode::kNegate:
            case ir::OpCode::kBitAnd:
            case ir::OpCode::kBitOr:
            case ir::OpCode::kBitXor:
            case ir::OpCode::kShiftLeft:
            case ir::OpCode::kShiftRight:
            case ir::OpCode::kCompare:
            case ir::OpCode::kAggregateConstruct:
            case ir::OpCode::kAggregateExtract:
            case ir::OpCode::kConvert:
                return std::all_of(operation.operands.begin(), operation.operands.end(),
                                   operand_foldable);
            default:
                return false;
        }
    };

    for (bool changed = true; changed;) {
        changed = false;
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (!operation.results.empty() && !foldable.contains(operation.results.front()) &&
                    result_foldable(operation)) {
                    foldable.insert(operation.results.begin(), operation.results.end());
                    changed = true;
                }
                for (const ir::Successor& successor : operation.successors) {
                    const auto target = blocks.find(successor.block);
                    if (target == blocks.end()) continue;
                    const auto& arguments = target->second->arguments;
                    for (std::size_t i = 0;
                         i < std::min(arguments.size(), successor.arguments.size()); ++i) {
                        if (foldable.contains(successor.arguments[i]))
                            changed |= foldable.insert(arguments[i].value).second;
                    }
                }
            }
        }
    }

    for (ir::BasicBlock& block : function.blocks) {
        for (ir::Operation& operation : block.operations) {
            if ((operation.opcode != ir::OpCode::kDiv &&
                 operation.opcode != ir::OpCode::kRemainder) ||
                !affected_type(operation) || !operand_foldable(operation.operands[0]))
                continue;
            // Division by a constant is lowered to a multiplication.
            if (operation.operands[1].kind == ir::OperandKind::kImmediate) continue;
            if (operation.operands[0].kind == ir::OperandKind::kImmediate &&
                immediate_is_safe(operation.operands[0], is_signed(operation)))
                continue;
            operation.attributes[std::string(kGuardedDividendAttribute)] = "true";
        }
    }
}

bool is_bit_count(const ir::Operation& operation) {
    if (operation.opcode != ir::OpCode::kCall || operation.operands.size() != 1 ||
        operation.results.empty() || !operation.attributes.contains("builtin"))
        return false;
    const auto callee = operation.attributes.find("callee");
    const ir::Type& type = operation.operands.front().type;
    return callee != operation.attributes.end() &&
           (callee->second == "clz" || callee->second == "popcount") &&
           type.kind == ir::TypeKind::kInteger && type.is_scalar() &&
           (type.bit_width == 32 || type.bit_width == 64);
}

void mark_narrow_bit_counts(ir::Function& function) {
    // Values that mix in an unknown word, so no sign extension is visible.
    std::unordered_set<ir::ValueId> full_width;
    const auto is_full_width = [&](const ir::Operand& operand) {
        return operand.kind == ir::OperandKind::kValue && full_width.contains(operand.value);
    };
    std::vector<ir::Operation*> counts;
    for (ir::BasicBlock& block : function.blocks) {
        for (ir::Operation& operation : block.operations) {
            if (is_bit_count(operation)) counts.push_back(&operation);
        }
    }
    if (counts.empty()) return;
    for (bool changed = true; changed;) {
        changed = false;
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (operation.results.size() != 1 || operation.result_types.size() != 1 ||
                    full_width.contains(operation.results.front()))
                    continue;
                const ir::Type& type = operation.result_types.front();
                if (type.kind != ir::TypeKind::kInteger || !type.is_scalar() || type.bit_width < 32)
                    continue;
                bool known = false;
                switch (operation.opcode) {
                    case ir::OpCode::kLoad: {
                        const auto width = operation.attributes.find("memory_bit_width");
                        const ir::Type* pointee =
                            operation.operands.empty() ? nullptr
                                                       : operation.operands.front().type.pointee();
                        const bool whole = width != operation.attributes.end()
                                               ? width->second == std::to_string(type.bit_width)
                                               : pointee != nullptr && *pointee == type;
                        known = whole && operation.operands.front().type.address_space ==
                                             ir::AddressSpace::kDevice;
                        break;
                    }
                    case ir::OpCode::kAdd:
                    case ir::OpCode::kSub:
                    case ir::OpCode::kBitAnd:
                    case ir::OpCode::kBitOr:
                    case ir::OpCode::kBitXor:
                        known = std::any_of(operation.operands.begin(), operation.operands.end(),
                                            is_full_width);
                        break;
                    default:
                        break;
                }
                if (known) changed |= full_width.insert(operation.results.front()).second;
            }
        }
    }
    for (ir::Operation* operation : counts) {
        if (!is_full_width(operation->operands.front()))
            operation->attributes[std::string(kGuardedBitCountAttribute)] = "true";
    }
}

} // namespace cumetal::metal::detail
