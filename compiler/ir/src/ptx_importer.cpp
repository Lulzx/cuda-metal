#include "cumetal/ir/ptx_importer.h"
#include "cumetal/ir/call_write_effects.h"

#include "cumetal/common/compile_trace.h"
#include "cumetal/passes/printf_lower.h"
#include "cumetal/ptx/parser.h"
#include "ptx_inline_asm.h"
#include "ptx_value_builder.h"
#include "ptx_bit_ops.h"
#include "ptx_module.h"
#include "ptx_instruction.h"
#include "ptx_text.h"
#include "ptx_cfg.h"

#include <cstring>
#include "ptx_tail_calls.h"
#include "ptx_parameters.h"
#include "ptx_pointer_inference.h"
#include "ptx_tuple_normalization.h"
#include "ptx_address_cancellation.h"
#include "ptx_address_alignment.h"
#include "ptx_address_demands.h"
#include "ptx_scalar_ranges.h"
#include "ptx_pointer_ranges.h"
#include "ptx_local_memory_ranges.h"
#include "ptx_local_zero_guards.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace cumetal::ir {
namespace {

using detail::LocalDepot;
using detail::ModuleConstantSymbol;
using detail::InitializedByteArray;
using detail::InitializedByteArrayScan;
using detail::scan_threadgroup_globals;
using detail::scan_local_depots;
using detail::scan_implicit_definitions;
using detail::scan_initialized_byte_arrays;
using detail::collect_operand_symbols;
using detail::scan_module_constant_symbols;
using detail::scan_module_global_symbols;
using detail::trim;
using detail::starts_with;

using detail::memory_vector_width;
using detail::root_opcode;
using detail::registers_in;
using detail::first_register;
using detail::destination_registers;
using detail::source_registers;
using detail::grouped_names;
using detail::parameter_name_from_operand;
using detail::branch_target;
using detail::is_conditional_branch;
using detail::is_terminating_instruction;
using detail::direct_call_target;

using Instruction = cumetal::ptx::EntryFunction::Instruction;

using detail::parameter_slot_offset;
using detail::RawBlock;
using detail::normalized_predicate;

std::uint32_t ptx_type_bits(std::string_view type) {
    for (std::uint32_t bits : {8U, 16U, 32U, 64U}) {
        if (type.find(std::to_string(bits)) != std::string_view::npos) {
            return bits;
        }
    }
    return 32;
}

Type ptx_scalar_type(std::string_view spelling) {
    if (spelling.find(".pred") != std::string_view::npos) {
        return Type::predicate();
    }
    const std::uint32_t bits = ptx_type_bits(spelling);
    if (spelling.find(".f") != std::string_view::npos) {
        return Type::floating(bits);
    }
    return Type::integer(bits);
}

Type ptx_cvt_result_type(std::string_view opcode) {
    std::size_t cursor = opcode.find('.');
    while (cursor != std::string_view::npos && cursor + 1 < opcode.size()) {
        const std::size_t begin = cursor + 1;
        const std::size_t end = opcode.find('.', begin);
        const std::string_view token = opcode.substr(
            begin, (end == std::string_view::npos ? opcode.size() : end) - begin);
        if (token.size() >= 2 &&
            (token.front() == 'u' || token.front() == 's' ||
             token.front() == 'b' || token.front() == 'f') &&
            std::all_of(token.begin() + 1, token.end(), [](char c) {
                return c >= '0' && c <= '9';
            })) {
            const std::uint32_t bits = static_cast<std::uint32_t>(
                std::stoul(std::string(token.substr(1))));
            return token.front() == 'f' ? Type::floating(bits)
                                        : Type::integer(bits);
        }
        cursor = end;
    }
    return ptx_scalar_type(opcode);
}

Type ptx_cvt_source_type(std::string_view opcode) {
    Type source = ptx_scalar_type(opcode);
    std::size_t cursor = opcode.find('.');
    while (cursor != std::string_view::npos && cursor + 1 < opcode.size()) {
        const std::size_t begin = cursor + 1;
        const std::size_t end = opcode.find('.', begin);
        const std::string_view token = opcode.substr(
            begin, (end == std::string_view::npos ? opcode.size() : end) - begin);
        if (token.size() >= 2 &&
            (token.front() == 'u' || token.front() == 's' ||
             token.front() == 'b' || token.front() == 'f') &&
            std::all_of(token.begin() + 1, token.end(), [](char c) {
                return c >= '0' && c <= '9';
            })) {
            const std::uint32_t bits = static_cast<std::uint32_t>(
                std::stoul(std::string(token.substr(1))));
            source = token.front() == 'f' ? Type::floating(bits)
                                          : Type::integer(bits);
        }
        cursor = end;
    }
    return source;
}

Type parameter_type(const cumetal::ptx::Parameter& parameter) {
    if (parameter.is_pointer) {
        return Type::pointer(Type::integer(8), AddressSpace::kDevice);
    }
    const Type scalar = ptx_scalar_type(parameter.type);
    const std::uint32_t scalar_size =
        std::max<std::uint32_t>(1, scalar.bit_width / 8);
    if (parameter.byte_size <= scalar_size) return scalar;

    std::vector<Type> fields;
    if (parameter.byte_size % 4 == 0 && parameter.alignment >= 4) {
        fields.assign(parameter.byte_size / 4, Type::integer(32));
    } else {
        fields.assign(parameter.byte_size, Type::integer(8));
    }
    return Type::aggregate(
        std::move(fields),
        "CuMetalPackedParam" + std::to_string(parameter.byte_size));
}

std::uint32_t type_size(const Type& type) {
    if (type.is_pointer()) return 8;
    if (type.kind == TypeKind::kPredicate) return 1;
    if (type.kind == TypeKind::kAggregate) {
        std::uint32_t total = 0;
        for (const Type& element : type.elements) total += type_size(element);
        return total;
    }
    return std::max<std::uint32_t>(1, type.bit_width / 8);
}

struct BuiltinSignature {
    std::string metal_name;
    // Extra operation attributes the emission site must carry, e.g. the
    // high-half/signedness pair that turns a kMul into a 64-bit mul.hi.
    std::vector<std::pair<std::string, std::string>> attributes;
    Type return_type;
    std::vector<Type> argument_types;
    bool tolerance_bounded = false;
    // True when the double-precision builtin has no software-ALU helper and
    // lower_to_msl evaluates it through binary32.
    bool fp64_via_f32 = false;
    // Non-kCall opcodes let a device-math name ride the arithmetic or
    // conversion lowering instead of emitting a call: __nv_dadd_rn is a real
    // binary64 add and __nv_double2int_rd a real binary64->i32 conversion.
    OpCode opcode = OpCode::kCall;
    std::string fp64_conversion;
    std::string rounding_mode;
};

// Double-precision libdevice names whose callee has no FP64 software-ALU
// primitive; lower_to_msl decodes the binary64 words and runs the Metal
// binary32 builtin.
static const std::unordered_set<std::string> kFp64ViaF32Builtins = {
    "__nv_exp",   "__nv_exp2",    "__nv_exp10",  "__nv_expm1",
    "__nv_log",   "__nv_log2",    "__nv_log10",  "__nv_log1p",
    "__nv_sin",   "__nv_cos",     "__nv_tan",    "__nv_asin",
    "__nv_acos",  "__nv_atan",    "__nv_atan2",  "__nv_sinh",
    "__nv_cosh",  "__nv_tanh",    "__nv_asinh",  "__nv_acosh",
    "__nv_atanh", "__nv_cbrt",    "__nv_erf",    "__nv_erfc",
    "__nv_pow",   "__nv_powi",    "__nv_fmod",   "__nv_fdim",
    "__nv_hypot", "__nv_ldexp",   "__nv_scalbn", "__nv_nextafter",
    "__nv_rcbrt",
};

std::optional<BuiltinSignature> cuda_builtin_signature(std::string_view name) {
    // Classification returns an int and takes one float or double. The MSL
    // backend lowers the float forms to Metal's bit-pattern builtins and the
    // double forms on the binary64 storage word, so both are exact in every
    // math and FP64 mode.
    static const std::unordered_map<std::string, std::pair<std::string, unsigned>>
        kClassifyBuiltins = {
            {"__nv_isnanf", {"isnan", 32}},      {"__nv_isnand", {"isnan", 64}},
            {"__nv_isinff", {"isinf", 32}},      {"__nv_isinfd", {"isinf", 64}},
            {"__nv_finitef", {"isfinite", 32}},  {"__nv_isfinited", {"isfinite", 64}},
            {"__nv_signbitf", {"signbit", 32}},  {"__nv_signbitd", {"signbit", 64}},
        };
    // Integer min/max lower like PTX min.s32/max.u64: a builtin whose
    // signedness is an attribute.
    static const std::unordered_map<std::string_view, std::tuple<const char*, unsigned, bool>>
        kIntegerMinMax = {
            {"__nv_min", {"min", 32, true}},     {"__nv_max", {"max", 32, true}},
            {"__nv_umin", {"min", 32, false}},   {"__nv_umax", {"max", 32, false}},
            {"__nv_llmin", {"min", 64, true}},   {"__nv_llmax", {"max", 64, true}},
            {"__nv_ullmin", {"min", 64, false}}, {"__nv_ullmax", {"max", 64, false}},
        };
    if (const auto minmax = kIntegerMinMax.find(name); minmax != kIntegerMinMax.end()) {
        const auto& [callee, bits, is_signed] = minmax->second;
        BuiltinSignature signature{
            .metal_name = callee,
            .return_type = Type::integer(bits),
            .argument_types = {Type::integer(bits), Type::integer(bits)},
        };
        if (is_signed) signature.attributes.emplace_back("signed", "true");
        return signature;
    }
    const auto classify = kClassifyBuiltins.find(std::string(name));
    if (classify != kClassifyBuiltins.end()) {
        return BuiltinSignature{
            .metal_name = classify->second.first,
            .return_type = Type::integer(32),
            .argument_types = {Type::floating(classify->second.second)},
        };
    }
    static const std::unordered_map<std::string, std::string> kDoubleBuiltins = {
        {"__nv_fma", "fma"}, {"__nv_sqrt", "sqrt"},
        {"__nv_rsqrt", "rsqrt"},
        {"__nv_fmin", "fmin"}, {"__nv_fmax", "fmax"},
        {"__nv_remainder", "remainder"}, {"__nv_floor", "floor"},
        {"__nv_ceil", "ceil"}, {"__nv_trunc", "trunc"},
        {"__nv_round", "round"}, {"__nv_rint", "rint"},
        {"__nv_fabs", "fabs"}, {"__nv_copysign", "copysign"},
        // No software-ALU helper exists for these; lower_to_msl evaluates
        // them through binary32 (see kFp64ViaF32Builtins).
        {"__nv_exp", "exp"}, {"__nv_exp2", "exp2"}, {"__nv_exp10", "exp10"},
        {"__nv_expm1", "expm1"}, {"__nv_log", "log"}, {"__nv_log2", "log2"},
        {"__nv_log10", "log10"}, {"__nv_log1p", "log1p"}, {"__nv_sin", "sin"},
        {"__nv_cos", "cos"}, {"__nv_tan", "tan"}, {"__nv_asin", "asin"},
        {"__nv_acos", "acos"}, {"__nv_atan", "atan"}, {"__nv_atan2", "atan2"},
        {"__nv_sinh", "sinh"}, {"__nv_cosh", "cosh"}, {"__nv_tanh", "tanh"},
        {"__nv_asinh", "asinh"}, {"__nv_acosh", "acosh"}, {"__nv_atanh", "atanh"},
        {"__nv_cbrt", "cbrt"}, {"__nv_erf", "erf"}, {"__nv_erfc", "erfc"},
        {"__nv_pow", "pow"}, {"__nv_fmod", "fmod"}, {"__nv_fdim", "fdim"},
        {"__nv_hypot", "hypot"}, {"__nv_nextafter", "nextafter"},
        {"__nv_rcbrt", "__cumetal_rcbrt"},
    };
    const auto double_builtin = kDoubleBuiltins.find(std::string(name));
    if (double_builtin != kDoubleBuiltins.end()) {
        static const std::unordered_set<std::string> kBinaryDoubleBuiltins = {
            "__nv_fmin",   "__nv_fmax",    "__nv_remainder", "__nv_atan2",
            "__nv_pow",    "__nv_fmod",    "__nv_fdim",      "__nv_hypot",
            "__nv_copysign", "__nv_nextafter",
        };
        const std::size_t arity =
            name == "__nv_fma" ? 3
            : kBinaryDoubleBuiltins.contains(std::string(name)) ? 2 : 1;
        return BuiltinSignature{
            .metal_name = double_builtin->second,
            .return_type = Type::floating(64),
            .argument_types = std::vector<Type>(arity, Type::floating(64)),
            .fp64_via_f32 = kFp64ViaF32Builtins.contains(std::string(name)),
        };
    }
    static const std::unordered_map<std::string, std::string> kFloatBuiltins = {
        {"__nv_fminf", "fmin"}, {"__nv_fmaxf", "fmax"},
        {"__nv_sqrtf", "sqrt"}, {"__nv_rsqrtf", "rsqrt"},
        {"__nv_fabsf", "fabs"}, {"__nv_acosf", "acos"},
        {"__nv_expf", "exp"}, {"__nv_fast_expf", "exp"},
        {"__nv_exp2f", "exp2"}, {"__nv_exp10f", "exp10"},
        {"__nv_fast_exp10f", "exp10"},
        {"__nv_expm1f", "expm1"}, {"__nv_logf", "log"},
        {"__nv_log2f", "log2"}, {"__nv_log10f", "log10"},
        {"__nv_log1pf", "log1p"}, {"__nv_sinf", "sin"},
        {"__nv_cosf", "cos"}, {"__nv_tanf", "tan"},
        {"__nv_sinhf", "sinh"}, {"__nv_coshf", "cosh"},
        {"__nv_tanhf", "tanh"}, {"__nv_asinf", "asin"},
        {"__nv_atanf", "atan"}, {"__nv_atan2f", "atan2"},
        {"__nv_asinhf", "asinh"}, {"__nv_acoshf", "acosh"},
        {"__nv_atanhf", "atanh"}, {"__nv_cbrtf", "cbrt"},
        {"__nv_erff", "erf"}, {"__nv_erfcf", "erfc"},
        {"__nv_floorf", "floor"}, {"__nv_ceilf", "ceil"},
        {"__nv_truncf", "trunc"}, {"__nv_roundf", "round"},
        {"__nv_rintf", "rint"}, {"__nv_powf", "pow"},
        {"__nv_hypotf", "hypot"}, {"__nv_fmodf", "fmod"},
        {"__nv_copysignf", "copysign"}, {"__nv_fdimf", "fdim"},
        {"__nv_remainderf", "remainder"}, {"__nv_fmaf", "fma"},
        {"__nv_fast_sinf", "sin"}, {"__nv_fast_cosf", "cos"},
        {"__nv_fast_tanf", "tan"}, {"__nv_fast_logf", "log"},
        {"__nv_fast_log2f", "log2"}, {"__nv_fast_log10f", "log10"},
        {"__nv_fast_powf", "pow"}, {"__nv_nextafterf", "nextafter"},
        {"__nv_saturatef", "saturate"}, {"__nv_rcbrtf", "__cumetal_rcbrt"},
        {"__nv_fdividef", "__cumetal_fdivide"},
        {"__nv_fast_fdividef", "__cumetal_fdivide"},
    };
    const auto builtin = kFloatBuiltins.find(std::string(name));
    if (builtin != kFloatBuiltins.end()) {
        const std::size_t arity =
            name == "__nv_fmaf" ? 3 :
            (name == "__nv_atan2f" || name == "__nv_powf" ||
             name == "__nv_hypotf" || name == "__nv_fmodf" ||
             name == "__nv_copysignf" || name == "__nv_fdimf" ||
             name == "__nv_remainderf" || name == "__nv_fminf" ||
             name == "__nv_fmaxf" || name == "__nv_nextafterf" ||
             name == "__nv_fast_powf" || name == "__nv_fdividef" ||
             name == "__nv_fast_fdividef" ? 2 : 1);
        static const std::unordered_set<std::string> kExpandedMath = {
            "__nv_expm1f", "__nv_log1pf", "__nv_cbrtf", "__nv_erff",
            "__nv_erfcf", "__nv_hypotf", "__nv_remainderf", "__nv_rcbrtf",
        };
        return BuiltinSignature{
            .metal_name = builtin->second,
            .return_type = Type::floating(32),
            .argument_types = std::vector<Type>(arity, Type::floating(32)),
            .tolerance_bounded = kExpandedMath.contains(std::string(name)),
        };
    }
    // Float <-> integer conversions. The rounding mode is part of the name and
    // applies to the float before the cast, so float->int goes through a helper
    // that lower_to_msl expands into round-then-cast rather than a bare cast.
    // Int->float is a plain numeric conversion in every mode.
    static const std::unordered_map<std::string, std::string> kFloatToIntBuiltins = {
        {"__nv_float2int_rn", "__cumetal_float2int_rne"},
        {"__nv_float2int_rz", "__cumetal_float2int_rtz"},
        {"__nv_float2int_ru", "__cumetal_float2int_rtp"},
        {"__nv_float2int_rd", "__cumetal_float2int_rtn"},
        {"__nv_float2uint_rn", "__cumetal_float2uint_rne"},
        {"__nv_float2uint_rz", "__cumetal_float2uint_rtz"},
        {"__nv_float2uint_ru", "__cumetal_float2uint_rtp"},
        {"__nv_float2uint_rd", "__cumetal_float2uint_rtn"},
    };
    const auto float_to_int = kFloatToIntBuiltins.find(std::string(name));
    if (float_to_int != kFloatToIntBuiltins.end()) {
        return BuiltinSignature{
            .metal_name = float_to_int->second,
            .return_type = Type::integer(32),
            .argument_types = {Type::floating(32)},
        };
    }
    static const std::unordered_map<std::string, std::string> kFloatToLongBuiltins = {
        {"__nv_float2ll_rn", "__cumetal_float2int_rne"},
        {"__nv_float2ll_rz", "__cumetal_float2int_rtz"},
        {"__nv_float2ll_ru", "__cumetal_float2int_rtp"},
        {"__nv_float2ll_rd", "__cumetal_float2int_rtn"},
        {"__nv_float2ull_rn", "__cumetal_float2uint_rne"},
        {"__nv_float2ull_rz", "__cumetal_float2uint_rtz"},
        {"__nv_float2ull_ru", "__cumetal_float2uint_rtp"},
        {"__nv_float2ull_rd", "__cumetal_float2uint_rtn"},
    };
    const auto float_to_long = kFloatToLongBuiltins.find(std::string(name));
    if (float_to_long != kFloatToLongBuiltins.end()) {
        return BuiltinSignature{
            .metal_name = float_to_long->second,
            .return_type = Type::integer(64),
            .argument_types = {Type::floating(32)},
        };
    }
    if (name == "__nv_float_as_uint" || name == "__nv_float_as_int") {
        return BuiltinSignature{
            .metal_name = "__cumetal_float_as_uint",
            .return_type = Type::integer(32),
            .argument_types = {Type::floating(32)},
        };
    }
    if (name == "__nv_uint_as_float" || name == "__nv_int_as_float") {
        return BuiltinSignature{
            .metal_name = "__cumetal_uint_as_float",
            .return_type = Type::floating(32),
            .argument_types = {Type::integer(32)},
        };
    }
    // 64-bit bit counts return a 32-bit int; bit reversal keeps its width.
    if (name == "__nv_popcll" || name == "__nv_clzll" || name == "__nv_ffsll") {
        return BuiltinSignature{
            .metal_name = name == "__nv_popcll" ? "popcount" :
                          name == "__nv_clzll" ? "clz" : "__cumetal_ffs",
            .return_type = Type::integer(32),
            .argument_types = {Type::integer(64)},
        };
    }
    if (name == "__nv_brev" || name == "__nv_brevll") {
        const unsigned bits = name == "__nv_brevll" ? 64 : 32;
        return BuiltinSignature{
            .metal_name = "reverse_bits",
            .return_type = Type::integer(bits),
            .argument_types = {Type::integer(bits)},
        };
    }
    // The high half of a 32x32 product, as for PTX mul.hi.u32/.s32 (the 64-bit
    // forms are below).
    if (name == "__nv_umulhi" || name == "__nv_mulhi") {
        BuiltinSignature signature{
            .attributes = {{"high_half", "true"}},
            .return_type = Type::integer(32),
            .argument_types = {Type::integer(32), Type::integer(32)},
            .opcode = OpCode::kMul,
        };
        if (name == "__nv_mulhi") signature.attributes.emplace_back("signed", "true");
        return signature;
    }
    if (name == "__nv_popc" || name == "__nv_clz" || name == "__nv_abs" ||
        name == "__nv_ffs") {
        return BuiltinSignature{
            .metal_name = name == "__nv_popc" ? "popcount" :
                          name == "__nv_clz" ? "clz" :
                          name == "__nv_abs" ? "__cumetal_signed_abs" :
                                               "__cumetal_ffs",
            .return_type = Type::integer(32),
            .argument_types = {Type::integer(32)},
        };
    }
    if (name == "__nv_frexpf") {
        return BuiltinSignature{
            .metal_name = "frexp",
            .return_type = Type::floating(32),
            .argument_types = {
                Type::floating(32),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
        };
    }
    if (name == "__nv_frexp") {
        return BuiltinSignature{
            .metal_name = "frexp",
            .return_type = Type::floating(64),
            .argument_types = {
                Type::floating(64),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
            .fp64_via_f32 = true,
        };
    }
    if (name == "__nv_modf") {
        return BuiltinSignature{
            .metal_name = "modf",
            .return_type = Type::floating(64),
            .argument_types = {
                Type::floating(64),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
            .fp64_via_f32 = true,
        };
    }
    if (name == "__nv_sincos") {
        return BuiltinSignature{
            .metal_name = "sincos",
            .return_type = Type::void_type(),
            .argument_types = {
                Type::floating(64),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
            .fp64_via_f32 = true,
        };
    }
    if (name == "__nv_modff") {
        return BuiltinSignature{
            .metal_name = "modf",
            .return_type = Type::floating(32),
            .argument_types = {
                Type::floating(32),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
        };
    }
    if (name == "__nv_sincosf" || name == "__nv_fast_sincosf") {
        return BuiltinSignature{
            .metal_name = "sincos",
            .return_type = Type::void_type(),
            .argument_types = {
                Type::floating(32),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
        };
    }
    if (name == "__nv_ldexpf" || name == "__nv_scalbnf") {
        return BuiltinSignature{
            .metal_name = "ldexp",
            .return_type = Type::floating(32),
            .argument_types = {Type::floating(32), Type::integer(32)},
        };
    }
    if (name == "__nv_powif") {
        return BuiltinSignature{
            .metal_name = "pow",
            .return_type = Type::floating(32),
            .argument_types = {Type::floating(32), Type::integer(32)},
        };
    }
    // Double libdevice calls whose second operand is an integer exponent or
    // that still lack a software-ALU primitive evaluate through binary32.
    if (name == "__nv_ldexp" || name == "__nv_scalbn") {
        return BuiltinSignature{
            .metal_name = "ldexp",
            .return_type = Type::floating(64),
            .argument_types = {Type::floating(64), Type::integer(32)},
            .fp64_via_f32 = true,
        };
    }
    if (name == "__nv_powi") {
        return BuiltinSignature{
            .metal_name = "pow",
            .return_type = Type::floating(64),
            .argument_types = {Type::floating(64), Type::integer(32)},
            .fp64_via_f32 = true,
        };
    }
    // IEEE arithmetic spelled as device functions. These become real IR ops
    // rather than calls, so the binary64 forms reach the same software-ALU
    // lowering as add.rn.f64 and friends in every FP64 mode.
    static const std::unordered_map<std::string, OpCode> kFp64ArithBuiltins = {
        {"__nv_dadd_rn", OpCode::kAdd}, {"__nv_dsub_rn", OpCode::kSub},
        {"__nv_dmul_rn", OpCode::kMul}, {"__nv_ddiv_rn", OpCode::kDiv},
    };
    if (const auto arith = kFp64ArithBuiltins.find(std::string(name));
        arith != kFp64ArithBuiltins.end()) {
        BuiltinSignature signature{
            .return_type = Type::floating(64),
            .argument_types = {Type::floating(64), Type::floating(64)},
            .opcode = arith->second,
        };
        // __dadd_rn/__dsub_rn/__dmul_rn are never contracted into an FMA.
        if (arith->second != OpCode::kDiv) signature.attributes.push_back({"fp_contract", "off"});
        return signature;
    }
    static const std::unordered_map<std::string, OpCode> kFloatArithBuiltins = {
        {"__nv_fadd_rn", OpCode::kAdd}, {"__nv_fsub_rn", OpCode::kSub},
        {"__nv_fmul_rn", OpCode::kMul}, {"__nv_fdiv_rn", OpCode::kDiv},
        {"__nv_fmaf_rn", OpCode::kFma}, {"__nv_fmaf_ieee_rn", OpCode::kFma},
    };
    if (const auto arith = kFloatArithBuiltins.find(std::string(name));
        arith != kFloatArithBuiltins.end()) {
        const std::size_t arity = arith->second == OpCode::kFma ? 3 : 2;
        BuiltinSignature signature{
            .return_type = Type::floating(32),
            .argument_types = std::vector<Type>(arity, Type::floating(32)),
            .opcode = arith->second,
        };
        // CUDA guarantees __fadd_rn/__fsub_rn/__fmul_rn are never contracted
        // into an FMA, whatever --fmad says.
        if (arith->second == OpCode::kAdd || arith->second == OpCode::kSub ||
            arith->second == OpCode::kMul)
            signature.attributes.push_back({"fp_contract", "off"});
        return signature;
    }
    // Directed-rounding interval intrinsics stay calls (metal_name is the
    // stem plus suffix, e.g. "fadd_rd"); both lowerings route them through
    // the correctly-rounded vf64 software ALU. Binary32 forms widen each
    // operand to binary64, run the vf64 op, and convert back with the
    // requested rounding — exact for add/sub/mul since those operands'
    // products and sums always fit in the binary64 significand.
    if (name.starts_with("__nv_") && name.size() > 8) {
        const std::string_view suffix = name.substr(name.size() - 3);
        if (suffix == "_rd" || suffix == "_ru" || suffix == "_rz") {
            const std::string_view stem = name.substr(5, name.size() - 8);
            static const std::unordered_set<std::string_view> kDirectedStems = {
                "fadd", "fsub", "fmul", "fdiv", "frcp", "fsqrt", "fmaf",
                "dadd", "dsub", "dmul", "ddiv", "drcp", "dsqrt", "fma",
            };
            if (kDirectedStems.contains(stem)) {
                const bool is_double = stem.front() == 'd' || stem == "fma";
                const std::size_t arity =
                    stem == "fma" || stem == "fmaf" ? 3
                    : stem.ends_with("rcp") || stem.ends_with("sqrt") ? 1
                                                                      : 2;
                return BuiltinSignature{
                    .metal_name = std::string(stem) + std::string(suffix),
                    .return_type = Type::floating(is_double ? 64 : 32),
                    .argument_types = std::vector<Type>(
                        arity, Type::floating(is_double ? 64 : 32)),
                };
            }
        }
    }
    // __nv_frcp_rn is the correctly-rounded reciprocal; binary32 division is
    // already IEEE rne so it composes as 1.0f/x. __nv_frsqrt_rn has no exact
    // reciprocal-sqrt primitive, so it composes as 1.0f/sqrt(x) (~1 ulp).
    // __nv_drcp_rn divides in the active binary64 mode, which is exact.
    if (name == "__nv_frcp_rn" || name == "__nv_frsqrt_rn" ||
        name == "__nv_drcp_rn") {
        const bool is_double = name == "__nv_drcp_rn";
        return BuiltinSignature{
            .metal_name = name == "__nv_frsqrt_rn" ? "frsqrt_rn" : "rcp",
            .return_type = Type::floating(is_double ? 64 : 32),
            .argument_types = {Type::floating(is_double ? 64 : 32)},
            .tolerance_bounded = name == "__nv_frsqrt_rn",
        };
    }
    // __umul64hi / __mul64hi are the top half of a 64x64 product. They are on
    // the hot path of every 3-D AMReX ParallelFor through FastDivmodU64, and
    // the typed backend already owns a 64-bit high product for PTX mul.hi; ride
    // that rather than emitting a call Metal has no 64-bit builtin for.
    if (name == "__nv_umul64hi" || name == "__nv_mul64hi") {
        const bool is_signed = name == "__nv_mul64hi";
        BuiltinSignature signature{
            .return_type = Type::integer(64),
            .argument_types = {Type::integer(64), Type::integer(64)},
            .opcode = OpCode::kMul,
        };
        signature.attributes.push_back({"high_half", "true"});
        if (is_signed) signature.attributes.push_back({"signed", "true"});
        return signature;
    }
    if (name == "__nv_fsqrt_rn") {
        return BuiltinSignature{
            .metal_name = "sqrt",
            .return_type = Type::floating(32),
            .argument_types = {Type::floating(32)},
        };
    }
    if (name == "__nv_dsqrt_rn") {
        return BuiltinSignature{
            .metal_name = "sqrt",
            .return_type = Type::floating(64),
            .argument_types = {Type::floating(64)},
        };
    }
    // __nv_<src>2double_<mode> and __nv_double2<dst>_<mode> are real
    // binary64 conversions, not calls: they become kConvert ops carrying the
    // software-FP64 conversion kind and the encoded rounding mode. The float
    // variants are already covered by kFloatToIntBuiltins/kIntToFloat above.
    if (name.starts_with("__nv_")) {
        const std::size_t mode_sep = name.rfind('_');
        const std::string_view suffix =
            mode_sep == std::string_view::npos
                ? std::string_view{}
                : std::string_view(name).substr(mode_sep + 1);
        static const std::unordered_map<std::string_view, const char*>
            kRoundSuffix = {
                {"rn", "0u"}, {"rz", "1u"}, {"rd", "2u"}, {"ru", "3u"},
            };
        const auto rounding = kRoundSuffix.find(suffix);
        if (rounding != kRoundSuffix.end() &&
            name.substr(0, mode_sep).find("double") != std::string_view::npos) {
            const std::string body(name.substr(5, mode_sep - 5));
            const std::size_t two = body.find('2');
            if (two != std::string::npos) {
                const std::string source = body.substr(0, two);
                const std::string destination = body.substr(two + 1);
                auto int_type = [](const std::string& kind) -> Type {
                    return kind == "ll" || kind == "ull" ? Type::integer(64)
                                                         : Type::integer(32);
                };
                if (destination == "double" &&
                    (source == "int" || source == "ll" || source == "uint" ||
                     source == "ull")) {
                    return BuiltinSignature{
                        .return_type = Type::floating(64),
                        .argument_types = {int_type(source)},
                        .opcode = OpCode::kConvert,
                        .fp64_conversion = source.front() == 'u'
                                               ? "unsigned_to_f64"
                                               : "signed_to_f64",
                        .rounding_mode = rounding->second,
                    };
                }
                if (source == "double" &&
                    (destination == "int" || destination == "ll" ||
                     destination == "uint" || destination == "ull" ||
                     destination == "float")) {
                    const bool to_float = destination == "float";
                    return BuiltinSignature{
                        .return_type = to_float ? Type::floating(32)
                                                : int_type(destination),
                        .argument_types = {Type::floating(64)},
                        .opcode = OpCode::kConvert,
                        .fp64_conversion =
                            to_float ? "f64_to_f32"
                            : destination.front() == 'u' ? "f64_to_unsigned"
                                                         : "f64_to_signed",
                        .rounding_mode = rounding->second,
                    };
                }
            }
        }
    }
    // Raw binary64 storage-word access. hiloint2double packs two u32 halves;
    // double2hiint/double2loint extract them. Bit-exact in every FP64 mode.
    if (name == "__nv_hiloint2double") {
        return BuiltinSignature{
            .metal_name = "hiloint2double",
            .return_type = Type::floating(64),
            .argument_types = {Type::integer(32), Type::integer(32)},
        };
    }
    if (name == "__nv_double2hiint" || name == "__nv_double2loint") {
        return BuiltinSignature{
            .metal_name = std::string(name == "__nv_double2hiint"
                                          ? "double2hiint"
                                          : "double2loint"),
            .return_type = Type::integer(32),
            .argument_types = {Type::floating(64)},
        };
    }
    // __longlong_as_double / __double_as_longlong are a plain reinterpretation
    // of the 64-bit storage word, like `mov.b64` between .f64 and .b64. clang
    // leaves them as libdevice calls under -nocudalib; math_constants.h spells
    // CUDART_INF and friends through __longlong_as_double, so without this
    // any kernel using those constants failed typed-PTX import (#218).
    if (name == "__nv_longlong_as_double" || name == "__nv_double_as_longlong") {
        const bool to_double = name == "__nv_longlong_as_double";
        return BuiltinSignature{
            .attributes = {{"bitcast", "true"}},
            .return_type = to_double ? Type::floating(64) : Type::integer(64),
            .argument_types = {to_double ? Type::integer(64) : Type::floating(64)},
            .opcode = OpCode::kConvert,
        };
    }
    // sinpi/cospi map to the Metal builtins; sincospi keeps the pointer-out
    // ABI like sincos. logb is the unbiased exponent as a float, ilogb as an
    // int. The double forms evaluate through binary32 like the rest of the
    // transcendental surface.
    if (name == "__nv_sinpif" || name == "__nv_sinpi" ||
        name == "__nv_cospif" || name == "__nv_cospi") {
        const bool is_double = name.back() != 'f';
        return BuiltinSignature{
            .metal_name = name.find("sinpi") != std::string_view::npos
                              ? "sinpi"
                              : "cospi",
            .return_type = Type::floating(is_double ? 64 : 32),
            .argument_types = {Type::floating(is_double ? 64 : 32)},
            .fp64_via_f32 = is_double,
        };
    }
    if (name == "__nv_sincospif" || name == "__nv_sincospi") {
        const bool is_double = name.back() != 'f';
        const Type scalar = Type::floating(is_double ? 64 : 32);
        return BuiltinSignature{
            .metal_name = "sincospi",
            .return_type = Type::void_type(),
            .argument_types = {
                scalar,
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
            .fp64_via_f32 = is_double,
        };
    }
    if (name == "__nv_logbf" || name == "__nv_logb") {
        const bool is_double = name.back() != 'f';
        return BuiltinSignature{
            .metal_name = "logb",
            .return_type = Type::floating(is_double ? 64 : 32),
            .argument_types = {Type::floating(is_double ? 64 : 32)},
            .fp64_via_f32 = is_double,
        };
    }
    if (name == "__nv_ilogbf" || name == "__nv_ilogb") {
        const bool is_double = name.back() != 'f';
        return BuiltinSignature{
            .metal_name = "ilogb",
            .return_type = Type::integer(32),
            .argument_types = {Type::floating(is_double ? 64 : 32)},
            .fp64_via_f32 = is_double,
        };
    }
    if (name == "__nv_llrintf" || name == "__nv_llrint" ||
        name == "__nv_llroundf" || name == "__nv_llround") {
        const bool is_double = name.back() != 'f';
        return BuiltinSignature{
            .metal_name = name.find("llrint") != std::string_view::npos
                              ? "llrint"
                              : "llround",
            .return_type = Type::integer(64),
            .argument_types = {Type::floating(is_double ? 64 : 32)},
            .fp64_via_f32 = is_double,
        };
    }
    if (name == "__nv_remquof" || name == "__nv_remquo") {
        const bool is_double = name.back() != 'f';
        const Type scalar = Type::floating(is_double ? 64 : 32);
        return BuiltinSignature{
            .metal_name = "remquo",
            .return_type = scalar,
            .argument_types = {
                scalar, scalar,
                Type::pointer(Type::integer(8), AddressSpace::kPrivate),
            },
            .tolerance_bounded = !is_double,
            .fp64_via_f32 = is_double,
        };
    }
    // Multi-argument norms without a Metal builtin compose from sqrt/fabs.
    static const std::unordered_map<std::string, unsigned> kNormBuiltins = {
        {"__nv_norm3df", 3}, {"__nv_norm3d", 3},
        {"__nv_norm4df", 4}, {"__nv_norm4d", 4},
        {"__nv_rnorm3df", 3}, {"__nv_rnorm3d", 3},
        {"__nv_rnorm4df", 4}, {"__nv_rnorm4d", 4},
        {"__nv_rhypotf", 2}, {"__nv_rhypot", 2},
    };
    if (const auto norm = kNormBuiltins.find(std::string(name));
        norm != kNormBuiltins.end()) {
        const bool is_double = name.back() != 'f';
        const Type scalar = Type::floating(is_double ? 64 : 32);
        std::string metal = norm->first.substr(5);
        if (metal.back() == 'f') metal.pop_back();
        return BuiltinSignature{
            .metal_name = std::move(metal),
            .return_type = scalar,
            .argument_types = std::vector<Type>(norm->second, scalar),
            .tolerance_bounded = !is_double,
            .fp64_via_f32 = is_double,
        };
    }
    // Inverse-error-function and gamma family. None has a Metal builtin; each
    // lowers through a numerically-tested binary32 expansion, so the float
    // forms are tolerance-bounded and the double forms evaluate through
    // binary32 under emulation.
    static const std::unordered_set<std::string> kExpansionBuiltins = {
        "__nv_erfcxf",  "__nv_erfcx",
        "__nv_normcdff", "__nv_normcdf",
        "__nv_normcdfinvf", "__nv_normcdfinv",
        "__nv_erfinvf", "__nv_erfinv",
        "__nv_erfcinvf", "__nv_erfcinv",
        "__nv_tgammaf", "__nv_tgamma",
        "__nv_lgammaf", "__nv_lgamma",
    };
    if (kExpansionBuiltins.contains(std::string(name))) {
        // The double spelling is the bare base name; the float form appends
        // 'f'. A trailing 'f' only marks float when the stripped name is also
        // a known builtin -- __nv_normcdf is double, __nv_normcdff is float.
        const bool is_double =
            name.back() != 'f' ||
            !kExpansionBuiltins.contains(std::string(name.substr(0, name.size() - 1)));
        const Type scalar = Type::floating(is_double ? 64 : 32);
        std::string metal(name.substr(5));
        if (!is_double && metal.back() == 'f') metal.pop_back();
        return BuiltinSignature{
            .metal_name = std::move(metal),
            .return_type = scalar,
            .argument_types = {scalar},
            .tolerance_bounded = !is_double,
            .fp64_via_f32 = is_double,
        };
    }
    return std::nullopt;
}

std::int64_t memory_operand_offset(std::string_view operand) {
    const std::size_t open = operand.find('[');
    const std::size_t close = operand.find(']');
    if (open == std::string_view::npos || close == std::string_view::npos || close <= open) {
        return 0;
    }
    const std::string inside = trim(operand.substr(open + 1, close - open - 1));
    const std::size_t sign = inside.find_first_of("+-");
    if (sign == std::string::npos) return 0;
    try {
        const std::int64_t magnitude = std::stoll(trim(std::string_view(inside).substr(sign + 1)));
        return inside[sign] == '-' ? -magnitude : magnitude;
    } catch (...) {
        return 0;
    }
}

OpCode arithmetic_opcode(std::string_view root) {
    if (root == "add") return OpCode::kAdd;
    if (root == "sub") return OpCode::kSub;
    if (root == "mul" || root == "mad") return OpCode::kMul;
    if (root == "div") return OpCode::kDiv;
    if (root == "rem") return OpCode::kRemainder;
    if (root == "fma") return OpCode::kFma;
    if (root == "neg") return OpCode::kNegate;
    if (root == "and") return OpCode::kBitAnd;
    if (root == "or") return OpCode::kBitOr;
    if (root == "xor") return OpCode::kBitXor;
    if (root == "shl") return OpCode::kShiftLeft;
    if (root == "shr") return OpCode::kShiftRight;
    return OpCode::kInvalid;
}

std::string comparison_predicate(std::string_view opcode) {
    static constexpr std::string_view kPredicates[] = {
        "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs",
        "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan",
    };
    for (std::string_view predicate : kPredicates) {
        const std::string token = "." + std::string(predicate) + ".";
        if (opcode.find(token) != std::string_view::npos) {
            return std::string(predicate);
        }
    }
    return "eq";
}

bool has_signed_integer_type(std::string_view opcode) {
    return opcode.find(".s8") != std::string_view::npos ||
           opcode.find(".s16") != std::string_view::npos ||
           opcode.find(".s32") != std::string_view::npos ||
           opcode.find(".s64") != std::string_view::npos;
}

bool cvt_has_signed_source(std::string_view opcode) {
    return opcode.ends_with(".s8") || opcode.ends_with(".s16") ||
           opcode.ends_with(".s32") || opcode.ends_with(".s64");
}

bool cvt_has_signed_destination(std::string_view opcode) {
    std::size_t cursor = opcode.find('.');
    while (cursor != std::string_view::npos && cursor + 1 < opcode.size()) {
        const auto begin = cursor + 1;
        const auto end = opcode.find('.', begin);
        const auto token = opcode.substr(begin, (end == std::string_view::npos ? opcode.size() : end) - begin);
        if (token.size() >= 2 &&
            (token.front() == 'u' || token.front() == 's' || token.front() == 'b' || token.front() == 'f') &&
            std::all_of(token.begin() + 1, token.end(), [](char c) { return c >= '0' && c <= '9'; }))
            return token.front() == 's';
        cursor = end;
    }
    return false;
}

// The vf64 conversion helpers take the same mode encoding as
// vf64_rounding_mode in lower_to_llvm.cpp: 0=rne, 1=rtz, 2=rtn, 3=rtp.
// PTX spells them .rn/.rz/.rm/.rp for float destinations and
// .rni/.rzi/.rmi/.rpi for integer destinations; a bare cvt to an integer
// destination defaults to rtz and to float defaults to rne.
std::string cvt_rounding_mode(std::string_view opcode) {
    if (opcode.find(".rni.") != std::string::npos ||
        opcode.find(".rn.") != std::string::npos) return "0u";
    if (opcode.find(".rzi.") != std::string::npos ||
        opcode.find(".rz.") != std::string::npos) return "1u";
    if (opcode.find(".rmi.") != std::string::npos ||
        opcode.find(".rm.") != std::string::npos) return "2u";
    if (opcode.find(".rpi.") != std::string::npos ||
        opcode.find(".rp.") != std::string::npos) return "3u";
    const Type destination = ptx_cvt_result_type(opcode);
    return destination.kind == TypeKind::kInteger ? "1u" : "0u";
}

MemoryScope memory_scope_from_opcode(std::string_view opcode) {
    if (opcode.find(".cta") != std::string_view::npos ||
        opcode.find(".shared") != std::string_view::npos) {
        return MemoryScope::kThreadgroup;
    }
    if (opcode.find(".warp") != std::string_view::npos) {
        return MemoryScope::kSimdgroup;
    }
    if (opcode.find(".sys") != std::string_view::npos) {
        return MemoryScope::kSystem;
    }
    return MemoryScope::kDevice;
}

MemoryOrdering memory_ordering_from_opcode(std::string_view opcode) {
    if (opcode.find(".acq_rel") != std::string_view::npos) return MemoryOrdering::kAcquireRelease;
    if (opcode.find(".acquire") != std::string_view::npos) return MemoryOrdering::kAcquire;
    if (opcode.find(".release") != std::string_view::npos) return MemoryOrdering::kRelease;
    if (opcode.find(".sc") != std::string_view::npos) return MemoryOrdering::kSequentiallyConsistent;
    return MemoryOrdering::kRelaxed;
}

// Kernels a module launches but another translation unit defines. PTX declares
// them `.extern .func NAME (...)` with no result, exactly like a missing device
// function, so accept them only in a module that launches and has no indirect
// call: there the address can be nothing but a launch token, which the runtime
// looks up in every registered module and reports when none defines it.
std::unordered_set<std::string> external_kernels(std::string_view ptx) {
    std::unordered_set<std::string> names;
    if (ptx.find("cudaLaunchDevice") == std::string_view::npos ||
        ptx.find(".callprototype") != std::string_view::npos)
        return names;
    static const std::regex declaration(R"(\.extern\s+\.func\s+([A-Za-z_$][\w$]*)\s*\()");
    const std::string text(ptx);
    for (std::sregex_iterator it(text.begin(), text.end(), declaration), end; it != end; ++it)
        names.insert((*it)[1].str());
    return names;
}

// PTX bodies for the CUDA runtime calls a kernel may make around a device-side
// launch. Declared-only in the module, they are compiled like any other helper.
//
// The host runs queued launches and copies one after another in issue order, so
// a device stream needs no state: any handle distinct from the default streams
// will do. A launch or copy that cannot be queued or run is reported by the host
// from the parent's launch, which leaves no error for the device to read.
std::string device_runtime_definitions(std::string_view ptx) {
    static constexpr std::pair<std::string_view, std::string_view> kDefinitions[] = {
        {"cudaStreamCreateWithFlags", R"ptx(
.visible .func (.param .b32 func_retval0) cudaStreamCreateWithFlags(
    .param .b64 cudaStreamCreateWithFlags_param_0,
    .param .b32 cudaStreamCreateWithFlags_param_1
)
{
    .reg .b64 %rd<2>;
    ld.param.b64 %rd1, [cudaStreamCreateWithFlags_param_0];
    st.b64 [%rd1], 256;
    st.param.b32 [func_retval0], 0;
    ret;
}
)ptx"},
        {"cudaStreamDestroy", R"ptx(
.visible .func (.param .b32 func_retval0) cudaStreamDestroy(
    .param .b64 cudaStreamDestroy_param_0
)
{
    st.param.b32 [func_retval0], 0;
    ret;
}
)ptx"},
        {"cudaGetLastError", R"ptx(
.visible .func (.param .b32 func_retval0) cudaGetLastError()
{
    st.param.b32 [func_retval0], 0;
    ret;
}
)ptx"},
        {"cudaPeekAtLastError", R"ptx(
.visible .func (.param .b32 func_retval0) cudaPeekAtLastError()
{
    st.param.b32 [func_retval0], 0;
    ret;
}
)ptx"},
        // Reached only after an error, which the calls above never report.
        {"cudaGetErrorString", R"ptx(
.visible .func (.param .b64 func_retval0) cudaGetErrorString(
    .param .b32 cudaGetErrorString_param_0
)
{
    st.param.b64 [func_retval0], 0;
    ret;
}
)ptx"},
    };
    std::string definitions;
    for (const auto& [name, body] : kDefinitions) {
        // Only for a declaration, `.extern .func (...) name`: a module that
        // defines the symbol itself keeps its own body.
        for (std::size_t at = ptx.find(".extern"); at != std::string_view::npos;
             at = ptx.find(".extern", at + 1)) {
            const std::string_view declaration = ptx.substr(at, ptx.find(';', at) - at);
            const std::size_t found = declaration.find(name);
            if (found == std::string_view::npos || declaration.find(".func") == std::string_view::npos)
                continue;
            const char before = declaration[found - 1];
            const std::size_t end = found + name.size();
            if (std::isspace(static_cast<unsigned char>(before)) &&
                (end == declaration.size() || declaration[end] == '(' ||
                 std::isspace(static_cast<unsigned char>(declaration[end])))) {
                definitions += body;
                break;
            }
        }
    }
    return definitions;
}

// A load or store that PTX makes single-copy atomic and visible across thread
// blocks: `.relaxed`/`.acquire`/`.release` at `.gpu`/`.sys` scope, or
// `.volatile`, on global (or generic) memory. CUB's decoupled look-back publishes
// each tile's {status, value} pair this way (`st.relaxed.gpu.v2.u32`), and a
// reader must never see the new status with the old value. Plain Metal device
// accesses guarantee neither atomicity nor cross-threadgroup visibility.
bool scoped_global_access(std::string_view opcode) {
    if (opcode.find(".shared") != std::string_view::npos ||
        opcode.find(".local") != std::string_view::npos ||
        opcode.find(".const") != std::string_view::npos ||
        opcode.find(".param") != std::string_view::npos) {
        return false;
    }
    if (opcode.find(".volatile") != std::string_view::npos) return true;
    const bool ordered = opcode.find(".relaxed") != std::string_view::npos ||
                         opcode.find(".acquire") != std::string_view::npos ||
                         opcode.find(".release") != std::string_view::npos;
    const bool wide_scope = opcode.find(".gpu") != std::string_view::npos ||
                            opcode.find(".sys") != std::string_view::npos;
    return ordered && wide_scope;
}

std::string atomic_operation_from_opcode(std::string_view opcode) {
    static constexpr std::string_view kOperations[] = {
        "add", "sub", "and", "or", "xor", "cas", "min", "max", "exch",
    };
    for (std::string_view operation : kOperations) {
        const std::string token = "." + std::string(operation) + ".";
        if (opcode.find(token) != std::string_view::npos) {
            return std::string(operation);
        }
    }
    return {};
}

struct Importer {
    Builder builder;
    PtxImportResult result;
    const cumetal::ptx::EntryFunction* entry = nullptr;
    bool is_kernel = true;
    std::unordered_map<std::string, const cumetal::ptx::EntryFunction*>
        device_functions;
    std::unordered_set<std::string> printf_functions;
    std::unordered_set<std::string> heap_functions;
    std::unordered_set<std::string> launch_queue_functions;
    std::unordered_set<std::string> launchable_kernel_names;
    // Kernels another translation unit defines, declared `.extern .func`.
    std::unordered_set<std::string> external_kernel_names;
    struct CallPrototype {
        std::vector<Type> returns;
        std::vector<Type> parameters;
    };
    std::unordered_map<std::string, CallPrototype> call_prototypes;
    std::unordered_set<std::string> synchronizing_functions;
    std::unordered_map<std::string, Type> parameter_types;
    std::unordered_map<std::string, ValueId> parameter_values;
    // Older CUDA Clang releases materialize the address of a by-value
    // aggregate parameter with `mov.b64 %rd, param` and subsequently issue
    // `ld.param [%rd+offset]`.  CuMetal models the parameter as an SSA
    // aggregate, so retain which SSA aliases denote that address.
    std::unordered_map<ValueId, std::string> aggregate_parameter_addresses;
    // Declaration / inline binding contracts only. Never a last-assignment cache.
    std::unordered_map<std::string, Type> register_contracts;
    detail::InstructionOrigins instruction_origins;
    using PointerLoadTypes = std::unordered_map<const Instruction*, std::map<std::size_t, Type>>;
    PointerLoadTypes pointer_load_types;
    std::unordered_map<const Instruction*, std::vector<ValueId>> instruction_results;
    std::unordered_map<const Instruction*, std::vector<Type>> definition_types;
    std::unordered_map<ValueId, Type> value_types;
    bool normalized_address_cancellation = false;
    bool address_cancellation_applied = false;
    bool normalized_address_alignment = false;
    bool address_alignment_applied = false;
    bool local_zero_guards_applied = false;
    // A join whose incoming pointers live in different concrete address
    // spaces, with its predecessors grouped by space. The caller splits the
    // block and imports the function again. Splits are named, not indexed:
    // the next attempt rebuilds the CFG from PTX and finds blocks by label.
    struct JoinSplit {
        std::string block;
        std::vector<std::vector<std::string>> groups;
        // Set for a pointer select to turn into a branch: its index in `block`.
        std::optional<std::size_t> select;
        bool operator==(const JoinSplit&) const = default;
    };
    std::optional<JoinSplit> pending_join_split;
    std::vector<JoinSplit> join_splits;
    std::size_t type_solver_step_limit = 0;
    std::unordered_set<ValueId> integer_zero_values;
    std::vector<RawBlock> raw_blocks;
    std::deque<Instruction> normalized_instructions;
    std::unordered_map<std::string, std::size_t> label_blocks;
    std::vector<std::unordered_map<std::string, ValueId>> incoming;
    std::vector<std::unordered_map<std::string, ValueId>> outgoing;
    std::vector<std::map<std::string, ValueId>> block_arguments;
    std::unordered_map<std::string, Operand> call_parameter_slots;
    std::unordered_map<std::string, std::map<std::int64_t, Operand>>
        call_parameter_slot_fields;
    std::unordered_set<std::string> call_return_slot_names;
    std::unordered_set<std::string> threadgroup_symbols;
    std::unordered_set<std::string> promoted_global_symbols;
    std::unordered_map<std::string, LocalDepot> local_depots;
    std::unordered_map<std::string, Operand> local_depot_values;
    std::unordered_set<std::string> implicit_definitions;
    std::unordered_map<std::string, ValueId> implicit_values;
    std::unordered_map<std::string, ModuleConstantSymbol> module_constant_symbols;
    std::uint64_t module_constant_buffer_size = 0;
    std::optional<Operand> module_constant_buffer;
    std::vector<ModuleConstantSymbol> module_global_symbols;
    std::unordered_map<std::string, Operand> module_global_values;
    // Promoted module globals each reachable device helper needs threaded in,
    // keyed by PTX function name and listed in module declaration order.
    std::unordered_map<std::string, std::vector<std::string>> helper_global_uses;
    // Reachable helpers that read a module __constant__ symbol, directly or
    // through their own calls. Each takes the kernel's constant buffer as a
    // trailing hidden parameter, after the launch-queue pair.
    std::unordered_set<std::string> constant_functions;
    // Store line -> the depot window [lo, hi) a CuMetal runtime guard confines
    // it to (see insert_private_store_guards). Read from guard labels in the
    // module text, so it holds for every function imported from it.
    struct GuardedStore {
        std::vector<std::int64_t> cells;  // 8-byte depot cells the guard keeps clear
        bool keeps_clear(std::int64_t cell) const {
            return std::find(cells.begin(), cells.end(), cell) != cells.end();
        }
        std::string attribute() const {
            std::string out;
            for (const auto cell : cells) out += (out.empty() ? "" : ",") + std::to_string(cell);
            return out;
        }
    };
    std::unordered_map<int, GuardedStore> guarded_stores;
    // Liveness-based guard requests from this function's latest proof round
    // (see validate_local_load_proofs).
    std::vector<PtxImportResult::PrivateStoreGuardRequest> unbounded_store_guard_requests;
    std::unordered_map<std::string, ModuleConstantSymbol>
        module_initialized_symbols;
    std::unordered_map<int, cumetal::passes::PrintfLoweredCall> printf_calls;
    std::unordered_set<int> printf_scaffold_lines;
    std::optional<Operand> printf_buffer;
    std::optional<Operand> printf_capacity;
    std::optional<Operand> heap_buffer;
    std::optional<Operand> launch_queue_buffer;
    std::optional<Operand> launch_queue_capacity;
    std::optional<Operand> function_return;
    std::map<std::int64_t, Operand> function_return_fields;

    // Operand spellings operand_for could not resolve while translating the
    // current instruction.
    std::vector<std::string> unresolved_operands;

    // A PTX constant expression built only from numeric literals, parentheses
    // and C operators, e.g. `(0x5400 | 0x10)`. These are evaluated where they
    // are consumed (prmt selectors, immediates), so they are not unresolved.
    static bool is_ptx_constant_expression(std::string_view text) {
        bool saw_literal = false;
        std::size_t i = 0;
        while (i < text.size()) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (std::isspace(c) || std::strchr("()+-*/%&|^~!<>", c) != nullptr) {
                ++i;
                continue;
            }
            std::size_t j = i;
            while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) ||
                                       text[j] == '.' || text[j] == '_')) {
                ++j;
            }
            if (j == i || !is_ptx_numeric_literal(text.substr(i, j - i))) return false;
            saw_literal = true;
            i = j;
        }
        return saw_literal;
    }

    static bool is_ptx_numeric_literal(std::string_view text) {
        if (text.empty()) return false;
        if (text == "null") return true;
        std::size_t i = 0;
        if (text[i] == '-' || text[i] == '+') ++i;
        if (i >= text.size()) return false;
        std::string_view body = text.substr(i);
        if (!body.empty() && (body.back() == 'U' || body.back() == 'u')) body.remove_suffix(1);
        if (body.empty()) return false;
        const auto all_of = [](std::string_view digits, auto predicate) {
            return !digits.empty() &&
                   std::all_of(digits.begin(), digits.end(),
                               [&](char c) { return predicate(static_cast<unsigned char>(c)); });
        };
        if (body.size() > 2 && body[0] == '0') {
            const char kind = body[1];
            const std::string_view rest = body.substr(2);
            if (kind == 'x' || kind == 'X' || kind == 'f' || kind == 'F' || kind == 'd' || kind == 'D')
                return all_of(rest, [](unsigned char c) { return std::isxdigit(c) != 0; });
            if (kind == 'b' || kind == 'B')
                return all_of(rest, [](unsigned char c) { return c == '0' || c == '1'; });
        }
        bool digit = false;
        bool exponent = false;
        bool dot = false;
        for (std::size_t j = 0; j < body.size(); ++j) {
            const char c = body[j];
            if (std::isdigit(static_cast<unsigned char>(c))) {
                digit = true;
            } else if (c == '.' && !dot && !exponent) {
                dot = true;
            } else if ((c == 'e' || c == 'E') && digit && !exponent) {
                exponent = true;
                if (j + 1 < body.size() && (body[j + 1] == '-' || body[j + 1] == '+')) ++j;
            } else {
                return false;
            }
        }
        return digit;
    }

    bool fail(const Instruction* instruction, std::string message) {
        if (instruction != nullptr && instruction->line != 0) {
            message = "line " + std::to_string(instruction->line) + ": " + message;
        }
        result.error = std::move(message);
        return false;
    }

    bool proven_pointer_or_null(const Operand& operand) const {
        return operand.type.is_pointer() ||
            (operand.kind == OperandKind::kValue && integer_zero_values.contains(operand.value)) ||
            (operand.kind == OperandKind::kImmediate && (operand.text == "0" || operand.text == "null"));
    }

    std::optional<Operand> materialize_aggregate(
        BasicBlock* block, const Instruction* instruction, const Type& type,
        const std::map<std::int64_t, Operand>& fields,
        std::string_view description) {
        if (type.kind != TypeKind::kAggregate || type.elements.empty()) {
            fail(instruction,
                 std::string(description) + " does not have an aggregate type");
            return std::nullopt;
        }
        auto normalized_fields = fields;
        // PTX parameter arrays are byte storage over an aggregate laid out
        // as consecutive elements. Normalize the stored words against that
        // layout: a b64 store covering a pair of u32 elements splits into
        // its two words, and trailing elements whose bytes were never
        // stored (ABI padding -- reading them in PTX is undefined) are
        // zero-filled. Interior holes, misaligned or overlapping stores
        // still fail below.
        {
            std::vector<std::int64_t> element_offsets;
            std::int64_t cursor = 0;
            for (const Type& element : type.elements) {
                element_offsets.push_back(cursor);
                cursor += static_cast<std::int64_t>(type_size(element));
            }
            std::map<std::int64_t, Operand> split_fields;
            bool overlap = false;
            auto insert_field = [&](std::int64_t offset, Operand value) {
                if (!split_fields.emplace(offset, std::move(value)).second)
                    overlap = true;
            };
            for (const auto& [offset, value] : normalized_fields) {
                const auto element = std::find(element_offsets.begin(),
                                               element_offsets.end(), offset);
                const std::size_t index = static_cast<std::size_t>(
                    element - element_offsets.begin());
                // A scalar store wider than the element it starts at must
                // cover a run of consecutive scalar elements exactly: a b64
                // over a u32 pair, or a b16 over a .b8[2] return (a 2-byte
                // struct such as Eigen::half). Reinterpret (never numerically
                // convert) the stored word and peel each element off by
                // shift and truncate, little-endian like PTX param storage.
                std::size_t run_end = index;
                std::uint32_t run_bytes = 0;
                const std::uint32_t value_bytes = type_size(value.type);
                const bool scalar_value =
                    (value.type.kind == TypeKind::kInteger ||
                     value.type.kind == TypeKind::kFloat) &&
                    value_bytes <= 8;
                // PTX param accesses are naturally aligned; a word that is
                // not is malformed, not a field run.
                if (element != element_offsets.end() && scalar_value &&
                    value_bytes > type_size(type.elements[index]) &&
                    offset % static_cast<std::int64_t>(value_bytes) == 0) {
                    while (run_end < type.elements.size() && run_bytes < value_bytes) {
                        const Type& run_element = type.elements[run_end];
                        if (run_element.kind != TypeKind::kInteger &&
                            run_element.kind != TypeKind::kFloat)
                            break;
                        run_bytes += type_size(run_element);
                        ++run_end;
                    }
                }
                if (run_end > index + 1 && run_bytes == value_bytes) {
                    detail::PtxValueBuilder expressions(builder, *block, value_types,
                        {result.module.source_name, static_cast<std::uint32_t>(
                            std::max(0, instruction == nullptr ? 0 : instruction->line)), 0});
                    const Type wide_type = Type::integer(value_bytes * 8);
                    const Operand wide = expressions.bit_container(value, wide_type);
                    std::int64_t shift = 0;
                    for (std::size_t i = index; i < run_end; ++i) {
                        const std::uint32_t bytes = type_size(type.elements[i]);
                        Operand piece = wide;
                        if (shift != 0) {
                            piece = expressions.emit(OpCode::kShiftRight, wide_type,
                                {wide, Operand::immediate(std::to_string(shift * 8), wide_type)});
                        }
                        if (bytes != value_bytes) {
                            piece = expressions.emit(OpCode::kConvert,
                                                     Type::integer(bytes * 8), {piece});
                        }
                        insert_field(offset + shift, piece);
                        shift += bytes;
                    }
                } else {
                    insert_field(offset, value);
                }
            }
            normalized_fields = std::move(split_fields);
            if (overlap) {
                fail(instruction, std::string(description) +
                                      " has missing, partial, or overlapping fields");
                return std::nullopt;
            }
            // Only trailing elements may be padding: an interior hole is a
            // genuinely missing field and still fails below.
            const std::int64_t last_stored =
                normalized_fields.empty() ? -1 : normalized_fields.rbegin()->first;
            for (std::size_t i = 0; i < type.elements.size(); ++i) {
                if (normalized_fields.contains(element_offsets[i]) ||
                    element_offsets[i] < last_stored)
                    continue;
                const Type& element = type.elements[i];
                if (element.kind != TypeKind::kInteger &&
                    element.kind != TypeKind::kFloat)
                    continue; // Non-scalar holes still fail below.
                normalized_fields[element_offsets[i]] =
                    Operand::immediate("0", element);
            }
        }
        if (normalized_fields.size() != type.elements.size()) {
            fail(instruction, std::string(description) +
                                  " has missing, partial, or overlapping fields");
            return std::nullopt;
        }
        Operation construct;
        construct.opcode = OpCode::kAggregateConstruct;
        construct.attributes["aggregate_init"] = "true";
        construct.location = {
            .file = result.module.source_name,
            .line = static_cast<std::uint32_t>(
                std::max(0, instruction == nullptr ? 0 : instruction->line)),
        };
        std::int64_t byte_offset = 0;
        for (const Type& element_type : type.elements) {
            const auto field = normalized_fields.find(byte_offset);
            if (field == normalized_fields.end()) {
                fail(instruction, std::string(description) +
                                      " is missing field at byte offset " +
                                      std::to_string(byte_offset));
                return std::nullopt;
            }
            const std::uint32_t element_size = type_size(element_type);
            if (type_size(field->second.type) != element_size) {
                fail(instruction, std::string(description) +
                                      " has a partial or overlapping field at byte offset " +
                                      std::to_string(byte_offset));
                return std::nullopt;
            }
            Operand value = field->second;
            if (address_cancellation_applied && element_type.is_pointer() &&
                !proven_pointer_or_null(value)) {
                fail(instruction, "aggregate pointer field has an unproven scalar address after cancellation");
                return std::nullopt;
            }
            if (!(value.type == element_type)) {
                Operation conversion;
                conversion.opcode = OpCode::kConvert;
                conversion.location = construct.location;
                conversion.operands = {value};
                conversion.attributes["bitcast"] = "true";
                const ValueId converted = builder.next_value();
                conversion.results = {converted};
                conversion.result_types = {element_type};
                value_types[converted] = element_type;
                block->operations.push_back(std::move(conversion));
                value = Operand::value_ref(converted, element_type);
            }
            construct.operands.push_back(std::move(value));
            byte_offset += element_size;
        }
        if (byte_offset != static_cast<std::int64_t>(type_size(type))) {
            fail(instruction,
                 std::string(description) + " has an inconsistent aggregate layout");
            return std::nullopt;
        }
        const ValueId value = builder.next_value();
        construct.results = {value};
        construct.result_types = {type};
        value_types[value] = type;
        block->operations.push_back(std::move(construct));
        return Operand::value_ref(value, type);
    }

    bool select_entry(const cumetal::ptx::ParseResult& parsed, const PtxImportOptions& options) {
        if (parsed.module.entries.empty()) {
            result.error = "PTX module contains no kernel entries";
            return false;
        }
        if (options.entry_name.empty()) {
            entry = &parsed.module.entries.front();
            return true;
        }
        for (const auto& candidate : parsed.module.entries) {
            if (candidate.name == options.entry_name) {
                entry = &candidate;
                return true;
            }
        }
        result.error = "PTX entry not found: " + options.entry_name;
        return false;
    }

    void build_cfg() {
        const auto& instructions = entry->instructions;
        // Any predicated non-terminator (`@p add.f32 r0, r0, %r1` from CUB's
        // inline-asm warp reductions, predicated bit counts, ...) becomes a
        // branch around an unpredicated copy; see the rewrite below. Barriers
        // and warp collectives are excluded: moving them under a divergent
        // branch changes which threads take part, so they keep the explicit
        // predicated-operation refusal.
        const auto guarded_operation = [](const Instruction& instruction) {
            if (instruction.predicate.empty() || is_terminating_instruction(instruction)) return false;
            const std::string_view opcode = instruction.opcode;
            const std::string_view base = opcode.substr(0, opcode.find('.'));
            for (const std::string_view collective :
                 {"bar", "barrier", "shfl", "vote", "match", "redux", "activemask"})
                if (base == collective) return false;
            return true;
        };
        std::set<std::size_t> leaders = {0};
        for (std::size_t i = 0; i < instructions.size(); ++i) {
            if (instructions[i].opcode == "ptx.label") {
                leaders.insert(i);
            }
            if ((is_terminating_instruction(instructions[i]) || guarded_operation(instructions[i])) &&
                i + 1 < instructions.size()) {
                leaders.insert(i + 1);
            }
        }
        std::vector<std::size_t> leader_list(leaders.begin(), leaders.end());
        for (std::size_t block_index = 0; block_index < leader_list.size(); ++block_index) {
            const std::size_t begin = leader_list[block_index];
            const std::size_t end =
                block_index + 1 < leader_list.size() ? leader_list[block_index + 1] : instructions.size();
            RawBlock block;
            block.id = builder.next_block();
            block.name = "bb" + std::to_string(block_index);
            for (std::size_t i = begin; i < end; ++i) {
                const Instruction& instruction = instructions[i];
                if (instruction.opcode == "ptx.label") {
                    if (!instruction.operands.empty()) {
                        block.name = instruction.operands.front();
                        label_blocks[block.name] = block_index;
                    }
                    continue;
                }
                block.instructions.push_back(&instruction);
            }
            block.marks_unreachable =
                instructions[begin].opcode == "ptx.label" && block.instructions.size() == 1 &&
                block.instructions.front()->opcode == "exit" &&
                block.instructions.front()->predicate.empty() &&
                (end == instructions.size() || instructions[end].opcode == "ptx.label");
            raw_blocks.push_back(std::move(block));
        }

        for (std::size_t i = 0; i < raw_blocks.size(); ++i) {
            RawBlock& block = raw_blocks[i];
            const Instruction* last = block.instructions.empty() ? nullptr : block.instructions.back();
            if (last != nullptr && root_opcode(last->opcode) == "bra") {
                const auto target = label_blocks.find(branch_target(*last));
                if (target != label_blocks.end()) {
                    block.successors.push_back(target->second);
                }
                if (is_conditional_branch(*last) && i + 1 < raw_blocks.size()) {
                    block.successors.push_back(i + 1);
                }
            } else if (last == nullptr ||
                       (root_opcode(last->opcode) != "ret" &&
                        root_opcode(last->opcode) != "exit" &&
                        root_opcode(last->opcode) != "trap")) {
                if (i + 1 < raw_blocks.size()) {
                    block.successors.push_back(i + 1);
                }
            }
        }
        // Turn predicated operations into ordinary branches before SSA. The merge
        // then retains the incoming destination when the predicate is false,
        // even when its previous definition lives in another block or a loop --
        // which is PTX's meaning of a guarded write.
        const std::size_t original_blocks = raw_blocks.size();
        for (std::size_t i = 0; i < original_blocks; ++i) {
            if (raw_blocks[i].instructions.empty()) continue;
            const Instruction* instruction = raw_blocks[i].instructions.back();
            if (!guarded_operation(*instruction)) continue;
            if (raw_blocks[i].successors.empty()) {
                RawBlock continuation;
                continuation.id = builder.next_block();
                continuation.name = "guard_continue_" + std::to_string(continuation.id);
                raw_blocks[i].successors = {raw_blocks.size()};
                raw_blocks.push_back(std::move(continuation));
            }
            RawBlock taken;
            taken.id = builder.next_block();
            taken.name = "guard_taken_" + std::to_string(taken.id);
            taken.successors = raw_blocks[i].successors;
            normalized_instructions.push_back(*instruction);
            normalized_instructions.back().predicate.clear();
            detail::record_instruction_origin(&instruction_origins,
                                               &normalized_instructions.back(), instruction);
            taken.instructions.push_back(&normalized_instructions.back());
            normalized_instructions.push_back(*instruction);
            Instruction& branch = normalized_instructions.back();
            branch.opcode = "bra";
            branch.operands = {taken.name};
            raw_blocks[i].instructions.back() = &branch;
            raw_blocks[i].successors.insert(raw_blocks[i].successors.begin(), raw_blocks.size());
            raw_blocks.push_back(std::move(taken));
        }
        for (std::size_t i = 0; i < raw_blocks.size(); ++i) {
            for (std::size_t successor : raw_blocks[i].successors) {
                raw_blocks[successor].predecessors.push_back(i);
            }
        }
        for (std::size_t i = 0; i < raw_blocks.size(); ++i)
            if (!raw_blocks[i].marks_unreachable && detail::unreachable_exit(raw_blocks, i))
                raw_blocks[i].marks_unreachable = true;
    }

    static bool is_narrow_parameter_load(const Instruction& instruction, const Type& slot) {
        const Type loaded = ptx_scalar_type(instruction.opcode);
        return slot.kind == TypeKind::kInteger && loaded.kind == TypeKind::kInteger &&
               slot.is_scalar() && loaded.bit_width < slot.bit_width;
    }

    static std::optional<Type> declared_register_type(const std::string& name) {
        if (name == "pred") return Type::predicate();
        if (name == "b8" || name == "u8" || name == "s8") return Type::integer(8);
        if (name == "b16" || name == "u16" || name == "s16") return Type::integer(16);
        if (name == "f16") return Type::floating(16);
        if (name == "b32" || name == "u32" || name == "s32") return Type::integer(32);
        if (name == "f32") return Type::floating(32);
        if (name == "b64" || name == "u64" || name == "s64") return Type::integer(64);
        if (name == "f64") return Type::floating(64);
        return std::nullopt;
    }

    std::optional<Type> register_contract(const std::string& name) const {
        if (const auto known = register_contracts.find(name); known != register_contracts.end())
            return known->second;
        for (const auto& range : entry->register_ranges) {
            if (!starts_with(name, range.prefix)) continue;
            const std::string suffix = name.substr(range.prefix.size());
            if (suffix.empty() || !std::all_of(suffix.begin(), suffix.end(),
                    [](unsigned char c) { return std::isdigit(c); })) continue;
            try {
                if (std::stoull(suffix) < range.count) return declared_register_type(range.type);
            } catch (...) {}
        }
        return std::nullopt;
    }

    // The common container for two same-width scalar incomings of a join.
    // Returns nothing when the pair is not a bit-compatible float/integer mix.
    std::optional<Type> scalar_join_container(const std::string& name, const Type& left,
                                              const Type& right) const {
        if (left.is_pointer() || right.is_pointer()) return std::nullopt;
        if (left.kind == TypeKind::kPredicate || right.kind == TypeKind::kPredicate) return std::nullopt;
        const bool scalar = (left.kind == TypeKind::kInteger || left.kind == TypeKind::kFloat) &&
                            (right.kind == TypeKind::kInteger || right.kind == TypeKind::kFloat);
        if (!scalar || left.bit_width != right.bit_width) return std::nullopt;
        if (const auto declared = register_contract(name);
            declared && !declared->is_pointer() && declared->bit_width == left.bit_width &&
            (declared->kind == TypeKind::kInteger || declared->kind == TypeKind::kFloat))
            return *declared;
        return Type::integer(left.bit_width);
    }

    static bool is_heap_alloc_callee(const std::string& callee) {
        return callee == "malloc" || callee == "_Znwm" || callee == "_Znam";
    }
    // WMMA tile markers from runtime/api/mma.h: 8x8 multiply-accumulates over
    // threadgroup tiles that the MSL emitter turns into simdgroup_matrix
    // operations. They are declared in PTX and never defined.
    static bool is_wmma_marker_callee(std::string_view callee) {
        return callee == "__cumetal_wmma_f32_mma_8x8" || callee == "__cumetal_wmma_bf16_mma_8x8";
    }

    static bool is_heap_free_callee(const std::string& callee) {
        return callee == "free" || callee == "_ZdlPv" || callee == "_ZdaPv" ||
               callee == "_ZdlPvm" || callee == "_ZdaPvm";
    }
    static bool is_launch_queue_callee(const std::string& callee) {
        return callee == "cudaGetParameterBuffer" || callee == "cudaLaunchDevice" ||
               callee == "cudaMemcpyAsync";
    }
    // Registration resolves device-launch records by this exact token
    // (runtime/registration stable_device_kernel_token): FNV-1a 64 over
    // the kernel's symbol name, masked to 63 bits, zero mapped to one.
    static std::uint64_t device_kernel_token(std::string_view symbol) {
        std::uint64_t hash = 1469598103934665603ull;
        for (const char c : symbol) {
            hash ^= static_cast<std::uint8_t>(c);
            hash *= 1099511628211ull;
        }
        hash &= 0x7fffffffffffffffull;
        return hash == 0 ? 1 : hash;
    }

    std::optional<BuiltinSignature> call_signature(const Instruction& instruction,
                                                  const std::string& callee) {
        if (auto builtin = cuda_builtin_signature(callee)) return builtin;
        if (is_heap_alloc_callee(callee)) {
            BuiltinSignature signature;
            signature.return_type =
                Type::pointer(Type::integer(8), AddressSpace::kDevice);
            signature.argument_types = {Type::integer(64)};
            return signature;
        }
        if (is_wmma_marker_callee(callee)) {
            BuiltinSignature signature;
            signature.metal_name = callee;
            signature.return_type = Type::void_type();
            // destination, A, B
            signature.argument_types.assign(
                3, Type::pointer(Type::integer(8), AddressSpace::kThreadgroup));
            signature.attributes.emplace_back(
                "wmma_8x8", callee.find("bf16") != std::string::npos ? "bf16" : "f32");
            return signature;
        }
        if (is_heap_free_callee(callee)) {
            BuiltinSignature signature;
            signature.return_type = Type::void_type();
            signature.argument_types = {
                Type::pointer(Type::integer(8), AddressSpace::kDevice)};
            return signature;
        }
        if (callee == "cudaGetParameterBuffer") {
            BuiltinSignature signature;
            signature.return_type =
                Type::pointer(Type::integer(8), AddressSpace::kDevice);
            signature.argument_types = {Type::integer(64), Type::integer(64)};
            return signature;
        }
        if (callee == "cudaLaunchDevice") {
            BuiltinSignature signature;
            signature.return_type = Type::integer(32);
            signature.argument_types = {
                Type::integer(64),
                Type::pointer(Type::integer(8), AddressSpace::kDevice),
                Type::integer(64), Type::integer(64), Type::integer(32),
                Type::integer(64)};
            return signature;
        }
        if (callee == "cudaMemcpyAsync") {
            BuiltinSignature signature;
            signature.return_type = Type::integer(32);
            signature.argument_types = {
                Type::pointer(Type::integer(8), AddressSpace::kDevice),
                Type::pointer(Type::integer(8), AddressSpace::kDevice),
                Type::integer(64), Type::integer(32), Type::integer(64)};
            return signature;
        }
        const auto target = device_functions.find(callee);
        if (target == device_functions.end()) {
            fail(&instruction, "device call target '" + callee + "' has no typed PTX definition");
            return std::nullopt;
        }
        if (target->second->return_params.size() > 1) {
            fail(&instruction, "device call target '" + callee + "' has multiple return values");
            return std::nullopt;
        }
        const auto imported = std::find_if(result.module.functions.begin(), result.module.functions.end(),
            [&](const Function& function) { return function.name == callee; });
        BuiltinSignature signature;
        signature.metal_name = callee;
        signature.return_type = imported != result.module.functions.end() ? imported->return_type
            : target->second->return_params.empty() ? Type::void_type()
            : parameter_type(target->second->return_params.front());
        for (std::size_t i = 0; i < target->second->params.size(); ++i)
            signature.argument_types.push_back(imported != result.module.functions.end() &&
                i < imported->arguments.size() ? imported->arguments[i].type
                : parameter_type(target->second->params[i]));
        return signature;
    }

    static std::string return_slot_key(const std::string& name) {
        // Not a legal PTX register spelling; keeps ABI slots disjoint from
        // registers while giving them the same reaching-definition graph.
        return "return-slot:" + name;
    }

    static std::optional<std::string> defined_return_slot(const Instruction& instruction) {
        if (root_opcode(instruction.opcode) != "call")
            return std::nullopt;
        // Direct: (ret), callee, (args). Indirect: (ret), %target, (args),
        // prototype -- four operands with a register target. The return
        // group is parenthesized; an indirect target register is not.
        if (instruction.operands.size() != 3 &&
            !(instruction.operands.size() == 4 &&
              instruction.operands[1].find('%') != std::string::npos))
            return std::nullopt;
        if (instruction.operands[0].find('(') == std::string::npos)
            return std::nullopt;
        const auto slots = grouped_names(instruction.operands[0]);
        return slots.size() == 1 ? std::optional(slots.front()) : std::nullopt;
    }

    std::optional<std::string> loaded_return_slot(const Instruction& instruction) const {
        if (!starts_with(instruction.opcode, "ld.param") || instruction.operands.size() < 2)
            return std::nullopt;
        const auto name = parameter_name_from_operand(instruction.operands[1]);
        if (!call_return_slot_names.contains(name) ||
            std::any_of(entry->params.begin(), entry->params.end(),
                [&](const auto& parameter) { return parameter.name == name; }))
            return std::nullopt;
        return return_slot_key(name);
    }

    std::vector<std::string> ssa_destinations(const Instruction& instruction) const {
        if (const auto slot = defined_return_slot(instruction)) return {return_slot_key(*slot)};
        return destination_registers(instruction);
    }

    std::vector<std::string> ssa_sources(const Instruction& instruction) const {
        auto sources = source_registers(instruction);
        if (const auto slot = loaded_return_slot(instruction)) sources.push_back(*slot);
        return sources;
    }

    // Solve the connected, normalized SSA graph. Missing entries are unknown;
    // they are never an implicit i32. A known generic pointer is a concrete
    // contract. Proven zero is a separate fact, including on pointer joins.
    bool solve_value_types(bool validate, detail::AddressDemandResult* address_demands = nullptr) {
        detail::AddressDemandCollector demand_collector;
        struct Definition {
            const Instruction* instruction;
            std::unordered_map<std::string, ValueId> sources;
        };
        std::vector<Definition> definitions;
        std::unordered_map<ValueId, std::vector<std::size_t>> users;
        std::unordered_set<ValueId> local_address_values;
        for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
            detail::BlockEnvironment environment(incoming[b]);
            for (const auto* instruction : raw_blocks[b].instructions) {
                Definition definition{instruction, {}};
                for (const auto& name : ssa_sources(*instruction)) {
                    if (const auto source = environment.find(name)) definition.sources[name] = *source;
                }
                const auto root = root_opcode(instruction->opcode);
                const std::size_t address_index = root == "st" ? 0 : 1;
                if ((root == "ld" || root == "st" || root == "cvta") &&
                    instruction->opcode.find(".local") != std::string::npos &&
                    instruction->operands.size() > address_index) {
                    const auto address = environment.find(first_register(instruction->operands[address_index]));
                    if (address) local_address_values.insert(*address);
                }
                const auto& results = instruction_results.at(instruction);
                const auto destinations = ssa_destinations(*instruction);
                if (address_demands) {
                    if (destinations.size() != results.size())
                        return fail(nullptr, "invalid PTX memory-address demand SSA: instruction destination/result count mismatch");
                    if ((root == "ld" && !instruction->opcode.starts_with("ld.param")) ||
                        root == "atom" || root == "st" || root == "red" || root == "cvta") {
                        const auto memory_index = root == "st" || root == "red" ? 0 : 1;
                        if (!demand_collector.observe_memory(*instruction, results, environment,
                                                             memory_index, root == "ld"))
                            return fail(nullptr, demand_collector.reason());
                    }
                }
                for (std::size_t i = 0; i < destinations.size(); ++i) environment.define(destinations[i], results[i]);
                if (!results.empty()) definitions.push_back(std::move(definition));
            }
        }
        struct Join { std::size_t block; std::string name; ValueId result; std::vector<ValueId> inputs; };
        std::vector<Join> joins;
        for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
            for (const auto& [name, value] : block_arguments[b]) {
                Join join{b, name, value, {}};
                for (const auto predecessor : raw_blocks[b].predecessors)
                    join.inputs.push_back(outgoing[predecessor].at(name));
                joins.push_back(std::move(join));
            }
        }
        // Aggregate parameter addresses need a private copy only for the
        // actual values used as local addresses. A later unrelated assignment
        // to the same PTX name cannot change an earlier aggregate's contract.
        struct AddressSources {
            std::vector<ValueId> inputs;
            detail::AddressDemandKind kind = detail::AddressDemandKind::kOther;
        };
        std::unordered_map<ValueId, AddressSources> address_sources;
        for (const auto& join : joins)
            address_sources[join.result] = {join.inputs, detail::AddressDemandKind::kJoin};
        for (const auto& definition : definitions) {
            const auto& instruction = *definition.instruction;
            const auto& results = instruction_results.at(&instruction);
            if (results.size() != 1) continue;
            const auto root = root_opcode(instruction.opcode);
            std::vector<std::size_t> indices;
            bool exact_copy = false;
            if ((root == "mov" && instruction.operands.size() == 2 &&
                 instruction.operands[1].find('{') == std::string::npos) || root == "cvta") {
                indices = {1};
                exact_copy = instruction.predicate.empty() && instruction.operands.size() == 2 &&
                    (instruction.opcode == "mov.b64" || instruction.opcode == "mov.u64" ||
                     instruction.opcode == "mov.s64" || root == "cvta") &&
                    instruction.operands[1].find('{') == std::string::npos;
            } else if (root == "add" || root == "sub" || root == "selp") indices = {1, 2};
            else if (root == "mad") indices = {3};
            for (const auto index : indices) {
                if (instruction.operands.size() <= index) continue;
                const auto source = definition.sources.find(first_register(instruction.operands[index]));
                if (source != definition.sources.end()) {
                    auto& sources = address_sources[results.front()];
                    sources.inputs.push_back(source->second);
                    if (exact_copy) sources.kind = detail::AddressDemandKind::kCopy;
                }
            }
        }
        // A dynamic ld.param address cannot be represented by a fixed
        // aggregate field extraction. Materialize that parameter's bytes so
        // the compiler-generated copy loop retains real pointer arithmetic.
        // A loop that walks a by-value aggregate (`mov %rd, param`, then
        // `ld.param [%rd]` and `add %rd, %rd, 8` on the back edge) reaches the
        // load through a join, so follow joins and exact copies back to any
        // arithmetic before deciding the address is fixed.
        const auto reaches_address_arithmetic = [&](ValueId start) {
            std::unordered_set<ValueId> seen{start};
            std::deque<ValueId> work{start};
            while (!work.empty()) {
                const auto value = work.front();
                work.pop_front();
                const auto sources = address_sources.find(value);
                if (sources == address_sources.end() || sources->second.inputs.empty()) continue;
                if (sources->second.kind == detail::AddressDemandKind::kOther) return true;
                for (const auto source : sources->second.inputs)
                    if (seen.insert(source).second) work.push_back(source);
            }
            return false;
        };
        for (const auto& definition : definitions) {
            const auto& instruction = *definition.instruction;
            if (!starts_with(instruction.opcode, "ld.param") || instruction.operands.size() < 2) continue;
            const auto input = definition.sources.find(first_register(instruction.operands[1]));
            if (input == definition.sources.end()) continue;
            if (reaches_address_arithmetic(input->second)) local_address_values.insert(input->second);
        }
        std::deque<ValueId> address_pending(local_address_values.begin(), local_address_values.end());
        while (!address_pending.empty()) {
            const auto value = address_pending.front();
            address_pending.pop_front();
            const auto sources = address_sources.find(value);
            if (sources == address_sources.end()) continue;
            for (const auto source : sources->second.inputs)
                if (local_address_values.insert(source).second) address_pending.push_back(source);
        }
        const std::size_t count = definitions.size() + joins.size();
        std::deque<std::size_t> pending;
        std::vector<bool> queued(count, true);
        for (std::size_t i = 0; i < count; ++i) pending.push_back(i);
        for (std::size_t i = 0; i < definitions.size(); ++i)
            for (const auto& [name, value] : definitions[i].sources) users[value].push_back(i);
        for (std::size_t i = 0; i < joins.size(); ++i)
            for (const auto value : joins[i].inputs) users[value].push_back(definitions.size() + i);
        const auto enqueue_users = [&](ValueId value) {
            for (const auto user : users[value]) if (!queued[user]) {
                queued[user] = true;
                pending.push_back(user);
            }
        };
        // Join results whose only evidence so far is a null seed. Kept out of
        // conflict detection until a real incoming type settles them.
        std::unordered_set<ValueId> provisional_zero_seeds;
        const auto assign = [&](ValueId value, const Type& type, bool zero = false) {
            bool changed = !value_types.contains(value) || value_types.at(value) != type;
            value_types[value] = type;
            if (zero) changed |= integer_zero_values.insert(value).second;
            if (changed) enqueue_users(value);
        };
        for (const auto& [name, value] : implicit_values) {
            const auto type = register_contract(name);
            if (!type) return fail(nullptr, "implicit PTX binding '" + name + "' has no declaration contract");
            assign(value, *type, type->kind == TypeKind::kInteger);
        }
        const auto symbol_type = [&](const std::string& token) -> std::optional<Type> {
            const auto symbol = parameter_name_from_operand(token);
            if (parameter_types.contains(symbol)) return parameter_types.at(symbol);
            if (threadgroup_symbols.contains(symbol)) return Type::pointer(Type::integer(8), AddressSpace::kThreadgroup);
            if (module_initialized_symbols.contains(symbol)) return Type::pointer(Type::integer(8), AddressSpace::kConstant);
            if (local_depots.contains(symbol)) return Type::pointer(Type::integer(8), AddressSpace::kPrivate);
            for (const auto& global : module_global_symbols) if (global.name == symbol)
                return Type::pointer(Type::integer(8), AddressSpace::kDevice);
            return std::nullopt;
        };
        // A finite dependency worklist; every equation is re-evaluated only
        // when an input changes. The bound diagnoses bugs, never accepts a
        // partially inferred function.
        std::size_t steps = 0;
        const auto default_budget = std::max<std::size_t>(1024, count * 64);
        const std::size_t budget = type_solver_step_limit
            ? std::min(default_budget, type_solver_step_limit) : default_budget;
        while (!pending.empty()) {
            if (++steps > budget) return fail(nullptr, "PTX SSA type proof budget exhausted (limit=" +
                std::to_string(budget) + ")");
            const auto node = pending.front(); pending.pop_front(); queued[node] = false;
            if (node >= definitions.size()) {
                const auto& join = joins[node - definitions.size()];
                std::optional<Type> merged;
                bool all_zero = true, all_known = true;
                std::optional<Type> zero_seed;
                std::optional<std::string> aggregate;
                bool same_aggregate = true;
                for (const auto value : join.inputs) {
                    if (!value_types.contains(value)) { all_known = false; all_zero = false; continue; }
                    const auto& type = value_types.at(value);
                    const bool zero = integer_zero_values.contains(value);
                    // A join that itself only has a null seed so far carries no
                    // real evidence yet. Treat it like the zero it came from,
                    // or a loop deadlocks: the latch commits to the seed's i64,
                    // and the header can then never accept the pointer edge
                    // that would have resolved both.
                    const bool deferred = zero || provisional_zero_seeds.contains(value);
                    all_zero &= zero;
                    if (deferred) zero_seed = type;
                    if (!deferred) {
                        if (!merged) merged = type;
                        else if (*merged != type) {
                            if (merged->is_pointer() && type.is_pointer() && merged->elements == type.elements &&
                                (merged->address_space == AddressSpace::kNone || type.address_space == AddressSpace::kNone))
                                merged->address_space = AddressSpace::kNone;
                            // A `.b32`/`.b64` register is a bit container, and
                            // NVPTX routinely reaches one through both float
                            // and integer definitions -- a float accumulator
                            // seeded by `mov.b32 %r39, 0f00000000` and stepped
                            // by `fma.rn.f32 %r39, ...` is the common shape.
                            // Neither incoming is wrong, so resolve the join to
                            // the register's declared container and bitcast the
                            // edges that disagree; refusing the kernel here
                            // dropped six corpus projects to "unsupported".
                            else if (const auto container = scalar_join_container(join.name, *merged, type))
                                merged = *container;
                            else {
                                // Diagnose after the worklist settles: another
                                // input may still refine a zero-only argument.
                                merged.reset(); break;
                            }
                        }
                    }
                    const auto alias = aggregate_parameter_addresses.find(value);
                    if (alias == aggregate_parameter_addresses.end()) same_aggregate = false;
                    else if (!aggregate) aggregate = alias->second;
                    else same_aggregate &= *aggregate == alias->second;
                }
                // Deferring integer zero permits a later pointer edge to
                // prove a null join. For a scalar join, however, zero still
                // contributes its register bit-container type: otherwise a
                // float loop latch leaves an i32 zero edge targeting f32.
                if (merged && !merged->is_pointer()) {
                    for (const auto value : join.inputs) {
                        const auto input = value_types.find(value);
                        if (input != value_types.end() && input->second != *merged &&
                            (integer_zero_values.contains(value) ||
                             provisional_zero_seeds.contains(value))) {
                            if (const auto container = scalar_join_container(
                                    join.name, *merged, input->second))
                                merged = *container;
                        }
                    }
                }
                // A zero is still a typed integer seed for a loop. Its
                // null proof does not propagate until every input proves zero,
                // and the seeded type stays revisable until real evidence
                // arrives on some edge.
                bool provisional = false;
                if (!merged && zero_seed) { merged = zero_seed; provisional = true; }
                if (merged) {
                    const bool was_provisional = provisional_zero_seeds.contains(join.result);
                    if (provisional) provisional_zero_seeds.insert(join.result);
                    else provisional_zero_seeds.erase(join.result);
                    assign(join.result, *merged, all_zero && all_known);
                    if (was_provisional != provisional) enqueue_users(join.result);
                }
                if (all_known && same_aggregate && aggregate && !aggregate_parameter_addresses.contains(join.result)) {
                    aggregate_parameter_addresses[join.result] = *aggregate;
                    enqueue_users(join.result);
                }
                continue;
            }
            const auto& definition = definitions[node];
            const auto& instruction = *definition.instruction;
            const auto& results = instruction_results.at(&instruction);
            const auto destinations = ssa_destinations(instruction);
            const auto root = root_opcode(instruction.opcode);
            const auto source_value = [&](std::size_t index) -> std::optional<ValueId> {
                if (index >= instruction.operands.size()) return std::nullopt;
                const auto found = definition.sources.find(first_register(instruction.operands[index]));
                return found == definition.sources.end() ? std::nullopt : std::optional(found->second);
            };
            const auto source_type = [&](std::size_t index) -> std::optional<Type> {
                if (const auto value = source_value(index)) {
                    if (value_types.contains(*value)) return value_types.at(*value);
                    return std::nullopt;
                }
                if (index >= instruction.operands.size()) return std::nullopt;
                if (const auto symbol = symbol_type(instruction.operands[index])) return symbol;
                if (starts_with(trim(instruction.operands[index]), "0f")) return Type::floating(32);
                return ptx_scalar_type(instruction.opcode);
            };
            Type inferred = ptx_scalar_type(instruction.opcode);
            bool ready = true;
            if (root == "call") {
                inferred = Type::integer(32);
                if (instruction.operands.size() >= 3 &&
                    call_prototypes.contains(trim(instruction.operands.back()))) {
                    const CallPrototype& prototype =
                        call_prototypes.at(trim(instruction.operands.back()));
                    if (!prototype.returns.empty())
                        inferred = prototype.returns.front();
                } else {
                    const auto callee = trim(instruction.operands[1]);
                    if (callee != "printf" && callee != "vprintf") {
                        const auto signature = call_signature(instruction, callee);
                        if (!signature) return false;
                        inferred = signature->return_type;
                    }
                }
                if (inferred.kind == TypeKind::kVoid) return fail(&instruction, "void PTX call has a return slot");
            } else if (root == "clz" || root == "popc" || root == "bfind") inferred = Type::integer(32);
            else if (root == "cvt") inferred = ptx_cvt_result_type(instruction.opcode);
            else if (root == "setp" || root == "isspacep" || instruction.opcode == "bar.red.or.pred" || instruction.opcode == "bar.red.and.pred") inferred = Type::predicate();
            else if (root == "vote") inferred = instruction.opcode.find(".ballot.") != std::string::npos
                ? Type::integer(32) : Type::predicate();
            else if (root == "mov" && instruction.operands.size() == 2 &&
                     (instruction.operands[0].find('{') != std::string::npos || instruction.operands[1].find('{') != std::string::npos)) {
                const auto bits = ptx_type_bits(instruction.opcode);
                inferred = Type::integer(instruction.operands[0].find('{') != std::string::npos ? bits / 2 : bits);
            } else if (root == "mov") {
                const auto source = source_type(1);
                if (!source) ready = false;
                else inferred = *source;
                std::string parameter = instruction.operands.size() > 1 ? parameter_name_from_operand(instruction.operands[1]) : "";
                if (const auto value = source_value(1); value && aggregate_parameter_addresses.contains(*value))
                    parameter = aggregate_parameter_addresses.at(*value);
                if (parameter_types.contains(parameter) && parameter_types.at(parameter).kind == TypeKind::kAggregate) {
                    const bool local = local_address_values.contains(results.front());
                    // Once materialized, an address copy retains the same
                    // storage, including mutations; it cannot become the
                    // original by-value parameter again.
                    if (!source || !source->is_pointer())
                        inferred = local ? Type::pointer(parameter_types.at(parameter), AddressSpace::kPrivate) : parameter_types.at(parameter);
                    if (!aggregate_parameter_addresses.contains(results.front())) {
                        aggregate_parameter_addresses[results.front()] = parameter;
                        enqueue_users(results.front());
                    }
                }
            } else if (starts_with(instruction.opcode, "ld.param") && instruction.operands.size() >= 2) {
                const auto name = parameter_name_from_operand(instruction.operands[1]);
                if (parameter_types.contains(name) && parameter_types.at(name).kind != TypeKind::kAggregate) {
                    // Clang passes 8- and 16-bit arguments in a .b32 slot and
                    // reads them back with a narrow load, whose value has the
                    // destination register's type rather than the slot's.
                    if (!is_narrow_parameter_load(instruction, parameter_types.at(name)))
                        inferred = parameter_types.at(name);
                }
                else if (const auto slot = loaded_return_slot(instruction)) {
                    const auto returned = definition.sources.find(*slot);
                    if (returned == definition.sources.end() || !value_types.contains(returned->second)) ready = false;
                    else {
                        const auto& type = value_types.at(returned->second);
                        if ((starts_with(instruction.opcode, "ld.param.b64") && type == Type::floating(32)) ||
                            (type.is_pointer() && inferred == Type::integer(64))) inferred = type;
                    }
                }
                else if (const auto value = source_value(1)) {
                    if (!value_types.contains(*value)) ready = false;
                    else if (value_types.at(*value).is_pointer() &&
                             (!value_types.at(*value).pointee() || value_types.at(*value).pointee()->kind != TypeKind::kAggregate) &&
                             !aggregate_parameter_addresses.contains(*value))
                        inferred = value_types.at(*value);
                }
            } else if (root == "cvta") {
                const auto source = source_type(1);
                if (!source) ready = false;
                const auto space = instruction.opcode.find(".shared") != std::string::npos ? AddressSpace::kThreadgroup
                    : instruction.opcode.find(".local") != std::string::npos ? AddressSpace::kPrivate
                    : instruction.opcode.find(".const") != std::string::npos ? AddressSpace::kConstant : AddressSpace::kDevice;
                inferred = Type::pointer(Type::integer(8), space);
                // A same-space address conversion does not change the pointed
                // object. Retain aggregate allocation pointees across joins.
                if (source && source->is_pointer() && source->address_space == space) inferred = *source;
                if (source && source->is_pointer() && instruction.opcode.find(".global.") != std::string::npos &&
                    (source->address_space == AddressSpace::kConstant || (!is_kernel && source->address_space == AddressSpace::kNone)))
                    inferred = *source;
            } else if (root == "selp" || root == "add" || root == "sub" || root == "mad") {
                if (root == "mad" && instruction.opcode.find(".wide.") != std::string::npos)
                    inferred = Type::integer(inferred.bit_width * 2);
                const std::size_t end = root == "selp" ? std::min<std::size_t>(3, instruction.operands.size()) : instruction.operands.size();
                for (std::size_t i = 1; i < end; ++i) {
                    const auto source = source_type(i);
                    if (!source) ready = false;
                    else if (source->is_pointer()) inferred = *source;
                }
            } else if (root == "mul" && instruction.opcode.find(".wide.") != std::string::npos)
                inferred = Type::integer(inferred.bit_width * 2);
            if (!ready) continue;
            const Instruction* origin = &instruction;
            if (instruction_origins.contains(origin)) origin = instruction_origins.at(origin);
            // Origin only carries an intrinsic memory proof when the load and
            // its address operands have not been rewritten.
            const auto load_proofs = pointer_load_types.find(origin);
            const bool unchanged_load = root == "ld" && load_proofs != pointer_load_types.end() &&
                instruction.opcode == origin->opcode && instruction.operands == origin->operands;
            const bool zero = root == "mov" && instruction.predicate.empty() && instruction.operands.size() == 2 &&
                instruction.operands[0].find('{') == std::string::npos && instruction.operands[1].find('{') == std::string::npos &&
                (trim(instruction.operands[1]) == "0" ||
                 (source_value(1) && integer_zero_values.contains(*source_value(1))));
            for (std::size_t i = 0; i < results.size(); ++i) {
                auto type = inferred;
                if (unchanged_load && load_proofs->second.contains(i)) type = load_proofs->second.at(i);
                if (root == "shfl" && i == 1) type = Type::predicate();
                if (root == "cvt") {
                    const auto storage = register_contract(destinations[i]);
                    if (storage && storage->kind == TypeKind::kInteger &&
                        (type.kind == TypeKind::kInteger || type.kind == TypeKind::kFloat) &&
                        storage->bit_width > type.bit_width) {
                        // Conversion rounds/chops to its format, then extends
                        // into the declared register. That complete value is
                        // what later copies, joins and wide stores consume.
                        type = *storage;
                    }
                }
                if (root == "ld" && type.kind == TypeKind::kInteger) {
                    const auto storage = register_contract(destinations[i]);
                    if (storage) type = Type::integer(std::max(type.bit_width, storage->bit_width));
                }
                assign(results[i], type, zero && type.kind == TypeKind::kInteger);
            }
        }
        // Name the instruction each incoming value came from. A bare
        // "%107=f32 %52=i32" says a join disagreed but not which PTX produced
        // the disagreement, which is the only thing that locates the defect.
        // It searches the whole function, so call it only when reporting a
        // failure: large kernels have tens of thousands of join inputs.
        const auto describe_origin = [&](ValueId value) -> std::string {
            const Instruction* origin = nullptr;
            for (const auto& [instruction, values] : instruction_results)
                if (std::find(values.begin(), values.end(), value) != values.end()) origin = instruction;
            if (origin == nullptr) {
                for (std::size_t b = 0; b < block_arguments.size(); ++b)
                    for (const auto& [argument_name, argument] : block_arguments[b])
                        if (argument == value)
                            return " (block argument '" + argument_name + "' of '" +
                                   raw_blocks[b].name + "')";
                return "";
            }
            std::string text = " (" + origin->opcode;
            for (const auto& operand : origin->operands) text += " " + trim(operand);
            return text + ")";
        };
        // `p = c ? private : device` is a join no single Metal pointer can
        // carry. Ask for the join block to be split per address space; the
        // copies then see one space each.
        const auto request_join_split = [&](const Join& join) {
            std::map<AddressSpace, std::vector<std::string>> by_space;
            std::vector<std::string> nulls;
            const auto& predecessors = raw_blocks[join.block].predecessors;
            for (std::size_t i = 0; i < join.inputs.size() && i < predecessors.size(); ++i) {
                const auto found = value_types.find(join.inputs[i]);
                if (found == value_types.end()) return;
                const auto& type = found->second;
                const auto& name = raw_blocks[predecessors[i]].name;
                if (type.is_pointer() && type.address_space != AddressSpace::kNone)
                    by_space[type.address_space].push_back(name);
                else if (type.is_pointer() || integer_zero_values.contains(join.inputs[i]))
                    nulls.push_back(name);
                else
                    return;
            }
            if (by_space.size() < 2) return;
            JoinSplit split{raw_blocks[join.block].name, {}};
            for (auto& [space, group] : by_space) split.groups.push_back(std::move(group));
            split.groups.front().insert(split.groups.front().end(), nulls.begin(), nulls.end());
            pending_join_split = std::move(split);
        };
        // A select between pointers in two spaces has the same problem as a
        // join, and its result type silently took the last operand's space.
        if (validate) for (const auto& definition : definitions) {
            const Instruction& instruction = *definition.instruction;
            if (root_opcode(instruction.opcode) != "selp" || instruction.operands.size() != 4) continue;
            std::optional<AddressSpace> spaces[2];
            for (std::size_t i = 0; i < 2; ++i) {
                const auto source = definition.sources.find(first_register(instruction.operands[i + 1]));
                if (source == definition.sources.end()) continue;
                const auto type = value_types.find(source->second);
                if (type != value_types.end() && type->second.is_pointer() &&
                    type->second.address_space != AddressSpace::kNone)
                    spaces[i] = type->second.address_space;
            }
            if (!spaces[0] || !spaces[1] || *spaces[0] == *spaces[1]) continue;
            for (const auto& block : raw_blocks) {
                const auto found = std::find(block.instructions.begin(), block.instructions.end(),
                                             definition.instruction);
                if (found == block.instructions.end()) continue;
                pending_join_split = JoinSplit{block.name, {},
                    static_cast<std::size_t>(found - block.instructions.begin())};
                break;
            }
            return fail(definition.instruction, "conflicting PTX incoming type: select mixes " +
                        Type::pointer(Type::integer(8), *spaces[0]).str() + " and " +
                        Type::pointer(Type::integer(8), *spaces[1]).str());
        }
        if (validate) for (const auto& join : joins) {
            const auto evidence = [&] {
                std::string text;
                for (const auto value : join.inputs)
                    text += " %" + std::to_string(value) + "=" + value_types.at(value).str() + describe_origin(value);
                return text;
            };
            bool has_pointer = false, has_nonzero_scalar = false;
            for (const auto value : join.inputs) {
                if (!value_types.contains(value)) return fail(nullptr, "unresolved PTX incoming type for '" + join.name +
                    "' in block '" + raw_blocks[join.block].name + "', value %" + std::to_string(value) +
                    describe_origin(value));
                const auto& source = value_types.at(value);
                has_pointer |= source.is_pointer();
                has_nonzero_scalar |= !source.is_pointer() && !integer_zero_values.contains(value);
            }
            if (has_pointer && has_nonzero_scalar)
                return fail(nullptr, "PTX pointer branch argument requires a pointer or proven null: '" + join.name +
                    "' in block '" + raw_blocks[join.block].name + "'; incoming" + evidence());
            if (!value_types.contains(join.result)) {
                request_join_split(join);
                return fail(nullptr, "conflicting PTX incoming types for '" + join.name + "' in block '" +
                    raw_blocks[join.block].name + "':" + evidence());
            }
            const auto& target = value_types.at(join.result);
            for (const auto value : join.inputs) {
                if (!value_types.contains(value)) return fail(nullptr, "unresolved PTX incoming type for '" + join.name + "'");
                const auto& source = value_types.at(value);
                if (source == target || (target.is_pointer() && integer_zero_values.contains(value))) continue;
                if (source.is_pointer() && target.is_pointer() && source.elements == target.elements &&
                    target.address_space == AddressSpace::kNone) continue;
                // Same-width scalar disagreement is a bit-container join; the
                // branch edge bitcasts it in make_successor.
                if (scalar_join_container(join.name, source, target) == target) continue;
                request_join_split(join);
                return fail(nullptr, "conflicting PTX incoming type for '" + join.name + "' in block '" + raw_blocks[join.block].name +
                    "': value %" + std::to_string(value) + " has " + source.str() + ", expected " + target.str());
            }
        }
        std::unordered_set<const Instruction*> ambiguous_origins;
        std::unordered_map<const Instruction*, std::vector<Type>> origin_types;
        for (const auto& definition : definitions) {
            std::vector<Type> types;
            for (const auto value : instruction_results.at(definition.instruction)) {
                if (!value_types.contains(value)) {
                    if (validate) return fail(definition.instruction, "unresolved PTX SSA result type (unseeded dependency cycle)");
                    types.clear();
                    break;
                }
                types.push_back(value_types.at(value));
            }
            definition_types[definition.instruction] = types;
            const auto* origin = definition.instruction;
            if (instruction_origins.contains(origin)) origin = instruction_origins.at(origin);
            if (origin->opcode != definition.instruction->opcode || origin->operands != definition.instruction->operands) continue;
            const auto [existing, inserted] = origin_types.emplace(origin, types);
            if (!inserted && existing->second != types) ambiguous_origins.insert(origin);
        }
        for (auto& [origin, types] : origin_types) definition_types[origin] = std::move(types);
        for (const auto* origin : ambiguous_origins) definition_types.erase(origin);
        if (address_demands) {
            // The type solver already indexed joins and instruction sources.
            // Exact copies preserve types, and validated pointer joins contain
            // only compatible pointers or proven null. Applicable pointer-typed
            // load candidates are checked independently by resolve_types. cvta is the
            // type-changing exception: its source was seeded above, so cutting
            // a concrete pointer never hides a scalar load behind a conversion.
            // Arithmetic sources remain excluded from pointer-content demand.
            *address_demands = demand_collector.finish(
                [&](ValueId value) -> detail::AddressDemandSources {
                    const auto found = address_sources.find(value);
                    if (found == address_sources.end()) return {};
                    return {found->second.kind, &found->second.inputs};
                }, [&](ValueId value) {
                    const auto found = value_types.find(value);
                    return validate && found != value_types.end() && found->second.is_pointer() &&
                        found->second.address_space != AddressSpace::kNone;
                }, joins.size(), raw_blocks.size());
            if (!address_demands->complete) return fail(nullptr, address_demands->reason);
        }
        return true;
    }

    bool resolve_types() {
        pending_join_split.reset();
        for (const auto& parameter : entry->params) {
            parameter_types[parameter.name] = parameter_type(parameter);
        }
        // Body-local `.reg` declarations name their type explicitly; use it
        // before inference so a predicate stays a predicate.
        for (const auto& declaration : entry->register_declarations) {
            if (register_contracts.contains(declaration.name)) continue;
            if (const auto type = declared_register_type(declaration.type)) {
                register_contracts[declaration.name] = *type;
            }
        }

        auto pointer_symbols = threadgroup_symbols;
        for (const auto& [name, depot] : local_depots) pointer_symbols.insert(name);
        for (const auto& [name, symbol] : module_initialized_symbols) pointer_symbols.insert(name);
        for (const auto& symbol : module_global_symbols) pointer_symbols.insert(symbol.name);
        // Rebuilt SSA must recover provenance from the rewritten instructions,
        // not from address-valued assignments that cancellation removed. Keep
        // the original path for functions that did not change.
        std::vector<const Instruction*> proof_instructions;
        std::optional<cumetal::ptx::EntryFunction> proof_entry;
        if (address_cancellation_applied || address_alignment_applied || local_zero_guards_applied ||
            !join_splits.empty()) {
            proof_entry = *entry;
            proof_entry->instructions.clear();
            for (const auto& block : raw_blocks)
                for (const auto* instruction : block.instructions) {
                    proof_instructions.push_back(instruction);
                    proof_entry->instructions.push_back(*instruction);
                }
        } else {
            for (const auto& instruction : entry->instructions)
                proof_instructions.push_back(&instruction);
        }
        const auto proof_key = [&](const Instruction* instruction) {
            const auto found = instruction_origins.find(instruction);
            return found != instruction_origins.end() &&
                found->second->opcode == instruction->opcode &&
                found->second->operands == instruction->operands ? found->second : instruction;
        };
        auto pointer_evidence = detail::infer_entry_pointer_types(
            proof_entry ? *proof_entry : *entry, result.module, is_kernel,
            pointer_symbols, promoted_global_symbols, parameter_types);
        if (proof_entry) {
            decltype(pointer_evidence.pointer_loads) remapped;
            for (const auto& [instruction, lanes] : pointer_evidence.pointer_loads) {
                const auto index = static_cast<std::size_t>(instruction - proof_entry->instructions.data());
                auto& known = remapped[proof_key(proof_instructions.at(index))];
                for (const auto& [lane, space] : lanes) {
                    const auto [found, inserted] = known.emplace(lane, space);
                    if (!inserted && found->second != space) {
                        if (found->second == AddressSpace::kNone) found->second = space;
                        else if (space != AddressSpace::kNone)
                            return fail(instruction, "conflicting normalized pointer load lane demands");
                    }
                }
            }
            pointer_evidence.pointer_loads = std::move(remapped);
        }

        // PTX represents pointers as ordinary 64-bit values. Recover pointer
        // values loaded from local-memory tables without treating an entire
        // compiler-generated stack depot as one object. Literal offsets from a
        // named depot identify subobjects; a bounded constant-set analysis then
        // resolves small dynamic indices within each subobject.
        using FiniteValues = std::set<std::int64_t>;
        constexpr std::size_t kMaxFiniteValues = 16;
        std::unordered_map<std::string, std::vector<const Instruction*>>
            register_definitions;
        for (const Instruction* proof_instruction : proof_instructions) {
            const Instruction& instruction = *proof_instruction;
            for (const std::string& destination : destination_registers(instruction)) {
                register_definitions[destination].push_back(&instruction);
            }
        }
        const auto is_64_bit_register = [&](const std::string& name) {
            const auto declared = register_contract(name);
            return declared && declared->kind == TypeKind::kInteger &&
                   declared->bit_width == 64;
        };
        const auto integer_literal = [](std::string_view operand)
            -> std::optional<std::int64_t> {
            const std::string value = trim(operand);
            if (value.empty() || value.front() == '%') return std::nullopt;
            try {
                std::size_t consumed = 0;
                const std::int64_t parsed = std::stoll(value, &consumed, 0);
                if (consumed == value.size()) return parsed;
            } catch (...) {
            }
            return std::nullopt;
        };
        const auto finite_binary = [](const FiniteValues& left,
                                      const FiniteValues& right,
                                      std::string_view operation)
            -> std::optional<FiniteValues> {
            FiniteValues result;
            for (const std::int64_t a : left) {
                for (const std::int64_t b : right) {
                    __int128 value = 0;
                    if (operation == "add") value = static_cast<__int128>(a) + b;
                    else if (operation == "sub") value = static_cast<__int128>(a) - b;
                    else if (operation == "shl") {
                        if (b < 0 || b >= 63) return std::nullopt;
                        value = static_cast<__int128>(a) *
                                (static_cast<__int128>(1) << b);
                    } else {
                        return std::nullopt;
                    }
                    if (value < std::numeric_limits<std::int64_t>::min() ||
                        value > std::numeric_limits<std::int64_t>::max()) {
                        return std::nullopt;
                    }
                    result.insert(static_cast<std::int64_t>(value));
                    if (result.size() > kMaxFiniteValues) return std::nullopt;
                }
            }
            return result;
        };
        std::unordered_map<std::string, FiniteValues> finite_values;
        std::unordered_set<std::string> finite_overflow;
        const auto operand_values = [&](std::string_view operand)
            -> std::optional<FiniteValues> {
            if (const auto literal = integer_literal(operand)) {
                return FiniteValues{*literal};
            }
            if (operand.find('{') != std::string_view::npos) return std::nullopt;
            const auto known = finite_values.find(first_register(operand));
            if (known != finite_values.end()) return known->second;
            return std::nullopt;
        };
        const auto instruction_values = [&](const Instruction& instruction)
            -> std::optional<FiniteValues> {
            // These summaries are proofs about whole scalar 64-bit values.
            // In particular, cvt may extract a narrower source before widening,
            // and a tuple mov is not a copy of its first register.
            if (!instruction.predicate.empty() || destination_registers(instruction).size() != 1)
                return std::nullopt;
            for (const auto& operand : instruction.operands)
                if (operand.find('{') != std::string::npos) return std::nullopt;
            const std::string root = root_opcode(instruction.opcode);
            const auto plain = [&](std::string_view operation) {
                return instruction.opcode == std::string(operation) + ".b64" ||
                       instruction.opcode == std::string(operation) + ".u64" ||
                       instruction.opcode == std::string(operation) + ".s64";
            };
            if (root == "mov" && plain("mov") && instruction.operands.size() == 2) {
                return operand_values(instruction.operands[1]);
            }
            if (((root == "add" && plain("add")) || (root == "sub" && plain("sub")) ||
                 instruction.opcode == "shl.b64") && instruction.operands.size() == 3) {
                const auto left = operand_values(instruction.operands[1]);
                const auto right = operand_values(instruction.operands[2]);
                if (!left || !right) return std::nullopt;
                return finite_binary(*left, *right, root);
            }
            if (root == "selp" && plain("selp") && instruction.operands.size() == 4) {
                const auto left = operand_values(instruction.operands[1]);
                const auto right = operand_values(instruction.operands[2]);
                if (!left || !right) return std::nullopt;
                FiniteValues result = *left;
                result.insert(right->begin(), right->end());
                if (result.size() <= kMaxFiniteValues) return result;
            }
            return std::nullopt;
        };
        bool constants_changed = true;
        for (int iteration = 0; iteration < 16 && constants_changed; ++iteration) {
            constants_changed = false;
            for (const Instruction* proof_instruction : proof_instructions) {
                const Instruction& instruction = *proof_instruction;
                const auto destinations = destination_registers(instruction);
                const auto values = instruction_values(instruction);
                if (destinations.size() != 1 || !values ||
                    !is_64_bit_register(destinations.front()) ||
                    finite_overflow.contains(destinations.front())) {
                    continue;
                }
                auto& known = finite_values[destinations.front()];
                const std::size_t before = known.size();
                known.insert(values->begin(), values->end());
                if (known.size() > kMaxFiniteValues) {
                    finite_values.erase(destinations.front());
                    finite_overflow.insert(destinations.front());
                } else {
                    constants_changed |= known.size() != before;
                }
            }
        }
        // A reused register is finite only if every one of its definitions can
        // be evaluated and is contained in the discovered set. The bounded
        // discovery is only a candidate: certify closure and transitively prune
        // to completion, never retaining an unfinished under-approximation.
        bool constants_pruned = true;
        while (constants_pruned) {
            constants_pruned = false;
            for (auto known = finite_values.begin(); known != finite_values.end();) {
                bool valid = true;
                const auto definitions = register_definitions.find(known->first);
                if (definitions == register_definitions.end()) valid = false;
                if (valid) for (const Instruction* instruction : definitions->second) {
                    const auto values = instruction_values(*instruction);
                    if (destination_registers(*instruction).size() != 1 || !values ||
                        !std::includes(known->second.begin(), known->second.end(),
                                       values->begin(), values->end())) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) {
                    known = finite_values.erase(known);
                    constants_pruned = true;
                } else {
                    ++known;
                }
            }
        }

        struct LocalAddress {
            std::string depot;
            std::int64_t base = 0;
            bool depot_root = true;
            std::optional<FiniteValues> offsets = FiniteValues{0};
        };
        const auto same_subobject = [](const LocalAddress& left,
                                       const LocalAddress& right) {
            return left.depot == right.depot && left.base == right.base &&
                   left.depot_root == right.depot_root;
        };
        std::unordered_map<std::string, LocalAddress> local_addresses;
        const auto operand_address = [&](std::string_view operand)
            -> std::optional<LocalAddress> {
            const std::string symbol = parameter_name_from_operand(operand);
            if (local_depots.contains(symbol)) {
                return LocalAddress{.depot = symbol};
            }
            const auto known = local_addresses.find(first_register(operand));
            if (known != local_addresses.end()) return known->second;
            return std::nullopt;
        };
        const auto shifted_address = [&](LocalAddress address,
                                         const FiniteValues& shifts,
                                         bool subtract,
                                         bool literal_shift)
            -> std::optional<LocalAddress> {
            if (literal_shift && address.depot_root && address.offsets &&
                *address.offsets == FiniteValues{0} && shifts.size() == 1) {
                const __int128 base = static_cast<__int128>(address.base) +
                    (subtract ? -static_cast<__int128>(*shifts.begin())
                              : static_cast<__int128>(*shifts.begin()));
                if (base < std::numeric_limits<std::int64_t>::min() ||
                    base > std::numeric_limits<std::int64_t>::max()) {
                    return std::nullopt;
                }
                address.base = static_cast<std::int64_t>(base);
                address.depot_root = false;
                return address;
            }
            if (!address.offsets) return address;
            const auto result = subtract
                ? finite_binary(*address.offsets, shifts, "sub")
                : finite_binary(*address.offsets, shifts, "add");
            address.offsets = result;
            return address;
        };
        const auto instruction_address = [&](const Instruction& instruction)
            -> std::optional<LocalAddress> {
            if (!instruction.predicate.empty() || destination_registers(instruction).size() != 1 ||
                ptx_scalar_type(instruction.opcode) != Type::integer(64)) return std::nullopt;
            for (const auto& operand : instruction.operands)
                if (operand.find('{') != std::string::npos) return std::nullopt;
            const std::string root = root_opcode(instruction.opcode);
            const auto plain = [&](std::string_view operation) {
                return instruction.opcode == std::string(operation) + ".b64" ||
                       instruction.opcode == std::string(operation) + ".u64" ||
                       instruction.opcode == std::string(operation) + ".s64";
            };
            const bool local_cast = instruction.opcode == "cvta.local.u64" ||
                                    instruction.opcode == "cvta.to.local.u64";
            if (((root == "mov" && plain("mov")) || local_cast) && instruction.operands.size() == 2) {
                return operand_address(instruction.operands[1]);
            }
            if (((root == "add" && plain("add")) || (root == "sub" && plain("sub"))) &&
                instruction.operands.size() == 3) {
                if (auto address = operand_address(instruction.operands[1])) {
                    const bool literal = integer_literal(instruction.operands[2]).has_value();
                    if (const auto shifts = operand_values(instruction.operands[2])) {
                        return shifted_address(*address, *shifts, root == "sub", literal);
                    }
                    address->offsets.reset();
                    return address;
                }
                if (root == "add") {
                    if (auto address = operand_address(instruction.operands[2])) {
                        const bool literal = integer_literal(instruction.operands[1]).has_value();
                        if (const auto shifts = operand_values(instruction.operands[1])) {
                            return shifted_address(*address, *shifts, false, literal);
                        }
                        address->offsets.reset();
                        return address;
                    }
                }
                return std::nullopt;
            }
            if (root == "selp" && plain("selp") && instruction.operands.size() == 4) {
                const auto left = operand_address(instruction.operands[1]);
                const auto right = operand_address(instruction.operands[2]);
                if (!left || !right || !same_subobject(*left, *right)) {
                    return std::nullopt;
                }
                LocalAddress result = *left;
                if (!left->offsets || !right->offsets) {
                    result.offsets.reset();
                } else {
                    result.offsets->insert(right->offsets->begin(), right->offsets->end());
                    if (result.offsets->size() > kMaxFiniteValues) result.offsets.reset();
                }
                return result;
            }
            return std::nullopt;
        };
        // Offsets outside the depot extent (one-past-the-end included) can
        // never name a local cell, so they carry no address identity. Dropping
        // them also bounds stride recurrences: a cursor that advances by a
        // fixed stride reaches a stable offset set at the depot boundary
        // instead of growing past the finite-value cap and losing the proof.
        const auto prune_offsets = [&](LocalAddress& address) {
            if (!address.offsets || !local_depots.contains(address.depot)) return;
            const __int128 extent = local_depots.at(address.depot).byte_size;
            for (auto offset = address.offsets->begin(); offset != address.offsets->end();) {
                const __int128 cell = static_cast<__int128>(address.base) + *offset;
                if (cell < 0 || cell > extent)
                    offset = address.offsets->erase(offset);
                else
                    ++offset;
            }
        };
        bool addresses_changed = true;
        for (int iteration = 0; iteration < 16 && addresses_changed; ++iteration) {
            addresses_changed = false;
            for (const Instruction* proof_instruction : proof_instructions) {
                const Instruction& instruction = *proof_instruction;
                const auto destinations = destination_registers(instruction);
                auto address = instruction_address(instruction);
                if (destinations.size() != 1 || !address ||
                    !is_64_bit_register(destinations.front())) {
                    continue;
                }
                prune_offsets(*address);
                const auto found = local_addresses.find(destinations.front());
                if (found == local_addresses.end()) {
                    local_addresses.emplace(destinations.front(), *address);
                    addresses_changed = true;
                    continue;
                }
                if (!same_subobject(found->second, *address)) continue;
                if (!found->second.offsets || !address->offsets) {
                    if (found->second.offsets) {
                        found->second.offsets.reset();
                        addresses_changed = true;
                    }
                    continue;
                }
                const std::size_t before = found->second.offsets->size();
                found->second.offsets->insert(
                    address->offsets->begin(), address->offsets->end());
                prune_offsets(found->second);
                if (found->second.offsets->size() > kMaxFiniteValues) {
                    found->second.offsets.reset();
                }
                addresses_changed |= !found->second.offsets ||
                    found->second.offsets->size() != before;
            }
        }
        // Reject address identities with conflicting or unsupported reused
        // definitions, then transitively prune anything that depends on them.
        bool addresses_pruned = true;
        while (addresses_pruned) {
            addresses_pruned = false;
            for (auto known = local_addresses.begin(); known != local_addresses.end();) {
                bool valid = true;
                const auto definitions = register_definitions.find(known->first);
                if (definitions == register_definitions.end()) valid = false;
                if (valid) for (const Instruction* instruction : definitions->second) {
                    if (destination_registers(*instruction).size() != 1) {
                        valid = false;
                        break;
                    }
                    auto address = instruction_address(*instruction);
                    if (address) prune_offsets(*address);
                    if (!address || !same_subobject(known->second, *address) ||
                        (known->second.offsets && (!address->offsets ||
                         !std::includes(known->second.offsets->begin(), known->second.offsets->end(),
                                        address->offsets->begin(), address->offsets->end())))) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) {
                    known = local_addresses.erase(known);
                    addresses_pruned = true;
                } else {
                    ++known;
                }
            }
        }
        struct LocalContent {
            std::optional<Type> pointer_type;
            bool ambiguous = false;
        };
        const auto subobject_key = [](const LocalAddress& address) {
            return address.depot + ":" + std::to_string(address.base) +
                (address.depot_root ? ":root" : ":object");
        };
        std::vector<const Instruction*> local_pointer_events;
        std::unordered_set<std::string> local_stored_registers;
        for (const Instruction* proof_instruction : proof_instructions) {
            const Instruction& instruction = *proof_instruction;
            const std::string root = root_opcode(instruction.opcode);
            const bool local_load = root == "ld" &&
                instruction.opcode.find(".local") != std::string::npos &&
                ptx_scalar_type(instruction.opcode).bit_width == 64;
            if (root == "call" || root == "st" || local_load) {
                local_pointer_events.push_back(&instruction);
            }
            if (root == "st" && instruction.opcode.find(".local") != std::string::npos &&
                instruction.operands.size() >= 2) {
                for (const std::string& source : registers_in(instruction.operands[1])) {
                    local_stored_registers.insert(source);
                }
            }
        }
        bool invalidated_local_cell_hints = false;
        const auto local_pointer_load_types = [&]() {
            std::unordered_map<std::string, LocalContent> register_contents;
            for (const std::string& stored_register : local_stored_registers) {
                LocalContent& content = register_contents[stored_register];
                const auto definitions = register_definitions.find(stored_register);
                if (definitions == register_definitions.end()) {
                    content.ambiguous = true;
                    continue;
                }
                for (const Instruction* definition : definitions->second) {
                    const auto destinations = destination_registers(*definition);
                    const auto destination = std::find(
                        destinations.begin(), destinations.end(), stored_register);
                    const auto types = definition_types.find(definition);
                    const std::size_t index = static_cast<std::size_t>(
                        std::distance(destinations.begin(), destination));
                    if (destination == destinations.end() || types == definition_types.end() ||
                        index >= types->second.size() || !types->second[index].is_pointer() ||
                        types->second[index].address_space == AddressSpace::kNone) {
                        content.ambiguous = true;
                        continue;
                    }
                    const Type normalized = Type::pointer(
                        Type::integer(8), types->second[index].address_space);
                    if (content.pointer_type &&
                        !(content.pointer_type.value() == normalized)) {
                        content.ambiguous = true;
                    } else {
                        content.pointer_type = normalized;
                    }
                }
            }
            const auto stored_type = [&](std::string_view operand) {
                const auto known = register_contents.find(first_register(operand));
                if (known != register_contents.end() && !known->second.ambiguous &&
                    known->second.pointer_type) {
                    return *known->second.pointer_type;
                }
                const std::string symbol = parameter_name_from_operand(operand);
                if (local_depots.contains(symbol)) {
                    return Type::pointer(Type::integer(8), AddressSpace::kPrivate);
                }
                return Type::integer(64);
            };
            const auto merge_content = [](LocalContent* content, const Type& type) {
                if (!type.is_pointer() || type.address_space == AddressSpace::kNone) {
                    content->ambiguous = true;
                    return;
                }
                const Type normalized = Type::pointer(Type::integer(8), type.address_space);
                if (content->pointer_type && !(content->pointer_type.value() == normalized)) {
                    content->ambiguous = true;
                } else {
                    content->pointer_type = normalized;
                }
            };

            std::unordered_map<std::string, LocalContent> homogeneous;
            std::unordered_map<std::string, std::map<std::int64_t, LocalContent>> cells;
            std::unordered_set<std::string> escaped;
            PointerLoadTypes loads;
            for (const Instruction* event : local_pointer_events) {
                const Instruction& instruction = *event;
                const std::string root = root_opcode(instruction.opcode);
                if (root == "call") {
                    for (const std::string& source : source_registers(instruction)) {
                        const auto address = local_addresses.find(source);
                        if (address == local_addresses.end()) continue;
                        const std::string key = subobject_key(address->second);
                        homogeneous[key].ambiguous = true;
                        cells[key].clear();
                    }
                    continue;
                }
                if (root == "st" && instruction.opcode.find(".local") == std::string::npos &&
                    !starts_with(instruction.opcode, "st.param") && instruction.operands.size() >= 2) {
                    for (const std::string& source : registers_in(instruction.operands[1])) {
                        const auto address = local_addresses.find(source);
                        if (address == local_addresses.end()) continue;
                        const std::string key = subobject_key(address->second);
                        escaped.insert(key);
                        homogeneous[key].ambiguous = true;
                        cells[key].clear();
                    }
                    if (instruction.opcode.find(".global") == std::string::npos &&
                        instruction.opcode.find(".shared") == std::string::npos &&
                        instruction.opcode.find(".const") == std::string::npos) {
                        // A generic store may overwrite private storage. This
                        // provisional, name-based table cannot prove its alias
                        // range; retain no earlier cell/content hints across it.
                        // Actual address demands are recovered and checked by
                        // the SSA reaching-store proof below.
                        invalidated_local_cell_hints |= !homogeneous.empty() || !cells.empty();
                        homogeneous.clear();
                        cells.clear();
                    }
                }
                if (root == "st" && instruction.opcode.find(".local") != std::string::npos &&
                    instruction.operands.size() >= 2) {
                    const auto address = operand_address(instruction.operands[0]);
                    if (!address) continue;
                    const std::string key = subobject_key(*address);
                    std::vector<std::string> values;
                    const std::size_t lanes = memory_vector_width(instruction.opcode);
                    if (lanes == 1) {
                        values.push_back(instruction.operands[1]);
                    } else {
                        std::string tuple = trim(instruction.operands[1]);
                        if (tuple.size() >= 2 && tuple.front() == '{' && tuple.back() == '}') {
                            values = grouped_names(
                                std::string_view(tuple).substr(1, tuple.size() - 2));
                        }
                    }
                    if (values.size() != lanes) {
                        homogeneous[key].ambiguous = true;
                        cells[key].clear();
                        continue;
                    }
                    for (const std::string& value : values) {
                        merge_content(&homogeneous[key], stored_type(value));
                    }
                    if (!address->offsets || !instruction.predicate.empty()) {
                        cells[key].clear();
                        continue;
                    }
                    const std::int64_t static_offset =
                        memory_operand_offset(instruction.operands[0]);
                    const std::int64_t bytes =
                        static_cast<std::int64_t>(ptx_scalar_type(instruction.opcode).bit_width / 8);
                    for (const std::int64_t dynamic_offset : *address->offsets) {
                        for (std::size_t lane = 0; lane < lanes; ++lane) {
                            const std::int64_t start = dynamic_offset + static_offset +
                                static_cast<std::int64_t>(lane) * bytes;
                            auto& known_cells = cells[key];
                            for (auto cell = known_cells.begin(); cell != known_cells.end();) {
                                if (cell->first < start + bytes && start < cell->first + 8) {
                                    cell = known_cells.erase(cell);
                                } else {
                                    ++cell;
                                }
                            }
                            const Type type = stored_type(values[lane]);
                            if (bytes == 8 && type.is_pointer() &&
                                type.address_space != AddressSpace::kNone) {
                                LocalContent content;
                                merge_content(&content, type);
                                known_cells[start] = content;
                            }
                        }
                    }
                    continue;
                }
                if (root != "ld" || instruction.opcode.find(".local") == std::string::npos ||
                    instruction.operands.size() < 2 ||
                    ptx_scalar_type(instruction.opcode).bit_width != 64) {
                    continue;
                }
                const auto address = operand_address(instruction.operands[1]);
                if (!address) continue;
                const std::string key = subobject_key(*address);
                if (escaped.contains(key)) continue;
                // A tuple is storage syntax, not a shared pointee contract.
                // Every alternative address for one lane must agree, but
                // adjacent lanes may be ordinary integers or other pointers.
                for (std::size_t lane = 0; lane < memory_vector_width(instruction.opcode); ++lane) {
                    std::optional<Type> loaded_type;
                    bool exact = address->offsets.has_value();
                    if (exact) {
                        const std::int64_t static_offset = memory_operand_offset(instruction.operands[1]);
                        for (const std::int64_t dynamic_offset : *address->offsets) {
                            const __int128 offset = static_cast<__int128>(dynamic_offset) + static_offset +
                                static_cast<__int128>(lane) * 8;
                            if (offset < INT64_MIN || offset > INT64_MAX) {
                                exact = false;
                                break;
                            }
                            const auto cell = cells[key].find(static_cast<std::int64_t>(offset));
                            if (cell == cells[key].end() || cell->second.ambiguous ||
                                !cell->second.pointer_type ||
                                (loaded_type && *loaded_type != *cell->second.pointer_type)) {
                                exact = false;
                                break;
                            }
                            loaded_type = cell->second.pointer_type;
                        }
                    }
                    if (!exact) {
                        const auto summary = homogeneous.find(key);
                        if (summary == homogeneous.end() || summary->second.ambiguous ||
                            !summary->second.pointer_type) continue;
                        loaded_type = summary->second.pointer_type;
                    }
                    if (loaded_type) loads[&instruction][lane] = *loaded_type;
                }
            }
            return loads;
        };

        // Full-width private loads, still integers, that feed an address through
        // additions in a function that stores a shared-memory pointer privately.
        struct PrivateReloads {
            std::vector<const Instruction*> loads;
            // Private storage can hold no other address: every store into it is
            // a shared-memory pointer or a literal, and it never escapes. A
            // reload used as an address is then a shared-memory pointer,
            // whatever its index.
            bool only_threadgroup = true;
            bool holds_threadgroup = false;
        };
        std::unordered_set<const Instruction*> uniform_reloads;
        const auto indexed_threadgroup_reloads = [&] {
            PrivateReloads reloads;
            const auto private_load = [](const Instruction& instruction) {
                return root_opcode(instruction.opcode) == "ld" &&
                    instruction.opcode.find(".local") != std::string::npos &&
                    memory_vector_width(instruction.opcode) == 1 &&
                    ptx_scalar_type(instruction.opcode).bit_width == 64;
            };
            std::unordered_map<ValueId, const Instruction*> definitions;
            std::unordered_map<const Instruction*, std::vector<ValueId>> inputs;
            std::unordered_map<ValueId, std::vector<ValueId>> joins;
            std::vector<ValueId> pending;
            for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
                for (const auto& [name, value] : block_arguments[b])
                    for (const auto predecessor : raw_blocks[b].predecessors)
                        joins[value].push_back(outgoing[predecessor].at(name));
                detail::BlockEnvironment environment(incoming[b]);
                for (const Instruction* instruction : raw_blocks[b].instructions) {
                    const std::string root = root_opcode(instruction->opcode);
                    const auto value_of = [&](std::string_view operand) {
                        return environment.find(first_register(operand));
                    };
                    const auto type_of = [&](const std::optional<ValueId>& value) {
                        return value && value_types.contains(*value) ? value_types.at(*value)
                                                                      : Type::void_type();
                    };
                    if (root == "st" && instruction->operands.size() >= 2) {
                        const std::string& contents = instruction->operands[1];
                        const Type stored = contents.find('{') == std::string::npos
                            ? type_of(value_of(contents)) : Type::void_type();
                        const bool shared = stored.is_pointer() &&
                            stored.address_space == AddressSpace::kThreadgroup;
                        const Type address = type_of(value_of(instruction->operands[0]));
                        const bool into_private = instruction->opcode.find(".local") != std::string::npos ||
                            (address.is_pointer() && (address.address_space == AddressSpace::kPrivate ||
                                                      address.address_space == AddressSpace::kNone));
                        reloads.holds_threadgroup |= into_private && shared;
                        if (into_private && !shared && !integer_literal(contents))
                            reloads.only_threadgroup = false;
                        // Its address handed on, private storage has unseen writers.
                        if (!into_private && stored.is_pointer() &&
                            stored.address_space == AddressSpace::kPrivate)
                            reloads.only_threadgroup = false;
                    }
                    if ((root == "add" || root == "sub" || root == "mov") &&
                        instruction->predicate.empty()) {
                        for (std::size_t i = 1; i < instruction->operands.size(); ++i)
                            if (const auto value = value_of(instruction->operands[i]))
                                inputs[instruction].push_back(*value);
                    }
                    const bool load = root == "ld", store = root == "st";
                    if ((load || store) && instruction->operands.size() >= 2 &&
                        instruction->opcode.find(".param") == std::string::npos) {
                        const auto address = value_of(instruction->operands[load ? 1 : 0]);
                        if (address && type_of(address) == Type::integer(64)) pending.push_back(*address);
                    }
                    const auto destinations = ssa_destinations(*instruction);
                    const auto& results = instruction_results.at(instruction);
                    for (std::size_t i = 0; i < destinations.size(); ++i) {
                        environment.define(destinations[i], results[i]);
                        definitions[results[i]] = instruction;
                    }
                }
            }
            if (!reloads.holds_threadgroup) {
                reloads.only_threadgroup = false;
                return reloads;
            }
            const auto other_load = [&](ValueId value) {
                const auto definition = definitions.find(value);
                return definition != definitions.end() &&
                    root_opcode(definition->second->opcode) == "ld" && !private_load(*definition->second);
            };
            std::unordered_set<ValueId> visited;
            while (!pending.empty()) {
                const ValueId value = pending.back();
                pending.pop_back();
                if (!visited.insert(value).second || !value_types.contains(value) ||
                    value_types.at(value) != Type::integer(64)) continue;
                if (const auto join = joins.find(value); join != joins.end()) {
                    pending.insert(pending.end(), join->second.begin(), join->second.end());
                    continue;
                }
                const auto definition = definitions.find(value);
                if (definition == definitions.end()) continue;
                if (private_load(*definition->second)) {
                    reloads.loads.push_back(definition->second);
                } else if (const auto sources = inputs.find(definition->second); sources != inputs.end()) {
                    // A base read from other memory makes the rest an index.
                    if (std::none_of(sources->second.begin(), sources->second.end(), other_load))
                        pending.insert(pending.end(), sources->second.begin(), sources->second.end());
                }
            }
            return reloads;
        };

        // The bounded table scan above only discovers candidates. Its textual
        // store order is not a proof that a store reaches a load. Validate each
        // candidate on the normalized CFG, using the final SSA store operands.
        // A store through a pointer produced by another candidate load cannot
        // be classified until that load is proven; such loads defer (recorded
        // in deferred_proof_reason) and the caller republishes proven types
        // and retries while rounds keep making progress.
        bool deferred_proof_pending = false;
        std::string deferred_proof_reason;
        std::vector<const Instruction*> deferred_sibling_loads;
        bool proof_provisional = false;
        std::unordered_set<const Instruction*> provisional_dependencies;
        const auto validate_local_load_proofs = [&](const auto& candidates, auto& refined) {
            if (candidates.empty()) return true;
            // Guards a walk relied on accumulate in the result (which is
            // shared by every function of the import). The liveness-based
            // guards for this function's other unbounded stores are
            // recomputed each round, since a later round knows more pointer
            // types; the last round's set is merged when type resolution ends.
            unbounded_store_guard_requests.clear();
            deferred_proof_pending = false;
            deferred_proof_reason.clear();
            deferred_sibling_loads.clear();
            std::unordered_map<std::string, detail::CallEffectSummary> call_effects;
            const auto effects_for = [&](const Instruction& call) -> const detail::CallEffectSummary* {
                const auto target = direct_call_target(call);
                if (!target) return nullptr;
                if (!call_effects.contains(*target)) {
                    // A recognised CUDA math builtin (__nv_expf, ...) is
                    // lowered to a Metal expression, not a call: with no
                    // pointer parameter it cannot write memory at all. One
                    // with an output pointer (sincos, modf, frexp) still goes
                    // through the module summary, which refuses it.
                    const auto builtin = cuda_builtin_signature(*target);
                    // A WMMA marker touches only threadgroup tiles, never the
                    // private cells these proofs are about.
                    if (is_wmma_marker_callee(*target) ||
                        (builtin && std::none_of(builtin->argument_types.begin(),
                                                 builtin->argument_types.end(),
                                                 [](const Type& type) { return type.is_pointer(); }))) {
                        detail::CallEffectSummary pure;
                        pure.complete = true;
                        call_effects.emplace(*target, std::move(pure));
                    } else {
                        call_effects.emplace(*target, detail::summarize_call_effects(result.module, *target));
                    }
                }
                return &call_effects.at(*target);
            };
            const auto preserves_caller_memory = [&](const Instruction& call) {
                const auto* effects = effects_for(call);
                return effects && effects->complete && effects->writes.empty();
            };
            std::unordered_map<const Instruction*, std::pair<std::size_t, std::size_t>> positions;
            std::unordered_map<const Instruction*, std::vector<Type>> stored_types;
            std::unordered_map<const Instruction*, Type> store_address_types;
            std::unordered_map<const Instruction*, std::unordered_map<std::string, ValueId>> sources;
            std::unordered_map<ValueId, const Instruction*> definitions;
            std::unordered_map<ValueId, std::vector<ValueId>> joined_values;
            std::unordered_map<ValueId, std::size_t> joined_blocks;
            std::unordered_map<ValueId, std::vector<const Instruction*>> comparisons;
            std::unordered_map<ValueId, std::vector<std::size_t>> predicate_branches;
            for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
                for (const auto& [name, value] : block_arguments[b]) {
                    joined_blocks[value] = b;
                    for (const auto predecessor : raw_blocks[b].predecessors)
                        joined_values[value].push_back(outgoing[predecessor].at(name));
                }
                detail::BlockEnvironment environment(incoming[b]);
                std::size_t index = 0;
                for (const auto* instruction : raw_blocks[b].instructions) {
                    positions[instruction] = {b, index++};
                    for (const auto& name : source_registers(*instruction))
                        if (const auto value = environment.find(name)) sources[instruction][name] = *value;
                    if (root_opcode(instruction->opcode) == "setp") {
                        for (const auto& [name, value] : sources[instruction])
                            comparisons[value].push_back(instruction);
                    } else if (is_conditional_branch(*instruction)) {
                        const auto [name, inverted] = normalized_predicate(instruction->predicate);
                        if (const auto value = environment.find(name)) predicate_branches[*value].push_back(b);
                    }
                    const auto operand_type = [&](const std::string& operand) {
                        const auto value = environment.find(first_register(operand));
                        if (value && value_types.contains(*value)) return value_types.at(*value);
                        const auto symbol = parameter_name_from_operand(operand);
                        if (local_depots.contains(symbol))
                            return Type::pointer(Type::integer(8), AddressSpace::kPrivate);
                        if (module_initialized_symbols.contains(symbol))
                            return Type::pointer(Type::integer(8), AddressSpace::kConstant);
                        for (const auto& global : module_global_symbols) if (global.name == symbol)
                            return Type::pointer(Type::integer(8), AddressSpace::kDevice);
                        return Type::void_type();
                    };
                    if (root_opcode(instruction->opcode) == "st" && instruction->operands.size() >= 2) {
                        std::string contents = trim(instruction->operands[1]);
                        const bool tuple = contents.size() >= 2 && contents.front() == '{' && contents.back() == '}';
                        auto values = tuple
                            ? grouped_names(std::string_view(contents).substr(1, contents.size() - 2))
                            : std::vector<std::string>{contents};
                        auto& types = stored_types[instruction];
                        for (const auto& value : values) types.push_back(operand_type(value));
                        store_address_types[instruction] = operand_type(instruction->operands[0]);
                    }
                    const auto destinations = ssa_destinations(*instruction);
                    const auto& results = instruction_results.at(instruction);
                    for (std::size_t i = 0; i < destinations.size(); ++i) {
                        environment.define(destinations[i], results[i]);
                        definitions[results[i]] = instruction;
                    }
                }
            }
            const auto source_value = [&](const Instruction* instruction, std::string_view operand) -> std::optional<ValueId> {
                const auto found = sources.find(instruction);
                if (found == sources.end()) return std::nullopt;
                const auto value = found->second.find(first_register(operand));
                return value == found->second.end() ? std::nullopt : std::optional(value->second);
            };
            // Classify a store address derived (through mov/add/sub) from a
            // local load: kNonLocal when that load is already proven to hold
            // a concrete non-private pointer, kDefer when it is not proven
            // yet, kUnknown otherwise.
            enum class StoreOrigin { kUnknown, kDefer, kNonLocal };
            const auto store_origin = [&](const Instruction* store) {
                const auto start_value = source_value(store, store->operands[0]);
                if (!start_value) return StoreOrigin::kUnknown;
                bool defer = false;
                std::vector<ValueId> pending{*start_value};
                std::unordered_set<ValueId> visited;
                for (int depth = 0; depth < 16 && !pending.empty(); ++depth) {
                    std::vector<ValueId> next;
                    for (const auto value : pending) {
                        if (!visited.insert(value).second) continue;
                        if (joined_values.contains(value)) {
                            for (const auto input : joined_values.at(value)) next.push_back(input);
                            continue;
                        }
                        if (!definitions.contains(value)) continue;
                        const auto* definition = definitions.at(value);
                        if (root_opcode(definition->opcode) == "ld" &&
                            definition->opcode.find(".local") != std::string::npos) {
                            const auto* key = proof_key(definition);
                            if (refined.contains(key)) {
                                bool non_local = true;
                                for (const auto& [lane, type] : refined.at(key)) {
                                    if (!type.is_pointer() ||
                                        type.address_space == AddressSpace::kNone ||
                                        type.address_space == AddressSpace::kPrivate)
                                        non_local = false;
                                }
                                if (non_local) return StoreOrigin::kNonLocal;
                                continue;
                            }
                            if (!candidates.contains(key) &&
                                std::find(deferred_sibling_loads.begin(),
                                          deferred_sibling_loads.end(),
                                          key) == deferred_sibling_loads.end())
                                deferred_sibling_loads.push_back(key);
                            if (proof_provisional)
                                provisional_dependencies.insert(key);
                            defer = true;
                            continue;
                        }
                        const auto root = root_opcode(definition->opcode);
                        if ((root == "mov" || root == "add" || root == "sub") &&
                            definition->predicate.empty()) {
                            for (std::size_t i = 1; i < definition->operands.size(); ++i) {
                                if (const auto input = source_value(definition, definition->operands[i]))
                                    next.push_back(*input);
                            }
                        }
                    }
                    pending = std::move(next);
                }
                return defer ? StoreOrigin::kDefer : StoreOrigin::kUnknown;
            };
            // A scalar copy/join can relay a loop index through many blocks.
            // Prove identity using actual SSA edges; every reachable leaf must
            // be the chosen index, and no disconnected value cycle is accepted.
            const auto forwarded_from = [&](ValueId value, ValueId target) {
                std::vector<ValueId> pending{value};
                std::unordered_set<ValueId> visited;
                std::unordered_map<ValueId, std::vector<ValueId>> reverse;
                while (!pending.empty()) {
                    const auto current = pending.back();
                    pending.pop_back();
                    if (!visited.insert(current).second || current == target) continue;
                    std::vector<ValueId> inputs;
                    if (joined_values.contains(current)) {
                        inputs = joined_values.at(current);
                    } else if (definitions.contains(current)) {
                        const auto* copy = definitions.at(current);
                        if (!copy->predicate.empty() || copy->operands.size() != 2 ||
                            (copy->opcode != "mov.b64" && copy->opcode != "mov.u64" && copy->opcode != "mov.s64") ||
                            copy->operands[1].find('{') != std::string::npos) return false;
                        const auto input = source_value(copy, copy->operands[1]);
                        if (!input) return false;
                        inputs.push_back(*input);
                    } else {
                        return false;
                    }
                    if (inputs.empty()) return false;
                    for (const auto input : inputs) {
                        reverse[input].push_back(current);
                        pending.push_back(input);
                    }
                }
                if (!visited.contains(target)) return false;
                std::unordered_set<ValueId> reaches_target;
                pending = {target};
                while (!pending.empty()) {
                    const auto current = pending.back();
                    pending.pop_back();
                    if (!reaches_target.insert(current).second) continue;
                    if (reverse.contains(current))
                        for (const auto user : reverse.at(current)) pending.push_back(user);
                }
                return reaches_target.size() == visited.size();
            };
            std::unordered_map<ValueId, std::optional<ValueId>> forwarded_definitions;
            const auto forwarded_definition = [&](ValueId value) -> std::optional<ValueId> {
                if (forwarded_definitions.contains(value)) return forwarded_definitions.at(value);
                std::vector<ValueId> pending{value};
                std::unordered_set<ValueId> visited;
                std::optional<ValueId> terminal;
                while (!pending.empty()) {
                    const auto current = pending.back();
                    pending.pop_back();
                    if (!visited.insert(current).second) continue;
                    if (joined_values.contains(current) && !joined_values.at(current).empty()) {
                        for (const auto input : joined_values.at(current)) pending.push_back(input);
                        continue;
                    }
                    if (definitions.contains(current)) {
                        const auto* copy = definitions.at(current);
                        if (copy->predicate.empty() && copy->operands.size() == 2 &&
                            (copy->opcode == "mov.b64" || copy->opcode == "mov.u64" || copy->opcode == "mov.s64") &&
                            copy->operands[1].find('{') == std::string::npos) {
                            if (const auto input = source_value(copy, copy->operands[1])) {
                                pending.push_back(*input);
                                continue;
                            }
                        }
                    }
                    if (terminal && *terminal != current)
                        return forwarded_definitions[value] = std::nullopt;
                    terminal = current;
                }
                // A unique terminal alone is insufficient when another input
                // belongs to an independent uninitialized cycle.
                if (!terminal || !forwarded_from(value, *terminal)) terminal.reset();
                return forwarded_definitions[value] = terminal;
            };
            const auto literal_value = [&](ValueId value) -> std::optional<std::int64_t> {
                const auto definition = forwarded_definition(value);
                if (!definition) return std::nullopt;
                value = *definition;
                std::unordered_set<ValueId> visited;
                while (visited.insert(value).second && definitions.contains(value)) {
                    const auto* copy = definitions.at(value);
                    // 32-bit moves too: a loop counter is often a b32 register.
                    if (!copy->predicate.empty() || copy->operands.size() != 2 ||
                        (copy->opcode != "mov.b64" && copy->opcode != "mov.u64" && copy->opcode != "mov.s64" &&
                         copy->opcode != "mov.b32" && copy->opcode != "mov.u32" && copy->opcode != "mov.s32") ||
                        copy->operands[1].find('{') != std::string::npos) return std::nullopt;
                    if (const auto literal = integer_literal(copy->operands[1])) return literal;
                    const auto input = source_value(copy, copy->operands[1]);
                    if (!input) return std::nullopt;
                    value = *input;
                }
                return std::nullopt;
            };
            std::unordered_map<ValueId, std::optional<FiniteValues>> induction_ranges;
            const auto induction_range = [&](ValueId header) -> std::optional<FiniteValues> {
                if (induction_ranges.contains(header)) return induction_ranges.at(header);
                auto& cached = induction_ranges[header];
                if (!joined_values.contains(header)) return std::nullopt;
                std::optional<std::int64_t> start;
                std::optional<ValueId> update;
                std::vector<std::size_t> backedges;
                const auto block = joined_blocks.at(header);
                const auto& inputs = joined_values.at(header);
                // Cheap shape rejection precedes any graph walk. Only one
                // unconditional +1 definition and literal initializers qualify.
                for (std::size_t i = 0; i < inputs.size(); ++i) {
                    if (const auto literal = literal_value(inputs[i])) {
                        if (start && *start != *literal) return std::nullopt;
                        start = literal;
                        continue;
                    }
                    const auto input = forwarded_definition(inputs[i]);
                    if (!input || !definitions.contains(*input)) return std::nullopt;
                    const auto* step = definitions.at(*input);
                    if (!step->predicate.empty() || step->operands.size() != 3 ||
                        (step->opcode != "add.u64" && step->opcode != "add.s64" &&
                         step->opcode != "add.u32" && step->opcode != "add.s32") ||
                        (update && *update != *input)) return std::nullopt;
                    const bool right_one = integer_literal(step->operands[2]) == std::optional<std::int64_t>{1};
                    const bool left_one = integer_literal(step->operands[1]) == std::optional<std::int64_t>{1};
                    if (!right_one && !left_one) return std::nullopt;
                    const auto prior = source_value(step, step->operands[right_one ? 1 : 2]);
                    if (!prior || !forwarded_from(*prior, header)) return std::nullopt;
                    update = *input;
                    backedges.push_back(raw_blocks[block].predecessors[i]);
                }
                if (!start || *start < 0 || !update || !comparisons.contains(*update)) return std::nullopt;
                for (const auto* comparison : comparisons.at(*update)) {
                    if (!comparison->predicate.empty() || comparison->operands.size() != 3 ||
                        instruction_results.at(comparison).size() != 1) continue;
                    const auto& opcode = comparison->opcode;
                    // 32- and 64-bit counters alike: the range is [start, limit)
                    // with both non-negative and small, so width cannot wrap it.
                    const bool equal = opcode == "setp.eq.b64" || opcode == "setp.eq.u64" || opcode == "setp.eq.s64" ||
                                       opcode == "setp.eq.b32" || opcode == "setp.eq.u32" || opcode == "setp.eq.s32";
                    const bool unequal = opcode == "setp.ne.b64" || opcode == "setp.ne.u64" || opcode == "setp.ne.s64" ||
                                         opcode == "setp.ne.b32" || opcode == "setp.ne.u32" || opcode == "setp.ne.s32";
                    if (!equal && !unequal) continue;
                    std::optional<std::int64_t> limit;
                    for (const std::size_t index : {1U, 2U})
                        if (source_value(comparison, comparison->operands[index]) == update)
                            limit = integer_literal(comparison->operands[3 - index]);
                    if (!limit || *limit <= *start ||
                        static_cast<__int128>(*limit) - *start > kMaxFiniteValues) continue;
                    const auto predicate = instruction_results.at(comparison).front();
                    if (!predicate_branches.contains(predicate)) continue;
                    for (const auto guard : predicate_branches.at(predicate)) {
                        if (raw_blocks[guard].successors.size() != 2 ||
                            raw_blocks[guard].successors[0] == raw_blocks[guard].successors[1]) continue;
                        const auto* branch = raw_blocks[guard].instructions.back();
                        const auto [name, inverted] = normalized_predicate(branch->predicate);
                        // Continue precisely while next != limit. Successor 0
                        // is the taken edge, independent of source block order.
                        const bool take = unequal != inverted;
                        const auto continuation = raw_blocks[guard].successors[take ? 0 : 1];
                        std::vector<bool> reachable(raw_blocks.size(), false);
                        std::vector<std::size_t> pending{0};
                        while (!pending.empty()) {
                            const auto current = pending.back();
                            pending.pop_back();
                            if (reachable[current]) continue;
                            reachable[current] = true;
                            for (const auto successor : raw_blocks[current].successors)
                                if (current != guard || successor != continuation) pending.push_back(successor);
                        }
                        bool guarded = true;
                        for (const auto predecessor : backedges)
                            if (!(predecessor == guard && block == continuation) && reachable[predecessor])
                                guarded = false;
                        if (!guarded) continue;
                        FiniteValues range;
                        for (auto current = *start; current < *limit; ++current) range.insert(current);
                        cached = range;
                        return cached;
                    }
                }
                return std::nullopt;
            };
            // Finite value sets of 32-bit integers, as exact u32 bit patterns.
            // Only what an index computation needs: copies, and selp, whose
            // result is one of its two inputs whatever the predicate. A
            // selp-chained argmin over a small private table (COLMAP's
            // PatchMatch picks the best of five normal pointers this way) is
            // then a literal set rather than an unknown.
            std::unordered_set<ValueId> active_narrow;
            std::unordered_map<ValueId, std::optional<FiniteValues>> narrow;
            const auto narrow_constants = [&](auto&& self, ValueId value) -> std::optional<FiniteValues> {
                if (narrow.contains(value)) return narrow.at(value);
                if (!value_types.contains(value) || value_types.at(value) != Type::integer(32)) return std::nullopt;
                if (!active_narrow.insert(value).second) return std::nullopt;
                const auto evaluate = [&]() -> std::optional<FiniteValues> {
                    if (joined_values.contains(value)) {
                        if (const auto range = induction_range(value)) return range;
                        FiniteValues merged;
                        for (const auto input : joined_values.at(value)) {
                            const auto values = self(self, input);
                            if (!values) return std::nullopt;
                            merged.insert(values->begin(), values->end());
                            if (merged.size() > kMaxFiniteValues) return std::nullopt;
                        }
                        return merged;
                    }
                    if (!definitions.contains(value)) return std::nullopt;
                    const auto* instruction = definitions.at(value);
                    if (!instruction->predicate.empty() || destination_registers(*instruction).size() != 1)
                        return std::nullopt;
                    const auto operand_values = [&](std::size_t index) -> std::optional<FiniteValues> {
                        if (instruction->operands.size() <= index) return std::nullopt;
                        if (const auto literal = integer_literal(instruction->operands[index]))
                            return FiniteValues{static_cast<std::int64_t>(
                                static_cast<std::uint32_t>(*literal))};
                        const auto source = source_value(instruction, instruction->operands[index]);
                        return source ? self(self, *source) : std::nullopt;
                    };
                    const auto& opcode = instruction->opcode;
                    const bool word = opcode.ends_with(".b32") || opcode.ends_with(".u32") ||
                                      opcode.ends_with(".s32");
                    if (!word) return std::nullopt;
                    if (root_opcode(opcode) == "mov" && instruction->operands.size() == 2)
                        return operand_values(1);
                    // A literal step off a value set (a rotated loop's
                    // post-increment index), wrapped as u32 like the hardware.
                    if ((root_opcode(opcode) == "add" || root_opcode(opcode) == "sub") &&
                        instruction->operands.size() == 3) {
                        const auto literal = integer_literal(instruction->operands[2]);
                        const auto source = operand_values(1);
                        if (!literal || !source) return std::nullopt;
                        FiniteValues stepped;
                        for (const auto pattern : *source) {
                            const std::int64_t next = root_opcode(opcode) == "add" ? pattern + *literal
                                                                                   : pattern - *literal;
                            stepped.insert(static_cast<std::int64_t>(static_cast<std::uint32_t>(next)));
                        }
                        return stepped;
                    }
                    if (root_opcode(opcode) == "selp" && instruction->operands.size() == 4) {
                        auto left = operand_values(1);
                        const auto right = operand_values(2);
                        if (!left || !right) return std::nullopt;
                        left->insert(right->begin(), right->end());
                        if (left->size() > kMaxFiniteValues) return std::nullopt;
                        return left;
                    }
                    return std::nullopt;
                };
                auto result = evaluate();
                active_narrow.erase(value);
                narrow[value] = result;
                return result;
            };
            std::unordered_set<ValueId> active_constants;
            std::unordered_map<ValueId, std::optional<FiniteValues>> constants;
            const auto value_constants = [&](auto&& self, ValueId value) -> std::optional<FiniteValues> {
                if (constants.contains(value)) return constants.at(value);
                if (!value_types.contains(value) || value_types.at(value) != Type::integer(64)) return std::nullopt;
                if (!active_constants.insert(value).second) return std::nullopt;
                const auto evaluate = [&]() -> std::optional<FiniteValues> {
                    if (joined_values.contains(value)) {
                        if (const auto range = induction_range(value)) return range;
                        FiniteValues merged;
                        for (const auto input : joined_values.at(value)) {
                            const auto values = self(self, input);
                            if (!values) return std::nullopt;
                            merged.insert(values->begin(), values->end());
                            if (merged.size() > kMaxFiniteValues) return std::nullopt;
                        }
                        return merged;
                    }
                    if (!definitions.contains(value)) return std::nullopt;
                    const auto* instruction = definitions.at(value);
                    // Widening a 32-bit value set: cvt.{u,s}64.{u,s}32, and
                    // mul.wide.{u,s}32 by a literal (a scaled table index).
                    // Each u32 pattern is reinterpreted with the opcode's
                    // signedness; a product that leaves int64 is refused.
                    if (instruction->predicate.empty() && destination_registers(*instruction).size() == 1) {
                        const auto& opcode = instruction->opcode;
                        const auto widen = [](std::int64_t pattern, bool is_signed) {
                            return is_signed ? static_cast<std::int64_t>(
                                                   static_cast<std::int32_t>(static_cast<std::uint32_t>(pattern)))
                                             : pattern;
                        };
                        const auto narrow_operand = [&](std::size_t index) -> std::optional<FiniteValues> {
                            if (instruction->operands.size() <= index) return std::nullopt;
                            const auto source = source_value(instruction, instruction->operands[index]);
                            return source ? narrow_constants(narrow_constants, *source) : std::nullopt;
                        };
                        const bool cvt_u = opcode == "cvt.u64.u32";
                        const bool cvt_s = opcode == "cvt.s64.s32";
                        if ((cvt_u || cvt_s) && instruction->operands.size() == 2) {
                            const auto source = narrow_operand(1);
                            if (!source) return std::nullopt;
                            FiniteValues widened;
                            for (const auto pattern : *source) widened.insert(widen(pattern, cvt_s));
                            return widened;
                        }
                        const bool mul_u = opcode == "mul.wide.u32";
                        const bool mul_s = opcode == "mul.wide.s32";
                        if ((mul_u || mul_s) && instruction->operands.size() == 3) {
                            for (const std::size_t index : {1U, 2U}) {
                                const auto literal = integer_literal(instruction->operands[3 - index]);
                                if (!literal) continue;
                                const auto source = narrow_operand(index);
                                if (!source) continue;
                                const __int128 scale = widen(static_cast<std::int64_t>(
                                    static_cast<std::uint32_t>(*literal)), mul_s);
                                FiniteValues products;
                                for (const auto pattern : *source) {
                                    const __int128 product = static_cast<__int128>(widen(pattern, mul_s)) * scale;
                                    if (product > INT64_MAX || product < INT64_MIN) return std::nullopt;
                                    products.insert(static_cast<std::int64_t>(product));
                                }
                                return products;
                            }
                            return std::nullopt;
                        }
                    }
                    if (!instruction->predicate.empty() || destination_registers(*instruction).size() != 1 ||
                        ptx_scalar_type(instruction->opcode) != Type::integer(64)) return std::nullopt;
                    for (const auto& operand : instruction->operands)
                        if (operand.find('{') != std::string::npos) return std::nullopt;
                    const auto values = [&](std::size_t index) -> std::optional<FiniteValues> {
                        if (instruction->operands.size() <= index) return std::nullopt;
                        if (const auto literal = integer_literal(instruction->operands[index])) return FiniteValues{*literal};
                        const auto source = source_value(instruction, instruction->operands[index]);
                        return source ? self(self, *source) : std::nullopt;
                    };
                    const auto root = root_opcode(instruction->opcode);
                    const auto plain = [&](std::string_view operation) {
                        return instruction->opcode == std::string(operation) + ".b64" ||
                               instruction->opcode == std::string(operation) + ".u64" ||
                               instruction->opcode == std::string(operation) + ".s64";
                    };
                    if (plain("mov") && instruction->operands.size() == 2) return values(1);
                    if (instruction->opcode == "and.b64" && instruction->operands.size() == 3) {
                        // A small mask bounds the result even when an earlier
                        // definition of the same PTX register was arbitrary.
                        auto mask = integer_literal(instruction->operands[2]);
                        if (!mask) mask = integer_literal(instruction->operands[1]);
                        if (!mask || *mask < 0) return std::nullopt;
                        FiniteValues values{0};
                        for (unsigned bit = 0; bit < 63; ++bit) if ((*mask >> bit) & 1) {
                            auto expanded = values;
                            for (const auto current : values) expanded.insert(current | (std::int64_t{1} << bit));
                            if (expanded.size() > kMaxFiniteValues) return std::nullopt;
                            values = std::move(expanded);
                        }
                        return values;
                    }
                    if ((plain("add") || plain("sub") || instruction->opcode == "shl.b64") &&
                        instruction->operands.size() == 3) {
                        const auto left = values(1), right = values(2);
                        if (left && right) return finite_binary(*left, *right, root);
                    }
                    return std::nullopt;
                };
                auto result = evaluate();
                active_constants.erase(value);
                constants[value] = result;
                return result;
            };
            std::unordered_set<ValueId> active_addresses;
            std::unordered_map<ValueId, std::optional<LocalAddress>> addresses;
            const auto value_address = [&](auto&& self, ValueId value) -> std::optional<LocalAddress> {
                if (addresses.contains(value)) return addresses.at(value);
                if (!value_types.contains(value) || !value_types.at(value).is_pointer()) return std::nullopt;
                if (!active_addresses.insert(value).second) return std::nullopt;
                const auto evaluate = [&]() -> std::optional<LocalAddress> {
                    if (joined_values.contains(value)) {
                        const auto definition = forwarded_definition(value);
                        if (definition && *definition != value) return self(self, *definition);
                        return std::nullopt;
                    }
                    if (!definitions.contains(value)) return std::nullopt;
                    const auto* instruction = definitions.at(value);
                    if (!instruction->predicate.empty() || destination_registers(*instruction).size() != 1 ||
                        ptx_scalar_type(instruction->opcode) != Type::integer(64)) return std::nullopt;
                    for (const auto& operand : instruction->operands)
                        if (operand.find('{') != std::string::npos) return std::nullopt;
                    const auto address = [&](std::size_t index) -> std::optional<LocalAddress> {
                        const auto symbol = parameter_name_from_operand(instruction->operands[index]);
                        if (local_depots.contains(symbol)) return LocalAddress{.depot = symbol};
                        const auto source = source_value(instruction, instruction->operands[index]);
                        return source ? self(self, *source) : std::nullopt;
                    };
                    const auto root = root_opcode(instruction->opcode);
                    const auto plain = [&](std::string_view operation) {
                        return instruction->opcode == std::string(operation) + ".b64" ||
                               instruction->opcode == std::string(operation) + ".u64" ||
                               instruction->opcode == std::string(operation) + ".s64";
                    };
                    const bool local_cast = instruction->opcode == "cvta.local.u64" ||
                                            instruction->opcode == "cvta.to.local.u64";
                    if ((plain("mov") || local_cast) && instruction->operands.size() == 2) return address(1);
                    if ((plain("add") || plain("sub")) && instruction->operands.size() == 3) {
                        for (const std::size_t index : {1U, 2U}) {
                            if (index == 2 && root == "sub") break;
                            const auto base = address(index);
                            if (!base) continue;
                            const auto literal = integer_literal(instruction->operands[3 - index]);
                            const auto source = source_value(instruction, instruction->operands[3 - index]);
                            const auto shifts = literal ? std::optional(FiniteValues{*literal})
                                : source ? value_constants(value_constants, *source) : std::nullopt;
                            if (shifts) return shifted_address(*base, *shifts, root == "sub", literal.has_value());
                        }
                    }
                    return std::nullopt;
                };
                auto result = evaluate();
                active_addresses.erase(value);
                addresses[value] = result;
                return result;
            };
            const auto proven_address = [&](const Instruction* instruction, std::size_t index) {
                if (const auto value = source_value(instruction, instruction->operands[index])) {
                    const auto address = value_address(value_address, *value);
                    if (address && address->offsets) return address;
                }
                return operand_address(instruction->operands[index]);
            };
            // The exact depot address of a store, from the flow-sensitive value
            // analysis only. (operand_address is textual: for a loop cursor it
            // reports the register's first definition, its loop-entry value.)
            const auto exact_store_cell = [&](const Instruction* store) -> std::optional<std::int64_t> {
                const auto value = source_value(store, store->operands[0]);
                if (!value) return std::nullopt;
                const auto address = value_address(value_address, *value);
                if (!address || !address->offsets || address->offsets->size() != 1) return std::nullopt;
                return address->base + *address->offsets->begin() + memory_operand_offset(store->operands[0]);
            };
            // Depot cells written, at an exact address, with a pointer or with
            // a 64-bit kernel parameter (a texture handle a helper dereferences).
            // Other 64-bit data (a curandState word) is not protected: any store
            // may rewrite it.
            const auto pointer_depot_cells = [&] {
                std::set<std::int64_t> cells;
                for (const auto& raw_block : raw_blocks) {
                    for (const auto* store : raw_block.instructions) {
                        if (!starts_with(store->opcode, "st.local") || store->operands.size() < 2 ||
                            memory_vector_width(store->opcode) != 1 ||
                            ptx_scalar_type(store->opcode).bit_width != 64)
                            continue;
                        const auto types = stored_types.find(store);
                        bool pointer = types != stored_types.end() && !types->second.empty() &&
                                       types->second.front().is_pointer();
                        if (!pointer) {
                            const auto value = source_value(store, store->operands[1]);
                            pointer = value && definitions.contains(*value) &&
                                      starts_with(definitions.at(*value)->opcode, "ld.param") &&
                                      ptx_scalar_type(definitions.at(*value)->opcode).bit_width == 64;
                        }
                        if (!pointer) continue;
                        if (const auto cell = exact_store_cell(store)) cells.insert(*cell);
                    }
                }
                return cells;
            };
            // Whether the pointer in `cell` may still be read after `from`: some
            // path reaches a possible 64-bit read of it before an exact 64-bit
            // store overwrites it. Compilers reuse stack slots, so a cell that
            // holds a pointer at one point can hold a float array at another;
            // a store there is only a hazard while the pointer is live. Calls,
            // and 64-bit loads that may read private memory at an unknown
            // address, count as reads.
            const auto exact_cell = [&](const Instruction* access, std::size_t index) -> std::optional<std::int64_t> {
                const auto value = source_value(access, access->operands[index]);
                if (!value) return std::nullopt;
                const auto address = value_address(value_address, *value);
                if (!address || !address->offsets || address->offsets->size() != 1) return std::nullopt;
                return address->base + *address->offsets->begin() + memory_operand_offset(access->operands[index]);
            };
            const auto may_be_private = [&](const Instruction* load) {
                const auto& opcode = load->opcode;
                if (opcode.find(".global") != std::string::npos || opcode.find(".shared") != std::string::npos ||
                    opcode.find(".const") != std::string::npos || opcode.find(".param") != std::string::npos)
                    return false;
                const auto value = source_value(load, load->operands[1]);
                if (value && value_types.contains(*value)) {
                    const auto& type = value_types.at(*value);
                    if (type.is_pointer() && type.address_space != AddressSpace::kNone &&
                        type.address_space != AddressSpace::kPrivate)
                        return false;
                }
                // An address computed (mov/add/sub) from a pointer this round
                // has proven to be device, threadgroup or constant -- a texture
                // descriptor reached through a handle kept on the stack.
                std::vector<ValueId> pending;
                if (value) pending.push_back(*value);
                std::unordered_set<ValueId> visited;
                while (!pending.empty()) {
                    const auto current = pending.back();
                    pending.pop_back();
                    if (!visited.insert(current).second || !definitions.contains(current)) return true;
                    const auto* definition = definitions.at(current);
                    if (root_opcode(definition->opcode) == "ld" &&
                        definition->opcode.find(".local") != std::string::npos) {
                        const auto found = refined.find(proof_key(definition));
                        if (found == refined.end() || found->second.empty()) return true;
                        for (const auto& [lane, type] : found->second)
                            if (!type.is_pointer() || type.address_space == AddressSpace::kNone ||
                                type.address_space == AddressSpace::kPrivate)
                                return true;
                        continue;
                    }
                    const auto root = root_opcode(definition->opcode);
                    if ((root != "mov" && root != "add" && root != "sub") || !definition->predicate.empty())
                        return true;
                    bool pointer_operand = false;
                    for (std::size_t i = 1; i < definition->operands.size(); ++i) {
                        if (integer_literal(definition->operands[i])) continue;
                        const auto input = source_value(definition, definition->operands[i]);
                        if (!input) return true;
                        if (pointer_operand) return true;  // two non-literal operands: not a plain offset
                        pointer_operand = true;
                        pending.push_back(*input);
                    }
                    if (!pointer_operand) return true;
                }
                return false;
            };
            // Bytes past a pointer parameter that a callee reads through it at
            // fixed offsets; nullopt when the pointer is used any other way
            // (offset arithmetic, stored, passed on), which may reach anything.
            std::unordered_map<std::string, std::optional<std::int64_t>> parameter_extents;
            const auto parameter_extent = [&](const cumetal::ptx::EntryFunction& callee,
                                              std::size_t index) -> std::optional<std::int64_t> {
                const std::string key = callee.name + "#" + std::to_string(index);
                if (parameter_extents.contains(key)) return parameter_extents.at(key);
                std::optional<std::int64_t>& extent = parameter_extents[key];
                if (index >= callee.params.size()) return extent = std::nullopt;
                std::unordered_set<std::string> carriers;
                for (const auto& instruction : callee.instructions) {
                    if (starts_with(instruction.opcode, "ld.param") && instruction.operands.size() == 2 &&
                        parameter_name_from_operand(instruction.operands[1]) == callee.params[index].name)
                        carriers.insert(trim(instruction.operands[0]));
                }
                std::int64_t reach = 0;
                for (const auto& instruction : callee.instructions) {
                    if (starts_with(instruction.opcode, "ld.param")) continue;
                    for (std::size_t i = 0; i < instruction.operands.size(); ++i) {
                        const std::string& operand = instruction.operands[i];
                        const bool memory_operand = operand.find('[') != std::string::npos;
                        const std::string reg = memory_operand ? first_register(operand) : trim(operand);
                        if (!carriers.contains(reg)) continue;
                        // A store through the pointer writes; it cannot read a
                        // pointer back. Any other use (arithmetic, storing the
                        // pointer itself, passing it on) may reach anything.
                        if (root_opcode(instruction.opcode) == "st" && i == 0 && memory_operand) continue;
                        if (!(root_opcode(instruction.opcode) == "ld" && i == 1 && memory_operand))
                            return extent = std::nullopt;
                        // A pointer can only be read back through a load of at
                        // least its size; narrower loads read data that happens
                        // to share a reused stack slot.
                        const std::int64_t bytes =
                            static_cast<std::int64_t>(ptx_scalar_type(instruction.opcode).bit_width / 8) *
                            static_cast<std::int64_t>(memory_vector_width(instruction.opcode));
                        if (bytes < 8) continue;
                        reach = std::max(reach, memory_operand_offset(operand) + bytes);
                    }
                }
                return extent = reach;
            };
            // Whether a call may read the depot cell: only through a pointer into
            // this depot that it is passed, within the extent it reads through it.
            const auto call_may_read_cell = [&](const Instruction* call, std::int64_t cell) {
                const auto target = direct_call_target(*call);
                if (!target) return true;
                const auto callee = device_functions.find(*target);
                if (callee == device_functions.end())
                    return !is_wmma_marker_callee(*target) && !cuda_builtin_signature(*target).has_value();
                if (call->operands.size() < 2 || !positions.contains(call)) return true;
                const auto names = grouped_names(call->operands.back());
                const auto [block, before] = positions.at(call);
                for (std::size_t argument = 0; argument < names.size(); ++argument) {
                    const Instruction* staged = nullptr;
                    for (std::size_t i = before; i > 0; --i) {
                        const auto* prior = raw_blocks[block].instructions[i - 1];
                        if (root_opcode(prior->opcode) == "call") break;
                        if (starts_with(prior->opcode, "st.param") && prior->operands.size() >= 2 &&
                            parameter_name_from_operand(prior->operands[0]) == names[argument]) {
                            staged = prior;
                            break;
                        }
                    }
                    if (!staged) return true;
                    if (ptx_scalar_type(staged->opcode).bit_width != 64) continue;
                    const auto value = source_value(staged, staged->operands[1]);
                    if (!value) return true;
                    const auto address = value_address(value_address, *value);
                    if (!address) {
                        // Not a known depot address: a device or shared pointer, or
                        // an integer, cannot name this frame. A private one might.
                        if (value_types.contains(*value)) {
                            const auto& type = value_types.at(*value);
                            if (!type.is_pointer() || type.address_space == AddressSpace::kPrivate ||
                                type.address_space == AddressSpace::kNone)
                                return true;
                        }
                        continue;
                    }
                    if (!address->offsets || address->offsets->size() != 1) return true;
                    const std::int64_t start = address->base + *address->offsets->begin();
                    const auto extent = parameter_extent(*callee->second, argument);
                    if (!extent) return true;
                    if (cell < start + *extent && start < cell + 8) return true;
                }
                return false;
            };
            const auto cell_live_after = [&](const Instruction* from, std::int64_t cell) {
                if (!positions.contains(from)) return true;
                const auto [start_block, start_index] = positions.at(from);
                std::deque<std::pair<std::size_t, std::size_t>> work{{start_block, start_index + 1}};
                std::set<std::pair<std::size_t, std::size_t>> seen;
                while (!work.empty()) {
                    const auto [block, first] = work.front();
                    work.pop_front();
                    if (!seen.insert({block, first}).second) continue;
                    bool killed = false;
                    const auto& instructions = raw_blocks[block].instructions;
                    for (std::size_t i = first; i < instructions.size() && !killed; ++i) {
                        const auto* event = instructions[i];
                        const auto root = root_opcode(event->opcode);
                        if (root == "call" && call_may_read_cell(event, cell)) return true;
                        if (root == "ld" && event->operands.size() >= 2 &&
                            ptx_scalar_type(event->opcode).bit_width == 64 && may_be_private(event)) {
                            const auto read = starts_with(event->opcode, "ld.local") ? exact_cell(event, 1)
                                                                                     : std::nullopt;
                            if (!read) return true;
                            const auto bytes = static_cast<std::int64_t>(8 * memory_vector_width(event->opcode));
                            if (*read < cell + 8 && cell < *read + bytes) return true;
                        }
                        if (starts_with(event->opcode, "st.local") && event->predicate.empty() &&
                            memory_vector_width(event->opcode) == 1 &&
                            ptx_scalar_type(event->opcode).bit_width == 64 && exact_cell(event, 0) == cell)
                            killed = true;
                    }
                    if (!killed)
                        for (const auto successor : raw_blocks[block].successors) work.push_back({successor, 0});
                }
                return false;
            };
            // Once one private store in this function needs a runtime guard,
            // guard every private store whose address is not exact against every
            // pointer cell: the Metal pointer legalization re-proves pointer
            // fields with a weaker analysis than this one and would stop at
            // any of them.
            bool unbounded_stores_requested = false;
            bool unbounded_guards_needed = false;
            const auto request_unbounded_store_guards = [&] {
                if (unbounded_stores_requested) return;
                unbounded_stores_requested = true;
                const auto cells = pointer_depot_cells();
                auto& requests = unbounded_store_guard_requests;
                for (const auto& raw_block : raw_blocks) {
                    for (const auto* store : raw_block.instructions) {
                        if (!starts_with(store->opcode, "st.local") || !store->predicate.empty() ||
                            store->operands.size() < 2 || exact_store_cell(store))
                            continue;
                        for (const auto cell : cells) {
                            if (!cell_live_after(store, cell)) continue;
                            const PtxImportResult::PrivateStoreGuardRequest request{store->line, cell};
                            if (std::find(requests.begin(), requests.end(), request) == requests.end())
                                requests.push_back(request);
                        }
                    }
                }
            };
            // Bind a summary to the SSA value staged for this particular
            // call. A slot from another block, a predicated/partial write, or
            // a preceding call is not a complete argument-staging proof.
            const auto call_is_disjoint = [&](const Instruction* call, const LocalAddress& loaded,
                                               __int128 cell) {
                const auto* effects = effects_for(*call);
                if (!effects || !effects->complete || !positions.contains(call)) return false;
                if (effects->writes.empty()) return true;
                if (call->operands.size() != 2 && call->operands.size() != 3) return false;
                const auto names = grouped_names(call->operands.back());
                const auto [block, before] = positions.at(call);
                for (const auto& effect : effects->writes) {
                    if (effect.argument >= names.size() || !effect.bytes) return false;
                    const Instruction* staged = nullptr;
                    for (std::size_t i = before; i > 0; --i) {
                        const auto* prior = raw_blocks[block].instructions[i - 1];
                        if (root_opcode(prior->opcode) == "call") break;
                        if (!starts_with(prior->opcode, "st.param") || prior->operands.size() < 2 ||
                            parameter_name_from_operand(prior->operands[0]) != names[effect.argument]) continue;
                        if (!prior->predicate.empty() || memory_vector_width(prior->opcode) != 1 ||
                            ptx_scalar_type(prior->opcode) != Type::integer(64) ||
                            memory_operand_offset(prior->operands[0]) != 0) return false;
                        staged = prior;
                        break;
                    }
                    if (!staged) return false;
                    const auto actual = proven_address(staged, 1);
                    if (!actual || !actual->offsets) {
                        const auto value = source_value(staged, staged->operands[1]);
                        if (value && value_types.contains(*value)) {
                            const auto& type = value_types.at(*value);
                            if (type.is_pointer() && type.address_space != AddressSpace::kNone &&
                                type.address_space != AddressSpace::kPrivate) continue;
                        }
                        return false;
                    }
                    if (actual->depot != loaded.depot) continue;
                    for (const auto offset : *actual->offsets) {
                        const __int128 start = static_cast<__int128>(actual->base) + offset + effect.offset;
                        if (start < cell + 8 && cell < start + effect.bytes) return false;
                    }
                }
                return true;
            };
            detail::ScalarRanges scalar_ranges(raw_blocks, incoming, outgoing,
                block_arguments, instruction_results, value_types);
            std::unordered_map<std::string, std::uint64_t> depot_sizes;
            for (const auto& [name, depot] : local_depots) depot_sizes[name] = depot.byte_size;
            detail::PointerRanges pointer_ranges(raw_blocks, incoming, outgoing,
                block_arguments, instruction_results,
                [&](ValueId value, const Instruction*) -> std::optional<detail::ExactLocalAddress> {
                    const auto address = value_address(value_address, value);
                    if (!address || !address->offsets || address->offsets->size() != 1 ||
                        !depot_sizes.contains(address->depot)) return std::nullopt;
                    const __int128 offset = static_cast<__int128>(address->base) + *address->offsets->begin();
                    if (offset < 0 || offset > INT64_MAX || offset > depot_sizes.at(address->depot))
                        return std::nullopt;
                    return detail::ExactLocalAddress{address->depot, static_cast<std::int64_t>(offset),
                        depot_sizes.at(address->depot)};
                }, [&](ValueId value, const Instruction* at) { return scalar_ranges.get(value, at); });
            detail::LocalMemoryRanges memory_ranges(raw_blocks, depot_sizes, preserves_caller_memory);
            std::unordered_map<const Instruction*, detail::LocalMemoryRangeProof> prefix_proofs;
            const auto prefix_disjoint_store = [&](const Instruction* load, const Instruction* store,
                                                    const LocalAddress& loaded, __int128 cell) {
                if (!prefix_proofs.contains(load)) prefix_proofs.emplace(load, memory_ranges.prove_before(load));
                const auto& proof = prefix_proofs.at(load);
                if (!proof.complete || !proof.stores.contains(store)) return false;
                const auto& range = proof.stores.at(store);
                if (range.depot != loaded.depot) return true;
                const auto bytes = static_cast<__int128>(ptx_scalar_type(store->opcode).bit_width / 8) *
                    memory_vector_width(store->opcode);
                return bytes > 0 && (static_cast<__int128>(range.lower) >= cell + 8 ||
                    static_cast<__int128>(range.upper) + bytes <= cell);
            };
            const auto disjoint_store = [&](const Instruction* event, const LocalAddress& loaded,
                                            __int128 cell) {
                const auto value = source_value(event, event->operands[0]);
                const auto bytes = std::uint64_t(ptx_scalar_type(event->opcode).bit_width / 8) *
                    memory_vector_width(event->opcode);
                return value && pointer_ranges.disjoint(*value, event,
                    memory_operand_offset(event->operands[0]), bytes, loaded.depot, cell, scalar_ranges);
            };
            for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
                for (std::size_t index = 0; index < raw_blocks[b].instructions.size(); ++index) {
                    const auto* load = raw_blocks[b].instructions[index];
                    const auto* origin = instruction_origins.contains(load) ? instruction_origins.at(load) : load;
                    const auto candidate = candidates.find(origin);
                    if (candidate == candidates.end()) continue;
                    if (load->opcode != origin->opcode || load->operands != origin->operands)
                        continue; // Rewritten instructions do not inherit the candidate.
                    const auto address = proven_address(load, 1);
                    if (!address || !address->offsets)
                        return fail(load, "unsupported local pointer memory proof: unresolved load address");
                    for (const auto& [lane, candidate_type] : candidate->second) {
                        if (lane >= memory_vector_width(load->opcode) ||
                            ptx_scalar_type(load->opcode).bit_width != 64)
                            return fail(load, "invalid local pointer memory proof lane");
                        Type proven_type = refined.contains(origin) && refined.at(origin).contains(lane)
                            ? refined.at(origin).at(lane) : candidate_type;
                        bool lane_deferred = false;
                        for (const auto offset : *address->offsets) {
                            const __int128 cell = static_cast<__int128>(address->base) + offset +
                                memory_operand_offset(load->operands[1]) + static_cast<__int128>(lane) * 8;
                            // The widened offset set can name cells outside
                            // the depot (a cursor's final value plus a
                            // positive displacement). No execution loads
                            // there, so there is no reaching store to find.
                            if (const auto extent = depot_sizes.find(address->depot);
                                extent != depot_sizes.end() &&
                                (cell < 0 || cell + 8 > static_cast<__int128>(extent->second)))
                                continue;
                            bool defer_tainted = false;
                            bool abandon_walk = false;
                            std::deque<std::pair<std::size_t, std::size_t>> pending{{b, index}};
                            // The initial block prefix and a full backedge visit
                            // are distinct states. All other full blocks need
                            // only one visit for this fixed memory cell.
                            std::set<std::pair<std::size_t, std::size_t>> visited;
                            bool found_store = false;
                            while (!pending.empty()) {
                                const auto [block, before] = pending.front();
                                pending.pop_front();
                                if (!visited.emplace(block, before).second) continue;
                                bool defined = false;
                                for (std::size_t i = before; i > 0; --i) {
                                    const auto* event = raw_blocks[block].instructions[i - 1];
                                    const auto root = root_opcode(event->opcode);
                                    if (root == "call") {
                                        if (call_is_disjoint(event, *address, cell)) continue;
                                        if (defer_tainted) { abandon_walk = true; break; }
                                        return fail(load, "unsupported local pointer memory proof: intervening call at line " +
                                            std::to_string(event->line) + " (" + direct_call_target(*event).value_or("indirect") +
                                            ") may modify the cell; " +
                                            (effects_for(*event) && !effects_for(*event)->complete
                                                ? effects_for(*event)->reason : "actual write argument is unresolved or overlapping"));
                                    }
                                    if (root != "st" || event->operands.size() < 2 || starts_with(event->opcode, "st.param")) continue;
                                    const auto written = proven_address(event, 0);
                                    if (!written || !written->offsets) {
                                        if (disjoint_store(event, *address, cell)) continue;
                                        if (prefix_disjoint_store(load, event, *address, cell)) continue;
                                    }
                                    if (!written) {
                                        const auto type = store_address_types.at(event);
                                        if (event->opcode.find(".global") != std::string::npos ||
                                            event->opcode.find(".shared") != std::string::npos ||
                                            event->opcode.find(".const") != std::string::npos ||
                                            (type.is_pointer() && type.address_space != AddressSpace::kNone &&
                                             type.address_space != AddressSpace::kPrivate)) continue;
                                        // A store through a pointer from an
                                        // as-yet-unproven candidate load may
                                        // become classifiable once that load
                                        // is proven; defer this load instead
                                        // of refusing it outright.
                                        const auto origin = store_origin(event);
                                        if (origin == StoreOrigin::kNonLocal) continue;
                                        if (origin == StoreOrigin::kDefer) {
                                            defer_tainted = true;
                                            continue;
                                        }
                                        const auto& prefix = prefix_proofs.at(load);
                                        return fail(load, "unsupported local pointer memory proof: unresolved potentially overlapping store at line " +
                                            std::to_string(event->line) + " (" + event->operands[0] + "); prefix " +
                                            (prefix.complete ? "has no address bound" : prefix.reason) +
                                            (scalar_ranges.budget_exhausted() ? "; scalar range budget exhausted" : ""));
                                    }
                                    if (written->depot != address->depot) continue;
                                    if (!written->offsets && starts_with(event->opcode, "st.local")) {
                                        // An unbounded private store (a loop whose trip
                                        // count is a runtime value) cannot be proved clear
                                        // of this pointer cell. Instead a runtime guard
                                        // traps before any execution in which it would
                                        // touch the cell; behind that guard it is disjoint.
                                        const auto guarded = guarded_stores.find(event->line);
                                        if (guarded != guarded_stores.end() &&
                                            guarded->second.keeps_clear(static_cast<std::int64_t>(cell)))
                                            continue;
                                        const PtxImportResult::PrivateStoreGuardRequest request{
                                            event->line, static_cast<std::int64_t>(cell)};
                                        auto& requests = result.private_store_guard_requests;
                                        if (std::find(requests.begin(), requests.end(), request) == requests.end())
                                            requests.push_back(request);
                                        unbounded_guards_needed = true;
                                        continue;
                                    }
                                    if (!written->offsets) {
                                        if (defer_tainted) { abandon_walk = true; break; }
                                        return fail(load, "unsupported local pointer memory proof: unresolved store offset at line " +
                                            std::to_string(event->line) + " (" + event->operands[0] +
                                            ", base " + std::to_string(written->base) + ") for loaded cell " +
                                            std::to_string(static_cast<std::int64_t>(cell)) +
                                            (scalar_ranges.budget_exhausted() ? "; scalar range budget exhausted" : ""));
                                    }
                                    const std::size_t lanes = memory_vector_width(event->opcode);
                                    const std::int64_t bytes = ptx_scalar_type(event->opcode).bit_width / 8;
                                    bool overlaps = false;
                                    for (const auto written_offset : *written->offsets) {
                                        for (std::size_t written_lane = 0; written_lane < lanes; ++written_lane) {
                                            const __int128 start = static_cast<__int128>(written->base) + written_offset +
                                                memory_operand_offset(event->operands[0]) + static_cast<__int128>(written_lane) * bytes;
                                            if (start >= cell + 8 || cell >= start + bytes) continue;
                                            overlaps = true;
                                            if (start != cell || bytes != 8) {
                                                if (defer_tainted) { abandon_walk = true; break; }
                                                return fail(load, "unsupported local pointer memory proof: partial overlapping store");
                                            }
                                            const auto& types = stored_types.at(event);
                                            if (written_lane >= types.size() || !types[written_lane].is_pointer() ||
                                                types[written_lane].address_space == AddressSpace::kNone) {
                                                if (defer_tainted) { abandon_walk = true; break; }
                                                return fail(load, "unsupported local pointer memory proof: reaching store has no concrete pointer type");
                                            }
                                            if (proven_type.address_space == AddressSpace::kNone)
                                                proven_type = types[written_lane];
                                            else if (types[written_lane].address_space != proven_type.address_space) {
                                                if (defer_tainted) { abandon_walk = true; break; }
                                                return fail(load, "conflicting local pointer memory proof: reaching store at line " +
                                                    std::to_string(event->line) + " has type " + types[written_lane].str() +
                                                    ", candidate " + proven_type.str());
                                            }
                                        }
                                    }
                                    if (overlaps && written->offsets->size() == 1 && event->predicate.empty()) {
                                        defined = true;
                                        found_store = true;
                                        break;
                                    }
                                    // A conditional/multi-address write can
                                    // leave the old cell unchanged. Its values
                                    // must agree, and prior initialization must
                                    // independently be proved on every path.
                                }
                                if (abandon_walk) break;
                                if (defined) continue;
                                if (raw_blocks[block].predecessors.empty()) {
                                    if (defer_tainted) { abandon_walk = true; break; }
                                    return fail(load, "unsupported local pointer memory proof: an incoming path has no initializing store");
                                }
                                for (const auto predecessor : raw_blocks[block].predecessors)
                                    pending.emplace_back(predecessor, raw_blocks[predecessor].instructions.size());
                            }
                            if (defer_tainted && !proof_provisional) {
                                lane_deferred = true;
                                break;
                            }
                            if (!found_store)
                                return fail(load, "unsupported local pointer memory proof: uninitialized memory cycle");
                        }
                        if (lane_deferred) {
                            deferred_proof_pending = true;
                            deferred_proof_reason =
                                "store through an as-yet-unproven local pointer load";
                            continue;
                        }
                        refined[origin][lane] = proven_type;
                    }
                }
            }
            // At the end of the round, when this round's pointer types are
            // known, so liveness can rule out loads through proven pointers.
            if (unbounded_guards_needed) request_unbounded_store_guards();
            return true;
        };

        // A CUDA kernel pointer parameter is a launch-time device pointer, but
        // an ordinary device function receives a CUDA generic pointer. Clang
        // 21-23 commonly drops `.ptr` entirely from the latter's PTX signature,
        // so the dataflow recovery above can prove pointer-ness but cannot pick
        // a concrete address space. Leave helpers generic and let the typed
        // interprocedural solver specialize them from direct call sites (for
        // example, a shared-memory argument passed through `cvta.shared`).
        if (!is_kernel) {
            for (const auto& parameter : entry->params) {
                Type& type = parameter_types[parameter.name];
                if (type.is_pointer()) type.address_space = AddressSpace::kNone;
            }
        }

        for (const auto& [instruction, lanes] : pointer_evidence.pointer_loads)
            for (const auto& [lane, space] : lanes)
                pointer_load_types[instruction][lane] = Type::pointer(Type::integer(8), space);
        // Memory-cell proofs consume solved definitions, never the last type
        // assigned to a register name. Each round can add only a proven load;
        // dependent SSA contracts are then solved afresh from those facts.
        // A kernel's captured fields are raw 64-bit words: an `ld.param` of an
        // aggregate field has no type beyond its uses, which is why the
        // pre-SSA recovery types a uniquely defined field by its cvta. When
        // clang instead merges a field reload with an already-proven pointer
        // (`mov %rd974, %rd37` on one edge, `ld.param.b64 %rd974, [p+1656]` on
        // the other) the field is that same kind of pointer. Only direct,
        // unpredicated aggregate-field loads qualify; any other scalar still
        // refuses the join.
        const auto parameter_field_join_proofs = [&]() {
            PointerLoadTypes proofs;
            if (!is_kernel) return proofs;
            std::unordered_map<ValueId, std::pair<const Instruction*, std::size_t>> producers;
            for (const auto& [instruction, values] : instruction_results)
                for (std::size_t lane = 0; lane < values.size(); ++lane)
                    producers.emplace(values[lane], std::pair{instruction, lane});
            for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
                for (const auto& [name, result] : block_arguments[b]) {
                    std::optional<Type> pointer;
                    std::vector<std::pair<const Instruction*, std::size_t>> fields;
                    bool other_scalar = false;
                    for (const auto predecessor : raw_blocks[b].predecessors) {
                        const auto edge = outgoing[predecessor].find(name);
                        if (edge == outgoing[predecessor].end()) { other_scalar = true; break; }
                        const auto value = edge->second;
                        const auto type = value_types.find(value);
                        if (type == value_types.end()) { other_scalar = true; break; }
                        if (type->second.is_pointer()) {
                            if (!pointer) pointer = type->second;
                            continue;
                        }
                        if (integer_zero_values.contains(value)) continue;
                        const auto producer = producers.find(value);
                        const Instruction* load = producer == producers.end() ? nullptr : producer->second.first;
                        if (load == nullptr || !load->predicate.empty() || type->second != Type::integer(64) ||
                            !starts_with(load->opcode, "ld.param.") || load->operands.size() != 2 ||
                            ptx_scalar_type(load->opcode).bit_width != 64) {
                            other_scalar = true;
                            break;
                        }
                        const auto parameter = parameter_types.find(parameter_name_from_operand(load->operands[1]));
                        if (parameter == parameter_types.end() || parameter->second.kind != TypeKind::kAggregate) {
                            other_scalar = true;
                            break;
                        }
                        fields.emplace_back(load, producer->second.second);
                    }
                    if (other_scalar || !pointer || fields.empty() ||
                        pointer->address_space == AddressSpace::kNone) continue;
                    for (const auto& [load, lane] : fields)
                        proofs[proof_key(load)][lane] = Type::pointer(Type::integer(8), pointer->address_space);
                }
            }
            return proofs;
        };
        const auto external_types = value_types;
        PointerLoadTypes local_load_proofs;
        for (;;) {
            value_types = external_types;
            definition_types.clear();
            integer_zero_values.clear();
            aggregate_parameter_addresses.clear();
            if (!solve_value_types(false)) return false;
            bool added = false;
            for (const auto& [instruction, lanes] : local_pointer_load_types()) {
                const auto* key = proof_key(instruction);
                for (const auto& [lane, type] : lanes) {
                    local_load_proofs[key][lane] = type;
                    const auto [it, inserted] = pointer_load_types[key].emplace(lane, type);
                    added |= inserted;
                    if (!inserted && it->second != type) {
                        if (it->second.is_pointer() && type.is_pointer() &&
                            it->second.elements == type.elements &&
                            it->second.address_space == AddressSpace::kNone) {
                            // Generic use proves only this lane's pointer-ness.
                            it->second = type;
                            added = true;
                        } else {
                            return fail(instruction, "conflicting proven pointer load types");
                        }
                    }
                }
            }
            for (const auto& [instruction, lanes] : parameter_field_join_proofs())
                for (const auto& [lane, type] : lanes)
                    added |= pointer_load_types[instruction].emplace(lane, type).second;
            if (!added) {
                const auto rebuild_type_inputs = [&]() {
                    return rebuild_ssa() && resolve_types();
                };
                if (!normalized_address_alignment && external_types.empty() &&
                    !raw_blocks.empty() && raw_blocks.front().id != kInvalidBlock) {
                    normalized_address_alignment = true;
                    const auto aligned = detail::legalize_aligned_local_address_ors(
                        raw_blocks, incoming, outgoing, block_arguments, instruction_results,
                        value_types, local_depots, normalized_instructions, &instruction_origins);
                    if (aligned.budget_exhausted)
                        return fail(nullptr, "PTX local-address alignment proof budget exhausted");
                    if (aligned.rewritten) {
                        address_alignment_applied = true;
                        return rebuild_type_inputs();
                    }
                }
                // The provisional graph can contain integer-minus-address
                // intermediates whose common roots cancel later. Recover
                // their integer residuals before assigning final SSA types;
                // their current pointer contracts are deliberately discarded.
                // Inline PTX has external SSA bindings and emits its original
                // instruction block; this CFG normalization applies only to
                // complete functions whose graph will be materialized here.
                if (!normalized_address_cancellation && external_types.empty() &&
                    !raw_blocks.empty() && raw_blocks.front().id != kInvalidBlock) {
                    normalized_address_cancellation = true;
                    if (detail::cancel_same_base_addresses(raw_blocks, incoming, outgoing,
                            block_arguments, instruction_results, value_types,
                            parameter_types, pointer_symbols,
                            [&](const std::string& name) { return register_contract(name).has_value(); },
                            normalized_instructions,
                            &instruction_origins)) {
                        address_cancellation_applied = true;
                        return rebuild_type_inputs();
                    }
                }
                value_types = external_types;
                definition_types.clear();
                integer_zero_values.clear();
                aggregate_parameter_addresses.clear();
                const bool has_vector_load = std::any_of(raw_blocks.begin(), raw_blocks.end(),
                    [](const RawBlock& block) {
                        return std::any_of(block.instructions.begin(), block.instructions.end(),
                            [](const Instruction* instruction) {
                                return root_opcode(instruction->opcode) == "ld" &&
                                    !starts_with(instruction->opcode, "ld.param") &&
                                    memory_vector_width(instruction->opcode) > 1;
                            });
                    });
                const bool needs_address_demands = address_cancellation_applied ||
                    address_alignment_applied || has_vector_load || invalidated_local_cell_hints;
                detail::AddressDemandResult demand;
                // After invalidation, recover demanded loads before requiring
                // their joins to have final pointer types. Provisional solves
                // cannot use concrete-pointer traversal cutoffs.
                if (!solve_value_types(!invalidated_local_cell_hints,
                                       needs_address_demands ? &demand : nullptr)) return false;
                const PrivateReloads reloads = indexed_threadgroup_reloads();
                if (reloads.only_threadgroup) {
                    // The table's contents settle these without a store proof,
                    // which a runtime index would defeat.
                    std::erase_if(local_load_proofs, [&](const auto& proof) {
                        const bool shared = proof.second.size() == 1 && proof.second.contains(0) &&
                            proof.second.at(0).is_pointer() &&
                            proof.second.at(0).address_space == AddressSpace::kThreadgroup;
                        if (shared) uniform_reloads.insert(proof.first);
                        return shared;
                    });
                }
                if (needs_address_demands) {
                    // Address demand does not establish pointer provenance.
                    // Only demanded joins expand; scalar live-in values need
                    // no predecessor cross-product or environment copies.
                    // Independently pointer-typed helper loads still require
                    // the same reaching-store proof, even without a direct
                    // memory-address consumer in this function.
                    for (const auto& candidate : demand.loads) {
                        const auto* instruction = candidate.instruction;
                        const auto& values = instruction_results.at(instruction);
                        const bool normalized = address_cancellation_applied || address_alignment_applied ||
                            invalidated_local_cell_hints;
                        if (values.empty() || (!normalized && memory_vector_width(instruction->opcode) == 1))
                            continue;
                        if (uniform_reloads.contains(proof_key(instruction))) continue;
                        const bool private_symbol = local_depots.contains(
                            parameter_name_from_operand(instruction->operands[1]));
                        const bool private_value = candidate.address && value_types.contains(*candidate.address) &&
                            value_types.at(*candidate.address).is_pointer() &&
                            value_types.at(*candidate.address).address_space == AddressSpace::kPrivate;
                        if (!private_symbol && !private_value) continue;
                        // Whatever the index, such a table yields one address space.
                        if (reloads.only_threadgroup && values.size() == 1 &&
                            ptx_scalar_type(instruction->opcode) == Type::integer(64) &&
                            (demand.values.contains(values[0]) || value_types.at(values[0]).is_pointer())) {
                            const Type shared = Type::pointer(Type::integer(8), AddressSpace::kThreadgroup);
                            auto& known = pointer_load_types[proof_key(instruction)][0];
                            added |= known != shared;
                            known = shared;
                            uniform_reloads.insert(proof_key(instruction));
                            continue;
                        }
                        for (std::size_t lane = 0; lane < values.size(); ++lane) {
                            const auto type = value_types.at(values[lane]);
                            if (demand.values.contains(values[lane]) &&
                                ptx_scalar_type(instruction->opcode) != Type::integer(64))
                                return fail(instruction, "unsupported local pointer memory proof: vector lane does not contain a full 64-bit pointer");
                            if (!type.is_pointer() &&
                                !(ptx_scalar_type(instruction->opcode) == Type::integer(64) &&
                                  demand.values.contains(values[lane]))) continue;
                            local_load_proofs[proof_key(instruction)][lane] = type.is_pointer() ? type
                                : Type::pointer(Type::integer(8), AddressSpace::kNone);
                        }
                    }
                }
                // An address computed as `table[i] + offset` demands neither
                // operand by itself, so a shared-memory pointer kept in a local
                // table would stay an integer and be dereferenced as device
                // memory. Type such reloads here, from the table's contents or
                // from the reaching-store proof.
                for (const Instruction* load : reloads.loads) {
                    const Instruction* key = proof_key(load);
                    if (local_load_proofs.contains(key) || pointer_load_types.contains(key)) continue;
                    if (reloads.only_threadgroup) {
                        pointer_load_types[key][0] =
                            Type::pointer(Type::integer(8), AddressSpace::kThreadgroup);
                        uniform_reloads.insert(key);
                        added = true;
                        continue;
                    }
                    // A failed attempt publishes nothing.
                    const auto saved_guards = unbounded_store_guard_requests;
                    const std::string saved_error = result.error;
                    decltype(local_load_proofs) attempt = local_load_proofs;
                    attempt[key][0] = Type::pointer(Type::integer(8), AddressSpace::kNone);
                    PointerLoadTypes proven;
                    const bool valid = validate_local_load_proofs(attempt, proven);
                    const auto found = proven.find(key);
                    if (valid && !deferred_proof_pending && found != proven.end() &&
                        found->second.contains(0) && found->second.at(0).is_pointer() &&
                        found->second.at(0).address_space != AddressSpace::kNone)
                        local_load_proofs[key][0] = attempt[key][0];
                    unbounded_store_guard_requests = saved_guards;
                    result.error = saved_error;
                    deferred_proof_pending = false;
                    deferred_proof_reason.clear();
                    deferred_sibling_loads.clear();
                }
                if (added) continue;
                // A generic use proves pointer-ness only. Every reaching
                // initializing/overlapping store must agree before that fact
                // can be refined to a concrete address space. Publish nothing
                // until all candidate paths have passed validation.
                PointerLoadTypes refined;
                if (!validate_local_load_proofs(local_load_proofs, refined)) return false;
                for (const auto& [key, lanes] : refined) {
                    for (const auto& [lane, type] : lanes) {
                        auto& known = pointer_load_types[key];
                        const auto found = known.find(lane);
                        if (found == known.end() || found->second.address_space == AddressSpace::kNone) {
                            if (found == known.end() || found->second != type) {
                                known[lane] = type;
                                added = true;
                            }
                        } else if (found->second != type) {
                            return fail(key, "conflicting validated pointer load types");
                        }
                    }
                }
                if (added) continue;
                // Loads deferred on an unproven sibling load get another
                // round only when this round published a new proven type;
                // without progress the dependency cannot resolve.
                if (deferred_proof_pending) {
                    // Register the sibling loads the deferred stores write
                    // through as candidates, then retry: proving one may
                    // classify the stores blocking the others.
                    bool added_sibling = false;
                    for (const Instruction* sibling : deferred_sibling_loads) {
                        if (local_load_proofs.contains(sibling)) continue;
                        for (std::size_t lane = 0; lane < memory_vector_width(sibling->opcode); ++lane) {
                            local_load_proofs[sibling][lane] =
                                Type::pointer(Type::integer(8), AddressSpace::kNone);
                            added_sibling = true;
                        }
                    }
                    if (added_sibling) continue;
                    // Mutual dependence with no sequential order (an
                    // unrolled cursor loop whose stores write through other
                    // table loads) gets one provisional round: stores
                    // through unproven loads are treated as non-local while
                    // every candidate is proven, and the assumption is
                    // discharged only if every load relied on refined to a
                    // concrete non-private pointer. A private or generic
                    // result keeps the refusal.
                    const std::string deferred_reason = deferred_proof_reason;
                    proof_provisional = true;
                    provisional_dependencies.clear();
                    PointerLoadTypes provisional_refined;
                    const bool provisional_ok =
                        validate_local_load_proofs(local_load_proofs, provisional_refined);
                    proof_provisional = false;
                    bool discharged = provisional_ok && !provisional_dependencies.empty();
                    if (discharged) {
                        for (const Instruction* dependency : provisional_dependencies) {
                            const auto found = provisional_refined.find(dependency);
                            if (found == provisional_refined.end()) {
                                discharged = false;
                                break;
                            }
                            for (const auto& [lane, type] : found->second) {
                                if (!type.is_pointer() ||
                                    type.address_space == AddressSpace::kNone ||
                                    type.address_space == AddressSpace::kPrivate) {
                                    discharged = false;
                                    break;
                                }
                            }
                            if (!discharged) break;
                        }
                    }
                    if (discharged) {
                        for (const auto& [key, lanes] : provisional_refined) {
                            for (const auto& [lane, type] : lanes) {
                                auto& known = pointer_load_types[key];
                                const auto found = known.find(lane);
                                if (found == known.end() ||
                                    found->second.address_space == AddressSpace::kNone) {
                                    if (found == known.end() || found->second != type) {
                                        known[lane] = type;
                                        added = true;
                                    }
                                } else if (found->second != type) {
                                    return fail(key, "conflicting validated pointer load types");
                                }
                            }
                        }
                        result.error.clear();
                        if (added) continue;
                    }
                    return fail(nullptr, "unsupported local pointer memory proof: " +
                                             deferred_reason);
                }
                if (const auto last = indexed_threadgroup_reloads();
                    !last.loads.empty() || (!last.only_threadgroup && !uniform_reloads.empty()))
                    return fail(last.loads.empty() ? *uniform_reloads.begin() : last.loads.front(),
                                "unsupported local pointer memory proof: a pointer reloaded from "
                                "private storage may address shared or device memory");
                if (invalidated_local_cell_hints && !solve_value_types(true)) return false;
                break;
            }
        }
        return true;
    }

    bool rebuild_ssa() {
        instruction_results.clear();
        definition_types.clear();
        value_types.clear();
        pointer_load_types.clear();
        integer_zero_values.clear();
        aggregate_parameter_addresses.clear();
        implicit_values.clear();
        incoming.clear();
        outgoing.clear();
        block_arguments.clear();
        for (auto& block : raw_blocks) {
            block.last_definitions.clear();
            block.uses_before_definition.clear();
        }
        allocate_values();
        return construct_ssa();
    }

    bool simplify_local_zero_guards() {
        const auto proof = detail::prove_local_zero_loads(raw_blocks, incoming, outgoing,
            block_arguments, instruction_results, local_depots, *entry, result.module);
        if (proof.loads.empty()) return true;
        if (!detail::simplify_local_zero_guards(raw_blocks, builder, normalized_instructions,
                *entry, &instruction_origins, proof.loads)) return true;
        local_zero_guards_applied = true;
        // Rebuild both SSA and later pointer demand from surviving instructions.
        // The original sentinel loads/stores remain integer operations.
        return rebuild_ssa();
    }

    void allocate_values() {
        for (const auto& block : raw_blocks)
            for (const auto* instruction : block.instructions)
                if (const auto slot = defined_return_slot(*instruction)) call_return_slot_names.insert(*slot);
        // The `// implicit-def:` scan runs over the whole module, so it also
        // returns registers belonging to other entries. A register this entry
        // does not declare cannot be one of its values; adopting it anyway
        // failed the import with "no declaration contract" for a name that was
        // never in this kernel.
        for (const std::string& name : implicit_definitions) {
            if (!register_contract(name)) continue;
            const ValueId value = builder.next_value();
            implicit_values[name] = value;
        }
        for (RawBlock& block : raw_blocks) {
            std::unordered_set<std::string> locally_defined;
            for (const Instruction* instruction : block.instructions) {
                for (const std::string& source : ssa_sources(*instruction)) {
                    if (!locally_defined.contains(source)) {
                        block.uses_before_definition.insert(source);
                    }
                }
                std::vector<ValueId> values;
                for (const std::string& destination : ssa_destinations(*instruction)) {
                    const ValueId value = builder.next_value();
                    values.push_back(value);
                    locally_defined.insert(destination);
                    block.last_definitions[destination] = value;

                }
                instruction_results[instruction] = std::move(values);
            }
        }
    }

    bool construct_ssa() {
        incoming.resize(raw_blocks.size());
        outgoing.resize(raw_blocks.size());
        block_arguments.resize(raw_blocks.size());

        // Determine which registers must enter each block before assigning SSA
        // values.  In particular, loop backedges cannot be discovered reliably
        // by growing incoming maps from an initially empty fixed point: a
        // speculative block argument can be created before a dominating value
        // reaches every predecessor and then remain behind as an invalid phi.
        // Liveness runs on one bit per register. Only a register some block uses
        // before defining can be live at a block entry. Numbering them in name
        // order keeps the order in which block arguments get their values.
        std::set<std::string> names;
        for (const RawBlock& block : raw_blocks) {
            names.insert(block.uses_before_definition.begin(), block.uses_before_definition.end());
        }
        const std::vector<std::string> registers(names.begin(), names.end());
        std::unordered_map<std::string, std::size_t> register_indices;
        for (std::size_t i = 0; i < registers.size(); ++i) register_indices[registers[i]] = i;
        using Row = std::vector<std::uint64_t>;
        const Row empty_row((registers.size() + 63) / 64, 0);
        std::vector<Row> used(raw_blocks.size(), empty_row);
        std::vector<Row> defined(raw_blocks.size(), empty_row);
        for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
            for (const std::string& name : raw_blocks[b].uses_before_definition) {
                const std::size_t i = register_indices.at(name);
                used[b][i / 64] |= std::uint64_t{1} << (i % 64);
            }
            for (const auto& [name, value] : raw_blocks[b].last_definitions) {
                (void)value;
                const auto found = register_indices.find(name);
                if (found == register_indices.end()) continue;
                defined[b][found->second / 64] |= std::uint64_t{1} << (found->second % 64);
            }
        }
        std::vector<Row> live_rows = used;
        bool liveness_changed = true;
        while (liveness_changed) {
            liveness_changed = false;
            for (std::size_t b = raw_blocks.size(); b-- > 0;) {
                for (const std::size_t successor : raw_blocks[b].successors) {
                    for (std::size_t w = 0; w < empty_row.size(); ++w) {
                        const std::uint64_t added =
                            live_rows[successor][w] & ~defined[b][w] & ~live_rows[b][w];
                        if (added == 0) continue;
                        live_rows[b][w] |= added;
                        liveness_changed = true;
                    }
                }
            }
        }
        std::vector<std::vector<std::string>> live_in(raw_blocks.size());
        for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
            for (std::size_t i = 0; i < registers.size(); ++i) {
                if ((live_rows[b][i / 64] >> (i % 64)) & 1) live_in[b].push_back(registers[i]);
            }
        }

        // A live value entering a join needs a block argument.  Preallocating
        // these arguments also breaks loop-header cycles: the backedge can
        // immediately refer to the header argument while the preheader carries
        // the dominating definition.  Redundant arguments where all incoming
        // values happen to match are folded after checking every incoming edge.
        for (std::size_t block_index = 0; block_index < raw_blocks.size(); ++block_index) {
            if (raw_blocks[block_index].predecessors.size() < 2) continue;
            for (const std::string& name : live_in[block_index]) {
                const ValueId argument = builder.next_value();
                block_arguments[block_index][name] = argument;
            }
        }

        bool changed = true;
        const std::size_t iteration_limit = std::max<std::size_t>(1, raw_blocks.size() + 1);
        for (std::size_t iteration = 0; iteration < iteration_limit && changed; ++iteration) {
            changed = false;
            for (std::size_t block_index = 0; block_index < raw_blocks.size(); ++block_index) {
                const RawBlock& block = raw_blocks[block_index];
                std::unordered_map<std::string, ValueId> next_in;
                if (block_index == 0) {
                    next_in = implicit_values;
                } else if (block.predecessors.size() >= 2) {
                    for (const auto& [name, argument] : block_arguments[block_index]) {
                        next_in[name] = argument;
                    }
                } else if (block.predecessors.size() == 1) {
                    const auto& predecessor_out = outgoing[block.predecessors.front()];
                    for (const std::string& name : live_in[block_index]) {
                        const auto value = predecessor_out.find(name);
                        if (value != predecessor_out.end()) {
                            next_in[name] = value->second;
                        }
                    }
                }

                std::unordered_map<std::string, ValueId> next_out = next_in;
                for (const auto& [name, value] : block.last_definitions) {
                    next_out[name] = value;
                }
                if (next_in != incoming[block_index] || next_out != outgoing[block_index]) {
                    incoming[block_index] = std::move(next_in);
                    outgoing[block_index] = std::move(next_out);
                    changed = true;
                }
            }
        }

        for (std::size_t block_index = 0; block_index < raw_blocks.size(); ++block_index) {
            for (const auto& [name, value] : block_arguments[block_index]) {
                for (std::size_t predecessor : raw_blocks[block_index].predecessors) {
                    if (!outgoing[predecessor].contains(name)) {
                        return fail(nullptr, "PTX register '" + name +
                                                 "' is undefined on an incoming edge to block '" +
                                                 raw_blocks[block_index].name + "'");
                    }
                }
                (void)value;
            }
            for (const std::string& name : raw_blocks[block_index].uses_before_definition) {
                if (!incoming[block_index].contains(name)) {
                    return fail(nullptr, "PTX register '" + name + "' is used before definition in block '" +
                                             raw_blocks[block_index].name + "'");
                }
            }
        }
        return true;
    }

    void fold_trivial_block_arguments() {
        std::unordered_map<ValueId, ValueId> aliases;
        const auto resolve = [&](ValueId value) {
            ValueId root = value;
            while (aliases.contains(root)) root = aliases.at(root);
            while (aliases.contains(value)) {
                const ValueId next = aliases.at(value);
                aliases[value] = root;
                value = next;
            }
            return root;
        };
        // An argument with one distinct incoming value (ignoring itself) is
        // that value, even on a loop backedge. Never fold differing definitions
        // or types, and never use folding to make an undefined edge valid.
        bool changed = true;
        while (changed) {
            changed = false;
            for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
                for (const auto& [name, argument] : block_arguments[b]) {
                    if (aliases.contains(argument)) continue;
                    std::optional<ValueId> replacement;
                    bool same = true;
                    for (const auto predecessor : raw_blocks[b].predecessors) {
                        const ValueId value = resolve(outgoing[predecessor].at(name));
                        if (value == argument) continue;
                        if (value_types.at(value) != value_types.at(argument) ||
                            (replacement && *replacement != value)) {
                            same = false;
                            break;
                        }
                        replacement = value;
                    }
                    if (same && replacement) {
                        aliases[argument] = *replacement;
                        changed = true;
                    }
                }
            }
        }
        for (std::size_t b = 0; b < raw_blocks.size(); ++b) {
            std::erase_if(block_arguments[b], [&](const auto& entry) {
                return aliases.contains(entry.second);
            });
            for (auto& [name, value] : incoming[b]) value = resolve(value);
            for (auto& [name, value] : outgoing[b]) value = resolve(value);
        }
    }

    Operand operand_for(std::string_view token,
                        const std::unordered_map<std::string, ValueId>& environment,
                        const Type& fallback_type) {
        const std::string register_name = first_register(token);
        if (!register_name.empty()) {
            const auto value = environment.find(register_name);
            if (value != environment.end()) {
                return Operand::value_ref(value->second, value_types[value->second]);
            }
        }
        const std::string symbol = parameter_name_from_operand(token);
        if (const auto global = module_global_values.find(symbol);
            global != module_global_values.end()) {
            return global->second;
        }
        // A kernel symbol used as a value is a device-launch token, never a
        // dereferenceable address: registration resolves records by the
        // stable name token, so materialize that constant directly.
        // One defined in another translation unit is found by the same token.
        if (launchable_kernel_names.contains(symbol) || external_kernel_names.contains(symbol) ||
            device_functions.contains(symbol)) {
            return Operand::immediate(
                std::to_string(device_kernel_token(symbol)), Type::integer(64));
        }
        if (module_initialized_symbols.contains(symbol)) {
            return Operand::symbol(
                symbol,
                Type::pointer(Type::integer(8), AddressSpace::kConstant));
        }
        if (threadgroup_symbols.contains(symbol)) {
            return Operand::symbol(
                symbol, Type::pointer(Type::integer(8), AddressSpace::kThreadgroup));
        }
        if (const auto depot = local_depot_values.find(symbol);
            depot != local_depot_values.end()) {
            return depot->second;
        }
        const std::string spelling = trim(token);
        if (spelling.size() == 10 && starts_with(spelling, "0f")) {
            return Operand::immediate(spelling, Type::floating(32));
        }
        // Anything left must be a PTX literal. A special register this
        // importer does not model, or a symbol it cannot resolve, would
        // otherwise reach Metal as raw text; translate_instruction refuses
        // the instruction instead so the caller can fall back.
        if (!is_ptx_numeric_literal(spelling) && !is_ptx_constant_expression(spelling))
            unresolved_operands.push_back(spelling);
        return Operand::immediate(spelling, fallback_type);
    }

    bool append_guard(Operation* operation, const Instruction& instruction,
                      const std::unordered_map<std::string, ValueId>& environment) {
        if (instruction.predicate.empty() || root_opcode(instruction.opcode) == "bra") {
            return true;
        }
        const auto [name, inverted] = normalized_predicate(instruction.predicate);
        const auto predicate = environment.find(name);
        if (predicate == environment.end()) {
            return fail(&instruction, "predicate register '" + name + "' is undefined");
        }
        operation->attributes["guard_operand"] = std::to_string(operation->operands.size());
        operation->attributes["guard_inverted"] = inverted ? "true" : "false";
        operation->operands.push_back(
            Operand::value_ref(predicate->second, value_types[predicate->second]));
        return true;
    }

    // Raw PTX wmma (m16n16k16, f16 inputs, f32 accumulator) using the
    // same linear fragment mapping as the CUDA-source mma.h path
    // (logical element = lane * 8 + i). Loads/stores are per-element
    // scalar accesses; mma exchanges fragments with warp shuffles and
    // scalar FMAs. Semantically exact; a simdgroup_matrix fast path is
    // future work, so the module is marked performance-degraded.
    bool translate_ldmatrix(BasicBlock* block, const Instruction& instruction,
                            std::unordered_map<std::string, ValueId>* environment,
                            const std::vector<std::string>& destinations,
                            const SourceLocation& location) {
        const std::string& opcode = instruction.opcode;
        int matrices = 0;
        if (opcode.find(".x1") != std::string::npos) matrices = 1;
        else if (opcode.find(".x2") != std::string::npos) matrices = 2;
        else if (opcode.find(".x4") != std::string::npos) matrices = 4;
        const bool transposed = opcode.find(".trans") != std::string::npos;
        if (opcode.find(".m8n8") == std::string::npos ||
            opcode.find(".shared") == std::string::npos ||
            opcode.find(".b16") == std::string::npos || matrices == 0) {
            return fail(&instruction,
                        "only ldmatrix.sync.aligned.m8n8.x1/x2/x4.shared.b16 "
                        "is supported: '" +
                            opcode + "'");
        }
        if (instruction.operands.size() < 2 ||
            destinations.size() != static_cast<std::size_t>(matrices))
            return fail(&instruction, "malformed ldmatrix fragment");
        if (result.module.semantic_quality == SemanticQuality::kExact ||
            result.module.semantic_quality == SemanticQuality::kToleranceBounded) {
            result.module.semantic_quality = SemanticQuality::kPerformanceDegraded;
        }
        const std::string caveat =
            "raw PTX ldmatrix uses threadgroup-staged fragment exchange";
        if (std::find(result.module.semantic_caveats.begin(),
                      result.module.semantic_caveats.end(), caveat) ==
            result.module.semantic_caveats.end()) {
            result.module.semantic_caveats.push_back(caveat);
        }

        detail::PtxValueBuilder expressions(builder, *block, value_types, location);
        const Type i32 = Type::integer(32);
        const Type i64 = Type::integer(64);
        auto imm32 = [](std::int64_t value) {
            return Operand::immediate(std::to_string(value), Type::integer(32));
        };
        auto emit_load = [&](const Operand& address, const Type& type) {
            Operation load;
            load.opcode = OpCode::kLoad;
            load.location = location;
            const ValueId id = builder.next_value();
            load.results = {id};
            load.result_types = {type};
            value_types[id] = type;
            load.operands = {address};
            block->operations.push_back(std::move(load));
            return Operand::value_ref(id, type);
        };
        auto emit_store = [&](const Operand& address, const Operand& value) {
            Operation store;
            store.opcode = OpCode::kStore;
            store.location = location;
            store.operands = {address, value};
            block->operations.push_back(std::move(store));
        };
        Operation lane_op;
        lane_op.opcode = OpCode::kLaneId;
        lane_op.location = location;
        const ValueId lane_id = builder.next_value();
        lane_op.results = {lane_id};
        lane_op.result_types = {i32};
        value_types[lane_id] = i32;
        block->operations.push_back(std::move(lane_op));
        const Operand lane = Operand::value_ref(lane_id, i32);

        // Shared address supplied by this thread (row lane%8 of matrix
        // lane/8). Reinterpret integer shared addresses as threadgroup
        // pointers, matching the generic shared-load path.
        Operand base = operand_for(instruction.operands[1], *environment,
                                   Type::pointer(Type::integer(8), AddressSpace::kThreadgroup));
        if (!base.type.is_pointer()) {
            if (base.type.kind != TypeKind::kInteger)
                return fail(&instruction, "ldmatrix address is not a pointer");
            Operation bitcast;
            bitcast.opcode = OpCode::kConvert;
            bitcast.location = location;
            bitcast.attributes["bitcast"] = "true";
            const ValueId pointer_id = builder.next_value();
            const Type pointer_type =
                Type::pointer(Type::integer(8), AddressSpace::kThreadgroup);
            bitcast.results = {pointer_id};
            bitcast.result_types = {pointer_type};
            value_types[pointer_id] = pointer_type;
            bitcast.operands = {base};
            block->operations.push_back(std::move(bitcast));
            base = Operand::value_ref(pointer_id, pointer_type);
        }
        std::int64_t bracket_offset = 0;
        if (const std::size_t plus = instruction.operands[1].find('+');
            plus != std::string::npos) {
            const std::size_t end = instruction.operands[1].find(']', plus);
            try {
                bracket_offset = std::stoll(trim(instruction.operands[1].substr(
                    plus + 1, end == std::string::npos ? std::string::npos : end - plus - 1)));
            } catch (const std::exception&) {
                bracket_offset = 0;
            }
        }

        auto special = [&](OpCode special_opcode, const char* dimension) {
            Operation op;
            op.opcode = special_opcode;
            op.location = location;
            op.attributes["dimension"] = dimension;
            const ValueId id = builder.next_value();
            op.results = {id};
            op.result_types = {i32};
            value_types[id] = i32;
            block->operations.push_back(std::move(op));
            return Operand::value_ref(id, i32);
        };
        const Operand linear = [&] {
            const Operand tidx = special(OpCode::kThreadId, "x");
            const Operand tidy = special(OpCode::kThreadId, "y");
            const Operand tidz = special(OpCode::kThreadId, "z");
            const Operand ntidx = special(OpCode::kThreadgroupSize, "x");
            const Operand ntidy = special(OpCode::kThreadgroupSize, "y");
            const Operand inner = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {tidz, ntidy}), tidy});
            return expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {inner, ntidx}), tidx});
        }();
        const Operand warp = expressions.emit(OpCode::kShiftRight, i32, {linear, imm32(5)});

        // Exchange buffer: per warp, 4 matrices x 8 rows x 4 packed u32
        // column pairs, plus one scratch slot (index 128).
        const std::string stage_name = "__cumetal_ptx_ldmatrix";
        bool exists = false;
        for (const GlobalThreadgroup& global : result.module.global_threadgroups)
            exists |= global.name == stage_name;
        if (!exists) {
            result.module.global_threadgroups.push_back(
                {.name = stage_name, .byte_size = 32ull * 129 * sizeof(std::uint32_t), .alignment = 16});
        }
        threadgroup_symbols.insert(stage_name);
        const Operand stage_base = Operand::symbol(
            stage_name, Type::pointer(i32, AddressSpace::kThreadgroup));
        auto stage_address = [&](const Operand& index) {
            const Operand slot = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {warp, imm32(129)}), index});
            const Operand bytes = expressions.emit(
                OpCode::kMul, i64,
                {expressions.emit(OpCode::kConvert, i64, {slot}),
                 Operand::immediate("4", i64)});
            return expressions.emit(OpCode::kPointerOffset,
                                    Type::pointer(i32, AddressSpace::kThreadgroup),
                                    {stage_base, bytes}, {{"offset_unit", "bytes"}});
        };
        auto syncwarp = [&]() {
            Operation barrier;
            barrier.opcode = OpCode::kBarrier;
            barrier.location = location;
            barrier.memory_scope = MemoryScope::kSimdgroup;
            block->operations.push_back(std::move(barrier));
        };

        // Stage this thread's supplied row as 4 packed u32 column pairs;
        // lanes beyond 8*matrices write the scratch slot.
        const Operand matrix = expressions.emit(OpCode::kShiftRight, i32, {lane, imm32(3)});
        const Operand row = expressions.emit(OpCode::kBitAnd, i32, {lane, imm32(7)});
        const Operand valid = expressions.emit(
            OpCode::kCompare, Type::predicate(), {lane, imm32(8 * matrices)},
            {{"predicate", "lt"}});
        for (int j = 0; j < 4; ++j) {
            const Operand address = expressions.emit(
                OpCode::kPointerOffset, base.type,
                {base, Operand::immediate(
                           std::to_string(bracket_offset + j * 4), i64)},
                {{"offset_unit", "bytes"}});
            const Operand word = emit_load(address, i32);
            const Operand real_index = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {matrix, imm32(32)}),
                 expressions.emit(OpCode::kAdd, i32,
                                  {expressions.emit(OpCode::kMul, i32, {row, imm32(4)}),
                                   imm32(j)})});
            const Operand index = expressions.emit(
                OpCode::kSelect, i32, {valid, real_index, imm32(128)});
            emit_store(stage_address(index), word);
        }
        syncwarp();

        // Destination fragment layout (matches the mma.sync fragment
        // layout): this thread's register for matrix m is the packed
        // column pair (lane%4) of row lane/4.
        const Operand dest_row = expressions.emit(OpCode::kShiftRight, i32, {lane, imm32(2)});
        const Operand dest_pair = expressions.emit(OpCode::kBitAnd, i32, {lane, imm32(3)});
        const auto& results = instruction_results[&instruction];
        if (results.size() != destinations.size())
            return fail(&instruction, "ldmatrix result count mismatch");
        for (int m = 0; m < matrices; ++m) {
            Operand packed;
            if (transposed) {
                // Transposed fragment element e is the staged original
                // element (dest_col + e, dest_row): read the packed word
                // holding it and extract the matching half.
                std::vector<Operand> halves;
                for (int e = 0; e < 2; ++e) {
                    const Operand orig_row = expressions.emit(
                        OpCode::kAdd, i32,
                        {expressions.emit(OpCode::kMul, i32, {dest_pair, imm32(2)}),
                         imm32(e)});
                    const Operand word_index = expressions.emit(
                        OpCode::kAdd, i32,
                        {expressions.emit(OpCode::kMul, i32, {imm32(m), imm32(32)}),
                         expressions.emit(OpCode::kAdd, i32,
                                          {expressions.emit(OpCode::kMul, i32, {orig_row, imm32(4)}),
                                           expressions.emit(OpCode::kShiftRight, i32, {dest_row, imm32(1)})})});
                    const Operand word = emit_load(stage_address(word_index), i32);
                    const Operand shifted = expressions.emit(
                        OpCode::kSelect, i32,
                        {expressions.emit(OpCode::kCompare, Type::predicate(),
                                          {expressions.emit(OpCode::kBitAnd, i32, {dest_row, imm32(1)}),
                                           imm32(1)},
                                          {{"predicate", "eq"}}),
                         expressions.emit(OpCode::kShiftRight, i32, {word, imm32(16)}),
                         word});
                    halves.push_back(expressions.emit(
                        OpCode::kBitAnd, i32, {shifted, imm32(0xffff)}));
                }
                packed = expressions.emit(
                    OpCode::kBitOr, i32,
                    {halves[0],
                     expressions.emit(OpCode::kShiftLeft, i32, {halves[1], imm32(16)})});
            } else {
                const Operand index = expressions.emit(
                    OpCode::kAdd, i32,
                    {expressions.emit(OpCode::kMul, i32, {imm32(m), imm32(32)}),
                     expressions.emit(OpCode::kAdd, i32,
                                      {expressions.emit(OpCode::kMul, i32, {dest_row, imm32(4)}),
                                       dest_pair})});
                packed = emit_load(stage_address(index), i32);
            }
            const ValueId dest_id = results[static_cast<std::size_t>(m)];
            value_types[dest_id] = i32;
            Operation copy;
            copy.opcode = OpCode::kConvert;
            copy.location = location;
            copy.operands = {packed};
            copy.results = {dest_id};
            copy.result_types = {i32};
            block->operations.push_back(std::move(copy));
            (*environment)[destinations[static_cast<std::size_t>(m)]] = dest_id;
        }
        return true;
    }

    bool translate_mma_sync(BasicBlock* block, const Instruction& instruction,
                            std::unordered_map<std::string, ValueId>* environment,
                            const std::vector<std::string>& destinations,
                            const SourceLocation& location) {
        const std::string& opcode = instruction.opcode;
        if (opcode.find("m16n8k16") == std::string::npos ||
            opcode.find(".row.col.") == std::string::npos ||
            opcode.find(".f16") == std::string::npos ||
            opcode.find(".f32") == std::string::npos) {
            return fail(&instruction,
                        "only mma.sync m16n8k16 row.col f16/f32 is supported: '" +
                            opcode + "'");
        }
        if (instruction.operands.size() < 4 || destinations.size() != 4)
            return fail(&instruction, "malformed mma.sync fragment");
        const std::vector<std::string> a_regs = registers_in(instruction.operands[1]);
        const std::vector<std::string> b_regs = registers_in(instruction.operands[2]);
        const std::vector<std::string> c_regs = registers_in(instruction.operands[3]);
        if (a_regs.size() != 4 || b_regs.size() != 2 || c_regs.size() != 4)
            return fail(&instruction, "mma.sync fragment sizes are unsupported");
        if (result.module.semantic_quality == SemanticQuality::kExact ||
            result.module.semantic_quality == SemanticQuality::kToleranceBounded) {
            result.module.semantic_quality = SemanticQuality::kPerformanceDegraded;
        }
        const std::string caveat =
            "raw PTX mma.sync uses threadgroup-staged simdgroup matrix multiply";
        if (std::find(result.module.semantic_caveats.begin(),
                      result.module.semantic_caveats.end(), caveat) ==
            result.module.semantic_caveats.end()) {
            result.module.semantic_caveats.push_back(caveat);
        }

        detail::PtxValueBuilder expressions(builder, *block, value_types, location);
        const Type i32 = Type::integer(32);
        const Type i64 = Type::integer(64);
        const Type f32 = Type::floating(32);
        auto imm32 = [](std::int64_t value) {
            return Operand::immediate(std::to_string(value), Type::integer(32));
        };
        auto emit_load = [&](const Operand& address, const Type& type) {
            Operation load;
            load.opcode = OpCode::kLoad;
            load.location = location;
            const ValueId id = builder.next_value();
            load.results = {id};
            load.result_types = {type};
            value_types[id] = type;
            load.operands = {address};
            block->operations.push_back(std::move(load));
            return Operand::value_ref(id, type);
        };
        auto emit_store = [&](const Operand& address, const Operand& value) {
            Operation store;
            store.opcode = OpCode::kStore;
            store.location = location;
            store.operands = {address, value};
            block->operations.push_back(std::move(store));
        };
        Operation lane_op;
        lane_op.opcode = OpCode::kLaneId;
        lane_op.location = location;
        const ValueId lane_id = builder.next_value();
        lane_op.results = {lane_id};
        lane_op.result_types = {i32};
        value_types[lane_id] = i32;
        block->operations.push_back(std::move(lane_op));
        const Operand lane = Operand::value_ref(lane_id, i32);
        // PTX ISA fragment layout for m16n8k16: group = lane / 4 selects
        // the row band, lane % 4 selects the column pair.
        const Operand group = expressions.emit(OpCode::kShiftRight, i32, {lane, imm32(2)});
        const Operand tig = expressions.emit(OpCode::kBitAnd, i32, {lane, imm32(3)});
        const Operand t2 = expressions.emit(OpCode::kMul, i32, {tig, imm32(2)});
        const Operand t2p1 = expressions.emit(OpCode::kAdd, i32, {t2, imm32(1)});
        const Operand t2p8 = expressions.emit(OpCode::kAdd, i32, {t2, imm32(8)});
        const Operand t2p9 = expressions.emit(OpCode::kAdd, i32, {t2, imm32(9)});
        const Operand gp8 = expressions.emit(OpCode::kAdd, i32, {group, imm32(8)});

        auto special = [&](OpCode special_opcode, const char* dimension) {
            Operation op;
            op.opcode = special_opcode;
            op.location = location;
            op.attributes["dimension"] = dimension;
            const ValueId id = builder.next_value();
            op.results = {id};
            op.result_types = {i32};
            value_types[id] = i32;
            block->operations.push_back(std::move(op));
            return Operand::value_ref(id, i32);
        };
        const Operand linear = [&] {
            const Operand tidx = special(OpCode::kThreadId, "x");
            const Operand tidy = special(OpCode::kThreadId, "y");
            const Operand tidz = special(OpCode::kThreadId, "z");
            const Operand ntidx = special(OpCode::kThreadgroupSize, "x");
            const Operand ntidy = special(OpCode::kThreadgroupSize, "y");
            const Operand inner = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {tidz, ntidy}), tidy});
            return expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {inner, ntidx}), tidx});
        }();
        const Operand warp = expressions.emit(OpCode::kShiftRight, i32, {linear, imm32(5)});
        auto stage_base = [&](const std::string& name) {
            bool exists = false;
            for (const GlobalThreadgroup& global : result.module.global_threadgroups)
                exists |= global.name == name;
            if (!exists) {
                result.module.global_threadgroups.push_back(
                    {.name = name, .byte_size = 32ull * 65 * sizeof(float), .alignment = 16});
            }
            threadgroup_symbols.insert(name);
            return Operand::symbol(name, Type::pointer(f32, AddressSpace::kThreadgroup));
        };
        auto stage_address = [&](const std::string& name, const Operand& index) {
            const Operand base = stage_base(name);
            const Operand slot = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {warp, imm32(65)}), index});
            const Operand bytes = expressions.emit(
                OpCode::kMul, i64,
                {expressions.emit(OpCode::kConvert, i64, {slot}),
                 Operand::immediate("4", i64)});
            return expressions.emit(OpCode::kPointerOffset,
                                    Type::pointer(f32, AddressSpace::kThreadgroup),
                                    {base, bytes}, {{"offset_unit", "bytes"}});
        };
        auto syncwarp = [&]() {
            Operation barrier;
            barrier.opcode = OpCode::kBarrier;
            barrier.location = location;
            barrier.memory_scope = MemoryScope::kSimdgroup;
            block->operations.push_back(std::move(barrier));
        };
        auto in_tile = [&](const Operand& coord, int tile) {
            const Operand ge = expressions.emit(
                OpCode::kCompare, Type::predicate(), {coord, imm32(tile * 8)},
                {{"predicate", "ge"}});
            const Operand lt = expressions.emit(
                OpCode::kCompare, Type::predicate(), {coord, imm32(tile * 8 + 8)},
                {{"predicate", "lt"}});
            return expressions.emit(OpCode::kBitAnd, Type::predicate(), {ge, lt});
        };
        auto stage_element = [&](const std::string& name, const Operand& value,
                                 const Operand& row, const Operand& col,
                                 int row_tile, int col_tile) {
            const Operand row_ok = in_tile(row, row_tile);
            const Operand col_ok = in_tile(col, col_tile);
            const Operand inside = expressions.emit(OpCode::kBitAnd,
                                                    Type::predicate(), {row_ok, col_ok});
            const Operand tile_index = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32,
                                  {expressions.emit(OpCode::kSub, i32, {row, imm32(row_tile * 8)}),
                                   imm32(8)}),
                 expressions.emit(OpCode::kSub, i32, {col, imm32(col_tile * 8)})});
            const Operand index = expressions.emit(
                OpCode::kSelect, i32, {inside, tile_index, imm32(64)});
            emit_store(stage_address(name, index), value);
        };
        auto unpack_half = [&](const std::vector<std::string>& regs, int count) {
            std::vector<Operand> elements;
            for (int local = 0; local < count; ++local) {
                const Operand packed = operand_for(
                    regs[static_cast<std::size_t>(local / 2)], *environment, i32);
                Operand word = packed;
                if (local % 2 == 1)
                    word = expressions.emit(OpCode::kShiftRight, i32, {packed, imm32(16)});
                const Operand u16 = expressions.emit(OpCode::kConvert, Type::integer(16), {word});
                Operation bitcast;
                bitcast.opcode = OpCode::kConvert;
                bitcast.location = location;
                bitcast.attributes["bitcast"] = "true";
                const ValueId f16_id = builder.next_value();
                bitcast.results = {f16_id};
                bitcast.result_types = {Type::floating(16)};
                value_types[f16_id] = Type::floating(16);
                bitcast.operands = {u16};
                block->operations.push_back(std::move(bitcast));
                elements.push_back(expressions.emit(
                    OpCode::kConvert, f32,
                    {Operand::value_ref(f16_id, Type::floating(16))}));
            }
            return elements;
        };

        const std::vector<Operand> a_elements = unpack_half(a_regs, 8);
        const std::vector<Operand> b_elements = unpack_half(b_regs, 4);
        std::vector<Operand> d_elements;
        for (const std::string& reg : c_regs)
            d_elements.push_back(operand_for(reg, *environment, f32));

        const std::vector<std::pair<Operand, Operand>> a_positions = {
            {group, t2}, {group, t2p1}, {gp8, t2}, {gp8, t2p1},
            {group, t2p8}, {group, t2p9}, {gp8, t2p8}, {gp8, t2p9}};
        const std::vector<std::pair<Operand, Operand>> b_positions = {
            {t2, group}, {t2p1, group}, {t2p8, group}, {t2p9, group}};
        const std::vector<std::pair<Operand, Operand>> c_positions = {
            {group, t2}, {group, t2p1}, {gp8, t2}, {gp8, t2p1}};

        const std::string stage_a = "__cumetal_ptx_wmma_a";
        const std::string stage_b = "__cumetal_ptx_wmma_b";
        const std::string stage_c = "__cumetal_ptx_wmma_c";
        for (int row_tile = 0; row_tile < 2; ++row_tile) {
            for (int i = 0; i < 4; ++i)
                stage_element(stage_c, d_elements[static_cast<std::size_t>(i)],
                              c_positions[static_cast<std::size_t>(i)].first,
                              c_positions[static_cast<std::size_t>(i)].second,
                              row_tile, 0);
            syncwarp();
            for (int inner_tile = 0; inner_tile < 2; ++inner_tile) {
                for (int i = 0; i < 8; ++i)
                    stage_element(stage_a, a_elements[static_cast<std::size_t>(i)],
                                  a_positions[static_cast<std::size_t>(i)].first,
                                  a_positions[static_cast<std::size_t>(i)].second,
                                  row_tile, inner_tile);
                for (int i = 0; i < 4; ++i)
                    stage_element(stage_b, b_elements[static_cast<std::size_t>(i)],
                                  b_positions[static_cast<std::size_t>(i)].first,
                                  b_positions[static_cast<std::size_t>(i)].second,
                                  inner_tile, 0);
                syncwarp();
                Operation marker;
                marker.opcode = OpCode::kCall;
                marker.location = location;
                marker.attributes["callee"] = "__cumetal_wmma_f32_mma_8x8";
                marker.attributes["wmma_8x8"] = "f32";
                marker.operands = {
                    stage_address(stage_c, imm32(0)),
                    stage_address(stage_a, imm32(0)),
                    stage_address(stage_b, imm32(0)),
                };
                block->operations.push_back(std::move(marker));
                syncwarp();
            }
            for (int i = 0; i < 4; ++i) {
                const auto& [row, col] = c_positions[static_cast<std::size_t>(i)];
                const Operand row_ok = in_tile(row, row_tile);
                const Operand col_ok = in_tile(col, 0);
                const Operand inside = expressions.emit(
                    OpCode::kBitAnd, Type::predicate(), {row_ok, col_ok});
                const Operand tile_index = expressions.emit(
                    OpCode::kAdd, i32,
                    {expressions.emit(OpCode::kMul, i32,
                                      {expressions.emit(OpCode::kSub, i32, {row, imm32(row_tile * 8)}),
                                       imm32(8)}),
                     expressions.emit(OpCode::kSub, i32, {col, imm32(0)})});
                const Operand read_index = expressions.emit(
                    OpCode::kSelect, i32, {inside, tile_index, imm32(0)});
                const Operand staged = emit_load(stage_address(stage_c, read_index), f32);
                d_elements[static_cast<std::size_t>(i)] = expressions.emit(
                    OpCode::kSelect, f32,
                    {inside, staged, d_elements[static_cast<std::size_t>(i)]});
            }
            syncwarp();
        }

        const auto& results = instruction_results[&instruction];
        if (results.size() != destinations.size())
            return fail(&instruction, "mma.sync result count mismatch");
        for (std::size_t d = 0; d < destinations.size(); ++d) {
            const ValueId dest_id = results[d];
            value_types[dest_id] = f32;
            Operation copy;
            copy.opcode = OpCode::kConvert;
            copy.location = location;
            copy.operands = {d_elements[d]};
            copy.results = {dest_id};
            copy.result_types = {f32};
            block->operations.push_back(std::move(copy));
            (*environment)[destinations[d]] = dest_id;
        }
        return true;
    }

    bool translate_wmma(BasicBlock* block, const Instruction& instruction,
                        std::unordered_map<std::string, ValueId>* environment,
                        const std::vector<std::string>& destinations,
                        const SourceLocation& location) {
        const std::string& opcode = instruction.opcode;
        std::vector<std::string> qualifiers;
        for (std::size_t begin = 0; begin <= opcode.size();) {
            const std::size_t dot = opcode.find('.', begin);
            qualifiers.push_back(opcode.substr(
                begin, dot == std::string::npos ? std::string::npos : dot - begin));
            if (dot == std::string::npos) break;
            begin = dot + 1;
        }
        auto has_qualifier = [&](const char* token) {
            return std::find(qualifiers.begin(), qualifiers.end(), token) !=
                   qualifiers.end();
        };
        if (!has_qualifier("m16n16k16") || !has_qualifier("sync")) {
            return fail(&instruction,
                        "only wmma m16n16k16 sync shapes are supported: '" + opcode + "'");
        }
        const bool is_load = has_qualifier("load");
        const bool is_mma = has_qualifier("mma");
        const bool is_store = has_qualifier("store");
        if (!is_load && !is_mma && !is_store) {
            return fail(&instruction, "unsupported wmma instruction '" + opcode + "'");
        }
        char role = 'c';
        if (is_load) {
            if (has_qualifier("a")) role = 'a';
            else if (has_qualifier("b")) role = 'b';
            else if (has_qualifier("c")) role = 'c';
            else return fail(&instruction, "wmma.load is missing its matrix role");
        }
        const bool row_major = !has_qualifier("col");
        if (!is_mma && !has_qualifier("global")) {
            return fail(&instruction, "only wmma global-space accesses are supported");
        }
        const bool half_inputs = opcode.find(".f16") != std::string::npos;
        if ((role == 'a' || role == 'b' || is_mma) && !half_inputs) {
            return fail(&instruction, "only f16 wmma inputs are supported");
        }
        if (result.module.semantic_quality == SemanticQuality::kExact ||
            result.module.semantic_quality == SemanticQuality::kToleranceBounded) {
            result.module.semantic_quality = SemanticQuality::kPerformanceDegraded;
        }
        const std::string caveat =
            "raw PTX wmma uses scalar fragment loads/stores with threadgroup-staged simdgroup matrix multiply";
        if (std::find(result.module.semantic_caveats.begin(),
                      result.module.semantic_caveats.end(), caveat) ==
            result.module.semantic_caveats.end()) {
            result.module.semantic_caveats.push_back(caveat);
        }

        detail::PtxValueBuilder expressions(builder, *block, value_types, location);
        auto emit_load = [&](const Operand& address, const Type& type) {
            Operation load;
            load.opcode = OpCode::kLoad;
            load.location = location;
            const ValueId id = builder.next_value();
            load.results = {id};
            load.result_types = {type};
            value_types[id] = type;
            load.operands = {address};
            block->operations.push_back(std::move(load));
            return Operand::value_ref(id, type);
        };
        auto emit_store = [&](const Operand& address, const Operand& value) {
            Operation store;
            store.opcode = OpCode::kStore;
            store.location = location;
            store.operands = {address, value};
            block->operations.push_back(std::move(store));
        };
        const Type i32 = Type::integer(32);
        const Type i64 = Type::integer(64);
        auto imm32 = [](std::int64_t value) {
            return Operand::immediate(std::to_string(value), Type::integer(32));
        };
        auto lane_value = [&]() {
            Operation lane;
            lane.opcode = OpCode::kLaneId;
            lane.location = location;
            const ValueId value_id = builder.next_value();
            lane.results = {value_id};
            lane.result_types = {i32};
            value_types[value_id] = i32;
            block->operations.push_back(std::move(lane));
            return Operand::value_ref(value_id, i32);
        };
        // This thread's fragment element (linear mapping): row/col of
        // logical element lane*8+i in a 16x16 matrix.
        auto element_row_col = [&](const Operand& lane, int i) {
            const Operand logical = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {lane, imm32(8)}), imm32(i)});
            const Operand row = expressions.emit(OpCode::kDiv, i32, {logical, imm32(16)});
            const Operand col = expressions.emit(OpCode::kRemainder, i32, {logical, imm32(16)});
            return std::pair<Operand, Operand>{row, col};
        };
        auto address_of = [&](const std::string& operand_token,
                              std::size_t stride_index,
                              const Operand& row, const Operand& col,
                              bool matrix_row_major,
                              std::size_t element_size) -> std::optional<Operand> {
            Operand base = operand_for(operand_token, *environment,
                                       Type::pointer(Type::integer(8), AddressSpace::kDevice));
            if (!base.type.is_pointer()) {
                if (base.type.kind != TypeKind::kInteger || base.type.bit_width != 64)
                    return std::nullopt;
                // Address held in a 64-bit register: reinterpret as a
                // generic device pointer.
                Operation bitcast;
                bitcast.opcode = OpCode::kConvert;
                bitcast.location = location;
                bitcast.attributes["bitcast"] = "true";
                const ValueId pointer_id = builder.next_value();
                const Type pointer_type =
                    Type::pointer(Type::integer(8), AddressSpace::kDevice);
                bitcast.results = {pointer_id};
                bitcast.result_types = {pointer_type};
                value_types[pointer_id] = pointer_type;
                bitcast.operands = {base};
                block->operations.push_back(std::move(bitcast));
                base = Operand::value_ref(pointer_id, pointer_type);
            }
            std::int64_t bracket_offset = 0;
            if (const std::size_t plus = operand_token.find('+');
                plus != std::string::npos) {
                const std::size_t end = operand_token.find(']', plus);
                const std::string text = operand_token.substr(
                    plus + 1, end == std::string::npos ? std::string::npos : end - plus - 1);
                try {
                    bracket_offset = std::stoll(trim(text));
                } catch (const std::exception&) {
                    bracket_offset = 0;
                }
            }
            Operand stride = operand_for(instruction.operands[stride_index],
                                         *environment, i32);
            Operand elements;
            if (matrix_row_major) {
                elements = expressions.emit(OpCode::kAdd, i32,
                    {expressions.emit(OpCode::kMul, i32, {row, stride}), col});
            } else {
                elements = expressions.emit(OpCode::kAdd, i32,
                    {expressions.emit(OpCode::kMul, i32, {col, stride}), row});
            }
            Operand bytes = expressions.emit(
                OpCode::kMul, i64,
                {expressions.emit(OpCode::kConvert, i64, {elements}),
                 Operand::immediate(std::to_string(element_size), i64)});
            if (bracket_offset != 0) {
                bytes = expressions.emit(OpCode::kAdd, i64,
                    {bytes, Operand::immediate(std::to_string(bracket_offset), i64)});
            }
            return expressions.emit(OpCode::kPointerOffset, base.type,
                                    {base, bytes}, {{"offset_unit", "bytes"}});
        };

        if (is_store) {
            if (instruction.operands.size() < 3 || destinations.size() != 0)
                return fail(&instruction, "malformed wmma.store");
            const std::vector<std::string> sources =
                registers_in(instruction.operands[1]);
            if (sources.size() != 8)
                return fail(&instruction, "wmma.store expects an 8-element fragment");
            const Operand lane = lane_value();
            for (int i = 0; i < 8; ++i) {
                const auto [row, col] = element_row_col(lane, i);
                const auto address = address_of(instruction.operands[0], 2, row, col,
                                                row_major, sizeof(float));
                if (!address) return fail(&instruction, "wmma.store address is not a pointer");
                const Operand value = operand_for(sources[static_cast<std::size_t>(i)],
                                                  *environment, Type::floating(32));
                emit_store(*address, value);
            }
            return true;
        }

        if (is_load) {
            const std::size_t expected = role == 'c' ? 8 : 4;
            if (instruction.operands.size() < 3 || destinations.size() != expected)
                return fail(&instruction, "malformed wmma.load fragment");
            const Type element_type = role == 'c' ? Type::floating(32) : Type::floating(16);
            const Operand lane = lane_value();
            std::vector<Operand> elements;
            for (int i = 0; i < 8; ++i) {
                const auto [row, col] = element_row_col(lane, i);
                const auto address = address_of(instruction.operands[1], 2, row, col,
                                                row_major,
                                                role == 'c' ? sizeof(float) : sizeof(std::uint16_t));
                if (!address) return fail(&instruction, "wmma.load address is not a pointer");
                elements.push_back(emit_load(*address, element_type));
            }
            const auto& results = instruction_results[&instruction];
            if (results.size() != destinations.size())
                return fail(&instruction, "wmma.load result count mismatch");
            for (std::size_t d = 0; d < destinations.size(); ++d) {
                Operand computed;
                Type dest_type;
                if (role == 'c') {
                    computed = elements[d];
                    dest_type = Type::floating(32);
                } else {
                    // Pack two f16 elements into one b32 register (low first).
                    const Operand low = expressions.bit_container(elements[2 * d], Type::integer(16));
                    const Operand high = expressions.bit_container(elements[2 * d + 1], Type::integer(16));
                    const Operand low32 = expressions.emit(OpCode::kConvert, i32,
                        {expressions.emit(OpCode::kConvert, i32, {low})});
                    const Operand high32 = expressions.emit(OpCode::kShiftLeft, i32,
                        {expressions.emit(OpCode::kConvert, i32, {high}), imm32(16)});
                    computed = expressions.emit(OpCode::kBitOr, i32, {low32, high32});
                    dest_type = i32;
                }
                const ValueId dest_id = results[d];
                value_types[dest_id] = dest_type;
                Operation copy;
                copy.opcode = OpCode::kConvert;
                copy.location = location;
                copy.operands = {computed};
                copy.results = {dest_id};
                copy.result_types = {dest_type};
                block->operations.push_back(std::move(copy));
                (*environment)[destinations[d]] = dest_id;
            }
            return true;
        }

        // wmma.mma via threadgroup staging and the same 8x8 simdgroup
        // marker operations the CUDA-source mma.h path uses: stage this
        // warp's A/B/C 8x8 tiles (one 65-float slot per warp, index 64 is
        // a never-read scratch slot for out-of-tile elements), run the
        // marker, and read this thread's accumulator elements back.
        if (instruction.operands.size() < 4 || destinations.size() != 8)
            return fail(&instruction, "malformed wmma.mma fragment");
        const std::vector<std::string> a_regs = registers_in(instruction.operands[1]);
        const std::vector<std::string> b_regs = registers_in(instruction.operands[2]);
        const std::vector<std::string> c_regs = registers_in(instruction.operands[3]);
        if (a_regs.size() != 4 || b_regs.size() != 4 || c_regs.size() != 8)
            return fail(&instruction, "wmma.mma fragment sizes are unsupported");
        const Operand lane = lane_value();
        const Type f32 = Type::floating(32);

        auto special = [&](OpCode opcode, const char* dimension) {
            Operation op;
            op.opcode = opcode;
            op.location = location;
            op.attributes["dimension"] = dimension;
            const ValueId id = builder.next_value();
            op.results = {id};
            op.result_types = {i32};
            value_types[id] = i32;
            block->operations.push_back(std::move(op));
            return Operand::value_ref(id, i32);
        };
        const Operand linear = [&] {
            const Operand tidx = special(OpCode::kThreadId, "x");
            const Operand tidy = special(OpCode::kThreadId, "y");
            const Operand tidz = special(OpCode::kThreadId, "z");
            const Operand ntidx = special(OpCode::kThreadgroupSize, "x");
            const Operand ntidy = special(OpCode::kThreadgroupSize, "y");
            const Operand inner = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {tidz, ntidy}), tidy});
            return expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {inner, ntidx}), tidx});
        }();
        const Operand warp = expressions.emit(OpCode::kShiftRight, i32, {linear, imm32(5)});

        auto stage_base = [&](const std::string& name) {
            bool exists = false;
            for (const GlobalThreadgroup& global : result.module.global_threadgroups)
                exists |= global.name == name;
            if (!exists) {
                result.module.global_threadgroups.push_back(
                    {.name = name, .byte_size = 32ull * 65 * sizeof(float), .alignment = 16});
            }
            threadgroup_symbols.insert(name);
            return Operand::symbol(name, Type::pointer(f32, AddressSpace::kThreadgroup));
        };
        auto stage_address = [&](const std::string& name, const Operand& index) {
            const Operand base = stage_base(name);
            const Operand slot = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32, {warp, imm32(65)}), index});
            const Operand bytes = expressions.emit(
                OpCode::kMul, i64,
                {expressions.emit(OpCode::kConvert, i64, {slot}),
                 Operand::immediate("4", i64)});
            return expressions.emit(OpCode::kPointerOffset,
                                    Type::pointer(f32, AddressSpace::kThreadgroup),
                                    {base, bytes}, {{"offset_unit", "bytes"}});
        };
        auto syncwarp = [&]() {
            Operation barrier;
            barrier.opcode = OpCode::kBarrier;
            barrier.location = location;
            barrier.memory_scope = MemoryScope::kSimdgroup;
            block->operations.push_back(std::move(barrier));
        };
        auto in_tile = [&](const Operand& coord, int tile) {
            const Operand ge = expressions.emit(
                OpCode::kCompare, Type::predicate(), {coord, imm32(tile * 8)},
                {{"predicate", "ge"}});
            const Operand lt = expressions.emit(
                OpCode::kCompare, Type::predicate(), {coord, imm32(tile * 8 + 8)},
                {{"predicate", "lt"}});
            return expressions.emit(OpCode::kBitAnd, Type::predicate(), {ge, lt});
        };
        // Store one fragment element into a staged tile, diverting
        // out-of-tile writes to the never-read scratch slot 64.
        auto stage_element = [&](const std::string& name, const Operand& value,
                                 const Operand& row, const Operand& col,
                                 int row_tile, int col_tile) {
            const Operand row_ok = in_tile(row, row_tile);
            const Operand col_ok = in_tile(col, col_tile);
            const Operand inside = expressions.emit(OpCode::kBitAnd,
                                                    Type::predicate(), {row_ok, col_ok});
            const Operand tile_index = expressions.emit(
                OpCode::kAdd, i32,
                {expressions.emit(OpCode::kMul, i32,
                                  {expressions.emit(OpCode::kSub, i32, {row, imm32(row_tile * 8)}),
                                   imm32(8)}),
                 expressions.emit(OpCode::kSub, i32, {col, imm32(col_tile * 8)})});
            const Operand index = expressions.emit(
                OpCode::kSelect, i32, {inside, tile_index, imm32(64)});
            emit_store(stage_address(name, index), value);
        };

        // Unpack this thread's fragment elements as f32 values.
        auto unpack_half = [&](const std::vector<std::string>& regs) {
            std::vector<Operand> elements;
            for (int local = 0; local < 8; ++local) {
                const Operand packed = operand_for(
                    regs[static_cast<std::size_t>(local / 2)], *environment, i32);
                Operand word = packed;
                if (local % 2 == 1)
                    word = expressions.emit(OpCode::kShiftRight, i32, {packed, imm32(16)});
                const Operand u16 = expressions.emit(OpCode::kConvert, Type::integer(16), {word});
                Operation bitcast;
                bitcast.opcode = OpCode::kConvert;
                bitcast.location = location;
                bitcast.attributes["bitcast"] = "true";
                const ValueId f16_id = builder.next_value();
                bitcast.results = {f16_id};
                bitcast.result_types = {Type::floating(16)};
                value_types[f16_id] = Type::floating(16);
                bitcast.operands = {u16};
                block->operations.push_back(std::move(bitcast));
                elements.push_back(expressions.emit(
                    OpCode::kConvert, f32,
                    {Operand::value_ref(f16_id, Type::floating(16))}));
            }
            return elements;
        };
        const std::vector<Operand> a_elements = unpack_half(a_regs);
        const std::vector<Operand> b_elements = unpack_half(b_regs);
        std::vector<Operand> d_elements;
        for (const std::string& reg : c_regs)
            d_elements.push_back(operand_for(reg, *environment, f32));

        std::vector<std::pair<Operand, Operand>> positions;
        for (int i = 0; i < 8; ++i) positions.push_back(element_row_col(lane, i));

        const std::string stage_a = "__cumetal_ptx_wmma_a";
        const std::string stage_b = "__cumetal_ptx_wmma_b";
        const std::string stage_c = "__cumetal_ptx_wmma_c";
        for (int row_tile = 0; row_tile < 2; ++row_tile) {
            for (int col_tile = 0; col_tile < 2; ++col_tile) {
                for (int i = 0; i < 8; ++i)
                    stage_element(stage_c, d_elements[static_cast<std::size_t>(i)],
                                  positions[static_cast<std::size_t>(i)].first,
                                  positions[static_cast<std::size_t>(i)].second,
                                  row_tile, col_tile);
                syncwarp();
                for (int inner_tile = 0; inner_tile < 2; ++inner_tile) {
                    for (int i = 0; i < 8; ++i) {
                        stage_element(stage_a, a_elements[static_cast<std::size_t>(i)],
                                      positions[static_cast<std::size_t>(i)].first,
                                      positions[static_cast<std::size_t>(i)].second,
                                      row_tile, inner_tile);
                        stage_element(stage_b, b_elements[static_cast<std::size_t>(i)],
                                      positions[static_cast<std::size_t>(i)].first,
                                      positions[static_cast<std::size_t>(i)].second,
                                      inner_tile, col_tile);
                    }
                    syncwarp();
                    Operation marker;
                    marker.opcode = OpCode::kCall;
                    marker.location = location;
                    marker.attributes["callee"] = "__cumetal_wmma_f32_mma_8x8";
                    marker.attributes["wmma_8x8"] = "f32";
                    marker.operands = {
                        stage_address(stage_c, imm32(0)),
                        stage_address(stage_a, imm32(0)),
                        stage_address(stage_b, imm32(0)),
                    };
                    block->operations.push_back(std::move(marker));
                    syncwarp();
                }
                for (int i = 0; i < 8; ++i) {
                    const auto& [row, col] = positions[static_cast<std::size_t>(i)];
                    const Operand row_ok = in_tile(row, row_tile);
                    const Operand col_ok = in_tile(col, col_tile);
                    const Operand inside = expressions.emit(
                        OpCode::kBitAnd, Type::predicate(), {row_ok, col_ok});
                    const Operand tile_index = expressions.emit(
                        OpCode::kAdd, i32,
                        {expressions.emit(OpCode::kMul, i32,
                                          {expressions.emit(OpCode::kSub, i32, {row, imm32(row_tile * 8)}),
                                           imm32(8)}),
                         expressions.emit(OpCode::kSub, i32, {col, imm32(col_tile * 8)})});
                    const Operand read_index = expressions.emit(
                        OpCode::kSelect, i32, {inside, tile_index, imm32(0)});
                    const Operand staged = emit_load(
                        stage_address(stage_c, read_index), f32);
                    d_elements[static_cast<std::size_t>(i)] = expressions.emit(
                        OpCode::kSelect, f32,
                        {inside, staged, d_elements[static_cast<std::size_t>(i)]});
                }
                syncwarp();
            }
        }

        const auto& results = instruction_results[&instruction];
        if (results.size() != destinations.size())
            return fail(&instruction, "wmma.mma result count mismatch");
        for (std::size_t d = 0; d < destinations.size(); ++d) {
            const ValueId dest_id = results[d];
            value_types[dest_id] = f32;
            Operation copy;
            copy.opcode = OpCode::kConvert;
            copy.location = location;
            copy.operands = {d_elements[d]};
            copy.results = {dest_id};
            copy.result_types = {f32};
            block->operations.push_back(std::move(copy));
            (*environment)[destinations[d]] = dest_id;
        }
        return true;
    }

    bool translate_instruction(Function* function, BasicBlock* block,
                               const Instruction& instruction,
                               std::unordered_map<std::string, ValueId>* environment) {
        const std::size_t begin = block->operations.size();
        unresolved_operands.clear();
        if (!translate_instruction_impl(function, block, instruction, environment)) return false;
        if (!unresolved_operands.empty()) {
            return fail(&instruction, "unresolved PTX operand '" + unresolved_operands.front() +
                                          "' in " + instruction.opcode);
        }
        for (std::size_t i = begin; i < block->operations.size(); ++i) {
            const auto& operation = block->operations[i];
            for (std::size_t j = 0; j < operation.results.size(); ++j) {
                const auto value = operation.results[j];
                const auto& imported = instruction_results.at(&instruction);
                if (std::find(imported.begin(), imported.end(), value) == imported.end()) continue;
                if (j >= operation.result_types.size() || !value_types.contains(value) ||
                    operation.result_types[j] != value_types.at(value))
                    return fail(&instruction, "internal PTX result contract mismatch for value %" +
                        std::to_string(value) + ": solved " + (value_types.contains(value) ? value_types.at(value).str() : "unknown") +
                        ", emitted " + (j < operation.result_types.size() ? operation.result_types[j].str() : "missing"));
            }
        }
        return true;
    }

    bool translate_instruction_impl(Function* function, BasicBlock* block,
                               const Instruction& instruction,
                               std::unordered_map<std::string, ValueId>* environment) {
        const std::string root = root_opcode(instruction.opcode);
        if (root == "bra" || root == "ret" || root == "exit" || root == "trap") {
            return true;
        }
        if (printf_scaffold_lines.contains(instruction.line)) return true;
        if (!instruction.supported) {
            return fail(&instruction, "unsupported PTX opcode '" + instruction.opcode + "'");
        }

        if (address_cancellation_applied || address_alignment_applied) {
            // This function now contains real integer differences where the
            // provisional graph contained pointer-shaped values. A scalar
            // spill/reload or opaque arithmetic must not regain pointer-ness
            // through the memory emitter's fallback cast.
            std::optional<std::size_t> address;
            if (root == "ld" || root == "atom" || root == "cvta") address = 1;
            else if (root == "st" || root == "red") address = 0;
            if (address && *address < instruction.operands.size()) {
                const auto source = environment->find(first_register(instruction.operands[*address]));
                if (source != environment->end() && value_types.contains(source->second)) {
                    const auto& type = value_types.at(source->second);
                    const bool parameter_value = starts_with(instruction.opcode, "ld.param") &&
                                                 type.kind == TypeKind::kAggregate;
                    if (!type.is_pointer() && !parameter_value)
                        return fail(&instruction, "memory address requires proven pointer provenance after cancellation");
                }
            }
        }

        Operation operation;
        operation.location = {.file = result.module.source_name,
                              .line = static_cast<std::uint32_t>(std::max(0, instruction.line))};
        operation.attributes["ptx_opcode"] = instruction.opcode;
        // A runtime-guarded private store carries the depot cells its guard
        // checks, so later pointer-field proofs can treat it as disjoint too.
        if (starts_with(instruction.opcode, "st.local")) {
            if (const auto guarded = guarded_stores.find(instruction.line);
                guarded != guarded_stores.end()) {
                operation.attributes["private_guard_cells"] = guarded->second.attribute();
            }
        }
        if (instruction.opcode.find(".f64") != std::string::npos) {
            operation.attributes["fp64_mode"] =
                result.module.attributes.at("fp64_mode");
            result.module.semantic_quality = SemanticQuality::kSemanticEmulation;
            const std::string caveat =
                "FP64 uses raw binary64 storage with the selected software ALU mode";
            if (std::find(result.module.semantic_caveats.begin(),
                          result.module.semantic_caveats.end(), caveat) ==
                result.module.semantic_caveats.end()) {
                result.module.semantic_caveats.push_back(caveat);
            }
        }
        operation.results = instruction_results[&instruction];
        for (ValueId value : operation.results) {
            operation.result_types.push_back(value_types[value]);
        }

        const std::vector<std::string> destinations = ssa_destinations(instruction);
        const auto source_operand = [&](std::size_t index, const Type& fallback = Type::integer(32)) {
            return index < instruction.operands.size()
                       ? operand_for(instruction.operands[index], *environment, fallback)
                       : Operand::immediate("0", fallback);
        };
        detail::PtxValueBuilder expressions(builder, *block, value_types, operation.location);
        const auto bit_container_of = [&](Operand input, const Type& expected) {
            return expressions.bit_container(std::move(input), expected);
        };
        const auto bit_container_operand = [&](std::size_t index, const Type& expected) {
            return bit_container_of(source_operand(index, expected), expected);
        };
        const auto memory_address_operand = [&](std::size_t index,
                                                AddressSpace address_space) {
            // PTX memory operands are byte addresses. In particular, a load's
            // result may itself be a pointer whose space is resolved later.
            // Copying that provisional type into an address cast would leave a
            // stale nested generic pointer after legalization. Keep the address
            // byte-typed; Metal loads/stores form their typed dereference from
            // the resolved value type and the address's actual storage space.
            const Type fallback_pointer = Type::pointer(Type::integer(8), address_space);
            Operand base = source_operand(index, fallback_pointer);
            if (index >= instruction.operands.size()) return base;
            if (base.type.is_pointer() &&
                base.type.address_space != AddressSpace::kNone &&
                !(base.type == fallback_pointer)) {
                Type pointer_type = fallback_pointer;
                pointer_type.address_space = base.type.address_space;
                Operation cast;
                cast.opcode = OpCode::kAddressSpaceCast;
                cast.location = operation.location;
                cast.operands = {base};
                const ValueId pointer = builder.next_value();
                cast.results = {pointer};
                cast.result_types = {pointer_type};
                value_types[pointer] = pointer_type;
                block->operations.push_back(std::move(cast));
                base = Operand::value_ref(pointer, pointer_type);
            }
            const std::int64_t byte_offset =
                memory_operand_offset(instruction.operands[index]);
            if ((root == "atom" || root == "red") && base.type == Type::integer(64) && address_space != AddressSpace::kNone) {
                // PTX addresses loaded from by-value records and constant
                // symbols are raw 64-bit addresses. Preserve their SSA type
                // and express the space-specific interpretation as a real cast.
                base = expressions.emit(OpCode::kConvert, fallback_pointer, {base},
                                        {{"pointer_integer", "true"}});
            }
            if (byte_offset == 0) return base;
            // A raw 64-bit address (say, a pointer reloaded from a stack cell)
            // stays an integer, exactly as it is without a displacement.
            // Relabelling the SSA value as a pointer would contradict its
            // definition. The Metal backend reads it as device memory, and
            // refuses that where a private pointer can become an integer.
            if (base.kind == OperandKind::kValue && base.type == Type::integer(64))
                return expressions.emit(OpCode::kAdd, Type::integer(64),
                    {base, Operand::immediate(std::to_string(byte_offset), Type::integer(64))});
            if (!base.type.is_pointer()) base.type = fallback_pointer;
            Operation offset;
            offset.opcode = OpCode::kPointerOffset;
            offset.location = operation.location;
            offset.operands = {
                base,
                Operand::immediate(std::to_string(byte_offset), Type::integer(64)),
            };
            offset.attributes["offset_unit"] = "bytes";
            const ValueId pointer = builder.next_value();
            offset.results = {pointer};
            offset.result_types = {base.type};
            value_types[pointer] = base.type;
            block->operations.push_back(std::move(offset));
            return Operand::value_ref(pointer, base.type);
        };

        if (root == "wmma") {
            return translate_wmma(block, instruction, environment, destinations,
                                  operation.location);
        }
        if (root == "mma") {
            return translate_mma_sync(block, instruction, environment,
                                      destinations, operation.location);
        }
        if (root == "ldmatrix") {
            return translate_ldmatrix(block, instruction, environment,
                                      destinations, operation.location);
        }

        if (root == "mov" && destinations.size() == 1 &&
            instruction.operands.size() >= 2) {
            std::string parameter =
                parameter_name_from_operand(instruction.operands[1]);
            const std::string source_register =
                first_register(instruction.operands[1]);
            if (!source_register.empty()) {
                const auto source_value = environment->find(source_register);
                if (source_value != environment->end()) {
                    const auto alias = aggregate_parameter_addresses.find(
                        source_value->second);
                    if (alias != aggregate_parameter_addresses.end()) {
                        parameter = alias->second;
                    }
                }
            }
            const auto parameter_value = parameter_values.find(parameter);
            const auto parameter_type = parameter_types.find(parameter);
            if (parameter_value != parameter_values.end() &&
                parameter_type != parameter_types.end() &&
                parameter_type->second.kind == TypeKind::kAggregate) {
                if (!instruction.predicate.empty()) {
                    return fail(&instruction,
                                "predicated aggregate parameter address moves are unsupported");
                }
                if (!source_register.empty()) {
                    const auto source = environment->find(source_register);
                    if (source == environment->end() || value_types.at(source->second) != operation.result_types.front())
                        return fail(&instruction, "aggregate address copy disagrees with its resolved SSA source contract");
                    // Copy the reaching aggregate/address. Reinitializing from
                    // parameter_value would discard writes to a private copy.
                    operation.opcode = OpCode::kConvert;
                    operation.operands = {Operand::value_ref(source->second, value_types.at(source->second))};
                    const auto provenance = function->pointer_provenance.find(source->second);
                    if (provenance != function->pointer_provenance.end())
                        function->pointer_provenance[operation.results.front()] = provenance->second;
                    block->operations.push_back(std::move(operation));
                    (*environment)[destinations.front()] = instruction_results.at(&instruction).front();
                    return true;
                }
                // Most aggregate parameter-address idioms only feed ld.param;
                // those retain the aggregate SSA value so CFG block arguments
                // keep their established type. Clang uses ld/st.local when a
                // by-value parameter is mutated, which requires an addressable
                // private copy instead.
                if (operation.result_types.front().kind == TypeKind::kAggregate) {
                    operation.opcode = OpCode::kParameter;
                    operation.operands = {Operand::value_ref(
                        parameter_value->second, parameter_type->second)};
                    operation.result_types = {parameter_type->second};

                    aggregate_parameter_addresses[operation.results.front()] =
                        parameter;
                    block->operations.push_back(std::move(operation));
                    (*environment)[destinations.front()] =
                        instruction_results[&instruction].front();
                    return true;
                }

                const Type pointer_type = Type::pointer(
                    parameter_type->second, AddressSpace::kPrivate);
                if (operation.result_types.front() != pointer_type)
                    return fail(&instruction, "aggregate address materialization disagrees with its resolved SSA contract");
                operation.opcode = OpCode::kAlloca;

                std::size_t alignment = 1;
                for (const auto& candidate : entry->params) {
                    if (candidate.name == parameter) {
                        alignment = candidate.alignment;
                        break;
                    }
                }
                operation.attributes["alignment"] = std::to_string(alignment);
                const ValueId address = operation.results.front();
                block->operations.push_back(std::move(operation));

                Operation initialize;
                initialize.opcode = OpCode::kStore;
                initialize.operands = {
                    Operand::value_ref(address, pointer_type),
                    Operand::value_ref(parameter_value->second,
                                       parameter_type->second),
                };
                initialize.attributes["alignment"] = std::to_string(alignment);
                initialize.location = {
                    .file = result.module.source_name,
                    .line = static_cast<std::uint32_t>(std::max(0, instruction.line)),
                };
                block->operations.push_back(std::move(initialize));
                function->pointer_provenance[address] = {
                    .base_kind = PointerBaseKind::kAllocation,
                    .base_name = parameter,
                    .known_byte_offset = 0,
                    .alignment = static_cast<std::uint32_t>(alignment),
                };
                aggregate_parameter_addresses[address] = parameter;
                (*environment)[destinations.front()] = address;
                return true;
            }
            if (parameter_value != parameter_values.end() &&
                parameter_type != parameter_types.end() &&
                parameter_type->second.is_pointer()) {
                if (!instruction.predicate.empty()) {
                    return fail(&instruction,
                                "predicated pointer parameter moves are unsupported");
                }
                // Clang represents the address of a pointer-valued PTX
                // parameter with `mov`, then may select between those addresses
                // before an indirect `ld.param`. CuMetal arguments already hold
                // the loaded pointer value, so retain the SSA relationship to
                // the argument rather than lowering the parameter name to a
                // disconnected symbolic pointer.
                operation.opcode = OpCode::kParameter;
                operation.operands = {Operand::value_ref(
                    parameter_value->second, parameter_type->second)};
                operation.result_types = {parameter_type->second};
                operation.attributes["parameter"] = parameter;

                const auto provenance =
                    function->pointer_provenance.find(parameter_value->second);
                if (provenance != function->pointer_provenance.end()) {
                    function->pointer_provenance[operation.results.front()] =
                        provenance->second;
                }
                block->operations.push_back(std::move(operation));
                (*environment)[destinations.front()] =
                    instruction_results[&instruction].front();
                return true;
            }
        }

        if (instruction.opcode == "mov.b32" &&
            std::any_of(instruction.operands.begin(), instruction.operands.end(),
                        [](const std::string& operand) { return operand.find('{') != std::string::npos; })) {
            if (instruction.operands.size() != 2 || !instruction.predicate.empty()) {
                return fail(&instruction, "mov.b32 tuples require two operands and no predicate");
            }
            const bool unpack = instruction.operands[0].find('{') != std::string::npos;
            const std::string tuple = trim(instruction.operands[unpack ? 0 : 1]);
            const auto comma = tuple.find(',');
            if (tuple.size() < 5 || tuple.front() != '{' || tuple.back() != '}' ||
                comma == std::string::npos || tuple.find(',', comma + 1) != std::string::npos) {
                return fail(&instruction, "mov.b32 currently requires exactly two 16-bit tuple lanes");
            }
            const std::vector<std::string> lanes = {
                trim(tuple.substr(1, comma - 1)),
                trim(tuple.substr(comma + 1, tuple.size() - comma - 2)),
            };
            for (const auto& lane : lanes) {
                if (unpack && lane == "_") continue;
                const auto contract = register_contract(lane);
                if (lane.empty() || lane != first_register(lane) ||
                    !contract || contract->bit_width != 16) {
                    return fail(&instruction, "mov.b32 tuple lanes must be 16-bit registers (or unpack sinks)");
                }
            }
            if (destinations.empty() || (unpack && lanes[0] == lanes[1])) {
                return fail(&instruction, "mov.b32 tuple needs distinct non-sink destinations");
            }
            const Type u16 = Type::integer(16), u32 = Type::integer(32);
            if (!unpack) {
                const auto contract = destinations.empty() ? std::nullopt : register_contract(destinations[0]);
                if (destinations.size() != 1 || !contract || contract->bit_width != 32) {
                    return fail(&instruction, "mov.b32 tuple packing requires a 32-bit scalar destination");
                }
                const Operand low = bit_container_of(operand_for(lanes[0], *environment, u16), u16);
                const Operand high = bit_container_of(operand_for(lanes[1], *environment, u16), u16);
                if (!(low.type == u16) || !(high.type == u16)) {
                    return fail(&instruction, "mov.b32 tuple source values must contain 16 bits");
                }
                const Operand low32 = expressions.emit(OpCode::kConvert, u32, {low});
                const Operand high32 = expressions.emit(OpCode::kConvert, u32, {high});
                const Operand shifted = expressions.emit(OpCode::kShiftLeft, u32,
                    {high32, Operand::immediate("16", u32)});
                operation.opcode = OpCode::kBitOr;
                operation.result_types = {u32};
                operation.operands = {low32, shifted};

                block->operations.push_back(std::move(operation));
                (*environment)[destinations[0]] = instruction_results[&instruction][0];
            } else {
                const Operand packed = bit_container_operand(1, u32);
                if (!(packed.type == u32)) {
                    return fail(&instruction, "mov.b32 tuple unpacking requires a 32-bit source value");
                }
                std::size_t result_index = 0;
                for (std::size_t lane = 0; lane < 2; ++lane) {
                    if (lanes[lane] == "_") continue;
                    const Operand selected = lane == 0 ? packed : expressions.emit(OpCode::kShiftRight, u32,
                        {packed, Operand::immediate("16", u32)});
                    Operation extract;
                    extract.opcode = OpCode::kConvert;
                    extract.location = operation.location;
                    const ValueId result_value = instruction_results[&instruction][result_index++];
                    extract.results = {result_value};
                    extract.result_types = {u16};
                    extract.operands = {selected};
                    block->operations.push_back(std::move(extract));
                    (*environment)[lanes[lane]] = result_value;
                }
            }
            return true;
        }
        if (root == "txq" || root == "suq") {
            // Texture/surface dimension queries read the width/height/depth
            // u64 fields of the public descriptor ABI (data, width, height,
            // depth at byte offsets 8/16/24) and truncate to b32, matching
            // the legacy lowering. Other query kinds stay unsupported.
            if (!instruction.predicate.empty()) {
                return fail(&instruction, "predicated texture/surface dimension query is unsupported");
            }
            if (!instruction.opcode.ends_with(".b32")) {
                return fail(&instruction, root + " currently supports only .b32 queries");
            }
            std::int64_t field_offset = -1;
            if (instruction.opcode == root + ".width.b32") {
                field_offset = 8;
            } else if (instruction.opcode == root + ".height.b32") {
                field_offset = 16;
            } else if (instruction.opcode == root + ".depth.b32") {
                field_offset = 24;
            } else {
                return fail(&instruction, root + " currently supports only width, height, and depth queries");
            }
            if (destinations.size() != 1 || instruction.operands.size() != 2) {
                return fail(&instruction, root + " requires a destination and an object operand");
            }
            if (memory_operand_offset(instruction.operands[1]) != 0) {
                return fail(&instruction, root + " requires an unoffset object operand");
            }
            const std::string object_register = first_register(instruction.operands[1]);
            const auto object_found = environment->find(object_register);
            if (object_found == environment->end() ||
                !value_types.contains(object_found->second) ||
                !value_types.at(object_found->second).is_pointer()) {
                return fail(&instruction, root + " requires a proven descriptor pointer operand");
            }
            const Type object_type = value_types.at(object_found->second);
            const Operand object_operand =
                Operand::value_ref(object_found->second, object_type);

            Operation address_op;
            address_op.opcode = OpCode::kPointerOffset;
            address_op.location = operation.location;
            const ValueId field_address = builder.next_value();
            address_op.results = {field_address};
            address_op.result_types = {object_type};
            address_op.operands = {object_operand,
                                   Operand::immediate(std::to_string(field_offset),
                                                      Type::integer(64))};
            address_op.attributes["offset_unit"] = "bytes";
            address_op.attributes["ptx_opcode"] = instruction.opcode;
            value_types[field_address] = object_type;
            block->operations.push_back(std::move(address_op));

            Operation load_op;
            load_op.opcode = OpCode::kLoad;
            load_op.location = operation.location;
            const ValueId field_value = builder.next_value();
            load_op.results = {field_value};
            load_op.result_types = {Type::integer(64)};
            load_op.operands = {Operand::value_ref(field_address, object_type)};
            load_op.attributes["memory_bit_width"] = "64";
            load_op.attributes["alignment"] = "8";
            load_op.attributes["ptx_opcode"] = instruction.opcode;
            value_types[field_value] = Type::integer(64);
            block->operations.push_back(std::move(load_op));

            operation.opcode = OpCode::kConvert;
            operation.results = {instruction_results[&instruction][0]};
            operation.result_types = {Type::integer(32)};
            operation.operands = {Operand::value_ref(field_value, Type::integer(64))};
            block->operations.push_back(std::move(operation));
            (*environment)[destinations[0]] = instruction_results[&instruction][0];
            return true;
        }
        if (root == "mov" && instruction.opcode.find(".b64") != std::string::npos &&
            destinations.size() == 2 && instruction.operands.size() >= 2) {
            if (!instruction.predicate.empty()) {
                return fail(&instruction, "predicated b64 tuple unpack is unsupported");
            }
            // `mov.b64 {lo, hi}, %rdN` splits the 64 bits of the register. The
            // register may hold a double -- NVPTX shuffles an f64 accumulator by
            // splitting it into two 32-bit halves -- so read it through its bit
            // container. Shifting the float value directly emitted `shr` on an
            // f64 and a float-to-int `trunc` for each half, which Metal rejected
            // as an ambiguous call.
            const Operand packed =
                bit_container_of(source_operand(1, Type::integer(64)), Type::integer(64));
            operation.opcode = OpCode::kConvert;
            operation.results = {instruction_results[&instruction][0]};
            operation.result_types = {Type::integer(32)};
            operation.operands = {packed};

            block->operations.push_back(std::move(operation));

            Operation shift;
            shift.opcode = OpCode::kShiftRight;
            shift.location = {.file = result.module.source_name,
                              .line = static_cast<std::uint32_t>(
                                  std::max(0, instruction.line))};
            const ValueId shifted = builder.next_value();
            shift.results = {shifted};
            shift.result_types = {Type::integer(64)};
            shift.operands = {packed, Operand::immediate("32", Type::integer(64))};
            value_types[shifted] = Type::integer(64);
            block->operations.push_back(std::move(shift));

            Operation high;
            high.opcode = OpCode::kConvert;
            high.location = {.file = result.module.source_name,
                             .line = static_cast<std::uint32_t>(
                                 std::max(0, instruction.line))};
            high.results = {instruction_results[&instruction][1]};
            high.result_types = {Type::integer(32)};
            high.operands = {Operand::value_ref(shifted, Type::integer(64))};
            block->operations.push_back(std::move(high));
            (*environment)[destinations[0]] = instruction_results[&instruction][0];
            (*environment)[destinations[1]] = instruction_results[&instruction][1];
            return true;
        }
        if (root == "mov" && instruction.opcode.find(".b64") != std::string::npos &&
            destinations.size() == 1 && instruction.operands.size() >= 2 &&
            instruction.operands.front().find('{') != std::string::npos &&
            instruction.operands.front().find(',') != std::string::npos) {
            // Clang uses an anonymous inline-assembly temporary for one half of
            // a tuple, for example `{tmp, %r7}`. The parser intentionally only
            // assigns SSA values to `%` registers, so recover whether the sole
            // named destination is the low or high 32-bit half here.
            if (!instruction.predicate.empty()) {
                return fail(&instruction, "predicated partial b64 tuple unpack is unsupported");
            }
            const std::string& tuple = instruction.operands.front();
            const std::size_t comma = tuple.find(',');
            const bool named_high = tuple.find('%') > comma;
            const Operand packed = source_operand(1, Type::integer(64));
            Operand selected = packed;
            if (named_high) {
                Operation shift;
                shift.opcode = OpCode::kShiftRight;
                shift.location = operation.location;
                shift.operands = {packed,
                                  Operand::immediate("32", Type::integer(64))};
                const ValueId shifted = builder.next_value();
                shift.results = {shifted};
                shift.result_types = {Type::integer(64)};
                value_types[shifted] = Type::integer(64);
                block->operations.push_back(std::move(shift));
                selected = Operand::value_ref(shifted, Type::integer(64));
            }
            operation.opcode = OpCode::kConvert;
            operation.result_types = {Type::integer(32)};
            operation.operands = {selected};

            block->operations.push_back(std::move(operation));
            (*environment)[destinations.front()] =
                instruction_results[&instruction].front();
            return true;
        }
        if (root == "mov" && instruction.opcode.find(".b64") != std::string::npos &&
            destinations.size() == 1 && instruction.operands.size() >= 2) {
            const std::vector<std::string> parts = registers_in(instruction.operands[1]);
            if (parts.size() == 2) {
                if (!instruction.predicate.empty()) {
                    return fail(&instruction, "predicated b64 tuple pack is unsupported");
                }
                const Operand low = operand_for(parts[0], *environment, Type::integer(32));
                const Operand high = operand_for(parts[1], *environment, Type::integer(32));
                const auto widen = [&](const Operand& input) {
                    Operation conversion;
                    conversion.opcode = OpCode::kConvert;
                    conversion.location = operation.location;
                    conversion.operands = {input};
                    const ValueId value = builder.next_value();
                    conversion.results = {value};
                    conversion.result_types = {Type::integer(64)};
                    value_types[value] = Type::integer(64);
                    block->operations.push_back(std::move(conversion));
                    return Operand::value_ref(value, Type::integer(64));
                };
                const Operand low64 = widen(low);
                const Operand high64 = widen(high);
                Operation shift;
                shift.opcode = OpCode::kShiftLeft;
                shift.location = operation.location;
                shift.operands = {high64,
                                  Operand::immediate("32", Type::integer(64))};
                const ValueId shifted = builder.next_value();
                shift.results = {shifted};
                shift.result_types = {Type::integer(64)};
                value_types[shifted] = Type::integer(64);
                block->operations.push_back(std::move(shift));
                operation.opcode = OpCode::kBitOr;
                operation.result_types = {Type::integer(64)};

                operation.operands = {
                    low64, Operand::value_ref(shifted, Type::integer(64))};
                block->operations.push_back(std::move(operation));
                (*environment)[destinations[0]] = instruction_results[&instruction][0];
                return true;
            }
        }

        if ((starts_with(instruction.opcode, "st.param") || starts_with(instruction.opcode, "ld.param")) &&
            memory_vector_width(instruction.opcode) != 1)
            return fail(&instruction, "unsupported or malformed vector PTX parameter transfer");
        if (starts_with(instruction.opcode, "st.param")) {
            if (instruction.operands.size() < 2) {
                return fail(&instruction, "malformed st.param instruction");
            }
            const std::string name = parameter_name_from_operand(instruction.operands[0]);
            if (name.empty()) return fail(&instruction, "call parameter slot has no name");
            const Type store_type = ptx_scalar_type(instruction.opcode);
            const Operand stored = expressions.low_integer_bits(source_operand(1, store_type), store_type);
            const auto checked_offset = parameter_slot_offset(instruction.operands[0], name);
            if (!checked_offset) return fail(&instruction, "invalid PTX parameter slot byte offset");
            const std::int64_t byte_offset = *checked_offset;
            if (byte_offset < 0) {
                return fail(&instruction,
                            "PTX call parameter slot has a negative byte offset");
            }
            const bool is_return_slot = std::any_of(
                entry->return_params.begin(), entry->return_params.end(),
                [&](const cumetal::ptx::Parameter& parameter) {
                    return parameter.name == name;
                });
            if (is_return_slot) {
                if (entry->return_params.size() != 1) {
                    return fail(&instruction,
                                "typed PTX device calls support at most one return value");
                }
                const Type return_type =
                    parameter_type(entry->return_params.front());
                if (return_type.kind == TypeKind::kAggregate) {
                    function_return_fields[byte_offset] = stored;
                } else {
                    if (byte_offset != 0) {
                        return fail(&instruction,
                                    "scalar PTX device return has a nonzero byte offset");
                    }
                    function_return = stored;
                }
            } else {
                call_parameter_slot_fields[name][byte_offset] = stored;
                if (byte_offset == 0) call_parameter_slots[name] = stored;
            }
            return true;
        } else if (starts_with(instruction.opcode, "ld.param")) {
            const auto memory_type = ptx_scalar_type(instruction.opcode);
            if (operation.result_types.size() == 1 && memory_type.kind == TypeKind::kInteger &&
                operation.result_types.front().kind == TypeKind::kInteger &&
                operation.result_types.front().bit_width > memory_type.bit_width)
                operation.result_types.front() = memory_type;
            if (instruction.operands.size() < 2 || operation.results.empty()) {
                return fail(&instruction, "malformed ld.param instruction");
            }
            std::string name = parameter_name_from_operand(instruction.operands[1]);
            const std::string base_register =
                first_register(instruction.operands[1]);
            if (!base_register.empty()) {
                const auto base_value = environment->find(base_register);
                if (base_value != environment->end()) {
                    const auto parameter_address =
                        aggregate_parameter_addresses.find(base_value->second);
                    if (parameter_address != aggregate_parameter_addresses.end() &&
                        value_types.at(base_value->second).kind == TypeKind::kAggregate) {
                        name = parameter_address->second;
                    }
                }

            }
            const auto argument = parameter_values.find(name);
            if (argument == parameter_values.end()) {
                const auto returned = environment->find(return_slot_key(name));
                if (returned == environment->end()) {
                    const auto indirect = environment->find(base_register);
                    if (indirect == environment->end()) {
                        return fail(&instruction,
                                    "unknown kernel or call parameter '" + name + "'");
                    }
                    const auto& indirect_type = value_types.at(indirect->second);
                    if (indirect_type.kind == TypeKind::kAggregate) {
                        // A join may choose between different aggregate
                        // parameters of the same layout. Read the reaching SSA
                        // aggregate, not a cached parameter name.
                        const auto offset = memory_operand_offset(instruction.operands[1]);
                        const auto size = type_size(operation.result_types.front());
                        if (offset < 0 || size == 0 || indirect_type.elements.empty() ||
                            type_size(indirect_type.elements.front()) != size || offset % size != 0 ||
                            static_cast<std::uint64_t>(offset / size) >= indirect_type.elements.size())
                            return fail(&instruction, "indirect aggregate PTX parameter load is not an aligned field");
                        operation.opcode = OpCode::kAggregateExtract;
                        operation.operands = {Operand::value_ref(indirect->second, indirect_type),
                            Operand::immediate(std::to_string(offset / size), Type::integer(32))};
                    } else if (indirect_type.is_pointer() && indirect_type.pointee() &&
                               indirect_type.pointee()->kind == TypeKind::kAggregate) {
                        const auto offset = memory_operand_offset(instruction.operands[1]);
                        const auto size = type_size(operation.result_types.front());
                        // An aggregate pointee describes storage, not the current
                        // position of a computed address. A byte-copy loop may
                        // use base+8+index followed by a -8 displacement.
                        const bool object_base = aggregate_parameter_addresses.contains(indirect->second);
                        if (size == 0 || (object_base && (offset < 0 ||
                            static_cast<std::uint64_t>(offset) + size > type_size(*indirect_type.pointee()))))
                            return fail(&instruction, "indirect private aggregate parameter load exceeds the object");
                        operation.opcode = OpCode::kLoad;
                        operation.operands = {memory_address_operand(1, indirect_type.address_space)};
                        operation.attributes["memory_bit_width"] = std::to_string(ptx_scalar_type(instruction.opcode).bit_width);
                        operation.attributes["alignment"] = "1";
                        if (has_signed_integer_type(instruction.opcode)) operation.attributes["signed"] = "true";
                    } else if (!indirect_type.is_pointer()) {
                        return fail(&instruction, "indirect PTX parameter load requires an aggregate or pointer");
                    } else {
                        // Clang may select between addresses of pointer-valued PTX
                        // parameters and then load through the selected param-space
                        // address. Parameter operands already denote their loaded
                        // SSA values in CuMetal IR, so the selected value is the
                        // pointer itself and this ld.param is an exact typed copy.
                        operation.opcode = OpCode::kConvert;
                        operation.operands.push_back(Operand::value_ref(
                            indirect->second, value_types.at(indirect->second)));
                        operation.result_types.front() = value_types.at(indirect->second);

                        const auto provenance =
                            function->pointer_provenance.find(indirect->second);
                        if (provenance != function->pointer_provenance.end()) {
                            function->pointer_provenance[operation.results.front()] =
                                provenance->second;
                        }
                    }
                } else {
                    const Operand returned_value = Operand::value_ref(returned->second, value_types.at(returned->second));
                    if (returned_value.type.kind == TypeKind::kAggregate) {
                        const Type& aggregate_type = returned_value.type;
                        const auto checked_offset = parameter_slot_offset(instruction.operands[1], name);
                        if (!checked_offset) return fail(&instruction, "invalid PTX return slot byte offset");
                        const std::int64_t byte_offset = *checked_offset;
                        const std::uint32_t loaded_size =
                            type_size(operation.result_types.front());
                        // A scalar load wider than the field it starts at reads
                        // a run of consecutive scalar fields as one word (an
                        // i64 over a u32 pair; a b16 over a .b8[2] return such
                        // as Eigen::half). Rebuild the word little-endian from
                        // the fields' bits; it must cover the run exactly.
                        std::size_t first_field = aggregate_type.elements.size();
                        std::size_t run_end = 0;
                        {
                            std::int64_t cursor = 0;
                            for (std::size_t i = 0; i < aggregate_type.elements.size(); ++i) {
                                if (cursor == byte_offset) { first_field = i; break; }
                                cursor += static_cast<std::int64_t>(type_size(aggregate_type.elements[i]));
                            }
                            std::uint32_t run_bytes = 0;
                            run_end = first_field;
                            const Type& loaded_type = operation.result_types.front();
                            const bool scalar_load =
                                (loaded_type.kind == TypeKind::kInteger ||
                                 loaded_type.kind == TypeKind::kFloat) && loaded_size <= 8;
                            // Natural alignment, as PTX requires of ld.param.
                            if (scalar_load && first_field < aggregate_type.elements.size() &&
                                type_size(aggregate_type.elements[first_field]) < loaded_size &&
                                byte_offset % static_cast<std::int64_t>(loaded_size) == 0) {
                                while (run_end < aggregate_type.elements.size() && run_bytes < loaded_size) {
                                    const Type& field = aggregate_type.elements[run_end];
                                    if (field.kind != TypeKind::kInteger && field.kind != TypeKind::kFloat)
                                        break;
                                    run_bytes += type_size(field);
                                    ++run_end;
                                }
                            }
                            if (run_end <= first_field + 1 || run_bytes != loaded_size)
                                run_end = 0;
                        }
                        if (run_end != 0) {
                            const Type wide_type = Type::integer(loaded_size * 8);
                            Operand word;
                            bool have_word = false;
                            std::int64_t shift = 0;
                            for (std::size_t i = first_field; i < run_end; ++i) {
                                const Type& field = aggregate_type.elements[i];
                                const std::uint32_t bytes = type_size(field);
                                Operand piece = expressions.emit(OpCode::kAggregateExtract, field,
                                    {returned_value, Operand::immediate(std::to_string(i), Type::integer(32))});
                                piece = expressions.bit_container(piece, Type::integer(bytes * 8));
                                piece = expressions.emit(OpCode::kConvert, wide_type, {piece});
                                if (shift != 0) {
                                    piece = expressions.emit(OpCode::kShiftLeft, wide_type,
                                        {piece, Operand::immediate(std::to_string(shift * 8), wide_type)});
                                }
                                if (!have_word) {
                                    word = piece;
                                    have_word = true;
                                } else {
                                    word = expressions.emit(OpCode::kBitOr, wide_type, {word, piece});
                                }
                                shift += bytes;
                            }
                            operation.opcode = OpCode::kConvert;
                            operation.operands = {word};
                            if (!(operation.result_types.front() == wide_type))
                                operation.attributes["bitcast"] = "true";
                        } else {
                            if (byte_offset < 0 || loaded_size == 0 ||
                                aggregate_type.elements.empty() ||
                                type_size(aggregate_type.elements.front()) != loaded_size ||
                                byte_offset % loaded_size != 0 ||
                                static_cast<std::uint64_t>(byte_offset / loaded_size) >=
                                    aggregate_type.elements.size()) {
                                return fail(
                                    &instruction,
                                    "aggregate PTX call return load is not an aligned field");
                            }
                            operation.opcode = OpCode::kAggregateExtract;
                            operation.operands.push_back(returned_value);
                            operation.operands.push_back(Operand::immediate(
                                std::to_string(byte_offset / loaded_size),
                                Type::integer(32)));
                        }
                    } else {
                        operation.opcode = OpCode::kConvert;
                        operation.operands.push_back(returned_value);
                        if (starts_with(instruction.opcode, "ld.param.b64") &&
                            returned_value.type == Type::floating(32)) {
                            operation.result_types.front() = Type::floating(32);

                        } else if (!(returned_value.type ==
                                     operation.result_types.front())) {
                            operation.attributes["bitcast"] = "true";
                        }
                    }
                }
            } else {
                const Type& argument_type = parameter_types[name];
                if (argument_type.kind == TypeKind::kAggregate) {
                    const auto checked_offset = parameter_slot_offset(instruction.operands[1], base_register.empty() ? name : base_register);
                    if (!checked_offset) return fail(&instruction, "invalid PTX parameter slot byte offset");
                    const std::int64_t byte_offset = *checked_offset;
                    const std::uint32_t loaded_size =
                        type_size(operation.result_types.front());
                    const Type memory_type = ptx_scalar_type(instruction.opcode);
                    const std::uint32_t memory_bytes = type_size(memory_type);
                    const bool packed_words = std::all_of(argument_type.elements.begin(), argument_type.elements.end(),
                        [](const Type& field) { return field == Type::integer(32); });
                    if (packed_words && memory_type.kind == TypeKind::kInteger && memory_bytes < 4 &&
                        memory_bytes != 0 && byte_offset >= 0 && byte_offset % memory_bytes == 0 &&
                        static_cast<std::uint64_t>(byte_offset) + memory_bytes <= type_size(argument_type)) {
                        const Operand aggregate = Operand::value_ref(argument->second, argument_type);
                        Operand bits = expressions.emit(OpCode::kAggregateExtract, Type::integer(32),
                            {aggregate, Operand::immediate(std::to_string(byte_offset / 4), Type::integer(32))});
                        bits = expressions.emit(OpCode::kShiftRight, Type::integer(32),
                            {bits, Operand::immediate(std::to_string((byte_offset % 4) * 8), Type::integer(32))});
                        bits = expressions.emit(OpCode::kBitAnd, Type::integer(32),
                            {bits, Operand::immediate(memory_bytes == 1 ? "255" : "65535", Type::integer(32))});
                        if (has_signed_integer_type(instruction.opcode))
                            bits = expressions.emit(OpCode::kConvert, memory_type, {bits});
                        operation.opcode = OpCode::kConvert;
                        operation.operands = {bits};
                        if (has_signed_integer_type(instruction.opcode)) operation.attributes["signed_input"] = "true";
                    } else if (loaded_size == 8 && byte_offset >= 0 && byte_offset % 8 == 0 &&
                        static_cast<std::uint64_t>(byte_offset) + 8 <= type_size(argument_type) &&
                        std::all_of(argument_type.elements.begin(), argument_type.elements.end(),
                            [](const Type& field) { return field == Type::integer(32); })) {
                        const Operand aggregate = Operand::value_ref(argument->second, argument_type);
                        const auto word = [&](std::int64_t index) {
                            const Operand value = expressions.emit(OpCode::kAggregateExtract, Type::integer(32),
                                {aggregate, Operand::immediate(std::to_string(index), Type::integer(32))});
                            return expressions.emit(OpCode::kConvert, Type::integer(64), {value});
                        };
                        const Operand low = word(byte_offset / 4);
                        const Operand high = expressions.emit(OpCode::kShiftLeft, Type::integer(64),
                            {word(byte_offset / 4 + 1), Operand::immediate("32", Type::integer(64))});
                        const Operand combined = expressions.emit(OpCode::kBitOr, Type::integer(64), {low, high});
                        operation.opcode = OpCode::kConvert;
                        operation.operands = {combined};
                        if (operation.result_types.front().is_pointer())
                            operation.attributes["pointer_integer"] = "true";
                    } else {
                    if (byte_offset < 0 || loaded_size == 0 ||
                        argument_type.elements.empty() ||
                        type_size(argument_type.elements.front()) != loaded_size ||
                        byte_offset % loaded_size != 0 ||
                        static_cast<std::uint64_t>(byte_offset / loaded_size) >=
                            argument_type.elements.size()) {
                        return fail(&instruction,
                                    "aggregate PTX parameter load is not an aligned field");
                    }
                    operation.opcode = OpCode::kAggregateExtract;
                    operation.operands.push_back(
                        Operand::value_ref(argument->second, argument_type));
                    operation.operands.push_back(Operand::immediate(
                        std::to_string(byte_offset / loaded_size),
                        Type::integer(32)));
                    }
                } else if (is_narrow_parameter_load(instruction, argument_type)) {
                    const auto byte_offset = parameter_slot_offset(
                        instruction.operands[1], base_register.empty() ? name : base_register);
                    if (!byte_offset || *byte_offset < 0 ||
                        static_cast<std::uint64_t>(*byte_offset) + type_size(memory_type) >
                            type_size(argument_type))
                        return fail(&instruction, "narrow PTX parameter load exceeds its slot");
                    Operand bits = Operand::value_ref(argument->second, argument_type);
                    if (*byte_offset != 0)
                        bits = expressions.emit(OpCode::kShiftRight, argument_type,
                            {bits, Operand::immediate(std::to_string(*byte_offset * 8), argument_type)});
                    operation.opcode = OpCode::kConvert;
                    operation.operands = {bits};
                } else {
                    operation.opcode = OpCode::kParameter;
                    operation.operands.push_back(
                        Operand::value_ref(argument->second, argument_type));
                    operation.attributes["parameter"] = name;
                }
                if (operation.result_types.front().is_pointer()) {
                    function->pointer_provenance[operation.results.front()] =
                        function->pointer_provenance[argument->second];
                }
            }
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   instruction.operands[1].find("%tid.") != std::string::npos) {
            operation.opcode = OpCode::kThreadId;
            operation.attributes["dimension"] =
                instruction.operands[1].find(".y") != std::string::npos
                    ? "y"
                    : (instruction.operands[1].find(".z") != std::string::npos ? "z" : "x");
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   instruction.operands[1].find("%ctaid.") != std::string::npos) {
            operation.opcode = OpCode::kThreadgroupId;
            operation.attributes["dimension"] =
                instruction.operands[1].find(".y") != std::string::npos
                    ? "y"
                    : (instruction.operands[1].find(".z") != std::string::npos ? "z" : "x");
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   instruction.operands[1].find("%ntid.") != std::string::npos) {
            operation.opcode = OpCode::kThreadgroupSize;
            operation.attributes["dimension"] =
                instruction.operands[1].find(".y") != std::string::npos
                    ? "y"
                    : (instruction.operands[1].find(".z") != std::string::npos ? "z" : "x");
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   instruction.operands[1].find("%nctaid.") != std::string::npos) {
            operation.opcode = OpCode::kGridSize;
            operation.attributes["dimension"] =
                instruction.operands[1].find(".y") != std::string::npos
                    ? "y"
                    : (instruction.operands[1].find(".z") != std::string::npos ? "z" : "x");
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   instruction.operands[1].find("%laneid") != std::string::npos) {
            operation.opcode = OpCode::kLaneId;
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   (trim(instruction.operands[1]) == "%clock" ||
                    trim(instruction.operands[1]) == "%clock64")) {
            // Same model as the NVVM importer: a monotonic per-launch
            // counter, not GPU cycles (Metal exposes no cycle counter).
            operation.opcode = OpCode::kCall;
            operation.attributes["callee"] = "cm_device_clock";
            operation.attributes["builtin"] = "true";
            if (result.module.semantic_quality == SemanticQuality::kExact) {
                result.module.semantic_quality = SemanticQuality::kSemanticEmulation;
            }
            const std::string caveat =
                "CUDA device clock uses a monotonic atomic quantum, not GPU cycles";
            if (std::find(result.module.semantic_caveats.begin(),
                          result.module.semantic_caveats.end(), caveat) ==
                result.module.semantic_caveats.end()) {
                result.module.semantic_caveats.push_back(caveat);
            }
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   trim(instruction.operands[1]).starts_with("%lanemask_")) {
            // Pure functions of the lane index (CUB's radix sort reads
            // %lanemask_le): eq = 1<<L, lt = eq-1, le = (2<<L)-1, ge = ~lt,
            // gt = ~le. At L = 31, 2<<31 wraps to 0 and le is all ones.
            const std::string kind = trim(instruction.operands[1]).substr(10);
            if (kind != "eq" && kind != "lt" && kind != "le" && kind != "ge" && kind != "gt") {
                return fail(&instruction, "unknown PTX lane mask register");
            }
            const Type type = Type::integer(32);
            const auto emit = [&](OpCode opcode, std::vector<Operand> operands) {
                Operation step;
                step.opcode = opcode;
                step.location = operation.location;
                step.operands = std::move(operands);
                const ValueId value = builder.next_value();
                step.results = {value};
                step.result_types = {type};
                value_types[value] = type;
                block->operations.push_back(std::move(step));
                return Operand::value_ref(value, type);
            };
            const Operand lane = emit(OpCode::kLaneId, {});
            const bool inclusive = kind == "le" || kind == "gt";
            const Operand bit = Operand::immediate(inclusive ? "2" : "1", type);
            if (kind == "eq") {
                operation.opcode = OpCode::kShiftLeft;
                operation.operands = {bit, lane};
            } else {
                const Operand below = emit(OpCode::kShiftLeft, {bit, lane});
                if (kind == "lt" || kind == "le") {
                    operation.opcode = OpCode::kSub;
                    operation.operands = {below, Operand::immediate("1", type)};
                } else {
                    const Operand mask = emit(OpCode::kSub, {below, Operand::immediate("1", type)});
                    operation.opcode = OpCode::kBitXor;
                    operation.operands = {mask, Operand::immediate("4294967295", type)};
                }
            }
            operation.result_types.front() = type;
        } else if (root == "mov" && instruction.operands.size() >= 2 &&
                   instruction.operands[1].find("%activemask") != std::string::npos) {
            operation.opcode = OpCode::kBallot;
            operation.attributes["kind"] = "active_mask";
        } else if (root == "mov") {
            operation.opcode = OpCode::kConvert;
            operation.operands.push_back(
                bit_container_operand(1, operation.result_types.front()));
        } else if (root == "isspacep") {
            operation.opcode = OpCode::kAddressSpaceTest;
            const auto space = instruction.opcode.substr(std::string("isspacep.").size());
            operation.attributes["address_space"] = space;
            operation.operands.push_back(source_operand(1));
        } else if (root == "cvta") {
            operation.opcode = OpCode::kAddressSpaceCast;
            if (instruction.opcode == "cvta.global.u64" || instruction.opcode == "cvta.to.global.u64") {
                operation.attributes["ptx_global_address"] = "true";
                // Keep generic helper addresses connected to call-site storage.
                // Legalization must still prove that every origin is PTX global.
                if (operation.result_types.front().is_pointer() &&
                    operation.result_types.front().address_space == AddressSpace::kNone)
                    operation.opcode = OpCode::kConvert;
            }
            Operand source = source_operand(1, operation.result_types.front());
            if (source.kind == OperandKind::kValue &&
                integer_zero_values.contains(source.value)) {
                // Clang commonly spells a null generic address as `mov.b64 0`
                // followed by `cvta.to.global`. Preserve that provenance instead
                // of presenting an untyped integer to the address-space cast.
                source = Operand::immediate("null", operation.result_types.front());
            }
            if (source.type == Type::integer(64)) {
                operation.opcode = OpCode::kConvert;
                operation.attributes["pointer_integer"] = "true";
            }
            operation.operands.push_back(std::move(source));
            if (!operation.results.empty() && operation.operands.front().kind == OperandKind::kValue) {
                const auto provenance =
                    function->pointer_provenance.find(operation.operands.front().value);
                if (provenance != function->pointer_provenance.end()) {
                    function->pointer_provenance[operation.results.front()] = provenance->second;
                }
            }
        } else if ((root == "ld" || root == "st") && scoped_global_access(instruction.opcode)) {
            // Lowered as atomics: 4 bytes natively, 8 and 16 bytes through the
            // lock bank as one unit. Vector lanes are packed into 64-bit words.
            const bool is_load = root == "ld";
            if (instruction.operands.size() != 2) return fail(&instruction, "malformed scoped PTX access");
            const std::size_t lanes = memory_vector_width(instruction.opcode);
            const Type element_type = ptx_scalar_type(instruction.opcode);
            const std::uint32_t total_bits = static_cast<std::uint32_t>(lanes) * element_type.bit_width;
            if ((total_bits != 32 && total_bits != 64 && total_bits != 128) ||
                (element_type.bit_width != 32 && element_type.bit_width != 64)) {
                return fail(&instruction, "scoped PTX " + std::string(is_load ? "load" : "store") +
                                              " must move 4, 8 or 16 bytes of 32- or 64-bit lanes");
            }
            const std::uint32_t word_bits = total_bits == 32 ? 32 : 64;
            const Type word_type = Type::integer(word_bits);
            const std::size_t words = total_bits == 128 ? 2 : 1;
            const MemoryOrdering ordering = memory_ordering_from_opcode(instruction.opcode);
            const auto emit = [&](Operation step, const Type& type) {
                step.location = operation.location;
                const ValueId value = builder.next_value();
                step.results = {value};
                step.result_types = {type};
                value_types[value] = type;
                block->operations.push_back(std::move(step));
                return Operand::value_ref(value, type);
            };
            const auto convert = [&](Operand value, const Type& type) {
                if (value.type == type) return value;
                Operation conversion;
                conversion.opcode = OpCode::kConvert;
                conversion.operands = {value};
                if (value.type.is_pointer() || type.is_pointer())
                    conversion.attributes["pointer_integer"] = "true";
                else if (value.type.kind != type.kind)
                    conversion.attributes["bitcast"] = "true";
                return emit(std::move(conversion), type);
            };
            const auto binary = [&](OpCode opcode, Operand left, Operand right) {
                Operation step;
                step.opcode = opcode;
                step.operands = {std::move(left), std::move(right)};
                return emit(std::move(step), word_type);
            };
            const auto fence = [&]() {
                Operation barrier;
                barrier.opcode = OpCode::kFence;
                barrier.location = operation.location;
                barrier.memory_scope = MemoryScope::kDevice;
                barrier.memory_ordering = MemoryOrdering::kAcquireRelease;
                barrier.attributes["cuda_membar"] = "true";
                block->operations.push_back(std::move(barrier));
            };
            Operation access;
            access.opcode = OpCode::kAtomic;
            access.location = operation.location;
            access.memory_scope = MemoryScope::kDevice;
            access.memory_ordering = MemoryOrdering::kRelaxed;
            access.attributes["scoped_access"] = "true";
            if (word_bits == 64) access.attributes["lock_backed"] = "true";
            access.operands.push_back(memory_address_operand(is_load ? 1 : 0, AddressSpace::kDevice));
            if (is_load) {
                access.attributes["atomic_op"] = words == 2 ? "load128" : "load";
                for (std::size_t w = 0; w < words; ++w) {
                    const ValueId value = builder.next_value();
                    access.results.push_back(value);
                    access.result_types.push_back(word_type);
                    value_types[value] = word_type;
                }
                std::vector<Operand> loaded;
                for (std::size_t w = 0; w < words; ++w)
                    loaded.push_back(Operand::value_ref(access.results[w], word_type));
                block->operations.push_back(std::move(access));
                if (ordering == MemoryOrdering::kAcquire || ordering == MemoryOrdering::kAcquireRelease)
                    fence();
                if (operation.results.size() != lanes)
                    return fail(&instruction, "scoped PTX load destination tuple width mismatch");
                // Lane i holds bits [i*width, (i+1)*width) of the packed words.
                std::vector<Operand> lane_values;
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    const std::size_t bit = lane * element_type.bit_width;
                    Operand word = loaded[bit / 64 < words ? bit / 64 : 0];
                    const std::size_t shift = word_bits == 64 ? bit % 64 : 0;
                    if (shift != 0)
                        word = binary(OpCode::kShiftRight, word,
                                      Operand::immediate(std::to_string(shift), word_type));
                    const Type lane_bits = Type::integer(element_type.bit_width);
                    lane_values.push_back(convert(convert(word, lane_bits),
                                                  operation.result_types[lane]));
                }
                // Lanes after the first are copies; the instruction itself
                // keeps lane 0 so result bookkeeping is unchanged.
                for (std::size_t lane = 1; lane < lanes; ++lane) {
                    Operation copy;
                    copy.opcode = OpCode::kConvert;
                    copy.location = operation.location;
                    copy.operands = {lane_values[lane]};
                    copy.results = {operation.results[lane]};
                    copy.result_types = {operation.result_types[lane]};
                    block->operations.push_back(std::move(copy));
                }
                operation.opcode = OpCode::kConvert;
                operation.operands = {lane_values[0]};
                operation.results.resize(1);
                operation.result_types.resize(1);
            } else {
                std::vector<std::string> lane_tokens;
                if (lanes > 1) {
                    for (const std::string& name : grouped_names(instruction.operands[1]))
                        lane_tokens.push_back(name);
                    if (lane_tokens.size() != lanes)
                        return fail(&instruction, "scoped PTX store source tuple width mismatch");
                } else {
                    lane_tokens.push_back(trim(instruction.operands[1]));
                }
                std::vector<Operand> packed(words);
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    const Type lane_bits = Type::integer(element_type.bit_width);
                    Operand value = convert(operand_for(lane_tokens[lane], *environment, element_type),
                                            element_type);
                    value = convert(value, lane_bits);
                    if (value.type.is_pointer())
                        return fail(&instruction, "scoped PTX store of a pointer value is unsupported");
                    value = convert(value, word_type);
                    const std::size_t bit = lane * element_type.bit_width;
                    const std::size_t shift = word_bits == 64 ? bit % 64 : 0;
                    if (shift != 0)
                        value = binary(OpCode::kShiftLeft, value,
                                       Operand::immediate(std::to_string(shift), word_type));
                    Operand& slot = packed[bit / 64 < words ? bit / 64 : 0];
                    slot = slot.type.kind == TypeKind::kVoid ? value
                                                             : binary(OpCode::kBitOr, slot, value);
                }
                if (ordering == MemoryOrdering::kRelease || ordering == MemoryOrdering::kAcquireRelease)
                    fence();
                access.attributes["atomic_op"] = words == 2 ? "store128" : "store";
                for (const Operand& word : packed) access.operands.push_back(word);
                // A store has no value; keep the atomic ALU contract with an
                // intentionally unused result, as PTX red does.
                const ValueId unused = builder.next_value();
                access.results = {unused};
                access.result_types = {word_type};
                value_types[unused] = word_type;
                operation = std::move(access);
            }
        } else if (root == "ld") {
            operation.opcode = OpCode::kLoad;
            if (instruction.operands.size() < 2) return fail(&instruction, "malformed load");
            // Vector loads: `ld.global.v2.b32 {%r1, %r2}, [addr]` fills each
            // register from consecutive elements. Lanes after the first become
            // their own loads at the right byte displacement; the instruction's
            // own operation keeps lane 0, so guarding and result bookkeeping
            // stay unchanged.
            const std::size_t lanes = memory_vector_width(instruction.opcode);
            if (lanes > 1) {
                if (operation.results.size() != lanes) {
                    return fail(&instruction, "vector load destination tuple width mismatch");
                }
                if (module_constant_symbols.contains(
                        parameter_name_from_operand(instruction.operands[1]))) {
                    return fail(&instruction, "vector load from a module constant is unsupported");
                }
                const Type element_type = ptx_scalar_type(instruction.opcode);
                const AddressSpace lane_space =
                    instruction.opcode.find(".shared") != std::string::npos
                        ? AddressSpace::kThreadgroup
                    : instruction.opcode.find(".local") != std::string::npos
                        ? AddressSpace::kPrivate
                    : instruction.opcode.find(".const") != std::string::npos
                        ? AddressSpace::kConstant
                        : AddressSpace::kDevice;
                const Operand base = memory_address_operand(1, lane_space);
                for (std::size_t lane = 1; lane < lanes; ++lane) {
                    Operation offset;
                    offset.opcode = OpCode::kPointerOffset;
                    offset.location = operation.location;
                    offset.operands = {
                        base,
                        Operand::immediate(std::to_string(lane * type_size(element_type)),
                                           Type::integer(64)),
                    };
                    offset.attributes["offset_unit"] = "bytes";
                    const ValueId pointer = builder.next_value();
                    offset.results = {pointer};
                    offset.result_types = {base.type};
                    value_types[pointer] = base.type;
                    block->operations.push_back(std::move(offset));

                    Operation load;
                    load.opcode = OpCode::kLoad;
                    load.location = operation.location;
                    load.attributes["ptx_opcode"] = instruction.opcode;
                    load.operands.push_back(Operand::value_ref(pointer, base.type));
                    load.results = {operation.results[lane]};
                    load.result_types = {operation.result_types[lane]};
                    load.attributes["memory_bit_width"] = std::to_string(element_type.bit_width);
                    if (has_signed_integer_type(instruction.opcode)) {
                        load.attributes["signed"] = "true";
                    }
                    load.attributes["alignment"] = std::to_string(type_size(element_type));
                    if (!append_guard(&load, instruction, *environment)) return false;
                    block->operations.push_back(std::move(load));
                }
                operation.results.resize(1);
                operation.result_types.resize(1);
            }
            const std::string referenced_symbol =
                parameter_name_from_operand(instruction.operands[1]);
            const auto module_constant = module_constant_symbols.find(referenced_symbol);
            if (module_constant != module_constant_symbols.end()) {
                if (!module_constant_buffer.has_value()) {
                    return fail(&instruction, "module constant buffer is unavailable");
                }
                const std::int64_t byte_offset =
                    static_cast<std::int64_t>(module_constant->second.offset) +
                    memory_operand_offset(instruction.operands[1]);
                if (byte_offset == 0) {
                    operation.operands.push_back(*module_constant_buffer);
                } else {
                    Operation offset;
                    offset.opcode = OpCode::kPointerOffset;
                    offset.location = operation.location;
                    offset.operands = {
                        *module_constant_buffer,
                        Operand::immediate(std::to_string(byte_offset), Type::integer(64)),
                    };
                    const ValueId pointer = builder.next_value();
                    const Type pointer_type = Type::pointer(
                        Type::integer(8), AddressSpace::kConstant);
                    offset.results = {pointer};
                    offset.result_types = {pointer_type};
                    value_types[pointer] = pointer_type;
                    block->operations.push_back(std::move(offset));
                    operation.operands.push_back(Operand::value_ref(pointer, pointer_type));
                }
            } else {
                const AddressSpace load_address_space =
                    instruction.opcode.find(".shared") != std::string::npos
                        ? AddressSpace::kThreadgroup
                    : instruction.opcode.find(".local") != std::string::npos
                        ? AddressSpace::kPrivate
                    : instruction.opcode.find(".const") != std::string::npos
                        ? AddressSpace::kConstant
                        : AddressSpace::kDevice;
                operation.operands.push_back(memory_address_operand(1, load_address_space));
            }
            operation.attributes["address"] = instruction.operands[1];
            const Type memory_type = ptx_scalar_type(instruction.opcode);
            operation.attributes["memory_bit_width"] =
                std::to_string(memory_type.bit_width);
            if (has_signed_integer_type(instruction.opcode)) {
                operation.attributes["signed"] = "true";
            }
            operation.attributes["alignment"] =
                std::to_string(type_size(memory_type));
        } else if (root == "st") {
            operation.opcode = OpCode::kStore;
            if (instruction.operands.size() < 2) return fail(&instruction, "malformed store");
            const AddressSpace store_address_space =
                instruction.opcode.find(".shared") != std::string::npos
                    ? AddressSpace::kThreadgroup
                : instruction.opcode.find(".local") != std::string::npos
                    ? AddressSpace::kPrivate
                    : instruction.opcode.find(".const") != std::string::npos
                    ? AddressSpace::kConstant
                    : AddressSpace::kDevice;
            const Type element_type = ptx_scalar_type(instruction.opcode);
            const auto store_value = [&](Operand input) {
                return expressions.low_integer_bits(bit_container_of(input, element_type), element_type);
            };
            const Operand base = memory_address_operand(0, store_address_space);
            // Vector stores: `st.global.v2.b32 [addr], {%r1, 0}` writes each
            // register or literal to consecutive elements. Clang emits these for adjacent
            // struct fields at -O2, and storing only the first lane silently
            // dropped the rest.
            const std::size_t lanes = memory_vector_width(instruction.opcode);
            std::vector<std::string> lane_operands;
            if (lanes > 1) {
                const std::string tuple = trim(instruction.operands[1]);
                if (tuple.size() < 2 || tuple.front() != '{' || tuple.back() != '}') {
                    return fail(&instruction, "vector store source requires a braced tuple");
                }
                const std::string contents = tuple.substr(1, tuple.size() - 2);
                std::size_t begin = 0;
                do {
                    const std::size_t end = contents.find(',', begin);
                    lane_operands.push_back(trim(contents.substr(begin, end - begin)));
                    if (lane_operands.back().empty()) {
                        return fail(&instruction, "vector store source tuple has an empty lane");
                    }
                    if (end == std::string::npos) break;
                    begin = end + 1;
                } while (true);
            }
            if (lanes > 1 && lane_operands.size() != lanes) {
                return fail(&instruction,
                            "vector store source tuple must provide one operand per lane");
            }
            for (std::size_t lane = 1; lane < lanes; ++lane) {
                Operation offset;
                offset.opcode = OpCode::kPointerOffset;
                offset.location = operation.location;
                offset.operands = {
                    base,
                    Operand::immediate(std::to_string(lane * type_size(element_type)),
                                       Type::integer(64)),
                };
                offset.attributes["offset_unit"] = "bytes";
                const ValueId pointer = builder.next_value();
                offset.results = {pointer};
                offset.result_types = {base.type};
                value_types[pointer] = base.type;
                block->operations.push_back(std::move(offset));

                Operation store;
                store.opcode = OpCode::kStore;
                store.location = operation.location;
                store.attributes["ptx_opcode"] = instruction.opcode;
                if (const auto guarded = operation.attributes.find("private_guard_cells");
                    guarded != operation.attributes.end())
                    store.attributes["private_guard_cells"] = guarded->second;
                store.operands.push_back(Operand::value_ref(pointer, base.type));
                store.operands.push_back(store_value(
                    operand_for(lane_operands[lane], *environment, element_type)));
                if (store.operands.back().type.is_pointer() && element_type.bit_width != 64)
                    return fail(&instruction, "narrow PTX store cannot preserve a pointer-typed source");
                store.attributes["alignment"] = std::to_string(type_size(element_type));
                if (!append_guard(&store, instruction, *environment)) return false;
                block->operations.push_back(std::move(store));
            }
            operation.operands.push_back(base);
            operation.operands.push_back(
                lanes > 1
                    ? store_value(operand_for(lane_operands[0], *environment, element_type))
                    : store_value(source_operand(1, element_type)));
            if (operation.operands.back().type.is_pointer() && element_type.bit_width != 64)
                return fail(&instruction, "narrow PTX store cannot preserve a pointer-typed source");
            operation.attributes["address"] = instruction.operands[0];
            operation.attributes["alignment"] =
                std::to_string(type_size(ptx_scalar_type(instruction.opcode)));
        } else if (root == "setp") {
            operation.opcode = OpCode::kCompare;
            operation.operands.push_back(
                bit_container_operand(1, ptx_scalar_type(instruction.opcode)));
            operation.operands.push_back(
                bit_container_operand(2, ptx_scalar_type(instruction.opcode)));
            operation.attributes["predicate"] = comparison_predicate(instruction.opcode);
            if (ptx_scalar_type(instruction.opcode).kind == TypeKind::kFloat &&
                operation.attributes["predicate"] == "ne")
                operation.attributes["predicate"] = "one";
            if (has_signed_integer_type(instruction.opcode)) {
                operation.attributes["signed"] = "true";
            }
        } else if (root == "selp") {
            operation.opcode = OpCode::kSelect;
            operation.operands.push_back(source_operand(3, Type::predicate()));
            // PTX keeps float temporaries in .b32 registers, so `selp.f32` reads
            // two integer-typed values and produces a float one. Taking them
            // through source_operand assigned the raw bit pattern to a float
            // result, which Metal then reads as a numeric conversion:
            // selp.f32 over the bits of 4.0f yielded 1082130432.0. Go through
            // the bit container so the mismatch becomes a bitcast, as every
            // other arithmetic form already does. Pointer selects are unchanged;
            // the helper only rewrites a same-width float/integer pair.
            operation.operands.push_back(
                bit_container_operand(1, operation.result_types.front()));
            operation.operands.push_back(
                bit_container_operand(2, operation.result_types.front()));
        } else if (root == "bar" && starts_with(instruction.opcode, "bar.red.")) {
            if ((instruction.opcode != "bar.red.or.pred" && instruction.opcode != "bar.red.and.pred" &&
                 instruction.opcode != "bar.red.popc.u32") || instruction.operands.size() != 3 ||
                trim(instruction.operands[1]) != "0" || !instruction.predicate.empty())
                return fail(&instruction, "unsupported PTX barrier reduction (requires full CTA or.pred/and.pred/popc.u32 on barrier 0)");
            operation.opcode = OpCode::kCall;
            operation.attributes["callee"] = instruction.opcode == "bar.red.popc.u32" ? "cm_cta_count"
                                           : instruction.opcode == "bar.red.and.pred" ? "cm_cta_all"
                                                                                      : "cm_cta_any";
            operation.attributes["builtin"] = "true";
            operation.operands = {source_operand(2, Type::predicate())};
        } else if (root == "bar") {
            if (instruction.opcode == "bar.warp.sync" && instruction.operands.size() != 1)
                return fail(&instruction, "warp synchronization requires one member mask");
            if (!instruction.predicate.empty()) {
                operation.attributes["predicate"] = instruction.predicate;
            }
            operation.opcode = OpCode::kBarrier;
            operation.memory_scope = instruction.opcode == "bar.warp.sync"
                ? MemoryScope::kSimdgroup : MemoryScope::kThreadgroup;
        } else if (root == "membar" || root == "fence") {
            operation.opcode = OpCode::kFence;
            operation.memory_scope = memory_scope_from_opcode(instruction.opcode);
            operation.memory_ordering = memory_ordering_from_opcode(instruction.opcode);
            operation.attributes["cuda_membar"] = "true";
            if (operation.memory_scope == MemoryScope::kSystem) {
                operation.attributes["metal_uma_system_scope"] = "true";
            }
        } else if (root == "atom" || root == "red") {
            operation.opcode = OpCode::kAtomic;
            operation.memory_scope = memory_scope_from_opcode(instruction.opcode);
            operation.memory_ordering = memory_ordering_from_opcode(instruction.opcode);
            const std::string atomic_operation =
                atomic_operation_from_opcode(instruction.opcode);
            if (atomic_operation.empty()) {
                return fail(&instruction, "unsupported PTX atomic operation '" +
                                              instruction.opcode + "'");
            }
            operation.attributes["atomic_op"] = atomic_operation;
            if (has_signed_integer_type(instruction.opcode)) {
                operation.attributes["signed"] = "true";
            }
            // CUDA Clang 23 emits relaxed `.sys` atomics for the ordinary
            // source-level atomic family. On Apple Silicon, tracked CUDA
            // allocations use Metal shared storage, so this form has an
            // explicit coherent-UMA lowering policy rather than being silently
            // weakened by generic legalization.
            if (operation.memory_scope == MemoryScope::kSystem) {
                operation.attributes["metal_uma_system_scope"] = "true";
            }
            if (operation.memory_ordering == MemoryOrdering::kAcquire &&
                !block->operations.empty()) {
                const Operation& previous = block->operations.back();
                if (previous.opcode == OpCode::kFence &&
                    previous.attributes.contains("cuda_membar") &&
                    previous.attributes.at("cuda_membar") == "true" &&
                    previous.memory_ordering ==
                        MemoryOrdering::kSequentiallyConsistent) {
                    // CUDA Clang 21 spells legacy source atomics as a
                    // seq_cst system fence followed immediately by an acquire
                    // CAS. Metal atomics themselves are relaxed-only; retain
                    // the explicit fence and normalize only this proven pair.
                    operation.memory_ordering = MemoryOrdering::kRelaxed;
                    operation.attributes["cuda_fenced_acquire_atomic"] = "true";
                }
            }
            const bool reduction = root == "red";
            if (reduction && atomic_operation == "cas") {
                return fail(&instruction, "PTX red does not support compare-and-swap");
            }
            if (instruction.operands.size() != (reduction ? 2u : atomic_operation == "cas" ? 4u : 3u)) {
                return fail(&instruction, "malformed PTX atomic instruction");
            }
            if (reduction) {
                // A reduction discards the old value. Reuse the atomic ALU
                // contract with a fresh, intentionally unused SSA result.
                const auto value = builder.next_value();
                const auto type = ptx_scalar_type(instruction.opcode);
                operation.results = {value};
                operation.result_types = {type};
                value_types[value] = type;
            }
            const AddressSpace atomic_address_space =
                instruction.opcode.find(".shared.") != std::string::npos
                    ? AddressSpace::kThreadgroup
                    : AddressSpace::kDevice;
            operation.operands.push_back(memory_address_operand(reduction ? 0 : 1, atomic_address_space));
            for (std::size_t i = reduction ? 1 : 2; i < instruction.operands.size(); ++i) {
                operation.operands.push_back(
                    source_operand(i, ptx_scalar_type(instruction.opcode)));
            }
        } else if (root == "clz" || root == "popc") {
            if ((instruction.opcode != root + ".b32" && instruction.opcode != root + ".b64") ||
                instruction.operands.size() != 2 || destinations.size() != 1 ||
                operation.results.size() != 1 ||
                trim(instruction.operands[0]) != destinations.front()) {
                return fail(&instruction, "typed PTX " + root + " requires " + root + ".b32/b64 with one destination and one source");
            }
            const std::string source_token = trim(instruction.operands[1]);
            const std::string source_register = first_register(source_token);
            std::optional<std::uint64_t> literal;
            if (!source_register.empty()) {
                if (source_token != source_register)
                    return fail(&instruction, "typed PTX " + root + " requires a scalar register or integer source");
            } else {
                literal = detail::integer_literal_bits(source_token);
                if (!literal)
                    return fail(&instruction, "typed PTX " + root + " requires a scalar register or integer source");
            }
            const Type u32 = Type::integer(32);
            const Type source_type = ptx_scalar_type(instruction.opcode);
            Operand input = literal ? Operand::immediate(std::to_string(*literal), source_type)
                : expressions.low_integer_bits(bit_container_operand(1, source_type), source_type);
            if (input.type != source_type)
                return fail(&instruction, "typed PTX " + root + " source width does not match its bit format");
            // A literal's IR type does not type its emitted C++ token. Bind it
            // to the instruction width before overload selection or shifting.
            if (input.kind == OperandKind::kImmediate)
                input = expressions.emit(OpCode::kConvert, source_type, {input});
            const std::string builtin = root == "clz" ? "clz" : "popcount";
            if (source_type == u32) {
                operation.opcode = OpCode::kCall;
                operation.attributes["builtin"] = "true";
                operation.attributes["callee"] = builtin;
                operation.operands = {input};
            } else {
                // Both PTX bit counts return u32, including their b64 forms.
                // Metal's 64-bit builtins count the whole word in one call.
                const Operand count = expressions.emit(OpCode::kCall, source_type, {input},
                    {{"builtin", "true"}, {"callee", builtin}});
                operation.opcode = OpCode::kConvert;
                operation.operands = {count};
            }
        } else if (root == "bfind") {
            const Type source_type = ptx_scalar_type(instruction.opcode);
            const std::string kind = instruction.opcode.substr(instruction.opcode.rfind('.') + 1);
            const bool shift_amount = instruction.opcode == "bfind.shiftamt." + kind;
            if ((!shift_amount && instruction.opcode != "bfind." + kind) ||
                (kind != "u32" && kind != "s32" && kind != "u64" && kind != "s64") ||
                instruction.operands.size() != 2 || destinations.size() != 1 ||
                operation.results.size() != 1)
                return fail(&instruction, "typed PTX bfind requires bfind{.shiftamt}.{u,s}{32,64} with one destination and one source");
            const Type u32 = Type::integer(32);
            const auto number = [&](std::uint32_t value, const Type& type) {
                return expressions.emit(OpCode::kConvert, type,
                    {Operand::immediate(std::to_string(value), type)});
            };
            const std::uint32_t top = source_type.bit_width - 1;
            Operand input = expressions.low_integer_bits(bit_container_operand(1, source_type), source_type);
            if (input.type != source_type)
                return fail(&instruction, "typed PTX bfind source width does not match its type");
            if (input.kind == OperandKind::kImmediate)
                input = expressions.emit(OpCode::kConvert, source_type, {input});
            // A signed source is searched for its first bit unlike the sign.
            if (kind.front() == 's') {
                const Operand sign = expressions.emit(OpCode::kShiftRight, source_type,
                    {input, number(top, source_type)}, {{"signed", "true"}});
                input = expressions.emit(OpCode::kBitXor, source_type, {input, sign});
            }
            Operand count = expressions.emit(OpCode::kCall, source_type, {input},
                {{"builtin", "true"}, {"callee", "clz"}});
            if (source_type != u32) count = expressions.emit(OpCode::kConvert, u32, {count});
            // No bit found is 0xffffffff in both forms: `top - count` already
            // wraps to it, the shift amount has to select it.
            if (shift_amount) {
                const Operand found = expressions.emit(OpCode::kCompare, Type::predicate(),
                    {count, number(top, u32)}, {{"predicate", "le"}});
                operation.opcode = OpCode::kSelect;
                operation.operands = {found, count, number(0xffffffffu, u32)};
            } else {
                operation.opcode = OpCode::kSub;
                operation.operands = {number(top, u32), count};
            }
        } else if (root == "shf" || root == "prmt") {
            const bool permute = instruction.opcode == "prmt.b32";
            const bool funnel = instruction.opcode == "shf.l.wrap.b32" ||
                                instruction.opcode == "shf.r.wrap.b32" ||
                                instruction.opcode == "shf.l.clamp.b32" ||
                                instruction.opcode == "shf.r.clamp.b32";
            if ((!funnel && !permute) ||
                instruction.operands.size() != 4 || destinations.size() != 1) {
                return fail(&instruction, "typed bit permutation requires shf.{l,r}.{wrap,clamp}.b32 or prmt.b32 and four operands");
            }
            const Type u32 = Type::integer(32);
            detail::lower_bit_permutation(expressions, operation, instruction.opcode,
                bit_container_operand(1, u32), bit_container_operand(2, u32), source_operand(3, u32));

        } else if (root == "shfl") {
            operation.opcode = OpCode::kShuffle;
            if (instruction.opcode.find(".down.") != std::string::npos) {
                operation.attributes["kind"] = "down";
            } else if (instruction.opcode.find(".up.") != std::string::npos) {
                operation.attributes["kind"] = "up";
            } else if (instruction.opcode.find(".bfly.") != std::string::npos) {
                operation.attributes["kind"] = "xor";
            } else {
                operation.attributes["kind"] = "index";
            }
            if (instruction.operands.size() < 4) {
                return fail(&instruction, "malformed PTX shuffle instruction");
            }
            // PTX shfl is a bit-container operation. A float-valued register
            // named as the `.b32` source must be bitcast before Metal's typed
            // simd_shuffle; numeric float-to-uint conversion followed by an
            // as_type<float> turns ordinary values into denormals and makes
            // warp reductions appear to do nothing.
            operation.operands.push_back(
                bit_container_operand(1, ptx_scalar_type(instruction.opcode)));
            for (std::size_t i = 2; i < instruction.operands.size(); ++i) {
                operation.operands.push_back(
                    source_operand(i, Type::integer(32)));
            }
        } else if (root == "vote") {
            const bool sync = starts_with(instruction.opcode, "vote.sync.");
            const std::string mode = starts_with(instruction.opcode, "vote.")
                                         ? instruction.opcode.substr(sync ? 10 : 5)
                                         : std::string{};
            std::string kind;
            if (mode == "ballot.b32") kind = "ballot";
            else if (mode == "all.pred") kind = "all";
            else if (mode == "any.pred") kind = "any";
            else if (mode == "uni.pred") kind = "uni";
            else return fail(&instruction, "unsupported PTX vote instruction '" +
                                          instruction.opcode + "'");
            if (instruction.operands.size() != (sync ? 3 : 2)) {
                return fail(&instruction, "malformed PTX vote instruction");
            }
            operation.opcode = kind == "ballot" ? OpCode::kBallot : OpCode::kVote;
            operation.attributes["kind"] = kind;
            // The canonical GPU IR operand order is member-mask, predicate,
            // matching LLVM's nvvm.vote.*.sync intrinsics. PTX spells these as
            // destination, predicate, member-mask, so reorder rather than
            // importing the 32-bit mask as a predicate.
            operation.operands.push_back(
                sync ? source_operand(2, Type::integer(32))
                     : Operand::immediate("4294967295", Type::integer(32)));
            Operand predicate = source_operand(1, Type::predicate());
            if (normalized_predicate(instruction.operands[1]).second) {
                predicate = expressions.emit(
                    OpCode::kBitXor, Type::predicate(),
                    {predicate, Operand::immediate("true", Type::predicate())});
            }
            operation.operands.push_back(predicate);
        } else if (root == "redux") {
            operation.opcode = OpCode::kReduction;
            for (const char* kind : {"add", "min", "max", "and", "or", "xor"}) {
                if (instruction.opcode.find(std::string(".") + kind + ".") !=
                    std::string::npos) {
                    operation.attributes["kind"] = kind;
                    break;
                }
            }
            if (instruction.opcode.find(".s32") != std::string::npos ||
                instruction.opcode.find(".s64") != std::string::npos) {
                operation.attributes["signed"] = "true";
            }
            for (std::size_t i = 1; i < instruction.operands.size(); ++i) {
                operation.operands.push_back(source_operand(i, ptx_scalar_type(instruction.opcode)));
            }
        } else if (root == "cvt") {
            // Never silently ignore modifiers whose semantics this lowering
            // does not implement. Check the instruction format, not a wider
            // destination register's eventual storage type.
            if (instruction.opcode.find(".sat.") != std::string::npos)
                return fail(&instruction, "unsupported saturating PTX conversion modifier");
            if (ptx_cvt_result_type(instruction.opcode) == Type::floating(32) &&
                ptx_cvt_source_type(instruction.opcode).kind == TypeKind::kInteger &&
                (instruction.opcode.find(".rz.") != std::string::npos ||
                 instruction.opcode.find(".rm.") != std::string::npos ||
                 instruction.opcode.find(".rp.") != std::string::npos))
                return fail(&instruction, "unsupported directed integer-to-f32 conversion rounding");
            operation.opcode = OpCode::kConvert;
            operation.result_types.front() = ptx_cvt_result_type(instruction.opcode);

            if (cvt_has_signed_source(instruction.opcode)) {
                operation.attributes["signed_input"] = "true";
            }
            if (cvt_has_signed_destination(instruction.opcode)) {
                operation.attributes["signed_output"] = "true";
            }
            if (ptx_cvt_source_type(instruction.opcode).kind == TypeKind::kFloat &&
                operation.result_types.front().kind == TypeKind::kInteger) {
                operation.attributes["rounding_mode"] = cvt_rounding_mode(instruction.opcode);
                if (ptx_cvt_source_type(instruction.opcode) == Type::floating(32) &&
                    instruction.opcode.find(".ftz.") != std::string::npos)
                    operation.attributes["flush_subnormal"] = "true";
            }
            if (instruction.opcode.find(".f32.f32") != std::string::npos &&
                (instruction.opcode.find(".rni.") != std::string::npos ||
                 instruction.opcode.find(".rmi.") != std::string::npos ||
                 instruction.opcode.find(".rpi.") != std::string::npos ||
                 instruction.opcode.find(".rzi.") != std::string::npos)) {
                operation.opcode = OpCode::kCall;
                operation.result_types.front() = Type::floating(32);

                operation.operands.push_back(
                    bit_container_operand(1, Type::floating(32)));
                operation.attributes["builtin"] = "true";
                operation.attributes["callee"] =
                    instruction.opcode.find(".rni.") != std::string::npos
                        ? "rint"
                    : instruction.opcode.find(".rmi.") != std::string::npos
                        ? "floor"
                    : instruction.opcode.find(".rpi.") != std::string::npos
                        ? "ceil"
                        : "trunc";
            } else if (instruction.opcode.find(".rni.f64.f64") != std::string::npos) {
                operation.result_types.front() = Type::floating(64);

                operation.operands.push_back(
                    bit_container_operand(1, Type::floating(64)));
                operation.attributes["fp64_conversion"] = "round_int";
                operation.attributes["rounding_mode"] = "0u";
            } else if (instruction.opcode.find(".f64.f32") != std::string::npos) {
                operation.result_types.front() = Type::floating(64);

                operation.operands.push_back(
                    bit_container_operand(1, Type::floating(32)));
                operation.attributes["fp64_conversion"] = "f32_to_f64";
            } else if (instruction.opcode.find(".f32.f64") != std::string::npos) {
                operation.result_types.front() = Type::floating(32);

                operation.operands.push_back(
                    bit_container_operand(1, Type::floating(64)));
                operation.attributes["fp64_conversion"] = "f64_to_f32";
            } else if (ptx_cvt_source_type(instruction.opcode) ==
                           Type::floating(64) &&
                       operation.result_types.front().kind ==
                           TypeKind::kInteger) {
                // cvt.<round>.{s,u}{32,64}.f64: a binary64 -> integer
                // conversion. The generic path would emit `int(bits)` -- a
                // bit-pattern truncation that returns the low 32 bits of the
                // storage word instead of the numeric value.
                const bool signed_dest =
                    instruction.opcode.find(".s32.f64") != std::string::npos ||
                    instruction.opcode.find(".s64.f64") != std::string::npos;
                operation.attributes["fp64_conversion"] =
                    signed_dest ? "f64_to_signed" : "f64_to_unsigned";
                operation.attributes["rounding_mode"] =
                    cvt_rounding_mode(instruction.opcode);
                operation.operands.push_back(
                    bit_container_operand(1, Type::floating(64)));
            } else if (operation.result_types.front() == Type::floating(64) &&
                       ptx_cvt_source_type(instruction.opcode).kind ==
                           TypeKind::kInteger) {
                // cvt.<round>.f64.{s,u}{32,64}: integer -> binary64.
                operation.attributes["fp64_conversion"] =
                    cvt_has_signed_source(instruction.opcode)
                        ? "signed_to_f64"
                        : "unsigned_to_f64";
                operation.attributes["rounding_mode"] =
                    cvt_rounding_mode(instruction.opcode);
                operation.operands.push_back(
                    bit_container_operand(
                        1, ptx_cvt_source_type(instruction.opcode)));
            } else {
                operation.operands.push_back(
                    bit_container_operand(1, ptx_cvt_source_type(instruction.opcode)));
            }
            if (operation.operands.size() == 1) {
                operation.operands.front() = expressions.low_integer_bits(
                    operation.operands.front(), ptx_cvt_source_type(instruction.opcode));
            }
        } else if (root == "sqrt" || root == "rsqrt") {
            // PTX emits `sqrt.rn.f32` directly rather than a libdevice call
            // whenever the source spells std::sqrt, which is how AMReX writes
            // every ParallelFor body (and clang emits `sqrt.rn.f64` for
            // sqrt(double)). binary32 uses the Metal builtin; binary64 uses
            // the FP64 mode's software ALU, never float precision.
            const Type type = ptx_scalar_type(instruction.opcode);
            if (type == Type::floating(64)) {
                // binary64 goes through the active FP64 mode's software ALU
                // (fp64_mode is already attached for every .f64 opcode).
                // sqrt.rn is correctly rounded in ieee64; the directed forms
                // use VF64's rounding-mode sqrt in every mode. rsqrt.approx
                // only promises an approximation; it is computed as
                // 1/sqrt(x) in the active mode, which is at least as accurate.
                operation.opcode = OpCode::kCall;
                operation.result_types.front() = Type::floating(64);
                operation.operands.push_back(
                    bit_container_operand(1, Type::floating(64)));
                operation.attributes["builtin"] = "true";
                std::string callee = root == "sqrt" ? "sqrt" : "rsqrt";
                if (root == "sqrt") {
                    if (instruction.opcode.find(".rz.") != std::string::npos)
                        callee = "dsqrt_rz";
                    else if (instruction.opcode.find(".rm.") != std::string::npos)
                        callee = "dsqrt_rd";
                    else if (instruction.opcode.find(".rp.") != std::string::npos)
                        callee = "dsqrt_ru";
                }
                operation.attributes["callee"] = callee;
            } else {
                if (type != Type::floating(32))
                    return fail(&instruction, "PTX opcode '" + instruction.opcode +
                                                  "' is only supported for binary32 and binary64");
                operation.opcode = OpCode::kCall;
                operation.result_types.front() = Type::floating(32);
                operation.operands.push_back(bit_container_operand(1, Type::floating(32)));
                operation.attributes["builtin"] = "true";
                operation.attributes["callee"] = root == "sqrt" ? "sqrt" : "rsqrt";
            }
        } else if (root == "rcp") {
            operation.opcode = OpCode::kDiv;
            operation.operands.push_back(
                Operand::immediate("1.0", operation.result_types.front()));
            operation.operands.push_back(
                bit_container_operand(1, operation.result_types.front()));
        } else if (root == "not") {
            const Type type = ptx_scalar_type(instruction.opcode);
            const bool predicate_not =
                type.kind == TypeKind::kPredicate ||
                (!destinations.empty() && starts_with(destinations.front(), "%p"));
            if (predicate_not) {
                operation.opcode = OpCode::kCompare;
                operation.operands.push_back(source_operand(1, Type::predicate()));
                operation.operands.push_back(
                    Operand::immediate("0", Type::predicate()));
                operation.attributes["predicate"] = "eq";
            } else {
                operation.opcode = OpCode::kBitXor;
                operation.operands.push_back(bit_container_operand(1, type));
                operation.operands.push_back(Operand::immediate(
                    type.bit_width == 64 ? "18446744073709551615" :
                    type.bit_width == 16 ? "65535" : "4294967295",
                    type));
            }
        } else if (root == "brev") {
            if ((instruction.opcode != "brev.b32" && instruction.opcode != "brev.b64") ||
                instruction.operands.size() != 2 || destinations.size() != 1) {
                return fail(&instruction, "typed PTX brev requires brev.b32/b64 with one source");
            }
            const Type type = ptx_scalar_type(instruction.opcode);
            Operand input = bit_container_operand(1, type);
            if (!(input.type == type))
                return fail(&instruction, "typed PTX brev source width does not match its bit format");
            // A literal's IR type does not type its emitted C++ token.
            if (input.kind == OperandKind::kImmediate)
                input = expressions.emit(OpCode::kConvert, type, {input});
            operation.opcode = OpCode::kCall;
            operation.attributes["builtin"] = "true";
            operation.attributes["callee"] = "reverse_bits";
            operation.result_types = {type};
            operation.operands = {input};
        } else if (root == "lop3") {
            const auto table = instruction.operands.size() == 5
                ? detail::integer_literal_bits(trim(instruction.operands[4])) : std::nullopt;
            if (instruction.opcode != "lop3.b32" || destinations.size() != 1 || !table ||
                *table > 255) {
                return fail(&instruction, "typed PTX lop3 requires lop3.b32 with three sources and an immediate 8-bit table");
            }
            const Type u32 = Type::integer(32);
            Operand inputs[3];
            for (std::size_t i = 0; i < 3; ++i) {
                inputs[i] = bit_container_operand(i + 1, u32);
                if (!(inputs[i].type == u32))
                    return fail(&instruction, "typed PTX lop3 source width does not match its bit format");
                if (inputs[i].kind == OperandKind::kImmediate)
                    inputs[i] = expressions.emit(OpCode::kConvert, u32, {inputs[i]});
            }
            detail::lower_logic3(expressions, operation, inputs,
                                 static_cast<std::uint8_t>(*table));
        } else if (root == "bfi") {
            if ((instruction.opcode != "bfi.b32" && instruction.opcode != "bfi.b64") ||
                instruction.operands.size() != 5 || destinations.size() != 1 ||
                !instruction.predicate.empty()) {
                return fail(&instruction, "typed PTX bfi requires unpredicated bfi.b32/b64 with five operands");
            }
            const Type type = ptx_scalar_type(instruction.opcode);
            const Type u32 = Type::integer(32);
            const Operand a = bit_container_operand(1, type);
            const Operand b = bit_container_operand(2, type);
            const Operand position = source_operand(3, u32);
            const Operand length = source_operand(4, u32);
            if (!(a.type == type) || !(b.type == type) ||
                !(position.type == u32) || !(length.type == u32)) {
                return fail(&instruction, "typed PTX bfi operand widths do not match the instruction");
            }
            detail::lower_bit_insert(expressions, operation, type, a, b, position, length);

        } else if (root == "bfe") {
            if (instruction.operands.size() != 4) {
                return fail(&instruction, "malformed PTX bfe");
            }
            const std::string position_spelling = trim(instruction.operands[2]);
            const std::string width_spelling = trim(instruction.operands[3]);
            const auto is_decimal = [](const std::string& spelling) {
                return !spelling.empty() &&
                       std::all_of(spelling.begin(), spelling.end(), [](char c) {
                           return c >= '0' && c <= '9';
                       });
            };
            if (!is_decimal(position_spelling) || !is_decimal(width_spelling)) {
                return fail(&instruction,
                            "typed PTX bfe requires immediate position and width");
            }
            const Type type = ptx_scalar_type(instruction.opcode);
            const std::uint32_t position = static_cast<std::uint32_t>(
                std::stoul(position_spelling));
            const std::uint32_t width = static_cast<std::uint32_t>(
                std::stoul(width_spelling));
            if (position >= type.bit_width || width > type.bit_width - position) {
                return fail(&instruction, "typed PTX bfe range exceeds its source width");
            }
            // Signed extraction moves the field to the top of the register and
            // shifts it back arithmetically; a zero-width field is zero.
            const bool sign_extend = has_signed_integer_type(instruction.opcode) && width != 0;
            Operation shift;
            shift.opcode = sign_extend ? OpCode::kShiftLeft : OpCode::kShiftRight;
            shift.location = operation.location;
            shift.operands = {
                bit_container_operand(1, type),
                Operand::immediate(
                    sign_extend ? std::to_string(type.bit_width - position - width)
                                : position_spelling,
                    type),
            };
            const ValueId shifted = builder.next_value();
            shift.results = {shifted};
            shift.result_types = {type};
            value_types[shifted] = type;
            block->operations.push_back(std::move(shift));
            const std::uint64_t mask =
                width == 64 ? ~std::uint64_t{0}
                            : (width == 0 ? 0 : ((std::uint64_t{1} << width) - 1));
            if (sign_extend) {
                operation.opcode = OpCode::kShiftRight;
                operation.attributes["signed"] = "true";
                operation.operands = {
                    Operand::value_ref(shifted, type),
                    Operand::immediate(std::to_string(type.bit_width - width), type),
                };
            } else {
                operation.opcode = OpCode::kBitAnd;
                operation.operands = {
                    Operand::value_ref(shifted, type),
                    Operand::immediate(std::to_string(mask), type),
                };
            }
        } else if (root == "abs" || root == "min" || root == "max") {
            const Type type = ptx_scalar_type(instruction.opcode);
            for (std::size_t i = 0; i < operation.results.size(); ++i) {
                operation.result_types[i] = type;

            }
            operation.opcode = OpCode::kCall;
            operation.attributes["builtin"] = "true";
            operation.attributes["callee"] =
                root == "abs"
                    ? (type.kind == TypeKind::kFloat ? "fabs" : "__cumetal_signed_abs")
                    : (root == "min" ? "min" : "max");
            if ((root == "min" || root == "max") && has_signed_integer_type(instruction.opcode)) {
                operation.attributes["signed"] = "true";
            }
            const std::size_t arity = root == "abs" ? 1 : 2;
            for (std::size_t i = 0; i < arity; ++i) {
                operation.operands.push_back(bit_container_operand(i + 1, type));
            }
        } else if (root == "call" && instruction.operands.size() >= 3 &&
                   call_prototypes.contains(trim(instruction.operands.back()))) {
            // Indirect call through a function token (vtable dispatch):
            //   call %target, (args), prototype_N;
            //   call (ret), %target, (args), prototype_N;
            const CallPrototype& prototype =
                call_prototypes.at(trim(instruction.operands.back()));
            const bool indirect_has_return = instruction.operands.size() == 4;
            if ((!indirect_has_return && instruction.operands.size() != 3) ||
                prototype.returns.size() > 1 ||
                (indirect_has_return && prototype.returns.empty()) ||
                (!indirect_has_return && !prototype.returns.empty())) {
                return fail(&instruction, "malformed PTX indirect call");
            }
            const std::string target_register =
                first_register(instruction.operands[indirect_has_return ? 1 : 0]);
            const auto target_found = environment->find(target_register);
            if (target_found == environment->end() ||
                value_types.at(target_found->second) != Type::integer(64)) {
                return fail(&instruction,
                            "indirect PTX call target is not a 64-bit function token");
            }
            operation.opcode = OpCode::kIndirectCall;
            operation.operands = {Operand::value_ref(target_found->second,
                                                     Type::integer(64))};
            const std::vector<std::string> argument_names =
                grouped_names(instruction.operands[indirect_has_return ? 2 : 1]);
            if (argument_names.size() != prototype.parameters.size()) {
                return fail(&instruction,
                            "indirect PTX call argument count does not match its prototype");
            }
            std::vector<Operand> call_arguments;
            for (std::size_t i = 0; i < argument_names.size(); ++i) {
                const auto slot = call_parameter_slots.find(argument_names[i]);
                if (slot == call_parameter_slots.end()) {
                    return fail(&instruction,
                                "indirect PTX call argument slot unavailable");
                }
                Operand argument = slot->second;
                call_parameter_slots.erase(slot);
                const std::uint32_t expected_bits =
                    prototype.parameters[i].bit_width;
                const std::uint32_t actual_bits = argument.type.is_pointer()
                                                      ? 64
                                                      : argument.type.bit_width;
                if (actual_bits != expected_bits) {
                    return fail(&instruction,
                                "indirect PTX call argument width does not match its prototype");
                }
                call_arguments.push_back(argument);
            }
            // Candidate set: defined device functions whose PTX signature
            // matches the prototype by arity and bit width.
            std::vector<std::string> callees;
            std::vector<std::string> callee_tokens;
            const auto width_of = [](const std::string& ptx_type) -> unsigned {
                unsigned bits = 0;
                for (const char c : ptx_type)
                    if (c >= '0' && c <= '9') bits = bits * 10 + (c - '0');
                return bits;
            };
            for (const auto& [name, candidate] : device_functions) {
                if (candidate->params.size() != prototype.parameters.size() ||
                    candidate->return_params.size() != prototype.returns.size())
                    continue;
                bool matches = true;
                for (std::size_t i = 0; i < prototype.parameters.size() && matches; ++i)
                    matches = width_of(candidate->params[i].type) ==
                              prototype.parameters[i].bit_width;
                for (std::size_t i = 0; i < prototype.returns.size() && matches; ++i)
                    matches = width_of(candidate->return_params[i].type) ==
                              prototype.returns[i].bit_width;
                if (!matches) continue;
                callees.push_back(name);
                callee_tokens.push_back(std::to_string(device_kernel_token(name)));
            }
            if (callees.empty()) {
                return fail(&instruction,
                            "indirect PTX call has no typed candidate for its prototype");
            }
            // Convert arguments to the candidates' agreed IR types, exactly
            // as direct calls do (a saved device address arrives as i64 and
            // becomes the candidate's pointer parameter).
            for (std::size_t i = 0; i < call_arguments.size(); ++i) {
                std::optional<Type> agreed;
                for (const std::string& name : callees) {
                    const auto found = std::find_if(
                        result.module.functions.begin(), result.module.functions.end(),
                        [&](const Function& function) { return function.name == name; });
                    if (found == result.module.functions.end() ||
                        i >= found->arguments.size()) {
                        // Candidate not imported yet: keep the slot type.
                        if (!agreed.has_value()) agreed = call_arguments[i].type;
                        continue;
                    }
                    if (!agreed.has_value()) {
                        agreed = found->arguments[i].type;
                    } else if (*agreed != found->arguments[i].type) {
                        agreed = std::nullopt;
                        break;
                    }
                }
                if (!agreed.has_value()) {
                    return fail(&instruction,
                                "indirect PTX call candidates disagree on an argument type");
                }
                Operand argument = call_arguments[i];
                if (!(argument.type == *agreed)) {
                    if (type_size(argument.type) != type_size(*agreed)) {
                        return fail(&instruction,
                                    "indirect PTX call argument does not fit the candidate type");
                    }
                    Operation conversion;
                    conversion.opcode = OpCode::kConvert;
                    conversion.location = operation.location;
                    conversion.operands.push_back(argument);
                    const ValueId converted = builder.next_value();
                    conversion.results.push_back(converted);
                    conversion.result_types.push_back(*agreed);
                    conversion.attributes["bitcast"] = "true";
                    value_types[converted] = *agreed;
                    block->operations.push_back(std::move(conversion));
                    argument = Operand::value_ref(converted, *agreed);
                }
                operation.operands.push_back(argument);
            }
            // Hidden arguments travel through the dispatch in the same
            // canonical order direct helper calls append them.
            const auto any_candidate = [&](const std::unordered_set<std::string>& set) {
                return std::any_of(callees.begin(), callees.end(), [&](const std::string& name) {
                    return set.contains(name);
                });
            };
            std::string hidden_args;
            if (any_candidate(heap_functions)) {
                if (!heap_buffer.has_value())
                    return fail(&instruction, "missing device heap binding for indirect PTX call");
                operation.operands.push_back(*heap_buffer);
                hidden_args = "heap";
            }
            if (any_candidate(printf_functions)) {
                if (!printf_buffer.has_value() || !printf_capacity.has_value())
                    return fail(&instruction, "missing printf binding for indirect PTX call");
                operation.operands.push_back(*printf_buffer);
                operation.operands.push_back(*printf_capacity);
                if (!hidden_args.empty()) hidden_args += ',';
                hidden_args += "printf";
            }
            if (any_candidate(launch_queue_functions)) {
                if (!launch_queue_buffer.has_value() || !launch_queue_capacity.has_value())
                    return fail(&instruction, "missing device launch queue binding for indirect PTX call");
                operation.operands.push_back(*launch_queue_buffer);
                operation.operands.push_back(*launch_queue_capacity);
                if (!hidden_args.empty()) hidden_args += ',';
                hidden_args += "queue";
            }
            if (any_candidate(constant_functions))
                return fail(&instruction,
                            "indirect PTX call to a device helper that reads __constant__ memory is unsupported");
            if (!hidden_args.empty())
                operation.attributes["hidden_args"] = hidden_args;
            std::ostringstream callee_list;
            std::ostringstream token_list;
            for (std::size_t i = 0; i < callees.size(); ++i) {
                if (i != 0) {
                    callee_list << ',';
                    token_list << ',';
                }
                callee_list << callees[i];
                token_list << callee_tokens[i];
            }
            operation.attributes["callees"] = callee_list.str();
            operation.attributes["callee_tokens"] = token_list.str();
            if (indirect_has_return) {
                operation.result_types = {prototype.returns.front()};
                if (destinations.empty())
                    return fail(&instruction, "indirect PTX call result was not captured");
                (*environment)[destinations.front()] = operation.results.front();
            }
            if (!append_guard(&operation, instruction, *environment)) return false;
            block->operations.push_back(std::move(operation));
            return true;
        } else if (root == "call") {
            const bool has_return = instruction.operands.size() == 3;
            if ((!has_return && instruction.operands.size() != 2) ||
                (has_return && grouped_names(instruction.operands[0]).size() != 1)) {
                return fail(&instruction, "malformed or multi-result PTX call");
            }
            const std::size_t callee_index = has_return ? 1 : 0;
            const std::size_t arguments_index = has_return ? 2 : 1;
            const std::string callee = trim(instruction.operands[callee_index]);
            if (callee == "vprintf" || callee == "printf") {
                const auto decoded = printf_calls.find(instruction.line);
                if (decoded == printf_calls.end() || !printf_buffer.has_value() ||
                    !printf_capacity.has_value()) {
                    return fail(&instruction,
                                "typed printf is missing its decoded ring-buffer ABI");
                }
                operation.opcode = OpCode::kPrintf;
                operation.operands = {*printf_buffer, *printf_capacity};
                operation.attributes["format_id"] =
                    std::to_string(decoded->second.format_id);
                if (decoded->second.null_format) {
                    operation.attributes["null_format"] = "true";
                }
                std::ostringstream widths;
                for (std::size_t i = 0; i < decoded->second.arguments.size(); ++i) {
                    const int bits = decoded->second.argument_bits[i];
                    if (bits != 32 && bits != 64) {
                        return fail(&instruction,
                                    "typed printf argument is not 32 or 64 bits");
                    }
                    if (i != 0) widths << ',';
                    widths << bits;
                    operation.operands.push_back(operand_for(
                        decoded->second.arguments[i], *environment,
                        Type::integer(static_cast<std::uint32_t>(bits))));
                }
                operation.attributes["argument_bits"] = widths.str();
                if (has_return) {
                    operation.result_types = {Type::integer(32)};
                    (*environment)[destinations.front()] = operation.results.front();
                }
                if (!append_guard(&operation, instruction, *environment)) return false;
                block->operations.push_back(std::move(operation));
                return true;
            }
            if (is_heap_alloc_callee(callee) || is_heap_free_callee(callee)) {
                if (!heap_buffer.has_value()) {
                    return fail(&instruction,
                                "device heap call is missing its hidden heap binding");
                }
                const std::vector<std::string> heap_argument_names =
                    grouped_names(instruction.operands[arguments_index]);
                if (heap_argument_names.size() != 1) {
                    return fail(&instruction, "device heap call expects one argument");
                }
                const auto heap_slot =
                    call_parameter_slots.find(heap_argument_names.front());
                if (heap_slot == call_parameter_slots.end()) {
                    return fail(&instruction, "device heap call argument slot '" +
                                                  heap_argument_names.front() +
                                                  "' was not initialized");
                }
                Operand heap_argument = heap_slot->second;
                call_parameter_slots.erase(heap_argument_names.front());
                if (is_heap_alloc_callee(callee)) {
                    if (heap_argument.type != Type::integer(64)) {
                        Operation widen;
                        widen.opcode = OpCode::kConvert;
                        widen.location = operation.location;
                        widen.operands = {heap_argument};
                        const ValueId widened = builder.next_value();
                        widen.results = {widened};
                        widen.result_types = {Type::integer(64)};
                        value_types[widened] = Type::integer(64);
                        block->operations.push_back(std::move(widen));
                        heap_argument =
                            Operand::value_ref(widened, Type::integer(64));
                    }
                    operation.opcode = OpCode::kDeviceMalloc;
                    operation.operands = {*heap_buffer, heap_argument};
                    operation.result_types = {
                        Type::pointer(Type::integer(8), AddressSpace::kDevice)};
                    if (!has_return || destinations.empty()) {
                        return fail(&instruction,
                                    "device allocation result was not captured");
                    }
                    (*environment)[destinations.front()] = operation.results.front();
                } else {
                    operation.opcode = OpCode::kDeviceFree;
                    operation.operands = {*heap_buffer, heap_argument};
                    operation.result_types = {};
                }
                if (!append_guard(&operation, instruction, *environment)) return false;
                block->operations.push_back(std::move(operation));
                return true;
            }
            if (is_launch_queue_callee(callee)) {
                if (!launch_queue_buffer.has_value() ||
                    !launch_queue_capacity.has_value()) {
                    return fail(&instruction,
                                "device launch queue call is missing its hidden queue binding");
                }
                const std::vector<std::string> queue_argument_names =
                    grouped_names(instruction.operands[arguments_index]);
                const auto slot_operand = [&](const std::string& name,
                                              const Type& type) -> std::optional<Operand> {
                    const auto slot = call_parameter_slots.find(name);
                    if (slot == call_parameter_slots.end()) return std::nullopt;
                    Operand value = slot->second;
                    call_parameter_slots.erase(name);
                    if (value.type == type) return value;
                    if (value.type.kind != TypeKind::kInteger ||
                        type.kind != TypeKind::kInteger)
                        return std::nullopt;
                    Operation widen;
                    widen.opcode = OpCode::kConvert;
                    widen.location = operation.location;
                    widen.operands = {value};
                    const ValueId widened = builder.next_value();
                    widen.results = {widened};
                    widen.result_types = {type};
                    value_types[widened] = type;
                    block->operations.push_back(std::move(widen));
                    return Operand::value_ref(widened, type);
                };
                if (callee == "cudaGetParameterBuffer") {
                    if (queue_argument_names.size() != 2) {
                        return fail(&instruction,
                                    "cudaGetParameterBuffer expects two arguments");
                    }
                    const auto alignment = slot_operand(queue_argument_names[0],
                                                        Type::integer(64));
                    const auto size = slot_operand(queue_argument_names[1],
                                                   Type::integer(64));
                    if (!alignment || !size) {
                        return fail(&instruction,
                                    "cudaGetParameterBuffer argument slots unavailable");
                    }
                    operation.opcode = OpCode::kDeviceParamBuffer;
                    operation.operands = {*launch_queue_buffer,
                                          *launch_queue_capacity, *alignment, *size};
                    operation.result_types = {
                        Type::pointer(Type::integer(8), AddressSpace::kDevice)};
                    if (!has_return || destinations.empty()) {
                        return fail(&instruction,
                                    "cudaGetParameterBuffer result was not captured");
                    }
                    (*environment)[destinations.front()] = operation.results.front();
                } else if (callee == "cudaMemcpyAsync") {
                    if (queue_argument_names.size() != 5) {
                        return fail(&instruction,
                                    "device cudaMemcpyAsync expects five arguments");
                    }
                    const auto pointer_slot = [&](const std::string& name)
                        -> std::optional<Operand> {
                        const auto slot = call_parameter_slots.find(name);
                        if (slot == call_parameter_slots.end()) return std::nullopt;
                        Operand value = slot->second;
                        call_parameter_slots.erase(name);
                        if (value.type.kind != TypeKind::kPointer) return std::nullopt;
                        return value;
                    };
                    const auto destination = pointer_slot(queue_argument_names[0]);
                    const auto source = pointer_slot(queue_argument_names[1]);
                    const auto count = slot_operand(queue_argument_names[2],
                                                    Type::integer(64));
                    const auto kind = slot_operand(queue_argument_names[3],
                                                   Type::integer(32));
                    // A cudaStream_t argument may arrive as a pointer slot;
                    // its bits are the stream value. Check that shape first
                    // because slot_operand consumes the slot either way.
                    std::optional<Operand> stream;
                    {
                        const auto slot =
                            call_parameter_slots.find(queue_argument_names[4]);
                        if (slot != call_parameter_slots.end() &&
                            slot->second.type.kind == TypeKind::kPointer) {
                            Operand pointer_value = slot->second;
                            call_parameter_slots.erase(slot);
                            Operation cast;
                            cast.opcode = OpCode::kConvert;
                            cast.location = operation.location;
                            cast.operands = {pointer_value};
                            const ValueId casted = builder.next_value();
                            cast.results = {casted};
                            cast.result_types = {Type::integer(64)};
                            value_types[casted] = Type::integer(64);
                            block->operations.push_back(std::move(cast));
                            stream = Operand::value_ref(casted, Type::integer(64));
                        }
                    }
                    if (!stream) {
                        stream = slot_operand(queue_argument_names[4],
                                              Type::integer(64));
                    }
                    if (!destination || !source || !count || !kind || !stream) {
                        return fail(&instruction,
                                    "device cudaMemcpyAsync argument slots unavailable");
                    }
                    operation.opcode = OpCode::kDeviceMemcpyAsync;
                    operation.operands = {*launch_queue_buffer, *destination, *source,
                                          *count, *kind, *stream};
                    operation.result_types = {Type::integer(32)};
                    if (!has_return || destinations.empty()) {
                        return fail(&instruction,
                                    "device cudaMemcpyAsync result was not captured");
                    }
                    (*environment)[destinations.front()] = operation.results.front();
                } else {
                    if (queue_argument_names.size() != 6) {
                        return fail(&instruction,
                                    "cudaLaunchDevice expects six arguments");
                    }
                    const auto token = slot_operand(queue_argument_names[0],
                                                    Type::integer(64));
                    const auto params = slot_operand(
                        queue_argument_names[1],
                        Type::pointer(Type::integer(8), AddressSpace::kDevice));
                    const auto shared = slot_operand(queue_argument_names[4],
                                                     Type::integer(32));
                    const auto stream = slot_operand(queue_argument_names[5],
                                                     Type::integer(64));
                    if (!token || !params || !shared || !stream) {
                        return fail(&instruction,
                                    "cudaLaunchDevice argument slots unavailable");
                    }
                    operation.opcode = OpCode::kDeviceLaunch;
                    operation.operands = {*launch_queue_buffer, *token, *params};
                    for (const std::size_t config_index : {2u, 3u}) {
                        const auto fields =
                            call_parameter_slot_fields.find(queue_argument_names[config_index]);
                        if (fields == call_parameter_slot_fields.end()) {
                            return fail(&instruction,
                                        "cudaLaunchDevice launch configuration unavailable");
                        }
                        for (const std::int64_t byte_offset : {0, 4, 8}) {
                            const auto field = fields->second.find(byte_offset);
                            if (field == fields->second.end() ||
                                field->second.type != Type::integer(32)) {
                                return fail(&instruction,
                                            "cudaLaunchDevice launch configuration field unavailable");
                            }
                            operation.operands.push_back(field->second);
                        }
                        call_parameter_slot_fields.erase(fields);
                    }
                    operation.operands.push_back(*shared);
                    operation.operands.push_back(*stream);
                    operation.result_types = {Type::integer(32)};
                    if (!has_return || destinations.empty()) {
                        return fail(&instruction,
                                    "cudaLaunchDevice result was not captured");
                    }
                    (*environment)[destinations.front()] = operation.results.front();
                }
                if (!append_guard(&operation, instruction, *environment)) return false;
                block->operations.push_back(std::move(operation));
                return true;
            }
            const bool builtin_call = cuda_builtin_signature(callee).has_value();
            const auto signature = call_signature(instruction, callee);
            if (!signature) return false;
            const std::vector<std::string> argument_names =
                grouped_names(instruction.operands[arguments_index]);
            if (argument_names.size() != signature->argument_types.size()) {
                return fail(&instruction, "device call target '" + callee +
                                              "' received the wrong argument count");
            }
            operation.opcode = signature->opcode;
            if (signature->opcode == OpCode::kCall) {
                operation.attributes["callee"] = signature->metal_name;
                if (builtin_call) operation.attributes["builtin"] = "true";
            }
            for (const auto& [key, value] : signature->attributes)
                operation.attributes[key] = value;
            if (!signature->fp64_conversion.empty()) {
                operation.attributes["fp64_conversion"] =
                    signature->fp64_conversion;
            }
            if (!signature->rounding_mode.empty()) {
                operation.attributes["rounding_mode"] = signature->rounding_mode;
            }
            // A double crosses the call boundary as its 64-bit storage word;
            // mark the op whenever the signature carries binary64 anywhere --
            // __nv_sincos is void-returning but still takes a double input.
            const bool signature_uses_fp64 =
                signature->return_type == Type::floating(64) ||
                std::any_of(signature->argument_types.begin(),
                            signature->argument_types.end(),
                            [](const Type& argument_type) {
                                return argument_type == Type::floating(64);
                            });
            if (signature_uses_fp64) {
                operation.attributes["fp64_mode"] =
                    result.module.attributes.at("fp64_mode");
            }
            for (std::size_t i = 0; i < argument_names.size(); ++i) {
                const std::string& argument_name = argument_names[i];
                Operand argument;
                if (signature->argument_types[i].kind == TypeKind::kAggregate) {
                    const auto fields =
                        call_parameter_slot_fields.find(argument_name);
                    if (fields == call_parameter_slot_fields.end()) {
                        return fail(&instruction,
                                    "aggregate call parameter slot '" +
                                        argument_name + "' was not initialized");
                    }
                    const std::optional<Operand> aggregate =
                        materialize_aggregate(
                            block, &instruction, signature->argument_types[i],
                            fields->second,
                            "aggregate call parameter slot '" + argument_name +
                                "'");
                    if (!aggregate.has_value()) return false;
                    argument = *aggregate;
                } else {
                    const auto slot = call_parameter_slots.find(argument_name);
                    const Type& declared = signature->argument_types[i];
                    if (slot != call_parameter_slots.end()) {
                        argument = slot->second;
                    } else if (device_functions.contains(callee) && declared.is_scalar() &&
                               (declared.kind == TypeKind::kInteger ||
                                declared.kind == TypeKind::kFloat)) {
                        // Clang writes no st.param for an argument whose value is
                        // undefined, typically one the callee ignores.
                        argument = Operand::immediate("0", declared);
                    } else {
                        return fail(&instruction, "call parameter slot '" +
                                                      argument_name +
                                                      "' was not initialized");
                    }
                }
                if (is_wmma_marker_callee(callee) &&
                    (!argument.type.is_pointer() ||
                     (argument.type.address_space != AddressSpace::kThreadgroup &&
                      argument.type.address_space != AddressSpace::kNone)))
                    return fail(&instruction, "WMMA marker '" + callee +
                                                  "' requires threadgroup tile pointers");
                if (address_cancellation_applied && signature->argument_types[i].is_pointer() &&
                    !proven_pointer_or_null(argument))
                    return fail(&instruction, "pointer call argument has an unproven scalar address after cancellation");
                if (!(argument.type == signature->argument_types[i])) {
                    if (type_size(argument.type) != type_size(signature->argument_types[i])) {
                        return fail(&instruction, "PTX call parameter value does not fit its declared argument type");
                    }
                    Operation conversion;
                    conversion.opcode = OpCode::kConvert;
                    conversion.location = operation.location;
                    conversion.operands.push_back(argument);
                    const ValueId converted = builder.next_value();
                    conversion.results.push_back(converted);
                    conversion.result_types.push_back(signature->argument_types[i]);
                    conversion.attributes["bitcast"] = "true";
                    value_types[converted] = signature->argument_types[i];
                    block->operations.push_back(std::move(conversion));
                    argument = Operand::value_ref(converted, signature->argument_types[i]);
                }
                operation.operands.push_back(std::move(argument));
                call_parameter_slots.erase(argument_name);
                call_parameter_slot_fields.erase(argument_name);
            }
            // Hidden trailing arguments follow the same order the callee's
            // definition builds them in: promoted globals first, printf last.
            if (!builtin_call) {
                if (const auto helper_uses = helper_global_uses.find(callee);
                    helper_uses != helper_global_uses.end()) {
                    for (const std::string& name : helper_uses->second) {
                        const auto binding = module_global_values.find(name);
                        if (binding == module_global_values.end()) {
                            return fail(&instruction,
                                        "missing promoted CUDA device global '" + name +
                                            "' for PTX device helper '" + callee + "'");
                        }
                        operation.operands.push_back(binding->second);
                    }
                }
            }
            if (!builtin_call && heap_functions.contains(callee)) {
                if (!heap_buffer.has_value()) {
                    return fail(&instruction,
                                "missing transitive device heap binding for PTX device helper");
                }
                operation.operands.push_back(*heap_buffer);
            }
            if (!builtin_call && printf_functions.contains(callee)) {
                if (!printf_buffer.has_value() || !printf_capacity.has_value()) {
                    return fail(&instruction,
                                "missing transitive printf binding for PTX device helper");
                }
                operation.operands.push_back(*printf_buffer);
                operation.operands.push_back(*printf_capacity);
            }
            if (!builtin_call && launch_queue_functions.contains(callee)) {
                if (!launch_queue_buffer.has_value() ||
                    !launch_queue_capacity.has_value()) {
                    return fail(&instruction,
                                "missing transitive device launch queue binding for PTX device helper");
                }
                operation.operands.push_back(*launch_queue_buffer);
                operation.operands.push_back(*launch_queue_capacity);
            }
            if (!builtin_call && constant_functions.contains(callee)) {
                if (!module_constant_buffer.has_value()) {
                    return fail(&instruction,
                                "missing transitive constant buffer binding for PTX device helper");
                }
                operation.operands.push_back(*module_constant_buffer);
            }
            if (has_return) {
                if (signature->return_type.kind == TypeKind::kVoid) {
                    return fail(&instruction, "void device call target '" + callee +
                                                  "' was given a return slot");
                }
                operation.result_types = {signature->return_type};
            }
            if (builtin_call && signature->tolerance_bounded) {
                result.module.semantic_quality = SemanticQuality::kToleranceBounded;
                const std::string caveat =
                    "Metal-missing float math functions use numerically tested typed expansions";
                if (std::find(result.module.semantic_caveats.begin(),
                              result.module.semantic_caveats.end(), caveat) ==
                    result.module.semantic_caveats.end()) {
                    result.module.semantic_caveats.push_back(caveat);
                }
            }
            // Preserve the mode-specific VF64 implementation's contract
            // instead of reporting a binary32 fallback.
            const auto mode = result.module.attributes.find("fp64_mode");
            const bool vf64_math = builtin_call && signature->fp64_via_f32 &&
                mode != result.module.attributes.end() &&
                has_vf64_math_support(mode->second, signature->metal_name) &&
                std::all_of(signature->argument_types.begin(), signature->argument_types.end(),
                            [](const Type& type) { return type == Type::floating(64); });
            if (vf64_math && mode->second == "wide48") {
                if (result.module.semantic_quality == SemanticQuality::kExact) {
                    result.module.semantic_quality = SemanticQuality::kToleranceBounded;
                }
                const std::string caveat = kWide48HypotCaveat;
                if (std::find(result.module.semantic_caveats.begin(),
                              result.module.semantic_caveats.end(), caveat) ==
                    result.module.semantic_caveats.end()) {
                    result.module.semantic_caveats.push_back(caveat);
                }
            }
            if (builtin_call && signature->fp64_via_f32 && !vf64_math) {
                if (result.module.semantic_quality == SemanticQuality::kExact) {
                    result.module.semantic_quality = SemanticQuality::kSemanticEmulation;
                }
                const std::string caveat = kFp64LibdeviceViaF32Caveat;
                if (std::find(result.module.semantic_caveats.begin(),
                              result.module.semantic_caveats.end(), caveat) ==
                    result.module.semantic_caveats.end()) {
                    result.module.semantic_caveats.push_back(caveat);
                }
            }
        } else {
            operation.opcode = arithmetic_opcode(root);
            if (operation.opcode == OpCode::kInvalid) {
                return fail(&instruction, "PTX opcode '" + instruction.opcode +
                                              "' has no CuMetal IR normalization");
            }
            const std::size_t first_source = destinations.empty() ? 0 : 1;
            const Type source_type = ptx_scalar_type(instruction.opcode);
            // mul.wide / mad.wide produce a result twice as wide as their
            // operands: the operands are sign- or zero-extended first and the
            // destination register is 64-bit. Typing the product at the operand
            // width turned `mul.wide.s32 %rd, %r, 4` -- the byte offset of every
            // indexed access -- into a 32-bit multiply added to a pointer, which
            // both truncates real offsets and trips an Apple compiler
            // miscompile of 32-bit pointer displacements.
            const bool wide_product =
                (root == "mul" || root == "mad") &&
                source_type.kind == TypeKind::kInteger &&
                instruction.opcode.find(".wide.") != std::string::npos;
            const Type arithmetic_type =
                wide_product ? Type::integer(source_type.bit_width * 2) : source_type;
            const bool wide_signed = wide_product && has_signed_integer_type(instruction.opcode);
            for (std::size_t i = first_source; i < instruction.operands.size(); ++i) {
                Operand operand = bit_container_operand(i, source_type);
                if (wide_product && operand.type.kind == TypeKind::kInteger &&
                    operand.type.bit_width == source_type.bit_width) {
                    Operation extend;
                    extend.opcode = OpCode::kConvert;
                    extend.location = operation.location;
                    extend.operands.push_back(operand);
                    const ValueId extended = builder.next_value();
                    extend.results.push_back(extended);
                    extend.result_types.push_back(arithmetic_type);
                    if (wide_signed) extend.attributes["signed_input"] = "true";
                    value_types[extended] = arithmetic_type;
                    block->operations.push_back(std::move(extend));
                    operand = Operand::value_ref(extended, arithmetic_type);
                }
                operation.operands.push_back(std::move(operand));
            }
            if (wide_product) {
                for (std::size_t i = 0; i < operation.results.size(); ++i) {
                    if (i < operation.result_types.size() &&
                        !operation.result_types[i].is_pointer()) {
                        operation.result_types[i] = arithmetic_type;

                    }
                }
            }
            if (root == "add" && std::any_of(operation.operands.begin(), operation.operands.end(),
                                               [](const Operand& operand) { return operand.type.is_pointer(); })) {
                const auto pointers = std::count_if(operation.operands.begin(), operation.operands.end(),
                    [](const Operand& operand) { return operand.type.is_pointer(); });
                if (operation.operands.size() != 2 || pointers != 1 || source_type != Type::integer(64) ||
                    std::any_of(operation.operands.begin(), operation.operands.end(), [](const Operand& operand) {
                        return !operand.type.is_pointer() && operand.type != Type::integer(64);
                    })) return fail(&instruction, "pointer addition requires one pointer and a 64-bit integer byte offset");
                // PTX addition is commutative. Keep the base first in the IR
                // so every downstream offset/provenance consumer sees the
                // same representation for offset+base and base+offset.
                if (operation.operands[1].type.is_pointer())
                    std::swap(operation.operands[0], operation.operands[1]);
            }
            if (root == "sub" && std::any_of(operation.operands.begin(), operation.operands.end(),
                                               [](const Operand& operand) { return operand.type.is_pointer(); })) {
                if (operation.operands.size() != 2 || !operation.operands[0].type.is_pointer() ||
                    operation.operands[1].type != Type::integer(64) || source_type != Type::integer(64))
                    return fail(&instruction, "pointer subtraction requires a pointer minus a 64-bit integer byte offset");
                if (operation.result_types.empty() || !operation.result_types[0].is_pointer())
                    return fail(&instruction, "pointer subtraction lost its result address space");
                operation.attributes["offset_direction"] = "subtract";
                operation.attributes["offset_unit"] = "bytes";
            }
            if (!operation.result_types.empty() && operation.result_types.front().is_pointer()) {
                if (root == "mad") {
                    if (operation.operands.size() != 3 ||
                        !operation.operands[2].type.is_pointer()) {
                        return fail(&instruction,
                                    "pointer mad requires the base pointer as its addend");
                    }
                    Operation product;
                    product.opcode = OpCode::kMul;
                    product.location = operation.location;
                    product.operands = {operation.operands[0], operation.operands[1]};
                    const ValueId product_value = builder.next_value();
                    product.results = {product_value};
                    product.result_types = {arithmetic_type};
                    value_types[product_value] = arithmetic_type;
                    block->operations.push_back(std::move(product));
                    const Operand base = operation.operands[2];
                    operation.opcode = OpCode::kPointerOffset;
                    operation.operands = {
                        base, Operand::value_ref(product_value, arithmetic_type)};
                    operation.attributes["offset_unit"] = "bytes";
                } else {
                    operation.opcode = OpCode::kPointerOffset;
                    operation.attributes["offset_unit"] = "bytes";
                }
                for (const Operand& operand : operation.operands) {
                    if (operand.kind != OperandKind::kValue) continue;
                    const auto provenance = function->pointer_provenance.find(operand.value);
                    if (provenance != function->pointer_provenance.end()) {
                        function->pointer_provenance[operation.results.front()] = provenance->second;
                        break;
                    }
                }
            } else if (root == "mad") {
                operation.attributes["combined"] = "mul_add";
            }
            // PTX ISA: add/sub/mul with an explicit rounding modifier are
            // "treated conservatively" and never fused into an FMA. This is
            // how nvcc spells __fadd_rn/__fmul_rn; plain add.f32/mul.f32
            // may still be contracted.
            if ((root == "add" || root == "sub" || root == "mul") &&
                instruction.opcode.find(".rn.") != std::string::npos &&
                (instruction.opcode.ends_with(".f32") || instruction.opcode.ends_with(".f64"))) {
                operation.attributes["fp_contract"] = "off";
            }
            if (root == "mul" &&
                instruction.opcode.find(".hi.") != std::string::npos) {
                operation.attributes["high_half"] = "true";
                if (has_signed_integer_type(instruction.opcode)) {
                    operation.attributes["signed"] = "true";
                }
            }
            if (has_signed_integer_type(instruction.opcode) &&
                (root == "div" || root == "rem" || root == "shr")) {
                operation.attributes["signed"] = "true";
            }
            if (root == "shl" || root == "shr") {
                operation.attributes["shift_clamp"] = "true";
            }
        }

        if (!append_guard(&operation, instruction, *environment)) return false;
        if ((root == "cvt" || starts_with(instruction.opcode, "ld.param")) && operation.results.size() == 1 &&
            operation.result_types.size() == 1 &&
            value_types.at(operation.results.front()) != operation.result_types.front()) {
            const auto destination = operation.results.front();
            const auto storage = value_types.at(destination);
            const auto format = operation.result_types.front();
            if (storage.kind != TypeKind::kInteger || storage.bit_width <= format.bit_width ||
                (format.kind != TypeKind::kInteger && format.kind != TypeKind::kFloat))
                return fail(&instruction, "unsupported PTX conversion destination container");
            const auto converted = builder.next_value();
            const auto conversion_location = operation.location;
            operation.results = {converted};
            value_types[converted] = format;
            block->operations.push_back(std::move(operation));
            auto bits = Operand::value_ref(converted, format);
            if (format.kind == TypeKind::kFloat)
                bits = expressions.bit_container(bits, Type::integer(format.bit_width));
            Operation extension;
            extension.opcode = OpCode::kConvert;
            extension.location = conversion_location;
            extension.results = {destination};
            extension.result_types = {storage};
            extension.operands = {bits};
            extension.attributes["ptx_opcode"] = instruction.opcode;
            if (format.kind == TypeKind::kInteger &&
                (root == "cvt" ? cvt_has_signed_destination(instruction.opcode) : has_signed_integer_type(instruction.opcode)))
                extension.attributes["signed_input"] = "true";
            if (!append_guard(&extension, instruction, *environment)) return false;
            block->operations.push_back(std::move(extension));
        } else {
            block->operations.push_back(std::move(operation));
        }
        for (std::size_t i = 0; i < destinations.size(); ++i) {
            if (i < instruction_results[&instruction].size()) {
                (*environment)[destinations[i]] = instruction_results[&instruction][i];
            }
        }
        return true;
    }

    Successor make_successor(std::size_t source_index, std::size_t target_index,
                             BasicBlock* block = nullptr) {
        Successor successor;
        successor.block = raw_blocks[target_index].id;
        for (const auto& [name, argument] : block_arguments[target_index]) {
            ValueId incoming_value = outgoing[source_index].at(name);
            // A bit-container join resolves to one type; an edge carrying the
            // other reading of the same 32/64 bits is bitcast here rather than
            // rejected, which is what a `.b32` register means.
            const auto argument_type = value_types.find(argument);
            const auto incoming_type = value_types.find(incoming_value);
            if (block != nullptr && argument_type != value_types.end() &&
                incoming_type != value_types.end() && argument_type->second != incoming_type->second &&
                !argument_type->second.is_pointer() && !incoming_type->second.is_pointer() &&
                argument_type->second.bit_width == incoming_type->second.bit_width &&
                scalar_join_container(name, incoming_type->second, argument_type->second) ==
                    argument_type->second) {
                Operation conversion;
                conversion.opcode = OpCode::kConvert;
                conversion.results = {builder.next_value()};
                conversion.result_types = {argument_type->second};
                conversion.operands.push_back(
                    Operand::value_ref(incoming_value, incoming_type->second));
                conversion.attributes["bitcast"] = "true";
                value_types[conversion.results.front()] = argument_type->second;
                incoming_value = conversion.results.front();
                block->operations.push_back(std::move(conversion));
            }
            successor.arguments.push_back(incoming_value);
        }
        return successor;
    }

    bool materialize_function() {
        Function function;
        function.name = entry->name;
        function.is_kernel = is_kernel;
        if (entry->return_params.size() > 1) {
            return fail(nullptr,
                        "typed PTX device functions support at most one return value");
        }
        function.return_type = entry->return_params.empty()
                                   ? Type::void_type()
                                   : parameter_type(entry->return_params.front());
        if (is_kernel) {
            function.kernel_abi = KernelAbi{};
            function.kernel_abi->max_threads_per_threadgroup =
                entry->max_threads_per_threadgroup;
        }

        for (std::size_t index = 0; index < entry->params.size(); ++index) {
            const auto& parameter = entry->params[index];
            const Type type = parameter_types[parameter.name];
            const ValueId value = builder.next_value();
            parameter_values[parameter.name] = value;
            value_types[value] = type;
            function.arguments.push_back({
                .value = value,
                .name = parameter.name,
                .type = type,
            });
            if (type.is_pointer()) {
                function.pointer_provenance[value] = {
                    .base_kind = PointerBaseKind::kKernelArgument,
                    .base_name = parameter.name,
                    .known_byte_offset = 0,
                    .alignment = 1,
                    .no_alias = false,
                };
            }
            if (is_kernel) {
                const std::uint32_t size = type_size(type);
                function.kernel_abi->arguments.push_back({
                    .name = parameter.name,
                    .kind = type.is_pointer() ? ArgumentKind::kPointer
                                              : ArgumentKind::kScalar,
                    .type = type,
                    .size = size,
                    .alignment = std::min<std::uint32_t>(size, 8),
                    .address_space = type.is_pointer() ? type.address_space
                                                       : AddressSpace::kConstant,
                    .binding_indices = {static_cast<std::uint32_t>(index)},
                });
                function.kernel_abi->bindings.push_back({
                    .kind = type.is_pointer() ? BindingKind::kBuffer
                                              : BindingKind::kBytes,
                    .binding_index = static_cast<std::uint32_t>(index),
                    .logical_argument_index = static_cast<std::uint32_t>(index),
                    .type = type,
                    .size = size,
                    .alignment = std::min<std::uint32_t>(size, 8),
                });
            }
        }

        // Registration appends referenced writable globals immediately after
        // the explicit CUDA arguments. Mirror that declaration order in the
        // typed ABI so every kernel sees the persistent registered buffer.
        if (is_kernel) {
            for (const auto& symbol : module_global_symbols) {
                const std::uint32_t binding_index =
                    static_cast<std::uint32_t>(function.arguments.size());
                if (binding_index >= 29u) {
                    return fail(
                        nullptr,
                        "CUDA device global conflicts with reserved Metal bindings");
                }
                const Type pointer_type =
                    Type::pointer(Type::integer(8), AddressSpace::kDevice);
                const ValueId value = builder.next_value();
                value_types[value] = pointer_type;
                const std::string argument_name =
                    "__cumetal_global_" + symbol.name;
                module_global_values.emplace(
                    symbol.name, Operand::value_ref(value, pointer_type));
                function.arguments.push_back({
                    .value = value,
                    .name = argument_name,
                    .type = pointer_type,
                });
                function.pointer_provenance[value] = {
                    .base_kind = PointerBaseKind::kAllocation,
                    .base_name = argument_name,
                    .known_byte_offset = 0,
                    .alignment = symbol.alignment,
                };
                const std::uint32_t logical_index =
                    static_cast<std::uint32_t>(
                        function.kernel_abi->arguments.size());
                const std::string hidden_role = "global_symbol:" + symbol.name;
                function.kernel_abi->arguments.push_back({
                    .name = argument_name,
                    .kind = ArgumentKind::kPointer,
                    .type = pointer_type,
                    .size = 8,
                    .alignment = 8,
                    .address_space = AddressSpace::kDevice,
                    .binding_indices = {binding_index},
                    .hidden_role = hidden_role,
                });
                function.kernel_abi->bindings.push_back({
                    .kind = BindingKind::kBuffer,
                    .binding_index = binding_index,
                    .logical_argument_index = logical_index,
                    .type = pointer_type,
                    .size = static_cast<std::uint32_t>(symbol.byte_size),
                    .alignment = symbol.alignment,
                    .hidden_role = hidden_role,
                });
            }
        } else if (const auto helper_uses = helper_global_uses.find(entry->name);
                   helper_uses != helper_global_uses.end()) {
            // A device helper gets the same hidden pointers as plain trailing
            // parameters. The kernel owns the buffer; the helper only borrows
            // it, so nothing is added to the host-visible ABI.
            for (const std::string& name : helper_uses->second) {
                const auto symbol = std::find_if(
                    module_global_symbols.begin(), module_global_symbols.end(),
                    [&](const ModuleConstantSymbol& candidate) {
                        return candidate.name == name;
                    });
                if (symbol == module_global_symbols.end()) {
                    return fail(nullptr, "promoted CUDA device global '" + name +
                                             "' is missing from the module layout");
                }
                const Type pointer_type =
                    Type::pointer(Type::integer(8), AddressSpace::kDevice);
                const ValueId value = builder.next_value();
                value_types[value] = pointer_type;
                const std::string argument_name = "__cumetal_global_" + name;
                module_global_values.emplace(
                    name, Operand::value_ref(value, pointer_type));
                function.arguments.push_back({
                    .value = value,
                    .name = argument_name,
                    .type = pointer_type,
                });
                function.pointer_provenance[value] = {
                    .base_kind = PointerBaseKind::kAllocation,
                    .base_name = argument_name,
                    .known_byte_offset = 0,
                    .alignment = symbol->alignment,
                };
            }
        }

        if (heap_functions.contains(entry->name)) {
            const std::uint32_t binding_index =
                static_cast<std::uint32_t>(function.arguments.size());
            if (is_kernel && binding_index >= 29u) {
                return fail(nullptr,
                            "typed device heap hidden argument conflicts with reserved Metal bindings");
            }
            const Type heap_type =
                Type::pointer(Type::integer(32), AddressSpace::kDevice);
            const ValueId heap_value = builder.next_value();
            value_types[heap_value] = heap_type;
            heap_buffer = Operand::value_ref(heap_value, heap_type);
            function.arguments.push_back({
                .value = heap_value,
                .name = "__cumetal_device_heap",
                .type = heap_type,
            });
            function.pointer_provenance[heap_value] = {
                .base_kind = PointerBaseKind::kAllocation,
                .base_name = "__cumetal_device_heap",
                .known_byte_offset = 0,
                .alignment = 4,
            };
            if (is_kernel) {
                const std::uint32_t logical_index =
                    static_cast<std::uint32_t>(
                        function.kernel_abi->arguments.size());
                function.kernel_abi->arguments.push_back({
                    .name = "__cumetal_device_heap",
                    .kind = ArgumentKind::kPointer,
                    .type = heap_type,
                    .size = 8,
                    .alignment = 8,
                    .address_space = AddressSpace::kDevice,
                    .binding_indices = {binding_index},
                    .hidden_role = "device_heap",
                });
                function.kernel_abi->bindings.push_back({
                    .kind = BindingKind::kBuffer,
                    .binding_index = binding_index,
                    .logical_argument_index = logical_index,
                    .type = heap_type,
                    .size = 0,
                    .alignment = 4,
                    .hidden_role = "device_heap",
                });
            }
        }

        if (printf_functions.contains(entry->name)) {
            std::uint32_t binding_index =
                static_cast<std::uint32_t>(function.arguments.size());
            if (is_kernel && binding_index + 1 >= 29u) {
                return fail(nullptr,
                            "typed printf hidden arguments conflict with reserved Metal bindings");
            }
            const Type buffer_type =
                Type::pointer(Type::integer(32), AddressSpace::kDevice);
            const Type capacity_type = Type::integer(32);
            const ValueId buffer = builder.next_value();
            const ValueId capacity = builder.next_value();
            value_types[buffer] = buffer_type;
            value_types[capacity] = capacity_type;
            printf_buffer = Operand::value_ref(buffer, buffer_type);
            printf_capacity = Operand::value_ref(capacity, capacity_type);
            function.arguments.push_back({
                .value = buffer,
                .name = "__cumetal_printf_buffer",
                .type = buffer_type,
            });
            function.arguments.push_back({
                .value = capacity,
                .name = "__cumetal_printf_capacity",
                .type = capacity_type,
            });
            function.pointer_provenance[buffer] = {
                .base_kind = PointerBaseKind::kAllocation,
                .base_name = "__cumetal_printf_buffer",
                .known_byte_offset = 0,
                .alignment = 4,
            };
            if (is_kernel) {
                const std::uint32_t buffer_logical =
                    static_cast<std::uint32_t>(function.kernel_abi->arguments.size());
                function.kernel_abi->arguments.push_back({
                    .name = "__cumetal_printf_buffer",
                    .kind = ArgumentKind::kPointer,
                    .type = buffer_type,
                    .size = 8,
                    .alignment = 8,
                    .address_space = AddressSpace::kDevice,
                    .binding_indices = {binding_index},
                    .hidden_role = "printf_buffer",
                });
                function.kernel_abi->bindings.push_back({
                    .kind = BindingKind::kBuffer,
                    .binding_index = binding_index++,
                    .logical_argument_index = buffer_logical,
                    .type = buffer_type,
                    .size = 0,
                    .alignment = 4,
                    .hidden_role = "printf_buffer",
                });
                const std::uint32_t capacity_logical =
                    static_cast<std::uint32_t>(function.kernel_abi->arguments.size());
                function.kernel_abi->arguments.push_back({
                    .name = "__cumetal_printf_capacity",
                    .kind = ArgumentKind::kScalar,
                    .type = capacity_type,
                    .size = 4,
                    .alignment = 4,
                    .address_space = AddressSpace::kConstant,
                    .binding_indices = {binding_index},
                    .hidden_role = "printf_capacity",
                });
                function.kernel_abi->bindings.push_back({
                    .kind = BindingKind::kBytes,
                    .binding_index = binding_index,
                    .logical_argument_index = capacity_logical,
                    .type = capacity_type,
                    .size = 4,
                    .alignment = 4,
                    .hidden_role = "printf_capacity",
                });
            }
        }

        if (launch_queue_functions.contains(entry->name)) {
            std::uint32_t binding_index =
                static_cast<std::uint32_t>(function.arguments.size());
            if (is_kernel && binding_index + 1 >= 29u) {
                return fail(nullptr,
                            "typed device launch queue hidden arguments conflict with reserved Metal bindings");
            }
            const Type buffer_type =
                Type::pointer(Type::integer(32), AddressSpace::kDevice);
            const Type capacity_type = Type::integer(32);
            const ValueId buffer = builder.next_value();
            const ValueId capacity = builder.next_value();
            value_types[buffer] = buffer_type;
            value_types[capacity] = capacity_type;
            launch_queue_buffer = Operand::value_ref(buffer, buffer_type);
            launch_queue_capacity = Operand::value_ref(capacity, capacity_type);
            function.arguments.push_back({
                .value = buffer,
                .name = "__cumetal_device_launch_queue",
                .type = buffer_type,
            });
            function.arguments.push_back({
                .value = capacity,
                .name = "__cumetal_device_launch_queue_capacity",
                .type = capacity_type,
            });
            function.pointer_provenance[buffer] = {
                .base_kind = PointerBaseKind::kAllocation,
                .base_name = "__cumetal_device_launch_queue",
                .known_byte_offset = 0,
                .alignment = 4,
            };
            if (is_kernel) {
                const std::uint32_t buffer_logical =
                    static_cast<std::uint32_t>(function.kernel_abi->arguments.size());
                function.kernel_abi->arguments.push_back({
                    .name = "__cumetal_device_launch_queue",
                    .kind = ArgumentKind::kPointer,
                    .type = buffer_type,
                    .size = 8,
                    .alignment = 8,
                    .address_space = AddressSpace::kDevice,
                    .binding_indices = {binding_index},
                    .hidden_role = "device_launch_queue",
                });
                function.kernel_abi->bindings.push_back({
                    .kind = BindingKind::kBuffer,
                    .binding_index = binding_index++,
                    .logical_argument_index = buffer_logical,
                    .type = buffer_type,
                    .size = 0,
                    .alignment = 4,
                    .hidden_role = "device_launch_queue",
                });
                const std::uint32_t capacity_logical =
                    static_cast<std::uint32_t>(function.kernel_abi->arguments.size());
                function.kernel_abi->arguments.push_back({
                    .name = "__cumetal_device_launch_queue_capacity",
                    .kind = ArgumentKind::kScalar,
                    .type = capacity_type,
                    .size = 4,
                    .alignment = 4,
                    .address_space = AddressSpace::kConstant,
                    .binding_indices = {binding_index},
                    .hidden_role = "device_launch_queue_capacity",
                });
                function.kernel_abi->bindings.push_back({
                    .kind = BindingKind::kBytes,
                    .binding_index = binding_index,
                    .logical_argument_index = capacity_logical,
                    .type = capacity_type,
                    .size = 4,
                    .alignment = 4,
                    .hidden_role = "device_launch_queue_capacity",
                });
            }
        }

        if (!module_constant_symbols.empty() &&
            (is_kernel || constant_functions.contains(entry->name))) {
            if (is_kernel && function.arguments.size() > 30) {
                return fail(nullptr,
                            "kernel argument ABI conflicts with reserved constant buffer index 30");
            }
            const Type pointer_type =
                Type::pointer(Type::integer(8), AddressSpace::kConstant);
            const ValueId value = builder.next_value();
            value_types[value] = pointer_type;
            module_constant_buffer = Operand::value_ref(value, pointer_type);
            function.arguments.push_back({
                .value = value,
                .name = "__cumetal_constant_buffer",
                .type = pointer_type,
            });
            function.pointer_provenance[value] = {
                .base_kind = PointerBaseKind::kAllocation,
                .base_name = "__cumetal_constant_buffer",
                .known_byte_offset = 0,
                .alignment = 1,
            };
        }
        if (is_kernel && !module_constant_symbols.empty()) {
            // The helper branch above only borrows the kernel's buffer; the
            // host-visible binding belongs to the kernel alone.
            const Type pointer_type =
                Type::pointer(Type::integer(8), AddressSpace::kConstant);
            const std::uint32_t logical_index =
                static_cast<std::uint32_t>(function.kernel_abi->arguments.size());
            function.kernel_abi->arguments.push_back({
                .name = "__cumetal_constant_buffer",
                .kind = ArgumentKind::kPointer,
                .type = pointer_type,
                .size = 8,
                .alignment = 8,
                .address_space = AddressSpace::kConstant,
                .binding_indices = {30},
            });
            function.kernel_abi->bindings.push_back({
                .kind = BindingKind::kBuffer,
                .binding_index = 30,
                .logical_argument_index = logical_index,
                .type = pointer_type,
                .size = static_cast<std::uint32_t>(module_constant_buffer_size),
                .alignment = 1,
                .hidden_role = "constant_symbols",
            });
        }

        for (std::size_t i = 0; i < raw_blocks.size(); ++i) {
            BasicBlock block;
            block.id = raw_blocks[i].id;
            block.name = raw_blocks[i].name;
            for (const auto& [name, value] : block_arguments[i]) {
                block.arguments.push_back({
                    .value = value,
                    .type = value_types[value],
                    .name = name,
                });
                if (value_types[value].is_pointer()) {
                    function.pointer_provenance[value] = {
                        .base_kind = PointerBaseKind::kUnknown,
                        .base_name = name,
                    };
                }
            }
            function.blocks.push_back(std::move(block));
        }


        for (const auto& [name, value] : implicit_values) {
            Operation initialization;
            initialization.opcode = OpCode::kConvert;
            initialization.results = {value};
            initialization.result_types = {value_types[value]};
            initialization.operands = {
                Operand::immediate("0", value_types[value]),
            };
            initialization.attributes["ptx_implicit_def"] = name;
            function.blocks.front().operations.push_back(std::move(initialization));
        }

        for (const auto& [name, depot] : local_depots) {
            const Type pointer_type =
                Type::pointer(Type::integer(8), AddressSpace::kPrivate);
            const ValueId value = builder.next_value();
            value_types[value] = pointer_type;
            local_depot_values[name] = Operand::value_ref(value, pointer_type);
            function.pointer_provenance[value] = {
                .base_kind = PointerBaseKind::kAllocation,
                .base_name = name,
                .known_byte_offset = 0,
                .alignment = depot.alignment,
            };
            Operation allocation;
            allocation.opcode = OpCode::kAlloca;
            allocation.results = {value};
            allocation.result_types = {pointer_type};
            allocation.attributes["byte_size"] = std::to_string(depot.byte_size);
            allocation.attributes["alignment"] = std::to_string(depot.alignment);
            function.blocks.front().operations.push_back(std::move(allocation));
        }

        for (std::size_t block_index = 0; block_index < raw_blocks.size(); ++block_index) {
            BasicBlock& block = function.blocks[block_index];
            std::unordered_map<std::string, ValueId> environment = incoming[block_index];
            function_return.reset();
            function_return_fields.clear();
            for (const Instruction* instruction : raw_blocks[block_index].instructions) {
                if (!translate_instruction(&function, &block, *instruction, &environment)) {
                    return false;
                }
            }

            Operation terminator;
            const Instruction* last =
                raw_blocks[block_index].instructions.empty()
                    ? nullptr
                    : raw_blocks[block_index].instructions.back();
            if (last != nullptr && root_opcode(last->opcode) == "bra") {
                if (raw_blocks[block_index].successors.empty()) {
                    return fail(last, "branch target '" + branch_target(*last) + "' does not exist");
                }
                if (is_conditional_branch(*last)) {
                    const auto [predicate_name, inverted] = normalized_predicate(last->predicate);
                    const auto predicate = environment.find(predicate_name);
                    if (predicate == environment.end()) {
                        return fail(last, "branch predicate '" + predicate_name + "' is undefined");
                    }
                    terminator.opcode = OpCode::kCondBranch;
                    terminator.operands.push_back(
                        Operand::value_ref(predicate->second, value_types[predicate->second]));
                    terminator.attributes["inverted"] = inverted ? "true" : "false";
                    for (std::size_t target : raw_blocks[block_index].successors) {
                        terminator.successors.push_back(make_successor(block_index, target, &block));
                    }
                } else {
                    terminator.opcode = OpCode::kBranch;
                    terminator.successors.push_back(
                        make_successor(block_index, raw_blocks[block_index].successors.front(), &block));
                }
                terminator.location = {
                    .file = result.module.source_name,
                    .line = static_cast<std::uint32_t>(std::max(0, last->line)),
                };
            } else if (last != nullptr && root_opcode(last->opcode) == "trap") {
                terminator.opcode = OpCode::kTrap;
                if (last->opcode == "trap.assert") terminator.attributes["trap_kind"] = "assert";
                terminator.location = {
                    .file = result.module.source_name,
                    .line = static_cast<std::uint32_t>(std::max(0, last->line)),
                };
            } else if (last != nullptr &&
                       (root_opcode(last->opcode) == "ret" ||
                        root_opcode(last->opcode) == "exit")) {
                terminator.opcode = OpCode::kReturn;
                if (!is_kernel && function.return_type.kind != TypeKind::kVoid) {
                    if (function.return_type.kind == TypeKind::kAggregate) {
                        const std::optional<Operand> aggregate =
                            materialize_aggregate(
                                &block, last, function.return_type,
                                function_return_fields,
                                "aggregate PTX device return");
                        if (!aggregate.has_value()) return false;
                        terminator.operands.push_back(*aggregate);
                    } else {
                        if (!function_return.has_value() && raw_blocks[block_index].marks_unreachable &&
                            (function.return_type.kind == TypeKind::kInteger ||
                             function.return_type.kind == TypeKind::kFloat) &&
                            function.return_type.is_scalar()) {
                            // No execution reaches this return, so any value does.
                            function_return = Operand::immediate("0", function.return_type);
                        }
                        if (!function_return.has_value()) {
                            return fail(
                                last,
                                "non-void PTX device function has no return value");
                        }
                        // The value reaching `st.param` carries the type of the
                        // instruction that produced it, which for a float in a
                        // .b32 register is not the declared return type. The
                        // aggregate path already reinterprets each field;
                        // without the same step here a scalar float return is
                        // emitted as a numeric conversion into the integer
                        // container. Widths must match -- anything else is a
                        // malformed return, not a reinterpretation.
                        Operand returned = *function_return;
                        if (!(returned.type == function.return_type)) {
                            if (type_size(returned.type) !=
                                type_size(function.return_type)) {
                                return fail(last,
                                            "PTX device return value does not fit "
                                            "its declared return type");
                            }
                            Operation conversion;
                            conversion.opcode = OpCode::kConvert;
                            conversion.location = {
                                .file = result.module.source_name,
                                .line = static_cast<std::uint32_t>(
                                    std::max(0, last->line)),
                            };
                            conversion.operands = {returned};
                            conversion.attributes["bitcast"] = "true";
                            const ValueId converted = builder.next_value();
                            conversion.results = {converted};
                            conversion.result_types = {function.return_type};
                            value_types[converted] = function.return_type;
                            block.operations.push_back(std::move(conversion));
                            returned =
                                Operand::value_ref(converted, function.return_type);
                        }
                        terminator.operands.push_back(returned);
                    }
                }
                terminator.location = {
                    .file = result.module.source_name,
                    .line = static_cast<std::uint32_t>(std::max(0, last->line)),
                };
            } else if (!raw_blocks[block_index].successors.empty()) {
                terminator.opcode = OpCode::kBranch;
                terminator.successors.push_back(
                    make_successor(block_index, raw_blocks[block_index].successors.front(), &block));
            } else {
                terminator.opcode = OpCode::kReturn;
                if (!is_kernel && function.return_type.kind != TypeKind::kVoid) {
                    return fail(last,
                                "non-void PTX device function falls through without a return value");
                }
            }
            block.operations.push_back(std::move(terminator));
        }

        // A PTX zero register can feed a pointer PHI without becoming a pointer
        // at its definition (it may also have integer uses). Materialize a typed
        // null on that edge, after every definition has been translated, so
        // backedges work as well as forward branches.
        for (BasicBlock& block : function.blocks) {
            Operation terminator = std::move(block.operations.back());
            block.operations.pop_back();
            for (Successor& successor : terminator.successors) {
                const BasicBlock* target = function.find_block(successor.block);
                for (std::size_t i = 0; i < successor.arguments.size(); ++i) {
                    ValueId& incoming_value = successor.arguments[i];
                    const Type& target_type = target->arguments[i].type;
                    const Type& source_type = value_types.at(incoming_value);
                    if (target_type.is_pointer() && source_type.is_pointer() && source_type != target_type &&
                        target_type.address_space == AddressSpace::kNone && source_type.elements == target_type.elements) {
                        Operation conversion;
                        conversion.opcode = OpCode::kConvert;
                        conversion.location = terminator.location;
                        conversion.results = {builder.next_value()};
                        conversion.result_types = {target_type};
                        conversion.operands = {Operand::value_ref(incoming_value, source_type)};
                        if (function.pointer_provenance.contains(incoming_value))
                            function.pointer_provenance[conversion.results.front()] = function.pointer_provenance.at(incoming_value);
                        incoming_value = conversion.results.front();
                        value_types[incoming_value] = target_type;
                        block.operations.push_back(std::move(conversion));
                        continue;
                    }
                    if (!target_type.is_pointer() ||
                        source_type.kind != TypeKind::kInteger) continue;
                    if (!integer_zero_values.contains(incoming_value)) {
                        return fail(nullptr, "PTX pointer branch argument requires a pointer or proven null");
                    }
                    Operation null;
                    null.opcode = OpCode::kConvert;
                    null.location = terminator.location;
                    null.results = {builder.next_value()};
                    null.result_types = {target_type};
                    null.operands = {Operand::immediate("null", target_type)};
                    incoming_value = null.results.front();
                    value_types[incoming_value] = target_type;
                    function.generic_null_pointer_values.insert(incoming_value);
                    block.operations.push_back(std::move(null));
                }
            }
            block.operations.push_back(std::move(terminator));
        }

        // Generic PTX helper pointers participate in Metal address-space
        // resolution exactly like addrspace(0) NVVM pointers. Mark every value
        // whose recovered type is still generic; call-site constraints will
        // resolve the complete def-use chain before MSL emission.
        for (const FunctionArgument& argument : function.arguments) {
            if (argument.type.is_pointer() &&
                argument.type.address_space == AddressSpace::kNone) {
                function.generic_pointer_values.insert(argument.value);
            }
        }
        for (const BasicBlock& block : function.blocks) {
            for (const BlockArgument& argument : block.arguments) {
                if (argument.type.is_pointer() &&
                    argument.type.address_space == AddressSpace::kNone) {
                    function.generic_pointer_values.insert(argument.value);
                }
            }
            for (const Operation& operation : block.operations) {
                for (std::size_t index = 0;
                     index < operation.results.size() &&
                     index < operation.result_types.size(); ++index) {
                    if (operation.result_types[index].is_pointer() &&
                        operation.result_types[index].address_space ==
                            AddressSpace::kNone) {
                        function.generic_pointer_values.insert(
                            operation.results[index]);
                    }
                }
            }
        }
        if (function.is_kernel && function.kernel_abi.has_value())
            function.kernel_abi->estimated_register_pressure =
                estimate_register_pressure(function);
        result.module.functions.push_back(std::move(function));
        return true;
    }
};

}  // namespace

namespace detail {

// Substitute `$N` placeholders with synthetic registers (or immediates), and
// put braces on their own lines so the module parser's scope handling sees
// them the way it does in a .ptx file.
static bool substitute_inline_asm_operands(const InlineAsmRequest& request,
                                           std::string* text, std::string* error) {
    text->clear();
    const std::string& in = request.text;
    // A `{` at the start of a statement opens a scope block and goes on its
    // own line. One after an opcode is a vector operand (`st.v2.u32 [a],
    // {x, y};`) and stays in the statement, as does its matching `}`.
    bool statement_start = true;
    bool in_vector_operand = false;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const char c = in[i];
        if (c == '{' && !statement_start) {
            in_vector_operand = true;
            *text += c;
            continue;
        }
        if (c == '}' && in_vector_operand) {
            in_vector_operand = false;
            *text += c;
            continue;
        }
        if (c == '{' || c == '}') {
            *text += '\n';
            *text += c;
            *text += '\n';
            statement_start = true;
            continue;
        }
        if (c == ';' || c == '\n') {
            statement_start = true;
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            statement_start = false;
        }
        if (c != '$') {
            *text += c;
            continue;
        }
        if (i + 1 < in.size() && in[i + 1] == '$') {
            *text += '$';
            ++i;
            continue;
        }
        if (i + 1 < in.size() && in[i + 1] == '{') {
            *error = "inline PTX operand modifiers are unsupported";
            return false;
        }
        std::size_t end = i + 1;
        while (end < in.size() && std::isdigit(static_cast<unsigned char>(in[end]))) ++end;
        if (end == i + 1) {
            *error = "malformed inline PTX operand reference";
            return false;
        }
        const std::size_t index = static_cast<std::size_t>(std::stoul(in.substr(i + 1, end - i - 1)));
        if (index >= request.bindings.size()) {
            *error = "inline PTX references operand $" + std::to_string(index) +
                     " but only " + std::to_string(request.bindings.size()) + " are bound";
            return false;
        }
        const InlineAsmBinding& binding = request.bindings[index];
        if (binding.is_immediate) {
            *text += binding.immediate_text;
        } else {
            *text += "%cm_asm_" + std::to_string(index);
        }
        i = end - 1;
    }
    return true;
}

InlineAsmResult lower_inline_ptx_asm(const InlineAsmRequest& request, Builder* builder,
                                     std::unordered_map<ValueId, Type>* value_types,
                                     Function* function, BasicBlock* block) {
    InlineAsmResult out;
    std::string text;
    if (!substitute_inline_asm_operands(request, &text, &out.error)) return out;

    std::vector<std::string> warnings;
    cumetal::ptx::EntryFunction entry = cumetal::ptx::parse_instruction_block(
        text, static_cast<int>(request.line), &warnings);

    std::size_t output_count = 0;
    for (const InlineAsmBinding& binding : request.bindings) {
        if (binding.is_output) ++output_count;
    }
    if (entry.instructions.empty()) {
        // `asm volatile("" ::: "memory")` and friends: a compiler barrier
        // with nothing for the GPU to do. Outputs would be undefined.
        if (output_count != 0) {
            out.error = "inline PTX defines no instruction but declares an output";
            return out;
        }
        out.ok = true;
        return out;
    }
    for (const auto& instruction : entry.instructions) {
        const std::string root = root_opcode(instruction.opcode);
        if (root == "bra" || root == "brx" || root == "call" || root == "ret" ||
            root == "exit") {
            out.error = "inline PTX control flow ('" + instruction.opcode +
                        "') is unsupported; keep branches in CUDA C++";
            return out;
        }
        if (!instruction.supported) {
            out.error = "unsupported PTX opcode '" + instruction.opcode + "' in inline asm";
            return out;
        }
    }

    Importer importer;
    importer.builder = *builder;
    importer.result.module.source_name = request.source_name;
    importer.result.module.attributes["fp64_mode"] =
        request.fp64_mode.empty() ? std::string("fast48") : request.fp64_mode;
    importer.entry = &entry;
    importer.is_kernel = false;

    std::unordered_map<std::string, ValueId> environment;
    for (std::size_t i = 0; i < request.bindings.size(); ++i) {
        const InlineAsmBinding& binding = request.bindings[i];
        const std::string name = "%cm_asm_" + std::to_string(i);
        importer.register_contracts[name] = binding.type;
        if (binding.is_immediate || !binding.input.has_value()) continue;
        Operand input = *binding.input;
        // NVVM generic pointers have a provisional storage type until whole-
        // function legalization. Do not turn that placeholder into a concrete
        // private-space cast inside an inline PTX memory operand.
        if (input.kind == OperandKind::kValue && input.type.is_pointer() &&
            function->generic_pointer_values.contains(input.value)) {
            Type generic = input.type;
            generic.address_space = AddressSpace::kNone;
            const ValueId pointer = importer.builder.next_value();
            Operation cast;
            cast.opcode = OpCode::kConvert;
            cast.operands = {input};
            cast.results = {pointer};
            cast.result_types = {generic};
            cast.location = {.file = request.source_name, .line = request.line};
            block->operations.push_back(std::move(cast));
            input = Operand::value_ref(pointer, generic);
            function->generic_pointer_values.insert(pointer);
        }
        ValueId value = kInvalidValue;
        if (input.kind == OperandKind::kValue) {
            value = input.value;
            importer.value_types[value] = input.type;
        } else {
            // A symbol (module global) operand: give it an SSA name so the
            // PTX lowering can treat it like any register.
            value = importer.builder.next_value();
            Operation materialize;
            materialize.opcode = OpCode::kConvert;
            materialize.operands.push_back(input);
            materialize.results.push_back(value);
            materialize.result_types.push_back(input.type);
            materialize.attributes["bitcast"] = "true";
            materialize.location = {.file = request.source_name, .line = request.line};
            block->operations.push_back(std::move(materialize));
            importer.value_types[value] = input.type;
        }
        environment[name] = value;
        if (binding.tied_output.has_value()) {
            const std::string tied = "%cm_asm_" + std::to_string(*binding.tied_output);
            environment[tied] = value;
            importer.value_types[value] = input.type;
        }
    }

    RawBlock raw;
    raw.id = kInvalidBlock;
    raw.name = "cm_inline_asm";
    for (const auto& instruction : entry.instructions) raw.instructions.push_back(&instruction);
    importer.raw_blocks.push_back(std::move(raw));
    importer.allocate_values();
    importer.incoming = {environment};
    importer.outgoing.resize(1);
    importer.block_arguments.resize(1);
    if (!importer.resolve_types()) {
        out.error = importer.result.error;
        return out;
    }

    for (const auto& instruction : entry.instructions) {
        if (!importer.translate_instruction(function, block, instruction, &environment)) {
            out.error = importer.result.error.empty()
                            ? "inline PTX lowering failed"
                            : importer.result.error;
            return out;
        }
    }

    for (std::size_t i = 0; i < request.bindings.size(); ++i) {
        if (!request.bindings[i].is_output) continue;
        const auto value = environment.find("%cm_asm_" + std::to_string(i));
        if (value == environment.end()) {
            out.error = "inline PTX never writes output operand $" + std::to_string(i);
            return out;
        }
        const auto type = importer.value_types.find(value->second);
        out.outputs.push_back(Operand::value_ref(
            value->second,
            type != importer.value_types.end() ? type->second : request.bindings[i].type));
    }

    *builder = importer.builder;
    for (const auto& [value, type] : importer.value_types) (*value_types)[value] = type;
    out.caveats = importer.result.module.semantic_caveats;
    out.ok = true;
    return out;
}

}  // namespace detail

namespace {

constexpr std::string_view kGuardLabelPrefix = "$__cumetal_guard_";
// Must match cumetal::metal::kReportOnlyTrapHelper (trap_reporting.h): the
// Metal lowering lets this helper's trap report without cancelling the kernel.
constexpr std::string_view kGuardTrapFunction = "__cumetal_private_store_trap";

// Guard labels name the cells their guard keeps clear, and the guarded store
// is the next line: "$__cumetal_guard_<tag>__c<cell>_<cell>...:".
std::unordered_map<int, Importer::GuardedStore> scan_guarded_stores(std::string_view ptx) {
    std::unordered_map<int, Importer::GuardedStore> guarded;
    if (ptx.find(kGuardLabelPrefix) == std::string_view::npos) return guarded;
    static const std::regex cells(R"(__c([0-9_]+):$)");
    int line = 1;
    for (std::size_t begin = 0; begin < ptx.size(); ++line) {
        std::size_t end = ptx.find('\n', begin);
        if (end == std::string_view::npos) end = ptx.size();
        std::string_view text = ptx.substr(begin, end - begin);
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r'))
            text.remove_suffix(1);
        if (text.starts_with(kGuardLabelPrefix)) {
            const std::string label(text);
            std::smatch match;
            if (std::regex_search(label, match, cells)) {
                Importer::GuardedStore store;
                std::stringstream list(match[1].str());
                std::string item;
                while (std::getline(list, item, '_'))
                    if (!item.empty()) store.cells.push_back(std::stoll(item));
                if (!store.cells.empty()) guarded[line + 1] = std::move(store);
            }
        }
        begin = end + 1;
    }
    return guarded;
}

PtxImportResult import_ptx_once(std::string_view ptx, const PtxImportOptions& options) {
    common::CompilePhase import_trace("ptx_import", ptx.size());
    Importer importer;
    importer.guarded_stores = scan_guarded_stores(ptx);
    importer.type_solver_step_limit = options.type_solver_step_limit;
    importer.result.module.source_name =
        options.source_name.empty() ? std::string("<ptx>") : options.source_name;
    importer.result.module.stage = IrStage::kGpuSemantic;
    importer.result.module.attributes["frontend"] = "ptx";
    importer.result.module.attributes["ir_schema"] = "1";
    if (ptx.find(".f64") != std::string_view::npos &&
        options.fp64_mode != "fast48" && options.fp64_mode != "wide48" &&
        options.fp64_mode != "ieee64") {
        importer.result.error =
            "typed PTX FP64 mode must be fast48, wide48, or ieee64";
        return importer.result;
    }
    importer.result.module.attributes["fp64_mode"] = options.fp64_mode;
    importer.result.module.global_threadgroups = [&] {
        common::CompileTrace trace("ptx_scan_threadgroup_globals", ptx.size());
        return scan_threadgroup_globals(ptx);
    }();
    for (const GlobalThreadgroup& global : importer.result.module.global_threadgroups) {
        importer.threadgroup_symbols.insert(global.name);
    }
    for (LocalDepot depot : [&] {
             common::CompileTrace trace("ptx_scan_local_depots", ptx.size());
             return scan_local_depots(ptx);
         }()) {
        importer.local_depots.emplace(depot.name, std::move(depot));
    }
    importer.implicit_definitions = [&] {
        common::CompileTrace trace("ptx_scan_implicit_definitions", ptx.size());
        return scan_implicit_definitions(ptx);
    }();

    cumetal::ptx::ParseOptions parse_options;
    // Parse the module first; strict opcode checks apply to the selected entry
    // and its reachable helpers, not unrelated kernels in the same PTX file.
    parse_options.strict = false;
    const std::string runtime_calls = device_runtime_definitions(ptx);
    auto parsed = [&] {
        common::CompileTrace trace("ptx_parse", ptx.size());
        if (runtime_calls.empty()) return cumetal::ptx::parse_ptx(ptx, parse_options);
        return cumetal::ptx::parse_ptx(std::string(ptx) + runtime_calls, parse_options);
    }();
    if (!parsed.ok) {
        importer.result.error = parsed.error;
        return importer.result;
    }
    importer.result.warnings = parsed.warnings;
    if (std::string branch_error; !detail::lower_indexed_branches(parsed.module, &branch_error)) {
        importer.result.error = branch_error;
        return importer.result;
    }
    const auto block_requirements = detail::normalize_block_dimension_assertions(parsed.module);
    // A device assertion is a nonreturning fault. The guarded trap ABI keeps
    // divergent and spinning peers from hanging; synchronized graphs remain
    // rejected by its existing barrier/collective validation.
    const auto normalize_assert_calls = [](auto& function) {
        for (auto& instruction : function.instructions) {
            if (direct_call_target(instruction) != "__assertfail" ||
                instruction.operands.size() != 2 || !instruction.predicate.empty() ||
                grouped_names(instruction.operands.back()).size() != 5) continue;
            // The ".assert" modifier only tags the trap so the host can
            // report cudaErrorAssert rather than cudaErrorLaunchFailure.
            instruction.opcode = "trap.assert";
            instruction.operands.clear();
            instruction.supported = true;
        }
    };
    for (auto& function : parsed.module.functions) normalize_assert_calls(function);
    for (auto& entry : parsed.module.entries) normalize_assert_calls(entry);
    // Normalize copies before capturing pointers into the parsed function list.
    for (auto& function : parsed.module.functions) {
        common::CompileTrace trace("ptx_normalize_function", 0, function.name);
        detail::normalize_tail_calls(function, importer.local_depots);
        detail::normalize_vector_parameter_transfers(&function);
    }
    for (auto& entry : parsed.module.entries) {
        common::CompileTrace trace("ptx_normalize_function", 0, entry.name);
        detail::normalize_vector_parameter_transfers(&entry);
    }
    if (ptx.find(".callprototype") != std::string_view::npos) {
        // Indirect-call prototypes are skipped by the PTX parser; recover
        // their signatures from the source text for candidate matching.
        static const std::regex prototype_pattern(
            R"(([_.$A-Za-z][_.$A-Za-z0-9]*)\s*:\s*\.callprototype\s*\(([^)]*)\)\s*_\s*\(([^)]*)\))");
        const auto parse_type_list = [](const std::string& text)
            -> std::optional<std::vector<Type>> {
            std::vector<Type> types;
            std::size_t begin = 0;
            while (begin <= text.size()) {
                const std::size_t comma = text.find(',', begin);
                const std::size_t end =
                    comma == std::string::npos ? text.size() : comma;
                const std::string item = trim(std::string_view(text).substr(begin, end - begin));
                if (!item.empty()) {
                    static const std::regex param_pattern(
                        R"(\.param\s+(?:\.align\s+[0-9]+\s+)?\.([a-z])([0-9]+)\s+[_.$A-Za-z])");
                    std::smatch param_match;
                    if (!std::regex_search(item, param_match, param_pattern))
                        return std::nullopt;
                    const unsigned bits = std::stoul(param_match[2].str());
                    if (param_match[1].str() == "f") {
                        if (bits != 32 && bits != 64) return std::nullopt;
                        types.push_back(Type::floating(bits));
                    } else {
                        if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
                            return std::nullopt;
                        types.push_back(Type::integer(bits));
                    }
                }
                if (comma == std::string::npos) break;
                begin = comma + 1;
            }
            return types;
        };
        const std::string ptx_text(ptx);
        for (std::sregex_iterator it(ptx_text.begin(), ptx_text.end(), prototype_pattern), end;
             it != end; ++it) {
            const auto returns = parse_type_list((*it)[2].str());
            const auto parameters = parse_type_list((*it)[3].str());
            if (returns && parameters)
                importer.call_prototypes[(*it)[1].str()] = {*returns, *parameters};
        }
    }
    if (!importer.select_entry(parsed, options)) return importer.result;
    const cumetal::ptx::EntryFunction* selected_entry = importer.entry;
    for (const cumetal::ptx::EntryFunction& candidate : parsed.module.entries)
        importer.launchable_kernel_names.insert(candidate.name);
    importer.external_kernel_names = external_kernels(ptx);
    for (const cumetal::ptx::EntryFunction& function : parsed.module.functions) {
        importer.device_functions.emplace(function.name, &function);
    }
    importer.synchronizing_functions = detail::synchronizing_functions(importer.device_functions);

    std::vector<const cumetal::ptx::EntryFunction*> reachable_helpers;
    std::unordered_set<std::string> visiting;
    std::unordered_set<std::string> visited;
    const auto visit_call_graph = [&](const auto& self,
                                      const cumetal::ptx::EntryFunction& function)
        -> std::optional<bool> {
        if (visited.contains(function.name)) {
            return importer.printf_functions.contains(function.name);
        }
        if (!visiting.insert(function.name).second) {
            importer.result.error =
                "recursive PTX device-call cycle involving '" + function.name + "'";
            return std::nullopt;
        }
        bool uses_printf = false;
        bool uses_heap = false;
        bool uses_queue = false;
        for (const Instruction& instruction : function.instructions) {
            if (options.strict && !instruction.supported) {
                importer.fail(&instruction, "unsupported opcode '" + instruction.opcode + "'");
                return std::nullopt;
            }
            if (root_opcode(instruction.opcode) == "call" &&
                instruction.operands.size() >= 3 &&
                importer.call_prototypes.contains(trim(instruction.operands.back()))) {
                // Indirect call: every signature-matching defined device
                // function is a potential target, so all are reachable and
                // propagate their hidden-argument needs to the caller (the
                // call site then refuses if any candidate needs them).
                const Importer::CallPrototype& prototype =
                    importer.call_prototypes.at(trim(instruction.operands.back()));
                const auto width_of = [](const std::string& ptx_type) -> unsigned {
                    unsigned bits = 0;
                    for (const char c : ptx_type)
                        if (c >= '0' && c <= '9') bits = bits * 10 + (c - '0');
                    return bits;
                };
                for (const auto& [name, candidate] : importer.device_functions) {
                    if (candidate->params.size() != prototype.parameters.size() ||
                        candidate->return_params.size() != prototype.returns.size())
                        continue;
                    bool matches = true;
                    for (std::size_t i = 0; i < prototype.parameters.size() && matches; ++i)
                        matches = width_of(candidate->params[i].type) ==
                                  prototype.parameters[i].bit_width;
                    for (std::size_t i = 0; i < prototype.returns.size() && matches; ++i)
                        matches = width_of(candidate->return_params[i].type) ==
                                  prototype.returns[i].bit_width;
                    if (!matches) continue;
                    const std::optional<bool> child_uses_printf =
                        self(self, *candidate);
                    if (!child_uses_printf.has_value()) return std::nullopt;
                    uses_printf |= *child_uses_printf;
                    uses_heap |= importer.heap_functions.contains(name);
                    uses_queue |= importer.launch_queue_functions.contains(name);
                }
                continue;
            }
            const std::optional<std::string> target = direct_call_target(instruction);
            if (!target.has_value()) continue;
            if (*target == "vprintf" || *target == "printf") {
                uses_printf = true;
                continue;
            }
            if (Importer::is_heap_alloc_callee(*target) ||
                Importer::is_heap_free_callee(*target)) {
                uses_heap = true;
                continue;
            }
            if (Importer::is_launch_queue_callee(*target)) {
                uses_queue = true;
                continue;
            }
            const auto callee = importer.device_functions.find(*target);
            if (callee == importer.device_functions.end()) continue;
            const std::optional<bool> child_uses_printf =
                self(self, *callee->second);
            if (!child_uses_printf.has_value()) return std::nullopt;
            uses_printf |= *child_uses_printf;
            uses_heap |= importer.heap_functions.contains(*target);
            uses_queue |= importer.launch_queue_functions.contains(*target);
        }
        visiting.erase(function.name);
        visited.insert(function.name);
        if (uses_printf) importer.printf_functions.insert(function.name);
        if (uses_heap) importer.heap_functions.insert(function.name);
        if (uses_queue) importer.launch_queue_functions.insert(function.name);
        if (!function.name.empty() && function.name != importer.entry->name &&
            importer.device_functions.contains(function.name)) {
            reachable_helpers.push_back(&function);
        }
        return uses_printf;
    };
    if (![&] {
            common::CompileTrace trace("ptx_call_graph", 0, selected_entry->name);
            return visit_call_graph(visit_call_graph, *selected_entry).has_value();
        }()) {
        return importer.result;
    }
    std::unordered_set<int> decoded_printf_scaffold_lines;
    std::string required_block_axes;
    for (const auto& name : visited) {
        const auto requirement = block_requirements.find(name);
        if (requirement == block_requirements.end()) continue;
        for (char axis : requirement->second)
            if (required_block_axes.find(axis) == std::string::npos) required_block_axes += axis;
    }
    if (!required_block_axes.empty())
        importer.result.module.attributes["required_power_of_two_block_axes"] = required_block_axes;
    const auto collect_printf_scaffold = [&](
        const cumetal::ptx::EntryFunction& function) {
        common::CompileTrace trace("ptx_printf_scaffold", ptx.size(), function.name);
        const cumetal::passes::PrintfLowerResult lowered =
            cumetal::passes::lower_printf_calls(
                function, {.strict = options.strict, .ptx_source = ptx});
        if (!lowered.ok) return;
        for (const auto& call : lowered.calls) {
            decoded_printf_scaffold_lines.insert(call.abi_scaffold_lines.begin(),
                                                  call.abi_scaffold_lines.end());
        }
    };
    collect_printf_scaffold(*selected_entry);
    for (const auto* helper : reachable_helpers) collect_printf_scaffold(*helper);

    std::unordered_set<std::string> referenced_symbols;
    std::unordered_set<std::string> non_printf_referenced_symbols;
    const auto collect_function_symbols = [&](const cumetal::ptx::EntryFunction& function) {
        common::CompileTrace trace("ptx_collect_symbols", 0, function.name);
        for (const Instruction& instruction : function.instructions) {
            for (const std::string& operand : instruction.operands) {
                collect_operand_symbols(operand, &referenced_symbols);
                if (!decoded_printf_scaffold_lines.contains(instruction.line)) {
                    collect_operand_symbols(operand, &non_printf_referenced_symbols);
                }
            }
        }
    };
    collect_function_symbols(*selected_entry);
    for (const auto* helper : reachable_helpers) collect_function_symbols(*helper);

    const InitializedByteArrayScan initialized_arrays = [&] {
        common::CompileTrace trace("ptx_scan_initialized_arrays", ptx.size());
        return scan_initialized_byte_arrays(ptx, referenced_symbols);
    }();
    if (!initialized_arrays.error.empty()) {
        importer.result.error = initialized_arrays.error;
        return importer.result;
    }
    for (const auto& array : initialized_arrays.arrays) {
        if (!array.pointer_target.empty()) {
            referenced_symbols.insert(array.pointer_target);
            non_printf_referenced_symbols.insert(array.pointer_target);
        }
    }
    const auto symbol_is_referenced = [&](std::string_view symbol,
                                          bool include_printf_scaffold) {
        const auto& symbols = include_printf_scaffold ? referenced_symbols
                                                      : non_printf_referenced_symbols;
        return symbols.contains(std::string(symbol));
    };
    if (![&] {
            common::CompileTrace trace("ptx_resolve_immutable_tables");
            return detail::resolve_immutable_table_pointers(
                parsed.module, initialized_arrays, &importer.result.error);
        }()) return importer.result;
    for (const InitializedByteArray& array : initialized_arrays.arrays) {
        if (!array.pointer_target.empty()) continue;
        if (!symbol_is_referenced(array.name, !array.module_private)) continue;
        // A function table (vtable) is embedded as an immutable constant
        // with each function entry materialized as its stable device-launch
        // token, which is the value indirect calls dispatch on. A table the
        // module writes cannot take this path.
        const bool function_table =
            !array.function_relocations.empty() &&
            !detail::symbol_is_written(parsed.module, array.name);
        if (!array.function_relocations.empty() && !function_table) {
            importer.result.error =
                "mutable PTX function table is not supported: " + array.name;
            return importer.result;
        }
        InitializedByteArray materialized = array;
        if (function_table) {
            for (const auto& [offset, symbol] : array.function_relocations) {
                const std::uint64_t token = Importer::device_kernel_token(symbol);
                for (int byte = 0; byte < 8; ++byte)
                    materialized.bytes[static_cast<std::size_t>(offset) + byte] =
                        static_cast<std::uint8_t>(token >> (byte * 8));
            }
        }
        const InitializedByteArray& effective = materialized;
        const bool private_read_only =
            array.module_private && !detail::symbol_is_written(parsed.module, array.name);
        if (!array.constant_space && !private_read_only && !function_table) {
            if (array.module_private) {
                // CUDA does not emit __cudaRegisterVar for translation-unit
                // private device storage. Keep the same hidden-buffer ABI as
                // visible globals, but describe its initializer so native AOT
                // and the registration JIT can create module-owned persistent
                // storage without inventing a public host symbol.
                importer.result.module.external_symbols.push_back({
                    .name = array.name,
                    .byte_size = array.bytes.size(),
                    .alignment = array.alignment,
                    .constant = false,
                    .module_private = true,
                    .initializer = effective.bytes,
                });
            }
            // Ordinary initialized `.global` storage is mutable and must not
            // be embedded as a Metal constant. Give it the same hidden buffer
            // ABI as an uninitialized CUDA device symbol; registration copies
            // the host shadow's initializer into persistent Metal storage once
            // when the module is registered.
            importer.module_global_symbols.push_back({
                .name = array.name,
                .offset = 0,
                .byte_size = array.bytes.size(),
                .alignment = array.alignment,
            });
            continue;
        }
        importer.result.module.global_constants.push_back({
            .name = array.name,
            .bytes = effective.bytes,
            .alignment = array.alignment,
        });
        if (!array.constant_space) {
            importer.promoted_global_symbols.insert(array.name);
            importer.result.module.attributes["ptx_promoted_global:" + array.name] = "true";
        }
        importer.module_initialized_symbols.emplace(
            array.name,
            ModuleConstantSymbol{
                .name = array.name,
                .offset = 0,
                .byte_size = array.bytes.size(),
                .alignment = array.alignment,
            });
    }
    for (const ModuleConstantSymbol& symbol : [&] {
             common::CompileTrace trace("ptx_scan_module_constants", ptx.size());
             return scan_module_constant_symbols(ptx);
         }()) {
        importer.module_constant_buffer_size =
            std::max(importer.module_constant_buffer_size,
                     symbol.offset + symbol.byte_size);
        bool referenced = false;
        const auto symbol_referenced = [&](const Instruction& instruction) {
            referenced = std::any_of(
                instruction.operands.begin(), instruction.operands.end(),
                [&](const std::string& operand) {
                    return parameter_name_from_operand(operand) == symbol.name;
                });
            return referenced;
        };
        for (const Instruction& instruction : selected_entry->instructions) {
            if (symbol_referenced(instruction)) break;
        }
        for (const auto* helper : reachable_helpers) {
            if (referenced || std::any_of(helper->instructions.begin(),
                                          helper->instructions.end(),
                                          symbol_referenced)) {
                referenced = true;
                break;
            }
        }
        if (referenced) {
            importer.module_constant_symbols.emplace(symbol.name, symbol);
        }
    }
    // Helpers reading a module constant, directly or through a direct call.
    // `reachable_helpers` is call-graph post-order, so callees come first.
    if (!importer.module_constant_symbols.empty()) {
        for (const auto* helper : reachable_helpers) {
            bool uses = false;
            for (const Instruction& instruction : helper->instructions) {
                uses = std::any_of(
                    instruction.operands.begin(), instruction.operands.end(),
                    [&](const std::string& operand) {
                        return importer.module_constant_symbols.contains(
                            parameter_name_from_operand(operand));
                    });
                if (!uses) {
                    const std::optional<std::string> target = direct_call_target(instruction);
                    uses = target.has_value() && *target != helper->name &&
                           importer.constant_functions.contains(*target);
                }
                if (uses) break;
            }
            if (uses) importer.constant_functions.insert(helper->name);
        }
    }
    if (!importer.module_constant_symbols.empty() &&
        importer.module_constant_buffer_size > 64u * 1024u) {
        importer.result.error = "external PTX constant buffer exceeds CUDA's 64 KB module limit";
        return importer.result;
    }
    for (const ModuleConstantSymbol& symbol : [&] {
             common::CompileTrace trace("ptx_scan_module_globals", ptx.size());
             return scan_module_global_symbols(ptx);
         }()) {
        const auto references_symbol = [&](const Instruction& instruction) {
            return std::any_of(
                instruction.operands.begin(), instruction.operands.end(),
                [&](const std::string& operand) {
                    return parameter_name_from_operand(operand) == symbol.name;
                });
        };
        bool referenced = std::any_of(
            selected_entry->instructions.begin(), selected_entry->instructions.end(),
            references_symbol);
        for (const auto* helper : reachable_helpers) {
            referenced |= std::any_of(helper->instructions.begin(),
                                      helper->instructions.end(), references_symbol);
        }
        if (referenced) importer.module_global_symbols.push_back(symbol);
    }

    // A promoted module global becomes a hidden buffer argument on the kernel.
    // A device helper referencing the same symbol has no such storage, so the
    // raw PTX spelling would reach Metal as an undeclared identifier. Work out
    // which reachable helpers need the buffer -- directly or through their own
    // calls -- so the definition and every call site can thread it through.
    // `reachable_helpers` is in call-graph post-order, so a callee's uses are
    // already known by the time its caller is visited.
    if (!importer.module_global_symbols.empty()) {
        std::unordered_map<std::string, std::unordered_set<std::string>> uses;
        for (const auto* helper : reachable_helpers) {
            std::unordered_set<std::string>& used = uses[helper->name];
            for (const Instruction& instruction : helper->instructions) {
                for (const ModuleConstantSymbol& symbol : importer.module_global_symbols) {
                    const bool references = std::any_of(
                        instruction.operands.begin(), instruction.operands.end(),
                        [&](const std::string& operand) {
                            return parameter_name_from_operand(operand) == symbol.name;
                        });
                    if (references) used.insert(symbol.name);
                }
                const std::optional<std::string> target = direct_call_target(instruction);
                if (!target.has_value() || *target == helper->name) continue;
                const auto callee = uses.find(*target);
                if (callee != uses.end())
                    used.insert(callee->second.begin(), callee->second.end());
            }
        }
        for (const auto* helper : reachable_helpers) {
            std::vector<std::string> ordered;
            for (const ModuleConstantSymbol& symbol : importer.module_global_symbols) {
                if (uses[helper->name].contains(symbol.name))
                    ordered.push_back(symbol.name);
            }
            if (!ordered.empty())
                importer.helper_global_uses.emplace(helper->name, std::move(ordered));
        }
    }

    const auto import_attempt = [&](const cumetal::ptx::EntryFunction* function, bool is_kernel,
                                    const std::vector<Importer::JoinSplit>& join_splits) -> bool {
        common::CompileTrace function_trace("ptx_import_function", 0, function->name);
        Importer next;
        next.type_solver_step_limit = importer.type_solver_step_limit;
        next.builder = importer.builder;
        next.result = std::move(importer.result);
        next.entry = function;
        next.is_kernel = is_kernel;
        next.device_functions = importer.device_functions;
        next.printf_functions = importer.printf_functions;
        next.heap_functions = importer.heap_functions;
        next.launch_queue_functions = importer.launch_queue_functions;
        next.launchable_kernel_names = importer.launchable_kernel_names;
        next.external_kernel_names = importer.external_kernel_names;
        next.call_prototypes = importer.call_prototypes;
        next.threadgroup_symbols = importer.threadgroup_symbols;
        next.promoted_global_symbols = importer.promoted_global_symbols;
        next.local_depots = importer.local_depots;
        next.implicit_definitions = importer.implicit_definitions;
        next.module_constant_symbols = importer.module_constant_symbols;
        next.module_constant_buffer_size = importer.module_constant_buffer_size;
        next.module_global_symbols = importer.module_global_symbols;
        next.helper_global_uses = importer.helper_global_uses;
        next.constant_functions = importer.constant_functions;
        next.guarded_stores = importer.guarded_stores;
        next.module_initialized_symbols = importer.module_initialized_symbols;
        next.join_splits = join_splits;

        const cumetal::passes::PrintfLowerResult printf_lowered = [&] {
            common::CompileTrace trace("ptx_printf_lower", ptx.size(), function->name);
            return cumetal::passes::lower_printf_calls(
                *function, {.strict = options.strict, .ptx_source = ptx});
        }();
        next.result.warnings.insert(next.result.warnings.end(),
                                    printf_lowered.warnings.begin(),
                                    printf_lowered.warnings.end());
        if (!printf_lowered.ok) {
            next.result.error = printf_lowered.error;
            importer = std::move(next);
            return false;
        }
        std::vector<std::uint32_t> format_ids;
        for (const auto& format : printf_lowered.formats) {
            if (!format.literal) {
                next.result.error =
                    "typed printf requires a decoded literal format string";
                importer = std::move(next);
                return false;
            }
            const auto existing = std::find(next.result.printf_formats.begin(),
                                            next.result.printf_formats.end(),
                                            format.token);
            if (existing == next.result.printf_formats.end()) {
                next.result.printf_formats.push_back(format.token);
                format_ids.push_back(static_cast<std::uint32_t>(
                    next.result.printf_formats.size() - 1));
            } else {
                format_ids.push_back(static_cast<std::uint32_t>(
                    std::distance(next.result.printf_formats.begin(), existing)));
            }
        }
        for (auto call : printf_lowered.calls) {
            if (call.format_id >= format_ids.size()) {
                next.result.error = "typed printf format id is out of range";
                importer = std::move(next);
                return false;
            }
            call.format_id = format_ids[call.format_id];
            next.printf_calls.emplace(call.source_line, call);
            next.printf_scaffold_lines.insert(call.abi_scaffold_lines.begin(),
                                               call.abi_scaffold_lines.end());
            next.printf_scaffold_lines.erase(call.source_line);
        }

        {
            common::CompileTrace trace("ptx_cfg_normalization", 0, function->name);
            next.build_cfg();
            detail::simplify_guarded_paths(next.raw_blocks, next.builder, next.normalized_instructions, next.entry, &next.instruction_origins, &next.synchronizing_functions);
            detail::remove_unreachable_blocks(next.raw_blocks);
            detail::remove_discarded_pack_halves(next.raw_blocks, next.normalized_instructions,
                                               next.entry, &next.instruction_origins);
            for (const auto& split : next.join_splits) {
                const auto index_of = [&](const std::string& name) -> std::optional<std::size_t> {
                    for (std::size_t b = 0; b < next.raw_blocks.size(); ++b)
                        if (next.raw_blocks[b].name == name) return b;
                    return std::nullopt;
                };
                const auto block = index_of(split.block);
                if (block && split.select) {
                    if (detail::split_pointer_select(next.raw_blocks, next.builder, next.normalized_instructions,
                            &next.instruction_origins, *block, *split.select)) continue;
                }
                std::vector<std::vector<std::size_t>> groups;
                for (const auto& names : split.groups) {
                    auto& group = groups.emplace_back();
                    for (const auto& name : names)
                        if (const auto predecessor = index_of(name)) group.push_back(*predecessor);
                }
                if (!block || !detail::split_join_block(next.raw_blocks, next.builder,
                        next.normalized_instructions, &next.instruction_origins,
                        next.synchronizing_functions, *block, groups)) {
                    next.fail(nullptr, "cannot split PTX block '" + split.block +
                                       "' by incoming pointer address space");
                    importer = std::move(next);
                    return false;
                }
            }
        }
        {
            common::CompileTrace trace("ptx_ssa", 0, function->name);
            next.allocate_values();
            if (!next.construct_ssa()) {
                importer = std::move(next);
                return false;
            }
        }
        {
            common::CompileTrace trace("ptx_local_zero_guards", 0, function->name);
            if (!next.simplify_local_zero_guards()) {
                importer = std::move(next);
                return false;
            }
        }
        {
            common::CompileTrace trace("ptx_resolve_types", 0, function->name);
            const bool resolved = next.resolve_types();
            auto& requests = next.result.private_store_guard_requests;
            for (const auto& request : next.unbounded_store_guard_requests) {
                if (std::find(requests.begin(), requests.end(), request) == requests.end())
                    requests.push_back(request);
            }
            if (!resolved) {
                importer = std::move(next);
                return false;
            }
        }
        {
            common::CompileTrace trace("ptx_materialization", 0, function->name);
            next.fold_trivial_block_arguments();
            if (!next.materialize_function()) {
                importer = std::move(next);
                return false;
            }
        }
        importer = std::move(next);
        return true;
    };

    // A join of private and device pointers fails type resolution with a
    // split request. Retry the function with that block split; a derived
    // pointer reaching a further join asks again, up to a bound.
    const auto import_function = [&](const cumetal::ptx::EntryFunction* function,
                                     bool is_kernel) -> bool {
        std::vector<Importer::JoinSplit> join_splits;
        for (;;) {
            const Builder builder = importer.builder;
            const auto warnings = importer.result.warnings.size();
            const auto formats = importer.result.printf_formats.size();
            if (import_attempt(function, is_kernel, join_splits)) return true;
            auto request = std::exchange(importer.pending_join_split, std::nullopt);
            if (!request || join_splits.size() >= 16 ||
                std::find(join_splits.begin(), join_splits.end(), *request) != join_splits.end() ||
                importer.result.error.find("conflicting PTX incoming type") == std::string::npos)
                return false;
            join_splits.push_back(std::move(*request));
            importer.builder = builder;
            importer.result.error.clear();
            importer.result.warnings.resize(warnings);
            importer.result.printf_formats.resize(formats);
        }
    };

    for (const cumetal::ptx::EntryFunction* helper : reachable_helpers) {
        if (!import_function(helper, false)) return importer.result;
    }
    if (!import_function(selected_entry, true)) return importer.result;

    const VerifyResult verification = [&] {
        common::CompileTrace trace("ptx_verify");
        return verify(importer.result.module);
    }();
    if (!verification.ok) {
        std::ostringstream error;
        error << "CuMetal IR verification failed";
        for (const Diagnostic& diagnostic : verification.diagnostics) {
            error << "\n";
            if (!diagnostic.location.str().empty()) {
                error << diagnostic.location.str() << ": ";
            }
            error << diagnostic.message;
        }
        importer.result.error = error.str();
        return importer.result;
    }
    importer.result.uses_device_heap =
        importer.heap_functions.contains(selected_entry->name);
    importer.result.uses_device_launch_queue =
        importer.launch_queue_functions.contains(selected_entry->name);
    if (!importer.result.private_store_guard_requests.empty()) {
        importer.result.error =
            "unsupported local pointer memory proof: " +
            std::to_string(importer.result.private_store_guard_requests.size()) +
            " unbounded private store/cell pair(s) need runtime guards";
        return importer.result;
    }
    importer.result.ok = true;
    return importer.result;
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> lines;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        std::size_t end = text.find('\n', begin);
        if (end == std::string_view::npos) end = text.size();
        lines.emplace_back(text.substr(begin, end - begin));
        if (end == text.size()) break;
        begin = end + 1;
    }
    return lines;
}

std::string_view trimmed(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r'))
        text.remove_suffix(1);
    return text;
}

// Put a runtime guard in front of each requested private store: it compares
// the access [first, first+bytes) with each requested 8-byte cell of the
// function's local depot and traps (through a call, see below) on any overlap,
// so a guarded store can never overwrite a protected pointer. The guard is
// plain PTX ending in `@!ok bra label; call trap; label:`, the label naming
// the cells, which is how a later import (and the Metal pointer legalization,
// through the IR store's attribute) recognises the store as guarded. A store
// already guarded is re-guarded against the union of both cell sets.
// Returns nullopt if any store has a form this cannot guard.
std::optional<std::string> insert_private_store_guards(
    std::string_view ptx, const std::vector<PtxImportResult::PrivateStoreGuardRequest>& requests,
    int round) {
    std::map<int, std::set<std::int64_t>, std::greater<>> by_line;
    for (const auto& request : requests) by_line[request.line].insert(request.cell);
    std::vector<std::string> lines = split_lines(ptx);
    static const std::regex store_form(
        R"(^st\.local(?:\.v([24]))?\.(?:b|u|s|f)(8|16|32|64)\s+\[\s*(%[A-Za-z0-9_$.]+)\s*(?:\+\s*(-?[0-9]+))?\s*\]\s*,)");
    static const std::regex depot_form(R"(\.local\s+\.align\s+[0-9]+\s+\.b8\s+(__local_depot[0-9]+)\s*\[)");
    for (auto& [line, line_cells] : by_line) {
        if (line < 1 || static_cast<std::size_t>(line) > lines.size()) return std::nullopt;
        std::size_t index = static_cast<std::size_t>(line) - 1;
        const std::string store(trimmed(lines[index]));
        std::smatch match;
        if (!std::regex_search(store, match, store_form)) return std::nullopt;  // includes predicated stores
        const std::int64_t lanes = match[1].matched ? std::stoll(match[1].str()) : 1;
        const std::int64_t bytes = lanes * (std::stoll(match[2].str()) / 8);
        const std::string address = match[3].str();
        const std::int64_t displacement = match[4].matched ? std::stoll(match[4].str()) : 0;

        std::string depot;
        for (std::size_t i = index; i > 0 && depot.empty(); --i) {
            const std::string& text = lines[i - 1];
            std::smatch found;
            if (std::regex_search(text, found, depot_form)) depot = found[1].str();
            else if (text.find(".entry") != std::string::npos || text.find(".func") != std::string::npos)
                break;
        }
        if (depot.empty()) return std::nullopt;

        std::set<std::int64_t> cells = line_cells;
        if (index > 0) {
            const std::string_view label = trimmed(lines[index - 1]);
            if (label.starts_with(kGuardLabelPrefix)) {
                const auto previous = scan_guarded_stores(std::string(label) + "\n");
                const auto found = previous.find(2);
                if (found == previous.end()) return std::nullopt;
                cells.insert(found->second.cells.begin(), found->second.cells.end());
                std::size_t begin = index - 1;
                while (begin > 0 && trimmed(lines[begin - 1]) != "// __cumetal_guard_begin") --begin;
                if (begin == 0) return std::nullopt;
                lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(begin - 1),
                            lines.begin() + static_cast<std::ptrdiff_t>(index));
                index = begin - 1;
            }
        }
        if (cells.empty() || *cells.begin() < 0) return std::nullopt;

        const std::string tag = "r" + std::to_string(round) + "l" + std::to_string(line);
        std::string label = std::string(kGuardLabelPrefix) + tag + "__c";
        bool first_label_cell = true;
        for (const auto cell : cells) {
            label += (first_label_cell ? "" : "_") + std::to_string(cell);
            first_label_cell = false;
        }
        // Compare addresses, never subtract them: an integer pointer difference
        // would switch the whole function to strict address cancellation.
        const std::string reg = "%rd_cmg_" + tag;
        const std::string depot_reg = reg + "_d", first = reg + "_s", last = reg + "_e";
        const std::string low_bound = reg + "_lo", high_bound = reg + "_hi";
        const std::string bad = "%p_cmg_" + tag + "_o";
        const std::string p_low = "%p_cmg_" + tag + "_l";
        const std::string p_high = "%p_cmg_" + tag + "_u";
        std::vector<std::string> guard = {"// __cumetal_guard_begin"};
        for (const auto& name : {depot_reg, first, last, low_bound, high_bound})
            guard.push_back("\t.reg .b64 \t" + name + ";");
        for (const auto& name : {bad, p_low, p_high}) guard.push_back("\t.reg .pred \t" + name + ";");
        guard.push_back("\tmov.b64 \t" + depot_reg + ", " + depot + ";");
        guard.push_back("\tadd.s64 \t" + first + ", " + address + ", " + std::to_string(displacement) + ";");
        guard.push_back("\tadd.s64 \t" + last + ", " + first + ", " + std::to_string(bytes) + ";");
        // Violation: [first, last) overlaps some [cell, cell+8).
        bool first_cell = true;
        for (const auto cell : cells) {
            guard.push_back("\tadd.s64 \t" + low_bound + ", " + depot_reg + ", " + std::to_string(cell) + ";");
            guard.push_back("\tadd.s64 \t" + high_bound + ", " + depot_reg + ", " + std::to_string(cell + 8) + ";");
            guard.push_back("\tsetp.gt.u64 \t" + p_low + ", " + last + ", " + low_bound + ";");
            guard.push_back("\tsetp.lt.u64 \t" + p_high + ", " + first + ", " + high_bound + ";");
            if (first_cell) {
                guard.push_back("\tand.pred \t" + bad + ", " + p_low + ", " + p_high + ";");
                first_cell = false;
            } else {
                guard.push_back("\tand.pred \t" + p_low + ", " + p_low + ", " + p_high + ";");
                guard.push_back("\tor.pred \t" + bad + ", " + bad + ", " + p_low + ";");
            }
        }
        // A violating access is skipped and reported through a call to the
        // report-only trap helper: it sets the launch's trap status, so the
        // host sees a launch failure, but returns, so the kernel needs neither
        // cancellation polling nor (with barriers) a trap of its own.
        const std::string done = "$__cumetal_after_" + tag;
        guard.push_back("\t@!" + bad + " bra \t" + label + ";");
        guard.push_back("\tcall.uni \t" + std::string(kGuardTrapFunction) + ", ();");
        guard.push_back("\tbra.uni \t" + done + ";");
        guard.push_back(label + ":");
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(index) + 1, done + ":");
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(index), guard.begin(), guard.end());
    }
    // Define the trap helper once, ahead of the first function definition.
    bool defined = false;
    for (const auto& text : lines) defined |= text.find(".func " + std::string(kGuardTrapFunction)) != std::string::npos;
    if (!defined) {
        for (std::size_t i = 0; i < lines.size(); ++i) {
            const std::string_view text = trimmed(lines[i]);
            if (text.find(".entry") == std::string_view::npos && text.find(".func") == std::string_view::npos)
                continue;
            if (text.starts_with("//")) continue;
            lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(i),
                         {".func " + std::string(kGuardTrapFunction) + "()", "{", "\ttrap;", "}"});
            break;
        }
    }
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        out += lines[i];
        if (i + 1 < lines.size()) out += '\n';
    }
    return out;
}

}  // namespace

PtxImportResult import_ptx(std::string_view ptx, const PtxImportOptions& options) {
    PtxImportResult result = import_ptx_once(ptx, options);
    // Each round guards every unbounded private store the proof met; guarding
    // can expose further cells (a walk now passes a store it used to stop at),
    // so allow a few rounds. Guards only ever add traps, never remove checks.
    std::string guarded;
    for (int round = 1; round <= 4 && !result.ok && !result.private_store_guard_requests.empty(); ++round) {
        const auto rewritten = insert_private_store_guards(
            guarded.empty() ? ptx : std::string_view(guarded), result.private_store_guard_requests, round);
        if (!rewritten) break;
        guarded = *rewritten;
        result = import_ptx_once(guarded, options);
        if (result.ok) {
            result.warnings.push_back(
                "private stores with unbounded offsets carry runtime guards that trap rather than "
                "overwrite a proven pointer cell");
        }
    }
    return result;
}

}  // namespace cumetal::ir
