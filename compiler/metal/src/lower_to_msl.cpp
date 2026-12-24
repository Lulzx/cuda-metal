#include "shared_spill.h"
#include "trap_reporting.h"
#include "record_contexts.h"
#include "private_array_scalarize.h"
#include "metal_compiler_guards.h"
#include "shared_memory_opt.h"
#include "cumetal/metal/lower_to_msl.h"
#include "cumetal/common/compile_trace.h"
#include "cumetal/common/kernel_abi.h"

#include "cumetal/ir/ptx_importer.h"
#include "cumetal/ir/call_write_effects.h"
#include "cumetal/ir/nvvm_importer.h"

#include <algorithm>
#include <cerrno>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace cumetal::metal {
void prune_functions_unreachable_from_kernels(ir::Module* module);
namespace {

MslAddressSpace lower_address_space(ir::AddressSpace address_space) {
    switch (address_space) {
        case ir::AddressSpace::kDevice: return MslAddressSpace::kDevice;
        case ir::AddressSpace::kConstant: return MslAddressSpace::kConstant;
        case ir::AddressSpace::kThreadgroup: return MslAddressSpace::kThreadgroup;
        case ir::AddressSpace::kPrivate: return MslAddressSpace::kThread;
        case ir::AddressSpace::kNone: return MslAddressSpace::kNone;
    }
    return MslAddressSpace::kNone;
}

// The space a load or store dereferences. A raw 64-bit integer address can
// only name device memory: private and threadgroup storage have no integer
// spelling in Metal, and a pointer cast without a space is not valid MSL.
MslAddressSpace raw_address_space(const MslExpr& address, const ir::Operand& operand) {
    if (address->type.kind == MslTypeKind::kPointer) return address->type.address_space;
    const MslAddressSpace space = lower_address_space(operand.type.address_space);
    return space == MslAddressSpace::kNone && operand.type.kind == ir::TypeKind::kInteger
               ? MslAddressSpace::kDevice
               : space;
}

bool is_ptx_hex_float_literal(std::string_view spelling) {
    if (spelling.size() != 10 || spelling[0] != '0' ||
        (spelling[1] != 'f' && spelling[1] != 'F')) {
        return false;
    }
    return std::all_of(spelling.begin() + 2, spelling.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
               (c >= 'A' && c <= 'F');
    });
}

MslFunction make_atomic_cas_u32_helper(MslAddressSpace address_space) {
    const std::string suffix =
        address_space == MslAddressSpace::kThreadgroup ? "threadgroup" : "device";
    const MslType atomic_uint = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "atomic_uint",
    };
    const MslType atomic_pointer = MslType::pointer(atomic_uint, address_space);
    const MslType memory_order = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "memory_order",
    };
    const MslExpr pointer = MslExpression::identifier("pointer", atomic_pointer);
    const MslExpr compare = MslExpression::identifier("compare", MslType::uint());
    const MslExpr desired = MslExpression::identifier("desired", MslType::uint());
    const MslExpr expected = MslExpression::identifier("expected", MslType::uint());
    const MslExpr expected_pointer = MslExpression::unary(
        "&", expected, MslType::pointer(MslType::uint(), MslAddressSpace::kThread));
    const MslExpr relaxed =
        MslExpression::identifier("memory_order_relaxed", memory_order);
    const MslExpr exchanged = MslExpression::call(
        "atomic_compare_exchange_weak_explicit",
        {pointer, expected_pointer, desired, relaxed, relaxed},
        MslType::boolean());
    const MslExpr retry = MslExpression::binary(
        "&&", MslExpression::unary("!", exchanged, MslType::boolean()),
        MslExpression::binary("==", expected, compare, MslType::boolean()),
        MslType::boolean());

    MslFunction helper;
    helper.name = "cm_atomic_cas_" + suffix + "_u32";
    helper.return_type = MslType::uint();
    helper.parameters = {
        {.type = atomic_pointer, .name = "pointer"},
        {.type = MslType::uint(), .name = "compare"},
        {.type = MslType::uint(), .name = "desired"},
    };
    helper.statements.push_back(
        MslStatement::variable(MslType::uint(), "expected", compare));
    helper.statements.push_back(MslStatement::while_statement(retry, {}));
    helper.statements.push_back(MslStatement::return_statement(expected));
    return helper;
}

MslType atomic_uint_type() {
    return MslType{.kind = MslTypeKind::kStruct, .struct_name = "atomic_uint"};
}

// Metal has native atomic_float add/sub/exchange in device storage only. A
// threadgroup float add is a compare-and-swap loop over the value's bit
// pattern: each retry recomputes the sum from the freshly observed word, so the
// result is the same sequence of correctly rounded adds a native atomic gives.
MslFunction make_threadgroup_float_add_helper() {
    const MslType atomic_uint = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "atomic_uint",
    };
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint, MslAddressSpace::kThreadgroup);
    const MslType memory_order = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "memory_order",
    };
    const MslType f32 = MslType::floating();
    const MslExpr pointer = MslExpression::identifier("pointer", atomic_pointer);
    const MslExpr value = MslExpression::identifier("value", f32);
    const MslExpr expected = MslExpression::identifier("expected", MslType::uint());
    const MslExpr expected_pointer = MslExpression::unary(
        "&", expected, MslType::pointer(MslType::uint(), MslAddressSpace::kThread));
    const MslExpr relaxed =
        MslExpression::identifier("memory_order_relaxed", memory_order);
    const MslExpr desired = MslExpression::bitcast(
        MslType::uint(),
        MslExpression::binary("+", MslExpression::bitcast(f32, expected), value, f32));
    const MslExpr exchanged = MslExpression::call(
        "atomic_compare_exchange_weak_explicit",
        {pointer, expected_pointer, desired, relaxed, relaxed},
        MslType::boolean());

    MslFunction helper;
    helper.name = "cm_atomic_fadd_threadgroup";
    helper.return_type = f32;
    helper.parameters = {
        {.type = atomic_pointer, .name = "pointer"},
        {.type = f32, .name = "value"},
    };
    helper.statements.push_back(MslStatement::variable(
        MslType::uint(), "expected",
        MslExpression::call("atomic_load_explicit", {pointer, relaxed}, MslType::uint())));
    helper.statements.push_back(MslStatement::while_statement(
        MslExpression::unary("!", exchanged, MslType::boolean()), {}));
    helper.statements.push_back(
        MslStatement::return_statement(MslExpression::bitcast(f32, expected)));
    return helper;
}

MslType memory_order_type() {
    return MslType{.kind = MslTypeKind::kStruct, .struct_name = "memory_order"};
}

std::string warp_aggregated_atomic_helper_name(MslAddressSpace space) {
    return space == MslAddressSpace::kThreadgroup
               ? "cm_atomic_add_warp_aggregated_threadgroup"
               : "cm_atomic_add_warp_aggregated_device";
}

// One atomic per warp for a contended add: every lane contributes through
// simd_sum, lane 0 performs the single atomic, and each lane reconstructs
// its own old value as leader_old + exclusive prefix. Only emitted for
// atomics the legalizer proved warp-uniform (uniform address in
// warp-uniform control flow), so all 32 lanes execute this together.
MslFunction make_warp_aggregated_atomic_add_helper(MslAddressSpace space) {
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint_type(), space);
    const MslType uint_type = MslType::uint();
    const MslExpr pointer = MslExpression::identifier("pointer", atomic_pointer);
    const MslExpr value = MslExpression::identifier("value", uint_type);
    const MslExpr lane = MslExpression::identifier("lane", uint_type);
    const MslExpr total = MslExpression::identifier("total", uint_type);
    const MslExpr leader_old = MslExpression::identifier("leader_old", uint_type);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());

    MslFunction helper;
    helper.name = warp_aggregated_atomic_helper_name(space);
    helper.return_type = uint_type;
    helper.parameters = {
        {.type = atomic_pointer, .name = "pointer"},
        {.type = uint_type, .name = "value"},
        {.type = uint_type, .name = "lane"},
    };
    helper.statements.push_back(MslStatement::variable(
        uint_type, "total",
        MslExpression::call("simd_sum", {value}, uint_type)));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "leader_old", MslExpression::literal("0u", uint_type)));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary("==", lane,
                              MslExpression::literal("0u", uint_type),
                              MslType::boolean()),
        {MslStatement::assignment(
            leader_old,
            MslExpression::call("atomic_fetch_add_explicit",
                                {pointer, total, relaxed}, uint_type))}));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "base",
        MslExpression::call("simd_broadcast_first", {leader_old}, uint_type)));
    helper.statements.push_back(MslStatement::return_statement(
        MslExpression::binary(
            "+", MslExpression::identifier("base", uint_type),
            MslExpression::call("simd_prefix_exclusive_sum", {value},
                                uint_type),
            uint_type)));
    return helper;
}

std::string warp_aggregated_minmax_helper_name(const std::string& operation,
                                                bool is_signed,
                                                MslAddressSpace space) {
    return "cm_atomic_" + operation + "_warp_aggregated_" +
           (space == MslAddressSpace::kThreadgroup ? "threadgroup" : "device") +
           (is_signed ? "_s32" : "_u32");
}

// Warp-aggregated atomic min/max: one leader atomic with the warp-wide
// combined value, and per-lane old values reconstructed as
// op(global_old, exclusive prefix op of earlier lanes' values), which is
// exactly the old value under the lane-ordered serialization.
MslFunction make_warp_aggregated_atomic_minmax_helper(const std::string& operation,
                                                      bool is_signed,
                                                      MslAddressSpace space) {
    const MslType word_type = is_signed ? MslType::sint() : MslType::uint();
    const MslType atomic_type = is_signed
        ? MslType{.kind = MslTypeKind::kStruct, .struct_name = "atomic_int"}
        : atomic_uint_type();
    const MslType atomic_pointer = MslType::pointer(atomic_type, space);
    const MslType uint_type = MslType::uint();
    const MslExpr pointer = MslExpression::identifier("pointer", atomic_pointer);
    const MslExpr value = MslExpression::identifier("value", word_type);
    const MslExpr lane = MslExpression::identifier("lane", uint_type);
    const MslExpr leader_old = MslExpression::identifier("leader_old", word_type);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());
    const std::string combine = operation == "min" ? "simd_min" : "simd_max";
    const std::string fetch =
        operation == "min" ? "atomic_fetch_min_explicit" : "atomic_fetch_max_explicit";
    const MslExpr identity = MslExpression::literal(
        is_signed
            ? (operation == "min" ? "2147483647" : "(-2147483647 - 1)")
            : (operation == "min" ? "4294967295u" : "0u"),
        word_type);

    MslFunction helper;
    helper.name = warp_aggregated_minmax_helper_name(operation, is_signed, space);
    helper.return_type = word_type;
    helper.parameters = {
        {.type = atomic_pointer, .name = "pointer"},
        {.type = word_type, .name = "value"},
        {.type = uint_type, .name = "lane"},
    };
    helper.statements.push_back(MslStatement::variable(
        word_type, "combined",
        MslExpression::call(combine, {value}, word_type)));
    helper.statements.push_back(MslStatement::variable(
        word_type, "leader_old", identity));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary("==", lane,
                              MslExpression::literal("0u", uint_type),
                              MslType::boolean()),
        {MslStatement::assignment(
            leader_old,
            MslExpression::call(
                fetch,
                {pointer, MslExpression::identifier("combined", word_type),
                 relaxed},
                word_type))}));
    helper.statements.push_back(MslStatement::variable(
        word_type, "base",
        MslExpression::call("simd_broadcast_first", {leader_old}, word_type)));
    // Inclusive prefix op via shuffle doubling; the exclusive form is the
    // inclusive value of the previous lane.
    const MslExpr prefix = MslExpression::identifier("prefix", word_type);
    const MslExpr offset = MslExpression::identifier("off", uint_type);
    helper.statements.push_back(MslStatement::variable(word_type, "prefix", value));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "off", MslExpression::literal("1u", uint_type)));
    helper.statements.push_back(MslStatement::while_statement(
        MslExpression::binary("<", offset,
                              MslExpression::literal("32u", uint_type),
                              MslType::boolean()),
        {MslStatement::variable(
             word_type, "other",
             MslExpression::call(
                 "simd_shuffle",
                 {prefix,
                  MslExpression::conditional(
                      MslExpression::binary(">=", lane, offset, MslType::boolean()),
                      MslExpression::binary("-", lane, offset, uint_type), lane,
                      uint_type)},
                 word_type)),
         MslStatement::if_statement(
             MslExpression::binary(">=", lane, offset, MslType::boolean()),
             {MslStatement::assignment(
                 prefix,
                 MslExpression::call(operation == "min" ? "min" : "max",
                                     {prefix,
                                      MslExpression::identifier("other", word_type)},
                                     word_type))}),
         MslStatement::assignment(
             offset,
             MslExpression::binary("<<", offset,
                                   MslExpression::literal("1u", uint_type),
                                   uint_type))}));
    const MslExpr exclusive = MslExpression::conditional(
        MslExpression::binary("==", lane,
                              MslExpression::literal("0u", uint_type),
                              MslType::boolean()),
        identity,
        MslExpression::call(
            "simd_shuffle",
            {prefix,
             MslExpression::binary("-", lane,
                                   MslExpression::literal("1u", uint_type),
                                   uint_type)},
            word_type),
        word_type);
    helper.statements.push_back(MslStatement::return_statement(
        MslExpression::call(operation == "min" ? "min" : "max",
                            {MslExpression::identifier("base", word_type),
                             exclusive},
                            word_type)));
    return helper;
}

MslFunction make_bit_op_helper(const std::string& builtin) {
    const MslType u32 = MslType::uint(32);
    const MslType u64 = MslType::uint(64);
    const auto lit32 = [&](std::uint32_t v) { return MslExpression::literal(std::to_string(v) + "u", u32); };
    const auto lit64 = [&](std::uint64_t v) { return MslExpression::literal(std::to_string(v) + "ul", u64); };
    const auto id32 = [&](std::string n) { return MslExpression::identifier(std::move(n), u32); };
    const auto id64 = [&](std::string n) { return MslExpression::identifier(std::move(n), u64); };
    const auto bin32 = [&](std::string op, MslExpr l, MslExpr r) {
        return MslExpression::binary(std::move(op), std::move(l), std::move(r), u32);
    };
    const auto bin64 = [&](std::string op, MslExpr l, MslExpr r) {
        return MslExpression::binary(std::move(op), std::move(l), std::move(r), u64);
    };
    MslFunction fn;
    fn.internal_linkage = true;
    if (builtin == "__cumetal_prmt_b32") {
        fn.name = "cm_prmt_b32";
        fn.return_type = u32;
        fn.parameters = {{u32, "a", {}}, {u32, "b", {}}, {u32, "sel", {}}};
        const MslExpr packed = bin64("|",
            bin64("<<", MslExpression::cast(u64, id32("b")), lit64(32)),
            MslExpression::cast(u64, id32("a")));
        fn.statements.push_back(MslStatement::variable(u64, "packed", packed, true));
        fn.statements.push_back(MslStatement::variable(u32, "out", lit32(0)));
        fn.statements.push_back(MslStatement::variable(u32, "lane", lit32(0)));
        const MslExpr nibble = bin32("&", bin32(">>", id32("sel"), bin32("*", id32("lane"), lit32(4))), lit32(15));
        const MslExpr idx_shift = MslExpression::cast(u64, bin32("*", bin32("&", id32("nibble"), lit32(7)), lit32(8)));
        const MslExpr byte_val = MslExpression::cast(u32, bin64("&", bin64(">>", id64("packed"), idx_shift), lit64(255)));
        const MslExpr sign_rep = bin32("*", bin32(">>", id32("byte_val"), lit32(7)), lit32(255));
        const MslExpr is_sign = MslExpression::binary("!=", bin32("&", id32("nibble"), lit32(8)), lit32(0), MslType::boolean());
        const MslExpr selected = MslExpression::conditional(is_sign, sign_rep, id32("byte_val"), u32);
        std::vector<MslStmt> body;
        body.push_back(MslStatement::variable(u32, "nibble", nibble, true));
        body.push_back(MslStatement::variable(u32, "byte_val", byte_val, true));
        body.push_back(MslStatement::variable(u32, "selected", selected, true));
        body.push_back(MslStatement::assignment(id32("out"),
            bin32("|", id32("out"), bin32("<<", id32("selected"), bin32("*", id32("lane"), lit32(8))))));
        body.push_back(MslStatement::assignment(id32("lane"), bin32("+", id32("lane"), lit32(1))));
        fn.statements.push_back(MslStatement::while_statement(
            MslExpression::binary("<", id32("lane"), lit32(4), MslType::boolean()), std::move(body)));
        fn.statements.push_back(MslStatement::return_statement(id32("out")));
        return fn;
    }
    if (builtin == "__cumetal_bfi_b32" || builtin == "__cumetal_bfi_b64") {
        const bool is64 = builtin == "__cumetal_bfi_b64";
        const MslType T = is64 ? u64 : u32;
        const std::uint32_t W = is64 ? 64u : 32u;
        const auto litT = [&](std::uint64_t v) { return is64 ? lit64(v) : lit32(static_cast<std::uint32_t>(v)); };
        const auto idT = [&](std::string n) { return MslExpression::identifier(std::move(n), T); };
        const auto binT = [&](std::string op, MslExpr l, MslExpr r) {
            return MslExpression::binary(std::move(op), std::move(l), std::move(r), T);
        };
        fn.name = is64 ? "cm_bfi_b64" : "cm_bfi_b32";
        fn.return_type = T;
        fn.parameters = {{T, "a", {}}, {T, "b", {}}, {u32, "pos", {}}, {u32, "len", {}}};
        fn.statements.push_back(MslStatement::variable(u32, "p", bin32("&", id32("pos"), lit32(255)), true));
        fn.statements.push_back(MslStatement::variable(u32, "l", bin32("&", id32("len"), lit32(255)), true));
        const MslExpr oob = MslExpression::binary("||",
            MslExpression::binary(">=", id32("p"), lit32(W), MslType::boolean()),
            MslExpression::binary("==", id32("l"), lit32(0), MslType::boolean()),
            MslType::boolean());
        fn.statements.push_back(MslStatement::if_statement(oob, {MslStatement::return_statement(idT("b"))}));
        const MslExpr safe_l = MslExpression::cast(T, bin32("&", id32("l"), lit32(W - 1)));
        const MslExpr safe_p = MslExpression::cast(T, bin32("&", id32("p"), lit32(W - 1)));
        const MslExpr all_ones = litT(is64 ? ~std::uint64_t{0} : std::uint64_t{0xffffffffu});
        const MslExpr short_mask = binT("-", binT("<<", litT(1), safe_l), litT(1));
        const MslExpr low_mask = MslExpression::conditional(
            MslExpression::binary(">=", id32("l"), lit32(W), MslType::boolean()),
            all_ones, short_mask, T);
        fn.statements.push_back(MslStatement::variable(T, "mask", binT("<<", low_mask, safe_p), true));
        const MslExpr retained = binT("&", idT("b"), MslExpression::unary("~", idT("mask"), T));
        const MslExpr inserted = binT("&", binT("<<", idT("a"), safe_p), idT("mask"));
        fn.statements.push_back(MslStatement::return_statement(binT("|", retained, inserted)));
        return fn;
    }
    const bool left = builtin.find("_l_") != std::string::npos;
    const bool clamp = builtin.find("_clamp_") != std::string::npos;
    fn.name = "cm" + builtin.substr(std::string("__cumetal").size());
    fn.return_type = u32;
    fn.parameters = {{u32, "a", {}}, {u32, "b", {}}, {u32, "count", {}}};
    const MslExpr packed = bin64("|",
        bin64("<<", MslExpression::cast(u64, id32("b")), lit64(32)),
        MslExpression::cast(u64, id32("a")));
    fn.statements.push_back(MslStatement::variable(u64, "packed", packed, true));
    const MslExpr shift = clamp
        ? MslExpression::conditional(MslExpression::binary(">", id32("count"), lit32(32), MslType::boolean()),
                                     lit32(32), id32("count"), u32)
        : bin32("&", id32("count"), lit32(31));
    const MslExpr s64 = MslExpression::cast(u64, shift);
    const MslExpr shifted = left
        ? bin64(">>", bin64("<<", id64("packed"), s64), lit64(32))
        : bin64(">>", id64("packed"), s64);
    fn.statements.push_back(MslStatement::return_statement(MslExpression::cast(u32, shifted)));
    return fn;
}

MslFunction make_device_clock_helper() {
    const MslType atomic_uint = atomic_uint_type();
    const MslType pointer =
        MslType::pointer(atomic_uint, MslAddressSpace::kDevice);
    MslFunction helper;
    helper.name = "cm_device_clock";
    helper.return_type = MslType::uint();
    helper.parameters = {{.type = pointer, .name = "counter"}};
    helper.statements.push_back(MslStatement::return_statement(
        MslExpression::call(
            "atomic_fetch_add_explicit",
            {MslExpression::identifier("counter", pointer),
             MslExpression::literal("1024u", MslType::uint()),
             MslExpression::identifier("memory_order_relaxed", memory_order_type())},
            MslType::uint())));
    return helper;
}

// Device heap layout (shared with the legacy PTX lowering and the runtime
// initializer): word 0 is the bump offset in bytes, word 1 is the free-list
// head (byte offset of a freed block header, 0 = empty), word 2 is the
// capacity in bytes. Each block header is 16 bytes: word 0 of the header
// holds the total block size, word 1 the next free block offset. Payloads
// start 16 bytes after the header and stay 16-byte aligned.
MslFunction make_device_malloc_helper() {
    const MslType uint_type = MslType::uint();
    const MslType ulong_type = MslType::uint(64);
    const MslType heap_type =
        MslType::pointer(uint_type, MslAddressSpace::kDevice);
    const MslType byte_pointer =
        MslType::pointer(MslType::uint(8), MslAddressSpace::kDevice);
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice);
    const MslExpr heap = MslExpression::identifier("heap", heap_type);
    const MslExpr requested = MslExpression::identifier("requested", ulong_type);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());
    const auto literal = [&](const char* text, MslType type) {
        return MslExpression::literal(text, type);
    };
    const auto ident = [&](const char* name, MslType type) {
        return MslExpression::identifier(name, type);
    };
    const auto word = [&](MslExpr index) {
        return MslExpression::subscript(heap, std::move(index), uint_type);
    };
    const auto atomic_at = [&](MslExpr index) {
        return MslExpression::cast(
            atomic_pointer,
            MslExpression::binary("+", heap, std::move(index), heap_type), true);
    };

    MslFunction helper;
    helper.name = "cm_device_malloc";
    helper.return_type = byte_pointer;
    helper.parameters = {
        {.type = heap_type, .name = "heap"},
        {.type = ulong_type, .name = "requested"},
    };
    const MslExpr capacity = ident("capacity", uint_type);
    const MslExpr total = ident("total", uint_type);
    const MslExpr chosen = ident("chosen", uint_type);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "capacity", word(literal("2u", uint_type))));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary(">", requested,
                              MslExpression::cast(ulong_type, capacity),
                              MslType::boolean()),
        {MslStatement::return_statement(
            MslExpression::literal("nullptr", byte_pointer))}));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "total",
        MslExpression::binary(
            "&",
            MslExpression::binary(
                "+", MslExpression::cast(uint_type, requested),
                literal("31u", uint_type), uint_type),
            literal("~15u", uint_type), uint_type)));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "chosen", literal("0u", uint_type)));
    const MslExpr head = ident("head", uint_type);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "head",
        MslExpression::call("atomic_load_explicit",
                            {atomic_at(literal("1u", uint_type)), relaxed},
                            uint_type)));
    const MslExpr expected = ident("expected", uint_type);
    const MslExpr next = ident("next", uint_type);
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary(
            "&&",
            MslExpression::binary("!=", head, literal("0u", uint_type),
                                  MslType::boolean()),
            MslExpression::binary(
                ">=",
                word(MslExpression::binary("/", head, literal("4u", uint_type),
                                           uint_type)),
                total, MslType::boolean()),
            MslType::boolean()),
        {MslStatement::variable(
             uint_type, "next",
             word(MslExpression::binary(
                 "+",
                 MslExpression::binary("/", head, literal("4u", uint_type),
                                       uint_type),
                 literal("1u", uint_type), uint_type))),
         MslStatement::variable(uint_type, "expected", head),
         MslStatement::if_statement(
             MslExpression::call(
                 "atomic_compare_exchange_weak_explicit",
                 {atomic_at(literal("1u", uint_type)),
                  MslExpression::unary(
                      "&", expected,
                      MslType::pointer(uint_type, MslAddressSpace::kThread)),
                  next, relaxed, relaxed},
                 MslType::boolean()),
             {MslStatement::assignment(chosen, head)})}));
    const MslExpr bump = ident("bump", uint_type);
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary("==", chosen, literal("0u", uint_type),
                              MslType::boolean()),
        {MslStatement::variable(
             uint_type, "bump",
             MslExpression::call("atomic_fetch_add_explicit",
                                 {atomic_at(literal("0u", uint_type)), total,
                                  relaxed},
                                 uint_type)),
         MslStatement::if_statement(
             MslExpression::binary(
                 ">",
                 MslExpression::binary("+", bump, total, uint_type), capacity,
                 MslType::boolean()),
             {MslStatement::return_statement(
                 MslExpression::literal("nullptr", byte_pointer))}),
         MslStatement::assignment(chosen, bump)}));
    helper.statements.push_back(MslStatement::assignment(
        word(MslExpression::binary("/", chosen, literal("4u", uint_type),
                                   uint_type)),
        total));
    helper.statements.push_back(MslStatement::return_statement(
        MslExpression::binary(
            "+",
            MslExpression::cast(byte_pointer, heap, true),
            MslExpression::binary("+", chosen, literal("16u", uint_type),
                                  uint_type),
            byte_pointer)));
    return helper;
}

MslFunction make_device_free_helper() {
    const MslType uint_type = MslType::uint();
    const MslType heap_type =
        MslType::pointer(uint_type, MslAddressSpace::kDevice);
    const MslType byte_pointer =
        MslType::pointer(MslType::uint(8), MslAddressSpace::kDevice);
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice);
    const MslExpr heap = MslExpression::identifier("heap", heap_type);
    const MslExpr pointer = MslExpression::identifier("pointer", byte_pointer);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());
    const auto literal = [&](const char* text, MslType type) {
        return MslExpression::literal(text, type);
    };
    const auto ident = [&](const char* name, MslType type) {
        return MslExpression::identifier(name, type);
    };

    MslFunction helper;
    helper.name = "cm_device_free";
    helper.return_type = MslType::void_type();
    helper.parameters = {
        {.type = heap_type, .name = "heap"},
        {.type = byte_pointer, .name = "pointer"},
    };
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary("==", pointer,
                              MslExpression::literal("nullptr", byte_pointer),
                              MslType::boolean()),
        {MslStatement::return_statement(std::nullopt)}));
    const MslExpr offset = ident("offset", uint_type);
    const MslExpr old_head = ident("old_head", uint_type);
    const MslExpr expected = ident("expected", uint_type);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "offset",
        MslExpression::binary(
            "-",
            MslExpression::cast(
                uint_type,
                MslExpression::binary(
                    "-", pointer,
                    MslExpression::cast(byte_pointer, heap, true),
                    MslType::sint(64))),
            literal("16u", uint_type), uint_type)));
    const MslExpr head_atomic = MslExpression::cast(
        atomic_pointer,
        MslExpression::binary("+", heap, literal("1u", uint_type), heap_type),
        true);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "old_head",
        MslExpression::call("atomic_load_explicit", {head_atomic, relaxed},
                            uint_type)));
    helper.statements.push_back(MslStatement::while_statement(
        literal("true", MslType::boolean()),
        {MslStatement::assignment(
             MslExpression::subscript(
                 heap,
                 MslExpression::binary(
                     "+",
                     MslExpression::binary("/", offset,
                                           literal("4u", uint_type), uint_type),
                     literal("1u", uint_type), uint_type),
                 uint_type),
             old_head),
         MslStatement::variable(uint_type, "expected", old_head),
         MslStatement::if_statement(
             MslExpression::call(
                 "atomic_compare_exchange_weak_explicit",
                 {head_atomic,
                  MslExpression::unary(
                      "&", expected,
                      MslType::pointer(uint_type, MslAddressSpace::kThread)),
                  offset, relaxed, relaxed},
                 MslType::boolean()),
             {MslStatement::break_statement()}),
         MslStatement::assignment(old_head, expected)}));
    return helper;
}

// Device launch queue layout (shared with the legacy PTX lowering and the
// runtime drain): word 0 is the parameter-buffer bump offset in bytes,
// word 1 is the record count, records of 16 words start at word 4. A
// parameter buffer reserves its byte size in a header word 8 bytes before
// the returned pointer. Record kind 0 is a kernel launch: token, parameter
// offset/size, grid, block, shared bytes, stream, kind last.
MslFunction make_device_param_buffer_helper() {
    const MslType uint_type = MslType::uint();
    const MslType ulong_type = MslType::uint(64);
    const MslType queue_type =
        MslType::pointer(uint_type, MslAddressSpace::kDevice);
    const MslType byte_pointer =
        MslType::pointer(MslType::uint(8), MslAddressSpace::kDevice);
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice);
    const auto literal = [&](const char* text, MslType type) {
        return MslExpression::literal(text, type);
    };
    const auto ident = [&](const char* name, MslType type) {
        return MslExpression::identifier(name, type);
    };
    const MslExpr queue = ident("queue", queue_type);
    const MslExpr capacity = ident("capacity", uint_type);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());

    MslFunction helper;
    helper.name = "cm_device_param_buffer";
    helper.return_type = byte_pointer;
    helper.parameters = {
        {.type = queue_type, .name = "queue"},
        {.type = uint_type, .name = "capacity"},
        {.type = ulong_type, .name = "alignment"},
        {.type = ulong_type, .name = "size"},
    };
    const MslExpr align32 = ident("align32", uint_type);
    const MslExpr size32 = ident("size32", uint_type);
    const MslExpr raw = ident("raw", uint_type);
    const MslExpr aligned = ident("aligned", uint_type);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "align32",
        MslExpression::cast(uint_type, ident("alignment", ulong_type))));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary("==", align32, literal("0u", uint_type),
                              MslType::boolean()),
        {MslStatement::assignment(align32, literal("1u", uint_type))}));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "size32",
        MslExpression::cast(uint_type, ident("size", ulong_type))));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "raw",
        MslExpression::call(
            "atomic_fetch_add_explicit",
            {MslExpression::cast(atomic_pointer, queue, true),
             MslExpression::binary(
                 "-",
                 MslExpression::binary(
                     "+", size32,
                     MslExpression::binary("+", literal("8u", uint_type),
                                           align32, uint_type),
                     uint_type),
                 literal("1u", uint_type), uint_type),
             relaxed},
            uint_type)));
    helper.statements.push_back(MslStatement::variable(
        uint_type, "aligned",
        MslExpression::binary(
            "&",
            MslExpression::binary(
                "-",
                MslExpression::binary(
                    "+", raw,
                    MslExpression::binary("+", literal("8u", uint_type),
                                          align32, uint_type),
                    uint_type),
                literal("1u", uint_type), uint_type),
            MslExpression::unary("~",
                                 MslExpression::binary("-", align32,
                                                       literal("1u", uint_type),
                                                       uint_type),
                                 uint_type),
            uint_type)));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary(
            ">", MslExpression::binary("+", aligned, size32, uint_type),
            capacity, MslType::boolean()),
        {MslStatement::return_statement(
            MslExpression::literal("nullptr", byte_pointer))}));
    helper.statements.push_back(MslStatement::assignment(
        MslExpression::subscript(
            queue,
            MslExpression::binary(
                ">>",
                MslExpression::binary("-", aligned, literal("8u", uint_type),
                                      uint_type),
                literal("2u", uint_type), uint_type),
            uint_type),
        size32));
    helper.statements.push_back(MslStatement::return_statement(
        MslExpression::binary(
            "+", MslExpression::cast(byte_pointer, queue, true), aligned,
            byte_pointer)));
    return helper;
}

MslFunction make_device_launch_helper() {
    const MslType uint_type = MslType::uint();
    const MslType ulong_type = MslType::uint(64);
    const MslType int_type = MslType::sint(32);
    const MslType queue_type =
        MslType::pointer(uint_type, MslAddressSpace::kDevice);
    const MslType byte_pointer =
        MslType::pointer(MslType::uint(8), MslAddressSpace::kDevice);
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice);
    const auto literal = [&](const char* text, MslType type) {
        return MslExpression::literal(text, type);
    };
    const auto ident = [&](const char* name, MslType type) {
        return MslExpression::identifier(name, type);
    };
    const MslExpr queue = ident("queue", queue_type);
    const MslExpr token = ident("token", ulong_type);
    const MslExpr params = ident("params", byte_pointer);
    const MslExpr stream = ident("stream", ulong_type);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());

    MslFunction helper;
    helper.name = "cm_device_launch";
    helper.return_type = int_type;
    helper.parameters = {
        {.type = queue_type, .name = "queue"},
        {.type = ulong_type, .name = "token"},
        {.type = byte_pointer, .name = "params"},
        {.type = uint_type, .name = "grid_x"},
        {.type = uint_type, .name = "grid_y"},
        {.type = uint_type, .name = "grid_z"},
        {.type = uint_type, .name = "block_x"},
        {.type = uint_type, .name = "block_y"},
        {.type = uint_type, .name = "block_z"},
        {.type = uint_type, .name = "shared"},
        {.type = ulong_type, .name = "stream"},
    };
    const MslExpr index = ident("index", uint_type);
    const MslExpr record = ident("record", queue_type);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "index",
        MslExpression::call(
            "atomic_fetch_add_explicit",
            {MslExpression::cast(
                 atomic_pointer,
                 MslExpression::binary("+", queue, literal("1u", uint_type),
                                       queue_type),
                 true),
             literal("1u", uint_type), relaxed},
            uint_type)));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary(">=", index, literal("1023u", uint_type),
                              MslType::boolean()),
        {MslStatement::return_statement(literal("1", int_type))}));
    helper.statements.push_back(MslStatement::variable(
        queue_type, "record",
        MslExpression::binary(
            "+",
            MslExpression::binary("+", queue, literal("4u", uint_type),
                                  queue_type),
            MslExpression::binary("*", index, literal("16u", uint_type),
                                  uint_type),
            queue_type)));
    const auto store_word = [&](int word, MslExpr value) {
        helper.statements.push_back(MslStatement::assignment(
            MslExpression::subscript(record, literal((std::to_string(word) + "u").c_str(), uint_type), uint_type),
            std::move(value)));
    };
    const auto low = [&](const MslExpr& value) {
        return MslExpression::cast(uint_type, value);
    };
    const auto high = [&](const MslExpr& value, const char* name) {
        return MslExpression::cast(
            uint_type,
            MslExpression::binary(">>", value, literal("32", ulong_type),
                                  ulong_type));
    };
    store_word(0, low(token));
    store_word(1, high(token, "token_high"));
    store_word(2, MslExpression::cast(
                      uint_type,
                      MslExpression::binary(
                          "-", MslExpression::cast(ulong_type, params, true),
                          MslExpression::cast(ulong_type, queue, true),
                          ulong_type)));
    store_word(3, MslExpression::subscript(
                      MslExpression::cast(
                          queue_type,
                          MslExpression::binary("-", params,
                                                literal("8", ulong_type),
                                                byte_pointer),
                          true),
                      literal("0u", uint_type), uint_type));
    store_word(4, ident("grid_x", uint_type));
    store_word(5, ident("grid_y", uint_type));
    store_word(6, ident("grid_z", uint_type));
    store_word(7, ident("block_x", uint_type));
    store_word(8, ident("block_y", uint_type));
    store_word(9, ident("block_z", uint_type));
    store_word(10, ident("shared", uint_type));
    store_word(11, low(stream));
    store_word(12, high(stream, "stream_high"));
    store_word(13, literal("0u", uint_type));
    store_word(14, literal("0u", uint_type));
    store_word(15, literal("0u", uint_type));
    helper.statements.push_back(
        MslStatement::return_statement(literal("0", int_type)));
    return helper;
}

// Record kind 1 is a device cudaMemcpyAsync: destination, source, count,
// kind, stream, kind marker last (word 15). Mirrors the legacy PTX record
// layout consumed by the runtime queue drain.
MslFunction make_device_memcpy_async_helper() {
    const MslType uint_type = MslType::uint();
    const MslType ulong_type = MslType::uint(64);
    const MslType int_type = MslType::sint(32);
    const MslType queue_type =
        MslType::pointer(uint_type, MslAddressSpace::kDevice);
    const MslType byte_pointer =
        MslType::pointer(MslType::uint(8), MslAddressSpace::kDevice);
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice);
    const auto literal = [&](const char* text, MslType type) {
        return MslExpression::literal(text, type);
    };
    const auto ident = [&](const char* name, MslType type) {
        return MslExpression::identifier(name, type);
    };
    const MslExpr queue = ident("queue", queue_type);
    const MslExpr relaxed = MslExpression::identifier(
        "memory_order_relaxed", memory_order_type());

    MslFunction helper;
    helper.name = "cm_device_memcpy_async";
    helper.return_type = int_type;
    helper.parameters = {
        {.type = queue_type, .name = "queue"},
        {.type = byte_pointer, .name = "dst"},
        {.type = byte_pointer, .name = "src"},
        {.type = ulong_type, .name = "count"},
        {.type = int_type, .name = "kind"},
        {.type = ulong_type, .name = "stream"},
    };
    const MslExpr index = ident("index", uint_type);
    const MslExpr record = ident("record", queue_type);
    helper.statements.push_back(MslStatement::variable(
        uint_type, "index",
        MslExpression::call(
            "atomic_fetch_add_explicit",
            {MslExpression::cast(
                 atomic_pointer,
                 MslExpression::binary("+", queue, literal("1u", uint_type),
                                       queue_type),
                 true),
             literal("1u", uint_type), relaxed},
            uint_type)));
    helper.statements.push_back(MslStatement::if_statement(
        MslExpression::binary(">=", index, literal("1023u", uint_type),
                              MslType::boolean()),
        {MslStatement::return_statement(literal("1", int_type))}));
    helper.statements.push_back(MslStatement::variable(
        queue_type, "record",
        MslExpression::binary(
            "+",
            MslExpression::binary("+", queue, literal("4u", uint_type),
                                  queue_type),
            MslExpression::binary("*", index, literal("16u", uint_type),
                                  uint_type),
            queue_type)));
    const auto store_word = [&](int word, MslExpr value) {
        helper.statements.push_back(MslStatement::assignment(
            MslExpression::subscript(
                record, literal((std::to_string(word) + "u").c_str(), uint_type),
                uint_type),
            std::move(value)));
    };
    const auto bits = [&](const char* name, MslType type) {
        return MslExpression::cast(ulong_type, ident(name, type), true);
    };
    const MslExpr dst_bits = bits("dst", byte_pointer);
    const MslExpr src_bits = bits("src", byte_pointer);
    const MslExpr count = ident("count", ulong_type);
    const MslExpr stream = ident("stream", ulong_type);
    const auto low = [&](const MslExpr& value) {
        return MslExpression::cast(uint_type, value);
    };
    const auto high = [&](const MslExpr& value) {
        return MslExpression::cast(
            uint_type,
            MslExpression::binary(">>", value, literal("32", ulong_type),
                                  ulong_type));
    };
    store_word(0, low(dst_bits));
    store_word(1, high(dst_bits));
    store_word(2, low(src_bits));
    store_word(3, high(src_bits));
    store_word(4, low(count));
    store_word(5, high(count));
    store_word(6, MslExpression::cast(uint_type, ident("kind", int_type)));
    store_word(7, low(stream));
    store_word(8, high(stream));
    for (int word = 9; word < 15; ++word)
        store_word(word, literal("0u", uint_type));
    store_word(15, literal("1u", uint_type));
    helper.statements.push_back(
        MslStatement::return_statement(literal("0", int_type)));
    return helper;
}

std::string indirect_dispatcher_name(const std::string& callees) {
    std::uint64_t hash = 1469598103934665603ull;
    for (const char c : callees) {
        hash ^= static_cast<std::uint8_t>(c);
        hash *= 1099511628211ull;
    }
    return "cm_indirect_" + std::to_string(hash & 0x7fffffffffffffffull);
}

// Token dispatch for indirect device calls (vtable entries): the token is
// the candidate's stable name hash, materialized into function tables at
// import time. Unknown tokens (a null or foreign function pointer) fall
// through with a zero result, matching the undefined-behavior contract of
// calling through an invalid CUDA function pointer.
MslFunction make_indirect_dispatcher(const std::string& name,
                                     const std::vector<std::string>& callees,
                                     const std::vector<std::string>& tokens,
                                     const std::vector<MslType>& argument_types,
                                     const std::vector<MslType>& hidden_types,
                                     const std::vector<std::vector<std::size_t>>& candidate_hidden,
                                     const MslType& return_type) {
    const MslType ulong_type = MslType::uint(64);
    MslFunction dispatcher;
    dispatcher.name = name;
    dispatcher.return_type = return_type;
    dispatcher.parameters.push_back({.type = ulong_type, .name = "cm_token"});
    std::vector<MslExpr> arguments;
    for (std::size_t i = 0; i < argument_types.size(); ++i) {
        const std::string argument = "cm_arg" + std::to_string(i);
        dispatcher.parameters.push_back({.type = argument_types[i], .name = argument});
        arguments.push_back(MslExpression::identifier(argument, argument_types[i]));
    }
    std::vector<MslExpr> hidden;
    for (std::size_t i = 0; i < hidden_types.size(); ++i) {
        const std::string argument = "cm_hidden" + std::to_string(i);
        dispatcher.parameters.push_back({.type = hidden_types[i], .name = argument});
        hidden.push_back(MslExpression::identifier(argument, hidden_types[i]));
    }
    const bool has_result = return_type.kind != MslTypeKind::kVoid;
    const MslExpr result = MslExpression::identifier("cm_result", return_type);
    if (has_result) {
        dispatcher.statements.push_back(MslStatement::variable(
            return_type, "cm_result",
            MslExpression::literal("0", return_type)));
    }
    std::vector<MslSwitchCase> cases;
    for (std::size_t i = 0; i < callees.size(); ++i) {
        std::vector<MslExpr> call_arguments = arguments;
        if (i < candidate_hidden.size())
            for (const std::size_t hidden_index : candidate_hidden[i])
                call_arguments.push_back(hidden[hidden_index]);
        MslExpr call = MslExpression::call(callees[i], call_arguments, return_type);
        std::vector<MslStmt> body;
        if (has_result) {
            body.push_back(MslStatement::assignment(result, std::move(call)));
        } else {
            body.push_back(MslStatement::expression(std::move(call)));
        }
        body.push_back(MslStatement::break_statement());
        cases.push_back({
            .value = MslExpression::literal(tokens[i] + "ul", ulong_type),
            .statements = std::move(body),
        });
    }
    dispatcher.statements.push_back(MslStatement::switch_statement(
        MslExpression::identifier("cm_token", ulong_type), std::move(cases)));
    if (has_result)
        dispatcher.statements.push_back(MslStatement::return_statement(result));
    return dispatcher;
}

// __fadd_rn/__fsub_rn/__fmul_rn (PTX add/sub/mul.rn.f32): one IEEE operation
// that Metal's -ffp-contract=fast must not fuse with a neighbour. The body is
// compiled under `#pragma METAL fp contract(off)`, so the AIR instruction has
// no `contract` flag and stays separate after inlining.
bool is_uncontracted_f32_op(const ir::Operation& operation) {
    return (operation.opcode == ir::OpCode::kAdd || operation.opcode == ir::OpCode::kSub ||
            operation.opcode == ir::OpCode::kMul) &&
           operation.attributes.contains("fp_contract") &&
           operation.attributes.at("fp_contract") == "off" &&
           !operation.attributes.contains("fp64_mode") &&
           operation.result_types.size() == 1 &&
           operation.result_types.front().kind == ir::TypeKind::kFloat &&
           operation.result_types.front().bit_width == 32 &&
           operation.result_types.front().is_scalar();
}

std::string uncontracted_f32_helper_name(ir::OpCode opcode) {
    return opcode == ir::OpCode::kAdd ? "cm_fadd_rn"
         : opcode == ir::OpCode::kSub ? "cm_fsub_rn"
                                      : "cm_fmul_rn";
}

MslFunction make_uncontracted_f32_helper(ir::OpCode opcode) {
    const MslType f32 = MslType::floating(32);
    MslFunction helper;
    helper.name = uncontracted_f32_helper_name(opcode);
    helper.return_type = f32;
    helper.parameters = {{.type = f32, .name = "a"}, {.type = f32, .name = "b"}};
    helper.fp_contract_off = true;
    helper.internal_linkage = true;
    helper.statements.push_back(MslStatement::return_statement(MslExpression::binary(
        opcode == ir::OpCode::kAdd ? "+" : opcode == ir::OpCode::kSub ? "-" : "*",
        MslExpression::identifier("a", f32), MslExpression::identifier("b", f32), f32)));
    return helper;
}

// Integer values live in unsigned containers, but an unsuffixed C++ literal
// takes a type that holds its spelling. `v > -2147483648` therefore compares as
// a signed 64-bit long and is always true, where the IR means 0x80000000u, and
// a ushort promotes to int before it meets `-5`. Spell the constants whose
// literal type would change an operator's meaning as their unsigned bits;
// signed operators cast their operands and so see the same value.
std::string unsigned_container_literal(std::string spelling, std::uint32_t bits) {
    if (spelling.empty() || (bits != 8 && bits != 16 && bits != 32 && bits != 64)) return spelling;
    const bool negative = spelling.front() == '-';
    const std::string digits = negative ? spelling.substr(1) : spelling;
    if (digits.empty() || digits.size() > 20 || (digits.size() > 1 && digits.front() == '0') ||
        !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; }))
        return spelling;
    errno = 0;
    const std::uint64_t magnitude = std::strtoull(digits.c_str(), nullptr, 10);
    if (errno != 0) return spelling;
    const std::uint64_t value = negative ? 0 - magnitude : magnitude;
    if (bits < 32) return negative ? std::to_string(value & ((1ull << bits) - 1)) : spelling;
    const std::uint64_t sign = 1ull << (bits - 1);
    // Smaller magnitudes fit int (or long), which converts to the container's
    // type without changing its bits.
    if (magnitude < sign) return spelling;
    return bits == 32 ? std::to_string(static_cast<std::uint32_t>(value)) + "u"
                      : std::to_string(value) + "ul";
}

bool has_guarded_dividend(const ir::Operation& operation) {
    return operation.attributes.contains(std::string(detail::kGuardedDividendAttribute));
}

bool is_signed_operation(const ir::Operation& operation) {
    const auto found = operation.attributes.find("signed");
    return found != operation.attributes.end() && found->second == "true";
}

std::string guarded_division_name(const ir::Operation& operation) {
    return std::string(operation.opcode == ir::OpCode::kDiv ? "cm_div_" : "cm_rem_") +
           (is_signed_operation(operation) ? "i" : "u") +
           std::to_string(operation.operands.front().type.bit_width);
}

// Exact unsigned division without the native operator; see
// metal_compiler_guards.h. The reciprocal estimate never exceeds 2^32 / d, one
// Newton step leaves the quotient at most two short, and both corrections are
// applied. The 64-bit form is only at risk when it narrows to 32 bits.
MslFunction make_exact_division_helper(std::uint32_t bits) {
    const MslType u32 = MslType::uint(32), type = MslType::uint(bits);
    const auto id = [](const char* name, const MslType& of) {
        return MslExpression::identifier(name, of);
    };
    const auto number = [](const char* text, const MslType& of) {
        return MslExpression::literal(text, of);
    };
    const auto bin = [](const char* op, MslExpr left, MslExpr right, const MslType& of) {
        return MslExpression::binary(op, std::move(left), std::move(right), of);
    };
    MslFunction helper;
    helper.name = "cm_udiv" + std::to_string(bits);
    helper.return_type = type;
    helper.parameters = {{.type = type, .name = "n"}, {.type = type, .name = "d"}};
    helper.internal_linkage = true;
    const auto let = [&](const char* name, MslExpr value) {
        helper.statements.push_back(MslStatement::variable(type, name, std::move(value), true));
    };
    const MslExpr n = id("n", type), d = id("d", type);
    if (bits == 64) {
        const MslExpr narrow = bin("==", bin(">>", bin("|", n, d, type), number("32u", u32), type),
                                   number("0ul", type), MslType::boolean());
        helper.statements.push_back(MslStatement::return_statement(MslExpression::conditional(
            narrow,
            MslExpression::cast(type, MslExpression::call("cm_udiv32",
                                                          {MslExpression::cast(u32, n),
                                                           MslExpression::cast(u32, d)}, u32)),
            bin("/", n, d, type), type)));
        return helper;
    }
    // Inlined into a large kernel, this body can crash Apple's back end while it
    // creates the pipeline.
    helper.no_inline = true;
    const MslType f32 = MslType::floating(32);
    const auto mulhi = [&](MslExpr left, MslExpr right) {
        return MslExpression::call("mulhi", {std::move(left), std::move(right)}, u32);
    };
    const MslExpr e = id("e", u32), z = id("z", u32), q = id("q", u32), r = id("r", u32);
    let("e", MslExpression::cast(
                 u32, MslExpression::call("precise::divide",
                                          {number("4294966784.0f", f32),
                                           MslExpression::cast(f32, d)}, f32)));
    let("z", bin("+", e,
                 mulhi(bin("*", bin("-", number("0u", u32), d, u32), e, u32), e), u32));
    let("q", mulhi(n, z));
    let("r", bin("-", n, bin("*", q, d, u32), u32));
    const MslExpr once = bin(">=", r, d, MslType::boolean());
    const MslExpr twice = bin(">=", bin("-", r, d, u32), d, MslType::boolean());
    helper.statements.push_back(MslStatement::return_statement(MslExpression::conditional(
        once,
        MslExpression::conditional(twice, bin("+", q, number("2u", u32), u32),
                                   bin("+", q, number("1u", u32), u32), u32),
        q, u32)));
    return helper;
}

MslFunction make_guarded_division_helper(const ir::Operation& operation) {
    const std::uint32_t bits = operation.operands.front().type.bit_width;
    const bool is_signed = is_signed_operation(operation);
    const bool divide = operation.opcode == ir::OpCode::kDiv;
    const MslType bare = MslType::uint(bits);
    const MslType type = is_signed ? MslType::sint(bits) : bare;
    const auto id = [&](std::string name) {
        return MslExpression::identifier(std::move(name), bare);
    };
    const auto bin = [&](std::string op, MslExpr left, MslExpr right) {
        return MslExpression::binary(std::move(op), std::move(left), std::move(right), bare);
    };
    const MslExpr zero = MslExpression::literal(bits == 64 ? "0ul" : "0u", bare);
    const auto negative = [&](std::string name) {
        return MslExpression::binary("<", MslExpression::identifier(std::move(name), type),
                                     MslExpression::literal("0", type), MslType::boolean());
    };
    MslFunction helper;
    helper.name = guarded_division_name(operation);
    helper.return_type = type;
    helper.parameters = {{.type = type, .name = "a"}, {.type = type, .name = "b"}};
    helper.internal_linkage = true;
    const auto magnitude = [&](std::string name) {
        const MslExpr raw =
            MslExpression::cast(bare, MslExpression::identifier(name, type));
        return is_signed ? MslExpression::conditional(negative(name), bin("-", zero, raw), raw, bare)
                         : raw;
    };
    const auto let = [&](std::string name, MslExpr value) {
        helper.statements.push_back(
            MslStatement::variable(bare, std::move(name), std::move(value), true));
    };
    let("n", magnitude("a"));
    let("d", magnitude("b"));
    let("q", MslExpression::call("cm_udiv" + std::to_string(bits), {id("n"), id("d")}, bare));
    if (!divide) let("r", bin("-", id("n"), bin("*", id("q"), id("d"))));
    MslExpr value = id(divide ? "q" : "r");
    if (is_signed) {
        // A quotient is negative when the signs differ; a remainder takes the
        // sign of the dividend.
        const MslExpr negate =
            divide ? MslExpression::binary("!=", negative("a"), negative("b"), MslType::boolean())
                   : negative("a");
        value = MslExpression::cast(
            type, MslExpression::conditional(negate, bin("-", zero, value), value, bare));
    }
    helper.statements.push_back(MslStatement::return_statement(value));
    return helper;
}

bool has_guarded_bit_count(const ir::Operation& operation) {
    return operation.attributes.contains(std::string(detail::kGuardedBitCountAttribute));
}

std::string guarded_bit_count_name(const ir::Operation& operation) {
    return "cm_" + operation.attributes.at("callee") +
           std::to_string(operation.operands.front().type.bit_width);
}

// Bit counts taken over half-words; see metal_compiler_guards.h. The 64-bit
// forms call the 32-bit ones, so both are emitted.
std::vector<MslFunction> make_guarded_bit_count_helpers(const std::string& builtin) {
    const MslType u32 = MslType::uint(32), u64 = MslType::uint(64);
    const auto x = [](const MslType& type) { return MslExpression::identifier("x", type); };
    const auto number = [&](const char* text) { return MslExpression::literal(text, u32); };
    const auto binary = [](const char* op, MslExpr left, MslExpr right, const MslType& type) {
        return MslExpression::binary(op, std::move(left), std::move(right), type);
    };
    const bool leading = builtin == "clz";
    const auto make = [&](std::uint32_t bits, MslExpr value) {
        MslFunction helper;
        helper.name = "cm_" + builtin + std::to_string(bits);
        helper.return_type = u32;
        helper.parameters = {{.type = MslType::uint(bits), .name = "x"}};
        helper.internal_linkage = true;
        helper.statements.push_back(MslStatement::return_statement(std::move(value)));
        return helper;
    };
    const MslExpr upper_half = binary(">>", x(u32), number("16u"), u32);
    const MslExpr low = MslExpression::cast(u32, x(u64));
    const MslExpr high = MslExpression::cast(u32, binary(">>", x(u64), number("32u"), u64));
    const std::string narrow = "cm_" + builtin + "32";
    const MslExpr low_count = MslExpression::call(narrow, {low}, u32);
    const MslExpr high_count = MslExpression::call(narrow, {high}, u32);
    if (!leading) {
        return {make(32, binary("+",
                                MslExpression::call(
                                    builtin, {binary("&", x(u32), number("65535u"), u32)}, u32),
                                MslExpression::call(builtin, {upper_half}, u32), u32)),
                make(64, binary("+", low_count, high_count, u32))};
    }
    const MslExpr big = binary(">", x(u32), number("65535u"), MslType::boolean());
    return {make(32, binary("-",
                            MslExpression::call(
                                builtin,
                                {MslExpression::conditional(big, upper_half, x(u32), u32)}, u32),
                            MslExpression::conditional(big, number("16u"), number("0u"), u32), u32)),
            make(64, MslExpression::conditional(
                         binary("!=", high, number("0u"), MslType::boolean()), high_count,
                         binary("+", number("32u"), low_count, u32), u32))};
}

enum class CtaReduction { kAny, kAll, kCount };

// One CTA-wide barrier reduction. The leader seeds the threadgroup word with
// the operation's identity (0 for or/popc, 1 for and), every thread folds its
// predicate in between two barriers, and a third barrier keeps the next
// reduction's seed from overwriting a value another thread has yet to read.
MslFunction make_cta_reduction_helper(CtaReduction kind) {
    const bool count = kind == CtaReduction::kCount;
    const auto pointer = MslType::pointer(atomic_uint_type(), MslAddressSpace::kThreadgroup);
    const auto uint3 = MslType::vector(MslType::uint(), 3);
    const auto scratch = MslExpression::identifier("scratch", pointer);
    const auto position = MslExpression::identifier("position", uint3);
    const auto zero = MslExpression::literal("0u", MslType::uint());
    const auto seed = kind == CtaReduction::kAll ? MslExpression::literal("1u", MslType::uint()) : zero;
    const auto order = MslExpression::identifier("memory_order_relaxed", memory_order_type());
    const auto component = [&](const char* name) { return MslExpression::member(position, name, MslType::uint()); };
    const auto leader = MslExpression::binary("==", MslExpression::binary("|",
        MslExpression::binary("|", component("x"), component("y"), MslType::uint()),
        component("z"), MslType::uint()), zero, MslType::boolean());
    const auto barrier = [] { return MslStatement::expression(MslExpression::call(
        "threadgroup_barrier", {MslExpression::literal("mem_flags::mem_threadgroup | mem_flags::mem_device", MslType::uint())}, MslType::void_type())); };
    MslFunction helper;
    helper.name = kind == CtaReduction::kCount ? "cm_cta_count"
                : kind == CtaReduction::kAll   ? "cm_cta_all"
                                               : "cm_cta_any";
    const auto result_type = count ? MslType::uint() : MslType::boolean();
    helper.return_type = result_type;
    helper.internal_linkage = true;
    helper.parameters = {{.type=MslType::boolean(), .name="predicate"},
        {.type=pointer, .name="scratch"}, {.type=uint3, .name="position"}};
    helper.statements.push_back(MslStatement::if_statement(leader, {
        MslStatement::expression(MslExpression::call("atomic_store_explicit", {scratch, seed, order}, MslType::void_type()))}));
    helper.statements.push_back(barrier());
    const char* fold = kind == CtaReduction::kCount ? "atomic_fetch_add_explicit"
                     : kind == CtaReduction::kAll   ? "atomic_fetch_and_explicit"
                                                    : "atomic_fetch_or_explicit";
    helper.statements.push_back(MslStatement::expression(MslExpression::call(fold,
        {scratch, MslExpression::cast(MslType::uint(), MslExpression::identifier("predicate", MslType::boolean())), order}, MslType::uint())));
    helper.statements.push_back(barrier());
    const auto loaded = MslExpression::call("atomic_load_explicit", {scratch, order}, MslType::uint());
    helper.statements.push_back(MslStatement::variable(result_type, "result", count ? loaded :
        MslExpression::binary("!=", loaded, zero, MslType::boolean())));
    // Every thread reads the current generation before any following reduction resets it.
    helper.statements.push_back(barrier());
    helper.statements.push_back(MslStatement::return_statement(MslExpression::identifier("result", result_type)));
    return helper;
}

MslFunction make_grid_sync_helper() {
    const MslType atomic_uint = atomic_uint_type();
    const MslType atomic_pointer =
        MslType::pointer(atomic_uint, MslAddressSpace::kDevice);
    const MslType uint3 = MslType::vector(MslType::uint(), 3);
    const MslType memory_order = memory_order_type();
    const MslExpr barrier =
        MslExpression::identifier("barrier", atomic_pointer);
    const MslExpr thread_position =
        MslExpression::identifier("thread_position", uint3);
    const MslExpr threadgroups =
        MslExpression::identifier("threadgroups", uint3);
    const MslExpr zero = MslExpression::literal("0u", MslType::uint());
    const auto component = [](const MslExpr& value, std::string name) {
        return MslExpression::member(value, std::move(name), MslType::uint());
    };
    const auto order = [&](std::string name) {
        return MslExpression::identifier(std::move(name), memory_order);
    };
    const auto barrier_call = []() {
        return MslStatement::expression(MslExpression::call(
            "threadgroup_barrier",
            {MslExpression::literal("mem_flags::mem_device", MslType::uint())},
            MslType::void_type()));
    };
    const auto device_fence = [&]() {
        const MslType thread_scope = {
            .kind = MslTypeKind::kStruct,
            .struct_name = "thread_scope",
        };
        return MslStatement::expression(MslExpression::call(
            "atomic_thread_fence",
            {MslExpression::literal("mem_flags::mem_device", MslType::uint()),
             order("memory_order_seq_cst"),
             MslExpression::identifier("thread_scope_device", thread_scope)},
            MslType::void_type()));
    };
    const MslExpr count_value =
        MslExpression::subscript(barrier, zero, atomic_uint);
    const MslExpr generation_value = MslExpression::subscript(
        barrier, MslExpression::literal("1u", MslType::uint()), atomic_uint);
    const MslExpr count = MslExpression::unary(
        "&", count_value, atomic_pointer);
    const MslExpr generation = MslExpression::unary(
        "&", generation_value, atomic_pointer);
    const MslExpr thread_or = MslExpression::binary(
        "|", MslExpression::binary(
                 "|", component(thread_position, "x"),
                 component(thread_position, "y"), MslType::uint()),
        component(thread_position, "z"), MslType::uint());
    const MslExpr is_leader = MslExpression::binary(
        "==", thread_or, zero, MslType::boolean());
    const MslExpr observed =
        MslExpression::identifier("observed_generation", MslType::uint());
    const MslExpr arrived =
        MslExpression::identifier("arrived", MslType::uint());
    const MslExpr group_count = MslExpression::binary(
        "*", MslExpression::binary(
                 "*", component(threadgroups, "x"),
                 component(threadgroups, "y"), MslType::uint()),
        component(threadgroups, "z"), MslType::uint());

    std::vector<MslStmt> last_group;
    last_group.push_back(device_fence());
    last_group.push_back(MslStatement::expression(MslExpression::call(
        "atomic_store_explicit", {count, zero, order("memory_order_relaxed")},
        MslType::void_type())));
    // The reset must be visible before the generation flip releases waiters:
    // relaxed atomics to different addresses do not order the two, so a
    // waiter could enter the next sync, increment the stale count, and have
    // the reset wipe its arrival, leaving the count short of the group
    // total forever. The fence pairs with each waiter's post-spin fence.
    last_group.push_back(device_fence());
    last_group.push_back(MslStatement::expression(MslExpression::call(
        "atomic_fetch_add_explicit",
        {generation, MslExpression::literal("1u", MslType::uint()),
         order("memory_order_relaxed")},
        MslType::uint())));

    const MslExpr wait_condition = MslExpression::binary(
        "==",
        MslExpression::call(
            "atomic_load_explicit",
            {generation, order("memory_order_relaxed")}, MslType::uint()),
        observed, MslType::boolean());
    std::vector<MslStmt> leader;
    leader.push_back(device_fence());
    leader.push_back(MslStatement::variable(
        MslType::uint(), "observed_generation",
        MslExpression::call(
            "atomic_load_explicit",
            {generation, order("memory_order_relaxed")}, MslType::uint()),
        true));
    // The generation snapshot must complete before this group's arrival is
    // visible. Relaxed atomics to different addresses may be reordered; if
    // the increment lands first, the last group can flip the generation
    // before this load, the snapshot then already holds the new value and
    // the spin below never ends. The fence pairs with the last group's fence
    // before its generation flip.
    leader.push_back(device_fence());
    leader.push_back(MslStatement::variable(
        MslType::uint(), "arrived",
        MslExpression::binary(
            "+", MslExpression::call(
                     "atomic_fetch_add_explicit",
                     {count, MslExpression::literal("1u", MslType::uint()),
                      order("memory_order_relaxed")},
                     MslType::uint()),
            MslExpression::literal("1u", MslType::uint()), MslType::uint()),
        true));
    // Watchdog: Metal does not promise that every threadgroup of a dispatch
    // is co-resident, so a waiter may spin on a group that never runs. Every
    // kGridSyncFlagCheckInterval polls the leader checks whether another group
    // already gave up, and after kGridSyncSpinBudget polls it gives up itself
    // and raises the flag; the runtime turns the flag into
    // cudaErrorLaunchTimeout instead of hanging in waitUntilCompleted (#175).
    const MslExpr timeout_flag = MslExpression::unary(
        "&",
        MslExpression::subscript(
            barrier,
            MslExpression::literal(
                std::to_string(abi::kGridBarrierTimeoutWord) + "u",
                MslType::uint()),
            atomic_uint),
        atomic_pointer);
    const MslExpr spins = MslExpression::identifier("spins", MslType::uint());
    const MslExpr check_due = MslExpression::binary(
        "==",
        MslExpression::binary(
            "&", spins,
            MslExpression::literal(
                std::to_string(abi::kGridSyncFlagCheckInterval - 1u) + "u",
                MslType::uint()),
            MslType::uint()),
        zero, MslType::boolean());
    const MslExpr flag_set = MslExpression::binary(
        "!=",
        MslExpression::call("atomic_load_explicit",
                            {timeout_flag, order("memory_order_relaxed")},
                            MslType::uint()),
        zero, MslType::boolean());
    const MslExpr budget_spent = MslExpression::binary(
        ">=", spins,
        MslExpression::literal(std::to_string(abi::kGridSyncSpinBudget) + "u",
                               MslType::uint()),
        MslType::boolean());
    std::vector<MslStmt> spin_body;
    spin_body.push_back(MslStatement::assignment(
        spins, MslExpression::binary(
                   "+", spins, MslExpression::literal("1u", MslType::uint()),
                   MslType::uint())));
    spin_body.push_back(MslStatement::if_statement(
        check_due,
        {MslStatement::if_statement(flag_set, {MslStatement::break_statement()}),
         MslStatement::if_statement(
             budget_spent,
             {MslStatement::expression(MslExpression::call(
                  "atomic_store_explicit",
                  {timeout_flag, MslExpression::literal("1u", MslType::uint()),
                   order("memory_order_relaxed")},
                  MslType::void_type())),
              MslStatement::break_statement()})}));
    leader.push_back(MslStatement::if_statement(
        MslExpression::binary("==", arrived, group_count, MslType::boolean()),
        std::move(last_group),
        {MslStatement::variable(MslType::uint(), "spins", zero),
         MslStatement::while_statement(wait_condition, std::move(spin_body)),
         device_fence()}));

    MslFunction helper;
    helper.name = "cm_grid_sync";
    helper.parameters = {
        {.type = atomic_pointer, .name = "barrier"},
        {.type = uint3, .name = "thread_position"},
        {.type = uint3, .name = "threadgroups"},
    };
    helper.statements.push_back(barrier_call());
    helper.statements.push_back(
        MslStatement::if_statement(is_leader, std::move(leader)));
    helper.statements.push_back(barrier_call());
    return helper;
}

// Metal has no 64-bit atomics. A binary64 atomic add takes the same
// address-hashed lock as the 64-bit integer forms and adds with the active FP64
// mode's software add over the raw storage bits.
bool is_lock_backed_f64_add(const ir::Operation& operation) {
    return operation.opcode == ir::OpCode::kMetalAtomic &&
           operation.result_types.size() == 1 &&
           operation.result_types.front() == ir::Type::floating(64) &&
           operation.attributes.contains("atomic_op") &&
           operation.attributes.at("atomic_op") == "add" && !operation.operands.empty();
}

std::string f64_atomic_operation(const ir::Module& module, const ir::Operation& operation) {
    for (const auto* attributes : {&operation.attributes, &module.attributes}) {
        if (const auto mode = attributes->find("fp64_mode"); mode != attributes->end()) {
            return "fadd_" + mode->second;
        }
    }
    return "fadd_fast48";
}

std::string wide_atomic_helper_name(std::string_view operation, bool is_signed,
                                    MslAddressSpace address_space) {
    return "cm_wide_atomic_" + std::string(operation) +
           (is_signed ? "_signed_" : "_") +
           (address_space == MslAddressSpace::kThreadgroup ? "threadgroup" : "device") +
           "_u64";
}

MslFunction make_wide_atomic_u64_helper(std::string operation, bool is_signed,
                                        MslAddressSpace address_space) {
    const MslType u64 = MslType::uint(64);
    const MslType s64 = MslType::sint(64);
    const MslType atomic_uint = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "atomic_uint",
    };
    const MslType memory_order = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "memory_order",
    };
    const MslType thread_scope = {
        .kind = MslTypeKind::kStruct,
        .struct_name = "thread_scope",
    };
    MslType payload_pointer = MslType::pointer(u64, address_space);
    // The lock and fences synchronize groups, but the non-atomic payload
    // also needs device coherence to observe the previous group's writes.
    payload_pointer.device_coherent = address_space == MslAddressSpace::kDevice;
    const MslType lock_bank_pointer =
        MslType::pointer(atomic_uint, MslAddressSpace::kDevice);
    const MslExpr payload = MslExpression::identifier("payload", payload_pointer);
    const MslExpr operand = MslExpression::identifier("operand", u64);
    const MslExpr compare = MslExpression::identifier("compare", u64);
    const MslExpr lock_bank =
        MslExpression::identifier("lock_bank", lock_bank_pointer);
    const MslExpr relaxed =
        MslExpression::identifier("memory_order_relaxed", memory_order);

    const MslExpr address = MslExpression::cast(u64, payload, true);
    const MslExpr word = MslExpression::binary(
        ">>", address, MslExpression::literal("3u", MslType::uint()), u64);
    const MslExpr word32 = MslExpression::cast(MslType::uint(), word);
    const MslExpr mixed = MslExpression::binary(
        "*", word32, MslExpression::literal("2654435769u", MslType::uint()),
        MslType::uint());
    const MslExpr slot = MslExpression::binary(
        ">>", mixed, MslExpression::literal("22u", MslType::uint()),
        MslType::uint());
    const MslExpr lock_value =
        MslExpression::subscript(lock_bank, slot, atomic_uint);
    const MslExpr lock = MslExpression::unary(
        "&", lock_value,
        MslType::pointer(atomic_uint, MslAddressSpace::kDevice));
    const MslExpr got = MslExpression::identifier("got", MslType::uint());
    const MslExpr old = MslExpression::identifier("old", u64);
    const MslExpr result = MslExpression::identifier("result", u64);
    const MslExpr done = MslExpression::identifier("done", MslType::boolean());

    const auto fence = [&]() {
        return MslStatement::expression(MslExpression::call(
            "atomic_thread_fence",
            // The lock lives in device memory, so it only orders accesses
            // the fence names: a threadgroup payload needs mem_threadgroup or
            // the next holder can read a stale value and drop an update.
            {MslExpression::literal(address_space == MslAddressSpace::kThreadgroup
                                        ? "mem_flags::mem_device | mem_flags::mem_threadgroup"
                                        : "mem_flags::mem_device",
                                    MslType::uint()),
             MslExpression::identifier("memory_order_seq_cst", memory_order),
             MslExpression::identifier("thread_scope_device", thread_scope)},
            MslType::void_type()));
    };

    MslExpr updated;
    if (operation.starts_with("fadd_")) {
        const std::string mode = operation.substr(5);
        updated = MslExpression::call(mode == "ieee64"   ? "vf64_add_rne"
                                      : mode == "wide48" ? "vf64_wide_add"
                                                         : "cm_fp64_fast_add",
                                      {old, operand}, u64);
    } else if (operation == "exch" || operation == "xchg") {
        updated = operand;
    } else if (operation == "cas") {
        updated = MslExpression::conditional(
            MslExpression::binary("==", old, compare, MslType::boolean()),
            operand, old, u64);
    } else if (operation == "min" || operation == "max") {
        const MslExpr compared_old =
            is_signed ? MslExpression::bitcast(s64, old) : old;
        const MslExpr compared_operand =
            is_signed ? MslExpression::bitcast(s64, operand) : operand;
        const std::string predicate = operation == "min" ? "<" : ">";
        updated = MslExpression::conditional(
            MslExpression::binary(predicate, compared_old, compared_operand,
                                  MslType::boolean()),
            old, operand, u64);
    } else {
        static const std::unordered_map<std::string, std::string> operators = {
            {"add", "+"}, {"and", "&"}, {"or", "|"}, {"xor", "^"},
        };
        const auto binary = operators.find(operation);
        updated = binary == operators.end()
                      ? old
                      : MslExpression::binary(binary->second, old, operand, u64);
    }

    std::vector<MslStmt> critical;
    critical.push_back(fence());
    critical.push_back(MslStatement::variable(
        u64, "old", MslExpression::unary("*", payload, u64), true));
    critical.push_back(MslStatement::assignment(
        MslExpression::unary("*", payload, u64), updated));
    critical.push_back(fence());
    critical.push_back(MslStatement::expression(MslExpression::call(
        "atomic_exchange_explicit",
        {lock, MslExpression::literal("0u", MslType::uint()), relaxed},
        MslType::uint())));
    critical.push_back(MslStatement::assignment(result, old));
    critical.push_back(MslStatement::assignment(
        done, MslExpression::literal("true", MslType::boolean())));

    std::vector<MslStmt> retry;
    retry.push_back(MslStatement::variable(
        MslType::uint(), "got",
        MslExpression::call(
            "atomic_exchange_explicit",
            {lock, MslExpression::literal("1u", MslType::uint()), relaxed},
            MslType::uint()),
        true));
    retry.push_back(MslStatement::if_statement(
        MslExpression::binary(
            "==", got, MslExpression::literal("0u", MslType::uint()),
            MslType::boolean()),
        std::move(critical)));

    MslFunction helper;
    helper.name = wide_atomic_helper_name(operation, is_signed, address_space);
    helper.return_type = u64;
    helper.parameters = {
        {.type = payload_pointer, .name = "payload"},
        {.type = u64, .name = "operand"},
        {.type = u64, .name = "compare"},
        {.type = lock_bank_pointer, .name = "lock_bank"},
    };
    helper.statements.push_back(MslStatement::variable(
        u64, "result", MslExpression::literal("0ul", u64)));
    helper.statements.push_back(MslStatement::variable(
        MslType::boolean(), "done",
        MslExpression::literal("false", MslType::boolean())));
    helper.statements.push_back(MslStatement::while_statement(
        MslExpression::unary("!", done, MslType::boolean()), std::move(retry)));
    helper.statements.push_back(MslStatement::return_statement(result));
    return helper;
}

bool is_native_vector_aggregate(const ir::Type& type) {
    if (type.kind != ir::TypeKind::kAggregate ||
        (type.elements.size() != 2 && type.elements.size() != 4) ||
        type.name.empty()) {
        return false;
    }
    if (!std::all_of(type.elements.begin(), type.elements.end(),
                     [&](const ir::Type& element) {
                         return element == type.elements.front();
                     })) {
        return false;
    }
    const std::string_view name = type.name;
    return name.ends_with("float2") || name.ends_with("float4") ||
           name.ends_with("double2") || name.ends_with("double4") ||
           name.ends_with("uint2") || name.ends_with("uint4") ||
           name.ends_with("int2") || name.ends_with("int4") ||
           name.ends_with("uchar2") || name.ends_with("uchar4") ||
           name.ends_with("ushort2") || name.ends_with("ushort4") ||
           name.ends_with("ulong2") || name.ends_with("ulong4") ||
           name.ends_with("ulonglong2") || name.ends_with("longlong2");
}

std::string aggregate_type_name(const ir::Type& type) {
    if (!type.name.empty() && sanitize_identifier(type.name) == type.name)
        return type.name;
    std::uint64_t hash = 1469598103934665603ull;
    for (const unsigned char byte : type.str()) {
        hash ^= byte;
        hash *= 1099511628211ull;
    }
    std::ostringstream name;
    name << "CuMetalAggregate_" << std::hex << hash;
    return name.str();
}

MslType lower_type(const ir::Type& type) {
    switch (type.kind) {
        case ir::TypeKind::kVoid:
            return MslType::void_type();
        case ir::TypeKind::kPredicate:
            return MslType::boolean();
        case ir::TypeKind::kInteger:
            return type.bit_width == 1 ? MslType::boolean() : MslType::uint(type.bit_width);
        case ir::TypeKind::kFloat:
            // Metal has no double ALU/type. FP64 stays as raw IEEE binary64
            // storage and is passed to linkable software arithmetic helpers.
            return type.bit_width == 64 ? MslType::uint(64)
                                        : MslType::floating(type.bit_width);
        case ir::TypeKind::kVector:
            return MslType::vector(
                type.elements.empty() ? MslType::uint() : lower_type(type.elements.front()),
                type.lanes);
        case ir::TypeKind::kPointer:
            return MslType::pointer(
                type.elements.empty() ? MslType::uint(8) : lower_type(type.elements.front()),
                lower_address_space(type.address_space));
        case ir::TypeKind::kAggregate: {
            if (is_native_vector_aggregate(type)) {
                return MslType::vector(lower_type(type.elements.front()),
                                       static_cast<std::uint32_t>(type.elements.size()));
            }
            MslType result;
            result.kind = MslTypeKind::kStruct;
            result.struct_name = aggregate_type_name(type);
            return result;
        }
    }
    return MslType::void_type();
}

std::string value_name(ir::ValueId value) {
    return "v" + std::to_string(value);
}

std::string dimension_member(const ir::Operation& operation) {
    const auto dimension = operation.attributes.find("dimension");
    return dimension == operation.attributes.end() ? "x" : dimension->second;
}

std::string binary_spelling(ir::OpCode opcode) {
    switch (opcode) {
        case ir::OpCode::kAdd:
        case ir::OpCode::kPointerOffset: return "+";
        case ir::OpCode::kSub: return "-";
        case ir::OpCode::kMul: return "*";
        case ir::OpCode::kDiv: return "/";
        case ir::OpCode::kRemainder: return "%";
        case ir::OpCode::kBitAnd: return "&";
        case ir::OpCode::kBitOr: return "|";
        case ir::OpCode::kBitXor: return "^";
        case ir::OpCode::kShiftLeft: return "<<";
        case ir::OpCode::kShiftRight: return ">>";
        default: return "";
    }
}

std::string compare_spelling(const ir::Operation& operation) {
    const auto predicate = operation.attributes.find("predicate");
    const std::string value = predicate == operation.attributes.end() ? "eq" : predicate->second;
    if (value == "eq" || value == "equ") return "==";
    if (value == "ne" || value == "neu") return "!=";
    if (value == "lt" || value == "lo" || value == "ltu" || value == "slt") return "<";
    if (value == "le" || value == "ls" || value == "leu" || value == "sle") return "<=";
    if (value == "gt" || value == "hi" || value == "gtu" || value == "sgt") return ">";
    if (value == "ge" || value == "hs" || value == "geu" || value == "sge") return ">=";
    return "==";
}

bool is_terminal_return_block(const ir::BasicBlock& block) {
    return block.operations.size() == 1 &&
           block.operations.front().opcode == ir::OpCode::kReturn;
}

bool is_inlineable_terminal_return_block(const ir::BasicBlock& block) {
    return block.arguments.empty() && is_terminal_return_block(block);
}

struct AddressSpaceResolution {
    bool ok = false;
    std::string error;
};

class AddressSpaceConstraints {
public:
    std::size_t add_node() {
        const std::size_t node = parents_.size();
        parents_.push_back(node);
        ranks_.push_back(0);
        spaces_.push_back(0);
        polymorphic_.push_back(false);
        return node;
    }

    void flow(std::size_t source, std::size_t target) {
        flows_.push_back({source, target});
    }

    bool solve() {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& [source, target] : flows_) {
                const std::uint8_t incoming = spaces_[source];
                if (incoming == 0) continue;
                const std::uint8_t combined = spaces_[target] | incoming;
                if (!polymorphic_[target] && spaces_[target] != 0 &&
                    combined != spaces_[target]) {
                    conflict_ = target;
                    return false;
                }
                if (combined != spaces_[target]) {
                    spaces_[target] = combined;
                    changed = true;
                }
            }
        }
        return true;
    }

    // The node whose spaces disagreed when solve() last failed.
    std::size_t conflict() const { return conflict_; }

    std::size_t find(std::size_t node) {
        if (parents_[node] != node) parents_[node] = find(parents_[node]);
        return parents_[node];
    }

    bool unite(std::size_t left, std::size_t right) {
        left = find(left);
        right = find(right);
        if (left == right) return true;
        if (spaces_[left] != 0 && spaces_[right] != 0 &&
            spaces_[left] != spaces_[right] &&
            !polymorphic_[left] && !polymorphic_[right]) {
            return false;
        }
        if (ranks_[left] < ranks_[right]) std::swap(left, right);
        parents_[right] = left;
        if (ranks_[left] == ranks_[right]) ++ranks_[left];
        spaces_[left] |= spaces_[right];
        polymorphic_[left] = polymorphic_[left] || polymorphic_[right];
        return true;
    }

    bool seed(std::size_t node, ir::AddressSpace space) {
        node = find(node);
        if (space == ir::AddressSpace::kNone) return true;
        const std::uint8_t bit =
            static_cast<std::uint8_t>(1u << static_cast<unsigned>(space));
        if (spaces_[node] != 0 && (spaces_[node] & bit) == 0 &&
            !polymorphic_[node]) {
            return false;
        }
        spaces_[node] |= bit;
        return true;
    }

    void mark_polymorphic(std::size_t node) {
        polymorphic_[find(node)] = true;
    }

    std::uint8_t mask(std::size_t node) {
        return spaces_[find(node)];
    }

    std::size_t size() const { return parents_.size(); }

    const std::vector<std::pair<std::size_t, std::size_t>>& flows() const { return flows_; }

    std::optional<ir::AddressSpace> space(std::size_t node) {
        const std::uint8_t value = mask(node);
        if (value == 0 || (value & (value - 1)) != 0) return std::nullopt;
        for (unsigned bit = 1; bit <= static_cast<unsigned>(ir::AddressSpace::kPrivate);
             ++bit) {
            if (value == (1u << bit)) return static_cast<ir::AddressSpace>(bit);
        }
        return std::nullopt;
    }

private:
    std::vector<std::size_t> parents_;
    std::vector<std::uint8_t> ranks_;
    std::vector<std::uint8_t> spaces_;
    std::vector<bool> polymorphic_;
    std::size_t conflict_ = 0;
    std::vector<std::pair<std::size_t, std::size_t>> flows_;
};

// Address-space flow is not alias identity. In particular, a helper argument
// can receive two different private records without making those records the
// same object. Resolve private field reads against actual call arguments and
// reaching stores before allowing the generic-pointer default to apply.
class PrivateRecordFieldProof {
public:
    struct Location {
        std::size_t function, block, operation;
    };
    struct Address {
        ir::ValueId root;
        std::int64_t offset;
        bool operator==(const Address&) const = default;
    };
    using StorageMask = std::function<std::uint8_t(const ir::Operand&)>;
    using Bind = std::function<bool(ir::ValueId, const ir::Operand&)>;
    using BindKernelAddress = std::function<bool(ir::ValueId)>;

    PrivateRecordFieldProof(const ir::Module& module, StorageMask storage, Bind bind,
                            BindKernelAddress bind_kernel_address)
        : module_(module), storage_(std::move(storage)), bind_(std::move(bind)),
          bind_kernel_address_(std::move(bind_kernel_address)),
          predecessors_(module.functions.size()), callers_(module.functions.size()) {
        std::unordered_map<std::string, std::size_t> names;
        for (std::size_t f = 0; f < module.functions.size(); ++f) names[module.functions[f].name] = f;
        for (std::size_t f = 0; f < module.functions.size(); ++f) {
            const auto& function = module.functions[f];
            for (std::size_t a = 0; a < function.arguments.size(); ++a)
                arguments_[function.arguments[a].value] = {f, a};
            std::unordered_map<ir::BlockId, std::size_t> blocks;
            predecessors_[f].resize(function.blocks.size());
            for (std::size_t b = 0; b < function.blocks.size(); ++b) blocks[function.blocks[b].id] = b;
            for (std::size_t b = 0; b < function.blocks.size(); ++b) {
                const auto& block = function.blocks[b];
                for (std::size_t a = 0; a < block.arguments.size(); ++a)
                    joins_[block.arguments[a].value] = {f, b, a};
                for (std::size_t i = 0; i < block.operations.size(); ++i) {
                    const auto& operation = block.operations[i];
                    for (const auto value : operation.results) definitions_[value] = {f, b, i};
                    if (operation.opcode == ir::OpCode::kAlloca)
                        for (const auto value : operation.results) allocations_.insert(value);
                    if (operation.opcode == ir::OpCode::kCall) {
                        const auto name = operation.attributes.find("callee");
                        if (name != operation.attributes.end() && names.contains(name->second)) {
                            const auto callee = names.at(name->second);
                            callees_[&operation] = callee;
                            callers_[callee].push_back({f, b, i});
                        }
                    }
                    for (const auto& successor : operation.successors)
                        if (blocks.contains(successor.block))
                            predecessors_[f][blocks.at(successor.block)].push_back(b);
                }
            }
        }
    }

    std::optional<std::string> run(std::unordered_set<ir::ValueId>& handled) {
        constexpr auto private_bit = std::uint8_t(1u << unsigned(ir::AddressSpace::kPrivate));
        for (std::size_t f = 0; f < module_.functions.size(); ++f) {
            const auto& function = module_.functions[f];
            for (std::size_t b = 0; b < function.blocks.size(); ++b) {
                const auto& block = function.blocks[b];
                for (std::size_t i = 0; i < block.operations.size(); ++i) {
                    const auto& load = block.operations[i];
                    if (load.opcode != ir::OpCode::kLoad || load.results.size() != 1 ||
                        load.result_types.size() != 1 || !load.result_types.front().is_pointer() ||
                        load.operands.empty()) continue;
                    // PTX records carry raw fields. NVVM's typed aggregate and
                    // host-populated descriptor contracts use the layout path
                    // below and are not inferred from these raw-memory proofs.
                    if (!load.attributes.contains("ptx_opcode")) continue;
                    const auto mask = storage_(load.operands.front());
                    if (!(mask & private_bit)) continue;
                    const auto address = address_of(load.operands.front());
                    // Importer-owned local proofs already validate loads from
                    // this function's own allocations. This boundary handles
                    // fields reached through a helper parameter.
                    // Dynamic table indices can have one allocation without
                    // one constant offset; their finite cell/range proof also
                    // belongs to the importer, not this helper-field proof.
                    if (mask == private_bit && allocation_root_of(load.operands.front())) continue;
                    if (mask != private_bit || !address || !arguments_.contains(address->root))
                        return diagnostic(load, "unresolved private record address");
                    if (!prove({f, b, i}, *address, load.results.front())) {
                        failed_function = f;
                        return diagnostic(load, error_);
                    }
                    handled.insert(load.results.front());
                }
            }
        }
        return std::nullopt;
    }

    std::optional<std::size_t> failed_function;

    std::vector<detail::RecordContext> zero_contexts(std::size_t f) {
        std::vector<detail::RecordContext> contexts;
        const auto& function = module_.functions[f];
        if (function.is_kernel || callers_[f].empty() || callers_[f].size() > 128) return contexts;
        struct Candidate { Location location; Address address; ir::ValueId result; };
        std::vector<Candidate> candidates;
        for (std::size_t b = 0; b < function.blocks.size(); ++b) {
            for (std::size_t i = 0; i < function.blocks[b].operations.size(); ++i) {
                if (!charge()) return {};
                const auto& load = function.blocks[b].operations[i];
                if (load.opcode != ir::OpCode::kLoad || load.results.size() != 1 ||
                    load.result_types != std::vector{ir::Type::integer(64)} || load.operands.size() != 1 ||
                    load.attributes.contains("guard_operand") || load.memory_ordering != ir::MemoryOrdering::kNone)
                    continue;
                const auto ptx = load.attributes.find("ptx_opcode");
                if (ptx == load.attributes.end() || ptx->second.find("volatile") != std::string::npos ||
                    ptx->second.find("acquire") != std::string::npos) continue;
                const auto address = address_of(load.operands[0]);
                if (!address || !arguments_.contains(address->root) || arguments_.at(address->root).first != f) continue;
                candidates.push_back({{f, b, i}, *address, load.results[0]});
                if (candidates.size() > 128) return {};
            }
        }
        for (const auto caller : callers_[f]) {
            detail::RecordContext context{caller.function, caller.block, caller.operation, f, {}};
            const auto& call = operation_at(caller);
            if (call.attributes.contains("guard_operand")) continue;
            for (const auto& candidate : candidates) {
                const auto argument = arguments_.at(candidate.address.root).second;
                if (argument >= call.operands.size()) continue;
                const auto actual = address_of(call.operands[argument]);
                if (!actual || !allocations_.contains(actual->root)) continue;
                const __int128 offset = static_cast<__int128>(actual->offset) + candidate.address.offset;
                const auto& allocation = operation_at(definitions_.at(actual->root));
                if (!allocation.attributes.contains("byte_size")) continue;
                std::uint64_t size = 0;
                try { size = std::stoull(allocation.attributes.at("byte_size")); } catch (...) { continue; }
                if (offset < 0 || offset > INT64_MAX || offset + 8 > size) continue;
                // Reject nonzero/unknown caller fields before scanning a large
                // helper prefix. Then validate that complete prefix as well.
                if (!prove(caller, {actual->root, std::int64_t(offset)}, 0, {}, true)) continue;
                if (prove(candidate.location, candidate.address, 0, caller, true))
                    context.zero_loads.push_back(candidate.result);
            }
            if (!context.zero_loads.empty()) contexts.push_back(std::move(context));
        }
        return work_ > 262144 ? std::vector<detail::RecordContext>{} : contexts;
    }

private:
    const ir::Module& module_;
    StorageMask storage_;
    Bind bind_;
    BindKernelAddress bind_kernel_address_;
    std::unordered_map<ir::ValueId, Location> definitions_, joins_;
    std::unordered_map<ir::ValueId, std::pair<std::size_t, std::size_t>> arguments_;
    std::unordered_set<ir::ValueId> allocations_, active_addresses_;
    std::unordered_map<ir::ValueId, std::optional<Address>> addresses_;
    std::unordered_map<ir::ValueId, std::optional<ir::ValueId>> allocation_roots_;
    std::unordered_map<ir::ValueId, std::optional<ir::ValueId>> kernel_address_roots_;
    std::unordered_set<ir::ValueId> active_kernel_addresses_;
    std::unordered_map<ir::ValueId, bool> scalar_offsets_;
    std::unordered_set<ir::ValueId> active_scalar_offsets_;
    std::unordered_map<const ir::Operation*, std::size_t> callees_;
    std::vector<std::vector<std::vector<std::size_t>>> predecessors_;
    std::vector<std::vector<Location>> callers_;
    std::unordered_map<std::size_t, ir::detail::CallEffectSummary> call_effects_;
    std::optional<ir::detail::CallEffectLimits> call_effect_limits_;
    std::size_t work_ = 0;
    std::string error_;

    bool charge() {
        if (++work_ <= 262144) return true;
        error_ = "proof budget exhausted";
        return false;
    }
    const ir::Operation& operation_at(Location at) const {
        return module_.functions[at.function].blocks[at.block].operations[at.operation];
    }
    static std::string diagnostic(const ir::Operation& load, const std::string& reason) {
        return "private helper pointer field proof at " + load.location.str() + ": " + reason;
    }
    bool scalar_offset(const ir::Operand& operand, unsigned depth = 0) {
        if (!charge() || depth > 32) return false;
        const bool integer = operand.type.kind == ir::TypeKind::kInteger &&
            operand.type.bit_width > 0 && operand.type.bit_width <= 64;
        if (!integer && operand.type.kind != ir::TypeKind::kPredicate) return false;
        if (operand.kind == ir::OperandKind::kImmediate) {
            try {
                std::size_t used = 0;
                (void)std::stoull(operand.text, &used, 0);
                return used == operand.text.size();
            } catch (...) { return false; }
        }
        if (operand.kind != ir::OperandKind::kValue) return false;
        const auto value = operand.value;
        if (scalar_offsets_.contains(value)) return scalar_offsets_.at(value);
        if (!active_scalar_offsets_.insert(value).second) return false;
        bool scalar = false;
        if (const auto argument = arguments_.find(value); argument != arguments_.end()) {
            // Unannotated 64-bit arguments may transport addresses. Neither
            // they nor transformations of their bits prove an integer offset.
            scalar = module_.functions[argument->second.first].is_kernel &&
                integer && operand.type.bit_width <= 32;
        } else if (const auto definition = definitions_.find(value); definition != definitions_.end()) {
            const auto& operation = operation_at(definition->second);
            if (!operation.attributes.contains("guard_operand") && operation.result_types.size() == 1 &&
                operation.result_types.front() == operand.type) {
                switch (operation.opcode) {
                    case ir::OpCode::kThreadId:
                    case ir::OpCode::kThreadgroupId:
                    case ir::OpCode::kThreadgroupSize:
                    case ir::OpCode::kGridSize:
                    case ir::OpCode::kLaneId:
                        scalar = operation.operands.empty();
                        break;
                    case ir::OpCode::kConstant:
                    case ir::OpCode::kParameter:
                    case ir::OpCode::kConvert:
                    case ir::OpCode::kAdd:
                    case ir::OpCode::kSub:
                    case ir::OpCode::kMul:
                    case ir::OpCode::kDiv:
                    case ir::OpCode::kRemainder:
                    case ir::OpCode::kBitAnd:
                    case ir::OpCode::kBitOr:
                    case ir::OpCode::kBitXor:
                    case ir::OpCode::kShiftLeft:
                    case ir::OpCode::kShiftRight:
                    case ir::OpCode::kCompare:
                    case ir::OpCode::kSelect:
                        scalar = !operation.operands.empty() &&
                            std::all_of(operation.operands.begin(), operation.operands.end(),
                                [&](const auto& source) { return scalar_offset(source, depth + 1); });
                        break;
                    default: break;
                }
            }
        }
        // Loads, calls, joins, cycles and unknown expressions remain unknown;
        // a failed address proof is never itself evidence of a scalar offset.
        active_scalar_offsets_.erase(value);
        scalar_offsets_[value] = scalar;
        return scalar;
    }
    std::optional<ir::ValueId> kernel_address_root(const ir::Operand& operand, unsigned depth = 0) {
        if (!charge() || depth > 32 || operand.kind != ir::OperandKind::kValue ||
            operand.type != ir::Type::integer(64)) return std::nullopt;
        const auto value = operand.value;
        if (kernel_address_roots_.contains(value)) return kernel_address_roots_.at(value);
        if (!active_kernel_addresses_.insert(value).second) return std::nullopt;
        std::optional<ir::ValueId> root;
        if (const auto argument = arguments_.find(value); argument != arguments_.end()) {
            if (module_.functions[argument->second.first].is_kernel) root = value;
        } else if (const auto definition = definitions_.find(value); definition != definitions_.end()) {
            const auto& operation = operation_at(definition->second);
            const auto opcode = operation.attributes.find("ptx_opcode");
            if (!operation.attributes.contains("guard_operand") && operation.result_types.size() == 1 &&
                operation.result_types.front() == ir::Type::integer(64) && opcode != operation.attributes.end()) {
                const auto& spelling = opcode->second;
                const bool copy = operation.opcode == ir::OpCode::kConvert &&
                    (spelling == "mov.b64" || spelling == "mov.u64" || spelling == "mov.s64");
                const bool parameter = operation.opcode == ir::OpCode::kParameter &&
                    (spelling == "ld.param.b64" || spelling == "ld.param.u64" || spelling == "ld.param.s64");
                if ((copy || parameter) && operation.operands.size() == 1) {
                    root = kernel_address_root(operation.operands.front(), depth + 1);
                } else if (operation.operands.size() == 2 &&
                           operation.operands[0].type == ir::Type::integer(64) &&
                           operation.operands[1].type == ir::Type::integer(64)) {
                    const bool add = operation.opcode == ir::OpCode::kAdd &&
                        (spelling == "add.u64" || spelling == "add.s64");
                    const bool sub = operation.opcode == ir::OpCode::kSub &&
                        (spelling == "sub.u64" || spelling == "sub.s64");
                    if (add || sub) {
                        const auto left = kernel_address_root(operation.operands[0], depth + 1);
                        const auto right = kernel_address_root(operation.operands[1], depth + 1);
                        if (left && scalar_offset(operation.operands[1])) root = left;
                        else if (add && right && scalar_offset(operation.operands[0])) root = right;
                    }
                }
            }
        }
        active_kernel_addresses_.erase(value);
        kernel_address_roots_[value] = root;
        return root;
    }
    std::optional<std::int64_t> literal(const ir::Operand& operand, unsigned depth = 0) {
        if (!charge() || depth > 16) return std::nullopt;
        if (operand.kind == ir::OperandKind::kImmediate && operand.type == ir::Type::integer(64)) {
            try {
                std::size_t used = 0;
                const auto value = std::stoll(operand.text, &used, 0);
                if (used == operand.text.size()) return value;
            } catch (...) {}
        } else if (operand.kind == ir::OperandKind::kValue && definitions_.contains(operand.value)) {
            const auto& operation = operation_at(definitions_.at(operand.value));
            if (operation.operands.size() == 1 && operation.result_types.size() == 1 &&
                !operation.attributes.contains("guard_operand")) {
                const auto& source = operation.operands.front();
                const auto opcode = operation.attributes.find("ptx_opcode");
                const bool scalar_copy = operation.opcode == ir::OpCode::kConvert &&
                    source.type == ir::Type::integer(64) && source.type == operation.result_types.front() &&
                    opcode != operation.attributes.end() &&
                    (opcode->second == "mov.b64" || opcode->second == "mov.u64" || opcode->second == "mov.s64");
                // A conversion is not a copy: narrowing, sign extension and
                // saturation can all change the offset. Leave those values
                // unknown until their complete integer semantics are evaluated.
                const bool constant = operation.opcode == ir::OpCode::kConstant &&
                    source.type == ir::Type::integer(64) && source.type == operation.result_types.front();
                if (constant || scalar_copy)
                    return literal(source, depth + 1);
            }
        }
        return std::nullopt;
    }
    std::optional<Address> address_of(const ir::Operand& operand) {
        if (!charge() || operand.kind != ir::OperandKind::kValue || !operand.type.is_pointer())
            return std::nullopt;
        const auto value = operand.value;
        if (addresses_.contains(value)) return addresses_.at(value);
        if (!active_addresses_.insert(value).second) return std::nullopt;
        std::optional<Address> result;
        if (arguments_.contains(value) || allocations_.contains(value)) {
            result = Address{value, 0};
        } else if (definitions_.contains(value)) {
            const auto& operation = operation_at(definitions_.at(value));
            if (!operation.attributes.contains("guard_operand") && !operation.operands.empty()) {
                if (operation.opcode == ir::OpCode::kConvert || operation.opcode == ir::OpCode::kAddressSpaceCast ||
                    operation.opcode == ir::OpCode::kParameter) {
                    result = address_of(operation.operands.front());
                } else if (operation.opcode == ir::OpCode::kPointerOffset && operation.operands.size() == 2) {
                    const auto base = address_of(operation.operands.front());
                    const auto offset = literal(operation.operands[1]);
                    const auto* pointee = operation.operands.front().type.pointee();
                    const bool bytes = (operation.attributes.contains("offset_unit") &&
                        operation.attributes.at("offset_unit") == "bytes") ||
                        (pointee && pointee->kind == ir::TypeKind::kInteger && pointee->bit_width == 8);
                    if (base && offset && bytes) {
                        const bool subtract = operation.attributes.contains("offset_direction") &&
                            operation.attributes.at("offset_direction") == "subtract";
                        const __int128 sum = static_cast<__int128>(base->offset) +
                            (subtract ? -static_cast<__int128>(*offset) : *offset);
                        if (sum >= INT64_MIN && sum <= INT64_MAX) result = Address{base->root, std::int64_t(sum)};
                    }
                } else if (operation.opcode == ir::OpCode::kSelect && operation.operands.size() == 3) {
                    const auto left = address_of(operation.operands[1]);
                    const auto right = address_of(operation.operands[2]);
                    if (left && right && *left == *right) result = left;
                }
            }
        } else if (joins_.contains(value)) {
            const auto join = joins_.at(value);
            bool agrees = !predecessors_[join.function][join.block].empty();
            const auto& function = module_.functions[join.function];
            for (const auto predecessor : predecessors_[join.function][join.block]) {
                for (const auto& edge : function.blocks[predecessor].operations.back().successors) {
                    if (edge.block != function.blocks[join.block].id || join.operation >= edge.arguments.size()) continue;
                    const auto incoming = address_of(ir::Operand::value_ref(edge.arguments[join.operation], operand.type));
                    if (!incoming || (result && *result != *incoming)) agrees = false;
                    else result = incoming;
                }
            }
            if (!agrees) result.reset();
        }
        active_addresses_.erase(value);
        addresses_[value] = result;
        return result;
    }
    std::optional<ir::ValueId> allocation_root_of(const ir::Operand& operand) {
        if (!charge() || operand.kind != ir::OperandKind::kValue || !operand.type.is_pointer())
            return std::nullopt;
        if (allocation_roots_.contains(operand.value)) return allocation_roots_.at(operand.value);
        auto& cached = allocation_roots_[operand.value];
        std::vector<ir::ValueId> pending{operand.value};
        std::unordered_set<ir::ValueId> visited;
        std::unordered_map<ir::ValueId, std::vector<ir::ValueId>> reverse;
        std::optional<ir::ValueId> root;
        while (!pending.empty()) {
            if (!charge()) return std::nullopt;
            const auto value = pending.back();
            pending.pop_back();
            if (!visited.insert(value).second) continue;
            if (allocations_.contains(value)) {
                if (root && *root != value) return std::nullopt;
                root = value;
                continue;
            }
            std::vector<ir::ValueId> inputs;
            if (definitions_.contains(value)) {
                const auto& operation = operation_at(definitions_.at(value));
                if (operation.attributes.contains("guard_operand")) return std::nullopt;
                const bool preserving = operation.opcode == ir::OpCode::kConvert ||
                    operation.opcode == ir::OpCode::kAddressSpaceCast || operation.opcode == ir::OpCode::kParameter ||
                    operation.opcode == ir::OpCode::kPointerOffset;
                const auto add_input = [&](const ir::Operand& source) {
                    if (source.kind != ir::OperandKind::kValue || !source.type.is_pointer()) return false;
                    inputs.push_back(source.value);
                    return true;
                };
                if (preserving && !operation.operands.empty()) {
                    if (!add_input(operation.operands.front())) return std::nullopt;
                } else if (operation.opcode == ir::OpCode::kSelect && operation.operands.size() == 3) {
                    if (!add_input(operation.operands[1]) || !add_input(operation.operands[2])) return std::nullopt;
                } else {
                    return std::nullopt;
                }
            } else if (joins_.contains(value)) {
                const auto join = joins_.at(value);
                const auto& function = module_.functions[join.function];
                for (const auto predecessor : predecessors_[join.function][join.block]) {
                    for (const auto& edge : function.blocks[predecessor].operations.back().successors) {
                        if (edge.block != function.blocks[join.block].id) continue;
                        if (join.operation >= edge.arguments.size()) return std::nullopt;
                        inputs.push_back(edge.arguments[join.operation]);
                    }
                }
            } else {
                // Incoming parameters, integer round-trips and loaded pointers
                // cannot establish ownership by this function's allocation.
                return std::nullopt;
            }
            if (inputs.empty()) return std::nullopt;
            for (const auto input : inputs) {
                if (!charge()) return std::nullopt;
                reverse[input].push_back(value);
                pending.push_back(input);
            }
        }
        if (!root) return std::nullopt;
        // A loop-carried pointer is owned only if every node reaches the same
        // allocation seed. An independent uninitialized cycle is not evidence.
        std::unordered_set<ir::ValueId> reaches_root;
        pending = {*root};
        while (!pending.empty()) {
            if (!charge()) return std::nullopt;
            const auto value = pending.back();
            pending.pop_back();
            if (!reaches_root.insert(value).second) continue;
            if (reverse.contains(value))
                for (const auto user : reverse.at(value)) pending.push_back(user);
        }
        if (reaches_root.size() == visited.size()) cached = root;
        return cached;
    }
    // The effect summary indexes every function it reaches before proving
    // anything, so its fixed default budget refuses large generated modules
    // (generativeqc's one-electron integrals inline thousands of operations
    // per helper) without having attempted a proof. Scale it linearly with
    // the module; the default stays the floor.
    ir::detail::CallEffectLimits call_effect_limits() {
        if (!call_effect_limits_) {
            std::size_t operations = 0;
            for (const auto& function : module_.functions) {
                operations += function.arguments.size() + 1;
                for (const auto& block : function.blocks)
                    operations += block.arguments.size() + block.operations.size() + 1;
            }
            ir::detail::CallEffectLimits limits;
            limits.work = std::max(limits.work, 16 * operations);
            call_effect_limits_ = limits;
        }
        return *call_effect_limits_;
    }
    // `f` is the function containing `call`.
    bool call_preserves_field(std::size_t f, const ir::Operation& call, ir::ValueId root,
                              std::int64_t offset) {
        if (ir::detail::is_read_only_scalar_builtin(call)) return true;
        if (!callees_.contains(&call)) return false;
        const auto callee = callees_.at(&call);
        if (!call_effects_.contains(callee))
            call_effects_.emplace(callee, ir::detail::summarize_call_effects(
                module_, module_.functions[callee].name, call_effect_limits()));
        const auto& summary = call_effects_.at(callee);
        if (!summary.complete) return false;
        constexpr auto private_bit = std::uint8_t(1u << unsigned(ir::AddressSpace::kPrivate));
        for (const auto& effect : summary.writes) {
            if (!charge() || effect.argument >= call.operands.size() || !effect.bytes) return false;
            const auto& actual = call.operands[effect.argument];
            const auto mask = storage_(actual);
            if (mask != 0 && !(mask & private_bit)) continue;
            const auto address = address_of(actual);
            if (!address) {
                const auto allocation = allocation_root_of(actual);
                if (allocation && *allocation != root) continue;
                return false;
            }
            const __int128 start = static_cast<__int128>(address->offset) + effect.offset;
            if (address->root != root) {
                if (allocations_.contains(address->root) || allocations_.contains(root)) continue;
                // Two record parameters of `f`: see roots_disjoint.
                if (start < INT64_MIN || start > INT64_MAX) return false;
                if (roots_disjoint(f, address->root, std::int64_t(start), effect.bytes, root, offset, 8))
                    continue;
                return false;
            }
            if (start < static_cast<__int128>(offset) + 8 &&
                static_cast<__int128>(offset) < start + effect.bytes) return false;
        }
        return true;
    }
    // True when a guarded private store cannot reach the 8-byte field at
    // `offset`: it is one of the cells the store's runtime guard keeps clear.
    static bool guard_keeps_clear(const ir::Operation& store, std::int64_t offset) {
        const auto attribute = store.attributes.find("private_guard_cells");
        if (attribute == store.attributes.end()) return false;
        std::int64_t value = 0;
        bool any = false;
        for (const char c : attribute->second + ",") {
            if (c >= '0' && c <= '9') {
                value = value * 10 + (c - '0');
                any = true;
            } else {
                if (any && value == offset) return true;
                value = 0;
                any = false;
            }
        }
        return false;
    }
    // True when [a_offset, a_offset + a_bytes) of root `a` and
    // [b_offset, b_offset + b_bytes) of root `b` cannot overlap in function
    // `f`. Distinct allocations never overlap; two incoming record parameters
    // are disjoint only if every call site binds them to disjoint ranges,
    // checked recursively through the callers (C++ lets two reference
    // parameters alias, so the callee alone proves nothing).
    bool roots_disjoint(std::size_t f, ir::ValueId a, std::int64_t a_offset, std::uint64_t a_bytes,
                        ir::ValueId b, std::int64_t b_offset, std::uint64_t b_bytes,
                        unsigned depth = 0) {
        if (!charge()) return false;
        if (a == b) {
            const __int128 a_lo = a_offset, a_hi = a_lo + a_bytes;
            const __int128 b_lo = b_offset, b_hi = b_lo + b_bytes;
            return a_hi <= b_lo || b_hi <= a_lo;
        }
        if (allocations_.contains(a) || allocations_.contains(b)) return true;
        if (depth > 16 || !arguments_.contains(a) || !arguments_.contains(b)) return false;
        const auto [a_function, a_argument] = arguments_.at(a);
        const auto [b_function, b_argument] = arguments_.at(b);
        if (a_function != f || b_function != f || callers_[f].empty()) return false;
        for (const auto caller : callers_[f]) {
            const auto& call = operation_at(caller);
            if (a_argument >= call.operands.size() || b_argument >= call.operands.size()) return false;
            const auto actual_a = address_of(call.operands[a_argument]);
            const auto actual_b = address_of(call.operands[b_argument]);
            if (!actual_a || !actual_b) return false;
            const __int128 a_sum = static_cast<__int128>(actual_a->offset) + a_offset;
            const __int128 b_sum = static_cast<__int128>(actual_b->offset) + b_offset;
            if (a_sum < INT64_MIN || a_sum > INT64_MAX || b_sum < INT64_MIN || b_sum > INT64_MAX)
                return false;
            if (!roots_disjoint(caller.function, actual_a->root, std::int64_t(a_sum), a_bytes,
                                actual_b->root, std::int64_t(b_sum), b_bytes, depth + 1))
                return false;
        }
        return true;
    }
    struct OffsetRange {
        __int128 lo = 0;
        __int128 hi = 0;
    };
    struct AddressRange {
        ir::ValueId root = 0;
        __int128 lo = 0;
        __int128 hi = 0;
    };
    static std::uint64_t store_write_bytes(const ir::Operation& event) {
        if (event.opcode != ir::OpCode::kStore || event.operands.size() < 2) return 8;
        const auto& source = event.operands[1];
        std::uint64_t bytes = source.type.is_pointer() ? 8u : source.type.bit_width / 8;
        if (const auto opcode = event.attributes.find("ptx_opcode");
            opcode != event.attributes.end()) {
            const auto dot = opcode->second.rfind('.');
            const auto suffix = dot == std::string::npos ? std::string{} : opcode->second.substr(dot + 1);
            bytes = 0;
            if (suffix.size() >= 2 && std::string("busf").find(suffix.front()) != std::string::npos) {
                const auto bits = suffix.substr(1);
                if (bits == "8") bytes = 1;
                else if (bits == "16") bytes = 2;
                else if (bits == "32") bytes = 4;
                else if (bits == "64") bytes = 8;
            }
        }
        return bytes;
    }
    std::optional<std::int64_t> int_literal(const ir::Operand& operand, unsigned depth = 0) {
        if (!charge() || depth > 16) return std::nullopt;
        if (operand.kind == ir::OperandKind::kImmediate &&
            operand.type.kind == ir::TypeKind::kInteger &&
            (operand.type.bit_width == 32 || operand.type.bit_width == 64)) {
            try {
                std::size_t used = 0;
                const auto value = std::stoll(operand.text, &used, 0);
                if (used == operand.text.size()) return value;
            } catch (...) {}
        } else if (operand.kind == ir::OperandKind::kValue && definitions_.contains(operand.value)) {
            const auto& operation = operation_at(definitions_.at(operand.value));
            if (operation.operands.size() == 1 && operation.result_types.size() == 1 &&
                !operation.attributes.contains("guard_operand")) {
                const auto& source = operation.operands.front();
                const auto opcode = operation.attributes.find("ptx_opcode");
                const bool same_int = source.type.kind == ir::TypeKind::kInteger &&
                    source.type == operation.result_types.front() &&
                    (source.type.bit_width == 32 || source.type.bit_width == 64);
                const bool scalar_copy = operation.opcode == ir::OpCode::kConvert && same_int &&
                    opcode != operation.attributes.end() &&
                    (opcode->second == "mov.b64" || opcode->second == "mov.u64" || opcode->second == "mov.s64" ||
                     opcode->second == "mov.b32" || opcode->second == "mov.u32" || opcode->second == "mov.s32");
                const bool constant = operation.opcode == ir::OpCode::kConstant && same_int;
                if (constant || scalar_copy) return int_literal(source, depth + 1);
            }
        }
        return std::nullopt;
    }
    // Extract a canonical comparison `(lhs_val, pred, rhs_const)` from a
    // conditional branch predicate, normalizing flipped operand order and
    // negated branch polarity so `true` means "keep looping / enter body".
    struct NormalizedCmp {
        ir::ValueId lhs = 0;
        std::string pred;  // "lt", "le", "gt", "ge", "eq", "ne"
        ir::Operand rhs;
        bool is_signed = false;
    };
    static std::string flip_pred(std::string_view p) {
        if (p == "lt") return "gt";
        if (p == "le") return "ge";
        if (p == "gt") return "lt";
        if (p == "ge") return "le";
        return std::string(p);
    }
    static std::string invert_pred(std::string_view p) {
        if (p == "lt") return "ge";
        if (p == "le") return "gt";
        if (p == "gt") return "le";
        if (p == "ge") return "lt";
        if (p == "eq") return "ne";
        if (p == "ne") return "eq";
        return {};
    }
    std::optional<NormalizedCmp> match_branch_cmp(const ir::Operation& term, bool want_true,
                                                  ir::ValueId target_value) {
        if (term.opcode != ir::OpCode::kCondBranch || term.operands.empty()) return std::nullopt;
        const auto& cond = term.operands[0];
        if (cond.kind != ir::OperandKind::kValue || !definitions_.contains(cond.value)) return std::nullopt;
        const auto& cmp = operation_at(definitions_.at(cond.value));
        if (cmp.opcode != ir::OpCode::kCompare || cmp.operands.size() != 2) return std::nullopt;
        const auto pred_it = cmp.attributes.find("predicate");
        if (pred_it == cmp.attributes.end()) return std::nullopt;
        std::string pred = pred_it->second;
        if (!want_true) {
            pred = invert_pred(pred);
            if (pred.empty()) return std::nullopt;
        }
        bool is_signed = false;
        if (const auto s = cmp.attributes.find("signed"); s != cmp.attributes.end() && s->second == "true")
            is_signed = true;
        if (const auto op = cmp.attributes.find("ptx_opcode"); op != cmp.attributes.end()) {
            if (op->second.find(".s32") != std::string::npos || op->second.find(".s64") != std::string::npos)
                is_signed = true;
        }
        if (cmp.operands[0].kind == ir::OperandKind::kValue && cmp.operands[0].value == target_value) {
            return NormalizedCmp{target_value, pred, cmp.operands[1], is_signed};
        }
        if (cmp.operands[1].kind == ir::OperandKind::kValue && cmp.operands[1].value == target_value) {
            return NormalizedCmp{target_value, flip_pred(pred), cmp.operands[0], is_signed};
        }
        return std::nullopt;
    }
    // Given an induction variable `iv` starting at `c0` with non-zero constant
    // `step` and latch-update `step_val`, compute the maximum number of
    // backedges taken (0 = executes once and exits).
    std::optional<__int128> max_backedges_for_iv(std::size_t f, std::size_t header_block,
                                                 std::size_t use_block, ir::ValueId iv,
                                                 __int128 c0, __int128 step,
                                                 std::size_t backedge_block,
                                                 ir::ValueId step_val,
                                                 bool is_pointer,
                                                 ir::ValueId ptr_root = 0) {
        const auto& fn = module_.functions[f];
        const auto eval_bound = [&](const ir::Operand& rhs) -> std::optional<__int128> {
            if (is_pointer) {
                const auto addr = address_of(rhs);
                if (!addr || addr->root != ptr_root) return std::nullopt;
                return addr->offset;
            }
            const auto lit = int_literal(rhs);
            if (!lit) return std::nullopt;
            return *lit;
        };
        const auto solve_continue = [&](const std::string& pred, __int128 limit,
                                        bool check_step_val) -> std::optional<__int128> {
            // If check_step_val is true (latch tests `step_val < limit` to jump
            // back to header), `k` backedges are taken iff `c0 + k*step`
            // satisfies the condition for all 1..k.
            // If check_step_val is false (header tests `iv < limit` to enter
            // body), body executes for `iv = c0 + k*step` satisfying the
            // condition, so max `k` is the largest `k >= 0` satisfying it.
            if (step > 0) {
                if (pred == "lt") {
                    if (limit <= c0) return check_step_val ? std::optional<__int128>{0} : std::nullopt;
                    const __int128 last = limit - 1;
                    return (last - c0) / step;
                }
                if (pred == "le") {
                    if (limit < c0) return check_step_val ? std::optional<__int128>{0} : std::nullopt;
                    return (limit - c0) / step;
                }
                if (pred == "ne") {
                    if (limit <= c0 || (limit - c0) % step != 0) return std::nullopt;
                    const __int128 trips = (limit - c0) / step;
                    return trips - 1;
                }
            } else if (step < 0) {
                const __int128 dec = -step;
                if (pred == "gt") {
                    if (limit >= c0) return check_step_val ? std::optional<__int128>{0} : std::nullopt;
                    const __int128 last = limit + 1;
                    return (c0 - last) / dec;
                }
                if (pred == "ge") {
                    if (limit > c0) return check_step_val ? std::optional<__int128>{0} : std::nullopt;
                    return (c0 - limit) / dec;
                }
                if (pred == "ne") {
                    if (limit >= c0 || (c0 - limit) % dec != 0) return std::nullopt;
                    const __int128 trips = (c0 - limit) / dec;
                    return trips - 1;
                }
            }
            return std::nullopt;
        };
        // 1. Latch-tested loop: backedge_block conditionally jumps to header_block.
        const auto& latch_ops = fn.blocks[backedge_block].operations;
        if (!latch_ops.empty() && latch_ops.back().opcode == ir::OpCode::kCondBranch &&
            latch_ops.back().successors.size() == 2) {
            const auto& term = latch_ops.back();
            const bool true_to_header = term.successors[0].block == fn.blocks[header_block].id;
            const bool false_to_header = term.successors[1].block == fn.blocks[header_block].id;
            if (true_to_header != false_to_header) {
                if (const auto cmp = match_branch_cmp(term, true_to_header, step_val)) {
                    if (const auto limit = eval_bound(cmp->rhs)) {
                        // Guard against unsigned wraparound on signed negative c0.
                        if (is_pointer || cmp->is_signed || (c0 >= 0 && *limit >= 0)) {
                            if (const auto k = solve_continue(cmp->pred, *limit, true)) return k;
                        }
                    }
                }
            }
        }
        // 2. Header-tested loop: header_block conditionally enters use_block.
        if (use_block != header_block) {
            const auto& hdr_ops = fn.blocks[header_block].operations;
            if (!hdr_ops.empty() && hdr_ops.back().opcode == ir::OpCode::kCondBranch &&
                hdr_ops.back().successors.size() == 2) {
                const auto& term = hdr_ops.back();
                const bool true_to_use = term.successors[0].block == fn.blocks[use_block].id;
                const bool false_to_use = term.successors[1].block == fn.blocks[use_block].id;
                if (true_to_use != false_to_use) {
                    if (const auto cmp = match_branch_cmp(term, true_to_use, iv)) {
                        if (const auto limit = eval_bound(cmp->rhs)) {
                            if (is_pointer || cmp->is_signed || (c0 >= 0 && *limit >= 0)) {
                                if (const auto k = solve_continue(cmp->pred, *limit, false)) return k;
                            }
                        }
                    }
                }
            }
        }
        return std::nullopt;
    }
    struct ScalarIvInfo {
        ir::ValueId iv = 0;
        __int128 c0 = 0;
        __int128 step = 0;
        std::size_t backedge_block = 0;
        ir::ValueId step_val = 0;
    };
    std::optional<ScalarIvInfo> match_scalar_iv(std::size_t f, std::size_t header_block,
                                                std::size_t arg_index) {
        const auto& fn = module_.functions[f];
        const auto& block = fn.blocks[header_block];
        if (arg_index >= block.arguments.size()) return std::nullopt;
        const auto iv = block.arguments[arg_index].value;
        const auto& type = block.arguments[arg_index].type;
        if (type.kind != ir::TypeKind::kInteger || (type.bit_width != 32 && type.bit_width != 64))
            return std::nullopt;
        std::optional<__int128> c0;
        std::optional<std::pair<std::size_t, std::pair<ir::ValueId, __int128>>> backedge;
        for (const auto pred : predecessors_[f][header_block]) {
            const auto& term = fn.blocks[pred].operations.back();
            for (const auto& edge : term.successors) {
                if (edge.block != block.id || arg_index >= edge.arguments.size()) continue;
                const auto incoming = edge.arguments[arg_index];
                if (definitions_.contains(incoming)) {
                    const auto& op = operation_at(definitions_.at(incoming));
                    if (!op.attributes.contains("guard_operand") && op.operands.size() == 2 &&
                        (op.opcode == ir::OpCode::kAdd || op.opcode == ir::OpCode::kSub)) {
                        std::optional<__int128> step;
                        if (op.operands[0].kind == ir::OperandKind::kValue && op.operands[0].value == iv) {
                            if (const auto lit = int_literal(op.operands[1]))
                                step = op.opcode == ir::OpCode::kAdd ? *lit : -static_cast<__int128>(*lit);
                        } else if (op.opcode == ir::OpCode::kAdd &&
                                   op.operands[1].kind == ir::OperandKind::kValue && op.operands[1].value == iv) {
                            if (const auto lit = int_literal(op.operands[0])) step = *lit;
                        }
                        if (step && *step != 0) {
                            if (backedge) return std::nullopt;
                            backedge = {pred, {incoming, *step}};
                            continue;
                        }
                    }
                }
                const auto lit = int_literal(ir::Operand::value_ref(incoming, type));
                if (!lit) return std::nullopt;
                if (c0 && *c0 != *lit) return std::nullopt;
                c0 = *lit;
            }
        }
        if (!c0 || !backedge) return std::nullopt;
        return ScalarIvInfo{iv, *c0, backedge->second.second, backedge->first, backedge->second.first};
    }
    std::optional<OffsetRange> scalar_range_of(const ir::Operand& operand, std::size_t f,
                                               std::size_t use_block, unsigned depth = 0) {
        if (!charge() || depth > 16) return std::nullopt;
        if (const auto lit = int_literal(operand)) return OffsetRange{*lit, *lit};
        if (operand.kind != ir::OperandKind::kValue || operand.type.kind != ir::TypeKind::kInteger)
            return std::nullopt;
        const auto value = operand.value;
        const auto bits = operand.type.bit_width;
        if (bits != 32 && bits != 64) return std::nullopt;
        if (definitions_.contains(value)) {
            const auto& op = operation_at(definitions_.at(value));
            if (op.attributes.contains("guard_operand")) return std::nullopt;
            if (op.opcode == ir::OpCode::kBitAnd && op.operands.size() == 2) {
                for (int side = 0; side < 2; ++side) {
                    if (const auto mask = int_literal(op.operands[side]); mask && *mask >= 0) {
                        return OffsetRange{0, *mask};
                    }
                }
            } else if (op.opcode == ir::OpCode::kConvert && op.operands.size() == 1) {
                const auto& src = op.operands[0];
                const auto ptx_it = op.attributes.find("ptx_opcode");
                const std::string_view ptx_op = ptx_it != op.attributes.end() ? std::string_view(ptx_it->second) : "";
                const bool exact_copy = src.type == operand.type &&
                    (ptx_op == "mov.b64" || ptx_op == "mov.u64" || ptx_op == "mov.s64" ||
                     ptx_op == "mov.b32" || ptx_op == "mov.u32" || ptx_op == "mov.s32");
                const bool widening = src.type.kind == ir::TypeKind::kInteger &&
                    src.type.bit_width < bits &&
                    (ptx_op.starts_with("cvt.u64.u") || ptx_op.starts_with("cvt.s64.u") ||
                     ptx_op.starts_with("cvt.s64.s") || ptx_op.starts_with("cvt.u32.u"));
                if (exact_copy || widening) {
                    const auto r = scalar_range_of(src, f, use_block, depth + 1);
                    if (r && (exact_copy || r->lo >= 0)) return r;
                }
            } else if ((op.opcode == ir::OpCode::kAdd || op.opcode == ir::OpCode::kSub) &&
                       op.operands.size() == 2) {
                const auto a = scalar_range_of(op.operands[0], f, use_block, depth + 1);
                const auto b = scalar_range_of(op.operands[1], f, use_block, depth + 1);
                if (a && b) {
                    const __int128 max_u = (static_cast<__int128>(1) << bits) - 1;
                    if (op.opcode == ir::OpCode::kAdd && a->lo >= 0 && b->lo >= 0 && a->hi + b->hi <= max_u) {
                        return OffsetRange{a->lo + b->lo, a->hi + b->hi};
                    }
                    if (op.opcode == ir::OpCode::kSub && a->lo >= b->hi && b->lo >= 0 && a->hi <= max_u) {
                        return OffsetRange{a->lo - b->hi, a->hi - b->lo};
                    }
                }
            } else if (op.opcode == ir::OpCode::kMul && op.operands.size() == 2) {
                const auto a = scalar_range_of(op.operands[0], f, use_block, depth + 1);
                const auto b = scalar_range_of(op.operands[1], f, use_block, depth + 1);
                const __int128 max_u = (static_cast<__int128>(1) << bits) - 1;
                if (a && b && a->lo >= 0 && b->lo >= 0 && a->hi <= max_u && b->hi <= max_u &&
                    (b->hi == 0 || a->hi <= max_u / b->hi)) {
                    return OffsetRange{a->lo * b->lo, a->hi * b->hi};
                }
            } else if (op.opcode == ir::OpCode::kShiftLeft && op.operands.size() == 2) {
                const auto a = scalar_range_of(op.operands[0], f, use_block, depth + 1);
                const auto s = int_literal(op.operands[1]);
                if (a && s && *s >= 0 && *s < static_cast<std::int64_t>(bits) && a->lo >= 0) {
                    const __int128 max_u = (static_cast<__int128>(1) << bits) - 1;
                    if ((a->hi << *s) <= max_u) return OffsetRange{a->lo << *s, a->hi << *s};
                }
            } else if (op.opcode == ir::OpCode::kSelect && op.operands.size() == 3) {
                const auto a = scalar_range_of(op.operands[1], f, use_block, depth + 1);
                const auto b = scalar_range_of(op.operands[2], f, use_block, depth + 1);
                if (a && b) return OffsetRange{std::min(a->lo, b->lo), std::max(a->hi, b->hi)};
            }
        } else if (joins_.contains(value)) {
            const auto join = joins_.at(value);
            if (join.function == f) {
                if (const auto info = match_scalar_iv(f, join.block, join.operation)) {
                    if (const auto k = max_backedges_for_iv(f, join.block, use_block, info->iv, info->c0,
                                                            info->step, info->backedge_block, info->step_val,
                                                            false)) {
                        const __int128 end = info->c0 + (*k) * info->step;
                        return OffsetRange{std::min(info->c0, end), std::max(info->c0, end)};
                    }
                }
            }
        }
        return std::nullopt;
    }
    std::optional<AddressRange> address_range_of(const ir::Operand& operand, std::size_t f,
                                                 std::size_t use_block, unsigned depth = 0) {
        if (!charge() || depth > 16 || operand.kind != ir::OperandKind::kValue || !operand.type.is_pointer())
            return std::nullopt;
        if (const auto exact = address_of(operand)) {
            return AddressRange{exact->root, exact->offset, exact->offset};
        }
        const auto value = operand.value;
        if (definitions_.contains(value)) {
            const auto& op = operation_at(definitions_.at(value));
            if (op.attributes.contains("guard_operand") || op.operands.empty()) return std::nullopt;
            if (op.opcode == ir::OpCode::kConvert || op.opcode == ir::OpCode::kAddressSpaceCast ||
                op.opcode == ir::OpCode::kParameter) {
                return address_range_of(op.operands.front(), f, use_block, depth + 1);
            }
            if (op.opcode == ir::OpCode::kSelect && op.operands.size() == 3) {
                const auto a = address_range_of(op.operands[1], f, use_block, depth + 1);
                const auto b = address_range_of(op.operands[2], f, use_block, depth + 1);
                if (a && b && a->root == b->root)
                    return AddressRange{a->root, std::min(a->lo, b->lo), std::max(a->hi, b->hi)};
                return std::nullopt;
            }
            if (op.opcode == ir::OpCode::kPointerOffset && op.operands.size() == 2) {
                const auto* pointee = op.operands.front().type.pointee();
                const bool bytes = (op.attributes.contains("offset_unit") &&
                    op.attributes.at("offset_unit") == "bytes") ||
                    (pointee && pointee->kind == ir::TypeKind::kInteger && pointee->bit_width == 8);
                if (!bytes) return std::nullopt;
                const auto base = address_range_of(op.operands.front(), f, use_block, depth + 1);
                const auto off = scalar_range_of(op.operands[1], f, use_block, depth + 1);
                if (!base || !off) return std::nullopt;
                const bool subtract = op.attributes.contains("offset_direction") &&
                    op.attributes.at("offset_direction") == "subtract";
                if (subtract) {
                    return AddressRange{base->root, base->lo - off->hi, base->hi - off->lo};
                }
                return AddressRange{base->root, base->lo + off->lo, base->hi + off->hi};
            }
        } else if (joins_.contains(value)) {
            const auto join = joins_.at(value);
            if (join.function != f) return std::nullopt;
            const auto& fn = module_.functions[f];
            const auto& hdr = fn.blocks[join.block];
            std::optional<Address> init_addr;
            std::optional<std::tuple<std::size_t, ir::ValueId, __int128>> backedge;
            for (const auto pred : predecessors_[f][join.block]) {
                const auto& term = fn.blocks[pred].operations.back();
                for (const auto& edge : term.successors) {
                    if (edge.block != hdr.id || join.operation >= edge.arguments.size()) continue;
                    const auto incoming = edge.arguments[join.operation];
                    if (definitions_.contains(incoming)) {
                        const auto& op = operation_at(definitions_.at(incoming));
                        if (!op.attributes.contains("guard_operand") &&
                            op.opcode == ir::OpCode::kPointerOffset && op.operands.size() == 2 &&
                            op.operands[0].kind == ir::OperandKind::kValue && op.operands[0].value == value) {
                            const auto* pointee = op.operands[0].type.pointee();
                            const bool bytes = (op.attributes.contains("offset_unit") &&
                                op.attributes.at("offset_unit") == "bytes") ||
                                (pointee && pointee->kind == ir::TypeKind::kInteger && pointee->bit_width == 8);
                            if (bytes) {
                                if (const auto step = literal(op.operands[1]); step && *step != 0) {
                                    const bool subtract = op.attributes.contains("offset_direction") &&
                                        op.attributes.at("offset_direction") == "subtract";
                                    const __int128 delta = subtract ? -static_cast<__int128>(*step) : *step;
                                    if (backedge) return std::nullopt;
                                    backedge = {pred, incoming, delta};
                                    continue;
                                }
                            }
                        }
                    }
                    const auto addr = address_of(ir::Operand::value_ref(incoming, operand.type));
                    if (!addr) return std::nullopt;
                    if (init_addr && *init_addr != *addr) return std::nullopt;
                    init_addr = addr;
                }
            }
            if (!init_addr || !backedge) return std::nullopt;
            const auto [be_block, next_ptr, step] = *backedge;
            // 1. Direct pointer bound on the loop latch or header.
            if (const auto k = max_backedges_for_iv(f, join.block, use_block, value, init_addr->offset,
                                                    step, be_block, next_ptr, true, init_addr->root)) {
                const __int128 end = init_addr->offset + (*k) * step;
                return AddressRange{init_addr->root, std::min<__int128>(init_addr->offset, end),
                                    std::max<__int128>(init_addr->offset, end)};
            }
            // 2. Co-iterating scalar induction variable in the same loop header.
            for (std::size_t a = 0; a < hdr.arguments.size(); ++a) {
                if (a == join.operation) continue;
                const auto iv = match_scalar_iv(f, join.block, a);
                if (!iv || iv->backedge_block != be_block) continue;
                if (const auto k = max_backedges_for_iv(f, join.block, use_block, iv->iv, iv->c0,
                                                        iv->step, iv->backedge_block, iv->step_val, false)) {
                    const __int128 end = init_addr->offset + (*k) * step;
                    return AddressRange{init_addr->root, std::min<__int128>(init_addr->offset, end),
                                        std::max<__int128>(init_addr->offset, end)};
                }
            }
        }
        return std::nullopt;
    }
    bool prove(Location start, Address field, ir::ValueId loaded,
               std::optional<Location> selected_caller = {}, bool require_zero = false) {
        using State = std::tuple<std::size_t, std::size_t, std::size_t, ir::ValueId, std::int64_t>;
        std::vector<State> pending{{start.function, start.block, start.operation, field.root, field.offset}};
        std::set<State> visited;
        bool found_store = false;
        while (!pending.empty()) {
            if (!charge()) return false;
            const auto state = pending.back();
            pending.pop_back();
            if (!visited.insert(state).second) continue;
            const auto [f, b, before, root, offset] = state;
            bool initialized = false;
            const auto& block = module_.functions[f].blocks[b];
            for (std::size_t i = before; i > 0; --i) {
                if (!charge()) return false;
                const auto& event = block.operations[i - 1];
                if (event.opcode == ir::OpCode::kCall) {
                    if (call_preserves_field(f, event, root, offset)) continue;
                    const auto callee = event.attributes.find("callee");
                    error_ = "intervening call at " + event.location.str() + " (" +
                        (callee == event.attributes.end() ? "indirect" : callee->second) +
                        ") may modify the field";
                    return false;
                }
                const bool store = event.opcode == ir::OpCode::kStore;
                if (!store && event.opcode != ir::OpCode::kAtomic && event.opcode != ir::OpCode::kMetalAtomic) continue;
                if (event.operands.empty()) { error_ = "unknown memory write"; return false; }
                constexpr auto private_bit = std::uint8_t(1u << unsigned(ir::AddressSpace::kPrivate));
                const auto mask = storage_(event.operands.front());
                if (mask != 0 && !(mask & private_bit)) continue;
                const auto written = address_of(event.operands.front());
                if (!written) {
                    // Dynamic scratch offsets need no range proof when their
                    // allocation is distinct from the incoming record. The
                    // same object's unknown offsets remain potential clobbers.
                    const auto allocation = allocation_root_of(event.operands.front());
                    if (allocation && *allocation != root) continue;
                    // Bounded dynamic writes (e.g. a byte-wise zeroing loop
                    // over a neighbouring struct in the same stack frame, #218)
                    // are provably disjoint when their byte range clears
                    // [offset, offset + 8).
                    if (const auto range = address_range_of(event.operands.front(), f, b)) {
                        const auto write_bytes = store_write_bytes(event);
                        if (write_bytes > 0) {
                            if (range->root == root) {
                                if (range->lo >= static_cast<__int128>(offset) + 8 ||
                                    range->hi + write_bytes <= offset) {
                                    continue;
                                }
                            } else if (allocations_.contains(range->root) || allocations_.contains(root)) {
                                continue;
                            } else if (range->lo >= INT64_MIN && range->lo <= INT64_MAX &&
                                       range->hi >= range->lo &&
                                       range->hi - range->lo + write_bytes <= UINT64_MAX) {
                                if (roots_disjoint(f, range->root, std::int64_t(range->lo),
                                                   std::uint64_t(range->hi - range->lo + write_bytes),
                                                   root, offset, 8)) {
                                    continue;
                                }
                            }
                        }
                    }
                    // The importer put a runtime guard in front of this store
                    // that traps before it can overlap any listed cell of its
                    // own depot (see insert_private_store_guards).
                    if (allocation && guard_keeps_clear(event, offset)) continue;
                    error_ = "unresolved potentially overlapping write at " + event.location.str();
                    return false;
                }
                if (written->root != root) {
                    // Distinct allocations, including an allocation and an
                    // incoming parameter, cannot denote the same object.
                    if (allocations_.contains(written->root) || allocations_.contains(root)) continue;
                    // Two record parameters: disjoint when every call site
                    // passes disjoint objects. The write extent is the
                    // stored value's width (a narrower PTX store is a
                    // subset), or 8 bytes for an atomic.
                    std::uint64_t write_bytes = 8;
                    if (store && event.operands.size() >= 2) {
                        const auto& value = event.operands[1];
                        const bool scalar = value.type.kind == ir::TypeKind::kInteger ||
                                            value.type.kind == ir::TypeKind::kFloat;
                        // Unknown shapes get a wide extent: overestimating
                        // only makes the proof more conservative.
                        write_bytes = value.type.is_pointer() ? 8u
                                      : scalar && value.type.bit_width >= 8 ? value.type.bit_width / 8
                                                                            : 64u;
                    }
                    if (roots_disjoint(f, written->root, written->offset, write_bytes, root, offset, 8))
                        continue;
                    if (error_ != "proof budget exhausted")
                        error_ = "unresolved alias between record parameters";
                    return false;
                }
                if (!store || event.operands.size() < 2) { error_ = "unsupported overlapping memory write"; return false; }
                const auto& source = event.operands[1];
                auto bytes = source.type.is_pointer() ? 8u : source.type.bit_width / 8;
                if (const auto opcode = event.attributes.find("ptx_opcode");
                    opcode != event.attributes.end()) {
                    // A wide register may supply a narrow PTX store. Pointer
                    // provenance cannot turn that partial write into an
                    // eight-byte initializer. Vector lanes are separate ops.
                    const auto dot = opcode->second.rfind('.');
                    const auto suffix = dot == std::string::npos ? std::string{} : opcode->second.substr(dot + 1);
                    bytes = 0;
                    if (suffix.size() >= 2 && std::string("busf").find(suffix.front()) != std::string::npos) {
                        const auto bits = suffix.substr(1);
                        if (bits == "8") bytes = 1;
                        else if (bits == "16") bytes = 2;
                        else if (bits == "32") bytes = 4;
                        else if (bits == "64") bytes = 8;
                    }
                }
                if (!bytes) { error_ = "unknown store width"; return false; }
                const __int128 lo = written->offset, hi = lo + bytes;
                if (lo >= static_cast<__int128>(offset) + 8 || hi <= offset) continue;
                if (lo != offset || bytes != 8) { error_ = "partial overlapping store"; return false; }
                // Legacy unannotated PTX kernel parameters transport device
                // address bits through the scalar bytes ABI. A downstream
                // field dereference supplies address demand, while this
                // bounded chain identifies the kernel argument that supplies
                // those bits. Preserve its scalar ABI and operations. Local
                // constants, loaded integers and lossy conversions do not
                // acquire pointer provenance from a 64-bit width alone.
                if (require_zero) {
                    if (event.attributes.contains("guard_operand") || source.type != ir::Type::integer(64) ||
                        literal(source) != std::optional<std::int64_t>{0}) return false;
                } else {
                    const bool kernel_address = !source.type.is_pointer() && kernel_address_root(source).has_value();
                    if (!source.type.is_pointer() && !kernel_address) {
                        error_ = "reaching store has no pointer type";
                        return false;
                    }
                    if (!(kernel_address ? bind_kernel_address_(loaded) : bind_(loaded, source))) {
                        error_ = "conflicting pointer field producer";
                        return false;
                    }
                }
                found_store = true;
                if (!event.attributes.contains("guard_operand")) { initialized = true; break; }
            }
            if (initialized) continue;
            if (!predecessors_[f][b].empty()) {
                for (const auto predecessor : predecessors_[f][b])
                    pending.emplace_back(f, predecessor, module_.functions[f].blocks[predecessor].operations.size(), root, offset);
                if (b != 0) continue;
            }
            // Block zero has a first-entry edge from its caller even when a
            // backedge also targets it. A store on that backedge cannot prove
            // initialization for the first invocation of this load.
            if (!arguments_.contains(root) || arguments_.at(root).first != f || callers_[f].empty()) {
                error_ = "incoming path has no initializing pointer store";
                return false;
            }
            const auto argument = arguments_.at(root).second;
            for (const auto caller : callers_[f]) {
                if (selected_caller && f == start.function &&
                    (caller.function != selected_caller->function || caller.block != selected_caller->block ||
                     caller.operation != selected_caller->operation)) continue;
                const auto& call = operation_at(caller);
                if (argument >= call.operands.size()) { error_ = "missing record call argument"; return false; }
                const auto actual = address_of(call.operands[argument]);
                if (!actual) { error_ = "unresolved record call argument"; return false; }
                const __int128 sum = static_cast<__int128>(actual->offset) + offset;
                if (sum < INT64_MIN || sum > INT64_MAX) { error_ = "record field offset overflow"; return false; }
                pending.emplace_back(caller.function, caller.block, caller.operation, actual->root, std::int64_t(sum));
            }
        }
        if (!found_store) error_ = "uninitialized memory cycle";
        return found_store;
    }
};

AddressSpaceResolution resolve_generic_address_spaces(ir::Module* module, unsigned context_rounds = 2) {
    AddressSpaceConstraints constraints;
    std::unordered_map<ir::ValueId, std::size_t> value_nodes;
    std::unordered_map<ir::ValueId, ir::AddressSpace> concrete_value_spaces;
    std::vector<std::optional<std::size_t>> return_nodes(module->functions.size());
    std::unordered_map<std::string, std::size_t> function_indices;

    auto add_value = [&](ir::ValueId value) {
        if (!value_nodes.contains(value)) value_nodes[value] = constraints.add_node();
    };
    // Name the value where two concrete spaces met, and its function.
    const auto flow_conflict = [&] {
        std::string text = "directional pointer flow reaches a conflicting concrete address space";
        for (const auto& [value, node] : value_nodes) {
            if (node != constraints.conflict()) continue;
            text += " at %" + std::to_string(value);
            for (const ir::Function& function : module->functions) {
                bool found = false;
                for (const ir::FunctionArgument& argument : function.arguments)
                    found |= argument.value == value;
                for (const ir::BasicBlock& block : function.blocks) {
                    for (const ir::BlockArgument& argument : block.arguments)
                        found |= argument.value == value;
                    for (const ir::Operation& operation : block.operations)
                        found |= std::find(operation.results.begin(), operation.results.end(),
                                           value) != operation.results.end();
                }
                if (found) text += " in '" + function.name + "'";
            }
            break;
        }
        return text;
    };
    for (std::size_t function_index = 0; function_index < module->functions.size();
         ++function_index) {
        ir::Function& function = module->functions[function_index];
        function.mixed_pointer_address_spaces.clear();
        function.mixed_pointer_return_spaces = 0;
        function_indices[function.name] = function_index;
        if (function.return_type.is_pointer()) {
            return_nodes[function_index] = constraints.add_node();
            if (function.generic_pointer_return) {
                constraints.mark_polymorphic(*return_nodes[function_index]);
            }
            if (!function.generic_pointer_return &&
                !constraints.seed(*return_nodes[function_index],
                                  function.return_type.address_space)) {
                return {false, "conflicting concrete return address spaces in '" +
                                   function.name + "'"};
            }
        }
        for (const ir::FunctionArgument& argument : function.arguments) {
            if (!argument.type.is_pointer()) continue;
            add_value(argument.value);
            if (function.generic_pointer_values.contains(argument.value)) {
                constraints.mark_polymorphic(value_nodes.at(argument.value));
            }
            if (!function.generic_pointer_values.contains(argument.value) &&
                !constraints.seed(value_nodes.at(argument.value),
                                  argument.type.address_space)) {
                return {false, "conflicting concrete argument address spaces in '" +
                                   function.name + "'"};
            }
            if (!function.generic_pointer_values.contains(argument.value)) {
                concrete_value_spaces[argument.value] = argument.type.address_space;
            }
        }
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::BlockArgument& argument : block.arguments) {
                if (!argument.type.is_pointer()) continue;
                add_value(argument.value);
                if (function.generic_pointer_values.contains(argument.value)) {
                    constraints.mark_polymorphic(value_nodes.at(argument.value));
                }
                if (!function.generic_pointer_values.contains(argument.value) &&
                    !constraints.seed(value_nodes.at(argument.value),
                                      argument.type.address_space)) {
                    return {false, "conflicting block-argument address spaces in '" +
                                       function.name + "'"};
                }
                if (!function.generic_pointer_values.contains(argument.value)) {
                    concrete_value_spaces[argument.value] = argument.type.address_space;
                }
            }
            for (const ir::Operation& operation : block.operations) {
                for (std::size_t i = 0; i < operation.results.size(); ++i) {
                    if (i >= operation.result_types.size() ||
                        !operation.result_types[i].is_pointer()) {
                        continue;
                    }
                    add_value(operation.results[i]);
                    if (function.generic_pointer_values.contains(operation.results[i])) {
                        constraints.mark_polymorphic(value_nodes.at(operation.results[i]));
                    }
                    const bool concrete =
                        !function.generic_pointer_values.contains(operation.results[i]) ||
                        operation.opcode == ir::OpCode::kAlloca ||
                        (operation.attributes.contains("pointer_integer_concrete") &&
                         operation.attributes.at("pointer_integer_concrete") == "true");
                    const ir::AddressSpace seed =
                        operation.opcode == ir::OpCode::kAlloca
                            ? ir::AddressSpace::kPrivate
                            : operation.result_types[i].address_space;
                    if (concrete &&
                        !constraints.seed(value_nodes.at(operation.results[i]), seed)) {
                        return {false, "conflicting result address spaces in '" +
                                           function.name + "'"};
                    }
                    if (concrete) concrete_value_spaces[operation.results[i]] = seed;
                }
            }
        }
    }

    // Call results are typed per call site (see the materialization pass
    // below), so the callee's return node is not connected to them here.
    struct PendingCallResult {
        std::size_t caller = 0;
        std::size_t callee = 0;
        std::size_t result_node = 0;
        std::vector<ir::Operand> operands;
    };
    std::vector<PendingCallResult> pending_call_results;

    constexpr unsigned kPromotedGlobalOrigin = 1;
    constexpr unsigned kOtherConstantOrigin = 2;
    std::unordered_map<std::size_t, unsigned> constant_origins;
    auto constrain_operand = [&](std::size_t node, const ir::Operand& operand) {
        if (operand.kind == ir::OperandKind::kValue &&
            value_nodes.contains(operand.value)) {
            constraints.flow(value_nodes.at(operand.value), node);
            return true;
        }
        if (operand.kind == ir::OperandKind::kSymbol && operand.type.is_pointer()) {
            if (operand.type.address_space == ir::AddressSpace::kConstant) {
                const auto promoted = module->attributes.find("ptx_promoted_global:" + operand.text);
                constant_origins[node] |= promoted != module->attributes.end() && promoted->second == "true"
                    ? kPromotedGlobalOrigin : kOtherConstantOrigin;
            }
            return constraints.seed(node, operand.type.address_space);
        }
        return true;
    };

    // Preserve singleton provenance through address-preserving pointer operations.
    // Equality constraints alone deliberately merge at a generic PHI; without this
    // directional fact the merge would incorrectly turn its concrete sources into
    // mixed pointers as well.
    bool propagated_concrete_space = true;
    while (propagated_concrete_space) {
        propagated_concrete_space = false;
        for (ir::Function& function : module->functions) {
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::Operation& operation : block.operations) {
                    if (operation.results.empty() || operation.result_types.empty() ||
                        !operation.result_types.front().is_pointer() ||
                        concrete_value_spaces.contains(operation.results.front()) ||
                        (operation.opcode != ir::OpCode::kPointerOffset &&
                         operation.opcode != ir::OpCode::kConvert &&
                         operation.opcode != ir::OpCode::kAddressSpaceCast &&
                         operation.opcode != ir::OpCode::kParameter) ||
                        operation.operands.empty()) {
                        continue;
                    }
                    std::optional<ir::AddressSpace> source_space;
                    const ir::Operand& source = operation.operands.front();
                    if (source.kind == ir::OperandKind::kSymbol &&
                        source.type.is_pointer() &&
                        source.type.address_space != ir::AddressSpace::kNone) {
                        source_space = source.type.address_space;
                    } else if (source.kind == ir::OperandKind::kValue) {
                        const auto concrete = concrete_value_spaces.find(source.value);
                        if (concrete != concrete_value_spaces.end()) {
                            source_space = concrete->second;
                        }
                    }
                    if (!source_space.has_value()) continue;
                    concrete_value_spaces[operation.results.front()] = *source_space;
                    if (!constraints.seed(value_nodes.at(operation.results.front()),
                                          *source_space)) {
                        return AddressSpaceResolution{
                            false,
                            "address-preserving pointer operation changes concrete address space in '" +
                                function.name + "'",
                        };
                    }
                    propagated_concrete_space = true;
                }
            }
        }
    }

    for (std::size_t function_index = 0; function_index < module->functions.size();
         ++function_index) {
        ir::Function& function = module->functions[function_index];
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (!operation.results.empty() &&
                    value_nodes.contains(operation.results.front())) {
                    const std::size_t result_node =
                        value_nodes.at(operation.results.front());
                    if ((operation.opcode == ir::OpCode::kPointerOffset ||
                         operation.opcode == ir::OpCode::kConvert ||
                         operation.opcode == ir::OpCode::kAddressSpaceCast ||
                         operation.opcode == ir::OpCode::kParameter) &&
                        !operation.operands.empty() &&
                        operation.operands.front().type.is_pointer() &&
                        !constrain_operand(result_node, operation.operands.front())) {
                        return {false, "generic pointer changes address space in '" +
                                           function.name + "'"};
                    }
                    if (operation.attributes.contains("pointer_source_value")) {
                        const ir::ValueId source = static_cast<ir::ValueId>(
                            std::stoul(operation.attributes.at("pointer_source_value")));
                        if (!value_nodes.contains(source)) {
                            return {false,
                                    "pointer integer round-trip changes address space in '" +
                                        function.name + "'"};
                        }
                        constraints.flow(value_nodes.at(source), result_node);
                    }
                    if (operation.opcode == ir::OpCode::kSelect) {
                        for (std::size_t i = 1; i < operation.operands.size(); ++i) {
                            if (operation.operands[i].type.is_pointer() &&
                                !constrain_operand(result_node, operation.operands[i])) {
                                return {false, "select merges incompatible pointer address spaces in '" +
                                                   function.name + "'"};
                            }
                        }
                    }
                }
                if (operation.opcode == ir::OpCode::kIndirectCall) {
                    // Flow call-site spaces into every candidate's parameters
                    // (skipping the token operand), as direct calls do.
                    const auto callees = operation.attributes.find("callees");
                    if (callees != operation.attributes.end()) {
                        std::string_view list = callees->second;
                        while (!list.empty()) {
                            const std::size_t comma = list.find(',');
                            const std::size_t end =
                                comma == std::string_view::npos ? list.size() : comma;
                            const auto callee_index =
                                function_indices.find(std::string(list.substr(0, end)));
                            if (callee_index != function_indices.end()) {
                                ir::Function& callee =
                                    module->functions[callee_index->second];
                                const std::size_t count = std::min(
                                    operation.operands.size() - 1,
                                    callee.arguments.size());
                                for (std::size_t i = 0; i < count; ++i) {
                                    if (!callee.arguments[i].type.is_pointer())
                                        continue;
                                    if (!constrain_operand(
                                            value_nodes.at(callee.arguments[i].value),
                                            operation.operands[i + 1])) {
                                        return {false, "device helper '" + callee.name +
                                                           "' requires address-space specialization"};
                                    }
                                }
                                if (!operation.results.empty() &&
                                    value_nodes.contains(operation.results.front()) &&
                                    return_nodes[callee_index->second].has_value()) {
                                    std::vector<ir::Operand> shifted(
                                        operation.operands.begin() + 1,
                                        operation.operands.end());
                                    pending_call_results.push_back(PendingCallResult{
                                        function_index, callee_index->second,
                                        value_nodes.at(operation.results.front()),
                                        std::move(shifted)});
                                }
                            }
                            if (comma == std::string_view::npos) break;
                            list.remove_prefix(comma + 1);
                        }
                    }
                }
                if (operation.opcode == ir::OpCode::kCall) {
                    const auto callee_name = operation.attributes.find("callee");
                    const auto callee_index =
                        callee_name == operation.attributes.end()
                            ? function_indices.end()
                            : function_indices.find(callee_name->second);
                    if (callee_index != function_indices.end()) {
                        ir::Function& callee = module->functions[callee_index->second];
                        const std::size_t count =
                            std::min(operation.operands.size(), callee.arguments.size());
                        for (std::size_t i = 0; i < count; ++i) {
                            if (!callee.arguments[i].type.is_pointer()) continue;
                            if (!constrain_operand(
                                    value_nodes.at(callee.arguments[i].value),
                                    operation.operands[i])) {
                                return {false, "device helper '" + callee.name +
                                                   "' requires address-space specialization"};
                            }
                        }
                        if (!operation.results.empty() &&
                            value_nodes.contains(operation.results.front()) &&
                            return_nodes[callee_index->second].has_value()) {
                            pending_call_results.push_back(PendingCallResult{
                                function_index, callee_index->second,
                                value_nodes.at(operation.results.front()),
                                operation.operands});
                        }
                    }
                }
                if (operation.opcode == ir::OpCode::kReturn &&
                    return_nodes[function_index].has_value() &&
                    !operation.operands.empty() &&
                    !constrain_operand(*return_nodes[function_index],
                                       operation.operands.front())) {
                    return {false, "return merges incompatible pointer address spaces in '" +
                                       function.name + "'"};
                }
            }
            const ir::Operation& terminator = block.operations.back();
            for (const ir::Successor& successor : terminator.successors) {
                ir::BasicBlock* target = function.find_block(successor.block);
                if (target == nullptr) continue;
                const std::size_t count =
                    std::min(successor.arguments.size(), target->arguments.size());
                for (std::size_t i = 0; i < count; ++i) {
                    if (!target->arguments[i].type.is_pointer() ||
                        !value_nodes.contains(successor.arguments[i])) {
                        continue;
                    }
                    if (function.generic_null_pointer_values.contains(
                            successor.arguments[i])) {
                        constraints.flow(value_nodes.at(target->arguments[i].value),
                                         value_nodes.at(successor.arguments[i]));
                    } else {
                        constraints.flow(value_nodes.at(successor.arguments[i]),
                                         value_nodes.at(target->arguments[i].value));
                    }
                }
            }
        }
    }

    // Field ownership needs propagated storage masks, but propagating the main
    // graph here would leak call-site masks into its later specialization pass.
    auto field_storage_constraints = constraints;
    if (!field_storage_constraints.solve()) {
        constraints = field_storage_constraints;
        return {false, flow_conflict()};
    }
    std::unordered_set<ir::ValueId> private_helper_field_loads;
    const auto make_private_fields = [&] { return PrivateRecordFieldProof(*module,
        [&](const ir::Operand& operand) -> std::uint8_t {
            if (operand.kind == ir::OperandKind::kValue && value_nodes.contains(operand.value))
                return field_storage_constraints.mask(value_nodes.at(operand.value));
            if (operand.type.is_pointer() && operand.type.address_space != ir::AddressSpace::kNone)
                return std::uint8_t(1u << unsigned(operand.type.address_space));
            return 0;
        },
        [&](ir::ValueId loaded, const ir::Operand& source) {
            return constrain_operand(value_nodes.at(loaded), source);
        },
        [&](ir::ValueId loaded) {
            return constraints.seed(value_nodes.at(loaded), ir::AddressSpace::kDevice);
        }); };
    auto private_fields = make_private_fields();
    if (const auto error = private_fields.run(private_helper_field_loads)) {
        if (context_rounds && private_fields.failed_function) {
            auto context_proof = make_private_fields();
            const auto contexts = context_proof.zero_contexts(*private_fields.failed_function);
            if (detail::specialize_record_contexts(*module, contexts)) {
                prune_functions_unreachable_from_kernels(module);
                const auto checked = ir::verify(*module);
                if (!checked.ok) return {false, "record-context specialization produced invalid IR: " +
                    (checked.diagnostics.empty() ? std::string{} : checked.diagnostics.front().message)};
                return resolve_generic_address_spaces(module, context_rounds - 1);
            }
        }
        return {false, *error};
    }

    // CUDA permits generic pointers to be stored in ordinary structs. Connect
    // pointer loads and stores through an exact base+constant-offset memory slot.
    // The base uses the already unified interprocedural pointer component, so a
    // field initialized in a constructor is visible to a method called later on
    // the same object without relying on source-level type names.
    std::unordered_map<std::string, std::size_t> pointer_memory_slots;
    std::unordered_map<std::size_t, std::vector<std::size_t>>
        pointer_memory_slot_address_nodes;
    std::unordered_set<std::size_t> pointer_memory_slots_with_stores;
    // Accesses at byte offset zero of an address, and address nodes that are a
    // nonzero or unknown distance from what they were computed from.
    std::vector<std::pair<std::size_t, ir::Operand>> object_start_stores;
    struct ObjectStartLoad {
        std::size_t address = 0;
        std::size_t loaded = 0;
        std::optional<std::size_t> slot;
    };
    std::vector<ObjectStartLoad> object_start_loads;
    std::unordered_set<std::size_t> displaced_addresses;
    for (const ir::Function& function : module->functions) {
        for (const auto& [value, provenance] : function.pointer_provenance) {
            const auto node = value_nodes.find(value);
            if (node != value_nodes.end() && provenance.known_byte_offset != 0)
                displaced_addresses.insert(node->second);
        }
    }
    const auto object_start = [&](const ir::Operand& address) -> std::optional<std::size_t> {
        if (address.kind != ir::OperandKind::kValue) return std::nullopt;
        const auto node = value_nodes.find(address.value);
        if (node == value_nodes.end() || displaced_addresses.contains(node->second))
            return std::nullopt;
        return node->second;
    };
    for (ir::Function& function : module->functions) {
        auto slot_for = [&](const ir::Operand& address) -> std::optional<std::size_t> {
            if (address.kind != ir::OperandKind::kValue ||
                !value_nodes.contains(address.value)) {
                return std::nullopt;
            }
            const auto provenance = function.pointer_provenance.find(address.value);
            if (provenance == function.pointer_provenance.end() ||
                provenance->second.base_kind == ir::PointerBaseKind::kUnknown ||
                (!provenance->second.known_layout_offset.has_value() &&
                 !provenance->second.known_byte_offset.has_value())) {
                return std::nullopt;
            }
            const std::int64_t slot_offset =
                provenance->second.known_layout_offset.has_value()
                    ? *provenance->second.known_layout_offset
                    : *provenance->second.known_byte_offset;
            const std::string key =
                (provenance->second.memory_layout.empty()
                     ? "root:" + std::to_string(
                                     constraints.find(value_nodes.at(address.value)))
                     : "layout:" + provenance->second.memory_layout) +
                ":" + std::to_string(slot_offset);
            const auto existing = pointer_memory_slots.find(key);
            const std::size_t node = existing != pointer_memory_slots.end()
                                         ? existing->second
                                         : constraints.add_node();
            if (existing == pointer_memory_slots.end()) {
                constraints.mark_polymorphic(node);
                pointer_memory_slots.emplace(key, node);
            }
            pointer_memory_slot_address_nodes[node].push_back(
                value_nodes.at(address.value));
            return node;
        };
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (operation.opcode == ir::OpCode::kStore &&
                    operation.operands.size() >= 2 &&
                    operation.operands[1].type.is_pointer()) {
                    const auto slot = slot_for(operation.operands[0]);
                    if (slot.has_value() &&
                        !constrain_operand(*slot, operation.operands[1])) {
                        return {false, "pointer field stores incompatible concrete address spaces in '" +
                                           function.name + "'"};
                    }
                    if (slot.has_value()) {
                        pointer_memory_slots_with_stores.insert(*slot);
                    }
                    if (const auto address = object_start(operation.operands[0]))
                        object_start_stores.emplace_back(*address, operation.operands[1]);
                } else if (operation.opcode == ir::OpCode::kLoad &&
                           !operation.results.empty() &&
                           !operation.result_types.empty() &&
                           operation.result_types.front().is_pointer() &&
                           !operation.operands.empty()) {
                    // These reads have exact caller-object proofs. An unrelated
                    // type-layout/default slot must not add another producer.
                    if (private_helper_field_loads.contains(operation.results.front())) continue;
                    const auto slot = slot_for(operation.operands[0]);
                    const std::size_t loaded = value_nodes.at(operation.results.front());
                    // A load the importer already resolved needs no other source.
                    const bool resolved =
                        concrete_value_spaces.contains(operation.results.front());
                    const auto address = object_start(operation.operands[0]);
                    if (address && !resolved) {
                        object_start_loads.push_back({*address, loaded, slot});
                    } else if (slot.has_value()) {
                        constraints.flow(*slot, loaded);
                    }
                }
            }
        }
    }

    // LLVM accesses the first field of an object through the object's own
    // address, with no GEP to name its layout, so the slots above miss a store
    // in a caller and a load in a helper. Without this link the load looks as
    // if nothing ever stored to it and takes the device default below.
    if (!object_start_loads.empty()) {
        std::unordered_map<std::size_t, std::vector<std::size_t>> sources;
        for (const auto& [source, target] : constraints.flows()) sources[target].push_back(source);
        const auto same_addresses = [&](std::size_t address) {
            std::unordered_set<std::size_t> visited;
            std::vector<std::size_t> pending = {address};
            while (!pending.empty()) {
                const std::size_t node = pending.back();
                pending.pop_back();
                if (!visited.insert(node).second || displaced_addresses.contains(node)) continue;
                const auto found = sources.find(node);
                if (found != sources.end())
                    pending.insert(pending.end(), found->second.begin(), found->second.end());
            }
            return visited;
        };
        std::unordered_map<std::size_t, std::vector<std::size_t>> stores_by_address;
        for (std::size_t i = 0; i < object_start_stores.size(); ++i)
            for (const std::size_t node : same_addresses(object_start_stores[i].first))
                stores_by_address[node].push_back(i);
        for (const ObjectStartLoad& load : object_start_loads) {
            std::unordered_set<std::size_t> linked;
            bool every_object_stored = true;
            for (const std::size_t node : same_addresses(load.address)) {
                const auto stores = stores_by_address.find(node);
                if (stores == stores_by_address.end()) {
                    if (!sources.contains(node) || displaced_addresses.contains(node))
                        every_object_stored = false;
                    continue;
                }
                for (const std::size_t store : stores->second) {
                    if (linked.insert(store).second &&
                        !constrain_operand(load.loaded, object_start_stores[store].second)) {
                        return {false, "pointer field stores incompatible concrete address spaces"};
                    }
                }
            }
            // An object nothing here stores to was filled in by the host. Its
            // slot, or an empty node, brings in the device default.
            const bool slot_has_stores =
                load.slot.has_value() && pointer_memory_slots_with_stores.contains(*load.slot);
            if (load.slot.has_value() && (slot_has_stores || !every_object_stored)) {
                constraints.flow(*load.slot, load.loaded);
            } else if (!linked.empty() && !every_object_stored) {
                constraints.flow(constraints.add_node(), load.loaded);
            }
        }
    }

    // Per-call-site result typing. A helper whose pointer return is one of its
    // own pointer arguments -- `T& operator+=(T& a, const T& b) { ...; return a; }`
    // -- is called with a local object at one site and a device object at
    // another. Flowing the callee's merged return into every call result would
    // type each result as a mixed pointer, which callers cannot use. Instead
    // the result at each site flows from that site's own operand, so it takes
    // exactly the space the caller passed; the callee itself becomes a set of
    // address-space clones, each returning its own space. Which arguments a
    // return derives from is found by walking the flow graph backwards from
    // the return node and stopping at the function's arguments, and it must be
    // known for a callee before any of its callers is processed, so functions
    // go in call-graph post-order (the call graph is verified acyclic).
    std::vector<std::vector<std::size_t>> return_derived_arguments(module->functions.size());
    std::vector<bool> return_has_non_argument_origin(module->functions.size(), false);
    {
        std::vector<std::vector<std::size_t>> pending_by_caller(module->functions.size());
        for (std::size_t i = 0; i < pending_call_results.size(); ++i) {
            pending_by_caller[pending_call_results[i].caller].push_back(i);
        }
        std::vector<std::vector<std::size_t>> callees_of(module->functions.size());
        for (std::size_t i = 0; i < module->functions.size(); ++i) {
            for (const ir::BasicBlock& block : module->functions[i].blocks) {
                for (const ir::Operation& operation : block.operations) {
                    std::vector<std::string> names;
                    if (operation.opcode == ir::OpCode::kCall) {
                        const auto callee = operation.attributes.find("callee");
                        if (callee != operation.attributes.end())
                            names.push_back(callee->second);
                    } else if (operation.opcode == ir::OpCode::kIndirectCall) {
                        if (const auto callees = operation.attributes.find("callees");
                            callees != operation.attributes.end()) {
                            std::size_t begin = 0;
                            while (begin <= callees->second.size()) {
                                const std::size_t comma = callees->second.find(',', begin);
                                const std::size_t end = comma == std::string::npos
                                                            ? callees->second.size()
                                                            : comma;
                                if (end > begin)
                                    names.push_back(callees->second.substr(begin, end - begin));
                                if (comma == std::string::npos) break;
                                begin = comma + 1;
                            }
                        }
                    }
                    for (const std::string& name : names) {
                        const auto found = function_indices.find(name);
                        if (found != function_indices.end())
                            callees_of[i].push_back(found->second);
                    }
                }
            }
        }
        std::vector<std::size_t> post_order;
        std::vector<std::uint8_t> visit_state(module->functions.size(), 0);
        for (std::size_t root = 0; root < module->functions.size(); ++root) {
            if (visit_state[root] != 0) continue;
            std::vector<std::pair<std::size_t, std::size_t>> stack = {{root, 0}};
            visit_state[root] = 1;
            while (!stack.empty()) {
                auto& [index, next] = stack.back();
                if (next < callees_of[index].size()) {
                    const std::size_t callee = callees_of[index][next++];
                    if (visit_state[callee] == 0) {
                        visit_state[callee] = 1;
                        stack.emplace_back(callee, 0);
                    }
                    continue;
                }
                visit_state[index] = 2;
                post_order.push_back(index);
                stack.pop_back();
            }
        }

        std::vector<std::vector<std::size_t>> predecessors(constraints.size());
        std::size_t indexed_flows = 0;
        const auto index_new_flows = [&] {
            const auto& flows = constraints.flows();
            for (; indexed_flows < flows.size(); ++indexed_flows) {
                predecessors[flows[indexed_flows].second].push_back(flows[indexed_flows].first);
            }
        };

        for (const std::size_t function_index : post_order) {
            ir::Function& function = module->functions[function_index];
            for (const std::size_t pending_index : pending_by_caller[function_index]) {
                const PendingCallResult& pending = pending_call_results[pending_index];
                const std::vector<std::size_t>& derived = return_derived_arguments[pending.callee];
                if (derived.empty()) {
                    constraints.flow(*return_nodes[pending.callee], pending.result_node);
                    continue;
                }
                for (const std::size_t argument_index : derived) {
                    if (argument_index >= pending.operands.size() ||
                        !pending.operands[argument_index].type.is_pointer()) {
                        continue;
                    }
                    if (!constrain_operand(pending.result_node, pending.operands[argument_index])) {
                        return {false, "device helper '" +
                                           module->functions[pending.callee].name +
                                           "' returns a pointer of a conflicting concrete address space"};
                    }
                }
                if (return_has_non_argument_origin[pending.callee]) {
                    constraints.flow(*return_nodes[pending.callee], pending.result_node);
                }
            }
            if (!return_nodes[function_index].has_value()) continue;
            index_new_flows();
            std::unordered_map<std::size_t, std::size_t> argument_nodes;
            for (std::size_t i = 0; i < function.arguments.size(); ++i) {
                if (function.arguments[i].type.is_pointer() &&
                    value_nodes.contains(function.arguments[i].value)) {
                    argument_nodes[value_nodes.at(function.arguments[i].value)] = i;
                }
            }
            std::unordered_set<std::size_t> visited;
            std::vector<std::size_t> stack = {*return_nodes[function_index]};
            bool non_argument_origin = false;
            while (!stack.empty()) {
                const std::size_t node = stack.back();
                stack.pop_back();
                if (!visited.insert(node).second) continue;
                if (const auto argument = argument_nodes.find(node);
                    argument != argument_nodes.end()) {
                    return_derived_arguments[function_index].push_back(argument->second);
                    continue;
                }
                // A seeded node is a concrete origin (an alloca, a symbol, a
                // stored value); a node with no producer at all is a
                // host-supplied or null component. Neither is an argument.
                if (constraints.mask(node) != 0 || predecessors[node].empty()) {
                    non_argument_origin = true;
                }
                for (const std::size_t predecessor : predecessors[node]) {
                    stack.push_back(predecessor);
                }
            }
            std::sort(return_derived_arguments[function_index].begin(),
                      return_derived_arguments[function_index].end());
            return_has_non_argument_origin[function_index] = non_argument_origin;
        }
    }

    if (!constraints.solve()) return {false, flow_conflict()};
    for (const auto loaded : private_helper_field_loads) {
        if (!constraints.space(value_nodes.at(loaded)))
            return {false, "private helper pointer field proof: unresolved or conflicting pointee spaces across call sites"};
    }

    // Totality rule. After the fixed point, a pointer component that no
    // concrete producer in the reachable module flows into can only hold an
    // address the host supplied -- a kernel-argument buffer, or a pointer field
    // the host filled in, which on Metal is always `device` -- or be null, or
    // be dead. `device` is therefore the unique sound default, and applying
    // it makes the legalizer total for well-formed CUDA instead of refusing
    // the program. Nothing that compiled before changes meaning: a component
    // with an empty mask never reached emission.
    //
    // The old special case -- a storeless pointer field read only through
    // device-resident aggregates (Warp's array_t, cuDNN-style descriptors) --
    // is the most common instance and is subsumed. It also covers the same
    // field read through a private, by-value copy of the aggregate, which the
    // special case could not seed and therefore refused, and device helpers
    // that nothing calls, whose reference parameters never receive a flow.
    std::vector<std::size_t> defaulted_nodes;
    for (std::size_t node = 0; node < constraints.size(); ++node) {
        if (constraints.find(node) == node && constraints.mask(node) == 0) {
            constraints.seed(node, ir::AddressSpace::kDevice);
            defaulted_nodes.push_back(node);
        }
    }
    if (!defaulted_nodes.empty() && !constraints.solve()) {
        return {false,
                "a pointer with no in-module producer (defaulted to device memory) "
                "reaches a conflicting concrete address space"};
    }
    // Propagate constant origins once over the same directional graph used for
    // address spaces. Each node gains at most two bits, bounding work by graph
    // size rather than retracing every helper conversion independently.
    const unsigned device_mask = 1U << static_cast<unsigned>(ir::AddressSpace::kDevice);
    const unsigned constant_mask = 1U << static_cast<unsigned>(ir::AddressSpace::kConstant);
    std::vector<std::vector<std::size_t>> origin_users(constraints.size());
    std::vector<bool> has_constant_predecessor(constraints.size(), false);
    for (const auto& [source, target] : constraints.flows()) {
        if ((constraints.mask(source) & constant_mask) && (constraints.mask(target) & constant_mask)) {
            origin_users[source].push_back(target);
            has_constant_predecessor[target] = true;
        }
    }
    std::vector<unsigned> origins(constraints.size(), 0);
    std::vector<std::size_t> pending_origins;
    for (std::size_t node = 0; node < constraints.size(); ++node) {
        if ((constraints.mask(node) & constant_mask) == 0) continue;
        origins[node] = constant_origins[node];
        if (!origins[node] && !has_constant_predecessor[node]) origins[node] = kOtherConstantOrigin;
        if (origins[node]) pending_origins.push_back(node);
    }
    while (!pending_origins.empty()) {
        const auto source = pending_origins.back();
        pending_origins.pop_back();
        for (const auto target : origin_users[source]) {
            const auto combined = origins[target] | origins[source];
            if (combined == origins[target]) continue;
            origins[target] = combined;
            pending_origins.push_back(target);
        }
    }
    for (const auto& function : module->functions) {
        for (const auto& block : function.blocks) {
            for (const auto& operation : block.operations) {
                if ((operation.opcode == ir::OpCode::kStore || operation.opcode == ir::OpCode::kAtomic) &&
                    !operation.operands.empty()) {
                    const auto& address = operation.operands.front();
                    const auto node = value_nodes.find(address.value);
                    if ((address.kind == ir::OperandKind::kValue && node != value_nodes.end() &&
                         (constraints.mask(node->second) & constant_mask)) ||
                        (address.type.is_pointer() && address.type.address_space == ir::AddressSpace::kConstant))
                        return {false, "write reaches read-only constant storage at " + operation.location.str()};
                }
                if (!operation.attributes.contains("ptx_global_address") || operation.results.empty()) continue;
                const auto node = value_nodes.find(operation.results.front());
                if (node == value_nodes.end()) continue;
                const auto spaces = constraints.mask(node->second);
                if ((spaces & ~(device_mask | constant_mask)) != 0)
                    return {false, "PTX global address conversion reaches non-global storage at " + operation.location.str()};
                if ((spaces & constant_mask) && origins[node->second] != kPromotedGlobalOrigin)
                    return {false, "PTX global address conversion has an unproven constant-storage origin at " + operation.location.str()};
            }
        }
    }

    if (!defaulted_nodes.empty() && std::getenv("CUMETAL_DEBUG_ADDRESS_SPACES") != nullptr) {
        const std::unordered_set<std::size_t> defaulted(defaulted_nodes.begin(),
                                                        defaulted_nodes.end());
        for (const ir::Function& function : module->functions) {
            const auto report = [&](ir::ValueId value, const char* what) {
                const auto node = value_nodes.find(value);
                if (node == value_nodes.end() || !defaulted.contains(node->second)) return;
                std::string detail;
                if (const auto provenance = function.pointer_provenance.find(value);
                    provenance != function.pointer_provenance.end()) {
                    detail = " layout='" + provenance->second.memory_layout + "' offset=" +
                             (provenance->second.known_byte_offset.has_value()
                                  ? std::to_string(*provenance->second.known_byte_offset)
                                  : std::string("unknown"));
                }
                std::fprintf(stderr, "cumetal: address space defaulted to device: %s %s value %u%s\n",
                             function.name.c_str(), what, static_cast<unsigned>(value),
                             detail.c_str());
            };
            for (const ir::FunctionArgument& argument : function.arguments) {
                report(argument.value, "argument");
            }
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::BlockArgument& argument : block.arguments) {
                    report(argument.value, "block argument");
                }
                for (const ir::Operation& operation : block.operations) {
                    for (const ir::ValueId result : operation.results) report(result, "result");
                }
            }
        }
        for (std::size_t function_index = 0; function_index < module->functions.size();
             ++function_index) {
            if (return_nodes[function_index].has_value() &&
                defaulted.contains(*return_nodes[function_index])) {
                std::fprintf(stderr, "cumetal: address space defaulted to device: %s return\n",
                             module->functions[function_index].name.c_str());
            }
        }
    }

    auto resolve_type = [&](ir::Function* function, ir::ValueId value, ir::Type* type,
                            std::string_view context) -> std::optional<std::string> {
        if (!type->is_pointer() || !value_nodes.contains(value)) return std::nullopt;
        if (const auto concrete = concrete_value_spaces.find(value);
            concrete != concrete_value_spaces.end()) {
            type->address_space = concrete->second;
            return std::nullopt;
        }
        const std::uint8_t mask = constraints.mask(value_nodes.at(value));
        const auto space = constraints.space(value_nodes.at(value));
        if (!space.has_value()) {
            if (mask != 0 && (mask & (mask - 1)) != 0) {
                type->address_space = ir::AddressSpace::kNone;
                function->mixed_pointer_address_spaces[value] = mask;
                return std::nullopt;
            }
            std::string detail;
            if (const auto provenance = function->pointer_provenance.find(value);
                provenance != function->pointer_provenance.end()) {
                detail = " (layout='" + provenance->second.memory_layout + "', offset=" +
                         (provenance->second.known_byte_offset.has_value()
                              ? std::to_string(*provenance->second.known_byte_offset)
                              : std::string("unknown")) +
                         ")";
            }
            return "internal: pointer component escaped address-space defaulting for " +
                   std::string(context) + " value " + std::to_string(value) + detail;
        }
        type->address_space = *space;
        return std::nullopt;
    };

    for (std::size_t function_index = 0; function_index < module->functions.size();
         ++function_index) {
        ir::Function& function = module->functions[function_index];
        if (return_nodes[function_index].has_value()) {
            const auto space = constraints.space(*return_nodes[function_index]);
            if (space.has_value()) {
                function.return_type.address_space = *space;
            } else {
                // The return carries more than one space. That is representable
                // exactly when it is one of the function's own mixed pointer
                // arguments handed back: each address-space clone then returns
                // the space it was specialized for, and every call site already
                // typed its result from the operand it passed.
                const std::uint8_t mask = constraints.mask(*return_nodes[function_index]);
                bool representable = !return_derived_arguments[function_index].empty() &&
                                     !return_has_non_argument_origin[function_index];
                for (const std::size_t argument_index :
                     return_derived_arguments[function_index]) {
                    const ir::ValueId argument = function.arguments[argument_index].value;
                    const std::uint8_t argument_mask =
                        constraints.mask(value_nodes.at(argument));
                    if (constraints.space(value_nodes.at(argument)).has_value() ||
                        (mask & ~argument_mask) != 0) {
                        representable = false;
                    }
                }
                if (!representable) {
                    return {false, "pointer return of '" + function.name +
                                       "' merges sources of different address spaces that no "
                                       "argument specialization can carry"};
                }
                function.mixed_pointer_return_spaces = mask;
                function.return_type.address_space = ir::AddressSpace::kNone;
            }
        }
        for (ir::FunctionArgument& argument : function.arguments) {
            if (const auto error = resolve_type(&function, argument.value, &argument.type,
                                                function.name + " argument")) {
                return {false, *error};
            }
        }
        for (ir::BasicBlock& block : function.blocks) {
            for (ir::BlockArgument& argument : block.arguments) {
                if (const auto error = resolve_type(&function, argument.value, &argument.type,
                                                    function.name + " block argument")) {
                    return {false, *error};
                }
            }
            for (ir::Operation& operation : block.operations) {
                for (std::size_t i = 0; i < operation.results.size(); ++i) {
                    if (i < operation.result_types.size()) {
                        if (const auto error = resolve_type(
                                &function, operation.results[i], &operation.result_types[i],
                                function.name + " result")) {
                            return {false, *error};
                        }
                    }
                }
                for (ir::Operand& operand : operation.operands) {
                    if (operand.kind == ir::OperandKind::kValue &&
                        value_nodes.contains(operand.value) && operand.type.is_pointer()) {
                        if (const auto concrete = concrete_value_spaces.find(operand.value);
                            concrete != concrete_value_spaces.end()) {
                            operand.type.address_space = concrete->second;
                            continue;
                        }
                        const auto space = constraints.space(value_nodes.at(operand.value));
                        if (!space.has_value()) {
                            const std::uint8_t mask =
                                constraints.mask(value_nodes.at(operand.value));
                            if (mask != 0 && (mask & (mask - 1)) != 0) {
                                operand.type.address_space = ir::AddressSpace::kNone;
                                function.mixed_pointer_address_spaces[operand.value] = mask;
                                continue;
                            }
                            return {false, "unresolved pointer operand address space in '" +
                                               function.name + "'"};
                        }
                        operand.type.address_space = *space;
                    }
                }
            }
        }
        if (function.kernel_abi.has_value()) {
            for (std::size_t i = 0;
                 i < function.arguments.size() &&
                 i < function.kernel_abi->arguments.size();
                 ++i) {
                if (function.arguments[i].type.is_pointer()) {
                    function.kernel_abi->arguments[i].type = function.arguments[i].type;
                    function.kernel_abi->arguments[i].address_space =
                        function.arguments[i].type.address_space;
                }
            }
        }
    }
    return {true, {}};
}

struct BuiltinUsage {
    bool thread_position = false;
    bool threadgroup_position = false;
    bool threads_per_threadgroup = false;
    bool threadgroups_per_grid = false;
    bool lane_id = false;
    bool device_clock = false;
    bool grid_barrier = false;
    bool cta_any = false;

    bool merge(const BuiltinUsage& other) {
        const BuiltinUsage before = *this;
        thread_position = thread_position || other.thread_position;
        threadgroup_position = threadgroup_position || other.threadgroup_position;
        threads_per_threadgroup = threads_per_threadgroup || other.threads_per_threadgroup;
        threadgroups_per_grid = threadgroups_per_grid || other.threadgroups_per_grid;
        lane_id = lane_id || other.lane_id;
        device_clock = device_clock || other.device_clock;
        grid_barrier = grid_barrier || other.grid_barrier;
        cta_any = cta_any || other.cta_any;
        return thread_position != before.thread_position ||
               threadgroup_position != before.threadgroup_position ||
               threads_per_threadgroup != before.threads_per_threadgroup ||
               threadgroups_per_grid != before.threadgroups_per_grid ||
               lane_id != before.lane_id ||
               device_clock != before.device_clock ||
               grid_barrier != before.grid_barrier || cta_any != before.cta_any;
    }
};

using BuiltinUsageMap = std::unordered_map<std::string, BuiltinUsage>;
using SharedUsageMap =
    std::unordered_map<std::string, std::vector<std::string>>;
using BarrierUsageMap = std::unordered_map<std::string, bool>;
using WideAtomicUsageMap = std::unordered_map<std::string, bool>;

std::string shared_parameter_name(std::string_view global) {
    return "cm_shared_" + sanitize_identifier(global);
}

void collect_msl_struct(const ir::Type& type, std::unordered_set<std::string>* seen,
                        std::vector<MslStruct>* structs) {
    for (const ir::Type& element : type.elements) {
        collect_msl_struct(element, seen, structs);
    }
    if (type.kind != ir::TypeKind::kAggregate || is_native_vector_aggregate(type)) return;
    const std::string name = aggregate_type_name(type);
    if (!seen->insert(name).second) return;
    MslStruct structure;
    structure.name = name;
    for (std::size_t i = 0; i < type.elements.size(); ++i) {
        // A pointer field holds an address whose space differs per instance
        // of the struct (a descriptor read from device memory or copied to a
        // local); one MSL field type cannot spell both. Store the raw 64-bit
        // address and reinterpret it at each extraction, which is exactly the
        // memory layout CUDA gives the field.
        structure.fields.push_back({
            .type = type.elements[i].is_pointer() ? MslType::uint(64)
                                                  : lower_type(type.elements[i]),
            .name = "field" + std::to_string(i),
        });
    }
    structs->push_back(std::move(structure));
}

std::vector<MslStruct> collect_msl_structs(const ir::Module& module) {
    std::unordered_set<std::string> seen;
    std::vector<MslStruct> structs;
    for (const ir::Function& function : module.functions) {
        collect_msl_struct(function.return_type, &seen, &structs);
        for (const ir::FunctionArgument& argument : function.arguments) {
            collect_msl_struct(argument.type, &seen, &structs);
        }
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::BlockArgument& argument : block.arguments) {
                collect_msl_struct(argument.type, &seen, &structs);
            }
            for (const ir::Operation& operation : block.operations) {
                for (const ir::Type& type : operation.result_types) {
                    collect_msl_struct(type, &seen, &structs);
                }
                for (const ir::Operand& operand : operation.operands) {
                    collect_msl_struct(operand.type, &seen, &structs);
                }
            }
        }
    }
    return structs;
}

BuiltinUsageMap analyze_builtin_usage(const ir::Module& module) {
    BuiltinUsageMap usage;
    for (const ir::Function& function : module.functions) {
        BuiltinUsage direct;
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                direct.thread_position = direct.thread_position ||
                                         operation.opcode == ir::OpCode::kMetalThreadPosition;
                direct.threadgroup_position = direct.threadgroup_position ||
                                              operation.opcode == ir::OpCode::kMetalThreadgroupPosition;
                direct.threads_per_threadgroup = direct.threads_per_threadgroup ||
                                                 operation.opcode == ir::OpCode::kMetalThreadsPerThreadgroup;
                direct.threadgroups_per_grid = direct.threadgroups_per_grid ||
                                               operation.opcode == ir::OpCode::kMetalThreadgroupsPerGrid;
                direct.lane_id = direct.lane_id ||
                                 operation.opcode == ir::OpCode::kMetalLaneId ||
                                 operation.opcode == ir::OpCode::kMetalShuffle ||
                                 operation.opcode == ir::OpCode::kMetalBallot ||
                                 operation.opcode == ir::OpCode::kMetalVote;
                if (operation.opcode == ir::OpCode::kCall) {
                    const auto callee = operation.attributes.find("callee");
                    if (callee != operation.attributes.end() &&
                        callee->second == "cm_device_clock") {
                        direct.device_clock = true;
                    }
                    if (callee != operation.attributes.end() && cumetal::metal::is_cta_reduction_callee(callee->second)) {
                        direct.cta_any = true;
                        direct.thread_position = true;
                    }
                    if (callee != operation.attributes.end() &&
                        callee->second == "cm_grid_sync") {
                        direct.grid_barrier = true;
                        direct.thread_position = true;
                        direct.threadgroups_per_grid = true;
                    }
                }
            }
        }
        usage[function.name] = direct;
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (const ir::Function& function : module.functions) {
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::Operation& operation : block.operations) {
                    if (operation.opcode != ir::OpCode::kCall ||
                        operation.attributes.contains("builtin")) {
                        continue;
                    }
                    const auto callee = operation.attributes.find("callee");
                    if (callee == operation.attributes.end()) continue;
                    const auto callee_usage = usage.find(callee->second);
                    if (callee_usage != usage.end()) {
                        changed = usage[function.name].merge(callee_usage->second) || changed;
                    }
                }
            }
        }
    }
    return usage;
}

SharedUsageMap analyze_shared_usage(const ir::Module& module) {
    SharedUsageMap usage;
    // A shared-memory spill variant names __shared__ globals through device
    // pointers, so a symbol is shared when it names a threadgroup global.
    std::unordered_set<std::string> shared_globals;
    for (const ir::GlobalThreadgroup& global : module.global_threadgroups) {
        shared_globals.insert(global.name);
    }
    for (const ir::Function& function : module.functions) {
        std::unordered_set<std::string> direct;
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                for (const ir::Operand& operand : operation.operands) {
                    if (operand.kind == ir::OperandKind::kSymbol &&
                        operand.type.is_pointer() &&
                        (operand.type.address_space == ir::AddressSpace::kThreadgroup ||
                         shared_globals.contains(operand.text))) {
                        direct.insert(operand.text);
                    }
                }
            }
        }
        usage[function.name] = {direct.begin(), direct.end()};
        std::sort(usage[function.name].begin(), usage[function.name].end());
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (const ir::Function& function : module.functions) {
            std::unordered_set<std::string> merged(
                usage[function.name].begin(), usage[function.name].end());
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::Operation& operation : block.operations) {
                    if (operation.opcode != ir::OpCode::kCall) continue;
                    const auto callee = operation.attributes.find("callee");
                    if (callee == operation.attributes.end() ||
                        !usage.contains(callee->second)) {
                        continue;
                    }
                    merged.insert(usage[callee->second].begin(),
                                  usage[callee->second].end());
                }
            }
            std::vector<std::string> next(merged.begin(), merged.end());
            std::sort(next.begin(), next.end());
            if (next != usage[function.name]) {
                usage[function.name] = std::move(next);
                changed = true;
            }
        }
    }
    return usage;
}

BarrierUsageMap analyze_barrier_usage(const ir::Module& module) {
    BarrierUsageMap usage;
    for (const ir::Function& function : module.functions) {
        bool direct = false;
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                direct = direct || operation.opcode == ir::OpCode::kMetalBarrier ||
                    (operation.opcode == ir::OpCode::kCall && operation.attributes.contains("callee") &&
                     cumetal::metal::is_cta_reduction_callee(operation.attributes.at("callee")));
            }
        }
        usage[function.name] = direct;
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (const ir::Function& function : module.functions) {
            if (usage[function.name]) continue;
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::Operation& operation : block.operations) {
                    if (operation.opcode != ir::OpCode::kCall) continue;
                    const auto callee = operation.attributes.find("callee");
                    if (callee != operation.attributes.end() &&
                        usage.contains(callee->second) && usage.at(callee->second)) {
                        usage[function.name] = true;
                        changed = true;
                        break;
                    }
                }
                if (usage[function.name]) break;
            }
        }
    }
    return usage;
}

WideAtomicUsageMap analyze_wide_atomic_usage(const ir::Module& module) {
    WideAtomicUsageMap usage;
    for (const ir::Function& function : module.functions) {
        bool direct = false;
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                direct = direct || is_lock_backed_f64_add(operation) ||
                         (operation.opcode == ir::OpCode::kMetalAtomic &&
                          operation.attributes.contains("lock_backed")) ||
                         (operation.opcode == ir::OpCode::kMetalAtomic &&
                          operation.result_types.size() == 1 &&
                          operation.result_types.front().kind ==
                              ir::TypeKind::kInteger &&
                          operation.result_types.front().bit_width == 64);
            }
        }
        usage[function.name] = direct;
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (const ir::Function& function : module.functions) {
            if (usage[function.name]) continue;
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::Operation& operation : block.operations) {
                    if (operation.opcode != ir::OpCode::kCall) continue;
                    const auto callee = operation.attributes.find("callee");
                    if (callee != operation.attributes.end() &&
                        usage.contains(callee->second) && usage.at(callee->second)) {
                        usage[function.name] = true;
                        changed = true;
                        break;
                    }
                }
                if (usage[function.name]) break;
            }
        }
    }
    return usage;
}

struct AstLowerer {
    const ir::Module& module;
    const ir::Function& function;
    const BuiltinUsageMap& builtin_usage;
    const SharedUsageMap& shared_usage;
    const WideAtomicUsageMap& wide_atomic_usage;
    const std::unordered_set<std::string>& guarded_trap_helpers;
    LowerToMslResult result;
    MslFunction output;
    std::unordered_map<ir::ValueId, MslExpr> values;
    std::unordered_map<ir::ValueId, MslExpr> mixed_pointer_tags;
    std::unordered_set<ir::ValueId> declared_block_arguments;
    std::unordered_map<ir::BlockId, std::size_t> block_indices;
    std::vector<std::vector<std::size_t>> predecessors;
    // One bit per block. Dominance is solved by intersecting whole rows, which
    // has to stay cheap: unrolled kernels reach tens of thousands of blocks.
    class BlockSet {
    public:
        BlockSet() = default;
        BlockSet(std::size_t count, bool value)
            : count_(count), words_((count + 63) / 64, value ? ~std::uint64_t{0} : 0) {}
        std::size_t size() const { return count_; }
        bool operator[](std::size_t i) const { return (words_[i / 64] >> (i % 64)) & 1; }
        void insert(std::size_t i) { words_[i / 64] |= std::uint64_t{1} << (i % 64); }
        void intersect(const BlockSet& other) {
            for (std::size_t w = 0; w < words_.size(); ++w) words_[w] &= other.words_[w];
        }
        bool operator==(const BlockSet&) const = default;

    private:
        std::size_t count_ = 0;
        std::vector<std::uint64_t> words_;
    };
    std::vector<BlockSet> dominators;
    std::vector<BlockSet> postdominators;
    std::unordered_set<ir::BlockId> emitted;
    std::unordered_set<ir::BlockId> region_stack;
    struct LoopEscapeContext {
        std::size_t enclosing_header_index;
        MslExpr continue_enclosing;
    };
    std::vector<LoopEscapeContext> loop_escape_stack;
    struct DeferredLoopExits {
        std::size_t header;
        std::map<std::size_t, unsigned> targets;
        MslExpr selector;
    };
    std::vector<DeferredLoopExits> deferred_loop_exits;
    std::size_t wmma_counter = 0;
    bool needs_thread_position = false;
    bool needs_threadgroup_position = false;
    bool needs_threads_per_threadgroup = false;
    bool needs_threadgroups_per_grid = false;
    bool needs_lane_id = false;
    bool needs_wide_atomic_lock_bank = false;
    bool reports_traps = false;
    bool needs_device_clock = false;
    bool needs_grid_barrier = false;
    bool needs_cta_any = false;
    bool cfg_dispatcher_mode = false;
    std::optional<bool> has_device_fence;
    bool predeclared_ssa_storage = false;
    bool force_cfg_dispatcher = false;
    bool barrier_in_call_graph = false;
    bool trap_guarded = false;
    // Whether this guarded function polls the trap status so a cancelling trap
    // stops it; report-only traps (TrapCallGraph::polling) need no polling.
    bool trap_polls = true;
    std::size_t edge_temporary_index = 0;
    std::size_t loop_escape_index = 0;
    std::optional<ir::AddressSpace> pointer_specialization;
    // A shared-memory spill variant (shared_spill.h): its __shared__ storage
    // is a slice of a device buffer, so shared pointers are device pointers.
    bool shared_spill = false;
    // Space of the pointers that carry __shared__ storage in this function.
    MslAddressSpace shared_space() const {
        return shared_spill ? MslAddressSpace::kDevice : MslAddressSpace::kThreadgroup;
    }

    AstLowerer(const ir::Module& input_module, const ir::Function& input_function,
               const BuiltinUsageMap& input_builtin_usage,
               const SharedUsageMap& input_shared_usage,
               const WideAtomicUsageMap& input_wide_atomic_usage,
               const std::unordered_set<std::string>& input_guarded_trap_helpers,
               bool input_trap_guarded,
               bool force_dispatcher = false,
               std::optional<ir::AddressSpace> specialization = std::nullopt,
               bool has_barrier = false)
        : module(input_module),
          function(input_function),
          builtin_usage(input_builtin_usage),
          shared_usage(input_shared_usage),
          wide_atomic_usage(input_wide_atomic_usage),
          guarded_trap_helpers(input_guarded_trap_helpers),
          force_cfg_dispatcher(force_dispatcher),
          barrier_in_call_graph(has_barrier),
          trap_guarded(input_trap_guarded),
          pointer_specialization(specialization) {
        const BuiltinUsage& required = builtin_usage.at(function.name);
        needs_thread_position = required.thread_position;
        needs_threadgroup_position = required.threadgroup_position;
        needs_threads_per_threadgroup = required.threads_per_threadgroup;
        needs_threadgroups_per_grid = required.threadgroups_per_grid;
        needs_lane_id = required.lane_id;
        needs_device_clock = required.device_clock;
        needs_grid_barrier = required.grid_barrier;
        needs_cta_any = required.cta_any;
        needs_wide_atomic_lock_bank = wide_atomic_usage.at(function.name);
        shared_spill = is_shared_spill_function(function.name);
    }

    bool fail(const ir::Operation* operation, std::string message) {
        if (operation != nullptr && !operation->location.str().empty()) {
            message = operation->location.str() + ": " + message;
        }
        result.error = std::move(message);
        return false;
    }

    bool is_mixed_pointer(ir::ValueId value) const {
        return function.mixed_pointer_address_spaces.contains(value);
    }

    MslType lower_value_type(ir::ValueId value, const ir::Type& type) const {
        if (!type.is_pointer() || !is_mixed_pointer(value)) return lower_type(type);
        if (pointer_specialization.has_value()) {
            ir::Type specialized = type;
            specialized.address_space = *pointer_specialization;
            return lower_type(specialized);
        }
        return MslType::uint(64);
    }

    MslType lower_result_type(const ir::Operation& operation,
                              std::size_t index = 0) const {
        if (index >= operation.results.size() || index >= operation.result_types.size()) {
            return MslType::void_type();
        }
        return lower_value_type(operation.results[index], operation.result_types[index]);
    }

    std::string specialized_callee(std::string_view callee,
                                   ir::AddressSpace space) const {
        std::string suffix;
        switch (space) {
            case ir::AddressSpace::kDevice: suffix = "__cm_device"; break;
            case ir::AddressSpace::kConstant: suffix = "__cm_constant"; break;
            case ir::AddressSpace::kThreadgroup: suffix = "__cm_threadgroup"; break;
            case ir::AddressSpace::kPrivate: suffix = "__cm_thread"; break;
            case ir::AddressSpace::kNone: suffix = "__cm_generic"; break;
        }
        return std::string(callee) + suffix;
    }

    // __threadfence() orders plain accesses for other blocks: a block stores a
    // value, fences, and sets a flag that another block polls. Metal keeps an
    // ordinary device access coherent only within its threadgroup, so the other
    // block could see the flag and still read the old value.
    MslType memory_access_pointer(const MslType& pointee, MslAddressSpace address_space) {
        if (!has_device_fence.has_value()) {
            has_device_fence = std::any_of(
                function.blocks.begin(), function.blocks.end(), [](const ir::BasicBlock& block) {
                    return std::any_of(block.operations.begin(), block.operations.end(),
                                       [](const ir::Operation& operation) {
                                           return operation.opcode == ir::OpCode::kMetalFence &&
                                                  operation.memory_scope !=
                                                      ir::MemoryScope::kThreadgroup;
                                       });
                });
        }
        MslType pointer = MslType::pointer(pointee, address_space);
        pointer.device_coherent = address_space == MslAddressSpace::kDevice && *has_device_fence;
        return pointer;
    }

    // A literal prints as a signed int. One unsigned operand makes an operation
    // unsigned, but two literals have none, and a shift takes the type of its
    // left side alone: `-8 >> n` would shift arithmetically and `-1 < 1` hold.
    static MslExpr unsigned_constant_operand(const ir::Operation& operation,
                                             const MslExpr& left, const MslExpr& right) {
        const ir::Type& type = operation.operands.front().type;
        const bool shift = operation.opcode == ir::OpCode::kShiftLeft ||
                           operation.opcode == ir::OpCode::kShiftRight;
        if (type.kind != ir::TypeKind::kInteger || !type.is_scalar() || type.bit_width < 32 ||
            !std::holds_alternative<MslLiteral>(left->value) ||
            (!shift && !std::holds_alternative<MslLiteral>(right->value)))
            return left;
        return MslExpression::cast(MslType::uint(type.bit_width), left);
    }

    MslExpr expression_for(const ir::Operand& operand) {
        if (operand.kind == ir::OperandKind::kValue) {
            const auto value = values.find(operand.value);
            if (value != values.end()) {
                const MslType expected =
                    lower_value_type(operand.value, operand.type);
                // LLVM opaque pointers may acquire a more precise pointee on a
                // GEP definition than on a PHI/block argument which carries the
                // same address.  Metal C++ does distinguish those pointee types,
                // so make the otherwise implicit LLVM pointer reinterpretation
                // explicit at the use rather than emitting an ill-typed loop
                // initializer or comparison.
                if (!(value->second->type == expected) &&
                    value->second->type.kind == MslTypeKind::kPointer &&
                    expected.kind == MslTypeKind::kPointer &&
                    value->second->type.address_space == expected.address_space) {
                    return MslExpression::cast(expected, value->second, true);
                }
                return value->second;
            }
            return MslExpression::identifier(
                value_name(operand.value),
                lower_value_type(operand.value, operand.type));
        }
        if (operand.kind == ir::OperandKind::kSymbol) {
            const bool names_shared_global =
                shared_spill && operand.type.is_pointer() &&
                std::any_of(module.global_threadgroups.begin(), module.global_threadgroups.end(),
                            [&](const ir::GlobalThreadgroup& global) {
                                return global.name == operand.text;
                            });
            if (operand.type.is_pointer() &&
                (operand.type.address_space == ir::AddressSpace::kThreadgroup ||
                 names_shared_global)) {
                MslType type = lower_type(operand.type);
                if (shared_spill) type.address_space = MslAddressSpace::kDevice;
                return MslExpression::identifier(shared_parameter_name(operand.text), type);
            }
            return MslExpression::identifier(operand.text, lower_type(operand.type));
        }
        std::string spelling = operand.text == "null" ? "nullptr" : operand.text;
        if (operand.type.is_pointer()) {
            const MslType pointer_type = lower_type(operand.type);
            if (spelling == "nullptr") {
                return MslExpression::literal("nullptr", pointer_type);
            }
            // PTX pointer values occupy 64-bit registers, and Rust uses
            // nonzero dangling addresses for empty slices. The IR has already
            // established the pointer type and concrete address space; carry
            // those exact address bits into Metal instead of printing an
            // untyped C++ integer in a pointer expression.
            const MslExpr address = MslExpression::cast(
                MslType::uint(64),
                MslExpression::literal(std::move(spelling), MslType::uint(64)));
            return MslExpression::cast(pointer_type, address, true);
        }
        // `0f`/`0d` spell a raw bit pattern, and PTX puts them in `.b32`/`.b64`
        // bit containers as readily as in float registers. Keying the rewrite
        // on a float operand type let a container-typed literal through
        // verbatim, and `v12 = 0d0000000000000000;` is an octal constant to the
        // Metal compiler, not a double.
        const bool scalar_operand = operand.type.kind == ir::TypeKind::kFloat ||
                                    operand.type.kind == ir::TypeKind::kInteger;
        if (scalar_operand && operand.type.bit_width == 64 && spelling.starts_with("0d")) {
            spelling = "0x" + spelling.substr(2) + "ul";
        } else if (operand.type.kind == ir::TypeKind::kFloat && operand.type.bit_width == 64 &&
                   !spelling.starts_with("0x")) {
            // binary64 lowers to its raw bits in a ulong, so a decimal literal
            // such as rcp's `1.0` would convert to the integer 1 -- the
            // smallest denormal -- and 1/x would silently become 0.
            char* end = nullptr;
            const double value = std::strtod(spelling.c_str(), &end);
            if (end == spelling.c_str() || *end != '\0') {
                fail(nullptr, "unparseable binary64 literal '" + spelling + "'");
            } else {
                std::uint64_t bits = 0;
                std::memcpy(&bits, &value, sizeof bits);
                char hex[32];
                std::snprintf(hex, sizeof hex, "0x%016llxul",
                              static_cast<unsigned long long>(bits));
                spelling = hex;
            }
        }
        if (scalar_operand && operand.type.bit_width == 32 && is_ptx_hex_float_literal(spelling)) {
            spelling = operand.type.kind == ir::TypeKind::kFloat
                           ? "as_type<float>(0x" + spelling.substr(2) + "u)"
                           : "0x" + spelling.substr(2) + "u";
        }
        if (operand.type.kind == ir::TypeKind::kInteger && operand.type.is_scalar())
            spelling = unsigned_container_literal(std::move(spelling), operand.type.bit_width);
        return MslExpression::literal(std::move(spelling), lower_type(operand.type));
    }

    MslExpr branch_condition(const ir::Operation& terminator) {
        MslExpr condition = expression_for(terminator.operands.front());
        if (terminator.attributes.contains("inverted") &&
            terminator.attributes.at("inverted") == "true") {
            condition = MslExpression::unary("!", condition, MslType::boolean());
        }
        return condition;
    }

    // Statements an operation needs after its own: declarations of its second
    // and later results. Flushed by the caller right after lower_operation.
    std::vector<MslStmt> trailing_statements;
    // Statements an operation needs before its own, e.g. the one call whose
    // result several declarations read. Flushed right before it.
    std::vector<MslStmt> leading_statements;
    std::size_t scoped_temporaries = 0;

    // PTX scoped loads/stores (see scoped_global_access in the PTX importer):
    // 4 bytes as native relaxed device atomics, 8 and 16 bytes under the
    // 64-bit lock bank so a {status, value} pair is read and written whole.
    std::optional<MslStmt> lower_scoped_access(const ir::Operation& operation) {
        const auto op = operation.attributes.find("atomic_op");
        if (op == operation.attributes.end() || operation.operands.empty() ||
            operation.results.empty()) {
            fail(&operation, "malformed scoped PTX access");
            return std::nullopt;
        }
        const MslExpr raw_pointer = expression_for(operation.operands.front());
        // A raw integer address names device memory, as for an ordinary access;
        // raw_address_refusal has excluded the alternatives.
        const MslAddressSpace space =
            raw_pointer->type.kind == MslTypeKind::kPointer ? raw_pointer->type.address_space
            : operation.operands.front().type == ir::Type::integer(64)
                ? MslAddressSpace::kDevice
                : lower_address_space(operation.operands.front().type.address_space);
        // A generic `volatile` access may turn out to address shared memory,
        // where a 4-byte one is a relaxed atomic as well.
        const bool shared_word = space == MslAddressSpace::kThreadgroup &&
                                 !operation.attributes.contains("lock_backed");
        if (space != MslAddressSpace::kDevice && !shared_word) {
            fail(&operation, "scoped PTX load/store requires device memory");
            return std::nullopt;
        }
        const MslType u32 = MslType::uint();
        const MslType u64 = MslType::uint(64);
        const MslType atomic_uint = {.kind = MslTypeKind::kStruct, .struct_name = "atomic_uint"};
        const MslExpr relaxed = MslExpression::identifier(
            "memory_order_relaxed", {.kind = MslTypeKind::kStruct, .struct_name = "memory_order"});
        const MslExpr lock_bank = MslExpression::identifier(
            "cm_atomic_lock_bank", MslType::pointer(atomic_uint, MslAddressSpace::kDevice));
        const auto word = [&](const ir::Operand& operand, const MslType& type) {
            const MslExpr value = expression_for(operand);
            return value->type == type ? value : MslExpression::cast(type, value);
        };
        const auto as_result = [&](MslExpr value) {
            const MslType type = lower_result_type(operation);
            return value->type == type ? value : MslExpression::cast(type, value);
        };
        const std::string& name = op->second;
        const bool lock_backed = operation.attributes.contains("lock_backed");
        if (!lock_backed && (name == "load" || name == "store")) {
            const MslExpr pointer = MslExpression::cast(
                MslType::pointer(atomic_uint, space), raw_pointer, true);
            if (name == "load") {
                return declare_result(operation, as_result(MslExpression::call(
                    "atomic_load_explicit", {pointer, relaxed}, u32)));
            }
            if (operation.operands.size() != 2) {
                fail(&operation, "scoped PTX store requires a value");
                return std::nullopt;
            }
            leading_statements.push_back(MslStatement::expression(MslExpression::call(
                "atomic_store_explicit", {pointer, word(operation.operands[1], u32), relaxed},
                MslType::void_type())));
            return declare_result(operation, as_result(MslExpression::literal("0u", u32)));
        }
        if (lock_backed && (name == "load" || name == "store")) {
            MslType payload_pointer = MslType::pointer(u64, MslAddressSpace::kDevice);
            payload_pointer.device_coherent = true;
            const MslExpr payload =
                MslExpression::cast(payload_pointer, raw_pointer, true);
            if (name == "load") {
                return declare_result(operation, as_result(MslExpression::call(
                    "cm_scoped_load_u64", {payload, lock_bank}, u64)));
            }
            if (operation.operands.size() != 2) {
                fail(&operation, "scoped PTX store requires a value");
                return std::nullopt;
            }
            leading_statements.push_back(MslStatement::expression(MslExpression::call(
                "cm_scoped_store_u64", {payload, word(operation.operands[1], u64), lock_bank},
                MslType::void_type())));
            return declare_result(operation, as_result(MslExpression::literal("0ul", u64)));
        }
        if (lock_backed && (name == "load128" || name == "store128")) {
            const MslType pair = MslType::vector(u64, 2);
            MslType payload_pointer = MslType::pointer(pair, MslAddressSpace::kDevice);
            payload_pointer.device_coherent = true;
            const MslExpr payload =
                MslExpression::cast(payload_pointer, raw_pointer, true);
            if (name == "load128") {
                if (operation.results.size() != 2) {
                    fail(&operation, "scoped 16-byte PTX load requires two words");
                    return std::nullopt;
                }
                const std::string temporary = "cm_scoped_pair" + std::to_string(scoped_temporaries++);
                leading_statements.push_back(MslStatement::variable(
                    pair, temporary,
                    MslExpression::call("cm_scoped_load_u128", {payload, lock_bank}, pair), true));
                const MslExpr loaded = MslExpression::identifier(temporary, pair);
                declare_extra_result(operation, 1, MslExpression::member(loaded, "y", u64));
                return declare_result(operation, MslExpression::member(loaded, "x", u64));
            }
            if (operation.operands.size() != 3) {
                fail(&operation, "scoped 16-byte PTX store requires two words");
                return std::nullopt;
            }
            leading_statements.push_back(MslStatement::expression(MslExpression::call(
                "cm_scoped_store_u128",
                {payload,
                 MslExpression::call("ulong2",
                                     {word(operation.operands[1], u64), word(operation.operands[2], u64)},
                                     pair),
                 lock_bank},
                MslType::void_type())));
            return declare_result(operation, as_result(MslExpression::literal("0ul", u64)));
        }
        fail(&operation, "unsupported scoped PTX access '" + name + "'");
        return std::nullopt;
    }

    void declare_extra_result(const ir::Operation& operation, std::size_t index,
                              MslExpr initializer) {
        const ir::ValueId value = operation.results.at(index);
        const MslType type = lower_type(operation.result_types.at(index));
        values[value] = MslExpression::identifier(value_name(value), type);
        if (cfg_dispatcher_mode || predeclared_ssa_storage) {
            trailing_statements.push_back(
                MslStatement::assignment(values.at(value), std::move(initializer)));
        } else {
            trailing_statements.push_back(
                MslStatement::variable(type, value_name(value), std::move(initializer), true));
        }
    }

    MslStmt declare_result(const ir::Operation& operation, MslExpr initializer) {
        if (operation.results.empty() || initializer == nullptr) {
            fail(&operation, "operation has no result value or expression to declare");
            return MslStatement::expression(
                initializer != nullptr ? std::move(initializer)
                                       : MslExpression::literal("0", MslType::sint(32)));
        }
        const ir::ValueId value = operation.results.front();
        const MslType type = lower_result_type(operation);
        values[value] = MslExpression::identifier(value_name(value), type);
        if (cfg_dispatcher_mode || predeclared_ssa_storage) {
            return MslStatement::assignment(values.at(value), std::move(initializer));
        }
        return MslStatement::variable(type, value_name(value), std::move(initializer), true);
    }

    bool bind_parameter(const ir::Operation& operation) {
        if (operation.results.size() != 1 || operation.operands.size() != 1) {
            return fail(&operation, "malformed parameter operation");
        }
        values[operation.results.front()] = expression_for(operation.operands.front());
        return true;
    }

    std::optional<MslStmt> lower_operation(const ir::Operation& operation) {
        if (operation.opcode == ir::OpCode::kReturn ||
            operation.opcode == ir::OpCode::kBranch ||
            operation.opcode == ir::OpCode::kCondBranch) {
            return std::nullopt;
        }
        if (operation.attributes.contains("guard_operand")) {
            fail(&operation, "predicated non-branch operations require structured guard lowering");
            return std::nullopt;
        }

        if (operation.opcode == ir::OpCode::kConstant) {
            if (operation.results.size() != 1 || operation.result_types.size() != 1 ||
                operation.operands.size() != 1 || operation.operands[0].kind != ir::OperandKind::kImmediate ||
                operation.operands[0].type != operation.result_types[0] ||
                (operation.result_types[0].kind != ir::TypeKind::kInteger &&
                 operation.result_types[0].kind != ir::TypeKind::kPredicate)) {
                fail(&operation, "unsupported scalar constant");
                return std::nullopt;
            }
            return declare_result(operation, expression_for(operation.operands[0]));
        }

        if (operation.opcode == ir::OpCode::kParameter) {
            bind_parameter(operation);
            return std::nullopt;
        }

        if (operation.opcode == ir::OpCode::kMetalThreadPosition ||
            operation.opcode == ir::OpCode::kMetalThreadgroupPosition ||
            operation.opcode == ir::OpCode::kMetalThreadsPerThreadgroup ||
            operation.opcode == ir::OpCode::kMetalThreadgroupsPerGrid) {
            std::string builtin;
            if (operation.opcode == ir::OpCode::kMetalThreadPosition) {
                builtin = "cm_thread_position";
                needs_thread_position = true;
            } else if (operation.opcode == ir::OpCode::kMetalThreadgroupPosition) {
                builtin = "cm_threadgroup_position";
                needs_threadgroup_position = true;
            } else if (operation.opcode == ir::OpCode::kMetalThreadsPerThreadgroup) {
                builtin = "cm_threads_per_threadgroup";
                needs_threads_per_threadgroup = true;
            } else {
                builtin = "cm_threadgroups_per_grid";
                needs_threadgroups_per_grid = true;
            }
            const MslExpr base =
                MslExpression::identifier(builtin, MslType::vector(MslType::uint(), 3));
            const MslExpr member =
                MslExpression::member(base, dimension_member(operation), MslType::uint());
            return declare_result(operation, member);
        }

        if (operation.opcode == ir::OpCode::kMetalLaneId) {
            needs_lane_id = true;
            return declare_result(
                operation,
                MslExpression::identifier("cm_lane_id", MslType::uint()));
        }

        const std::string binary = operation.opcode == ir::OpCode::kPointerOffset &&
                                           operation.attributes.contains("offset_direction") &&
                                           operation.attributes.at("offset_direction") == "subtract"
                                       ? "-" : binary_spelling(operation.opcode);
        if (!binary.empty()) {
            if (operation.results.size() != 1 || operation.operands.size() < 2) {
                fail(&operation, "malformed binary operation");
                return std::nullopt;
            }
            MslExpr left = expression_for(operation.operands[0]);
            MslExpr right = expression_for(operation.operands[1]);
            MslType expression_type = lower_result_type(operation);
            // An integer-only operator on a pointer reads its numeric address:
            // CUB tests `(uintptr_t)ptr & 15` before vectorizing loads. MSL
            // rejects `ptr & 15` but accepts reinterpret_cast<ulong>(ptr), which
            // yields the GPU address -- buffer base plus offset, so alignment
            // agrees with the host's for the page-aligned buffers CuMetal maps.
            // Pointer +/- integer stays pointer arithmetic (kPointerOffset).
            if (operation.opcode != ir::OpCode::kAdd && operation.opcode != ir::OpCode::kSub &&
                operation.opcode != ir::OpCode::kPointerOffset) {
                const auto numeric = [](const ir::Operand& operand, MslExpr expression) {
                    return operand.type.kind == ir::TypeKind::kPointer
                               ? MslExpression::cast(MslType::uint(64), std::move(expression), true)
                               : expression;
                };
                left = numeric(operation.operands[0], std::move(left));
                right = numeric(operation.operands[1], std::move(right));
            }
            if (operation.opcode == ir::OpCode::kMul &&
                operation.attributes.contains("high_half") &&
                operation.attributes.at("high_half") == "true") {
                const std::uint32_t operand_bits =
                    operation.operands[0].type.bit_width;
                if (operation.operands[0].type.kind != ir::TypeKind::kInteger ||
                    operation.operands[1].type.kind != ir::TypeKind::kInteger ||
                    (operand_bits != 8 && operand_bits != 16 && operand_bits != 32 && operand_bits != 64) ||
                    operation.operands[1].type.bit_width != operand_bits) {
                    fail(&operation,
                         "typed Metal mul.hi requires matching 8-, 16-, 32-, or 64-bit integer operands");
                    return std::nullopt;
                }
                const bool is_signed =
                    operation.attributes.contains("signed") &&
                    operation.attributes.at("signed") == "true";
                if (operand_bits == 64) {
                    // MSL has no 128-bit type but does have a 64-bit mulhi.
                    const MslType operand_type = is_signed ? MslType::sint(64) : MslType::uint(64);
                    return declare_result(operation, MslExpression::cast(expression_type,
                        MslExpression::call("mulhi",
                            {MslExpression::cast(operand_type, left),
                             MslExpression::cast(operand_type, right)}, operand_type)));
                }
                const MslType wide_type = is_signed
                                              ? MslType::sint(operand_bits * 2)
                                              : MslType::uint(operand_bits * 2);
                // PTX keeps every 32-bit temporary in an unsigned bit container,
                // so a signed mul.hi must reinterpret each operand as signed
                // before widening; long(uint) would zero-extend a negative input.
                const MslType narrow_type = is_signed ? MslType::sint(operand_bits)
                                                      : MslType::uint(operand_bits);
                const MslExpr product = MslExpression::binary(
                    "*", MslExpression::cast(wide_type, MslExpression::cast(narrow_type, left)),
                    MslExpression::cast(wide_type, MslExpression::cast(narrow_type, right)),
                    wide_type);
                const MslExpr high = MslExpression::binary(
                    ">>", product,
                    MslExpression::literal(std::to_string(operand_bits) + "u",
                                           MslType::uint()),
                    wide_type);
                return declare_result(
                    operation,
                    MslExpression::cast(lower_result_type(operation), high));
            }
            if (operation.attributes.contains("fp64_mode")) {
                const std::string& mode = operation.attributes.at("fp64_mode");
                const std::string op =
                    operation.opcode == ir::OpCode::kAdd ? "add" :
                    operation.opcode == ir::OpCode::kSub ? "sub" :
                    operation.opcode == ir::OpCode::kMul ? "mul" :
                    operation.opcode == ir::OpCode::kDiv ? "div" :
                    operation.opcode == ir::OpCode::kRemainder ? "remainder" : "";
                if (op.empty()) {
                    fail(&operation, "unsupported software FP64 binary operation");
                    return std::nullopt;
                }
                std::string callee;
                if (mode == "fast48") {
                    callee = "cm_fp64_fast_" + op;
                } else if (mode == "wide48" && op != "remainder") {
                    callee = "vf64_wide_" + op;
                } else if (mode == "ieee64" && op != "remainder") {
                    callee = "vf64_" + op + "_rne";
                } else {
                    callee = "vf64_remainder";
                }
                return declare_result(
                    operation, MslExpression::call(
                                   callee, {left, right}, expression_type));
            }
            if (is_uncontracted_f32_op(operation)) {
                return declare_result(
                    operation, MslExpression::call(
                                   uncontracted_f32_helper_name(operation.opcode),
                                   {left, right}, expression_type));
            }
            if (operation.attributes.contains("signed") &&
                operation.attributes.at("signed") == "true" &&
                operation.operands[0].type.kind == ir::TypeKind::kInteger) {
                const MslType signed_type =
                    MslType::sint(operation.operands[0].type.bit_width);
                left = MslExpression::cast(signed_type, left);
                right = MslExpression::cast(signed_type, right);
                expression_type = signed_type;
            }
            left = unsigned_constant_operand(operation, left, right);
            if (has_guarded_dividend(operation)) {
                return declare_result(
                    operation, MslExpression::cast(
                                   lower_result_type(operation),
                                   MslExpression::call(guarded_division_name(operation),
                                                       {left, right}, expression_type)));
            }
            if ((operation.opcode == ir::OpCode::kShiftLeft ||
                 operation.opcode == ir::OpCode::kShiftRight) &&
                operation.operands[0].type.kind == ir::TypeKind::kInteger &&
                operation.operands[0].type.bit_width == 64 &&
                std::holds_alternative<MslLiteral>(left->value)) {
                // A bare 64-bit immediate prints without a width suffix,
                // so Metal would evaluate the shift on a 32-bit int and
                // mask the count (`1 >> 32` becomes 1, not 0). Force the
                // literal to the operand width before shifting.
                const bool signed_right =
                    operation.opcode == ir::OpCode::kShiftRight &&
                    operation.attributes.contains("signed") &&
                    operation.attributes.at("signed") == "true";
                left = MslExpression::cast(
                    signed_right ? MslType::sint(64) : MslType::uint(64), left);
            }
            if ((operation.opcode == ir::OpCode::kShiftLeft ||
                 operation.opcode == ir::OpCode::kShiftRight) &&
                operation.attributes.contains("shift_clamp")) {
                // PTX clamps shifts at the register width; C++/MSL leaves an
                // overshift undefined. Establish the unsigned count first.
                const auto bits = operation.operands[0].type.bit_width;
                const auto count = MslExpression::cast(MslType::uint(32), right);
                const auto limit = MslExpression::literal(std::to_string(bits), MslType::uint(32));
                const auto in_range = MslExpression::binary("<", count, limit, MslType::boolean());
                const bool signed_right = operation.opcode == ir::OpCode::kShiftRight &&
                    operation.attributes.contains("signed") && operation.attributes.at("signed") == "true";
                // Inline PTX can bind an LLVM signed constant to an unsigned
                // shift. The PTX opcode determines the reading of its bits.
                left = MslExpression::cast(signed_right ? MslType::sint(bits) : MslType::uint(bits), left);
                const auto shifted = MslExpression::binary(binary, left, count, expression_type);
                const auto overflow = signed_right
                    ? MslExpression::binary(">>", left,
                          MslExpression::literal(std::to_string(bits - 1), MslType::uint(32)), expression_type)
                    : MslExpression::literal("0", expression_type);
                return declare_result(operation, MslExpression::conditional(in_range, shifted, overflow, expression_type));
            }
            MslExpr expression;
            if (operation.opcode == ir::OpCode::kPointerOffset &&
                operation.attributes.contains("offset_unit") &&
                operation.attributes.at("offset_unit") == "bytes" &&
                !is_mixed_pointer(operation.results.front())) {
                // CuMetal pointer offsets are byte offsets even when the source
                // pointer originated from an aggregate alloca. Cast before the
                // arithmetic so C++/MSL cannot scale the offset by the aggregate's
                // sizeof (for example, `&vec3_storage + 4`).
                const MslAddressSpace address_space =
                    expression_type.kind == MslTypeKind::kPointer
                        ? expression_type.address_space
                        : left->type.address_space;
                const MslType byte_pointer = MslType::pointer(
                    MslType::uint(8), address_space);
                const MslExpr byte_base = MslExpression::cast(
                    byte_pointer, left, true);
                const MslExpr byte_offset = MslExpression::binary(
                    binary, byte_base, right, byte_pointer);
                expression = MslExpression::cast(
                    expression_type, byte_offset, true);
            } else {
                expression = MslExpression::binary(
                    binary, left, right, expression_type);
            }
            if (operation.attributes.contains("combined") &&
                operation.attributes.at("combined") == "mul_add" &&
                operation.operands.size() >= 3) {
                expression = MslExpression::binary(
                    "+", expression, expression_for(operation.operands[2]),
                    lower_result_type(operation));
            }
            return declare_result(operation, expression);
        }

        if (operation.opcode == ir::OpCode::kFma) {
            std::vector<MslExpr> arguments;
            for (const ir::Operand& operand : operation.operands) {
                arguments.push_back(expression_for(operand));
            }
            const std::string callee =
                operation.attributes.contains("fp64_mode")
                    ? (operation.attributes.at("fp64_mode") == "fast48"
                           ? "cm_fp64_fast_fma"
                           : operation.attributes.at("fp64_mode") == "wide48"
                                 ? "vf64_wide_fma"
                                 : "vf64_fma_rne")
                    : "fma";
            return declare_result(
                operation, MslExpression::call(
                               callee, std::move(arguments),
                               lower_result_type(operation)));
        }

        if (operation.opcode == ir::OpCode::kAggregateExtract) {
            if (operation.results.empty() || operation.operands.size() != 2) {
                fail(&operation, "malformed aggregate extraction");
                return std::nullopt;
            }
            const ir::Type& aggregate_type = operation.operands[0].type;
            if (is_native_vector_aggregate(aggregate_type)) {
                return declare_result(
                    operation,
                    MslExpression::subscript(expression_for(operation.operands[0]),
                                             expression_for(operation.operands[1]),
                                             lower_result_type(operation)));
            }
            if (aggregate_type.kind != ir::TypeKind::kAggregate ||
                operation.operands[1].kind != ir::OperandKind::kImmediate) {
                fail(&operation, "struct aggregate extraction requires a constant index");
                return std::nullopt;
            }
            const MslType result_type = lower_result_type(operation);
            if (result_type.kind == MslTypeKind::kPointer) {
                // Pointer fields are stored as raw addresses; reinterpret to the
                // space this use resolved to.
                return declare_result(
                    operation,
                    MslExpression::cast(
                        result_type,
                        MslExpression::member(expression_for(operation.operands[0]),
                                              "field" + operation.operands[1].text,
                                              MslType::uint(64)),
                        true));
            }
            // The extraction may read a field as a different scalar of the
            // same width: a by-value .b8[16] PTX parameter lowers to a struct
            // of four uint words, and `ld.param.f32 [p+8]` reads word 2 as a
            // float. That is a reinterpretation of the bits, never a numeric
            // conversion (#231: it used to emit `float v = p.field2;`).
            std::size_t field_index = 0;
            try {
                field_index = std::stoul(operation.operands[1].text);
            } catch (...) {
                fail(&operation, "struct aggregate extraction has a malformed index");
                return std::nullopt;
            }
            if (field_index >= aggregate_type.elements.size()) {
                fail(&operation, "struct aggregate extraction index is out of range");
                return std::nullopt;
            }
            const ir::Type& field_type = aggregate_type.elements[field_index];
            const MslType stored_type = lower_type(field_type);
            MslExpr field = MslExpression::member(expression_for(operation.operands[0]),
                                                  "field" + operation.operands[1].text,
                                                  stored_type);
            const ir::Type& result_ir_type = operation.result_types.front();
            const bool scalar_pair =
                (field_type.kind == ir::TypeKind::kInteger ||
                 field_type.kind == ir::TypeKind::kFloat) &&
                (result_ir_type.kind == ir::TypeKind::kInteger ||
                 result_ir_type.kind == ir::TypeKind::kFloat);
            if (scalar_pair && field_type.kind != result_ir_type.kind) {
                if (field_type.bit_width != result_ir_type.bit_width) {
                    fail(&operation, "struct field read changes both the scalar kind and width");
                    return std::nullopt;
                }
                field = MslExpression::bitcast(result_type, std::move(field));
            } else if (stored_type.str() != result_type.str()) {
                field = MslExpression::cast(result_type, std::move(field));
            }
            return declare_result(operation, std::move(field));
        }

        if (operation.opcode == ir::OpCode::kAggregateConstruct) {
            const auto constructor = operation.attributes.find("constructor");
            const bool aggregate_init = operation.attributes.contains("aggregate_init");
            if (operation.results.empty() ||
                (constructor == operation.attributes.end() && !aggregate_init)) {
                fail(&operation, "malformed aggregate construction");
                return std::nullopt;
            }
            std::vector<MslExpr> elements;
            elements.reserve(operation.operands.size());
            const bool struct_aggregate =
                aggregate_init && !is_native_vector_aggregate(operation.result_types.front());
            for (const ir::Operand& operand : operation.operands) {
                MslExpr element = expression_for(operand);
                if (struct_aggregate && element->type.kind == MslTypeKind::kPointer) {
                    element = MslExpression::cast(MslType::uint(64), element, true);
                }
                elements.push_back(std::move(element));
            }
            const MslType result_type = lower_result_type(operation);
            return declare_result(
                operation,
                aggregate_init
                    ? MslExpression::aggregate_init(result_type,
                                                    std::move(elements))
                    : MslExpression::call(constructor->second,
                                          std::move(elements), result_type));
        }

        if (operation.opcode == ir::OpCode::kCall) {
            const auto callee = operation.attributes.find("callee");
            if (callee == operation.attributes.end()) {
                fail(&operation, "direct call is missing a callee");
                return std::nullopt;
            }
            // A double crosses a call boundary as its 64-bit storage word; only
            // builtin math needs a software-ALU helper. A user device function
            // with double parameters or results therefore takes the ordinary
            // call path below, whose parameter and return types already lower
            // binary64 to `ulong`. The FP64 mode selects the ALU; it is not a
            // legality gate.
            const bool module_local_callee =
                std::any_of(module.functions.begin(), module.functions.end(),
                            [&](const ir::Function& candidate) {
                                return candidate.name == callee->second;
                            });
            if (operation.attributes.contains("fp64_mode") && !module_local_callee) {
                std::vector<MslExpr> arguments;
                for (const ir::Operand& operand : operation.operands) {
                    arguments.push_back(expression_for(operand));
                }
                const std::string& mode = operation.attributes.at("fp64_mode");
                // Sign-bit operations are exact bit manipulation in every mode.
                if (callee->second == "fabs" && arguments.size() == 1) {
                    return declare_result(
                        operation,
                        MslExpression::binary(
                            "&", arguments.front(),
                            MslExpression::literal("0x7FFFFFFFFFFFFFFFul", MslType::uint(64)),
                            MslType::uint(64)));
                }
                if (callee->second == "copysign" && arguments.size() == 2) {
                    const MslExpr magnitude = MslExpression::binary(
                        "&", arguments[0],
                        MslExpression::literal("0x7FFFFFFFFFFFFFFFul", MslType::uint(64)),
                        MslType::uint(64));
                    const MslExpr sign = MslExpression::binary(
                        "&", arguments[1],
                        MslExpression::literal("0x8000000000000000ul", MslType::uint(64)),
                        MslType::uint(64));
                    return declare_result(
                        operation, MslExpression::binary("|", magnitude, sign, MslType::uint(64)));
                }
                // Raw binary64 storage-word access: bit-exact in every FP64
                // mode because the storage word *is* the representation.
                if (callee->second == "hiloint2double" && arguments.size() == 2) {
                    const MslExpr hi = MslExpression::binary(
                        "<<",
                        MslExpression::cast(MslType::uint(64), arguments[0]),
                        MslExpression::literal("32u", MslType::uint()),
                        MslType::uint(64));
                    const MslExpr lo = MslExpression::binary(
                        "&",
                        MslExpression::cast(MslType::uint(64), arguments[1]),
                        MslExpression::literal("0xFFFFFFFFul",
                                               MslType::uint(64)),
                        MslType::uint(64));
                    return declare_result(
                        operation,
                        MslExpression::binary("|", hi, lo, MslType::uint(64)));
                }
                if ((callee->second == "double2hiint" ||
                     callee->second == "double2loint") &&
                    arguments.size() == 1) {
                    const MslExpr word =
                        callee->second == "double2hiint"
                            ? MslExpression::binary(
                                  ">>", arguments[0],
                                  MslExpression::literal("32u", MslType::uint()),
                                  MslType::uint(64))
                            : MslExpression::binary(
                                  "&", arguments[0],
                                  MslExpression::literal("0xFFFFFFFFul",
                                                         MslType::uint(64)),
                                  MslType::uint(64));
                    return declare_result(
                        operation,
                        MslExpression::cast(lower_result_type(operation), word));
                }
                // Classification reads the binary64 bit pattern directly; it
                // needs no software ALU and is exact in every FP64 mode.
                if ((callee->second == "isnan" || callee->second == "isinf" ||
                     callee->second == "isfinite" || callee->second == "signbit") &&
                    arguments.size() == 1) {
                    const MslExpr bits = arguments.front();
                    const MslExpr magnitude = MslExpression::binary(
                        "&", bits,
                        MslExpression::literal("0x7FFFFFFFFFFFFFFFul", MslType::uint(64)),
                        MslType::uint(64));
                    const MslExpr infinity =
                        MslExpression::literal("0x7FF0000000000000ul", MslType::uint(64));
                    MslExpr test;
                    if (callee->second == "isnan") {
                        test = MslExpression::binary(">", magnitude, infinity, MslType::boolean());
                    } else if (callee->second == "isinf") {
                        test = MslExpression::binary("==", magnitude, infinity, MslType::boolean());
                    } else if (callee->second == "isfinite") {
                        test = MslExpression::binary("<", magnitude, infinity, MslType::boolean());
                    } else {
                        test = MslExpression::binary(
                            "!=",
                            MslExpression::binary(">>", bits,
                                                  MslExpression::literal("63u", MslType::uint()),
                                                  MslType::uint(64)),
                            MslExpression::literal("0ul", MslType::uint(64)), MslType::boolean());
                    }
                    return declare_result(operation,
                                          MslExpression::cast(lower_result_type(operation), test));
                }
                // Directed-rounding interval intrinsics: the vf64 software
                // ALU rounds correctly under every FP64 mode, so these are
                // exact rather than enclosures. The trailing mode literal is
                // the soft_round_* code (1=rz, 2=rd, 3=ru).
                if (callee->second.size() > 3) {
                    const std::string_view suffix(callee->second.data() +
                                                      callee->second.size() - 3,
                                                  3);
                    const std::string stem =
                        callee->second.substr(0, callee->second.size() - 3);
                    static const std::unordered_map<std::string, const char*>
                        kDirectedF64 = {
                            {"dadd", "vf64_add_round"},
                            {"dsub", "vf64_sub_round"},
                            {"dmul", "vf64_mul_round"},
                            {"ddiv", "vf64_div_round"},
                            {"dsqrt", "vf64_sqrt_round"},
                            {"fma", "vf64_fma_round"},
                        };
                    const auto directed = kDirectedF64.find(stem);
                    const char* rounding =
                        suffix == "_rd" ? "2u" :
                        suffix == "_ru" ? "3u" :
                        suffix == "_rz" ? "1u" : nullptr;
                    if (directed != kDirectedF64.end() && rounding != nullptr) {
                        arguments.push_back(MslExpression::literal(
                            rounding, MslType::uint()));
                        return declare_result(
                            operation,
                            MslExpression::call(directed->second,
                                                std::move(arguments),
                                                MslType::uint(64)));
                    }
                    if (stem == "drcp" && rounding != nullptr &&
                        arguments.size() == 1) {
                        const MslExpr one = MslExpression::literal(
                            "0x3FF0000000000000ul", MslType::uint(64));
                        return declare_result(
                            operation,
                            MslExpression::call(
                                "vf64_div_round",
                                {one, arguments[0],
                                 MslExpression::literal(rounding,
                                                        MslType::uint())},
                                MslType::uint(64)));
                    }
                }
                std::string target;
                if (callee->second == "fma") {
                    target = mode == "fast48" ? "cm_fp64_fast_fma"
                             : mode == "wide48" ? "vf64_wide_fma"
                                                : "vf64_fma_rne";
                } else if (callee->second == "sqrt") {
                    target = mode == "fast48" ? "cm_fp64_fast_sqrt"
                             : mode == "wide48" ? "vf64_wide_sqrt"
                                                : "vf64_sqrt_rne";
                } else if (callee->second == "rsqrt") {
                    // No FP64 rsqrt primitive exists in any of the three modes;
                    // compose it as 1.0 / sqrt(x) using that mode's own sqrt and
                    // divide rather than dropping to a float approximation.
                    const std::string sqrt_target =
                        mode == "fast48" ? "cm_fp64_fast_sqrt"
                        : mode == "wide48" ? "vf64_wide_sqrt"
                                           : "vf64_sqrt_rne";
                    const std::string div_target =
                        mode == "fast48" ? "cm_fp64_fast_div"
                        : mode == "wide48" ? "vf64_wide_div"
                                           : "vf64_div_rne";
                    const MslExpr root = MslExpression::call(
                        sqrt_target, std::move(arguments), MslType::uint(64));
                    // 1.0 as an IEEE binary64 bit pattern; the FP64 helpers take
                    // and return the encoded form, not a Metal double.
                    const MslExpr one = MslExpression::literal(
                        "0x3FF0000000000000ul", MslType::uint(64));
                    return declare_result(
                        operation,
                        MslExpression::call(div_target, {one, root},
                                            MslType::uint(64)));
                } else if (callee->second == "rcp") {
                    // __nv_drcp_rn: the correctly-rounded reciprocal divides
                    // 1.0 by the operand in the active FP64 mode -- exact in
                    // all three, unlike the f32 fallback below.
                    const std::string div_target =
                        mode == "fast48" ? "cm_fp64_fast_div"
                        : mode == "wide48" ? "vf64_wide_div"
                                           : "vf64_div_rne";
                    const MslExpr one = MslExpression::literal(
                        "0x3FF0000000000000ul", MslType::uint(64));
                    return declare_result(
                        operation,
                        MslExpression::call(div_target, {one, arguments[0]},
                                            MslType::uint(64)));
                } else if (callee->second == "fmin" || callee->second == "fmax" ||
                           callee->second == "min" || callee->second == "max") {
                    // PTX min/max.f64 (#231: xgrid-gpu) have libdevice
                    // fmin/fmax semantics: a NaN operand yields the other.
                    const bool is_min =
                        callee->second == "fmin" || callee->second == "min";
                    target = mode == "fast48"
                                 ? "cm_fp64_fast_" + std::string(is_min ? "min" : "max")
                                 : "vf64_" + std::string(is_min ? "min" : "max");
                } else if (callee->second == "remainder") {
                    target = mode == "fast48" ? "cm_fp64_fast_remainder"
                                               : "vf64_remainder";
                } else if (callee->second == "floor" || callee->second == "ceil" ||
                           callee->second == "trunc" || callee->second == "round" ||
                           callee->second == "rint") {
                    target = mode == "fast48" ? "cm_fp64_fast_round_int"
                                               : "vf64_round_to_int";
                    const std::string rounding =
                        callee->second == "floor" ? "2u" :
                        callee->second == "ceil" ? "3u" :
                        callee->second == "trunc" ? "1u" :
                        callee->second == "round" ? "4u" : "0u";
                    arguments.push_back(
                        MslExpression::literal(rounding, MslType::uint()));
                    if (mode != "fast48") {
                        arguments.push_back(MslExpression::literal(
                            "false", MslType::boolean()));
                    }
                } else if (mode == "wide48" && callee->second == "hypot" &&
                           std::all_of(operation.operands.begin(), operation.operands.end(),
                                       [](const ir::Operand& operand) {
                                           return operand.type == ir::Type::floating(64);
                                       })) {
                    target = "vf64_wide_hypot";
                } else if (mode == "ieee64" &&
                           ir::is_vf64_correctly_rounded_math(callee->second) &&
                           std::all_of(operation.operands.begin(), operation.operands.end(),
                                       [](const ir::Operand& operand) {
                                           return operand.type == ir::Type::floating(64);
                                       })) {
                    // VF64's correctly rounded binary64 transcendentals over raw
                    // bits. They are an ieee64 contract; the other modes keep
                    // the binary32 evaluation below, except wide48 hypot.
                    target = "vf64_" + callee->second + "_rne";
                } else {
                    // No software-ALU primitive exists for transcendental
                    // libdevice calls. Evaluate them in binary32: decode each
                    // binary64 storage word, run the Metal float builtin or its
                    // typed expansion, and re-encode. Range and precision
                    // follow binary32; the importer records that reduction on
                    // the module's caveat list rather than failing the kernel
                    // outright.
                    static const std::unordered_set<std::string> kDirectF32 = {
                        "exp",   "exp2", "exp10", "log",   "log2", "log10",
                        "sin",   "cos",  "tan",   "asin",  "acos", "atan",
                        "sinh",  "cosh", "tanh",  "asinh", "acosh", "atanh",
                        "pow",   "atan2", "fmod", "fdim",  "nextafter",
                        "ldexp", "sinpi", "cospi",
                    };
                    auto as_f32 = [](const MslExpr& bits) {
                        return MslExpression::bitcast(
                            MslType::floating(),
                            MslExpression::call(
                                "vf64_f64_to_f32",
                                {bits, MslExpression::literal("0u",
                                                              MslType::uint())},
                                MslType::uint()));
                    };
                    auto to_f64 = [](MslExpr value) {
                        return MslExpression::call(
                            "cm_fp64_fast_f32_to_f64",
                            {MslExpression::bitcast(MslType::uint(), value)},
                            MslType::uint(64));
                    };
                    std::vector<MslExpr> f32args;
                    f32args.reserve(arguments.size());
                    for (std::size_t index = 0; index < arguments.size(); ++index) {
                        const ir::Type& operand_type = operation.operands[index].type;
                        f32args.push_back(
                            operand_type.kind == ir::TypeKind::kFloat &&
                                    operand_type.bit_width == 64
                                ? as_f32(arguments[index])
                                : arguments[index]);
                    }
                    auto f32literal = [](const char* spelling) {
                        return MslExpression::literal(spelling,
                                                      MslType::floating());
                    };
                    auto f32call = [](const std::string& function,
                                      std::vector<MslExpr> call_args) {
                        return MslExpression::call(function, std::move(call_args),
                                                   MslType::floating());
                    };
                    auto f32binary = [](const std::string& op, MslExpr left,
                                        MslExpr right) {
                        return MslExpression::binary(op, std::move(left),
                                                     std::move(right),
                                                     MslType::floating());
                    };
                    // pow keeps a float exponent: powi arrives with an integer
                    // second operand, which MSL's pow does not take directly.
                    if (callee->second == "pow") {
                        for (std::size_t index = 0; index < f32args.size(); ++index) {
                            if (operation.operands[index].type.kind ==
                                ir::TypeKind::kInteger) {
                                f32args[index] = MslExpression::cast(
                                    MslType::floating(), f32args[index]);
                            }
                        }
                    }
                    MslExpr value;
                    if (kDirectF32.contains(callee->second)) {
                        value = f32call(callee->second, std::move(f32args));
                    } else if (callee->second == "expm1" && f32args.size() == 1) {
                        value = f32binary("-", f32call("exp", {f32args.front()}),
                                          f32literal("1.0f"));
                    } else if (callee->second == "log1p" && f32args.size() == 1) {
                        value = f32call("log", {f32binary("+", f32literal("1.0f"),
                                                          f32args.front())});
                    } else if ((callee->second == "cbrt" ||
                                callee->second == "__cumetal_rcbrt") &&
                               f32args.size() == 1) {
                        const MslExpr magnitude = f32call("fabs", {f32args.front()});
                        const MslExpr root = f32call(
                            "pow",
                            {magnitude,
                             f32literal(callee->second == "cbrt"
                                            ? "0.3333333333333333f"
                                            : "-0.3333333333333333f")});
                        value = f32call("copysign", {root, f32args.front()});
                    } else if (callee->second == "hypot" && f32args.size() == 2) {
                        value = f32call(
                            "sqrt",
                            {f32binary("+", f32binary("*", f32args[0], f32args[0]),
                                       f32binary("*", f32args[1], f32args[1]))});
                    } else if ((callee->second == "erf" ||
                                callee->second == "erfc") &&
                               f32args.size() == 1) {
                        // Abramowitz-Stegun 7.1.26 on the binary32 operand; the
                        // same expansion the float path emits below.
                        const MslExpr magnitude = f32call("fabs", {f32args.front()});
                        const MslExpr t = f32binary(
                            "/", f32literal("1.0f"),
                            f32binary("+", f32literal("1.0f"),
                                      f32binary("*", f32literal("0.3275911f"),
                                                magnitude)));
                        MslExpr polynomial = f32literal("1.061405429f");
                        polynomial = f32binary("+", f32literal("-1.453152027f"),
                                               f32binary("*", t, polynomial));
                        polynomial = f32binary("+", f32literal("1.421413741f"),
                                               f32binary("*", t, polynomial));
                        polynomial = f32binary("+", f32literal("-0.284496736f"),
                                               f32binary("*", t, polynomial));
                        polynomial = f32binary("+", f32literal("0.254829592f"),
                                               f32binary("*", t, polynomial));
                        const MslExpr decay = f32call(
                            "exp",
                            {MslExpression::unary(
                                "-", f32binary("*", magnitude, magnitude),
                                MslType::floating())});
                        value = f32call(
                            "copysign",
                            {f32binary(
                                 "-", f32literal("1.0f"),
                                 f32binary("*", f32binary("*", polynomial, t),
                                           decay)),
                             f32args.front()});
                        if (callee->second == "erfc") {
                            value = f32binary("-", f32literal("1.0f"), value);
                        }
                    } else if (callee->second == "frexp" && f32args.size() == 2) {
                        // The exponent out-param stays int32 on both float and
                        // double frexp; only the fraction round-trips binary64.
                        const MslExpr exponent_pointer = MslExpression::cast(
                            MslType::pointer(MslType::sint(32),
                                             MslAddressSpace::kThread),
                            f32args[1], true);
                        value = f32call(
                            "frexp",
                            {f32args[0], MslExpression::unary(
                                             "*", exponent_pointer,
                                             MslType::sint(32))});
                    } else if (callee->second == "modf" && f32args.size() == 2) {
                        // The integral out-param is binary64 storage, so the
                        // f32 integral part is re-encoded before the store.
                        // modf's integral is trunc(x) for every input; the
                        // fraction is x - trunc(x) (exact by Sterbenz), except
                        // +-inf where the subtraction would produce NaN and
                        // modf returns a signed zero instead.
                        const MslExpr integral_pointer = MslExpression::cast(
                            MslType::pointer(MslType::uint(64),
                                             MslAddressSpace::kThread),
                            f32args[1], true);
                        const MslExpr truncated =
                            f32call("trunc", {f32args[0]});
                        const MslExpr store = MslExpression::binary(
                            "=",
                            MslExpression::unary("*", integral_pointer,
                                                 MslType::uint(64)),
                            to_f64(truncated), MslType::uint(64));
                        const MslExpr fraction = MslExpression::conditional(
                            f32call("isinf", {f32args[0]}),
                            f32call("copysign", {f32literal("0.0f"),
                                                 f32args[0]}),
                            f32binary("-", f32args[0], truncated),
                            MslType::floating());
                        return declare_result(
                            operation,
                            MslExpression::binary(",", store, to_f64(fraction),
                                                  MslType::uint(64)));
                    } else if ((callee->second == "sincos" ||
                                callee->second == "sincospi") &&
                               f32args.size() == 3) {
                        // Both out-params are binary64 storage; re-encode each
                        // f32 trig result before storing it through the
                        // pointer, sequenced as one comma expression.
                        const bool pi_form = callee->second == "sincospi";
                        auto store_output = [&](std::size_t index,
                                                const char* function) {
                            const MslExpr pointer = MslExpression::cast(
                                MslType::pointer(MslType::uint(64),
                                                 MslAddressSpace::kThread),
                                f32args[index], true);
                            return MslExpression::binary(
                                "=",
                                MslExpression::unary("*", pointer,
                                                     MslType::uint(64)),
                                to_f64(f32call(function, {f32args[0]})),
                                MslType::uint(64));
                        };
                        return MslStatement::expression(MslExpression::binary(
                            ",", store_output(1, pi_form ? "sinpi" : "sin"),
                            store_output(2, pi_form ? "cospi" : "cos"),
                            MslType::uint(64)));
                    } else if (callee->second == "remquo" &&
                               f32args.size() == 3) {
                        // remquo(x, y, quo): the remainder evaluates in
                        // binary32 like the rest; the quotient out-param is a
                        // plain int -- low bits of rne(x / y) -- not binary64
                        // storage.
                        const MslExpr quotient = f32call(
                            "cm_libdevice_rne",
                            {f32binary("/", f32args[0], f32args[1])});
                        const MslExpr quo_pointer = MslExpression::cast(
                            MslType::pointer(MslType::sint(32),
                                             MslAddressSpace::kThread),
                            f32args[2], true);
                        // CUDA documents remquo's quotient as agreeing with
                        // the exact quotient only in the low 3 bits; the
                        // libm reference used by the functional tests exposes
                        // 7 for the double entry point, so mask (sign kept by
                        // integer %).
                        const MslExpr masked_quotient = MslExpression::binary(
                            "%",
                            MslExpression::cast(MslType::sint(32), quotient),
                            MslExpression::literal("128", MslType::sint(32)),
                            MslType::sint(32));
                        const MslExpr store = MslExpression::binary(
                            "=",
                            MslExpression::unary("*", quo_pointer,
                                                 MslType::sint(32)),
                            masked_quotient,
                            MslType::sint(32));
                        const MslExpr remainder = f32binary(
                            "-", f32args[0],
                            f32binary("*", quotient, f32args[1]));
                        return declare_result(
                            operation,
                            MslExpression::binary(",", store,
                                                  to_f64(remainder),
                                                  MslType::uint(64)));
                    } else if (callee->second == "ilogb" &&
                               f32args.size() == 1) {
                        // ilogb returns int, not a binary64 word.
                        return declare_result(
                            operation,
                            MslExpression::cast(
                                lower_result_type(operation),
                                MslExpression::call("ilogb", {f32args[0]},
                                                    MslType::sint(32))));
                    } else if ((callee->second == "llrint" ||
                                callee->second == "llround") &&
                               f32args.size() == 1) {
                        // llrint/llround return long, not a binary64 word.
                        return declare_result(
                            operation,
                            MslExpression::cast(
                                lower_result_type(operation),
                                MslExpression::call(
                                    "cm_libdevice_" + callee->second,
                                    {f32args[0]}, MslType::sint(64))));
                    } else {
                        static const std::unordered_set<std::string>
                            kLibdeviceHelpers = {
                                "logb",     "erfcx",    "normcdf",
                                "normcdfinv", "erfinv", "erfcinv",
                                "tgamma",   "lgamma",   "norm3d",
                                "norm4d",   "rhypot",   "rnorm3d",
                                "rnorm4d",
                            };
                        if (!kLibdeviceHelpers.contains(callee->second)) {
                            fail(&operation, "unsupported software FP64 call '" +
                                                 callee->second + "'");
                            return std::nullopt;
                        }
                        // Float expansions living in
                        // cumetal_libdevice_support.metal; the double call
                        // decodes to binary32, calls the helper, re-encodes.
                        return declare_result(
                            operation,
                            to_f64(MslExpression::call(
                                "cm_libdevice_" + callee->second,
                                std::move(f32args), MslType::floating())));
                    }
                    return declare_result(operation,
                                          to_f64(std::move(value)));
                }
                return declare_result(
                    operation, MslExpression::call(
                                   target, std::move(arguments), MslType::uint(64)));
            }
            if ((callee->second == "min" || callee->second == "max") &&
                operation.attributes.contains("builtin") &&
                operation.result_types.size() == 1 &&
                operation.result_types.front().kind == ir::TypeKind::kInteger) {
                if (operation.operands.size() != 2) {
                    fail(&operation, "malformed integer min/max builtin");
                    return std::nullopt;
                }
                const auto width = operation.result_types.front().bit_width;
                const bool is_signed = operation.attributes.contains("signed") &&
                                       operation.attributes.at("signed") == "true";
                const MslType argument_type = is_signed ? MslType::sint(width)
                                                       : MslType::uint(width);
                // Literal AST types alone do not type the emitted C++ token.
                // Cast both operands to select the exact Metal overload and
                // preserve PTX signed comparisons over integer bit containers.
                std::vector<MslExpr> arguments;
                for (const auto& operand : operation.operands) {
                    arguments.push_back(MslExpression::cast(argument_type, expression_for(operand)));
                }
                return declare_result(operation, MslExpression::cast(
                    lower_result_type(operation), MslExpression::call(
                        callee->second, std::move(arguments), argument_type)));
            }
            if (callee->second == "__cumetal_byte_permute") {
                const auto selector_text =
                    operation.attributes.find("byte_permute_selector");
                if (operation.results.empty() || operation.operands.size() != 2 ||
                    selector_text == operation.attributes.end()) {
                    fail(&operation, "malformed byte permute builtin");
                    return std::nullopt;
                }
                const unsigned selector =
                    static_cast<unsigned>(std::stoul(selector_text->second));
                // PTX numbers the bytes of the pair {a, b} from the least
                // significant end, which is exactly how `as_type<uchar4>`
                // indexes a word on this target.
                const MslType byte_vector = MslType::vector(MslType::uint(8), 4);
                static constexpr char kComponents[] = "xyzw";
                const MslExpr sources[2] = {
                    MslExpression::bitcast(byte_vector,
                                           expression_for(operation.operands[0])),
                    MslExpression::bitcast(byte_vector,
                                           expression_for(operation.operands[1])),
                };
                unsigned nibbles[4] = {0, 0, 0, 0};
                bool single_source = true;
                for (unsigned lane = 0; lane < 4; ++lane) {
                    nibbles[lane] = (selector >> (lane * 4)) & 7u;
                    if ((nibbles[lane] & 4u) != (nibbles[0] & 4u)) single_source = false;
                }
                MslExpr permuted;
                if (single_source) {
                    // One swizzle: `as_type<uchar4>(x).zyxw` and friends.
                    std::string swizzle;
                    for (const unsigned nibble : nibbles) {
                        swizzle.push_back(kComponents[nibble & 3u]);
                    }
                    permuted = MslExpression::member(
                        sources[(nibbles[0] & 4u) != 0 ? 1 : 0], std::move(swizzle),
                        byte_vector);
                } else {
                    std::vector<MslExpr> lanes;
                    lanes.reserve(4);
                    for (const unsigned nibble : nibbles) {
                        lanes.push_back(MslExpression::member(
                            sources[(nibble & 4u) != 0 ? 1 : 0],
                            std::string(1, kComponents[nibble & 3u]),
                            MslType::uint(8)));
                    }
                    permuted = MslExpression::call("uchar4", std::move(lanes),
                                                   byte_vector);
                }
                return declare_result(
                    operation,
                    MslExpression::bitcast(lower_result_type(operation),
                                           std::move(permuted)));
            }
            if (callee->second == "__cumetal_prmt_b32" ||
                callee->second == "__cumetal_bfi_b32" ||
                callee->second == "__cumetal_bfi_b64" ||
                callee->second == "__cumetal_shf_l_wrap_b32" ||
                callee->second == "__cumetal_shf_r_wrap_b32" ||
                callee->second == "__cumetal_shf_l_clamp_b32" ||
                callee->second == "__cumetal_shf_r_clamp_b32") {
                const bool is_bfi = callee->second.starts_with("__cumetal_bfi_");
                const std::size_t expected_args = is_bfi ? 4u : 3u;
                if (operation.results.empty() || operation.operands.size() != expected_args) {
                    fail(&operation, "malformed bit-op builtin");
                    return std::nullopt;
                }
                const MslType result_type = lower_result_type(operation);
                std::vector<MslExpr> arguments;
                arguments.reserve(expected_args);
                for (std::size_t i = 0; i < expected_args; ++i) {
                    const MslType arg_type = (is_bfi && i < 2) ? result_type : MslType::uint(32);
                    arguments.push_back(MslExpression::cast(arg_type, expression_for(operation.operands[i])));
                }
                const std::string helper_name =
                    "cm" + callee->second.substr(std::string("__cumetal").size());
                return declare_result(
                    operation,
                    MslExpression::call(helper_name, std::move(arguments), result_type));
            }
            if (callee->second == "__cumetal_signed_abs") {
                if (operation.results.empty() || operation.operands.size() != 1) {
                    fail(&operation, "malformed CUDA signed abs builtin");
                    return std::nullopt;
                }
                const MslType signed_type =
                    MslType::sint(operation.operands.front().type.bit_width);
                const MslExpr signed_input = MslExpression::cast(
                    signed_type, expression_for(operation.operands.front()));
                const MslExpr absolute =
                    MslExpression::call("abs", {signed_input}, signed_type);
                return declare_result(
                    operation,
                    MslExpression::cast(lower_result_type(operation), absolute));
            }
            if (detail::is_bit_count(operation)) {
                // The cast selects the overload: a bare `1` is an int, and
                // clz(1) is 31 where a 64-bit count must be 63.
                const MslType type = MslType::uint(operation.operands.front().type.bit_width);
                return declare_result(
                    operation,
                    MslExpression::cast(
                        lower_result_type(operation),
                        MslExpression::call(
                            has_guarded_bit_count(operation) ? guarded_bit_count_name(operation)
                                                             : callee->second,
                            {MslExpression::cast(type, expression_for(operation.operands.front()))},
                            type)));
            }
            if (callee->second == "__cumetal_ffs") {
                if (operation.results.empty() || operation.operands.size() != 1) {
                    fail(&operation, "malformed CUDA ffs builtin");
                    return std::nullopt;
                }
                const MslType result_type = lower_result_type(operation);
                const MslExpr input =
                    MslExpression::cast(MslType::uint(operation.operands.front().type.bit_width),
                                        expression_for(operation.operands.front()));
                // The lowest set bit's position, with zero giving 0. Apple's
                // compiler folds the usual `x == 0 ? 0 : ctz(x) + 1` to 17 or
                // 33 for some narrowed zeros, so leave it nothing to test.
                const MslExpr lowest = MslExpression::binary(
                    "&", input,
                    MslExpression::binary("-", MslExpression::literal("0", input->type), input,
                                          input->type),
                    input->type);
                return declare_result(
                    operation,
                    MslExpression::binary(
                        "-",
                        MslExpression::literal(
                            std::to_string(operation.operands.front().type.bit_width), result_type),
                        MslExpression::cast(result_type,
                                            MslExpression::call("clz", {lowest}, input->type)),
                        result_type));
            }
            // Float -> integer with an explicit rounding mode. Two things have
            // to be right and neither is the default. The mode must be a real
            // rounding call before the cast, because MSL's cast truncates --
            // dropping it would make __float2int_rn(-1.96) return -1. And the
            // cast must go through a *signed* integer for the signed variants:
            // the IR result type is unsigned, so casting straight to it turns
            // every negative result into 0.
            if (callee->second.rfind("__cumetal_float2int_", 0) == 0 ||
                callee->second.rfind("__cumetal_float2uint_", 0) == 0) {
                if (operation.results.empty() || operation.operands.size() != 1) {
                    fail(&operation, "malformed CUDA float-to-int conversion builtin");
                    return std::nullopt;
                }
                const bool to_signed =
                    callee->second.rfind("__cumetal_float2int_", 0) == 0;
                const std::string mode = callee->second.substr(
                    to_signed ? sizeof("__cumetal_float2int_") - 1
                              : sizeof("__cumetal_float2uint_") - 1);
                const char* rounder = mode == "rne"   ? "rint"
                                      : mode == "rtz" ? "trunc"
                                      : mode == "rtp" ? "ceil"
                                      : mode == "rtn" ? "floor"
                                                      : nullptr;
                if (rounder == nullptr) {
                    fail(&operation, "unknown CUDA float-to-int rounding mode");
                    return std::nullopt;
                }
                if (operation.result_types.empty()) {
                    fail(&operation, "float-to-int conversion has no result type");
                    return std::nullopt;
                }
                const std::uint32_t width =
                    operation.result_types.front().bit_width;
                const MslType result_type = lower_result_type(operation);
                const MslExpr input = expression_for(operation.operands.front());
                const MslExpr rounded =
                    MslExpression::call(rounder, {input}, input->type);
                const MslType integer_type = to_signed ? MslType::sint(width)
                                                       : MslType::uint(width);
                const MslExpr converted =
                    MslExpression::cast(integer_type, rounded);
                return declare_result(
                    operation,
                    integer_type == result_type
                        ? converted
                        : MslExpression::cast(result_type, converted));
            }
            if (callee->second == "__cumetal_float_as_uint" ||
                callee->second == "__cumetal_uint_as_float") {
                if (operation.results.empty() || operation.operands.size() != 1) {
                    fail(&operation, "malformed CUDA bit reinterpretation builtin");
                    return std::nullopt;
                }
                return declare_result(
                    operation,
                    MslExpression::bitcast(lower_result_type(operation),
                                           expression_for(operation.operands.front())));
            }
            std::vector<MslExpr> arguments;
            for (const ir::Operand& operand : operation.operands) {
                arguments.push_back(expression_for(operand));
            }
            const MslType return_type = operation.result_types.empty()
                                            ? MslType::void_type()
                                            : lower_result_type(operation);
            const MslType hidden_atomic_pointer = MslType::pointer(
                atomic_uint_type(), MslAddressSpace::kDevice);
            if (callee->second == "cm_device_clock") {
                const MslExpr tick = MslExpression::call(
                    "cm_device_clock",
                    {MslExpression::identifier("cm_device_clock_counter",
                                               hidden_atomic_pointer)},
                    MslType::uint());
                return declare_result(
                    operation,
                    return_type == MslType::uint()
                        ? tick
                        : MslExpression::cast(return_type, tick));
            }
            if (cumetal::metal::is_cta_reduction_callee(callee->second)) {
                const auto scratch_type = MslType::pointer(atomic_uint_type(), MslAddressSpace::kThreadgroup);
                if (operation.operands.size() != 1 || operation.results.size() != 1) {
                    fail(&operation, "malformed CTA barrier reduction");
                    return std::nullopt;
                }
                // NVVM's barrier0.{popc,and,or} take and return int; the
                // helpers take a predicate and return bool or uint.
                MslExpr predicate = expression_for(operation.operands.front());
                if (!(predicate->type == MslType::boolean()))
                    predicate = MslExpression::binary("!=", predicate,
                        MslExpression::literal("0", predicate->type), MslType::boolean());
                const MslType helper_type =
                    callee->second == "cm_cta_count" ? MslType::uint() : MslType::boolean();
                MslExpr reduced = MslExpression::call(callee->second,
                    {predicate,
                     MslExpression::cast(scratch_type, MslExpression::identifier("cm_cta_scratch",
                         MslType::pointer(MslType::uint(8), MslAddressSpace::kThreadgroup)), true),
                     MslExpression::identifier("cm_thread_position", MslType::vector(MslType::uint(),3))},
                    helper_type);
                if (!(return_type == helper_type)) reduced = MslExpression::cast(return_type, reduced);
                return declare_result(operation, reduced);
            }
            if (callee->second == "cm_grid_sync") {
                return MslStatement::expression(MslExpression::call(
                    "cm_grid_sync",
                    {MslExpression::identifier("cm_grid_barrier",
                                               hidden_atomic_pointer),
                     MslExpression::identifier(
                         "cm_thread_position",
                         MslType::vector(MslType::uint(), 3)),
                     MslExpression::identifier(
                         "cm_threadgroups_per_grid",
                         MslType::vector(MslType::uint(), 3))},
                    MslType::void_type()));
            }
            auto unary_call = [&](std::string name, MslExpr value) {
                return MslExpression::call(std::move(name), {std::move(value)},
                                           return_type);
            };
            auto literal = [&](std::string spelling) {
                return MslExpression::literal(std::move(spelling), return_type);
            };
            auto binary = [&](std::string op, MslExpr left, MslExpr right) {
                return MslExpression::binary(std::move(op), std::move(left),
                                             std::move(right), return_type);
            };
            auto round_even = [&](MslExpr input) {
                // The Apple Metal compiler accepts `rint(float)` but has
                // produced identity-like results on the exercised GPU path.
                // Spell IEEE round-to-nearest-even from stable primitives so
                // CUDA rintf and remainderf do not inherit that miscompile.
                const MslExpr base = unary_call("floor", input);
                const MslExpr fraction = binary("-", input, base);
                const MslExpr lower = MslExpression::binary(
                    "<", fraction, literal("0.5f"), MslType::boolean());
                const MslExpr upper = MslExpression::binary(
                    ">", fraction, literal("0.5f"), MslType::boolean());
                const MslExpr next = binary("+", base, literal("1.0f"));
                const MslExpr even = MslExpression::binary(
                    "==",
                    MslExpression::call(
                        "fmod", {unary_call("fabs", base), literal("2.0f")},
                        return_type),
                    literal("0.0f"), MslType::boolean());
                const MslExpr tied = MslExpression::conditional(
                    even, base, next, return_type);
                const MslExpr rounded = MslExpression::conditional(
                    lower, base,
                    MslExpression::conditional(upper, next, tied, return_type),
                    return_type);
                return MslExpression::call(
                    "copysign", {rounded, input}, return_type);
            };
            auto erf_expression = [&](MslExpr input) {
                // Abramowitz-Stegun 7.1.26, max absolute error about 1.5e-7.
                const MslExpr magnitude = unary_call("fabs", input);
                const MslExpr t = binary(
                    "/", literal("1.0f"),
                    binary("+", literal("1.0f"),
                           binary("*", literal("0.3275911f"), magnitude)));
                MslExpr polynomial = literal("1.061405429f");
                polynomial = binary("+", literal("-1.453152027f"),
                                    binary("*", t, polynomial));
                polynomial = binary("+", literal("1.421413741f"),
                                    binary("*", t, polynomial));
                polynomial = binary("+", literal("-0.284496736f"),
                                    binary("*", t, polynomial));
                polynomial = binary("+", literal("0.254829592f"),
                                    binary("*", t, polynomial));
                const MslExpr decay = unary_call(
                    "exp", MslExpression::unary(
                               "-", binary("*", magnitude, magnitude), return_type));
                const MslExpr positive = binary(
                    "-", literal("1.0f"),
                    binary("*", binary("*", polynomial, t), decay));
                return MslExpression::call("copysign", {positive, input}, return_type);
            };
            if (callee->second == "round" && arguments.size() == 1 &&
                return_type == MslType::floating()) {
                return declare_result(
                    operation, unary_call("cm_libdevice_round", arguments[0]));
            }
            if (callee->second == "expm1" && arguments.size() == 1) {
                return declare_result(
                    operation,
                    binary("-", unary_call("exp", arguments[0]), literal("1.0f")));
            }
            if (callee->second == "log1p" && arguments.size() == 1) {
                return declare_result(
                    operation,
                    unary_call("log", binary("+", literal("1.0f"), arguments[0])));
            }
            if (callee->second == "cbrt" && arguments.size() == 1) {
                const MslExpr magnitude = unary_call("fabs", arguments[0]);
                const MslExpr root = MslExpression::call(
                    "pow", {magnitude, literal("0.3333333333333333f")}, return_type);
                return declare_result(
                    operation,
                    MslExpression::call("copysign", {root, arguments[0]}, return_type));
            }
            if ((callee->second == "erf" || callee->second == "erfc") &&
                arguments.size() == 1) {
                MslExpr value = erf_expression(arguments[0]);
                if (callee->second == "erfc") {
                    value = binary("-", literal("1.0f"), std::move(value));
                }
                return declare_result(operation, std::move(value));
            }
            if (callee->second == "hypot" && arguments.size() == 2) {
                return declare_result(
                    operation,
                    unary_call("sqrt", binary(
                        "+", binary("*", arguments[0], arguments[0]),
                        binary("*", arguments[1], arguments[1]))));
            }
            if (callee->second == "rint" && arguments.size() == 1) {
                return declare_result(operation, round_even(arguments[0]));
            }
            if (callee->second == "remainder" && arguments.size() == 2) {
                const MslExpr quotient = binary("/", arguments[0], arguments[1]);
                return declare_result(
                    operation,
                    binary("-", arguments[0],
                           binary("*", round_even(quotient), arguments[1])));
            }
            if (callee->second == "frexp" && arguments.size() == 2) {
                const MslType exponent_pointer_type =
                    MslType::pointer(MslType::sint(32), MslAddressSpace::kThread);
                const MslExpr exponent_pointer = MslExpression::cast(
                    exponent_pointer_type, arguments[1], true);
                return declare_result(
                    operation,
                    MslExpression::call(
                        "frexp",
                        {arguments[0], MslExpression::unary(
                                           "*", exponent_pointer,
                                           MslType::sint(32))},
                        return_type));
            }
            if (callee->second == "modf" && arguments.size() == 2) {
                const MslType integral_pointer_type =
                    MslType::pointer(MslType::floating(), MslAddressSpace::kThread);
                const MslExpr integral_pointer = MslExpression::cast(
                    integral_pointer_type, arguments[1], true);
                return declare_result(
                    operation,
                    MslExpression::call(
                        "modf",
                        {arguments[0], MslExpression::unary(
                                           "*", integral_pointer,
                                           MslType::floating())},
                        return_type));
            }
            if (callee->second == "sincos" && arguments.size() == 3) {
                // MSL has no sincos; write both results through their output
                // pointers as one sequenced expression.
                const MslType output_pointer_type =
                    MslType::pointer(MslType::floating(), MslAddressSpace::kThread);
                auto store_output = [&](std::size_t index, const char* function) {
                    const MslExpr pointer = MslExpression::cast(
                        output_pointer_type, arguments[index], true);
                    const MslExpr destination = MslExpression::unary(
                        "*", pointer, MslType::floating());
                    return MslExpression::binary(
                        "=", destination,
                        MslExpression::call(function, {arguments[0]},
                                            MslType::floating()),
                        MslType::floating());
                };
                return MslStatement::expression(MslExpression::binary(
                    ",", store_output(1, "sin"), store_output(2, "cos"),
                    MslType::floating()));
            }
            if (callee->second == "__cumetal_fdivide" && arguments.size() == 2) {
                return declare_result(operation,
                                      binary("/", arguments[0], arguments[1]));
            }
            if (callee->second == "__cumetal_rcbrt" && arguments.size() == 1) {
                const MslExpr magnitude = unary_call("fabs", arguments[0]);
                const MslExpr inverse_root = MslExpression::call(
                    "pow", {magnitude, literal("-0.3333333333333333f")},
                    return_type);
                return declare_result(
                    operation,
                    MslExpression::call("copysign", {inverse_root, arguments[0]},
                                        return_type));
            }
            // __nv_frcp_rn: binary32 division is already IEEE rne, so the
            // correctly-rounded reciprocal is a plain 1.0f/x. __nv_frsqrt_rn
            // has no exact reciprocal-sqrt builtin; 1.0f/sqrt(x) is ~1 ulp.
            if (callee->second == "rcp" && arguments.size() == 1) {
                return declare_result(
                    operation, binary("/", literal("1.0f"), arguments[0]));
            }
            if (callee->second == "frsqrt_rn" && arguments.size() == 1) {
                return declare_result(
                    operation,
                    binary("/", literal("1.0f"),
                           unary_call("sqrt", arguments[0])));
            }
            if ((callee->second == "sinpi" || callee->second == "cospi") &&
                arguments.size() == 1) {
                return declare_result(
                    operation, unary_call(callee->second, arguments[0]));
            }
            if (callee->second == "sincospi" && arguments.size() == 3) {
                const MslType output_pointer_type =
                    MslType::pointer(MslType::floating(), MslAddressSpace::kThread);
                auto store_output = [&](std::size_t index, const char* function) {
                    const MslExpr pointer = MslExpression::cast(
                        output_pointer_type, arguments[index], true);
                    const MslExpr destination = MslExpression::unary(
                        "*", pointer, MslType::floating());
                    return MslExpression::binary(
                        "=", destination,
                        MslExpression::call(function, {arguments[0]},
                                            MslType::floating()),
                        MslType::floating());
                };
                return MslStatement::expression(MslExpression::binary(
                    ",", store_output(1, "sinpi"), store_output(2, "cospi"),
                    MslType::floating()));
            }
            if (callee->second == "remquo" && arguments.size() == 3) {
                // remquo(x, y, quo): remainder is x - rne(x/y) * y; the
                // quotient out-param takes the low bits of that integer.
                const MslExpr quotient = MslExpression::call(
                    "cm_libdevice_rne",
                    {binary("/", arguments[0], arguments[1])}, return_type);
                const MslExpr quo_pointer = MslExpression::cast(
                    MslType::pointer(MslType::sint(32), MslAddressSpace::kThread),
                    arguments[2], true);
                const MslExpr store = MslExpression::binary(
                    "=",
                    MslExpression::unary("*", quo_pointer, MslType::sint(32)),
                    MslExpression::cast(MslType::sint(32), quotient),
                    MslType::sint(32));
                return declare_result(
                    operation,
                    MslExpression::binary(
                        ",", store,
                        binary("-", arguments[0],
                               binary("*", quotient, arguments[1])),
                        return_type));
            }
            if (callee->second == "ilogb" && arguments.size() == 1) {
                return declare_result(
                    operation,
                    MslExpression::cast(
                        lower_result_type(operation),
                        MslExpression::call("ilogb", {arguments[0]},
                                            MslType::sint(32))));
            }
            if ((callee->second == "llrint" || callee->second == "llround") &&
                arguments.size() == 1) {
                return declare_result(
                    operation,
                    MslExpression::cast(
                        lower_result_type(operation),
                        MslExpression::call("cm_libdevice_" + callee->second,
                                            {arguments[0]}, MslType::sint(64))));
            }
            // Directed-rounding binary32 intrinsics __f<op>_{rd,ru,rz}: widen
            // each operand to binary64 exactly, run the correctly-rounded
            // vf64 op, and convert back with the requested rounding. add/sub/
            // mul of two binary32 values are exact in binary64 so the result
            // is the exact directed rounding; div/rcp/sqrt/fma round the
            // quotient through binary64 first, so they can sit one binary32
            // ulp from the exact directed result in rare boundary cases.
            if (callee->second.size() > 3) {
                const std::string_view suffix(callee->second.data() +
                                                  callee->second.size() - 3,
                                              3);
                const std::string stem =
                    callee->second.substr(0, callee->second.size() - 3);
                static const std::unordered_map<std::string, const char*>
                    kDirectedF32 = {
                        {"fadd", "vf64_add_round"},
                        {"fsub", "vf64_sub_round"},
                        {"fmul", "vf64_mul_round"},
                        {"fdiv", "vf64_div_round"},
                        {"fsqrt", "vf64_sqrt_round"},
                        {"fmaf", "vf64_fma_round"},
                    };
                const auto directed = kDirectedF32.find(stem);
                const char* rounding =
                    suffix == "_rd" ? "2u" :
                    suffix == "_ru" ? "3u" :
                    suffix == "_rz" ? "1u" : nullptr;
                if ((directed != kDirectedF32.end() || stem == "frcp") &&
                    rounding != nullptr) {
                    auto widen = [](const MslExpr& value) {
                        return MslExpression::call(
                            "cm_fp64_fast_f32_to_f64",
                            {MslExpression::bitcast(MslType::uint(), value)},
                            MslType::uint(64));
                    };
                    const MslExpr mode_literal = MslExpression::literal(
                        rounding, MslType::uint());
                    MslExpr wide_result;
                    if (stem == "frcp") {
                        const MslExpr one = MslExpression::literal(
                            "0x3FF0000000000000ul", MslType::uint(64));
                        wide_result = MslExpression::call(
                            "vf64_div_round",
                            {one, widen(arguments[0]), mode_literal},
                            MslType::uint(64));
                    } else {
                        std::vector<MslExpr> wide_args;
                        wide_args.reserve(arguments.size() + 1);
                        for (const MslExpr& argument : arguments) {
                            wide_args.push_back(widen(argument));
                        }
                        wide_args.push_back(mode_literal);
                        wide_result = MslExpression::call(
                            directed->second, std::move(wide_args),
                            MslType::uint(64));
                    }
                    return declare_result(
                        operation,
                        MslExpression::bitcast(
                            MslType::floating(),
                            MslExpression::call(
                                "vf64_f64_to_f32",
                                {wide_result,
                                 MslExpression::literal(rounding,
                                                        MslType::uint())},
                                MslType::uint())));
                }
            }
            // Expansions with no Metal builtin live in
            // cumetal_libdevice_support.metal, textually included (typed path)
            // or linked (AIR path) when generated code references them.
            static const std::unordered_set<std::string> kLibdeviceHelpers = {
                "logb",     "erfcx",    "normcdf",  "normcdfinv",
                "erfinv",   "erfcinv",  "tgamma",   "lgamma",
                "norm3d",   "norm4d",   "rhypot",   "rnorm3d",  "rnorm4d",
            };
            if (kLibdeviceHelpers.contains(callee->second)) {
                return declare_result(
                    operation,
                    MslExpression::call("cm_libdevice_" + callee->second,
                                        std::move(arguments), return_type));
            }
            if (callee->second == "pow" && arguments.size() == 2 &&
                operation.operands.size() == 2 &&
                operation.operands[1].type.kind == ir::TypeKind::kInteger) {
                // __nv_powif carries an integer exponent; MSL pow takes floats.
                arguments[1] =
                    MslExpression::cast(return_type, arguments[1]);
            }
            const auto callee_function = std::find_if(
                module.functions.begin(), module.functions.end(),
                [&](const ir::Function& candidate) {
                    return candidate.name == callee->second;
                });
            const bool guarded_callee =
                trap_guarded && callee_function != module.functions.end() &&
                guarded_trap_helpers.contains(callee->second);
            const std::string direct_callee =
                guarded_callee ? guarded_trap_helper_name(callee->second)
                               : callee->second;
            if (callee_function != module.functions.end()) {
                const std::size_t count =
                    std::min(arguments.size(), callee_function->arguments.size());
                for (std::size_t i = 0; i < count; ++i) {
                    if (callee_function->mixed_pointer_address_spaces.contains(
                            callee_function->arguments[i].value)) {
                        continue;
                    }
                    const MslType expected =
                        lower_type(callee_function->arguments[i].type);
                    if (arguments[i]->type.kind == MslTypeKind::kPointer &&
                        expected.kind == MslTypeKind::kPointer &&
                        arguments[i]->type != expected) {
                        arguments[i] =
                            MslExpression::cast(expected, arguments[i], true);
                    }
                }
            }
            const auto callee_shared = shared_usage.find(callee->second);
            if (callee_shared != shared_usage.end()) {
                for (const std::string& global : callee_shared->second) {
                    arguments.push_back(MslExpression::identifier(
                        shared_parameter_name(global),
                        MslType::pointer(MslType::uint(8), shared_space())));
                }
            }
            const auto callee_wide_atomic = wide_atomic_usage.find(callee->second);
            if (callee_wide_atomic != wide_atomic_usage.end() &&
                callee_wide_atomic->second) {
                const MslType atomic_uint = {
                    .kind = MslTypeKind::kStruct,
                    .struct_name = "atomic_uint",
                };
                arguments.push_back(MslExpression::identifier(
                    "cm_atomic_lock_bank",
                    MslType::pointer(atomic_uint, MslAddressSpace::kDevice)));
            }
            const auto callee_usage = builtin_usage.find(callee->second);
            if (callee_usage != builtin_usage.end()) {
                const BuiltinUsage& required = callee_usage->second;
                if (required.device_clock) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_device_clock_counter",
                        MslType::pointer(atomic_uint_type(),
                                         MslAddressSpace::kDevice)));
                }
                if (required.grid_barrier) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_grid_barrier",
                        MslType::pointer(atomic_uint_type(),
                                         MslAddressSpace::kDevice)));
                }
                if (required.cta_any) arguments.push_back(MslExpression::identifier("cm_cta_scratch",
                    MslType::pointer(MslType::uint(8), MslAddressSpace::kThreadgroup)));
                if (required.thread_position) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_thread_position", MslType::vector(MslType::uint(), 3)));
                }
                if (required.threadgroup_position) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_threadgroup_position", MslType::vector(MslType::uint(), 3)));
                }
                if (required.threads_per_threadgroup) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_threads_per_threadgroup", MslType::vector(MslType::uint(), 3)));
                }
                if (required.threadgroups_per_grid) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_threadgroups_per_grid", MslType::vector(MslType::uint(), 3)));
                }
                if (required.lane_id) {
                    arguments.push_back(MslExpression::identifier(
                        "cm_lane_id", MslType::uint()));
                }
            }
            if (guarded_callee) {
                arguments.push_back(MslExpression::identifier(
                    abi::kTrapStatusName,
                    MslType::pointer(atomic_uint_type(),
                                     MslAddressSpace::kDevice)));
            }
            const bool polymorphic_callee =
                callee_function != module.functions.end() &&
                !callee_function->mixed_pointer_address_spaces.empty();
            std::optional<std::size_t> mixed_argument;
            if (!pointer_specialization.has_value()) {
                for (std::size_t i = 0; i < operation.operands.size(); ++i) {
                    if (operation.operands[i].kind == ir::OperandKind::kValue &&
                        is_mixed_pointer(operation.operands[i].value)) {
                        mixed_argument = i;
                        break;
                    }
                }
            }
            if (polymorphic_callee && mixed_argument.has_value()) {
                if (operation.results.empty()) {
                    fail(&operation,
                         "void calls through mixed CUDA pointers require statement dispatch");
                    return std::nullopt;
                }
                if (callee_function->mixed_pointer_return_spaces != 0) {
                    fail(&operation,
                         "calls through a tagged mixed pointer to a helper whose pointer "
                         "return depends on the argument's address space are unsupported");
                    return std::nullopt;
                }
                auto specialized_arguments = [&](ir::AddressSpace space) {
                    std::vector<MslExpr> result = arguments;
                    const std::size_t count = std::min(
                        operation.operands.size(), callee_function->arguments.size());
                    for (std::size_t i = 0; i < count; ++i) {
                        if (operation.operands[i].kind != ir::OperandKind::kValue ||
                            !is_mixed_pointer(operation.operands[i].value)) {
                            continue;
                        }
                        ir::Type pointer_type = callee_function->arguments[i].type;
                        pointer_type.address_space = space;
                        result[i] = MslExpression::cast(
                            lower_type(pointer_type), arguments[i], true);
                    }
                    return result;
                };
                const MslExpr device_call = MslExpression::call(
                    specialized_callee(direct_callee, ir::AddressSpace::kDevice),
                    specialized_arguments(ir::AddressSpace::kDevice), return_type);
                const MslExpr threadgroup_call = MslExpression::call(
                    specialized_callee(direct_callee, ir::AddressSpace::kThreadgroup),
                    specialized_arguments(ir::AddressSpace::kThreadgroup), return_type);
                const ir::ValueId mixed_value =
                    operation.operands[*mixed_argument].value;
                const MslExpr is_device = MslExpression::binary(
                    "==", mixed_pointer_tags.at(mixed_value),
                    MslExpression::literal(
                        std::to_string(static_cast<unsigned>(ir::AddressSpace::kDevice)) +
                            "u",
                        MslType::uint()),
                    MslType::boolean());
                return declare_result(
                    operation,
                    MslExpression::conditional(is_device, device_call,
                                               threadgroup_call, return_type));
            }
            if (polymorphic_callee) {
                std::optional<ir::AddressSpace> concrete_specialization;
                const std::size_t count = std::min(
                    operation.operands.size(), callee_function->arguments.size());
                for (std::size_t i = 0; i < count; ++i) {
                    if (!callee_function->mixed_pointer_address_spaces.contains(
                            callee_function->arguments[i].value) ||
                        arguments[i]->type.kind != MslTypeKind::kPointer) {
                        continue;
                    }
                    ir::AddressSpace space = ir::AddressSpace::kNone;
                    if (arguments[i]->type.address_space == MslAddressSpace::kDevice) {
                        space = ir::AddressSpace::kDevice;
                    } else if (arguments[i]->type.address_space ==
                               MslAddressSpace::kConstant) {
                        space = ir::AddressSpace::kConstant;
                    } else if (arguments[i]->type.address_space ==
                               MslAddressSpace::kThreadgroup) {
                        space = ir::AddressSpace::kThreadgroup;
                    } else if (arguments[i]->type.address_space ==
                               MslAddressSpace::kThread) {
                        space = ir::AddressSpace::kPrivate;
                    }
                    if (space == ir::AddressSpace::kNone) continue;
                    if (concrete_specialization.has_value() &&
                        *concrete_specialization != space) {
                        fail(&operation,
                             "polymorphic helper call has multiple concrete address spaces");
                        return std::nullopt;
                    }
                    concrete_specialization = space;
                }
                if (concrete_specialization.has_value()) {
                    for (std::size_t i = 0; i < count; ++i) {
                        if (!callee_function->mixed_pointer_address_spaces.contains(
                                callee_function->arguments[i].value)) {
                            continue;
                        }
                        ir::Type expected_type = callee_function->arguments[i].type;
                        expected_type.address_space = *concrete_specialization;
                        arguments[i] = MslExpression::cast(
                            lower_type(expected_type), arguments[i], true);
                    }
                    MslType callee_return_type = return_type;
                    if (callee_function->mixed_pointer_return_spaces != 0 &&
                        callee_function->return_type.is_pointer()) {
                        ir::Type specialized = callee_function->return_type;
                        specialized.address_space = *concrete_specialization;
                        callee_return_type = lower_type(specialized);
                    }
                    MslExpr call = MslExpression::call(
                        specialized_callee(direct_callee,
                                           *concrete_specialization),
                        std::move(arguments), callee_return_type);
                    if (!(callee_return_type == return_type)) {
                        call = MslExpression::cast(return_type, call, true);
                    }
                    if (operation.results.empty()) {
                        return MslStatement::expression(std::move(call));
                    }
                    return declare_result(operation, std::move(call));
                }
            }
            MslExpr call = MslExpression::call(direct_callee, std::move(arguments), return_type);
            if (operation.results.empty()) return MslStatement::expression(std::move(call));
            return declare_result(operation, std::move(call));
        }

        if (operation.opcode == ir::OpCode::kNegate) {
            if (operation.attributes.contains("fp64_mode")) {
                return declare_result(
                    operation,
                    MslExpression::binary(
                        "^", expression_for(operation.operands.front()),
                        MslExpression::literal("0x8000000000000000ul",
                                               MslType::uint(64)),
                        MslType::uint(64)));
            }
            return declare_result(
                operation,
                MslExpression::unary("-", expression_for(operation.operands.front()),
                                     lower_result_type(operation)));
        }

        if (operation.opcode == ir::OpCode::kCompare) {
            MslExpr left = expression_for(operation.operands[0]);
            MslExpr right = expression_for(operation.operands[1]);
            if (left->type.kind == MslTypeKind::kPointer &&
                right->type.kind == MslTypeKind::kPointer &&
                left->type.address_space == right->type.address_space &&
                !(left->type == right->type)) {
                // Opaque LLVM pointers can reach the same comparison through
                // differently inferred GEP pointees.  CUDA compares addresses,
                // not pointee types; normalize both operands to byte pointers
                // so Metal C++ accepts that address comparison.
                const MslType byte_pointer = MslType::pointer(
                    MslType::uint(8), left->type.address_space);
                left = MslExpression::cast(byte_pointer, left, true);
                right = MslExpression::cast(byte_pointer, right, true);
            }
            if ((left->type.kind == MslTypeKind::kPointer) !=
                (right->type.kind == MslTypeKind::kPointer)) {
                // A pointer compared against an integer (a saved device
                // address crossing the host API as u64) compares addresses:
                // spell the pointer side as its integer address.
                if (left->type.kind == MslTypeKind::kPointer)
                    left = MslExpression::cast(MslType::uint(64), left, true);
                else
                    right = MslExpression::cast(MslType::uint(64), right, true);
            }
            if (operation.attributes.contains("fp64_mode")) {
                const std::string predicate = operation.attributes.contains("predicate")
                                                  ? operation.attributes.at("predicate")
                                                  : "eq";
                const std::string prefix =
                    operation.attributes.at("fp64_mode") == "fast48"
                        ? "cm_fp64_fast_"
                        : operation.attributes.at("fp64_mode") == "wide48"
                            ? "cm_fp64_wide_"
                            : "vf64_";
                const auto boolean = [&](const char* op, MslExpr a, MslExpr b) {
                    return MslExpression::binary(op, std::move(a), std::move(b), MslType::boolean());
                };
                const auto negate = [&](MslExpr value) {
                    return MslExpression::unary("!", std::move(value), MslType::boolean());
                };
                const MslExpr unordered = boolean("||",
                    MslExpression::call("cm_fp64_nan", {left}, MslType::boolean()),
                    MslExpression::call("cm_fp64_nan", {right}, MslType::boolean()));
                if (predicate == "nan" || predicate == "num")
                    return declare_result(operation, predicate == "nan" ? unordered : negate(unordered));
                const bool unordered_relation = predicate == "equ" || predicate == "ltu" ||
                    predicate == "leu" || predicate == "gtu" || predicate == "geu";
                std::string ordered = predicate;
                if (unordered_relation) ordered.pop_back();
                const bool invert = ordered == "ne" || ordered == "neu" || ordered == "one";
                std::string relation = "eq";
                if (ordered == "lt" || ordered == "gt") relation = "lt";
                if (ordered == "le" || ordered == "ge") relation = "le";
                if (ordered == "gt" || ordered == "ge") std::swap(left, right);
                MslExpr compared = MslExpression::call(
                    prefix + relation, {left, right}, MslType::boolean());
                if (invert) compared = negate(compared);
                if (unordered_relation) compared = boolean("||", compared, unordered);
                else if (ordered == "one") compared = boolean("&&", compared, negate(unordered));
                return declare_result(operation, compared);
            }
            if (operation.attributes.contains("signed") &&
                operation.attributes.at("signed") == "true" &&
                operation.operands[0].type.kind == ir::TypeKind::kInteger) {
                const MslType signed_type =
                    MslType::sint(operation.operands[0].type.bit_width);
                left = MslExpression::cast(signed_type, left);
                right = MslExpression::cast(signed_type, right);
            }
            left = unsigned_constant_operand(operation, left, right);
            // IEEE unordered and ordered-not-equal predicates. C++ relational
            // operators are the ordered forms and `!=` the unordered one, so
            // the rest are spelled through their complements and
            // isunordered(); this holds only because generated MSL is compiled
            // without fast-math, which would fold every NaN test away.
            if (operation.operands[0].type.kind == ir::TypeKind::kFloat) {
                const auto predicate = operation.attributes.find("predicate");
                const std::string value =
                    predicate == operation.attributes.end() ? "eq" : predicate->second;
                const auto compare = [&](const char* op, const MslExpr& a, const MslExpr& b) {
                    return MslExpression::binary(op, a, b, MslType::boolean());
                };
                const auto negate = [&](const MslExpr& e) {
                    return MslExpression::unary("!", e, MslType::boolean());
                };
                const auto unordered = [&] {
                    return MslExpression::call("isunordered", {left, right}, MslType::boolean());
                };
                std::optional<MslExpr> unordered_form;
                if (value == "equ") {
                    unordered_form = MslExpression::binary("||", compare("==", left, right),
                                                           unordered(), MslType::boolean());
                } else if (value == "one") {
                    unordered_form = MslExpression::binary("||", compare("<", left, right),
                                                           compare(">", left, right),
                                                           MslType::boolean());
                } else if (value == "ltu") {
                    unordered_form = negate(compare(">=", left, right));
                } else if (value == "leu") {
                    unordered_form = negate(compare(">", left, right));
                } else if (value == "gtu") {
                    unordered_form = negate(compare("<=", left, right));
                } else if (value == "geu") {
                    unordered_form = negate(compare("<", left, right));
                } else if (value == "nan") {
                    unordered_form = unordered();
                } else if (value == "num") {
                    unordered_form = negate(unordered());
                }
                if (unordered_form.has_value()) {
                    return declare_result(operation, *unordered_form);
                }
            }
            return declare_result(
                operation,
                MslExpression::binary(
                    compare_spelling(operation), left, right, MslType::boolean()));
        }

        if (operation.opcode == ir::OpCode::kSelect) {
            return declare_result(
                operation,
                MslExpression::conditional(
                    expression_for(operation.operands[0]),
                    expression_for(operation.operands[1]),
                    expression_for(operation.operands[2]),
                    lower_result_type(operation)));
        }

        if (operation.opcode == ir::OpCode::kConvert ||
            operation.opcode == ir::OpCode::kAddressSpaceCast) {
            if (operation.results.empty() || operation.operands.empty()) {
                fail(&operation, "malformed conversion");
                return std::nullopt;
            }
            if (operation.opcode == ir::OpCode::kConvert &&
                operation.operands.front().type.is_pointer() &&
                operation.result_types.front().kind == ir::TypeKind::kInteger &&
                operation.result_types.front().bit_width < 64) {
                fail(&operation, "observable pointer-to-integer conversion has no faithful MSL representation");
                return std::nullopt;
            }
            const bool reinterpret =
                operation.opcode == ir::OpCode::kAddressSpaceCast &&
                operation.operands.front().type.is_pointer();
            if (operation.operands.front().kind == ir::OperandKind::kImmediate &&
                operation.operands.front().text == "null" &&
                operation.result_types.front().is_pointer()) {
                return declare_result(
                    operation,
                    MslExpression::literal("nullptr", lower_result_type(operation)));
            }
            if (operation.attributes.contains("fp64_conversion") &&
                operation.attributes.at("fp64_conversion") == "round_int") {
                const std::string mode = operation.attributes.contains("fp64_mode")
                                             ? operation.attributes.at("fp64_mode")
                                             : "fast48";
                const std::string target = mode == "fast48"
                                               ? "cm_fp64_fast_round_int"
                                               : "vf64_round_to_int";
                std::vector<MslExpr> arguments = {
                    expression_for(operation.operands.front()),
                    MslExpression::literal(
                        operation.attributes.at("rounding_mode"), MslType::uint()),
                };
                if (mode != "fast48") {
                    arguments.push_back(MslExpression::literal(
                        "false", MslType::boolean()));
                }
                return declare_result(
                    operation, MslExpression::call(
                                   target, std::move(arguments), MslType::uint(64)));
            }
            if (operation.operands.front().type == operation.result_types.front()) {
                return declare_result(operation,
                                      expression_for(operation.operands.front()));
            }
            if (operation.attributes.contains("bitcast") &&
                operation.attributes.at("bitcast") == "true") {
                if (lower_result_type(operation) ==
                    expression_for(operation.operands.front())->type) {
                    return declare_result(
                        operation, expression_for(operation.operands.front()));
                }
                return declare_result(
                    operation,
                    MslExpression::bitcast(lower_result_type(operation),
                                           expression_for(operation.operands.front())));
            }
            if (operation.attributes.contains("pointer_integer") &&
                operation.attributes.at("pointer_integer") == "true") {
                return declare_result(
                    operation,
                    MslExpression::cast(lower_result_type(operation),
                                        expression_for(operation.operands.front()), true));
            }
            if (operation.attributes.contains("fp64_conversion")) {
                const std::string& conversion =
                    operation.attributes.at("fp64_conversion");
                const MslExpr input = expression_for(operation.operands.front());
                // The importer records the rounding mode on conversion ops
                // (0=rne, 1=rtz, 2=rtn, 3=rtp). The defaults match the bare
                // PTX forms: f64->int defaults to rtz, the rest to rne.
                const auto rounding_literal = [&](const char* fallback) {
                    return MslExpression::literal(
                        operation.attributes.contains("rounding_mode")
                            ? operation.attributes.at("rounding_mode")
                            : fallback,
                        MslType::uint());
                };
                if (conversion == "f32_to_f64") {
                    return declare_result(
                        operation, MslExpression::call(
                                       "cm_fp64_fast_f32_to_f64",
                                       {MslExpression::bitcast(MslType::uint(), input)},
                                       MslType::uint(64)));
                }
                if (conversion == "f64_to_f32") {
                    const MslExpr raw = MslExpression::call(
                        "vf64_f64_to_f32",
                        {input, rounding_literal("0u")},
                        MslType::uint());
                    return declare_result(
                        operation, MslExpression::bitcast(MslType::floating(), raw));
                }
                const bool input64 = operation.operands.front().type.bit_width == 64;
                if (conversion == "signed_to_f64" ||
                    conversion == "unsigned_to_f64") {
                    const std::string callee =
                        "vf64_" + std::string(conversion == "signed_to_f64" ? "i" : "ui") +
                        (input64 ? "64" : "32") + "_to_f64";
                    return declare_result(
                        operation, MslExpression::call(
                                       callee,
                                       {input, rounding_literal("0u")},
                                       MslType::uint(64)));
                }
                const bool output64 = operation.result_types.front().bit_width == 64;
                const std::string callee =
                    "vf64_f64_to_" +
                    std::string(conversion == "f64_to_signed" ? "i" : "ui") +
                    (output64 ? "64" : "32");
                return declare_result(
                    operation, MslExpression::call(
                                   callee,
                                   {input, rounding_literal("1u"),
                                    MslExpression::literal("true", MslType::boolean())},
                                   lower_result_type(operation)));
            }
            MslExpr input = expression_for(operation.operands.front());
            if (operation.operands.front().type.kind == ir::TypeKind::kFloat &&
                operation.result_types.front().kind == ir::TypeKind::kInteger) {
                const std::string rounding = operation.attributes.contains("rounding_mode")
                    ? operation.attributes.at("rounding_mode") : "1u";
                const char* rounder = rounding == "0u" ? "rint" : rounding == "1u" ? "trunc"
                    : rounding == "2u" ? "floor" : rounding == "3u" ? "ceil" : nullptr;
                if (rounder == nullptr) {
                    fail(&operation, "unknown float-to-integer conversion rounding mode");
                    return std::nullopt;
                }
                const bool signed_output = operation.attributes.contains("signed_output") &&
                    operation.attributes.at("signed_output") == "true";
                const auto source_bits = operation.operands.front().type.bit_width;
                const auto destination_bits = operation.result_types.front().bit_width;
                if (source_bits == 16 || source_bits == 32) {
                    if (destination_bits != 8 && destination_bits != 16 &&
                        destination_bits != 32 && destination_bits != 64) {
                        fail(&operation, "unsupported float-to-integer destination width");
                        return std::nullopt;
                    }
                    // PTX clamps before the wider register-container extension.
                    // Never round MAXINT to a float: for s32/s64/u32/u64 it can
                    // become the first out-of-range power of two. That exact
                    // power is instead an exclusive upper conversion bound.
                    const MslType result_type = lower_result_type(operation);
                    const auto result_bits = [&](std::uint64_t bits) {
                        return MslExpression::cast(result_type, MslExpression::literal(
                            std::to_string(bits) + "ul", MslType::uint(64)));
                    };
                    const auto integer_literal = [](std::uint32_t bits) {
                        return MslExpression::literal(std::to_string(bits) + "u", MslType::uint());
                    };
                    const auto compare = [](const char* op, MslExpr left, MslExpr right) {
                        return MslExpression::binary(op, std::move(left), std::move(right),
                                                     MslType::boolean());
                    };
                    const MslExpr raw = MslExpression::cast(MslType::uint(),
                        MslExpression::bitcast(MslType::uint(source_bits), input));
                    const std::uint32_t sign_bit = source_bits == 16 ? 0x8000u : 0x80000000u;
                    const std::uint32_t infinity = source_bits == 16 ? 0x7c00u : 0x7f800000u;
                    const std::uint32_t minimum_normal = source_bits == 16 ? 0x400u : 0x800000u;
                    const MslExpr magnitude = MslExpression::binary(
                        "&", raw, integer_literal(sign_bit - 1), MslType::uint());
                    const MslExpr negative = compare("!=", MslExpression::binary(
                        "&", raw, integer_literal(sign_bit), MslType::uint()), integer_literal(0));
                    const MslExpr subnormal = MslExpression::binary("&&",
                        compare(">", magnitude, integer_literal(0)),
                        compare("<", magnitude, integer_literal(minimum_normal)), MslType::boolean());
                    const bool flush_subnormal = source_bits == 32 &&
                        operation.attributes.contains("flush_subnormal") &&
                        operation.attributes.at("flush_subnormal") == "true";
                    const std::uint64_t sign_result = std::uint64_t{1} << (destination_bits - 1);
                    const std::uint64_t maximum = signed_output ? sign_result - 1 :
                        destination_bits == 64 ? std::numeric_limits<std::uint64_t>::max() :
                        (std::uint64_t{1} << destination_bits) - 1;
                    const MslExpr zero = result_bits(0);
                    MslExpr subnormal_result = zero;
                    // Bit classification also preserves directed rounding when
                    // the target's arithmetic would flush a subnormal operand.
                    if (!flush_subnormal && rounding == "2u" && signed_output)
                        subnormal_result = MslExpression::conditional(
                            negative, result_bits(maximum * 2 + 1), zero, result_type);
                    else if (!flush_subnormal && rounding == "3u")
                        subnormal_result = MslExpression::conditional(
                            negative, zero, result_bits(1), result_type);
                    const auto upper_power = signed_output ? destination_bits - 1 : destination_bits;
                    const std::string upper = upper_power == 64 ? "18446744073709551616" :
                        std::to_string(std::uint64_t{1} << upper_power);
                    const MslType f32 = MslType::floating();
                    const MslExpr rounded = MslExpression::call(rounder,
                        {MslExpression::cast(f32, input)}, f32);
                    const MslExpr below = compare("<=", rounded, MslExpression::literal(
                        signed_output ? "-" + upper + ".0f" : "0.0f", f32));
                    const MslExpr above = compare(">=", rounded,
                        MslExpression::literal(upper + ".0f", f32));
                    MslExpr converted = MslExpression::cast(signed_output
                        ? MslType::sint(destination_bits) : result_type, rounded);
                    if (signed_output) converted = MslExpression::bitcast(result_type, converted);
                    // Scalar ?: evaluates only its selected branch. In
                    // particular, neither NaN nor an out-of-range value may
                    // reach the numeric cast (Metal select() would be eager).
                    const MslExpr clamped = MslExpression::conditional(below,
                        result_bits(signed_output ? sign_result : 0),
                        MslExpression::conditional(above, result_bits(maximum), converted, result_type),
                        result_type);
                    // Round-to-nearest and truncation take every subnormal,
                    // flushed or not, to zero, which the numeric path already
                    // yields; only floor and ceil need the classification.
                    // `(int)x` is the commonest conversion in CUDA code, and
                    // the test is three instructions of it.
                    const bool subnormal_to_zero = rounding == "0u" || rounding == "1u";
                    return declare_result(operation, MslExpression::conditional(
                        compare(">", magnitude, integer_literal(infinity)),
                        result_bits(destination_bits == 64 ? sign_result : 0),
                        subnormal_to_zero
                            ? clamped
                            : MslExpression::conditional(subnormal, subnormal_result, clamped, result_type),
                        result_type));
                }
                input = MslExpression::call(rounder, {input}, input->type);
                const MslType numeric_type = signed_output
                    ? MslType::sint(operation.result_types.front().bit_width) : lower_result_type(operation);
                const MslExpr converted = MslExpression::cast(numeric_type, input);
                // Converting a negative float directly to uint loses the
                // signed result. Perform the signed numeric conversion first,
                // then retain its bits in the IR's unsigned storage type.
                return declare_result(operation, signed_output
                    ? MslExpression::bitcast(lower_result_type(operation), converted) : converted);
            }
            const bool signed_input = operation.attributes.contains("signed_input") &&
                                      operation.attributes.at("signed_input") == "true";
            const ir::Type& source_type = operation.operands.front().type;
            if (signed_input && operation.result_types.front().kind == ir::TypeKind::kInteger &&
                (source_type.kind == ir::TypeKind::kPredicate ||
                 (source_type.kind == ir::TypeKind::kInteger && source_type.bit_width == 1))) {
                // A sign-extended true bit is all ones, not the 1 that a bool
                // numeric cast yields.
                const MslType result_type = lower_result_type(operation);
                return declare_result(operation, MslExpression::conditional(
                    input, MslExpression::cast(result_type, MslExpression::literal(
                               "-1", MslType::sint(operation.result_types.front().bit_width))),
                    MslExpression::literal("0", result_type), result_type));
            }
            if (signed_input && source_type.kind == ir::TypeKind::kInteger) {
                input = MslExpression::cast(
                    MslType::sint(operation.operands.front().type.bit_width), input);
            } else if (operation.operands.front().type.kind == ir::TypeKind::kInteger &&
                       operation.result_types.front().kind == ir::TypeKind::kInteger &&
                       operation.result_types.front().bit_width > operation.operands.front().type.bit_width) {
                // Literal spelling is not its IR width: ulong(-1) sign-extends
                // the C++ literal, whereas widening a u32 -1 requires
                // ulong(uint(-1)). Establish the source bit pattern first.
                input = MslExpression::cast(lower_type(operation.operands.front().type), input);
            }
            return declare_result(
                operation,
                MslExpression::cast(lower_result_type(operation), input, reinterpret));
        }

        if (operation.opcode == ir::OpCode::kAlloca) {
            if (operation.results.size() != 1 || operation.result_types.size() != 1 ||
                !operation.result_types.front().is_pointer() ||
                operation.result_types.front().pointee() == nullptr) {
                fail(&operation, "malformed thread-local allocation");
                return std::nullopt;
            }
            const ir::ValueId result_value = operation.results.front();
            const auto alignment = operation.attributes.contains("alignment")
                ? std::stoull(operation.attributes.at("alignment")) : 0;
            if (const auto byte_size = operation.attributes.find("byte_size");
                byte_size != operation.attributes.end()) {
                const std::string storage_name = value_name(result_value) + "_storage";
                const MslType pointer_type = lower_result_type(operation);
                values[result_value] =
                    MslExpression::identifier(storage_name, pointer_type);
                if (cfg_dispatcher_mode || predeclared_ssa_storage) {
                    return std::nullopt;
                }
                return MslStatement::private_byte_array(
                    storage_name, std::stoull(byte_size->second), std::max<std::uint64_t>(1, alignment));
            }
            const MslType storage_type =
                lower_type(*operation.result_types.front().pointee());
            const std::string storage_name = value_name(result_value) + "_storage";
            const MslExpr storage =
                MslExpression::identifier(storage_name, storage_type);
            values[result_value] = MslExpression::unary(
                "&", storage, lower_result_type(operation));
            if (cfg_dispatcher_mode || predeclared_ssa_storage) {
                return std::nullopt;
            }
            return MslStatement::variable(storage_type, storage_name, std::nullopt, false, alignment);
        }

        if (operation.opcode == ir::OpCode::kLoad) {
            if (operation.results.empty() || operation.operands.empty()) {
                fail(&operation, "malformed load");
                return std::nullopt;
            }
            const MslType value_type = lower_result_type(operation);
            MslType memory_type = value_type;
            // A PTX pointer is stored in a .u64/.b64 slot, but Metal must load
            // it through an address-space-qualified pointer-to-pointer. Loading
            // an ulong first and applying a C++ functional cast emits invalid
            // MSL and loses the pointee address space.
            if (!operation.result_types.front().is_pointer() &&
                operation.attributes.contains("memory_bit_width")) {
                const std::uint32_t bits = static_cast<std::uint32_t>(
                    std::stoul(operation.attributes.at("memory_bit_width")));
                const bool is_signed = operation.attributes.contains("signed") &&
                                       operation.attributes.at("signed") == "true";
                memory_type = is_signed ? MslType::sint(bits) : MslType::uint(bits);
            }
            const MslExpr source_pointer = expression_for(operation.operands.front());
            const MslAddressSpace address_space =
                raw_address_space(source_pointer, operation.operands.front());
            const MslType pointer_type = memory_access_pointer(memory_type, address_space);
            const MslExpr pointer =
                MslExpression::cast(pointer_type, source_pointer, true);
            MslExpr loaded = MslExpression::unary("*", pointer, memory_type);
            if (!(memory_type == value_type)) {
                const bool bit_container =
                    operation.result_types.front().kind == ir::TypeKind::kFloat &&
                    memory_type.kind == MslTypeKind::kUInt &&
                    operation.result_types.front().bit_width ==
                        static_cast<std::uint32_t>(
                            std::stoul(operation.attributes.at("memory_bit_width")));
                loaded = bit_container
                             ? MslExpression::bitcast(value_type, loaded)
                             : MslExpression::cast(value_type, loaded);
            }
            return declare_result(
                operation, loaded);
        }

        if (operation.opcode == ir::OpCode::kStore) {
            if (operation.operands.size() < 2) {
                fail(&operation, "malformed store");
                return std::nullopt;
            }
            const MslExpr stored_value = expression_for(operation.operands[1]);
            const MslType stored_type =
                stored_value->type.kind == MslTypeKind::kReference &&
                        stored_value->type.element != nullptr
                    ? *stored_value->type.element
                    : stored_value->type;
            const MslExpr destination_pointer = expression_for(operation.operands.front());
            const MslAddressSpace address_space =
                raw_address_space(destination_pointer, operation.operands.front());
            const MslType pointer_type = memory_access_pointer(stored_type, address_space);
            const MslExpr pointer =
                MslExpression::cast(pointer_type, destination_pointer, true);
            return MslStatement::assignment(
                MslExpression::unary("*", pointer, stored_type), stored_value);
        }

        if (operation.opcode == ir::OpCode::kMetalBarrier) {
            const std::string barrier =
                operation.memory_scope == ir::MemoryScope::kSimdgroup
                    ? "simdgroup_barrier"
                    : "threadgroup_barrier";
            // In a spill variant __shared__ data lives in device memory, so
            // the barrier must order device memory as well.
            const bool spilled = operation.attributes.contains("shared_in_device_memory");
            return MslStatement::expression(
                MslExpression::call(
                    barrier,
                    {MslExpression::literal(spilled ? "mem_flags::mem_threadgroup | mem_flags::mem_device"
                                                    : "mem_flags::mem_threadgroup",
                                            MslType::uint())},
                    MslType::void_type()));
        }

        if (operation.opcode == ir::OpCode::kMetalFence) {
            const bool threadgroup_scope =
                operation.memory_scope == ir::MemoryScope::kThreadgroup;
            const std::string flag =
                !threadgroup_scope ? "mem_flags::mem_device"
                : operation.attributes.contains("shared_in_device_memory")
                    ? "mem_flags::mem_threadgroup | mem_flags::mem_device"
                    : "mem_flags::mem_threadgroup";
            const std::string ordering =
                operation.attributes.contains("cuda_membar")
                    ? "memory_order_seq_cst"
                    : operation.memory_ordering == ir::MemoryOrdering::kAcquire
                          ? "memory_order_acquire"
                          : operation.memory_ordering == ir::MemoryOrdering::kRelease
                                ? "memory_order_release"
                                : operation.memory_ordering ==
                                          ir::MemoryOrdering::kAcquireRelease
                                      ? "memory_order_acq_rel"
                                      : "memory_order_relaxed";
            const std::string scope = threadgroup_scope
                                          ? "thread_scope_threadgroup"
                                          : "thread_scope_device";
            return MslStatement::expression(
                MslExpression::call(
                    "atomic_thread_fence",
                    {MslExpression::literal(flag, MslType::uint()),
                     MslExpression::identifier(
                         ordering,
                         MslType{.kind = MslTypeKind::kStruct,
                                 .struct_name = "memory_order"}),
                     MslExpression::identifier(
                         scope,
                         MslType{.kind = MslTypeKind::kStruct,
                                 .struct_name = "thread_scope"})},
                    MslType::void_type()));
        }

        if (operation.opcode == ir::OpCode::kMetalShuffle) {
            if (operation.operands.size() < 2 || operation.results.empty()) {
                fail(&operation, "malformed SIMD shuffle");
                return std::nullopt;
            }
            const std::string intrinsic = "simd_shuffle";
            MslExpr shuffle_index = expression_for(operation.operands[1]);
            if (operation.attributes.contains("kind")) {
                const std::string& kind = operation.attributes.at("kind");
                if ((kind == "index" || kind == "down" || kind == "up" ||
                     kind == "xor") &&
                    operation.operands.size() < 3) {
                    fail(&operation, "PTX SIMD shuffle is missing its clamp/control operand");
                    return std::nullopt;
                }
                if (kind == "index" || kind == "down" || kind == "up" ||
                    kind == "xor") {
                    needs_lane_id = true;
                    const MslType uint_type = MslType::uint();
                    const MslExpr lane = MslExpression::identifier(
                        "cm_lane_id", uint_type);
                    const MslExpr source_or_delta = MslExpression::binary(
                        "&",
                        MslExpression::cast(
                            uint_type, expression_for(operation.operands[1])),
                        MslExpression::literal("31u", uint_type), uint_type);
                    const MslExpr control = MslExpression::cast(
                        uint_type, expression_for(operation.operands[2]));
                    const MslExpr five_bits = MslExpression::literal(
                        "31u", uint_type);
                    const MslExpr segment_mask = MslExpression::binary(
                        "&",
                        MslExpression::binary(
                            ">>", control,
                            MslExpression::literal("8u", uint_type), uint_type),
                        five_bits, uint_type);
                    // PTX ISA, shfl.sync:
                    //   maxLane = (lane & segmask) | (cval & ~segmask)
                    //   minLane = (lane & segmask)
                    //   up:   j = lane - b;            valid = j >= maxLane
                    //   down: j = lane + b;            valid = j <= maxLane
                    //   bfly: j = lane ^ b;            valid = j <= maxLane
                    //   idx:  j = minLane | (b & ~segmask); valid = j <= maxLane
                    // cval must be masked by ~segmask: CUDA encodes width w as
                    // ((32 - w) << 8) | 0x1f, and without the mask maxLane is
                    // always 31, so down/bfly would read past the segment end.
                    const MslExpr minimum_lane = MslExpression::binary(
                        "&", lane, segment_mask, uint_type);
                    const MslExpr maximum_lane = MslExpression::binary(
                        "|", minimum_lane,
                        MslExpression::binary(
                            "&",
                            MslExpression::binary("&", control, five_bits, uint_type),
                            MslExpression::binary(
                                "^", segment_mask, five_bits, uint_type),
                            uint_type),
                        uint_type);
                    MslExpr requested_lane;
                    MslExpr valid_lane;
                    if (kind == "index") {
                        requested_lane = MslExpression::binary(
                            "|",
                            MslExpression::binary(
                                "&", source_or_delta,
                                MslExpression::unary("~", segment_mask, uint_type),
                                uint_type),
                            minimum_lane, uint_type);
                        valid_lane = MslExpression::binary(
                            "<=", requested_lane, maximum_lane,
                            MslType::boolean());
                    } else if (kind == "down") {
                        requested_lane = MslExpression::binary(
                            "+", lane, source_or_delta, uint_type);
                        valid_lane = MslExpression::binary(
                            "<=", requested_lane, maximum_lane,
                            MslType::boolean());
                    } else if (kind == "up") {
                        requested_lane = MslExpression::binary(
                            "-", lane, source_or_delta, uint_type);
                        // j >= maxLane without the unsigned wrap of lane - b.
                        valid_lane = MslExpression::binary(
                            ">=", lane,
                            MslExpression::binary(
                                "+", maximum_lane, source_or_delta, uint_type),
                            MslType::boolean());
                    } else {
                        // A butterfly partner in an earlier segment is
                        // readable; only one past the segment end is not.
                        requested_lane = MslExpression::binary(
                            "^", lane, source_or_delta, uint_type);
                        valid_lane = MslExpression::binary(
                            "<=", requested_lane, maximum_lane,
                            MslType::boolean());
                    }
                    // `shfl.sync.down.b32 r0|p, ...`: p reports whether the
                    // source lane was in range. CUB's inline-asm warp reductions
                    // guard their add on it; never declaring it left p false,
                    // so every lane kept its own value and sums came out wrong.
                    if (operation.results.size() > 1) {
                        declare_extra_result(operation, 1, valid_lane);
                    }
                    shuffle_index = MslExpression::conditional(
                        std::move(valid_lane),
                        requested_lane, lane, uint_type);
                }
            }
            if (operation.results.size() > 1 &&
                !values.contains(operation.results[1])) {
                fail(&operation, "SIMD shuffle predicate result needs a PTX shuffle kind");
                return std::nullopt;
            }
            return declare_result(
                operation,
                MslExpression::call(
                    intrinsic,
                    {expression_for(operation.operands[0]),
                     std::move(shuffle_index)},
                    lower_result_type(operation)));
        }

        if (operation.opcode == ir::OpCode::kMetalBallot) {
            if (operation.results.empty()) {
                fail(&operation, "malformed SIMD ballot");
                return std::nullopt;
            }
            const bool active_mask = operation.attributes.contains("kind") &&
                                     operation.attributes.at("kind") == "active_mask";
            const MslType vote_type{
                .kind = MslTypeKind::kStruct, .struct_name = "simd_vote"};
            if (active_mask) {
                return declare_result(
                    operation,
                    MslExpression::vote_mask(MslExpression::call(
                        "simd_active_threads_mask", {}, vote_type)));
            }
            if (operation.operands.size() < 2) {
                fail(&operation, "SIMD ballot requires mask and predicate operands");
                return std::nullopt;
            }
            // A member mask may differ per lane (tiled/binary/labeled
            // cooperative groups). First ballot the predicate across the
            // physical SIMD group, then intersect the uniform result with each
            // caller's logical-group mask. Masking the predicate before the
            // ballot incorrectly mixes independent logical groups.
            const MslExpr ballot = MslExpression::vote_mask(MslExpression::call(
                "simd_ballot", {expression_for(operation.operands[1])}, vote_type));
            return declare_result(
                operation,
                MslExpression::binary(
                    "&", ballot, expression_for(operation.operands[0]),
                    MslType::uint()));
        }

        if (operation.opcode == ir::OpCode::kMetalVote) {
            if (operation.results.empty() || operation.operands.size() < 2) {
                fail(&operation, "malformed SIMD vote");
                return std::nullopt;
            }
            const auto kind = operation.attributes.find("kind");
            if (kind == operation.attributes.end() ||
                (kind->second != "all" && kind->second != "any" && kind->second != "uni")) {
                fail(&operation, "unsupported SIMD vote kind");
                return std::nullopt;
            }
            const MslType vote_type{
                .kind = MslTypeKind::kStruct, .struct_name = "simd_vote"};
            const MslExpr member_mask = expression_for(operation.operands[0]);
            const MslExpr ballot = MslExpression::vote_mask(MslExpression::call(
                "simd_ballot", {expression_for(operation.operands[1])}, vote_type));
            MslExpr masked_ballot = MslExpression::binary(
                "&", ballot, member_mask, MslType::uint());
            MslExpr voted;
            if (kind->second == "all" || kind->second == "uni") {
                const MslExpr active = MslExpression::vote_mask(
                    MslExpression::call("simd_active_threads_mask", {}, vote_type));
                MslExpr expected = MslExpression::binary(
                    "&", active, member_mask, MslType::uint());
                if (kind->second == "uni") {
                    // Both collectives must run before the short-circuit OR:
                    // caller masks can differ between logical groups in a SIMD group.
                    const std::string suffix = std::to_string(operation.results.front());
                    const std::string ballot_name = "cm_vote_ballot_" + suffix;
                    const std::string members_name = "cm_vote_members_" + suffix;
                    leading_statements.push_back(MslStatement::variable(
                        MslType::uint(), ballot_name, masked_ballot, true));
                    leading_statements.push_back(MslStatement::variable(
                        MslType::uint(), members_name, expected, true));
                    masked_ballot = MslExpression::identifier(ballot_name, MslType::uint());
                    expected = MslExpression::identifier(members_name, MslType::uint());
                }
                voted = MslExpression::binary(
                    "==", masked_ballot, expected, MslType::boolean());
                if (kind->second == "uni") {
                    voted = MslExpression::binary(
                        "||", MslExpression::binary(
                            "==", masked_ballot,
                            MslExpression::literal("0u", MslType::uint()),
                            MslType::boolean()),
                        voted, MslType::boolean());
                }
            } else {
                voted = MslExpression::binary(
                    "!=", masked_ballot,
                    MslExpression::literal("0u", MslType::uint()),
                    MslType::boolean());
            }
            return declare_result(
                operation,
                MslExpression::cast(lower_result_type(operation), voted));
        }

        if (operation.opcode == ir::OpCode::kMetalAtomic &&
            operation.attributes.contains("scoped_access")) {
            return lower_scoped_access(operation);
        }
        if (operation.opcode == ir::OpCode::kMetalAtomic) {
            const bool float_result =
                operation.results.size() == 1 && operation.result_types.size() == 1 &&
                operation.result_types.front().kind == ir::TypeKind::kFloat &&
                operation.result_types.front().bit_width == 32;
            const bool f64_add = is_lock_backed_f64_add(operation);
            if (!float_result && !f64_add &&
                (operation.results.size() != 1 || operation.result_types.size() != 1 ||
                 operation.result_types.front().kind != ir::TypeKind::kInteger ||
                 (operation.result_types.front().bit_width != 32 &&
                  operation.result_types.front().bit_width != 64))) {
                fail(&operation,
                     "Metal atomic lowering requires one 32-bit integer or float, or "
                     "lock-backed 64-bit integer or binary64-add result");
                return std::nullopt;
            }
            const auto atomic_op = operation.attributes.find("atomic_op");
            const std::string operation_name =
                atomic_op == operation.attributes.end() ? std::string{} : atomic_op->second;
            // A lowered operand may arrive as a reference to the scalar rather
            // than the scalar itself, so classify by what it refers to.
            const auto scalar_kind = [](const MslType& type) {
                return type.kind == MslTypeKind::kReference && type.element != nullptr
                           ? type.element->kind
                           : type.kind;
            };
            if (float_result) {
                // Metal exposes atomic_float with add, sub and exchange in
                // device and threadgroup storage; there is no native float
                // min/max/CAS, so those stay explicit diagnostics.
                static const std::unordered_map<std::string, std::string> kFloatAtomicCallees = {
                    {"add", "atomic_fetch_add_explicit"},
                    {"sub", "atomic_fetch_sub_explicit"},
                    {"exch", "atomic_exchange_explicit"},
                    {"xchg", "atomic_exchange_explicit"},
                };
                const auto mapped = kFloatAtomicCallees.find(operation_name);
                if (mapped == kFloatAtomicCallees.end()) {
                    fail(&operation, "unsupported Metal float atomic operation '" +
                                         (operation_name.empty() ? std::string("<missing>")
                                                                 : operation_name) +
                                         "'");
                    return std::nullopt;
                }
                if (operation.operands.size() != 2) {
                    fail(&operation, "Metal float atomic '" + operation_name +
                                         "' requires 2 operands");
                    return std::nullopt;
                }
                if (operation.memory_ordering != ir::MemoryOrdering::kRelaxed) {
                    fail(&operation,
                         "Metal atomic lowering currently requires relaxed CUDA ordering");
                    return std::nullopt;
                }
                const MslExpr raw_pointer = expression_for(operation.operands.front());
                const MslAddressSpace address_space =
                    raw_pointer->type.kind == MslTypeKind::kPointer
                        ? raw_pointer->type.address_space
                        : lower_address_space(operation.operands.front().type.address_space);
                if (address_space != MslAddressSpace::kDevice &&
                    address_space != MslAddressSpace::kThreadgroup) {
                    fail(&operation, "Metal atomics require device or threadgroup storage");
                    return std::nullopt;
                }
                const MslExpr ordering = MslExpression::identifier(
                    "memory_order_relaxed", MslType{
                                                .kind = MslTypeKind::kStruct,
                                                .struct_name = "memory_order",
                                            });
                const MslType value_type = MslType::floating();
                // PTX keeps float temporaries in `.b32` registers, so the
                // payload frequently arrives typed as an integer holding the
                // value's bit pattern. `float(x)` would then convert the bit
                // pattern as a number -- atomicAdd(p, 1.0f) became an add of
                // 1065353216.0f, and the sums came back as garbage rather than
                // as an obvious failure. Reinterpret those bits instead, and
                // only convert what is already floating-point.
                const MslExpr raw_value = expression_for(operation.operands[1]);
                MslExpr value;
                const MslTypeKind payload_kind = scalar_kind(raw_value->type);
                if (payload_kind == MslTypeKind::kFloat) {
                    value = raw_value;
                } else if (payload_kind == MslTypeKind::kInt ||
                           payload_kind == MslTypeKind::kUInt) {
                    value = MslExpression::bitcast(value_type, raw_value);
                } else {
                    fail(&operation,
                         "Metal float atomic payload must be a float or a 32-bit integer "
                         "bit pattern, got " +
                             raw_value->type.str());
                    return std::nullopt;
                }
                if (address_space == MslAddressSpace::kThreadgroup) {
                    // No threadgroup atomic_float exists in any Metal language
                    // version; operate on the word's bit pattern instead.
                    const MslExpr word_pointer = MslExpression::cast(
                        MslType::pointer(MslType{.kind = MslTypeKind::kStruct,
                                                 .struct_name = "atomic_uint"},
                                         address_space),
                        raw_pointer, true);
                    if (operation_name == "add" || operation_name == "sub") {
                        const MslExpr addend =
                            operation_name == "sub"
                                ? MslExpression::unary("-", value, value_type)
                                : value;
                        return declare_result(
                            operation,
                            MslExpression::call("cm_atomic_fadd_threadgroup",
                                                {word_pointer, addend}, value_type));
                    }
                    return declare_result(
                        operation,
                        MslExpression::bitcast(
                            value_type,
                            MslExpression::call(
                                "atomic_exchange_explicit",
                                {word_pointer,
                                 MslExpression::bitcast(MslType::uint(), value),
                                 ordering},
                                MslType::uint())));
                }
                const MslType atomic_float = {
                    .kind = MslTypeKind::kStruct,
                    .struct_name = "atomic_float",
                };
                const MslExpr pointer = MslExpression::cast(
                    MslType::pointer(atomic_float, address_space), raw_pointer, true);
                return declare_result(
                    operation,
                    MslExpression::call(
                        mapped->second,
                        {pointer, value, ordering},
                        value_type));
            }
            static const std::unordered_map<std::string, std::string> kAtomicCallees = {
                {"add", "atomic_fetch_add_explicit"},
                {"sub", "atomic_fetch_sub_explicit"},
                {"and", "atomic_fetch_and_explicit"},
                {"or", "atomic_fetch_or_explicit"},
                {"xor", "atomic_fetch_xor_explicit"},
                {"min", "atomic_fetch_min_explicit"},
                {"max", "atomic_fetch_max_explicit"},
                {"exch", "atomic_exchange_explicit"},
                {"xchg", "atomic_exchange_explicit"},
            };
            const auto mapped = kAtomicCallees.find(operation_name);
            const bool is_cas = operation_name == "cas";
            const std::string callee =
                mapped == kAtomicCallees.end() ? std::string{} : mapped->second;
            if (callee.empty() && !is_cas) {
                fail(&operation, "unsupported Metal atomic operation '" +
                                     (operation_name.empty() ? std::string("<missing>")
                                                             : operation_name) +
                                     "'");
                return std::nullopt;
            }
            const std::size_t expected_operands = is_cas ? 3 : 2;
            if (operation.operands.size() != expected_operands) {
                fail(&operation, "Metal atomic '" + operation_name + "' requires " +
                                     std::to_string(expected_operands) + " operands");
                return std::nullopt;
            }
            if (operation.memory_ordering != ir::MemoryOrdering::kRelaxed) {
                fail(&operation,
                     "Metal atomic lowering currently requires relaxed CUDA ordering");
                return std::nullopt;
            }
            const MslExpr raw_pointer = expression_for(operation.operands.front());
            const MslAddressSpace address_space =
                raw_pointer->type.kind == MslTypeKind::kPointer
                    ? raw_pointer->type.address_space
                    : lower_address_space(operation.operands.front().type.address_space);
            if (address_space != MslAddressSpace::kDevice &&
                address_space != MslAddressSpace::kThreadgroup) {
                fail(&operation, "Metal atomics require device or threadgroup storage");
                return std::nullopt;
            }
            const bool is_signed =
                operation.attributes.contains("signed") &&
                operation.attributes.at("signed") == "true" &&
                (operation_name == "min" || operation_name == "max");
            if (operation.result_types.front().bit_width == 64) {
                if (operation.attributes.contains("native_u64_minmax") &&
                    operation.attributes.at("native_u64_minmax") == "true" &&
                    address_space == MslAddressSpace::kDevice) {
                    // In-place native min/max on device atomic_ulong; the
                    // old value is unused (mark_native_u64_minmax), which
                    // is the only form Metal provides for 64-bit atomics.
                    const MslType atomic_ulong = {
                        .kind = MslTypeKind::kStruct,
                        .struct_name = "atomic_ulong",
                    };
                    const MslType atomic_pointer =
                        MslType::pointer(atomic_ulong, address_space);
                    const MslExpr pointer = MslExpression::cast(
                        atomic_pointer, raw_pointer, true);
                    const MslExpr ordering = MslExpression::identifier(
                        "memory_order_relaxed", MslType{
                                                    .kind = MslTypeKind::kStruct,
                                                    .struct_name = "memory_order",
                                                });
                    const MslType u64 = MslType::uint(64);
                    const MslExpr raw_operand =
                        expression_for(operation.operands[1]);
                    const MslExpr operand =
                        raw_operand->type.kind == MslTypeKind::kInt &&
                                raw_operand->type.lanes == 64
                            ? MslExpression::bitcast(u64, raw_operand)
                            : MslExpression::cast(u64, raw_operand);
                    return MslStatement::expression(MslExpression::call(
                        operation_name == "min" ? "atomic_min_explicit"
                                                : "atomic_max_explicit",
                        {pointer, operand, ordering}, MslType::void_type()));
                }
                static const std::unordered_set<std::string> kWideAtomicOperations = {
                    "add", "and", "or", "xor", "min", "max", "exch", "xchg",
                    "cas",
                };
                const std::string helper_operation =
                    f64_add ? f64_atomic_operation(module, operation) : operation_name;
                if (!f64_add && !kWideAtomicOperations.contains(operation_name)) {
                    fail(&operation, "unsupported lock-backed 64-bit Metal atomic '" +
                                         operation_name + "'");
                    return std::nullopt;
                }
                const MslType u64 = MslType::uint(64);
                MslType payload_pointer =
                    MslType::pointer(u64, address_space);
                payload_pointer.device_coherent =
                    address_space == MslAddressSpace::kDevice;
                const MslExpr payload =
                    MslExpression::cast(payload_pointer, raw_pointer, true);
                const auto as_u64 = [&](const ir::Operand& value) {
                    const MslExpr expression = expression_for(value);
                    return expression->type.kind == MslTypeKind::kInt &&
                                   expression->type.lanes == 64
                               ? MslExpression::bitcast(u64, expression)
                               : MslExpression::cast(u64, expression);
                };
                const MslExpr zero = MslExpression::literal("0ul", u64);
                const MslExpr operand =
                    as_u64(operation.operands[is_cas ? 2 : 1]);
                const MslExpr compare =
                    is_cas ? as_u64(operation.operands[1]) : zero;
                MslExpr call = MslExpression::call(
                    wide_atomic_helper_name(helper_operation, is_signed, address_space),
                    {payload, operand, compare,
                     MslExpression::identifier(
                         "cm_atomic_lock_bank",
                         MslType::pointer(
                             {.kind = MslTypeKind::kStruct,
                              .struct_name = "atomic_uint"},
                             MslAddressSpace::kDevice))},
                    u64);
                const MslType result_type = lower_result_type(operation);
                if (result_type.kind == MslTypeKind::kInt) {
                    call = MslExpression::bitcast(result_type, call);
                } else if (result_type != u64) {
                    call = MslExpression::cast(result_type, call);
                }
                return declare_result(operation, std::move(call));
            }
            const MslType atomic_integer = {
                .kind = MslTypeKind::kStruct,
                .struct_name = is_signed ? "atomic_int" : "atomic_uint",
            };
            const MslType atomic_pointer =
                MslType::pointer(atomic_integer, address_space);
            const MslExpr pointer =
                MslExpression::cast(atomic_pointer, raw_pointer, true);
            const MslExpr ordering = MslExpression::identifier(
                "memory_order_relaxed", MslType{
                                            .kind = MslTypeKind::kStruct,
                                            .struct_name = "memory_order",
                                        });
            const MslType word_type = is_signed ? MslType::sint() : MslType::uint();
            // An integer atomic can carry a float payload: clang expands a
            // float atomicAdd that the target cannot do natively into a CAS
            // loop over the value's bits, so the comparand and the desired
            // value arrive as floats. Converting those numerically would store
            // the truncated number where the bit pattern belongs -- an
            // accumulator ending at 2.8e-45, the float whose bits are 2. Take
            // the bits.
            const auto atomic_word = [&](const ir::Operand& source) {
                const MslExpr expression = expression_for(source);
                const MslTypeKind kind = scalar_kind(expression->type);
                if (kind == MslTypeKind::kFloat || kind == MslTypeKind::kHalf ||
                    kind == MslTypeKind::kDouble) {
                    return MslExpression::bitcast(word_type, expression);
                }
                if (expression->type == word_type) {
                    return expression;
                }
                return MslExpression::cast(word_type, expression);
            };
            // The word an atomic returns is the storage's bit pattern for the
            // same reason, so a float-typed result reinterprets rather than
            // converts.
            const auto atomic_result = [&](MslExpr call) {
                const MslType result_type = lower_result_type(operation);
                if (result_type == word_type) return call;
                const MslTypeKind result_kind = scalar_kind(result_type);
                if (result_kind == MslTypeKind::kFloat || result_kind == MslTypeKind::kHalf ||
                    result_kind == MslTypeKind::kDouble) {
                    return MslExpression::bitcast(result_type, std::move(call));
                }
                return MslExpression::cast(result_type, std::move(call));
            };
            if (is_cas) {
                const std::string helper =
                    address_space == MslAddressSpace::kThreadgroup
                        ? "cm_atomic_cas_threadgroup_u32"
                        : "cm_atomic_cas_device_u32";
                return declare_result(
                    operation,
                    atomic_result(MslExpression::call(
                        helper,
                        {pointer, atomic_word(operation.operands[1]),
                         atomic_word(operation.operands[2])},
                        word_type)));
            }
            if (operation.attributes.contains("warp_aggregated")) {
                // Legalizer-proven warp-uniform atomic: one atomic per
                // warp via the aggregation helper. The lane id expression
                // is the same builtin other warp operations use.
                needs_lane_id = true;
                if (operation.attributes.contains("warp_aggregated_op")) {
                    const std::string aggregated_op =
                        operation.attributes.at("warp_aggregated_op");
                    const MslType aggregated_word =
                        is_signed ? MslType::sint() : MslType::uint();
                    const MslType aggregated_atomic = is_signed
                        ? MslType{.kind = MslTypeKind::kStruct,
                                  .struct_name = "atomic_int"}
                        : atomic_uint_type();
                    const MslType aggregated_pointer =
                        MslType::pointer(aggregated_atomic, address_space);
                    const MslExpr aggregated = MslExpression::call(
                        warp_aggregated_minmax_helper_name(aggregated_op,
                                                           is_signed,
                                                           address_space),
                        {MslExpression::cast(aggregated_pointer, raw_pointer,
                                             true),
                         atomic_word(operation.operands[1]),
                         MslExpression::identifier("cm_lane_id",
                                                   MslType::uint())},
                        aggregated_word);
                    return declare_result(operation,
                                          atomic_result(std::move(aggregated)));
                }
                const MslType aggregated_pointer = MslType::pointer(
                    atomic_uint_type(), address_space);
                const MslExpr aggregated = MslExpression::call(
                    warp_aggregated_atomic_helper_name(address_space),
                    {MslExpression::cast(aggregated_pointer, raw_pointer, true),
                     MslExpression::cast(MslType::uint(),
                                         atomic_word(operation.operands[1])),
                     MslExpression::identifier("cm_lane_id", MslType::uint())},
                    MslType::uint());
                return declare_result(operation,
                                      atomic_result(std::move(aggregated)));
            }
            MslExpr call = MslExpression::call(
                callee, {pointer, atomic_word(operation.operands[1]), ordering}, word_type);
            return declare_result(operation, atomic_result(std::move(call)));
        }

        if (operation.opcode == ir::OpCode::kMetalReduction) {
            if (operation.operands.empty() || operation.results.empty()) {
                fail(&operation, "malformed warp reduction");
                return std::nullopt;
            }
            // A partial membermask has no exact Metal simd_* equivalent
            // (those reduce over all converged lanes); only a provably
            // full mask may take the hardware path.
            if (operation.operands.size() >= 2 &&
                operation.operands[1].kind == ir::OperandKind::kImmediate) {
                const std::string& mask = operation.operands[1].text;
                if (mask != "4294967295" && mask != "-1" && mask != "0xffffffff" &&
                    mask != "0xFFFFFFFF") {
                    fail(&operation,
                         "warp reduction with a partial membermask is unsupported");
                    return std::nullopt;
                }
            }
            const std::string kind = operation.attributes.contains("kind")
                                         ? operation.attributes.at("kind")
                                         : "add";
            const char* fn = kind == "min"   ? "simd_min"
                             : kind == "max" ? "simd_max"
                             : kind == "and" ? "simd_and"
                             : kind == "or"  ? "simd_or"
                             : kind == "xor" ? "simd_xor"
                                             : "simd_sum";
            const MslType result_type = lower_result_type(operation);
            MslExpr value = expression_for(operation.operands[0]);
            const bool signed_int =
                operation.attributes.contains("signed") &&
                operation.attributes.at("signed") == "true" &&
                operation.operands[0].type.kind == ir::TypeKind::kInteger &&
                (kind == "min" || kind == "max");
            if (signed_int) {
                const MslType sint_type =
                    MslType::sint(operation.operands[0].type.bit_width);
                return declare_result(
                    operation,
                    MslExpression::cast(
                        result_type,
                        MslExpression::call(
                            fn, {MslExpression::cast(sint_type, std::move(value))},
                            sint_type)));
            }
            return declare_result(
                operation,
                MslExpression::call(fn, {std::move(value)}, result_type));
        }

        fail(&operation, "operation '" + std::string(ir::opcode_name(operation.opcode)) +
                             "' is not representable in the typed MSL backend");
        return std::nullopt;
    }

    bool calls_guarded_helper(const ir::Operation& operation) const {
        if (operation.opcode != ir::OpCode::kCall ||
            !operation.attributes.contains("callee")) {
            return false;
        }
        return guarded_trap_helpers.contains(
            operation.attributes.at("callee"));
    }

    MslStmt trap_cancel_return() const {
        if (output.return_type.kind == MslTypeKind::kVoid) {
            return MslStatement::return_statement();
        }
        return MslStatement::return_statement(
            MslExpression::aggregate_init(output.return_type, {}));
    }

    MslExpr trap_status_is_set() const {
        return MslExpression::call(
            "atomic_load_explicit",
            {MslExpression::identifier(
                 abi::kTrapStatusName,
                 MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice)),
             MslExpression::identifier("memory_order_relaxed", MslType::uint())},
            MslType::uint());
    }

    bool emit_operations(const ir::BasicBlock& block, std::vector<MslStmt>* statements) {
        for (const ir::Operation& operation : block.operations) {
            if (operation.is_terminator()) continue;
            if (operation.opcode == ir::OpCode::kCall &&
                operation.attributes.contains("wmma_8x8")) {
                // 8x8 threadgroup-tile multiply-accumulate marker from
                // runtime/api/mma.h, lowered to simdgroup_matrix hardware
                // ops. Staged tiles are row-major with leading dimension 8,
                // matching the legacy AIR lowering of the same markers.
                if (operation.operands.size() != 3) {
                    return fail(&operation, "WMMA 8x8 marker expects destination, A, B");
                }
                const std::string suffix = "_" + std::to_string(wmma_counter++);
                const std::string input_element =
                    operation.attributes.at("wmma_8x8") == "bf16" ? "bfloat" : "float";
                const MslType input_matrix{.kind = MslTypeKind::kStruct,
                                           .struct_name = "simdgroup_matrix<" +
                                                          input_element + ", 8, 8>"};
                const MslType accum_matrix{.kind = MslTypeKind::kStruct,
                                           .struct_name =
                                               "simdgroup_matrix<float, 8, 8>"};
                const std::string a_name = "cm_wmma_a" + suffix;
                const std::string b_name = "cm_wmma_b" + suffix;
                const std::string c_name = "cm_wmma_c" + suffix;
                const std::string d_name = "cm_wmma_d" + suffix;
                statements->push_back(MslStatement::variable(input_matrix, a_name));
                statements->push_back(MslStatement::variable(input_matrix, b_name));
                statements->push_back(MslStatement::variable(accum_matrix, c_name));
                statements->push_back(MslStatement::variable(accum_matrix, d_name));
                // Markers receive the staged tiles as byte pointers in the
                // typed IR; simdgroup_load needs typed pointers. Tiles are
                // threadgroup memory, or device memory in a kernel's shared
                // spill variant (simdgroup_load/store accept either).
                const auto typed_ptr = [&](const ir::Operand& operand, const std::string& element) {
                    const MslType element_type =
                        element == "float"
                            ? MslType::floating(32)
                            : MslType{.kind = MslTypeKind::kStruct,
                                      .struct_name = element};
                    const MslAddressSpace space =
                        operand.type.is_pointer() &&
                                operand.type.address_space == ir::AddressSpace::kDevice
                            ? MslAddressSpace::kDevice
                            : MslAddressSpace::kThreadgroup;
                    return MslExpression::bitcast(MslType::pointer(element_type, space),
                                                  expression_for(operand));
                };
                const MslExpr destination = typed_ptr(operation.operands[0], "float");
                const MslExpr a_ptr = typed_ptr(operation.operands[1], input_element);
                const MslExpr b_ptr = typed_ptr(operation.operands[2], input_element);
                const auto stride = [&]() {
                    return MslExpression::literal("8", MslType::uint(64));
                };
                const auto call_stmt = [&](const char* callee,
                                           std::vector<MslExpr> args) {
                    return MslStatement::expression(MslExpression::call(
                        callee, std::move(args), MslType::void_type()));
                };
                statements->push_back(call_stmt(
                    "simdgroup_load",
                    {MslExpression::identifier(a_name, input_matrix), a_ptr, stride()}));
                statements->push_back(call_stmt(
                    "simdgroup_load",
                    {MslExpression::identifier(b_name, input_matrix), b_ptr, stride()}));
                statements->push_back(call_stmt(
                    "simdgroup_load",
                    {MslExpression::identifier(c_name, accum_matrix), destination,
                     stride()}));
                statements->push_back(call_stmt(
                    "simdgroup_multiply_accumulate",
                    {MslExpression::identifier(d_name, accum_matrix),
                     MslExpression::identifier(a_name, input_matrix),
                     MslExpression::identifier(b_name, input_matrix),
                     MslExpression::identifier(c_name, accum_matrix)}));
                statements->push_back(call_stmt(
                    "simdgroup_store",
                    {MslExpression::identifier(d_name, accum_matrix), destination,
                     stride()}));
                continue;
            }
            if (operation.opcode == ir::OpCode::kDeviceMalloc ||
                operation.opcode == ir::OpCode::kDeviceFree) {
                if (operation.operands.size() != 2) {
                    return fail(&operation, "malformed typed device heap record");
                }
                const MslExpr heap_argument = expression_for(operation.operands[0]);
                const MslExpr value_argument = expression_for(operation.operands[1]);
                if (operation.opcode == ir::OpCode::kDeviceMalloc) {
                    statements->push_back(declare_result(
                        operation,
                        MslExpression::call(
                            "cm_device_malloc",
                            {heap_argument, value_argument},
                            MslType::pointer(MslType::uint(8),
                                             MslAddressSpace::kDevice))));
                } else {
                    statements->push_back(MslStatement::expression(
                        MslExpression::call(
                            "cm_device_free",
                            {heap_argument,
                             MslExpression::cast(
                                 MslType::pointer(MslType::uint(8),
                                                  MslAddressSpace::kDevice),
                                 value_argument, true)},
                            MslType::void_type())));
                }
                continue;
            }
            if (operation.opcode == ir::OpCode::kIndirectCall) {
                const auto callees = operation.attributes.find("callees");
                if (callees == operation.attributes.end() ||
                    operation.operands.empty()) {
                    return fail(&operation, "malformed typed indirect call");
                }
                std::vector<MslExpr> arguments;
                for (const auto& operand : operation.operands)
                    arguments.push_back(expression_for(operand));
                const MslType return_type = operation.result_types.empty()
                                                ? MslType::void_type()
                                                : lower_result_type(operation);
                MslExpr dispatch = MslExpression::call(
                    indirect_dispatcher_name(callees->second),
                    std::move(arguments), return_type);
                if (operation.result_types.empty()) {
                    statements->push_back(MslStatement::expression(dispatch));
                } else {
                    statements->push_back(
                        declare_result(operation, std::move(dispatch)));
                }
                continue;
            }
            if (operation.opcode == ir::OpCode::kDeviceParamBuffer ||
                operation.opcode == ir::OpCode::kDeviceLaunch) {
                const bool param_buffer =
                    operation.opcode == ir::OpCode::kDeviceParamBuffer;
                if (operation.operands.size() != (param_buffer ? 4u : 11u)) {
                    return fail(&operation, "malformed typed device launch queue record");
                }
                std::vector<MslExpr> arguments;
                for (const auto& operand : operation.operands)
                    arguments.push_back(expression_for(operand));
                if (param_buffer) {
                    statements->push_back(declare_result(
                        operation,
                        MslExpression::call(
                            "cm_device_param_buffer", arguments,
                            MslType::pointer(MslType::uint(8),
                                             MslAddressSpace::kDevice))));
                } else {
                    statements->push_back(declare_result(
                        operation,
                        MslExpression::call("cm_device_launch", arguments,
                                            MslType::sint(32))));
                }
                continue;
            }
            if (operation.opcode == ir::OpCode::kDeviceMemcpyAsync) {
                if (operation.operands.size() != 6) {
                    return fail(&operation, "malformed typed device memcpy record");
                }
                const MslType byte_pointer = MslType::pointer(
                    MslType::uint(8), MslAddressSpace::kDevice);
                std::vector<MslExpr> arguments;
                arguments.push_back(expression_for(operation.operands[0]));
                arguments.push_back(MslExpression::cast(
                    byte_pointer, expression_for(operation.operands[1]), true));
                arguments.push_back(MslExpression::cast(
                    byte_pointer, expression_for(operation.operands[2]), true));
                arguments.push_back(expression_for(operation.operands[3]));
                arguments.push_back(expression_for(operation.operands[4]));
                arguments.push_back(expression_for(operation.operands[5]));
                statements->push_back(declare_result(
                    operation,
                    MslExpression::call("cm_device_memcpy_async", arguments,
                                        MslType::sint(32))));
                continue;
            }
            if (operation.opcode == ir::OpCode::kPrintf) {
                if (operation.attributes.contains("null_format") &&
                    operation.attributes.at("null_format") == "true") {
                    if (operation.operands.size() != 2 ||
                        operation.attributes.contains("guard_operand")) {
                        return fail(&operation,
                                    "malformed typed null-format printf record");
                    }
                    if (!operation.results.empty()) {
                        const MslType result_type = lower_result_type(operation);
                        statements->push_back(declare_result(
                            operation,
                            MslExpression::literal("-1", result_type)));
                    }
                    continue;
                }
                if (operation.operands.size() < 2 ||
                    operation.attributes.contains("guard_operand") ||
                    !operation.attributes.contains("format_id") ||
                    !operation.attributes.contains("argument_bits")) {
                    return fail(&operation, "malformed typed printf record");
                }
                std::vector<unsigned> argument_bits;
                std::istringstream widths(operation.attributes.at("argument_bits"));
                std::string width;
                try {
                    while (std::getline(widths, width, ',')) {
                        if (width.empty()) continue;
                        std::size_t consumed = 0;
                        const unsigned bits = static_cast<unsigned>(
                            std::stoul(width, &consumed));
                        if (consumed != width.size() || (bits != 32 && bits != 64)) {
                            return fail(&operation,
                                        "typed printf arguments must be 32 or 64 bits");
                        }
                        argument_bits.push_back(bits);
                    }
                } catch (const std::exception&) {
                    return fail(&operation,
                                "typed printf arguments must be 32 or 64 bits");
                }
                if (argument_bits.size() + 2 != operation.operands.size()) {
                    return fail(&operation,
                                "typed printf width table does not match its operands");
                }
                unsigned payload_words = 0;
                for (unsigned bits : argument_bits) payload_words += bits / 32;
                const unsigned record_words = 2 + payload_words;
                const std::string suffix = std::to_string(edge_temporary_index++);
                const std::string position_name = "cm_printf_position_" + suffix;
                const MslType atomic_uint = {
                    .kind = MslTypeKind::kStruct,
                    .struct_name = "atomic_uint",
                };
                const MslExpr raw_buffer = expression_for(operation.operands[0]);
                const MslExpr atomic_buffer = MslExpression::cast(
                    MslType::pointer(atomic_uint, MslAddressSpace::kDevice),
                    raw_buffer, true);
                const MslExpr ordering = MslExpression::identifier(
                    "memory_order_relaxed",
                    MslType{.kind = MslTypeKind::kStruct,
                            .struct_name = "memory_order"});
                statements->push_back(MslStatement::variable(
                    MslType::uint(), position_name,
                    MslExpression::call(
                        "atomic_fetch_add_explicit",
                        {atomic_buffer,
                         MslExpression::literal(std::to_string(record_words) + "u",
                                                MslType::uint()),
                         ordering},
                        MslType::uint()),
                    true));
                const MslExpr position =
                    MslExpression::identifier(position_name, MslType::uint());
                const MslExpr end = MslExpression::binary(
                    "+", position,
                    MslExpression::literal(std::to_string(record_words) + "u",
                                           MslType::uint()),
                    MslType::uint());
                const MslExpr fits = MslExpression::binary(
                    "<", end, expression_for(operation.operands[1]),
                    MslType::boolean());
                const MslExpr word_buffer = MslExpression::cast(
                    MslType::pointer(MslType::uint(), MslAddressSpace::kDevice),
                    raw_buffer, true);
                std::vector<MslStmt> writes;
                const auto write_word = [&](unsigned relative, MslExpr value) {
                    const MslExpr index = MslExpression::binary(
                        "+", position,
                        MslExpression::literal(std::to_string(relative) + "u",
                                               MslType::uint()),
                        MslType::uint());
                    writes.push_back(MslStatement::assignment(
                        MslExpression::subscript(word_buffer, index, MslType::uint()),
                        std::move(value)));
                };
                write_word(1, MslExpression::literal(
                                  operation.attributes.at("format_id") + "u",
                                  MslType::uint()));
                write_word(2, MslExpression::literal(
                                  std::to_string(payload_words) + "u",
                                  MslType::uint()));
                unsigned payload_offset = 0;
                for (std::size_t i = 0; i < argument_bits.size(); ++i) {
                    MslExpr raw = expression_for(operation.operands[i + 2]);
                    if (argument_bits[i] == 32) {
                        write_word(3 + payload_offset,
                                   MslExpression::bitcast(MslType::uint(), raw));
                        ++payload_offset;
                        continue;
                    }
                    if (raw->type.kind == MslTypeKind::kPointer) {
                        raw = MslExpression::cast(MslType::uint(64), raw, true);
                    } else {
                        // The IR already represents 64-bit floating payloads as their
                        // raw uint64 bits. A numeric cast therefore preserves every
                        // supported 64-bit payload while also widening unsuffixed
                        // integer literals that Metal parses as 32-bit values.
                        raw = MslExpression::cast(MslType::uint(64), raw);
                    }
                    write_word(
                        3 + payload_offset,
                        MslExpression::cast(
                            MslType::uint(),
                            MslExpression::binary(
                                "&", raw,
                                MslExpression::literal("0xfffffffful",
                                                       MslType::uint(64)),
                                MslType::uint(64))));
                    write_word(
                        4 + payload_offset,
                        MslExpression::cast(
                            MslType::uint(),
                            MslExpression::binary(
                                ">>", raw,
                                MslExpression::literal("32u", MslType::uint()),
                                MslType::uint(64))));
                    payload_offset += 2;
                }
                statements->push_back(MslStatement::if_statement(
                    fits, std::move(writes)));
                if (!operation.results.empty()) {
                    const MslType result_type = lower_result_type(operation);
                    statements->push_back(declare_result(
                        operation,
                        MslExpression::literal(
                            std::to_string(argument_bits.size()), result_type)));
                }
                continue;
            }
            trailing_statements.clear();
            leading_statements.clear();
            const std::optional<MslStmt> lowered = lower_operation(operation);
            if (!result.error.empty()) return false;
            for (MslStmt& leading : leading_statements) statements->push_back(std::move(leading));
            leading_statements.clear();
            if (lowered.has_value()) statements->push_back(*lowered);
            for (MslStmt& trailing : trailing_statements) statements->push_back(std::move(trailing));
            trailing_statements.clear();
            if (trap_guarded && trap_polls && calls_guarded_helper(operation)) {
                statements->push_back(MslStatement::if_statement(
                    trap_status_is_set(), {trap_cancel_return()}));
            }
        }
        return true;
    }

    MslStmt lower_return(const ir::Operation& operation) {
        if (operation.operands.empty()) return MslStatement::return_statement();
        MslExpr value = expression_for(operation.operands.front());
        if (function.mixed_pointer_return_spaces != 0 && !(value->type == output.return_type)) {
            value = MslExpression::cast(output.return_type, value, true);
        }
        return MslStatement::return_statement(std::move(value));
    }

    MslExpr pointer_tag_for(const MslExpr& pointer) const {
        unsigned tag = 0;
        if (pointer->type.kind == MslTypeKind::kPointer) {
            if (pointer->type.address_space == MslAddressSpace::kDevice) {
                tag = static_cast<unsigned>(ir::AddressSpace::kDevice);
            } else if (pointer->type.address_space == MslAddressSpace::kThreadgroup) {
                tag = static_cast<unsigned>(ir::AddressSpace::kThreadgroup);
            } else if (pointer->type.address_space == MslAddressSpace::kThread) {
                tag = static_cast<unsigned>(ir::AddressSpace::kPrivate);
            } else if (pointer->type.address_space == MslAddressSpace::kConstant) {
                tag = static_cast<unsigned>(ir::AddressSpace::kConstant);
            }
        }
        return MslExpression::literal(std::to_string(tag) + "u", MslType::uint());
    }

    std::pair<MslExpr, MslExpr> mixed_pointer_parts(ir::ValueId source,
                                                    const ir::Type& target_type) {
        if (is_mixed_pointer(source) && !pointer_specialization.has_value()) {
            return {expression_for(ir::Operand::value_ref(source, target_type)),
                    mixed_pointer_tags.at(source)};
        }
        const MslExpr pointer = expression_for(ir::Operand::value_ref(source, target_type));
        return {MslExpression::cast(MslType::uint(64), pointer, true),
                pointer_tag_for(pointer)};
    }

    void declare_block_argument(const ir::BlockArgument& argument,
                                std::vector<MslStmt>* statements) {
        if (!declared_block_arguments.insert(argument.value).second) return;
        const MslType type = lower_value_type(argument.value, argument.type);
        const std::string name = value_name(argument.value);
        values[argument.value] = MslExpression::identifier(name, type);
        statements->push_back(
            MslStatement::variable(type, name, std::nullopt, false));
        if (is_mixed_pointer(argument.value) &&
            !pointer_specialization.has_value()) {
            const std::string tag_name = name + "_space";
            mixed_pointer_tags[argument.value] =
                MslExpression::identifier(tag_name, MslType::uint());
            statements->push_back(MslStatement::variable(
                MslType::uint(), tag_name, std::nullopt, false));
        }
    }

    // Undo any alias bind_block_arguments left for this argument, so that it
    // names its own variable again. A block emitted more than once can be
    // entered with an alias in one copy and by assignment in another; writing
    // through the alias would overwrite the incoming value, which may be live.
    void use_block_argument_storage(const ir::BlockArgument& argument) {
        const std::string name = value_name(argument.value);
        values[argument.value] = MslExpression::identifier(
            name, lower_value_type(argument.value, argument.type));
        if (is_mixed_pointer(argument.value) && !pointer_specialization.has_value()) {
            mixed_pointer_tags[argument.value] =
                MslExpression::identifier(name + "_space", MslType::uint());
        }
    }

    bool bind_block_arguments(const ir::BasicBlock& block,
                              const ir::Successor* incoming) {
        if (incoming == nullptr) {
            // The predecessors assigned these arguments.
            for (const ir::BlockArgument& argument : block.arguments)
                use_block_argument_storage(argument);
            return true;
        }
        if (incoming->arguments.size() != block.arguments.size()) {
            return fail(nullptr, "branch argument count does not match block arguments for '" +
                                     block.name + "'");
        }
        std::vector<MslExpr> incoming_values;
        std::vector<std::optional<MslExpr>> incoming_tags;
        incoming_values.reserve(incoming->arguments.size());
        incoming_tags.reserve(incoming->arguments.size());
        for (std::size_t i = 0; i < incoming->arguments.size(); ++i) {
            if (is_mixed_pointer(block.arguments[i].value) &&
                !pointer_specialization.has_value()) {
                auto [address, tag] = mixed_pointer_parts(
                    incoming->arguments[i], block.arguments[i].type);
                incoming_values.push_back(std::move(address));
                incoming_tags.push_back(std::move(tag));
            } else {
                incoming_values.push_back(expression_for(ir::Operand::value_ref(
                    incoming->arguments[i], block.arguments[i].type)));
                incoming_tags.push_back(std::nullopt);
            }
        }
        for (std::size_t i = 0; i < block.arguments.size(); ++i) {
            values[block.arguments[i].value] = std::move(incoming_values[i]);
            if (incoming_tags[i].has_value()) {
                mixed_pointer_tags[block.arguments[i].value] =
                    std::move(*incoming_tags[i]);
            }
        }
        return true;
    }

    std::optional<std::size_t> find_nearest_common_successor(std::size_t first,
                                                              std::size_t second) const {
        if (first >= postdominators.size() || second >= postdominators.size()) {
            return std::nullopt;
        }
        std::vector<std::size_t> common;
        for (std::size_t candidate = 0; candidate < function.blocks.size();
             ++candidate) {
            if (postdominators[first][candidate] &&
                postdominators[second][candidate]) {
                common.push_back(candidate);
            }
        }
        for (const std::size_t candidate : common) {
            const bool postdominates_another_common = std::any_of(
                common.begin(), common.end(), [&](std::size_t other) {
                    return other != candidate &&
                           postdominators[other][candidate];
                });
            if (!postdominates_another_common) return candidate;
        }
        return std::nullopt;
    }

    bool assign_join_arguments(const ir::BasicBlock& join,
                               const ir::Successor& successor,
                               std::vector<MslStmt>* statements) {
        if (successor.arguments.size() != join.arguments.size()) {
            return fail(nullptr, "branch argument count does not match join block '" +
                                     join.name + "'");
        }
        for (std::size_t i = 0; i < join.arguments.size(); ++i) {
            const MslExpr incoming_value =
                is_mixed_pointer(join.arguments[i].value) && !pointer_specialization.has_value()
                    ? nullptr
                    : expression_for(ir::Operand::value_ref(successor.arguments[i],
                                                            join.arguments[i].type));
            if (is_mixed_pointer(join.arguments[i].value) &&
                !pointer_specialization.has_value()) {
                auto [address, tag] = mixed_pointer_parts(
                    successor.arguments[i], join.arguments[i].type);
                use_block_argument_storage(join.arguments[i]);
                statements->push_back(MslStatement::assignment(
                    values.at(join.arguments[i].value), std::move(address)));
                statements->push_back(MslStatement::assignment(
                    mixed_pointer_tags.at(join.arguments[i].value), std::move(tag)));
                continue;
            }
            use_block_argument_storage(join.arguments[i]);
            statements->push_back(MslStatement::assignment(
                values.at(join.arguments[i].value), incoming_value));
        }
        return true;
    }

    bool can_reach(std::size_t start, std::size_t target) const {
        std::queue<std::size_t> pending;
        std::unordered_set<std::size_t> visited;
        pending.push(start);
        visited.insert(start);
        while (!pending.empty()) {
            const std::size_t index = pending.front();
            pending.pop();
            if (index == target) return true;
            const ir::Operation& terminator = function.blocks[index].operations.back();
            for (const ir::Successor& successor : terminator.successors) {
                const std::size_t next = block_indices.at(successor.block);
                if (visited.insert(next).second) pending.push(next);
            }
        }
        return false;
    }

    void analyze_cfg() {
        const std::size_t count = function.blocks.size();
        loop_nodes_cache.clear();
        loop_exit_cache.clear();
        predecessors.assign(count, {});
        for (std::size_t source = 0; source < count; ++source) {
            const ir::Operation& terminator =
                function.blocks[source].operations.back();
            for (const ir::Successor& successor : terminator.successors) {
                predecessors[block_indices.at(successor.block)].push_back(source);
            }
        }

        dominators.assign(count, BlockSet(count, true));
        if (count == 0) return;
        dominators[0] = BlockSet(count, false);
        dominators[0].insert(0);
        bool changed = true;
        while (changed) {
            changed = false;
            for (std::size_t block = 1; block < count; ++block) {
                BlockSet next(count, !predecessors[block].empty());
                for (const std::size_t predecessor : predecessors[block]) {
                    next.intersect(dominators[predecessor]);
                }
                next.insert(block);
                if (next != dominators[block]) {
                    dominators[block] = std::move(next);
                    changed = true;
                }
            }
        }

        // Abort paths (a trapping call or trap, then return) never rejoin, so
        // counting them as exits leaves the branch that guards them without a
        // postdominator. Treat them like unreachable code here; the emitter
        // still writes each one inline, ending in its return, wherever a
        // branch reaches it.
        const std::vector<bool> aborts = abort_regions();
        postdominators.assign(count, BlockSet(count, true));
        for (std::size_t block = 0; block < count; ++block) {
            if (aborts[block]) continue;
            if (!function.blocks[block].operations.back().successors.empty()) continue;
            postdominators[block] = BlockSet(count, false);
            postdominators[block].insert(block);
        }
        changed = true;
        while (changed) {
            changed = false;
            // Facts flow from exits to entry, so visit the last blocks first.
            for (std::size_t block = count; block-- > 0;) {
                const ir::Operation& terminator =
                    function.blocks[block].operations.back();
                if (terminator.successors.empty() || aborts[block]) continue;
                BlockSet next(count, true);
                for (const ir::Successor& successor : terminator.successors) {
                    next.intersect(postdominators[block_indices.at(successor.block)]);
                }
                next.insert(block);
                if (next != postdominators[block]) {
                    postdominators[block] = std::move(next);
                    changed = true;
                }
            }
        }
    }

    std::vector<bool> abort_regions() const {
        const std::size_t count = function.blocks.size();
        std::vector<bool> aborts(count, false);
        const auto synchronizes = [](const ir::Operation& operation) {
            const auto callee = operation.attributes.find("callee");
            return operation.opcode == ir::OpCode::kMetalBarrier ||
                   operation.opcode == ir::OpCode::kBarrier ||
                   (operation.opcode == ir::OpCode::kCall &&
                    callee != operation.attributes.end() &&
                    cumetal::metal::is_cta_reduction_callee(callee->second));
        };
        for (std::size_t block = 0; block < count; ++block) {
            const auto& operations = function.blocks[block].operations;
            if (operations.back().opcode != ir::OpCode::kReturn) continue;
            bool traps = false;
            for (const ir::Operation& operation : operations) {
                if (synchronizes(operation)) { traps = false; break; }
                const auto callee = operation.attributes.find("callee");
                traps |= operation.opcode == ir::OpCode::kTrap ||
                         (operation.opcode == ir::OpCode::kCall &&
                          callee != operation.attributes.end() &&
                          guarded_trap_helpers.contains(callee->second));
            }
            aborts[block] = traps;
        }
        // Blocks that lead only into abort paths abort too.
        bool changed = true;
        while (changed) {
            changed = false;
            for (std::size_t block = 0; block < count; ++block) {
                const auto& operations = function.blocks[block].operations;
                if (aborts[block] || operations.back().successors.empty() ||
                    std::any_of(operations.begin(), operations.end(), synchronizes)) {
                    continue;
                }
                const bool all = std::all_of(
                    operations.back().successors.begin(), operations.back().successors.end(),
                    [&](const ir::Successor& successor) {
                        return aborts[block_indices.at(successor.block)];
                    });
                if (all) aborts[block] = changed = true;
            }
        }
        // A function that always aborts has no ordinary exit to structure
        // around; keep its real postdominators.
        if (count == 0 || aborts[0]) return std::vector<bool>(count, false);
        return aborts;
    }

    bool dominates(std::size_t dominator, std::size_t block) const {
        return block < dominators.size() && dominator < dominators[block].size() &&
               dominators[block][dominator];
    }

    // The emitter asks about the same few headers for every block it visits, so
    // both queries are cached until analyze_cfg() runs again.
    mutable std::unordered_map<std::size_t, std::unordered_set<std::size_t>> loop_nodes_cache;
    mutable std::unordered_map<std::size_t, std::optional<std::size_t>> loop_exit_cache;

    const std::unordered_set<std::size_t>& natural_loop_nodes(std::size_t header_index) const {
        const auto cached = loop_nodes_cache.find(header_index);
        if (cached != loop_nodes_cache.end()) return cached->second;
        return loop_nodes_cache.emplace(header_index, find_loop_nodes(header_index)).first->second;
    }

    std::optional<std::size_t> natural_loop_exit_index(std::size_t header_index) const {
        const auto cached = loop_exit_cache.find(header_index);
        if (cached != loop_exit_cache.end()) return cached->second;
        const auto exit = find_loop_exit_index(header_index);
        loop_exit_cache.emplace(header_index, exit);
        return exit;
    }

    std::unordered_set<std::size_t> find_loop_nodes(
        std::size_t header_index) const {
        std::unordered_set<std::size_t> nodes = {header_index};
        std::vector<std::size_t> pending;
        for (std::size_t source = 0; source < function.blocks.size(); ++source) {
            const ir::Operation& terminator =
                function.blocks[source].operations.back();
            for (const ir::Successor& successor : terminator.successors) {
                if (block_indices.at(successor.block) == header_index &&
                    source != header_index && dominates(header_index, source) &&
                    nodes.insert(source).second) {
                    pending.push_back(source);
                }
            }
        }
        while (!pending.empty()) {
            const std::size_t block = pending.back();
            pending.pop_back();
            for (const std::size_t predecessor : predecessors[block]) {
                if (predecessor != header_index &&
                    !dominates(header_index, predecessor)) {
                    continue;
                }
                if (nodes.insert(predecessor).second &&
                    predecessor != header_index) {
                    pending.push_back(predecessor);
                }
            }
        }
        return nodes;
    }

    std::optional<std::pair<std::size_t, std::size_t>> loop_body_and_exit(
        std::size_t header_index) const {
        const ir::Operation& terminator =
            function.blocks[header_index].operations.back();
        if (terminator.opcode != ir::OpCode::kCondBranch ||
            terminator.successors.size() != 2) {
            return std::nullopt;
        }
        const std::size_t first = block_indices.at(terminator.successors[0].block);
        const std::size_t second = block_indices.at(terminator.successors[1].block);
        // A canonical do/while-style PTX loop can lower to one block whose
        // conditional terminator targets the block itself or its exit.  The
        // natural-loop node set contains only the header in that case; do not
        // mistake it for an acyclic conditional and recurse back into an
        // already-active structured region.
        if (first == header_index && second != header_index) {
            return std::pair{first, second};
        }
        if (second == header_index && first != header_index) {
            return std::pair{second, first};
        }
        const std::unordered_set<std::size_t> loop =
            natural_loop_nodes(header_index);
        if (loop.size() == 1) return std::nullopt;
        const bool first_in_loop = loop.contains(first);
        const bool second_in_loop = loop.contains(second);
        if (first_in_loop == second_in_loop) return std::nullopt;
        return first_in_loop ? std::pair{first, second}
                             : std::pair{second, first};
    }

    bool terminal_exit_region(std::size_t exit,
                              const std::unordered_set<std::size_t>& loop,
                              const std::vector<std::size_t>& exits) const {
        std::vector<std::size_t> pending{exit};
        std::unordered_set<std::size_t> seen;
        while (!pending.empty()) {
            const std::size_t index = pending.back();
            pending.pop_back();
            if (!seen.insert(index).second) continue;
            if (seen.size() > 64 || loop.contains(index)) return false;
            if (index != exit &&
                std::find(exits.begin(), exits.end(), index) != exits.end()) {
                return false;
            }
            for (const ir::Operation& operation : function.blocks[index].operations) {
                const auto callee = operation.attributes.find("callee");
                if (operation.opcode == ir::OpCode::kMetalBarrier ||
                    operation.opcode == ir::OpCode::kBarrier ||
                    (operation.opcode == ir::OpCode::kCall &&
                     callee != operation.attributes.end() &&
                     cumetal::metal::is_cta_reduction_callee(callee->second))) {
                    return false;
                }
            }
            const ir::Operation& terminator = function.blocks[index].operations.back();
            if (terminator.opcode == ir::OpCode::kReturn) continue;
            if (terminator.successors.empty()) return false;
            for (const ir::Successor& successor : terminator.successors) {
                const std::size_t target = block_indices.at(successor.block);
                if (dominates(target, index)) return false;
                pending.push_back(target);
            }
        }
        return true;
    }

    std::optional<std::size_t> find_loop_exit_index(
        std::size_t header_index) const {
        const auto canonical = loop_body_and_exit(header_index);
        const std::unordered_set<std::size_t>& loop =
            natural_loop_nodes(header_index);
        if (loop.size() <= 1) return canonical ? std::optional(canonical->second) : std::nullopt;
        std::vector<std::size_t> exits;
        for (const std::size_t source : loop) {
            const ir::Operation& terminator =
                function.blocks[source].operations.back();
            for (const ir::Successor& successor : terminator.successors) {
                const std::size_t target = block_indices.at(successor.block);
                if (loop.contains(target)) continue;
                if (std::find(exits.begin(), exits.end(), target) == exits.end()) {
                    exits.push_back(target);
                }
            }
        }
        if (exits.empty()) return std::nullopt;
        if (exits.size() == 1) return exits.front();
        // An exit whose region only returns (a Kokkos::abort path, say) never
        // rejoins, so it has no postdominator in common with the real exit.
        // The loop body emits it inline as a secondary exit ending in return.
        std::vector<std::size_t> rejoining;
        for (const std::size_t exit : exits) {
            if (!terminal_exit_region(exit, loop, exits)) rejoining.push_back(exit);
        }
        if (rejoining.size() == 1) return rejoining.front();
        std::vector<std::size_t> common;
        for (std::size_t candidate = 0; candidate < function.blocks.size();
             ++candidate) {
            if (loop.contains(candidate)) continue;
            const bool postdominates_all = std::all_of(
                exits.begin(), exits.end(), [&](std::size_t exit) {
                    return postdominators[exit][candidate];
                });
            if (postdominates_all) common.push_back(candidate);
        }
        for (const std::size_t candidate : common) {
            const bool postdominates_another_common = std::any_of(
                common.begin(), common.end(), [&](std::size_t other) {
                    return other != candidate &&
                           postdominators[other][candidate];
                });
            if (!postdominates_another_common) return candidate;
        }
        return std::nullopt;
    }

    bool assign_loop_arguments(const ir::BasicBlock& header,
                               const ir::Successor& backedge,
                               std::vector<MslStmt>* statements) {
        if (backedge.arguments.size() != header.arguments.size()) {
            return fail(nullptr, "loop backedge argument count does not match header '" +
                                     header.name + "'");
        }
        std::vector<MslExpr> temporaries;
        std::vector<std::optional<MslExpr>> tag_temporaries;
        temporaries.reserve(header.arguments.size());
        tag_temporaries.reserve(header.arguments.size());
        for (std::size_t i = 0; i < header.arguments.size(); ++i) {
            if (is_mixed_pointer(header.arguments[i].value) &&
                !pointer_specialization.has_value()) {
                auto [address, tag] = mixed_pointer_parts(
                    backedge.arguments[i], header.arguments[i].type);
                const std::string name = value_name(header.arguments[i].value) + "_next";
                const std::string tag_name = name + "_space";
                statements->push_back(MslStatement::variable(
                    MslType::uint(64), name, std::move(address), true));
                statements->push_back(MslStatement::variable(
                    MslType::uint(), tag_name, std::move(tag), true));
                temporaries.push_back(
                    MslExpression::identifier(name, MslType::uint(64)));
                tag_temporaries.push_back(
                    MslExpression::identifier(tag_name, MslType::uint()));
                continue;
            }
            const MslType type = lower_value_type(header.arguments[i].value,
                                                  header.arguments[i].type);
            const std::string name = value_name(header.arguments[i].value) + "_next";
            statements->push_back(MslStatement::variable(
                type, name,
                expression_for(ir::Operand::value_ref(backedge.arguments[i],
                                                       header.arguments[i].type)),
                true));
            temporaries.push_back(MslExpression::identifier(name, type));
            tag_temporaries.push_back(std::nullopt);
        }
        for (std::size_t i = 0; i < header.arguments.size(); ++i) {
            use_block_argument_storage(header.arguments[i]);
            statements->push_back(MslStatement::assignment(
                values.at(header.arguments[i].value), temporaries[i]));
            if (tag_temporaries[i].has_value()) {
                statements->push_back(MslStatement::assignment(
                    mixed_pointer_tags.at(header.arguments[i].value),
                    *tag_temporaries[i]));
            }
        }
        return true;
    }

    bool emit_loop_region(
        std::size_t block_index, std::size_t stop_index,
        std::optional<std::size_t> active_loop_header_index,
        const ir::Successor* incoming,
                          std::vector<MslStmt>* statements) {
        if (active_loop_header_index && !deferred_loop_exits.empty()) {
            const auto& deferred = deferred_loop_exits.back();
            if (deferred.header == *active_loop_header_index && deferred.targets.contains(block_index)) {
                if (incoming != nullptr && !assign_loop_arguments(function.blocks[block_index], *incoming, statements))
                    return false;
                statements->push_back(MslStatement::assignment(deferred.selector,
                    MslExpression::literal(std::to_string(deferred.targets.at(block_index)), MslType::uint())));
                statements->push_back(MslStatement::break_statement());
                return true;
            }
        }
        if (!loop_escape_stack.empty() &&
            block_index == loop_escape_stack.back().enclosing_header_index) {
            // Without an edge this is a branch whose arms rejoin at the header.
            // Each arm has already stored the header's arguments.
            if (incoming != nullptr &&
                !assign_loop_arguments(function.blocks[block_index], *incoming, statements)) {
                return false;
            }
            statements->push_back(MslStatement::assignment(
                loop_escape_stack.back().continue_enclosing,
                MslExpression::literal("true", MslType::boolean())));
            statements->push_back(MslStatement::break_statement());
            return true;
        }
        if (active_loop_header_index.has_value() &&
            block_index == *active_loop_header_index) {
            if (incoming != nullptr &&
                !assign_loop_arguments(function.blocks[block_index], *incoming, statements)) {
                return false;
            }
            // A backedge nested in a branch whose arms rejoin at the loop exit
            // must not fall through into that join's break.
            statements->push_back(MslStatement::continue_statement());
            return true;
        }
        if (block_index == stop_index) {
            if (incoming == nullptr) return true;
            return assign_loop_arguments(function.blocks[block_index], *incoming,
                                         statements);
        }
        if (active_loop_header_index.has_value() &&
            natural_loop_exit_index(*active_loop_header_index) == block_index) {
            if (incoming != nullptr && !assign_loop_arguments(function.blocks[block_index], *incoming, statements))
                return false;
            statements->push_back(MslStatement::break_statement());
            return true;
        }
        if (natural_loop_exit_index(block_index).has_value()) {
            return emit_natural_loop(block_index, incoming, statements,
                                     active_loop_header_index, stop_index);
        }
        const ir::BasicBlock& block = function.blocks[block_index];
        if (!region_stack.insert(block.id).second) {
            const std::string owner = active_loop_header_index.has_value()
                                          ? function.blocks[*active_loop_header_index].name
                                          : function.blocks[stop_index].name;
            return fail(nullptr, "structured region for '" + owner +
                                     "' revisits block '" + block.name + "'");
        }
        struct RegionStackGuard {
            std::unordered_set<ir::BlockId>* stack;
            ir::BlockId block;
            ~RegionStackGuard() { stack->erase(block); }
        } guard{&region_stack, block.id};
        if (!bind_block_arguments(block, incoming) ||
            !emit_operations(block, statements)) {
            return false;
        }
        const ir::Operation& terminator = block.operations.back();
        if (terminator.opcode == ir::OpCode::kReturn) {
            statements->push_back(lower_return(terminator));
            return true;
        }
        if (terminator.opcode == ir::OpCode::kBranch) {
            if (terminator.successors.size() != 1) {
                return fail(&terminator, "malformed loop-body branch");
            }
            const ir::Successor& successor = terminator.successors.front();
            return emit_loop_region(block_indices.at(successor.block), stop_index,
                                    active_loop_header_index, &successor,
                                    statements);
        }
        if (terminator.opcode != ir::OpCode::kCondBranch ||
            terminator.successors.size() != 2 || terminator.operands.empty()) {
            return fail(&terminator, "unsupported loop-body terminator");
        }

        const std::size_t first = block_indices.at(terminator.successors[0].block);
        const std::size_t second = block_indices.at(terminator.successors[1].block);
        const bool first_returns =
            is_inlineable_terminal_return_block(function.blocks[first]);
        const bool second_returns =
            is_inlineable_terminal_return_block(function.blocks[second]);
        if (first_returns || second_returns) {
            if (first_returns && second_returns) {
                statements->push_back(MslStatement::if_statement(
                    branch_condition(terminator),
                    {lower_return(function.blocks[first].operations.front())},
                    {lower_return(function.blocks[second].operations.front())}));
                return true;
            }
            const std::size_t return_index = first_returns ? first : second;
            const std::size_t continuation_index = first_returns ? second : first;
            MslExpr condition = branch_condition(terminator);
            if (second_returns) {
                condition = MslExpression::unary("!", condition, MslType::boolean());
            }
            statements->push_back(MslStatement::if_statement(
                condition, {lower_return(function.blocks[return_index].operations.front())}));
            const std::size_t successor_index = first_returns ? 1 : 0;
            return emit_loop_region(
                continuation_index, stop_index, active_loop_header_index,
                &terminator.successors[successor_index], statements);
        }

        const auto enclosing_loop_exit =
            active_loop_header_index.has_value()
                ? natural_loop_exit_index(*active_loop_header_index)
                : std::nullopt;
        const std::unordered_set<std::size_t> loop_nodes =
            enclosing_loop_exit.has_value()
                ? natural_loop_nodes(*active_loop_header_index)
                : std::unordered_set<std::size_t>{};
        const bool first_in_loop =
            enclosing_loop_exit.has_value() && loop_nodes.contains(first);
        const bool second_in_loop =
            enclosing_loop_exit.has_value() && loop_nodes.contains(second);
        if (enclosing_loop_exit.has_value() && first_in_loop != second_in_loop) {
            const std::size_t exit_successor_index = first_in_loop ? 1 : 0;
            const std::size_t continuation_successor_index = 1 - exit_successor_index;
            const std::size_t exit_index =
                block_indices.at(terminator.successors[exit_successor_index].block);
            std::vector<MslStmt> exit_statements;
            const bool deferred_exit = !deferred_loop_exits.empty() &&
                deferred_loop_exits.back().header == *active_loop_header_index &&
                deferred_loop_exits.back().targets.contains(exit_index);
            if (exit_index == *enclosing_loop_exit && !deferred_exit) {
                const ir::BasicBlock& exit_block = function.blocks[exit_index];
                if (!assign_join_arguments(
                        exit_block, terminator.successors[exit_successor_index],
                        &exit_statements)) {
                    return false;
                }
            } else {
                if (loop_nodes.contains(exit_index)) {
                    return fail(&terminator,
                                "natural loop secondary exit does not reconverge");
                }
                if (!emit_loop_region(
                        exit_index, *enclosing_loop_exit,
                        active_loop_header_index,
                        &terminator.successors[exit_successor_index],
                        &exit_statements)) {
                    return false;
                }
            }
            exit_statements.push_back(MslStatement::break_statement());
            MslExpr exit_condition = branch_condition(terminator);
            if (exit_successor_index == 1) {
                exit_condition = MslExpression::unary(
                    "!", exit_condition, MslType::boolean());
            }
            statements->push_back(MslStatement::if_statement(
                std::move(exit_condition), std::move(exit_statements)));
            const ir::Successor& continuation =
                terminator.successors[continuation_successor_index];
            return emit_loop_region(block_indices.at(continuation.block),
                                    stop_index, active_loop_header_index,
                                    &continuation, statements);
        }

        const auto join = find_nearest_common_successor(first, second);
        if (!join || *join == block_index) {
            return fail(&terminator, "nested loop conditional has no reconvergence");
        }
        if (*join != stop_index) {
            const ir::BasicBlock& join_block = function.blocks[*join];
            for (const ir::BlockArgument& argument : join_block.arguments) {
                declare_block_argument(argument, statements);
            }
        }
        std::vector<MslStmt> first_statements;
        std::vector<MslStmt> second_statements;
        if (!emit_loop_region(first, *join, active_loop_header_index,
                              &terminator.successors[0],
                              &first_statements) ||
            !emit_loop_region(second, *join, active_loop_header_index,
                              &terminator.successors[1],
                              &second_statements)) {
            return false;
        }
        statements->push_back(MslStatement::if_statement(
            branch_condition(terminator),
            std::move(first_statements), std::move(second_statements)));
        if (*join == stop_index) return true;
        return emit_loop_region(*join, stop_index, active_loop_header_index,
                                nullptr, statements);
    }

    bool emit_natural_loop(
        std::size_t header_index, const ir::Successor* incoming,
        std::vector<MslStmt>* statements,
        std::optional<std::size_t> enclosing_header_index = std::nullopt,
        std::optional<std::size_t> continuation_stop_index = std::nullopt) {
        const ir::BasicBlock& header = function.blocks[header_index];
        const auto body_and_exit = loop_body_and_exit(header_index);
        const auto loop_exit = natural_loop_exit_index(header_index);
        const bool has_prebound_arguments = incoming == nullptr &&
            std::all_of(header.arguments.begin(), header.arguments.end(),
                        [&](const ir::BlockArgument& argument) {
                            return declared_block_arguments.contains(argument.value);
                        });
        if (!loop_exit ||
            (incoming == nullptr && !has_prebound_arguments) ||
            (incoming != nullptr &&
             incoming->arguments.size() != header.arguments.size())) {
            return fail(nullptr, "malformed natural loop header '" + header.name + "'");
        }

        if (incoming != nullptr &&
            !assign_loop_arguments(header, *incoming, statements)) {
            return false;
        }

        const std::size_t exit_index = *loop_exit;
        const ir::BasicBlock& exit_block = function.blocks[exit_index];
        const bool exits_to_enclosing_header =
            enclosing_header_index.has_value() &&
            exit_index == *enclosing_header_index;
        const bool exits_enclosing_loop =
            enclosing_header_index.has_value() &&
            natural_loop_exit_index(*enclosing_header_index) == loop_exit;
        if (!exits_to_enclosing_header && !exits_enclosing_loop) {
            for (const ir::BlockArgument& argument : exit_block.arguments) {
                declare_block_argument(argument, statements);
            }
        }

        std::optional<MslExpr> continue_enclosing;
        if (exits_enclosing_loop) {
            const std::string name =
                "cm_continue_enclosing_" + std::to_string(loop_escape_index++);
            statements->push_back(MslStatement::variable(
                MslType::boolean(), name,
                MslExpression::literal("false", MslType::boolean()), false));
            continue_enclosing =
                MslExpression::identifier(name, MslType::boolean());
            loop_escape_stack.push_back(
                {*enclosing_header_index, *continue_enclosing});
        }
        struct LoopEscapeGuard {
            std::vector<LoopEscapeContext>* stack;
            bool active;
            void close() { if (active) { stack->pop_back(); active = false; } }
            ~LoopEscapeGuard() { close(); }
        } escape_guard{&loop_escape_stack, exits_enclosing_loop};

        // Keep distinct exit paths outside the loop instead of copying every
        // path's tail into all nested break sites. SSA exit arguments live in
        // parent scope and the selector records which edge supplied them.
        std::optional<DeferredLoopExits> deferred;
        const auto loop_nodes_for_exits = natural_loop_nodes(header_index);
        std::map<std::size_t, unsigned> exit_targets;
        for (const auto node : loop_nodes_for_exits)
            for (const auto& edge : function.blocks[node].operations.back().successors) {
                const auto target = block_indices.at(edge.block);
                if (!loop_nodes_for_exits.contains(target)) exit_targets.emplace(target, 0);
            }
        if (exit_targets.size() > 1) {
            unsigned index = 0;
            for (auto& [target, value] : exit_targets) {
                value = index++;
                for (const auto& argument : function.blocks[target].arguments)
                    declare_block_argument(argument, statements);
            }
            const auto name = "cm_loop_exit_" + std::to_string(loop_escape_index++);
            statements->push_back(MslStatement::variable(MslType::uint(), name,
                MslExpression::literal("0", MslType::uint()), false));
            deferred = DeferredLoopExits{header_index, exit_targets,
                MslExpression::identifier(name, MslType::uint())};
            deferred_loop_exits.push_back(*deferred);
        }
        struct DeferredExitGuard {
            std::vector<DeferredLoopExits>* stack;
            bool active;
            void close() { if (active) { stack->pop_back(); active = false; } }
            ~DeferredExitGuard() { close(); }
        } deferred_guard{&deferred_loop_exits, deferred.has_value()};
        const auto emit_deferred_exits = [&]() {
            deferred_guard.close();
            // These paths run after the inner loop. One that reaches the
            // enclosing header continues that loop directly; the escape used
            // inside the inner loop would break out of the enclosing one.
            escape_guard.close();
            if (!deferred) return true;
            for (const auto& [target, index] : deferred->targets) {
                if (target == exit_index) continue;
                std::vector<MslStmt> path;
                if (!emit_loop_region(target, exit_index, enclosing_header_index, nullptr, &path))
                    return false;
                statements->push_back(MslStatement::if_statement(
                    MslExpression::binary("==", deferred->selector,
                        MslExpression::literal(std::to_string(index), MslType::uint()), MslType::boolean()),
                    std::move(path)));
            }
            return true;
        };

        std::vector<MslStmt> loop_statements;
        if (trap_guarded && trap_polls) {
            loop_statements.push_back(MslStatement::if_statement(
                trap_status_is_set(), {trap_cancel_return()}));
        }
        if (!emit_operations(header, &loop_statements)) return false;
        const ir::Operation& terminator = header.operations.back();
        if (!body_and_exit) {
            if (terminator.opcode == ir::OpCode::kBranch &&
                terminator.successors.size() == 1) {
                const std::size_t body_index =
                    block_indices.at(terminator.successors.front().block);
                if (!natural_loop_nodes(header_index).contains(body_index)) {
                    return fail(&terminator,
                                "unconditional natural loop header exits immediately");
                }
                if (!emit_loop_region(body_index, header_index, header_index,
                                      &terminator.successors.front(),
                                      &loop_statements)) {
                    return false;
                }
                statements->push_back(MslStatement::while_statement(
                    MslExpression::literal("true", MslType::boolean()),
                    std::move(loop_statements)));
                if (!emit_deferred_exits()) return false;
                if (exits_enclosing_loop) {
                    statements->push_back(MslStatement::if_statement(
                        *continue_enclosing,
                        {MslStatement::continue_statement()}));
                    statements->push_back(MslStatement::break_statement());
                    return true;
                }
                if (exits_to_enclosing_header) return true;
                if (continuation_stop_index.has_value()) {
                    return emit_loop_region(exit_index, *continuation_stop_index,
                                            enclosing_header_index, nullptr,
                                            statements);
                }
                return emit_from(exit_index, statements);
            }
            if (terminator.opcode != ir::OpCode::kCondBranch ||
                terminator.successors.size() != 2 || terminator.operands.empty()) {
                return fail(&terminator,
                            "general natural loop requires a conditional header");
            }
            const std::size_t first =
                block_indices.at(terminator.successors[0].block);
            const std::size_t second =
                block_indices.at(terminator.successors[1].block);
            const std::unordered_set<std::size_t> loop_nodes =
                natural_loop_nodes(header_index);
            if (!loop_nodes.contains(first) || !loop_nodes.contains(second)) {
                return fail(&terminator,
                            "general natural loop header has an unrecognized exit");
            }
            const auto join = find_nearest_common_successor(first, second);
            if (!join) return fail(&terminator, "general natural loop header has no reconvergence");
            const bool joins_outside_loop = !loop_nodes.contains(*join);
            if (joins_outside_loop) {
                // Duplicating a barrier-free tail into the two header paths
                // preserves the backedge and break edges. Synchronized tails
                // must reconverge at one static barrier site instead.
                const auto barriers = analyze_barrier_usage(module);
                for (const auto node : loop_nodes) for (const auto& op : function.blocks[node].operations) {
                    const auto callee = op.attributes.find("callee");
                    if (op.opcode == ir::OpCode::kMetalBarrier ||
                        (op.opcode == ir::OpCode::kCall && callee != op.attributes.end() &&
                         (cumetal::metal::is_cta_reduction_callee(callee->second) ||
                          (barriers.contains(callee->second) && barriers.at(callee->second)))))
                        return fail(&terminator, "general natural loop header paths do not reconverge in-loop before synchronization");
                }
            }
            const auto region_stop = joins_outside_loop ? header_index : *join;
            const ir::BasicBlock& join_block = function.blocks[region_stop];
            for (const ir::BlockArgument& argument : join_block.arguments) {
                declare_block_argument(argument, &loop_statements);
            }
            std::vector<MslStmt> first_statements;
            std::vector<MslStmt> second_statements;
            if (!emit_loop_region(first, region_stop, header_index,
                                  &terminator.successors[0],
                                  &first_statements) ||
                !emit_loop_region(second, region_stop, header_index,
                                  &terminator.successors[1],
                                  &second_statements)) {
                return false;
            }
            loop_statements.push_back(MslStatement::if_statement(
                branch_condition(terminator),
                std::move(first_statements), std::move(second_statements)));
            if (!joins_outside_loop && !emit_loop_region(*join, header_index, header_index, nullptr,
                                  &loop_statements)) {
                return false;
            }
            statements->push_back(MslStatement::while_statement(
                MslExpression::literal("true", MslType::boolean()),
                std::move(loop_statements)));
            if (!emit_deferred_exits()) return false;
            if (exits_enclosing_loop) {
                statements->push_back(MslStatement::if_statement(
                    *continue_enclosing,
                    {MslStatement::continue_statement()}));
                statements->push_back(MslStatement::break_statement());
                return true;
            }
            if (exits_to_enclosing_header) return true;
            if (continuation_stop_index.has_value()) {
                return emit_loop_region(exit_index, *continuation_stop_index,
                                        enclosing_header_index, nullptr,
                                        statements);
            }
            return emit_from(exit_index, statements);
        }
        const std::size_t body_index = body_and_exit->first;
        const std::size_t body_successor_index =
            block_indices.at(terminator.successors[0].block) == body_index ? 0 : 1;
        const std::size_t exit_successor_index = 1 - body_successor_index;
        MslExpr continue_condition = branch_condition(terminator);
        if (body_successor_index == 1) {
            continue_condition =
                MslExpression::unary("!", continue_condition, MslType::boolean());
        }
        MslExpr exit_condition =
            MslExpression::unary("!", continue_condition, MslType::boolean());
        std::vector<MslStmt> exit_statements;
        bool assigned_exit;
        if (deferred) {
            assigned_exit = emit_loop_region(body_and_exit->second, header_index,
                header_index, &terminator.successors[exit_successor_index], &exit_statements);
        } else if (body_and_exit->second != exit_index) {
            // The header's ordinary exhausted edge and a break from inside
            // the body can reconverge later. Emit the ordinary exit's work
            // up to that common exit before breaking this Metal loop.
            assigned_exit = emit_loop_region(body_and_exit->second, exit_index,
                header_index, &terminator.successors[exit_successor_index], &exit_statements);
        } else {
            assigned_exit = exits_to_enclosing_header
                                       ? assign_loop_arguments(
                                             exit_block,
                                             terminator.successors[exit_successor_index],
                                             &exit_statements)
                                       : assign_join_arguments(
                                             exit_block,
                                             terminator.successors[exit_successor_index],
                                             &exit_statements);
        }
        if (!assigned_exit) return false;
        exit_statements.push_back(MslStatement::break_statement());
        loop_statements.push_back(MslStatement::if_statement(
            exit_condition, std::move(exit_statements)));
        if (!emit_loop_region(body_index, header_index, header_index,
                              &terminator.successors[body_successor_index],
                              &loop_statements)) {
            return false;
        }
        statements->push_back(MslStatement::while_statement(
            MslExpression::literal("true", MslType::boolean()),
            std::move(loop_statements)));
        if (!emit_deferred_exits()) return false;
        if (exits_enclosing_loop) {
            statements->push_back(MslStatement::if_statement(
                *continue_enclosing, {MslStatement::continue_statement()}));
            statements->push_back(MslStatement::break_statement());
            return true;
        }
        if (exits_to_enclosing_header) return true;
        if (continuation_stop_index.has_value()) {
            return emit_loop_region(exit_index, *continuation_stop_index,
                                    enclosing_header_index, nullptr, statements);
        }
        return emit_from(exit_index, statements);
    }

    mutable std::string dispatcher_reason;

    bool requires_cfg_dispatcher() const {
        // A canonical loop header can have its ordinary exhausted edge while a
        // nested branch exits through a separate return/join block.  Treating
        // that external postdominator as an in-iteration reconvergence emits an
        // unconditional early return.  A per-lane state dispatcher represents
        // these multi-target exits exactly.  Barrier call graphs must remain
        // structured so every active lane reaches the synchronization point.
        if (!barrier_in_call_graph) {
            for (std::size_t header = 0; header < function.blocks.size(); ++header) {
                const std::unordered_set<std::size_t> loop =
                    natural_loop_nodes(header);
                if (loop.size() <= 1) continue;
                std::unordered_set<std::size_t> exits;
                for (const std::size_t source : loop) {
                    const ir::Operation& terminator =
                        function.blocks[source].operations.back();
                    for (const ir::Successor& successor : terminator.successors) {
                        const std::size_t target =
                            block_indices.at(successor.block);
                        if (!loop.contains(target)) exits.insert(target);
                    }
                }
                if (exits.size() > 1) {
                    dispatcher_reason = "loop at '" + function.blocks[header].name +
                                        "' has multiple exits";
                    return true;
                }
            }
        }
        for (std::size_t source = 0; source < function.blocks.size(); ++source) {
            const ir::Operation& terminator = function.blocks[source].operations.back();
            for (const ir::Successor& successor : terminator.successors) {
                const std::size_t target = block_indices.at(successor.block);
                if (target != source && dominates(target, source) &&
                    !natural_loop_exit_index(target).has_value()) {
                    dispatcher_reason = "loop at '" + function.blocks[target].name +
                                        "' has no single structured exit";
                    return true;
                }
            }
        }
        return false;
    }

    bool emit_dispatch_transition(const ir::Successor& successor,
                                  const MslExpr& state,
                                  std::vector<MslStmt>* statements) {
        const std::size_t target_index = block_indices.at(successor.block);
        const ir::BasicBlock& target = function.blocks[target_index];
        if (successor.arguments.size() != target.arguments.size()) {
            return fail(nullptr, "branch argument count does not match dispatcher target '" +
                                     target.name + "'");
        }
        std::vector<MslExpr> temporaries;
        std::vector<std::optional<MslExpr>> tag_temporaries;
        temporaries.reserve(target.arguments.size());
        tag_temporaries.reserve(target.arguments.size());
        for (std::size_t i = 0; i < target.arguments.size(); ++i) {
            const bool mixed = is_mixed_pointer(target.arguments[i].value) &&
                               !pointer_specialization.has_value();
            const MslType type = lower_value_type(target.arguments[i].value,
                                                  target.arguments[i].type);
            const std::string temporary =
                "cm_edge_" + std::to_string(edge_temporary_index++) + "_" +
                std::to_string(i);
            MslExpr incoming;
            std::optional<MslExpr> incoming_tag;
            if (mixed) {
                auto parts = mixed_pointer_parts(successor.arguments[i],
                                                 target.arguments[i].type);
                incoming = std::move(parts.first);
                incoming_tag = std::move(parts.second);
            } else {
                incoming = expression_for(ir::Operand::value_ref(
                    successor.arguments[i], target.arguments[i].type));
            }
            statements->push_back(MslStatement::variable(
                type, temporary, std::move(incoming), true));
            temporaries.push_back(MslExpression::identifier(temporary, type));
            if (incoming_tag.has_value()) {
                const std::string tag_temporary = temporary + "_space";
                statements->push_back(MslStatement::variable(
                    MslType::uint(), tag_temporary, std::move(*incoming_tag), true));
                tag_temporaries.push_back(MslExpression::identifier(
                    tag_temporary, MslType::uint()));
            } else {
                tag_temporaries.push_back(std::nullopt);
            }
        }
        for (std::size_t i = 0; i < target.arguments.size(); ++i) {
            statements->push_back(MslStatement::assignment(
                values.at(target.arguments[i].value), temporaries[i]));
            if (tag_temporaries[i].has_value()) {
                statements->push_back(MslStatement::assignment(
                    mixed_pointer_tags.at(target.arguments[i].value),
                    *tag_temporaries[i]));
            }
        }
        statements->push_back(MslStatement::assignment(
            state, MslExpression::literal(std::to_string(target_index) + "u",
                                          MslType::uint())));
        return true;
    }

    bool emit_cfg_dispatcher(std::vector<MslStmt>* statements) {
        cfg_dispatcher_mode = true;
        // Every value lives in a function-scope local that one switch case
        // assigns and another reads. Apple's compiler does not see that the
        // state variable orders those cases: it takes a local without an
        // initializer as undefined on the later case and folds it to zero.
        for (MslStmt& statement : *statements) {
            auto* declaration = std::get_if<MslVariableDeclaration>(&statement->value);
            if (declaration != nullptr && !declaration->initializer.has_value() &&
                !declaration->name.ends_with("_storage")) {
                declaration->initializer = MslExpression::literal("{}", declaration->type);
            }
        }
        const MslExpr state = MslExpression::identifier("cm_block_state", MslType::uint());
        statements->push_back(MslStatement::variable(
            MslType::uint(), "cm_block_state",
            MslExpression::literal("0u", MslType::uint())));

        std::vector<MslSwitchCase> cases;
        cases.reserve(function.blocks.size());
        for (std::size_t block_index = 0; block_index < function.blocks.size();
             ++block_index) {
            const ir::BasicBlock& block = function.blocks[block_index];
            std::vector<MslStmt> body;
            if (!emit_operations(block, &body)) return false;
            const ir::Operation& terminator = block.operations.back();
            if (terminator.opcode == ir::OpCode::kReturn) {
                body.push_back(lower_return(terminator));
            } else if (terminator.opcode == ir::OpCode::kBranch &&
                       terminator.successors.size() == 1) {
                if (!emit_dispatch_transition(terminator.successors.front(), state,
                                              &body)) {
                    return false;
                }
                body.push_back(MslStatement::break_statement());
            } else if (terminator.opcode == ir::OpCode::kCondBranch &&
                       terminator.successors.size() == 2 &&
                       !terminator.operands.empty()) {
                std::vector<MslStmt> first;
                std::vector<MslStmt> second;
                if (!emit_dispatch_transition(terminator.successors[0], state, &first) ||
                    !emit_dispatch_transition(terminator.successors[1], state, &second)) {
                    return false;
                }
                MslExpr condition = branch_condition(terminator);
                body.push_back(MslStatement::if_statement(
                    condition, std::move(first), std::move(second)));
                body.push_back(MslStatement::break_statement());
            } else if (terminator.opcode == ir::OpCode::kTrap) {
                // A failed assertion marks its own status bit so the host can
                // report cudaErrorAssert; the shared trap announcement below
                // still sets the launch-failure bit.
                if (terminator.attributes.contains("trap_kind") &&
                    terminator.attributes.at("trap_kind") == "assert") {
                    body.push_back(MslStatement::expression(MslExpression::call(
                        "atomic_fetch_or_explicit",
                        {MslExpression::identifier(
                             abi::kTrapStatusName,
                             MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice)),
                         MslExpression::literal(
                             std::to_string(abi::kTrapStatusAssert) + "u", MslType::uint()),
                         MslExpression::identifier("memory_order_relaxed", MslType::uint())},
                        MslType::uint())));
                }
                // Execute this block's operations before announcing its trap.
                body.push_back(MslStatement::assignment(state,
                    MslExpression::literal(std::to_string(function.blocks.size()) + "u", MslType::uint())));
                body.push_back(MslStatement::break_statement());
            } else {
                return fail(&terminator, "malformed dispatcher terminator");
            }
            cases.push_back({
                .value = MslExpression::literal(std::to_string(block_index) + "u",
                                                MslType::uint()),
                .statements = std::move(body),
            });
        }
        std::vector<MslStmt> iteration;
        if (trap_guarded) {
            if (reports_traps) {
                const MslExpr at_trap = MslExpression::binary(
                    "==", state,
                    MslExpression::literal(
                        std::to_string(function.blocks.size()) + "u",
                        MslType::uint()),
                    MslType::boolean());
                // Publish before entering divergent switch arms. The SIMD vote
                // keeps a spinning arm from starving a sibling's pending trap arm.
                iteration.push_back(MslStatement::if_statement(
                    MslExpression::call("simd_any", {at_trap},
                                        MslType::boolean()),
                    {MslStatement::expression(MslExpression::call(
                        "atomic_fetch_or_explicit",
                        {MslExpression::identifier(
                             abi::kTrapStatusName,
                             MslType::pointer(atomic_uint_type(),
                                              MslAddressSpace::kDevice)),
                         MslExpression::literal("1u", MslType::uint()),
                         MslExpression::identifier("memory_order_relaxed",
                                                   MslType::uint())},
                        MslType::uint()))}));
            }
            // Poll at every CFG block boundary, including backedges, so a
            // sibling lane cannot spin indefinitely after a trapping lane exits.
            iteration.push_back(MslStatement::if_statement(
                trap_status_is_set(), {trap_cancel_return()}));
        }
        iteration.push_back(MslStatement::switch_statement(state, std::move(cases)));
        statements->push_back(MslStatement::while_statement(
            MslExpression::literal("true", MslType::boolean()), std::move(iteration)));
        return true;
    }

    bool emit_from(std::size_t block_index, std::vector<MslStmt>* statements,
                   const ir::Successor* incoming = nullptr) {
        if (block_index >= function.blocks.size()) return false;
        const ir::BasicBlock& block = function.blocks[block_index];
        if (!emitted.insert(block.id).second) {
            return fail(nullptr, "loop structurization is not implemented for block '" + block.name + "'");
        }
        if (natural_loop_exit_index(block_index)) {
            return emit_natural_loop(block_index, incoming, statements);
        }
        if (!bind_block_arguments(block, incoming)) return false;
        if (!emit_operations(block, statements)) return false;
        const ir::Operation& terminator = block.operations.back();
        if (terminator.opcode == ir::OpCode::kReturn) {
            statements->push_back(lower_return(terminator));
            return true;
        }
        if (terminator.opcode == ir::OpCode::kBranch) {
            if (terminator.successors.size() != 1) {
                return fail(&terminator, "malformed unconditional branch");
            }
            const std::size_t target =
                block_indices.at(terminator.successors.front().block);
            if (emitted.contains(function.blocks[target].id) &&
                is_inlineable_terminal_return_block(function.blocks[target])) {
                const ir::BasicBlock& return_block = function.blocks[target];
                const ir::Successor& successor = terminator.successors.front();
                if (successor.arguments.size() != return_block.arguments.size()) {
                    return fail(&terminator, "branch argument count does not match return block");
                }
                for (std::size_t i = 0; i < return_block.arguments.size(); ++i) {
                    values[return_block.arguments[i].value] = expression_for(
                        ir::Operand::value_ref(successor.arguments[i],
                                               return_block.arguments[i].type));
                }
                statements->push_back(lower_return(return_block.operations.front()));
                return true;
            }
            return emit_from(target, statements, &terminator.successors.front());
        }
        if (terminator.opcode == ir::OpCode::kCondBranch) {
            if (terminator.successors.size() != 2 || terminator.operands.empty()) {
                return fail(&terminator, "malformed conditional branch");
            }
            const std::size_t first = block_indices.at(terminator.successors[0].block);
            const std::size_t second = block_indices.at(terminator.successors[1].block);
            const bool first_returns =
                is_inlineable_terminal_return_block(function.blocks[first]);
            const bool second_returns =
                is_inlineable_terminal_return_block(function.blocks[second]);
            if (first_returns == second_returns) {
                if (first_returns) {
                    statements->push_back(MslStatement::if_statement(
                        branch_condition(terminator),
                        {lower_return(function.blocks[first].operations.front())},
                        {lower_return(function.blocks[second].operations.front())}));
                    return true;
                }
                const auto join = find_nearest_common_successor(first, second);
                if (!join || *join == block_index) {
                    return fail(&terminator, "conditional CFG has no forward reconvergence");
                }
                ir::BasicBlock const& join_block = function.blocks[*join];
                for (const ir::BlockArgument& argument : join_block.arguments) {
                    declare_block_argument(argument, statements);
                }
                std::vector<MslStmt> first_statements;
                std::vector<MslStmt> second_statements;
                if (!emit_loop_region(first, *join, std::nullopt,
                                      &terminator.successors[0],
                                      &first_statements) ||
                    !emit_loop_region(second, *join, std::nullopt,
                                      &terminator.successors[1],
                                      &second_statements)) {
                    return false;
                }
                statements->push_back(MslStatement::if_statement(
                    branch_condition(terminator),
                    std::move(first_statements), std::move(second_statements)));
                return emit_from(*join, statements);
            }
            MslExpr condition = branch_condition(terminator);
            if (second_returns) {
                condition = MslExpression::unary("!", condition, MslType::boolean());
            }
            const std::size_t return_index = first_returns ? first : second;
            const std::size_t return_successor_index = first_returns ? 0 : 1;
            const ir::BasicBlock& return_block = function.blocks[return_index];
            const ir::Successor& return_successor =
                terminator.successors[return_successor_index];
            if (return_successor.arguments.size() != return_block.arguments.size()) {
                return fail(&terminator, "branch argument count does not match return block");
            }
            for (std::size_t i = 0; i < return_block.arguments.size(); ++i) {
                values[return_block.arguments[i].value] = expression_for(
                    ir::Operand::value_ref(return_successor.arguments[i],
                                           return_block.arguments[i].type));
            }
            statements->push_back(MslStatement::if_statement(
                condition, {lower_return(return_block.operations.front())}));
            const std::size_t continuation_successor_index = first_returns ? 1 : 0;
            return emit_from(first_returns ? second : first, statements,
                             &terminator.successors[continuation_successor_index]);
        }
        if (terminator.opcode == ir::OpCode::kTrap) {
            return fail(&terminator, "trap has no faithful MSL source representation");
        }
        return fail(&terminator, "unsupported CFG terminator");
    }

    LowerToMslResult run() {
        const bool block_assertion = function.is_kernel &&
            module.attributes.contains("required_power_of_two_block_axes");
        if (block_assertion) needs_threads_per_threadgroup = true;
        reports_traps = false;
        for (const auto& block : function.blocks)
            for (const auto& operation : block.operations)
                reports_traps |= operation.opcode == ir::OpCode::kTrap;
        if (trap_guarded || block_assertion) {
            for (std::size_t i = 0; i < function.arguments.size(); ++i) {
                bool collision = function.is_kernel &&
                                 i == abi::kTrapStatusBindingIndex;
                if (function.is_kernel && function.kernel_abi &&
                    i < function.kernel_abi->arguments.size()) {
                    const auto& bindings = function.kernel_abi->arguments[i].binding_indices;
                    if (!bindings.empty()) collision = std::find(bindings.begin(), bindings.end(), abi::kTrapStatusBindingIndex) != bindings.end();
                }
                if (collision || function.arguments[i].name == abi::kTrapStatusName) {
                    fail(nullptr, "trap status binding or name conflicts with a kernel argument");
                    return result;
                }
            }
        }
        const std::string emitted_name =
            trap_guarded && !function.is_kernel
                ? guarded_trap_helper_name(function.name)
                : function.name;
        output.name = pointer_specialization.has_value()
                          ? specialized_callee(emitted_name,
                                               *pointer_specialization)
                          : emitted_name;
        if (function.mixed_pointer_return_spaces != 0 && function.return_type.is_pointer()) {
            ir::Type specialized = function.return_type;
            specialized.address_space =
                pointer_specialization.value_or(ir::AddressSpace::kDevice);
            output.return_type = lower_type(specialized);
        } else {
            output.return_type = lower_type(function.return_type);
        }
        output.is_kernel = function.is_kernel;
        // A declared launch bound lets Apple's compiler size register
        // allocation for the real threadgroup instead of assuming 1024.
        if (function.is_kernel && function.kernel_abi.has_value() &&
            function.kernel_abi->max_threads_per_threadgroup > 0) {
            output.attributes.push_back(MslAttribute{
                .name = "max_total_threads_per_threadgroup",
                .index = function.kernel_abi->max_threads_per_threadgroup,
            });
        }
        for (std::size_t i = 0; i < function.arguments.size(); ++i) {
            const ir::FunctionArgument& argument = function.arguments[i];
            MslType type;
            std::vector<MslAttribute> attributes;
            if (!function.is_kernel) {
                type = lower_value_type(argument.value, argument.type);
            } else if (argument.type.is_pointer()) {
                type = lower_value_type(argument.value, argument.type);
            } else {
                type = MslType::reference(lower_type(argument.type), MslAddressSpace::kConstant);
            }
            if (function.is_kernel) {
                std::uint32_t binding_index = static_cast<std::uint32_t>(i);
                if (function.kernel_abi.has_value() &&
                    i < function.kernel_abi->arguments.size() &&
                    !function.kernel_abi->arguments[i].binding_indices.empty()) {
                    binding_index =
                        function.kernel_abi->arguments[i].binding_indices.front();
                }
                attributes.push_back(MslAttribute{
                    .name = "buffer",
                    .index = binding_index,
                });
            }
            output.parameters.push_back({
                .type = type,
                .name = argument.name,
                .attributes = std::move(attributes),
            });
            values[argument.value] =
                MslExpression::identifier(argument.name, type);
        }
        for (std::size_t i = 0; i < function.blocks.size(); ++i) {
            block_indices[function.blocks[i].id] = i;
            for (const ir::BlockArgument& argument : function.blocks[i].arguments) {
                values[argument.value] =
                    MslExpression::identifier(value_name(argument.value),
                                              lower_value_type(argument.value,
                                                               argument.type));
                if (is_mixed_pointer(argument.value) &&
                    !pointer_specialization.has_value()) {
                    mixed_pointer_tags[argument.value] = MslExpression::identifier(
                        value_name(argument.value) + "_space", MslType::uint());
                }
            }
        }
        analyze_cfg();

        const auto required_shared = shared_usage.find(function.name);
        if (shared_spill && function.is_kernel && required_shared != shared_usage.end() &&
            !required_shared->second.empty()) {
            // Spill variant: this threadgroup's slice of the device buffer.
            // Word 0 of the buffer is the runtime's slice stride; slices
            // follow the header in linear threadgroup order.
            const MslType byte_pointer = MslType::pointer(MslType::uint(8), MslAddressSpace::kDevice);
            const MslType ulong = MslType::uint(64);
            const MslType uint3 = MslType::vector(MslType::uint(), 3);
            const MslExpr buffer = MslExpression::identifier(kSharedSpillParameterName, byte_pointer);
            const MslExpr position = MslExpression::identifier("cm_threadgroup_position", uint3);
            const MslExpr groups = MslExpression::identifier("cm_threadgroups_per_grid", uint3);
            needs_threadgroup_position = true;
            needs_threadgroups_per_grid = true;
            const auto widen = [&](MslExpr value) { return MslExpression::cast(ulong, value); };
            const auto axis = [&](const MslExpr& vector, const char* name) {
                return widen(MslExpression::member(vector, name, MslType::uint()));
            };
            const MslExpr linear = MslExpression::binary(
                "+", axis(position, "x"),
                MslExpression::binary(
                    "*", axis(groups, "x"),
                    MslExpression::binary(
                        "+", axis(position, "y"),
                        MslExpression::binary("*", axis(groups, "y"), axis(position, "z"), ulong),
                        ulong),
                    ulong),
                ulong);
            const MslExpr stride = widen(MslExpression::unary(
                "*",
                MslExpression::cast(MslType::pointer(MslType::uint(), MslAddressSpace::kDevice),
                                    buffer, true),
                MslType::uint()));
            const MslExpr slice = MslExpression::binary(
                "+", buffer,
                MslExpression::binary(
                    "+", MslExpression::literal(std::to_string(kSharedSpillHeaderBytes) + "ul", ulong),
                    MslExpression::binary("*", linear, stride, ulong), ulong),
                byte_pointer);
            output.statements.push_back(
                MslStatement::variable(byte_pointer, "cm_shared_spill_slice", slice));
            const auto layout = shared_spill_layout(module, function.name);
            for (const std::string& global : required_shared->second) {
                const auto offset = layout.find(global);
                if (offset == layout.end()) {
                    return LowerToMslResult{
                        .error = "shared spill variant has no layout for '" + global + "'",
                    };
                }
                output.statements.push_back(MslStatement::variable(
                    byte_pointer, shared_parameter_name(global),
                    MslExpression::binary(
                        "+", MslExpression::identifier("cm_shared_spill_slice", byte_pointer),
                        MslExpression::literal(std::to_string(offset->second) + "ul", ulong),
                        byte_pointer)));
            }
            output.parameters.push_back({
                .type = byte_pointer,
                .name = kSharedSpillParameterName,
                .attributes = {MslAttribute{.name = "buffer", .index = kSharedSpillBindingIndex}},
            });
        } else if (required_shared != shared_usage.end()) {
            std::string first_dynamic_shared;
            for (const std::string& global : required_shared->second) {
                const std::string name = shared_parameter_name(global);
                if (function.is_kernel) {
                    const auto declaration = std::find_if(
                        module.global_threadgroups.begin(),
                        module.global_threadgroups.end(),
                        [&](const ir::GlobalThreadgroup& candidate) {
                            return candidate.name == global;
                        });
                    if (declaration == module.global_threadgroups.end()) {
                        return LowerToMslResult{
                            .error = "missing threadgroup declaration for '" +
                                     global + "'",
                        };
                    }
                    if (declaration->is_dynamic) {
                        // CUDA starts every extern __shared__ array at the same
                        // address, so further ones are names for the first.
                        if (!first_dynamic_shared.empty()) {
                            const MslType bytes = MslType::pointer(
                                MslType::uint(8), MslAddressSpace::kThreadgroup);
                            output.statements.push_back(MslStatement::variable(
                                bytes, name,
                                MslExpression::identifier(first_dynamic_shared, bytes)));
                            continue;
                        }
                        first_dynamic_shared = name;
                        output.parameters.push_back({
                            .type = MslType::pointer(MslType::uint(8),
                                                     MslAddressSpace::kThreadgroup),
                            .name = name,
                            .attributes = {MslAttribute{
                                .name = "threadgroup",
                                .index = 0,
                            }},
                        });
                    } else {
                        if (declaration->byte_size == 0) {
                            return LowerToMslResult{
                                .error = "static threadgroup declaration for '" +
                                         global + "' has zero size",
                            };
                        }
                        output.statements.push_back(
                            MslStatement::threadgroup_byte_array(name,
                                                                 declaration->byte_size, declaration->alignment));
                    }
                } else {
                    output.parameters.push_back({
                        .type = MslType::pointer(MslType::uint(8), shared_space()),
                        .name = name,
                    });
                }
            }
        }

        if (needs_wide_atomic_lock_bank) {
            const MslType atomic_uint = {
                .kind = MslTypeKind::kStruct,
                .struct_name = "atomic_uint",
            };
            std::vector<MslAttribute> attributes;
            if (function.is_kernel) {
                attributes.push_back(MslAttribute{.name = "buffer", .index = 29});
            }
            output.parameters.push_back({
                .type = MslType::pointer(atomic_uint, MslAddressSpace::kDevice),
                .name = "cm_atomic_lock_bank",
                .attributes = std::move(attributes),
            });
        }

        if (needs_device_clock) {
            std::vector<MslAttribute> attributes;
            if (function.is_kernel) {
                attributes.push_back(MslAttribute{.name = "buffer", .index = 28});
            }
            output.parameters.push_back({
                .type = MslType::pointer(atomic_uint_type(),
                                         MslAddressSpace::kDevice),
                .name = "cm_device_clock_counter",
                .attributes = std::move(attributes),
            });
        }

        if (needs_grid_barrier) {
            std::vector<MslAttribute> attributes;
            if (function.is_kernel) {
                attributes.push_back(MslAttribute{.name = "buffer", .index = 27});
            }
            output.parameters.push_back({
                .type = MslType::pointer(atomic_uint_type(),
                                         MslAddressSpace::kDevice),
                .name = "cm_grid_barrier",
                .attributes = std::move(attributes),
            });
        }

        if (needs_cta_any) {
            if (function.is_kernel)
                output.statements.push_back(MslStatement::threadgroup_byte_array("cm_cta_scratch", 4, 4));
            else output.parameters.push_back({
                .type=MslType::pointer(MslType::uint(8), MslAddressSpace::kThreadgroup), .name="cm_cta_scratch"});
        }

        if (block_assertion) {
            for (char axis : module.attributes.at("required_power_of_two_block_axes")) {
                if (axis != 'x' && axis != 'y' && axis != 'z') {
                    fail(nullptr, "invalid block assertion axis"); return result;
                }
                const MslExpr dimension = MslExpression::member(
                    MslExpression::identifier("cm_threads_per_threadgroup", MslType::vector(MslType::uint(), 3)),
                    std::string(1, axis), MslType::uint());
                const MslExpr invalid = MslExpression::binary("!=",
                    MslExpression::binary("&", dimension,
                        MslExpression::binary("-", dimension, MslExpression::literal("1u", MslType::uint()), MslType::uint()),
                        MslType::uint()), MslExpression::literal("0u", MslType::uint()), MslType::boolean());
                output.statements.push_back(MslStatement::if_statement(invalid, {
                    MslStatement::expression(MslExpression::call("atomic_fetch_or_explicit", {
                        MslExpression::identifier(abi::kTrapStatusName, MslType::pointer(atomic_uint_type(), MslAddressSpace::kDevice)),
                        MslExpression::literal(std::to_string(abi::kTrapStatusLaunchFailure | abi::kTrapStatusAssert) + "u", MslType::uint()),
                        MslExpression::identifier("memory_order_relaxed", MslType::uint())}, MslType::uint())),
                    MslStatement::return_statement()}));
            }
        }
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::BlockArgument& argument : block.arguments) {
                declare_block_argument(argument, &output.statements);
            }
        }
        predeclared_ssa_storage = true;
        // A parameter load can dominate a use in a block that appears earlier
        // in PTX source order. Dispatcher cases are emitted in that source
        // order, so bind immutable kernel arguments before lowering any case.
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (operation.opcode == ir::OpCode::kParameter &&
                    !bind_parameter(operation)) {
                    return result;
                }
            }
        }
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (operation.opcode == ir::OpCode::kParameter) continue;
                if (operation.opcode == ir::OpCode::kAlloca) {
                    if (operation.results.size() != 1 ||
                        operation.result_types.size() != 1 ||
                        !operation.result_types.front().is_pointer() ||
                        operation.result_types.front().pointee() == nullptr) {
                        return LowerToMslResult{
                            .error = "malformed thread-local allocation",
                        };
                    }
                    const ir::ValueId value = operation.results.front();
                    const auto alignment = operation.attributes.contains("alignment")
                        ? std::stoull(operation.attributes.at("alignment")) : 0;
                    if (const auto byte_size = operation.attributes.find("byte_size");
                        byte_size != operation.attributes.end()) {
                        const std::string storage_name = value_name(value) + "_storage";
                        output.statements.push_back(MslStatement::private_byte_array(
                            storage_name, std::stoull(byte_size->second), std::max<std::uint64_t>(1, alignment)));
                        values[value] = MslExpression::identifier(
                            storage_name, lower_result_type(operation));
                        continue;
                    }
                    const MslType storage_type =
                        lower_type(*operation.result_types.front().pointee());
                    const std::string storage_name = value_name(value) + "_storage";
                    output.statements.push_back(MslStatement::variable(
                        storage_type, storage_name, std::nullopt, false, alignment));
                    values[value] = MslExpression::unary(
                        "&", MslExpression::identifier(storage_name, storage_type),
                        lower_result_type(operation));
                    continue;
                }
                for (std::size_t i = 0; i < operation.results.size(); ++i) {
                    const ir::ValueId value = operation.results[i];
                    const MslType type = lower_result_type(operation, i);
                    const std::string name = value_name(value);
                    values[value] = MslExpression::identifier(name, type);
                    output.statements.push_back(MslStatement::variable(
                        type, name, std::nullopt, false));
                }
            }
        }

        const bool unstructured = !reports_traps && !force_cfg_dispatcher &&
                                  requires_cfg_dispatcher();
        if (unstructured && barrier_in_call_graph) {
            // Dispatcher lanes advance independently, so lanes that leave a
            // loop early would reach a barrier while their peers are still
            // iterating, and Metal releases the barrier without them.
            fail(nullptr, "CFG dispatcher cannot carry barriers: " + dispatcher_reason);
            return result;
        }
        if (reports_traps || force_cfg_dispatcher || unstructured) {
            if (!emit_cfg_dispatcher(&output.statements)) return result;
        } else if (!emit_from(0, &output.statements)) {
            return result;
        }

        auto builtin_attributes = [&](std::string name) {
            std::vector<MslAttribute> attributes;
            if (function.is_kernel) {
                attributes.push_back(MslAttribute{.name = std::move(name)});
            }
            return attributes;
        };

        if (needs_thread_position) {
            output.parameters.push_back({
                .type = MslType::vector(MslType::uint(), 3),
                .name = "cm_thread_position",
                .attributes = builtin_attributes("thread_position_in_threadgroup"),
            });
        }
        if (needs_threadgroup_position) {
            output.parameters.push_back({
                .type = MslType::vector(MslType::uint(), 3),
                .name = "cm_threadgroup_position",
                .attributes = builtin_attributes("threadgroup_position_in_grid"),
            });
        }
        if (needs_threads_per_threadgroup) {
            output.parameters.push_back({
                .type = MslType::vector(MslType::uint(), 3),
                .name = "cm_threads_per_threadgroup",
                .attributes = builtin_attributes("threads_per_threadgroup"),
            });
        }
        if (needs_threadgroups_per_grid) {
            output.parameters.push_back({
                .type = MslType::vector(MslType::uint(), 3),
                .name = "cm_threadgroups_per_grid",
                .attributes = builtin_attributes("threadgroups_per_grid"),
            });
        }
        if (needs_lane_id) {
            output.parameters.push_back({
                .type = MslType::uint(),
                .name = "cm_lane_id",
                .attributes = builtin_attributes("thread_index_in_simdgroup"),
            });
        }
        if (trap_guarded || block_assertion) {
            std::vector<MslAttribute> attributes;
            if (function.is_kernel) {
                attributes.push_back(MslAttribute{
                    .name = "buffer",
                    .index = abi::kTrapStatusBindingIndex,
                });
            }
            output.parameters.push_back({
                .type = MslType::pointer(atomic_uint_type(),
                                         MslAddressSpace::kDevice),
                .name = abi::kTrapStatusName,
                .attributes = std::move(attributes),
            });
        }

        result.ast.functions.push_back(std::move(output));
        const MslPrintResult printed = print_msl(result.ast);
        if (!printed.ok) {
            std::ostringstream error;
            error << "typed MSL printer rejected the module";
            for (const std::string& item : printed.errors) error << "\n" << item;
            result.error = error.str();
            return result;
        }
        result.source = printed.source;
        result.ok = true;
        return result;
    }
};

}  // namespace

// Drop device functions that no kernel can reach. Clang emits every
// external-linkage function in the translation unit whether or not a kernel
// calls it -- NVIDIA Warp generates an `add(const S&, const S&)` and an
// `adj_atomic_add` per struct "for compiling adjoints", and a third of a
// generated module can be dead -- and a dead helper's pointer parameters have
// no call sites to give them an address space. Nothing downstream needs them:
// CuMetal links no device code across metallibs, so the only functions a
// metallib must contain are its kernels and their call closure. Modules with
// no kernel at all (library translation units) are left untouched.
void prune_functions_unreachable_from_kernels(ir::Module* module) {
    std::unordered_map<std::string, std::size_t> indices;
    std::vector<std::size_t> worklist;
    for (std::size_t i = 0; i < module->functions.size(); ++i) {
        indices[module->functions[i].name] = i;
        if (module->functions[i].is_kernel) worklist.push_back(i);
    }
    if (worklist.empty()) return;
    std::vector<bool> reachable(module->functions.size(), false);
    while (!worklist.empty()) {
        const std::size_t index = worklist.back();
        worklist.pop_back();
        if (reachable[index]) continue;
        reachable[index] = true;
        for (const ir::BasicBlock& block : module->functions[index].blocks) {
            for (const ir::Operation& operation : block.operations) {
                std::vector<std::string_view> names;
                if (operation.opcode == ir::OpCode::kCall) {
                    const auto callee = operation.attributes.find("callee");
                    if (callee != operation.attributes.end())
                        names.push_back(callee->second);
                } else if (operation.opcode == ir::OpCode::kIndirectCall) {
                    if (const auto callees = operation.attributes.find("callees");
                        callees != operation.attributes.end()) {
                        std::string_view list = callees->second;
                        while (!list.empty()) {
                            const std::size_t comma = list.find(',');
                            const std::size_t end =
                                comma == std::string_view::npos ? list.size() : comma;
                            if (end > 0) names.push_back(list.substr(0, end));
                            if (comma == std::string_view::npos) break;
                            list.remove_prefix(comma + 1);
                        }
                    }
                }
                for (const std::string_view name : names) {
                    const auto found = indices.find(std::string(name));
                    if (found != indices.end() && !reachable[found->second]) {
                        worklist.push_back(found->second);
                    }
                }
            }
        }
    }
    std::vector<ir::Function> kept;
    kept.reserve(module->functions.size());
    for (std::size_t i = 0; i < module->functions.size(); ++i) {
        if (reachable[i]) kept.push_back(std::move(module->functions[i]));
    }
    module->functions = std::move(kept);
}

// Remove only pure, unobserved pointer truncations. A single conservative use
// scan includes guards, terminators and successor arguments; it deliberately
// does not infer that chains or unreachable blocks are unobservable.
static void remove_unused_pointer_truncations(ir::Function& function) {
    std::unordered_set<ir::ValueId> used;
    for (const auto& block : function.blocks) {
        for (const auto& operation : block.operations) {
            for (const auto& operand : operation.operands) {
                if (operand.kind == ir::OperandKind::kValue) used.insert(operand.value);
            }
            for (const auto& successor : operation.successors) {
                used.insert(successor.arguments.begin(), successor.arguments.end());
            }
        }
    }
    for (auto& block : function.blocks) {
        std::erase_if(block.operations, [&](const ir::Operation& operation) {
            return operation.opcode == ir::OpCode::kConvert &&
                   operation.results.size() == 1 && operation.result_types.size() == 1 &&
                   operation.operands.size() == 1 && operation.operands[0].type.is_pointer() &&
                   operation.result_types[0].kind == ir::TypeKind::kInteger &&
                   operation.result_types[0].bit_width < 64 &&
                   !used.contains(operation.results[0]);
        });
    }
}

// Loads and stores through a raw 64-bit integer read it as a device address
// (see raw_address_space). An integer can only be something else if a private
// pointer turned into one: stored as data or converted. Where any function
// lets one escape, such an integer may name a thread's stack, so refuse every
// raw address rather than read device memory at a private offset.
std::optional<std::string> raw_address_refusal(const ir::Module& module) {
    const auto is_private = [](const ir::Operand& operand) {
        return operand.type.is_pointer() && operand.type.address_space == ir::AddressSpace::kPrivate;
    };
    const ir::Operation* raw = nullptr;
    const ir::Function* raw_function = nullptr;
    const ir::Operation* escape = nullptr;
    // A private pointer stored into private memory stays in a cell the typed
    // pointer proofs track, and comes back as a typed private pointer. It can
    // only resurface as a raw integer through a 64-bit private load whose
    // result is an integer; without one, such stores are not escapes.
    const ir::Operation* private_cell_store = nullptr;
    const ir::Operation* shared_store = nullptr;
    bool integer_private_reload = false;
    for (const ir::Function& function : module.functions) {
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                const bool memory = operation.opcode == ir::OpCode::kLoad ||
                                    operation.opcode == ir::OpCode::kStore ||
                                    operation.attributes.contains("scoped_access");
                if (memory && !operation.operands.empty() &&
                    operation.operands.front().type.kind == ir::TypeKind::kInteger && raw == nullptr) {
                    raw = &operation;
                    raw_function = &function;
                }
                if (operation.opcode == ir::OpCode::kLoad && !operation.operands.empty() &&
                    is_private(operation.operands.front()) && !operation.result_types.empty() &&
                    operation.result_types.front().kind == ir::TypeKind::kInteger &&
                    operation.result_types.front().bit_width == 64)
                    integer_private_reload = true;
                if (operation.opcode == ir::OpCode::kStore && shared_store == nullptr &&
                    !is_private(operation.operands.front()) &&
                    std::any_of(operation.operands.begin() + 1, operation.operands.end(),
                                [](const ir::Operand& operand) {
                                    return operand.type.is_pointer() &&
                                           operand.type.address_space ==
                                               ir::AddressSpace::kThreadgroup;
                                }))
                    shared_store = &operation;
                if (operation.opcode == ir::OpCode::kStore && escape == nullptr &&
                    std::any_of(operation.operands.begin() + 1, operation.operands.end(), is_private)) {
                    if (is_private(operation.operands.front())) {
                        if (private_cell_store == nullptr) private_cell_store = &operation;
                    } else {
                        escape = &operation;
                    }
                }
                if (operation.opcode == ir::OpCode::kConvert && escape == nullptr &&
                    !operation.operands.empty() && is_private(operation.operands.front()) &&
                    !operation.result_types.empty() && !operation.result_types.front().is_pointer())
                    escape = &operation;
            }
        }
    }
    if (escape == nullptr && integer_private_reload) escape = private_cell_store;
    // A shared-memory pointer kept in shared or device memory comes back as an
    // integer too. One kept in private memory is typed or refused on import.
    if (raw != nullptr && escape == nullptr && shared_store != nullptr)
        return raw->location.str() + ": raw integer address in '" + raw_function->name +
               "' may name shared memory: a shared-memory pointer is stored at " +
               shared_store->location.str();
    if (raw == nullptr || escape == nullptr) return std::nullopt;
    return raw->location.str() + ": raw integer address in '" + raw_function->name +
           "' may name private memory: a private pointer becomes an integer at " +
           escape->location.str();
}

// Butterfly warp-reduction pattern: five shfl_xor steps (widths 16,8,4,2,1)
// each combined into an accumulator with the same commutative operator is
// exactly a full-warp reduction, and Metal has a single instruction for it.
// Rewrite the final combine into kReduction and erase the dead chain. The
// match is deliberately strict -- full-warp shuffle controls, single-use
// intermediates, 32-bit scalar values -- so anything unusual keeps the
// per-step shuffle lowering.
bool parse_immediate_i64(const ir::Operand& operand, std::int64_t* out) {
    if (operand.kind != ir::OperandKind::kImmediate) return false;
    try {
        std::size_t consumed = 0;
        const long long value = std::stoll(operand.text, &consumed, 0);
        if (consumed != operand.text.size()) return false;
        *out = static_cast<std::int64_t>(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool is_full_warp_mask(const ir::Operand& operand) {
    std::int64_t value = 0;
    if (!parse_immediate_i64(operand, &value)) return false;
    return value == -1 || static_cast<std::uint64_t>(value) == 0xffffffffull;
}

std::string reduction_kind_for_combine(const ir::Operation& operation,
                                       bool* signed_out) {
    *signed_out = operation.attributes.contains("signed") &&
                  operation.attributes.at("signed") == "true";
    switch (operation.opcode) {
        case ir::OpCode::kAdd: return "add";
        case ir::OpCode::kBitAnd: return "and";
        case ir::OpCode::kBitOr: return "or";
        case ir::OpCode::kBitXor: return "xor";
        case ir::OpCode::kCall:
            if (operation.attributes.contains("builtin") &&
                operation.attributes.at("builtin") == "true" &&
                operation.attributes.contains("callee")) {
                const std::string& callee = operation.attributes.at("callee");
                if (callee == "min" || callee == "fmin") return "min";
                if (callee == "max" || callee == "fmax") return "max";
            }
            return {};
        default: return {};
    }
}

void fold_butterfly_reductions(ir::Function& function) {
    for (ir::BasicBlock& block : function.blocks) {
        std::vector<ir::Operation>& ops = block.operations;
        // Use counts and defining-op indices, rebuilt after each rewrite.
        bool changed = true;
        while (changed) {
            changed = false;
            std::unordered_map<ir::ValueId, std::size_t> uses;
            std::unordered_map<ir::ValueId, std::size_t> definer;
            for (std::size_t i = 0; i < ops.size(); ++i) {
                for (const ir::ValueId result : ops[i].results) definer[result] = i;
                for (const ir::Operand& operand : ops[i].operands) {
                    if (operand.kind == ir::OperandKind::kValue) uses[operand.value]++;
                }
                for (const ir::Successor& successor : ops[i].successors) {
                    for (const ir::ValueId arg : successor.arguments) uses[arg]++;
                }
            }
            std::function<std::optional<std::int64_t>(const ir::Operand&, int)>
                fold_constant = [&](const ir::Operand& operand,
                                    int depth) -> std::optional<std::int64_t> {
                std::int64_t immediate = 0;
                if (parse_immediate_i64(operand, &immediate)) return immediate;
                if (operand.kind != ir::OperandKind::kValue || depth <= 0) {
                    return std::nullopt;
                }
                const auto found = definer.find(operand.value);
                if (found == definer.end()) return std::nullopt;
                const ir::Operation& definition = ops[found->second];
                if (definition.opcode == ir::OpCode::kConstant &&
                    !definition.operands.empty()) {
                    return fold_constant(definition.operands[0], depth - 1);
                }
                if (definition.opcode == ir::OpCode::kConvert &&
                    definition.operands.size() == 1) {
                    return fold_constant(definition.operands[0], depth - 1);
                }
                if (definition.opcode == ir::OpCode::kNegate &&
                    definition.operands.size() == 1) {
                    const auto inner = fold_constant(definition.operands[0], depth - 1);
                    if (inner) return -*inner;
                    return std::nullopt;
                }
                if (definition.operands.size() != 2) return std::nullopt;
                const auto lhs = fold_constant(definition.operands[0], depth - 1);
                const auto rhs = fold_constant(definition.operands[1], depth - 1);
                if (!lhs || !rhs) return std::nullopt;
                switch (definition.opcode) {
                    case ir::OpCode::kAdd: return *lhs + *rhs;
                    case ir::OpCode::kSub: return *lhs - *rhs;
                    case ir::OpCode::kMul: return *lhs * *rhs;
                    case ir::OpCode::kBitAnd: return *lhs & *rhs;
                    case ir::OpCode::kBitOr: return *lhs | *rhs;
                    case ir::OpCode::kBitXor: return *lhs ^ *rhs;
                    case ir::OpCode::kShiftLeft: return *lhs << *rhs;
                    case ir::OpCode::kShiftRight:
                        return static_cast<std::int64_t>(
                            static_cast<std::uint64_t>(*lhs) >> *rhs);
                    default: return std::nullopt;
                }
            };
            auto shuffle_width = [&](const ir::Operation& shuffle,
                                     std::int64_t* width_out) -> bool {
                // Returns the xor butterfly width if this shuffle exchanges
                // lane pairs across the full 32-lane warp, in either the
                // PTX .bfly form (kind=xor, immediate delta) or the
                // header __shfl_xor_sync form (kind=index, lane^width).
                if (shuffle.operands.size() < 3 ||
                    shuffle.operands[0].kind != ir::OperandKind::kValue) {
                    return false;
                }
                const std::string& shuffle_kind = shuffle.attributes.at("kind");
                const auto clamp = fold_constant(shuffle.operands[2], 8);
                if (!clamp || (*clamp & 31) != 31 || ((*clamp >> 8) & 31) != 0) {
                    return false;
                }
                if (shuffle.operands.size() >= 4) {
                    const auto mask = fold_constant(shuffle.operands[3], 8);
                    if (mask && *mask != -1 &&
                        static_cast<std::uint64_t>(*mask) != 0xffffffffull) {
                        return false;
                    }
                    if (!mask &&
                        shuffle.operands[3].kind == ir::OperandKind::kImmediate) {
                        return false;
                    }
                }
                if (shuffle_kind == "xor") {
                    const auto delta = fold_constant(shuffle.operands[1], 8);
                    if (!delta) return false;
                    *width_out = *delta;
                    return true;
                }
                if (shuffle_kind == "index") {
                    if (shuffle.operands[1].kind != ir::OperandKind::kValue) {
                        return false;
                    }
                    const auto found = definer.find(shuffle.operands[1].value);
                    if (found == definer.end()) return false;
                    const ir::Operation& delta_op = ops[found->second];
                    if (delta_op.opcode != ir::OpCode::kBitXor ||
                        delta_op.operands.size() != 2) {
                        return false;
                    }
                    for (int side = 0; side < 2; ++side) {
                        const ir::Operand& lane_operand = delta_op.operands[side];
                        const ir::Operand& width_operand =
                            delta_op.operands[1 - side];
                        if (lane_operand.kind != ir::OperandKind::kValue) continue;
                        const auto lane_def = definer.find(lane_operand.value);
                        if (lane_def == definer.end() ||
                            ops[lane_def->second].opcode != ir::OpCode::kLaneId) {
                            continue;
                        }
                        const auto width = fold_constant(width_operand, 8);
                        if (!width) return false;
                        *width_out = *width;
                        return true;
                    }
                    return false;
                }
                return false;
            };
            auto unwrap = [&](ir::ValueId value) {
                // Follow single-use bit-container converts emitted around
                // shuffles (float values shuffled as .b32).
                while (true) {
                    const auto found = definer.find(value);
                    if (found == definer.end()) return value;
                    const ir::Operation& definition = ops[found->second];
                    if (definition.opcode != ir::OpCode::kConvert ||
                        definition.operands.size() != 1 ||
                        definition.operands[0].kind != ir::OperandKind::kValue ||
                        uses[value] != 1) {
                        return value;
                    }
                    value = definition.operands[0].value;
                }
            };
            for (std::size_t start = 0; start < ops.size() && !changed; ++start) {
                const ir::Operation& first = ops[start];
                if (first.opcode != ir::OpCode::kShuffle || first.results.size() != 1 ||
                    !first.attributes.contains("kind") ||
                    (first.attributes.at("kind") != "xor" &&
                     first.attributes.at("kind") != "index") ||
                    first.operands.size() < 3 ||
                    first.operands[0].kind != ir::OperandKind::kValue) {
                    continue;
                }
                const ir::Type value_type = first.result_types.empty()
                                                ? ir::Type{}
                                                : first.result_types[0];
                if (!value_type.is_scalar() || value_type.bit_width != 32 ||
                    (value_type.kind != ir::TypeKind::kInteger &&
                     value_type.kind != ir::TypeKind::kFloat)) {
                    continue;
                }
                // Chain state: accumulator value feeding the next shuffle.
                ir::ValueId accumulator = first.operands[0].value;
                ir::Operand original_value = first.operands[0];
                // If the shuffled value is a bit-container convert of the
                // real accumulator, reduce the real value instead so the
                // reduction operand type matches the result type.
                if (const auto found = definer.find(original_value.value);
                    found != definer.end() &&
                    ops[found->second].opcode == ir::OpCode::kConvert &&
                    ops[found->second].operands.size() == 1) {
                    original_value = ops[found->second].operands[0];
                }
                std::vector<std::size_t> chain_ops;
                std::string kind;
                bool signed_flag = false;
                bool ok = true;
                std::size_t shuffle_index = start;
                for (const std::int64_t width : {16, 8, 4, 2, 1}) {
                    const ir::Operation& shuffle = ops[shuffle_index];
                    std::int64_t delta = 0;
                    if (shuffle.opcode != ir::OpCode::kShuffle ||
                        shuffle.results.size() != 1 ||
                        !shuffle.attributes.contains("kind") ||
                        shuffle.operands.size() < 3 ||
                        shuffle.operands[0].kind != ir::OperandKind::kValue ||
                        unwrap(shuffle.operands[0].value) != unwrap(accumulator) ||
                        !shuffle_width(shuffle, &delta) || delta != width) {
                        ok = false;
                        break;
                    }
                    // Find the unique combine consuming this shuffle result,
                    // possibly through one bit-container convert (float
                    // values shuffled as .b32 are converted back first).
                    std::size_t combine_index = ops.size();
                    for (std::size_t i = shuffle_index + 1; i < ops.size(); ++i) {
                        bool consumes = false;
                        for (const ir::Operand& operand : ops[i].operands) {
                            if (operand.kind == ir::OperandKind::kValue &&
                                operand.value == shuffle.results[0]) {
                                consumes = true;
                                break;
                            }
                        }
                        if (!consumes) continue;
                        combine_index = i;
                        if (ops[i].opcode == ir::OpCode::kConvert &&
                            ops[i].results.size() == 1) {
                            combine_index = ops.size();
                            for (std::size_t j = i + 1; j < ops.size(); ++j) {
                                for (const ir::Operand& operand : ops[j].operands) {
                                    if (operand.kind == ir::OperandKind::kValue &&
                                        operand.value == ops[i].results[0]) {
                                        combine_index = j;
                                        break;
                                    }
                                }
                                if (combine_index != ops.size()) break;
                            }
                        }
                        break;
                    }
                    if (combine_index == ops.size() ||
                        uses[shuffle.results[0]] != 1) {
                        ok = false;
                        break;
                    }
                    const ir::Operation& combine = ops[combine_index];
                    bool combine_signed = false;
                    const std::string combine_kind =
                        reduction_kind_for_combine(combine, &combine_signed);
                    if (combine_kind.empty() || combine.results.size() != 1 ||
                        combine.operands.size() != 2 ||
                        combine.operands[0].kind != ir::OperandKind::kValue ||
                        combine.operands[1].kind != ir::OperandKind::kValue) {
                        ok = false;
                        break;
                    }
                    const ir::ValueId lhs = unwrap(combine.operands[0].value);
                    const ir::ValueId rhs = unwrap(combine.operands[1].value);
                    if (!((lhs == unwrap(accumulator) &&
                           rhs == unwrap(shuffle.results[0])) ||
                          (rhs == unwrap(accumulator) &&
                           lhs == unwrap(shuffle.results[0])))) {
                        ok = false;
                        break;
                    }
                    if (kind.empty()) {
                        kind = combine_kind;
                        signed_flag = combine_signed;
                    } else if (combine_kind != kind) {
                        ok = false;
                        break;
                    }
                    chain_ops.push_back(shuffle_index);
                    if (width == 1) {
                        // Final combine becomes the reduction itself.
                        ir::Operation& final_op = ops[combine_index];
                        const ir::ValueId result = final_op.results[0];
                        const ir::Type result_type = final_op.result_types.empty()
                                                         ? value_type
                                                         : final_op.result_types[0];
                        final_op.opcode = ir::OpCode::kReduction;
                        final_op.operands = {
                            original_value,
                            ir::Operand::immediate("4294967295",
                                                   ir::Type::integer(32))};
                        final_op.results = {result};
                        final_op.result_types = {result_type};
                        final_op.attributes.clear();
                        final_op.attributes["kind"] = kind;
                        if (signed_flag) final_op.attributes["signed"] = "true";
                        final_op.attributes["butterfly_fold"] = "true";
                    } else {
                        chain_ops.push_back(combine_index);
                        accumulator = combine.results[0];
                        // Next shuffle must be defined after this combine.
                        std::size_t next = ops.size();
                        for (std::size_t i = combine_index + 1; i < ops.size();
                             ++i) {
                            if (ops[i].opcode == ir::OpCode::kShuffle &&
                                ops[i].operands.size() >= 1 &&
                                ops[i].operands[0].kind ==
                                    ir::OperandKind::kValue &&
                                unwrap(ops[i].operands[0].value) ==
                                    unwrap(accumulator)) {
                                next = i;
                                break;
                            }
                        }
                        if (next == ops.size()) {
                            ok = false;
                            break;
                        }
                        shuffle_index = next;
                    }
                }
                if (!ok || kind.empty()) continue;
                // Erase the dead chain (shuffles + intermediate combines),
                // highest indices first. Converts left dead by the fold are
                // harmless declarations and stay.
                std::sort(chain_ops.begin(), chain_ops.end(),
                          std::greater<std::size_t>());
                for (const std::size_t index : chain_ops) {
                    ops.erase(ops.begin() + static_cast<std::ptrdiff_t>(index));
                }
                // Sweep bit-container converts left dead by the fold; they
                // would otherwise reference erased shuffle results.
                bool swept = true;
                while (swept) {
                    swept = false;
                    std::unordered_map<ir::ValueId, std::size_t> live_uses;
                    for (const ir::Operation& op : ops) {
                        for (const ir::Operand& operand : op.operands) {
                            if (operand.kind == ir::OperandKind::kValue) {
                                live_uses[operand.value]++;
                            }
                        }
                        for (const ir::Successor& successor : op.successors) {
                            for (const ir::ValueId arg : successor.arguments) {
                                live_uses[arg]++;
                            }
                        }
                    }
                    for (std::size_t i = 0; i < ops.size(); ++i) {
                        if (ops[i].opcode == ir::OpCode::kConvert &&
                            ops[i].results.size() == 1 &&
                            live_uses[ops[i].results[0]] == 0) {
                            ops.erase(ops.begin() +
                                      static_cast<std::ptrdiff_t>(i));
                            swept = true;
                            break;
                        }
                    }
                }
                changed = true;
            }
        }
    }
}

// Native 64-bit min/max: Metal (since 2.4, verified against the 32023
// stdlib headers) provides in-place atomic_min_explicit /
// atomic_max_explicit on device atomic_ulong, but no 64-bit fetch forms,
// exchange, or CAS. An unsigned 64-bit min/max whose old value is unused
// therefore maps to the native instruction; anything needing the old
// value (and every signed or non-min/max 64-bit atomic) keeps the
// lock-bank helper.
void mark_native_u64_minmax(ir::Function& function) {
    std::unordered_map<ir::ValueId, std::size_t> uses;
    for (const ir::BasicBlock& block : function.blocks) {
        for (const ir::Operation& operation : block.operations) {
            for (const ir::Operand& operand : operation.operands)
                if (operand.kind == ir::OperandKind::kValue) uses[operand.value]++;
            for (const ir::Successor& successor : operation.successors)
                for (const ir::ValueId argument : successor.arguments)
                    uses[argument]++;
        }
    }
    for (ir::BasicBlock& block : function.blocks) {
        for (ir::Operation& operation : block.operations) {
            if (operation.opcode != ir::OpCode::kAtomic ||
                operation.results.size() != 1 ||
                operation.result_types.size() != 1 ||
                operation.result_types.front().kind != ir::TypeKind::kInteger ||
                operation.result_types.front().bit_width != 64 ||
                operation.operands.size() != 2 ||
                operation.memory_ordering != ir::MemoryOrdering::kRelaxed ||
                (operation.memory_scope == ir::MemoryScope::kSystem &&
                 (!operation.attributes.contains("metal_uma_system_scope") ||
                  operation.attributes.at("metal_uma_system_scope") != "true")))
                continue;
            const auto atomic_op = operation.attributes.find("atomic_op");
            if (atomic_op == operation.attributes.end() ||
                (atomic_op->second != "min" && atomic_op->second != "max"))
                continue;
            if (operation.attributes.contains("signed") &&
                operation.attributes.at("signed") == "true")
                continue;
            if (!operation.operands.front().type.is_pointer() ||
                operation.operands.front().type.address_space !=
                    ir::AddressSpace::kDevice)
                continue;
            if (uses[operation.results.front()] != 0) continue;
            operation.attributes["native_u64_minmax"] = "true";
        }
    }
}

// Warp-aggregated atomics: an integer `add` atomic may be executed once
// per warp (simd_sum + leader atomic + prefix reconstruction) only when
// (a) its address is warp-uniform -- no lane-dependent value feeds it --
// and (b) it executes in warp-uniform control flow: no lane-dependent
// conditional branch dominates it, and no lane-dependent branch shares a
// loop cycle with it. Both are proved conservatively here; anything else
// keeps the per-lane atomic.
void mark_warp_aggregated_atomics(ir::Function& function) {
    const std::size_t count = function.blocks.size();
    if (count == 0 || count > 512) return;
    const bool has_atomics = std::any_of(
        function.blocks.begin(), function.blocks.end(), [](const ir::BasicBlock& block) {
            return std::any_of(block.operations.begin(), block.operations.end(),
                               [](const ir::Operation& operation) {
                                   return operation.opcode == ir::OpCode::kAtomic;
                               });
        });
    if (!has_atomics) return;
    std::unordered_map<ir::BlockId, std::size_t> index_of;
    for (std::size_t i = 0; i < count; ++i) index_of[function.blocks[i].id] = i;
    std::vector<std::vector<std::size_t>> successors(count), predecessors(count);
    for (std::size_t i = 0; i < count; ++i) {
        for (const ir::Operation& operation : function.blocks[i].operations) {
            for (const ir::Successor& successor : operation.successors) {
                const auto found = index_of.find(successor.block);
                if (found == index_of.end()) continue;
                successors[i].push_back(found->second);
                predecessors[found->second].push_back(i);
            }
        }
    }

    // Lane dependence, propagated to a fixpoint (block arguments can carry
    // lane-dependent values around loops).
    std::unordered_set<ir::ValueId> lane_dependent;
    auto operand_lane_dependent = [&](const ir::Operand& operand) {
        return operand.kind == ir::OperandKind::kValue &&
               lane_dependent.contains(operand.value);
    };
    for (bool changed = true; changed;) {
        changed = false;
        auto mark = [&](ir::ValueId value, bool dependent) {
            if (dependent && value != ir::kInvalidValue &&
                lane_dependent.insert(value).second)
                changed = true;
        };
        for (std::size_t i = 0; i < count; ++i) {
            const ir::BasicBlock& block = function.blocks[i];
            // Incoming successor arguments feed this block's arguments.
            std::vector<bool> argument_dependent(block.arguments.size(), false);
            for (const std::size_t pred : predecessors[i]) {
                for (const ir::Operation& operation : function.blocks[pred].operations) {
                    for (const ir::Successor& successor : operation.successors) {
                        if (successor.block != block.id) continue;
                        for (std::size_t a = 0; a < successor.arguments.size() &&
                                            a < argument_dependent.size(); ++a)
                            argument_dependent[a] =
                                argument_dependent[a] ||
                                lane_dependent.contains(successor.arguments[a]);
                    }
                }
            }
            for (std::size_t a = 0; a < block.arguments.size(); ++a)
                mark(block.arguments[a].value, argument_dependent[a]);
            for (const ir::Operation& operation : block.operations) {
                bool dependent = false;
                switch (operation.opcode) {
                    case ir::OpCode::kLaneId:
                    case ir::OpCode::kThreadId:
                    case ir::OpCode::kMetalLaneId:
                    case ir::OpCode::kMetalThreadPosition:
                    case ir::OpCode::kShuffle:
                    case ir::OpCode::kMetalShuffle:
                    case ir::OpCode::kCall:
                    case ir::OpCode::kMetalBufferArgument:
                        dependent = true;
                        break;
                    case ir::OpCode::kReduction:
                    case ir::OpCode::kBallot:
                    case ir::OpCode::kVote:
                    case ir::OpCode::kMetalReduction:
                    case ir::OpCode::kMetalBallot:
                    case ir::OpCode::kMetalVote:
                        dependent = false; // Uniform across the warp.
                        break;
                    default:
                        dependent = std::any_of(operation.operands.begin(),
                                                operation.operands.end(),
                                                operand_lane_dependent);
                        break;
                }
                if (operation.opcode == ir::OpCode::kAtomic ||
                    operation.opcode == ir::OpCode::kMetalAtomic)
                    dependent = true; // Old values are per-thread.
                for (const ir::ValueId result : operation.results)
                    mark(result, dependent);
            }
        }
    }

    // Iterative dominators (entry is block 0). Every other block has to start
    // from the full set: from a smaller one the iteration can cycle forever, or
    // settle on sets that miss a real dominator and hide a divergent branch.
    const std::size_t words = (count + 63) / 64;
    std::vector<std::vector<std::uint64_t>> dominators(
        count, std::vector<std::uint64_t>(words, ~0ull));
    dominators[0].assign(words, 0);
    dominators[0][0] = 1ull;
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t i = 1; i < count; ++i) {
            std::vector<std::uint64_t> next(words, ~0ull);
            bool has_predecessor = false;
            for (const std::size_t pred : predecessors[i]) {
                has_predecessor = true;
                for (std::size_t w = 0; w < words; ++w) next[w] &= dominators[pred][w];
            }
            if (!has_predecessor) next.assign(words, 0);
            next[i / 64] |= 1ull << (i % 64);
            if (next != dominators[i]) {
                dominators[i] = std::move(next);
                changed = true;
            }
        }
    }
    auto dominates = [&](std::size_t a, std::size_t b) {
        return (dominators[b][a / 64] >> (a % 64)) & 1ull;
    };

    // Reachability, for loop-cycle membership.
    std::vector<std::vector<std::uint64_t>> reachable(
        count, std::vector<std::uint64_t>(words, 0));
    for (std::size_t i = 0; i < count; ++i) {
        std::vector<std::size_t> stack = successors[i];
        while (!stack.empty()) {
            const std::size_t node = stack.back();
            stack.pop_back();
            if ((reachable[i][node / 64] >> (node % 64)) & 1ull) continue;
            reachable[i][node / 64] |= 1ull << (node % 64);
            for (const std::size_t next : successors[node]) stack.push_back(next);
        }
    }

    std::vector<bool> divergent_branch(count, false);
    for (std::size_t i = 0; i < count; ++i) {
        if (function.blocks[i].operations.empty()) continue;
        const ir::Operation& terminator = function.blocks[i].operations.back();
        divergent_branch[i] =
            terminator.opcode == ir::OpCode::kCondBranch &&
            !terminator.operands.empty() &&
            operand_lane_dependent(terminator.operands.front());
    }

    for (std::size_t i = 0; i < count; ++i) {
        bool uniform_block = true;
        for (std::size_t x = 0; x < count && uniform_block; ++x)
            if (divergent_branch[x] && x != i && dominates(x, i))
                uniform_block = false;
        const bool in_cycle = (reachable[i][i / 64] >> (i % 64)) & 1ull;
        if (in_cycle) {
            for (std::size_t y = 0; y < count && uniform_block; ++y) {
                const bool same_cycle =
                    ((reachable[i][y / 64] >> (y % 64)) & 1ull) &&
                    ((reachable[y][i / 64] >> (i % 64)) & 1ull);
                if (same_cycle && divergent_branch[y]) uniform_block = false;
            }
        }
        if (!uniform_block) continue;
        for (ir::Operation& operation : function.blocks[i].operations) {
            if (operation.opcode != ir::OpCode::kAtomic) continue;
            const auto atomic_op = operation.attributes.find("atomic_op");
            if (atomic_op == operation.attributes.end() ||
                (atomic_op->second != "add" && atomic_op->second != "min" &&
                 atomic_op->second != "max"))
                continue;
            if (operation.results.size() != 1 || operation.result_types.size() != 1 ||
                operation.result_types.front().kind != ir::TypeKind::kInteger ||
                operation.result_types.front().bit_width != 32 ||
                operation.operands.size() != 2 ||
                operation.memory_ordering != ir::MemoryOrdering::kRelaxed ||
                operation.memory_scope == ir::MemoryScope::kSystem)
                continue;
            if (operand_lane_dependent(operation.operands.front())) continue;
            operation.attributes["warp_aggregated"] = "true";
            if (atomic_op->second != "add") {
                operation.attributes["warp_aggregated_op"] = atomic_op->second;
            }
        }
    }
}

MetalLegalizeResult legalize_for_metal(const ir::Module& module) {
    MetalLegalizeResult result;
    const ir::VerifyResult input_verification = ir::verify(module);
    if (!input_verification.ok) {
        result.error = "cannot legalize invalid CuMetal GPU IR";
        return result;
    }
    result.module = module;
    prune_functions_unreachable_from_kernels(&result.module);
    const AddressSpaceResolution address_spaces =
        resolve_generic_address_spaces(&result.module);
    if (!address_spaces.ok) {
        result.error = "cannot legalize CUDA generic pointers: " +
                       address_spaces.error;
        return result;
    }
    result.module.stage = ir::IrStage::kMetalLegalized;
    if (const auto error = raw_address_refusal(result.module)) {
        result.error = *error;
        return result;
    }
    for (ir::Function& function : result.module.functions) {
        fold_butterfly_reductions(function);
    }
    for (ir::Function& function : result.module.functions) {
        mark_warp_aggregated_atomics(function);
    }
    for (ir::Function& function : result.module.functions) {
        mark_native_u64_minmax(function);
    }
    for (ir::Function& function : result.module.functions) {
        detail::scalarize_private_arrays(function);
    }
    detail::optimize_threadgroup_memory(result.module);
    for (ir::Function& function : result.module.functions) {
        detail::mark_foldable_dividends(function);
        detail::mark_narrow_bit_counts(function);
    }

    for (ir::Function& function : result.module.functions) {
        remove_unused_pointer_truncations(function);
        for (ir::BasicBlock& block : function.blocks) {
            for (ir::Operation& operation : block.operations) {
                switch (operation.opcode) {
                    case ir::OpCode::kAddressSpaceTest: {
                        const auto space = operation.operands.front().type.address_space;
                        if (space == ir::AddressSpace::kNone) {
                            result.error = operation.location.str() + ": address-space predicate requires proven pointer provenance";
                            return result;
                        }
                        const auto& query = operation.attributes.at("address_space");
                        const bool matches = (query == "global" && space == ir::AddressSpace::kDevice) ||
                            (query == "shared" && space == ir::AddressSpace::kThreadgroup) ||
                            (query == "const" && space == ir::AddressSpace::kConstant) ||
                            (query == "local" && space == ir::AddressSpace::kPrivate);
                        operation.opcode = ir::OpCode::kConstant;
                        operation.operands = {ir::Operand::immediate(matches ? "true" : "false", ir::Type::predicate())};
                        break;
                    }
                    case ir::OpCode::kThreadId:
                        operation.opcode = ir::OpCode::kMetalThreadPosition;
                        break;
                    case ir::OpCode::kThreadgroupId:
                        operation.opcode = ir::OpCode::kMetalThreadgroupPosition;
                        break;
                    case ir::OpCode::kThreadgroupSize:
                        operation.opcode = ir::OpCode::kMetalThreadsPerThreadgroup;
                        break;
                    case ir::OpCode::kGridSize:
                        operation.opcode = ir::OpCode::kMetalThreadgroupsPerGrid;
                        break;
                    case ir::OpCode::kLaneId:
                        operation.opcode = ir::OpCode::kMetalLaneId;
                        break;
                    case ir::OpCode::kBarrier:
                        if (operation.memory_scope != ir::MemoryScope::kThreadgroup &&
                            operation.memory_scope != ir::MemoryScope::kSimdgroup) {
                            result.error = operation.location.str() +
                                           ": barrier scope cannot be represented by Metal";
                            return result;
                        }
                        operation.opcode = ir::OpCode::kMetalBarrier;
                        break;
                    case ir::OpCode::kFence:
                        if (operation.memory_scope == ir::MemoryScope::kSystem &&
                            (!operation.attributes.contains("metal_uma_system_scope") ||
                             operation.attributes.at("metal_uma_system_scope") != "true")) {
                            result.error = operation.location.str() +
                                           ": system-scope fences are unsupported";
                            return result;
                        }
                        if (operation.memory_ordering ==
                                ir::MemoryOrdering::kSequentiallyConsistent &&
                            (!operation.attributes.contains("cuda_membar") ||
                             operation.attributes.at("cuda_membar") != "true")) {
                            result.error = operation.location.str() +
                                           ": sequentially-consistent fences are unsupported";
                            return result;
                        }
                        operation.opcode = ir::OpCode::kMetalFence;
                        break;
                    case ir::OpCode::kAtomic:
                        if (operation.memory_scope == ir::MemoryScope::kSystem &&
                            operation.attributes.contains("llvm_intrinsic") &&
                            operation.attributes.at("llvm_intrinsic").starts_with("llvm.nvvm.atomic.") &&
                            (operation.operands.empty() ||
                             operation.operands.front().type.address_space != ir::AddressSpace::kDevice)) {
                            result.error = operation.location.str() +
                                           ": NVVM system atomics require device storage";
                            return result;
                        }
                        if ((operation.memory_scope == ir::MemoryScope::kSystem &&
                             (!operation.attributes.contains("metal_uma_system_scope") ||
                              operation.attributes.at("metal_uma_system_scope") != "true")) ||
                            operation.memory_ordering ==
                                ir::MemoryOrdering::kSequentiallyConsistent) {
                            result.error = operation.location.str() +
                                           ": atomic scope/ordering has no faithful Metal mapping";
                            return result;
                        }
                        operation.opcode = ir::OpCode::kMetalAtomic;
                        break;
                    case ir::OpCode::kShuffle:
                        operation.opcode = ir::OpCode::kMetalShuffle;
                        break;
                    case ir::OpCode::kBallot:
                        operation.opcode = ir::OpCode::kMetalBallot;
                        break;
                    case ir::OpCode::kVote:
                        operation.opcode = ir::OpCode::kMetalVote;
                        break;
                    case ir::OpCode::kReduction:
                        operation.opcode = ir::OpCode::kMetalReduction;
                        break;
                    default:
                        break;
                }
            }
        }
    }

    const ir::VerifyResult output_verification = ir::verify(result.module);
    if (!output_verification.ok) {
        std::ostringstream error;
        error << "Metal legalization produced invalid IR";
        for (const ir::Diagnostic& diagnostic : output_verification.diagnostics) {
            error << "\n" << diagnostic.location.str() << ": " << diagnostic.message;
        }
        result.error = error.str();
        return result;
    }
    result.ok = true;
    return result;
}

StructurizeResult check_structurizable(const ir::Function& function) {
    StructurizeResult result;
    for (const ir::BasicBlock& block : function.blocks) {
        const ir::Operation& terminator = block.operations.back();
        if (terminator.opcode == ir::OpCode::kBranch) {
            if (terminator.successors.size() != 1) {
                result.error = "block '" + block.name + "' has malformed branch";
                return result;
            }
        } else if (terminator.opcode == ir::OpCode::kCondBranch) {
            if (terminator.successors.size() != 2) {
                result.error = "block '" + block.name + "' has malformed conditional branch";
                return result;
            }
        } else if (terminator.opcode != ir::OpCode::kReturn &&
                   terminator.opcode != ir::OpCode::kTrap) {
            result.error = "block '" + block.name + "' has unsupported terminator";
            return result;
        }
    }
    result.ok = true;
    return result;
}

namespace {

// Functions reachable from `root` through direct and token calls, `root` included.
std::unordered_set<std::string> reachable_functions(const ir::Module& module,
                                                    const std::string& root) {
    std::unordered_map<std::string, const ir::Function*> by_name;
    for (const ir::Function& function : module.functions) by_name.emplace(function.name, &function);
    std::unordered_set<std::string> seen;
    std::vector<std::string> pending{root};
    while (!pending.empty()) {
        const std::string name = std::move(pending.back());
        pending.pop_back();
        const auto found = by_name.find(name);
        if (found == by_name.end() || !seen.insert(name).second) continue;
        for (const ir::BasicBlock& block : found->second->blocks) {
            for (const ir::Operation& operation : block.operations) {
                if (const auto callee = operation.attributes.find("callee");
                    callee != operation.attributes.end()) {
                    pending.push_back(callee->second);
                }
                if (const auto callees = operation.attributes.find("callees");
                    callees != operation.attributes.end()) {
                    std::size_t begin = 0;
                    while (begin <= callees->second.size()) {
                        const std::size_t comma = callees->second.find(',', begin);
                        const std::size_t end =
                            comma == std::string::npos ? callees->second.size() : comma;
                        if (end > begin) pending.push_back(callees->second.substr(begin, end - begin));
                        if (comma == std::string::npos) break;
                        begin = comma + 1;
                    }
                }
            }
        }
    }
    return seen;
}

// A kernel whose call graph cannot carry the trap status keeps compiling with
// its device asserts dropped, exactly as before asserts were reported. Each
// kernel is checked on its own so one printf kernel does not silence the
// asserts of the others; a helper shared with such a kernel loses its asserts
// for every caller. Returns nothing when there is no assert to drop, so the
// original refusal stands.
std::optional<ir::Module> drop_unreportable_asserts(const ir::Module& module) {
    const auto calls_assert = [](const ir::Operation& operation) {
        return operation.opcode == ir::OpCode::kCall &&
               operation.attributes.contains("callee") &&
               operation.attributes.at("callee") == kDeviceAssertTrapHelper;
    };
    std::unordered_set<std::string> strip;
    std::vector<std::string> caveats;
    for (const ir::Function& kernel : module.functions) {
        if (!kernel.is_kernel) continue;
        const std::unordered_set<std::string> reachable =
            reachable_functions(module, kernel.name);
        if (!reachable.contains(std::string(kDeviceAssertTrapHelper))) continue;
        ir::Module alone = module;
        std::erase_if(alone.functions, [&](const ir::Function& function) {
            return !reachable.contains(function.name);
        });
        TrapCallGraph graph;
        std::string error;
        bool binding_conflict = kernel.arguments.size() > abi::kTrapStatusBindingIndex;
        if (kernel.kernel_abi.has_value()) {
            for (const ir::ArgumentDescriptor& argument : kernel.kernel_abi->arguments) {
                for (const std::uint32_t index : argument.binding_indices) {
                    binding_conflict |= index == abi::kTrapStatusBindingIndex;
                }
            }
        }
        if (binding_conflict) {
            error = "a launch argument occupies the trap status binding";
        } else if (analyze_trap_call_graph(alone, &graph, &error)) {
            continue;
        }
        strip.insert(reachable.begin(), reachable.end());
        caveats.push_back("device assert in kernel '" + kernel.name +
                          "' is not reported (" + error + ")");
    }
    if (strip.empty()) return std::nullopt;
    ir::Module result = module;
    bool still_called = false;
    for (ir::Function& function : result.functions) {
        for (ir::BasicBlock& block : function.blocks) {
            if (strip.contains(function.name)) {
                std::erase_if(block.operations, calls_assert);
            } else {
                still_called |= std::any_of(block.operations.begin(), block.operations.end(),
                                            calls_assert);
            }
        }
    }
    if (!still_called) {
        std::erase_if(result.functions, [](const ir::Function& function) {
            return function.name == kDeviceAssertTrapHelper;
        });
    }
    result.semantic_caveats.insert(result.semantic_caveats.end(), caveats.begin(), caveats.end());
    return result;
}

}  // namespace

LowerToMslResult lower_to_msl(const ir::Module& metal_module) {
    LowerToMslResult result;
    if (metal_module.stage != ir::IrStage::kMetalLegalized) {
        result.error = "MSL lowering requires Metal-legalized CuMetal IR";
        return result;
    }
    if (metal_module.functions.empty()) {
        result.error = "MSL lowering requires at least one function";
        return result;
    }
    // Device asserts are reported through the trap status, which some kernels
    // cannot carry (printf, grid sync, indirect or undefined device calls on
    // the asserting path, or a launch argument at the status binding). Such a
    // kernel still compiles, as it did before asserts were reported: its
    // assert calls are dropped and the generated source says so.
    if (std::optional<ir::Module> without_asserts = drop_unreportable_asserts(metal_module)) {
        return lower_to_msl(*without_asserts);
    }
    if (!metal_module.attributes.contains(kSharedSpillDoneAttribute)) {
        return lower_to_msl(add_shared_spill_variants(metal_module));
    }
    TrapCallGraph trap_graph;
    if (!analyze_trap_call_graph(metal_module, &trap_graph, &result.error)) {
        return result;
    }
    const auto provenance = metal_module.attributes.find("provenance");
    if (provenance != metal_module.attributes.end()) {
        result.ast.comments.push_back("cumetal-provenance: " + provenance->second);
    }
    switch (metal_module.semantic_quality) {
        case ir::SemanticQuality::kExact:
            result.ast.comments.push_back("cumetal-semantic-quality: exact");
            break;
        case ir::SemanticQuality::kToleranceBounded:
            result.ast.comments.push_back("cumetal-semantic-quality: tolerance_bounded");
            break;
        case ir::SemanticQuality::kSemanticEmulation:
            result.ast.comments.push_back("cumetal-semantic-quality: semantic_emulation");
            break;
        case ir::SemanticQuality::kPerformanceDegraded:
            result.ast.comments.push_back("cumetal-semantic-quality: performance_degraded");
            break;
        case ir::SemanticQuality::kCpuFallback:
            result.ast.comments.push_back("cumetal-semantic-quality: cpu_fallback");
            break;
        case ir::SemanticQuality::kUnsupported:
            result.ast.comments.push_back("cumetal-semantic-quality: unsupported");
            break;
    }
    for (const std::string& caveat : metal_module.semantic_caveats) {
        result.ast.comments.push_back("cumetal-semantic-caveat: " + caveat);
    }
    for (const ir::Function& function : metal_module.functions) {
        if (!function.is_kernel || !function.kernel_abi.has_value() ||
            function.kernel_abi->estimated_register_pressure == 0)
            continue;
        // Above roughly 104 registers/thread Apple GPUs lose occupancy
        // quickly; without a declared bound the shader compiler must also
        // assume a 1024-thread threadgroup. Surface both facts only in
        // that case: an always-on comment would perturb source searches
        // for kernel names.
        if (function.kernel_abi->estimated_register_pressure > 104 &&
            function.kernel_abi->max_threads_per_threadgroup == 0) {
            result.ast.comments.push_back(
                "cumetal-register-pressure-warning: " + function.name +
                " estimated_register_pressure=" +
                std::to_string(
                    function.kernel_abi->estimated_register_pressure) +
                " with no declared launch bound; consider __launch_bounds__");
        }
    }
    for (const ir::ExternalSymbol& symbol : metal_module.external_symbols) {
        result.ast.comments.push_back(
            "cumetal-native-symbol: " +
            std::string(symbol.constant ? "constant "
                                        : symbol.module_private ? "private-global "
                                                                : "global ") +
            symbol.name +
            " " + std::to_string(symbol.byte_size) + " " +
            std::to_string(symbol.alignment) + " " +
            std::to_string(symbol.constant_offset));
        if (!symbol.initializer.empty()) {
            static constexpr char kHex[] = "0123456789abcdef";
            std::string initializer =
                "cumetal-native-symbol-initializer: " + symbol.name + " ";
            initializer.reserve(initializer.size() + symbol.initializer.size() * 2);
            for (const std::uint8_t byte : symbol.initializer) {
                initializer.push_back(kHex[byte >> 4]);
                initializer.push_back(kHex[byte & 0x0f]);
            }
            result.ast.comments.push_back(std::move(initializer));
        }
    }
    result.ast.structs = collect_msl_structs(metal_module);
    for (const ir::GlobalConstant& global : metal_module.global_constants) {
        result.ast.global_byte_arrays.push_back({
            .name = global.name,
            .bytes = global.bytes,
            .alignment = global.alignment,
        });
    }
    bool needs_device_cas = false;
    bool needs_threadgroup_cas = false;
    bool needs_fp64_support = false;
    bool needs_threadgroup_float_add = false;
    bool needs_warp_aggregated_device = false;
    bool needs_warp_aggregated_threadgroup = false;
    std::set<ir::OpCode> uncontracted_f32_ops;
    std::set<std::string> bit_op_helpers;
    std::map<std::string, MslFunction> guarded_divisions;
    std::set<std::string> guarded_bit_counts;
    std::unordered_set<std::string> warp_aggregated_minmax_helpers;
    std::unordered_set<std::string> wide_atomic_helpers;
    std::vector<MslFunction> wide_atomic_helper_functions;
    for (const ir::Function& function : metal_module.functions) {
        for (const ir::BasicBlock& block : function.blocks) {
            for (const ir::Operation& operation : block.operations) {
                needs_fp64_support |= operation.attributes.contains("fp64_mode");
                if (operation.opcode == ir::OpCode::kCall && operation.attributes.contains("callee")) {
                    const std::string& callee_name = operation.attributes.at("callee");
                    if (callee_name == "__cumetal_prmt_b32" ||
                        callee_name == "__cumetal_bfi_b32" ||
                        callee_name == "__cumetal_bfi_b64" ||
                        callee_name == "__cumetal_shf_l_wrap_b32" ||
                        callee_name == "__cumetal_shf_r_wrap_b32" ||
                        callee_name == "__cumetal_shf_l_clamp_b32" ||
                        callee_name == "__cumetal_shf_r_clamp_b32") {
                        bit_op_helpers.insert(callee_name);
                    }
                }
                if (is_uncontracted_f32_op(operation)) uncontracted_f32_ops.insert(operation.opcode);
                if (has_guarded_bit_count(operation))
                    guarded_bit_counts.insert(operation.attributes.at("callee"));
                if (has_guarded_dividend(operation))
                    guarded_divisions.try_emplace(guarded_division_name(operation),
                                                  make_guarded_division_helper(operation));
                const bool f64_add = is_lock_backed_f64_add(operation);
                needs_fp64_support |= f64_add;
                if (f64_add || (operation.opcode == ir::OpCode::kMetalAtomic &&
                    operation.result_types.size() == 1 &&
                    operation.result_types.front().kind == ir::TypeKind::kInteger &&
                    operation.result_types.front().bit_width == 64 &&
                    operation.attributes.contains("atomic_op") &&
                    !operation.operands.empty())) {
                    const std::string atomic_op = f64_add
                        ? f64_atomic_operation(metal_module, operation)
                        : operation.attributes.at("atomic_op");
                    const bool is_signed =
                        operation.attributes.contains("signed") &&
                        operation.attributes.at("signed") == "true" &&
                        (atomic_op == "min" || atomic_op == "max");
                    std::vector<MslAddressSpace> spaces;
                    const MslAddressSpace space = lower_address_space(
                        operation.operands.front().type.address_space);
                    if (space == MslAddressSpace::kDevice ||
                        space == MslAddressSpace::kThreadgroup) {
                        spaces.push_back(space);
                    } else {
                        spaces = {MslAddressSpace::kDevice,
                                  MslAddressSpace::kThreadgroup};
                    }
                    for (const MslAddressSpace helper_space : spaces) {
                        const std::string helper_name = wide_atomic_helper_name(
                            atomic_op, is_signed, helper_space);
                        if (wide_atomic_helpers.insert(helper_name).second) {
                            wide_atomic_helper_functions.push_back(
                                make_wide_atomic_u64_helper(
                                    atomic_op, is_signed, helper_space));
                        }
                    }
                }
                if (operation.opcode == ir::OpCode::kMetalAtomic &&
                    operation.result_types.size() == 1 &&
                    operation.result_types.front().kind == ir::TypeKind::kFloat &&
                    operation.attributes.contains("atomic_op") &&
                    (operation.attributes.at("atomic_op") == "add" ||
                     operation.attributes.at("atomic_op") == "sub") &&
                    !operation.operands.empty() &&
                    lower_address_space(operation.operands.front().type.address_space) ==
                        MslAddressSpace::kThreadgroup) {
                    needs_threadgroup_float_add = true;
                }
                if (operation.opcode == ir::OpCode::kMetalAtomic &&
                    operation.attributes.contains("warp_aggregated") &&
                    !operation.operands.empty()) {
                    const MslAddressSpace space = lower_address_space(
                        operation.operands.front().type.address_space);
                    needs_warp_aggregated_device |=
                        space == MslAddressSpace::kDevice;
                    needs_warp_aggregated_threadgroup |=
                        space == MslAddressSpace::kThreadgroup;
                    if (operation.attributes.contains("warp_aggregated_op")) {
                        const std::string aggregated_op =
                            operation.attributes.at("warp_aggregated_op");
                        const bool aggregated_signed =
                            operation.attributes.contains("signed") &&
                            operation.attributes.at("signed") == "true";
                        warp_aggregated_minmax_helpers.insert(
                            warp_aggregated_minmax_helper_name(
                                aggregated_op, aggregated_signed, space));
                    }
                }
                if (operation.opcode != ir::OpCode::kMetalAtomic ||
                    !operation.attributes.contains("atomic_op") ||
                    operation.attributes.at("atomic_op") != "cas" ||
                    operation.result_types.size() != 1 ||
                    operation.result_types.front().bit_width != 32 ||
                    operation.operands.empty()) {
                    continue;
                }
                const ir::AddressSpace space = operation.operands.front().type.address_space;
                needs_threadgroup_cas |= space == ir::AddressSpace::kThreadgroup;
                needs_device_cas |= space == ir::AddressSpace::kDevice;
            }
        }
    }
    if (needs_device_cas) {
        result.ast.functions.push_back(
            make_atomic_cas_u32_helper(MslAddressSpace::kDevice));
    }
    if (needs_threadgroup_cas) {
        result.ast.functions.push_back(
            make_atomic_cas_u32_helper(MslAddressSpace::kThreadgroup));
    }
    if (needs_threadgroup_float_add) {
        result.ast.functions.push_back(make_threadgroup_float_add_helper());
    }
    if (needs_warp_aggregated_device) {
        result.ast.functions.push_back(
            make_warp_aggregated_atomic_add_helper(MslAddressSpace::kDevice));
    }
    if (needs_warp_aggregated_threadgroup) {
        result.ast.functions.push_back(
            make_warp_aggregated_atomic_add_helper(MslAddressSpace::kThreadgroup));
    }
    for (const std::string& helper_name : warp_aggregated_minmax_helpers) {
        const bool helper_signed = helper_name.size() >= 4 &&
            helper_name.compare(helper_name.size() - 4, 4, "_s32") == 0;
        const MslAddressSpace helper_space =
            helper_name.find("threadgroup") != std::string::npos
                ? MslAddressSpace::kThreadgroup
                : MslAddressSpace::kDevice;
        const std::string helper_op =
            helper_name.find("cm_atomic_min_") == 0 ? "min" : "max";
        result.ast.functions.push_back(make_warp_aggregated_atomic_minmax_helper(
            helper_op, helper_signed, helper_space));
    }
    result.ast.functions.insert(result.ast.functions.end(),
                                wide_atomic_helper_functions.begin(),
                                wide_atomic_helper_functions.end());
    const BuiltinUsageMap builtin_usage = analyze_builtin_usage(metal_module);
    const SharedUsageMap shared_usage = analyze_shared_usage(metal_module);
    const BarrierUsageMap barrier_usage = analyze_barrier_usage(metal_module);
    const WideAtomicUsageMap wide_atomic_usage =
        analyze_wide_atomic_usage(metal_module);
    const bool needs_device_clock = std::any_of(
        builtin_usage.begin(), builtin_usage.end(),
        [](const auto& item) { return item.second.device_clock; });
    const bool needs_grid_barrier = std::any_of(
        builtin_usage.begin(), builtin_usage.end(),
        [](const auto& item) { return item.second.grid_barrier; });
    if (std::any_of(builtin_usage.begin(), builtin_usage.end(),
            [](const auto& item) { return item.second.cta_any; })) {
        result.ast.functions.push_back(make_cta_reduction_helper(CtaReduction::kAny));
        result.ast.functions.push_back(make_cta_reduction_helper(CtaReduction::kAll));
        result.ast.functions.push_back(make_cta_reduction_helper(CtaReduction::kCount));
    }
    for (const ir::OpCode opcode : uncontracted_f32_ops)
        result.ast.functions.push_back(make_uncontracted_f32_helper(opcode));
    for (const std::string& builtin : guarded_bit_counts)
        for (MslFunction& helper : make_guarded_bit_count_helpers(builtin))
            result.ast.functions.push_back(std::move(helper));
    if (!guarded_divisions.empty()) {
        result.ast.functions.push_back(make_exact_division_helper(32));
        if (std::any_of(guarded_divisions.begin(), guarded_divisions.end(),
                        [](const auto& entry) { return entry.first.ends_with("64"); }))
            result.ast.functions.push_back(make_exact_division_helper(64));
    }
    for (auto& [name, helper] : guarded_divisions)
        result.ast.functions.push_back(std::move(helper));
    for (const std::string& helper : bit_op_helpers)
        result.ast.functions.push_back(make_bit_op_helper(helper));
    if (needs_device_clock) result.ast.functions.push_back(make_device_clock_helper());
    if (needs_grid_barrier) result.ast.functions.push_back(make_grid_sync_helper());
    const bool needs_device_heap = std::any_of(
        metal_module.functions.begin(), metal_module.functions.end(),
        [](const ir::Function& function) {
            return std::any_of(
                function.blocks.begin(), function.blocks.end(),
                [](const ir::BasicBlock& block) {
                    return std::any_of(
                        block.operations.begin(), block.operations.end(),
                        [](const ir::Operation& operation) {
                            return operation.opcode == ir::OpCode::kDeviceMalloc ||
                                   operation.opcode == ir::OpCode::kDeviceFree;
                        });
                });
        });
    if (needs_device_heap) {
        result.ast.functions.push_back(make_device_malloc_helper());
        result.ast.functions.push_back(make_device_free_helper());
    }
    const bool needs_device_launch_queue = std::any_of(
        metal_module.functions.begin(), metal_module.functions.end(),
        [](const ir::Function& function) {
            return std::any_of(
                function.blocks.begin(), function.blocks.end(),
                [](const ir::BasicBlock& block) {
                    return std::any_of(
                        block.operations.begin(), block.operations.end(),
                        [](const ir::Operation& operation) {
                            return operation.opcode == ir::OpCode::kDeviceParamBuffer ||
                                   operation.opcode == ir::OpCode::kDeviceLaunch ||
                                   operation.opcode == ir::OpCode::kDeviceMemcpyAsync;
                        });
                });
        });
    if (needs_device_launch_queue) {
        result.ast.functions.push_back(make_device_param_buffer_helper());
        result.ast.functions.push_back(make_device_launch_helper());
        result.ast.functions.push_back(make_device_memcpy_async_helper());
    }
    {
        std::unordered_set<std::string> dispatcher_names;
        const auto split_list = [](const std::string& text) {
            std::vector<std::string> items;
            std::size_t begin = 0;
            while (begin <= text.size()) {
                const std::size_t comma = text.find(',', begin);
                const std::size_t end =
                    comma == std::string::npos ? text.size() : comma;
                if (end > begin) items.push_back(text.substr(begin, end - begin));
                if (comma == std::string::npos) break;
                begin = comma + 1;
            }
            return items;
        };
        for (const ir::Function& function : metal_module.functions) {
            for (const ir::BasicBlock& block : function.blocks) {
                for (const ir::Operation& operation : block.operations) {
                    if (operation.opcode != ir::OpCode::kIndirectCall) continue;
                    const auto callees = operation.attributes.find("callees");
                    const auto tokens = operation.attributes.find("callee_tokens");
                    if (callees == operation.attributes.end() ||
                        tokens == operation.attributes.end() ||
                        operation.operands.empty())
                        continue;
                    const std::string name =
                        indirect_dispatcher_name(callees->second);
                    if (!dispatcher_names.insert(name).second) continue;
                    // Hidden arguments follow the prototype arguments in
                    // canonical heap/printf/queue group order.
                    std::vector<std::string> hidden_names;
                    if (const auto hidden = operation.attributes.find("hidden_args");
                        hidden != operation.attributes.end()) {
                        for (const std::string& group : split_list(hidden->second)) {
                            if (group == "heap") {
                                hidden_names.emplace_back("__cumetal_device_heap");
                            } else if (group == "printf") {
                                hidden_names.emplace_back("__cumetal_printf_buffer");
                                hidden_names.emplace_back("__cumetal_printf_capacity");
                            } else if (group == "queue") {
                                hidden_names.emplace_back("__cumetal_device_launch_queue");
                                hidden_names.emplace_back("__cumetal_device_launch_queue_capacity");
                            }
                        }
                    }
                    const std::size_t arity =
                        operation.operands.size() - 1 - hidden_names.size();
                    std::vector<MslType> argument_types;
                    for (std::size_t i = 1; i <= arity; ++i)
                        argument_types.push_back(lower_type(operation.operands[i].type));
                    std::vector<MslType> hidden_types;
                    for (std::size_t i = 0; i < hidden_names.size(); ++i)
                        hidden_types.push_back(
                            lower_type(operation.operands[1 + arity + i].type));
                    std::vector<std::vector<std::size_t>> candidate_hidden;
                    for (const std::string& callee_name : split_list(callees->second)) {
                        std::vector<std::size_t> indices;
                        const auto candidate = std::find_if(
                            metal_module.functions.begin(), metal_module.functions.end(),
                            [&](const ir::Function& f) { return f.name == callee_name; });
                        if (candidate != metal_module.functions.end()) {
                            for (const ir::FunctionArgument& argument : candidate->arguments) {
                                if (!argument.name.starts_with("__cumetal_")) continue;
                                const auto position = std::find(hidden_names.begin(),
                                                                hidden_names.end(),
                                                                argument.name);
                                if (position != hidden_names.end())
                                    indices.push_back(static_cast<std::size_t>(
                                        position - hidden_names.begin()));
                            }
                        }
                        candidate_hidden.push_back(std::move(indices));
                    }
                    const MslType return_type = operation.result_types.empty()
                                                    ? MslType::void_type()
                                                    : lower_type(operation.result_types.front());
                    result.ast.functions.push_back(make_indirect_dispatcher(
                        name, split_list(callees->second),
                        split_list(tokens->second), argument_types, hidden_types,
                        candidate_hidden, return_type));
                }
            }
        }
    }
    for (const ir::Function& function : metal_module.functions) {
        const StructurizeResult structurized = check_structurizable(function);
        if (!structurized.ok) {
            result.error = "cannot structurize function '" + function.name + "': " +
                           structurized.error;
            return result;
        }
        std::vector<std::optional<ir::AddressSpace>> specializations = {std::nullopt};
        std::uint8_t argument_space_mask = 0;
        if (!function.is_kernel) {
            for (const ir::FunctionArgument& argument : function.arguments) {
                const auto mixed =
                    function.mixed_pointer_address_spaces.find(argument.value);
                if (mixed != function.mixed_pointer_address_spaces.end()) {
                    argument_space_mask |= mixed->second;
                }
            }
        }
        if (argument_space_mask != 0) {
            specializations.clear();
            for (unsigned bit = 1;
                 bit <= static_cast<unsigned>(ir::AddressSpace::kPrivate); ++bit) {
                if ((argument_space_mask & (1u << bit)) != 0) {
                    specializations.push_back(static_cast<ir::AddressSpace>(bit));
                }
            }
        }
        std::vector<bool> trap_modes;
        if (function.is_kernel) {
            trap_modes.push_back(trap_graph.guarded.contains(function.name));
        } else {
            if (trap_graph.ordinary.contains(function.name)) trap_modes.push_back(false);
            if (trap_graph.guarded.contains(function.name)) trap_modes.push_back(true);
        }
        for (const bool trap_guarded : trap_modes) {
            for (const std::optional<ir::AddressSpace> specialization :
                 specializations) {
                AstLowerer lowerer(
                    metal_module, function, builtin_usage, shared_usage,
                    wide_atomic_usage, trap_graph.guarded, trap_guarded,
                    trap_graph.dispatch.contains(function.name), specialization,
                    barrier_usage.at(function.name));
                lowerer.trap_polls = trap_graph.polling.contains(function.name);
                LowerToMslResult function_result = lowerer.run();
                // The dispatcher expresses any control flow, so every way of
                // failing to recover structured loops falls back to it.
                static constexpr std::string_view kStructurizationErrors[] = {
                    "revisits block",         "no forward reconvergence",
                    "nested loop conditional", "loop structurization",
                    "general natural loop",   "malformed natural loop header",
                };
                const bool structurization_failure =
                    !function_result.ok &&
                    std::any_of(std::begin(kStructurizationErrors),
                                std::end(kStructurizationErrors), [&](std::string_view text) {
                                    return function_result.error.find(text) != std::string::npos;
                                });
                if (structurization_failure) {
                    const std::string structurization_error =
                        function_result.error;
                    if (barrier_usage.at(function.name)) {
                        function_result.error =
                            "cannot lower function '" + function.name +
                            "': structured CFG lowering failed for a "
                            "barrier-containing call graph: " +
                            structurization_error;
                        return function_result;
                    }
                    AstLowerer dispatcher_lowerer(
                        metal_module, function, builtin_usage, shared_usage,
                        wide_atomic_usage, trap_graph.guarded, trap_guarded,
                        true, specialization, barrier_usage.at(function.name));
                    dispatcher_lowerer.trap_polls = trap_graph.polling.contains(function.name);
                    function_result = dispatcher_lowerer.run();
                    if (!function_result.ok) {
                        function_result.error =
                            "structured CFG lowering failed: " +
                            structurization_error +
                            "; CFG dispatcher fallback failed" +
                            (function_result.error.empty()
                                 ? std::string{}
                                 : ": " + function_result.error);
                    }
                }
                if (!function_result.ok) {
                    function_result.error =
                        "cannot lower function '" + function.name + "': " +
                        function_result.error;
                    return function_result;
                }
                result.ast.functions.insert(
                    result.ast.functions.end(),
                    function_result.ast.functions.begin(),
                    function_result.ast.functions.end());
            }
        }
    }
    const MslPrintResult printed = print_msl(result.ast);
    if (!printed.ok) {
        result.error = "typed MSL printer rejected the legalized module";
        return result;
    }
    result.source = printed.source;
    if (needs_fp64_support) {
        static constexpr std::string_view kFp64Declarations = R"msl(
ulong cm_fp64_fast_add(ulong, ulong);
ulong cm_fp64_fast_sub(ulong, ulong);
ulong cm_fp64_fast_mul(ulong, ulong);
ulong cm_fp64_fast_div(ulong, ulong);
ulong cm_fp64_fast_sqrt(ulong);
ulong cm_fp64_fast_fma(ulong, ulong, ulong);
bool cm_fp64_fast_eq(ulong, ulong);
bool cm_fp64_fast_lt(ulong, ulong);
bool cm_fp64_fast_le(ulong, ulong);
ulong cm_fp64_fast_min(ulong, ulong);
ulong cm_fp64_fast_max(ulong, ulong);
ulong cm_fp64_fast_remainder(ulong, ulong);
ulong cm_fp64_fast_round_int(ulong, uint);
ulong cm_fp64_fast_f32_to_f64(uint);
ulong vf64_add_rne(ulong, ulong);
ulong vf64_sub_rne(ulong, ulong);
ulong vf64_mul_rne(ulong, ulong);
ulong vf64_div_rne(ulong, ulong);
ulong vf64_sqrt_rne(ulong);
ulong vf64_fma_rne(ulong, ulong, ulong);
ulong vf64_exp_rne(ulong);
ulong vf64_exp2_rne(ulong);
ulong vf64_expm1_rne(ulong);
ulong vf64_log_rne(ulong);
ulong vf64_log2_rne(ulong);
ulong vf64_log1p_rne(ulong);
ulong vf64_cbrt_rne(ulong);
ulong vf64_hypot_rne(ulong, ulong);
ulong vf64_pow_rne(ulong, ulong);
ulong vf64_atan_rne(ulong);
ulong vf64_atan2_rne(ulong, ulong);
ulong vf64_asin_rne(ulong);
ulong vf64_acos_rne(ulong);
ulong vf64_sin_rne(ulong);
ulong vf64_cos_rne(ulong);
ulong vf64_tan_rne(ulong);
ulong vf64_sinh_rne(ulong);
ulong vf64_cosh_rne(ulong);
ulong vf64_tanh_rne(ulong);
ulong vf64_asinh_rne(ulong);
ulong vf64_acosh_rne(ulong);
ulong vf64_atanh_rne(ulong);
ulong vf64_add_round(ulong, ulong, uint);
ulong vf64_sub_round(ulong, ulong, uint);
ulong vf64_mul_round(ulong, ulong, uint);
ulong vf64_div_round(ulong, ulong, uint);
ulong vf64_sqrt_round(ulong, uint);
ulong vf64_fma_round(ulong, ulong, ulong, uint);
ulong vf64_remainder(ulong, ulong);
ulong vf64_round_to_int(ulong, uint, bool);
bool vf64_eq(ulong, ulong);
bool vf64_lt(ulong, ulong);
bool vf64_le(ulong, ulong);
ulong vf64_min(ulong, ulong);
ulong vf64_max(ulong, ulong);
ulong vf64_wide_add(ulong, ulong);
ulong vf64_wide_sub(ulong, ulong);
ulong vf64_wide_mul(ulong, ulong);
ulong vf64_wide_div(ulong, ulong);
ulong vf64_wide_sqrt(ulong);
ulong vf64_wide_hypot(ulong, ulong);
ulong vf64_wide_fma(ulong, ulong, ulong);
uint vf64_f64_to_f32(ulong, uint);
ulong vf64_f32_to_f64(uint);
ulong vf64_ui32_to_f64(uint, uint);
ulong vf64_ui64_to_f64(ulong, uint);
ulong vf64_i32_to_f64(int, uint);
ulong vf64_i64_to_f64(long, uint);
uint vf64_f64_to_ui32(ulong, uint, bool);
ulong vf64_f64_to_ui64(ulong, uint, bool);
int vf64_f64_to_i32(ulong, uint, bool);
long vf64_f64_to_i64(ulong, uint, bool);
)msl";
        const std::string anchor = "using namespace metal;\n";
        const std::size_t insertion = result.source.find(anchor);
        if (insertion == std::string::npos) {
            result.error = "typed MSL FP64 support declaration anchor is missing";
            return result;
        }
        result.source.insert(insertion + anchor.size(), kFp64Declarations);
    }
    if (result.source.find("cm_scoped_") != std::string::npos) {
        // Same lock slot as the 64-bit atomics, so a scoped access and an
        // atom.cas on one word serialize together. The device-scope fences
        // publish the payload before the lock is released and observe the
        // last holder's writes after it is taken.
        static constexpr std::string_view kScopedAccessHelpers = R"msl(
#define CM_SCOPED_LOCK(p) (&lock_bank[uint(reinterpret_cast<ulong>(p) >> 3u) * 2654435769u >> 22u])
#define CM_SCOPED_FENCE() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
static ulong cm_scoped_load_u64(coherent(device) device ulong* payload, device atomic_uint* lock_bank) {
    ulong result = 0ul;
    bool done = false;
    while (!done) {
        if (atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 1u, memory_order_relaxed) == 0u) {
            CM_SCOPED_FENCE();
            result = *payload;
            CM_SCOPED_FENCE();
            atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 0u, memory_order_relaxed);
            done = true;
        }
    }
    return result;
}
static void cm_scoped_store_u64(coherent(device) device ulong* payload, ulong value, device atomic_uint* lock_bank) {
    bool done = false;
    while (!done) {
        if (atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 1u, memory_order_relaxed) == 0u) {
            CM_SCOPED_FENCE();
            *payload = value;
            CM_SCOPED_FENCE();
            atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 0u, memory_order_relaxed);
            done = true;
        }
    }
}
static ulong2 cm_scoped_load_u128(coherent(device) device ulong2* payload, device atomic_uint* lock_bank) {
    ulong2 result = ulong2(0ul);
    bool done = false;
    while (!done) {
        if (atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 1u, memory_order_relaxed) == 0u) {
            CM_SCOPED_FENCE();
            result = *payload;
            CM_SCOPED_FENCE();
            atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 0u, memory_order_relaxed);
            done = true;
        }
    }
    return result;
}
static void cm_scoped_store_u128(coherent(device) device ulong2* payload, ulong2 value, device atomic_uint* lock_bank) {
    bool done = false;
    while (!done) {
        if (atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 1u, memory_order_relaxed) == 0u) {
            CM_SCOPED_FENCE();
            *payload = value;
            CM_SCOPED_FENCE();
            atomic_exchange_explicit(CM_SCOPED_LOCK(payload), 0u, memory_order_relaxed);
            done = true;
        }
    }
}
#undef CM_SCOPED_FENCE
#undef CM_SCOPED_LOCK
)msl";
        const std::string anchor = "using namespace metal;\n";
        const std::size_t insertion = result.source.find(anchor);
        if (insertion == std::string::npos) {
            result.error = "typed MSL scoped access helper anchor is missing";
            return result;
        }
        result.source.insert(insertion + anchor.size(), kScopedAccessHelpers);
    }
    if (result.source.find("cm_libdevice_") != std::string::npos) {
        static constexpr std::string_view kLibdeviceDeclarations = R"msl(
extern "C" float cm_libdevice_rne(float);
extern "C" float cm_libdevice_round(float);
extern "C" float cm_libdevice_erfcx(float);
extern "C" float cm_libdevice_normcdf(float);
extern "C" float cm_libdevice_normcdfinv(float);
extern "C" float cm_libdevice_erfinv(float);
extern "C" float cm_libdevice_erfcinv(float);
extern "C" float cm_libdevice_tgamma(float);
extern "C" float cm_libdevice_lgamma(float);
extern "C" float cm_libdevice_logb(float);
extern "C" long cm_libdevice_llrint(float);
extern "C" long cm_libdevice_llround(float);
extern "C" float cm_libdevice_norm3d(float, float, float);
extern "C" float cm_libdevice_norm4d(float, float, float, float);
extern "C" float cm_libdevice_rhypot(float, float);
extern "C" float cm_libdevice_rnorm3d(float, float, float);
extern "C" float cm_libdevice_rnorm4d(float, float, float, float);
extern "C" float cm_libdevice_sinpi(float);
extern "C" float cm_libdevice_cospi(float);
extern "C" int cm_libdevice_ilogb(float);
)msl";
        const std::string anchor = "using namespace metal;\n";
        const std::size_t insertion = result.source.find(anchor);
        if (insertion == std::string::npos) {
            result.error = "typed MSL libdevice declaration anchor is missing";
            return result;
        }
        result.source.insert(insertion + anchor.size(), kLibdeviceDeclarations);
    }
    result.ok = true;
    return result;
}

PtxToMslResult compile_ptx_to_msl(std::string_view ptx, const PtxToMslOptions& options) {
    common::CompileTrace total_trace("ptx_to_msl_total", ptx.size());
    PtxToMslResult result;
    ir::PtxImportOptions import_options;
    import_options.strict = options.strict;
    import_options.entry_name = options.entry_name;
    import_options.source_name = options.source_name;
    import_options.fp64_mode = options.fp64_mode;
    // import_ptx opens its own "ptx_import" span, and covers callers that do
    // not come through here; wrapping it again only emitted a duplicate nested
    // span with the same name and byte count.
    ir::PtxImportResult imported = ir::import_ptx(ptx, import_options);
    result.warnings = imported.warnings;
    result.printf_formats = imported.printf_formats;
    result.uses_device_heap = imported.uses_device_heap;
    result.uses_device_launch_queue = imported.uses_device_launch_queue;
    if (!imported.ok) {
        result.error = imported.error;
        return result;
    }
    result.gpu_ir = imported.module;
    result.gpu_ir.attributes["provenance"] = "generic_ptx_lowering";
    MetalLegalizeResult legalized = [&] {
        common::CompilePhase trace("metal_legalization");
        return legalize_for_metal(result.gpu_ir);
    }();
    result.warnings.insert(result.warnings.end(), legalized.warnings.begin(), legalized.warnings.end());
    if (!legalized.ok) {
        result.error = legalized.error;
        return result;
    }
    result.metal_ir = legalized.module;
    LowerToMslResult lowered = [&] {
        common::CompilePhase trace("msl_generation");
        return lower_to_msl(result.metal_ir);
    }();
    result.warnings.insert(result.warnings.end(), lowered.warnings.begin(), lowered.warnings.end());
    if (!lowered.ok) {
        result.error = lowered.error;
        return result;
    }
    result.ast = std::move(lowered.ast);
    result.source = std::move(lowered.source);
    if (result.uses_device_heap) {
        result.source.insert(0, "// cumetal-uses-device-heap: 1\n");
    }
    if (result.uses_device_launch_queue) {
        result.source.insert(0, "// cumetal-uses-device-launch-queue: 1\n");
    }
    for (auto format = result.printf_formats.rbegin();
         format != result.printf_formats.rend(); ++format) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string metadata = "// cumetal-printf-format-hex: ";
        metadata.reserve(metadata.size() + format->size() * 2 + 1);
        for (const unsigned char byte : *format) {
            metadata.push_back(kHex[byte >> 4]);
            metadata.push_back(kHex[byte & 0x0f]);
        }
        metadata.push_back('\n');
        result.source.insert(0, metadata);
    }
    result.ok = true;
    return result;
}

NvvmToMslResult compile_nvvm_to_msl(std::string_view llvm_ir,
                                     std::string_view source_name,
                                     std::string_view entry_name,
                                     std::string_view fp64_mode) {
    NvvmToMslResult result;
    ir::NvvmImportOptions options;
    options.source_name = std::string(source_name);
    options.entry_name = std::string(entry_name);
    options.fp64_mode = std::string(fp64_mode);
    ir::NvvmImportResult imported = [&] {
        common::CompilePhase trace("nvvm_import", llvm_ir.size());
        return ir::import_nvvm_llvm_ir(llvm_ir, options);
    }();
    result.warnings = imported.warnings;
    result.printf_formats = imported.printf_formats;
    result.uses_device_heap = imported.uses_device_heap;
    result.uses_device_launch_queue = imported.uses_device_launch_queue;
    if (!imported.ok) {
        result.error = imported.error;
        return result;
    }
    result.gpu_ir = imported.module;
    result.gpu_ir.attributes["provenance"] = "generic_nvvm_lowering";
    MetalLegalizeResult legalized = [&] {
        common::CompilePhase trace("metal_legalization");
        return legalize_for_metal(result.gpu_ir);
    }();
    result.warnings.insert(result.warnings.end(), legalized.warnings.begin(), legalized.warnings.end());
    if (!legalized.ok) {
        result.error = legalized.error;
        return result;
    }
    result.metal_ir = legalized.module;
    LowerToMslResult lowered = [&] {
        common::CompilePhase trace("msl_generation");
        return lower_to_msl(result.metal_ir);
    }();
    result.warnings.insert(result.warnings.end(), lowered.warnings.begin(), lowered.warnings.end());
    if (!lowered.ok) {
        result.error = lowered.error;
        return result;
    }
    result.ast = std::move(lowered.ast);
    result.source = std::move(lowered.source);
    if (result.uses_device_heap) {
        result.source.insert(0, "// cumetal-uses-device-heap: 1\n");
    }
    if (result.uses_device_launch_queue) {
        result.source.insert(0, "// cumetal-uses-device-launch-queue: 1\n");
    }
    for (auto format = result.printf_formats.rbegin();
         format != result.printf_formats.rend(); ++format) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string metadata = "// cumetal-printf-format-hex: ";
        metadata.reserve(metadata.size() + format->size() * 2 + 1);
        for (const unsigned char byte : *format) {
            metadata.push_back(kHex[byte >> 4]);
            metadata.push_back(kHex[byte & 0x0f]);
        }
        metadata.push_back('\n');
        result.source.insert(0, metadata);
    }
    result.ok = true;
    return result;
}

}  // namespace cumetal::metal
