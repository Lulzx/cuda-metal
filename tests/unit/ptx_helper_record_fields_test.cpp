#include "cumetal/metal/lower_to_msl.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ir = cumetal::ir;
namespace metal = cumetal::metal;

bool expect(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

std::string fixture(const std::string& kind, const std::string& mode = {}) {
    const bool shifted = mode == "offset-copy";
    const bool scratch_loop = mode == "helper-loop-scratch";
    const bool commuted = mode == "helper-commuted-scratch" || mode == "helper-commuted-alias";
    const bool scratch_write = mode == "helper-dynamic-scratch" || mode == "helper-commuted-scratch" || scratch_loop;
    const bool intervening_scratch = mode == "intervening-scratch-loop";
    const bool record_write = mode == "helper-unknown-alias" || mode == "helper-commuted-alias";
    const std::string offset = shifted ? "24" : "0";
    std::string source = R"ptx(.version 7.1
.target sm_80
.address_size 64
.const .align 8 .b8 bytes[8] = {97,0,1,127,128,254,255,19};
)ptx";
    if (intervening_scratch) source += R"ptx(.func scratch_only(.param .u64 seed) {
 .local .align 16 .b8 scratch[32];
 .reg .b64 %base, %cursor, %seed;
 .reg .b32 %iteration;
 .reg .pred %more;
 ld.param.u64 %seed, [seed];
 and.b64 %seed, %seed, 7;
 mov.u64 %base, scratch;
 add.u64 %cursor, %base, %seed;
 mov.u32 %iteration, 0;
LOOP:
 st.local.u8 [%cursor], 0;
 add.u64 %cursor, %cursor, 1;
 add.u32 %iteration, %iteration, 1;
 setp.lt.u32 %more, %iteration, 2;
 @%more bra LOOP;
 ret;
}
)ptx";
    source += ".func (.param .b32 result) read_record(.param .b64 request) {\n";
    if (intervening_scratch) source += " .param .u64 scratch_argument;\n";
    if (scratch_write) source += " .local .align 16 .b8 scratch[32];\n";
    if (scratch_write || record_write) {
        source += " .reg .b64 %scratch_base, %write_address, %write_offset;\n";
        source += " .reg .b32 %scratch_step;\n .reg .pred %scratch_more;\n";
    }
    source += R"ptx(
 .reg .b64 %base, %record, %pointer, %length;
 .reg .b32 %value;
 .reg .pred %empty;
 ld.param.b64 %base, [request];
 cvta.to.local.u64 %record, %base;
 ld.local.b64 %length, [%record+16];
)ptx";
    if (intervening_scratch) {
        // This call lies between caller initialization and the helper's field
        // reload, exercising the shared summary at the Metal proof boundary.
        source += " st.param.u64 [scratch_argument], %length;\n";
        source += " call.uni scratch_only, (scratch_argument);\n";
    }
    if (scratch_write || record_write) {
        source += " and.b64 %write_offset, %length, 7;\n";
        if (scratch_write) {
            // Every cursor starts in the helper's own allocation. The variable
            // offset prevents an exact (root, byte offset) identity proof.
            source += " mov.u64 %scratch_base, scratch;\n";
            source += commuted ? " add.u64 %write_address, %write_offset, %scratch_base;\n"
                               : " add.u64 %write_address, %scratch_base, %write_offset;\n";
        } else {
            // The same bounded dynamic write can overlap the incoming pointer
            // field at any byte from +8 through +15 and must remain a refusal.
            source += " add.u64 %write_offset, %write_offset, 8;\n";
            source += commuted ? " add.u64 %write_address, %write_offset, %record;\n"
                               : " add.u64 %write_address, %record, %write_offset;\n";
        }
        if (scratch_loop) source += " mov.u32 %scratch_step, 0;\nSCRATCH_LOOP:\n";
        source += " st.local.u8 [%write_address], 0;\n";
        if (scratch_loop) {
            // The loop carries a pointer initialized outside the loop; both
            // writes stay within scratch[0..8] for every scalar length.
            source += " add.u64 %write_address, %write_address, 1;\n";
            source += " add.u32 %scratch_step, %scratch_step, 1;\n";
            source += " setp.lt.u32 %scratch_more, %scratch_step, 2;\n @%scratch_more bra SCRATCH_LOOP;\n";
        }
    }
    source += R"ptx(
 ld.local.b64 %pointer, [%record+8];
 mov.u32 %value, 0;
 setp.eq.u64 %empty, %length, 0;
 @%empty bra DONE;
 ld.b8 %value, [%pointer];
DONE:
 st.param.b32 [result], %value;
 ret;
}
.visible .entry probe(.param .u64 .ptr .global output, .param .u32 choice) {
 .local .align 16 .b8 depot[96];
 .local .align 16 .b8 second[96];
 .reg .b64 %base, %record, %copy, %payload, %constant, %output, %other, %dynamic;
 .reg .b64 %wide_bits;
 .reg .b32 %low_bits;
 .reg .b32 %value, %choice;
 .reg .pred %p;
 .param .b64 argument;
 .param .b32 answer;
 ld.param.u64 %output, [output];
 ld.param.u32 %choice, [choice];
 setp.ne.u32 %p, %choice, 0;
 mov.u64 %base, depot;
 add.u64 %payload, %base, 80;
 st.local.u8 [%payload], 97;
 mov.u64 %constant, bytes;
 mov.u64 %other, second;
 st.local.u64 [%other+8], 9;
)ptx";
    source += " add.u64 %record, %base, " + offset + ";\n";
    source += " mov.b64 %copy, %record;\n";
    const auto pointer = kind == "private" ? "%payload" : kind == "constant" ? "%constant" : "%output";
    if (mode == "branch-conflict") {
        source += " @%p bra DEVICE;\n st.local.b64 [%copy+8], %payload;\n bra STORED;\n";
        source += "DEVICE:\n st.local.b64 [%copy+8], %output;\nSTORED:\n";
    } else if (mode != "missing") {
        source += mode == "predicated" ? " @%p " : " ";
        source += std::string(mode == "narrow-pointer-store" ? "st.local.b32" : "st.local.b64") +
            " [%copy+8], " + std::string(mode == "integer" ? "1" : pointer) + ";\n";
    }
    source += " st.local.b64 [%copy+16], " + std::string(mode == "empty" ? "0" : "1") + ";\n";
    if (mode == "partial") source += " st.local.u8 [%copy+15], 0;\n";
    if (mode == "unknown-alias") {
        source += " cvt.u64.u32 %dynamic, %choice;\n add.u64 %dynamic, %record, %dynamic;\n";
        source += " st.local.u8 [%dynamic], 0;\n";
    }
    if (mode == "truncated-overlap") {
        // Truncation removes 2^32: the byte store really overlaps field +8.
        // Treating the truncation as an identity invents a disjoint write.
        source += " mov.u64 %wide_bits, 4294967304;\n cvt.u32.u64 %low_bits, %wide_bits;\n";
        source += " cvt.u64.u32 %dynamic, %low_bits;\n add.u64 %dynamic, %copy, %dynamic;\n";
        source += " st.local.u8 [%dynamic], 0;\n";
    }
    const std::string call = " st.param.b64 [argument], %copy;\n call.uni (answer), read_record, (argument);\n"
                             " ld.param.b32 %value, [answer];\n st.global.u32 [%output], %value;\n";
    source += call;
    if (mode == "second-record" || mode == "callsite-conflict") {
        source += " st.local.b64 [%other+8], " + std::string(mode == "callsite-conflict" ? "%output" : "%payload") + ";\n";
        source += " st.local.b64 [%other+16], 1;\n mov.b64 %copy, %other;\n";
        source += call;
    }
    source += " ret;\n}\n";
    return source;
}

std::string entry_backedge_fixture() {
    // HEADER is the helper's first block. Its complete store initializes later
    // iterations, but the caller never initializes field +8 for the first read.
    return R"ptx(.version 7.1
.target sm_80
.address_size 64
.func (.param .b32 result) read_record(
 .param .b64 request, .param .b64 replacement, .param .u32 repeat) {
 .reg .b64 %raw, %record, %pointer, %raw_payload, %payload;
 .reg .b32 %value, %repeat;
 .reg .pred %again;
HEADER:
 ld.param.b64 %raw, [request];
 cvta.to.local.u64 %record, %raw;
 ld.param.b64 %raw_payload, [replacement];
 cvta.to.local.u64 %payload, %raw_payload;
 ld.param.u32 %repeat, [repeat];
 ld.local.b64 %pointer, [%record+8];
 ld.u8 %value, [%pointer];
 st.local.b64 [%record+8], %payload;
 setp.ne.u32 %again, %repeat, 0;
 @%again bra HEADER;
 st.param.b32 [result], %value;
 ret;
}
.visible .entry probe(.param .u64 .ptr .global output, .param .u32 choice) {
 .local .align 16 .b8 depot[32];
 .reg .b64 %record, %payload, %output;
 .reg .b32 %choice, %value;
 .param .b64 argument;
 .param .b64 payload_argument;
 .param .b32 repeat_argument;
 .param .b32 answer;
 ld.param.u64 %output, [output];
 ld.param.u32 %choice, [choice];
 mov.u64 %record, depot;
 add.u64 %payload, %record, 24;
 st.local.u8 [%payload], 97;
 st.param.b64 [argument], %record;
 st.param.b64 [payload_argument], %payload;
 st.param.b32 [repeat_argument], %choice;
 call.uni (answer), read_record, (argument, payload_argument, repeat_argument);
 ld.param.b32 %value, [answer];
 st.global.u32 [%output], %value;
 ret;
}
)ptx";
}

bool positive(const std::string& kind, const std::string& mode = {}) {
    const auto result = metal::compile_ptx_to_msl(fixture(kind, mode), {.entry_name = "probe"});
    const auto label = kind + "/" + mode;
    if (!expect(result.ok, label + " compiles: " + result.error)) return false;
    bool ok = expect(ir::verify(result.gpu_ir).ok && ir::verify(result.metal_ir).ok, label + " verifies");
    const auto expected = kind == "private" ? ir::AddressSpace::kPrivate :
        kind == "constant" ? ir::AddressSpace::kConstant : ir::AddressSpace::kDevice;
    unsigned pointer_fields = 0, lengths = 0;
    for (const auto& function : result.metal_ir.functions) {
        if (function.name != "read_record") continue;
        for (const auto& block : function.blocks) for (const auto& operation : block.operations) {
            if (operation.opcode == ir::OpCode::kPointerOffset)
                ok &= expect(!operation.operands.empty() && operation.operands.front().type.is_pointer(),
                             label + " pointer offset has its base first");
            const auto opcode = operation.attributes.find("ptx_opcode");
            if (operation.opcode != ir::OpCode::kLoad || opcode == operation.attributes.end() ||
                opcode->second != "ld.local.b64") continue;
            if (operation.result_types.front().is_pointer()) {
                ++pointer_fields;
                ok &= expect(operation.result_types.front().address_space == expected,
                             label + " field preserves pointee address space");
            } else {
                ++lengths;
                ok &= expect(operation.result_types.front() == ir::Type::integer(64), label + " length remains i64");
            }
            ok &= expect(operation.operands.front().type.is_pointer() &&
                operation.operands.front().type.address_space == ir::AddressSpace::kPrivate,
                label + " field storage remains private");
        }
    }
    return expect(pointer_fields == 1 && lengths == 1, label + " checks both fields") && ok;
}

bool negative(const std::string& mode) {
    const auto source = mode == "entry-backedge" ? entry_backedge_fixture() : fixture("private", mode);
    const auto result = metal::compile_ptx_to_msl(source, {.entry_name = "probe"});
    const auto diagnostic = mode == "narrow-pointer-store" ? "narrow PTX store" : "private helper pointer field proof";
    return expect(!result.ok && result.error.find(diagnostic) != std::string::npos,
                  mode + " refuses unproved private field: " + result.error);
}
bool record_contexts() {
    bool ok = true;
    const auto change = [](std::string text, const std::string& from, const std::string& to) {
        const auto at = text.find(from);
        if (at == std::string::npos) throw std::runtime_error("missing fixture text: " + from);
        text.replace(at, from.size(), to);
        return text;
    };
    const auto empty = change(fixture("private", "integer"),
        "st.local.b64 [%copy+16], 1;", "st.local.b64 [%copy+16], 0;");
    const auto inspect = [&](const std::string& source, const std::string& name) {
        const auto compiled = metal::compile_ptx_to_msl(source, {.entry_name = "probe"});
        bool valid = expect(compiled.ok, name + ": " + compiled.error);
        if (!compiled.ok) return valid;
        valid &= expect(ir::verify(compiled.metal_ir).ok, name + " verified");
        unsigned specialized = 0;
        for (const auto& f : compiled.metal_ir.functions) if (f.name.starts_with("read_record__cm_record_zero_")) {
            ++specialized;
            for (const auto& b : f.blocks) for (const auto& op : b.operations)
                valid &= expect(!(op.opcode == ir::OpCode::kLoad && op.result_types.front().is_pointer()),
                                name + " no sentinel pointer materialized");
        }
        return expect(specialized == 1, name + " exactly one specialized context") && valid;
    };
    ok &= inspect(empty, "all-empty helper record");
    auto mixed = fixture("private", "second-record");
    mixed = change(mixed, "st.local.b64 [%other+8], %payload;", "st.local.b64 [%other+8], 1;");
    mixed = change(mixed, "st.local.b64 [%other+16], 1;", "st.local.b64 [%other+16], 0;");
    ok &= inspect(mixed, "same helper used for concrete and sentinel records");
    ok &= inspect(change(empty, "st.local.b64 [%copy+16], 0;",
        "@%p bra ZERO_RIGHT;\n st.local.b64 [%copy+16], 0;\n bra ZERO_JOIN;\n"
        "ZERO_RIGHT:\n st.local.b64 [%copy+16], 0;\nZERO_JOIN:"), "zero on both caller paths");
    ok &= inspect(change(mixed, "st.local.b64 [%copy+16], 1;",
        "st.local.b64 [%copy+16], 0;"), "multiple empty calls share one clone");
    std::vector<std::pair<std::string, std::string>> negatives;
    negatives.emplace_back("nonzero length", change(empty, "st.local.b64 [%copy+16], 0;", "st.local.b64 [%copy+16], 1;"));
    negatives.emplace_back("overwritten byte", change(empty, "st.param.b64 [argument], %copy;", "st.local.u8 [%copy+16], 1;\n st.param.b64 [argument], %copy;"));
    negatives.emplace_back("missing length", change(empty, "st.local.b64 [%copy+16], 0;", ""));
    negatives.emplace_back("volatile length", change(empty, "ld.local.b64 %length, [%record+16];", "ld.volatile.local.b64 %length, [%record+16];"));
    negatives.emplace_back("helper clobber", change(empty, "ld.local.b64 %length, [%record+16];", "st.local.b64 [%record+16], 1;\n ld.local.b64 %length, [%record+16];"));
    negatives.emplace_back("observable sentinel", change(empty, "mov.u32 %value, 0;", "cvt.u32.u64 %value, %pointer;"));
    negatives.emplace_back("unguarded read", change(empty, "@%empty bra DONE;", ""));
    negatives.emplace_back("changed predicate", change(empty, "@%empty bra DONE;", "mov.pred %empty, 0;\n @%empty bra DONE;"));
    negatives.emplace_back("computed nonzero length", change(empty, "mov.u32 %value, 0;", "add.u64 %length, %length, 1;\n mov.u32 %value, 0;"));
    negatives.emplace_back("volatile pointer field", change(empty, "ld.local.b64 %pointer, [%record+8];", "ld.volatile.local.b64 %pointer, [%record+8];"));
    negatives.emplace_back("predicated zero initializer", change(empty, "st.local.b64 [%copy+16], 0;", "@%p st.local.b64 [%copy+16], 0;"));
    negatives.emplace_back("clobber through unknown offset", change(empty, "st.param.b64 [argument], %copy;", "cvt.u64.u32 %dynamic, %choice;\n add.u64 %dynamic, %record, %dynamic;\n st.local.u8 [%dynamic], 1;\n st.param.b64 [argument], %copy;"));
    negatives.emplace_back("one nonzero caller path", change(empty, "st.local.b64 [%copy+16], 0;",
        "@%p bra ZERO_RIGHT;\n st.local.b64 [%copy+16], 0;\n bra ZERO_JOIN;\n"
        "ZERO_RIGHT:\n st.local.b64 [%copy+16], 1;\nZERO_JOIN:"));
    negatives.emplace_back("initializer after call", change(change(empty, "st.local.b64 [%copy+16], 0;", ""),
        "ld.param.b32 %value, [answer];", "st.local.b64 [%copy+16], 0;\n ld.param.b32 %value, [answer];"));
    for (const auto& [name, source] : negatives) {
        const auto compiled = metal::compile_ptx_to_msl(source, {.entry_name = "probe"});
        ok &= expect(!compiled.ok && compiled.error.find("private helper pointer field proof") != std::string::npos,
                     name + " cannot bypass pointer proof: " + compiled.error);
    }
    return ok;
}

// A helper takes two private record references, writes through `sink` and
// then reads a pointer field of `request` (generativeqc's
// accumulate_partition(Accumulator&, const PairGeometry&, ...), #218). The
// callee alone cannot tell whether the references alias; every call site
// must bind them to disjoint memory. `via_call` moves the write into a
// nested helper so the call-effect summary path is exercised too.
std::string two_record_fixture(const std::vector<std::string>& sinks, bool via_call) {
    std::string source = R"ptx(.version 7.1
.target sm_80
.address_size 64
)ptx";
    if (via_call) source += R"ptx(.func write_sink(.param .b64 target) {
 .reg .b64 %raw, %sink;
 ld.param.b64 %raw, [target];
 cvta.to.local.u64 %sink, %raw;
 st.local.b64 [%sink+8], 7;
 ret;
}
)ptx";
    source += R"ptx(.func (.param .b32 result) read_two(.param .b64 request, .param .b64 sink) {
 .reg .b64 %rraw, %record, %sraw, %sink, %pointer, %length;
 .reg .b32 %value;
 .reg .pred %empty;
 .param .b64 nested;
 ld.param.b64 %rraw, [request];
 cvta.to.local.u64 %record, %rraw;
 ld.param.b64 %sraw, [sink];
 cvta.to.local.u64 %sink, %sraw;
 ld.local.b64 %length, [%record+16];
)ptx";
    source += via_call ? " st.param.b64 [nested], %sraw;\n call.uni write_sink, (nested);\n"
                       : " st.local.b64 [%sink+8], 7;\n";
    source += R"ptx( ld.local.b64 %pointer, [%record+8];
 mov.u32 %value, 0;
 setp.eq.u64 %empty, %length, 0;
 @%empty bra DONE;
 ld.b8 %value, [%pointer];
DONE:
 st.param.b32 [result], %value;
 ret;
}
.visible .entry probe(.param .u64 .ptr .global output) {
 .local .align 16 .b8 depot[96];
 .local .align 16 .b8 second[96];
 .reg .b64 %base, %record, %payload, %other, %output, %sink;
 .reg .b32 %value;
 .param .b64 request_argument;
 .param .b64 sink_argument;
 .param .b32 answer;
 ld.param.u64 %output, [output];
 mov.u64 %base, depot;
 mov.u64 %other, second;
 add.u64 %payload, %base, 80;
 st.local.u8 [%payload], 97;
 mov.b64 %record, %base;
 st.local.b64 [%record+8], %payload;
 st.local.b64 [%record+16], 1;
)ptx";
    for (const auto& sink : sinks) {
        source += " " + sink + "\n";
        source += R"ptx( st.param.b64 [request_argument], %record;
 st.param.b64 [sink_argument], %sink;
 call.uni (answer), read_two, (request_argument, sink_argument);
 ld.param.b32 %value, [answer];
 st.global.u32 [%output], %value;
)ptx";
    }
    source += " ret;\n}\n";
    return source;
}

bool two_record_parameters() {
    bool ok = true;
    const std::string distinct = "mov.b64 %sink, %other;";
    const std::string disjoint = "add.u64 %sink, %base, 32;";  // writes depot[40..48)
    const std::string aliased = "mov.b64 %sink, %record;";     // writes depot[8..16)
    const std::string overlapping = "add.u64 %sink, %base, 4;"; // writes depot[12..20)
    for (const bool via_call : {false, true}) {
        const std::string how = via_call ? " (nested write)" : " (direct write)";
        for (const auto& [name, sinks] : std::vector<std::pair<std::string, std::vector<std::string>>>{
                 {"distinct allocations", {distinct}},
                 {"disjoint ranges of one depot", {disjoint}},
                 {"two disjoint call sites", {distinct, disjoint}}}) {
            const auto compiled = metal::compile_ptx_to_msl(two_record_fixture(sinks, via_call),
                                                            {.entry_name = "probe"});
            ok &= expect(compiled.ok, name + how + " proves the records disjoint: " + compiled.error);
        }
        for (const auto& [name, sinks] : std::vector<std::pair<std::string, std::vector<std::string>>>{
                 {"aliased records", {aliased}},
                 {"overlapping ranges", {overlapping}},
                 {"one aliased call site", {distinct, aliased}}}) {
            const auto compiled = metal::compile_ptx_to_msl(two_record_fixture(sinks, via_call),
                                                            {.entry_name = "probe"});
            ok &= expect(!compiled.ok &&
                             compiled.error.find("private helper pointer field proof") != std::string::npos,
                         name + how + " still refuses: " + compiled.error);
        }
    }
    return ok;
}

// #218: a byte-wise zeroing loop over a neighbouring struct in the same stack
// frame as the record holding a pointer field. Disjoint loops must compile;
// loops whose byte range reaches the pointer cell (or whose != bound is not
// divisible by the step) must still be refused.
std::string same_frame_loop_fixture(const std::string& loop_kind, int limit) {
    std::string source = R"ptx(.version 7.1
.target sm_80
.address_size 64
.func (.param .b32 result) read_record(.param .b64 request) {
 .reg .b64 %base, %record, %pointer, %length;
 .reg .b32 %value;
 .reg .pred %empty;
 ld.param.b64 %base, [request];
 cvta.to.local.u64 %record, %base;
 ld.local.b64 %length, [%record+16];
 ld.local.b64 %pointer, [%record+8];
 mov.u32 %value, 0;
 setp.eq.u64 %empty, %length, 0;
 @%empty bra DONE;
 ld.b8 %value, [%pointer];
DONE:
 st.param.b32 [result], %value;
 ret;
}
.visible .entry probe(.param .u64 .ptr .global output) {
 .local .align 16 .b8 depot[256];
 .reg .b64 %base, %record, %payload, %output, %cursor, %end, %off, %addr;
 .reg .b32 %i, %value;
 .reg .pred %more;
 .param .b64 argument;
 .param .b32 answer;
 ld.param.u64 %output, [output];
 mov.u64 %base, depot;
 add.u64 %payload, %base, 240;
 st.local.u8 [%payload], 97;
 add.u64 %record, %base, 160;
 st.local.b64 [%record+8], %payload;
 st.local.b64 [%record+16], 1;
)ptx";
    if (loop_kind == "cursor-counter") {
        source += " mov.b64 %cursor, %base;\n mov.u32 %i, 0;\nLOOP:\n"
                  " st.local.u8 [%cursor], 0;\n"
                  " add.u64 %cursor, %cursor, 1;\n"
                  " add.u32 %i, %i, 1;\n"
                  " setp.lt.u32 %more, %i, " + std::to_string(limit) + ";\n"
                  " @%more bra LOOP;\n";
    } else if (loop_kind == "indexed") {
        source += " mov.u32 %i, 0;\nLOOP:\n"
                  " cvt.u64.u32 %off, %i;\n"
                  " add.u64 %addr, %base, %off;\n"
                  " st.local.u8 [%addr], 0;\n"
                  " add.u32 %i, %i, 1;\n"
                  " setp.lt.u32 %more, %i, " + std::to_string(limit) + ";\n"
                  " @%more bra LOOP;\n";
    } else if (loop_kind == "cursor-end") {
        source += " mov.b64 %cursor, %base;\n"
                  " add.u64 %end, %base, " + std::to_string(limit) + ";\nLOOP:\n"
                  " st.local.u8 [%cursor], 0;\n"
                  " add.u64 %cursor, %cursor, 1;\n"
                  " setp.lt.u64 %more, %cursor, %end;\n"
                  " @%more bra LOOP;\n";
    } else if (loop_kind == "cursor-ne-bad-step") {
        source += " mov.b64 %cursor, %base;\n"
                  " add.u64 %end, %base, " + std::to_string(limit) + ";\nLOOP:\n"
                  " st.local.u32 [%cursor], 0;\n"
                  " add.u64 %cursor, %cursor, 4;\n"
                  " setp.ne.u64 %more, %cursor, %end;\n"
                  " @%more bra LOOP;\n";
    }
    source += R"ptx( st.param.b64 [argument], %record;
 call.uni (answer), read_record, (argument);
 ld.param.b32 %value, [answer];
 st.global.u32 [%output], %value;
 ret;
}
)ptx";
    return source;
}

bool same_frame_zeroing_loops() {
    bool ok = true;
    for (const std::string kind : {"cursor-counter", "indexed", "cursor-end"}) {
        const auto compiled = metal::compile_ptx_to_msl(same_frame_loop_fixture(kind, 144),
                                                        {.entry_name = "probe"});
        ok &= expect(compiled.ok, "disjoint same-frame " + kind + " loop proves clear: " + compiled.error);
    }
    for (const std::string kind : {"cursor-counter", "indexed", "cursor-end"}) {
        // depot[0..169) touches byte 168, the first byte of [%record+8].
        const auto compiled = metal::compile_ptx_to_msl(same_frame_loop_fixture(kind, 169),
                                                        {.entry_name = "probe"});
        ok &= expect(!compiled.ok &&
                         compiled.error.find("private helper pointer field proof") != std::string::npos,
                     "overlapping same-frame " + kind + " loop still refuses: " + compiled.error);
    }
    {
        // step=4 with != 142 never hits 142; must refuse.
        const auto compiled = metal::compile_ptx_to_msl(same_frame_loop_fixture("cursor-ne-bad-step", 142),
                                                        {.entry_name = "probe"});
        ok &= expect(!compiled.ok &&
                         compiled.error.find("private helper pointer field proof") != std::string::npos,
                     "non-divisible != bound still refuses: " + compiled.error);
    }
    return ok;
}

} // namespace

int main() {
    bool ok = record_contexts();
    ok &= two_record_parameters();
    ok &= same_frame_zeroing_loops();
    for (const std::string kind : {"private", "device", "constant"}) {
        ok &= positive(kind);
        ok &= positive(kind, "offset-copy");
    }
    ok &= positive("private", "empty");
    ok &= positive("private", "second-record");
    ok &= positive("private", "helper-dynamic-scratch");
    ok &= positive("private", "helper-commuted-scratch");
    ok &= positive("private", "helper-loop-scratch");
    ok &= positive("private", "intervening-scratch-loop");
    for (const std::string mode : {"missing", "integer", "partial", "narrow-pointer-store", "predicated", "unknown-alias",
                                   "branch-conflict", "callsite-conflict", "truncated-overlap",
                                   "entry-backedge", "helper-unknown-alias", "helper-commuted-alias"}) ok &= negative(mode);
    return ok ? 0 : 1;
}
