#include "cumetal/passes/printf_lower.h"
#include "cumetal/ptx/parser.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        return false;
    }
    return true;
}

bool contains_warning(const std::vector<std::string>& warnings, const std::string& needle) {
    for (const auto& warning : warnings) {
        if (warning.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main() {
    const std::string mixed_module_ptx = R"PTX(
.version 8.0
.target sm_90
.global .align 1 .b8 unused_format[3] = {79, 75, 0};
.visible .entry no_printf() {
    mov.b64 %vprintf, vprintf;
    call.uni (%r0), helper, ("printf", %r1);
    call.uni (%r2), %vprintf, (%r3), prototype0;
    call.uni (%r4), printf_wrapper, (%r5);
    ret;
}
.visible .entry direct_printf() {
    call vprintf, ("plain");
    @%p0 call.uni (%r0), @PrInTf, ("value=%d", %r1);
    ret;
}
)PTX";
    const auto mixed_module = cumetal::ptx::parse_ptx(mixed_module_ptx);
    if (!expect(mixed_module.ok && mixed_module.module.entries.size() == 2,
                "parse module with direct and indirect calls")) return 1;
    cumetal::passes::PrintfLowerOptions mixed_options;
    mixed_options.ptx_source = mixed_module_ptx;
    for (const bool strict : {false, true}) {
        mixed_options.strict = strict;
        const auto no_printf = cumetal::passes::lower_printf_calls(
            mixed_module.module.entries[0], mixed_options);
        if (!expect(no_printf.ok && no_printf.calls.empty() && no_printf.formats.empty() &&
                        no_printf.warnings.empty() && no_printf.error.empty(),
                    "indirect calls and printf references do not lower as direct printf calls")) {
            return 1;
        }
        const auto empty = cumetal::passes::lower_printf_calls({}, mixed_options);
        if (!expect(empty.ok && empty.calls.empty() && empty.formats.empty() &&
                        empty.warnings.empty() && empty.error.empty(),
                    "empty function succeeds with no printf output")) return 1;
    }
    const auto direct_printf = cumetal::passes::lower_printf_calls(
        mixed_module.module.entries[1], mixed_options);
    if (!expect(direct_printf.ok && direct_printf.calls.size() == 2 &&
                    direct_printf.formats.size() == 2 &&
                    direct_printf.formats[0].token == "plain" &&
                    direct_printf.formats[1].token == "value=%d" &&
                    direct_printf.calls[1].arguments == std::vector<std::string>{"%r1"},
                "direct and predicated printf calls retain accepted callee spellings")) return 1;

    const std::string ptx = R"PTX(
.version 8.0
.target sm_90
.visible .entry k(
    .param .u64 p0
)
{
    call.uni (%r0), vprintf, ("tid=%d", %r1);
    call.uni (%r2), printf, ("tid=%d", %r2);
    call.uni (%r3), vprintf, ("%f", %f1);
    call.uni (%r5), vprintf, (0, 0);
    call.uni (%r4), foo, (%r4);
    ret;
}
)PTX";

    const auto parsed = cumetal::ptx::parse_ptx(ptx);
    if (!expect(parsed.ok, "parse PTX for printf lowering")) {
        return 1;
    }

    const auto lowered = cumetal::passes::lower_printf_calls(parsed.module.entries[0]);
    if (!expect(lowered.ok, "printf lowering succeeds")) {
        return 1;
    }
    if (!expect(lowered.calls.size() == 4, "four printf/vprintf calls lowered")) {
        return 1;
    }
    if (!expect(lowered.formats.size() == 3, "format table includes the null sentinel")) {
        return 1;
    }
    if (!expect(lowered.calls[0].format_id == lowered.calls[1].format_id,
                "duplicate format literal reuses format id")) {
        return 1;
    }
    if (!expect(lowered.calls[0].arguments.size() == 1 &&
                    lowered.calls[0].arguments[0] == "%r1",
                "printf arguments captured after format token")) {
        return 1;
    }
    if (!expect(lowered.formats[0].literal, "first format marked literal")) {
        return 1;
    }
    if (!expect(!lowered.formats[0].truncated, "first format not truncated")) {
        return 1;
    }
    if (!expect(lowered.calls[3].null_format &&
                    lowered.calls[3].arguments.empty() &&
                    lowered.formats[lowered.calls[3].format_id].token.empty(),
                "null format is preserved without payload arguments")) {
        return 1;
    }

    const std::string long_format(300, 'a');
    const std::string trunc_ptx =
        ".version 8.0\n"
        ".target sm_90\n"
        ".visible .entry trunc(\n"
        "    .param .u64 p0\n"
        ")\n"
        "{\n"
        "    call.uni (%r0), vprintf, (\"" +
        long_format +
        "\", %r1);\n"
        "    ret;\n"
        "}\n";

    const auto trunc_parsed = cumetal::ptx::parse_ptx(trunc_ptx);
    if (!expect(trunc_parsed.ok, "parse PTX with long format literal")) {
        return 1;
    }

    const auto trunc_lowered = cumetal::passes::lower_printf_calls(trunc_parsed.module.entries[0]);
    if (!expect(trunc_lowered.ok, "printf lowering handles long format literal")) {
        return 1;
    }
    if (!expect(trunc_lowered.formats.size() == 1, "single format in truncation test")) {
        return 1;
    }
    if (!expect(trunc_lowered.formats[0].truncated, "long format literal truncated")) {
        return 1;
    }
    if (!expect(trunc_lowered.formats[0].token.size() == 256, "format truncation obeys 256-byte limit")) {
        return 1;
    }
    if (!expect(contains_warning(trunc_lowered.warnings, "truncated"),
                "truncation warning emitted")) {
        return 1;
    }

    const std::string malformed_ptx = R"PTX(
.version 8.0
.target sm_90
.global .align 1 .b8 unused_format[3] = {79, 75, 0};
.visible .entry malformed(
    .param .u64 p0
)
{
    call.uni (%r0), vprintf;
    ret;
}
)PTX";

    const auto malformed_parsed = cumetal::ptx::parse_ptx(malformed_ptx);
    if (!expect(malformed_parsed.ok, "parse PTX with malformed printf call")) {
        return 1;
    }

    cumetal::passes::PrintfLowerOptions malformed_options;
    malformed_options.ptx_source = malformed_ptx;
    const auto tolerant = cumetal::passes::lower_printf_calls(
        malformed_parsed.module.entries[0], malformed_options);
    if (!expect(tolerant.ok, "tolerant printf lowering keeps malformed call as warning")) {
        return 1;
    }
    if (!expect(contains_warning(tolerant.warnings, "missing argument tuple"),
                "missing argument tuple warning emitted")) {
        return 1;
    }

    malformed_options.strict = true;
    const auto strict = cumetal::passes::lower_printf_calls(
        malformed_parsed.module.entries[0], malformed_options);
    if (!expect(!strict.ok, "strict printf lowering rejects malformed call")) {
        return 1;
    }
    if (!expect(strict.error.find("missing argument tuple") != std::string::npos,
                "strict error reports missing argument tuple")) {
        return 1;
    }

    const std::string clang_abi_ptx = R"PTX(
.version 7.0
.target sm_80
.global .align 1 .b8 _$_str[8] = {120, 61, 37, 100, 37, 100, 10, 0};
.visible .entry clang_printf(.param .u32 value) {
    .local .align 8 .b8 __local_depot0[16];
    mov.b64 %SPL, __local_depot0;
    cvta.local.u64 %SP, %SPL;
    add.u64 %rd5, %SPL, 0;
    st.local.b8 [%rd5], 32;
    add.u64 %rd1, %SP, 8;
    add.u64 %rd2, %SPL, 8;
    ld.param.b32 %r1, [value];
    st.local.v2.b32 [%rd2], {%r1, %r2};
    st.param.b64 [param1], %rd1;
    mov.b64 %rd3, _$_str;
    cvta.global.u64 %rd4, %rd3;
    st.param.b64 [param0], %rd4;
    call.uni (retval0), vprintf, (param0, param1);
    ret;
}
)PTX";
    const auto clang_parsed = cumetal::ptx::parse_ptx(clang_abi_ptx);
    if (!expect(clang_parsed.ok, "parse Clang vprintf ABI PTX")) return 1;
    cumetal::passes::PrintfLowerOptions clang_options;
    clang_options.ptx_source = clang_abi_ptx;
    const auto clang_lowered =
        cumetal::passes::lower_printf_calls(clang_parsed.module.entries[0], clang_options);
    if (!expect(clang_lowered.ok && clang_lowered.calls.size() == 1,
                "Clang vprintf ABI call lowers")) return 1;
    if (!expect(clang_lowered.formats.size() == 1 &&
                    clang_lowered.formats[0].token == "x=%d%d\n" &&
                    clang_lowered.formats[0].literal,
                "initialized global format bytes become a literal format")) return 1;
    if (!expect(clang_lowered.calls[0].arguments.size() == 2 &&
                    clang_lowered.calls[0].arguments[0] == "%r1" &&
                    clang_lowered.calls[0].arguments[1] == "%r2",
                "vector packed local argument tuple is decoded")) return 1;
    if (!expect(!clang_lowered.calls[0].abi_scaffold_lines.empty(),
                "Clang ABI pointer scaffolding is identified")) return 1;

    const std::string clang_no_args_ptx = R"PTX(
.version 7.0
.target sm_80
.global .align 1 .b8 _$_plain[12] = {114, 101, 97, 100, 121, 32, 49, 48, 48, 37, 37, 0};
.visible .entry clang_printf_no_args() {
    mov.b64 %rd1, _$_plain;
    cvta.global.u64 %rd2, %rd1;
    st.param.b64 [param0], %rd2;
    st.param.b64 [param1], 0;
    call.uni (retval0), vprintf, (param0, param1);
    ret;
}
)PTX";
    const auto clang_no_args_parsed = cumetal::ptx::parse_ptx(clang_no_args_ptx);
    if (!expect(clang_no_args_parsed.ok, "parse null-tuple Clang vprintf ABI PTX")) return 1;
    clang_options.ptx_source = clang_no_args_ptx;
    const auto clang_no_args_lowered = cumetal::passes::lower_printf_calls(
        clang_no_args_parsed.module.entries[0], clang_options);
    if (!expect(clang_no_args_lowered.ok && clang_no_args_lowered.calls.size() == 1 &&
                    clang_no_args_lowered.calls[0].arguments.empty() &&
                    clang_no_args_lowered.formats[0].token == "ready 100%%",
                "Clang null vprintf tuple lowers when the format consumes no arguments")) {
        return 1;
    }

    std::string wide_clang_ptx = clang_abi_ptx;
    const std::size_t global_declaration = wide_clang_ptx.find(
        ".global .align 1 .b8 _$_str[8]");
    if (!expect(global_declaration != std::string::npos,
                "find Clang global declaration fixture")) return 1;
    wide_clang_ptx.insert(
        wide_clang_ptx.find('\n', global_declaration) + 1,
        ".visible .global .align 1 .b8 module_string[4] = {79, 75, 0, 0};\n");
    const std::size_t wide_store = wide_clang_ptx.find("st.local.v2.b32 [%rd2], {%r1, %r2};");
    if (!expect(wide_store != std::string::npos, "find Clang tuple store fixture")) return 1;
    wide_clang_ptx.replace(wide_store,
                           std::string("st.local.v2.b32 [%rd2], {%r1, %r2};").size(),
                           "mov.b64 %rd6, module_string;\n"
                           "    cvta.global.u64 %rd7, %rd6;\n"
                           "    st.local.b64 [%rd2], %rd7;");
    const auto wide_parsed = cumetal::ptx::parse_ptx(wide_clang_ptx);
    if (!expect(wide_parsed.ok, "parse 64-bit Clang tuple")) return 1;
    clang_options.ptx_source = wide_clang_ptx;
    const auto wide_lowered =
        cumetal::passes::lower_printf_calls(wide_parsed.module.entries[0], clang_options);
    if (!expect(wide_lowered.ok && wide_lowered.formats.size() == 1 &&
                    wide_lowered.formats[0].literal &&
                    wide_lowered.calls.size() == 1 &&
                    wide_lowered.calls[0].arguments.size() == 1 &&
                    wide_lowered.calls[0].arguments[0] == "module_string" &&
                    wide_lowered.calls[0].argument_bits.size() == 1 &&
                    wide_lowered.calls[0].argument_bits[0] == 64,
                "registered module-string pointers survive Clang tuple decoding")) return 1;

    // `printf("%d %f", i, d)`: the double sits at offset 8, after four bytes
    // of alignment padding. A gap that alignment does not explain is still
    // rejected (the tuple decoder declines and the call is not decoded).
    const std::string padded_template = R"PTX(
.version 7.0
.target sm_80
.global .align 1 .b8 _$_str[8] = {37, 100, 37, 108, 100, 10, 0, 0};
.visible .entry clang_printf(.param .u32 value) {
    .local .align 8 .b8 __local_depot0[24];
    mov.b64 %SPL, __local_depot0;
    cvta.local.u64 %SP, %SPL;
    add.u64 %rd1, %SP, 0;
    add.u64 %rd2, %SPL, 0;
    ld.param.b32 %r1, [value];
    st.local.b32 [%rd2], %r1;
    st.local.b64 [%rd2+OFFSET], %rd9;
    st.param.b64 [param1], %rd1;
    mov.b64 %rd3, _$_str;
    cvta.global.u64 %rd4, %rd3;
    st.param.b64 [param0], %rd4;
    call.uni (retval0), vprintf, (param0, param1);
    ret;
}
)PTX";
    const auto lower_with_offset = [&](const char* offset) {
        std::string ptx = padded_template;
        ptx.replace(ptx.find("OFFSET"), 6, offset);
        const auto parsed = cumetal::ptx::parse_ptx(ptx);
        cumetal::passes::PrintfLowerOptions padded_options;
        padded_options.ptx_source = ptx;
        return cumetal::passes::lower_printf_calls(parsed.module.entries[0], padded_options);
    };
    const auto padded = lower_with_offset("8");
    if (!expect(padded.ok && padded.calls.size() == 1 &&
                    padded.calls[0].arguments.size() == 2 &&
                    padded.calls[0].arguments[1] == "%rd9" &&
                    padded.calls[0].argument_bits == std::vector<int>{32, 64},
                "naturally aligned 64-bit argument after a 32-bit one decodes")) return 1;
    const auto gapped = lower_with_offset("16");
    if (!expect(!(gapped.ok && gapped.calls.size() == 1 &&
                  gapped.calls[0].arguments.size() == 2 &&
                  gapped.calls[0].argument_bits == std::vector<int>{32, 64}),
                "a tuple gap larger than alignment padding is not decoded as arguments")) return 1;

    // Only printf's own stores are scaffolding: the other call's argument and
    // the local variable beside the tuple are still needed.
    const std::string shared_function = R"PTX(
.version 8.0
.target sm_90
.global .align 1 .b8 _$_str[4] = {37, 100, 10, 0};
.visible .entry k() {
    .local .align 8 .b8 __local_depot0[16];
    .reg .b64 %SP;
    .reg .b64 %SPL;
    mov.b64 %SPL, __local_depot0;
    cvta.local.u64 %SP, %SPL;
    add.u64 %rd1, %SP, 0;
    add.u64 %rd2, %SPL, 0;
    add.u64 %rd5, %SPL, 8;
    st.local.b32 [%rd5], %r7;
    st.param.b32 [param0], %r8;
    call.uni (retval0), helper, (param0);
    st.local.b32 [%rd2], %r1;
    st.param.b64 [param1], %rd1;
    mov.b64 %rd3, _$_str;
    cvta.global.u64 %rd4, %rd3;
    st.param.b64 [param0], %rd4;
    call.uni (retval0), vprintf, (param0, param1);
    ld.local.b32 %r9, [%rd5];
    st.param.b32 [param0], %r9;
    call.uni (retval0), helper, (param0);
    ret;
}
)PTX";
    const auto shared_parsed = cumetal::ptx::parse_ptx(shared_function);
    cumetal::passes::PrintfLowerOptions shared_options;
    shared_options.ptx_source = shared_function;
    const auto& shared_entry = shared_parsed.module.entries[0];
    const auto shared = cumetal::passes::lower_printf_calls(shared_entry, shared_options);
    if (!expect(shared.ok && shared.calls.size() == 1 && shared.calls[0].arguments.size() == 1 &&
                    shared.calls[0].arguments[0] == "%r1",
                "printf beside another call decodes its own argument")) return 1;
    const auto& scaffold = shared.calls[0].abi_scaffold_lines;
    int tuple_stores = 0;
    for (const auto& instruction : shared_entry.instructions) {
        const bool skipped =
            std::find(scaffold.begin(), scaffold.end(), instruction.line) != scaffold.end();
        const auto mentions = [&](const char* text) {
            for (const auto& operand : instruction.operands)
                if (operand.find(text) != std::string::npos) return true;
            return false;
        };
        if ((mentions("%rd5") || mentions("%r8") || mentions("%r9")) && skipped)
            return expect(false, "another call's argument or a local variable was dropped") ? 0 : 1;
        tuple_stores += skipped && instruction.opcode.rfind("st.", 0) == 0;
    }
    if (!expect(tuple_stores == 3, "printf's tuple and two argument stores are scaffolding")) return 1;

    std::printf("PASS: printf lower unit tests\n");
    return 0;
}
