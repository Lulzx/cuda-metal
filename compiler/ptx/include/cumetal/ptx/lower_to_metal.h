#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace cumetal::ptx {

enum class PtxMetalBackend {
    kLegacy,
    kCumetalIr,
};

struct LowerToMetalOptions {
    bool strict = false;
    // Compatibility bodies keyed by workload entry names are not generic
    // translation and must never be selected without explicit caller consent.
    bool allow_workload_specializations = false;
    std::string entry_name;
    PtxMetalBackend backend = PtxMetalBackend::kLegacy;
    // Only meaningful with kCumetalIr: when the typed backend declines a
    // kernel, retry once with the legacy backend and report the fallback in
    // the result warnings. Explicit typed selection leaves this off so a
    // refusal stays a refusal.
    bool allow_legacy_fallback = false;
    std::string fp64_mode = "fast48";
};

enum class MetalLoweringKind {
    kNone,
    kGenericCumetalIr,
    kGenericPtx,
    kSpecializedMsl,
    kApproximateStub,
};

struct LowerToMetalResult {
    bool ok = false;
    bool matched = false;
    // True when the matched lowering is an approximate / passthru stub whose
    // output is not numerically correct (e.g. GGML rope/dequant/copy stubs that
    // let a run proceed without computing the real result). Callers must treat
    // such kernels as unsafe: the runtime skips them by default so the program
    // fails loudly instead of silently producing wrong answers.
    bool approximate = false;
    MetalLoweringKind lowering_kind = MetalLoweringKind::kNone;
    std::string entry_name;
    std::string metal_source;
    // printf metadata: if the kernel uses device printf, the compiler injects a hidden
    // ring-buffer argument (spec §5.3).  printf_formats[i] is the format string for id i.
    std::vector<std::string> printf_formats;
    bool uses_device_heap = false;
    bool uses_device_launch_queue = false;
    // How the emitted kernel binds each PTX parameter, in declaration order:
    // true for a device buffer, false for by-value bytes. Launches must marshal
    // arguments the same way; PTX syntax alone does not decide it, because
    // Clang leaves a texture object handle as an unqualified .u64. Empty when
    // the lowering could not report it.
    std::vector<bool> argument_is_buffer;
    // A double libdevice call was evaluated in binary32 (see LowerToLlvmResult).
    bool fp64_libdevice_via_f32 = false;
    std::vector<std::string> warnings;
    std::string error;
};

LowerToMetalResult lower_ptx_to_metal_source(std::string_view ptx,
                                             const LowerToMetalOptions& options = {});

}  // namespace cumetal::ptx
