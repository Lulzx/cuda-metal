#include "cumetal/ptx/lower_to_metal.h"

#include <cstdio>
#include <string>

namespace {

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        return false;
    }
    return true;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    // ── Test 1: skeleton PTX (no global memory) → matched=false ──────────────
    const std::string skeleton_ptx = R"PTX(
.version 8.0
.target sm_90
.visible .entry negate(
    .param .u64 param_in,
    .param .u64 param_out
) {
    mov.u32 %r0, %tid.x;
    neg.f32 %f1, %f0;
    ret;
}
)PTX";

    cumetal::ptx::LowerToMetalOptions opts_negate;
    opts_negate.entry_name = "negate";
    const auto r_skeleton = cumetal::ptx::lower_ptx_to_metal_source(skeleton_ptx, opts_negate);
    if (!expect(r_skeleton.ok, "skeleton PTX lowering returns ok")) return 1;
    if (!expect(!r_skeleton.matched, "skeleton PTX (no global ops) not matched by generic emitter"))
        return 1;

    // ── Test 2: simple element-wise kernel via mad.lo.u32 GID ────────────────
    // clamp_relu: out[gid] = max(0.0f, in[gid])  (bounds-checked)
    const std::string relu_ptx = R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry clamp_relu(
    .param .u64 clamp_relu_param_0,
    .param .u64 clamp_relu_param_1,
    .param .u32 clamp_relu_param_2
) {
    .reg .u64  %rd<4>;
    .reg .f32  %f<3>;
    .reg .u32  %r<8>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [clamp_relu_param_0];
    ld.param.u64 %rd1, [clamp_relu_param_1];
    ld.param.u32 %r0,  [clamp_relu_param_2];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;

    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    cvt.u64.u32 %rd2, %r4;
    shl.b64     %rd2, %rd2, 2;
    add.u64     %rd2, %rd0, %rd2;
    ld.global.f32 %f0, [%rd2];

    max.f32 %f1, %f0, 0.0;

    cvt.u64.u32 %rd3, %r4;
    shl.b64     %rd3, %rd3, 2;
    add.u64     %rd3, %rd1, %rd3;
    st.global.f32 [%rd3], %f1;

DONE:
    ret;
}
)PTX";

    cumetal::ptx::LowerToMetalOptions opts_relu;
    opts_relu.entry_name = "clamp_relu";
    const auto r_relu = cumetal::ptx::lower_ptx_to_metal_source(relu_ptx, opts_relu);
    if (!expect(r_relu.ok, "clamp_relu lowering ok")) return 1;
    if (!expect(r_relu.matched, "clamp_relu matched by generic emitter")) return 1;
    if (!expect(contains(r_relu.metal_source, "kernel void clamp_relu("),
                "clamp_relu kernel signature emitted"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "device float* clamp_relu_param_0"),
                "clamp_relu input pointer mapped"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "device float* clamp_relu_param_1"),
                "clamp_relu output pointer mapped"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "constant uint& clamp_relu_param_2"),
                "clamp_relu scalar count mapped as constant ref"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "uint gid [[thread_position_in_grid]]"),
                "clamp_relu thread position arg present"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "if (gid >= (uint)clamp_relu_param_2) return;"),
                "clamp_relu bounds guard emitted"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "clamp_relu_param_0[gid]"),
                "clamp_relu global load from param_0"))
        return 1;
    if (!expect(contains(r_relu.metal_source, "clamp_relu_param_1[gid]"),
                "clamp_relu global store to param_1"))
        return 1;

    // ── Test 3: two-instruction GID (mul.lo.u32 + add.u32 pattern) ───────────
    // axpy_twoinstr: out[gid] = a * in[gid] + b
    const std::string twogid_ptx = R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry axpy_twogid(
    .param .u64 axpy_twogid_param_0,
    .param .u64 axpy_twogid_param_1,
    .param .u32 axpy_twogid_param_2
) {
    .reg .u64  %rd<4>;
    .reg .f32  %f<4>;
    .reg .u32  %r<8>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [axpy_twogid_param_0];
    ld.param.u64 %rd1, [axpy_twogid_param_1];
    ld.param.u32 %r0,  [axpy_twogid_param_2];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mul.lo.u32 %r3, %r1, %r2;
    mov.u32 %r4, %tid.x;
    add.u32 %r5, %r3, %r4;

    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;

    cvt.u64.u32 %rd2, %r5;
    shl.b64     %rd2, %rd2, 2;
    add.u64     %rd2, %rd0, %rd2;
    ld.global.f32 %f0, [%rd2];

    fma.rn.f32 %f2, %f0, 2.0, 1.0;

    cvt.u64.u32 %rd3, %r5;
    shl.b64     %rd3, %rd3, 2;
    add.u64     %rd3, %rd1, %rd3;
    st.global.f32 [%rd3], %f2;

DONE:
    ret;
}
)PTX";

    cumetal::ptx::LowerToMetalOptions opts_twogid;
    opts_twogid.entry_name = "axpy_twogid";
    const auto r_twogid = cumetal::ptx::lower_ptx_to_metal_source(twogid_ptx, opts_twogid);
    if (!expect(r_twogid.ok, "axpy_twogid lowering ok")) return 1;
    if (!expect(r_twogid.matched,
                "axpy_twogid matched by generic emitter (mul.lo.u32+add.u32 GID pattern)"))
        return 1;
    if (!expect(contains(r_twogid.metal_source, "kernel void axpy_twogid("),
                "axpy_twogid kernel signature emitted"))
        return 1;
    if (!expect(contains(r_twogid.metal_source, "if (gid >= (uint)axpy_twogid_param_2) return;"),
                "axpy_twogid bounds guard emitted"))
        return 1;
    if (!expect(contains(r_twogid.metal_source, "axpy_twogid_param_0[gid]"),
                "axpy_twogid global load from param_0"))
        return 1;
    if (!expect(contains(r_twogid.metal_source, "axpy_twogid_param_1[gid]"),
                "axpy_twogid global store to param_1"))
        return 1;

    // The launch marshals arguments by what the compiled kernel binds. A texture
    // handle and a hash are both a plain .u64 beside Clang's `.ptr` pointers.
    const std::string handle_ptx = R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry handles(
    .param .u64 .ptr .align 4 handles_param_0,
    .param .u64 handles_param_1,
    .param .u64 handles_param_2,
    .param .u32 handles_param_3
) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    ld.param.b64 %rd1, [handles_param_0];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.b64 %rd3, [handles_param_1];
    cvta.to.global.u64 %rd4, %rd3;
    ld.param.b64 %rd5, [handles_param_2];
    ld.global.b32 %r1, [%rd4];
    cvt.u32.u64 %r2, %rd5;
    add.s32 %r3, %r1, %r2;
    st.global.b32 [%rd2], %r3;
    ret;
}
)PTX";
    for (const auto backend : {cumetal::ptx::PtxMetalBackend::kCumetalIr,
                               cumetal::ptx::PtxMetalBackend::kLegacy}) {
        cumetal::ptx::LowerToMetalOptions opts_handles;
        opts_handles.entry_name = "handles";
        opts_handles.backend = backend;
        const auto handles = cumetal::ptx::lower_ptx_to_metal_source(handle_ptx, opts_handles);
        if (!expect(handles.ok && handles.argument_is_buffer ==
                                      std::vector<bool>({true, true, false, false}),
                    "lowering reports a dereferenced handle as a buffer and a scalar as bytes"))
            return 1;
    }

    // ── Test 4: unsupported instruction → matched=false (no crash) ───────────
    const std::string unsup_ptx = R"PTX(
.version 8.0
.target sm_90
.visible .entry unsup_generic(
    .param .u64 unsup_generic_param_0,
    .param .u64 unsup_generic_param_1,
    .param .u32 unsup_generic_param_2
) {
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3;
    shl.b64 %rd0, %rd0, 2;
    ld.global.f32 %f0, [%rd0];
    foo.bar.unknown %f1, %f0;
    ret;
}
)PTX";

    cumetal::ptx::LowerToMetalOptions opts_unsup;
    opts_unsup.entry_name = "unsup_generic";
    const auto r_unsup = cumetal::ptx::lower_ptx_to_metal_source(unsup_ptx, opts_unsup);
    if (!expect(r_unsup.ok, "unsupported instruction lowering returns ok=true")) return 1;
    if (!expect(!r_unsup.matched, "unsupported instruction not matched by generic emitter")) return 1;

    // Regression: pointer-provenance registers are not MSL variables. A
    // general arithmetic instruction that consumes one must force the LLVM
    // fallback instead of emitting an undeclared vrd* identifier.
    const std::string pointer_arithmetic_ptx = R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry pointer_distance(
    .param .u64 pointer_distance_param_0,
    .param .u64 pointer_distance_param_1
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [pointer_distance_param_0];
    ld.param.u64 %rd1, [pointer_distance_param_1];
    sub.s64 %rd2, %rd1, %rd0;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_pointer_arithmetic;
    opts_pointer_arithmetic.entry_name = "pointer_distance";
    const auto r_pointer_arithmetic =
        cumetal::ptx::lower_ptx_to_metal_source(pointer_arithmetic_ptx,
                                                 opts_pointer_arithmetic);
    if (!expect(r_pointer_arithmetic.ok,
                "pointer arithmetic lowering returns ok for LLVM fallback"))
        return 1;
    if (!expect(!r_pointer_arithmetic.matched,
                "pointer arithmetic does not emit undeclared MSL registers"))
        return 1;

    // ── Test 5: unary math intrinsics (sqrt, ex2, lg2, rsqrt) in generic emitter ──
    const std::string math_ptx = R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry math_kernel(
    .param .u64 math_kernel_param_0,
    .param .u64 math_kernel_param_1,
    .param .u32 math_kernel_param_2
) {
    .reg .u64  %rd<4>;
    .reg .f32  %f<4>;
    .reg .u32  %r<8>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [math_kernel_param_0];
    ld.param.u64 %rd1, [math_kernel_param_1];
    ld.param.u32 %r0,  [math_kernel_param_2];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;

    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    cvt.u64.u32 %rd2, %r4;
    shl.b64     %rd2, %rd2, 2;
    add.u64     %rd2, %rd0, %rd2;
    ld.global.f32 %f0, [%rd2];

    sqrt.rn.f32      %f1, %f0;
    rsqrt.approx.f32 %f2, %f1;
    ex2.approx.f32   %f3, %f0;

    cvt.u64.u32 %rd3, %r4;
    shl.b64     %rd3, %rd3, 2;
    add.u64     %rd3, %rd1, %rd3;
    st.global.f32 [%rd3], %f3;

DONE:
    ret;
}
)PTX";

    cumetal::ptx::LowerToMetalOptions opts_math;
    opts_math.entry_name = "math_kernel";
    const auto r_math = cumetal::ptx::lower_ptx_to_metal_source(math_ptx, opts_math);
    if (!expect(r_math.ok, "math_kernel lowering ok")) return 1;
    if (!expect(r_math.matched, "math_kernel matched by generic emitter")) return 1;
    if (!expect(contains(r_math.metal_source, "sqrt(vf0)"), "sqrt emitted")) return 1;
    if (!expect(contains(r_math.metal_source, "rsqrt(vf1)"), "rsqrt emitted")) return 1;
    if (!expect(contains(r_math.metal_source, "exp2(vf0)"), "ex2 → exp2 emitted")) return 1;
    if (!expect(contains(r_math.metal_source, "math_kernel_param_1[gid]"),
                "math_kernel global store to param_1"))
        return 1;

    // ── Test: known-wrong passthru bodies are unconditionally refused ────────
    const std::string rope_ptx = R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry rope_norm_f32(
    .param .u64 rope_norm_f32_param_0,
    .param .u64 rope_norm_f32_param_1
) {
    mov.u32 %r0, %tid.x;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_rope;
    opts_rope.entry_name = "rope_norm_f32";
    opts_rope.allow_workload_specializations = true;
    const auto r_rope = cumetal::ptx::lower_ptx_to_metal_source(rope_ptx, opts_rope);
    if (!expect(r_rope.ok, "unsupported rope lowering is classified")) return 1;
    if (!expect(!r_rope.matched,
                "known-wrong rope passthru cannot be selected even with specializations"))
        return 1;
    if (!expect(!r_rope.warnings.empty() &&
                    contains(r_rope.warnings.front(), "known-incorrect"),
                "rope refusal explains that the old template was incorrect"))
        return 1;

    // ── Test: a genuine kernel is NOT flagged approximate ────────────────────
    // encoder_forward_kernel3 is a real llm.c lowering — it must match without
    // the approximate flag so the runtime uses it normally.
    const std::string encoder_ptx = R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry encoder_forward_kernel3(
    .param .u64 encoder_forward_kernel3_param_0,
    .param .u64 encoder_forward_kernel3_param_1
) {
    mov.u32 %r0, %tid.x;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_enc;
    opts_enc.entry_name = "encoder_forward_kernel3";
    opts_enc.allow_workload_specializations = true;
    const auto r_enc = cumetal::ptx::lower_ptx_to_metal_source(encoder_ptx, opts_enc);
    if (!expect(r_enc.ok, "encoder kernel lowering ok")) return 1;
    if (!expect(r_enc.matched, "encoder kernel matched by direct-MSL emitter")) return 1;
    if (!expect(!r_enc.approximate, "real encoder kernel not flagged approximate")) return 1;
    if (!expect(r_enc.lowering_kind == cumetal::ptx::MetalLoweringKind::kSpecializedMsl,
                "encoder provenance is specialized_msl"))
        return 1;

    // A recognized name is not authority to replace the kernel body. When
    // generic lowering declines, workload substitution must remain disabled
    // unless the caller opted in explicitly above.
    cumetal::ptx::LowerToMetalOptions opts_enc_default;
    opts_enc_default.entry_name = "encoder_forward_kernel3";
    const auto r_enc_default =
        cumetal::ptx::lower_ptx_to_metal_source(encoder_ptx, opts_enc_default);
    if (!expect(r_enc_default.ok && !r_enc_default.matched,
                "name-matched workload body is disabled by default"))
        return 1;
    if (!expect(r_enc_default.lowering_kind == cumetal::ptx::MetalLoweringKind::kNone,
                "disabled workload substitution reports no lowering"))
        return 1;

    // ── Regression: k_bin_bcast op_addff must ADD, op_mulff must MUL ──────────
    // The op tag lives in the PTX .entry name (the parser derives entry_name from
    // it, not from opts). A single shared template once hardcoded `*` for both,
    // turning every offloaded residual add into a multiply (token salad).
    const auto bcast_ptx = [](const char* op) {
        return std::string(R"PTX(
.version 8.0
.target sm_90
.address_size 64
.visible .entry k_bin_bcast_)PTX") + op + R"PTX((
    .param .u64 src0,
    .param .u64 src1
) {
    mov.u32 %r0, %tid.x;
    ret;
}
)PTX";
    };

    cumetal::ptx::LowerToMetalOptions opts_add;
    opts_add.entry_name = "k_bin_bcast_op_addff";
    opts_add.allow_workload_specializations = true;
    const auto r_add = cumetal::ptx::lower_ptx_to_metal_source(bcast_ptx("op_addff"), opts_add);
    if (!expect(r_add.ok, "op_addff lowering ok")) return 1;
    if (!expect(r_add.matched, "op_addff matched by direct-MSL emitter")) return 1;
    if (!expect(!r_add.approximate, "op_addff is a real kernel, not approximate")) return 1;
    if (!expect(contains(r_add.metal_source, "result = result + v1"),
                "op_addff emits ADD (result + v1), not multiply"))
        return 1;

    cumetal::ptx::LowerToMetalOptions opts_mul;
    opts_mul.entry_name = "k_bin_bcast_op_mulff";
    opts_mul.allow_workload_specializations = true;
    const auto r_mul = cumetal::ptx::lower_ptx_to_metal_source(bcast_ptx("op_mulff"), opts_mul);
    if (!expect(r_mul.ok, "op_mulff lowering ok")) return 1;
    if (!expect(r_mul.matched, "op_mulff matched by direct-MSL emitter")) return 1;
    if (!expect(!r_mul.approximate, "op_mulff is a real kernel, not approximate")) return 1;
    if (!expect(contains(r_mul.metal_source, "result = result * v1"),
                "op_mulff emits MUL (result * v1)"))
        return 1;

    // ── Regression: GGML RMS norm preserves its 3D/strided ABI ─────────────
    const std::string rms_ptx = R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry rms_norm_f32(
    .param .u64 src,
    .param .u64 dst
) {
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_rms;
    opts_rms.entry_name = "rms_norm_f32";
    opts_rms.allow_workload_specializations = true;
    const auto r_rms =
        cumetal::ptx::lower_ptx_to_metal_source(rms_ptx, opts_rms);
    if (!expect(r_rms.ok && r_rms.matched, "GGML RMS norm matched")) return 1;
    if (!expect(!r_rms.approximate, "GGML RMS norm is exact, not approximate"))
        return 1;
    if (!expect(contains(r_rms.metal_source,
                         "(size_t)sample * stride_sample"),
                "RMS source uses sample/channel/row strides"))
        return 1;
    if (!expect(contains(r_rms.metal_source,
                         "* nrows + row)"),
                "RMS destination uses dense 3D row indexing"))
        return 1;
    if (!expect(!contains(r_rms.metal_source,
                          "dst + (size_t)row * stride_row"),
                "RMS destination does not reuse a non-contiguous source stride"))
        return 1;
    if (!expect(contains(r_rms.metal_source,
                         "row % mul_nrows_packed.z"),
                "fused RMS multiply honors broadcast row shape"))
        return 1;
    if (!expect(contains(r_rms.metal_source,
                         "(uint)i % mul_ncols_packed.z"),
                "fused RMS multiply honors broadcast column shape"))
        return 1;
    if (!expect(contains(r_rms.metal_source, "simd_sum(partial)"),
                "RMS uses native 32-lane SIMD reduction"))
        return 1;
    if (!expect(contains(r_rms.metal_source,
                         "threadgroup float shared[32]"),
                "RMS stores one subtotal per SIMD group"))
        return 1;

    // ── Regression: GGML float gated-SiLU is lowered exactly ───────────────
    const std::string silu_name =
        "_ZL21unary_gated_op_kernelIXadL_ZL7op_silufEEfEvPKT0_S2_PS0_xxxx";
    const std::string silu_ptx = std::string(R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry )PTX") + silu_name + R"PTX((
    .param .u64 x,
    .param .u64 gate,
    .param .u64 dst,
    .param .u64 k,
    .param .u64 n,
    .param .u64 o0,
    .param .u64 o1
) {
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_silu;
    opts_silu.entry_name = silu_name;
    opts_silu.allow_workload_specializations = true;
    const auto r_silu =
        cumetal::ptx::lower_ptx_to_metal_source(silu_ptx, opts_silu);
    if (!expect(r_silu.ok && r_silu.matched, "gated-SiLU lowering matched"))
        return 1;
    if (!expect(!r_silu.approximate, "gated-SiLU lowering is exact"))
        return 1;
    if (!expect(contains(r_silu.metal_source, "row * o0 + lane"),
                "gated-SiLU honors the source row stride"))
        return 1;
    if (!expect(contains(r_silu.metal_source, "exp(-value)"),
                "gated-SiLU applies the sigmoid"))
        return 1;
    if (!expect(contains(r_silu.metal_source, "gate[j1]"),
                "gated-SiLU multiplies by the gate"))
        return 1;

    // ── Regression: observed SmolLM2 forward RoPE is exact ─────────────────
    const std::string rope_exact_name =
        "_ZL9rope_normILb1ELb0EfDF16_EvPKT1_PT2_iiiiiiiiiiPKifff"
        "14rope_corr_dimsfPKfPKxi";
    const std::string rope_exact_ptx = std::string(R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry )PTX") + rope_exact_name + R"PTX((
    .param .u64 src,
    .param .u64 dst
) {
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_rope_exact;
    opts_rope_exact.entry_name = rope_exact_name;
    opts_rope_exact.allow_workload_specializations = true;
    const auto r_rope_exact =
        cumetal::ptx::lower_ptx_to_metal_source(rope_exact_ptx,
                                                opts_rope_exact);
    if (!expect(r_rope_exact.ok && r_rope_exact.matched,
                "observed forward RoPE lowering matched"))
        return 1;
    if (!expect(!r_rope_exact.approximate,
                "observed forward RoPE lowering is exact"))
        return 1;
    if (!expect(contains(r_rope_exact.metal_source, "pow(theta_scale"),
                "RoPE applies dimension-dependent frequency"))
        return 1;
    if (!expect(contains(r_rope_exact.metal_source,
                         "x0 * cosine - x1 * sine"),
                "RoPE rotates each adjacent pair"))
        return 1;
    if (!expect(contains(r_rope_exact.metal_source, "device half* dst"),
                "RoPE selects the half-output ABI"))
        return 1;

    // ── Regression: exact forward GPT-NeoX RoPE ABI matching ──────────────
    const std::string rope_neox_f32_name =
        "_ZL9rope_neoxILb1ELb0EffEvPKT1_PT2_iiiiiiiiiiPKifff"
        "14rope_corr_dimsfPKfPKxi";
    const std::string rope_neox_f16_name =
        "_ZL9rope_neoxILb1ELb0EfDF16_EvPKT1_PT2_iiiiiiiiiiPKifff"
        "14rope_corr_dimsfPKfPKxi";
    const auto lower_named_rope_neox = [](const std::string& name) {
        const std::string ptx = std::string(R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry )PTX") + name + R"PTX((
    .param .u64 src,
    .param .u64 dst
) {
    ret;
}
)PTX";
        cumetal::ptx::LowerToMetalOptions options;
        options.entry_name = name;
        options.allow_workload_specializations = true;
        return cumetal::ptx::lower_ptx_to_metal_source(ptx, options);
    };
    const auto r_rope_neox_f32 = lower_named_rope_neox(rope_neox_f32_name);
    if (!expect(r_rope_neox_f32.ok && r_rope_neox_f32.matched,
                "forward no-FF float GPT-NeoX RoPE matched"))
        return 1;
    if (!expect(!r_rope_neox_f32.approximate,
                "forward no-FF float GPT-NeoX RoPE is exact"))
        return 1;
    if (!expect(contains(r_rope_neox_f32.metal_source,
                         "src[ix + n_dims / 2]"),
                "GPT-NeoX RoPE pairs lower and upper dimension halves"))
        return 1;
    if (!expect(contains(r_rope_neox_f32.metal_source, "device float* dst"),
                "GPT-NeoX RoPE selects float output"))
        return 1;

    const auto r_rope_neox_f16 = lower_named_rope_neox(rope_neox_f16_name);
    if (!expect(r_rope_neox_f16.ok && r_rope_neox_f16.matched,
                "forward no-FF half-output GPT-NeoX RoPE matched"))
        return 1;
    if (!expect(!r_rope_neox_f16.approximate,
                "forward no-FF half-output GPT-NeoX RoPE is exact"))
        return 1;
    if (!expect(contains(r_rope_neox_f16.metal_source, "device half* dst"),
                "GPT-NeoX RoPE selects half output"))
        return 1;

    const std::array<std::string, 3> unsupported_rope_neox_names = {
        "_ZL9rope_neoxILb0ELb0EffEvPKT1_PT2_iiiiiiiiiiPKifff"
        "14rope_corr_dimsfPKfPKxi",
        "_ZL9rope_neoxILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiPKifff"
        "14rope_corr_dimsfPKfPKxi",
        "_ZL9rope_neoxILb1ELb0EDF16_DF16_EvPKT1_PT2_iiiiiiiiiiPKifff"
        "14rope_corr_dimsfPKfPKxi",
    };
    for (const std::string& unsupported_name : unsupported_rope_neox_names) {
        const auto unsupported = lower_named_rope_neox(unsupported_name);
        if (!expect(unsupported.ok && !unsupported.matched,
                    "unsupported GPT-NeoX RoPE is refused"))
            return 1;
        if (!expect(!unsupported.warnings.empty(),
                    "unsupported GPT-NeoX RoPE carries a refusal diagnostic"))
            return 1;
    }

    // ── Regression: GGML Q8_0 conversion is a real dequantizer ──────────────
    const std::string q8_ptx = R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry dequantize_block_q8_0_f16(
    .param .u64 src,
    .param .u64 dst,
    .param .u64 k
) {
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_q8;
    opts_q8.entry_name = "dequantize_block_q8_0_f16";
    opts_q8.allow_workload_specializations = true;
    const auto r_q8 = cumetal::ptx::lower_ptx_to_metal_source(q8_ptx, opts_q8);
    if (!expect(r_q8.ok && r_q8.matched, "Q8_0 f16 dequantizer matched")) return 1;
    if (!expect(!r_q8.approximate, "Q8_0 f16 dequantizer is not a passthru stub")) return 1;
    if (!expect(contains(r_q8.metal_source, "bytes_per_block = 34"),
                "Q8_0 dequantizer uses the packed 34-byte block layout"))
        return 1;
    if (!expect(contains(r_q8.metal_source, "float(scale) * float(quant)"),
                "Q8_0 dequantizer applies the block scale"))
        return 1;

    // ── Regression: GGML Q6_K packed layout is dequantized exactly ────────
    const std::string q6_name =
        "_ZL21dequantize_block_q6_KIDF16_EvPKvPT_";
    const std::string q6_ptx = std::string(R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry )PTX") + q6_name + R"PTX((
    .param .u64 src,
    .param .u64 dst
) {
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_q6;
    opts_q6.entry_name = q6_name;
    opts_q6.allow_workload_specializations = true;
    const auto r_q6 = cumetal::ptx::lower_ptx_to_metal_source(q6_ptx, opts_q6);
    if (!(r_q6.ok && r_q6.matched)) {
        std::fprintf(stderr,
                     "Q6_K diagnostic: ok=%d matched=%d entry='%s' error='%s'\n",
                     r_q6.ok ? 1 : 0, r_q6.matched ? 1 : 0,
                     r_q6.entry_name.c_str(), r_q6.error.c_str());
        if (!expect(false, "Q6_K f16 dequantizer matched")) return 1;
    }
    if (!expect(!r_q6.approximate, "Q6_K f16 dequantizer is exact")) return 1;
    if (!expect(contains(r_q6.metal_source, "bytes_per_block = 210"),
                "Q6_K dequantizer uses the packed 210-byte block layout"))
        return 1;
    if (!expect(contains(r_q6.metal_source, "scales_offset = 192"),
                "Q6_K dequantizer reads signed per-group scales"))
        return 1;
    if (!expect(contains(r_q6.metal_source, "delta_offset = 208"),
                "Q6_K dequantizer reads the trailing half super-scale"))
        return 1;
    if (!expect(contains(r_q6.metal_source, "float(q3)"),
                "Q6_K dequantizer reconstructs all four 6-bit values per lane"))
        return 1;

    // ── Regression: GGML strided f32/f16 conversion keeps its ABI ──────────
    const auto convert_ptx = [](const std::string& entry) {
        return std::string(R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry )PTX") + entry + R"PTX((
    .param .u64 src,
    .param .u64 dst,
    .param .u64 ne00,
    .param .u64 ne01,
    .param .u64 ne0203,
    .param .align 4 .b8 ne02_fd[12],
    .param .u64 s01,
    .param .u64 s02,
    .param .u64 s03
) {
    ret;
}
)PTX";
    };
    const std::string f32_f16_name =
        "_ZL13convert_unaryIfDF16_EvPKvPT0_xxx5uint3xxx";
    cumetal::ptx::LowerToMetalOptions opts_f32_f16;
    opts_f32_f16.entry_name = f32_f16_name;
    opts_f32_f16.allow_workload_specializations = true;
    const auto r_f32_f16 =
        cumetal::ptx::lower_ptx_to_metal_source(convert_ptx(f32_f16_name),
                                                 opts_f32_f16);
    if (!expect(r_f32_f16.ok && r_f32_f16.matched,
                "GGML float-to-half convert matched"))
        return 1;
    if (!expect(!r_f32_f16.approximate,
                "GGML float-to-half convert is not approximate"))
        return 1;
    if (!expect(contains(r_f32_f16.metal_source,
                         "const device float* typed_src"),
                "float-to-half convert reads float"))
        return 1;
    if (!expect(contains(r_f32_f16.metal_source,
                         "device half* typed_dst"),
                "float-to-half convert writes half"))
        return 1;
    if (!expect(contains(r_f32_f16.metal_source,
                         "i03 * s03 + i02 * s02 + i01 * s01 + i00"),
                "convert preserves GGML source strides"))
        return 1;

    const std::string f16_f32_name =
        "_ZL13convert_unaryIDF16_fEvPKvPT0_xxx5uint3xxx";
    cumetal::ptx::LowerToMetalOptions opts_f16_f32;
    opts_f16_f32.entry_name = f16_f32_name;
    opts_f16_f32.allow_workload_specializations = true;
    const auto r_f16_f32 =
        cumetal::ptx::lower_ptx_to_metal_source(convert_ptx(f16_f32_name),
                                                 opts_f16_f32);
    if (!expect(r_f16_f32.ok && r_f16_f32.matched,
                "GGML half-to-float convert matched"))
        return 1;
    if (!expect(!r_f16_f32.approximate,
                "GGML half-to-float convert is not approximate"))
        return 1;
    if (!expect(contains(r_f16_f32.metal_source,
                         "const device half* typed_src"),
                "half-to-float convert reads half"))
        return 1;
    if (!expect(contains(r_f16_f32.metal_source,
                         "device float* typed_dst"),
                "half-to-float convert writes float"))
        return 1;

    // GGML materializes transposed attention-cache views with the general
    // strided scalar-copy kernel. This must preserve all four byte strides;
    // treating it as a flat memcpy corrupts every row after the first.
    const std::string cpy_f16_f16_name =
        "_ZL10cpy_scalarIXadL_ZL12cpy_1_scalarIDF16_DF16_EvPKcPcEEEvS2_S3_"
        "xxxxxxxxxxxxxxx";
    const std::string cpy_f16_f16_ptx = std::string(R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry )PTX") + cpy_f16_f16_name + R"PTX((
    .param .u64 src,
    .param .u64 dst,
    .param .u64 ne,
    .param .u64 ne00,
    .param .u64 ne01,
    .param .u64 ne02,
    .param .u64 nb00,
    .param .u64 nb01,
    .param .u64 nb02,
    .param .u64 nb03,
    .param .u64 ne10,
    .param .u64 ne11,
    .param .u64 ne12,
    .param .u64 nb10,
    .param .u64 nb11,
    .param .u64 nb12,
    .param .u64 nb13
) {
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_cpy_f16_f16;
    opts_cpy_f16_f16.entry_name = cpy_f16_f16_name;
    opts_cpy_f16_f16.allow_workload_specializations = true;
    const auto r_cpy_f16_f16 = cumetal::ptx::lower_ptx_to_metal_source(
        cpy_f16_f16_ptx, opts_cpy_f16_f16);
    if (!expect(r_cpy_f16_f16.ok && r_cpy_f16_f16.matched,
                "GGML half scalar copy matched"))
        return 1;
    if (!expect(!r_cpy_f16_f16.approximate,
                "GGML half scalar copy is exact"))
        return 1;
    if (!expect(contains(r_cpy_f16_f16.metal_source,
                         "i00 * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03"),
                "scalar copy preserves source byte strides"))
        return 1;
    if (!expect(contains(r_cpy_f16_f16.metal_source,
                         "i10 * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13"),
                "scalar copy preserves destination byte strides"))
        return 1;
    if (!expect(contains(r_cpy_f16_f16.metal_source,
                         "reinterpret_cast<device half*>"),
                "half scalar copy uses the encoded template type"))
        return 1;

    if (!expect(r_math.lowering_kind == cumetal::ptx::MetalLoweringKind::kGenericPtx,
                "ordinary math kernel provenance is generic_ptx"))
        return 1;

    // A PTX register may be reassigned to a different pointer base within one
    // entry — ordinary in nvcc output. Address classification must be resolved at
    // each use, not from one map per entry, or every access retargets to the last
    // base assigned anywhere in the kernel. Here %rd3 addresses param_in for the
    // load and param_out for the store; collapsing them yields
    // `param_out[gid] = -param_out[gid]`, silently dropping param_in.
    const std::string reused_base_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64

.visible .entry negate_reused_base(
    .param .u64 param_in,
    .param .u64 param_out
) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<3>;
    .reg .u32 %r<5>;

    ld.param.u64 %rd0, [param_in];
    ld.param.u64 %rd1, [param_out];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;

    cvt.u64.u32 %rd2, %r4;
    shl.b64     %rd2, %rd2, 2;

    add.u64     %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];

    neg.f32 %f1, %f0;

    add.u64     %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f1;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions opts_reused_base;
    opts_reused_base.entry_name = "negate_reused_base";
    const auto r_reused_base =
        cumetal::ptx::lower_ptx_to_metal_source(reused_base_ptx, opts_reused_base);
    if (!expect(r_reused_base.ok && r_reused_base.matched,
                "register reused across pointer bases still matches"))
        return 1;
    if (!expect(contains(r_reused_base.metal_source, "= param_in[gid]"),
                "reused-base load reads the input parameter"))
        return 1;
    if (!expect(contains(r_reused_base.metal_source, "param_out[gid] ="),
                "reused-base store writes the output parameter"))
        return 1;
    if (!expect(!contains(r_reused_base.metal_source, "= param_out[gid]"),
                "reused-base load is not retargeted to the store's base"))
        return 1;

    // A float2 element is represented by scalar PTX loads/stores at byte
    // offsets 0 and 4 from a gid*8 derived pointer. The MSL emitter must retain
    // both the byte stride and the per-access displacement.
    const std::string vector_stride_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry vector_stride(
    .param .u64 param_in,
    .param .u64 param_out
) {
    .reg .u64 %rd<5>;
    .reg .f32 %f<4>;
    .reg .u32 %r<5>;

    ld.param.u64 %rd0, [param_in];
    ld.param.u64 %rd1, [param_out];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    mul.wide.u32 %rd2, %r4, 8;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    ld.global.f32 %f1, [%rd3+4];
    add.u64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f0;
    st.global.f32 [%rd4+4], %f1;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions vector_stride_options;
    vector_stride_options.entry_name = "vector_stride";
    const auto vector_stride = cumetal::ptx::lower_ptx_to_metal_source(
        vector_stride_ptx, vector_stride_options);
    if (!expect(vector_stride.ok && vector_stride.matched,
                "float2-shaped scalar PTX lowers through direct Metal"))
        return 1;
    if (!expect(contains(vector_stride.metal_source, "param_in[gid * 2]") &&
                    contains(vector_stride.metal_source, "param_in[gid * 2 + 1]") &&
                    contains(vector_stride.metal_source, "param_out[gid * 2]") &&
                    contains(vector_stride.metal_source, "param_out[gid * 2 + 1]"),
                "global memory lowering preserves byte stride and displacement"))
        return 1;

    // Real PTX must beat the name-matched specialization table.
    //
    // lower_ptx_to_metal_source used to consult the hardcoded llm.c/GGML name table *before*
    // attempting generic translation, so any kernel whose name merely contained one of those
    // substrings had its real body replaced by a canned implementation. This kernel is named
    // `gelu_forward_kernel_mine` -- it matches the `gelu_forward_kernel` entry -- but it doubles
    // its input rather than computing GELU. Generic translation can lower it, so generic must
    // win. The equivalent defect on the LLVM path silently miscompiled real kernels; see
    // docs/known-gaps.md.
    const std::string colliding_name_ptx = R"PTX(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gelu_forward_kernel_mine(
  .param .u64 param_in,
  .param .u64 param_out
)
{
  .reg .b64 %rd<12>;
  .reg .b32 %r<8>;
  .reg .f32 %f<8>;
  ld.param.u64 %rd0, [param_in];
  ld.param.u64 %rd1, [param_out];
  cvta.to.global.u64 %rd2, %rd0;
  cvta.to.global.u64 %rd3, %rd1;
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mad.lo.s32 %r4, %r2, %r3, %r1;
  mul.wide.u32 %rd4, %r4, 4;
  add.s64 %rd5, %rd2, %rd4;
  add.s64 %rd6, %rd3, %rd4;
  ld.global.f32 %f1, [%rd5];
  add.f32 %f2, %f1, %f1;
  st.global.f32 [%rd6], %f2;
  ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions colliding_options;
    colliding_options.entry_name = "gelu_forward_kernel_mine";
    const auto colliding =
        cumetal::ptx::lower_ptx_to_metal_source(colliding_name_ptx, colliding_options);
    if (!expect(colliding.ok && colliding.matched, "colliding-name kernel lowers"))
        return 1;
    if (!expect(colliding.lowering_kind == cumetal::ptx::MetalLoweringKind::kGenericPtx,
                "colliding-name kernel uses generic translation, not the specialization table"))
        return 1;
    // GELU's tanh approximation constant. Its presence would mean the template supplied the body.
    if (!expect(!contains(colliding.metal_source, "0.7978845608"),
                "entry name must not substitute a GELU body for unrelated PTX"))
        return 1;
    if (!expect(!contains(colliding.metal_source, "tanh"),
                "colliding-name kernel emits no GELU tanh term"))
        return 1;

    // Same guard, swept across the entry names most likely to collide with a user's own kernel.
    //
    // The specialization table matches by substring, and an audit of all 67 of its patterns found
    // several that are ordinary words rather than project-specific identifiers: "silu", "cpy_",
    // "q5_0", "flash_attn", "rms_norm_f32", "rope_norm". A kernel merely *containing* one of those
    // is not unusual. Each name below is paired with PTX that doubles its input, so if the table
    // ever regains priority over real translation the lowering kind flips and this fails.
    static const char* const kCollidingNames[] = {
        "my_silu_kernel",       // "silu"
        "my_cpy_helper",        // "cpy_"
        "q5_0_probe",           // "q5_0"
        "flash_attn_probe",     // "flash_attn"
        "rms_norm_f32_probe",   // "rms_norm_f32"
        "rope_norm_probe",      // "rope_norm"
        "adamw_kernel2_probe",  // "adamw_kernel2"
    };

    for (const char* name : kCollidingNames) {
        std::string ptx =
            ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry ";
        ptx += name;
        ptx +=
            "(\n"
            "  .param .u64 param_in,\n"
            "  .param .u64 param_out\n"
            ")\n"
            "{\n"
            "  .reg .b64 %rd<12>;\n"
            "  .reg .b32 %r<8>;\n"
            "  .reg .f32 %f<8>;\n"
            "  ld.param.u64 %rd0, [param_in];\n"
            "  ld.param.u64 %rd1, [param_out];\n"
            "  cvta.to.global.u64 %rd2, %rd0;\n"
            "  cvta.to.global.u64 %rd3, %rd1;\n"
            "  mov.u32 %r1, %tid.x;\n"
            "  mov.u32 %r2, %ctaid.x;\n"
            "  mov.u32 %r3, %ntid.x;\n"
            "  mad.lo.s32 %r4, %r2, %r3, %r1;\n"
            "  mul.wide.u32 %rd4, %r4, 4;\n"
            "  add.s64 %rd5, %rd2, %rd4;\n"
            "  add.s64 %rd6, %rd3, %rd4;\n"
            "  ld.global.f32 %f1, [%rd5];\n"
            "  add.f32 %f2, %f1, %f1;\n"
            "  st.global.f32 [%rd6], %f2;\n"
            "  ret;\n"
            "}\n";

        cumetal::ptx::LowerToMetalOptions sweep_options;
        sweep_options.entry_name = name;
        const auto swept = cumetal::ptx::lower_ptx_to_metal_source(ptx, sweep_options);

        std::string label = std::string("colliding name '") + name +
                            "' uses generic translation, not the specialization table";
        if (!expect(swept.ok && swept.matched &&
                        swept.lowering_kind == cumetal::ptx::MetalLoweringKind::kGenericPtx,
                    label.c_str())) {
            return 1;
        }
        // An approximate stub silently returns wrong data, so it must never be selected for a
        // kernel whose real body translated cleanly.
        std::string approx_label =
            std::string("colliding name '") + name + "' is not flagged approximate";
        if (!expect(!swept.approximate, approx_label.c_str())) {
            return 1;
        }
    }

    // Clang emits ordinary C `int*` loads/stores as untyped `.b32` memory
    // operations. The typed arithmetic consuming/producing those registers is
    // the pointee-type evidence. Defaulting `.b32` to float caused issue #5:
    // a correctly dispatched 2-block integer vector add returned all zeros.
    const std::string int_b32_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry add_int_b32(
    .param .u64 .ptr .align 1 a,
    .param .u64 .ptr .align 1 b,
    .param .u64 .ptr .align 1 c,
    .param .u32 n
) {
    .reg .pred %p<2>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<11>;
    ld.param.b64 %rd4, [a];
    ld.param.b64 %rd5, [c];
    cvta.to.global.u64 %rd6, %rd5;
    ld.param.b64 %rd7, [b];
    cvta.to.global.u64 %rd8, %rd7;
    cvta.to.global.u64 %rd9, %rd4;
    ld.param.b32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra DONE;
    mul.wide.s32 %rd10, %r5, 4;
    add.s64 %rd1, %rd6, %rd10;
    add.s64 %rd2, %rd8, %rd10;
    add.s64 %rd3, %rd9, %rd10;
    ld.global.b32 %r6, [%rd3];
    ld.global.b32 %r7, [%rd2];
    add.s32 %r8, %r7, %r6;
    st.global.b32 [%rd1], %r8;
DONE:
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions int_b32_options;
    int_b32_options.entry_name = "add_int_b32";
    const auto int_b32 =
        cumetal::ptx::lower_ptx_to_metal_source(int_b32_ptx, int_b32_options);
    if (!expect(int_b32.ok && int_b32.matched,
                "integer .b32 vector add lowers through the generic emitter"))
        return 1;
    if (!expect(contains(int_b32.metal_source, "device int* a") &&
                    contains(int_b32.metal_source, "device int* b") &&
                    contains(int_b32.metal_source, "device int* c"),
                "typed s32 dataflow maps .b32 pointer parameters to int"))
        return 1;
    if (!expect(contains(int_b32.metal_source, "int vr6 = a[gid]") &&
                    contains(int_b32.metal_source, "int vr7 = b[gid]") &&
                    contains(int_b32.metal_source, "int vr8 = (int)(vr7) + (int)(vr6)"),
                "integer .b32 loads and arithmetic remain integer"))
        return 1;

    // Negative guard: `.b32` itself must not be treated as integer. Optimized
    // PTX also carries floats in `%r` bit registers, and typed f32 consumers
    // must keep those pointer parameters floating-point.
    std::string float_b32_ptx = int_b32_ptx;
    const auto replace_all = [](std::string* text,
                                const std::string& from,
                                const std::string& to) {
        std::size_t pos = 0;
        while ((pos = text->find(from, pos)) != std::string::npos) {
            text->replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all(&float_b32_ptx, "add_int_b32", "add_float_b32");
    replace_all(&float_b32_ptx, "add.s32 %r8", "add.f32 %r8");
    cumetal::ptx::LowerToMetalOptions float_b32_options;
    float_b32_options.entry_name = "add_float_b32";
    const auto float_b32 =
        cumetal::ptx::lower_ptx_to_metal_source(float_b32_ptx, float_b32_options);
    if (!expect(float_b32.ok && float_b32.matched,
                "floating-point .b32 vector add lowers through the generic emitter"))
        return 1;
    if (!expect(contains(float_b32.metal_source, "device float* a") &&
                    contains(float_b32.metal_source, "device float* b") &&
                    contains(float_b32.metal_source, "device float* c"),
                "typed f32 dataflow maps .b32 pointer parameters to float"))
        return 1;

    // With no typed consumer or producer, `.b32` is genuinely ambiguous.
    // Refuse generic MSL synthesis instead of silently guessing a pointee type.
    std::string ambiguous_b32_ptx = int_b32_ptx;
    replace_all(&ambiguous_b32_ptx, "add_int_b32", "copy_ambiguous_b32");
    replace_all(&ambiguous_b32_ptx, "ld.global.b32 %r7, [%rd2];\n    add.s32 %r8, %r7, %r6;",
                "mov.b32 %r8, %r6;");
    cumetal::ptx::LowerToMetalOptions ambiguous_b32_options;
    ambiguous_b32_options.entry_name = "copy_ambiguous_b32";
    const auto ambiguous_b32 = cumetal::ptx::lower_ptx_to_metal_source(
        ambiguous_b32_ptx, ambiguous_b32_options);
    if (!expect(ambiguous_b32.ok && !ambiguous_b32.matched,
                "untyped .b32 memory dataflow falls back instead of guessing"))
        return 1;

    // ── Regression: float temporaries held in .b32 %r registers ─────────────
    // Optimized clang PTX keeps floats in `.b32 %rN`. Typing `neg.f32` /
    // `fma.rn.f32` results from the *register spelling* emitted `uint vrN`,
    // which truncated every intermediate (and clamped negatives to 0) --
    // silently wrong answers, not a compile failure. The instruction suffix is
    // authoritative. Found by demos/diffusion, whose DDPM update step is
    // exactly this shape.
    const std::string fma_b32_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry ddpm_step(
    .param .u64 .ptr .align 1 ddpm_step_param_0,
    .param .u64 .ptr .align 1 ddpm_step_param_1,
    .param .f32 ddpm_step_param_2,
    .param .f32 ddpm_step_param_3,
    .param .u32 ddpm_step_param_4
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;

    ld.param.b64 %rd4, [ddpm_step_param_0];
    cvta.to.global.u64 %rd1, %rd4;
    ld.param.b64 %rd5, [ddpm_step_param_1];
    cvta.to.global.u64 %rd2, %rd5;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    ld.param.b32 %r7, [ddpm_step_param_4];
    mov.u32 %r8, %tid.x;
    mad.lo.s32 %r1, %r5, %r6, %r8;
    setp.ge.s32 %p1, %r1, %r7;
    @%p1 bra $L__BB0_2;
    ld.param.b32 %r3, [ddpm_step_param_3];
    ld.param.b32 %r2, [ddpm_step_param_2];
    mul.wide.s32 %rd6, %r1, 4;
    add.s64 %rd7, %rd1, %rd6;
    ld.global.b32 %r9, [%rd7];
    neg.f32 %r10, %r2;
    fma.rn.f32 %r11, %r10, %r9, %r3;
    st.global.b32 [%rd7], %r11;
$L__BB0_2:
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions fma_b32_options;
    fma_b32_options.entry_name = "ddpm_step";
    const auto fma_b32 =
        cumetal::ptx::lower_ptx_to_metal_source(fma_b32_ptx, fma_b32_options);
    if (!expect(fma_b32.ok && fma_b32.matched,
                "float-in-b32 fma/neg kernel lowers through the generic emitter"))
        return 1;
    if (!expect(!contains(fma_b32.metal_source, "uint vr10") &&
                    !contains(fma_b32.metal_source, "uint vr11"),
                "neg.f32/fma.rn.f32 results are not typed from the .b32 register name"))
        return 1;
    if (!expect(contains(fma_b32.metal_source, "float vr10") &&
                    contains(fma_b32.metal_source, "float vr11"),
                "neg.f32/fma.rn.f32 results are typed float from the instruction suffix"))
        return 1;

    // Clang lowers device printf to vprintf(format-global, packed-local-tuple).
    // This is the shape emitted by the unmodified cuda-samples simplePrintf
    // kernel, including multidimensional grid/block builtins.
    const std::string clang_printf_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf(
    .param .b64 vprintf_param_0,
    .param .b64 vprintf_param_1
);
.global .align 1 .b8 _$_str[24] = {91, 37, 100, 44, 32, 37, 100, 93, 58, 9, 9, 86, 97, 108, 117, 101, 32, 105, 115, 58, 37, 100, 10};
.visible .entry clang_printf(.param .u32 value) {
    .local .align 8 .b8 __local_depot0[16];
    mov.b64 %SPL, __local_depot0;
    cvta.local.u64 %SP, %SPL;
    ld.param.b32 %r1, [value];
    add.u64 %rd1, %SP, 0;
    add.u64 %rd2, %SPL, 0;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %nctaid.x;
    mov.u32 %r4, %ctaid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    mov.u32 %r6, %tid.z;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %ntid.y;
    mov.u32 %r9, %tid.y;
    mov.u32 %r10, %tid.x;
    mad.lo.s32 %r11, %r8, %r6, %r9;
    mad.lo.s32 %r12, %r11, %r7, %r10;
    st.local.v2.b32 [%rd2], {%r5, %r12};
    st.local.b32 [%rd2+8], %r1;
    st.param.b64 [param1], %rd1;
    mov.b64 %rd3, _$_str;
    cvta.global.u64 %rd4, %rd3;
    st.param.b64 [param0], %rd4;
    call.uni (retval0), vprintf, (param0, param1);
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions clang_printf_options;
    clang_printf_options.entry_name = "clang_printf";
    const auto clang_printf = cumetal::ptx::lower_ptx_to_metal_source(
        clang_printf_ptx, clang_printf_options);
    if (!expect(clang_printf.ok && clang_printf.matched,
                "Clang vprintf ABI kernel lowers through direct Metal")) return 1;
    if (!expect(clang_printf.printf_formats.size() == 1 &&
                    clang_printf.printf_formats[0] == "[%d, %d]:\t\tValue is:%d\n",
                "Clang vprintf global format reaches runtime format table")) return 1;
    if (!expect(contains(clang_printf.metal_source, "threadgroups_per_grid") &&
                    contains(clang_printf.metal_source, "thread_position_in_threadgroup") &&
                    contains(clang_printf.metal_source, "threads_per_threadgroup") &&
                    contains(clang_printf.metal_source, "threadgroup_position_in_grid"),
                "multidimensional CUDA builtins map to Metal kernel attributes")) return 1;
    if (!expect(contains(clang_printf.metal_source, "__pfw") &&
                    contains(clang_printf.metal_source, "vr5") &&
                    contains(clang_printf.metal_source, "vr12"),
                "decoded printf values are written to the ring buffer")) return 1;

    // The address of a string literal names a global this emitter does not
    // declare, so the kernel is left to the LLVM path.
    std::string literal_ptx = clang_printf_ptx;
    const std::string stored = "    st.local.b32 [%rd2+8], %r1;\n";
    literal_ptx.replace(literal_ptx.find(stored), stored.size(),
                        "    mov.b64 %rd5, _$_str;\n    cvta.global.u64 %rd6, %rd5;\n"
                        "    st.local.b64 [%rd2+8], %rd6;\n");
    const auto literal_printf =
        cumetal::ptx::lower_ptx_to_metal_source(literal_ptx, clang_printf_options);
    if (!expect(!contains(literal_printf.metal_source, "_$_str"),
                "no Metal source names an undeclared string literal")) return 1;

    // A struct passed to a kernel by value arrives as `.b8 name[N]` and its
    // fields are read at `[name+offset]`. Lowering that to a single scalar made
    // every field alias to the same four bytes, and reading a float field
    // through a `uint` declaration reinterpreted its bit pattern -- 1.001f
    // became 1.07e9. GROMACS's barostat hit exactly this and blew coordinates
    // up to 1e8 nm at the first pressure-coupling step.
    const char* struct_param_ptx = R"PTX(
.visible .entry scale_by_struct(
    .param .u32 scale_by_struct_param_0,
    .param .u64 .ptr .global .align 4 scale_by_struct_param_1,
    .param .align 4 .b8 scale_by_struct_param_2[24]
)
{
    ld.param.u64 %rd1, [scale_by_struct_param_1];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mul.wide.s32 %rd3, %r4, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.param.b32 %r5, [scale_by_struct_param_2];
    ld.param.b32 %r6, [scale_by_struct_param_2+12];
    mov.b32 %f2, %r5;
    mov.b32 %f3, %r6;
    fma.rn.f32 %f4, %f1, %f2, %f3;
    st.global.f32 [%rd4], %f4;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions struct_param_options;
    struct_param_options.entry_name = "scale_by_struct";
    const auto struct_param =
        cumetal::ptx::lower_ptx_to_metal_source(struct_param_ptx, struct_param_options);
    if (!expect(struct_param.ok && struct_param.matched,
                "by-value struct parameter lowers through direct Metal")) return 1;
    if (!expect(contains(struct_param.metal_source, "constant uint* scale_by_struct_param_2"),
                "by-value struct binds its whole payload, not one scalar")) return 1;
    if (!expect(contains(struct_param.metal_source,
                         "as_type<float>(scale_by_struct_param_2[0])") &&
                    contains(struct_param.metal_source,
                             "as_type<float>(scale_by_struct_param_2[3])"),
                "each struct field is read at its own offset, as a float")) return 1;
    // The offset is what distinguishes the fields; if it were dropped both
    // reads would land on word 0 and the kernel would silently use one value
    // for every member.
    if (!expect(!contains(struct_param.metal_source, "scale_by_struct_param_2[1]") &&
                    !contains(struct_param.metal_source, "constant uint& scale_by_struct_param_2"),
                "no field aliases onto the wrong word")) return 1;

    // ── Integer division by a constant (clang -O2 shape for `x / 3`) ─────────
    // mul.hi must keep the upper product half, and shr.u32 must shift
    // logically even though the value came from an `int` declaration. Both
    // were silently wrong: the low product was kept, and the shift was
    // arithmetic, so every quotient was garbage.
    const std::string div_const_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry div3(
	.param .u64 .ptr .align 1 div3_param_0,
	.param .u64 .ptr .align 1 div3_param_1,
	.param .u32 div3_param_2
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<10>;
	.reg .b64 	%rd<8>;
	ld.param.b64 	%rd3, [div3_param_0];
	ld.param.b64 	%rd4, [div3_param_1];
	cvta.to.global.u64 	%rd5, %rd4;
	cvta.to.global.u64 	%rd6, %rd3;
	ld.param.b32 	%r1, [div3_param_2];
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.s32 	%r5, %r2, %r3, %r4;
	setp.ge.s32 	%p1, %r5, %r1;
	@%p1 bra 	$L__BB0_2;
	mul.wide.u32 	%rd7, %r5, 4;
	add.s64 	%rd1, %rd5, %rd7;
	add.s64 	%rd2, %rd6, %rd7;
	ld.global.b32 	%r6, [%rd2];
	mul.hi.s32 	%r7, %r6, 1431655766;
	shr.u32 	%r8, %r7, 31;
	add.s32 	%r9, %r7, %r8;
	st.global.b32 	[%rd1], %r9;
$L__BB0_2:
	ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions div_const_options;
    div_const_options.entry_name = "div3";
    const auto div_const =
        cumetal::ptx::lower_ptx_to_metal_source(div_const_ptx, div_const_options);
    if (!expect(div_const.ok && div_const.matched,
                "division by a constant lowers through direct Metal")) return 1;
    if (!expect(contains(div_const.metal_source, "mulhi((int)(vr6), (int)(1431655766))"),
                "mul.hi.s32 keeps the signed upper product half")) return 1;
    if (!expect(!contains(div_const.metal_source, "vr6 * 1431655766"),
                "mul.hi is not lowered as the low product")) return 1;
    if (!expect(contains(div_const.metal_source, "(uint)(vr7) >> (uint)(31)"),
                "shr.u32 shifts logically regardless of the operand declaration")) return 1;

    // ── Float warp shuffle through a .b32 register ───────────────────────────
    // shfl.sync moves bits. Converting through the destination's register
    // spelling (`(uint)simd_shuffle(float)`) truncated every float reduction.
    const std::string shfl_float_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry shfl(
	.param .u64 .ptr .align 1 shfl_param_0,
	.param .u64 .ptr .align 1 shfl_param_1
)
{
	.reg .b32 	%r<8>;
	.reg .b64 	%rd<8>;
	ld.param.b64 	%rd1, [shfl_param_0];
	ld.param.b64 	%rd2, [shfl_param_1];
	cvta.to.global.u64 	%rd3, %rd2;
	cvta.to.global.u64 	%rd4, %rd1;
	mov.u32 	%r1, %ctaid.x;
	mov.u32 	%r2, %ntid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.s32 	%r4, %r1, %r2, %r3;
	mul.wide.s32 	%rd5, %r4, 4;
	add.s64 	%rd6, %rd4, %rd5;
	ld.global.f32 	%r5, [%rd6];
	shfl.sync.down.b32 	%r6, %r5, 1, 31, -1;
	add.rn.f32 	%r7, %r5, %r6;
	add.s64 	%rd7, %rd3, %rd5;
	st.global.f32 	[%rd7], %r7;
	ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions shfl_float_options;
    shfl_float_options.entry_name = "shfl";
    const auto shfl_float =
        cumetal::ptx::lower_ptx_to_metal_source(shfl_float_ptx, shfl_float_options);
    if (!expect(shfl_float.ok && shfl_float.matched,
                "float shuffle lowers through direct Metal")) return 1;
    if (!expect(!contains(shfl_float.metal_source, "(uint)simd_shuffle"),
                "float shuffle is not value-converted to uint")) return 1;
    if (!expect(contains(shfl_float.metal_source, "decltype(vr5) vr6"),
                "shuffle result keeps its source's type")) return 1;

    // ── Signed compare and not.pred ──────────────────────────────────────────
    const std::string signed_cmp_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry signed_cmp(
	.param .u64 .ptr .align 1 signed_cmp_param_0,
	.param .u64 .ptr .align 1 signed_cmp_param_1
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .b64 	%rd<8>;
	ld.param.b64 	%rd1, [signed_cmp_param_0];
	ld.param.b64 	%rd2, [signed_cmp_param_1];
	cvta.to.global.u64 	%rd3, %rd2;
	cvta.to.global.u64 	%rd4, %rd1;
	mov.u32 	%r1, %ctaid.x;
	mov.u32 	%r2, %ntid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.s32 	%r4, %r1, %r2, %r3;
	mul.wide.s32 	%rd5, %r4, 4;
	add.s64 	%rd6, %rd4, %rd5;
	ld.global.u32 	%r5, [%rd6];
	setp.lt.s32 	%p1, %r5, 0;
	not.pred 	%p2, %p1;
	selp.u32 	%r6, 1, 0, %p2;
	add.s64 	%rd7, %rd3, %rd5;
	st.global.u32 	[%rd7], %r6;
	ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions signed_cmp_options;
    signed_cmp_options.entry_name = "signed_cmp";
    const auto signed_cmp =
        cumetal::ptx::lower_ptx_to_metal_source(signed_cmp_ptx, signed_cmp_options);
    if (!expect(signed_cmp.ok && signed_cmp.matched,
                "signed compare lowers through direct Metal")) return 1;
    if (!expect(contains(signed_cmp.metal_source, "(int)(vr5) < (int)(0)"),
                "setp.lt.s32 compares signed even for a .u32 load")) return 1;
    if (!expect(contains(signed_cmp.metal_source, "bool vp2 = !vp1"),
                "not.pred is a logical negation, not ~bool")) return 1;

    // ── Predicated non-branch instructions are refused ───────────────────────
    // Only guard branches are modeled; any other predicate would be dropped
    // and the instruction would run for every thread.
    std::string predicated_ptx = signed_cmp_ptx;
    const std::string plain_store = "\tst.global.u32 \t[%rd7], %r6;";
    const auto store_at = predicated_ptx.find(plain_store);
    if (!expect(store_at != std::string::npos, "predicated fixture has a store")) return 1;
    predicated_ptx.replace(store_at, plain_store.size(),
                           "\t@%p1 st.global.u32 \t[%rd7], %r6;");
    const auto predicated =
        cumetal::ptx::lower_ptx_to_metal_source(predicated_ptx, signed_cmp_options);
    if (!expect(predicated.ok && !predicated.matched,
                "a predicated store is deferred, not emitted unconditionally")) return 1;

    // ── A guard whose branch does not reach the exit is not an early return ──
    // `if (i < n) {...}` followed by unconditional work: returning early would
    // skip the tail for out-of-range threads.
    std::string tail_ptx = div_const_ptx;
    const std::string exit_label = "$L__BB0_2:\n\tret;";
    const auto label_at = tail_ptx.find(exit_label);
    if (!expect(label_at != std::string::npos, "tail fixture has an exit label")) return 1;
    tail_ptx.replace(label_at, exit_label.size(),
                     "$L__BB0_2:\n\tst.global.b32 \t[%rd5], %r1;\n\tret;");
    const auto tail =
        cumetal::ptx::lower_ptx_to_metal_source(tail_ptx, div_const_options);
    if (!expect(tail.ok, "guarded-tail lowering returns ok")) return 1;
    if (!expect(!tail.matched || !contains(tail.metal_source, ") return;"),
                "a guard is not an early return when work follows its label")) return 1;

    // ── A redefined scalar parameter is not its original value ───────────────
    // `n` is substituted at every use of %r1; an in-place `add %r1, %r1, 1`
    // would otherwise be dropped and the store would write n, not n + 1.
    std::string bumped_ptx = div_const_ptx;
    const std::string final_store = "\tst.global.b32 \t[%rd1], %r9;";
    const auto final_store_at = bumped_ptx.find(final_store);
    if (!expect(final_store_at != std::string::npos, "bump fixture has a store")) return 1;
    bumped_ptx.replace(final_store_at, final_store.size(),
                       "\tadd.s32 \t%r1, %r1, 1;\n\tst.global.b32 \t[%rd1], %r1;");
    const auto bumped = cumetal::ptx::lower_ptx_to_metal_source(bumped_ptx, div_const_options);
    if (!expect(bumped.ok, "redefined-parameter lowering returns ok")) return 1;
    if (!expect(!bumped.matched ||
                    !contains(bumped.metal_source, "div3_param_1[gid] = div3_param_2;"),
                "an in-place update of a scalar parameter is not dropped")) return 1;

    // The gid chain itself may reuse registers (%r0 = ctaid, ctaid*ntid, gid).
    const std::string reused_gid_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry reuse_gid(
    .param .u64 reuse_gid_param_0,
    .param .u64 reuse_gid_param_1
)
{
    .reg .u64 %rd<5>;
    .reg .u32 %r<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [reuse_gid_param_0];
    ld.param.u64 %rd1, [reuse_gid_param_1];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mul.lo.u32 %r0, %r0, %r1;
    mov.u32 %r1, %tid.x;
    add.u32 %r0, %r0, %r1;
    cvt.u64.u32 %rd3, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd0, %rd0, %rd3;
    add.u64 %rd1, %rd1, %rd3;
    ld.global.f32 %f0, [%rd0];
    add.f32 %f1, %f0, %f0;
    st.global.f32 [%rd1], %f1;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions reused_gid_options;
    reused_gid_options.entry_name = "reuse_gid";
    const auto reused_gid =
        cumetal::ptx::lower_ptx_to_metal_source(reused_gid_ptx, reused_gid_options);
    if (!expect(reused_gid.ok && reused_gid.matched,
                "a gid chain that reuses registers still lowers")) return 1;

    // Scoped global accesses (CUB's decoupled look-back descriptors) must be
    // single-copy atomic. The legacy emitters split them into plain accesses,
    // so the legacy backend hands such a kernel to the typed backend, and
    // refuses it, naming why, when the typed backend cannot take it either.
    const auto scoped_ptx = [](const char* access) {
        return std::string(R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry scoped(.param .u64 scoped_param_0)
{
    .reg .u64 %rd<2>;
    .reg .u32 %r<3>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [scoped_param_0];
    cvta.to.global.u64 %rd1, %rd0;
    mov.u32 %r0, 2;
    mov.u32 %r1, 7;
    mov.b16 %h0, 7;
)PTX") + access + R"PTX(
    ret;
}
)PTX";
    };
    cumetal::ptx::LowerToMetalOptions scoped_options;
    scoped_options.entry_name = "scoped";
    const auto scoped_pair = cumetal::ptx::lower_ptx_to_metal_source(
        scoped_ptx("    st.relaxed.gpu.global.v2.u32 [%rd1], {%r0, %r1};"), scoped_options);
    if (!expect(scoped_pair.ok &&
                    scoped_pair.metal_source.find("cm_scoped_store_u64(",
                                                 scoped_pair.metal_source.find(
                                                     "void cm_scoped_store_u64(") + 1) !=
                        std::string::npos,
                "a scoped v2.u32 store lowers through the typed backend as one 64-bit "
                "lock-bank store")) {
        std::fprintf(stderr, "%s\n%s\n", scoped_pair.error.c_str(),
                     scoped_pair.metal_source.c_str());
        return 1;
    }
    const auto scoped_half = cumetal::ptx::lower_ptx_to_metal_source(
        scoped_ptx("    st.relaxed.gpu.global.u16 [%rd1], %h0;"), scoped_options);
    if (!expect(!scoped_half.ok &&
                    scoped_half.error.find("only the typed backend makes atomic") !=
                        std::string::npos,
                "a scoped 16-bit store the typed backend cannot take is refused, not split")) {
        std::fprintf(stderr, "%s\n", scoped_half.error.c_str());
        return 1;
    }

    // Typed-first with legacy fallback: a kernel the typed backend declines
    // (atom.inc has no typed lowering) is served by the legacy backend when
    // the caller allows fallback, and the fallback is reported. Explicit
    // typed selection without fallback keeps the refusal.
    const char* fallback_ptx = R"PTX(
.version 7.0
.target sm_80
.address_size 64
.visible .entry fallback_probe(.param .u64 fallback_param_0, .param .u32 fallback_param_1)
{
    .reg .u64 %rd<3>;
    .reg .u32 %r<3>;
    ld.param.u64 %rd0, [fallback_param_0];
    ld.param.u32 %r0, [fallback_param_1];
    cvta.to.global.u64 %rd1, %rd0;
    atom.global.inc.u32 %r1, [%rd1], %r0;
    ret;
}
)PTX";
    cumetal::ptx::LowerToMetalOptions strict_typed_options;
    strict_typed_options.entry_name = "fallback_probe";
    strict_typed_options.backend = cumetal::ptx::PtxMetalBackend::kCumetalIr;
    const auto strict_typed =
        cumetal::ptx::lower_ptx_to_metal_source(fallback_ptx, strict_typed_options);
    if (!expect(!strict_typed.ok &&
                    strict_typed.error.find("unsupported PTX atomic operation") !=
                        std::string::npos,
                "explicit typed selection refuses atom.inc without fallback")) {
        std::fprintf(stderr, "%s\n", strict_typed.error.c_str());
        return 1;
    }
    cumetal::ptx::LowerToMetalOptions fallback_options = strict_typed_options;
    fallback_options.allow_legacy_fallback = true;
    const auto with_fallback =
        cumetal::ptx::lower_ptx_to_metal_source(fallback_ptx, fallback_options);
    bool fallback_warned = false;
    for (const auto& warning : with_fallback.warnings) {
        fallback_warned |= warning.find("legacy backend used") != std::string::npos;
    }
    if (!expect(with_fallback.ok && fallback_warned &&
                    with_fallback.lowering_kind !=
                        cumetal::ptx::MetalLoweringKind::kGenericCumetalIr,
                "typed decline with fallback is served and reported as legacy")) {
        std::fprintf(stderr, "%s\n", with_fallback.error.c_str());
        return 1;
    }
    // The fallback must never resurrect a non-atomic lowering for scoped
    // accesses: the legacy path routes those back to the typed backend, so
    // the refusal survives even with fallback allowed.
    cumetal::ptx::LowerToMetalOptions scoped_fallback_options;
    scoped_fallback_options.entry_name = "scoped";
    scoped_fallback_options.backend = cumetal::ptx::PtxMetalBackend::kCumetalIr;
    scoped_fallback_options.allow_legacy_fallback = true;
    const auto scoped_fallback = cumetal::ptx::lower_ptx_to_metal_source(
        scoped_ptx("    st.relaxed.gpu.global.u16 [%rd1], %h0;"),
        scoped_fallback_options);
    if (!expect(!scoped_fallback.ok &&
                    (scoped_fallback.error.find("only the typed backend makes atomic") !=
                         std::string::npos ||
                     scoped_fallback.error.find("scoped PTX store") != std::string::npos),
                "scoped store stays refused even with legacy fallback allowed")) {
        std::fprintf(stderr, "%s\n", scoped_fallback.error.c_str());
        return 1;
    }

    std::printf("PASS: ptx lower-to-metal unit tests\n");
    return 0;
}
