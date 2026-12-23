#include "cumetal/common/kernel_abi.h"
#include "cumetal/ir/nvvm_importer.h"
#include "cumetal/metal/lower_to_msl.h"

#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>

namespace {

bool expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        return false;
    }
    return true;
}

bool has_duplicate_ssa_declaration(const std::string& source) {
    std::istringstream lines(source);
    std::unordered_set<std::string> declarations;
    std::string line;
    while (std::getline(lines, line)) {
        const bool top_level_statement = line.starts_with("    ") &&
                                         !line.starts_with("        ");
        const bool ssa_declaration = top_level_statement && line.ends_with(';') &&
                                     line.find(" v") != std::string::npos &&
                                     line.find('=') == std::string::npos;
        if (ssa_declaration && !declarations.insert(line).second) return true;
    }
    return false;
}

constexpr const char* kNvvm = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @vector_add(ptr %a, ptr %b, ptr %out, i32 %count) {
entry:
  %block = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %width = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %base = mul i32 %block, %width
  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %index = add i32 %base, %thread
  %in_bounds = icmp slt i32 %index, %count
  br i1 %in_bounds, label %body, label %done

body:
  %wide = sext i32 %index to i64
  %pa = getelementptr float, ptr %a, i64 %wide
  %va = load float, ptr %pa, align 4
  %pb = getelementptr float, ptr %b, i64 %wide
  %vb = load float, ptr %pb, align 4
  %sum = fadd float %va, %vb
  %po = getelementptr float, ptr %out, i64 %wide
  store float %sum, ptr %po, align 4
  br label %done

done:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
)llvm";

// __fadd_rn(__fmul_rn(a, b), c) next to the same a * b + c spelled with
// contract flags. The explicit-rounding pair must stay two roundings and the
// contractable pair must become one fma, or Metal's GVN merges them.
constexpr const char* kNvvmExplicitRounding = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @contract(ptr %a, ptr %b, ptr %c, ptr %expr, ptr %split, ptr %product) {
entry:
  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %wide = sext i32 %thread to i64
  %pa = getelementptr float, ptr %a, i64 %wide
  %va = load float, ptr %pa, align 4
  %pb = getelementptr float, ptr %b, i64 %wide
  %vb = load float, ptr %pb, align 4
  %pc = getelementptr float, ptr %c, i64 %wide
  %vc = load float, ptr %pc, align 4
  %m = fmul contract float %va, %vb
  %e = fadd contract float %m, %vc
  %pe = getelementptr float, ptr %expr, i64 %wide
  store float %e, ptr %pe, align 4
  %rm = call float @__nv_fmul_rn(float %va, float %vb)
  %rs = call float @__nv_fadd_rn(float %rm, float %vc)
  %ps = getelementptr float, ptr %split, i64 %wide
  store float %rs, ptr %ps, align 4
  %shared = fmul contract float %va, %vc
  %twice = fadd contract float %shared, %shared
  %pp = getelementptr float, ptr %product, i64 %wide
  store float %twice, ptr %pp, align 4
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare float @__nv_fmul_rn(float, float)
declare float @__nv_fadd_rn(float, float)
)llvm";

constexpr const char* kNvvmCtaReductions = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @votes(ptr %in, ptr %out) {
entry:
  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %wide = sext i32 %thread to i64
  %pi = getelementptr i32, ptr %in, i64 %wide
  %v = load i32, ptr %pi, align 4
  %p = icmp ne i32 %v, 0
  %count = call i32 @llvm.nvvm.barrier.cta.red.popc.aligned.all(i32 0, i1 %p)
  %all = call i1 @llvm.nvvm.barrier.cta.red.and.aligned.all(i32 0, i1 %p)
  %any = call i1 @llvm.nvvm.barrier.cta.red.or.aligned.all(i32 0, i1 %p)
  %old = call i32 @llvm.nvvm.barrier0.and(i32 %v)
  %all32 = zext i1 %all to i32
  %any32 = zext i1 %any to i32
  %s0 = add i32 %count, %all32
  %s1 = add i32 %s0, %any32
  %s2 = add i32 %s1, %old
  %po = getelementptr i32, ptr %out, i64 %wide
  store i32 %s2, ptr %po, align 4
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.barrier.cta.red.popc.aligned.all(i32, i1)
declare i1 @llvm.nvvm.barrier.cta.red.and.aligned.all(i32, i1)
declare i1 @llvm.nvvm.barrier.cta.red.or.aligned.all(i32, i1)
declare i32 @llvm.nvvm.barrier0.and(i32)
)llvm";

constexpr const char* kNvvmButterflyReduce = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @warp_reduce(ptr %in, ptr %out) {
entry:
  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %wide = sext i32 %thread to i64
  %p = getelementptr float, ptr %in, i64 %wide
  %v0 = load float, ptr %p, align 4
  %b0 = bitcast float %v0 to i32
  %s1 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %b0, i32 16, i32 31)
  %f1 = bitcast i32 %s1 to float
  %v1 = fadd float %v0, %f1
  %b1 = bitcast float %v1 to i32
  %s2 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %b1, i32 8, i32 31)
  %f2 = bitcast i32 %s2 to float
  %v2 = fadd float %v1, %f2
  %b2 = bitcast float %v2 to i32
  %s3 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %b2, i32 4, i32 31)
  %f3 = bitcast i32 %s3 to float
  %v3 = fadd float %v2, %f3
  %b3 = bitcast float %v3 to i32
  %s4 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %b3, i32 2, i32 31)
  %f4 = bitcast i32 %s4 to float
  %v4 = fadd float %v3, %f4
  %b4 = bitcast float %v4 to i32
  %s5 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %b4, i32 1, i32 31)
  %f5 = bitcast i32 %s5 to float
  %v5 = fadd float %v4, %f5
  %po = getelementptr float, ptr %out, i64 %wide
  store float %v5, ptr %po, align 4
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
)llvm";

constexpr const char* kNvvmLaunchBounds = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @bounded_kernel(ptr %out, float %value) #0 {
entry:
  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %wide = sext i32 %thread to i64
  %p = getelementptr float, ptr %out, i64 %wide
  store float %value, ptr %p, align 4
  ret void
}

attributes #0 = { "nvvm.maxntid"="256" }

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
)llvm";

constexpr const char* kNvvmWmmaMarker = R"llvm(
target datalayout = "e-p:64:64-p3:32:32-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @wmma_kernel(ptr addrspace(3) %dst, ptr addrspace(3) %a, ptr addrspace(3) %b) {
entry:
  call void @__cumetal_wmma_f32_mma_8x8(ptr addrspace(3) %dst, ptr addrspace(3) %a, ptr addrspace(3) %b)
  ret void
}

declare void @__cumetal_wmma_f32_mma_8x8(ptr addrspace(3), ptr addrspace(3), ptr addrspace(3))
)llvm";

constexpr const char* kPtxMaxntid = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bounded_ptx(.param .u64 p) .maxntid 64, 2, 1
{
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p];
    ret;
}
)ptx";

constexpr const char* kNvvmHeap = R"llvm(
target datalayout = "e-p:64:64-p3:32:32-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @heap_kernel(ptr %out) {
entry:
  %p = call ptr @malloc(i64 32)
  %q = ptrtoint ptr %p to i64
  store i64 %q, ptr %out, align 8
  call void @free(ptr %p)
  ret void
}

declare ptr @malloc(i64)
declare void @free(ptr)
)llvm";

constexpr const char* kPtxWmma = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.visible .entry wm(.param .u64 a, .param .u64 b, .param .u64 c)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    wmma.load.a.sync.aligned.m16n16k16.global.row.f16 {%r0, %r1, %r2, %r3}, [%rd1], 16;
    wmma.load.b.sync.aligned.m16n16k16.global.col.f16 {%r4, %r5, %r6, %r7}, [%rd2], 16;
    wmma.load.c.sync.aligned.m16n16k16.global.row.f32 {%f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7}, [%rd3], 16;
    wmma.mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32 {%f8, %f9, %f10, %f11, %f12, %f13, %f14, %f15}, {%r0, %r1, %r2, %r3}, {%r4, %r5, %r6, %r7}, {%f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7};
    wmma.store.d.sync.aligned.m16n16k16.global.row.f32 [%rd3], {%f8, %f9, %f10, %f11, %f12, %f13, %f14, %f15}, 16;
    ret;
}
)ptx";

constexpr const char* kPtxMmaSync = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.visible .entry mm(.param .u64 d)
{
    .reg .b32 %r<8>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [d];
    mov.u32 %r0, 0x3c003c00;
    mov.u32 %r1, 0x3c003c00;
    mov.u32 %r2, 0x3c003c00;
    mov.u32 %r3, 0x3c003c00;
    mov.u32 %r4, 0x3c003c00;
    mov.u32 %r5, 0x3c003c00;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4, %f5, %f6, %f7}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
    st.global.f32 [%rd1], %f4;
    ret;
}
)ptx";

constexpr const char* kPtxLdmatrix = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.shared .align 16 .b8 smem[512];
.visible .entry ldm(.param .u64 out)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    mov.b64 %rd2, smem;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%rd2];
    st.global.b32 [%rd1], %r0;
    ret;
}
)ptx";

constexpr const char* kPtxRedux = R"ptx(
.version 8.0
.target sm_90
.address_size 64
.visible .entry warp_ptx_reduce(.param .u64 in_ptr, .param .u64 out_ptr)
{
    .reg .s32 %r<12>;
    .reg .u64 %rd<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mov.u32 %r1, %tid.x;
    cvta.to.global.u64 %rd3, %rd1;
    mul.wide.s32 %rd1, %r1, 4;
    add.u64 %rd1, %rd3, %rd1;
    ld.global.s32 %r2, [%rd1];
    redux.sync.add.s32 %r3, %r2, -1;
    redux.sync.max.s32 %r4, %r2, -1;
    and.b32 %r5, %r1, 31;
    setp.eq.s32 %p1, %r5, 0;
    @!%p1 bra DONE;
    shr.u32 %r6, %r1, 5;
    mul.wide.s32 %rd1, %r6, 4;
    cvta.to.global.u64 %rd3, %rd2;
    add.u64 %rd1, %rd3, %rd1;
    st.global.s32 [%rd1], %r3;
    add.u64 %rd1, %rd1, 128;
    st.global.s32 [%rd1], %r4;
DONE:
    ret;
}
)ptx";

// A by-value 16-byte packed parameter populated by a b64 store at +0 and
// a b32 store at +8; the +12 padding word is never stored.
constexpr const char* kPtxPackedParamPadding = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.visible .func (.param .b32 func_retval0) helper(
    .param .align 8 .b8 helper_param_0[16]
)
{
    .reg .b32 %r<3>;
    .reg .b64 %rd<2>;
    mov.b64 %rd1, helper_param_0;
    ld.local.b32 %r1, [%rd1+8];
    st.param.b32 [func_retval0], %r1;
    ret;
}
.visible .entry probe(
    .param .align 8 .b8 probe_param_0[16],
    .param .u64 out_ptr
)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [out_ptr];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.b64 %rd3, [probe_param_0];
    ld.param.b32 %r1, [probe_param_0+8];
    { // callseq 0, 0
    .param .align 8 .b8 param0[16];
    .param .b32 retval0;
    st.param.b64 [param0], %rd3;
    st.param.b32 [param0+8], %r1;
    call.uni (retval0), helper, (param0);
    ld.param.b32 %r2, [retval0];
    } // callseq 0
    st.global.b32 [%rd2], %r2;
    ret;
}
)ptx";

constexpr const char* kNvvmPrintf = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%printf_args = type { i32, i32, i32 }
@.str = private unnamed_addr constant [18 x i8] c"PRINTF[%d,%d]=%d\0A\00"

define ptx_kernel void @typed_printf(i32 %value) {
entry:
  %args = alloca %printf_args, align 8
  %a = getelementptr %printf_args, ptr %args, i32 0, i32 0
  store i32 2, ptr %a, align 8
  %b = getelementptr %printf_args, ptr %args, i32 0, i32 1
  store i32 7, ptr %b, align 4
  %c = getelementptr %printf_args, ptr %args, i32 0, i32 2
  store i32 %value, ptr %c, align 8
  %result = call i32 @vprintf(ptr @.str, ptr %args)
  ret void
}

declare i32 @vprintf(ptr, ptr)
)llvm";

constexpr const char* kNvvmMalformedPrintf = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@.str = private unnamed_addr constant [10 x i8] c"value=%d\0A\00"

define ptx_kernel void @bad_printf() {
entry:
  %args = alloca i16, align 2
  store i16 7, ptr %args, align 2
  %result = call i32 @vprintf(ptr @.str, ptr %args)
  ret void
}

declare i32 @vprintf(ptr, ptr)
)llvm";

constexpr const char* kNvvmNullPrintf = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @null_printf(ptr %out) {
entry:
  %result = call i32 @vprintf(ptr null, ptr null)
  store i32 %result, ptr %out, align 4
  ret void
}

declare i32 @vprintf(ptr, ptr)
)llvm";

constexpr const char* kNvvmSelectedCall = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @add_one(i32 %value) {
entry:
  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %incremented = add i32 %value, 1
  %result = add i32 %incremented, %thread
  ret i32 %result
}

define ptx_kernel void @selected(ptr %out) {
entry:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  %value = call i32 @add_one(i32 41)
  store i32 %value, ptr %out, align 4
  ret void
}

define ptx_kernel void @unused(ptr %out) {
entry:
  store i32 7, ptr %out, align 4
  ret void
}

declare void @llvm.nvvm.bar.warp.sync(i32)
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
)llvm";

constexpr const char* kNvvmAggregateGep = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%row = type { i32, [4 x float] }

define ptx_kernel void @aggregate_gep(ptr %rows, i64 %row_index, i64 %column) {
entry:
  %element = getelementptr %row, ptr %rows, i64 %row_index, i32 1, i64 %column
  store float 1.0, ptr %element, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmConstantPhi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @choose(i1 %condition) {
entry:
  br i1 %condition, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %value = phi i32 [ 11, %left ], [ 22, %right ]
  ret i32 %value
}

define ptx_kernel void @constant_phi(ptr %out, i1 %condition) {
entry:
  %value = call i32 @choose(i1 %condition)
  store i32 %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmSharedReturnPhi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @nested_returns(i1 %a, i1 %b) {
entry:
  br i1 %a, label %join, label %cont
cont:
  br i1 %b, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %result = phi i32 [ 99, %entry ], [ 11, %left ], [ 22, %right ]
  ret i32 %result
}

define ptx_kernel void @shared_return_phi(ptr %out, i1 %a, i1 %b) {
entry:
  %result = call i32 @nested_returns(i1 %a, i1 %b)
  store i32 %result, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmConstantGlobal = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@table = addrspace(4) constant [2 x i32] [i32 287454020, i32 1432778632], align 4

define ptx_kernel void @constant_global(ptr %out, i64 %index) {
entry:
  %element = getelementptr [2 x i32], ptr addrspacecast (ptr addrspace(4) @table to ptr), i64 0, i64 %index
  %value = load i32, ptr %element, align 4
  store i32 %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmNoncanonicalLoop = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @noncanonical_loop(ptr %out, i32 %count) {
entry:
  br label %header
header:
  %index = phi i32 [ 0, %entry ], [ %next, %latch ]
  %odd = and i32 %index, 1
  %choose = icmp ne i32 %odd, 0
  br i1 %choose, label %left, label %right
left:
  %done = icmp uge i32 %index, %count
  br i1 %done, label %exit, label %latch
right:
  br label %latch
latch:
  %next = add i32 %index, 1
  br label %header
exit:
  store i32 %index, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmNestedMultiExitLoop = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare void @llvm.nvvm.bar.warp.sync(i32)

define ptx_kernel void @nested_multi_exit_loop(ptr %out, i32 %count) {
entry:
  br label %outer.header
outer.header:
  %outer = phi i32 [ 0, %entry ], [ %outer.next, %inner.escape ]
  %outer.active = icmp ult i32 %outer, %count
  br i1 %outer.active, label %inner.preheader, label %exit
inner.preheader:
  br label %inner.header
inner.header:
  %inner = phi i32 [ 0, %inner.preheader ], [ %inner.next, %inner.latch ]
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  %odd = and i32 %inner, 1
  %choose = icmp ne i32 %odd, 0
  br i1 %choose, label %left, label %right
left:
  br label %decision
right:
  br label %decision
decision:
  %escape = icmp eq i32 %inner, 3
  br i1 %escape, label %inner.escape, label %inner.latch
inner.latch:
  %inner.next = add i32 %inner, 1
  %repeat = icmp ult i32 %inner.next, 5
  br i1 %repeat, label %inner.header, label %exit
inner.escape:
  %outer.next = add i32 %outer, 1
  %continue.outer = icmp ult i32 %outer.next, %count
  br i1 %continue.outer, label %outer.header, label %exit
exit:
  store i32 %outer, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmIrreducibleBarrier = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare void @llvm.nvvm.bar.warp.sync(i32)

define internal void @barrier_helper() {
entry:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  ret void
}

define ptx_kernel void @irreducible_barrier(ptr %out, i1 %first, i1 %next) {
entry:
  br i1 %first, label %left, label %right
left:
  br label %cycle
right:
  br label %cycle
cycle:
  call void @barrier_helper()
  br i1 %next, label %left, label %right
}
)llvm";

constexpr const char* kNvvmIrreducibleDispatcher = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @irreducible_dispatcher(ptr %out, i1 %first, i1 %next) {
entry:
  %seed = add i32 1, 2
  br i1 %first, label %left, label %right
left:
  %left.value = add i32 %seed, 3
  br label %cycle
right:
  %right.value = add i32 %seed, 4
  br label %cycle
cycle:
  %value = phi i32 [ %left.value, %left ], [ %right.value, %right ]
  store i32 %value, ptr %out, align 4
  br i1 %next, label %left, label %right
}
)llvm";

constexpr const char* kNvvmGenericDevicePointer = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @store_helper(ptr %out, i32 %value) {
entry:
  store i32 %value, ptr %out, align 4
  ret void
}

define ptx_kernel void @generic_device_pointer(ptr %out) {
entry:
  call void @store_helper(ptr %out, i32 42)
  ret void
}
)llvm";

constexpr const char* kNvvmKernelDescriptorPointer = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%descriptor = type { ptr, i32 }

define ptr @descriptor_element(ptr %descriptor, i64 %index) {
entry:
  %field = getelementptr %descriptor, ptr %descriptor, i64 0, i32 0
  %data = load ptr, ptr %field, align 8
  %element = getelementptr float, ptr %data, i64 %index
  ret ptr %element
}

define ptx_kernel void @kernel_descriptor_pointer(ptr byval(%descriptor) %descriptor) {
entry:
  %element = call ptr @descriptor_element(ptr %descriptor, i64 0)
  store float 1.0, ptr %element, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmByvalAggregateMemcpy = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%descriptor = type { ptr, i32 }
%float4 = type { float, float, float, float }

define ptx_kernel void @byval_aggregate_memcpy(ptr byval(%descriptor) %source,
                                               ptr byval(%descriptor) %destination,
                                               i64 %index) {
entry:
  %source.field = getelementptr %descriptor, ptr %source, i64 0, i32 0
  %source.data = load ptr, ptr %source.field, align 8
  %source.element = getelementptr %float4, ptr %source.data, i64 %index
  %destination.field = getelementptr %descriptor, ptr %destination, i64 0, i32 0
  %destination.data = load ptr, ptr %destination.field, align 8
  %destination.element = getelementptr %float4, ptr %destination.data, i64 %index
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %destination.element,
                                   ptr align 4 %source.element, i64 16, i1 false)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly,
                                    ptr noalias nocapture readonly, i64, i1 immarg)
)llvm";

constexpr const char* kNvvmStaticThreadgroupGlobal = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@shared_bytes = internal addrspace(3) global [32 x i8] undef, align 16

define void @shared_helper(i32 %value) {
entry:
  %slot = getelementptr [32 x i8], ptr addrspacecast (ptr addrspace(3) @shared_bytes to ptr), i64 0, i64 4
  store i32 %value, ptr %slot, align 4
  ret void
}

define ptx_kernel void @static_threadgroup_global(i32 %value) {
entry:
  call void @shared_helper(i32 %value)
  ret void
}
)llvm";

constexpr const char* kNvvmDynamicThreadgroupGlobal = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@dynamic_bytes = external addrspace(3) global [0 x i8], align 16

define void @dynamic_helper(i32 %value) {
entry:
  %slot = getelementptr [0 x i8], ptr addrspacecast (ptr addrspace(3) @dynamic_bytes to ptr), i64 0, i64 4
  store i32 %value, ptr %slot, align 4
  ret void
}

define ptx_kernel void @dynamic_threadgroup_global(i32 %value) {
entry:
  call void @dynamic_helper(i32 %value)
  ret void
}
)llvm";

constexpr const char* kNvvmMultipleDynamicThreadgroupGlobals = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@dynamic_a = external addrspace(3) global [0 x i8], align 4
@dynamic_b = external addrspace(3) global [0 x i8], align 4

define ptx_kernel void @multiple_dynamic_threadgroup_globals() {
entry:
  %a = getelementptr [0 x i8], ptr addrspacecast (ptr addrspace(3) @dynamic_a to ptr), i64 0, i64 0
  %b = getelementptr [0 x i8], ptr addrspacecast (ptr addrspace(3) @dynamic_b to ptr), i64 0, i64 0
  store i8 1, ptr %a, align 1
  store i8 2, ptr %b, align 1
  ret void
}
)llvm";

constexpr const char* kNvvmHelperDefinedAfterKernel = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @kernel_before_helper(ptr %output) {
entry:
  %value = call i32 @later_helper(i32 41)
  store i32 %value, ptr %output, align 4
  ret void
}

define i32 @later_helper(i32 %value) {
entry:
  %result = add i32 %value, 1
  ret i32 %result
}
)llvm";

constexpr const char* kNvvmMixedDeviceThreadgroupPhi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@mixed_shared = internal addrspace(3) global [16 x i8] undef, align 4

define i32 @read_generic_word(ptr %input) {
entry:
  %value = load i32, ptr %input, align 4
  ret i32 %value
}

define ptx_kernel void @mixed_device_threadgroup_phi(ptr %device_input, ptr %output,
                                                      i1 %use_device) {
entry:
  br i1 %use_device, label %from_device, label %from_threadgroup

from_device:
  br label %join

from_threadgroup:
  %shared = getelementptr [16 x i8], ptr addrspacecast (ptr addrspace(3) @mixed_shared to ptr), i64 0, i64 0
  br label %join

join:
  %input = phi ptr [ %device_input, %from_device ], [ %shared, %from_threadgroup ]
  %value = call i32 @read_generic_word(ptr %input)
  store i32 %value, ptr %output, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmMalformedPhi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @malformed_phi(ptr %out, i1 %condition) {
entry:
  br i1 %condition, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %value = phi i32 [ 11, %left ], [ 22, %entry ]
  store i32 %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmUndefPhi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @undef_phi(ptr %out, i1 %condition) {
entry:
  br i1 %condition, label %initialized, label %uninitialized
initialized:
  br label %merge
uninitialized:
  br label %merge
merge:
  %value = phi float [ 1.0, %initialized ], [ undef, %uninitialized ]
  store float %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmPoisonPhi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @poison_phi(ptr %out, i1 %condition) {
entry:
  br i1 %condition, label %initialized, label %invalid
initialized:
  br label %merge
invalid:
  br label %merge
merge:
  %value = phi i32 [ 1, %initialized ], [ poison, %invalid ]
  store i32 %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmInlineShuffle = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @inline_shuffle(ptr %out, i32 %value, i32 %lane) {
entry:
  %lane_id = call i32 asm "mov.u32 $0, %laneid;", "=r"()
  %source = xor i32 %lane, %lane_id
  %indexed = call i32 asm sideeffect "shfl.sync.idx.b32 $0, $1, $2, $3, $4;", "=r,r,r,r,r"(i32 %value, i32 %source, i32 31, i32 -1)
  %down = call i32 asm sideeffect "shfl.sync.down.b32 $0, $1, $2, $3, $4;", "=r,r,r,r,r"(i32 %indexed, i32 1, i32 31, i32 -1)
  %up = call i32 asm sideeffect "shfl.sync.up.b32 $0, $1, $2, $3, $4;", "=r,r,r,r,r"(i32 %down, i32 1, i32 31, i32 -1)
  store i32 %up, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmBitcast = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @__nv_float_as_uint(float)

define ptx_kernel void @bitcast_kernel(ptr %out, float %value) {
entry:
  %native = bitcast float %value to i32
  %cuda = call i32 @__nv_float_as_uint(float %value)
  %combined = xor i32 %native, %cuda
  store i32 %combined, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmMemcpy = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @memcpy_kernel(ptr %destination, ptr %source) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %destination, ptr align 4 %source, i64 12, i1 false)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
)llvm";

constexpr const char* kNvvmMemset = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @memset_kernel(ptr %destination) {
entry:
  call void @llvm.memset.p0.i64(ptr align 4 %destination, i8 90, i64 12, i1 false)
  ret void
}

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
)llvm";

constexpr const char* kNvvmValueReturningHelper = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define float @scale_add(float %value, float %scale, float %bias) {
entry:
  %scaled = fmul float %value, %scale
  %result = fadd float %scaled, %bias
  ret float %result
}

define ptx_kernel void @scale_add_kernel(ptr %out, float %value, float %scale, float %bias) {
entry:
  %result = call float @scale_add(float %value, float %scale, float %bias)
  store float %result, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmIsolatedFp64Multiply = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @isolated_fp64_multiply(ptr %out, float %value) {
entry:
  %wide = fpext float %value to double
  %scaled = fmul double %wide, 1.000000e-02
  %result = fptrunc double %scaled to float
  store float %result, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmUnsupportedFp64 = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @unsupported_fp64(ptr %out, float %value) {
entry:
  %wide = fpext float %value to double
  %sum = fadd double %wide, 1.000000e+00
  %result = fptrunc double %sum to float
  store float %result, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmFloatFrexpViaDoubleAbi = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare double @__nv_frexp(double, ptr)

define ptx_kernel void @float_frexp_via_double_abi(ptr %out, ptr %exponent_out, float %value) {
entry:
  %exponent = alloca i32, align 4
  %wide = fpext float %value to double
  %mantissa.wide = call double @__nv_frexp(double %wide, ptr %exponent)
  %mantissa = fptrunc double %mantissa.wide to float
  %exponent.value = load i32, ptr %exponent, align 4
  store float %mantissa, ptr %out, align 4
  store i32 %exponent.value, ptr %exponent_out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmDynamicMemcpy = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @dynamic_memcpy(ptr %destination, ptr %source, i64 %size) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %destination, ptr align 1 %source, i64 %size, i1 false)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
)llvm";

constexpr const char* kNvvmDynamicMemset = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @dynamic_memset(ptr %destination, i64 %size) {
entry:
  call void @llvm.memset.p0.i64(ptr align 1 %destination, i8 0, i64 %size, i1 false)
  ret void
}

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
)llvm";

constexpr const char* kNvvmCudaLegacyAtomic = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @cuda_legacy_atomic(ptr %counter, ptr %old_value, i32 %increment) {
entry:
  %old = atomicrmw add ptr %counter, i32 %increment seq_cst, align 4
  store i32 %old, ptr %old_value, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmUnsupportedAtomic = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @unsupported_atomic(ptr %counter) {
entry:
  %old = atomicrmw xor ptr %counter, i32 1 monotonic, align 4
  ret void
}
)llvm";

#if CUMETAL_TEST_LEGACY_NVVM_ATOMICS
// LLVM 23+ upgrades these legacy intrinsic calls before NVVM import.
std::string nvvm_system_atomic_ir(const std::string& intrinsic,
                                  const std::string& result_type = "i32",
                                  const std::string& pointer_type = "ptr",
                                  const std::string& arguments = "i32 7",
                                  const std::string& parameter_types = "i32") {
    return "target datalayout = \"e-p:64:64-i64:64-n16:32:64\"\n"
           "target triple = \"nvptx64-nvidia-cuda\"\n"
           "define ptx_kernel void @system_atomic(" + pointer_type +
           " %counter, ptr %old_out) {\n"
           "entry:\n"
           "  %old = call " + result_type + " @" + intrinsic + "(" +
           pointer_type + " %counter, " + arguments + ")\n"
           "  store " + result_type + " %old, ptr %old_out\n"
           "  ret void\n"
           "}\n"
           "declare " + result_type + " @" + intrinsic + "(" + pointer_type +
           ", " + parameter_types + ")\n";
}

constexpr const char* kNvvmSharedSystemAtomic = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@shared_counter = internal addrspace(3) global i32 0, align 4

define ptx_kernel void @shared_system_atomic(ptr %old_out) {
entry:
  %counter = addrspacecast ptr addrspace(3) @shared_counter to ptr
  %old = call i32 @llvm.nvvm.atomic.add.gen.i.sys.i32.p0(ptr %counter, i32 7)
  store i32 %old, ptr %old_out, align 4
  ret void
}
declare i32 @llvm.nvvm.atomic.add.gen.i.sys.i32.p0(ptr, i32)
)llvm";

constexpr const char* kNvvmPrivateSystemAtomic = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @private_system_atomic(ptr %old_out) {
entry:
  %counter = alloca i32, align 4
  store i32 0, ptr %counter, align 4
  %old = call i32 @llvm.nvvm.atomic.add.gen.i.sys.i32.p0(ptr %counter, i32 7)
  store i32 %old, ptr %old_out, align 4
  ret void
}
declare i32 @llvm.nvvm.atomic.add.gen.i.sys.i32.p0(ptr, i32)
)llvm";

constexpr const char* kNvvmHelperSystemAtomic = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @system_atomic_helper(ptr %counter) {
entry:
  %old = call i32 @llvm.nvvm.atomic.add.gen.i.sys.i32.p0(ptr %counter, i32 7)
  ret i32 %old
}

define ptx_kernel void @helper_system_atomic(ptr %a, ptr %b, ptr %old_out, i1 %choose) {
entry:
  br i1 %choose, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %counter = phi ptr [ %a, %left ], [ %b, %right ]
  %old = call i32 @system_atomic_helper(ptr %counter)
  store i32 %old, ptr %old_out, align 4
  ret void
}
declare i32 @llvm.nvvm.atomic.add.gen.i.sys.i32.p0(ptr, i32)
)llvm";
#endif

constexpr const char* kNvvmFloatAtomicAsm = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @float_atomic_asm(ptr %total, ptr %old_out, float %value) {
entry:
  %old = call float asm sideeffect "atom.global.add.f32 $0, [$1], $2;", "=f,l,f,~{memory}"(ptr %total, float %value)
  store float %old, ptr %old_out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmFloatAtomicRmw = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@shared_total = internal addrspace(3) global float 0.0, align 4

define ptx_kernel void @float_atomic_rmw(ptr %total, ptr %old_out, float %value) {
entry:
  %old = atomicrmw fadd ptr %total, float %value monotonic, align 4
  store float %old, ptr %old_out, align 4
  %shared = addrspacecast ptr addrspace(3) @shared_total to ptr
  %shared_old = atomicrmw fsub ptr %shared, float %value monotonic, align 4
  %slot = getelementptr float, ptr %old_out, i64 1
  store float %shared_old, ptr %slot, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmFloatAtomicMax = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @float_atomic_max(ptr %total, float %value) {
entry:
  %old = atomicrmw fmax ptr %total, float %value monotonic, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmCudaCmpXchg = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @cuda_cmpxchg(ptr %counter, ptr %old_out, ptr %success_out) {
entry:
  %pair = cmpxchg ptr %counter, i32 7, i32 9 seq_cst monotonic, align 4
  %old = extractvalue { i32, i1 } %pair, 0
  %success = extractvalue { i32, i1 } %pair, 1
  store i32 %old, ptr %old_out, align 4
  store i1 %success, ptr %success_out, align 1
  ret void
}
)llvm";

constexpr const char* kNvvmCudaCmpXchg64Helper = R"llvm(
target datalayout = "e-p6:32:32-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i64 @cas64_helper(ptr %counter, i64 %compare, i64 %desired) {
entry:
  %pair = cmpxchg ptr %counter, i64 %compare, i64 %desired seq_cst monotonic, align 8
  %old = extractvalue { i64, i1 } %pair, 0
  ret i64 %old
}

define ptx_kernel void @cuda_cmpxchg64_helper(ptr %counter, ptr %old_out) {
entry:
  %old = call i64 @cas64_helper(ptr %counter, i64 7, i64 9)
  store i64 %old, ptr %old_out, align 8
  ret void
}
)llvm";

constexpr const char* kNvvmPointerAlignment = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @align_pointer(ptr %out, ptr %base) {
entry:
  %address = ptrtoint ptr %base to i64
  %biased = add i64 %address, 15
  %aligned = and i64 %biased, -16
  %pointer = inttoptr i64 %aligned to ptr
  store ptr %pointer, ptr %out, align 8
  ret void
}
)llvm";

constexpr const char* kNvvmHomogeneousAggregate = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%float4 = type { float, float, float, float }

define %float4 @make_float4(float %x, float %y, float %z, float %w) {
entry:
  %v0 = insertvalue %float4 poison, float %x, 0
  %v1 = insertvalue %float4 %v0, float %y, 1
  %v2 = insertvalue %float4 %v1, float %z, 2
  %v3 = insertvalue %float4 %v2, float %w, 3
  ret %float4 %v3
}

define ptx_kernel void @aggregate_kernel(ptr %out, float %x) {
entry:
  %vector = call %float4 @make_float4(float %x, float 2.0, float 3.0, float 4.0)
  %z = extractvalue %float4 %vector, 2
  store float %z, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmCudaMathBuiltins = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare float @__nv_fminf(float, float)
declare float @__nv_fmaxf(float, float)
declare float @__nv_sqrtf(float)
declare float @__nv_fabsf(float)
declare float @__nv_acosf(float)
declare float @__nv_rsqrtf(float)
declare float @__nv_expf(float)
declare float @__nv_fast_expf(float)
declare float @__nv_exp2f(float)
declare float @__nv_exp10f(float)
declare float @__nv_expm1f(float)
declare float @__nv_logf(float)
declare float @__nv_log2f(float)
declare float @__nv_sinf(float)
declare float @__nv_cosf(float)
declare float @__nv_tanhf(float)
declare float @__nv_floorf(float)
declare float @__nv_ceilf(float)
declare float @__nv_truncf(float)
declare float @__nv_roundf(float)
declare float @__nv_powf(float, float)
declare i32 @__nv_popc(i32)
declare i32 @__nv_clz(i32)
declare i32 @__nv_ffs(i32)
declare i32 @__nv_abs(i32)
declare float @llvm.fabs.f32(float)

define ptx_kernel void @cuda_math(ptr %out, float %x, i32 %bits) {
entry:
  %minimum = call float @__nv_fminf(float %x, float 1.0)
  %maximum = call float @__nv_fmaxf(float %minimum, float 0.0)
  %root = call float @__nv_sqrtf(float %maximum)
  %magnitude = call float @__nv_fabsf(float %root)
  %intrinsic_magnitude = call float @llvm.fabs.f32(float %magnitude)
  %angle = call float @__nv_acosf(float %intrinsic_magnitude)
  %inverse_root = call float @__nv_rsqrtf(float %maximum)
  %exponential = call float @__nv_expf(float %angle)
  %fast_exponential = call float @__nv_fast_expf(float %exponential)
  %binary_exponential = call float @__nv_exp2f(float %fast_exponential)
  %decimal_exponential = call float @__nv_exp10f(float %binary_exponential)
  %unit_exponential = call float @__nv_expm1f(float %decimal_exponential)
  %logarithm = call float @__nv_logf(float %unit_exponential)
  %binary_logarithm = call float @__nv_log2f(float %binary_exponential)
  %sine = call float @__nv_sinf(float %binary_logarithm)
  %cosine = call float @__nv_cosf(float %sine)
  %hyperbolic = call float @__nv_tanhf(float %cosine)
  %floored = call float @__nv_floorf(float %hyperbolic)
  %ceiled = call float @__nv_ceilf(float %floored)
  %truncated = call float @__nv_truncf(float %ceiled)
  %rounded = call float @__nv_roundf(float %truncated)
  %powered = call float @__nv_powf(float %rounded, float %inverse_root)
  %negative = fneg float %powered
  %population = call i32 @__nv_popc(i32 %bits)
  %leading = call i32 @__nv_clz(i32 %bits)
  %first = call i32 @__nv_ffs(i32 %bits)
  %absolute = call i32 @__nv_abs(i32 %bits)
  %sum0 = add i32 %population, %leading
  %sum1 = add i32 %first, %absolute
  %sum = add i32 %sum0, %sum1
  %wide = sitofp i32 %sum to float
  %result = fadd float %negative, %wide
  store float %result, ptr %out, align 4
  ret void
}
)llvm";

// The fast-math, pointer-out, and integer-exponent float builtins plus the
// double-precision libdevice calls that have no software-ALU helper. The
// double calls lower through the binary32 evaluation path.
constexpr const char* kNvvmCudaMathExtended = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare double @__nv_exp(double)
declare double @__nv_pow(double, double)
declare float @__nv_fast_sinf(float)
declare float @__nv_fdividef(float, float)
declare float @__nv_ldexpf(float, i32)
declare float @__nv_powif(float, i32)
declare float @__nv_saturatef(float)
declare float @__nv_modff(float, ptr)
declare float @__nv_frexpf(float, ptr)
declare void @__nv_sincosf(float, ptr, ptr)
declare float @__nv_fadd_rd(float, float)
declare double @__nv_dmul_ru(double, double)

define ptx_kernel void @cuda_math_ext(ptr %out, float %x, i32 %n) {
entry:
  %wide = fpext float %x to double
  %exponential = call double @__nv_exp(double %wide)
  %powered = call double @__nv_pow(double %exponential, double %wide)
  %narrow = fptrunc double %powered to float
  %fast_sine = call float @__nv_fast_sinf(float %narrow)
  %scaled = call float @__nv_ldexpf(float %fast_sine, i32 %n)
  %divided = call float @__nv_fdividef(float %scaled, float %x)
  %raised = call float @__nv_powif(float %divided, i32 %n)
  %clamped = call float @__nv_saturatef(float %raised)
  %integral = alloca float, align 4
  %fraction = call float @__nv_modff(float %clamped, ptr %integral)
  %exponent = alloca i32, align 4
  %mantissa = call float @__nv_frexpf(float %fraction, ptr %exponent)
  %sine_out = alloca float, align 4
  %cosine_out = alloca float, align 4
  call void @__nv_sincosf(float %mantissa, ptr %sine_out, ptr %cosine_out)
  %sine = load float, ptr %sine_out, align 4
  %cosine = load float, ptr %cosine_out, align 4
  %total = fadd float %sine, %cosine
  %down = call float @__nv_fadd_rd(float %total, float %x)
  %up64 = call double @__nv_dmul_ru(double %wide, double %wide)
  %up = fptrunc double %up64 to float
  %sum = fadd float %down, %up
  store float %sum, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmHeterogeneousAggregate = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%mixed = type { i32, float, i64 }

define %mixed @make_mixed(i32 %integer, float %real) {
entry:
  %v0 = insertvalue %mixed poison, i32 %integer, 0
  %v1 = insertvalue %mixed %v0, float %real, 1
  %v2 = insertvalue %mixed %v1, i64 7, 2
  ret %mixed %v2
}

define ptx_kernel void @heterogeneous_aggregate(ptr %out, i32 %integer, float %real) {
entry:
  %value = call %mixed @make_mixed(i32 %integer, float %real)
  %field = extractvalue %mixed %value, 1
  store float %field, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmNestedAggregate = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%Inner = type { i32, float }
%Outer = type { %Inner, i32 }

define %Outer @make_nested(i32 %integer, float %real, i32 %tail) {
entry:
  %v0 = insertvalue %Outer poison, i32 %integer, 0, 0
  %v1 = insertvalue %Outer %v0, float %real, 0, 1
  %v2 = insertvalue %Outer %v1, i32 %tail, 1
  ret %Outer %v2
}

define ptx_kernel void @nested_aggregate(ptr %out, i32 %integer, float %real) {
entry:
  %value = call %Outer @make_nested(i32 %integer, float %real, i32 5)
  %nested_real = extractvalue %Outer %value, 0, 1
  %updated = insertvalue %Outer %value, i32 9, 0, 0
  %nested_integer = extractvalue %Outer %updated, 0, 0
  %tail = extractvalue %Outer %updated, 1
  %sum = add i32 %nested_integer, %tail
  store i32 %sum, ptr %out, align 4
  %real_out = getelementptr i32, ptr %out, i64 1
  store float %nested_real, ptr %real_out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmIncompleteNestedAggregate = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%Inner = type { i32, float }
%Outer = type { %Inner, i32 }

define ptx_kernel void @incomplete_nested_aggregate(ptr %out, i32 %integer) {
entry:
  %partial = insertvalue %Outer poison, i32 %integer, 0, 0
  %missing = extractvalue %Outer %partial, 1
  store i32 %missing, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmOversizedAggregate = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%Wide = type { i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 }

define ptx_kernel void @oversized_aggregate(ptr %out, i32 %integer) {
entry:
  %wide = insertvalue %Wide poison, i32 %integer, 0
  %field = extractvalue %Wide %wide, 0
  store i32 %field, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmNoaliasScope = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @noalias_scope(ptr %out) {
entry:
  call void @llvm.experimental.noalias.scope.decl(metadata !0)
  store i32 7, ptr %out, align 4
  ret void
}

declare void @llvm.experimental.noalias.scope.decl(metadata)
!0 = !{!1}
!1 = distinct !{!1, !2, !"scope"}
!2 = distinct !{!2, !"domain"}
)llvm";

constexpr const char* kNvvmThreadAlloca = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%Pair = type { i32, float }

define ptx_kernel void @thread_alloca(ptr %out, float %value) {
entry:
  %local = alloca %Pair, align 4
  %integer = getelementptr %Pair, ptr %local, i32 0, i32 0
  store i32 9, ptr %integer, align 4
  %floating = getelementptr %Pair, ptr %local, i32 0, i32 1
  store float %value, ptr %floating, align 4
  %loaded = load float, ptr %floating, align 4
  store float %loaded, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmSignedNarrowToFloat = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @signed_narrow_to_float(ptr %input, ptr %out) {
entry:
  %raw = load i8, ptr %input, align 1
  %value = sitofp i8 %raw to float
  store float %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmNaturalLoop = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @natural_loop(ptr %out, i32 %count) {
entry:
  br label %header
header:
  %index = phi i32 [ 0, %entry ], [ %next, %store ]
  %active = icmp ult i32 %index, %count
  br i1 %active, label %body, label %exit
body:
  %low_bit = and i32 %index, 1
  %is_even = icmp eq i32 %low_bit, 0
  br i1 %is_even, label %even, label %odd
even:
  %doubled = mul i32 %index, 2
  br label %store
odd:
  %tripled = mul i32 %index, 3
  br label %store
store:
  %selected = phi i32 [ %doubled, %even ], [ %tripled, %odd ]
  %slot = getelementptr i32, ptr %out, i32 %index
  store i32 %selected, ptr %slot, align 4
  %next = add i32 %index, 1
  br label %header
exit:
  ret void
}
)llvm";

constexpr const char* kNvvmDynamicPrivateShuffleLoop = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @dynamic_private_shuffle(ptr %out, i32 %count, i32 %source) {
entry:
  %words = alloca [16 x i32], align 4
  br label %header
header:
  %index = phi i32 [ 0, %entry ], [ %next, %body ]
  %active = icmp ult i32 %index, %count
  br i1 %active, label %body, label %exit
body:
  %wide = zext i32 %index to i64
  %slot = getelementptr [16 x i32], ptr %words, i64 0, i64 %wide
  store i32 %source, ptr %slot, align 4
  %value = load i32, ptr %slot, align 4
  %shuffled = call i32 asm sideeffect "shfl.sync.idx.b32 $0, $1, $2, $3, $4;", "=r,r,r,r,r"(i32 %value, i32 7, i32 31, i32 -1)
  store i32 %shuffled, ptr %slot, align 4
  %next = add i32 %index, 1
  br label %header
exit:
  %first = getelementptr [16 x i32], ptr %words, i64 0, i64 0
  %result = load i32, ptr %first, align 4
  store i32 %result, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmOpaquePointerLoop = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%Storage = type { [32 x i8] }

define ptx_kernel void @opaque_pointer_loop(ptr %out) {
entry:
  %storage = alloca %Storage, align 4
  %begin = getelementptr inbounds i8, ptr %storage, i64 0
  %end = getelementptr inbounds i8, ptr %storage, i64 32
  br label %loop
loop:
  %cursor = phi ptr [ %begin, %entry ], [ %next, %body ]
  %done = icmp eq ptr %cursor, %end
  br i1 %done, label %exit, label %body
body:
  store i8 0, ptr %cursor, align 1
  %next = getelementptr inbounds i8, ptr %cursor, i64 1
  br label %loop
exit:
  store i32 32, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmMultiTargetExitLoop = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @multi_target_exit(i32 %count) {
entry:
  br label %loop
loop:
  %index = phi i32 [ 0, %entry ], [ %next, %latch ]
  %active = icmp ult i32 %index, %count
  br i1 %active, label %body, label %exhausted
body:
  %early = icmp eq i32 %index, 2
  br i1 %early, label %done, label %latch
latch:
  %next = add i32 %index, 1
  br label %loop
exhausted:
  br label %done
done:
  %result = phi i32 [ 7, %body ], [ 9, %exhausted ]
  ret i32 %result
}

define ptx_kernel void @multi_target_exit_loop(ptr %out, i32 %count) {
entry:
  %value = call i32 @multi_target_exit(i32 %count)
  store i32 %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmSequentialLoops = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @_Z12__assert_rtnPKcS0_iS0_(ptr %function, ptr %file, i32 %line, ptr %expression) {
entry:
  ret void
}

define ptx_kernel void @sequential_loops(ptr %out, i32 %count) {
entry:
  %invalid = icmp slt i32 %count, 0
  br i1 %invalid, label %assert, label %loop1
assert:
  call void @_Z12__assert_rtnPKcS0_iS0_(ptr null, ptr null, i32 1, ptr null)
  br label %loop1
loop1:
  %i = phi i32 [ 0, %entry ], [ 0, %assert ], [ %next_i, %body1 ]
  %more_i = icmp slt i32 %i, 2
  br i1 %more_i, label %body1, label %loop2
body1:
  %next_i = add i32 %i, 1
  br label %loop1
loop2:
  %j = phi i32 [ 0, %loop1 ], [ %next_j, %body2 ]
  %more_j = icmp slt i32 %j, 3
  br i1 %more_j, label %body2, label %done
body2:
  %next_j = add i32 %j, 1
  br label %loop2
done:
  store i32 %j, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmWarpVotes = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.vote.ballot.sync(i32, i1)
declare i1 @llvm.nvvm.vote.any.sync(i32, i1)
declare i1 @llvm.nvvm.vote.all.sync(i32, i1)
declare i1 @llvm.nvvm.vote.uni.sync(i32, i1)
declare i32 @llvm.nvvm.activemask()

define ptx_kernel void @warp_votes(ptr %out, i32 %mask, i1 %predicate) {
entry:
  %ballot = call i32 @llvm.nvvm.vote.ballot.sync(i32 %mask, i1 %predicate)
  %any = call i1 @llvm.nvvm.vote.any.sync(i32 %mask, i1 %predicate)
  %all = call i1 @llvm.nvvm.vote.all.sync(i32 %mask, i1 %predicate)
  %uni = call i1 @llvm.nvvm.vote.uni.sync(i32 %mask, i1 %predicate)
  %active = call i32 @llvm.nvvm.activemask()
  %any_i32 = zext i1 %any to i32
  %all_i32 = zext i1 %all to i32
  %uni_i32 = zext i1 %uni to i32
  %sum0 = add i32 %ballot, %active
  %sum1 = add i32 %any_i32, %all_i32
  %sum2 = add i32 %sum0, %sum1
  %sum = add i32 %sum2, %uni_i32
  store i32 %sum, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmInlineActiveMask = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @inline_active_mask(ptr %out) {
entry:
  %active = call i32 asm "mov.u32 $0, %activemask;", "=r"()
  store i32 %active, ptr %out, align 4
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{ptr @inline_active_mask, !"kernel", i32 1}
)llvm";

}  // namespace

constexpr const char* kNvvmExternalSymbols = R"llvm(
target datalayout = "e-p6:32:32-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@constants = dso_local addrspace(4) externally_initialized constant [8 x i32] zeroinitializer, align 4
@writable = dso_local addrspace(1) externally_initialized global [8 x i32] [i32 7, i32 -3, i32 11, i32 5, i32 0, i32 0, i32 0, i32 0], align 4
@private_writable = internal addrspace(1) global [2 x i32] [i32 13, i32 -2], align 4
@embedded = dso_local addrspace(4) externally_initialized constant [2 x i32] [i32 287454020, i32 1432778632], align 4

define ptx_kernel void @read_constants(ptr %out) {
entry:
  %value = load i32, ptr getelementptr (i8, ptr addrspacecast (ptr addrspace(4) @constants to ptr), i64 16), align 4
  store i32 %value, ptr %out, align 4
  ret void
}

define ptx_kernel void @write_global(ptr %out) {
entry:
  %value = load i32, ptr getelementptr (i8, ptr addrspacecast (ptr addrspace(1) @writable to ptr), i64 12), align 4
  %next = add i32 %value, 1
  store i32 %next, ptr getelementptr (i8, ptr addrspacecast (ptr addrspace(1) @writable to ptr), i64 12), align 4
  store i32 %next, ptr %out, align 4
  ret void
}

define ptx_kernel void @write_private_global(ptr %out) {
entry:
  %value = load i32, ptr addrspacecast (ptr addrspace(1) @private_writable to ptr), align 4
  %next = add i32 %value, 4
  store i32 %next, ptr addrspacecast (ptr addrspace(1) @private_writable to ptr), align 4
  store i32 %next, ptr %out, align 4
  ret void
}

define i32 @read_symbols_helper() {
entry:
  %constant = load i32, ptr getelementptr (i8, ptr addrspacecast (ptr addrspace(4) @constants to ptr), i64 16), align 4
  %global = load i32, ptr getelementptr (i8, ptr addrspacecast (ptr addrspace(1) @writable to ptr), i64 12), align 4
  %table = load i32, ptr addrspacecast (ptr addrspace(4) @embedded to ptr), align 4
  %sum0 = add i32 %constant, %global
  %sum1 = add i32 %sum0, %table
  ret i32 %sum1
}

define ptx_kernel void @read_symbols_through_helper(ptr %out) {
entry:
  %value = call i32 @read_symbols_helper()
  store i32 %value, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmOversizedExternalConstant = R"llvm(
target datalayout = "e-p6:32:32-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@too_large = addrspace(4) externally_initialized constant [65537 x i8] zeroinitializer, align 1
define ptx_kernel void @read_large(ptr %out) {
entry:
  %value = load i8, ptr addrspacecast (ptr addrspace(4) @too_large to ptr), align 1
  store i8 %value, ptr %out, align 1
  ret void
}
)llvm";

constexpr const char* kNvvmClockAndGridSyncHelper = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @clock_and_grid_sync(ptr %out) {
entry:
  %tick = call i32 @llvm.nvvm.read.ptx.sreg.clock()
  store i32 %tick, ptr %out, align 4
  call void @__cumetal_grid_sync()
  ret void
}

define ptx_kernel void @clock_grid_kernel(ptr %out) {
entry:
  call void @clock_and_grid_sync(ptr %out)
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.clock()
declare void @__cumetal_grid_sync()
)llvm";

// A device helper nothing calls: Clang emits every external-linkage function
// in the translation unit, and its reference parameters have no call site to
// give them an address space. The legalizer must prune it rather than refuse
// the module.
constexpr const char* kNvvmDeadGenericHelper = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%pair = type { float, float }

define float @dead_add(ptr %a, ptr %b) {
entry:
  %a.x = getelementptr %pair, ptr %a, i64 0, i32 0
  %b.x = getelementptr %pair, ptr %b, i64 0, i32 0
  %av = load float, ptr %a.x, align 4
  %bv = load float, ptr %b.x, align 4
  %sum = fadd float %av, %bv
  ret float %sum
}

define ptx_kernel void @dead_helper_kernel(ptr %out) {
entry:
  store float 1.0, ptr %out, align 4
  ret void
}
)llvm";

// A host-populated pointer field read through both a device-resident kernel
// parameter and a private by-value copy of the same descriptor. No device
// code stores the field, so its address space comes only from the totality
// default: a pointer with no in-module producer is host-supplied device memory.
constexpr const char* kNvvmStorelessFieldPrivateCopy = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%descriptor = type { ptr, i32 }

define ptr @descriptor_at(ptr %descriptor, i64 %index) {
entry:
  %field = getelementptr %descriptor, ptr %descriptor, i64 0, i32 0
  %data = load ptr, ptr %field, align 8
  %element = getelementptr i32, ptr %data, i64 %index
  ret ptr %element
}

define void @descriptor_put(ptr %descriptor, i64 %index, i32 %value) {
entry:
  %element = call ptr @descriptor_at(ptr %descriptor, i64 %index)
  store i32 %value, ptr %element, align 4
  ret void
}

define i32 @descriptor_first(ptr byval(%descriptor) %descriptor) {
entry:
  %element = call ptr @descriptor_at(ptr %descriptor, i64 0)
  %value = load i32, ptr %element, align 4
  ret i32 %value
}

define ptx_kernel void @storeless_field_private_copy(ptr byval(%descriptor) %in,
                                                     ptr byval(%descriptor) %out) {
entry:
  %copy = alloca %descriptor, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %copy, ptr align 8 %in, i64 16, i1 false)
  %first = call i32 @descriptor_first(ptr byval(%descriptor) %copy)
  call void @descriptor_put(ptr %out, i64 0, i32 %first)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
)llvm";

// A helper returning one of its reference arguments, called with a private
// object and with a device object. Each clone returns its own address space
// and each call site's result takes the space of the object it passed.
constexpr const char* kNvvmMixedReturnPerCallSite = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%vec = type { float, float, float }

define ptr @bump(ptr %value) {
entry:
  %x = getelementptr %vec, ptr %value, i64 0, i32 0
  %old = load float, ptr %x, align 4
  %new = fadd float %old, 1.0
  store float %new, ptr %x, align 4
  ret ptr %value
}

define ptx_kernel void @mixed_return_kernel(ptr %out) {
entry:
  %local = alloca %vec, align 4
  %local.x = getelementptr %vec, ptr %local, i64 0, i32 0
  store float 2.0, ptr %local.x, align 4
  %bumped.local = call ptr @bump(ptr %local)
  %bumped.out = call ptr @bump(ptr %out)
  %read = getelementptr %vec, ptr %bumped.local, i64 0, i32 0
  %value = load float, ptr %read, align 4
  %write = getelementptr %vec, ptr %bumped.out, i64 0, i32 1
  store float %value, ptr %write, align 4
  ret void
}
)llvm";

// A pointer return that merges two non-argument sources of different address
// spaces has no clone that could carry it: this must fail precisely.
constexpr const char* kNvvmUnrepresentableMixedReturn = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@device_table = internal addrspace(1) global [4 x float] zeroinitializer, align 16
@shared_table = internal addrspace(3) global [4 x float] undef, align 16

define ptr @pick(i1 %choose_device) {
entry:
  %device = addrspacecast ptr addrspace(1) @device_table to ptr
  %shared = addrspacecast ptr addrspace(3) @shared_table to ptr
  %chosen = select i1 %choose_device, ptr %device, ptr %shared
  ret ptr %chosen
}

define ptx_kernel void @unrepresentable_return_kernel(ptr %out, i32 %flag) {
entry:
  %choose = icmp ne i32 %flag, 0
  %target = call ptr @pick(i1 %choose)
  store float 1.0, ptr %target, align 4
  ret void
}
)llvm";

// Inline PTX is lowered by the PTX instruction importer after operand
// substitution: an "=h" half arrives in an i16 and must be reinterpreted, a
// two-output block binds both results, and an immediate is spelled inline.
constexpr const char* kNvvmInlineAsmIdioms = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @asm_idioms(ptr %out, ptr %in, i32 %a, i32 %b) {
entry:
  %x = load float, ptr %in, align 4
  %h = call i16 asm "{  cvt.rn.f16.f32 $0, $1;}\0A", "=h,f"(float %x)
  %back = call float asm "{  cvt.f32.f16 $0, $1;}\0A", "=f,h"(i16 %h)
  %quot = call float asm "div.approx.f32 $0, $1, $2;", "=f,f,f"(float %back, float %x)
  store float %quot, ptr %out, align 4
  %pair = call { i32, i32 } asm "mul.hi.u32 $0, $2, $3;\0A\09mul.lo.u32 $1, $2, $3;", "=r,=r,r,r"(i32 %a, i32 %b)
  %hi = extractvalue { i32, i32 } %pair, 0
  %lo = extractvalue { i32, i32 } %pair, 1
  %shifted = call i32 asm "shl.b32 $0, $1, $2;", "=r,r,n"(i32 %lo, i32 3)
  %sum = add i32 %hi, %shifted
  %out.i = getelementptr i32, ptr %out, i64 1
  store i32 %sum, ptr %out.i, align 4
  ret void
}
)llvm";

// A vector operand's braces (`{$1, $2}`) belong to the statement; only a
// brace at a statement start opens a scope block. Splitting both made the
// importer read `%cm_asm_1,` as an opcode. CUB's look-back descriptors are
// published and polled this way, inside a scope block or not.
constexpr const char* kNvvmInlineAsmVectorOperands = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @asm_vector(ptr %slot, ptr %out, i32 %status, i32 %value) {
entry:
  call void asm sideeffect "{ st.relaxed.gpu.global.v2.u32 [$0], {$1, $2}; }", "l,r,r,~{memory}"(ptr %slot, i32 %status, i32 %value)
  %pair = call { i32, i32 } asm sideeffect "ld.relaxed.gpu.global.v2.u32 {$0, $1}, [$2];", "=r,=r,l,~{memory}"(ptr %slot)
  %s = extractvalue { i32, i32 } %pair, 0
  %v = extractvalue { i32, i32 } %pair, 1
  %sum = add i32 %s, %v
  store i32 %sum, ptr %out, align 4
  ret void
}
)llvm";

constexpr const char* kNvvmInlineAsmControlFlow = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @asm_branch(ptr %out) {
entry:
  call void asm sideeffect "bra DONE;\0ADONE:", ""()
  store float 1.0, ptr %out, align 4
  ret void
}
)llvm";

// LLVM integers are signless; sext carries the sign. It was imported as a
// plain widening, so (long long)-10 came out as 4294967286 and a sign-extended
// true bit came out as 1 instead of all ones.
constexpr const char* kNvvmSignExtend = R"llvm(
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @sign_extend(ptr addrspace(1) %in, ptr addrspace(1) %flags, ptr addrspace(1) %wide) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %idx = zext i32 %tid to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %idx
  %v = load i32, ptr addrspace(1) %p, align 4
  %c = icmp sgt i32 %v, 0
  %mask = sext i1 %c to i32
  %f = getelementptr inbounds i32, ptr addrspace(1) %flags, i64 %idx
  store i32 %mask, ptr addrspace(1) %f, align 4
  %w = sext i32 %v to i64
  %q = getelementptr inbounds i64, ptr addrspace(1) %wide, i64 %idx
  store i64 %w, ptr addrspace(1) %q, align 8
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
!nvvm.annotations = !{!0}
!0 = !{ptr @sign_extend, !"kernel", i32 1}
)llvm";

// A written by-value kernel aggregate gets a private per-thread copy; a
// read-only one keeps reading the bound bytes, so a large functor costs no copy.
constexpr const char* kNvvmByValue = R"llvm(
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%struct.Cursor = type { i64, [2 x i64] }

define ptx_kernel void @written(ptr byval(%struct.Cursor) align 8 %c, ptr addrspace(1) %out) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %tid to i64
  store i64 %t, ptr %c, align 8
  %v = load i64, ptr %c, align 8
  %q = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %t
  store i64 %v, ptr addrspace(1) %q, align 8
  ret void
}

define ptx_kernel void @read_only(ptr byval(%struct.Cursor) align 8 %c, ptr addrspace(1) %out) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %tid to i64
  %f = getelementptr inbounds %struct.Cursor, ptr %c, i64 0, i32 1, i64 1
  %v = load i64, ptr %f, align 8
  %q = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %t
  store i64 %v, ptr addrspace(1) %q, align 8
  ret void
}
define void @cursor_set(ptr %c, i64 %v) {
  store i64 %v, ptr %c, align 8
  ret void
}

define i64 @cursor_get(ptr %c) {
  %f = getelementptr inbounds %struct.Cursor, ptr %c, i64 0, i32 1, i64 0
  %v = load i64, ptr %f, align 8
  ret i64 %v
}

define ptx_kernel void @written_by_helper(ptr byval(%struct.Cursor) align 8 %c, ptr addrspace(1) %out) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %tid to i64
  call void @cursor_set(ptr %c, i64 %t)
  %v = load i64, ptr %c, align 8
  %q = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %t
  store i64 %v, ptr addrspace(1) %q, align 8
  ret void
}

define ptx_kernel void @read_by_helper(ptr byval(%struct.Cursor) align 8 %c, ptr addrspace(1) %out) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %tid to i64
  %v = call i64 @cursor_get(ptr %c)
  %q = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %t
  store i64 %v, ptr addrspace(1) %q, align 8
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
)llvm";

int main() {
    using namespace cumetal;
    if (!ir::llvm_frontend_available()) {
        std::cout << "LLVM frontend unavailable; stub behavior verified\n";
        const metal::NvvmToMslResult unavailable =
            metal::compile_nvvm_to_msl(kNvvm, "vector_add.ll");
        return unavailable.ok ? 1 : 0;
    }

    const metal::NvvmToMslResult result =
        metal::compile_nvvm_to_msl(kNvvm, "vector_add.ll");
    if (!result.ok) {
        std::cerr << result.error << "\n";
        return 1;
    }

    bool ok = true;
    ok &= expect(result.gpu_ir.attributes.at("frontend") == "nvvm",
                 "NVVM frontend is recorded in module metadata");
    ok &= expect(ir::print(result.gpu_ir).find("gpu.threadgroup_id") !=
                     std::string::npos,
                 "NVVM intrinsic normalizes into GPU semantics");
    ok &= expect(ir::print(result.gpu_ir).find("pointer_offset") !=
                     std::string::npos,
                 "LLVM GEP normalizes into typed pointer offsets");
    ok &= expect(result.source.find("kernel void vector_add") !=
                     std::string::npos,
                 "NVVM path reaches typed MSL");
    ok &= expect(result.source.find("if (!") != std::string::npos,
                 "LLVM branch is structurized as an early return");
    ok &= expect(result.source.find("[[thread_position_in_threadgroup]]") !=
                     std::string::npos,
                 "NVVM thread intrinsic becomes a Metal builtin");
    ok &= expect(result.source.find("int(") != std::string::npos &&
                     result.source.find(" < int(") != std::string::npos,
                 "signed LLVM comparisons preserve signed semantics in MSL");
    ok &= expect(result.source.find("device uchar*") != std::string::npos &&
                     result.source.find("const device uchar*") == std::string::npos,
                 "hoisted SSA pointer storage does not make device pointees read-only");
    {
        // Register-pressure estimator: vector_add keeps a handful of
        // values live, and the estimate is surfaced in the MSL header.
        bool found_kernel = false;
        for (const auto& function : result.gpu_ir.functions) {
            if (!function.is_kernel || !function.kernel_abi.has_value()) continue;
            found_kernel = true;
            const std::uint32_t pressure =
                function.kernel_abi->estimated_register_pressure;
            ok &= expect(pressure >= 4 && pressure <= 64,
                         "vector_add register-pressure estimate is sane");
            ok &= expect(ir::estimate_register_pressure(function) == pressure,
                         "register-pressure estimate is stored in KernelAbi");
        }
        ok &= expect(found_kernel, "vector_add kernel carries a KernelAbi");
        ok &= expect(result.source.find(
                         "cumetal-register-pressure-warning:") ==
                         std::string::npos,
                     "low-pressure kernel gets no launch-bound warning");
    }
    {
        // A hand-built function holding 120 FP32 values live at once must
        // estimate at least 120 registers.
        ir::Function wide;
        wide.name = "wide";
        wide.is_kernel = true;
        wide.kernel_abi = ir::KernelAbi{};
        ir::BasicBlock block;
        block.id = 1;
        for (std::uint32_t i = 0; i < 120; ++i) {
            ir::Operation constant;
            constant.opcode = ir::OpCode::kConstant;
            constant.results = {i + 1};
            constant.result_types = {ir::Type::floating(32)};
            block.operations.push_back(std::move(constant));
        }
        ir::Operation sum;
        sum.opcode = ir::OpCode::kAdd;
        sum.results = {121};
        sum.result_types = {ir::Type::floating(32)};
        for (std::uint32_t i = 0; i < 120; ++i)
            sum.operands.push_back(
                ir::Operand::value_ref(i + 1, ir::Type::floating(32)));
        block.operations.push_back(std::move(sum));
        ir::Operation ret;
        ret.opcode = ir::OpCode::kReturn;
        block.operations.push_back(std::move(ret));
        wide.blocks.push_back(std::move(block));
        ok &= expect(ir::estimate_register_pressure(wide) >= 120,
                     "wide kernel register-pressure estimate counts live values");
    }

    const metal::NvvmToMslResult selected =
        metal::compile_nvvm_to_msl(kNvvmSelectedCall, "selected.ll", "selected");
    ok &= expect(selected.ok, "selected NVVM kernel with a device call lowers");
    if (selected.ok) {
        ok &= expect(selected.gpu_ir.functions.size() == 2,
                     "only the selected kernel and reachable helper are imported");
        ok &= expect(selected.source.find("add_one") < selected.source.find("selected"),
                     "device helper is emitted before its caller");
        ok &= expect(selected.source.find("kernel void unused") == std::string::npos,
                     "unselected kernels are excluded from MSL");
        ok &= expect(selected.source.find("simdgroup_barrier") != std::string::npos,
                     "NVVM warp synchronization becomes a SIMD-group barrier");
        ok &= expect(selected.source.find("add_one(41, cm_thread_position)") !=
                         std::string::npos &&
                         selected.source.find("thread_position_in_threadgroup") !=
                             std::string::npos,
                     "transitive GPU builtins are threaded through device helper calls");
    }

    const metal::NvvmToMslResult missing =
        metal::compile_nvvm_to_msl(kNvvmSelectedCall, "selected.ll", "missing");
    ok &= expect(!missing.ok && missing.error.find("not found") != std::string::npos,
                 "missing selected NVVM kernels fail explicitly");

    const metal::NvvmToMslResult aggregate_gep =
        metal::compile_nvvm_to_msl(kNvvmAggregateGep, "aggregate-gep.ll",
                                    "aggregate_gep");
    ok &= expect(aggregate_gep.ok,
                 "nested aggregate GEP lowers through data-layout byte offsets");
    if (aggregate_gep.ok) {
        const std::string printed = ir::print(aggregate_gep.gpu_ir);
        ok &= expect(printed.find("pointer_offset") != std::string::npos &&
                         printed.find("4: i64") != std::string::npos,
                     "aggregate field offset is preserved in CuMetal IR");
    }

    ir::NvvmImportOptions phi_options;
    phi_options.source_name = "constant-phi.ll";
    phi_options.entry_name = "constant_phi";
    const ir::NvvmImportResult constant_phi =
        ir::import_nvvm_llvm_ir(kNvvmConstantPhi, phi_options);
    ok &= expect(constant_phi.ok,
                 "constant phi inputs are materialized on predecessor edges");

    const metal::NvvmToMslResult shared_return_phi =
        metal::compile_nvvm_to_msl(kNvvmSharedReturnPhi, "shared-return-phi.ll",
                                   "shared_return_phi");
    ok &= expect(shared_return_phi.ok &&
                     shared_return_phi.source.find("int nested_returns(") !=
                         std::string::npos &&
                     shared_return_phi.source.find("return v") != std::string::npos,
                 "shared value-return joins reconverge before emitting their PHI return");

    const metal::NvvmToMslResult constant_global =
        metal::compile_nvvm_to_msl(kNvvmConstantGlobal, "constant-global.ll",
                                   "constant_global");
    ok &= expect(constant_global.ok &&
                     constant_global.source.find("constant uchar table[8]") !=
                         std::string::npos &&
                     constant_global.source.find("0x44, 0x33, 0x22, 0x11") !=
                         std::string::npos,
                 "NVVM constant globals preserve their exact data-layout bytes in MSL");

    const metal::NvvmToMslResult noncanonical_loop =
        metal::compile_nvvm_to_msl(kNvvmNoncanonicalLoop,
                                   "noncanonical-loop.ll",
                                   "noncanonical_loop");
    ok &= expect(noncanonical_loop.ok &&
                     noncanonical_loop.source.find("switch (cm_block_state)") ==
                         std::string::npos &&
                     noncanonical_loop.source.find("while (true)") !=
                         std::string::npos,
                 "noncanonical loop exits lower as structured control flow");

    const metal::NvvmToMslResult dynamic_private_shuffle =
        metal::compile_nvvm_to_msl(kNvvmDynamicPrivateShuffleLoop,
                                   "dynamic-private-shuffle.ll",
                                   "dynamic_private_shuffle");
    ok &= expect(dynamic_private_shuffle.ok &&
                     dynamic_private_shuffle.source.find("while (true)") !=
                         std::string::npos &&
                     dynamic_private_shuffle.source.find("simd_shuffle") !=
                         std::string::npos,
                 "runtime-bounded private shuffle loops remain dynamic instead of "
                 "being guessed into a fixed aggregate width");

    const metal::NvvmToMslResult nested_multi_exit_loop =
        metal::compile_nvvm_to_msl(kNvvmNestedMultiExitLoop,
                                   "nested-multi-exit-loop.ll",
                                   "nested_multi_exit_loop");
    ok &= expect(nested_multi_exit_loop.ok,
                 "nested multi-exit loop lowers: " +
                     nested_multi_exit_loop.error);
    if (nested_multi_exit_loop.ok) {
        ok &= expect(
            nested_multi_exit_loop.source.find("switch (cm_block_state)") ==
                    std::string::npos &&
                nested_multi_exit_loop.source.find("simdgroup_barrier") !=
                    std::string::npos,
            "nested multi-exit loops preserve barriers without per-lane dispatch");
        ok &= expect(nested_multi_exit_loop.source.find("continue;") !=
                         std::string::npos,
                     "non-local nested-loop exits continue the enclosing loop");
    }

    const metal::NvvmToMslResult irreducible_barrier =
        metal::compile_nvvm_to_msl(kNvvmIrreducibleBarrier,
                                   "irreducible-barrier.ll",
                                   "irreducible_barrier");
    ok &= expect(!irreducible_barrier.ok &&
                     irreducible_barrier.error.find("barrier-containing call graph") !=
                         std::string::npos,
                 "irreducible barrier CFGs fail instead of using a per-lane dispatcher");

    const metal::NvvmToMslResult irreducible_dispatcher =
        metal::compile_nvvm_to_msl(kNvvmIrreducibleDispatcher,
                                   "irreducible-dispatcher.ll",
                                   "irreducible_dispatcher");
    ok &= expect(irreducible_dispatcher.ok,
                 "barrier-free irreducible CFG lowers through dispatcher: " +
                     irreducible_dispatcher.error);
    if (irreducible_dispatcher.ok) {
        ok &= expect(
            irreducible_dispatcher.source.find("switch (cm_block_state)") !=
                std::string::npos,
            "irreducible CFG selects dispatcher fallback");
        ok &= expect(!has_duplicate_ssa_declaration(
                         irreducible_dispatcher.source),
                     "dispatcher predeclares each SSA local exactly once");
    }

    const metal::NvvmToMslResult generic_device_pointer =
        metal::compile_nvvm_to_msl(kNvvmGenericDevicePointer,
                                   "generic-device-pointer.ll",
                                   "generic_device_pointer");
    ok &= expect(generic_device_pointer.ok &&
                     generic_device_pointer.source.find(
                         "void store_helper(\n    device uchar* out") !=
                         std::string::npos &&
                     generic_device_pointer.source.find(
                         "reinterpret_cast<thread cm_alias_uchar*>(arg0)") ==
                         std::string::npos,
                 "generic helper pointers inherit concrete device address spaces from callers");

    const metal::NvvmToMslResult kernel_descriptor_pointer =
        metal::compile_nvvm_to_msl(kNvvmKernelDescriptorPointer,
                                   "kernel-descriptor-pointer.ll",
                                   "kernel_descriptor_pointer");
    ok &= expect(kernel_descriptor_pointer.ok &&
                     kernel_descriptor_pointer.source.find(
                         "device uchar* descriptor_element(") != std::string::npos &&
                     kernel_descriptor_pointer.source.find(
                         "reinterpret_cast<device cm_alias_uchar*>") != std::string::npos,
                 "host-populated pointer fields in kernel descriptors resolve as device pointers");

    const metal::NvvmToMslResult byval_aggregate_memcpy =
        metal::compile_nvvm_to_msl(kNvvmByvalAggregateMemcpy,
                                   "byval-aggregate-memcpy.ll",
                                   "byval_aggregate_memcpy");
    ok &= expect(byval_aggregate_memcpy.ok &&
                     byval_aggregate_memcpy.source.find(
                         "reinterpret_cast<device cm_alias_uint*>") != std::string::npos,
                 "aggregate memcpy between host-populated descriptor buffers retains "
                 "per-use device pointer provenance: " +
                     byval_aggregate_memcpy.error);

    const metal::NvvmToMslResult dead_generic_helper =
        metal::compile_nvvm_to_msl(kNvvmDeadGenericHelper, "dead-generic-helper.ll",
                                   "dead_helper_kernel");
    ok &= expect(dead_generic_helper.ok &&
                     dead_generic_helper.source.find("dead_add") == std::string::npos,
                 "device helpers no kernel reaches are pruned instead of refused: " +
                     dead_generic_helper.error);

    const metal::NvvmToMslResult storeless_field_private_copy =
        metal::compile_nvvm_to_msl(kNvvmStorelessFieldPrivateCopy,
                                   "storeless-field-private-copy.ll",
                                   "storeless_field_private_copy");
    ok &= expect(storeless_field_private_copy.ok &&
                     storeless_field_private_copy.source.find(
                         "device uchar* descriptor_at__cm_device(device uchar*") !=
                         std::string::npos &&
                     storeless_field_private_copy.source.find(
                         "device uchar* descriptor_at__cm_thread(thread uchar*") !=
                         std::string::npos &&
                     storeless_field_private_copy.source.find(
                         "reinterpret_cast<thread cm_alias_uchar*>(arg0)") == std::string::npos,
                 "a storeless pointer field read through a private descriptor copy "
                 "defaults to device memory in every clone: " +
                     storeless_field_private_copy.error);

    const metal::NvvmToMslResult mixed_return_per_call_site =
        metal::compile_nvvm_to_msl(kNvvmMixedReturnPerCallSite,
                                   "mixed-return-per-call-site.ll",
                                   "mixed_return_kernel");
    ok &= expect(mixed_return_per_call_site.ok &&
                     mixed_return_per_call_site.source.find(
                         "thread uchar* bump__cm_thread(thread uchar*") !=
                         std::string::npos &&
                     mixed_return_per_call_site.source.find(
                         "device uchar* bump__cm_device(device uchar*") !=
                         std::string::npos &&
                     mixed_return_per_call_site.source.find("as_type<ulong>") ==
                         std::string::npos &&
                     mixed_return_per_call_site.source.find("_space") == std::string::npos,
                 "a helper returning its reference argument gets one clone per address "
                 "space, and each call site's result takes the operand's space: " +
                     mixed_return_per_call_site.error);

    const metal::NvvmToMslResult unrepresentable_mixed_return =
        metal::compile_nvvm_to_msl(kNvvmUnrepresentableMixedReturn,
                                   "unrepresentable-mixed-return.ll",
                                   "unrepresentable_return_kernel");
    ok &= expect(!unrepresentable_mixed_return.ok &&
                     unrepresentable_mixed_return.error.find("address space") !=
                         std::string::npos &&
                     unrepresentable_mixed_return.error.find("internal:") ==
                         std::string::npos,
                 "a pointer return merging non-argument sources of different address "
                 "spaces is refused with a precise diagnostic: " +
                     unrepresentable_mixed_return.error);

    const metal::NvvmToMslResult inline_asm_idioms =
        metal::compile_nvvm_to_msl(kNvvmInlineAsmIdioms, "inline-asm-idioms.ll",
                                   "asm_idioms");
    ok &= expect(inline_asm_idioms.ok &&
                     inline_asm_idioms.source.find("half(") != std::string::npos &&
                     inline_asm_idioms.source.find(" / ") != std::string::npos &&
                     inline_asm_idioms.source.find(">> ") != std::string::npos &&
                     inline_asm_idioms.source.find("32u") != std::string::npos &&
                     inline_asm_idioms.source.find("<< uint(3)") != std::string::npos &&
                     inline_asm_idioms.source.find("uint(3) < 32") != std::string::npos,
                 "inline PTX idioms lower through the PTX instruction importer: " +
                     inline_asm_idioms.error);

    const metal::NvvmToMslResult inline_asm_vector =
        metal::compile_nvvm_to_msl(kNvvmInlineAsmVectorOperands, "inline-asm-vector.ll",
                                   "asm_vector");
    ok &= expect(inline_asm_vector.ok &&
                     inline_asm_vector.source.find(
                         "cm_scoped_store_u64(",
                         inline_asm_vector.source.find("void cm_scoped_store_u64(") + 1) !=
                         std::string::npos &&
                     inline_asm_vector.source.find(
                         "cm_scoped_load_u64(",
                         inline_asm_vector.source.find("ulong cm_scoped_load_u64(") + 1) !=
                         std::string::npos,
                 "inline PTX vector operands stay in their statement and the scoped "
                 "pair lowers to one lock-bank store and load: " +
                     inline_asm_vector.error);
    ok &= expect(inline_asm_vector.ok &&
                     inline_asm_vector.source.find(
                         "cm_scoped_store_u64(coherent(device) device ulong* payload") !=
                         std::string::npos &&
                     inline_asm_vector.source.find(
                         "cm_scoped_load_u64(coherent(device) device ulong* payload") !=
                         std::string::npos &&
                     inline_asm_vector.source.find(
                         "reinterpret_cast<coherent(device) device cm_alias_ulong*>") !=
                         std::string::npos,
                 "direct-source scoped vector accesses preserve device-coherent payload pointers");

    const metal::NvvmToMslResult inline_asm_control_flow =
        metal::compile_nvvm_to_msl(kNvvmInlineAsmControlFlow, "inline-asm-branch.ll",
                                   "asm_branch");
    ok &= expect(!inline_asm_control_flow.ok &&
                     inline_asm_control_flow.error.find("control flow") != std::string::npos,
                 "inline PTX branches are refused with a precise diagnostic: " +
                     inline_asm_control_flow.error);

    const metal::NvvmToMslResult static_threadgroup_global =
        metal::compile_nvvm_to_msl(kNvvmStaticThreadgroupGlobal,
                                   "static-threadgroup-global.ll",
                                   "static_threadgroup_global");
    ok &= expect(static_threadgroup_global.ok &&
                     static_threadgroup_global.source.find(
                         "threadgroup uchar cm_shared_shared_bytes[32]") !=
                         std::string::npos &&
                     static_threadgroup_global.source.find(
                         "threadgroup uchar* cm_shared_shared_bytes") !=
                         std::string::npos &&
                     static_threadgroup_global.source.find(
                         "shared_helper(value, cm_shared_shared_bytes)") !=
                         std::string::npos,
                 "static CUDA shared globals become kernel-local arrays threaded through helpers");

    const metal::NvvmToMslResult dynamic_threadgroup_global =
        metal::compile_nvvm_to_msl(kNvvmDynamicThreadgroupGlobal,
                                   "dynamic-threadgroup-global.ll",
                                   "dynamic_threadgroup_global");
    ok &= expect(dynamic_threadgroup_global.ok &&
                     dynamic_threadgroup_global.source.find(
                         "threadgroup uchar* cm_shared_dynamic_bytes [[threadgroup(0)]]") !=
                         std::string::npos &&
                     dynamic_threadgroup_global.source.find(
                         "dynamic_helper(value, cm_shared_dynamic_bytes)") !=
                         std::string::npos &&
                     dynamic_threadgroup_global.source.find(
                         "threadgroup uchar cm_shared_dynamic_bytes[") ==
                         std::string::npos,
                 "extern CUDA shared globals use runtime-sized Metal threadgroup binding 0");

    const metal::NvvmToMslResult multiple_dynamic_threadgroup_globals =
        metal::compile_nvvm_to_msl(kNvvmMultipleDynamicThreadgroupGlobals,
                                   "multiple-dynamic-threadgroup-globals.ll",
                                   "multiple_dynamic_threadgroup_globals");
    const std::string& aliased = multiple_dynamic_threadgroup_globals.source;
    ok &= expect(multiple_dynamic_threadgroup_globals.ok &&
                     aliased.find("[[threadgroup(0)]]") != std::string::npos &&
                     aliased.find("[[threadgroup(1)]]") == std::string::npos &&
                     aliased.find("    threadgroup uchar* cm_shared_") != std::string::npos,
                 "extern shared arrays all start at the one dynamic allocation: " +
                     multiple_dynamic_threadgroup_globals.error);

    const metal::NvvmToMslResult helper_defined_after_kernel =
        metal::compile_nvvm_to_msl(kNvvmHelperDefinedAfterKernel,
                                   "helper-defined-after-kernel.ll",
                                   "kernel_before_helper");
    const std::size_t helper_declaration =
        helper_defined_after_kernel.source.find("uint later_helper(uint value);");
    const std::size_t kernel_definition =
        helper_defined_after_kernel.source.find("kernel void kernel_before_helper(");
    ok &= expect(helper_defined_after_kernel.ok &&
                     helper_declaration != std::string::npos &&
                     kernel_definition != std::string::npos &&
                     helper_declaration < kernel_definition,
                 "device helpers are declared before kernels regardless of LLVM order");

    const metal::NvvmToMslResult mixed_device_threadgroup_phi =
        metal::compile_nvvm_to_msl(kNvvmMixedDeviceThreadgroupPhi,
                                   "mixed-device-threadgroup-phi.ll",
                                   "mixed_device_threadgroup_phi");
    if (!mixed_device_threadgroup_phi.ok) {
        std::cerr << "mixed pointer lowering: "
                  << mixed_device_threadgroup_phi.error << "\n";
    }
    ok &= expect(mixed_device_threadgroup_phi.ok &&
                     mixed_device_threadgroup_phi.source.find(
                         "read_generic_word__cm_device") != std::string::npos &&
                     mixed_device_threadgroup_phi.source.find(
                         "read_generic_word__cm_threadgroup") != std::string::npos &&
                     mixed_device_threadgroup_phi.source.find("ulong v7") !=
                         std::string::npos &&
                     mixed_device_threadgroup_phi.source.find("v7_space == 1u") !=
                         std::string::npos &&
                     mixed_device_threadgroup_phi.source.find(
                         "reinterpret_cast<device cm_alias_uchar*>(v7)") != std::string::npos &&
                     mixed_device_threadgroup_phi.source.find(
                         "reinterpret_cast<threadgroup cm_alias_uchar*>(v7)") != std::string::npos,
                 "mixed CUDA generic-pointer PHIs dispatch concrete device and threadgroup helper specializations");
    if (mixed_device_threadgroup_phi.ok) {
        ok &= expect(ir::verify(mixed_device_threadgroup_phi.gpu_ir).ok &&
                         ir::verify(mixed_device_threadgroup_phi.metal_ir).ok,
                     "generic-pointer edges verify before specialization and with explicit mixed tags afterward");
    }

    const metal::NvvmToMslResult malformed_phi =
        metal::compile_nvvm_to_msl(kNvvmMalformedPhi, "malformed-phi.ll",
                                   "malformed_phi");
    ok &= expect(!malformed_phi.ok &&
                     malformed_phi.error.find("invalid LLVM/NVVM module") !=
                         std::string::npos,
                 "malformed LLVM PHIs fail verification instead of reaching importer assertions");

    const metal::NvvmToMslResult undef_phi =
        metal::compile_nvvm_to_msl(kNvvmUndefPhi, "undef-phi.ll", "undef_phi");
    ok &= expect(undef_phi.ok && undef_phi.source.find("if (") != std::string::npos &&
                     (undef_phi.source.find("float(0)") != std::string::npos ||
                      undef_phi.source.find("= 0;") != std::string::npos),
                 "diamond CFGs hoist PHIs and refine undef inputs to typed zero");

    const metal::NvvmToMslResult poison_phi =
        metal::compile_nvvm_to_msl(kNvvmPoisonPhi, "poison-phi.ll", "poison_phi");
    ok &= expect(!poison_phi.ok &&
                     poison_phi.error.find("phi incoming value is not representable") !=
                         std::string::npos,
                 "poison phi inputs remain an explicit diagnostic");

    const metal::NvvmToMslResult inline_shuffle = metal::compile_nvvm_to_msl(
        kNvvmInlineShuffle, "inline-shuffle.ll", "inline_shuffle");
    ok &= expect(inline_shuffle.ok &&
                     inline_shuffle.source.find("thread_index_in_simdgroup") !=
                         std::string::npos &&
                     inline_shuffle.source.find("simd_shuffle(") != std::string::npos &&
                     inline_shuffle.source.find(" <= ") != std::string::npos &&
                     inline_shuffle.source.find(" + ") != std::string::npos &&
                     inline_shuffle.source.find(" - ") != std::string::npos &&
                     inline_shuffle.source.find(" >= ") != std::string::npos &&
                     inline_shuffle.source.find("simd_shuffle_down(") == std::string::npos &&
                     inline_shuffle.source.find("simd_shuffle_up(") == std::string::npos,
                 "CUDA shuffle inline assembly preserves PTX clamp and self-lane fallback semantics");

    const metal::NvvmToMslResult bitcast =
        metal::compile_nvvm_to_msl(kNvvmBitcast, "bitcast.ll", "bitcast_kernel");
    ok &= expect(bitcast.ok && bitcast.source.find("as_type<uint>(") != std::string::npos,
                 "LLVM and CUDA scalar bit reinterpretation lower through Metal as_type");

    const metal::NvvmToMslResult memcpy =
        metal::compile_nvvm_to_msl(kNvvmMemcpy, "memcpy.ll", "memcpy_kernel");
    ok &= expect(memcpy.ok &&
                     memcpy.source.find("reinterpret_cast<device cm_alias_uint*>") != std::string::npos,
                 "constant-length aligned LLVM memcpy expands into typed Metal loads and stores");

    const metal::NvvmToMslResult memset = metal::compile_nvvm_to_msl(
        kNvvmMemset, "memset.ll", "memset_kernel");
    ok &= expect(memset.ok &&
                     memset.source.find("1515870810") != std::string::npos &&
                     memset.source.find("reinterpret_cast<device cm_alias_uint*>") !=
                         std::string::npos,
                 "constant-length aligned LLVM memset expands into repeated typed Metal stores");

    const metal::NvvmToMslResult value_returning_helper = metal::compile_nvvm_to_msl(
        kNvvmValueReturningHelper, "scale_add.ll", "scale_add_kernel");
    ok &= expect(value_returning_helper.ok &&
                     value_returning_helper.source.find("float scale_add(") !=
                         std::string::npos &&
                     value_returning_helper.source.find("return v") != std::string::npos &&
                     value_returning_helper.source.find("= scale_add(") != std::string::npos,
                 "value-returning device helpers preserve their return operand in MSL");

    const metal::NvvmToMslResult isolated_fp64_multiply =
        metal::compile_nvvm_to_msl(kNvvmIsolatedFp64Multiply,
                                   "isolated-fp64-multiply.ll",
                                   "isolated_fp64_multiply");
    ok &= expect(isolated_fp64_multiply.ok &&
                     isolated_fp64_multiply.source.find("double v") ==
                         std::string::npos &&
                     isolated_fp64_multiply.source.find(
                         "cumetal-semantic-quality: performance_degraded") !=
                         std::string::npos &&
                     isolated_fp64_multiply.source.find("0x") ==
                         std::string::npos &&
                     isolated_fp64_multiply.source.find(" * ") !=
                         std::string::npos,
                 "isolated float-to-double multiply chains demote explicitly for Metal");

    const std::string hypot_nvvm = R"llvm(
target datalayout = "e-p:64:64-i64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
define ptx_kernel void @hypot_probe(ptr %input, ptr %output) {
  %x = load double, ptr %input, align 8
  %r = call double @__nv_hypot(double %x, double %x)
  store double %r, ptr %output, align 8
  ret void
}
declare double @__nv_hypot(double, double)
)llvm";
    for (const char* mode : {"fast48", "wide48", "ieee64"}) {
        const auto result = metal::compile_nvvm_to_msl(
            hypot_nvvm, "hypot.ll", "hypot_probe", mode);
        const bool fallback = result.source.find(ir::kFp64LibdeviceViaF32Caveat) !=
                              std::string::npos;
        const bool reduced = result.source.find(ir::kWide48HypotCaveat) !=
                             std::string::npos;
        const bool exact = result.source.find("cumetal-semantic-quality: exact") !=
                           std::string::npos;
        ok &= expect(result.ok && reduced == (std::string(mode) == "wide48") &&
                         (std::string(mode) != "wide48" || !exact),
                     "wide48 hypot identifies reduced-precision semantics");
        ok &= expect(result.ok && fallback == (std::string(mode) == "fast48"),
                     std::string("hypot reports binary32 fallback only in fast48: ") +
                         mode + " " + result.error);
    }

    const metal::NvvmToMslResult general_fp64 =
        metal::compile_nvvm_to_msl(kNvvmUnsupportedFp64,
                                   "unsupported-fp64.ll", "unsupported_fp64");
    ok &= expect(general_fp64.ok &&
                     general_fp64.source.find("cm_fp64_fast_add(") !=
                         std::string::npos &&
                     general_fp64.source.find("vf64_f64_to_f32(") !=
                         std::string::npos &&
                     general_fp64.source.find("double v") == std::string::npos,
                 "general FP64 arithmetic uses raw binary64 software ALU helpers");

    const metal::NvvmToMslResult float_frexp_via_double_abi =
        metal::compile_nvvm_to_msl(kNvvmFloatFrexpViaDoubleAbi,
                                   "float-frexp-via-double-abi.ll",
                                   "float_frexp_via_double_abi");
    ok &= expect(float_frexp_via_double_abi.ok &&
                     float_frexp_via_double_abi.source.find("double v") ==
                     std::string::npos &&
                     float_frexp_via_double_abi.source.find(
                         "frexp(value, *reinterpret_cast<thread cm_alias_int*>(&v") !=
                         std::string::npos,
                 "float frexp round-trips through CUDA's double ABI without FP64 arithmetic");

    const metal::NvvmToMslResult dynamic_memcpy = metal::compile_nvvm_to_msl(
        kNvvmDynamicMemcpy, "dynamic-memcpy.ll", "dynamic_memcpy");
    ok &= expect(!dynamic_memcpy.ok &&
                     dynamic_memcpy.error.find("dynamic-length LLVM memcpy") != std::string::npos,
                 "dynamic-length LLVM memcpy remains an explicit diagnostic");

    const metal::NvvmToMslResult dynamic_memset = metal::compile_nvvm_to_msl(
        kNvvmDynamicMemset, "dynamic-memset.ll", "dynamic_memset");
    ok &= expect(!dynamic_memset.ok &&
                     dynamic_memset.error.find("dynamic-length LLVM memset") !=
                         std::string::npos,
                 "dynamic-length LLVM memset remains an explicit diagnostic");

    const metal::NvvmToMslResult cuda_legacy_atomic =
        metal::compile_nvvm_to_msl(kNvvmCudaLegacyAtomic,
                                   "cuda-legacy-atomic.ll",
                                   "cuda_legacy_atomic");
    ok &= expect(cuda_legacy_atomic.ok &&
                     cuda_legacy_atomic.source.find(
                         "atomic_fetch_add_explicit") != std::string::npos &&
                     cuda_legacy_atomic.source.find("memory_order_relaxed") !=
                         std::string::npos &&
                     cuda_legacy_atomic.source.find("device atomic_uint*") !=
                         std::string::npos,
                 "legacy CUDA seq_cst atomicrmw spelling lowers with CUDA-relaxed Metal semantics");

#if CUMETAL_TEST_LEGACY_NVVM_ATOMICS
    struct SystemAtomicCase {
        const char* intrinsic;
        const char* operation;
        const char* metal_callee;
        bool is_signed = false;
        bool is_cas = false;
    };
    const SystemAtomicCase system_atomic_cases[] = {
        {"add.gen.i", "add", "atomic_fetch_add_explicit"},
        {"exch.gen.i", "exch", "atomic_exchange_explicit"},
        {"and.gen.i", "and", "atomic_fetch_and_explicit"},
        {"or.gen.i", "or", "atomic_fetch_or_explicit"},
        {"xor.gen.i", "xor", "atomic_fetch_xor_explicit"},
        {"max.gen.i", "max", "atomic_fetch_max_explicit", true},
        {"min.gen.i", "min", "atomic_fetch_min_explicit", true},
        {"cas.gen.i", "cas", "cm_atomic_cas_device_u32", false, true},
    };
    for (const SystemAtomicCase& test : system_atomic_cases) {
        for (unsigned address_space : {0u, 1u}) {
            const std::string intrinsic = std::string("llvm.nvvm.atomic.") +
                test.intrinsic + ".sys.i32.p" + std::to_string(address_space);
            const metal::NvvmToMslResult compiled = metal::compile_nvvm_to_msl(
                nvvm_system_atomic_ir(intrinsic, "i32",
                                      address_space == 0 ? "ptr" : "ptr addrspace(1)",
                                      test.is_cas ? "i32 7, i32 9" : "i32 7",
                                      test.is_cas ? "i32, i32" : "i32"),
                "system-atomic.ll", "system_atomic");
            ok &= expect(compiled.ok, intrinsic + " lowers: " + compiled.error);
            if (!compiled.ok) continue;

            const ir::Operation* atomic = nullptr;
            const ir::Operation* store = nullptr;
            for (const auto& function : compiled.gpu_ir.functions) {
                for (const auto& block : function.blocks) {
                    for (const auto& operation : block.operations) {
                        if (operation.opcode == ir::OpCode::kAtomic) atomic = &operation;
                        if (operation.opcode == ir::OpCode::kStore) store = &operation;
                    }
                }
            }
            ok &= expect(atomic != nullptr, intrinsic + " imports a typed atomic");
            if (atomic == nullptr) continue;
            ok &= expect(atomic->memory_scope == ir::MemoryScope::kSystem &&
                             atomic->memory_ordering == ir::MemoryOrdering::kRelaxed &&
                             atomic->attributes.contains("metal_uma_system_scope") &&
                             atomic->attributes.at("metal_uma_system_scope") == "true" &&
                             atomic->attributes.contains("atomic_op") &&
                             atomic->attributes.at("atomic_op") == test.operation,
                         intrinsic + " retains relaxed system semantics");
            const bool signed_atomic = atomic->attributes.contains("signed") &&
                                       atomic->attributes.at("signed") == "true";
            ok &= expect(signed_atomic == test.is_signed &&
                             compiled.source.find(test.is_signed ? "device atomic_int*"
                                                                 : "device atomic_uint*") !=
                                 std::string::npos &&
                             compiled.source.find(test.metal_callee) != std::string::npos,
                         intrinsic + " selects the correct Metal operation and signedness");
            ok &= expect(atomic->operands.size() == (test.is_cas ? 3u : 2u) &&
                             atomic->operands[1].text == "7" &&
                             (!test.is_cas || atomic->operands[2].text == "9"),
                         intrinsic + " retains the value and CAS compare/replace order");
            ok &= expect(atomic->results.size() == 1 &&
                             atomic->result_types == std::vector{ir::Type::integer(32)} &&
                             store != nullptr && store->operands.size() == 2 &&
                             store->operands[1].kind == ir::OperandKind::kValue &&
                             store->operands[1].value == atomic->results.front(),
                         intrinsic + " returns the old value to its user");
        }
    }

    const metal::NvvmToMslResult helper_system_atomic = metal::compile_nvvm_to_msl(
        kNvvmHelperSystemAtomic, "helper-system-atomic.ll", "helper_system_atomic");
    ok &= expect(helper_system_atomic.ok &&
                     helper_system_atomic.source.find("system_atomic_helper(") !=
                         std::string::npos &&
                     helper_system_atomic.source.find("atomic_fetch_add_explicit") !=
                         std::string::npos,
                 "system atomics accept device pointers inferred through PHIs and generic helpers: " +
                     helper_system_atomic.error);

    struct InvalidSystemAtomicCase {
        std::string input;
        const char* description;
        const char* diagnostic = "unsupported NVVM system atomic";
    };
    const InvalidSystemAtomicCase invalid_system_atomics[] = {
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.add.gen.i.sys.i64.p0", "i64", "ptr",
                               "i64 7", "i64"), "64-bit system atomics"},
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.add.gen.f.sys.f32.p0", "float", "ptr",
                               "float 1.0", "float"), "floating system atomics"},
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.unknown.gen.i.sys.i32.p0"),
         "unknown system atomic operations"},
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.min.gen.ui.sys.i32.p0"),
         "nonexistent unsigned system min intrinsics"},
        // LLVM verifies recognized intrinsic signatures before import.
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.cas.gen.i.sys.i32.p0"),
         "system CAS missing its replacement value", "invalid LLVM/NVVM module"},
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.add.gen.i.sys.i32.p0", "i64"),
         "system atomics with a mismatched result type", "invalid LLVM/NVVM module"},
        {nvvm_system_atomic_ir("llvm.nvvm.atomic.add.gen.i.sys.i32.p0", "i32", "ptr",
                               "i64 7", "i64"), "system atomics with a mismatched value type",
         "invalid LLVM/NVVM module"},
        {kNvvmSharedSystemAtomic, "system atomics on shared storage cast to generic",
         "NVVM system atomics require device storage"},
        {kNvvmPrivateSystemAtomic, "system atomics on private storage",
         "NVVM system atomics require device storage"},
    };
    for (const InvalidSystemAtomicCase& test : invalid_system_atomics) {
        const metal::NvvmToMslResult rejected =
            metal::compile_nvvm_to_msl(test.input, "invalid-system-atomic.ll");
        ok &= expect(!rejected.ok && rejected.error.find(test.diagnostic) != std::string::npos,
                     std::string(test.description) + " fail explicitly: " + rejected.error);
    }
#endif

    const metal::NvvmToMslResult xor_atomic =
        metal::compile_nvvm_to_msl(kNvvmUnsupportedAtomic,
                                   "unsupported-atomic.ll",
                                   "unsupported_atomic");
    ok &= expect(xor_atomic.ok &&
                     xor_atomic.source.find("atomic_fetch_xor_explicit") !=
                         std::string::npos,
                 "typed NVVM lowering supports 32-bit atomic xor");

    const metal::NvvmToMslResult cuda_cmpxchg =
        metal::compile_nvvm_to_msl(kNvvmCudaCmpXchg,
                                   "cuda-cmpxchg.ll", "cuda_cmpxchg");
    ok &= expect(cuda_cmpxchg.ok &&
                     cuda_cmpxchg.source.find("cm_atomic_cas_device_u32") !=
                         std::string::npos &&
                     cuda_cmpxchg.source.find(
                         "atomic_compare_exchange_weak_explicit") !=
                         std::string::npos,
                 "CUDA cmpxchg imports its old-value and success tuple through a retrying Metal CAS");

    const metal::NvvmToMslResult float_atomic_asm =
        metal::compile_nvvm_to_msl(kNvvmFloatAtomicAsm,
                                   "float-atomic-asm.ll", "float_atomic_asm");
    ok &= expect(float_atomic_asm.ok &&
                     float_atomic_asm.source.find(
                         "atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>") !=
                         std::string::npos &&
                     float_atomic_asm.source.find("memory_order_relaxed") !=
                         std::string::npos,
                 "the CUDA overlay's inline-PTX float atomicAdd lowers to Metal's native "
                 "device atomic_float add: " + float_atomic_asm.error);

    const metal::NvvmToMslResult float_atomic_rmw =
        metal::compile_nvvm_to_msl(kNvvmFloatAtomicRmw,
                                   "float-atomic-rmw.ll", "float_atomic_rmw");
    ok &= expect(float_atomic_rmw.ok &&
                     float_atomic_rmw.source.find(
                         "atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>") !=
                         std::string::npos &&
                     float_atomic_rmw.source.find(
                         "cm_atomic_fadd_threadgroup(reinterpret_cast<threadgroup atomic_uint*>") !=
                         std::string::npos &&
                     float_atomic_rmw.source.find(
                         "float cm_atomic_fadd_threadgroup(threadgroup atomic_uint* pointer, float value)") !=
                         std::string::npos &&
                     float_atomic_rmw.source.find("atomic_compare_exchange_weak_explicit") !=
                         std::string::npos &&
                     float_atomic_rmw.source.find("atomic_float*>(cm_shared") ==
                         std::string::npos,
                 "atomicrmw fadd/fsub lower to native device atomic_float and a "
                 "threadgroup CAS helper: " + float_atomic_rmw.error);

    const metal::NvvmToMslResult float_atomic_max =
        metal::compile_nvvm_to_msl(kNvvmFloatAtomicMax,
                                   "float-atomic-max.ll", "float_atomic_max");
    ok &= expect(!float_atomic_max.ok &&
                     float_atomic_max.error.find(
                         "unsupported Metal float atomic operation 'fmax'") !=
                         std::string::npos,
                 "float atomic min/max remain an explicit diagnostic");
    if (!cuda_cmpxchg.ok) std::cerr << cuda_cmpxchg.error << "\n";

    const metal::NvvmToMslResult cuda_cmpxchg64_helper =
        metal::compile_nvvm_to_msl(kNvvmCudaCmpXchg64Helper,
                                   "cuda-cmpxchg64-helper.ll",
                                   "cuda_cmpxchg64_helper");
    ok &= expect(cuda_cmpxchg64_helper.ok &&
                     cuda_cmpxchg64_helper.source.find(
                         "cm_wide_atomic_cas_device_u64") != std::string::npos &&
                     cuda_cmpxchg64_helper.source.find(
                         "cm_atomic_lock_bank [[buffer(29)]]") !=
                         std::string::npos &&
                     cuda_cmpxchg64_helper.source.find("cas64_helper(") !=
                         std::string::npos &&
                     cuda_cmpxchg64_helper.source.find(
                         ", cm_atomic_lock_bank)") != std::string::npos,
                 "64-bit NVVM cmpxchg threads the lock bank through device helpers");
    if (!cuda_cmpxchg64_helper.ok) std::cerr << cuda_cmpxchg64_helper.error << "\n";

    const metal::NvvmToMslResult pointer_alignment = metal::compile_nvvm_to_msl(
        kNvvmPointerAlignment, "pointer-alignment.ll", "align_pointer");
    ok &= expect(pointer_alignment.ok &&
                     pointer_alignment.source.find("reinterpret_cast<ulong>") !=
                         std::string::npos &&
                     pointer_alignment.source.find("reinterpret_cast<device cm_alias_uchar*>") !=
                         std::string::npos,
                 "64-bit pointer alignment arithmetic preserves the Metal address space");

    const metal::NvvmToMslResult homogeneous_aggregate = metal::compile_nvvm_to_msl(
        kNvvmHomogeneousAggregate, "homogeneous-aggregate.ll", "aggregate_kernel");
    ok &= expect(homogeneous_aggregate.ok &&
                     homogeneous_aggregate.source.find("float4 make_float4(") !=
                         std::string::npos &&
                     homogeneous_aggregate.source.find("float4(") != std::string::npos &&
                     homogeneous_aggregate.source.find("[2]") != std::string::npos,
                 "homogeneous CUDA aggregates lower as native Metal vectors");

    const metal::NvvmToMslResult cuda_math =
        metal::compile_nvvm_to_msl(kNvvmCudaMathBuiltins, "cuda-math.ll", "cuda_math");
    ok &= expect(cuda_math.ok && cuda_math.source.find("fmin(") != std::string::npos &&
                     cuda_math.source.find("rsqrt(") != std::string::npos &&
                     cuda_math.source.find("exp2(") != std::string::npos &&
                     cuda_math.source.find("exp10(") != std::string::npos &&
                     cuda_math.source.find(
                         "cumetal-semantic-quality: tolerance_bounded") !=
                         std::string::npos &&
                     cuda_math.source.find("log2(") != std::string::npos &&
                     cuda_math.source.find("tanh(") != std::string::npos &&
                     cuda_math.source.find("round(") != std::string::npos &&
                     cuda_math.source.find("pow(") != std::string::npos &&
                     cuda_math.source.find("popcount(") != std::string::npos &&
                     cuda_math.source.find("32 - uint(clz(") != std::string::npos &&
                     cuda_math.source.find(" ? ") != std::string::npos,
                 "CUDA math and bit-count declarations map to semantics-correct Metal builtins");

    const metal::NvvmToMslResult cuda_math_ext =
        metal::compile_nvvm_to_msl(kNvvmCudaMathExtended, "cuda-math-ext.ll",
                                   "cuda_math_ext");
    ok &= expect(
        cuda_math_ext.ok &&
            cuda_math_ext.source.find("vf64_f64_to_f32(") != std::string::npos &&
            cuda_math_ext.source.find("cm_fp64_fast_f32_to_f64(") !=
                std::string::npos &&
            cuda_math_ext.source.find("exp(as_type<float>") != std::string::npos &&
            cuda_math_ext.source.find("cumetal-semantic-caveat: FP64 libdevice "
                                      "calls evaluate through binary32") !=
                std::string::npos &&
            cuda_math_ext.source.find("cumetal-semantic-quality: "
                                      "semantic_emulation") !=
                std::string::npos &&
            cuda_math_ext.source.find("= sin(") != std::string::npos &&
            cuda_math_ext.source.find("= cos(") != std::string::npos &&
            cuda_math_ext.source.find("modf(") != std::string::npos &&
            cuda_math_ext.source.find("frexp(") != std::string::npos &&
            cuda_math_ext.source.find("ldexp(") != std::string::npos &&
            cuda_math_ext.source.find("saturate(") != std::string::npos &&
            cuda_math_ext.source.find("pow(") != std::string::npos &&
            cuda_math_ext.source.find("float(n)") != std::string::npos &&
            cuda_math_ext.source.find(" / ") != std::string::npos &&
            cuda_math_ext.source.find("vf64_add_round(") !=
                std::string::npos &&
            cuda_math_ext.source.find("vf64_mul_round(") !=
                std::string::npos,
        "extended CUDA math surface lowers: fast builtins, pointer-out "
        "sincos/modf/frexp, integer-exponent pow, directed-rounding vf64 "
        "calls, and binary32-evaluated FP64 libdevice calls: " +
            cuda_math_ext.error);
    if (!cuda_math_ext.ok) std::cerr << cuda_math_ext.error << "\n";

    const metal::NvvmToMslResult heterogeneous_aggregate =
        metal::compile_nvvm_to_msl(kNvvmHeterogeneousAggregate,
                                   "heterogeneous-aggregate.ll",
                                   "heterogeneous_aggregate");
    ok &= expect(heterogeneous_aggregate.ok &&
                     heterogeneous_aggregate.source.find("struct mixed") !=
                         std::string::npos &&
                     heterogeneous_aggregate.source.find(
                         "mixed{integer, real, 7}") !=
                         std::string::npos &&
                     heterogeneous_aggregate.source.find(".field1") !=
                         std::string::npos,
                 "flat heterogeneous LLVM aggregates use typed MSL brace initialization");

    const metal::NvvmToMslResult nested_aggregate =
        metal::compile_nvvm_to_msl(kNvvmNestedAggregate,
                                   "nested-aggregate.ll",
                                   "nested_aggregate");
    ok &= expect(nested_aggregate.ok &&
                     nested_aggregate.source.find("struct Inner") !=
                         std::string::npos &&
                     nested_aggregate.source.find("struct Outer") !=
                         std::string::npos &&
                     nested_aggregate.source.find("Inner{") !=
                         std::string::npos &&
                     nested_aggregate.source.find("Outer{") !=
                         std::string::npos,
                 "nested LLVM insertvalue/extractvalue paths lower as typed nested aggregates");
    if (!nested_aggregate.ok) std::cerr << nested_aggregate.error << "\n";

    const metal::NvvmToMslResult incomplete_nested_aggregate =
        metal::compile_nvvm_to_msl(kNvvmIncompleteNestedAggregate,
                                   "incomplete-nested-aggregate.ll",
                                   "incomplete_nested_aggregate");
    ok &= expect(!incomplete_nested_aggregate.ok &&
                     incomplete_nested_aggregate.error.find(
                         "uninitialized aggregate element") != std::string::npos,
                 "nested aggregate reads reject uninitialized leaves explicitly");

    const metal::NvvmToMslResult oversized_aggregate =
        metal::compile_nvvm_to_msl(kNvvmOversizedAggregate,
                                   "oversized-aggregate.ll",
                                   "oversized_aggregate");
    ok &= expect(!oversized_aggregate.ok &&
                     oversized_aggregate.error.find("bounded aggregate") !=
                         std::string::npos,
                 "aggregate import rejects structures beyond its documented bounds");

    const metal::NvvmToMslResult noalias_scope = metal::compile_nvvm_to_msl(
        kNvvmNoaliasScope, "noalias-scope.ll", "noalias_scope");
    ok &= expect(noalias_scope.ok &&
                     noalias_scope.source.find("noalias.scope") == std::string::npos,
                 "LLVM alias-analysis scope markers erase before Metal lowering");

    const metal::NvvmToMslResult thread_alloca = metal::compile_nvvm_to_msl(
        kNvvmThreadAlloca, "thread-alloca.ll", "thread_alloca");
    ok &= expect(thread_alloca.ok &&
                     thread_alloca.source.find("struct Pair") != std::string::npos &&
                     thread_alloca.source.find("Pair v") != std::string::npos &&
                     thread_alloca.source.find(
                         "reinterpret_cast<thread cm_alias_uchar*>(&") != std::string::npos &&
                     thread_alloca.source.find("_storage + 4") == std::string::npos &&
                     thread_alloca.source.find("reinterpret_cast<thread cm_alias_float*>") !=
                         std::string::npos,
                 "LLVM aggregate allocas apply byte offsets after byte-pointer casts");

    std::string templated_alloca_ir = kNvvmThreadAlloca;
    for (std::size_t at = 0;
         (at = templated_alloca_ir.find("%Pair", at)) != std::string::npos;) {
        templated_alloca_ir.replace(at, 5, "%\"Pair<float>\"");
        at += 14;
    }
    const metal::NvvmToMslResult templated_alloca = metal::compile_nvvm_to_msl(
        templated_alloca_ir, "templated-alloca.ll", "thread_alloca");
    ok &= expect(templated_alloca.ok &&
                     templated_alloca.source.find("struct CuMetalAggregate_") !=
                         std::string::npos &&
                     templated_alloca.source.find("Pair<float>") == std::string::npos,
                 "LLVM template-like aggregate names become Metal identifiers");

    const metal::NvvmToMslResult signed_narrow_to_float =
        metal::compile_nvvm_to_msl(kNvvmSignedNarrowToFloat,
                                   "signed-narrow-to-float.ll",
                                   "signed_narrow_to_float");
    ok &= expect(signed_narrow_to_float.ok &&
                     signed_narrow_to_float.source.find("char(v") !=
                         std::string::npos,
                 "LLVM sitofp preserves the signed interpretation of narrow integer bit containers");
    if (!signed_narrow_to_float.ok) {
        std::cerr << signed_narrow_to_float.error << "\n";
    }

    for (const unsigned width : {8u, 16u, 32u, 64u}) {
        for (const bool signed_destination : {true, false}) {
            const std::string opcode = signed_destination ? "fptosi" : "fptoui";
            const std::string integer = "i" + std::to_string(width);
            const std::string source =
                "target datalayout = \"e-p:64:64-i64:64-n16:32:64\"\n"
                "target triple = \"nvptx64-nvidia-cuda\"\n"
                "define ptx_kernel void @float_to_integer(ptr %out, float %input) {\nentry:\n"
                "  %converted = " + opcode + " float %input to " + integer + "\n"
                "  store " + integer + " %converted, ptr %out\n  ret void\n}\n";
            const auto conversion = metal::compile_nvvm_to_msl(source, "float-to-integer.ll", "float_to_integer");
            const std::string description = opcode + " " + integer;
            ok &= expect(conversion.ok, description + " imports: " + conversion.error);
            if (!conversion.ok) continue;
            bool checked = false;
            for (const auto& function : conversion.gpu_ir.functions)
                for (const auto& block : function.blocks)
                    for (const auto& operation : block.operations) {
                        if (operation.opcode != ir::OpCode::kConvert || operation.operands.size() != 1 ||
                            operation.operands.front().type != ir::Type::floating(32) ||
                            operation.result_types.size() != 1 ||
                            operation.result_types.front() != ir::Type::integer(width)) continue;
                        const auto mode = operation.attributes.find("rounding_mode");
                        const auto sign = operation.attributes.find("signed_output");
                        checked = mode != operation.attributes.end() && mode->second == "1u" &&
                            (signed_destination ? sign != operation.attributes.end() && sign->second == "true"
                                                : sign == operation.attributes.end());
                    }
            ok &= expect(checked, description + " preserves truncation and destination signedness");
            const std::string signed_type = width == 8 ? "char" : width == 16 ? "short" : width == 32 ? "int" : "long";
            const std::string unsigned_type = width == 8 ? "uchar" : width == 16 ? "ushort" : width == 32 ? "uint" : "ulong";
            const std::string expected = signed_destination
                ? "as_type<" + unsigned_type + ">(" + signed_type + "(trunc("
                : unsigned_type + "(trunc(";
            ok &= expect(conversion.source.find(expected) != std::string::npos,
                         description + " emits the numeric conversion before storing signless bits");
        }
    }

    const metal::NvvmToMslResult natural_loop = metal::compile_nvvm_to_msl(
        kNvvmNaturalLoop, "natural-loop.ll", "natural_loop");
    ok &= expect(natural_loop.ok &&
                     natural_loop.source.find("while (true)") != std::string::npos &&
                     natural_loop.source.find("break;") != std::string::npos &&
                     natural_loop.source.find("_next") != std::string::npos,
                 "natural loops preserve loop-carried PHIs through explicit Metal updates");

    const metal::NvvmToMslResult opaque_pointer_loop =
        metal::compile_nvvm_to_msl(kNvvmOpaquePointerLoop,
                                   "opaque-pointer-loop.ll",
                                   "opaque_pointer_loop");
    ok &= expect(opaque_pointer_loop.ok &&
                     opaque_pointer_loop.source.find("while (true)") !=
                         std::string::npos &&
                     opaque_pointer_loop.source.find(
                         "reinterpret_cast<thread cm_alias_uchar*>") != std::string::npos,
                 "opaque-pointer loop PHIs normalize inferred aggregate pointees to byte pointers");
    if (!opaque_pointer_loop.ok) std::cerr << opaque_pointer_loop.error << "\n";
    if (opaque_pointer_loop.ok) {
        bool explicit_edge_cast = false;
        for (const auto& function : opaque_pointer_loop.gpu_ir.functions)
            for (const auto& block : function.blocks)
                for (const auto& operation : block.operations) {
                    if (operation.opcode != ir::OpCode::kConvert ||
                        !operation.attributes.contains("bitcast") ||
                        operation.results.size() != 1 || operation.result_types.size() != 1 ||
                        operation.operands.size() != 1) continue;
                    const auto& source = operation.operands[0].type;
                    const auto& target = operation.result_types[0];
                    if (!source.is_pointer() || source.pointee() == nullptr ||
                        source.pointee()->kind != ir::TypeKind::kAggregate ||
                        target != ir::Type::pointer(ir::Type::integer(8), source.address_space)) continue;
                    for (const auto& successor : block.operations.back().successors) {
                        const auto* destination = function.find_block(successor.block);
                        if (!destination) continue;
                        for (std::size_t i = 0; i < successor.arguments.size() &&
                                                i < destination->arguments.size(); ++i)
                            explicit_edge_cast |= successor.arguments[i] == operation.results[0] &&
                                                  destination->arguments[i].type == target;
                    }
                }
        ok &= expect(explicit_edge_cast && ir::verify(opaque_pointer_loop.gpu_ir).ok,
                     "opaque pointer PHI receives an explicit same-space aggregate-to-byte pointer value");
    }

    const metal::NvvmToMslResult multi_target_exit_loop =
        metal::compile_nvvm_to_msl(kNvvmMultiTargetExitLoop,
                                   "multi-target-exit-loop.ll",
                                   "multi_target_exit_loop");
    ok &= expect(multi_target_exit_loop.ok &&
                     multi_target_exit_loop.source.find(
                         "int multi_target_exit(") != std::string::npos &&
                     multi_target_exit_loop.source.find(
                         "switch (cm_block_state)") != std::string::npos,
                 "barrier-free loops with distinct exhausted and early-return exits use an exact CFG dispatcher");
    if (!multi_target_exit_loop.ok) {
        std::cerr << multi_target_exit_loop.error << "\n";
    }

    const metal::NvvmToMslResult sequential_loops = metal::compile_nvvm_to_msl(
        kNvvmSequentialLoops, "sequential-loops.ll", "sequential_loops");
    const std::size_t first_loop = sequential_loops.source.find("while (true)");
    const std::size_t second_loop = first_loop == std::string::npos
                                        ? std::string::npos
                                        : sequential_loops.source.find("while (true)", first_loop + 1);
    ok &= expect(sequential_loops.ok && first_loop != std::string::npos &&
                     second_loop != std::string::npos &&
                     sequential_loops.source.find("_Z12__assert_rtn") == std::string::npos &&
                     sequential_loops.source.find("cm___cumetal_device_assert__cm_trap_guarded(") !=
                         std::string::npos &&
                     sequential_loops.source.find("cm_trap_status, 2u") != std::string::npos,
                 "sequential natural loops accept pre-bound PHIs and turn the empty device "
                 "assert shim into a report-only assert trap");
    if (!sequential_loops.ok) std::cerr << sequential_loops.error << "\n";

    const metal::NvvmToMslResult warp_votes =
        metal::compile_nvvm_to_msl(kNvvmWarpVotes, "warp-votes.ll", "warp_votes");
    ok &= expect(warp_votes.ok &&
                     ir::print(warp_votes.gpu_ir).find("kind=\"uni\"") !=
                         std::string::npos &&
                     warp_votes.source.find("cm_vote_ballot_") != std::string::npos &&
                     warp_votes.source.find("cm_vote_members_") != std::string::npos &&
                     warp_votes.source.find(" || ") != std::string::npos &&
                     warp_votes.source.find("simd_ballot(") != std::string::npos &&
                     warp_votes.source.find("simd_vote::vote_t(") != std::string::npos &&
                     warp_votes.source.find("simd_active_threads_mask()") !=
                         std::string::npos &&
                     warp_votes.source.find("simd_any(") == std::string::npos &&
                     warp_votes.source.find("simd_all(") == std::string::npos &&
                     warp_votes.source.find("thread_index_in_simdgroup") !=
                         std::string::npos,
                 "masked CUDA warp votes use per-lane logical-group ballot masks");
    if (!warp_votes.ok) std::cerr << warp_votes.error << "\n";

    std::string unknown_vote_nvvm = kNvvmWarpVotes;
    const std::string known_vote = "llvm.nvvm.vote.uni.sync";
    const std::string unknown_vote = "llvm.nvvm.vote.unknown.sync";
    for (std::size_t position = unknown_vote_nvvm.find(known_vote);
         position != std::string::npos;
         position = unknown_vote_nvvm.find(known_vote, position + unknown_vote.size())) {
        unknown_vote_nvvm.replace(position, known_vote.size(), unknown_vote);
    }
    const auto rejected_vote = metal::compile_nvvm_to_msl(
        unknown_vote_nvvm, "unknown-vote.ll", "warp_votes");
    ok &= expect(!rejected_vote.ok &&
                     rejected_vote.error.find("unsupported LLVM/NVVM vote intrinsic") !=
                         std::string::npos,
                 "unknown NVVM vote modes fail instead of silently becoming any");

    const metal::NvvmToMslResult inline_active_mask =
        metal::compile_nvvm_to_msl(
            kNvvmInlineActiveMask, "inline-active-mask.ll", "inline_active_mask");
    ok &= expect(inline_active_mask.ok &&
                     inline_active_mask.source.find("simd_active_threads_mask()") !=
                         std::string::npos,
                 "Clang-compatible inline activemask lowers to the Metal active-lane mask");

    const metal::NvvmToMslResult external_symbols = metal::compile_nvvm_to_msl(
        kNvvmExternalSymbols, "external-symbols.ll", {});
    ok &= expect(external_symbols.ok &&
                     external_symbols.source.find(
                         "cm___cumetal_constant_symbols [[buffer(30)]]") !=
                         std::string::npos &&
                     external_symbols.source.find(
                         "cm___cumetal_global_writable [[buffer(1)]]") !=
                         std::string::npos &&
                     external_symbols.source.find(" + 16") != std::string::npos &&
                     external_symbols.source.find(" + 12") != std::string::npos &&
                     external_symbols.source.find("constant uchar embedded[8]") !=
                         std::string::npos &&
                     external_symbols.source.find("0x44, 0x33, 0x22, 0x11") !=
                         std::string::npos &&
                     external_symbols.source.find("getelementptr") == std::string::npos &&
                     external_symbols.source.find("addrspacecast") == std::string::npos &&
                     external_symbols.source.find("constant uchar constants[") ==
                         std::string::npos &&
                     external_symbols.source.find(
                         "read_symbols_helper(cm___cumetal_constant_symbols, cm___cumetal_global_writable)") !=
                         std::string::npos &&
                     external_symbols.source.find(
                         "cumetal-native-symbol-initializer: writable 07000000fdffffff0b00000005000000") !=
                         std::string::npos &&
                     external_symbols.source.find(
                         "cm___cumetal_global_private_writable [[buffer(1)]]") !=
                         std::string::npos &&
                     external_symbols.source.find(
                         "cumetal-native-symbol: private-global private_writable 8 4 0") !=
                         std::string::npos &&
                     external_symbols.source.find(
                         "cumetal-native-symbol-initializer: private_writable 0d000000feffffff") !=
                         std::string::npos,
                 "registered and module-private CUDA symbols use persistent hidden buffers while read-only tables embed their bytes");
    if (!external_symbols.ok) std::cerr << external_symbols.error << "\n";

    const metal::NvvmToMslResult clock_grid = metal::compile_nvvm_to_msl(
        kNvvmClockAndGridSyncHelper, "clock-grid-helper.ll", "clock_grid_kernel");
    ok &= expect(clock_grid.ok &&
                     clock_grid.source.find(
                         "cm_device_clock_counter [[buffer(28)]]") !=
                         std::string::npos &&
                     clock_grid.source.find(
                         "cm_grid_barrier [[buffer(27)]]") !=
                         std::string::npos &&
                     clock_grid.source.find("atomic_fetch_add_explicit") !=
                         std::string::npos &&
                     clock_grid.source.find("atomic_thread_fence") !=
                         std::string::npos &&
                     clock_grid.source.find(
                         "clock_and_grid_sync(out, cm_device_clock_counter, cm_grid_barrier, cm_thread_position, cm_threadgroups_per_grid)") !=
                         std::string::npos &&
                     clock_grid.source.find(
                         "cumetal-semantic-quality: semantic_emulation") !=
                         std::string::npos,
                 "typed NVVM threads emulated clock and cooperative-grid state through device helpers");
    if (!clock_grid.ok) {
        std::cerr << clock_grid.error << "\n";
    } else if (!ok) {
        std::cerr << clock_grid.source << "\n";
    }
    {
        // A grid-sync leader that publishes its arrival before snapshotting
        // the generation can miss the flip and spin forever (#175).
        const std::string& source = clock_grid.source;
        const std::size_t snapshot = source.find(
            "observed_generation = atomic_load_explicit(&barrier[1u]");
        const std::size_t arrival = source.find(
            "atomic_fetch_add_explicit(&barrier[0u]", snapshot);
        const std::size_t fence = source.find("atomic_thread_fence", snapshot);
        ok &= expect(snapshot != std::string::npos && arrival != std::string::npos &&
                         fence != std::string::npos && fence < arrival,
                     "grid-sync leader fences its generation snapshot before arriving");
        // A waiter whose generation never flips gives up after a bounded
        // number of polls and raises the watchdog word (#175).
        const std::size_t spin = source.find("while (atomic_load_explicit(&barrier[1u]");
        const std::size_t flag = source.find("atomic_store_explicit(&barrier[2u], 1u", spin);
        const std::size_t budget =
            source.find("spins >= " + std::to_string(cumetal::abi::kGridSyncSpinBudget) + "u", spin);
        ok &= expect(spin != std::string::npos && flag != std::string::npos &&
                         budget != std::string::npos && budget < flag &&
                         source.find("atomic_load_explicit(&barrier[2u]", spin) != std::string::npos,
                     "grid-sync waiters bound their spin and raise the watchdog flag");
    }

    const metal::NvvmToMslResult oversized_constant = metal::compile_nvvm_to_msl(
        kNvvmOversizedExternalConstant, "oversized-constant.ll", "read_large");
    ok &= expect(!oversized_constant.ok &&
                     oversized_constant.error.find("exceeds 64 KiB") != std::string::npos,
                 "typed NVVM rejects constant symbol storage beyond Metal's 64 KiB limit");

    const metal::NvvmToMslResult typed_printf = metal::compile_nvvm_to_msl(
        kNvvmPrintf, "typed-printf.ll", "typed_printf");
    ok &= expect(typed_printf.ok && typed_printf.printf_formats.size() == 1 &&
                     typed_printf.printf_formats.front() == "PRINTF[%d,%d]=%d\n" &&
                     typed_printf.source.find("atomic_fetch_add_explicit") !=
                         std::string::npos &&
                     typed_printf.source.find("[[buffer(1)]]") !=
                         std::string::npos &&
                     typed_printf.source.find("[[buffer(2)]]") !=
                         std::string::npos &&
                     typed_printf.source.find(" = 3;") != std::string::npos &&
                     typed_printf.source.find("vprintf(") == std::string::npos,
                 "typed NVVM lowers vprintf with a parsed-count return to a bounded hidden ring ABI");
    if (!typed_printf.ok) std::cerr << typed_printf.error << "\n";

    const metal::NvvmToMslResult null_printf = metal::compile_nvvm_to_msl(
        kNvvmNullPrintf, "null-printf.ll", "null_printf");
    ok &= expect(null_printf.ok && null_printf.printf_formats.size() == 1 &&
                     null_printf.printf_formats.front().empty() &&
                     null_printf.source.find(" = -1;") != std::string::npos &&
                     null_printf.source.find("atomic_fetch_add_explicit") ==
                         std::string::npos,
                 "typed NVVM returns -1 for null-format vprintf without a ring reservation");
    if (!null_printf.ok) std::cerr << null_printf.error << "\n";

    const metal::NvvmToMslResult malformed_printf = metal::compile_nvvm_to_msl(
        kNvvmMalformedPrintf, "bad-printf.ll", "bad_printf");
    ok &= expect(!malformed_printf.ok &&
                     malformed_printf.error.find("32/64-bit scalar") !=
                         std::string::npos,
                 "typed NVVM rejects unrepresentable printf tuples explicitly");

    for (const auto& [entry, copied] : {std::pair{"written", true}, std::pair{"read_only", false},
                                   std::pair{"written_by_helper", true},
                                   std::pair{"read_by_helper", false}}) {
        ir::NvvmImportOptions byval_options;
        byval_options.entry_name = entry;
        const ir::NvvmImportResult byval = ir::import_nvvm_llvm_ir(kNvvmByValue, byval_options);
        const bool has_copy = byval.ok && ir::print(byval.module).find("alloca") != std::string::npos;
        ok &= expect(byval.ok && has_copy == copied,
                     std::string("by-value kernel aggregate '") + entry +
                         (copied ? "' gets a private copy" : "' is read in place"));
        if (!byval.ok) std::cerr << byval.error << "\n";
    }

    const metal::NvvmToMslResult sign_extend =
        metal::compile_nvvm_to_msl(kNvvmSignExtend, "sign-extend.ll", "sign_extend");
    ok &= expect(sign_extend.ok && sign_extend.source.find("? uint(-1) : 0") != std::string::npos,
                 "typed NVVM sign-extends an i1 to all ones");
    ok &= expect(sign_extend.ok && sign_extend.source.find("ulong(int(") != std::string::npos,
                 "typed NVVM sign-extends i32 to i64 through int");
    if (!sign_extend.ok) std::cerr << sign_extend.error << "\n";

    // An unrolled __shfl_xor_sync butterfly (widths 16..1, full mask) is a
    // full-warp reduction and must become one simd_sum, not five shuffles.
    const metal::NvvmToMslResult butterfly =
        metal::compile_nvvm_to_msl(kNvvmButterflyReduce, "butterfly.ll", "warp_reduce");
    ok &= expect(butterfly.ok, "NVVM butterfly warp reduction lowers");
    if (butterfly.ok) {
        ok &= expect(butterfly.source.find("simd_sum(") != std::string::npos,
                     "butterfly reduction folds into simd_sum");
        ok &= expect(butterfly.source.find("simd_shuffle") == std::string::npos,
                     "butterfly reduction leaves no per-step shuffles");
    } else {
        std::cerr << butterfly.error << "\n";
    }

    // __launch_bounds__ (nvvm.maxntid) becomes a Metal launch-bound
    // attribute so register allocation uses the real threadgroup size.
    const metal::NvvmToMslResult bounded =
        metal::compile_nvvm_to_msl(kNvvmLaunchBounds, "bounded.ll", "bounded_kernel");
    ok &= expect(bounded.ok, "NVVM launch-bounds kernel lowers");
    if (bounded.ok) {
        ok &= expect(bounded.source.find(
                         "[[max_total_threads_per_threadgroup(256)]]") !=
                         std::string::npos,
                     "launch bound becomes max_total_threads_per_threadgroup");
    } else {
        std::cerr << bounded.error << "\n";
    }

    // PTX .maxntid reaches the same launch-bound attribute.
    metal::PtxToMslOptions bounded_ptx_options;
    bounded_ptx_options.entry_name = "bounded_ptx";
    bounded_ptx_options.source_name = "bounded.ptx";
    const metal::PtxToMslResult bounded_ptx =
        metal::compile_ptx_to_msl(kPtxMaxntid, bounded_ptx_options);
    ok &= expect(bounded_ptx.ok, "PTX .maxntid kernel lowers");
    if (bounded_ptx.ok) {
        ok &= expect(bounded_ptx.source.find(
                         "[[max_total_threads_per_threadgroup(128)]]") !=
                         std::string::npos,
                     "PTX .maxntid becomes max_total_threads_per_threadgroup");
    } else {
        std::cerr << bounded_ptx.error << "\n";
    }

    // The WMMA 8x8 marker from runtime/api/mma.h becomes simdgroup_matrix
    // hardware operations in typed MSL.
    const metal::NvvmToMslResult wmma =
        metal::compile_nvvm_to_msl(kNvvmWmmaMarker, "wmma.ll", "wmma_kernel");
    ok &= expect(wmma.ok, "NVVM WMMA marker lowers");
    if (wmma.ok) {
        ok &= expect(wmma.source.find("simdgroup_matrix<float, 8, 8>") !=
                         std::string::npos,
                     "WMMA marker declares simdgroup_matrix tiles");
        ok &= expect(wmma.source.find("simdgroup_multiply_accumulate") !=
                         std::string::npos,
                     "WMMA marker emits simdgroup_multiply_accumulate");
        ok &= expect(wmma.source.find("simdgroup_load") != std::string::npos &&
                         wmma.source.find("simdgroup_store") != std::string::npos,
                     "WMMA marker emits simdgroup load/store");
    } else {
        std::cerr << wmma.error << "\n";
    }

    // PTX redux.sync with a full membermask maps to the same hardware ops.
    metal::PtxToMslOptions redux_options;
    redux_options.entry_name = "warp_ptx_reduce";
    redux_options.source_name = "redux.ptx";
    const metal::PtxToMslResult redux =
        metal::compile_ptx_to_msl(kPtxRedux, redux_options);
    ok &= expect(redux.ok, "PTX redux.sync lowers through typed IR");
    if (redux.ok) {
        ok &= expect(redux.source.find("simd_sum(") != std::string::npos,
                     "redux.sync.add becomes simd_sum");
        ok &= expect(redux.source.find("simd_max(int(") != std::string::npos,
                     "redux.sync.max.s32 becomes signed simd_max");
    } else {
        std::cerr << redux.error << "\n";
    }

    // Device malloc/free through the NVVM importer take the hidden heap
    // buffer argument and lower to the MSL heap allocator helpers.
    const metal::NvvmToMslResult heap_nvvm =
        metal::compile_nvvm_to_msl(kNvvmHeap, "heap.ll", "heap_kernel");
    ok &= expect(heap_nvvm.ok, "NVVM device malloc/free kernel lowers");
    if (heap_nvvm.ok) {
        ok &= expect(heap_nvvm.source.find("cm_device_malloc") != std::string::npos &&
                         heap_nvvm.source.find("cm_device_free") != std::string::npos,
                     "NVVM heap calls lower to heap allocator helpers");
        ok &= expect(heap_nvvm.source.find("__cumetal_device_heap") != std::string::npos,
                     "NVVM heap kernel takes the hidden heap buffer");
        ok &= expect(heap_nvvm.uses_device_heap,
                     "NVVM heap kernel reports uses_device_heap");
    } else {
        std::cerr << heap_nvvm.error << "\n";
    }

    // Raw PTX wmma m16n16k16 (f16 inputs, f32 accumulator) lowers through
    // the typed importer: pointer parameters used only as wmma bracket
    // addresses must classify as buffers, and the mma must reach the 8x8
    // simdgroup hardware path.
    metal::PtxToMslOptions wmma_ptx_options;
    wmma_ptx_options.entry_name = "wm";
    wmma_ptx_options.source_name = "wmma.ptx";
    const metal::PtxToMslResult wmma_ptx =
        metal::compile_ptx_to_msl(kPtxWmma, wmma_ptx_options);
    ok &= expect(wmma_ptx.ok, "PTX wmma m16n16k16 lowers through typed IR");
    if (wmma_ptx.ok) {
        ok &= expect(wmma_ptx.source.find("simdgroup_multiply_accumulate") !=
                         std::string::npos,
                     "PTX wmma emits simdgroup_multiply_accumulate");
        ok &= expect(wmma_ptx.source.find("device uchar* a") != std::string::npos,
                     "PTX wmma-only address parameter classifies as a buffer");
    } else {
        std::cerr << wmma_ptx.error << "\n";
    }
    // Raw PTX mma.sync m16n8k16 row.col f16/f32 lowers to the same 8x8
    // simdgroup hardware path; other shapes are refused.
    metal::PtxToMslOptions mma_ptx_options;
    mma_ptx_options.entry_name = "mm";
    mma_ptx_options.source_name = "mma.ptx";
    const metal::PtxToMslResult mma_ptx =
        metal::compile_ptx_to_msl(kPtxMmaSync, mma_ptx_options);
    ok &= expect(mma_ptx.ok, "PTX mma.sync m16n8k16 lowers through typed IR");
    if (mma_ptx.ok) {
        ok &= expect(mma_ptx.source.find("simdgroup_multiply_accumulate") !=
                         std::string::npos,
                     "PTX mma.sync emits simdgroup_multiply_accumulate");
    } else {
        std::cerr << mma_ptx.error << "\n";
    }
    // Raw PTX ldmatrix m8n8.x4.shared.b16 lowers through the typed
    // importer; the .trans variant is refused.
    metal::PtxToMslOptions ldmatrix_options;
    ldmatrix_options.entry_name = "ldm";
    ldmatrix_options.source_name = "ldm.ptx";
    const metal::PtxToMslResult ldmatrix_ptx =
        metal::compile_ptx_to_msl(kPtxLdmatrix, ldmatrix_options);
    ok &= expect(ldmatrix_ptx.ok, "PTX ldmatrix m8n8.x4 lowers through typed IR");
    if (!ldmatrix_ptx.ok) {
        std::cerr << ldmatrix_ptx.error << "\n";
    }
    const std::string ldmatrix_trans =
        std::string(kPtxLdmatrix).replace(
            std::string(kPtxLdmatrix).find(".x4"), 3, ".x4.trans");
    const metal::PtxToMslResult ldmatrix_transposed =
        metal::compile_ptx_to_msl(ldmatrix_trans, ldmatrix_options);
    ok &= expect(ldmatrix_transposed.ok,
                 "PTX ldmatrix .trans lowers through typed IR");
    const std::string ldmatrix_b8 = std::string(kPtxLdmatrix).replace(
        std::string(kPtxLdmatrix).find(".b16"), 4, ".b8");
    const metal::PtxToMslResult ldmatrix_bad =
        metal::compile_ptx_to_msl(ldmatrix_b8, ldmatrix_options);
    ok &= expect(!ldmatrix_bad.ok, "PTX ldmatrix non-b16 is refused");

    const std::string mma_bad_shape = std::string(kPtxMmaSync).replace(
        std::string(kPtxMmaSync).find("m16n8k16"), 8, "m16n8k8");
    const metal::PtxToMslResult mma_bad =
        metal::compile_ptx_to_msl(mma_bad_shape, mma_ptx_options);
    ok &= expect(!mma_bad.ok, "PTX mma.sync non-m16n8k16 shape is refused");

    const std::string wmma_bad_shape = std::string(kPtxWmma).replace(
        std::string(kPtxWmma).find("m16n16k16"), 9, "m8n32k16");
    const metal::PtxToMslResult wmma_bad =
        metal::compile_ptx_to_msl(wmma_bad_shape, wmma_ptx_options);
    ok &= expect(!wmma_bad.ok, "PTX wmma non-16x16x16 shape is refused");

    // An unrolled cursor loop over a local pointer table: loads walk the
    // table by a fixed stride while generic stores write through sibling
    // loads. The typed importer proves every table cell holds a kernel
    // parameter pointer (mutual provisional proof, discharged on concrete
    // device types); a cell initialized with an integer stays refused.
    const char* kPtxCursorTable = R"ptx(
.version 7.0
.target sm_80
.address_size 64
.visible .entry cursor(.param .u64 .ptr cursor_param_0, .param .u64 .ptr cursor_param_1, .param .u64 .ptr cursor_param_2, .param .u64 .ptr cursor_param_3)
{
    .reg .b64 %rd<12>;
    .reg .b32 %r<4>;
    .reg .pred %p<2>;
    .local .align 8 .b8 __local_depot0[32];
    ld.param.b64 %rd0, [cursor_param_0];
    ld.param.b64 %rd1, [cursor_param_1];
    ld.param.b64 %rd2, [cursor_param_2];
    ld.param.b64 %rd3, [cursor_param_3];
    mov.b64 %rd4, __local_depot0;
    st.local.b64 [%rd4], %rd0;
    st.local.b64 [%rd4+8], %rd1;
    st.local.b64 [%rd4+16], %rd2;
    st.local.b64 [%rd4+24], %rd3;
    add.s64 %rd5, %rd4, 8;
    mov.b32 %r0, 0;
$L__BB0_1:
    ld.local.b64 %rd6, [%rd5-8];
    st.b32 [%rd6], %r0;
    ld.local.b64 %rd7, [%rd5];
    st.b32 [%rd7], %r0;
    setp.eq.b32 %p0, %r0, 2;
    @%p0 bra $L__BB0_3;
    ld.local.b64 %rd8, [%rd5+8];
    st.b32 [%rd8], %r0;
    add.s32 %r0, %r0, 2;
    add.s64 %rd5, %rd5, 16;
    bra.uni $L__BB0_1;
$L__BB0_3:
    ret;
}
)ptx";
    metal::PtxToMslOptions cursor_options;
    cursor_options.entry_name = "cursor";
    cursor_options.source_name = "cursor.ptx";
    const metal::PtxToMslResult cursor_ptx =
        metal::compile_ptx_to_msl(kPtxCursorTable, cursor_options);
    ok &= expect(cursor_ptx.ok,
                 "PTX unrolled cursor over a local pointer table lowers");
    if (!cursor_ptx.ok) {
        std::cerr << cursor_ptx.error << "\n";
    }
    const std::string cursor_bad = std::string(kPtxCursorTable).replace(
        std::string(kPtxCursorTable).find("st.local.b64 [%rd4+24], %rd3;"),
        std::string("st.local.b64 [%rd4+24], %rd3;").size(),
        "mov.b64 %rd9, 12345;\n    st.local.b64 [%rd4+24], %rd9;");
    const metal::PtxToMslResult cursor_bad_ptx =
        metal::compile_ptx_to_msl(cursor_bad, cursor_options);
    ok &= expect(!cursor_bad_ptx.ok,
                 "PTX cursor table with an integer cell is refused");

    // Device-side kernel launches (cudaGetParameterBuffer + cudaLaunchDevice)
    // lower to the hidden launch-queue channel: queue buffer and capacity
    // arguments, the record-writing MSL helpers, and the usage flag.
    const char* kPtxDeviceLaunch = R"ptx(
.version 7.0
.target sm_80
.address_size 64
.visible .entry parent(.param .u64 .ptr parent_param_0)
{
    .reg .b64 %rd<8>;
    .reg .b32 %r<3>;
    .reg .pred %p<2>;
    ld.param.b64 %rd0, [parent_param_0];
    { // callseq 0
    .param .b64 param0;
    .param .b64 param1;
    .param .b64 retval0;
    st.param.b64 [param1], 8;
    st.param.b64 [param0], 64;
    call.uni (retval0), cudaGetParameterBuffer, (param0, param1);
    ld.param.b64 %rd1, [retval0];
    } // callseq 0
    setp.eq.b64 %p0, %rd1, 0;
    @%p0 bra $L__done;
    st.b64 [%rd1], %rd0;
    { // callseq 1
    .param .b64 param0;
    .param .b64 param1;
    .param .align 4 .b8 param2[12];
    .param .align 4 .b8 param3[12];
    .param .b32 param4;
    .param .b64 param5;
    .param .b32 retval0;
    st.param.b32 [param2], 1;
    st.param.b32 [param2+4], 1;
    st.param.b32 [param2+8], 1;
    st.param.b32 [param3], 32;
    st.param.b32 [param3+4], 1;
    st.param.b32 [param3+8], 1;
    st.param.b64 [param1], %rd1;
    mov.b64 %rd2, child;
    st.param.b64 [param0], %rd2;
    st.param.b64 [param5], 0;
    st.param.b32 [param4], 0;
    call.uni (retval0), cudaLaunchDevice, (param0, param1, param2, param3, param4, param5);
    ld.param.b32 %r0, [retval0];
    } // callseq 1
$L__done:
    ret;
}
.visible .entry child(.param .u64 .ptr child_param_0)
{
    ret;
}
)ptx";
    metal::PtxToMslOptions launch_options;
    launch_options.entry_name = "parent";
    launch_options.source_name = "launch.ptx";
    const metal::PtxToMslResult launch_ptx =
        metal::compile_ptx_to_msl(kPtxDeviceLaunch, launch_options);
    // Device cudaMemcpyAsync enqueues a kind-1 record on the same queue.
    const char* kPtxDeviceMemcpy = R"ptx(
.version 7.0
.target sm_80
.address_size 64
.visible .entry copier(.param .u64 .ptr copier_param_0, .param .u64 .ptr copier_param_1)
{
    .reg .b64 %rd<6>;
    .reg .b32 %r<2>;
    ld.param.b64 %rd0, [copier_param_0];
    ld.param.b64 %rd1, [copier_param_1];
    { // callseq 0
    .param .b64 param0;
    .param .b64 param1;
    .param .b64 param2;
    .param .b32 param3;
    .param .b64 param4;
    .param .b32 retval0;
    st.param.b64 [param0], %rd0;
    st.param.b64 [param1], %rd1;
    st.param.b64 [param2], 4;
    st.param.b32 [param3], 2;
    st.param.b64 [param4], 0;
    call.uni (retval0), cudaMemcpyAsync, (param0, param1, param2, param3, param4);
    ld.param.b32 %r0, [retval0];
    } // callseq 0
    ret;
}
)ptx";
    metal::PtxToMslOptions memcpy_options;
    memcpy_options.entry_name = "copier";
    memcpy_options.source_name = "memcpy.ptx";
    const metal::PtxToMslResult memcpy_ptx =
        metal::compile_ptx_to_msl(kPtxDeviceMemcpy, memcpy_options);
    ok &= expect(memcpy_ptx.ok, "PTX device cudaMemcpyAsync lowers: " +
                                    memcpy_ptx.error);
    if (memcpy_ptx.ok) {
        ok &= expect(memcpy_ptx.uses_device_launch_queue,
                     "PTX device memcpy reports uses_device_launch_queue");
        ok &= expect(memcpy_ptx.source.find("cm_device_memcpy_async(") !=
                         std::string::npos,
                     "PTX device memcpy calls cm_device_memcpy_async");
        ok &= expect(memcpy_ptx.source.find("cm_device_memcpy_async") !=
                             std::string::npos &&
                         memcpy_ptx.source.find("record[15u] = 1u") !=
                             std::string::npos,
                     "device memcpy helper writes the kind-1 record marker");
    }
    // A private array indexed dynamically (acc[b] with b computed at
    // runtime) scalarizes into SSA select chains: no indexed thread byte
    // array remains in the legalized IR or the emitted MSL.
    const char* kPtxDynamicPrivateArray = R"ptx(
.version 7.0
.target sm_80
.address_size 64
.visible .entry _Z8dyn_histPKfPfii(
    .param .u64 .ptr .align 1 _Z8dyn_histPKfPfii_param_0,
    .param .u64 .ptr .align 1 _Z8dyn_histPKfPfii_param_1,
    .param .u32 _Z8dyn_histPKfPfii_param_2,
    .param .u32 _Z8dyn_histPKfPfii_param_3
)
{
    .local .align 4 .b8 __local_depot0[16];
    .reg .b64 %SP;
    .reg .b64 %SPL;
    .reg .pred %p<3>;
    .reg .b32 %r<15>;
    .reg .b64 %rd<8>;
    mov.b64 %SPL, __local_depot0;
    ld.param.b32 %r14, [_Z8dyn_histPKfPfii_param_2];
    ld.param.b64 %rd3, [_Z8dyn_histPKfPfii_param_0];
    ld.param.b64 %rd4, [_Z8dyn_histPKfPfii_param_1];
    cvta.to.global.u64 %rd1, %rd4;
    cvta.to.global.u64 %rd7, %rd3;
    add.u64 %rd2, %SPL, 0;
    setp.lt.s32 %p1, %r14, 1;
    st.local.b32 [%rd2+12], 0;
    st.local.b32 [%rd2+8], 0;
    st.local.b32 [%rd2+4], 0;
    st.local.b32 [%rd2], 0;
    @%p1 bra $L__BB0_3;
    ld.param.b32 %r1, [_Z8dyn_histPKfPfii_param_3];
$L__BB0_2:
    ld.global.b32 %r2, [%rd7];
    cvt.rzi.s32.f32 %r3, %r2;
    rem.s32 %r4, %r3, %r1;
    shr.s32 %r5, %r4, 31;
    and.b32 %r6, %r5, %r1;
    add.s32 %r7, %r6, %r4;
    mul.wide.s32 %rd5, %r7, 4;
    add.s64 %rd6, %rd2, %rd5;
    ld.local.b32 %r8, [%rd6];
    add.f32 %r9, %r2, %r8;
    st.local.b32 [%rd6], %r9;
    add.s32 %r14, %r14, -1;
    add.s64 %rd7, %rd7, 4;
    setp.eq.b32 %p2, %r14, 0;
    @!%p2 bra $L__BB0_2;
$L__BB0_3:
    ld.local.b32 %r10, [%rd2];
    st.global.b32 [%rd1], %r10;
    ld.local.b32 %r11, [%rd2+4];
    st.global.b32 [%rd1+4], %r11;
    ld.local.b32 %r12, [%rd2+8];
    st.global.b32 [%rd1+8], %r12;
    ld.local.b32 %r13, [%rd2+12];
    st.global.b32 [%rd1+12], %r13;
    ret;
}
)ptx";
    metal::PtxToMslOptions dyn_options;
    dyn_options.entry_name = "_Z8dyn_histPKfPfii";
    dyn_options.source_name = "dyn_hist.ptx";
    const metal::PtxToMslResult dyn_ptx =
        metal::compile_ptx_to_msl(kPtxDynamicPrivateArray, dyn_options);
    ok &= expect(dyn_ptx.ok, "PTX dynamic private array lowers: " + dyn_ptx.error);
    if (dyn_ptx.ok) {
        bool has_private_byte_array = false;
        for (const ir::Function& function : dyn_ptx.metal_ir.functions)
            for (const ir::BasicBlock& block : function.blocks)
                for (const ir::Operation& operation : block.operations)
                    if (operation.opcode == ir::OpCode::kAlloca &&
                        operation.attributes.contains("byte_size"))
                        has_private_byte_array = true;
        ok &= expect(!has_private_byte_array,
                     "dynamic private array scalarized out of legalized IR");
        ok &= expect(ir::verify(dyn_ptx.metal_ir).ok,
                     "scalarized IR verifies");
        ok &= expect(dyn_ptx.source.find("_storage[16]") == std::string::npos,
                     "scalarized MSL has no indexed thread byte array");
    }
    // Negative: when the array address escapes (stored to global memory),
    // the pass must leave the indexed thread array in place.
    {
        std::string escaped_ptx(kPtxDynamicPrivateArray);
        const std::string anchor = "    @%p1 bra $L__BB0_3;";
        const std::size_t anchor_pos = escaped_ptx.find(anchor);
        ok &= expect(anchor_pos != std::string::npos,
                     "dynamic private array fixture anchor");
        if (anchor_pos != std::string::npos) {
            escaped_ptx.replace(anchor_pos, anchor.size(),
                                "    st.global.b64 [%rd1], %rd2;\n" + anchor);
            metal::PtxToMslOptions escaped_options;
            escaped_options.entry_name = "_Z8dyn_histPKfPfii";
            escaped_options.source_name = "dyn_hist_escaped.ptx";
            const metal::PtxToMslResult escaped_ptx_result =
                metal::compile_ptx_to_msl(escaped_ptx, escaped_options);
            ok &= expect(escaped_ptx_result.ok,
                         "escaped private array still lowers: " +
                             escaped_ptx_result.error);
            if (escaped_ptx_result.ok) {
                ok &= expect(escaped_ptx_result.source.find("_storage[16]") !=
                                 std::string::npos,
                             "escaped private array keeps indexed thread array");
            }
        }
    }
    // Threadgroup float4 coalescing: four adjacent 4-byte shared
    // accesses at 16-byte-aligned addresses become one vector access,
    // and the allocation alignment rises to 16.
    const char* kPtxSharedQuad = R"ptx(
//
// Generated by LLVM NVPTX Back-End
//

.version 7.0
.target sm_80
.address_size 64

	// .globl	_Z9quad_copyPKfPf       // -- Begin function _Z9quad_copyPKfPf
// _ZZ9quad_copyPKfPfE4tile has been demoted
                                        // @_Z9quad_copyPKfPf
.visible .entry _Z9quad_copyPKfPf(
	.param .u64 .ptr .align 1 _Z9quad_copyPKfPf_param_0,
	.param .u64 .ptr .align 1 _Z9quad_copyPKfPf_param_1
)
{
	.reg .b32 	%r<14>;
	.reg .b64 	%rd<11>;
	// demoted variable
	.shared .align 4 .b8 _ZZ9quad_copyPKfPfE4tile[256];
// %bb.0:
	ld.param.b64 	%rd1, [_Z9quad_copyPKfPf_param_0];
	cvta.to.global.u64 	%rd2, %rd1;
	ld.param.b64 	%rd3, [_Z9quad_copyPKfPf_param_1];
	cvta.to.global.u64 	%rd4, %rd3;
	mov.u32 	%r1, %tid.x;
	shl.b32 	%r2, %r1, 2;
	mul.wide.u32 	%rd5, %r2, 4;
	add.s64 	%rd6, %rd2, %rd5;
	ld.global.b32 	%r3, [%rd6];
	mov.b64 	%rd7, _ZZ9quad_copyPKfPfE4tile;
	add.s64 	%rd8, %rd7, %rd5;
	st.shared.b32 	[%rd8], %r3;
	ld.global.b32 	%r4, [%rd6+4];
	st.shared.b32 	[%rd8+4], %r4;
	ld.global.b32 	%r5, [%rd6+8];
	st.shared.b32 	[%rd8+8], %r5;
	ld.global.b32 	%r6, [%rd6+12];
	st.shared.b32 	[%rd8+12], %r6;
	bar.sync 	0;
	ld.shared.b32 	%r7, [%rd8];
	ld.shared.b32 	%r8, [%rd8+4];
	ld.shared.b32 	%r9, [%rd8+8];
	ld.shared.b32 	%r10, [%rd8+12];
	add.f32 	%r11, %r7, %r8;
	add.f32 	%r12, %r11, %r9;
	add.f32 	%r13, %r12, %r10;
	mul.wide.u32 	%rd9, %r1, 4;
	add.s64 	%rd10, %rd4, %rd9;
	st.global.b32 	[%rd10], %r13;
	ret;
                                        // -- End function
}
)ptx";
    metal::PtxToMslOptions quad_options;
    quad_options.entry_name = "_Z9quad_copyPKfPf";
    quad_options.source_name = "quad_copy.ptx";
    const metal::PtxToMslResult quad_ptx =
        metal::compile_ptx_to_msl(kPtxSharedQuad, quad_options);
    ok &= expect(quad_ptx.ok, "PTX shared quad lowers: " + quad_ptx.error);
    if (quad_ptx.ok) {
        ok &= expect(ir::verify(quad_ptx.metal_ir).ok,
                     "coalesced shared IR verifies");
        ok &= expect(quad_ptx.source.find("cm_alias_uint4*>(") !=
                         std::string::npos,
                     "shared quad coalesces to a uint4 threadgroup access");
        ok &= expect(quad_ptx.source.find("alignas(16) threadgroup uchar") !=
                         std::string::npos,
                     "coalesced allocation alignment raised to 16");
    }
    // Bank-conflict padding: a 32x32 float tile (128-byte rows) grows by
    // one element per row (4096 -> 4224 bytes).
    const char* kPtxSharedTranspose = R"ptx(
//
// Generated by LLVM NVPTX Back-End
//

.version 7.0
.target sm_80
.address_size 64

	// .globl	_Z11transpose32PKfPf    // -- Begin function _Z11transpose32PKfPf
// _ZZ11transpose32PKfPfE4tile has been demoted
                                        // @_Z11transpose32PKfPf
.visible .entry _Z11transpose32PKfPf(
	.param .u64 .ptr .align 1 _Z11transpose32PKfPf_param_0,
	.param .u64 .ptr .align 1 _Z11transpose32PKfPf_param_1
)
{
	.reg .b32 	%r<7>;
	.reg .b64 	%rd<17>;
	// demoted variable
	.shared .align 4 .b8 _ZZ11transpose32PKfPfE4tile[4096];
// %bb.0:
	ld.param.b64 	%rd1, [_Z11transpose32PKfPf_param_0];
	cvta.to.global.u64 	%rd2, %rd1;
	ld.param.b64 	%rd3, [_Z11transpose32PKfPf_param_1];
	cvta.to.global.u64 	%rd4, %rd3;
	mov.u32 	%r1, %tid.x;
	mov.u32 	%r2, %tid.y;
	shl.b32 	%r3, %r2, 5;
	add.s32 	%r4, %r3, %r1;
	mul.wide.u32 	%rd5, %r4, 4;
	add.s64 	%rd6, %rd2, %rd5;
	ld.global.b32 	%r5, [%rd6];
	mul.wide.u32 	%rd7, %r2, 128;
	mov.b64 	%rd8, _ZZ11transpose32PKfPfE4tile;
	add.s64 	%rd9, %rd8, %rd7;
	mul.wide.u32 	%rd10, %r1, 4;
	add.s64 	%rd11, %rd9, %rd10;
	st.shared.b32 	[%rd11], %r5;
	bar.sync 	0;
	mul.wide.u32 	%rd12, %r1, 128;
	add.s64 	%rd13, %rd8, %rd12;
	mul.wide.u32 	%rd14, %r2, 4;
	add.s64 	%rd15, %rd13, %rd14;
	ld.shared.b32 	%r6, [%rd15];
	add.s64 	%rd16, %rd4, %rd5;
	st.global.b32 	[%rd16], %r6;
	ret;
                                        // -- End function
}
)ptx";
    metal::PtxToMslOptions transpose_options;
    transpose_options.entry_name = "_Z11transpose32PKfPf";
    transpose_options.source_name = "transpose32.ptx";
    const metal::PtxToMslResult transpose_ptx =
        metal::compile_ptx_to_msl(kPtxSharedTranspose, transpose_options);
    ok &= expect(transpose_ptx.ok,
                 "PTX shared transpose lowers: " + transpose_ptx.error);
    if (transpose_ptx.ok) {
        ok &= expect(ir::verify(transpose_ptx.metal_ir).ok,
                     "padded shared IR verifies");
        ok &= expect(transpose_ptx.source.find("[4224]") != std::string::npos,
                     "32x32 tile padded by one element per row");
    }
    // Negative: a flat 1D shared array has no power-of-two row stride,
    // so its layout must stay untouched.
    const char* kPtxSharedFlat = R"ptx(
//
// Generated by LLVM NVPTX Back-End
//

.version 7.0
.target sm_80
.address_size 64

	// .globl	_Z9tile_copyPKfPf       // -- Begin function _Z9tile_copyPKfPf
// _ZZ9tile_copyPKfPfE4tile has been demoted
                                        // @_Z9tile_copyPKfPf
.visible .entry _Z9tile_copyPKfPf(
	.param .u64 .ptr .align 1 _Z9tile_copyPKfPf_param_0,
	.param .u64 .ptr .align 1 _Z9tile_copyPKfPf_param_1
)
{
	.reg .b32 	%r<11>;
	.reg .b64 	%rd<10>;
	// demoted variable
	.shared .align 4 .b8 _ZZ9tile_copyPKfPfE4tile[256];
// %bb.0:
	ld.param.b64 	%rd1, [_Z9tile_copyPKfPf_param_0];
	cvta.to.global.u64 	%rd2, %rd1;
	ld.param.b64 	%rd3, [_Z9tile_copyPKfPf_param_1];
	cvta.to.global.u64 	%rd4, %rd3;
	mov.u32 	%r1, %tid.x;
	mul.wide.u32 	%rd5, %r1, 4;
	add.s64 	%rd6, %rd2, %rd5;
	ld.global.b32 	%r2, [%rd6];
	mov.b64 	%rd7, _ZZ9tile_copyPKfPfE4tile;
	add.s64 	%rd8, %rd7, %rd5;
	st.shared.b32 	[%rd8], %r2;
	ld.global.b32 	%r3, [%rd6+128];
	st.shared.b32 	[%rd8+128], %r3;
	bar.sync 	0;
	ld.shared.b32 	%r4, [%rd8];
	ld.shared.b32 	%r5, [%rd8+4];
	ld.shared.b32 	%r6, [%rd8+8];
	ld.shared.b32 	%r7, [%rd8+12];
	add.f32 	%r8, %r4, %r5;
	add.f32 	%r9, %r8, %r6;
	add.f32 	%r10, %r9, %r7;
	add.s64 	%rd9, %rd4, %rd5;
	st.global.b32 	[%rd9], %r10;
	ret;
                                        // -- End function
}
)ptx";
    metal::PtxToMslOptions flat_options;
    flat_options.entry_name = "_Z9tile_copyPKfPf";
    flat_options.source_name = "tile_copy.ptx";
    const metal::PtxToMslResult flat_ptx =
        metal::compile_ptx_to_msl(kPtxSharedFlat, flat_options);
    ok &= expect(flat_ptx.ok, "PTX flat shared lowers: " + flat_ptx.error);
    if (flat_ptx.ok) {
        ok &= expect(flat_ptx.source.find("[256]") != std::string::npos &&
                         flat_ptx.source.find("[4224]") == std::string::npos,
                     "flat shared array keeps its unpadded layout");
    }
    // Native 64-bit min/max: discarded-result unsigned atomics use
    // Metal's in-place atomic_min/max_explicit on atomic_ulong, while
    // the live-result atomic keeps the lock-bank helper.
    const char* kPtxWideMinmax = R"ptx(
//
// Generated by LLVM NVPTX Back-End
//

.version 7.0
.target sm_80
.address_size 64

	// .globl	_Z11wide_minmaxPyS_S_PKy // -- Begin function _Z11wide_minmaxPyS_S_PKy
                                        // @_Z11wide_minmaxPyS_S_PKy
.visible .entry _Z11wide_minmaxPyS_S_PKy(
	.param .u64 .ptr .align 1 _Z11wide_minmaxPyS_S_PKy_param_0,
	.param .u64 .ptr .align 1 _Z11wide_minmaxPyS_S_PKy_param_1,
	.param .u64 .ptr .align 1 _Z11wide_minmaxPyS_S_PKy_param_2,
	.param .u64 .ptr .align 1 _Z11wide_minmaxPyS_S_PKy_param_3
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<2>;
	.reg .b64 	%rd<17>;

// %bb.0:
	ld.param.b64 	%rd3, [_Z11wide_minmaxPyS_S_PKy_param_0];
	ld.param.b64 	%rd4, [_Z11wide_minmaxPyS_S_PKy_param_3];
	cvta.to.global.u64 	%rd5, %rd4;
	ld.param.b64 	%rd6, [_Z11wide_minmaxPyS_S_PKy_param_1];
	cvta.to.global.u64 	%rd7, %rd3;
	ld.param.b64 	%rd8, [_Z11wide_minmaxPyS_S_PKy_param_2];
	cvta.to.global.u64 	%rd9, %rd6;
	cvta.to.global.u64 	%rd1, %rd8;
	mov.u32 	%r1, %tid.x;
	mul.wide.u32 	%rd10, %r1, 8;
	add.s64 	%rd11, %rd5, %rd10;
	ld.global.b64 	%rd12, [%rd11];
	atom.relaxed.sys.global.min.u64 	%rd13, [%rd7], %rd12;
	ld.global.b64 	%rd14, [%rd11];
	atom.relaxed.sys.global.max.u64 	%rd15, [%rd9], %rd14;
	ld.global.b64 	%rd16, [%rd11];
	atom.relaxed.sys.global.min.u64 	%rd2, [%rd1], %rd16;
	setp.ne.b32 	%p1, %r1, 0;
	@%p1 bra 	$L__BB0_2;
// %bb.1:
	st.global.b64 	[%rd1+8], %rd2;
$L__BB0_2:
	ret;
                                        // -- End function
}
)ptx";
    metal::PtxToMslOptions wide_options;
    wide_options.entry_name = "_Z11wide_minmaxPyS_S_PKy";
    wide_options.source_name = "wide_minmax.ptx";
    const metal::PtxToMslResult wide_ptx =
        metal::compile_ptx_to_msl(kPtxWideMinmax, wide_options);
    ok &= expect(wide_ptx.ok, "PTX wide minmax lowers: " + wide_ptx.error);
    if (wide_ptx.ok) {
        ok &= expect(ir::verify(wide_ptx.metal_ir).ok,
                     "wide minmax IR verifies");
        ok &= expect(wide_ptx.source.find("atomic_min_explicit(") !=
                         std::string::npos,
                     "discarded u64 atomicMin uses native atomic_min_explicit");
        ok &= expect(wide_ptx.source.find("atomic_max_explicit(") !=
                         std::string::npos,
                     "discarded u64 atomicMax uses native atomic_max_explicit");
        ok &= expect(wide_ptx.source.find("cm_wide_atomic_min_device_u64") !=
                         std::string::npos,
                     "live-result u64 atomicMin keeps the lock-bank helper");
    }
    // Texture/surface dimension queries (txq/suq width/height/depth)
    // read the descriptor ABI fields at byte offsets 8/16/24.
    const char* kPtxObjectQueries = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.visible .entry object_dimension_queries(
  .param .u64 tex,
  .param .u64 surf,
  .param .u64 out
)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<7>;
  ld.param.u64 %rd1, [tex];
  ld.param.u64 %rd2, [surf];
  ld.param.u64 %rd3, [out];
  cvta.to.global.u64 %rd3, %rd3;
  txq.width.b32 %r1, [%rd1];
  txq.height.b32 %r2, [%rd1];
  txq.depth.b32 %r3, [%rd1];
  suq.width.b32 %r4, [%rd2];
  suq.height.b32 %r5, [%rd2];
  suq.depth.b32 %r6, [%rd2];
  st.global.u32 [%rd3], %r1;
  st.global.u32 [%rd3+4], %r2;
  st.global.u32 [%rd3+8], %r3;
  st.global.u32 [%rd3+12], %r4;
  st.global.u32 [%rd3+16], %r5;
  st.global.u32 [%rd3+20], %r6;
  ret;
}
)ptx";
    metal::PtxToMslOptions query_options;
    query_options.entry_name = "object_dimension_queries";
    query_options.source_name = "object_dimension_queries.ptx";
    const metal::PtxToMslResult query_ptx =
        metal::compile_ptx_to_msl(kPtxObjectQueries, query_options);
    ok &= expect(query_ptx.ok,
                 "PTX object dimension queries lower: " + query_ptx.error);
    if (query_ptx.ok) {
        ok &= expect(ir::verify(query_ptx.metal_ir).ok,
                     "object query IR verifies");
    }
    // Other query kinds stay refused, mirroring the legacy contract.
    {
        std::string refused_ptx(kPtxObjectQueries);
        const std::string anchor = "txq.width.b32";
        const std::size_t anchor_pos = refused_ptx.find(anchor);
        ok &= expect(anchor_pos != std::string::npos, "object query fixture anchor");
        if (anchor_pos != std::string::npos) {
            refused_ptx.replace(anchor_pos, anchor.size(), "txq.channel_data_type.b32");
            const metal::PtxToMslResult refused_ptx_result =
                metal::compile_ptx_to_msl(refused_ptx, query_options);
            ok &= expect(!refused_ptx_result.ok,
                         "unsupported txq query kind is refused");
        }
    }
    // A C++ vtable is an initialized u64 function table: entries are
    // materialized as stable name tokens in a constant, and an indirect
    // call through a loaded entry dispatches on that token.
    const char* kPtxVtable = R"ptx(
.version 7.0
.target sm_80
.address_size 64
.weak .global .align 8 .u64 _ZTV4Base[4] = {0, 0, _ZN4Base3addEi, _ZN4Base3subEi};
.visible .func (.param .b32 func_retval0) _ZN4Base3addEi (.param .b64 _ZN4Base3addEi_param_0, .param .b32 _ZN4Base3addEi_param_1)
{
    .reg .b32 %r<3>;
    ld.param.b32 %r0, [_ZN4Base3addEi_param_1];
    add.s32 %r1, %r0, 1;
    st.param.b32 [func_retval0], %r1;
    ret;
}
.visible .func (.param .b32 func_retval0) _ZN4Base3subEi (.param .b64 _ZN4Base3subEi_param_0, .param .b32 _ZN4Base3subEi_param_1)
{
    .reg .b32 %r<3>;
    ld.param.b32 %r0, [_ZN4Base3subEi_param_1];
    sub.s32 %r1, %r0, 1;
    st.param.b32 [func_retval0], %r1;
    ret;
}
prototype_0 : .callprototype (.param .b32 _) _ (.param .b64 _, .param .b32 _);
.visible .entry probe(.param .u64 .ptr probe_param_0, .param .u64 .ptr probe_param_1)
{
    .reg .b64 %rd<8>;
    .reg .b32 %r<4>;
    ld.param.b64 %rd0, [probe_param_0];
    ld.param.b64 %rd1, [probe_param_1];
    mov.b64 %rd2, _ZTV4Base;
    ld.global.b64 %rd3, [%rd2+16];
    { // callseq 0
    .param .b64 param0;
    .param .b32 param1;
    .param .b32 retval0;
    st.param.b64 [param0], %rd0;
    st.param.b32 [param1], 41;
    call.uni (retval0), %rd3, (param0, param1), prototype_0;
    ld.param.b32 %r0, [retval0];
    } // callseq 0
    st.global.b32 [%rd1], %r0;
    ret;
}
)ptx";
    metal::PtxToMslOptions vtable_options;
    vtable_options.entry_name = "probe";
    vtable_options.source_name = "vtable.ptx";
    const metal::PtxToMslResult vtable_ptx =
        metal::compile_ptx_to_msl(kPtxVtable, vtable_options);
    ok &= expect(vtable_ptx.ok, "PTX vtable indirect call lowers");
    if (vtable_ptx.ok) {
        ok &= expect(vtable_ptx.source.find("cm_indirect_") != std::string::npos &&
                         vtable_ptx.source.find("_ZN4Base3addEi(cm_arg0") !=
                             std::string::npos &&
                         vtable_ptx.source.find("_ZN4Base3subEi(cm_arg0") !=
                             std::string::npos,
                     "PTX vtable dispatch switches over both candidates");
        ok &= expect(vtable_ptx.source.find("constant uchar _ZTV4Base[32]") !=
                         std::string::npos,
                     "PTX vtable is embedded as a token constant");
    } else {
        std::cerr << vtable_ptx.error << "\n";
    }

    ok &= expect(launch_ptx.ok, "PTX device launch lowers through typed IR");
    if (launch_ptx.ok) {
        ok &= expect(launch_ptx.uses_device_launch_queue,
                     "PTX device launch reports uses_device_launch_queue");
        ok &= expect(launch_ptx.source.find("cm_device_param_buffer(") !=
                         std::string::npos &&
                         launch_ptx.source.find("cm_device_launch(") !=
                             std::string::npos,
                     "PTX device launch emits queue helpers");
        ok &= expect(launch_ptx.source.find(
                         "__cumetal_device_launch_queue") != std::string::npos,
                     "PTX device launch takes the hidden queue arguments");
    } else {
        std::cerr << launch_ptx.error << "\n";
    }

    // A Pair{double,double} return stored as two f64 words over a 4xu32
    // packed aggregate must split into u32 halves (bitcast, not convert).
    const std::string fp64_packed_return_ptx = R"ptx(
.version 8.0
.target sm_80
.address_size 64
.visible .func (.param .align 8 .b8 func_retval0[16]) widen(
    .param .b64 widen_param_0
)
{
    .reg .b64 %rd<4>;
    ld.param.b64 %rd1, [widen_param_0];
    add.f64 %rd2, %rd1, 0d3FF0000000000000;
    st.param.b64 [func_retval0+8], %rd2;
    st.param.b64 [func_retval0], %rd1;
    ret;
}
.visible .entry probe2(
    .param .u64 in_ptr,
    .param .u64 out_ptr
)
{
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [in_ptr];
    cvta.to.global.u64 %rd2, %rd1;
    ld.global.b64 %rd3, [%rd2];
    { // callseq 0, 0
    .param .align 8 .b8 retval0[16];
    .param .b64 param0;
    st.param.b64 [param0], %rd3;
    call.uni (retval0), widen, (param0);
    ld.param.b64 %rd4, [retval0+8];
    } // callseq 0
    ld.param.u64 %rd5, [out_ptr];
    cvta.to.global.u64 %rd6, %rd5;
    st.global.b64 [%rd6], %rd4;
    ret;
}
)ptx";
    metal::PtxToMslOptions fp64_return_options;
    fp64_return_options.entry_name = "probe2";
    fp64_return_options.source_name = "fp64_return.ptx";
    const metal::PtxToMslResult fp64_return =
        metal::compile_ptx_to_msl(fp64_packed_return_ptx, fp64_return_options);
    ok &= expect(fp64_return.ok,
                 "PTX f64 packed aggregate return lowers through typed IR");
    if (!fp64_return.ok) {
        std::cerr << fp64_return.error << "\n";
    }

    // Warp-aggregated atomics: a uniform-address add in uniform control
    // flow uses the one-atomic-per-warp helper; a lane-dependent address
    // or a divergent guard keeps the per-lane atomic.
    const std::string atomic_ptx_prefix = R"ptx(
.version 8.0
.target sm_80
.address_size 64
)ptx";
    const std::string atomic_uniform_ptx = atomic_ptx_prefix + R"ptx(
.visible .entry agg_uniform(.param .u64 counter, .param .u64 out)
{
    .reg .b64 %rd<6>;
    .reg .b32 %r<3>;
    ld.param.u64 %rd1, [counter];
    cvta.to.global.u64 %rd2, %rd1;
    atom.global.add.u32 %r1, [%rd2], 1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd4, %rd4, %rd5;
    st.global.b32 [%rd4], %r1;
    ret;
}
)ptx";
    const std::string atomic_divergent_ptx = atomic_ptx_prefix + R"ptx(
.visible .entry agg_divergent(.param .u64 counter)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<3>;
    .reg .pred %p<2>;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 16;
    @!%p1 bra DONE;
    ld.param.u64 %rd1, [counter];
    cvta.to.global.u64 %rd2, %rd1;
    atom.global.add.u32 %r2, [%rd2], 1;
DONE:
    ret;
}
)ptx";
    const std::string atomic_lane_address_ptx = atomic_ptx_prefix + R"ptx(
.visible .entry agg_lane_address(.param .u64 counter)
{
    .reg .b64 %rd<5>;
    .reg .b32 %r<3>;
    ld.param.u64 %rd1, [counter];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd2, %rd3;
    atom.global.add.u32 %r2, [%rd4], 1;
    ret;
}
)ptx";
    auto compile_atomic = [&](const std::string& ptx, const char* entry) {
        metal::PtxToMslOptions options;
        options.entry_name = entry;
        options.source_name = "atomic.ptx";
        return metal::compile_ptx_to_msl(ptx, options);
    };
    const metal::PtxToMslResult agg_uniform =
        compile_atomic(atomic_uniform_ptx, "agg_uniform");
    ok &= expect(agg_uniform.ok, "uniform atomic PTX lowers");
    if (agg_uniform.ok) {
        ok &= expect(agg_uniform.source.find(
                         "cm_atomic_add_warp_aggregated_device(") !=
                         std::string::npos,
                     "uniform-address atomic add is warp-aggregated");
        ok &= expect(agg_uniform.source.find("simd_prefix_exclusive_sum") !=
                         std::string::npos,
                     "aggregated atomic reconstructs per-lane old values");
    } else {
        std::cerr << agg_uniform.error << "\n";
    }
    const std::string atomic_minmax_ptx = atomic_ptx_prefix + R"ptx(
.visible .entry agg_minmax(.param .u64 counter, .param .u64 out)
{
    .reg .b64 %rd<6>;
    .reg .b32 %r<4>;
    ld.param.u64 %rd1, [counter];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    atom.global.min.s32 %r2, [%rd2], %r1;
    atom.global.max.s32 %r3, [%rd2], %r1;
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd4, %rd3;
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd4, %rd4, %rd5;
    st.global.b32 [%rd4], %r2;
    add.u64 %rd4, %rd4, 128;
    st.global.b32 [%rd4], %r3;
    ret;
}
)ptx";
    const metal::PtxToMslResult agg_minmax =
        compile_atomic(atomic_minmax_ptx, "agg_minmax");
    ok &= expect(agg_minmax.ok, "uniform atomic min/max PTX lowers");
    if (agg_minmax.ok) {
        ok &= expect(agg_minmax.source.find(
                         "cm_atomic_min_warp_aggregated_device_s32(") !=
                         std::string::npos,
                     "uniform-address atomic min is warp-aggregated");
        ok &= expect(agg_minmax.source.find(
                         "cm_atomic_max_warp_aggregated_device_s32(") !=
                         std::string::npos,
                     "uniform-address atomic max is warp-aggregated");
    } else {
        std::cerr << agg_minmax.error << "\n";
    }
    const metal::PtxToMslResult agg_divergent =
        compile_atomic(atomic_divergent_ptx, "agg_divergent");
    ok &= expect(agg_divergent.ok, "divergent atomic PTX lowers");
    if (agg_divergent.ok) {
        ok &= expect(agg_divergent.source.find("warp_aggregated") ==
                         std::string::npos,
                     "divergent-guarded atomic is not warp-aggregated");
    } else {
        std::cerr << agg_divergent.error << "\n";
    }
    // The guard dominates the nested loops, so the atomic inside them is still
    // divergent. Dominators once started from partial sets: that lost the guard
    // here, and on other loop nests never terminated.
    const std::string atomic_guarded_loop_ptx = atomic_ptx_prefix + R"ptx(
.visible .entry agg_guarded_loop(.param .u64 counter)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<5>;
    .reg .pred %p<3>;
    ld.param.u64 %rd1, [counter];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 5;
    @!%p1 bra DONE;
    mov.b32 %r3, 0;
OUTER:
    mov.b32 %r4, 0;
INNER:
    atom.global.add.u32 %r2, [%rd2], 1;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, 3;
    @%p2 bra INNER;
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p2, %r3, 4;
    @%p2 bra OUTER;
DONE:
    ret;
}
)ptx";
    const metal::PtxToMslResult agg_guarded_loop =
        compile_atomic(atomic_guarded_loop_ptx, "agg_guarded_loop");
    ok &= expect(agg_guarded_loop.ok, "guarded atomic loop PTX lowers");
    if (agg_guarded_loop.ok) {
        ok &= expect(agg_guarded_loop.source.find("warp_aggregated") == std::string::npos,
                     "an atomic loop behind a divergent guard is not warp-aggregated");
    } else {
        std::cerr << agg_guarded_loop.error << "\n";
    }
    const metal::PtxToMslResult agg_lane =
        compile_atomic(atomic_lane_address_ptx, "agg_lane_address");
    ok &= expect(agg_lane.ok, "lane-address atomic PTX lowers");
    if (agg_lane.ok) {
        ok &= expect(agg_lane.source.find("warp_aggregated") ==
                         std::string::npos,
                     "lane-addressed atomic is not warp-aggregated");
    } else {
        std::cerr << agg_lane.error << "\n";
    }

    // Packed by-value parameters: a b64+b32 store pair over a 4xu32
    // aggregate with an unwritten padding word must materialize.
    metal::PtxToMslOptions packed_options;
    packed_options.entry_name = "probe";
    packed_options.source_name = "packed.ptx";
    const metal::PtxToMslResult packed =
        metal::compile_ptx_to_msl(kPtxPackedParamPadding, packed_options);
    ok &= expect(packed.ok,
                 "PTX packed parameter with padding word lowers through typed IR");
    if (!packed.ok) {
        std::cerr << packed.error << "\n";
    }

    {
        const metal::NvvmToMslResult rounding =
            metal::compile_nvvm_to_msl(kNvvmExplicitRounding, "rounding.ll", "contract");
        const std::string& msl = rounding.source;
        ok &= expect(rounding.ok && msl.find("cm_fmul_rn(") != std::string::npos &&
                         msl.find("cm_fadd_rn(") != std::string::npos &&
                         msl.find("#pragma METAL fp contract(off)") != std::string::npos,
                     "__nv_fmul_rn/__nv_fadd_rn lower to uncontracted helpers: " + rounding.error);
        std::size_t fmas = 0;
        for (std::size_t at = msl.find("fma("); at != std::string::npos; at = msl.find("fma(", at + 1))
            ++fmas;
        ok &= expect(fmas == 1,
                     "a single-use contract fmul feeding a contract fadd becomes one fma, "
                     "and a multi-use product is left to Metal");
    }
    {
        const metal::NvvmToMslResult votes =
            metal::compile_nvvm_to_msl(kNvvmCtaReductions, "votes.ll", "votes");
        ok &= expect(votes.ok && votes.source.find("cm_cta_count(") != std::string::npos &&
                         votes.source.find("cm_cta_all(") != std::string::npos &&
                         votes.source.find("cm_cta_any(") != std::string::npos &&
                         votes.source.find("atomic_fetch_and_explicit") != std::string::npos,
                     "__syncthreads_count/_and/_or intrinsics lower to CTA reductions: " + votes.error);
        std::string named = kNvvmCtaReductions;
        const std::string barrier0 = "popc.aligned.all(i32 0, i1 %p)";
        named.replace(named.find(barrier0), barrier0.size(), "popc.aligned.all(i32 1, i1 %p)");
        ok &= expect(!metal::compile_nvvm_to_msl(named, "votes.ll", "votes").ok,
                     "a CTA reduction on a named barrier other than 0 is refused");
        std::string counted = kNvvmCtaReductions;
        for (std::size_t at = 0; (at = counted.find("or.aligned.all", at)) != std::string::npos;)
            counted.replace(at, 14, "or.aligned.count");
        ok &= expect(!metal::compile_nvvm_to_msl(counted, "votes.ll", "votes").ok,
                     "a thread-count CTA reduction is refused rather than run on the whole block");
    }

    {
        // The caller stores a local's address in the first field of another
        // local, and the helper loads that field through its own argument.
        const std::string first_field = R"ll(
target datalayout = "e-p:64:64-i64:64-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%struct.State = type { ptr, i32 }
%struct.Callback = type { ptr, i32 }
define i32 @read_state(ptr %callback) noinline {
  %state = load ptr, ptr %callback, align 8
  %count_at = getelementptr inbounds %struct.State, ptr %state, i32 0, i32 1
  %count = load i32, ptr %count_at, align 8
  ret i32 %count
}
define ptx_kernel void @first_field(ptr %out, i32 %count) {
  %state = alloca %struct.State, align 8
  %callback = alloca %struct.Callback, align 8
  %count_at = getelementptr inbounds %struct.State, ptr %state, i32 0, i32 1
  store i32 %count, ptr %count_at, align 8
  store ptr %state, ptr %callback, align 8
  %value = call i32 @read_state(ptr %callback)
  store i32 %value, ptr %out, align 4
  ret void
}
)ll";
        const auto linked = metal::compile_nvvm_to_msl(first_field, "field.ll", "first_field");
        const std::size_t body = linked.source.rfind("read_state(\n");
        const std::string helper = body == std::string::npos
                                       ? linked.source
                                       : linked.source.substr(body, linked.source.find("\n}", body) - body);
        ok &= expect(linked.ok && helper.find("device") == std::string::npos,
                     "a pointer stored in an object's first field keeps its thread address space "
                     "in a helper: " + linked.error + helper);

        // Nothing in the module stores to a descriptor the host filled in.
        std::string host = first_field;
        const std::string call = "call i32 @read_state(ptr %callback)";
        host.replace(host.find(call), call.size(), "call i32 @read_state(ptr %out)");
        const auto supplied = metal::compile_nvvm_to_msl(host, "field.ll", "first_field");
        const std::size_t host_body = supplied.source.rfind("read_state(\n");
        ok &= expect(supplied.ok && host_body != std::string::npos &&
                         supplied.source.substr(host_body).find("device uchar* thread") ==
                             std::string::npos &&
                         supplied.source.find("device uchar*", host_body) != std::string::npos,
                     "a host-supplied first field still points to device memory: " + supplied.error);
    }

    if (!ok) return 1;
    std::cout << "NVVM -> CuMetal IR -> typed MSL tests passed\n";
    return 0;
}
