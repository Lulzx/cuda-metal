# Compiler and toolchain gaps

[Known-gaps index](../known-gaps.md) · [Compiler status](../status/compiler.md)

## Runtime-compiled PTX output

Both PTX backends emit a `.cumetal-abi` sidecar with `--emit=msl`. Keep it
beside the generated MSL when loading the module so the runtime can recover
argument layout. A sidecar write failure fails compilation; this metadata does
not extend the set of supported PTX instructions or argument forms.

Integer loads retain their destination register width while accessing the
instruction's memory width. Integer memory/parameter stores and `cvt` source
operands discard high register bits when required by their instruction width;
unsigned widening preserves the source bit pattern even for negative-spelled
literals. These rules do not relax argument or return ABI byte-width checks.

Strict opcode checks and initializer decoding follow the selected entry's
reachable helpers and symbols. Unselected unsupported instructions or unused
initializers do not block that entry; unidentifiable declarations still fail.
Module-wide writes remain relevant when deciding whether storage is immutable.
Multiline PTX calls preserve operand tuples, register scopes, and source lines;
unterminated or unbalanced calls are rejected. This does not add new call ABI
forms or permit recursive device-call graphs.

Private immutable table pointers support complete byte-encoded relocations and
typed 64-bit symbolic initializers. Resolution requires explicit 64-bit
addressing, aligned whole-pointer loads, a private numeric target, and a proof
that the table address is neither written nor allowed to escape. Mutable,
partial, mixed, and escaping relocations remain unsupported.

The typed PTX path supports `shf.{l,r}.{wrap,clamp}.b32` (nvcc's
`__funnelshift_{l,r}` and `_lc`/`_rc` forms), generic `prmt.b32`,
unpredicated `bfi.b32/b64`, `brev.b32/b64`, `lop3.b32` with an immediate truth
table (not the predicate-output `lop3.{and,or}` forms), and two-halfword
`mov.b32` packing/unpacking
(including single unpack sinks). Vector memory stores accept literal lanes.
Other permutation modes, funnel widths, and tuple shapes remain explicit
diagnostics. Bit-field lowering bounds every shift, including discarded arms.
Constant funnel-shift counts and constant `bfi` fields fold to a few shifts and
masks; sign-free immediate `prmt.b32` lowers to a vector swizzle; and register
counts, register `bfi` fields, and dynamic/sign-replicating `prmt.b32` lower to
a single call to a per-module `static inline` helper (`cm_prmt_b32`,
`cm_bfi_b32`/`b64`, `cm_shf_*_b32`) instead of repeating the multi-op expansion
at every site.
Extended-precision carry chains (`add.cc`, `addc`, `sub.cc`, `subc`, `mad.cc`,
`madc`) are not supported by any PTX backend and refuse the kernel. The legacy
PTX->LLVM lowering has no `shf` at all and refuses it with an explicit
diagnostic; use the typed backend for funnel shifts.

The typed source and PTX paths preserve uniform-vote semantics: `vote.sync.uni`
is true when every participating live lane has the same predicate, including
when every predicate is false. The typed PTX path also preserves negated vote
predicates. This uses the existing Metal SIMD mask model; it does not extend
support to arbitrary divergent synchronization topologies.

Integer min/max explicitly types MSL operands to preserve signed comparisons
and select the correct overload for literals. Signed and unsigned 64-bit
`mul.hi` lower to Metal's `mulhi`; mixed operand widths remain invalid.

Private (local) arrays whose indices are not compile-time constants are
scalarized by `detail::scalarize_private_arrays` (in
`compiler/metal/src/private_array_scalarize.cpp`, run during Metal
legalization) when every access to the array uses a constant element
offset or a dynamic index of the form `base + i * element_size`: elements
become SSA scalars threaded through block arguments, loads become select
chains and stores per-element conditional updates, so Apple's shader
compiler can hold them in registers. The rewrite refuses — leaving the
indexed `thread` byte array in place — when the address escapes, crosses
a block argument, uses a byte-form dynamic offset (e.g. a strength-
reduced byte counter), mixes element types, or has guarded/volatile
accesses. Out-of-range dynamic indices remain undefined behavior, as in
the source program.

Threadgroup memory gets two conservative rewrites in
`detail::optimize_threadgroup_memory`
(`compiler/metal/src/shared_memory_opt.cpp`, also during legalization).
Four adjacent 4-byte shared loads or stores at provably 16-byte-aligned
addresses coalesce into one `uint4`/`float4` vector access (the static
allocation's alignment is raised to 16), unless a barrier, call, or
other threadgroup access intervenes. A static allocation whose accesses
all use 4-byte elements and whose address expressions show a single
power-of-two row stride (e.g. a 32x32 float tile with 128-byte rows) is
remapped through the injective offset function
`o -> o + (o / row_bytes) * 4` — one padding element per row — so warp
lanes striding down a column land in different banks; the reported
static threadgroup size grows accordingly. Escapes, atomics, undescribed
threadgroup accesses, or mixed element sizes keep the original layout.

Static shared memory above Metal's 32 KB threadgroup limit (CUDA allows 48 KB)
is declared as written in a typed-path kernel, whose own pipeline therefore
cannot be created; such a kernel always runs its shared-memory spill variant
(`compiler/metal/src/shared_spill.h`), with `__shared__` data in device
memory. The typed backend emits that variant, `<kernel>__cm_spill_s<bytes>`,
for every kernel with dynamic shared memory or over 32 KB of static shared
memory, which adds one function per such kernel to its metallib. PhysX's
radix-rank kernels declare 39,104 bytes and use the legacy lowering, which
fits them, through PhysX patch 0032 along with three kernels the typed path
refuses.
## Compilation diagnostics

[Stage tracing](../compiler-performance.md#compilation-stage-tracing) covers
typed PTX translation and runtime Metal source/function/pipeline creation.
NVVM/legacy translation, precompiled-library loads, cache hits, and lock waits
remain untraced. Timings do not resolve compiler memory/scalability limits or
prove downstream kernel correctness.

## Apple GPU compiler bugs worked around

Each was reproduced in plain MSL, without CuMetal. The first two were found on
macOS 27.2 with Xcode 27.3; other versions have not been checked.

- 32-bit division and remainder return wrong results when the compiler folds the
  dividend to a constant late: `0xffffffffu / 3u` gave `0xd555557e`. Signed
  divisions, and 64-bit ones it narrows, are affected too. CuMetal computes these
  from a reciprocal estimate and integer corrections. Only dividends that can
  fold are affected, so other divisions stay direct.
- `clz` and `popcount` treat a 16-bit value sign-extended to 32 bits as if it
  were zero-extended. CuMetal counts each half-word separately, except when a
  full-width device load feeds the count.
- A local without an initializer that one `switch` case writes and a later case
  reads can fold to zero. CFG-dispatcher locals are now initialized.
- `x == 0 ? 0 : ctz(x) + 1` can be nonzero for a zero narrowed from a product.
  `ffs` is emitted as `32 - clz(x & -x)`. A program that writes this expression
  itself is not protected.

Fuzz seeds 0 to 259 match the CPU on the direct, typed and legacy paths
(2026-12-24).

`tests/cuda_projects/constant_dividend` and `bit_counts` cover the first two,
`functional_differential_fuzz` all four.

## Device-side launches

- A kernel may launch kernels from its own or another translation unit, create
  and destroy streams, and query errors. Launches run one after another in issue
  order after the parent finishes, whatever stream they name. A launch that
  cannot run is reported to the host; device-side error queries always return
  `cudaSuccess`.
- Pointers to shared memory kept in a local array can be reloaded with a runtime
  index when the function keeps no other address or computed value in local
  memory. Otherwise the reload could name shared or device memory, and typed PTX
  refuses the kernel.

## Typed CuMetal IR migration

With CUDA Clang 21-23, the reviewed production-metallib matrix is:

<!-- cw:table known_gaps_compiler.backend_matrix -->
| Frontend | Legacy | Typed CuMetal IR |
| --- | ---: | ---: |
| direct `.cu` | 0/63 | **63/63** |
| PTX / `--cuda-device` | **55/63** | **62/63** |

The manifest is `tests/cuda_projects/backend_matrix_manifest.txt`; the CTest
gate is `conformance_compiler_backend_matrix`. Counts are compilation evidence,
not runtime correctness. `conformance_compiler_backend_matrix_versions` records
and checks the CUDA Clang 21, 22, and 23 identities separately.

Remaining typed-path blockers include combinations of:

- CFG structurization for residual irreducible or non-reconvergent
  barrier-containing regions beyond the proven uniform multi-exit helper.
  Loop exits and branch arms that only abort (a trapping call or `trap`, then
  return) are structured as early returns; any other barrier or collective
  call graph whose loop lacks a single structured exit is refused with `CFG
  dispatcher cannot carry barriers`, because the per-lane dispatcher let a
  Kokkos reduction compute wrong LAMMPS wall forces;
- compound shared-memory layouts beyond the proven static arrays and single
  runtime-sized `extern __shared__` binding (several such arrays share it and
  start at the same address, as in CUDA);
- generic pointer provenance: the legalizer is total for well-formed CUDA
  (unreachable helpers are pruned, a pointer with no in-module producer
  defaults to device memory, helpers are cloned per address space, and a
  reference-returning helper's result takes each call site's space), with two
  named residuals: a helper whose pointer return merges non-argument sources
  of different address spaces, and a helper called with mixed-space arguments
  in *different* spaces at one call site (`f(local, device_elem)`), which the
  single-space clone cannot serve and is refused with `polymorphic helper call
  has multiple concrete address spaces`. Inside one function, a register
  that joins a private and a device pointer (a branch, or a `selp` turned into
  one) gets a copy of the join block per address space; a join at a loop
  header, where the pointer changes space across iterations, is refused with
  `cannot split PTX block ... by incoming pointer address space`. A raw 64-bit
  integer address (say, a pointer reloaded from a stack cell whose stored
  value was never typed) is read as device memory, and is refused with `raw
  integer address ... may name private memory` wherever a private pointer is
  stored as data or converted to an integer in the module;
- atomic scope/order/address-space combinations beyond the numerically proven
  32-bit direct/PTX family, lock-backed 64-bit typed-PTX family (integer
  operations, CAS, and binary64 add computed with the active FP64 mode's add),
  and the 32-bit float add/sub/exchange family (native `atomic_float` in device
  storage, a bit-pattern CAS loop in threadgroup storage; float min/max and
  CAS remain diagnostics);
- PTX call forms beyond the proven FP32 libdevice, constant-format `vprintf`,
  direct scalar-return/pointer-argument helpers, and flat 12-byte by-value/single
  aggregate-return ABI. The generic registration-JIT path additionally proves
  the bounded `cuda-samples/newdelete` virtual dispatch with one aligned
  16-byte by-value argument; nested/irregular aggregates, multi-result
  signatures, and general double-signature calls remain
  open. (The typed PTX path separately lowers read-only vtable dispatch;
  see the registration-default table below.) A `__device__` function passed by value as a callback -- the classic
  reduction-operator spelling, and the one NVIDIA Warp's `bvh.cu` uses for
  `cub::BlockReduce::Reduce` -- decays to a function pointer and lands in that
  gap: the native-AOT path rejects it with `indirect device calls are
  unsupported` unless the optimizer devirtualizes it first, and `cumetalc` has
  no optimization level to ask for (`--cuda-inline-threshold` maps to
  `-fgpu-inline-threshold`, which Clang ignores without one). The same source
  compiles through the `nvcc` shim, which is why Warp builds. Passing a functor
  instead of a function avoids it entirely;
- aggregate insertion/extraction beyond the bounded NVVM reconstruction limit
  (depth 8, width 16, and 64 scalar leaves), plus irregularly padded nested
  device-call ABIs beyond the proven depth-two 12-byte fixture;
- initialized writable PTX `.global` forms beyond the proven visible numeric
  byte-array and translation-unit-private integer-scalar paths. Both frontends
  embed every referenced initialised read-only global as a `constant` byte
  array regardless of its LLVM address space or Clang/LLVM name (`__const_$`,
  `__const.<fn>.<var>`, `constinit`, `.str`), writable translation-unit-private
  globals use the hidden-buffer ABI, and an undefined `extern __device__`
  global is a compile-time error naming the symbol; unsupported initializer
  types still fail explicitly;
- pointer-returning device helpers on the typed PTX path: the PTX importer
  types a `.param .b64` return as an integer, so `int& at(const Arr&, int)`
  compiles on the direct `.cu` path (see `tests/cuda_projects/descriptor_copy`
  and `ref_return`, enrolled for the native corpus only) but not yet through
  PTX;
- FP64 modes and operations beyond the numerically proven `fast48`
  arithmetic/storage/comparison/rounding corpus, including observable IEEE
  exception status;
- native-AOT symbol combinations beyond the constant/writable multi-kernel
  paths covered by typed NVVM and linked-executable tests.

The old direct legacy `.cu` path is textual qualifier stripping and fails this
corpus. It is not a correctness fallback.

### Registration default: typed-first, legacy on typed refusal

The registration JIT and `cumetalc` now default to `cumetal-ir` for PTX
inputs. The JIT default retries once with `legacy` when the typed backend
declines a kernel and names the retry in the lowering warnings; explicit
`CUMETAL_PTX_BACKEND=cumetal-ir` is strict, and `legacy` remains available
in both drivers. Running the inner test tier
(`ctest -LE slow`, 376 tests) with `CUMETAL_PTX_BACKEND=cumetal-ir` on
2026-09-23 passed 370. The six failures, plus one from the typed corpus,
are now the checklist for *retiring* the legacy backend (they are served
by the fallback, not blocking the typed default):

| Blocker | Kind | Test |
| --- | --- | --- |
| device `malloc`/`free` | typed PTX channel landed (hidden heap buffer, free-list/bump allocator in MSL; `functional_ptx_device_heap`) | `functional_device_heap` |
| device vtables / indirect calls | closed for read-only tables: u64 function tables are embedded as token constants and `call %reg, ..., prototype_N` dispatches on the stable name token through a synthesized switch, with hidden arguments forwarded; mutable tables and candidate sets needing per-candidate specializations beyond the proven set remain refused | `functional_typed_device_heap` |
| device-side kernel launch queue | closed: typed channel mirrors the heap design (hidden queue buffer + capacity, `cm_device_param_buffer`/`cm_device_launch` record writers, stable name tokens, runtime drain); device `cudaMemcpyAsync` writes kind-1 records through `cm_device_memcpy_async` on the same queue | `functional_typed_device_launch_queue`, `functional_device_launch_queue` (legacy AOT) |
| tf32 WMMA helper `__cumetal_wmma_f32_mma_8x8` | closed: typed backend lowers both WMMA markers to `simdgroup_matrix` (unit-tested; numeric gate on the GPU) | `functional_wmma_numeric` |
| pointer loaded from a local pointer array by an unrolled cursor loop | closed: widened cursor offsets are bounded to the depot extent and mutually dependent table loads are proven by a provisional round discharged on concrete device pointer types; enrolled for typed PTX | `functional_cuda_projects_reserved_bindings`, typed-PTX corpus |
| string literal passed directly as a `vprintf` argument | closed: the fixture now uses the real clang PTX shape (global format string, local argument packing), which the typed printf path lowers; verified strict with `CUMETAL_PTX_BACKEND=cumetal-ir` | `functional_runtime_registration_{printf,metadata_cache}` |
| `ret`-only PTX body served by a name-matched workload template | closed: the fixture is now real PTX generated from `tests/functional/reference/rope_neox.cu` (entries renamed to the GGML template symbols); the test binary passes strict with `CUMETAL_PTX_BACKEND=cumetal-ir` — the legacy template is no longer on this gate's path | `functional_runtime_rope_neox` |

The device-heap, device-launch-queue and pointer-array rows are real
typed-backend work (the WMMA row has since closed). The printf and rope
rows closed by giving their fixtures real PTX. None of the six was a
wrong answer on the typed backend. With the checklist closed, cumetal-ir
is the default on every entry point: `cumetalc` (.cu/.ptx), the
registration JIT, the driver-API JIT (entries lowered individually and
linked into one metallib; same-TU FP64/libdevice support modules keep
the legacy route), and NVRTC via `cumetalc`. The legacy backend remains
only as an explicit selection (`--backend=legacy` /
`CUMETAL_PTX_BACKEND=legacy`), as the JITs' named retry on typed
refusal for inputs outside the tested matrix, and as the home of the
opt-in workload specializations; it is no longer any default. Deleting
the legacy code outright is deliberately not done: it is still the
explicit compatibility escape and is covered by its own unit gates.

### Legacy direct PTX->MSL emitter

The registration JIT's legacy backend first tries a pattern-based PTX->MSL
emitter (`compiler/ptx/src/lower_to_metal.cpp`) and falls back to the PTX->LLVM
path when the emitter declines. The emitter types each MSL variable by guessing
from its register, so its contract is to decline rather than guess:

- Integer arithmetic, shifts and comparisons cast operands to the type their
  PTX suffix declares; `mul/mad .hi` use `mulhi` and `.wide` widen.
- `mov.b32/b64` and `shfl.sync` preserve bits (`as_type`, source-typed
  shuffle) instead of converting values.
- Any predicated instruction other than a guard branch is declined, as is a
  guard whose branch is negated or whose target is not the function exit.
- A scalar structural register (thread id, scalar parameter) with more than
  one definition is declined.
- Global accesses of unknown width, or mixed widths on one buffer, are
  declined. Sub-word accesses use `uchar`/`char`/`ushort`/`short` buffers.

Before these rules, integer division by a constant, float warp shuffles,
offset float atomics and `bool` stores compiled and silently returned wrong
answers. `functional_cuda_projects_ptx_idioms_{legacy,cumetal_ir}` executes
each of those idioms on the GPU for both backends. The typed backend never had
these defects; the emitter is kept for the legacy fallback and explicit
legacy selection.

The exact 27-project in-tree numerical corpus passes both typed PTX and direct
native AOT on Apple M4 Pro with workload specializations disabled. This closes
the reviewed corpus, not the residual combinations listed above.

Open legacy defect (driver JIT, found with xgrid-gpu, #231): through the legacy
PTX->LLVM path, xgrid's double-single (`biot_savart_ds`, FP32 error-free
transformations with `fma.rn.f32`) kernel returned results with relative error
around 1e-3, worse than plain FP32, with no diagnostic; its FP32 kernel was
also not bit-exact. The same kernels are bit-exact on the typed path, which
the driver now uses for that module. A module reaches the legacy path only
when the typed backend declines one of its entries (or under
`CUMETAL_PTX_BACKEND=legacy`); `CUMETAL_DEBUG_ERRORS=1` reports when that
happens. On the same path, a binary64 kernel can also crash Apple's Metal
compiler service at pipeline creation (`XPC_ERROR_CONNECTION_INTERRUPTED`),
which surfaces as a launch error.

### FP64 libdevice math

Double-precision libdevice calls without a software-ALU primitive --
`exp`/`exp2`/`exp10`/`expm1`, `log`/`log2`/`log10`/`log1p`, the
`sin`/`cos`/`tan`/`asin`/`acos`/`atan`/`atan2`, hyperbolic, and inverse
hyperbolic families, `pow`/`powi`, `fmod`, `fdim`, `hypot`, `cbrt`, `rcbrt`,
`erf`/`erfc`, `ldexp`/`scalbn`, `nextafter`, `sinpi`/`cospi`/`sincospi`,
`logb`/`ilogb`, `llrint`/`llround`, `remquo`, `norm3d`/`norm4d`,
`rhypot`/`rnorm3d`/`rnorm4d`, `erfcx`, `normcdf`/`normcdfinv`,
`erfinv`/`erfcinv`, and `tgamma`/`lgamma` -- evaluate through binary32:
each binary64 storage word decodes to `float`, the binary32 builtin or
its expansion runs, and the result re-encodes into binary64 storage.
This is not CUDA's binary64 transcendental semantics: precision is binary32's
(roughly 24 significant bits), and range is binary32's -- `exp`, for example,
overflows to `inf` near 88 rather than ~709. On the typed source/PTX-to-MSL
paths modules carry the `FP64 libdevice calls evaluate through binary32 under
emulation` semantic caveat in the generated source and report
`semantic_emulation` quality; the registration-JIT PTX-to-LLVM path applies
the same decode/evaluate/re-encode expansion in AIR text. All three paths
report it at run time (and `cumetalc` at compile time) with a one-time
warning. Under `ieee64` the typed PTX and NVVM paths call VF64's correctly
rounded binary64 functions for the 22 functions VF64 provides (`exp`, `log`,
`pow`, trigonometric and hyperbolic families, `cbrt`, `hypot`, ...; see
[FP64 policy](../fp64-policy.md)) and do not warn for them; `powi`, `exp10`,
`log10`, the `erf` and gamma families, and calls under `fast48` or the legacy
path remain binary32. `wide48` double `hypot` uses VF64's
reduced-precision helper, preserving internal exponent range through the
squared sum and square root; its other transcendentals remain binary32.
This helper has the documented reduced codec, rounding and special-value
limits, and does not supply correctly rounded binary64 or exception flags. The double
pointer-out builtins `sincos`, `modf`, `frexp`, and `sincospi` follow the
same fallback on all paths: out-params keep their ABI (`int` exponent for
`frexp`, binary64 storage elsewhere), and `modf`'s integral part is
re-encoded from the binary32 `trunc` result before the store. `remquo`'s
double form writes the low 7 quotient bits sign-adjusted (CUDA's contract is
the low 3), matching the platform `remquo` reference. A full
software binary64 transcendental library is intentionally deferred.

Helpers absent from MSL -- `logb`, `erfcx`, `normcdf`/`normcdfinv`,
`erfinv`/`erfcinv`, `tgamma`/`lgamma`, `llrint`/`llround`, the `norm`/`rnorm`
families, and the shared round-to-nearest-even primitive behind `remquo` --
live in `compiler/metal/support/cumetal_libdevice_support.metal`, an
`extern "C"` module textually included into typed MSL and linked into AIR
for the JIT path. The expansions are binary32-quality approximations
(Acklam inverse-normal, Lanczos gamma, Abramowitz-Stegun `erfc`), not
libdevice's own implementations.

The same support module wraps MSL `round(float)` for float `__nv_roundf`
in the legacy and typed backends.
Emitting `llvm.round.f32` directly can produce a valid metallib whose compute
pipeline fails to compile on Apple GPU. The wrapper retains binary32 rounding
with halfway cases away from zero. It classifies signed zero and non-finite
inputs using their binary32 bits. Focused legacy and typed registration tests
check exact finite and infinite results and NaN classification; they do not
verify NaN sign or payload preservation.
This does not extend double-precision rounding or the other approximate
libdevice helpers described above.

Two libdevice families are exact rather than approximate. The
`__nv_{f,d}{add,sub,mul,div,rcp,sqrt}_{rd,ru,rz}` and `__nv_{fmaf,fma}_{rd,ru,rz}`
interval intrinsics route through the correctly-rounded vf64 software ALU in
every FP64 mode: binary64 operands run `vf64_*_round` directly; binary32
operands widen to binary64 exactly, run the vf64 op, and convert back with
the requested rounding -- exact for `add`/`sub`/`mul`, within one binary32
ulp for `div`/`rcp`/`sqrt`/`fma` where the correctly-rounded binary64
intermediate can double-round. Separately, the `_rn` spellings
(`__nv_dadd_rn`, `__nv_fadd_rn`, `__nv_fmaf_rn`, `__nv_drcp_rn`, and friends)
map onto the same IR opcodes as `add.rn.f64` and `fma.rn.f32`, so they run
in the active FP64 mode's own arithmetic, and the
`__nv_{int,ll,uint,ull}2double_*`/`__nv_double2{float,int,uint,ll,ull}_*`
conversion intrinsics plus `__nv_hiloint2double`/`__nv_double2hi/loint` are
exact through the software-FP64 conversion helpers.

FMA contraction follows nvcc's default `--fmad=true` only where CuMetal can
see it. The NVVM importer fuses a single-use `fmul contract` that feeds an
`fadd contract` in the same block into `fma`; other contractable pairs
(`a * b - c`, a product with several uses) are left to Metal's
`-ffp-contract=fast`, whose choices can differ from NVPTX's.
`__fadd_rn`/`__fsub_rn`/`__fmul_rn` and PTX `add/sub/mul.rn.f32` are never
fused. If a kernel computes the same product both as a multi-use contractable
`a * b` and as `__fmul_rn(a, b)`, Metal's GVN may merge the two and drop the
contraction from the plain form.

`__syncthreads_count`/`_and`/`_or` (PTX `bar.red.{popc,and,or}`) are
implemented on the typed backend for a full block on barrier 0. A named
barrier or a thread-count operand is refused, and the legacy LLVM backend
refuses every `bar.red`.

A typed-backend kernel that uses software FP64 is compiled as one safe-mode
Metal module so VF64 keeps IEEE semantics (see
[FP64 policy](../fp64-policy.md)). Under `--use_fast_math` its user float code
still gets fast-math operation flags and contraction by pragma, but not Metal's
module-wide fast-math options: FP32 denormal flushing is not requested
(whether the GPU keeps them is hardware-dependent; see
[platform](platform.md)) and unqualified
builtins such as `sin` resolve to their precise overloads. Such kernels are
more accurate, and may be slower, than `--use_fast_math` would make them
without FP64.

## Source AOT architecture

The linked source flow uses native ABI version 3 with an embedded metallib and
no first-launch PTX lowering. Its descriptor carries per-kernel constant and
writable-global bindings plus the device-`printf` format table; focused tests
cover host symbol copies, constant offsets, persistent GPU writes across
launches, and exact 32-lane formatted output. ABI versions other than 3 are
rejected explicitly.

## PTX and fatbinary coverage

PTX support is per instruction form. Direct PTX indirect-object
`txq`/`suq` width, height, and depth queries are numerically tested; remaining
texture/surface forms, TMA/cluster operations, FP8, unrestricted device calls,
and other unsupported forms fail. The binary parser covers bounded raw PTX, CuMetal envelopes, common
fatbin PTX wrappers, version-`0x0101` LZ4/Zstd-compressed PTX entries, and
checked little-endian ELF32/ELF64 sections. Plausible framed entries with an
unknown kind cannot fall through to the legacy raw-PTX scanner or the
registration environment fallback. Other entry versions, codecs, and remaining
container variants are open; SASS-only and big-endian inputs are outside the
current target.

## Inline PTX

Inline `asm` in CUDA source is lowered by the same PTX instruction importer
the PTX frontend uses: operands are bound to synthetic registers from the
constraint string (`r`, `h`, `c`, `l`, `f`, `d`, `b`, immediates, tied `+r`
operands, multiple outputs, vector operands such as `{$1, $2}`) and the
template's instructions are lowered in place, so any instruction the typed PTX path supports works inside `asm`.
Refused with a diagnostic: control flow inside the template (`bra`, `call`,
`ret`), `${N:modifier}` operand modifiers, and instructions the PTX path does
not lower (tensor-core `ldmatrix` non-b16, non-m16n8k16
`mma.sync`, non-m16n16k16 or non-f16 `wmma`, `mbarrier`, TMA, texture
instructions). A template with no instruction (`asm volatile("" ::: "memory")`)
lowers to nothing; it does not act as a compiler barrier for Metal. Predicated
instructions inside a block follow the PTX path's predication rules.
On the typed path any predicated non-branch instruction, including one with
several results such as `shfl.sync ... %r|%p`, is split into a guarded block
before SSA construction; the legacy emitters still refuse it. Predicated
barriers and warp collectives (`bar`, `shfl`, `vote`, `match`, `redux`) stay
refused on both paths, because a branch around them would change which threads
take part. A guarded definition of a pointer with no earlier value is refused
at the join. PTX that puts
several statements on one line (`mov.b32 %r, %x; shfl.sync ...; @%p add ...`,
the shape CUB's inline-asm warp scans expand to) is split into separate
statements by the parser. Integer operations other than add/sub on a pointer
operand (`ptr & 15` alignment tests) cast the pointer to `ulong`.

## Native 64-bit min/max

Metal's stdlib (verified against the 32023 headers and by compiling with
`xcrun metal`) provides exactly two native 64-bit device atomic forms:
in-place `atomic_min_explicit` / `atomic_max_explicit` on
`atomic_ulong` (`__HAVE_ATOMIC_ULONG_MIN_MAX__`). There are no 64-bit
fetch forms, exchange, CAS, load, or store. `mark_native_u64_minmax`
therefore maps an unsigned 64-bit min/max whose old value is unused
(relaxed ordering, device address space, system scope only under the
UMA attribute) to the native instruction, avoiding the lock bank for
the common fire-and-forget `atomicMin`/`atomicMax`. Everything else —
live-result min/max (CUDA returns the old value), signed min/max, and
all other 64-bit operations — keeps the lock-bank helper below.

## Device coherence for lock-backed accesses

The typed backend qualifies device payloads in its 64-bit atomic and scoped
64/128-bit helpers with `coherent(device)`. Apple's
[MSL specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
§4.8 gives ordinary device accesses threadgroup coherence by default; a shared
lock and device fences alone do not give those accesses device coherence.
The qualifier and existing fences require Metal 3.2 or later. Threadgroup
payloads keep their threadgroup address space.

On an M1 Pro, an unqualified 64-block, 256-thread unit counter returned 8,192
instead of 16,384, with duplicated atomic return values. The focused integer
regression checks every old value from 16,384 adds and 4,096 CAS increments,
including nonzero high bits and a carry across the low 32-bit word. Existing
binary64-add and look-back tests cover FP64 modes and scoped descriptors.
This is device-side synchronization, not a CPU/GPU system-atomic guarantee.

Plain loads and stores get the same qualifier in any function that contains a
device-scope fence (`__threadfence()`, `membar.gl`). The rule is per function: a
block that polls a flag in one function and reads the payload in another that
has no fence still uses ordinary accesses.

## Scoped global loads and stores

PTX `ld`/`st` with `.relaxed`, `.acquire` or `.release` at `.gpu` or `.sys`
scope, or with `.volatile`, on global memory are single-copy atomic in CUDA.
CUB's decoupled look-back (DeviceScan, DeviceSelect, onesweep radix sort)
relies on it: each tile publishes a `{status, value}` pair with one
`st.relaxed.gpu.v2` and later tiles poll it with one load. The typed backend
lowers a 4-byte access to a relaxed Metal `atomic_uint` load or store, and an
8- or 16-byte access (one 64-bit lane, or two 32- or 64-bit lanes packed) to a
critical section with a device-coherent payload on the same address-hashed lock
bank that implements 64-bit atomics, so a reader sees both halves of the same
write. `.acquire` adds a
device fence after the load and `.release` one before the store. Other sizes
are refused. The cost is a lock round trip per access, which only these
descriptor and flag accesses pay.

The legacy emitters split such accesses into plain device loads and stores,
and CUB's scans then summed stale prefixes in whole tiles without an error.
The legacy backend therefore routes any kernel containing one to the typed
backend; if the typed backend cannot lower it, the kernel is refused with
"kernel uses scoped (.relaxed/.acquire/.release/.volatile) global loads or
stores, which only the typed backend makes atomic". Look-back also assumes
forward progress between blocks; tile ids from an atomic counter keep the wait
on blocks that are already running, which holds on Apple GPUs in practice but
is not a Metal guarantee.

CUB's `DeviceRadixSortOnesweepKernel` is still refused on the typed backend
("conditional CFG has no forward reconvergence" in a barrier-containing call
graph), so radix sorts that dispatch it fail with `cudaErrorInvalidValue`
rather than returning unsorted data. CuPy's `cupy.sort` of `float64`, which
goes through thrust to onesweep, is one of them.

## nvcc shim and bundled CCCL

The fake toolkit's `nvcc` shim (`scripts/build_llama_cpp_cumetal.sh
--toolkit-only`) defines `CUDA_VERSION`/`CUDART_VERSION` from
`CUMETAL_CUDA_VERSION` (default 11060). Projects that bundle CCCL 3.x, such as
CuPy, need `CUMETAL_CUDA_VERSION=12020`; otherwise CCCL reports that the
compiler and toolkit are incompatible. CuMetal's headers are passed with
`-isystem`, so a project's own CCCL headers take precedence over CuMetal's
forwarding headers. `cumetalc` does the same for its `.cu` and NVRTC
compiles: the caller's `-I`/`--include-path` directories are searched before
CuMetal's clean-room `cub/` and `cuda/`. `-Xfatbin` options are dropped. Under Clang CUDA,
`cuda_runtime.h` defines `CCCL_DISABLE_FP16_SUPPORT`, `CCCL_DISABLE_NVTX` and
`CCCL_DISABLE_PDL`, because CuMetal's `__half` is not CCCL's and NVTX and
programmatic dependent launch are not implemented. CCCL's `__half` and
`__nv_bfloat16` paths are therefore unavailable.

## Threadgroup float atomics

Metal has no threadgroup float atomic in any language version. CuMetal expands a
32-bit threadgroup float add into a compare-and-swap loop over the word's bit
pattern -- `cm_atomic_fadd_threadgroup` on the MSL path,
`air.atomic.local.cmpxchg.weak.i32` on the LLVM path -- which is correct but
serializes contending threads rather than using hardware. Other threadgroup
float operations (min, max, exchange, compare-and-swap) are refused with a
diagnostic. Device float add, subtract and exchange use Metal's native
`atomic_float`.

## Runtime compilation (NVRTC)

`nvrtcCompileProgram` compiles by spawning `cumetalc`, so runtime compilation
needs the compiler binary on disk and Xcode's Metal toolchain; a caller that
ships only `libcumetal.dylib` gets `NVRTC_ERROR_BUILTIN_OPERATION_FAILURE` with
the reason in the program log. `--device-as-default-execution-space` makes
unannotated functions `__host__ __device__` (Clang has no device-only
default), so a function that also has an explicit `__host__` declaration in the
SDK headers keeps that declaration; programs still see the macOS SDK headers
rather than NVRTC's freestanding set. Because standard library classes
would also turn `__host__ __device__` and break `override`, the header that
opens the region first includes the libc++ headers CCCL reaches (`<exception>`,
`<functional>`, `<memory>`, `<new>`, `<optional>`, `<ostream>`,
`<stdexcept>`, `<tuple>`, `<typeinfo>`, `<utility>`); CCCL sees Clang, not
NVRTC, and takes its host-compiler branches. A standard header outside that
list, first included by the program, can still fail this way. `--ftz`, `--prec-div` and `--prec-sqrt`
have no Metal knob and are accepted as no-ops. An `sm_XX` request produces a
metallib, so `nvrtcGetPTX` fails for it. A `compute_XX` request produces Clang's
NVPTX output (`cumetalc --emit ptx`), which `cuModuleLoadData` lowers at load
time. That PTX comes from Clang, not NVIDIA's NVVM, so its text differs from what
real NVRTC would print. `nvrtcGetLTOIR` fails and there is no `-dlto` path.

Name expressions, including templates, namespaces and `&variable` forms, are
resolved by an extra PTX-only compile. In it, each expression's address
initializes a `__device__` variable whose PTX initializer names the mangled
symbol. Programs that register name expressions therefore compile twice.
`nvPTXCompiler` is a pass-through,
not a PTX compiler: it returns its input, which the module loader then compiles.

## AIR and Apple tools

Production output depends on Apple's public Metal compiler. `air_inspect`,
`air_validate`, and direct AIR container generation do not constitute a stable
private AIR compiler. Cross-Xcode evidence is incomplete without genuinely
distinct installations and runtime-load results.

## Pointer lowering

PTX helpers can accept generic pointers proven by `cvta.to.local.u64`; call-site
specialization must establish a compatible concrete address space before Metal
legalization completes. Pointer subtraction supports a pointer minus a 64-bit
integer byte offset, including local-buffer loops. A bounded SSA pass also
recovers scalar differences and cancelling integer-minus-pointer intermediates
when their complete 64-bit affine paths prove a common address base, including
branches and loop-carried cursors. It tracks integer offsets rather than numeric
Metal pointers; see [the proof limits](../ptx-proof-contracts.md). Unrelated pointer
differences, observable negative-base intermediates, scalar-to-address escapes,
and narrow pointer arithmetic remain unsupported.
Unused pointer truncations are removed during legalization; observed truncations
remain rejected because Metal cannot faithfully represent their numeric result.

A join that receives a pointer on one edge and a non-zero integer on another is
still refused. Same-width *scalar* disagreement is resolved through the
register's declared bit container and bitcast on the edge, which is what a
`.b32` holding a float accumulator means, and loop-carried joins whose only
integer evidence is a null seed stay provisional until the pointer edge settles
them (`ggml_output_ops` now compiles across CUDA Clang 21, 22, and 23). No
bit-container fallback exists for a genuine non-zero integer joined with a
pointer: Metal has no flat address space to reconstruct a pointer from an
arbitrary integer, so the integer side must be proven a pointer instead
(tracked upstream as issue \#76).

A pointer field read from a private record that a helper receives by reference
must not be clobbered by the helper's other writes. When a write goes through
a *different* record parameter (`accumulate(Accumulator& sink, const Geometry&
request)`), the proof walks every call site, recursively, and accepts it only
when each binds the two references to distinct allocations or disjoint byte
ranges of one; the same rule covers writes inside intervening calls. A
helper whose parameters do alias at any call site is still refused. The
call-effect summary's work budget scales with the module (16 units per IR
operation, never below the 262,144 default), so a large generated module is no
longer refused before any proof is attempted.

A write at a runtime-variable offset into the same stack frame that holds the
record is accepted when a static range proof bounds its byte interval clear of
the 8-byte pointer field — covering bounded pointer-cursor and indexed loops
such as byte-wise zeroing over a neighbouring struct (`for (i = 0; i < 144;
++i) p[i] = 0`, #218) as well as masked offsets. Unbounded or overlapping
dynamic writes into the same frame remain refused.

## Native AOT linkage

`cumetalc` builds a native AOT executable by generating a separate registration
translation unit that names each kernel's host stub. A `__global__` function
with internal linkage -- one declared in an anonymous namespace, or `static` --
has an internal host stub, so `cumetalc` gives that stub hidden linkage under a
name unique to its translation unit; the embedded metallib symbols carry the
same per-unit tag. Programs therefore link several native units with kernels,
including same-named internal kernels, through `nvcc -c` and a final link
(`functional_native_multi_unit`, `functional_native_internal_linkage_kernels`).
Relocatable device code (`-rdc`) remains unsupported: a kernel cannot call a
`__device__` function defined in another unit.

## Guarded PTX definitions

Before register SSA, bounded unsigned-threshold and repeated-equality proofs can
remove infeasible branch edges, including predicate aliases and OR guards. A
self-select may become a move only when its old value is unobserved on every
false path until an unconditional overwrite or the same select. Writes invalidate
tracked facts; unsupported comparisons and observable undefined values remain
rejected. Specialization retains non-branch instructions, explores at most eight
successors per chain, and shares limits of 4,096 cloned blocks / 131,072
instructions per function. Reaching a limit leaves the original path for SSA
validation; this is not general predicate optimization.

## PTX parameter storage and tail calls

A loop that walks a by-value aggregate kernel parameter (`mov.b64 %rd, param`,
`ld.param [%rd]`, `add %rd, %rd, 8` on the back edge) gives that parameter an
addressable private copy, as a straight-line dynamic `ld.param` address
already did. The address reaching the load through a loop join counts as
dynamic.

Complete integer words can populate byte-array aggregate returns without losing
their upper halves. Exact aligned `ld.param.v2.b64` / `st.param.v2.b64` transfers
expand before SSA so both lanes participate in the normal ABI checks; malformed,
partial, overlapping, misaligned and predicated transfers remain rejected.

Tail-self-call elimination is limited to one scalar 64-bit argument with a
16-byte forwarded result, or a proven 16-byte local-frame read-all/replace-all
diamond. Recognition validates the complete continuation before rewriting.
Memory-dependent scalar recursion, escaping local addresses, partial frame reads
or writes, and general recursion remain unsupported. The transformed loop has
no artificial iteration limit.

## PTX trap completion

Supported trap-capable kernels publish a per-launch atomic status and poll it at
CFG boundaries so trapping lanes can cancel spinning peers. Required helper
calls expand into this CFG; finite acyclic helper chains without traps, atomics,
barriers or collectives may remain calls. Expansion is transactional and limited
to 1,024 calls, 4,096 blocks and 262,144 operations per kernel.

The compiler/runtime ABI is a reflected `cm_trap_status` buffer at binding 25.
The runtime keeps each status word until completion and reports launch failure
through stream/event synchronization and queries, including repeated queries.
This does not implement CUDA context-wide abort. Trap-capable launches bypass
batching; timed launches, conflicting bindings, user barriers and collectives
remain unsupported. Stripped or renamed precompiled trap parameters need durable
metadata support before this reflection-based contract can cover them.
