# Changelog

All notable changes to CuMetal are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.5] - 2026-12-24

### Fixed

- **Empty copies at the end of an allocation.** `cudaMemcpy` and
  `cudaMemcpyAsync` with a count of 0 failed with `cudaErrorInvalidDevicePointer`
  when a pointer was one past the end of its allocation. NVIDIA's `mergeSort`
  sample stopped on this in 0.9.4.
- **Division by Apple's GPU compiler.** The workaround for wrong constant-folded
  quotients covered only unsigned dividends just below 2^32. Signed divisions and
  other dividends fail as well when both sides fold late: `0xef6cbfc5u / 3u` gave
  `0x4fceeac4`. All backends now compute such divisions in integer arithmetic.
- **Loads placed before their address (legacy PTX).** When a block came before
  the one that computes its address, a load from a local or shared array read
  device memory instead.
- **`printf` in functions that make other calls (typed PTX).** The arguments of
  every call in the function were dropped as part of `printf`, so the kernel was
  refused. Local variables stored next to the `printf` arguments are no longer
  taken for arguments.
- **Shared-memory pointers kept in local arrays (typed PTX).** A pointer reloaded
  with a runtime index was read as device memory. It now stays a shared-memory
  pointer, or the kernel is refused when that cannot be shown.

### Added

- `cdpQuadtree` and `cdpAdvancedQuicksort` compile and pass again, with 82
  of 83 enrolled `cuda-samples` passing. `UnifiedMemoryPerf` depends on timing and
  is now recorded as `may-hang`. Typed PTX gained device-side `cudaStreamCreateWithFlags`,
  `cudaStreamDestroy` and error queries, launches of kernels from another
  translation unit, `volatile` access to shared memory through generic pointers,
  and `bfind`.
- Typed PTX accepts the unlabelled `exit` Clang emits after a `switch` that covers
  every value.

## [0.9.4] - 2026-12-24

### Fixed

- **Texture handles in PTX launches.** Kernels that mix `.ptr` parameters with
  unqualified `.u64` texture handles bound the handles as bytes, so every PTX
  texture read returned 0 (regression from #221). Launches now follow the
  compiled kernel's argument list.
- **Loop results overwriting live values (direct `.cu`).** When the code after a
  loop was emitted more than once, a loop result could be stored into the
  variable holding the loop's starting value.
- **Launches with more than 64 KB of shared memory.** Apple GPUs return wrong
  data, without an error, once a block's static plus dynamic threadgroup memory
  passes 64 KB. Such launches now always use the kernel's device-memory spill
  variant, and fail with `cudaErrorInvalidValue` when it has none.
- **Integers changed by host-to-device copies.** Copies rewrote any word that
  looked like an address inside an allocation's CPU mapping. With AMReX's 14 GB
  arena, small integers matched it in some runs, depending on where macOS placed
  the arena, and a ghost-cell copy was lost. Allocations are now also mapped on
  the CPU at their GPU address, so their pointers need no rewriting.
- **Loops with two exits around a barrier.** An inner loop's exit to the
  enclosing loop's header could leave the enclosing loop instead of continuing
  it. In block-level BF16 GEMMs only the first accumulator of each warp was
  updated. More such loops now lower on the typed backend instead of falling
  back to the legacy one.
- **Static and dynamic shared memory together (legacy PTX).** The legacy backend
  placed both at the same address. It now refuses the kernel.
- **Several `extern __shared__` arrays in one kernel (typed backend).** They now
  share one start address, as in CUDA, instead of being refused.
- **`__float_to_tf32(NaN)`** returned -0 for some NaNs.
- **Pointers in the first field of an object (direct `.cu`).** A helper that
  loaded a pointer stored there by its caller treated it as device memory, even
  when it pointed to a local variable. `cub::BlockScan` with
  `cub::TilePrefixCallbackOp` returned wrong prefixes for every tile after the
  first.
- **Plain accesses beside `__threadfence()`.** Functions with a device-scope
  fence now use device-coherent loads and stores, because Metal keeps ordinary
  device accesses coherent only within a threadgroup.
- **Byte reads of local arrays (typed PTX).** Turning a small local array into
  scalars made `ld.local.b8`/`.b16` return the whole 32-bit element.
- **Warp-aggregated atomics.** The dominator analysis could miss a divergent
  guard around a loop, or never finish and hang kernel compilation.
- **Shared-memory vectorization.** Coalescing and row padding could move
  elements of some shared tiles to the wrong address.
- **Unsigned constants.** `0x80000000` was emitted as a signed literal, so
  `x > 0x80000000u` was always true and `0x80000000u % n` was signed. A 64-bit
  `clz`, `popcount` or `ffs` of a constant used the 32-bit overload.
- **Unsigned operations on constants.** `0xffffffffu >> n` was emitted as an
  arithmetic shift, and comparisons of two constants were signed.
- **Loops that need the dispatcher.** More control flow that cannot be expressed
  as structured loops falls back to the dispatcher instead of being refused.
- **Apple GPU compiler bugs.** Division of constants near 2^32, bit counts of
  sign-extended 16-bit values, uninitialized dispatcher locals and `ffs` of
  narrowed zeros are worked around. See `docs/known-gaps/compiler.md`.
- **Typed PTX importer.** Added `bfe.s32`/`bfe.s64`; accepts narrow loads of
  32-bit parameter slots, undefined scalar call arguments and unreachable exits.
  The direct path accepts unreachable blocks left by constant switches.
- **Metal toolchain discovery.** CMake rejects a cached toolchain id that no
  longer runs and looks it up again.

### Changed

- The typed importer no longer copies per-block maps quadratically, which
  shortens compilation of kernels with many blocks.
- Dominators, loop queries and PTX register liveness are computed on bit rows or
  cached. NVIDIA's `tf32TensorCoreGemm` kernel now lowers to MSL in about 2.5 s
  in an optimized build; before, it had not finished after 120 s.
- Memory registered with `cudaHostRegister` has a separate device pointer, as in
  CUDA. `cudaHostGetDevicePointer` and `cudaPointerGetAttributes` return it, and
  copies no longer convert host pointers stored in data.
- `cudaMalloc` and `cudaHostAlloc` return the buffer's GPU address in both
  pointer modes. Large synchronous host-to-device copies are about five times
  faster on an M4 Pro (12 to 67 GB/s), because they no longer scan for pointers.
- FP32 to BF16 conversion is branch-free, with the same result for every input.

### Added

- `functional_differential_fuzz` compares random kernels with the CPU on all
  three compiler paths. New GPU fixtures cover shared tiles, constant dividends,
  bit counts, texture objects and loop exit values.

## [0.9.3] - 2026-12-11

### Fixed

- **AMReX 25.09 CUDA 12 CUB and memory-pool build regression.** Defining
  `__CUDACC_VER_MAJOR__=12` in the `nvcc` shim activates AMReX's `AMREX_USE_CUB`
  paths (`AMReX_GpuReduce.H`, `AMReX_Scan.H`) and 4-argument `cudaMallocAsync`
  (`AMReX_PArena.cpp`). Added the missing clean-room CUB surface (`cub::Sum`,
  `cub::Min`, `cub::Max`, `cub::CountingInputIterator`,
  `cub::TransformInputIterator`, `cub::ScanTileState`,
  `cub::TilePrefixCallbackOp`), device-side `cub::BlockLoad` / `cub::BlockExchange`
  and multi-item `cub::BlockScan` callback overloads, plus the 4-argument
  `cudaMallocAsync(T**, size_t, cudaMemPool_t, cudaStream_t)` overload in
  `cuda_runtime.h`.

## [0.9.2] - 2026-12-11

### Fixed

- **Cross-stream concurrency under `CUMETAL_USE_METAL_DEVICE_ADDRESSES=1`
  (#224).** On macOS 15+, device-address mode now relies on the queue-attached
  `MTLResidencySet` instead of per-dispatch read-write `useResources`, plus an
  intra-encoder buffer barrier between batched dispatches and a per-stream
  `MTLFence` across mixed blit/compute encoders. Cross-stream concurrency is
  preserved and the serialization warning is no longer emitted on macOS 15+.
- **Bounded dynamic stack writes in typed PTX record field proofs (#218).**
  `PrivateRecordFieldProof` now proves static byte-range disjointness for
  bounded pointer-cursor loops, indexed loops (`for (i = 0; i < N; ++i) p[i] =
  0`), and masked offsets into the same stack frame as a record holding a
  pointer field.

### Changed

- **Lower per-launch host overhead (#228).** Consolidated `pipeline_cache` and
  the five `pipeline_uses_*` maps into a single `CachedPipeline` entry with
  cached threadgroup-memory limits and trace-gated metadata lookups, cutting
  Debug host submit time by 26.4% (6.500 to 4.781 us/launch across 30k
  launches).
- **Compact outlined MSL helpers for dynamic bit operations (#115, #124,
  #133).** Dynamic/sign-replicating `prmt.b32`, dynamic `bfi.b32`/`bfi.b64`,
  and dynamic `shf.{l,r}.{wrap,clamp}.b32` now lower to a single call to a
  per-module `static inline` helper (`cm_prmt_b32`, `cm_bfi_b32`/`b64`,
  `cm_shf_*_b32`) instead of repeating multi-op expansions at every site.

## [0.9.1] - 2026-11-25

### Fixed

- **Installed `cumetalc` finds its own headers.** The device pass looked for
  `cuda_runtime.h` in the build's source tree, which Homebrew deletes after
  installing, so an installed `cumetalc` could not compile any kernel. It now
  uses the installed `include/` directory. The installed-toolchain test
  poisons the installed header for device code to prove it is the one in use.

## [0.9.0] - 2026-11-22

### Added

- **Library-call provenance (#215).** Under `CUMETAL_TRACE_GPU`, every
  cuBLAS, cuBLASLt, cuFFT, cuRAND, cuSPARSE, cuSOLVER and cuDNN entry point
  that does work prints
  `CUMETAL_PROVENANCE event=library_call library=<lib> routine=<name>
  backend=<mps|cumetal_kernel|host_fallback|graph_capture> host_work=<bool>`
  when it returns. The backend is what actually ran: MPS dispatches and CuMetal
  library kernels are recorded where they are issued (kernels only once the
  launch succeeds), and CPU computation is recorded at the host-library stream
  wait or a host operation enqueued on the stream. A GPU attempt that falls
  back to the CPU reports both. Refused and zero-sized calls print nothing.
  Setup and query entry points (create, destroy, set, get, plan) are not
  instrumented.

- **`cumetal doctor` tells JIT-only from not ready (#217).** It now compiles
  and packages a `-std=metal3.2` probe kernel, reports the toolchain's AIR
  version, says "toolchain too old for AIR 2.7" for an old toolchain, flags a
  toolchain whose deployment target is newer than the running macOS, and
  recognises Xcode 26/27's `metal` launcher stub, printing the
  `xcodebuild -runFirstLaunch` / `-downloadComponent MetalToolchain` sequence.
  It exits 3 when only runtime JIT works (the offline toolchain is missing),
  0 when ready, 1 when not usable. The README documents the sequence.
- **Per-phase compile timing (#220).** `cumetalc --compile-timing` or
  `CUMETAL_COMPILE_TIMING=1` (also for JIT in applications) prints each phase
  as it starts and ends (CUDA frontend, NVVM/PTX import, Metal legalization,
  MSL generation, `xcrun metal`, metallib packaging, host link, runtime
  library/pipeline creation), the generated Metal source size and its largest
  functions, and a per-phase total at exit. `CUMETAL_MSL_SIZE_LIMIT` refuses
  generated MSL above a size before Apple's compiler spends minutes on it,
  naming the largest functions; CuMetal warns once at 16 MiB without it. NVVM
  import and Apple's compiler steps also gain `CUMETAL_TRACE_COMPILE` spans.
- **Compute encoders carry kernel names (#227).** Metal System Trace and Xcode
  GPU captures show the first kernel of each encoder instead of
  `Compute Command 0`; `CUMETAL_GPU_DEBUG_GROUPS=1` adds a debug group per
  dispatch. Ported from `MaansAndersson/cuda-metal` `dac98c14`, with the
  per-dispatch debug groups made opt-in.
- **Capability detection for downstream projects (#229).** `cuda.h` defines
  `__CUMETAL__` and `__CUMETAL_VERSION__` (0.8.0 is `800`), visible on host
  and device in anything `cumetalc` compiles; `cumetal version --json` reports
  the install layout and probed features. `docs/downstream.md` lists
  downstream projects with their pinned versions and tracking issues.
- **Bundled kernel cache (#229).** With `CUMETAL_CACHE_DIR` unset, every
  CuMetal cache now lives under `share/cumetal-cache` next to the loaded
  `libcumetal.dylib` when that directory exists and is writable, so wheels and
  tarballs can ship a prewarmed cache. A read-only bundled cache falls back to
  the per-user cache with a warning. `functional_bundled_cache` tests it with
  a relocated dylib.

- **PTX module slicing for the registration JIT.** Each kernel is lowered
  from the part of its module it can reach (module-scope declarations, the
  entry, and every definition it names, including child entries it enqueues)
  instead of the whole translation unit. COLMAP's 63 MB, 208-entry PatchMatch
  module previously took over ten minutes per first launch in a Debug build;
  slices are kilobytes. The FP64 provenance probe also stops reporting a kernel
  as FP64-emulated because a neighbouring kernel uses `.f64`.
- **`__half_raw`/`__half2_raw` and Eigen's GPU fp16 path.** `cuda_fp16.h` adds
  the raw-bits structs with NVIDIA's conversions, `__half_as_ushort` and
  friends, `__halves2half2`, `__h2div`, `__hneg2`, `h2sqrt`/`h2rsqrt`/`h2rcp`/
  `h2exp`/`h2exp2`/`h2log`/`h2log2`, and bit-exact `__half` shuffles, so a
  `.cu` file including Eigen compiles and runs.
- **nvcc shim flags.** `--default-stream {legacy,null,per-thread}` (an invalid
  value is an error) and `--cuda-inline-threshold N`, the `cumetalc` option of
  the same name, for device code that needs nvcc-like inlining.
- **Legacy `cudaGL*BufferObject` entry points**, refusing with
  `cudaErrorNotSupported` like the rest of OpenGL interop (SiftGPU links them).
- **Runtime-guarded private stores.** A `st.local` whose address the typed
  PTX backend cannot prove exact no longer refuses the kernel when it might
  overwrite a pointer kept in the same stack frame. `import_ptx` inserts a
  guard in front of it that compares the access with each pointer cell still
  live after the store, skips a violating store and reports the launch as
  failed (`cudaErrorLaunchFailure`). Guards use address comparisons, never
  pointer subtraction, so they do not switch a function into strict address
  cancellation, and both the typed proof and the Metal pointer legalization
  treat a guarded store as disjoint from the cells it checks.
- **Report-only traps.** A trap reached only through the guard's report helper
  sets the launch's trap status without cancelling: such kernels no longer poll
  the status in every loop or fall back to the CFG dispatcher, which made
  COLMAP's PatchMatch sweep about 11x slower.
- **Directed-rounding half and bfloat16 conversions.** `__float2half_rz/_ru/_rd`
  and `__float2bfloat16_rz/_ru/_rd` round in software, identically on host and
  device, with the right overflow and signed-zero results. `cuda_bf16.h` also
  gains `__bfloat16_as_ushort`/`__ushort_as_bfloat16` and the `short` forms.
  Cuport-Matrix's `fp-semantics/half-bf16-001` is now bit-exact.
- **Device `printf` of string literals.** A `%s` argument that is a string
  literal, including one chosen at run time (`odd ? "odd" : "even"`), prints
  its text on the typed NVVM path (native AOT, direct `.cu`) instead of
  `[string]`. Literals live in Metal constant memory, so the pointer travels
  as a tagged index into the kernel's printf string table; `%p` still prints
  the address.

### Fixed

- **`cudnn.h` defines `CUDNN_MAJOR`/`CUDNN_MINOR`/`CUDNN_PATCHLEVEL`/
  `CUDNN_VERSION` (#212)** as 8/9/7 and 8907, matching `cudnnGetVersion()`.
  Code gating on `#if CUDNN_VERSION >= 8000` silently compiled its pre-v8
  path. `CUDNN_DIM_MAX` (8) is defined too.
- **`cudnnGetTensorNdDescriptor` reports the real rank (#213)** and fills
  `dimA`/`strideA` up to `min(nbDimsRequested, rank)`, instead of always
  `nbDims = 4` from the n/c/h/w view. `cudnnSetTensorNdDescriptor` accepts ranks
  up to `CUDNN_DIM_MAX`; a rank above 4 round-trips, but the operations (which
  use a 4d view) and `cudnnGetTensor4dDescriptor` refuse it instead of
  computing on its first four dimensions. Null `nbDims`, null `dimA`/`strideA`
  with a positive request, and a negative request return
  `CUDNN_STATUS_BAD_PARAM`.
- **NVML memory comes from the Metal device (#214).** `nvmlDeviceGetMemoryInfo`
  reported the host's `hw.memsize` as `total` and VM page statistics as `free`,
  falling back to `total / 2`. `total` is now `MTLDevice.recommendedMaxWorkingSetSize`
  (the same figure `cudaMemGetInfo` reports), `used` is
  `MTLDevice.currentAllocatedSize`, `free` is the difference, and a device that
  reports no working set returns `NVML_ERROR_NOT_SUPPORTED`. The device name is
  the Metal device's (`Apple M4 Pro`), not the CPU brand string, and the UUID is
  derived from its `registryID`.

- **Typed PTX: `CUDART_INF` and `__double_as_longlong` (#218).** Under
  `-nocudalib` clang leaves `__nv_longlong_as_double` and
  `__nv_double_as_longlong` as libdevice calls, and `math_constants.h` spells
  `CUDART_INF` through the first. The typed PTX importer had no definition, so
  any kernel using those constants failed to import; they are now a
  reinterpretation of the 64-bit storage word in every FP64 mode, as on the
  NVVM path.
- **Typed PTX: switch jump tables (#218).** clang lowers a dense C++ `switch`
  to `brx.idx` over a `.branchtargets` table, which the typed importer refused
  ("ptx.branchtargets has no CuMetal IR normalization"). Each `brx.idx` is now
  rewritten after parsing into a balanced tree of `setp.lt.u32` + `@p bra`, so
  every later CFG analysis sees ordinary branches. A predicated `brx.idx`, an
  unknown table or an empty one is refused. The PTX parser also accepts
  targets written on the directive's own line or several to a line, which
  both backends previously refused.
- **Private record fields across two reference parameters (#218).** A helper
  that writes through one private record reference and reads a pointer field
  from another was always refused ("unresolved alias between record
  parameters"); the proof now accepts it when every call site passes disjoint
  memory. Large generated modules no longer exhaust the call-effect summary's
  fixed budget before it starts. See `docs/known-gaps/compiler.md` for the
  next blocker in generativeqc's one-electron kernels.
- **Shuffle coverage for `__shfl_sync` with `width < 32` (#210).** The typed
  PTX `maxLane` already masks `c` with `~segmask` (from the
  `__shfl_xor_sync` fix); `intrinsic_conformance` now also checks indexed
  shuffles at every width with sources at, past and across segment ends.

- **Non-finite float constants in direct `.cu` kernels.** The NVVM importer
  spelled infinities and NaNs as LLVM's `-Inf`/`+Inf`/`NaN`, which reached
  Metal verbatim, so any kernel seeding a max reduction with `-INFINITY` failed
  to compile ("use of undeclared identifier 'Inf'"). binary32/binary64 values
  are now emitted as exact bit casts and binary16 through `INFINITY`/`NAN`.
- **Loops over by-value pointer aggregates on the typed PTX path** (#221). A
  kernel that walks a struct-of-pointers parameter with a runtime loop
  (`mov %rd, param`; `ld.param [%rd]`; `add %rd, 8`) was refused with
  "conflicting PTX incoming type". stwo-zig's Cairo memory-execution kernel
  has this shape; it now compiles and runs.
- **`shf.{l,r}.clamp.b32` on the typed PTX path** (#221). nvcc emits these for
  `__funnelshift_lc`/`__funnelshift_rc`; they were refused. Counts at or above
  32 select the low (left) or high (right) word, as PTX specifies.
- **64-bit scalar kernel arguments on the registration path** (#221). An
  unqualified `.u64` parameter was always guessed to be a pointer, so a hash or
  stride above 32 bits failed the launch with `cudaErrorInvalidDevicePointer`.
  An entry that marks its pointers `.ptr` (Clang's convention) now binds its
  unqualified 64-bit parameters as scalars.
- **Host cost per kernel launch** (#228). Every launch read the environment
  up to five times (`CUMETAL_TRACE_GPU` twice, the llm.c emulation switches,
  the GGML validation switch, and the printf buffer override, which also took
  the heap mutex for kernels without `printf`). These are now read once per
  process or only when relevant.

- **Driver `_v2` entry points are exported (#230).** `cuCtxCreate_v2`,
  `cuMemAlloc_v2`, `cuMemcpyHtoD_v2` and the rest of NVIDIA's 39 versioned
  names for entry points CuMetal implements are linker aliases of the
  unsuffixed functions, which already have the `_v2` ABI
  (`runtime/driver/driver_v2_aliases.txt`). Programs that resolve the driver
  with `dlsym`, such as xgrid-gpu, now load. `functional_driver_v2_symbols`
  checks every alias against its unsuffixed function.
- **`cuGetProcAddress` has NVIDIA's two ABIs.** The unsuffixed export took
  CUDA 12's five arguments, so a caller that resolved it with `dlsym` and
  passed CUDA 11.3's four left `symbolStatus` as whatever was in the fifth
  argument register, which the function then wrote through. The unsuffixed
  export now has the original four arguments and `cuGetProcAddress_v2` is the
  five-argument function. `cuda.h` maps source-level `cuGetProcAddress` to
  `_v2` as NVIDIA's CUDA 12 header does. Looking up `"cuGetProcAddress"` through
  either function, or through `cudaGetDriverEntryPoint{,ByVersion}`, returns
  the form the requested CUDA version expects: `_v2` from 12.0, the
  four-argument form before. Warp, which `dlsym`s the plain name and passes a
  NULL fifth argument, is unaffected.
- **Graph instantiation has CUDA 12's ABI.** The runtime exported
  `cudaGraphInstantiate` with CUDA 11's five arguments, so a CUDA 12 caller's
  `flags` landed in `pErrorNode` and was written through. The exported
  function now takes `(exec, graph, flags)`, and the five-argument spelling is
  a C++ inline overload, as in NVIDIA's CUDA 12 `cuda_runtime.h`. The driver
  adds `cuGraphInstantiateWithFlags`. `cuda.h` maps `cuGraphInstantiate` to it
  from `CUDA_VERSION` 12000, while the exported `cuGraphInstantiate` and
  `cuGraphInstantiate_v2` keep CUDA 11's five-argument ABI. `cuGetProcAddress`
  and `cudaGetDriverEntryPoint{,ByVersion}` return `WithFlags` for
  `"cuGraphInstantiate"` from 12.0 and the five-argument form before.
  `AUTO_FREE_ON_LAUNCH` is honoured. `UPLOAD`, `DEVICE_LAUNCH`,
  `USE_NODE_PRIORITY` and unknown bits return `CUDA_ERROR_INVALID_VALUE` /
  `cudaErrorInvalidValue` instead of being ignored. `cudaTypedefs.h` gains
  `PFN_cuGraphInstantiate_v{10000,11000,12000}`,
  `PFN_cuGraphInstantiateWithFlags_v11040` and `PFN_cuGetProcAddress_v11030`.
- **Run-time FP64 PTX takes the typed path with exact argument metadata
  (#231).** `max.f64`/`min.f64` were accepted by the typed importer but had no
  software-FP64 lowering, so every module with them (xgrid-gpu's
  `biot_savart.ptx`) fell to the legacy driver JIT. They now use the mode's
  min/max, and the module's three kernels run on the typed path in every FP64
  mode (bit-exact against the host in ieee64). A float read from a by-value
  `.b8` array parameter (`ld.param.f32 [p+8]`) was converted numerically from
  the packed `uint` word instead of reinterpreted, so a 16-byte struct's
  `float` field arrived as roughly 1e9; it is now `as_type<float>`. When the
  typed path declines a module, `CUMETAL_DEBUG_ERRORS` prints the typed
  backend's reason, and `CUMETAL_PTX_BACKEND=cumetal-ir` prints it
  unconditionally before `cuModuleLoadData` returns `CUDA_ERROR_INVALID_PTX`.
  `functional_driver_raw_ptx_fp64_abi_{fast48,wide48,ieee64,strict_typed}`
  launch an xgrid-shaped module with a non-NULL-terminated `kernelParams`.
- **`sqrt.rn.f64` and `rsqrt.approx.f64` on the typed PTX path (#232).** They
  were refused as "only supported for binary32". `sqrt.rn.f64` uses the mode's
  square root (correctly rounded in ieee64), `sqrt.{rz,rm,rp}.f64` use VF64's
  directed-rounding square root in every mode, and `rsqrt.approx.f64` is
  `1/sqrt(x)` in the active mode, at least as accurate as PTX's approximation.
- **Allocations reached through stored device addresses are resident (#224).**
  A kernel following a pointer it loaded from device memory touched an
  allocation it never bound; in the default pointer mode the GPU read zeros
  and dropped the writes for every allocation from 1 MiB up, with no error.
  Every allocation now joins a Metal residency set on every command queue.
  Residency declares no usage, so cross-stream concurrency is unaffected.
- **Embedded pointers survive pinned-memory copies (#225).** A stream-ordered
  copy between pinned host memory and device memory used a verbatim blit, so
  pointers a kernel wrote reached the host as GPU addresses (PhysX contact
  reports crashed dereferencing them) and host-written pointers reached
  kernels as CPU addresses. The rewrite direction now follows where each end
  lives, not the `cudaMemcpyKind` (`cudaMemcpyDefault` between pinned and
  device memory resolves to device-to-device), and only copies needing no
  rewrite stay on the blit. Restored device pointers are the application's
  public pointers in both pointer modes.
- **Driver memsets are stream-ordered (#211).** `cuMemsetD16Async` and
  `cuMemsetD32Async` ignored their stream and wrote at once, and the
  synchronous D16/D32/D2D forms and `cudaMemset2D`/`3D` did not wait for queued
  kernels, so a clear could land before a kernel still writing the buffer.
  All of them now share one element fill ordered like `cudaMemset` or
  `cudaMemsetAsync`, including event waits and graph capture.
- **Raw PTX through the driver API (#222).** `cuModuleLoadData` recognised
  direct PTX text only up to 1 MiB; the bound is now 1 GiB. A module whose
  kernels needed the FP64 or libdevice helpers left the typed driver JIT for
  the legacy lowering, which built only the first entry and wrote no ABI
  sidecar, so other kernels were missing and launches guessed argument counts.
  The typed path now includes the helpers in each entry's translation unit and
  retries a declined entry with the legacy MSL lowering; the legacy LLVM path
  builds one metallib per entry. A module the JIT cannot compile reports
  `CUDA_ERROR_INVALID_PTX`, and `cuModuleGetFunction` on a name a JIT-built
  module lacks reports `CUDA_ERROR_NOT_FOUND`.
- **Failure paths that looked like success (#223).** A registered kernel with
  no metallib fails its launch with `cudaErrorNoKernelImageForDevice` instead
  of `cudaErrorInvalidValue`, and `cumetalc` warns when device-only kernels
  (for example under `#ifdef __CUDA_ARCH__`) get no metallib.

- **Device `printf` with mixed 32/64-bit arguments.** CUDA's argument tuple
  places each value at its natural alignment, so `printf("%d %f", i, d)` has
  four bytes of padding. The typed NVVM importer refused such calls and the
  PTX printf pass left them undecoded. Both now accept alignment padding and
  still reject other gaps. Cuport-Matrix's `device-services/printf-001` is
  now bit-exact.
- **Device `printf` goes to stdout,** as CUDA's does, flushed at each drain so
  it stays in order with host output. It used to go to stderr.
- **Installed toolchain (#204).** `cmake --install` now installs every
  clean-room header; the hand-written list had missed 43 of them, including
  `cuda_bf16.h`, `vector_types.h`, `vector_functions.h`, `math_constants.h`
  and `mma.h`. It also installs the FP64/libdevice Metal support sources and
  the VF64 shaders they include under `share/cumetal/metal`. `cumetalc` and the
  runtime look for them there ($CUMETAL_ROOT, then the binary's own prefix)
  before the source tree, so an installed `cumetalc --fp64=ieee64` no longer
  fails on a missing `compiler/metal/support/*.metal`.
- **No `libz3` load command.** Homebrew's LLVM exports `libz3` as a link
  dependency of `LLVMSupport`, which CuMetal never calls. Binaries are now
  linked with `-dead_strip_dylibs`, so an installed `cumetalc` or
  `libcumetal.dylib` no longer aborts in dyld on a machine without z3.
- **Metal compile errors carry Apple's diagnostics.** "failed to compile
  .metal to .air" now includes the first 2 KB of `xcrun metal` output.

- **`__fmul_rn`/`__fadd_rn`/`__fsub_rn` are never contracted** (Cuport-Matrix
  `fp-semantics/fma-contraction-001`, #208). They and PTX `add/sub/mul.rn.f32`
  lower to `cm_f{add,sub,mul}_rn` helpers compiled under
  `#pragma METAL fp contract(off)`. The NVVM importer now contracts a
  single-use `fmul contract` feeding an `fadd contract` into `fma` itself, as
  NVPTX does; leaving that to Metal let its GVN merge an uncontracted
  `__fmul_rn`/`__fadd_rn` pair with an identical `a * b + c` and drop the
  contraction from both. `--fmad=false` now also reaches clang
  (`-ffp-contract=off`); before, the PTX and device IR were already fused.
- **`__shfl_xor_sync` and `__shfl_down_sync` with `width < 32`** (Cuport-Matrix
  `warp-primitives/shfl-xor-width-001`, #206). The xor overloads were an
  indexed shuffle of `lane ^ laneMask`, which wraps the partner into the
  caller's segment; CUDA lets a lane read an earlier segment. They now use
  `shfl.sync.bfly`, and every backend applies the PTX `maxLane` rule:
  the typed backend ignored the segment mask in `maxLane`, so `down`/`bfly`
  read past the end of a segment, and both legacy backends refused
  earlier-segment butterfly partners.
- **`__syncthreads_count`, `__syncthreads_and`, `__syncthreads_or`**
  (Cuport-Matrix `shared-memory-barriers/syncthreads-count-001`). The NVVM
  importer accepts `llvm.nvvm.barrier.cta.red.{popc,and,or}.aligned.all` and
  `llvm.nvvm.barrier0.{popc,and,or}`, and the typed PTX path adds
  `bar.red.and.pred`, all as threadgroup reductions. A named barrier other
  than 0 or a `.count` subset is refused. The legacy LLVM backend refuses
  `bar.red` instead of emitting a barrier and writing 0.
- **A lost cooperative grid sync fails instead of hanging (#175).** Metal does
  not guarantee that every threadgroup of a dispatch is resident, and a grid
  sync waiting on a group that never arrives used to leave the host in
  `waitUntilCompleted` forever. The typed and legacy lowerings now bound the
  wait (about 6 s on an M4 Pro) and raise a watchdog word in the barrier
  buffer, and the runtime reports the launch as `cudaErrorLaunchTimeout` with a
  diagnostic. Grid-sync kernels are also no longer split into grid-Y slices
  (each slice would have counted only its own groups at the barrier and could
  never be co-resident with the rest) or batched with other launches.
- **CUDA's shared-memory limits past Metal's 32 KB** (#205). A launch whose
  static plus dynamic shared memory exceeded the Metal device's
  `maxThreadgroupMemoryLength` was passed unchecked to
  `setThreadgroupMemoryLength`, which the Metal validation layer aborts on and
  the release driver ran with less memory than asked for. Such a launch now
  runs the kernel's shared-memory spill variant, which the typed backend emits
  for kernels with dynamic shared memory or over 32 KB of static shared
  memory: `__shared__` data lives in a per-block slice of a device buffer,
  barriers and block fences also order device memory, and shared atomics are
  device atomics. Launches within 32 KB still use threadgroup memory. The
  limits are CUDA's: 48 KB by default, and up to 99 KB with
  `cudaFuncAttributeMaxDynamicSharedMemorySize`, now reported as
  `sharedMemPerBlockOptin`; a launch past its limit returns
  `cudaErrorInvalidValue` and runs nothing. A kernel without a variant (legacy
  PTX lowering, hand-written Metal) is refused past 32 KB. The typed PTX path
  now also lowers `mma.h`'s 8x8 tensor-core marker, so the cuda-samples
  bf16/tf32 GEMMs, which ask for up to 72 KB, take the typed path and its
  spill variant instead of the legacy lowering; a spill buffer is released
  when the GPU finishes the launch rather than at the next host poll, which
  had let PhysX's spilled radix sort run Metal out of memory between
  synchronizations.
- **Zero launch extents return `cudaErrorInvalidConfiguration`** (#207)
  instead of `cudaErrorInvalidValue`, from `cudaLaunchKernel`,
  `cudaConfigureCall` and `cudaLaunchCooperativeKernel` (which returned
  `cudaErrorCooperativeLaunchTooLarge` for a zero grid). As in CUDA, this and
  the shared-memory refusal are not reported again by the next synchronize.
- **`cudaEventElapsedTime` error code** (#209). An unrecorded or
  timing-disabled event returns `cudaErrorInvalidResourceHandle`
  (`CUDA_ERROR_INVALID_HANDLE` from `cuEventElapsedTime`), not
  `cudaErrorInvalidValue`.
- **Device `assert` reports `cudaErrorAssert`.** A failed assertion in CUDA
  source compiled by `cumetalc` used to be dropped, so the next synchronize
  returned success. It now sets the launch's trap status and the next
  synchronize returns 710 (driver: `CUDA_ERROR_ASSERT`), sticky on its stream.
  The failing thread continues rather than aborting the kernel, so kernels with
  `__syncthreads` and warp collectives keep compiling and cannot hang. A kernel
  whose asserting path cannot carry the trap status (device `printf`, grid
  sync, indirect calls) keeps its old behaviour, with a semantic caveat in
  the generated source. PTX `__assertfail` and the block-dimension assertion
  report 710 instead of `cudaErrorLaunchFailure`.
- **`cudaDevAttrMaxSharedMemoryPerBlockOptin`**, CUDA's name for attribute 97,
  is declared; the old `cudaDevAttrSharedMemPerBlockOptin` spelling remains.
- **Texture addressing and layered filtering.** `cudaAddressModeBorder` now
  returns the border colour (zero) outside the texture instead of clamping,
  for unnormalized coordinates too, and `tex2DLayered` honours
  `cudaFilterModeLinear` (it always sampled the nearest texel). COLMAP's
  PatchMatch relies on both.
- **Faster texture fetches.** `tex2D`/`tex2DLayered` read the descriptor once
  per fetch, take a clamp/border-only path for unnormalized coordinates and
  fetch the four bilinear taps without a branch each, using 32-bit offsets
  within a layer. A layered bilinear fetch went from about 615 ns to 270 ns
  per thread at COLMAP's launch shape; a PatchMatch sweep with correct
  bilinear sampling runs in 1.4-1.9 s instead of 2.7-3.6 s.
- **Cheaper float-to-int conversions and texel addressing.** The typed MSL
  backend no longer tests for a subnormal input in round-to-nearest and
  truncating float-to-integer conversions (every `(int)x`), where both paths
  give zero; floor and ceil keep the test. Texture fetches floor with one
  instruction, compute a layer's base with a 32x32->64-bit multiply and keep
  the descriptor's read-mode test out of a branch, so a caller's sampling loop
  can hoist it. COLMAP's PatchMatch sweeps run 1.27x faster (6.49 s to 5.10 s
  for one iteration on one view).
- **Texture layers of 4 GiB or more are refused.** `tex2D`/`tex2DLayered`
  address texels within a layer with 32-bit offsets, so such a layer would
  have sampled wrapped addresses; `cudaCreateTextureObject` now returns
  `cudaErrorInvalidValue` for it (linear resources are unaffected).
- **Pointer parameters a kernel only forwards to a helper.** A 64-bit kernel
  parameter passed unchanged (or after `mov`/`cvta`) as an argument to a
  device function that dereferences it is now bound as a pointer. It was bound
  as a scalar, so the kernel handed the helper a host address: COLMAP's
  PatchMatch sweeps, once the faster texture fetches left
  `ComputeGeomConsistencyCost` out of line, read garbage source depths, every
  geometric cost hit its cap and the filtered pass dropped every pixel.
- **Guard liveness.** Runtime-guarded private stores no longer protect a stack
  cell whose pointer is dead (compilers reuse slots): a callee that only
  writes through a passed pointer, a narrow load, or a load through a pointer
  proven non-private no longer keeps it live, and guards are computed from
  the final proof round. A correct COLMAP sweep was failing with a false
  report. A guard a helper function needs is kept when a later function of
  the same import runs its own proof (it was dropped, leaving the helper's
  store unguarded).

- **Typed PTX import of 2-byte struct returns.** A `.b8 retval[2]` return
  written or read as one `b16` word (`Eigen::half`) is split into or rebuilt
  from its byte fields. Any naturally aligned scalar word that exactly covers a
  run of scalar fields is handled the same way; misaligned words still refuse.
- **`__constant__` reads in out-of-line device helpers** on the typed path: a
  helper that reads a module constant, directly or through another helper, now
  borrows the kernel's constant buffer instead of failing with "module constant
  buffer is unavailable".
- **Private pointer proofs across libdevice calls.** A call to a recognised
  pointer-free math builtin (`__nv_expf`, ...) no longer counts as a possible
  write to a private pointer cell.
- **Indexed private pointer tables.** A table index built from a `selp` chain
  over literals, a 32-bit loop counter with a literal bound, or a literal step
  off either, widened by `mul.wide`/`cvt`, is a finite value set, so loads from
  a small table of private pointers are proven. Loop-counter recognition now
  covers 32-bit counters as well as 64-bit ones.
- **PTX parser line numbering** is linear in module size instead of quadratic.
- **Parameters spilled to the stack.** A 64-bit kernel parameter stored to a
  private slot and reloaded is classified as a pointer when the reload is
  dereferenced (a `cudaTextureObject_t` kept in a struct on the stack); the
  typed proof still checks that the reload sees that store.
- **Parameters dereferenced by a helper.** A 64-bit kernel parameter spilled
  into a struct on the kernel's stack and dereferenced only by a device helper
  that receives the struct (a texture object read in a member function) is now
  bound as a pointer. Bound as a scalar, the helper read through the host
  address, and COLMAP's PatchMatch cost was the maximum at every pixel.
- **Raw-address refusal narrowed.** A private pointer stored into private
  memory, where the pointer proofs track it, no longer makes every raw integer
  address in the module refuse; it still does when the module also reloads a
  64-bit private value as an integer, or stores a private pointer elsewhere.

## [0.8.0] - 2026-11-08

### Added

- **wide48 double `hypot`.** Typed PTX and NVVM `hypot` under `wide48` call
  VF64's scaled reduced-precision helper instead of evaluating in binary32,
  keeping the full exponent range. It is gated at max(2^-44 relative, one
  ulp) on analytic and MPFR vectors; other `wide48` transcendentals still
  use binary32 (#203).
- **Native builds with several kernel units.** Kernels in more than one
  `.cu` file now link into one native executable (each object used to export
  the same embedded-metallib symbols). Kernels in an anonymous namespace or
  declared `static` build and launch natively, including same-named ones in
  different units. This closes the gap reported in #180.
- **Bitwise division conformance.** `fp64_division_domain` checks `ieee64`
  `/` and `__drcp_rn` against host binary64 over every exponent, overflow
  and subnormal results, reciprocal-table edges, near-halfway quotients and
  special values, on the PTX JIT and native paths. `fp64_division_benchmark`
  times exact division (#201).

### Changed

- **Faster `ieee64` division.** Value-only round-to-nearest division uses
  VF64's certified table reciprocal for normal operands, falling back to
  the restoring divider otherwise: about 1.4x faster on Apple M4 Pro for
  dependent and independent chains, bit-identical to host division (#203).
- **VF64 support ignores user float math flags.** VF64's arithmetic is
  always compiled IEEE-safe without contraction. User float code in an FP64
  kernel gets the requested `--use_fast_math` operation flags and `-fmad`
  contraction (previously VF64's own pragmas silently disabled both), but
  such a module no longer flushes FP32 denormals or uses `fast::` builtin
  overloads under `--use_fast_math`.
- VF64-metal is pinned to `feeb6ae`, upstream main with the wide48 hypot,
  zero-sign and certified division changes. Installations include the VF64
  and Berkeley SoftFloat license notices.

### Fixed

- **`--use_fast_math` changed FP64 results.** Metal's module-wide fast math
  reached VF64, so `fast48`/`wide48` `sqrt` and `wide48` `hypot` returned
  different bits than without the flag, natively and on the PTX JIT
  (`CUMETAL_MSL_MATH_MODE=fast`).
- **`cumetalc --emit=metallib` ignored `--use_fast_math` and `-fmad`.**
- **wide48 comparisons** decode both operands' reduced significands, so a
  loop such as `while (t < target) t += target - t;` terminates (#202).
- **wide48 addition and subtraction** return correctly signed zeros (VF64).
- **Anonymous-namespace kernel names.** Mapping a host stub to its kernel
  misread a namespace component ending in a digit (`_GLOBAL__N_1`), so every
  anonymous-namespace kernel failed to build natively.
- **Parallel test flakiness.** About twenty tests deleted and regenerated a
  shared reference metallib in the source tree while others loaded it, the
  cause of most intermittent failures under `ctest -j`. Each now builds a
  private copy.
- The native corpus passes a fixture's FP64 mode to `cumetalc`, enrolling
  four more FP64 fixtures for native AOT, and `nvcc -c` no longer prints
  `ld` "ignoring unexpected dylib" warnings.

## [0.7.1] - 2026-11-04

### Fixed

- **CUDA event timing measures GPU execution.** `cudaEventElapsedTime`
  subtracted CPU timestamps taken while work was being submitted, so a
  benchmark reported 0.09 ms for ~112 ms of GPU work. Intervals now come from
  the GPU end times of each record's Metal command buffer (#199).
- **Cooperative grid sync could hang.** The typed backend's `grid.sync()`
  leader published its arrival before snapshotting the barrier generation,
  with no fence between the relaxed atomics. If reordered, it could miss the
  release and spin forever (#175; awaiting confirmation on M1 Pro).
- **System atomics compile from source.** Clang 22's 32-bit
  `llvm.nvvm.atomic.*.sys` intrinsics import into the coherent-UMA system
  atomic lowering, and unsigned `atomicMin_system`/`atomicMax_system` keep
  unsigned comparisons instead of Clang's signed intrinsics (#177).
- **`roundf` keeps its edge cases.** Legacy `__nv_roundf` no longer emits
  `llvm.round.f32`, which could fail Metal pipeline creation, and the typed
  path no longer loses negative zero. Both route through one bit-exact
  helper (#178).
- **Valid Metal source** for null-pointer comparisons (#191) and for LLVM
  aggregates with template-like names such as CUB `BlockReduce` (#197).
- **nvcc drop-in for real CMake projects.** The nvcc driver now accepts
  `--fp64=MODE` (#192), `-isystem` (#195), `-Xcompiler=`/`--compiler-options`
  with flags forwarded to linking too (#194), and `--options-file`/`-optf`
  response files (#196). It also reports `SYSTEM_INCLUDES` as `-isystem`, so
  `CUDA::cudart` no longer imports an invalid include path (#193).
- **Installed `cumetal_bench` runs.** Installation no longer rewrites its
  RPATH and invalidates its ad-hoc signature (#190).

### Changed

- PTX import skips the indirect-call prototype scan when no
  `.callprototype` is present, which was slow on long generated names (#200).
- `--fp64` mode names are parsed in one place for `cumetalc`, the nvcc
  driver and `CUMETAL_FP64_MODE`.

## [0.7.0] - 2026-10-28

### Added

- **Tensor cores from raw PTX.** `wmma` (m16n16k16), `mma.sync` (m16n8k16) and
  `ldmatrix` (m8n8 x1/x2/x4, including `.trans`) lower through threadgroup-staged
  `simdgroup_matrix` fragments. Results are checked exactly against a host
  oracle on the GPU.
- **Typed device-side runtime channels.** Device `malloc`/`free`, launch queues
  (`cudaGetParameterBuffer`/`cudaLaunchDevice`), device `cudaMemcpyAsync`
  queue records, and immutable function-table vtables with indirect calls all
  lower through `cumetal-ir`; mutable tables and unprovable targets are refused.
- **CMake/nvcc drop-in.** `cumetalc` gains an nvcc-compatible driver surface
  (`-gencode`, `-Xcompiler`, `--expt-relaxed-constexpr`, rdc detection) and the
  build produces a `cumetal-toolkit` tree consumable as
  `CMAKE_CUDA_COMPILER=cumetalc`, gated by `unit_cumetalc_cmake_toolkit`.
- **cuBLASLt coverage.** FP32/FP16/BF16 map to MPS/MPSGraph in-stream, with
  BIAS/RELU/GELU fused epilogues; INT8 uses an exact integer-accumulate path.
  Epilogues beyond the supported set are refused.
- **External workloads.** CuPy 14.2 with CCCL 3.1 CUB runs on CuMetal, and the
  pinned LAMMPS Kokkos GPU unit tests pass 716 of 716.

### Changed

- **`cumetal-ir` is now the default backend on every entry point**: `cumetalc`
  for `.cu` and `.ptx`, registration JIT, driver-API PTX JIT, and NVRTC. Typed
  refusals in the JIT paths retry once through the legacy path with the refusal
  named in the warning; `--backend=legacy` / `CUMETAL_PTX_BACKEND=legacy`
  remains an explicit opt-in. The legacy lowering is no longer any default.
- **Faster native builds.** The host frontend is a single `-O2 -S -emit-llvm`
  pass with in-memory launch-stub extraction and `@symbol` rewrite; host and
  device frontends run in parallel; the metallib is embedded with
  `.incbin` / Mach-O section instead of a generated C byte array.
- **Runtime fast paths.** `AllocationTable::resolve` and both kernel
  registries use generation-validated thread-local MRU caches; `cudaMemcpy`
  skips the embedded-pointer relocation scan when no relocation can apply;
  native AOT kernels bypass the `.cumetal-abi` filesystem `stat()`.
- **PSO and host-memory paths.** A disk-backed `MTLBinaryArchive` cache keyed
  by `(metallib_hash, macOS_build, gpu_arch)` persists pipeline state across
  processes (`CUMETAL_BINARY_ARCHIVE=0` disables it), and page-aligned
  `cudaHostRegister` wraps host memory with `newBufferWithBytesNoCopy`.
- **PTX proof performance.** Local-memory provenance proofs cache
  target-independent per-block CFG facts across proofs, published only after
  every cache-dependent phase succeeds within budget.

### Compiler optimizations

- **Warp reductions.** `__shfl_xor_sync` butterfly trees and `redux.sync`
  lower to single `simd_sum`/`simd_min`/`simd_max` instructions.
- **Warp-aggregated atomics.** Uniform-address 32-bit atomic add/min/max
  combine in-warp (with exclusive-prefix reconstruction of per-lane old
  values) so one leader lane issues the global atomic.
- **Native 64-bit min/max.** Discarded-result unsigned device min/max use
  Metal's native `atomic_min_explicit`/`atomic_max_explicit` on
  `atomic_ulong`; live-result, signed, and all other 64-bit forms keep the
  lock bank, because this Metal toolchain exposes no other 64-bit atomic form.
- **Private-array scalarization on the PTX path.** Dynamically indexed
  2..16-element private arrays become select-chain scalars threaded through
  block arguments; escapes, byte-form offsets, mixed element types and guarded
  accesses keep memory form.
- **Threadgroup memory.** Four adjacent provably aligned 4-byte accesses
  coalesce to `float4`, and single-stride power-of-two 2D tiles get bank-
  conflict padding (a 32x32 float tile grows 4096 -> 4224 bytes). Layouts the
  analysis cannot prove keep their original form.
- **Register-pressure budgeting.** An IR-level estimator records
  `estimated_register_pressure`, warns above 104 registers, and launch bounds
  emit `[[max_total_threads_per_threadgroup(N)]]`.
- **`txq`/`suq` dimension queries** lower in the typed importer from the
  descriptor ABI (width/height/depth at byte offsets 8/16/24); other query
  kinds remain refused.

### Fixed

- **Driver-JIT typed metallibs crashed `cuLaunchKernel`.** They carried no
  argument-count metadata and no ABI sidecar, so launch scanned `kernelParams`
  for a NULL terminator and walked off the caller's array. The driver JIT now
  writes the `CUMETAL_ABI_V2` sidecar from the parsed PTX ABI.
- **Torn JIT cache entries were served as hits.** The direct-MSL cache now
  records artifact size and an FNV-1a digest in its metadata sidecar, verifies
  both hit paths, removes and recompiles failed entries, and publishes
  `.metal` files atomically.
- **64-bit immediate shifts evaluated in 32 bits in MSL** (`1 >> 32` yielded
  1). Bare i64 literals in shifts are now cast to the operand width.
- Several silent wrong answers found by CuPy, CUB and Kokkos workloads,
  including Philox scalar offsets, scalar-pointer-mode cuBLAS norms, and
  lock-backed wide-access coherence.

## [0.6.0] - 2026-09-23

### Fixed

- **Promoted device globals had no storage on the driver path.** A mutable module `.global`
  promoted to a hidden Metal buffer was bound only through registration, so `cuModuleLoad` +
  `cuLaunchKernel` left it unpopulated: a counter initialized to 5 and bumped by 7 read back 7 on
  every launch. The ABI sidecar now carries `global <name> <size> <align> <init>` records and the
  module owns one allocation per symbol, seeded from the initializer. Promoted globals are also
  threaded through the device helpers that reference them, and registration scans the reachable
  helper closure rather than one entry body.
- **User arguments at buffer indices 26-29 were clobbered by hidden bindings.** Pipeline
  reflection flagged the reserved features on binding index alone, so a kernel with enough of its
  own arguments had them overwritten at dispatch; writes landed in hidden buffers and reads came
  back zero.
- **The direct PTX->MSL emitter compiled everyday idioms into wrong answers.** `x / 3` (lowered
  by clang to `mul.hi.s32` + `shr.u32`) kept the low product and shifted arithmetically; float warp
  shuffles truncated through `uint`. Integer operations now cast operands to their PTX suffix
  type, `.hi`/`.wide` use `mulhi` and widening, and the emitter declines anything it cannot type
  instead of guessing.
- **Unsigned `atomicMax`/`atomicMin` failed to compile** because LLVM's `umax`/`umin` spellings
  reached the Metal backend unchanged.
- **A loop-carried pointer with a null incoming edge deadlocked the PTX type solver.** Null-seeded
  join results now stay provisional until real evidence arrives; a genuine integer/pointer
  conflict is still refused.
- **The generated-AIR path broke on Xcode 27**, whose `air-lld` expects AIR 2.9. The AIR version
  and target triple are now probed from the installed toolchain instead of hardcoded.
- **A non-immediate `lop3` table was replaced by `0xf0` on the legacy LLVM path**, silently
  returning the first input. It is now refused.
- **The typed PTX import stack merge (PRs #49-#167) regressed eight corpus kernels**, each a
  silent refusal or zeroed result: same-width float/integer joins through one `.b32` container,
  `mov.b64 {lo,hi}` on an f64, `0d` literals rewritten as octal, `txq`/`suq` missing from the
  address-use scan (every dimension query read zero), a module-wide `implicit-def` scan leaking
  other entries' registers, `.global` scalars getting no hidden buffer, and repeated block-scope
  register declarations. All fixed; registration now forwards the compiler's refusal reason.
- **Typed PTX vector stores wrote only their first lane.** `st.global.v2.b32 [addr], {%r1, %r2}`
  (Clang's spelling for two adjacent struct fields at `-O2`) stored `%r1` and silently dropped
  `%r2`; vector loads bound only their first destination. Both now expand to one memory operation
  per lane at the right byte displacement. Found by the inline-PTX fixture's result struct, whose
  second field read back as zero on the PTX path.
- **Bare register names were not registers on the PTX paths.** PTX allows `.reg .pred p;` and then
  `p` without a `%`; the parser dropped the directive and every path treated `p` as an unknown
  operand, which crashed the MSL lowering on the `setp` that defined it. The parser now renames such
  registers to `%cm_r_<name>` and records their declared types, and the lowering reports an
  operation with no result instead of dereferencing one.
- **Doubles could not cross a device-call boundary.** The MSL lowering treated the FP64 mode as a
  legality gate on every call, so a user function with a `double` parameter or result was refused
  as an unsupported software FP64 call. A double crosses a call as its 64-bit storage word and only
  builtin math needs a helper; user calls now take the ordinary path, `fabs`/`copysign` on doubles
  are sign-bit operations, and `tests/cuda_projects/fp64_device_calls` checks parameters, returns,
  pointers and a struct of doubles on the direct path.
- **Pointer fields inside aggregates carried one address space for every instance.** A struct such
  as Warp's `array_t` returned by value had its pointer field typed `thread`, so extracting it into
  a `device` pointer failed in Apple's compiler. Aggregate pointer fields are now stored as raw
  64-bit addresses and reinterpreted at each extraction to the space that use resolved to.
- **An `undef` scalar argument reached the MSL as the identifier `undef`.** Clang at `-O0` passes
  an uninitialised variable as `undef`; it is now imported as zero.
- **Inline PTX was rejected unless it matched one of five strings.** The NVVM importer compared
  the `asm` template against `mov %laneid`, `mov %activemask`, three `shfl.sync` forms and a float
  `atom.add`, and refused everything else, which took down every NVIDIA Warp module that touched
  `float16` (`cvt.rn.f16.f32`) or fast division (`div.approx.f32`). Inline PTX is now lowered by
  the PTX instruction importer itself: operands are bound to synthetic registers from the
  constraint string, including immediates, tied `+r` operands and multi-output blocks, and the
  template is parsed and lowered in place, so anything the typed PTX path supports works inside
  `asm`. Control flow inside a template and `${N:mod}` modifiers are refused with a diagnostic.
  `tests/cuda_projects/inline_ptx_idioms` checks half conversions, approximate division, wide and
  high multiplies, an immediate, a tied operand and a block-local predicate against the host on
  both the direct and PTX paths.
- **Generated Metal code ran under fast-math, so `NaN == NaN` was true and `x != x` false.** Apple's
  `metal` compiler defaults to `-ffast-math -ffinite-math-only`, and CuMetal passed no math flags,
  so every NaN guard in a CUDA kernel was folded away. CUDA's contract is IEEE comparisons with NaN
  and infinity preserved and FMA contraction allowed; generated MSL is now compiled that way
  (`-fno-fast-math -ffp-contract=fast`), the runtime JIT's `CUMETAL_MSL_MATH_MODE` defaults to
  `safe`, and `--use_fast_math` (or `CUMETAL_MSL_MATH_MODE=fast`) is the explicit opt-in. The NVVM
  importer also keeps LLVM's ordered/unordered floating predicates apart (`FCMP_ONE` is no longer
  spelled `!=`), and `isnan`/`isinf`/`isfinite`/`signbit` are `__device__` overloads lowered to
  Metal's bit-pattern builtins on all three lowering paths, including the double forms on the
  binary64 storage word. `tests/cuda_projects/nan_semantics` checks all of it against the host.
- **NVRTC's `--device-as-default-execution-space` was dropped.** NVRTC treats every unannotated
  function as device code; CuMetal's shim logged the option and compiled with Clang's host
  default, so a `constexpr` helper, a constructor or a lambda without `__device__` produced
  `reference to __host__ function` and Warp's tile headers could not build. `cumetalc` now honours
  the option (`#pragma clang force_cuda_host_device begin`, force-included after the SDK headers
  that `cuda_runtime.h` pre-includes so their declarations stay host-only), and the shim maps it,
  `--std=`, `--fmad=` and `--use_fast_math` instead of ignoring them. `cumetalc` also accepts
  `-std=`, `-U`, `-O<n>`, `--fmad=`, `--use_fast_math` and `--clang-arg`.
- **Generic-pointer legalization refused well-formed CUDA.** Three shapes produced `cannot legalize
  CUDA generic pointers: unresolved generic pointer address space`, the largest compile-failure class
  in NVIDIA Warp's test suite (about 70 modules): a device helper that nothing calls (Clang emits every
  external-linkage function, and Warp generates an `add(const S&, const S&)` per struct "for adjoints"),
  a host-populated pointer field such as `array_t::data` read through a private by-value copy of the
  descriptor, and a helper returning one of its reference arguments (`T& operator+=`) called with both
  a local and a device object. The legalizer now prunes functions no kernel reaches, defaults a pointer
  component with no in-module producer to device memory (the only thing such a pointer can be on Metal
  besides null or dead), and types each call result from the operand the caller passed while every
  address-space clone of the helper returns its own space. A return that merges non-argument sources of
  different spaces is still refused, now with a precise message. `CUMETAL_DEBUG_ADDRESS_SPACES=1`
  reports every defaulted value.
- **Function-local constant tables were referenced but never declared.** The NVVM importer only
  embedded initialised read-only globals that Clang placed in address space 4 (`static const` in
  device code). Function-local `const T tbl[] = {...}`, brace-initialised aggregate temporaries and
  string literals live in address space 0 under Clang's `__const.<fn>.<var>`, `constinit` and `.str`
  names, so the MSL used them without a declaration and Apple's compiler failed on a temporary file
  with `use of undeclared identifier`. Every referenced initialised read-only global is now embedded as
  a `constant` byte array regardless of its address space or name, with its alignment, and an
  undefined `extern __device__` symbol is reported by the importer naming the CUDA symbol.
- **Apple's optimizer dropped reads of word-copied private aggregates.** Generated MSL reads and writes
  memory through reinterpreted pointers by design, because it translates LLVM's untyped loads, stores
  and byte-wise copies; under type-based aliasing a brace-initialised struct array copied word-wise
  into a private array came back as garbage at the default optimisation level. Every reinterpreting
  cast now goes through a `may_alias` spelling of its type, which holds under both the offline
  compiler and `newLibraryWithSource`, and the offline compiles also pass `-fno-strict-aliasing`.
- **`mul.wide` produced a 32-bit product.** The typed PTX importer typed `mul.wide.s32 %rd, %r, 4`,
  the byte offset of every indexed access, at the operand width, so the offset was a 32-bit multiply
  added to a pointer. Besides truncating real offsets, that shape trips an Apple compiler miscompile
  of 32-bit pointer displacements derived from a magic-number division: `table[i % 6]` read zero for
  every `i >= 6` while `i % 5` worked. The product is now 64-bit with sign- or zero-extended operands,
  and a signed `mul.hi` reinterprets its operands as signed before widening instead of zero-extending
  them.
- **Async copies staged from pageable memory could dangle.** Follow-up to the pageable-memory fix: the
  2D and 3D staging buffers were not captured by the deferred copy and were freed before it ran.
- **Asynchronous copies into pageable host memory corrupted the heap.** `cudaMemcpyAsync`,
  `cudaMemcpy{2D,3D}Async`, `cudaMemcpyFromSymbolAsync`, `cudaMemset{,2D,3D}Async` and the driver's
  `cuMemcpy2DAsync` deferred every copy to the stream's host-op queue, so a device-to-host copy into
  a stack variable or a temporary `std::vector` landed after the caller had freed the memory.
  `cudaMemcpyToSymbolAsync` likewise read its pageable source later. CUDA's contract is that a copy
  whose host end is pageable is synchronous with respect to the host -- host-to-device returns once
  the source is staged, device-to-host and host-to-host return once the destination is written -- and
  only pinned memory is copied truly asynchronously. The runtime now follows that contract: pageable
  sources are staged at the call, pageable destinations are written before the call returns (still in
  stream order), and pinned and device ends keep the asynchronous path. NVIDIA Warp's test suite
  had been taking the interpreter down with a malloc heap-corruption trap in 21 of 87 modules;
  Guard Malloc pinned the write to the deferred `cudaMemcpyAsync` lambda on a dispatch worker
  thread. `functional_runtime_pageable_memcpy` parks a slow host function on the stream first, so
  a copy that was merely queued cannot pass, and `functional_runtime_memcpy2d` now asserts the
  contract instead of the old deferred behaviour.
- **A by-value aggregate kernel parameter could not be launched.** Clang lowers one to
  `ptr byval(%T)`, and the NVVM importer classified it as a pointer: the ABI sidecar said
  `arg buffer 8`, and `cuLaunchKernel` tried to resolve the first eight bytes of the caller's own
  struct as a device address. Depending on those bytes the launch either returned
  `CUDA_ERROR_INVALID_VALUE` or, through the NULL-terminator fallback, bound garbage and ran a
  kernel that did nothing. The importer now takes the `byval` type's alloc size, so the parameter
  binds as bytes. This blocked every NVIDIA Warp kernel, all of which take a by-value
  `launch_bounds_t` first. `functional_byval_aggregate_launch` covers a launch end to end; the
  existing `byval_aggregate_memcpy` fixture only ever checked that such a kernel compiles.
- **The kernel ABI sidecar was lost between NVRTC and module load.** `cumetalc` writes it beside
  the metallib and the NVRTC shim deleted its workspace, so a caller that compiled in memory and
  loaded the bytes got no ABI metadata and `cuLaunchKernel` fell back to scanning `kernelParams`
  for a NULL terminator CUDA does not guarantee. `nvrtcGetCUBIN` now returns a CuMetal module
  image (`CUMTLMD1` magic, two lengths, the metallib, the sidecar) so the metadata survives any
  round trip that handles only bytes -- Warp's kernel cache, a later process --
  and `cuModuleLoadData` recognises the image and stages both parts.
- **The ABI sidecar described only the first kernel in a metallib.** NVIDIA Warp emits a forward
  and a backward kernel for every `@wp.kernel`, so every launch but the first was guessing its
  argument count. The sidecar is now `CUMETAL_ABI_V2`: one `kernel` block per entry, and the
  driver, runtime, and shared-memory readers seek the block they want by name.
- **NVRTC did not predefine `__CUDACC_RTC__`.** Real NVRTC does, and sources branch on it to skip
  includes that only a full toolkit has. CuMetal's device line force-includes `cuda_runtime.h`, so
  the declarations those branches expect are in fact present; the macro is now seeded ahead of the
  caller's options, and an explicit `--undefine-macro` still cancels it.

### Added

- **AMReX's CUDA backend runs on the Apple GPU unmodified.** The HeatEquation tutorial matches a CPU
  build to 5.5e-09 relative after 200 steps. Getting there fixed `std::`-qualified device math and
  compiled device code with `-fno-strict-aliasing`, as nvcc does, because Clang's TBAA was deleting
  AMReX's punned warp reductions.
- **PhysX PBD cloth, inflatable and frog scenes** run headless through CuMetal, gated on scene
  invariants and on evidence that the named kernels dispatched to the GPU.
- **The reachable libdevice math surface lowers** on the typed MSL and registration-JIT paths,
  including exact directed-rounding interval intrinsics through the vf64 ALU and a support module
  for helpers MSL lacks (`erfinv`, `tgamma`, `normcdfinv`, ...).
- `cuFuncLoad` and `cuFuncIsLoaded`, so a caller can separate compilation failure from launch
  failure (#126).
- Stage tracing for Metal legalization, MSL emission, library, function and pipeline creation
  (#128), alongside the PTX importer's phase timings.
- The typed PTX importer handles `brev.b32/b64` and `lop3.b32` with an immediate table.
- A pinned Apple Silicon Nix development shell (#92).
- `ctest -LE slow` is the inner-loop tier: external-project and whole-corpus replays are labelled
  `slow`.
- `cudaTypedefs.h` now also spells each driver entry point unversioned
  (`PFN_cuGetProcAddress`), as NVIDIA's header does for the ABI the toolkit targets.
- `cudaErrorCallRequiresNewerDriver`, and the `CUDA_ARRAY3D_*` and `CU_TRSF_*` flag names, for
  hosts that resolve driver entry points themselves. The texture entry points still report
  `CUDA_ERROR_NOT_SUPPORTED`; these are spellings, not behaviour.
- `scripts/build_warp_cumetal.sh --build` runs Warp's `build_lib.py` to a linked
  `libwarp.dylib`: it picks a Python interpreter, passes `--cuda-path` (not `--cuda_path`) and
  `--no-use-libmathdx`, and the toolkit shim now carries a `libcumetal.dylib` name so `-lcuda`
  plus an rpath resolves the `@rpath`-relative install name.

### Changed

- **Generated Metal source is much smaller for bit-heavy kernels**, which is what Apple's compiler
  time tracks (#115, #124, #133). Sign-free immediate `prmt.b32` is a byte swizzle (-80% source on
  #124's selector mix); constant-count `shf.wrap` and constant `bfi` fold to a few shifts and masks;
  64-bit `mul.hi`, `clz` and `popc` use Metal's 64-bit builtins. Per-instruction source for those
  forms drops 3-5x.
- `cudaMemcpy`'s embedded-pointer scan filters words against one snapshot of the allocation
  intervals and fixes pointers up in place; cuda-samples `simpleStreams` went from 55 s to about
  5 s in Debug.
- `docs/known-gaps.md` lists refusals and semantic differences only; the PTX proof-contract detail
  moved to `docs/ptx-proof-contracts.md`.

## [0.5.0] - 2026-09-05

### Fixed

- **A float `selp` returned its operand's bit pattern as a number.** PTX keeps float temporaries in
  `.b32` registers, so `selp.f32` reads two integer-typed operands and produces a float one. The
  typed CuMetal IR importer assigned them straight across, and Metal read that as a numeric
  conversion: selecting between the bits of `1.0f` and `4.0f` produced `1082130432.0`. Every other
  arithmetic form already routes its operands through the bit container that turns a same-width
  float/integer mismatch into a bitcast; `selp` now does too. Found by a `cub::BlockReduce` max over
  `vec3` -- a comparison-selected float only escapes a kernel through a device call, so nothing in
  the corpus reached it. Third instance of the `.b32` register-typing class, after the 0.2.1 bug and
  the float atomics.
- **A scalar float device-call return was converted rather than reinterpreted.** The value reaching
  `st.param` carries its producing instruction's type, which for a float in a `.b32` register is not
  the declared return type; the aggregate return path reinterpreted each field but the scalar path
  did not. It stayed invisible because the float-to-integer and integer-to-float conversions
  cancelled for the values that happened to be tested, and became visible the moment the `selp` fix
  above stopped feeding it a value that round-tripped. `functional_cuda_projects_aggregate_device_calls`
  covers both, and fails on the aggregate case without the `selp` fix.
- **A float `atomicAdd` on `__shared__` memory silently did nothing on the PTX path.** CuMetal's
  CUDA overlay spells `atomicAdd(float*, float)` as inline `atom.global.add.f32` so the lowering
  selects Metal's native float atomic. The PTX-to-LLVM path already resolved the pointer's real
  state space from `cvta.shared`, but then emitted `atomicrmw fadd float addrspace(3)*`, and Metal
  has no threadgroup float atomic in any language version. `xcrun metallib` accepted the
  instruction and produced a kernel whose add never landed, so a `__shared__` accumulator kept its
  initial value with no diagnostic anywhere -- the registration/JIT path returned 0 for a
  256-thread block reduction. Threadgroup float adds now expand to the same compare-and-swap loop
  MSL spells by hand, over `air.atomic.local.cmpxchg.weak.i32`; other threadgroup float operations
  are refused explicitly rather than miscompiled. Device float atomics still use the native
  instruction. This shipped with the float-atomic lowering while runtime tests could not execute,
  so it landed unverified; `functional_cuda_projects_float_atomics` now covers it.
- **Float atomics on the typed CuMetal IR backend computed garbage.** PTX keeps float temporaries in
  `.b32` registers, so an atomic's payload arrives typed as an integer holding the value's bit
  pattern. The Metal atomic lowering converted it numerically instead of reinterpreting it:
  `atomicAdd(p, 1.0f)` emitted `float(1065353216)`, and the CAS loop clang expands a system-scope
  float add into passed a `float` into a `uint` parameter, so an accumulator ended at 2.8e-45 --
  the float whose bits are 2. Payload and result now bitcast between the storage word and the
  float. This is the same class of defect as the 0.2.1 `.b32` register typing bug, at the atomic
  sites that audit did not reach. `conformance_cuda_projects_typed_ptx_corpus` now passes 28/28.
- **Constant-size aggregate copies between two host-populated device-buffer descriptors failed to
  lower on the source-first path.** `struct A { float4* data; int n; }` passed by value and copied
  element-wise emits `llvm.memcpy` between pointers derived from two byval parameters; the offset
  pointers created while expanding that memcpy were not marked generic, so the address-space
  legalizer rejected them with `host-populated pointer field reaches a conflicting concrete address
  space`. Generic status now propagates to those synthetic pointers. This was the blocker for nearly
  every generated NVIDIA Warp kernel; see `docs/warp-feasibility.md`.
- **`atomicAdd(float*, float)` did not compile on the source-first path.** The CUDA overlay spells
  it as inline `atom.global.add.f32` so the PTX path selects Metal's native float atomic, and the
  `cumetal-ir` backend rejected its own asm; `__fAtomicAdd` (`atomicrmw fadd`) then failed in Metal
  atomic lowering, which accepted only integer payloads. Both spellings, and PTX `atom.add.f32`, now
  lower to `atomic_fetch_add_explicit` on `device atomic_float`; threadgroup float add/sub use a
  bit-pattern compare-and-swap helper because Metal has no threadgroup float atomics. Float min/max
  and CAS remain explicit diagnostics. Every Warp adjoint kernel depends on this.
- **`cuMemcpy3DAsync` silently copied nothing.** Its host-func callback re-entered `cuMemcpy3D` on
  the stream worker thread, which holds no current CUDA context, so the copy failed the context
  check and the error was discarded. Copy operands are now resolved when the copy is enqueued.

### Changed

- `unit_cumetalc_shared_ir` generates the `nvcc` shim it needs instead of assuming a build tree
  already has one. The shim is written on demand by `scripts/build_llama_cpp_cumetal.sh
  --toolkit-only`, never by the build, so the test passed in whichever tree had previously asked for
  one and failed in every other -- including a fresh Release configure. Same class as the PhysX
  harnesses that hardcoded `build/`.
- A `__device__` function passed by value as a callback is now recorded as a known compiler gap.
  It decays to a function pointer, so `cumetalc`'s native-AOT path rejects it with `indirect device
  calls are unsupported` unless something devirtualizes it first -- and `cumetalc` exposes no
  optimization level, so `--cuda-inline-threshold` maps to a `-fgpu-inline-threshold` that Clang
  discards. NVIDIA Warp's `bvh.cu` uses exactly this spelling for its `cub::BlockReduce` operator
  and builds only because it goes through the `nvcc` shim.
- The PhysX GRB conformance harnesses and their build scripts honour `CUMETAL_BUILD_DIR`, and ctest
  passes the tree that configured it. They hardcoded `build/`, so running the suite from any other
  build directory failed with `build is not a directory` rather than testing anything. They now also
  skip, rather than error, when CuMetal has not been built -- matching how every other prerequisite
  in those scripts is handled.
- The cuda-samples sweep-status check verifies the README headline only when the README states one.
  The README dropped its per-corpus figures when it was simplified, which left the check demanding a
  number the document no longer carried; the authoritative counts in
  `docs/known-gaps/verification.md` and `docs/verified-results.md` are still enforced
  unconditionally.

### Added

- **All 11 of NVIDIA Warp's `libwarp` CUDA sources now compile through CuMetal**, up from six. The
  CUB shim spelled its device-wide headers `.h` while CUB spells them `.cuh`, which is what callers
  include, so `cub/device/device_reduce.cuh` and `cub/device/device_run_length_encode.cuh`
  forwarders were added. `cub::DoubleBuffer` (`cub/util_type.h`) and the `DoubleBuffer` overloads of
  `DeviceRadixSort::Sort{Keys,Pairs}` were missing, as was `DeviceSegmentedRadixSort` entirely; both
  sort in place, so the selector handed back is the one passed in, which is correct for any caller
  that reads `Current()`. The radix sorts are now stable, as CUB's are -- Warp's sparse path
  run-length encodes sorted keys, so the order of equal keys decides which blocks pair up, and
  `std::sort` does not preserve it.
- **`cub::BlockReduce` works in device code.** Its methods were `__host__`, so a kernel calling
  `Reduce` got `call to __host__ function from __global__ function`, and its `TempStorage` was a
  `T` array, which a `__shared__` variable may not be once `T` has a user-provided default
  constructor -- `wp::vec3` in Warp's `bvh.cu` has one. It is now a cooperative tree reduction over
  threadgroup memory, with the sequential host fallback kept behind `__CUDA_ARCH__`, over
  uninitialized storage reached through `data()`. `functional_cuda_projects_cub_block_reduce` runs
  the partial-tile and full-tile forms on the GPU over a type with a non-trivial default
  constructor; `functional_cub_extended` covers `DoubleBuffer`, segmented sort and sort stability.
  The new fixture joins both exact corpora, so the in-tree numerical corpus is 28/28 and the
  production-metallib matrix 31/31.
- **`scripts/build_warp_cumetal.sh`**, which clones NVIDIA Warp at `v1.12.0`, applies the two
  upstream changes in `scripts/warp-patches/`, generates the CuMetal CUDA toolkit shim, and
  compiles each of `libwarp`'s 11 `.cu` files through it, reporting per file and failing if any of
  them regresses. The changes -- `crt.h` guarded on `WP_CUMETAL`, an
  `__APPLE__` driver `dlopen` branch, `--cuda-path` honoured on Darwin, a CuMetal branch in
  `build_dll.py`, and the `<new>` that `volume_builder.cu`'s placement `new` needs -- belong in
  NVIDIA's repository, so they are carried here as patches against a pinned clone rather than as a
  fork. Previously the only way to reproduce Warp results was a hand-patched local checkout.
- **`cuGetProcAddress`**, resolving against the library's own exported `cu*` symbols, plus
  `cuMemcpy2D`, `cuMemcpy2DAsync`, `cuMemcpyBatchAsync`, `cuEventRecordWithFlags` and
  `cuStreamGetCtx`. These are the driver entry points NVIDIA Warp resolves dynamically; with them
  every Warp entry point outside the OpenGL, IPC, graph-capture and CUDA-array groups is
  reachable. `functional_driver_proc_address` covers the lookup and each new entry point.
- NVIDIA Warp Phase 0 feasibility audit (`docs/warp-feasibility.md`).
- **`cudaTypedefs.h`**, generated from `cuda.h` by `scripts/generate_cuda_typedefs.py`, with the
  versioned `PFN_cu*` function-pointer typedefs hosts that load the driver dynamically declare.
  With it come the graph, stream-capture, IPC and graphics-interop types those signatures need
  (declared for compatibility; the entry points are not implemented), `CUDA_RESOURCE_VIEW_DESC`,
  the `CUfunction_attribute` spelling, and `cudaCpuDeviceId`.
- **`tex1D`**, and linear texture filtering for `float2`/`float4` fetches; the software filter
  previously only instantiated for scalar texel types.
- The `nvcc` shim accepts `-gencode=…` and the `-t`/`--threads` parallel-compilation flags.
- **The driver and runtime API surface NVIDIA Warp's `warp.cu` needs**: the
  `CU_DEVICE_ATTRIBUTE_PCI_*` identity triple, `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` and
  `MEMORY_POOLS_SUPPORTED` attributes; `CU_EVENT_RECORD_*` / `CU_EVENT_WAIT_*`,
  `CU_STREAM_ADD/SET_CAPTURE_DEPENDENCIES`, `CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS` and
  `CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE`; `cudaStreamAdd/SetCaptureDependencies`;
  `cudaMemPoolGetAccess` / `cudaMemPoolSetAccess`; `cudaGraphUpload`; `cudaGraphDebugDotPrint`,
  which writes a real Graphviz file; and graph user objects (`cudaUserObjectCreate`,
  `cudaUserObjectRetain`, `cudaUserObjectRelease`, `cudaGraphRetainUserObject`,
  `cudaGraphReleaseUserObject`), whose reference counting ties a host resource's destructor to a
  graph's lifetime. Apple Silicon has no PCI enumeration, so the identity triple reports zeros
  rather than failing; the pool-access calls describe the single device, which always has
  read-write access to its own pool. With these, `warp.cu` compiles against CuMetal; the CUB work
  above closed the rest.
- **An NVRTC and nvPTXCompiler surface** (`nvrtc.h`, `nvPTXCompiler.h`), exported from
  `libcumetal.dylib` and aliased as `libnvrtc.dylib`. `nvrtcCompileProgram` writes the program and
  any in-memory headers to a temporary directory and runs `cumetalc … --emit metallib`;
  `nvrtcGetCUBIN` returns those bytes, which `cuModuleLoadDataEx` already accepts by their `MTLB`
  magic, so a caller written against NVRTC never learns it is driving a Metal toolchain. NVRTC
  options that describe PTX/SASS code generation are recognised and dropped with a note in the
  program log; include paths, macros and the target architecture map onto `cumetalc` flags.
  `nvrtcGetPTX` fails and `compute_XX` architectures are rejected at compile time, because
  `cumetalc` lowers CUDA source to AIR and never to PTX; `nvPTXCompiler` passes PTX through, since
  the module loader compiles it. This is the surface NVIDIA Warp's `warp.cu` compiles its runtime
  kernels through.

## [0.2.1] - 2026-08-26

### Fixed

- **Float temporaries held in `.b32` registers were typed as unsigned integers, producing silently
  wrong results.** Optimized clang PTX keeps floating-point values in `.b32 %rN` registers, and the
  PTX->MSL emitter typed `neg`, `fma`, `mad`, `abs`, `min`, `max`, `not`, `rcp`, `selp`, `mov`, and
  the unary math intrinsics from the *register spelling* rather than the instruction suffix. A
  kernel computing `c * (out[i] - a * p[i]) + b * q[i]` therefore emitted `uint vr11 = -a;`, which
  truncated every intermediate and clamped negatives to zero -- a wrong answer with no diagnostic.
  The instruction suffix is now authoritative at all of those sites, as it already was for the
  binary operators. This is the same flaw as the 0.1.x `cvt` rounding-mode bug, in the handlers
  that audit had flagged but not reached.

### Added

- **A tiny diffusion-model demo** (`demos/diffusion`). A 312,769-parameter DDPM is trained on MNIST
  in PyTorch, then sampled entirely by hand-written CUDA kernels through CuMetal: 1000 denoising
  steps, 16 images in ~13 s on an M4 Pro. `run.sh --check` gates a forward pass against PyTorch's
  own output at `max |cumetal - pytorch| < 2e-3` (measured 5.2e-06). The demo is what surfaced the
  `.b32` typing bug above.

## [0.2.0] - 2026-08-26

### Added

- **Three runnable demos.** The Apollo demo is the front door; a 3D Gaussian Splatting demo runs
  industry CUDA on Apple GPUs; a 3D SPH dam break demo covers heavy simulation plus rendering.
- **`%lanemask_eq/le/lt/ge/gt` lower to real values,** derived from the simdgroup lane index.
- **Host `malloc`/`free`/`exit` are exposed via `cuda_runtime.h`.**
- **Layered CI groundwork and LLVM compatibility.**

### Fixed

- **`__activemask()` returned zero.** Clang lowers its inline asm to `mov.u32 %r, %activemask`
  rather than the standalone `activemask.b32` opcode, so it arrived as a special-register read and
  fell through to the generic path, which minted an uninitialised register slot. Any PTX special
  register CuMetal does not lower now refuses to lower instead of reading zero.
- **One `.callprototype` declaration made every entry in its module unlowerable,** including
  entries that never make an indirect call. The label is not followed directly by `:`, so the
  parser read it as an opcode.
- **Kernels lowered through the NVVM path shipped without a `.cumetal-abi` sidecar.**
  `cuLaunchKernel` then guessed the argument count by scanning `kernelParams` for a NULL
  terminator that CUDA does not guarantee, reading past the end of the caller's array. The sidecar
  is now derived from the imported IR's kernel ABI, and a launch that still has to fall back to the
  scan warns.
- **A double kernel launch on the source path under FP64 emulation.**
- **The PhysX GRB conformance build no longer configures against PhysX 5.6.1.** Four CMake
  variables were missing, including one that left the snippets directory never linking `PhysXGpu`.

### Changed

- **`cudaResourceType` is declared at namespace scope** with its four constants, matching the CUDA
  Toolkit, so stock sources compile without qualifying every use.
- **The legacy `__pipeline_*` helpers are callable from device code.** They are device primitives
  in CUDA; declaring them host-only made any device use a compile error. The copy stays
  synchronous, which trivially satisfies a later wait.
- **`assert` in `.cu` files no longer expands to nothing.** A `__device__` overload replaces the
  blanket macro no-op, so host-side assertions keep working and only device-side ones are dropped,
  which Metal cannot report anyway.
- **`cudaCreateTextureObject` warns once** when a linear or pitch2D resource is built while
  `CUMETAL_USE_METAL_DEVICE_ADDRESSES` is off. Device code dereferencing the resource pointer reads
  zeros with no error in that mode.

## [0.1.3] - 2026-07-30

### Removed

- **The installed `vectorAdd.cu` copy and its `cumetal doctor` suggestion have been removed.**
  Doctor now reports installation health only and ends at `No issues found!`.

## [0.1.2] - 2026-07-30

### Fixed

- **`cumetalc` no longer prints spurious `+ptxNN` target-feature warnings.** PTX version features
  are now scoped to Clang's CUDA device compilation instead of leaking into the Apple arm64 host
  compilation.

## [0.1.1] - 2026-07-30

### Changed

- **`cumetal doctor` now has a Flutter-style, color-aware summary.** Required components use
  green checks, failures use red crosses, the optional binary shim is clearly informational,
  redirected output stays free of ANSI escapes, and `NO_COLOR` is respected.
- **The doctor example is now real.** `vectorAdd.cu` is installed under CuMetal's shared examples
  directory, and doctor prints a copy-paste compile command using its resolved absolute path.
  The installed-prefix gate compiles that exact installed file.

## [0.1.0] - 2026-07-30

CuMetal compiles CUDA source to Metal and runs it on Apple Silicon GPUs, with a CUDA-compatible
runtime backed by Metal and Apple's acceleration frameworks. Read [What works](#what-works)
below before depending on it: CuMetal supports a documented subset of CUDA, not arbitrary CUDA
programs.

### Added

- **Homebrew tap packaging and an installed `cumetal` front door.** The
  `Lulzx/homebrew-tap` formula builds the source-first Release configuration with Homebrew LLVM
  and verifies it by compiling and running a CUDA kernel. `cumetal doctor` checks the complete
  local toolchain; `cumetal run` scopes runtime lookup to one child process without requiring
  global `DYLD_*` exports.
- **An installed-prefix end-to-end gate.** A fresh manifest-backed install must locate all of its
  headers, libraries, and Clang shims, pass `cumetal doctor`, compile the unmodified `vectorAdd`
  source, and execute it on the Apple GPU without caller environment setup.
- **`cumetalc foo.cu -o foo` builds a runnable executable.** An ordinary CUDA file — host code,
  `__global__` kernels, `<<<>>>` launches — compiles and runs with no host/device split and no
  `.metallib` path at runtime. Clang compiles the whole translation unit; device code travels as
  PTX inside a fatbinary and is lowered to a `.metallib` on first launch. Works from an install
  prefix as well as the build tree (`CUMETAL_ROOT` overrides discovery).
  `--link` / `--no-link` force the behavior; `--emit exe` is equivalent to `--link`.
- **`--save-temps`** keeps the intermediate object file from a link.
- **`cumetalc --version`**, plus `cumetalGetVersion()` / `cumetalGetVersionString()` in the
  runtime and `CUMETAL_VERSION*` macros in `cumetal_native.h`, so a version mismatch between
  headers and a loaded dylib is detectable.
- **`scripts/ci_report.sh`** reports passed/skipped/failed separately and names every skipped
  test, so a run cannot read as full coverage when part of the suite never executed.
- **`CUMETAL_ENABLE_CUDA_REGISTRATION`** build option (default `ON` in every build type),
  controlling the host CUDA registration ABI independently of the binary shim.
- **`samples/nativeLaunch`** documents the native `cumetalKernel_t` launch API, which
  `samples/vectorAdd` no longer needs to demonstrate.
- **`CONTRIBUTING.md`**, **`docs/cla.md`**, and **`SECURITY.md`** — the clean-room contribution
  certification that `docs/legal-notice.md` referred to now exists, signed via `git commit -s`.
- **`ptx_sweep_numeric`** (spec §10.2): executes each PTX opcode on the GPU and compares
  bit-for-bit against a hand-derived ISA oracle, classifying SUPPORTED / WRONG / UNSUPPORTED.
  Covers integer and float arithmetic, shifts, bit ops, and every `cvt` rounding mode.
- **AIR ABI toolchain provenance** (spec §10.5): every AIR ABI test prints the macOS build, Xcode
  version, selected `TOOLCHAINS`, chip, and metal compiler version, so a result is attributable
  to the toolchain that produced it.

### Changed

- **The installer no longer edits shell startup files by default.** `--shell-config` is an
  explicit opt-in, and even that only adds the installation's `bin` directory to `PATH`. Installs
  now retain CMake's exact manifest so uninstall covers every tool, header, library, and shim.
- **Name-selected llm.c/GGML workload bodies are opt-in.** Generic PTX lowering still runs first;
  if it declines, the specialized table is consulted only with
  `CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=1`. The strict llm.c, llama.cpp, and GGML conformance
  launchers opt in explicitly; arbitrary CUDA projects cannot acquire a body from a colliding
  entry name.
- **The manifest-complete CUDA-project sweep uses a fresh JIT cache per fixture** and now enrolls
  the libdevice and ray-tracer strict projects. This prevents a prior compiler build from
  concealing a lowering regression and raises the clean local sweep from 9 to 11 projects.
- **`CUMETAL_ENABLE_BINARY_SHIM` now controls only the `libcuda.dylib` alias.** It previously
  also gated the host registration ABI (`__cudaRegister*`), which Clang emits when compiling
  *your own* `.cu` source. Because the flag defaults off in Release, the source-recompilation
  path was stubbed out and untested in the configuration users install.
- **The `cumetalc` backend default follows the input** rather than being one global setting.
  A direct `.cu` defaults to `--backend=cumetal-ir`; `--cuda-device` and PTX inputs default to
  `--backend=legacy`. Measured over the 19-file in-tree `.cu` corpus, direct `.cu` is legacy
  0/19 vs cumetal-ir 10/19, and `--cuda-device` is legacy 17/19 vs cumetal-ir 6/19 — the
  backends are complementary, not ranked. `--backend` overrides.
- `samples/vectorAdd` is a single self-contained `.cu` built with `cumetalc -o`.

### Fixed

- **`cumetalc` now quotes the complete temporary `PATH` assignment.** A normal desktop `PATH`
  containing a directory with spaces previously prevented Clang from starting, breaking the
  supposedly simple compile command before source compilation began.
- **The JIT cache key now identifies the compiler build that produced each entry.** It was
  (hand-maintained schema string + policy + PTX + kernel name), which describes nothing about how
  a given build lowers PTX — so changing an MSL template, an instruction handler, or a
  legalization rule produced the same key and the runtime silently reused a metallib compiled by
  the previous build. A cache populated across several builds held kernels from different
  compiler versions at once, and it crossed build trees. The key now includes the libcumetal
  Mach-O `LC_UUID`, which the linker regenerates whenever the binary changes.
- **Fixed a race in the specialized `fused_classifier_kernel3` MSL template.** Thread 0 read
  `row_logits[target]` to compute the loss while every thread overwrote `row_logits[]` with
  gradients immediately below, without a barrier. Together with the cache defect above this made
  the llm.c parity gate fail 2-4 runs in 15; measured 0/75 after both fixes.
- **Removed four name-matched body templates that silently miscompiled real kernels.**
  `lower_to_llvm.cpp` replaced a kernel's actual PTX body with a canned implementation whenever
  the entry name contained `vector_add`, `matrix_mul`, `neg`, or `reduce_sum` and the parameters
  had roughly the right shape — before generic lowering was attempted, and bypassing
  `--ptx-strict`. A kernel named `neg_but_actually_triples` computing `x*3` was emitted as
  `fneg`; `neg.s32` returned a float sign-bit flip. The unit and AIR ABI fixtures covering these
  paths had stub bodies but asserted computed ones, so they verified the templates rather than
  the compiler. Found by the new numerical PTX sweep on its first run.
- **The name-matched MSL specialization table no longer pre-empts real translation.**
  `lower_to_metal.cpp` consulted its hardcoded llm.c/GGML name table *before* attempting generic
  PTX→MSL translation, so a kernel whose name merely contained e.g. `gelu_forward_kernel` had its
  real body replaced by a canned one. Same defect as the LLVM-path templates; generic translation
  now wins wherever it succeeds, and the table only covers what it cannot lower. The table is
  additionally disabled unless the caller explicitly opts into workload compatibility.
- **`cumetal_bench` gates on the fastest iteration instead of the mean.** These kernels run in
  ~0.2 ms and are dispatch-jitter dominated (per-iteration spread reaches ~50% when lightly
  loaded), so the
  mean flaked the 2× ceiling under load and the median still reached 2.73× under CPU saturation.
  The fastest iteration estimates the uncontended cost and holds under 8-way saturation. This
  also retired a fictitious published figure — CuMetal was never 26% faster than hand-written
  Metal at `vector_add`; that was outliers inflating the native baseline.
- **Unlowerable kernels are refused rather than emitted empty.** Tolerant mode previously fell
  through to a bare `ret void`, producing a kernel that launched and wrote nothing while the
  caller read back stale buffer contents with no diagnostic.
- **PTX `cvt` rounding modes were ignored on both lowering paths**, silently producing wrong
  answers. In the MSL path the result was typed from the register *name*, so `cvt.rni.f32.f32`
  (clang's `rintf`) emitted an integer truncation — `rintf(2.7)` gave 2 and `rintf(-1.5)` gave 0.
  In the LLVM path the same instruction became an identity copy.
- **libdevice math was a hand-written `if` chain**, so any unlisted function aborted the whole
  kernel. Now table-driven; the surface went from 18/41 to 42/42, verified by executing each
  function against host libm rather than string-matching emitted IR.
- **PTX `.local` stack depots were hardcoded to 256 bytes**, ignoring the declared size. Frames
  larger than that were truncated and out-of-range slots read 0 instead of faulting, so
  `sgemm_2d` silently computed all zeros.
- **PTX→MSL pointer bases were resolved flow-insensitively**, so a register reused for a second
  pointer base retargeted every earlier use to the last base.
- **Four test harnesses reported on stale artifacts.** `run_samples_vector_add`,
  `run_cumetalc_cu_runtime_vector_add`, `run_runtime_vector_add`, and `run_runtime_axpy` each
  checked for a pre-existing binary or metallib *before* checking toolchain availability, so
  once any build produced one they stopped rebuilding and would have stayed green through a
  total compiler regression.
- **`run_standalone_cu.sh` no longer downgrades a wrong answer to a skip.** A kernel that runs
  and computes incorrect results is a failure; only genuinely unavailable lowering skips.
- **llama.cpp coherence.** Registered launches synchronize before returning by default.

### Security

- Approximate and passthru kernel lowerings are **refused by default** rather than silently
  returning wrong results. Opt in with `CUMETAL_ENABLE_APPROX_KERNELS=1`.
- One-time `CUMETAL WARNING` diagnostics for grid-wide cooperative launch (a no-op on Metal) and
  FP64 Dekker emulation (~44-bit mantissa).

### What works

Verified on Apple M4 Pro, macOS 26.6, Xcode 26.6:

- 213 tests pass in Debug with the binary shim on; 210 in Release with it off. No skips, no
  failures. A clean-rebuild Apple M4 Pro re-measurement on 2026-07-27 reports vector_add
  1.063×, saxpy 1.036×, and reduce_f32 1.008× against hand-written Metal, well inside
  the 2× ceiling.
- **llm.c** GPT-2 FP32 training reaches numerical parity with the PyTorch reference.
- **llama.cpp** greedy-decodes coherently on SmolLM2-135M-Instruct-Q4_K_M at ~279 tok/s with
  full offload. This is one model on a covered kernel subset, not general GGML support.
- **PhysX 5.6** reduced GRB runs selected sphere/plane, box/plane, box/box, convex/convex, and
  sphere/triangle-mesh contacts against CPU reference. Selected shape paths, not general PhysX.
- Library shims: cuBLAS, cuBLASLt, cuDNN, cuRAND, cuFFT, cuSPARSE, cuSOLVER, NVML, NCCL, thrust,
  CUB, NVTX.

### Known limitations

Dynamic parallelism, graphics interop, multi-GPU, and device-side texture sampling are
unsupported by design. Grid-wide cooperative sync is a no-op. FP64 runs emulated at ~44-bit
precision. Broad GGML kernel coverage, general PhysX shapes, and arbitrary CUDA C++ are not
claimed. See [docs/known-gaps.md](docs/known-gaps.md) for the full list — it is long, specific,
and worth reading before adopting.
