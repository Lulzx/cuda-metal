if(NOT APPLE)
    return()
endif()

function(cumetal_add_cuda_project_test test_name project_subdir source_cu binary_name)
    add_test(
        NAME ${test_name}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            ${project_subdir}
            ${source_cu}
            ${binary_name}
    )
    set_tests_properties(
        ${test_name}
        PROPERTIES
            SKIP_RETURN_CODE 77
            ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
    )
endfunction()

add_test(
    NAME functional_cuda_source_gpu_vector_add
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_cuda_source_gpu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(
    functional_cuda_source_gpu_vector_add
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# Full upstream cuda-samples sweep, gated against a recorded baseline. Skips when
# no cuda-samples checkout is present. See cuda_samples_sweep_manifest.txt.
add_test(
    NAME conformance_cuda_samples_sweep
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_cuda_samples_sweep.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(
    conformance_cuda_samples_sweep
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 2400
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

add_test(
    NAME unit_cuda_samples_sweep_status
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_sweep_status.sh
)

add_test(
    NAME conformance_compiler_backend_matrix
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_backend_matrix.sh
        ${CMAKE_SOURCE_DIR}
        $<TARGET_FILE:cumetalc>
        ${CMAKE_CURRENT_SOURCE_DIR}/backend_matrix_manifest.txt
)
set_tests_properties(
    conformance_compiler_backend_matrix
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 300
)

add_test(
    NAME conformance_compiler_backend_matrix_versions
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_backend_matrix_versions.sh
        ${CMAKE_SOURCE_DIR}
        $<TARGET_FILE:cumetalc>
        ${CMAKE_CURRENT_SOURCE_DIR}/backend_matrix_manifest.txt
        ${CMAKE_CURRENT_SOURCE_DIR}/run_backend_matrix.sh
)
set_tests_properties(
    conformance_compiler_backend_matrix_versions
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 1200
)

add_test(
    NAME conformance_cuda_samples_vectoradd_gpu
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_cuda_samples_vectoradd_gpu.sh
        ${CMAKE_SOURCE_DIR}
)
set_tests_properties(
    conformance_cuda_samples_vectoradd_gpu
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# Clang does not pass device printf arguments directly in the PTX call tuple: it
# emits an initialized module-global format and a packed local vprintf tuple.
# Verify that exact source-frontend ABI, including a multidimensional launch.
add_test(
    NAME functional_cuda_projects_device_printf_clang
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_device_printf_clang.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(
    functional_cuda_projects_device_printf_clang
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

add_test(
    NAME functional_cuda_projects_device_printf_clang_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_device_printf_clang.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_device_printf_clang_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# Everyday idioms (division by a constant, float warp shuffle, offset atomics,
# bool stores, guarded tails, signed ops) that the direct PTX->MSL emitter once
# compiled into plausible wrong answers. Run on both registration backends so
# neither can regress silently.
foreach(ptx_backend legacy cumetal-ir)
    string(REPLACE "-" "_" backend_suffix "${ptx_backend}")
    add_test(
        NAME functional_cuda_projects_ptx_idioms_${backend_suffix}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            ptx_idioms
            ptx_idioms.cu
            ptx_idioms_${backend_suffix}
            ${ptx_backend}
    )
    set_tests_properties(
        functional_cuda_projects_ptx_idioms_${backend_suffix}
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            TIMEOUT 120
            ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_CUDA_PROJECT_STRICT_CLASSIFICATION=1"
    )
endforeach()

# Direct `.func` calls must retain pointer argument provenance, scalar returns,
# loop-carried values, and early exits in the typed PTX path. This is a focused
# numerical gate in addition to the exact manifest-controlled corpus.
add_test(
    NAME functional_cuda_projects_device_calls_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        device_calls
        device_calls.cu
        device_calls_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_device_calls_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
)

# Aggregate `.func` arguments and returns are represented as PTX call slots.
# Prove all fields survive the typed call boundary numerically on Apple GPU.
add_test(
    NAME functional_cuda_projects_aggregate_device_calls_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        aggregate_device_calls
        aggregate_device_calls.cu
        aggregate_device_calls_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_aggregate_device_calls_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
)

# Nested aggregate construction, extraction, update, arguments, and returns
# must survive the canonical typed path rather than relying on flat ABI slots.
add_test(
    NAME functional_cuda_projects_nested_aggregate_device_calls_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        nested_aggregate_device_calls
        nested_aggregate_device_calls.cu
        nested_aggregate_device_calls_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_nested_aggregate_device_calls_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
)

# FP64 device calls with a Pair{double,double} aggregate return: the typed
# PTX path defaults to fast48 software FP64 and splits f64 return words
# over the packed u32 aggregate. Numerical gate on Apple GPU.
add_test(
    NAME functional_cuda_projects_fp64_device_calls_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        fp64_device_calls
        fp64_device_calls.cu
        fp64_device_calls_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_fp64_device_calls_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
)

# Clang 21-23 emit an unqualified generic pointer for a helper called with
# shared memory. Prove call-site address-space specialization plus uniform
# multi-exit barrier control flow numerically across all 32 lanes.
add_test(
    NAME functional_cuda_projects_barrier_cfg_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        barrier_cfg
        barrier_cfg.cu
        barrier_cfg_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_barrier_cfg_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
)

# Clang stores an initialized __device__ array's bytes only in PTX while its
# host registration shadow is zero-filled. Prove registration seeds persistent
# mutable Metal storage and that symbol copies observe two launches' writes.
add_test(
    NAME functional_cuda_projects_initialized_global_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        initialized_global
        initialized_global.cu
        initialized_global_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_initialized_global_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 60
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
)

# Regression: LLVM `fence` crashed Apple's AIR backend at pipeline creation (so every
# atomicCAS-bearing kernel silently did nothing), and scalar __shared__ objects were
# counted as zero bytes when sizing threadgroup memory.
cumetal_add_cuda_project_test(
    functional_cuda_projects_device_sync_primitives
    device_sync_primitives device_sync_primitives.cu device_sync_primitives
)

# Regression: a kernel whose own arguments reach the buffer indices reserved for
# hidden bindings (25-30) had those arguments overwritten at dispatch. Runs on
# the default registration path (see the file header).
cumetal_add_cuda_project_test(
    functional_cuda_projects_reserved_bindings
    reserved_bindings reserved_bindings.cu reserved_bindings
)
set_tests_properties(functional_cuda_projects_reserved_bindings PROPERTIES
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_CUDA_PROJECT_STRICT_CLASSIFICATION=1")

# Regression: __cudaRegisterVar used to map a __device__/__constant__ symbol onto
# its device-side name string, and external PTX symbols were not bound into
# kernels. The project checks symbol APIs, a >4 KB constant-buffer read, and
# persistent writable device-global state across two launches.
cumetal_add_cuda_project_test(
    functional_cuda_projects_constant_symbol
    constant_symbol constant_symbol.cu constant_symbol
)

# libdevice binary64 frexp is implemented with IEEE bit decomposition so it
# remains available when native Metal double ALU is unavailable.
cumetal_add_cuda_project_test(
    functional_cuda_projects_libdevice_frexp
    libdevice_frexp libdevice_frexp.cu libdevice_frexp
)

cumetal_add_cuda_project_test(
    functional_cuda_projects_system_atomics
    system_atomics system_atomics.cu system_atomics
)

# 64-bit atomics. Metal has none at any width, so each one is serialized behind
# a bank of 32-bit locks. The contended cases are the point: a GPU lock either
# hands over or hangs the device, and nothing short of running it says which.
cumetal_add_cuda_project_test(
    functional_cuda_projects_wide_atomics
    wide_atomics wide_atomics.cu wide_atomics
)

# cub::BlockReduce running on the GPU rather than as a host fallback. The shim's
# methods were __host__-only and its TempStorage was an array of T, which is
# illegal in __shared__ for a T with a user-provided default constructor --
# together these blocked NVIDIA Warp's bvh.cu. Partial-tile bounds are the case
# that matters: a poison value from a thread past valid_items must not reach the
# result.
cumetal_add_cuda_project_test(
    functional_cuda_projects_cub_block_reduce
    cub_block_reduce cub_block_reduce.cu cub_block_reduce
)

# cub::BlockScan running on the GPU rather than as a host fallback. The shim's
# default constructor hard-wired linear_tid_ to zero and its methods carried
# no __device__ annotation, so a kernel could not run it as a cooperative
# block scan. Covers <cub/block/block_scan.cuh>, exclusive/inclusive scans,
# aggregates, a custom associative op, storage reuse across the caller
# barrier, and a 3D block's row-major indexing.
cumetal_add_cuda_project_test(
    functional_cuda_projects_cub_block_scan
    cub_block_scan cub_block_scan.cu cub_block_scan
)

# Device-side CUDA graph probes. cudaGetCurrentGraphExec() and
# cudaStreamGraphTailLaunch were missing and cudaGraphLaunch was host-only, so
# kernels checking device graph support could not compile. CuMetal does not
# execute device launches: the probe reports no current graph and the launch
# returns cudaErrorNotSupported. The launch is unconditional so dead-code
# elimination cannot hide an unresolved call.
cumetal_add_cuda_project_test(
    functional_cuda_projects_device_graph_probe
    device_graph_probe device_graph_probe.cu device_graph_probe
)

# Float atomics. Metal has native atomic_float add/sub/exchange in device and
# threadgroup storage; the source-first path used to reject CuMetal's own
# inline-PTX spelling of float atomicAdd. Exact integer-valued sums prove the
# lowering is a real atomic, not a racing read-modify-write.
cumetal_add_cuda_project_test(
    functional_cuda_projects_float_atomics
    float_atomics float_atomics.cu float_atomics
)

add_test(
    NAME functional_cuda_projects_wide_atomics_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        wide_atomics
        wide_atomics.cu
        wide_atomics_typed_ptx
        cumetal-ir
)
set_tests_properties(
    functional_cuda_projects_wide_atomics_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 120
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# More threadgroups than the small mixed-atomic fixture: a lock must publish its
# 64-bit payload across GPU cores, preserving every add/CAS return value.
add_test(
    NAME functional_cuda_projects_wide_atomic_contention_typed_ptx
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/wide_atomic_contention/run.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(
    functional_cuda_projects_wide_atomic_contention_typed_ptx
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 120
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

cumetal_add_cuda_project_test(
    functional_cuda_projects_cooperative_thread_group
    cooperative_thread_group cooperative_thread_group.cu cooperative_thread_group
)

cumetal_add_cuda_project_test(
    functional_cuda_projects_dynamic_cooperative_groups
    dynamic_cooperative_groups dynamic_cooperative_groups.cu dynamic_cooperative_groups
)

# CUDA warp code commonly initializes a scalar only in the lanes later selected
# by a shuffle.  Clang must not use the other lanes' undefined scalar values to
# infer a false threadIdx.x range and erase a subsequent guarded store.
cumetal_add_cuda_project_test(
    functional_cuda_projects_partial_lane_shuffle_guard
    partial_lane_shuffle_guard partial_lane_shuffle_guard.cu partial_lane_shuffle_guard
)

cumetal_add_cuda_project_test(
    functional_cuda_projects_sgemm_naive
    sgemm sgemm_naive.cu sgemm_naive
)
cumetal_add_cuda_project_test(
    functional_cuda_projects_sgemm_shmem
    sgemm sgemm_shmem.cu sgemm_shmem
)
cumetal_add_cuda_project_test(
    functional_cuda_projects_sgemm_2d
    sgemm sgemm_2d.cu sgemm_2d
)
cumetal_add_cuda_project_test(
    functional_cuda_projects_reduction
    reduction reduction_standalone.cu reduction_standalone
)
cumetal_add_cuda_project_test(
    functional_cuda_projects_transpose
    transpose transpose_standalone.cu transpose_standalone
)

# A blit and a compute dispatch in one command buffer are ordered by Metal only
# for hazard-tracked resources, and heap allocations are not tracked. This is
# the shape that caught it: copy in, increment, copy out, above the heap
# threshold.
cumetal_add_cuda_project_test(
    functional_cuda_projects_async_memcpy_hazard
    async_memcpy async_memcpy_hazard.cu async_memcpy_hazard
)

# Device-code idioms AMReX's CUDA backend depends on, each pinned against a host
# reference computed in the same process. Every one of these failed silently --
# with a wrong number, not an error -- when AMReX was first built against
# CuMetal; see demos/amrex/README.md.
add_test(
    NAME functional_cuda_projects_amrex_device_idioms
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        amrex_device_idioms
        amrex_device_idioms.cu
        amrex_device_idioms
        "PASS: AMReX device idioms match host references on Apple GPU"
)
set_tests_properties(
    functional_cuda_projects_amrex_device_idioms
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# Measures every mapped libdevice math function against the host libm. Strict:
# a mis-mapped builtin computes the wrong function silently, and a newly
# unsupported one means a lowering regression.
add_test(
    NAME functional_cuda_projects_libdevice_math
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        libdevice
        libdevice_math.cu
        libdevice_math
        "PASS: libdevice float surface probe"
)
set_tests_properties(
    functional_cuda_projects_libdevice_math
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# The same probe through the typed backend: a libdevice mapping has to reach
# every lowering path (integer min/max once existed only in the legacy one).
add_test(
    NAME functional_cuda_projects_libdevice_math_typed
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        libdevice
        libdevice_math.cu
        libdevice_math
        "PASS: libdevice float surface probe"
)
set_tests_properties(
    functional_cuda_projects_libdevice_math_typed
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir"
)

# Ray Tracing in One Weekend. Strict runner on purpose: this kernel is known to
# lower, so a future "registered kernel missing metallib" is a regression, not a
# coverage gap, and must not be downgraded to a skip.
add_test(
    NAME functional_cuda_projects_raytracer
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        raytracer
        rtiow.cu
        rtiow
        "OK: GPU render matches CPU reference."
)
set_tests_properties(
    functional_cuda_projects_raytracer
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# FP64 emulation contract. Metal has no `double`, so FP64 arithmetic runs on
# Dekker FP32 pairs while storage stays IEEE-754 binary64. Strict runner: this
# pins the measured ~48-bit significand, the split/pack idempotence that keeps
# error from compounding, and special-value behaviour. It exists because "the
# kernel compiled and ran" says nothing about how many significand bits
# survived -- the previous implementation dropped the low limb at every register
# write and ran at ~24 bits, which compiles and runs perfectly while quietly
# turning an LP solver's residuals into noise.
add_test(
    NAME functional_cuda_projects_fp64_precision
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        fp64
        fp64_precision.cu
        fp64_precision
        "PASS: fp64 emulation meets the ~48-bit significand contract"
)
set_tests_properties(
    functional_cuda_projects_fp64_precision
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}"
)

# `1.0 / x` in double reached Metal as a division by the integer 1 (the
# smallest subnormal), so every reciprocal was 0 and LAMMPS' double-precision
# LJ forces vanished in every FP64 mode. The typed backend is the one that
# accepts rcp.f64; the legacy PTX path refuses it.
foreach(fp64_mode fast48 wide48 ieee64)
    add_test(
        NAME functional_cuda_projects_fp64_reciprocal_${fp64_mode}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            fp64_reciprocal
            fp64_reciprocal.cu
            fp64_reciprocal_${fp64_mode}
            "PASS: fp64 reciprocal matches host on Apple GPU"
    )
    set_tests_properties(
        functional_cuda_projects_fp64_reciprocal_${fp64_mode}
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            ENVIRONMENT
                "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=${fp64_mode}"
    )
endforeach()

foreach(fp64_mode fast48 wide48 ieee64)
    add_test(
        NAME functional_cuda_projects_fp64_comparison_${fp64_mode}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            fp64_comparison
            fp64_comparison.cu
            fp64_comparison_${fp64_mode}
            "PASS: fp64 comparisons and endpoint progress on Apple GPU"
    )
    set_tests_properties(
        functional_cuda_projects_fp64_comparison_${fp64_mode}
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            ENVIRONMENT
                "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=${fp64_mode}"
    )
endforeach()

# Double libdevice transcendentals call VF64's correctly rounded functions
# under ieee64 (the PTX path; tests/functional covers the NVVM path).
add_test(
    NAME functional_cuda_projects_fp64_vf64_math_ieee64
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        fp64_vf64_math
        fp64_vf64_math.cu
        fp64_vf64_math_ieee64
        "PASS: 22 double libdevice functions within 1 ulp on Apple GPU"
)
set_tests_properties(
    functional_cuda_projects_fp64_vf64_math_ieee64
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT
            "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=ieee64"
)

add_test(
    NAME functional_cuda_projects_fp64_hypot_wide48
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
        fp64_vf64_math fp64_vf64_math.cu fp64_hypot_wide48
        "PASS: wide48 hypot analytic and MPFR vectors on Apple GPU"
)
set_tests_properties(functional_cuda_projects_fp64_hypot_wide48 PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=wide48;CUMETAL_CUDA_PROJECT_EXTRA_DEVICE_FLAGS=-DCUMETAL_TEST_WIDE_HYPOT=1;CUMETAL_EXPECT_SEMANTIC_QUALITY=reduced_precision_fp64")

# Native atom.add.f64, the form Kokkos emits for sm_60+ (the header's
# atomicAdd(double*) is a CAS loop). It shares the 64-bit lock bank and adds
# with the active FP64 mode; device and threadgroup memory are both contended.
foreach(fp64_mode fast48 ieee64)
    add_test(
        NAME functional_cuda_projects_fp64_atomic_add_${fp64_mode}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            fp64_atomic_add
            fp64_atomic_add.cu
            fp64_atomic_add_${fp64_mode}
            "PASS: contended native double atomic add exact"
    )
    set_tests_properties(
        functional_cuda_projects_fp64_atomic_add_${fp64_mode}
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            ENVIRONMENT
                "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=${fp64_mode}"
    )
endforeach()

# Timed exact binary64 divide chains. The fp64 tests above assert correctness and
# none of them measures the cost of `div.rn.f64`, so a slowdown in the correctly
# rounded divide (vf64_div_rne on the typed path) passes all of them. RUN_SERIAL
# because a concurrent neighbour would move the numbers.
add_test(
    NAME functional_cuda_projects_fp64_division_benchmark
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        fp64
        fp64_division_benchmark.cu
        fp64_division_benchmark
        "PASS: exact binary64 division benchmark verified"
)
set_tests_properties(
    functional_cuda_projects_fp64_division_benchmark
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        LABELS "benchmark;gpu;performance"
        ENVIRONMENT
            "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=ieee64"
)

# The benchmark above stays in [1, 2); this checks ieee64 division bitwise over
# every exponent, overflow and subnormal results, reciprocal-table segment edges,
# near-halfway quotients and special operands, for `/` and __drcp_rn.
add_test(
    NAME functional_cuda_projects_fp64_division_domain
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        fp64
        fp64_division_domain.cu
        fp64_division_domain
        "PASS: ieee64 division matches host binary64 bitwise over the domain"
)
set_tests_properties(
    functional_cuda_projects_fp64_division_domain
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT
            "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=ieee64"
)

# if (tid == 0) init; __syncthreads(); update; __syncthreads(); if (tid == 0)
# read. Both guards share one predicate, and the PTX edge threader once cloned
# the barrier region per edge; Metal paired the copies and lost lane 0's peers.
add_test(
    NAME functional_cuda_projects_barrier_edge_threading
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        barrier_edge_threading
        barrier_edge_threading.cu
        barrier_edge_threading
        "PASS: guarded shared initialization survives barrier edge threading"
)
set_tests_properties(
    functional_cuda_projects_barrier_edge_threading
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT
            "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir"
)

add_test(
    NAME functional_cuda_projects_ggml_output_ops
    COMMAND bash
        ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        ggml_output_ops
        ggml_output_ops.cu
        ggml_output_ops
)
set_tests_properties(
    functional_cuda_projects_ggml_output_ops
    PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=1"
)

# Canonical typed-PTX numerical closure gate. The manifest is exact over every
# in-tree CUDA project, each project gets a fresh runtime cache, unsupported
# lowering is a hard failure, and name-selected workload specializations stay
# disabled so this measures the compiler rather than compatibility shortcuts.
find_program(CUMETAL_CUDA_PROJECTS_PYTHON3 python3)
if(CUMETAL_CUDA_PROJECTS_PYTHON3)
    # Both corpus gates below are in the slow tier and stop at a manifest error
    # before running a single project. Catch an unenrolled fixture in the inner
    # loop, where it is added.
    add_test(
        NAME unit_cuda_projects_manifest
        COMMAND ${CUMETAL_CUDA_PROJECTS_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/sweep_cuda_projects.py --check-manifest
    )
    add_test(
        NAME unit_cuda_projects_sweep_self_test
        COMMAND ${CUMETAL_CUDA_PROJECTS_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/sweep_cuda_projects.py --self-test
    )

    add_test(
        NAME conformance_cuda_projects_typed_ptx_corpus
        COMMAND ${CUMETAL_CUDA_PROJECTS_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/sweep_cuda_projects.py
            --manifest ${CMAKE_CURRENT_SOURCE_DIR}/coverage_manifest.json
            --build-dir ${CMAKE_CURRENT_BINARY_DIR}/typed-ptx-corpus
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/typed-ptx-results
            --backend cumetal-ir
            --require-all-pass
            --timeout 300
    )
    set_tests_properties(
        conformance_cuda_projects_typed_ptx_corpus
        PROPERTIES
            RUN_SERIAL TRUE
            TIMEOUT 3600
            ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
    )

    if(CUMETAL_ENABLE_CUDA_REGISTRATION)
        # Canonical direct-source proof: every reviewed fixture is compiled to
        # a self-contained native executable, executes its CPU oracle on Apple
        # GPU, and is rejected if it falls back to first-launch PTX JIT.
        add_test(
            NAME conformance_cuda_projects_native_aot_corpus
            COMMAND ${CUMETAL_CUDA_PROJECTS_PYTHON3}
                ${CMAKE_CURRENT_SOURCE_DIR}/sweep_cuda_projects.py
                --manifest ${CMAKE_CURRENT_SOURCE_DIR}/coverage_manifest.json
                --build-dir ${CMAKE_CURRENT_BINARY_DIR}/native-aot-corpus
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/native-aot-results
                --backend native-aot
                --cumetalc $<TARGET_FILE:cumetalc>
                --require-all-pass
                --timeout 300
        )
        set_tests_properties(
            conformance_cuda_projects_native_aot_corpus
            PROPERTIES
                RUN_SERIAL TRUE
                TIMEOUT 3600
                ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=0"
        )

        add_test(
            NAME functional_cumetalc_native_aot_device_printf
            COMMAND bash
                ${CMAKE_SOURCE_DIR}/tests/functional/run_cumetalc_native_device_printf.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/device_printf_clang/device_printf_clang.cu
                ${CMAKE_CURRENT_BINARY_DIR}/native-aot-device-printf
        )
        set_tests_properties(
            functional_cumetalc_native_aot_device_printf
            PROPERTIES
                RUN_SERIAL TRUE
                TIMEOUT 120
        )

        add_test(
            NAME functional_cumetalc_native_aot_printf_literals
            COMMAND bash
                ${CMAKE_SOURCE_DIR}/tests/functional/run_cumetalc_native_printf_literals.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/device_printf_clang/device_printf_literals.cu
                ${CMAKE_CURRENT_BINARY_DIR}/native-aot-printf-literals
        )
        set_tests_properties(
            functional_cumetalc_native_aot_printf_literals
            PROPERTIES
                RUN_SERIAL TRUE
                TIMEOUT 120
        )
    endif()
endif()

add_test(
    NAME functional_cuda_projects_kokkos_compat
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
        kokkos_compat kokkos_compat.cu kokkos_compat
        "PASS: Kokkos compatibility on Apple GPU"
)
set_tests_properties(functional_cuda_projects_kokkos_compat PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_USE_METAL_DEVICE_ADDRESSES=1")

add_test(NAME functional_cuda_projects_cta_reduce
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
        cta_reduce cta_reduce.cu cta_reduce
        "PASS: CTA reductions across SIMD groups on Apple GPU")
set_tests_properties(functional_cuda_projects_cta_reduce PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir")

add_test(NAME functional_cuda_projects_intrinsic_conformance
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
        intrinsic_conformance intrinsic_conformance.cu intrinsic_conformance
        "PASS: CUDA intrinsic conformance on Apple GPU")
set_tests_properties(functional_cuda_projects_intrinsic_conformance PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir")

# #218: CUDART_INF / __double_as_longlong libdevice bit casts and a switch
# jump table (brx.idx) on the typed PTX backend, bit-exact against the host.
add_test(NAME functional_cuda_projects_typed_ptx_fp64_switch
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
        typed_ptx_fp64_switch typed_ptx_fp64_switch.cu typed_ptx_fp64_switch
        "PASS: typed PTX FP64 bit casts and switch jump tables")
set_tests_properties(functional_cuda_projects_typed_ptx_fp64_switch PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_FP64_MODE=fast48")

# Self-checking fixtures that must agree with the host through both frontends:
# strict typed PTX behind the registration JIT, and the direct .cu path.
function(cumetal_add_two_path_fixture NAME EXPECTED)
    add_test(NAME functional_cuda_projects_${NAME}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
            ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
            ${NAME} ${NAME}.cu ${NAME} "${EXPECTED}")
    set_tests_properties(functional_cuda_projects_${NAME} PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir")
    add_test(NAME functional_cuda_projects_${NAME}_native
        COMMAND bash ${CMAKE_SOURCE_DIR}/tests/functional/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/${NAME}/${NAME}.cu
            ${CMAKE_CURRENT_BINARY_DIR}/${NAME}_native
            "--expect-output=${EXPECTED}")
    set_tests_properties(functional_cuda_projects_${NAME}_native PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endfunction()

# Shared-tile vectorization and row padding keep every element at its address.
cumetal_add_two_path_fixture(shared_tiles "PASS: shared tile layout on Apple GPU")
# Divisions and bit counts that Apple's GPU compiler gets wrong by itself.
cumetal_add_two_path_fixture(constant_dividend "PASS: constant dividends on Apple GPU")
add_test(NAME functional_cuda_projects_constant_dividend_legacy
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/legacy
        constant_dividend constant_dividend.cu constant_dividend
        "PASS: constant dividends on Apple GPU")
set_tests_properties(functional_cuda_projects_constant_dividend_legacy PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=legacy")
cumetal_add_two_path_fixture(bit_counts "PASS: bit counts on Apple GPU")
# A loop result must not overwrite the value the loop started from.
cumetal_add_two_path_fixture(loop_exit_values "PASS: loop exit values on Apple GPU")
# Texture handles are plain .u64 parameters, so the launch follows the kernel ABI.
cumetal_add_two_path_fixture(texture_objects "PASS: texture object arguments on Apple GPU")

# Random kernels compared with the same source on the CPU. A fixed, small seed
# range keeps this deterministic; sweep more seeds by hand (docs/testing.md).
if(CUMETAL_CUDA_PROJECTS_PYTHON3)
    add_test(NAME functional_differential_fuzz
        COMMAND ${CUMETAL_CUDA_PROJECTS_PYTHON3}
            ${CMAKE_SOURCE_DIR}/tests/fuzz/cuda_diff_fuzz.py
            --build-dir ${CMAKE_BINARY_DIR} --seeds 0:12 --paths native,typed,legacy)
    # Seeds that once failed on one of the paths.
    add_test(NAME functional_differential_fuzz_regressions
        COMMAND ${CUMETAL_CUDA_PROJECTS_PYTHON3}
            ${CMAKE_SOURCE_DIR}/tests/fuzz/cuda_diff_fuzz.py
            --build-dir ${CMAKE_BINARY_DIR} --seeds 199,212,216,228,250
            --paths native,typed,legacy)
    set_tests_properties(functional_differential_fuzz functional_differential_fuzz_regressions
        PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
endif()

add_test(NAME functional_cuda_projects_thrust_gpu_sort
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
        thrust_gpu_sort thrust_gpu_sort.cu thrust_gpu_sort
        "PASS: CUDA-policy Thrust sort on Apple GPU")
set_tests_properties(functional_cuda_projects_thrust_gpu_sort PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_USE_METAL_DEVICE_ADDRESSES=1")

# Decoupled look-back (CUB DeviceScan/DeviceSelect/onesweep): scoped PTX
# {status, value} descriptors must be single-copy atomic across blocks.
foreach(backend IN ITEMS legacy cumetal-ir)
    if(backend STREQUAL "legacy")
        set(lookback_test functional_cuda_projects_lookback_scan)
    else()
        set(lookback_test functional_cuda_projects_lookback_scan_typed)
    endif()
    add_test(
        NAME ${lookback_test}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            lookback_scan
            lookback_scan.cu
            lookback_scan
            "PASS: decoupled look-back scan with scoped PTX descriptors"
    )
    set_tests_properties(
        ${lookback_test}
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            TIMEOUT 300
            ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=${backend}"
    )
endforeach()

# %lanemask_* special registers (CUB's warp scan and radix rank read them).
foreach(backend IN ITEMS legacy cumetal-ir)
    if(backend STREQUAL "legacy")
        set(lanemask_test functional_cuda_projects_lanemask)
    else()
        set(lanemask_test functional_cuda_projects_lanemask_typed)
    endif()
    add_test(
        NAME ${lanemask_test}
        COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_strict_standalone_cu.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            lanemask
            lanemask.cu
            lanemask
            "PASS: lanemask special registers"
    )
    set_tests_properties(
        ${lanemask_test}
        PROPERTIES
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
            TIMEOUT 300
            ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=${backend}"
    )
endforeach()
