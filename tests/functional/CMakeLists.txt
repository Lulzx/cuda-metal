if(NOT APPLE)
    message(STATUS "Skipping functional tests: Apple platform required")
    return()
endif()

# PTX import stages, measured through cumetalc.
add_test(NAME functional_ptx_compile_trace
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_compile_trace.py ${CMAKE_BINARY_DIR})
set_tests_properties(functional_ptx_compile_trace PROPERTIES TIMEOUT 30 LABELS "hosted;functional")

# Metal legalization, MSL emission and pipeline creation, measured through the
# runtime. Complementary to the above: neither covers the other's stages.
find_program(CUMETAL_TRACE_PYTHON3_EXECUTABLE python3)
if(CUMETAL_TRACE_PYTHON3_EXECUTABLE)
    add_test(
        NAME functional_compile_trace
        COMMAND ${CUMETAL_TRACE_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/run_compile_trace_test.py
                $<TARGET_FILE:cumetal_runtime>
    )
    set_tests_properties(functional_compile_trace PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 180 LABELS "gpu")

    # Human-readable per-phase timing and the MSL size limit, ahead of time
    # and at runtime (#220).
    add_test(
        NAME functional_compile_timing
        COMMAND ${CUMETAL_TRACE_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/run_compile_timing_test.py
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime>
    )
    set_tests_properties(functional_compile_timing PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS "gpu")

    # share/cumetal-cache next to a relocated libcumetal.dylib (#229).
    add_test(
        NAME functional_bundled_cache
        COMMAND ${CUMETAL_TRACE_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/run_bundled_cache_test.py
                $<TARGET_FILE:cumetal_runtime>
    )
    set_tests_properties(functional_bundled_cache PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "gpu")
endif()

add_executable(cumetal_runtime_vector_add_test
    runtime_vector_add_test.cpp
)

add_executable(cumetal_runtime_matrix_mul_test
    runtime_matrix_mul_test.cpp
)

add_executable(cumetal_runtime_matrix_mul_tiled_test
    runtime_matrix_mul_tiled_test.cpp
)

add_executable(cumetal_runtime_printf_test
    runtime_printf_test.cpp
)

add_executable(cumetal_runtime_dynamic_shared_test
    runtime_dynamic_shared_test.cpp
)

add_executable(cumetal_runtime_struct_arg_test
    runtime_struct_arg_test.cpp
)

add_executable(cumetal_runtime_barrier_order_test
    runtime_barrier_order_test.cpp
)

add_executable(cumetal_runtime_cp_async_emul_test
    runtime_cp_async_emul_test.cpp
)

add_executable(cumetal_runtime_warp_partial_mask_test
    runtime_warp_partial_mask_test.cpp
)

add_executable(cumetal_runtime_warp_mask_votes_test
    runtime_warp_mask_votes_test.cpp
)

add_executable(cumetal_runtime_warp_uniform_vote_test
    runtime_warp_uniform_vote_test.cpp
)

add_executable(cumetal_runtime_warp_size_lane_test
    runtime_warp_size_lane_test.cpp
)

add_executable(cumetal_runtime_stream_vector_add_test
    runtime_stream_vector_add_test.cpp
)

add_executable(cumetal_metal_backend_cross_queue_fence_test
    metal_backend_cross_queue_fence_test.cpp
)

add_executable(cumetal_typed_constant_symbol_test
    typed_constant_symbol_test.cpp
)

add_executable(cumetal_typed_sgemm_2d_test
    typed_sgemm_2d_test.cpp
)

add_executable(cumetal_typed_flash_attention_test
    typed_flash_attention_test.cpp
)

add_executable(cumetal_typed_printf_test
    typed_printf_test.cpp
)

add_executable(cumetal_runtime_null_stream_sync_test
    runtime_null_stream_sync_test.cpp
)

add_executable(cumetal_runtime_stream_per_thread_test
    runtime_stream_per_thread_test.cpp
)

add_executable(cumetal_runtime_async_memops_test
    runtime_async_memops_test.cpp
)

add_executable(cumetal_runtime_event_test
    runtime_event_test.cpp
)

add_executable(cumetal_runtime_stream_wait_event_test
    runtime_stream_wait_event_test.cpp
)

add_executable(cumetal_runtime_stream_query_test
    runtime_stream_query_test.cpp
)

add_executable(cumetal_runtime_memcpy_kind_test
    runtime_memcpy_kind_test.cpp
)

add_executable(cumetal_runtime_memcpy2d_test
    runtime_memcpy2d_test.cpp
)

add_executable(cumetal_runtime_symbol_memcpy_test
    runtime_symbol_memcpy_test.cpp
)

add_executable(cumetal_runtime_mem_get_info_test
    runtime_mem_get_info_test.cpp
)

add_executable(cumetal_runtime_host_alloc_test
    runtime_host_alloc_test.cpp
)

add_executable(cumetal_runtime_pageable_memcpy_test
    runtime_pageable_memcpy_test.cpp
)

add_executable(cumetal_runtime_host_pointer_api_test
    runtime_host_pointer_api_test.cpp
)

add_executable(cumetal_binary_archive_cache_test
    binary_archive_cache_test.cpp
)

add_executable(cumetal_runtime_stream_flags_test
    runtime_stream_flags_test.cpp
)

add_executable(cumetal_runtime_stream_callback_test
    runtime_stream_callback_test.cpp
)

add_executable(cumetal_runtime_device_api_test
    runtime_device_api_test.cpp
)

add_executable(cumetal_runtime_device_properties_test
    runtime_device_properties_test.cpp
)

add_executable(cumetal_runtime_device_attribute_test
    runtime_device_attribute_test.cpp
)

add_executable(cumetal_runtime_device_reset_test
    runtime_device_reset_test.cpp
)

add_executable(cumetal_runtime_device_flags_test
    runtime_device_flags_test.cpp
)

add_executable(cumetal_runtime_error_api_test
    runtime_error_api_test.cpp
)

add_executable(cumetal_runtime_profiler_api_test
    runtime_profiler_api_test.cpp
)

add_executable(cumetal_curand_uniform_test
    curand_uniform_test.cpp
)

add_executable(cumetal_cublas_api_test
    cublas_api_test.cpp
)

add_executable(cumetal_cublas_extended_api_test
    cublas_extended_api_test.cpp
)

add_executable(cumetal_cublas_blas1_metal_test
    cublas_blas1_metal_test.cpp
)

# Not a CTest: it measures the threshold the dispatch uses, it does not assert it.
add_executable(cumetal_cublas_blas1_metal_bench
    cublas_blas1_metal_bench.cpp
)

add_executable(cumetal_cublas_device_pointer_table_test
    cublas_device_pointer_table_test.cpp
)

add_executable(cumetal_misc_extended_api_test
    misc_extended_api_test.cpp
)

add_executable(cumetal_extended_api_v2_test
    extended_api_v2_test.cpp
)

add_executable(cumetal_extended_api_v3_test
    extended_api_v3_test.cpp
)

add_executable(cumetal_extended_api_v4_test
    extended_api_v4_test.cpp
)

add_executable(cumetal_extended_api_v5_test
    extended_api_v5_test.cpp
)

add_executable(cumetal_extended_api_v6_test
    extended_api_v6_test.cpp
)

add_executable(cumetal_cufft_c2c_test
    cufft_c2c_test.cpp
)

add_executable(cumetal_cufft_nd_test
    cufft_nd_test.cpp
)

add_executable(cumetal_cufft_z2z_batched_test
    cufft_z2z_batched_test.cpp
)

add_executable(cumetal_cufft_blocking_stream_order_test
    cufft_blocking_stream_order_test.cpp
)

add_executable(cumetal_runtime_occupancy_test
    runtime_occupancy_test.cpp
)

add_executable(cumetal_runtime_device_limits_test
    runtime_device_limits_test.cpp
)

add_executable(cumetal_driver_extended_api_test
    driver_extended_api_test.cpp
)

add_executable(cumetal_driver_proc_address_test
    driver_proc_address_test.cpp
)

add_executable(cumetal_driver_vector_add_test
    driver_vector_add_test.cpp
)

add_executable(cumetal_driver_null_stream_sync_test
    driver_null_stream_sync_test.cpp
)

add_executable(cumetal_driver_matrix_mul_test
    driver_matrix_mul_test.cpp
)

add_executable(cumetal_driver_func_load_test
    driver_func_load_test.cpp
)

add_executable(cumetal_driver_device_api_test
    driver_device_api_test.cpp
)

add_executable(cumetal_driver_error_api_test
    driver_error_api_test.cpp
)

add_executable(cumetal_driver_profiler_api_test
    driver_profiler_api_test.cpp
)

add_executable(cumetal_driver_device_query_test
    driver_device_query_test.cpp
)

add_executable(cumetal_driver_device_attribute_test
    driver_device_attribute_test.cpp
)

add_executable(cumetal_driver_stream_flags_test
    driver_stream_flags_test.cpp
)

add_executable(cumetal_driver_stream_per_thread_test
    driver_stream_per_thread_test.cpp
)

add_executable(cumetal_driver_stream_callback_test
    driver_stream_callback_test.cpp
)

add_executable(cumetal_driver_context_switch_test
    driver_context_switch_test.cpp
)

add_executable(cumetal_driver_context_requirements_test
    driver_context_requirements_test.cpp
)

add_executable(cumetal_nvrtc_compile_test
    nvrtc_compile_test.cpp
)

add_executable(cumetal_graph_user_object_test
    graph_user_object_test.cpp
)

add_executable(cumetal_driver_async_memcpy_test
    driver_async_memcpy_test.cpp
)

add_executable(cumetal_driver_memset_test
    driver_memset_test.cpp
)

add_executable(cumetal_driver_raw_ptx_module_test
    driver_raw_ptx_module_test.cpp
)

add_executable(cumetal_driver_mem_get_info_test
    driver_mem_get_info_test.cpp
)

add_executable(cumetal_driver_mem_alloc_managed_test
    driver_mem_alloc_managed_test.cpp
)

add_executable(cumetal_driver_vmm_test
    driver_vmm_test.cpp
)

add_executable(cumetal_driver_host_alloc_test
    driver_host_alloc_test.cpp
)

add_executable(cumetal_driver_host_pointer_api_test
    driver_host_pointer_api_test.cpp
)

add_executable(cumetal_driver_module_load_data_test
    driver_module_load_data_test.cpp
)

add_executable(cumetal_driver_kernel_params_bounds_test
    driver_kernel_params_bounds_test.cpp
)

add_executable(cumetal_runtime_copy_integer_words_test
    runtime_copy_integer_words_test.cpp
)
target_link_libraries(cumetal_runtime_copy_integer_words_test
    PRIVATE
        cumetal_runtime
)
# Reserves 8 GiB, so it does not share the GPU with other tests.
foreach(cumetal_pointer_mode 0 1)
    add_test(
        NAME functional_runtime_copy_integer_words_device_addresses_${cumetal_pointer_mode}
        COMMAND cumetal_runtime_copy_integer_words_test
    )
    set_tests_properties(
        functional_runtime_copy_integer_words_device_addresses_${cumetal_pointer_mode}
        PROPERTIES
            ENVIRONMENT "CUMETAL_USE_METAL_DEVICE_ADDRESSES=${cumetal_pointer_mode}"
            SKIP_RETURN_CODE 77
            RUN_SERIAL TRUE
    )
endforeach()

add_executable(cumetal_nested_device_pointer_test
    nested_device_pointer_test.cpp
)

add_executable(cumetal_byval_aggregate_launch_test
    byval_aggregate_launch_test.cpp
)

add_executable(cumetal_byval_pointer_walk_test
    byval_pointer_walk_test.cpp
)

add_executable(cumetal_stwo_compat_probe_test
    stwo_compat_probe_test.cpp
)

add_executable(cumetal_driver_module_load_data_ptx_test
    driver_module_load_data_ptx_test.cpp
)

add_executable(cumetal_driver_launch_extra_test
    driver_launch_extra_test.cpp
)

add_executable(cumetal_driver_launch_extra_scalar_test
    driver_launch_extra_scalar_test.cpp
)

add_executable(cumetal_driver_stream_wait_event_test
    driver_stream_wait_event_test.cpp
)

add_executable(cumetal_driver_launch_host_func_test
    driver_launch_host_func_test.cpp
)

add_executable(cumetal_runtime_device_attribute_ext_test
    runtime_device_attribute_ext_test.cpp
)

add_executable(cumetal_runtime_device_properties_ext_test
    runtime_device_properties_ext_test.cpp
)

add_executable(cumetal_runtime_malloc_pitch_test
    runtime_malloc_pitch_test.cpp
)

add_executable(cumetal_runtime_heap_auto_threshold_test
    runtime_heap_auto_threshold_test.cpp
)

add_executable(cumetal_runtime_peer_access_test
    runtime_peer_access_test.cpp
)

add_executable(cumetal_runtime_stream_priority_test
    runtime_stream_priority_test.cpp
)

add_executable(cumetal_runtime_cooperative_groups_grid_test
    runtime_cooperative_groups_grid_test.cpp
)

add_executable(cumetal_runtime_axpy_offset_test
    runtime_axpy_offset_test.cpp
)

add_executable(cumetal_runtime_atomic_test
    runtime_atomic_test.cpp
)

add_executable(cumetal_runtime_typed_atomic_family_test
    runtime_typed_atomic_family_test.cpp
)

add_executable(cumetal_runtime_ptx_wmma_test
    runtime_ptx_wmma_test.cpp
)

add_executable(cumetal_runtime_ptx_mma_test
    runtime_ptx_mma_test.cpp
)

add_executable(cumetal_runtime_ptx_ldmatrix_test
    runtime_ptx_ldmatrix_test.cpp
)

add_executable(cumetal_runtime_ptx_device_heap_test
    runtime_ptx_device_heap_test.cpp
)

add_executable(cumetal_runtime_ptx_ldmatrix_trans_test
    runtime_ptx_ldmatrix_trans_test.cpp
)

add_executable(cumetal_runtime_atomic_minmax_agg_test
    runtime_atomic_minmax_agg_test.cpp
)

add_executable(cumetal_runtime_atomic_shared_test
    runtime_atomic_shared_test.cpp
)

add_executable(cumetal_runtime_warp_shuffle_test
    runtime_warp_shuffle_test.cpp
)

add_executable(cumetal_runtime_warp_vote_test
    runtime_warp_vote_test.cpp
)

add_executable(cumetal_runtime_fp16_ops_test
    runtime_fp16_ops_test.cpp
)

add_executable(cumetal_runtime_shared_reduce_test
    runtime_shared_reduce_test.cpp
)

add_executable(cumetal_runtime_grid_2d_test
    runtime_grid_2d_test.cpp
)

add_executable(cumetal_runtime_grid_3d_test
    runtime_grid_3d_test.cpp
)

add_executable(cumetal_runtime_fp64_ops_test
    runtime_fp64_ops_test.cpp
)

add_executable(cumetal_driver_jit_compiler_missing_test
    driver_jit_compiler_missing_test.cpp
)

add_executable(cumetal_runtime_rope_neox_test
    runtime_rope_neox_test.cpp
)

add_executable(cumetal_runtime_private_array_dynamic_test
    runtime_private_array_dynamic_test.cpp
)

add_executable(cumetal_runtime_shared_memory_opt_test
    runtime_shared_memory_opt_test.cpp
)

add_executable(cumetal_runtime_wide_minmax_test
    runtime_wide_minmax_test.cpp
)

add_executable(cumetal_runtime_cooperative_launch_test
    runtime_cooperative_launch_test.cpp
)

if(CUMETAL_ENABLE_CUDA_REGISTRATION)
    add_executable(cumetal_runtime_registration_path_test
        runtime_registration_path_test.cpp
    )

    add_executable(cumetal_runtime_call_config_registration_test
        runtime_call_config_registration_test.cpp
    )

    add_executable(cumetal_runtime_registration_fatbin_ptx_test
        runtime_registration_fatbin_ptx_test.cpp
    )

    add_executable(cumetal_runtime_legacy_launch_registration_test
        runtime_legacy_launch_registration_test.cpp
    )

    add_executable(cumetal_runtime_registration_fatbinary2_symbols_test
        runtime_registration_fatbinary2_symbols_test.cpp
    )

    add_executable(cumetal_runtime_registration_var_symbol_test
        runtime_registration_var_symbol_test.cpp
    )

    add_executable(cumetal_runtime_registration_helper_global_test
        runtime_registration_helper_global_test.cpp
    )

    add_executable(cumetal_runtime_registration_loop_backedge_join_test
        runtime_registration_loop_backedge_join_test.cpp
    )

    add_executable(cumetal_runtime_registration_printf_test
        runtime_registration_printf_test.cpp
    )
endif()

add_executable(cumetal_cusparse_api_test
    cusparse_api_test.cpp
)

add_executable(cumetal_cusolver_api_test
    cusolver_api_test.cpp
)

add_executable(cumetal_cuda_graph_api_test
    cuda_graph_api_test.cpp
)

add_executable(cumetal_texture_surface_api_test
    texture_surface_api_test.cpp
)

add_executable(cumetal_gl_interop_api_test
    gl_interop_api_test.cpp
)

add_executable(cumetal_private_store_guard_test
    private_store_guard_test.cpp
)

add_executable(cumetal_cublaslt_api_test
    cublaslt_api_test.cpp
)

add_executable(cumetal_async_mempool_api_test
    async_mempool_api_test.cpp
)

add_executable(cumetal_cudnn_api_test
    cudnn_api_test.cpp
)

add_executable(cumetal_nvml_api_test
    nvml_api_test.cpp
)

add_executable(cumetal_library_provenance_test
    library_provenance_test.cpp
)

add_executable(cumetal_cufft_determinism_test
    cufft_determinism_test.cpp
)

add_executable(cumetal_runtime_cupy_surface_test
    runtime_cupy_surface_test.cpp
)

add_executable(cumetal_cublas_cupy_surface_test
    cublas_cupy_surface_test.cpp
)

add_executable(cumetal_cusolver_cupy_surface_test
    cusolver_cupy_surface_test.cpp
)

add_executable(cumetal_cusparse_cupy_surface_test
    cusparse_cupy_surface_test.cpp
)

add_executable(cumetal_nccl_api_test
    nccl_api_test.cpp
)

add_executable(cumetal_thrust_api_test
    thrust_api_test.cpp
)

add_executable(cumetal_cucomplex_api_test
    cucomplex_api_test.cpp
)

add_executable(cumetal_cub_api_test
    cub_api_test.cpp
)

add_executable(cumetal_nvtx_api_test
    nvtx_api_test.cpp
)

add_executable(cumetal_thrust_iterators_test
    thrust_iterators_test.cpp
)

add_executable(cumetal_cub_extended_test
    cub_extended_test.cpp
)

add_executable(cumetal_curand_kernel_test
    curand_kernel_test.cpp
)

add_executable(cumetal_runtime_philox_offsets_test
    runtime_philox_offsets_test.cpp
)

add_executable(cumetal_cusparse_fp64_test
    cusparse_fp64_test.cpp
)

add_executable(cumetal_cusparse_spmv_conformance_test
    cusparse_spmv_conformance_test.cpp
)

add_executable(cumetal_cusparse_graph_capture_test
    cusparse_graph_capture_test.cpp
)

add_executable(cumetal_blas1_stride_test
    blas1_stride_test.cpp
)

add_executable(cumetal_cusparse_coo_test
    cusparse_coo_test.cpp
)

add_executable(cumetal_cub_partition_sort_test
    cub_partition_sort_test.cpp
)

add_executable(cumetal_cudnn_attention_test
    cudnn_attention_test.cpp
)

add_executable(cumetal_cusparse_spsv_test
    cusparse_spsv_test.cpp
)

add_executable(cumetal_cusolver_sparse_test
    cusolver_sparse_test.cpp
)

target_link_libraries(cumetal_runtime_vector_add_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_matrix_mul_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_matrix_mul_tiled_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_printf_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_dynamic_shared_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_struct_arg_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_barrier_order_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_cp_async_emul_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_warp_partial_mask_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_warp_mask_votes_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_warp_uniform_vote_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_warp_size_lane_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_stream_vector_add_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_metal_backend_cross_queue_fence_test
    PRIVATE
        cumetal_runtime
)

target_include_directories(cumetal_metal_backend_cross_queue_fence_test
    PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/metal_backend
        ${CMAKE_SOURCE_DIR}/runtime/api
)

target_link_libraries(cumetal_typed_constant_symbol_test
    PRIVATE
        cumetal_runtime
)

target_include_directories(cumetal_typed_constant_symbol_test
    PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/metal_backend
        ${CMAKE_SOURCE_DIR}/runtime/api
)

target_link_libraries(cumetal_typed_sgemm_2d_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_typed_flash_attention_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_typed_printf_test
    PRIVATE
        cumetal_runtime
)

target_include_directories(cumetal_typed_printf_test
    PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/metal_backend
        ${CMAKE_SOURCE_DIR}/runtime/api
)

target_link_libraries(cumetal_runtime_null_stream_sync_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_stream_per_thread_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_async_memops_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_event_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_stream_wait_event_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_stream_query_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_memcpy_kind_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_memcpy2d_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_symbol_memcpy_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_mem_get_info_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_host_alloc_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_pageable_memcpy_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_host_pointer_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_binary_archive_cache_test
    PRIVATE
        cumetal_runtime
)

target_include_directories(cumetal_binary_archive_cache_test
    PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/metal_backend
)

target_link_libraries(cumetal_runtime_stream_flags_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_stream_callback_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_properties_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_attribute_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_reset_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_flags_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_error_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_profiler_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_curand_uniform_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublas_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublas_blas1_metal_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublas_blas1_metal_bench
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublas_extended_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublas_device_pointer_table_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_misc_extended_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_extended_api_v2_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_extended_api_v3_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_extended_api_v4_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_extended_api_v5_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_extended_api_v6_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cufft_nd_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cufft_c2c_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cufft_z2z_batched_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cufft_blocking_stream_order_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_occupancy_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_limits_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_extended_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_proc_address_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_vector_add_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_null_stream_sync_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_matrix_mul_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_func_load_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_device_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_error_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_profiler_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_device_query_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_device_attribute_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_stream_flags_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_stream_per_thread_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_stream_callback_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_context_switch_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_context_requirements_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_nvrtc_compile_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_graph_user_object_test
    PRIVATE
        cumetal_runtime
)

target_compile_options(cumetal_graph_user_object_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_nvrtc_compile_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_link_libraries(cumetal_driver_async_memcpy_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_memset_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_raw_ptx_module_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_mem_get_info_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_mem_alloc_managed_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_vmm_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_host_alloc_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_host_pointer_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_module_load_data_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_kernel_params_bounds_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_nested_device_pointer_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_byval_aggregate_launch_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_byval_pointer_walk_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_stwo_compat_probe_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_module_load_data_ptx_test
    PRIVATE
        cumetal_runtime
        ${CUMETAL_LZ4_LIBRARY}
        ${CUMETAL_ZSTD_LIBRARY}
)
target_include_directories(cumetal_driver_module_load_data_ptx_test PRIVATE
    ${CUMETAL_LZ4_INCLUDE_DIR}
    ${CUMETAL_ZSTD_INCLUDE_DIR}
)

target_link_libraries(cumetal_driver_launch_extra_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_launch_extra_scalar_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_stream_wait_event_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_launch_host_func_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_attribute_ext_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_device_properties_ext_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_malloc_pitch_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_heap_auto_threshold_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_peer_access_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_stream_priority_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_cooperative_groups_grid_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_axpy_offset_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_atomic_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_typed_atomic_family_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_ptx_wmma_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_ptx_mma_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_ptx_ldmatrix_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_ptx_device_heap_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_ptx_ldmatrix_trans_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_atomic_minmax_agg_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_atomic_shared_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_warp_shuffle_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_warp_vote_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_fp16_ops_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_shared_reduce_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_grid_2d_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_grid_3d_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_fp64_ops_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_driver_jit_compiler_missing_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_rope_neox_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_private_array_dynamic_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_shared_memory_opt_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_wide_minmax_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_cooperative_launch_test
    PRIVATE
        cumetal_runtime
)

if(CUMETAL_ENABLE_CUDA_REGISTRATION)
    target_link_libraries(cumetal_runtime_registration_path_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_call_config_registration_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_registration_fatbin_ptx_test
        PRIVATE
            cumetal_runtime
            ${CUMETAL_LZ4_LIBRARY}
            ${CUMETAL_ZSTD_LIBRARY}
    )
    target_include_directories(cumetal_runtime_registration_fatbin_ptx_test PRIVATE
        ${CUMETAL_LZ4_INCLUDE_DIR}
        ${CUMETAL_ZSTD_INCLUDE_DIR}
    )

    target_link_libraries(cumetal_runtime_legacy_launch_registration_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_registration_fatbinary2_symbols_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_registration_helper_global_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_registration_loop_backedge_join_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_registration_var_symbol_test
        PRIVATE
            cumetal_runtime
    )

    target_link_libraries(cumetal_runtime_registration_printf_test
        PRIVATE
            cumetal_runtime
    )
endif()

target_link_libraries(cumetal_cusparse_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusolver_api_test
    PRIVATE
        cumetal_runtime
        "-framework Accelerate"
)

target_link_libraries(cumetal_cuda_graph_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_texture_surface_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_gl_interop_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_private_store_guard_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublaslt_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_async_mempool_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cudnn_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_nvml_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_library_provenance_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cufft_determinism_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_cupy_surface_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cublas_cupy_surface_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusolver_cupy_surface_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusparse_cupy_surface_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_nccl_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cucomplex_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cub_api_test
    PRIVATE
        cumetal_runtime
)

target_compile_options(cumetal_cub_api_test PRIVATE -Wall -Wextra -Wpedantic -std=c++17)

target_link_libraries(cumetal_nvtx_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_thrust_iterators_test
    PRIVATE
        cumetal_runtime
)

target_compile_options(cumetal_thrust_iterators_test PRIVATE -Wall -Wextra -Wpedantic -std=c++17)

target_link_libraries(cumetal_cub_extended_test
    PRIVATE
        cumetal_runtime
)

target_compile_options(cumetal_cub_extended_test PRIVATE -Wall -Wextra -Wpedantic -std=c++17)

target_link_libraries(cumetal_curand_kernel_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_runtime_philox_offsets_test PRIVATE cumetal_runtime)
target_compile_options(cumetal_runtime_philox_offsets_test PRIVATE -Wall -Wextra -Wpedantic)

target_link_libraries(cumetal_thrust_api_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusparse_fp64_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusparse_spmv_conformance_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusparse_graph_capture_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_blas1_stride_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusparse_coo_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cub_partition_sort_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cudnn_attention_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusparse_spsv_test
    PRIVATE
        cumetal_runtime
)

target_link_libraries(cumetal_cusolver_sparse_test
    PRIVATE
        cumetal_runtime
)

target_compile_options(cumetal_cusparse_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_cusolver_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_cuda_graph_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_texture_surface_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_gl_interop_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_cublaslt_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_async_mempool_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_cudnn_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_nvml_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_nccl_api_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(cumetal_thrust_api_test PRIVATE -Wall -Wextra -Wpedantic -std=c++17)

target_compile_options(cumetal_runtime_vector_add_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_matrix_mul_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_matrix_mul_tiled_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_printf_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_dynamic_shared_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_struct_arg_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_barrier_order_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_cp_async_emul_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_warp_partial_mask_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_warp_mask_votes_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_warp_uniform_vote_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_warp_size_lane_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_vector_add_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_metal_backend_cross_queue_fence_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_null_stream_sync_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_per_thread_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_async_memops_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_event_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_wait_event_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_query_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_memcpy_kind_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_memcpy2d_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_symbol_memcpy_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_mem_get_info_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_host_alloc_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_pageable_memcpy_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_host_pointer_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_flags_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_callback_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_properties_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_attribute_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_reset_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_flags_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_error_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_profiler_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_curand_uniform_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_cublas_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_cublas_blas1_metal_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_cublas_extended_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_cublas_device_pointer_table_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_misc_extended_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_extended_api_v2_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_extended_api_v3_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_extended_api_v4_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_extended_api_v5_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_extended_api_v6_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_cufft_c2c_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_cufft_nd_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_occupancy_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_limits_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_extended_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_proc_address_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_vector_add_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_null_stream_sync_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_matrix_mul_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_func_load_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_device_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_error_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_profiler_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_device_query_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_device_attribute_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_stream_flags_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_stream_per_thread_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_stream_callback_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_context_switch_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_context_requirements_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_async_memcpy_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_memset_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_mem_get_info_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_mem_alloc_managed_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_vmm_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_host_alloc_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_host_pointer_api_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_module_load_data_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_kernel_params_bounds_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_module_load_data_ptx_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_launch_extra_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_launch_extra_scalar_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_stream_wait_event_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_driver_launch_host_func_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_attribute_ext_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_device_properties_ext_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_malloc_pitch_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_heap_auto_threshold_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_peer_access_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_stream_priority_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_cooperative_groups_grid_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_axpy_offset_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_atomic_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_typed_atomic_family_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_ptx_wmma_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_ptx_mma_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_ptx_ldmatrix_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_ptx_device_heap_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_ptx_ldmatrix_trans_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_atomic_minmax_agg_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_atomic_shared_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_warp_shuffle_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_warp_vote_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_fp16_ops_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_shared_reduce_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_grid_2d_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_grid_3d_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_fp64_ops_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_rope_neox_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_private_array_dynamic_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_shared_memory_opt_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_wide_minmax_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_compile_options(cumetal_runtime_cooperative_launch_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

if(CUMETAL_ENABLE_CUDA_REGISTRATION)
    target_compile_options(cumetal_runtime_registration_path_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_call_config_registration_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_registration_fatbin_ptx_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_registration_helper_global_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_legacy_launch_registration_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_registration_fatbinary2_symbols_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_registration_var_symbol_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )

    target_compile_options(cumetal_runtime_registration_printf_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )
endif()

add_test(
    NAME functional_runtime_vector_add
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_vector_add_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_vector_add PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_vector_add_heap_alloc
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_vector_add_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(
    functional_runtime_vector_add_heap_alloc
    PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "CUMETAL_MTLHEAP_ALLOC=1;CUMETAL_MTLHEAP_CHUNK_BYTES=1048576"
)

add_test(
    NAME functional_runtime_vector_add_cu
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_cu_runtime_vector_add.sh
            $<TARGET_FILE:cumetalc>
            $<TARGET_FILE:cumetal_runtime_vector_add_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/vector_add.cu
            ${CMAKE_CURRENT_BINARY_DIR}/vector_add.from_cu.xcrun.metallib
)

set_tests_properties(functional_runtime_vector_add_cu PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_sample_vector_add
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_samples_vector_add.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_SOURCE_DIR}/samples/nativeLaunch/nativeLaunch.cu
            ${CMAKE_SOURCE_DIR}/samples/nativeLaunch/nativeLaunch.cpp
            ${CMAKE_SOURCE_DIR}/runtime/api
            $<TARGET_FILE_DIR:cumetal_runtime>
            ${CMAKE_CURRENT_BINARY_DIR}/sample_vector_add.from_cu.xcrun.metallib
            ${CMAKE_CURRENT_BINARY_DIR}/sample_vector_add
)

set_tests_properties(functional_sample_vector_add PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_matrix_mul
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_matrix_mul_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/matrix_mul.metal
            ${CMAKE_CURRENT_BINARY_DIR}/matrix_mul.metallib
)

set_tests_properties(functional_runtime_matrix_mul PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_matrix_mul_tiled
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_matrix_mul_tiled_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/matrix_mul_tiled.metal
            ${CMAKE_CURRENT_BINARY_DIR}/matrix_mul_tiled.metallib
)

set_tests_properties(functional_runtime_matrix_mul_tiled PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_printf
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_printf_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/printf_kernel.metal
            ${CMAKE_CURRENT_BINARY_DIR}/printf_kernel.metallib
)

set_tests_properties(functional_runtime_printf PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_dynamic_shared
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_dynamic_shared_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/dynamic_shared_reduce.metal
            ${CMAKE_CURRENT_BINARY_DIR}/dynamic_shared_reduce.metallib
)

set_tests_properties(functional_runtime_dynamic_shared PROPERTIES SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_STRICT_THREADGROUP_LIMIT=1")

add_test(
    NAME functional_runtime_struct_arg
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_struct_arg_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/struct_arg.metal
            ${CMAKE_CURRENT_BINARY_DIR}/struct_arg.metallib
)

set_tests_properties(functional_runtime_struct_arg PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_barrier_order
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_barrier_order_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/barrier_order.metal
            ${CMAKE_CURRENT_BINARY_DIR}/barrier_order.metallib
)

set_tests_properties(functional_runtime_barrier_order PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_cp_async_emul
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_cp_async_emul_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/cp_async_emul.metal
            ${CMAKE_CURRENT_BINARY_DIR}/cp_async_emul.metallib
)

set_tests_properties(functional_runtime_cp_async_emul PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_warp_partial_mask
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_warp_partial_mask_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/warp_partial_mask.metal
            ${CMAKE_CURRENT_BINARY_DIR}/warp_partial_mask.metallib
)

set_tests_properties(functional_runtime_warp_partial_mask PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_warp_mask_votes_cu
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_cuda_device_runtime.sh
            $<TARGET_FILE:cumetalc>
            $<TARGET_FILE:cumetal_runtime_warp_mask_votes_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/warp_mask_votes.cu
            ${CMAKE_CURRENT_BINARY_DIR}/warp_mask_votes.from_cu.xcrun.metallib
)

set_tests_properties(functional_runtime_warp_mask_votes_cu PROPERTIES SKIP_RETURN_CODE 77)

foreach(frontend direct ptx)
    add_test(
        NAME functional_typed_${frontend}_warp_uniform_vote
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_uniform_vote.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_warp_uniform_vote_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/warp_uniform_vote.cu
                ${CMAKE_CURRENT_BINARY_DIR}/warp_uniform_vote.${frontend}.metallib
                ${frontend}
    )
    set_tests_properties(functional_typed_${frontend}_warp_uniform_vote PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120 LABELS "gpu;functional")
endforeach()

add_test(
    NAME functional_runtime_warp_size_lane
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_warp_size_lane_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/warp_size_lane.metal
            ${CMAKE_CURRENT_BINARY_DIR}/warp_size_lane.metallib
)

set_tests_properties(functional_runtime_warp_size_lane PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_stream_vector_add
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_stream_vector_add_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_stream_vector_add PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_metal_backend_cross_queue_fence
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_metal_backend_cross_queue_fence_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_metal_backend_cross_queue_fence PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_null_stream_sync
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_null_stream_sync_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/stream_order.metal
            ${CMAKE_CURRENT_BINARY_DIR}/stream_order.metallib
)

set_tests_properties(functional_runtime_null_stream_sync PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_null_stream_sync_device_addresses
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_null_stream_sync_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/stream_order.metal
            ${CMAKE_CURRENT_BINARY_DIR}/stream_order.metallib
)

set_tests_properties(
    functional_runtime_null_stream_sync_device_addresses
    PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "CUMETAL_USE_METAL_DEVICE_ADDRESSES=1"
)

add_test(
    NAME functional_runtime_stream_per_thread
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_stream_per_thread_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_stream_per_thread PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_async_memops
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_async_memops_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_async_memops PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_event
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_event.py
            bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_event_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_event PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_stream_wait_event
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_stream_wait_event_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_stream_wait_event PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_stream_query
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_stream_query_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_stream_query PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_memcpy_kind
    COMMAND cumetal_runtime_memcpy_kind_test
)

add_test(
    NAME functional_runtime_memcpy2d
    COMMAND cumetal_runtime_memcpy2d_test
)


add_test(
    NAME functional_runtime_symbol_memcpy
    COMMAND cumetal_runtime_symbol_memcpy_test
)

add_test(
    NAME functional_runtime_mem_get_info
    COMMAND cumetal_runtime_mem_get_info_test
)

add_test(
    NAME functional_runtime_host_alloc
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_host_alloc_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_host_alloc PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_pageable_memcpy
    COMMAND $<TARGET_FILE:cumetal_runtime_pageable_memcpy_test>
)

set_tests_properties(functional_runtime_pageable_memcpy PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_host_pointer_api
    COMMAND cumetal_runtime_host_pointer_api_test
)

add_test(
    NAME functional_binary_archive_cache
    COMMAND cumetal_binary_archive_cache_test
)

add_test(
    NAME functional_runtime_stream_flags
    COMMAND cumetal_runtime_stream_flags_test
)

add_test(
    NAME functional_runtime_stream_callback
    COMMAND cumetal_runtime_stream_callback_test
)

add_test(
    NAME functional_runtime_device_api
    COMMAND cumetal_runtime_device_api_test
)

add_test(
    NAME functional_runtime_device_properties
    COMMAND cumetal_runtime_device_properties_test
)

add_test(
    NAME functional_runtime_device_attribute
    COMMAND cumetal_runtime_device_attribute_test
)

add_test(
    NAME functional_runtime_device_reset
    COMMAND cumetal_runtime_device_reset_test
)

add_test(
    NAME functional_runtime_device_flags
    COMMAND cumetal_runtime_device_flags_test
)

add_test(
    NAME functional_runtime_error_api
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_error_api_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_error_api PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_profiler_api
    COMMAND cumetal_runtime_profiler_api_test
)

add_test(
    NAME functional_curand_uniform
    COMMAND cumetal_curand_uniform_test
)

add_test(
    NAME functional_cublas_api
    COMMAND cumetal_cublas_api_test
)

# Runs the binary on both paths. The wrapper, not the binary, is the test:
# the GPU path may decline and fall back, so a green binary alone would not
# show that the Metal kernels ran at all.
add_test(
    NAME functional_cublas_blas1_metal
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_cublas_blas1_metal.sh
            $<TARGET_FILE:cumetal_cublas_blas1_metal_test>
)

add_test(
    NAME functional_cublas_extended_api
    COMMAND cumetal_cublas_extended_api_test
)

add_test(
    NAME functional_cublas_device_pointer_table
    COMMAND cumetal_cublas_device_pointer_table_test
)
set_tests_properties(functional_cublas_device_pointer_table PROPERTIES
    ENVIRONMENT "CUMETAL_USE_METAL_DEVICE_ADDRESSES=1"
)

add_test(
    NAME functional_misc_extended_api
    COMMAND cumetal_misc_extended_api_test
)

add_test(
    NAME functional_extended_api_v2
    COMMAND cumetal_extended_api_v2_test
)

add_test(
    NAME functional_extended_api_v3
    COMMAND cumetal_extended_api_v3_test
)

add_test(
    NAME functional_extended_api_v4
    COMMAND cumetal_extended_api_v4_test
)

add_test(
    NAME functional_extended_api_v5
    COMMAND cumetal_extended_api_v5_test
)

add_test(
    NAME functional_extended_api_v6
    COMMAND cumetal_extended_api_v6_test
)

add_test(
    NAME functional_cufft_c2c
    COMMAND cumetal_cufft_c2c_test
)

add_test(
    NAME functional_cufft_nd
    COMMAND cumetal_cufft_nd_test
)

# The same checks with every transform forced onto Metal. Without this the
# routing threshold decides which implementation the test covers, so most of the
# cases would only ever exercise the CPU one and a broken GPU kernel would show
# up first in GROMACS rather than here.
add_test(
    NAME functional_cufft_nd_metal
    COMMAND cumetal_cufft_nd_test
)
set_tests_properties(
    functional_cufft_nd_metal
    PROPERTIES ENVIRONMENT "CUMETAL_FFT_METAL=1"
)

add_test(
    NAME functional_cufft_z2z_batched
    COMMAND cumetal_cufft_z2z_batched_test
)

# Device pointers are GPU addresses in this mode; the CPU transform crashed
# dereferencing one (LAMMPS PPPM through FFT_KOKKOS=CUFFT).
add_test(
    NAME functional_cufft_z2z_batched_device_addresses
    COMMAND cumetal_cufft_z2z_batched_test
)
set_tests_properties(
    functional_cufft_z2z_batched_device_addresses
    PROPERTIES ENVIRONMENT "CUMETAL_USE_METAL_DEVICE_ADDRESSES=1"
)

add_test(
    NAME functional_cufft_blocking_stream_order
    COMMAND cumetal_cufft_blocking_stream_order_test
)

add_test(
    NAME functional_runtime_occupancy
    COMMAND cumetal_runtime_occupancy_test
)

add_test(
    NAME functional_runtime_device_limits
    COMMAND cumetal_runtime_device_limits_test
)

add_test(
    NAME functional_driver_extended_api
    COMMAND cumetal_driver_extended_api_test
)

add_test(
    NAME functional_driver_proc_address
    COMMAND cumetal_driver_proc_address_test
)

add_test(
    NAME functional_driver_vector_add
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_vector_add_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_vector_add PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_null_stream_sync
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_driver_null_stream_sync_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/stream_order.metal
            ${CMAKE_CURRENT_BINARY_DIR}/stream_order.metallib
)

set_tests_properties(functional_driver_null_stream_sync PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_matrix_mul
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_driver_matrix_mul_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/matrix_mul.metal
            ${CMAKE_CURRENT_BINARY_DIR}/driver_matrix_mul.metallib
)

set_tests_properties(functional_driver_matrix_mul PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_func_load
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_driver_func_load_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/matrix_mul.metal
            ${CMAKE_CURRENT_BINARY_DIR}/driver_func_load.metallib
)

set_tests_properties(functional_driver_func_load PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_device_api
    COMMAND cumetal_driver_device_api_test
)

add_test(
    NAME functional_driver_error_api
    COMMAND cumetal_driver_error_api_test
)

add_test(
    NAME functional_driver_profiler_api
    COMMAND cumetal_driver_profiler_api_test
)

add_test(
    NAME functional_driver_device_query
    COMMAND cumetal_driver_device_query_test
)

add_test(
    NAME functional_driver_device_attribute
    COMMAND cumetal_driver_device_attribute_test
)

add_test(
    NAME functional_driver_stream_flags
    COMMAND cumetal_driver_stream_flags_test
)

add_test(
    NAME functional_driver_stream_per_thread
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_stream_per_thread_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_stream_per_thread PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_stream_callback
    COMMAND cumetal_driver_stream_callback_test
)

add_test(
    NAME functional_driver_launch_host_func
    COMMAND cumetal_driver_launch_host_func_test
)

add_test(
    NAME functional_runtime_device_attribute_ext
    COMMAND cumetal_runtime_device_attribute_ext_test
)

add_test(
    NAME functional_runtime_device_properties_ext
    COMMAND cumetal_runtime_device_properties_ext_test
)

add_test(
    NAME functional_runtime_malloc_pitch
    COMMAND cumetal_runtime_malloc_pitch_test
)

# heap auto-threshold: lower threshold to 64 KiB so the 128 KiB allocation uses heap.
add_test(
    NAME functional_runtime_heap_auto_threshold
    COMMAND cumetal_runtime_heap_auto_threshold_test
)
set_tests_properties(functional_runtime_heap_auto_threshold
    PROPERTIES ENVIRONMENT "CUMETAL_MTLHEAP_THRESHOLD_BYTES=65536"
)

# heap disabled: CUMETAL_MTLHEAP_ALLOC=0 must not crash even for large allocations.
add_test(
    NAME functional_runtime_heap_disabled
    COMMAND cumetal_runtime_heap_auto_threshold_test
)
set_tests_properties(functional_runtime_heap_disabled
    PROPERTIES ENVIRONMENT "CUMETAL_MTLHEAP_ALLOC=0"
)

add_test(
    NAME functional_runtime_peer_access
    COMMAND cumetal_runtime_peer_access_test
)

add_test(
    NAME functional_runtime_stream_priority
    COMMAND cumetal_runtime_stream_priority_test
)

add_test(
    NAME functional_runtime_cooperative_groups_grid
    COMMAND cumetal_runtime_cooperative_groups_grid_test
)

add_test(
    NAME functional_driver_context_switch
    COMMAND cumetal_driver_context_switch_test
)

add_test(
    NAME functional_driver_context_requirements
    COMMAND cumetal_driver_context_requirements_test
)

add_test(
    NAME functional_graph_user_object
    COMMAND cumetal_graph_user_object_test
)

add_test(
    NAME functional_nvrtc_compile
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_nvrtc_compile.sh
            $<TARGET_FILE:cumetal_nvrtc_compile_test>
            $<TARGET_FILE:cumetalc>
)

set_tests_properties(functional_nvrtc_compile PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

add_test(
    NAME functional_driver_async_memcpy
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_async_memcpy_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_async_memcpy PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_memset
    COMMAND cumetal_driver_memset_test
)

# #222: raw PTX through the driver API -- a two-entry FP32 module, a mixed
# FP32/FP64/static-shared module, a module above the old 1 MiB direct-PTX
# bound, CUDA_ERROR_INVALID_PTX and CUDA_ERROR_NOT_FOUND -- on the default
# backend, strict typed, and the legacy lowering (one metallib per entry; it
# refuses binary64 memory access).
foreach(raw_ptx_backend IN ITEMS default cumetal-ir legacy)
    add_test(
        NAME functional_driver_raw_ptx_module_${raw_ptx_backend}
        COMMAND cumetal_driver_raw_ptx_module_test
    )
    if(NOT raw_ptx_backend STREQUAL "default")
        set_tests_properties(functional_driver_raw_ptx_module_${raw_ptx_backend}
            PROPERTIES ENVIRONMENT "CUMETAL_PTX_BACKEND=${raw_ptx_backend}")
    endif()
endforeach()

add_test(
    NAME functional_driver_mem_get_info
    COMMAND cumetal_driver_mem_get_info_test
)

add_test(
    NAME functional_driver_mem_alloc_managed
    COMMAND cumetal_driver_mem_alloc_managed_test
)

add_test(
    NAME functional_driver_vmm
    COMMAND cumetal_driver_vmm_test
)

add_test(
    NAME functional_driver_host_alloc
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_host_alloc_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_host_alloc PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_host_pointer_api
    COMMAND cumetal_driver_host_pointer_api_test
)

add_test(
    NAME functional_driver_module_load_data
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_module_load_data_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_module_load_data PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_kernel_params_bounds
    COMMAND cumetal_driver_kernel_params_bounds_test
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.experimental.metallib
)
set_tests_properties(functional_driver_kernel_params_bounds PROPERTIES
    DEPENDS unit_metallib_parser)

add_test(
    NAME functional_nested_device_pointer
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_nested_device_pointer.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/nested_device_pointer.cu
            $<TARGET_FILE:cumetal_nested_device_pointer_test>
            ${CMAKE_CURRENT_BINARY_DIR}/nested_device_pointer.metallib
)
set_tests_properties(functional_nested_device_pointer PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_byval_aggregate_launch
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_byval_aggregate_launch.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/byval_aggregate_launch.cu
            $<TARGET_FILE:cumetal_byval_aggregate_launch_test>
            ${CMAKE_CURRENT_BINARY_DIR}/byval_aggregate_launch.metallib
)
set_tests_properties(functional_byval_aggregate_launch PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_byval_pointer_walk
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_byval_pointer_walk.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/byval_pointer_walk.cu
            $<TARGET_FILE:cumetal_byval_pointer_walk_test>
)
set_tests_properties(functional_byval_pointer_walk PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 120 LABELS "gpu;functional")

foreach(frontend ptx direct)
    add_test(
        NAME functional_stwo_compat_probe_${frontend}
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_stwo_compat_probe.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/stwo_compat_probe.cu
                $<TARGET_FILE:cumetal_stwo_compat_probe_test>
                ${frontend}
    )
    set_tests_properties(functional_stwo_compat_probe_${frontend} PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120 LABELS "gpu;functional")
endforeach()

add_test(
    NAME functional_non_finite_constants
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/non_finite_constants.cu
            ${CMAKE_CURRENT_BINARY_DIR}/non_finite_constants
)
set_tests_properties(functional_non_finite_constants PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 120)

# roundf's LLVM intrinsic can survive metallib emission yet fail when Metal
# creates its pipeline. Require a real dispatch and exact edge-case results.
foreach(roundf_backend IN ITEMS legacy cumetal-ir)
    string(REPLACE "-" "_" roundf_suffix "${roundf_backend}")
    set(roundf_test "functional_roundf_edges_${roundf_suffix}")
    add_test(
        NAME ${roundf_test}
        COMMAND bash
            ${CMAKE_SOURCE_DIR}/tests/functional/run_roundf_edges.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
            ../functional/fixtures
            roundf_edges.cu
            roundf_edges_${roundf_suffix}
            "PASS: roundf ties, neighbors, signed zero, infinities and NaN on Apple GPU"
    )
    set_tests_properties(${roundf_test} PROPERTIES
        SKIP_RETURN_CODE 77
        RUN_SERIAL TRUE
        TIMEOUT 120
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=${roundf_backend}"
    )
endforeach()

# The PTX corpus covers fp64_division_domain under the JIT; this is the native
# source-first build of the same bitwise conformance probe. The FP64 mode is a
# compile-time choice here, so it is passed to cumetalc rather than the runtime.
add_test(
    NAME functional_fp64_division_domain_native
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_SOURCE_DIR}/tests/cuda_projects/fp64/fp64_division_domain.cu
            ${CMAKE_CURRENT_BINARY_DIR}/fp64_division_domain_native
            --backend=cumetal-ir
            --fp64=ieee64
            "--expect-output=PASS: ieee64 division matches host binary64 bitwise over the domain"
)
set_tests_properties(functional_fp64_division_domain_native PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

add_test(
    NAME functional_native_internal_linkage_kernels
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/internal_linkage_kernels.cu
            ${CMAKE_CURRENT_BINARY_DIR}/native_internal_linkage_kernels
            "--expect-output=PASS: internal-linkage kernels"
)
set_tests_properties(functional_native_internal_linkage_kernels PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_native_multi_unit
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_native_multi_unit.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/native_units
            ${CMAKE_CURRENT_BINARY_DIR}/native_multi_unit
)
set_tests_properties(functional_native_multi_unit PROPERTIES
    SKIP_RETURN_CODE 77 ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

add_test(
    NAME functional_texture_descriptor_device
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/texture_descriptor_probe.cu
            ${CMAKE_CURRENT_BINARY_DIR}/texture_descriptor_device
)
set_tests_properties(functional_texture_descriptor_device PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_texture_sampling_semantics
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/texture_sampling_semantics.cu
            ${CMAKE_CURRENT_BINARY_DIR}/texture_sampling_semantics
)
set_tests_properties(functional_texture_sampling_semantics PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_texture_helper_call
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/texture_helper_call.cu
            ${CMAKE_CURRENT_BINARY_DIR}/texture_helper_call
)
set_tests_properties(functional_texture_helper_call PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_memcpy2d_device_synchronization
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/memcpy2d_sync_probe.cu
            ${CMAKE_CURRENT_BINARY_DIR}/memcpy2d_device_synchronization
)
set_tests_properties(functional_memcpy2d_device_synchronization PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_nested_pointer_relocation
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/runtime_nested_pointer_probe.cu
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_nested_pointer_relocation
)
set_tests_properties(functional_runtime_nested_pointer_relocation PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_device_clock
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/device_clock_probe.cu
            ${CMAKE_CURRENT_BINARY_DIR}/device_clock_probe
)
set_tests_properties(functional_device_clock PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_cooperative_grid_barrier
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/cooperative_grid_barrier_probe.cu
            ${CMAKE_CURRENT_BINARY_DIR}/cooperative_grid_barrier_probe
)
set_tests_properties(functional_cooperative_grid_barrier PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)

add_test(
    NAME functional_cooperative_grid_barrier_stress
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/cooperative_grid_barrier_stress.cu
            ${CMAKE_CURRENT_BINARY_DIR}/cooperative_grid_barrier_stress
)
set_tests_properties(functional_cooperative_grid_barrier_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

# The same grid barrier through the legacy PTX->LLVM lowering.
add_test(
    NAME functional_cooperative_grid_barrier_legacy
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/cooperative_grid_barrier_probe.cu
            ${CMAKE_CURRENT_BINARY_DIR}/cooperative_grid_barrier_probe_legacy
            --backend=legacy
)
set_tests_properties(functional_cooperative_grid_barrier_legacy PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)

# A grid sync one threadgroup never reaches ends in cudaErrorLaunchTimeout from
# the watchdog (cumetal::abi::kGridSyncSpinBudget, about 6-8 s on an M4 Pro)
# instead of hanging the host (#175), on both lowerings.
add_test(
    NAME functional_cooperative_grid_barrier_timeout
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_grid_sync_timeout.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/cooperative_grid_barrier_timeout.cu
            ${CMAKE_CURRENT_BINARY_DIR}/cooperative_grid_barrier_timeout
)
add_test(
    NAME functional_cooperative_grid_barrier_timeout_legacy
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_grid_sync_timeout.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/cooperative_grid_barrier_timeout.cu
            ${CMAKE_CURRENT_BINARY_DIR}/cooperative_grid_barrier_timeout_legacy
            --backend=legacy
)
set_tests_properties(
    functional_cooperative_grid_barrier_timeout
    functional_cooperative_grid_barrier_timeout_legacy
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60 RUN_SERIAL TRUE)

add_test(
    NAME functional_driver_module_load_data_ptx
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_driver_module_load_data_ptx.sh
            $<TARGET_FILE:cumetal_driver_module_load_data_ptx_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/vector_add.ptx
            1
)

set_tests_properties(functional_driver_module_load_data_ptx PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_launch_extra
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_launch_extra_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_launch_extra PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_cumetalc_ptx_aggregate_abi
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_ptx_aggregate_abi.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/aggregate_param.ptx
            ${CMAKE_CURRENT_BINARY_DIR}/aggregate_param.metallib
)
set_tests_properties(functional_cumetalc_ptx_aggregate_abi PROPERTIES
    SKIP_RETURN_CODE 77)

# Checks emitted metadata without an offline Metal toolchain or GPU.
add_test(NAME functional_ptx_msl_abi
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_msl_abi.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/vector_add.ptx)

if(APPLE)
    add_test(NAME functional_ptx_address_cancellation
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_address_cancellation.py ${CMAKE_BINARY_DIR})
    # Eight children each own a 90-second deadline and process-group cleanup.
    set_tests_properties(functional_ptx_address_cancellation PROPERTIES TIMEOUT 800)
    add_test(NAME functional_ptx_address_alignment
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_address_alignment.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_address_alignment PROPERTIES TIMEOUT 500)
    add_test(NAME functional_ptx_memory_ranges
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_memory_ranges.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_memory_ranges PROPERTIES TIMEOUT 600)
    add_test(NAME functional_ptx_pointer_cell_refinement
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_pointer_cell_refinement.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_pointer_cell_refinement PROPERTIES TIMEOUT 300)
    add_test(NAME functional_ptx_vector_pointer_lanes
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_vector_pointer_lanes.py ${CMAKE_BINARY_DIR})
    # Seventeen numerical children (90 s each) and 24 compile-only refusals (45 s).
    set_tests_properties(functional_ptx_vector_pointer_lanes PROPERTIES TIMEOUT 2700)
    add_test(NAME functional_ptx_reused_local_cells
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_reused_local_cells.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_reused_local_cells PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_helper_record_fields
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_helper_record_fields.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_helper_record_fields PROPERTIES TIMEOUT 1200)
    add_test(NAME functional_ptx_bit_counts COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_bit_counts.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_bit_counts PROPERTIES TIMEOUT 120)
    add_test(NAME functional_ptx_call_write_footprints
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_call_write_footprints.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_call_write_footprints PROPERTIES TIMEOUT 600)
    add_test(NAME functional_ptx_cvt_storage
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_cvt_storage.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_cvt_storage PROPERTIES TIMEOUT 2400)
    add_test(NAME functional_ptx_float_integer
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_float_integer.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_float_integer PROPERTIES TIMEOUT 600)
    add_test(NAME functional_ptx_pointer_record_fields
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_pointer_record_fields.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_pointer_record_fields PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_out_of_order_parameters
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_out_of_order_parameters.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_out_of_order_parameters PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_pointer_literal_select
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_pointer_literal_select.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_pointer_literal_select PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_loaded_pointer_values
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_loaded_pointer_values.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_loaded_pointer_values PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_live_predicate_facts
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_live_predicate_facts.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_live_predicate_facts PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_equivalent_expressions
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_equivalent_expressions.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_equivalent_expressions PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_caller_predicate
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_caller_predicate.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_caller_predicate PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_select_comparisons
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_select_comparisons.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_select_comparisons PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_unobserved_copies
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_unobserved_copies.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_unobserved_copies PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_repeated_relation
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_repeated_relation.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_repeated_relation PROPERTIES TIMEOUT 180)
    add_test(NAME functional_ptx_repeated_predicate
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_repeated_predicate.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_repeated_predicate PROPERTIES TIMEOUT 120)
    add_test(NAME functional_ptx_trivial_block_arguments
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trivial_block_arguments.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_trivial_block_arguments PROPERTIES TIMEOUT 120)
    add_test(NAME functional_ptx_readonly_table_calls
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_readonly_table_calls.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_readonly_table_calls PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_constant_predicate
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_constant_predicate.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_constant_predicate PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_empty_slice_guards
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_empty_slice_guards.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_empty_slice_guards PROPERTIES TIMEOUT 900)

    add_test(NAME functional_ptx_scalar_zero_guards
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_scalar_zero_guards.py ${CMAKE_BINARY_DIR})
    # Each of sixteen numerical children owns a 90-second deadline; rejection
    # controls have separate 30-second compiler-only deadlines.
    set_tests_properties(functional_ptx_scalar_zero_guards PROPERTIES TIMEOUT 3300)

    add_test(NAME functional_ptx_deep_guarded_payload
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_deep_guarded_payload.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_deep_guarded_payload PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_masked_optional_payload
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_masked_optional_payload.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_masked_optional_payload PROPERTIES TIMEOUT 240)

    add_test(NAME functional_ptx_null_edges
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_null_edges.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_null_edges PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_register_reuse
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_register_reuse.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_register_reuse PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_promoted_global
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_promoted_global.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_promoted_global PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_indexed_helper
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_indexed_helper.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_indexed_helper PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_driver_device_global
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_driver_device_global.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_driver_device_global
        PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

    # #219: Rust-CUDA private globals in helpers, raw symbol address operands
    # and integer-carried addresses, run on the GPU with exact references.
    add_test(NAME functional_ptx_symbol_operands
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_symbol_operands.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_symbol_operands
        PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

    add_test(NAME functional_ptx_commuted_pointer
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_commuted_pointer.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_commuted_pointer PROPERTIES TIMEOUT 120)

    foreach(emit IN ITEMS msl metallib)
        add_test(NAME functional_ptx_typed_abi_${emit}
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_typed_abi.py ${CMAKE_BINARY_DIR} ${emit})
        set_tests_properties(functional_ptx_typed_abi_${emit} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()

    add_test(NAME functional_ptx_discarded_halves
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_discarded_halves.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_discarded_halves PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_narrow_pack
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_narrow_pack.py ${CMAKE_BINARY_DIR})
    # Twelve GPU children have 90-second deadlines; 44 rejections compile only.
    set_tests_properties(functional_ptx_narrow_pack PROPERTIES TIMEOUT 2600)

    add_test(NAME functional_ptx_packed_loop
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_packed_loop.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_packed_loop PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_store_provenance
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_store_provenance.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_store_provenance PROPERTIES TIMEOUT 120)

    add_test(NAME functional_ptx_pointers
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_pointers.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_pointers PROPERTIES TIMEOUT 120)
    add_test(NAME functional_ptx_provenance
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_provenance.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_provenance PROPERTIES TIMEOUT 45)
    add_executable(cumetal_trap_binding_test trap_binding_test.cpp)
    target_link_libraries(cumetal_trap_binding_test PRIVATE cumetal_runtime)
    add_test(NAME functional_ptx_trap_reporting
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_reporting.py ${CMAKE_BINARY_DIR})
    add_test(NAME functional_ptx_block_dimension_assert
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_block_dimension_assert.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_block_dimension_assert PROPERTIES TIMEOUT 45)
    add_test(NAME functional_ptx_scalar_zero_join
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_scalar_zero_join.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_scalar_zero_join PROPERTIES TIMEOUT 45)
    add_test(NAME functional_ptx_assert_reporting
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_reporting.py ${CMAKE_BINARY_DIR} --assert)
    set_tests_properties(functional_ptx_assert_reporting PROPERTIES TIMEOUT 45)
    add_test(NAME functional_ptx_trap_reporting_trace
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_reporting.py ${CMAKE_BINARY_DIR} --trace)
    add_test(NAME functional_ptx_generic_address_joins
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_generic_address_joins.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_generic_address_joins PROPERTIES TIMEOUT 60)
    add_test(NAME functional_ptx_trap_barrier
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_barrier.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_trap_barrier PROPERTIES TIMEOUT 60)
    add_test(NAME functional_ptx_loop_terminal_exit_barrier
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_loop_terminal_exit_barrier.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_loop_terminal_exit_barrier PROPERTIES TIMEOUT 60)
    add_test(NAME functional_ptx_trap_calls
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_reporting.py ${CMAKE_BINARY_DIR} --calls)
    add_test(NAME functional_ptx_trap_calls_trace
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_reporting.py ${CMAKE_BINARY_DIR} --calls --trace)
    add_test(NAME functional_ptx_trap_call_values
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_trap_call_values.py ${CMAKE_BINARY_DIR})
    set_tests_properties(functional_ptx_trap_reporting functional_ptx_trap_reporting_trace
        functional_ptx_trap_calls functional_ptx_trap_calls_trace functional_ptx_trap_call_values
        PROPERTIES TIMEOUT 45)
    foreach(guard_case guarded_self_select bounded_self_select guarded_load)
        add_test(NAME functional_ptx_${guard_case}
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_guarded_paths.py
                    ${CMAKE_BINARY_DIR} ${guard_case})
        set_tests_properties(functional_ptx_${guard_case} PROPERTIES TIMEOUT 120)
    endforeach()
    foreach(tail_case scalar local)
        add_test(NAME functional_ptx_${tail_case}_tail_calls
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_tail_calls.py
                    ${CMAKE_BINARY_DIR} ${tail_case})
        set_tests_properties(functional_ptx_${tail_case}_tail_calls PROPERTIES TIMEOUT 120)
    endforeach()
    foreach(arithmetic_case integer_minmax mul_hi_64)
        add_test(NAME functional_ptx_${arithmetic_case}
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_integer_arithmetic.py
                    ${CMAKE_BINARY_DIR} ${arithmetic_case})
        set_tests_properties(functional_ptx_${arithmetic_case} PROPERTIES TIMEOUT 120)
    endforeach()
    foreach(bit_case bit_permutation bit_insert tuple_move logic3)
        add_test(NAME functional_ptx_${bit_case}
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_bit_ops.py
                    ${CMAKE_BINARY_DIR} ${bit_case})
        set_tests_properties(functional_ptx_${bit_case} PROPERTIES TIMEOUT 120)
    endforeach()
    foreach(encoding byte typed)
        add_test(NAME functional_ptx_table_${encoding}
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_relocated_table.py
                    ${CMAKE_BINARY_DIR} ${encoding})
        set_tests_properties(functional_ptx_table_${encoding} PROPERTIES TIMEOUT 120)
    endforeach()
    foreach(width_case widening conversions parameters stores loads)
        add_test(NAME functional_ptx_width_${width_case}
            COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_integer_widths.py
                    ${CMAKE_BINARY_DIR} ${width_case})
        set_tests_properties(functional_ptx_width_${width_case} PROPERTIES TIMEOUT 120)
    endforeach()
endif()

add_test(
    NAME functional_driver_launch_extra_scalar
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_driver_launch_extra_scalar_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/matrix_mul_scalar.metal
            ${CMAKE_CURRENT_BINARY_DIR}/matrix_mul_scalar.metallib
)

set_tests_properties(functional_driver_launch_extra_scalar PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_driver_stream_wait_event
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_driver_stream_wait_event_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_driver_stream_wait_event PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_axpy_offset
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_axpy_offset_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/axpy.metal
            ${CMAKE_CURRENT_BINARY_DIR}/axpy.metallib
)

set_tests_properties(functional_runtime_axpy_offset PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_atomic
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_atomic_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/atomic_inc.metal
            ${CMAKE_CURRENT_BINARY_DIR}/atomic_inc.metallib
)

set_tests_properties(functional_runtime_atomic PROPERTIES SKIP_RETURN_CODE 77)

foreach(frontend IN ITEMS direct ptx)
    foreach(mode IN ITEMS device system)
        if(mode STREQUAL "device")
            set(atomic_source
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/device_sync_primitives/device_sync_primitives.cu)
        else()
            set(atomic_source
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/system_atomics/system_atomics.cu)
        endif()
        add_test(
            NAME functional_typed_${frontend}_${mode}_atomics
            COMMAND bash
                    ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_typed_atomic_runtime.sh
                    $<TARGET_FILE:cumetalc>
                    $<TARGET_FILE:cumetal_runtime_typed_atomic_family_test>
                    ${atomic_source}
                    ${CMAKE_CURRENT_BINARY_DIR}/typed-${frontend}-${mode}-atomics.metallib
                    ${frontend}
                    ${mode}
        )
        set_tests_properties(
            functional_typed_${frontend}_${mode}_atomics
            PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
    endforeach()
endforeach()

add_test(
    NAME functional_typed_direct_constant_symbol
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_typed_constant_symbol.sh
            $<TARGET_FILE:cumetalc>
            $<TARGET_FILE:cumetal_typed_constant_symbol_test>
            ${CMAKE_SOURCE_DIR}/tests/cuda_projects/constant_symbol/constant_symbol.cu
            ${CMAKE_CURRENT_BINARY_DIR}/typed-direct-constant-symbol.metallib
)
set_tests_properties(functional_typed_direct_constant_symbol
    PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

add_test(
    NAME functional_typed_direct_sgemm_2d
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_typed_sgemm_2d.sh
            $<TARGET_FILE:cumetalc>
            $<TARGET_FILE:cumetal_typed_sgemm_2d_test>
            ${CMAKE_SOURCE_DIR}/tests/cuda_projects/sgemm/sgemm_2d.cu
            ${CMAKE_CURRENT_BINARY_DIR}/typed-direct-sgemm-2d.metallib
)
set_tests_properties(functional_typed_direct_sgemm_2d
    PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

add_test(
    NAME functional_typed_direct_flash_attention
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_typed_flash_attention.sh
            $<TARGET_FILE:cumetalc>
            $<TARGET_FILE:cumetal_typed_flash_attention_test>
            ${CMAKE_SOURCE_DIR}/tests/cuda_projects/flash_attn/flash_standalone.cu
            ${CMAKE_CURRENT_BINARY_DIR}/typed-direct-flash-attention.metallib
)
set_tests_properties(functional_typed_direct_flash_attention
    PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)

foreach(frontend IN ITEMS direct ptx)
    add_test(
        NAME functional_typed_${frontend}_device_printf
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_typed_printf.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_typed_printf_test>
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/device_printf_clang/device_printf_clang.cu
                ${CMAKE_CURRENT_BINARY_DIR}/typed-${frontend}-device-printf.metallib
                ${frontend}
    )
    set_tests_properties(functional_typed_${frontend}_device_printf
        PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
endforeach()

foreach(frontend IN ITEMS direct ptx)
    add_test(
        NAME functional_typed_${frontend}_fence
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_typed_atomic_runtime.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_typed_atomic_family_test>
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/device_sync_primitives/device_sync_primitives.cu
                ${CMAKE_CURRENT_BINARY_DIR}/typed-${frontend}-fence.metallib
                ${frontend}
                fence
                _Z18threadfence_kernelPi
    )
    set_tests_properties(
        functional_typed_${frontend}_fence
        PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 120)
endforeach()

add_test(
    NAME functional_runtime_atomic_shared
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_atomic_shared_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/atomic_shared.metal
            ${CMAKE_CURRENT_BINARY_DIR}/atomic_shared.metallib
)

set_tests_properties(functional_runtime_atomic_shared PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_warp_shuffle
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_warp_shuffle_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/warp_shuffle.metal
            ${CMAKE_CURRENT_BINARY_DIR}/warp_shuffle.metallib
)

set_tests_properties(functional_runtime_warp_shuffle PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_warp_vote
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_warp_vote_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/warp_vote.metal
            ${CMAKE_CURRENT_BINARY_DIR}/warp_vote.metallib
)

set_tests_properties(functional_runtime_warp_vote PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_fp16_ops
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_fp16_ops_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/fp16_ops.metal
            ${CMAKE_CURRENT_BINARY_DIR}/fp16_ops.metallib
)

set_tests_properties(functional_runtime_fp16_ops PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_shared_reduce
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_shared_reduce_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/shared_reduce.metal
            ${CMAKE_CURRENT_BINARY_DIR}/shared_reduce.metallib
)

set_tests_properties(functional_runtime_shared_reduce PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_grid_2d
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_grid_2d_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/grid_2d.metal
            ${CMAKE_CURRENT_BINARY_DIR}/grid_2d.metallib
)

set_tests_properties(functional_runtime_grid_2d PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_grid_3d
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_axpy.sh
            $<TARGET_FILE:cumetal_runtime_grid_3d_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/grid_3d.metal
            ${CMAKE_CURRENT_BINARY_DIR}/grid_3d.metallib
)

set_tests_properties(functional_runtime_grid_3d PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_fp64_ops
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_driver_module_load_data_ptx.sh
            $<TARGET_FILE:cumetal_runtime_fp64_ops_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/fp64_mul_add.ptx
)

set_tests_properties(functional_runtime_fp64_ops PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_fp64_libdevice_warning
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_fp64_libdevice_warning.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(functional_runtime_fp64_libdevice_warning PROPERTIES
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

add_test(
    NAME functional_fp64_vf64_math_nvvm
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_fp64_vf64_math_nvvm.sh
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(functional_fp64_vf64_math_nvvm PROPERTIES
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

add_test(
    NAME functional_fp64_hypot_wide48_nvvm
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_fp64_vf64_math_nvvm.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR} wide48
)
set_tests_properties(functional_fp64_hypot_wide48_nvvm PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

add_test(
    NAME functional_fmad_flag
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_fmad_flag.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(functional_fmad_flag PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

# VF64 support must give the same bits under any user float math flags; the
# user's --use_fast_math / -fmad still apply to user code (see the script).
add_test(
    NAME functional_fp64_math_flag_invariance
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_fp64_math_flag_invariance.sh
        ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(functional_fp64_math_flag_invariance PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
    ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

add_test(
    NAME functional_driver_jit_compiler_missing
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_driver_jit_compiler_missing.sh
            $<TARGET_FILE:cumetal_driver_jit_compiler_missing_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/fp64_mul_add.ptx
)

add_test(
    NAME functional_runtime_rope_neox
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_driver_module_load_data_ptx.sh
            $<TARGET_FILE:cumetal_runtime_rope_neox_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/rope_neox.ptx
)

set_tests_properties(functional_runtime_rope_neox PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_ENABLE_WORKLOAD_SPECIALIZATIONS=1"
)

add_test(
    NAME functional_runtime_private_array_dynamic
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_fatbin_ptx.sh
            $<TARGET_FILE:cumetal_runtime_private_array_dynamic_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/dyn_hist.ptx
)

set_tests_properties(functional_runtime_private_array_dynamic PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_PTX_BACKEND=cumetal-ir"
)

add_test(
    NAME functional_runtime_shared_memory_opt
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_fatbin_ptx.sh
            $<TARGET_FILE:cumetal_runtime_shared_memory_opt_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/shared_memory_opt.ptx
)

set_tests_properties(functional_runtime_shared_memory_opt PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_PTX_BACKEND=cumetal-ir"
)

add_test(
    NAME functional_runtime_wide_minmax
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_fatbin_ptx.sh
            $<TARGET_FILE:cumetal_runtime_wide_minmax_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/wide_minmax.ptx
)

set_tests_properties(functional_runtime_wide_minmax PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_PTX_BACKEND=cumetal-ir"
)

add_test(
    NAME functional_runtime_ptx_lowering_regression
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_ptx_lowering_regression.sh
            $<TARGET_FILE:cumetalc>
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_BINARY_DIR}
)

set_tests_properties(functional_runtime_ptx_lowering_regression PROPERTIES SKIP_RETURN_CODE 77)

add_executable(cumetal_ptx_inline_asm_warp_test
    ptx_inline_asm_warp_test.cpp
)

target_link_libraries(cumetal_ptx_inline_asm_warp_test
    PRIVATE
        cumetal_runtime
)

add_test(
    NAME functional_ptx_inline_asm_warp
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_ptx_inline_asm_warp_test.sh
            $<TARGET_FILE:cumetalc>
            $<TARGET_FILE:cumetal_ptx_inline_asm_warp_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/reference/inline_asm_warp_sum.ptx
)

set_tests_properties(functional_ptx_inline_asm_warp PROPERTIES SKIP_RETURN_CODE 77)

add_test(
    NAME functional_runtime_cooperative_launch
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_runtime_cooperative_launch_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)

set_tests_properties(functional_runtime_cooperative_launch PROPERTIES SKIP_RETURN_CODE 77)

if(CUMETAL_ENABLE_CUDA_REGISTRATION)
    add_test(
        NAME functional_runtime_registration_path
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
                ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
                $<TARGET_FILE:cumetal_runtime_registration_path_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
    )

    set_tests_properties(functional_runtime_registration_path PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_call_config_registration
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
                ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
                $<TARGET_FILE:cumetal_runtime_call_config_registration_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
    )

    set_tests_properties(functional_runtime_call_config_registration PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_registration_fatbin_ptx
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_fatbin_ptx.sh
                $<TARGET_FILE:cumetal_runtime_registration_fatbin_ptx_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/vector_add.ptx
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
                1
    )

    set_tests_properties(functional_runtime_registration_fatbin_ptx PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_registration_helper_global
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_helper_global.sh
                $<TARGET_FILE:cumetal_runtime_registration_helper_global_test>
    )

    set_tests_properties(functional_runtime_registration_helper_global
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

    add_test(
        NAME functional_runtime_registration_loop_backedge_join
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_loop_backedge_join.sh
                $<TARGET_FILE:cumetal_runtime_registration_loop_backedge_join_test>
    )

    set_tests_properties(functional_runtime_registration_loop_backedge_join
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

    add_test(
        NAME functional_runtime_registration_jit_cache
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_registration_jit_cache_test.sh
                $<TARGET_FILE:cumetal_runtime_registration_fatbin_ptx_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/vector_add.ptx
                $<TARGET_FILE:cumetal_runtime>
    )

    set_tests_properties(functional_runtime_registration_jit_cache PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_registration_jit_cache_corruption
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_registration_jit_cache_corruption_test.sh
                $<TARGET_FILE:cumetal_runtime_registration_fatbin_ptx_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/reference/vector_add_shared.ptx
    )

    set_tests_properties(functional_runtime_registration_jit_cache_corruption
                         PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_msl_math_mode
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_msl_math_mode_test.sh
                $<TARGET_FILE:cumetal_runtime_registration_fatbin_ptx_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/vector_add.ptx
    )

    set_tests_properties(functional_runtime_msl_math_mode PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_legacy_launch_registration
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
                ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
                $<TARGET_FILE:cumetal_runtime_legacy_launch_registration_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
    )

    set_tests_properties(functional_runtime_legacy_launch_registration PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_registration_fatbinary2_symbols
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
                ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
                $<TARGET_FILE:cumetal_runtime_registration_fatbinary2_symbols_test>
                ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
    )

    set_tests_properties(functional_runtime_registration_fatbinary2_symbols PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_registration_var_symbol
        COMMAND cumetal_runtime_registration_var_symbol_test
    )

    add_test(
        NAME functional_runtime_registration_printf
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_registration_fatbin_ptx.sh
                $<TARGET_FILE:cumetal_runtime_registration_printf_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/reference/printf_scale.ptx
    )

    set_tests_properties(functional_runtime_registration_printf PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_runtime_registration_metadata_cache
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_registration_metadata_cache_test.sh
                $<TARGET_FILE:cumetal_runtime_registration_printf_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/reference/printf_scale.ptx
    )

    set_tests_properties(functional_runtime_registration_metadata_cache PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_test(
    NAME functional_cusparse_api
    COMMAND cumetal_cusparse_api_test
)

add_test(
    NAME functional_cusolver_api
    COMMAND cumetal_cusolver_api_test
)

add_test(
    NAME functional_cuda_graph_api
    COMMAND cumetal_cuda_graph_api_test
)

add_test(
    NAME functional_texture_surface_api
    COMMAND cumetal_texture_surface_api_test
)

add_test(
    NAME functional_gl_interop_api
    COMMAND cumetal_gl_interop_api_test
)

add_test(
    NAME functional_private_store_guard
    COMMAND cumetal_private_store_guard_test
)
set_tests_properties(functional_private_store_guard PROPERTIES LABELS "gpu")

add_test(
    NAME functional_cublaslt_api
    COMMAND cumetal_cublaslt_api_test
)

add_test(
    NAME functional_async_mempool_api
    COMMAND cumetal_async_mempool_api_test
)

add_test(
    NAME functional_cudnn_api
    COMMAND cumetal_cudnn_api_test
)

add_test(
    NAME functional_nvml_api
    COMMAND cumetal_nvml_api_test
)

add_test(
    NAME functional_library_provenance
    COMMAND cumetal_library_provenance_test
)

add_test(
    NAME functional_cufft_determinism
    COMMAND cumetal_cufft_determinism_test
)

add_test(
    NAME functional_runtime_cupy_surface
    COMMAND cumetal_runtime_cupy_surface_test
)

add_test(
    NAME functional_cublas_cupy_surface
    COMMAND cumetal_cublas_cupy_surface_test
)

add_test(
    NAME functional_cusolver_cupy_surface
    COMMAND cumetal_cusolver_cupy_surface_test
)

add_test(
    NAME functional_cusparse_cupy_surface
    COMMAND cumetal_cusparse_cupy_surface_test
)

add_test(
    NAME functional_nccl_api
    COMMAND cumetal_nccl_api_test
)

add_test(
    NAME functional_thrust_api
    COMMAND cumetal_thrust_api_test
)

add_test(
    NAME functional_cucomplex_api
    COMMAND cumetal_cucomplex_api_test
)

add_test(
    NAME functional_cub_api
    COMMAND cumetal_cub_api_test
)

add_test(
    NAME functional_nvtx_api
    COMMAND cumetal_nvtx_api_test
)

add_test(
    NAME functional_thrust_iterators
    COMMAND cumetal_thrust_iterators_test
)

add_test(
    NAME functional_cub_extended
    COMMAND cumetal_cub_extended_test
)

add_test(
    NAME functional_curand_kernel
    COMMAND cumetal_curand_kernel_test
)

foreach(frontend direct ptx)
    add_test(
        NAME functional_typed_${frontend}_philox_offsets
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_philox_offsets.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_philox_offsets_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/philox_offsets.cu
                ${CMAKE_CURRENT_BINARY_DIR}/philox_offsets.${frontend}.metallib
                ${frontend}
    )
    set_tests_properties(functional_typed_${frontend}_philox_offsets PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120 LABELS "gpu;functional")
endforeach()

add_test(
    NAME functional_cusparse_fp64
    COMMAND cumetal_cusparse_fp64_test
)

# Both implementations must produce the same answers. The test matrices are far
# below the size where the GPU path pays for itself, so the Metal variant has to
# force it on: left on auto it would silently test the CPU path twice.
add_test(
    NAME functional_cusparse_spmv_conformance
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_cusparse_spmv_metal.sh
            $<TARGET_FILE:cumetal_cusparse_spmv_conformance_test> scalar
)

add_test(
    NAME functional_cusparse_spmv_conformance_cpu
    COMMAND cumetal_cusparse_spmv_conformance_test
)
set_tests_properties(functional_cusparse_spmv_conformance_cpu
    PROPERTIES ENVIRONMENT "CUMETAL_SPARSE_METAL=0")

# The cooperative kernel is routed to by the longest row, which no matrix small
# enough for a conformance test will ever have, so pin it. Left unpinned this
# suite would report the simdgroup path green without ever running it.
add_test(
    NAME functional_cusparse_spmv_conformance_simd
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_cusparse_spmv_metal.sh
            $<TARGET_FILE:cumetal_cusparse_spmv_conformance_test> simd
)

# Forced onto the Metal path: the matrix is far too small for auto mode, and
# capturing the CPU path would prove nothing about the GPU one.
add_test(
    NAME functional_cusparse_graph_capture
    COMMAND cumetal_cusparse_graph_capture_test
)
set_tests_properties(functional_cusparse_graph_capture
    PROPERTIES ENVIRONMENT "CUMETAL_SPARSE_METAL=1")

add_test(
    NAME functional_cusparse_graph_capture_cpu
    COMMAND cumetal_cusparse_graph_capture_test
)
set_tests_properties(functional_cusparse_graph_capture_cpu
    PROPERTIES ENVIRONMENT "CUMETAL_SPARSE_METAL=0")

add_test(
    NAME functional_blas1_stride
    COMMAND cumetal_blas1_stride_test
)

add_test(
    NAME functional_cusparse_coo
    COMMAND cumetal_cusparse_coo_test
)

add_test(
    NAME functional_cub_partition_sort
    COMMAND cumetal_cub_partition_sort_test
)

add_test(
    NAME functional_cudnn_attention
    COMMAND cumetal_cudnn_attention_test
)

add_test(
    NAME functional_cusparse_spsv
    COMMAND cumetal_cusparse_spsv_test
)

add_test(
    NAME functional_cusolver_sparse
    COMMAND cumetal_cusolver_sparse_test
)

# Native-AOT source exit criterion: `cumetalc foo.cu -o foo` embeds a typed
# metallib and registers host launch stubs through the versioned CuMetal ABI.
if(CUMETAL_ENABLE_CUDA_REGISTRATION)
    add_test(
        NAME functional_cumetalc_native_aot_cub_block_reduce
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/cub_block_reduce/cub_block_reduce.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_cub_block_reduce
    )
    set_tests_properties(functional_cumetalc_native_aot_cub_block_reduce
        PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_cumetalc_nvcc_fp64
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_nvcc_fp64.sh
                ${CMAKE_BINARY_DIR}/cumetal-toolkit/bin/nvcc
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/nvcc_fp64_policy.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_nvcc_fp64
    )
    set_tests_properties(functional_cumetalc_nvcc_fp64
        PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_cumetalc_link_executable
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_SOURCE_DIR}/samples/vectorAdd/vectorAdd.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_link_executable
    )
    set_tests_properties(functional_cumetalc_link_executable PROPERTIES SKIP_RETURN_CODE 77)

    if(CUMETAL_TRACE_PYTHON3_EXECUTABLE)
        add_test(
            NAME functional_vector_add_validation
            COMMAND ${CUMETAL_TRACE_PYTHON3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/run_vector_add_validation.py
                    $<TARGET_FILE:cumetalc>
                    ${CMAKE_SOURCE_DIR}/samples/vectorAdd/vectorAdd.cu
                    ${CMAKE_CURRENT_BINARY_DIR}/vector_add_validation
                    $<TARGET_FILE:cumetal_runtime>
        )
        set_tests_properties(functional_vector_add_validation PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 180 LABELS "gpu")
    endif()

    add_test(
        NAME functional_cumetalc_native_aot_multi_kernel
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/device_sync_primitives/device_sync_primitives.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_multi_kernel
    )
    set_tests_properties(functional_cumetalc_native_aot_multi_kernel
        PROPERTIES SKIP_RETURN_CODE 77)

    # Device assert reports sticky cudaErrorAssert, including from a kernel
    # with __syncthreads and warp shuffles; a printf kernel keeps compiling.
    add_test(
        NAME functional_cumetalc_native_aot_device_assert
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/device_assert.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_device_assert
                "--expect-output=PASS: device assert reports sticky cudaErrorAssert"
    )
    set_tests_properties(functional_cumetalc_native_aot_device_assert
        PROPERTIES SKIP_RETURN_CODE 77)

    # Driver-API 16/32-bit and pitched memsets are ordered on their stream,
    # after prior device work when synchronous, across an event wait, and
    # only at graph launch when captured (#211).
    add_test(
        NAME functional_cumetalc_driver_memset_stream_order
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/driver_memset_stream_order.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_driver_memset_stream_order
                "--expect-output=PASS: driver memsets are ordered on their streams"
    )
    set_tests_properties(functional_cumetalc_driver_memset_stream_order
        PROPERTIES SKIP_RETURN_CODE 77)

    # #223: a pure copy kernel runs and host-side half conversions match the
    # device's; a kernel only the device pass sees compiles with a warning
    # instead of silently producing no metallib.
    add_test(
        NAME functional_cumetalc_copy_kernel_host_half
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/copy_kernel_host_half.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_copy_kernel_host_half
                "--expect-output=PASS: copy kernel and host half conversions"
    )
    set_tests_properties(functional_cumetalc_copy_kernel_host_half
        PROPERTIES SKIP_RETURN_CODE 77)
    add_test(
        NAME functional_cumetalc_device_only_kernel_warning
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_device_only_kernel.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/device_only_kernel.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_device_only_kernel
    )
    set_tests_properties(functional_cumetalc_device_only_kernel_warning
        PROPERTIES SKIP_RETURN_CODE 77)

    # #225: pointers a kernel stored in device memory reach pinned host memory
    # as host-usable pointers, and host-written pointers in pinned memory
    # reach the device as GPU addresses, for synchronous, stream-ordered and
    # driver-API copies, in both pointer modes.
    add_test(
        NAME functional_cumetalc_pinned_pointer_copies
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/pinned_pointer_copies.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_pinned_pointer_copies
                "--expect-output=PASS: embedded pointers survive pinned copies"
    )
    set_tests_properties(functional_cumetalc_pinned_pointer_copies
        PROPERTIES SKIP_RETURN_CODE 77)
    add_test(
        NAME functional_cumetalc_pinned_pointer_copies_device_addresses
        COMMAND ${CMAKE_COMMAND} -E env CUMETAL_USE_METAL_DEVICE_ADDRESSES=1
                bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/pinned_pointer_copies.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_pinned_pointer_copies_device_addresses
                "--expect-output=PASS: embedded pointers survive pinned copies"
    )
    set_tests_properties(functional_cumetalc_pinned_pointer_copies_device_addresses
        PROPERTIES SKIP_RETURN_CODE 77)


    # #222: an FP64 kernel does not send an FP32 kernel of the same module
    # down the FP64 path on the registration JIT.
    add_test(
        NAME functional_cumetalc_registration_fp64_neighbor
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fp64_neighbor_kernel.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_registration_fp64_neighbor
                --backend=legacy
                "--expect-output=PASS: FP64 handling is decided per kernel"
    )
    set_tests_properties(functional_cumetalc_registration_fp64_neighbor
        PROPERTIES SKIP_RETURN_CODE 77)

    # #224: kernels follow device addresses stored in device memory into
    # allocations they never bound. Every allocation sits in a residency set
    # on every queue, so the default pointer mode no longer reads zeros and
    # drops writes; the device-address mode keeps working.
    add_test(
        NAME functional_cumetalc_indirect_pointer_residency
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/indirect_pointer_residency.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_indirect_pointer_residency
                "--expect-output=PASS: kernels reach allocations through stored device addresses"
    )
    set_tests_properties(functional_cumetalc_indirect_pointer_residency
        PROPERTIES SKIP_RETURN_CODE 77)
    add_test(
        NAME functional_cumetalc_indirect_pointer_residency_device_addresses
        COMMAND ${CMAKE_COMMAND} -E env CUMETAL_USE_METAL_DEVICE_ADDRESSES=1
                bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/indirect_pointer_residency.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_indirect_pointer_residency_device_addresses
                "--expect-output=PASS: kernels reach allocations through stored device addresses"
    )
    set_tests_properties(functional_cumetalc_indirect_pointer_residency_device_addresses
        PROPERTIES SKIP_RETURN_CODE 77)

    # Shared memory past Metal's 32 KB threadgroup limit runs from the
    # kernel's spill variant: CUDA's 48 KB default, the 99 KB opt-in, static
    # shared above 32 KB, shared atomics and barriers in spilled memory, and
    # the refusals. The Metal validation layer aborts on an oversized
    # threadgroup length, so it proves the spill path really ran. The second
    # test covers the same kernels through the registration path's typed PTX
    # JIT.
    add_test(
        NAME functional_cumetalc_native_aot_shared_spill
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/shared_spill.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_shared_spill
                "--expect-output=PASS: shared memory beyond the Metal threadgroup limit"
    )
    set_tests_properties(functional_cumetalc_native_aot_shared_spill
        PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1;CUMETAL_STRICT_THREADGROUP_LIMIT=1")
    # The same launches with default settings. Up to 64 KB they may use Metal's
    # oversized threadgroup memory; past that Apple GPUs return wrong data
    # without an error, so the runtime has to spill on its own.
    add_test(
        NAME functional_cumetalc_native_aot_shared_limits
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/shared_limits.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_shared_limits
                "--expect-output=PASS: shared memory sizes around the threadgroup limits"
    )
    set_tests_properties(functional_cumetalc_native_aot_shared_limits
        PROPERTIES SKIP_RETURN_CODE 77)
    add_test(
        NAME functional_wmma_block_gemm
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/wmma_block_gemm.cu
                ${CMAKE_CURRENT_BINARY_DIR}/wmma_block_gemm
                --backend=legacy
                "--expect-output=PASS: block-level tensor-core GEMM"
    )
    set_tests_properties(functional_wmma_block_gemm
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
        ENVIRONMENT "CUMETAL_PTX_BACKEND=cumetal-ir")
    add_test(
        NAME functional_cumetalc_registration_shared_limits_legacy
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/shared_limits.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_registration_shared_limits
                --backend=legacy
                "--expect-output=PASS: shared memory sizes around the threadgroup limits"
    )
    set_tests_properties(functional_cumetalc_registration_shared_limits_legacy
        PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "CUMETAL_PTX_BACKEND=legacy;CUMETAL_LIMITS_MAY_REFUSE=1")
    # Per-launch spill buffers must not exhaust Metal memory over thousands of
    # launches in device-address mode (PhysX's PBD radix sort pattern).
    add_test(
        NAME functional_cumetalc_native_aot_shared_spill_churn
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/shared_spill_churn.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_shared_spill_churn
                "--expect-output=PASS: 6000 spilled launches without exhausting Metal memory"
    )
    set_tests_properties(functional_cumetalc_native_aot_shared_spill_churn
        PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
        ENVIRONMENT "CUMETAL_USE_METAL_DEVICE_ADDRESSES=1")
    add_test(
        NAME functional_cumetalc_registration_shared_spill
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/shared_spill.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_registration_shared_spill
                --backend=legacy
                "--expect-output=PASS: shared memory beyond the Metal threadgroup limit"
    )
    set_tests_properties(functional_cumetalc_registration_shared_spill
        PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "MTL_DEBUG_LAYER=1;CUMETAL_PTX_BACKEND=cumetal-ir;CUMETAL_SPILL_SKIP_WMMA=1;CUMETAL_STRICT_THREADGROUP_LIMIT=1")

    add_test(
        NAME functional_cumetalc_native_aot_null_pointer
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/null_pointer_comparison.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_null_pointer
    )
    set_tests_properties(functional_cumetalc_native_aot_null_pointer
        PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_cumetalc_native_aot_symbols
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_SOURCE_DIR}/tests/cuda_projects/constant_symbol/constant_symbol.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_native_aot_symbols
    )
    set_tests_properties(functional_cumetalc_native_aot_symbols
        PROPERTIES SKIP_RETURN_CODE 77)

    # Real samples often omit <stdlib.h>/<math.h>; nvcc's headers expose malloc/free/exit.
    # cuda_runtime.h must transitively provide them under cumetalc's -include path.
    add_test(
        NAME functional_cumetalc_host_stdlib_implicit
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/host_stdlib_implicit.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_host_stdlib_implicit
    )
    set_tests_properties(functional_cumetalc_host_stdlib_implicit PROPERTIES SKIP_RETURN_CODE 77)

    # Source-path double kernels: native AOT defaults to FP64 emulation because
    # native AIR double fails Metal pipeline creation on Apple Silicon.
    add_test(
        NAME functional_cumetalc_double_vector_add
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/double_vector_add.cu
                ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_double_vector_add
    )
    set_tests_properties(functional_cumetalc_double_vector_add PROPERTIES SKIP_RETURN_CODE 77)

    # NVIDIA's tensor-core samples disable their CPU oracle by default. This
    # small source-path test proves the software WMMA layer's actual tile values
    # for the three sample variants that finish within the GPU watchdog.
    add_test(
        NAME functional_wmma_numeric
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/wmma_numeric_probe.cu
                ${CMAKE_CURRENT_BINARY_DIR}/wmma_numeric_probe
                --backend=legacy
    )
    set_tests_properties(functional_wmma_numeric PROPERTIES SKIP_RETURN_CODE 77)

    # Raw PTX wmma m16n16k16 through the typed importer, launched from
    # in-process MSL so the numeric gate does not need the offline
    # Metal toolchain.
    add_test(
        NAME functional_ptx_wmma_numeric
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_ptx_wmma.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_ptx_wmma_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ptx_wmma_m16n16k16.ptx
                ${CMAKE_CURRENT_BINARY_DIR}/ptx_wmma_m16n16k16.metal
    )
    set_tests_properties(functional_ptx_wmma_numeric PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_ptx_mma_numeric
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_ptx_wmma.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_ptx_mma_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ptx_mma_m16n8k16.ptx
                ${CMAKE_CURRENT_BINARY_DIR}/ptx_mma_m16n8k16.metal
    )
    set_tests_properties(functional_ptx_mma_numeric PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_ptx_ldmatrix_numeric
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_ptx_wmma.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_ptx_ldmatrix_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ptx_ldmatrix_x4.ptx
                ${CMAKE_CURRENT_BINARY_DIR}/ptx_ldmatrix_x4.metal
    )
    set_tests_properties(functional_ptx_ldmatrix_numeric PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_ptx_device_heap
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_ptx_wmma.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_ptx_device_heap_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ptx_device_heap.ptx
                ${CMAKE_CURRENT_BINARY_DIR}/ptx_device_heap.metal
    )
    set_tests_properties(functional_ptx_device_heap PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_nvvm_device_heap
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_source_heap.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_ptx_device_heap_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/device_heap_typed.cu
                ${CMAKE_CURRENT_BINARY_DIR}/device_heap_typed.metal
    )
    set_tests_properties(functional_nvvm_device_heap PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_ptx_ldmatrix_trans_numeric
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_ptx_wmma.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_ptx_ldmatrix_trans_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ptx_ldmatrix_x4_trans.ptx
                ${CMAKE_CURRENT_BINARY_DIR}/ptx_ldmatrix_x4_trans.metal
    )
    set_tests_properties(functional_ptx_ldmatrix_trans_numeric PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME functional_atomic_minmax_aggregation
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_source_heap.sh
                $<TARGET_FILE:cumetalc>
                $<TARGET_FILE:cumetal_runtime_atomic_minmax_agg_test>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/atomic_minmax_agg.cu
                ${CMAKE_CURRENT_BINARY_DIR}/atomic_minmax_agg.metal
    )
    set_tests_properties(functional_atomic_minmax_aggregation PROPERTIES SKIP_RETURN_CODE 77)

    # Device-side new/delete uses a persistent bounded heap shared by kernels.
    # Exercise cross-launch pointer lifetime, free-list reuse, exhaustion, and
    # the runtime limit lifecycle through the source-first compilation path.
    add_test(
        NAME functional_device_heap
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/device_heap_probe.cu
                ${CMAKE_CURRENT_BINARY_DIR}/device_heap_probe
                --backend=legacy
    )
    set_tests_properties(functional_device_heap PROPERTIES SKIP_RETURN_CODE 77)

    # Dynamic parallelism uses Clang's RDC host registration plus a bounded
    # device-written queue. Prove recursive draining and exact negative errors.
    add_test(
        NAME functional_device_launch_queue
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_device_launch_queue.sh
                $<TARGET_FILE:cumetalc>
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/device_launch_queue_probe.cu
                ${CMAKE_CURRENT_BINARY_DIR}/device_launch_queue_probe
    )
    set_tests_properties(functional_device_launch_queue
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

    # Device heap + C++ virtual dispatch through the typed PTX backend.
    add_test(
        NAME functional_typed_device_heap
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_typed_device_heap.sh
                ${CMAKE_SOURCE_DIR}
                ${CMAKE_CURRENT_BINARY_DIR}/typed_device_heap_probe
    )
    set_tests_properties(functional_typed_device_heap
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

    # Same probe through the typed PTX backend's hidden launch-queue
    # channel, registered via the fatbin shim and drained by the runtime.
    # A launching kernel with device streams, printf beside other calls, bfind,
    # and shared-memory pointers kept in a local table.
    add_test(
        NAME functional_device_launch_shapes
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_rdc_fixture.sh
                ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR} device_launch_shapes
                "PASS: device launch shapes on Apple GPU")
    set_tests_properties(functional_device_launch_shapes PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR};CUMETAL_PTX_BACKEND=cumetal-ir")
    add_test(
        NAME functional_typed_device_launch_queue
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_typed_device_launch_queue.sh
                ${CMAKE_SOURCE_DIR}
                ${CMAKE_CURRENT_BINARY_DIR}/typed_device_launch_queue_probe
    )
    set_tests_properties(functional_typed_device_launch_queue
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
        ENVIRONMENT "CUMETAL_BUILD_DIR=${CMAKE_BINARY_DIR}")

    add_test(
        NAME functional_installed_cumetalc_link_executable
        COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/run_installed_cumetalc_link_executable.sh
                ${CMAKE_SOURCE_DIR}/install/install.sh
                ${CMAKE_BINARY_DIR}
                ${CMAKE_SOURCE_DIR}/samples/vectorAdd/vectorAdd.cu
                ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_link_executable.sh
                ${CMAKE_CURRENT_SOURCE_DIR}/installed_fp64_bf16.cu
    )
    set_tests_properties(
        functional_installed_cumetalc_link_executable
        PROPERTIES
            SKIP_RETURN_CODE 77
            RESOURCE_LOCK cumetal_install_manifest
    )
endif()

add_test(
    NAME functional_cumetalc_nvcc_host_options
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_cumetalc_nvcc_host_options.sh
            ${CMAKE_BINARY_DIR}/cumetal-toolkit/bin/nvcc
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/nvcc_host_openmp.cu
            ${CMAKE_CURRENT_BINARY_DIR}/cumetalc_nvcc_host_options
)
set_tests_properties(functional_cumetalc_nvcc_host_options PROPERTIES SKIP_RETURN_CODE 77)

# Compute encoders are labelled with their kernel for Instruments and GPU
# captures (#227).
add_executable(cumetal_metal_backend_encoder_label_test
    metal_backend_encoder_label_test.cpp
)
target_link_libraries(cumetal_metal_backend_encoder_label_test
    PRIVATE
        cumetal_runtime
)
target_include_directories(cumetal_metal_backend_encoder_label_test
    PRIVATE
        ${CMAKE_SOURCE_DIR}/runtime/metal_backend
        ${CMAKE_SOURCE_DIR}/runtime/api
)
target_compile_options(cumetal_metal_backend_encoder_label_test
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)
add_test(
    NAME functional_metal_backend_encoder_label
    COMMAND bash
            ${CMAKE_CURRENT_SOURCE_DIR}/run_runtime_vector_add.sh
            ${CMAKE_SOURCE_DIR}/scripts/generate_reference_metallib.sh
            $<TARGET_FILE:cumetal_metal_backend_encoder_label_test>
            ${CMAKE_SOURCE_DIR}/tests/air_abi/reference/reference.metallib
)
set_tests_properties(functional_metal_backend_encoder_label PROPERTIES SKIP_RETURN_CODE 77)
# #230: NVIDIA's _v2 driver names are exported as aliases. The test loads the
# library with dlopen, so it does not link against it; it uses the libcuda
# alias when the binary shim is enabled, else libcumetal itself.
add_executable(cumetal_driver_v2_symbols_test driver_v2_symbols_test.cpp)
target_compile_options(cumetal_driver_v2_symbols_test PRIVATE -Wall -Wextra -Wpedantic)
add_dependencies(cumetal_driver_v2_symbols_test cumetal_runtime)
if(CUMETAL_ENABLE_BINARY_SHIM)
    set(CUMETAL_V2_TEST_DRIVER "$<TARGET_FILE_DIR:cumetal_runtime>/libcuda.dylib")
else()
    set(CUMETAL_V2_TEST_DRIVER "$<TARGET_FILE:cumetal_runtime>")
endif()
add_test(
    NAME functional_driver_v2_symbols
    COMMAND $<TARGET_FILE:cumetal_driver_v2_symbols_test>
            ${CUMETAL_V2_TEST_DRIVER}
            ${CMAKE_SOURCE_DIR}/runtime/driver/driver_v2_aliases.txt
)
set_tests_properties(functional_driver_v2_symbols PROPERTIES SKIP_RETURN_CODE 77)

# #231 / #232: run-time binary64 PTX through the driver JIT, with exact
# kernelParams counts (no NULL terminator) and a 16-byte by-value struct, in
# every FP64 mode, on the default and strict typed backends.
add_executable(cumetal_driver_raw_ptx_fp64_abi_test driver_raw_ptx_fp64_abi_test.cpp)
target_link_libraries(cumetal_driver_raw_ptx_fp64_abi_test PRIVATE cumetal_runtime)
target_compile_features(cumetal_driver_raw_ptx_fp64_abi_test PRIVATE cxx_std_20)
target_compile_options(cumetal_driver_raw_ptx_fp64_abi_test PRIVATE
    -Wall -Wextra -Wpedantic -ffp-contract=off)
foreach(cumetal_fp64_mode fast48 wide48 ieee64)
    add_test(
        NAME functional_driver_raw_ptx_fp64_abi_${cumetal_fp64_mode}
        COMMAND $<TARGET_FILE:cumetal_driver_raw_ptx_fp64_abi_test>
    )
    set_tests_properties(functional_driver_raw_ptx_fp64_abi_${cumetal_fp64_mode} PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "CUMETAL_FP64_MODE=${cumetal_fp64_mode}")
endforeach()
add_test(
    NAME functional_driver_raw_ptx_fp64_abi_strict_typed
    COMMAND $<TARGET_FILE:cumetal_driver_raw_ptx_fp64_abi_test>
)
set_tests_properties(functional_driver_raw_ptx_fp64_abi_strict_typed PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_FP64_MODE=ieee64;CUMETAL_PTX_BACKEND=cumetal-ir")
add_test(
    NAME functional_driver_raw_ptx_strict_typed_refusal
    COMMAND $<TARGET_FILE:cumetal_driver_raw_ptx_fp64_abi_test> --expect-refusal
)
set_tests_properties(functional_driver_raw_ptx_strict_typed_refusal PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "CUMETAL_PTX_BACKEND=cumetal-ir"
    PASS_REGULAR_EXPRESSION "PASS: strict typed selection refuses"
    FAIL_REGULAR_EXPRESSION "FAIL:")
