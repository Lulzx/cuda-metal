#pragma once

#include "cuda_runtime.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cumetal::metal_backend {

class Buffer {
public:
    virtual ~Buffer() = default;
    virtual void* contents() const = 0;
    virtual std::uintptr_t device_address() const {
        return reinterpret_cast<std::uintptr_t>(contents());
    }
    virtual std::size_t length() const = 0;
    // Makes device_address() valid on the CPU too, as a second mapping of
    // contents(). Returns whether it is; the mapping lasts as long as the buffer.
    virtual bool map_at_device_address() { return false; }
};

class Stream {
public:
    virtual ~Stream() = default;
};

class EventMarker {
public:
    virtual ~EventMarker() = default;
    virtual cudaError_t gpu_timestamp(double* seconds, std::string* error_message) const = 0;
};

struct DeviceProperties {
    std::string name;
    std::size_t total_global_mem = 0;
    int shared_mem_per_block = 0;
    int max_threads_per_block = 0;
    int multi_processor_count = 8;
};

struct KernelProperties {
    int max_threads_per_threadgroup = 0;
    int thread_execution_width = 0;
    std::size_t static_threadgroup_memory_bytes = 0;
    // The library and function queried, identifying the kernel for
    // per-function attributes shared by runtime and driver handles.
    std::string metallib_path;
    std::string kernel_name;
};

struct KernelArg {
    enum class Kind {
        kBuffer,
        kBytes,
    };

    Kind kind = Kind::kBytes;
    std::shared_ptr<Buffer> buffer;
    std::size_t offset = 0;
    // SIZE_MAX means use the argument's ordinal. Hidden ABI resources can
    // select a reserved Metal binding without padding the logical argument list.
    std::size_t binding_index = SIZE_MAX;
    std::vector<std::uint8_t> bytes;
};

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t shared_memory_bytes = 0;
    std::string provenance;
    std::string semantic_quality;
    // Internal source-first ABI used when a large two-dimensional grid is
    // split across command buffers to stay below macOS's GPU watchdog.
    std::uint32_t grid_y_offset = 0;
    bool disable_batching = false;
    // Buffers reached indirectly through GPU pointers stored in another
    // buffer are not regular Metal argument bindings. Declaring them as
    // resident resources keeps pointer-chasing kernels valid without
    // consuming an argument-table slot.
    std::vector<std::shared_ptr<Buffer>> resident_buffers;
};

// Dense, out-of-place single-precision real 3-D transform. Dimensions and
// embeds use cuFFT order (slowest to fastest). The implementation is a VkFFT
// plan wholly contained by the public Metal backend boundary.
struct Fft3dR2CConfig {
    int n[3] = {1, 1, 1};
    int real_embed[3] = {1, 1, 1};
    int complex_embed[3] = {1, 1, 1};
    bool inverse = false;
};

cudaError_t initialize(std::string* error_message);
cudaError_t query_device_properties(DeviceProperties* out_properties, std::string* error_message);

// Raw MTLDevice memory and identity figures, with no host-RAM fallback, for
// callers such as the NVML shim that must report a missing value as
// unsupported rather than substitute another number.
struct DeviceMemoryInfo {
    std::string name;
    std::uint64_t registry_id = 0;
    // MTLDevice.recommendedMaxWorkingSetSize; 0 when Metal reports none.
    std::uint64_t recommended_working_set_bytes = 0;
    // MTLDevice.currentAllocatedSize: this process's Metal allocations.
    std::uint64_t current_allocated_bytes = 0;
};
cudaError_t query_device_memory(DeviceMemoryInfo* out_info, std::string* error_message);
cudaError_t query_kernel_properties(const std::string& metallib_path,
                                    const std::string& kernel_name,
                                    KernelProperties* out_properties,
                                    std::string* error_message);
// Sets *exceeds_limit when a launch with dynamic_bytes of dynamic shared
// memory cannot run: the kernel's static threadgroup memory plus dynamic_bytes
// exceeds the device's maxThreadgroupMemoryLength and the library has no
// shared-memory spill variant for it (compiler/metal/src/shared_spill.h).
// *static_bytes receives the static shared memory of the pipeline the launch
// would use. Lets the runtime refuse an oversized launch the way CUDA does,
// as a synchronous launch error, before anything is encoded; launch_kernel
// repeats the check. A non-success status means no pipeline could be loaded.
cudaError_t validate_threadgroup_memory(const std::string& metallib_path,
                                        const std::string& kernel_name,
                                        std::size_t dynamic_bytes,
                                        bool* exceeds_limit,
                                        std::size_t* static_bytes,
                                        std::string* error_message);
// Compiles/loads the library, resolves the entry and creates its pipeline
// without dispatching anything. Idempotent: a prepared kernel returns
// immediately, whichever path prepared it.
cudaError_t prepare_kernel_pipeline(const std::string& metallib_path,
                                    const std::string& kernel_name,
                                    std::string* error_message);
// Query-only readiness for an already-prepared pipeline. Deliberately does not
// take the backend mutex: that mutex is held across Apple's compiler, so a
// query that waited on it would block behind the very compilation it exists to
// observe. Reports preparation done through any path, including launches and
// attribute queries.
bool kernel_pipeline_is_ready(const std::string& metallib_path,
                              const std::string& kernel_name);
cudaError_t allocate_buffer(std::size_t size,
                            std::shared_ptr<Buffer>* out_buffer,
                            std::string* error_message);
// Zero-copy wrap of page-aligned caller-owned host memory
// (newBufferWithBytesNoCopy). The caller keeps owning the memory; the
// returned Buffer does not free it. Fails for non-page-aligned pointers.
cudaError_t wrap_host_buffer(void* ptr,
                             std::size_t size,
                             std::shared_ptr<Buffer>* out_buffer,
                             std::string* error_message);
cudaError_t create_stream(std::shared_ptr<Stream>* out_stream,
                          std::string* error_message,
                          bool participates_in_legacy_sync = true);
std::shared_ptr<Stream> legacy_default_stream();
cudaError_t destroy_stream(const std::shared_ptr<Stream>& stream, std::string* error_message);
cudaError_t stream_synchronize(const std::shared_ptr<Stream>& stream, std::string* error_message);
// Label of the stream's open batched compute encoder, as Instruments and GPU
// captures show it; empty when no compute batch is open. For tests.
std::string stream_open_compute_encoder_label(const std::shared_ptr<Stream>& stream);
cudaError_t stream_tail_ticket(const std::shared_ptr<Stream>& stream,
                               std::uint64_t* out_ticket,
                               std::string* error_message);
cudaError_t stream_query_ticket(const std::shared_ptr<Stream>& stream,
                                std::uint64_t ticket,
                                bool* out_complete,
                                std::string* error_message);
cudaError_t stream_wait_ticket(const std::shared_ptr<Stream>& stream,
                               std::uint64_t ticket,
                               std::string* error_message);
cudaError_t stream_record_marker(const std::shared_ptr<Stream>& stream,
                                 std::uint64_t* out_ticket,
                                 std::shared_ptr<EventMarker>* out_marker,
                                 std::string* error_message);
cudaError_t enqueue_host_function(const std::shared_ptr<Stream>& stream,
                                  std::function<void()> function,
                                  std::string* error_message);
// Stream-ordered device-to-device copy, encoded as a Metal blit. This is what
// cudaMemcpyAsync becomes when both ends resolve to Metal buffers: a real GPU
// operation in the stream's command buffer, rather than a host callback that
// has to be waited for.
cudaError_t blit_copy(const std::shared_ptr<Buffer>& dst_buffer,
                      std::size_t dst_offset,
                      const std::shared_ptr<Buffer>& src_buffer,
                      std::size_t src_offset,
                      std::size_t bytes,
                      const std::shared_ptr<Stream>& stream,
                      std::string* error_message);

cudaError_t launch_kernel(const std::string& metallib_path,
                          const std::string& kernel_name,
                          const LaunchConfig& config,
                          const std::vector<KernelArg>& args,
                          const std::shared_ptr<Stream>& stream,
                          std::string* error_message);
cudaError_t fft_r2c_3d_f32(const Fft3dR2CConfig& config,
                           const std::shared_ptr<Buffer>& real_buffer,
                           std::size_t real_offset,
                           const std::shared_ptr<Buffer>& complex_buffer,
                           std::size_t complex_offset,
                           const std::shared_ptr<Stream>& stream,
                           std::string* error_message);
cudaError_t prepare_fft_r2c_3d_f32(const Fft3dR2CConfig& config,
                                   const std::shared_ptr<Stream>& stream,
                                   std::string* error_message);

// GPU timing result from MTLCommandBuffer.GPUStartTime / GPUEndTime.
// Both fields are in seconds (CFTimeInterval). Duration = gpu_end_s - gpu_start_s.
struct GpuTimingResult {
    double gpu_start_s = 0.0;
    double gpu_end_s = 0.0;
    double duration_ms() const { return (gpu_end_s - gpu_start_s) * 1000.0; }
};

// Synchronous kernel launch that captures GPU execution time.
// Runs on the default queue; does not accept a stream.
cudaError_t launch_kernel_timed(const std::string& metallib_path,
                                const std::string& kernel_name,
                                const LaunchConfig& config,
                                const std::vector<KernelArg>& args,
                                GpuTimingResult* out_timing,
                                std::string* error_message);
cudaError_t gemm_f32(bool transa,
                     bool transb,
                     int m,
                     int n,
                     int k,
                     float alpha,
                     const std::shared_ptr<Buffer>& a_buffer,
                     std::size_t a_offset_bytes,
                     int lda,
                     const std::shared_ptr<Buffer>& b_buffer,
                     std::size_t b_offset_bytes,
                     int ldb,
                     float beta,
                     const std::shared_ptr<Buffer>& c_buffer,
                     std::size_t c_offset_bytes,
                     int ldc,
                     const std::shared_ptr<Stream>& stream,
                     std::string* error_message);
cudaError_t gemm_f16(bool transa,
                     bool transb,
                     int m,
                     int n,
                     int k,
                     float alpha,
                     const std::shared_ptr<Buffer>& a_buffer,
                     std::size_t a_offset_bytes,
                     int lda,
                     const std::shared_ptr<Buffer>& b_buffer,
                     std::size_t b_offset_bytes,
                     int ldb,
                     float beta,
                     const std::shared_ptr<Buffer>& c_buffer,
                     std::size_t c_offset_bytes,
                     int ldc,
                     const std::shared_ptr<Stream>& stream,
                     std::string* error_message);
cudaError_t gemm_f16_f32(bool transa,
                         bool transb,
                         int m,
                         int n,
                         int k,
                         float alpha,
                         const std::shared_ptr<Buffer>& a_buffer,
                         std::size_t a_offset_bytes,
                         int lda,
                         const std::shared_ptr<Buffer>& b_buffer,
                         std::size_t b_offset_bytes,
                         int ldb,
                         float beta,
                         const std::shared_ptr<Buffer>& c_buffer,
                         std::size_t c_offset_bytes,
                         int ldc,
                         const std::shared_ptr<Stream>& stream,
                         std::string* error_message);
cudaError_t gemm_strided_batched_f32(bool transa,
                                     bool transb,
                                     int m,
                                     int n,
                                     int k,
                                     float alpha,
                                     const std::shared_ptr<Buffer>& a_buffer,
                                     std::size_t a_offset_bytes,
                                     int lda,
                                     std::size_t stridea_bytes,
                                     const std::shared_ptr<Buffer>& b_buffer,
                                     std::size_t b_offset_bytes,
                                     int ldb,
                                     std::size_t strideb_bytes,
                                     float beta,
                                     const std::shared_ptr<Buffer>& c_buffer,
                                     std::size_t c_offset_bytes,
                                     int ldc,
                                     std::size_t stridec_bytes,
                                     int batch_count,
                                     const std::shared_ptr<Stream>& stream,
                                     std::string* error_message);
enum class GemmEpilogue : std::uint8_t {
    kNone,
    kRelu,
    kBias,
    kReluBias,
    kGelu,
    kGeluBias,
};

// FP32 GEMM with a fused epilogue (bias/relu/gelu) via MPSGraph, encoded
// on the caller's stream. D may differ from C. bias_buffer may be null for
// epilogues without bias. Any failure is reported so callers can fall back.
cudaError_t gemm_f32_epilogue(bool transa,
                              bool transb,
                              int m,
                              int n,
                              int k,
                              float alpha,
                              const std::shared_ptr<Buffer>& a_buffer,
                              std::size_t a_offset_bytes,
                              int lda,
                              const std::shared_ptr<Buffer>& b_buffer,
                              std::size_t b_offset_bytes,
                              int ldb,
                              float beta,
                              const std::shared_ptr<Buffer>& c_buffer,
                              std::size_t c_offset_bytes,
                              int ldc,
                              const std::shared_ptr<Buffer>& d_buffer,
                              std::size_t d_offset_bytes,
                              int ldd,
                              const std::shared_ptr<Buffer>& bias_buffer,
                              std::size_t bias_offset_bytes,
                              GemmEpilogue epilogue,
                              const std::shared_ptr<Stream>& stream,
                              std::string* error_message);
cudaError_t synchronize(std::string* error_message);

}  // namespace cumetal::metal_backend
