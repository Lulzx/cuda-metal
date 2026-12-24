#include "cumetal/common/kernel_abi.h"
#include "metal_backend.h"

#include "device_address_mapping.h"
#include "cumetal/common/compile_trace.h"
#include "cumetal/ptx/lower_to_llvm.h"
#include "metal_math_mode.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-parameter"
#include <vkFFT.h>
#pragma clang diagnostic pop

#include <algorithm>
#include <array>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <cstring>

#include "cumetal_diag.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cumetal::metal_backend {
namespace {

cudaError_t check_command_buffer_status(id<MTLCommandBuffer> command_buffer, std::string* error_message);
cudaError_t map_command_buffer_error(NSError* command_error);
cudaError_t check_launch_status(id<MTLCommandBuffer> command_buffer,
                                const std::shared_ptr<Buffer>& trap_status,
                                std::string* error_message) {
    const auto status = check_command_buffer_status(command_buffer, error_message);
    if (status != cudaSuccess) return status;
    if (trap_status) {
        const std::uint32_t word = *static_cast<const std::uint32_t*>(trap_status->contents());
        if ((word & cumetal::abi::kTrapStatusAssert) != 0) {
            if (error_message) *error_message = "device-side assert triggered";
            return cudaErrorAssert;
        }
        if (word != 0) {
            if (error_message) *error_message = "PTX kernel executed trap";
            return cudaErrorLaunchFailure;
        }
    }
    return cudaSuccess;
}

// A cooperative grid sync whose waiters gave up (cumetal::abi::
// kGridSyncSpinBudget) leaves the watchdog word set. The barrier never
// completed, so the kernel's results are not trustworthy: report it like
// CUDA's watchdog timeout, which is sticky.
cudaError_t check_grid_barrier_status(const std::shared_ptr<Buffer>& grid_barrier,
                                      std::string* error_message) {
    if (!grid_barrier || grid_barrier->contents() == nullptr) return cudaSuccess;
    const auto* words = static_cast<const std::uint32_t*>(grid_barrier->contents());
    if (words[cumetal::abi::kGridBarrierTimeoutWord] == 0) return cudaSuccess;
    static constexpr char kMessage[] =
        "cooperative grid sync timed out: not every threadgroup reached the "
        "barrier (Metal does not guarantee the whole grid is co-resident)";
    if (error_message) *error_message = kMessage;
    std::fprintf(stderr, "cumetal: %s\n", kMessage);
    return cudaErrorLaunchTimeout;
}

constexpr std::size_t kDefaultHeapChunkBytes = 64ull * 1024ull * 1024ull;
// Default auto-enable threshold: 4 MiB.  Allocations at or above this size use
// MTLHeap sub-allocation automatically (unless CUMETAL_MTLHEAP_ALLOC=0 disables it).
constexpr std::size_t kDefaultHeapAutoThresholdBytes = 4ull * 1024ull * 1024ull;

// CUMETAL_MTLHEAP_ALLOC controls heap sub-allocation:
//   unset / "auto"  → heap used for allocations >= CUMETAL_MTLHEAP_THRESHOLD_BYTES (default 4 MiB)
//   "1" / "true"    → heap always used
//   "0" / "false"   → heap never used
enum class HeapMode { kAuto, kAlways, kDisabled };

struct VkFftPlanKey {
    std::array<int, 3> n{};
    std::array<int, 3> real_embed{};
    std::array<int, 3> complex_embed{};
    std::size_t real_offset = 0;
    std::size_t complex_offset = 0;
    std::uintptr_t queue = 0;

    bool operator<(const VkFftPlanKey& other) const {
        return std::tie(n, real_embed, complex_embed, real_offset, complex_offset, queue) <
               std::tie(other.n, other.real_embed, other.complex_embed,
                        other.real_offset, other.complex_offset, other.queue);
    }
};

struct VkFftPlan {
    VkFFTConfiguration configuration{};
    VkFFTApplication application{};
    std::uint64_t real_bytes = 0;
    std::uint64_t complex_bytes = 0;
    bool initialized = false;

    ~VkFftPlan() {
        if (initialized) deleteVkFFT(&application);
    }
};

std::mutex& vkfft_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<VkFftPlanKey, std::unique_ptr<VkFftPlan>>& vkfft_plans() {
    static std::map<VkFftPlanKey, std::unique_ptr<VkFftPlan>> plans;
    return plans;
}

VkFftPlan* get_or_create_vkfft_plan_locked(const Fft3dR2CConfig& config,
                                            std::size_t real_offset,
                                            std::size_t complex_offset,
                                            std::size_t real_span,
                                            std::size_t complex_span,
                                            id<MTLDevice> device,
                                            id<MTLCommandQueue> queue,
                                            std::string* error_message) {
    VkFftPlanKey key;
    for (int axis = 0; axis < 3; ++axis) {
        key.n[axis] = config.n[axis];
        key.real_embed[axis] = config.real_embed[axis];
        key.complex_embed[axis] = config.complex_embed[axis];
    }
    key.real_offset = real_offset;
    key.complex_offset = complex_offset;
    // Metal pipeline states and VkFFT's generated plan are device objects, not
    // command-queue objects. Dispatch receives its actual command buffer and
    // encoder in VkFFTLaunchParams, so one plan is valid across CUDA streams.
    key.queue = 0;

    auto plan_it = vkfft_plans().find(key);
    if (plan_it != vkfft_plans().end()) return plan_it->second.get();

    auto created = std::make_unique<VkFftPlan>();
    created->real_bytes = real_offset + real_span;
    created->complex_bytes = complex_offset + complex_span;
    auto& vk = created->configuration;
    vk.FFTdim = 3;
    vk.size[0] = static_cast<std::uint64_t>(config.n[2]);
    vk.size[1] = static_cast<std::uint64_t>(config.n[1]);
    vk.size[2] = static_cast<std::uint64_t>(config.n[0]);
    vk.performR2C = 1;
    vk.device = reinterpret_cast<MTL::Device*>((__bridge void*)device);
    vk.queue = reinterpret_cast<MTL::CommandQueue*>((__bridge void*)queue);
    vk.bufferSize = &created->complex_bytes;
    vk.inputBufferSize = &created->real_bytes;
    vk.bufferStride[0] = static_cast<std::uint64_t>(config.complex_embed[2]);
    vk.bufferStride[1] = vk.bufferStride[0] * config.complex_embed[1];
    vk.bufferStride[2] = vk.bufferStride[1] * config.complex_embed[0];
    vk.isInputFormatted = 1;
    vk.inverseReturnToInputBuffer = 1;
    vk.inputBufferStride[0] = static_cast<std::uint64_t>(config.real_embed[2]);
    vk.inputBufferStride[1] = vk.inputBufferStride[0] * config.real_embed[1];
    vk.inputBufferStride[2] = vk.inputBufferStride[1] * config.real_embed[0];
    vk.bufferOffset = complex_offset;
    vk.inputBufferOffset = real_offset;

    const VkFFTResult initialized = initializeVkFFT(&created->application, vk);
    if (initialized != VKFFT_SUCCESS) {
        if (error_message != nullptr) {
            *error_message = std::string("VkFFT plan initialization failed: ") +
                             getVkFFTErrorString(initialized);
        }
        return nullptr;
    }
    created->initialized = true;
    VkFftPlan* plan = created.get();
    vkfft_plans().emplace(key, std::move(created));
    return plan;
}

bool validate_fft_r2c_config(const Fft3dR2CConfig& config,
                             std::size_t* real_span,
                             std::size_t* complex_span,
                             std::string* error_message) {
    for (int axis = 0; axis < 3; ++axis) {
        if (config.n[axis] <= 0 || config.real_embed[axis] < config.n[axis]) {
            if (error_message != nullptr) *error_message = "VkFFT received invalid real layout";
            return false;
        }
    }
    const int complex_fast = config.n[2] / 2 + 1;
    if (config.complex_embed[0] < config.n[0] ||
        config.complex_embed[1] < config.n[1] ||
        config.complex_embed[2] < complex_fast) {
        if (error_message != nullptr) *error_message = "VkFFT received invalid complex layout";
        return false;
    }
    auto required_elements = [](const int* logical, const int* embed) -> std::size_t {
        return (static_cast<std::size_t>(logical[0] - 1) * embed[1] +
                static_cast<std::size_t>(logical[1] - 1)) * embed[2] + logical[2];
    };
    const int complex_n[3] = {config.n[0], config.n[1], complex_fast};
    *real_span = required_elements(config.n, config.real_embed) * sizeof(float);
    *complex_span = required_elements(complex_n, config.complex_embed) * 2 * sizeof(float);
    return true;
}

bool env_truthy(const char* value) {
    if (value == nullptr) {
        return false;
    }
    std::string lowered(value);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return lowered == "1" || lowered == "true" || lowered == "yes" || lowered == "on";
}

// Read once per process: the launch path asks on every kernel, and getenv walks
// the whole environment under a lock each time.
bool trace_gpu_enabled() {
    static const bool enabled = env_truthy(std::getenv("CUMETAL_TRACE_GPU"));
    return enabled;
}

const char* legacy_source_for_provenance(const std::string& provenance) {
    if (provenance == "generic_nvvm_lowering") return "generic_nvvm";
    if (provenance == "generic_ptx_lowering") return "generic_ptx";
    if (provenance == "library_substitution") return "specialized_msl";
    if (provenance == "generic_ptx_lowering_fp64_emulated") return "generic_ptx";
    if (provenance == "generic_ptx_lowering_fp64_wide48") return "generic_ptx";
    if (provenance == "generic_ptx_lowering_fp64_ieee64") return "generic_ptx";
    if (provenance == "workload_specialization") return "specialized_msl";
    if (provenance == "precompiled_metallib") return "metallib";
    if (provenance == "cpu_fallback") return "cpu_fallback";
    if (provenance == "unsupported") return "stub";
    return "unknown";
}


// Metal's setBytes is capped at 4 KB. CUDA raised the kernel parameter limit to
// 32764 bytes in 12.1, and a __grid_constant__ struct that large is exactly what
// NVIDIA's LargeKernelParameter sample passes. A [[buffer(N)]] parameter accepts
// either binding, so stage an oversized payload into a transient buffer; the
// command buffer retains it until the launch completes.
bool bind_byte_argument(id<MTLComputeCommandEncoder> encoder,
                        id<MTLDevice> device,
                        const std::vector<std::uint8_t>& bytes,
                        std::size_t binding_index,
                        const std::string& context,
                        std::string* error_message) {
    if (bytes.size() <= 4096) {
        [encoder setBytes:bytes.data() length:bytes.size() atIndex:binding_index];
        return true;
    }
    id<MTLBuffer> staged = [device newBufferWithBytes:bytes.data()
                                               length:bytes.size()
                                              options:MTLResourceStorageModeShared];
    if (staged == nil) {
        if (error_message != nullptr) {
            *error_message = context + ": could not stage a " + std::to_string(bytes.size()) +
                             "-byte parameter into a buffer";
        }
        return false;
    }
    [encoder setBuffer:staged offset:0 atIndex:binding_index];
    return true;
}

const char* semantic_quality_for_provenance(const std::string& provenance) {
    if (provenance == "cpu_fallback") return "cpu_fallback";
    if (provenance == "unsupported") return "unsupported";
    // A structurally faithful lowering is still not CUDA's FP64 semantics:
    // Metal has no `double`, so the arithmetic runs on FP32 pairs at roughly a
    // 48-bit significand within binary32's exponent range. Reporting that as
    // `exact` would be the same kind of green-wash as calling a stub a pass.
    if (provenance == "generic_ptx_lowering_fp64_emulated") return "reduced_precision_fp64";
    if (provenance == "generic_ptx_lowering_fp64_wide48") return "reduced_precision_fp64";
    return "exact";
}

std::size_t parse_size_env(const char* value, std::size_t fallback) {
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0) {
        return fallback;
    }
    return static_cast<std::size_t>(parsed);
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0) {
        return value;
    }
    const std::size_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    return value + (alignment - remainder);
}

void unregister_live_buffer(id<MTLBuffer> buffer);

class BufferImpl final : public Buffer {
public:
    explicit BufferImpl(id<MTLBuffer> buffer, bool heap_backed = false)
        : buffer_(buffer), heap_backed_(heap_backed) {}

    ~BufferImpl() override {
        if (mapped_at_device_address_) {
            unmap_device_address(device_address(), length());
        }
        // Heap-backed allocations are covered by useHeap and are never in the
        // registry.
        if (!heap_backed_) {
            unregister_live_buffer(buffer_);
        }
    }

    void* contents() const override {
        return [buffer_ contents];
    }

    std::uintptr_t device_address() const override {
        return static_cast<std::uintptr_t>([buffer_ gpuAddress]);
    }

    std::size_t length() const override {
        return static_cast<std::size_t>([buffer_ length]);
    }

    bool map_at_device_address() override {
        if (!mapped_at_device_address_) {
            mapped_at_device_address_ =
                metal_backend::map_at_device_address(contents(), device_address(), length());
        }
        return mapped_at_device_address_;
    }

    id<MTLBuffer> handle() const {
        return buffer_;
    }

    bool heap_backed() const {
        return heap_backed_;
    }

    std::pair<id<MTLSharedEvent>, std::uint64_t> last_access() const {
        return {last_access_event_, last_access_value_};
    }

    void set_last_access(id<MTLSharedEvent> event, std::uint64_t value) {
        last_access_event_ = event;
        last_access_value_ = value;
    }

private:
    id<MTLBuffer> buffer_;
    bool heap_backed_ = false;
    bool mapped_at_device_address_ = false;
    id<MTLSharedEvent> last_access_event_ = nil;
    std::uint64_t last_access_value_ = 0;
};

struct ResourceFenceReservation {
    id<MTLSharedEvent> event = nil;
    std::uint64_t signal_value = 0;
};

class EventMarkerImpl final : public EventMarker {
public:
    explicit EventMarkerImpl(id<MTLCommandBuffer> command_buffer) : command_buffer_(command_buffer) {}

    cudaError_t gpu_timestamp(double* seconds, std::string* error_message) const override {
        const auto status = [command_buffer_ status];
        if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError) {
            return cudaErrorNotReady;
        }
        const cudaError_t result = check_command_buffer_status(command_buffer_, error_message);
        if (result != cudaSuccess) {
            return result;
        }
        *seconds = [command_buffer_ GPUEndTime];
        if (*seconds <= 0.0) {
            if (error_message != nullptr) {
                *error_message = "Metal event marker has no GPU timestamp";
            }
            return cudaErrorNotSupported;
        }
        return cudaSuccess;
    }

private:
    // Events outlive the stream's completed-command-buffer pruning.
    id<MTLCommandBuffer> command_buffer_;
};

// Profiling names (#227, from MaansAndersson/cuda-metal dac98c14). Metal
// System Trace and Xcode GPU captures otherwise show every launch as
// "Compute Command 0". An encoder is named after the first kernel it runs
// (the mangled name CUMETAL_TRACE_GPU records use); Instruments keeps every
// label an encoder is given, so batched dispatches do not relabel it.
void label_compute_encoder_once(id<MTLComputeCommandEncoder> encoder,
                                const std::string& kernel_name) {
    if (encoder == nil || encoder.label != nil) return;
    NSString* name = [NSString stringWithUTF8String:kernel_name.c_str()];
    if (name != nil) encoder.label = name;
}

// Per-dispatch debug groups tell apart the dispatches sharing a batched
// encoder in a GPU capture. They cost a little CPU per launch, so they are
// opt-in: CUMETAL_GPU_DEBUG_GROUPS=1.
bool gpu_debug_groups_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("CUMETAL_GPU_DEBUG_GROUPS");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

void dispatch_threadgroups_named(id<MTLComputeCommandEncoder> encoder,
                                 const std::string& kernel_name,
                                 MTLSize threadgroups,
                                 MTLSize threads_per_threadgroup) {
    NSString* name = gpu_debug_groups_enabled()
                         ? [NSString stringWithUTF8String:kernel_name.c_str()]
                         : nil;
    if (name != nil) [encoder pushDebugGroup:name];
    [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads_per_threadgroup];
    if (name != nil) [encoder popDebugGroup];
}

class StreamImpl final : public Stream {
public:
    StreamImpl(id<MTLCommandQueue> queue,
               id<MTLSharedEvent> access_event,
               bool participates_in_legacy_sync,
               bool legacy_default)
        : queue_(queue),
          access_event_(access_event),
          participates_in_legacy_sync_(participates_in_legacy_sync),
          legacy_default_(legacy_default) {}

    id<MTLCommandQueue> queue() const {
        return queue_;
    }

    id<MTLSharedEvent> access_event() const {
        return access_event_;
    }

    std::uint64_t reserve_access_value() {
        return next_access_value_++;
    }

    bool participates_in_legacy_sync() const {
        return participates_in_legacy_sync_;
    }

    bool is_legacy_default() const {
        return legacy_default_;
    }

    std::uint64_t latest_submission_value() const {
        return latest_submission_value_;
    }

    bool latest_submission_requires_wait() const {
        return latest_submission_requires_wait_;
    }

    void set_latest_submission_value(std::uint64_t value) {
        latest_submission_value_ = value;
        latest_submission_requires_wait_ = false;
    }

    void set_latest_host_barrier_value(std::uint64_t value) {
        latest_submission_value_ = value;
        latest_submission_requires_wait_ = true;
    }

    std::mutex& submission_mutex() {
        return submission_mutex_;
    }

    void add_pending_host_operation() {
        std::lock_guard<std::mutex> lock(host_operation_mutex_);
        ++pending_host_operations_;
    }

    void complete_pending_host_operation() {
        {
            std::lock_guard<std::mutex> lock(host_operation_mutex_);
            if (pending_host_operations_ > 0) --pending_host_operations_;
        }
        host_operation_cv_.notify_all();
    }

    void wait_host_operations() {
        std::unique_lock<std::mutex> lock(host_operation_mutex_);
        host_operation_cv_.wait(lock, [&] { return pending_host_operations_ == 0; });
    }

    // ── open batch ──────────────────────────────────────────────────────
    //
    // A command buffer costs about 100us to put through the queue, and CuMetal
    // used to spend one per kernel launch: a profile of a one-element kernel in
    // a tight loop sat 87% of its samples inside -[MTLCommandQueue
    // commandBuffer], blocked in _dispatch_semaphore_wait_slow waiting for a
    // slot. So consecutive launches on a stream now encode into one buffer and
    // one compute encoder, which is committed at the first point that needs the
    // work to have been submitted.
    //
    // A compute encoder is serial by default -- each dispatch completes before
    // the next begins -- so batching preserves the ordering CUDA promises within
    // a stream without any fence between the dispatches.
    //
    // Every method below is called with submission_mutex_ held except
    // flush_open_batch(), which takes it.

    enum class EncoderKind { kNone, kCompute, kBlit };

    bool has_open_batch() const { return open_buffer_ != nil; }
    bool batch_kind_is(EncoderKind kind) const { return open_kind_ == kind; }

    // The encoder for a given kind of work, switching the batch over to it when
    // the last operation needed the other one. A command buffer takes any
    // number of encoders in sequence, so a memcpy between two kernels costs an
    // endEncoding and a new encoder rather than a whole new command buffer.
    //
    // Switching is only sound because CuMetal asks for hazard tracking on its
    // heaps -- see heap_hazard_tracking_enabled. Metal gives encoder order the
    // force of a memory dependency for tracked resources and not for untracked
    // ones, and the first version of this ran with the heap's default, which is
    // untracked. NVIDIA's asyncAPI came back with elements one increment short,
    // the copy-out having read them before the kernel wrote them, and only
    // above the heap threshold. mixed_encoder_batching_enabled is conditioned
    // on tracking rather than merely defaulted alongside it, so that
    // combination is not reachable.
    id<MTLComputeCommandEncoder> batch_compute_encoder() {
        if (open_kind_ != EncoderKind::kCompute) {
            const bool had_encoder = open_encoder_ != nil;
            if (had_encoder) {
                if (encoder_fence_ == nil) {
                    encoder_fence_ = [[open_buffer_ device] newFence];
                }
                if (encoder_fence_ != nil && open_kind_ == EncoderKind::kBlit) {
                    [static_cast<id<MTLBlitCommandEncoder>>(open_encoder_) updateFence:encoder_fence_];
                }
            }
            end_open_encoder();
            open_encoder_ = [open_buffer_ computeCommandEncoder];
            open_kind_ = open_encoder_ != nil ? EncoderKind::kCompute : EncoderKind::kNone;
            if (had_encoder && encoder_fence_ != nil && open_encoder_ != nil) {
                [static_cast<id<MTLComputeCommandEncoder>>(open_encoder_) waitForFence:encoder_fence_];
            }
        }
        return static_cast<id<MTLComputeCommandEncoder>>(open_encoder_);
    }

    id<MTLBlitCommandEncoder> batch_blit_encoder() {
        if (open_kind_ != EncoderKind::kBlit) {
            const bool had_encoder = open_encoder_ != nil;
            if (had_encoder) {
                if (encoder_fence_ == nil) {
                    encoder_fence_ = [[open_buffer_ device] newFence];
                }
                if (encoder_fence_ != nil && open_kind_ == EncoderKind::kCompute) {
                    [static_cast<id<MTLComputeCommandEncoder>>(open_encoder_) updateFence:encoder_fence_];
                }
            }
            end_open_encoder();
            open_encoder_ = [open_buffer_ blitCommandEncoder];
            open_kind_ = open_encoder_ != nil ? EncoderKind::kBlit : EncoderKind::kNone;
            if (had_encoder && encoder_fence_ != nil && open_encoder_ != nil) {
                [static_cast<id<MTLBlitCommandEncoder>>(open_encoder_) waitForFence:encoder_fence_];
            }
        }
        return static_cast<id<MTLBlitCommandEncoder>>(open_encoder_);
    }
    std::uint64_t open_batch_value() const { return open_batch_value_; }
    unsigned open_batch_dispatches() const { return open_batch_dispatches_; }
    const std::vector<ResourceFenceReservation>& open_batch_waits() const {
        return open_batch_waits_;
    }

    void begin_batch(id<MTLCommandBuffer> command_buffer,
                     id<MTLCommandEncoder> encoder,
                     EncoderKind kind,
                     std::vector<ResourceFenceReservation> reservations,
                     std::vector<ResourceFenceReservation> waits,
                     std::uint64_t batch_value) {
        open_buffer_ = command_buffer;
        open_encoder_ = encoder;
        open_kind_ = kind;
        open_batch_reservations_ = std::move(reservations);
        open_batch_waits_ = std::move(waits);
        open_batch_value_ = batch_value;
        open_batch_dispatches_ = 1;
    }

    void note_batch_dispatch() { ++open_batch_dispatches_; }

    std::uint64_t flush_open_batch_locked() {
        if (open_buffer_ == nil) {
            return 0;
        }
        id<MTLCommandBuffer> command_buffer = open_buffer_;
        end_open_encoder();
        for (const ResourceFenceReservation& reservation : open_batch_reservations_) {
            [command_buffer encodeSignalEvent:reservation.event
                                        value:reservation.signal_value];
        }
        open_buffer_ = nil;
        open_batch_reservations_.clear();
        open_batch_waits_.clear();
        open_batch_value_ = 0;
        open_batch_dispatches_ = 0;
        [command_buffer commit];
        return add_pending(command_buffer);
    }

    std::string open_compute_encoder_label() {
        std::lock_guard<std::mutex> lock(submission_mutex_);
        if (open_encoder_ == nil || open_kind_ != EncoderKind::kCompute) return {};
        NSString* label = [open_encoder_ label];
        return label != nil ? std::string([label UTF8String]) : std::string{};
    }

    void flush_open_batch() {
        std::lock_guard<std::mutex> lock(submission_mutex_);
        (void)flush_open_batch_locked();
    }

    // `retained` lives until the command buffer is retired, like trap_status.
    std::uint64_t add_pending(id<MTLCommandBuffer> command_buffer, std::shared_ptr<Buffer> trap_status = {},
                              std::shared_ptr<Buffer> grid_barrier = {}, std::shared_ptr<Buffer> retained = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::uint64_t ticket = next_ticket_++;
        pending_buffers_.push_back(PendingBuffer{.ticket = ticket, .command_buffer = command_buffer,
                                                 .trap_status = std::move(trap_status),
                                                 .grid_barrier = std::move(grid_barrier),
                                                 .retained = std::move(retained)});
        return ticket;
    }

    // Every path that asks about completion has to submit the open batch first,
    // or it would report a ticket that does not cover work already issued, and
    // a caller that waits on it would read memory the GPU has not written.
    std::uint64_t tail_ticket() {
        flush_open_batch();
        std::lock_guard<std::mutex> lock(mutex_);
        return next_ticket_ - 1;
    }

    cudaError_t poll_completed(std::string* error_message) {
        flush_open_batch();
        for (;;) {
            // Completion consumption and the sticky trap error are atomic to
            // other host pollers; no observer may skip a removed failed ticket.
            std::lock_guard<std::mutex> lock(mutex_);
            if (trap_error_ != cudaSuccess) return trap_error_;
            if (pending_buffers_.empty()) return cudaSuccess;
            const PendingBuffer& front = pending_buffers_.front();
            const MTLCommandBufferStatus completion = [front.command_buffer status];
            if (completion != MTLCommandBufferStatusCompleted && completion != MTLCommandBufferStatusError)
                return cudaSuccess;
            cudaError_t status = check_launch_status(front.command_buffer, front.trap_status, error_message);
            if (front.trap_status &&
                (status == cudaErrorLaunchFailure || status == cudaErrorAssert))
                trap_error_ = status;
            if (status == cudaSuccess) {
                status = check_grid_barrier_status(front.grid_barrier, error_message);
                if (status != cudaSuccess) trap_error_ = status;
            }
            completed_ticket_ = front.ticket;
            pending_buffers_.erase(pending_buffers_.begin());
            if (status != cudaSuccess) return status;
        }
    }

    cudaError_t query_ticket(std::uint64_t ticket, bool* out_complete, std::string* error_message) {
        flush_open_batch();
        if (out_complete == nullptr) {
            if (error_message != nullptr) {
                *error_message = "query_ticket missing out_complete";
            }
            return cudaErrorInvalidValue;
        }

        if (ticket == 0) {
            *out_complete = true;
            return cudaSuccess;
        }

        const cudaError_t poll_status = poll_completed(error_message);
        if (poll_status != cudaSuccess) {
            return poll_status;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (trap_error_ != cudaSuccess) return trap_error_;
        if (ticket >= next_ticket_) {
            if (error_message != nullptr) {
                *error_message = "query_ticket received unknown ticket";
            }
            return cudaErrorInvalidValue;
        }

        *out_complete = (ticket <= completed_ticket_);
        return cudaSuccess;
    }

    cudaError_t wait_ticket(std::uint64_t ticket, std::string* error_message) {
        flush_open_batch();
        if (ticket == 0) {
            return cudaSuccess;
        }

        for (;;) {
            const cudaError_t poll_status = poll_completed(error_message);
            if (poll_status != cudaSuccess) {
                return poll_status;
            }

            id<MTLCommandBuffer> next_wait = nil;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (trap_error_ != cudaSuccess) return trap_error_;
                if (ticket >= next_ticket_) {
                    if (error_message != nullptr) {
                        *error_message = "wait_ticket received unknown ticket";
                    }
                    return cudaErrorInvalidValue;
                }
                if (ticket <= completed_ticket_) {
                    return cudaSuccess;
                }
                if (pending_buffers_.empty()) {
                    if (error_message != nullptr) {
                        *error_message = "wait_ticket has no pending command buffers";
                    }
                    return cudaErrorUnknown;
                }
                next_wait = pending_buffers_.front().command_buffer;
            }

            [next_wait waitUntilCompleted];
        }
    }

private:
    struct PendingBuffer {
        std::uint64_t ticket = 0;
        id<MTLCommandBuffer> command_buffer = nil;
        std::shared_ptr<Buffer> trap_status;
        std::shared_ptr<Buffer> grid_barrier;
        std::shared_ptr<Buffer> retained;
    };
    cudaError_t trap_error_ = cudaSuccess;

    id<MTLCommandQueue> queue_;
    id<MTLSharedEvent> access_event_;
    bool participates_in_legacy_sync_ = false;
    bool legacy_default_ = false;
    std::uint64_t next_access_value_ = 1;
    std::uint64_t latest_submission_value_ = 0;
    bool latest_submission_requires_wait_ = false;
    std::mutex submission_mutex_;
    mutable std::mutex mutex_;
    std::uint64_t next_ticket_ = 1;
    std::uint64_t completed_ticket_ = 0;
    std::vector<PendingBuffer> pending_buffers_;
    std::mutex host_operation_mutex_;
    std::condition_variable host_operation_cv_;
    std::size_t pending_host_operations_ = 0;
    void end_open_encoder() {
        if (open_encoder_ != nil) {
            [open_encoder_ endEncoding];
        }
        open_encoder_ = nil;
        open_kind_ = EncoderKind::kNone;
    }

    id<MTLCommandBuffer> open_buffer_ = nil;
    id<MTLCommandEncoder> open_encoder_ = nil;
    id<MTLFence> encoder_fence_ = nil;
    EncoderKind open_kind_ = EncoderKind::kNone;
    std::vector<ResourceFenceReservation> open_batch_reservations_;
    std::vector<ResourceFenceReservation> open_batch_waits_;
    std::uint64_t open_batch_value_ = 0;
    unsigned open_batch_dispatches_ = 0;
};

struct BackendState {
    struct HeapArena {
        id<MTLHeap> heap = nil;
        std::size_t size = 0;
    };

    std::mutex mutex;
    // Held for the whole of any submission that opens, extends or submits an
    // open batch, and taken before any stream's submission mutex. One thread at
    // a time may therefore submit another stream's batch while holding its own
    // stream's lock, which is what breaks the cross-stream wait described on
    // flush_other_open_batches.
    std::mutex batch_mutex;
    // Resource and legacy-default-stream reservations are one submission
    // transaction. Keeping them under one lock prevents cross-queue wait cycles
    // when host threads submit concurrently.
    std::mutex submission_fence_mutex;
    bool initialized = false;
    HeapMode heap_mode = HeapMode::kAuto;
    std::size_t heap_auto_threshold = kDefaultHeapAutoThresholdBytes;
    std::size_t heap_chunk_bytes = kDefaultHeapChunkBytes;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLSharedEvent> default_access_event = nil;
    std::shared_ptr<StreamImpl> default_stream;
    std::unordered_map<std::string, id<MTLLibrary>> library_cache;
    std::unordered_map<std::string, std::string> library_lowering_source;
    std::unordered_map<std::string, std::string> library_math_mode;
    struct CachedPipeline {
        id<MTLComputePipelineState> pipeline = nil;
        bool uses_lock_bank = false;
        bool uses_trap_status = false;
        bool uses_device_clock = false;
        bool uses_grid_barrier = false;
        bool uses_grid_y_offset = false;
        std::size_t static_threadgroup_memory_length = 0;
    };
    std::unordered_map<std::string, CachedPipeline> pipeline_cache;
    std::size_t max_threadgroup_memory_length = 0;
    // Readiness, published under its own short-lived lock. `mutex` is held
    // across Apple's compiler for the duration of a pipeline build, so a
    // readiness query taking it would wait on the compilation it is meant to
    // observe. Written only after every preparation stage has succeeded.
    std::mutex ready_mutex;
    std::unordered_set<std::string> ready_pipelines;
    // Which pipelines declare the 64-bit atomic lock bank, and the one bank
    // they all share. Read off the compiled function's own bindings rather than
    // carried alongside it: the metallib is the only thing that knows for
    // certain, and reading it there stays right whichever path -- runtime,
    // driver, or a prebuilt library -- produced the kernel.
    // Disk-backed MTLBinaryArchive per metallib, keyed by content hash, OS
    // build and GPU. Turns cold-process PSO creation into an archive load.
    std::unordered_map<std::string, id<MTLBinaryArchive>> binary_archives;
    std::unordered_map<std::string, std::string> binary_archive_paths;
    // Shared-memory spill variant per "metallib::kernel" (see
    // compiler/metal/src/shared_spill.h); nullopt when the library has none.
    struct SharedSpillVariant {
        std::string function_name;
        std::size_t static_bytes = 0;
    };
    std::unordered_map<std::string, std::optional<SharedSpillVariant>> shared_spill_variants;
    std::shared_ptr<Buffer> atomic_lock_bank;
    std::shared_ptr<Buffer> device_clock;
    std::vector<HeapArena> buffer_heaps;
    // Every live device allocation. A kernel can reach any of these through a
    // raw device address embedded in a struct, so the encoder must be told
    // about all of them, not just the ones bound as arguments.
    std::vector<id<MTLBuffer>> live_buffers;
    // Every live allocation (heap arenas, standalone buffers, registered host
    // memory), attached to every command queue. A kernel that follows a
    // device address stored in memory touches an allocation it never bound;
    // without residency the GPU read zeros and dropped the writes silently
    // (#224). Residency carries no usage declaration, so unlike
    // CUMETAL_USE_METAL_DEVICE_ADDRESSES' useResources it creates no hazard
    // dependency between streams. nil before macOS 15 or if creation fails.
    id residency_set = nil;
    std::vector<std::weak_ptr<StreamImpl>> streams;
};

BackendState& state();
std::vector<std::shared_ptr<StreamImpl>> collect_live_streams_locked(BackendState& backend);

std::vector<ResourceFenceReservation> encode_submission_waits(
    id<MTLCommandBuffer> command_buffer,
    const std::shared_ptr<StreamImpl>& stream_impl,
    std::vector<BufferImpl*> buffers,
    std::vector<ResourceFenceReservation>* out_waits = nullptr) {
    buffers.erase(std::remove(buffers.begin(), buffers.end(), nullptr), buffers.end());
    std::sort(buffers.begin(), buffers.end(), std::less<BufferImpl*>{});
    buffers.erase(std::unique(buffers.begin(), buffers.end()), buffers.end());

    std::vector<ResourceFenceReservation> reservations;
    BackendState& backend = state();
    std::scoped_lock lock(backend.mutex, backend.submission_fence_mutex);
    const std::shared_ptr<StreamImpl> submission_stream =
        stream_impl != nullptr ? stream_impl : backend.default_stream;
    if (submission_stream == nullptr) {
        return reservations;
    }

    id<MTLSharedEvent> signal_event = submission_stream->access_event();
    const std::uint64_t signal_value = submission_stream->reserve_access_value();
    std::vector<ResourceFenceReservation> waits;
    auto add_wait = [&](id<MTLSharedEvent> event, std::uint64_t value) {
        // Every StreamImpl owns exactly one command queue. Work committed to
        // that queue is already ordered, which is the ordering native Metal
        // clients (including VkFFT) rely on when they close one command buffer
        // and immediately submit the next. Waiting on our own access event at
        // every boundary only serializes the queue twice and is particularly
        // costly for alternating kernel/FFT phases. Keep emitting the signal:
        // another CUDA stream, backed by another queue, may need to wait on it
        // later. Only the same-stream wait is redundant.
        if (event == nil || value == 0 || event == signal_event) {
            return;
        }
        const bool duplicate = std::any_of(
            waits.begin(), waits.end(), [&](const ResourceFenceReservation& wait) {
                return wait.event == event && wait.signal_value == value;
            });
        if (!duplicate) {
            waits.push_back({.event = event, .signal_value = value});
        }
    };

    // GPU command buffers on one stream share one Metal command queue and are
    // ordered by commit order. A CUDA host function is different: its timeline
    // value is advanced by the CPU only after the callback returns, so the
    // completion command buffer must explicitly wait for that self-event.
    if (submission_stream->latest_submission_requires_wait()) {
        const std::uint64_t host_barrier_value =
            submission_stream->latest_submission_value();
        if (host_barrier_value != 0) {
            [command_buffer encodeWaitForEvent:submission_stream->access_event()
                                         value:host_barrier_value];
        }
    }

    if (submission_stream->is_legacy_default()) {
        const auto live_streams = collect_live_streams_locked(backend);
        for (const auto& user_stream : live_streams) {
            if (!user_stream->participates_in_legacy_sync()) {
                continue;
            }
            add_wait(user_stream->access_event(),
                     user_stream->latest_submission_value());
        }
    } else if (submission_stream->participates_in_legacy_sync() &&
               backend.default_stream != nullptr) {
        add_wait(backend.default_stream->access_event(),
                 backend.default_stream->latest_submission_value());
    }

    for (BufferImpl* buffer : buffers) {
        const auto [wait_event, wait_value] = buffer->last_access();
        add_wait(wait_event, wait_value);
        buffer->set_last_access(signal_event, signal_value);
    }
    submission_stream->set_latest_submission_value(signal_value);
    for (const ResourceFenceReservation& wait : waits) {
        [command_buffer encodeWaitForEvent:wait.event value:wait.signal_value];
    }
    if (out_waits != nullptr) {
        *out_waits = waits;
    }
    reservations.push_back({.event = signal_event, .signal_value = signal_value});
    return reservations;
}

// Submit every other stream's open batch.
//
// A submission waits on other streams by shared-event value -- the legacy
// default stream waits on each blocking stream's latest, and a blocking stream
// waits on the default stream's. Those values are reserved when a batch opens
// and only signalled when it is committed, so waiting on a stream whose batch is
// still open waits for a signal that will never come: the GPU sat on it until
// the command buffer timed out. Every submission that is not an extension of the
// caller's own batch therefore closes the others first.
//
// Called with backend.batch_mutex held, so no other thread is opening a batch
// while this runs, and the per-stream locks taken here cannot cycle against a
// thread taking them in the other order.
void flush_other_open_batches(const std::shared_ptr<StreamImpl>& self) {
    std::vector<std::shared_ptr<StreamImpl>> streams;
    {
        BackendState& backend = state();
        std::lock_guard<std::mutex> lock(backend.mutex);
        streams = collect_live_streams_locked(backend);
        if (backend.default_stream != nullptr) {
            streams.push_back(backend.default_stream);
        }
    }
    for (const std::shared_ptr<StreamImpl>& stream : streams) {
        if (stream == nullptr || stream == self) {
            continue;
        }
        stream->flush_open_batch();
    }
}

// Whether `buffers` can join a batch that already reserved `batch_value` on
// `stream_impl`'s access event -- that is, whether every wait the new work would
// need is already encoded on that command buffer. On success the buffers' last
// access is moved onto the batch, exactly as encode_submission_waits would have
// done for a fresh submission.
//
// Anything touched by another stream since the batch opened, or any legacy
// default-stream ordering that has moved on, means the answer is no and the
// caller submits the batch and starts a new one. The common case -- one stream
// launching over the same operands -- says yes, because after the first launch
// every buffer's last access is already this batch's.
bool try_extend_submission(const std::shared_ptr<StreamImpl>& stream_impl,
                           std::vector<BufferImpl*> buffers,
                           std::uint64_t batch_value,
                           const std::vector<ResourceFenceReservation>& encoded_waits) {
    buffers.erase(std::remove(buffers.begin(), buffers.end(), nullptr), buffers.end());
    std::sort(buffers.begin(), buffers.end(), std::less<BufferImpl*>{});
    buffers.erase(std::unique(buffers.begin(), buffers.end()), buffers.end());

    BackendState& backend = state();
    std::scoped_lock lock(backend.mutex, backend.submission_fence_mutex);
    if (stream_impl == nullptr) {
        return false;
    }
    id<MTLSharedEvent> signal_event = stream_impl->access_event();

    const auto covered = [&](id<MTLSharedEvent> event, std::uint64_t value) {
        if (event == nil || value == 0) {
            return true;
        }
        // Our own event at or below the batch's value is ordered by the encoder,
        // which runs its dispatches one after another.
        if (event == signal_event && value <= batch_value) {
            return true;
        }
        for (const ResourceFenceReservation& wait : encoded_waits) {
            if (wait.event == event && wait.signal_value >= value) {
                return true;
            }
        }
        return false;
    };

    if (stream_impl->is_legacy_default()) {
        const auto live_streams = collect_live_streams_locked(backend);
        for (const auto& user_stream : live_streams) {
            if (!user_stream->participates_in_legacy_sync()) {
                continue;
            }
            if (!covered(user_stream->access_event(),
                         user_stream->latest_submission_value())) {
                return false;
            }
        }
    } else if (stream_impl->participates_in_legacy_sync() &&
               backend.default_stream != nullptr) {
        if (!covered(backend.default_stream->access_event(),
                     backend.default_stream->latest_submission_value())) {
            return false;
        }
    }

    for (BufferImpl* buffer : buffers) {
        const auto [wait_event, wait_value] = buffer->last_access();
        if (!covered(wait_event, wait_value)) {
            return false;
        }
    }
    for (BufferImpl* buffer : buffers) {
        buffer->set_last_access(signal_event, batch_value);
    }
    return true;
}

// Dispatches encoded into one command buffer before it is submitted. Bounded so
// that a long run of launches still makes progress visible to the GPU and the
// buffer's own resource list stays reasonable; 0 turns batching off entirely,
// which is the way back to a command buffer per launch.
unsigned max_batch_dispatches() {
    static const unsigned value = [] {
        if (const char* v = std::getenv("CUMETAL_BATCH_DISPATCHES");
            v != nullptr && v[0] != '\0') {
            const long long parsed = std::atoll(v);
            if (parsed >= 0 && parsed <= 4096) return static_cast<unsigned>(parsed);
        }
        // Real applications alternate hundreds of short PP/update kernels
        // between synchronization points. A 64-dispatch cap forced extra
        // command-buffer commits in GROMACS's 98k-water step; 256 amortizes
        // those commits while retaining a finite progress/residency bound.
        return 256u;
    }();
    return value;
}

void encode_resource_signals(
    id<MTLCommandBuffer> command_buffer,
    const std::vector<ResourceFenceReservation>& reservations) {
    for (const ResourceFenceReservation& reservation : reservations) {
        [command_buffer encodeSignalEvent:reservation.event value:reservation.signal_value];
    }
}

BackendState& state() {
    // Runtime allocation objects can be destroyed by other translation-unit
    // statics after main returns. Keep the process-wide Metal state alive until
    // process teardown so their unregister path never touches a destroyed
    // mutex (cross-TU static destruction order is unspecified).
    static BackendState* kState = new BackendState;
    return *kState;
}

bool ensure_initialized(std::string* error_message) {
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    if (backend.initialized) {
        return true;
    }

    @autoreleasepool {
        backend.device = MTLCreateSystemDefaultDevice();
        if (backend.device == nil) {
            if (error_message != nullptr) {
                *error_message = "failed to create default Metal device";
            }
            return false;
        }

        backend.max_threadgroup_memory_length =
            static_cast<std::size_t>([backend.device maxThreadgroupMemoryLength]);
        backend.queue = [backend.device newCommandQueue];
        if (backend.queue == nil) {
            if (error_message != nullptr) {
                *error_message = "failed to create Metal command queue";
            }
            return false;
        }
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* descriptor = [[MTLResidencySetDescriptor alloc] init];
            descriptor.label = @"cumetal.allocations";
            descriptor.initialCapacity = 64;
            NSError* residency_error = nil;
            id<MTLResidencySet> set =
                [backend.device newResidencySetWithDescriptor:descriptor error:&residency_error];
            if (set != nil) {
                [backend.queue addResidencySet:set];
                backend.residency_set = set;
            }
        }
        backend.default_access_event = [backend.device newSharedEvent];
        if (backend.default_access_event == nil) {
            if (error_message != nullptr) {
                *error_message = "failed to create default resource fence event";
            }
            return false;
        }
        backend.default_stream = std::make_shared<StreamImpl>(
            backend.queue, backend.default_access_event, true, true);

        {
            const char* heap_env = std::getenv("CUMETAL_MTLHEAP_ALLOC");
            if (heap_env == nullptr || heap_env[0] == '\0') {
                backend.heap_mode = HeapMode::kAuto;
            } else if (env_truthy(heap_env)) {
                backend.heap_mode = HeapMode::kAlways;
            } else {
                backend.heap_mode = HeapMode::kDisabled;
            }
        }
        backend.heap_auto_threshold =
            parse_size_env(std::getenv("CUMETAL_MTLHEAP_THRESHOLD_BYTES"),
                           kDefaultHeapAutoThresholdBytes);
        backend.heap_chunk_bytes =
            parse_size_env(std::getenv("CUMETAL_MTLHEAP_CHUNK_BYTES"), kDefaultHeapChunkBytes);

        backend.initialized = true;
        return true;
    }
}

std::string to_lower_copy(const std::string& input) {
    std::string lowered = input;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return lowered;
}

int infer_multi_processor_count(const std::string& device_name) {
    const std::string lowered = to_lower_copy(device_name);

    if (lowered.find("m1 ultra") != std::string::npos) {
        return 48;
    }
    if (lowered.find("m1 max") != std::string::npos) {
        return 24;
    }
    if (lowered.find("m1 pro") != std::string::npos) {
        return 14;
    }
    if (lowered.find("m1") != std::string::npos) {
        return 8;
    }

    if (lowered.find("m2 ultra") != std::string::npos) {
        return 60;
    }
    if (lowered.find("m2 max") != std::string::npos) {
        return 30;
    }
    if (lowered.find("m2 pro") != std::string::npos) {
        return 16;
    }
    if (lowered.find("m2") != std::string::npos) {
        return 8;
    }

    if (lowered.find("m3 ultra") != std::string::npos) {
        return 60;
    }
    if (lowered.find("m3 max") != std::string::npos) {
        return 30;
    }
    if (lowered.find("m3 pro") != std::string::npos) {
        return 11;
    }
    if (lowered.find("m3") != std::string::npos) {
        return 8;
    }

    if (lowered.find("m4 ultra") != std::string::npos) {
        return 60;
    }
    if (lowered.find("m4 max") != std::string::npos) {
        return 32;
    }
    if (lowered.find("m4 pro") != std::string::npos) {
        return 16;
    }
    if (lowered.find("m4") != std::string::npos) {
        return 10;
    }

    return 8;
}

id<MTLLibrary> load_library_locked(BackendState& backend,
                                   const std::string& metallib_path,
                                   std::string* error_message) {
    const auto found = backend.library_cache.find(metallib_path);
    if (found != backend.library_cache.end()) {
        return found->second;
    }

    @autoreleasepool {
        NSString* path = [NSString stringWithUTF8String:metallib_path.c_str()];
        NSError* read_error = nil;
        NSData* data = [NSData dataWithContentsOfFile:path options:0 error:&read_error];
        if (data == nil || [data length] == 0) {
            if (error_message != nullptr) {
                *error_message = "failed to read metallib file: " + metallib_path;
                if (read_error != nil) {
                    *error_message += " (" + std::string([[read_error localizedDescription] UTF8String]) + ")";
                }
            }
            return nil;
        }

        bool is_cumetal_experimental = false;
        {
            const char* bytes = static_cast<const char*>([data bytes]);
            const size_t len = [data length];
            if (len > 32 &&
                (memmem(bytes, len, "cumetal-experimental", 20) != nullptr ||
                 memmem(bytes, len, "CuMetal experimental", 20) != nullptr ||
                 memmem(bytes, len, "experimental container", 20) != nullptr)) {
                is_cumetal_experimental = true;
            }
        }

        // Support runtime-compiled MSL sources (for direct-lowered kernels from PTX path).
        // These are stored with .metal suffix and compiled via newLibraryWithSource
        // (uses the system's Metal shader compiler; no xcrun metal CLI tools required).
        NSString* pathStr = [NSString stringWithUTF8String:metallib_path.c_str()];
        if ([pathStr hasSuffix:@".metal"]) {
            NSError* srcErr = nil;
            NSString* src = [NSString stringWithContentsOfFile:pathStr encoding:NSUTF8StringEncoding error:&srcErr];
            if (src == nil || src.length == 0) {
                if (error_message != nullptr) {
                    *error_message = "failed to read MSL source file: " + metallib_path;
                    if (srcErr != nil) {
                        *error_message += " (" + std::string([[srcErr localizedDescription] UTF8String]) + ")";
                    }
                }
                return nil;
            }
            // Report size/largest functions under CUMETAL_COMPILE_TIMING and
            // refuse sources over CUMETAL_MSL_SIZE_LIMIT before Apple's
            // compiler spends minutes on them. Only materialise UTF-8 when a
            // report or limit needs it (a UTF-16 unit is at most 3 bytes).
            if (common::compile_timing_enabled() ||
                std::getenv("CUMETAL_MSL_SIZE_LIMIT") != nullptr ||
                static_cast<std::size_t>(src.length) * 3u >= 16u * 1024u * 1024u) {
                const char* utf8 = [src UTF8String];
                std::string size_error;
                if (utf8 != nullptr &&
                    !common::check_metal_source_size(
                        std::string_view(utf8, std::strlen(utf8)),
                        std::filesystem::path(metallib_path).stem().string(), &size_error)) {
                    std::fprintf(stderr, "cumetal: %s\n", size_error.c_str());
                    if (error_message != nullptr) *error_message = size_error;
                    return nil;
                }
            }
            MTLCompileOptions* compileOpts = [[MTLCompileOptions alloc] init];
            // A source may pin its own math mode. Dekker FP32-pair arithmetic
            // needs exact IEEE rounding per step: under fast math the compiler
            // may reassociate `s - a.hi`, which is the very cancellation the
            // algorithm relies on to recover the error term. Only a marker in
            // the source can express that, since the global mode is a
            // process-wide policy.
            cumetal::MetalMathMode math_mode = cumetal::current_metal_math_mode();
            if ([src rangeOfString:@"cumetal-math-mode: safe"].location != NSNotFound) {
                math_mode = cumetal::MetalMathMode::kSafe;
            }
            if (@available(macOS 15.0, *)) {
                compileOpts.mathMode =
                    math_mode == cumetal::MetalMathMode::kSafe
                        ? MTLMathModeSafe
                        : MTLMathModeFast;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                compileOpts.fastMathEnabled =
                    math_mode == cumetal::MetalMathMode::kFast;
#pragma clang diagnostic pop
            }
            NSError* libErr = nil;
            id<MTLLibrary> srcLib = [&] {
                // Avoid traversing a large NSString when tracing is disabled.
                const std::size_t input_bytes = (common::CompileTrace::enabled() || common::compile_timing_enabled())
                    ? [src lengthOfBytesUsingEncoding:NSUTF8StringEncoding] : 0;
                common::CompilePhase trace("metal_new_library_with_source", input_bytes);
                return [backend.device newLibraryWithSource:src options:compileOpts error:&libErr];
            }();
            if (srcLib == nil) {
                if (libErr != nil) {
                    fprintf(stderr, "CUMETAL MSL COMPILE ERROR for %s: %s\n", metallib_path.c_str(), [[libErr localizedDescription] UTF8String]);
                }
                if (error_message != nullptr) {
                    *error_message = "newLibraryWithSource (MSL) failed for: " + metallib_path;
                    if (libErr != nil) {
                        *error_message += " (" + std::string([[libErr localizedDescription] UTF8String]) + ")";
                    }
                }
                return nil;
            }
            std::string lowering_source = "unknown";
            if ([src containsString:@"// cumetal-provenance: generic_nvvm_lowering"]) {
                lowering_source = "generic_nvvm_lowering";
            } else if ([src containsString:@"// cumetal-provenance: generic_ptx_lowering"]) {
                lowering_source = "generic_ptx_lowering";
            } else if ([src containsString:@"// cumetal-provenance: library_substitution"]) {
                lowering_source = "library_substitution";
            } else if ([src containsString:@"// cumetal-provenance: workload_specialization"]) {
                lowering_source = "workload_specialization";
            } else if ([src containsString:@"// cumetal-lowering: generic_ptx"]) {
                lowering_source = "generic_ptx_lowering";
            } else if ([src containsString:@"// cumetal-lowering: specialized_msl"]) {
                lowering_source = "workload_specialization";
            } else if ([src containsString:@"// cumetal-lowering: approximate_stub"]) {
                lowering_source = "unsupported";
            }
            backend.library_lowering_source[metallib_path] = lowering_source;
            backend.library_math_mode[metallib_path] =
                cumetal::metal_math_mode_name(math_mode);
            backend.library_cache.emplace(metallib_path, srcLib);
            return srcLib;
        }

        dispatch_data_t dispatch_data = dispatch_data_create(
            [data bytes], [data length], dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);

        NSError* library_error = nil;
        id<MTLLibrary> library = [backend.device newLibraryWithData:dispatch_data error:&library_error];
        if (library == nil) {
            if (error_message != nullptr) {
                *error_message = "newLibraryWithData failed for metallib: " + metallib_path;
                if (library_error != nil) {
                    *error_message +=
                        " (" + std::string([[library_error localizedDescription] UTF8String]) + ")";
                }
                if (is_cumetal_experimental) {
                    *error_message +=
                        " [CuMetal experimental test container - NOT a loadable production .metallib. "
                        "This occurs when the 'metal'/'metallib' tools were unavailable (CLT-only env, no full Xcode) "
                        "at the time this kernel was lowered or JIT-compiled. The kernel cannot execute on Metal/GPU. "
                        "Re-run with --n-gpu-layers 0 to force CPU, or install the metal toolchain for offload support.]";
                    // Auto-purge bad experimental from cache to avoid repeated failures on re-runs.
                    std::error_code ec;
                    std::filesystem::remove(metallib_path, ec);
                }
            }
            return nil;
        }

        backend.library_cache.emplace(metallib_path, library);
        backend.library_lowering_source[metallib_path] = "precompiled_metallib";
        backend.library_math_mode[metallib_path] = "precompiled";
        return library;
    }
}

bool binary_archive_enabled() {
    const char* value = std::getenv("CUMETAL_BINARY_ARCHIVE");
    return value == nullptr || (std::strcmp(value, "0") != 0 &&
                                std::strcmp(value, "false") != 0 &&
                                std::strcmp(value, "FALSE") != 0);
}

std::string fnv1a_file_hex(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return {};
    std::uint64_t hash = 1469598103934665603ull;
    std::array<char, 16384> chunk{};
    while (input) {
        input.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize count = input.gcount();
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(chunk[static_cast<std::size_t>(i)]);
            hash *= 1099511628211ull;
        }
    }
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(hash));
    return buffer;
}

std::string sanitize_archive_component(std::string value) {
    for (char& c : value) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '-') {
            c = '_';
        }
    }
    return value;
}

// Returns the per-metallib binary archive, creating or loading it from the
// on-disk cache on first use. Any failure returns nil and the caller falls
// back to ordinary pipeline creation; the archive is purely an accelerator.
id<MTLBinaryArchive> load_binary_archive_locked(BackendState& backend,
                                                const std::string& metallib_path) {
    if (!binary_archive_enabled() || backend.device == nil) return nil;
    const auto cached = backend.binary_archives.find(metallib_path);
    if (cached != backend.binary_archives.end()) return cached->second;

    const std::string hash = fnv1a_file_hex(metallib_path);
    if (hash.empty()) return nil;

    std::string directory;
    if (const char* env_dir = std::getenv("CUMETAL_BINARY_ARCHIVE_DIR");
        env_dir != nullptr && env_dir[0] != '\0') {
        directory = env_dir;
    } else if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        directory = std::string(home) + "/Library/Caches/cumetal/binary-archives";
    } else {
        return nil;
    }
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) return nil;

    const std::string gpu = sanitize_archive_component(
        backend.device.name != nil ? std::string([backend.device.name UTF8String])
                                   : "unknown-gpu");
    const std::string os = sanitize_archive_component(std::string(
        [[[NSProcessInfo processInfo] operatingSystemVersionString] UTF8String]));
    const std::string archive_path =
        directory + "/" + hash + "-" + gpu + "-" + os + ".archive";

    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
    for (int attempt = 0; attempt < 2; ++attempt) {
        MTLBinaryArchiveDescriptor* descriptor = [MTLBinaryArchiveDescriptor new];
        // A URL for a not-yet-existing archive is an error, not a creation
        // request: start empty and serialize to the path after adding
        // pipelines.
        descriptor.url = std::filesystem::exists(archive_path) ? url : nil;
        NSError* archive_error = nil;
        id<MTLBinaryArchive> archive =
            [backend.device newBinaryArchiveWithDescriptor:descriptor error:&archive_error];
        if (archive != nil) {
            backend.binary_archives.emplace(metallib_path, archive);
            backend.binary_archive_paths.emplace(metallib_path, archive_path);
            return archive;
        }
        // A corrupt or stale archive must not break launches: drop it and
        // retry once with a fresh archive at the same path.
        std::filesystem::remove(archive_path, ec);
    }
    return nil;
}

const BackendState::CachedPipeline* load_cached_pipeline_locked(BackendState& backend,
                                                                const std::string& metallib_path,
                                                                const std::string& kernel_name,
                                                                const std::string& cache_key,
                                                                std::string* error_message) {
    const auto found = backend.pipeline_cache.find(cache_key);
    if (found != backend.pipeline_cache.end()) {
        return &found->second;
    }

    id<MTLLibrary> library = load_library_locked(backend, metallib_path, error_message);
    if (library == nil) {
        return nullptr;
    }

    @autoreleasepool {
        NSString* function_name = [NSString stringWithUTF8String:kernel_name.c_str()];
        id<MTLFunction> function = [&] {
            common::CompilePhase trace("metal_new_function");
            return [library newFunctionWithName:function_name];
        }();
        if (function == nil) {
            if (error_message != nullptr) {
                *error_message = "failed to find kernel function: " + kernel_name;
                *error_message +=
                    " (possible cause: kernel was not emitted into this metallib because the CuMetal "
                    "lowering/emitter did not support constructs in the original .cu/PTX, or only an "
                    "experimental container was produced due to missing metal toolchain)";
            }
            return nil;
        }

        NSError* pipeline_error = nil;
        MTLComputePipelineReflection* reflection = nil;
        id<MTLBinaryArchive> binary_archive =
            load_binary_archive_locked(backend, metallib_path);
        MTLComputePipelineDescriptor* pipeline_descriptor = nil;
        id<MTLComputePipelineState> pipeline = nil;
        if (binary_archive != nil) {
            pipeline_descriptor = [MTLComputePipelineDescriptor new];
            pipeline_descriptor.computeFunction = function;
            pipeline_descriptor.binaryArchives = @[ binary_archive ];
            pipeline = [&] {
                common::CompilePhase trace("metal_new_compute_pipeline");
                return [backend.device
                    newComputePipelineStateWithDescriptor:pipeline_descriptor
                                                  options:MTLPipelineOptionBindingInfo
                                               reflection:&reflection
                                                    error:&pipeline_error];
            }();
            if (pipeline == nil) {
                pipeline_descriptor = nil;
                pipeline_error = nil;
            }
        }
        if (pipeline == nil) {
            pipeline = [&] {
                common::CompilePhase trace("metal_new_compute_pipeline");
                return [backend.device newComputePipelineStateWithFunction:function
                                                                  options:MTLPipelineOptionBindingInfo
                                                               reflection:&reflection
                                                                    error:&pipeline_error];
            }();
        } else {
            // Record the new pipeline in the archive and persist it so the
            // next process skips Apple's backend compile for this kernel.
            NSError* add_error = nil;
            if ([binary_archive addComputePipelineFunctionsWithDescriptor:pipeline_descriptor
                                                                    error:&add_error]) {
                const auto path_found = backend.binary_archive_paths.find(metallib_path);
                if (path_found != backend.binary_archive_paths.end()) {
                    NSURL* archive_url = [NSURL
                        fileURLWithPath:[NSString
                                            stringWithUTF8String:path_found->second.c_str()]];
                    NSError* serialize_error = nil;
                    [binary_archive serializeToURL:archive_url error:&serialize_error];
                }
            }
        }
        if (pipeline == nil) {
            if (error_message != nullptr) {
                *error_message = "failed to create compute pipeline for function: " + kernel_name;
                if (pipeline_error != nil) {
                    *error_message +=
                        " (" + std::string([[pipeline_error localizedDescription] UTF8String]) + ")";
                }
            }
            return nil;
        }

        if ([pipeline threadExecutionWidth] != 32) {
            if (error_message != nullptr) {
                *error_message = "unsupported Metal threadExecutionWidth (expected 32)";
            }
            return nil;
        }

        // Matched on the reserved index, not the argument name: the name is a
        // courtesy the toolchain is free to drop, while index 29 is reserved
        // for this and nothing else may bind there.
        bool uses_lock_bank = false;
        bool uses_trap_status = false;
        bool uses_device_clock = false;
        bool uses_grid_barrier = false;
        bool uses_grid_y_offset = false;
        for (id<MTLBinding> binding in [reflection bindings]) {
            if ([binding type] != MTLBindingTypeBuffer) {
                continue;
            }
            // Initial trap ABI requires the CuMetal-generated name as well:
            // legacy kernels may use index 25 as an ordinary argument. Stripped
            // precompiled trap ABI needs separate metadata support.
            if ([binding index] == cumetal::abi::kTrapStatusBindingIndex &&
                [[binding name] isEqualToString:[NSString stringWithUTF8String:cumetal::abi::kTrapStatusName]]) uses_trap_status = true;
            if ([binding index] == cumetal::ptx::kAtomicLockBankBindingIndex) {
                uses_lock_bank = true;
            }
            if ([binding index] == cumetal::ptx::kDeviceClockBindingIndex) {
                uses_device_clock = true;
            }
            if ([binding index] == cumetal::ptx::kGridBarrierBindingIndex) {
                uses_grid_barrier = true;
            }
            if ([binding index] == cumetal::ptx::kGridYOffsetBindingIndex) {
                uses_grid_y_offset = true;
            }
        }
        BackendState::CachedPipeline entry{
            .pipeline = pipeline,
            .uses_lock_bank = uses_lock_bank,
            .uses_trap_status = uses_trap_status,
            .uses_device_clock = uses_device_clock,
            .uses_grid_barrier = uses_grid_barrier,
            .uses_grid_y_offset = uses_grid_y_offset,
            .static_threadgroup_memory_length =
                static_cast<std::size_t>([pipeline staticThreadgroupMemoryLength]),
        };
        auto [it, inserted] = backend.pipeline_cache.emplace(cache_key, entry);
        {
            std::lock_guard<std::mutex> ready_lock(backend.ready_mutex);
            backend.ready_pipelines.insert(cache_key);
        }
        return &it->second;
    }
}

id<MTLComputePipelineState> load_pipeline_locked(BackendState& backend,
                                                 const std::string& metallib_path,
                                                 const std::string& kernel_name,
                                                 std::string* error_message) {
    const std::string cache_key = metallib_path + "::" + kernel_name;
    const BackendState::CachedPipeline* entry =
        load_cached_pipeline_locked(backend, metallib_path, kernel_name, cache_key, error_message);
    return entry != nullptr ? entry->pipeline : nil;
}

// Metal has no 64-bit atomic, so a kernel that performs one serializes it
// behind a lock hashed out of this bank. One buffer serves every kernel and
// every stream in the process: that is what makes the exclusion device-wide
// rather than per-launch, which is the property the CUDA atomic has. Acquires
// are paired with releases inside the kernel, so the bank is back to all-zero
// when a launch ends and never needs re-zeroing.
//
// Only kernels that declare it get it bound. Binding a shared read-write buffer
// into every launch would invent hazards between kernels that never touch it.
//
// Its own mutex, and never called while holding the backend's: allocate_buffer
// takes that one, and taking it twice hangs the process before the GPU ever
// sees the launch.
std::shared_ptr<Buffer> ensure_atomic_lock_bank(std::string* error_message) {
    static std::mutex bank_mutex;
    std::lock_guard<std::mutex> guard(bank_mutex);
    BackendState& backend = state();
    if (backend.atomic_lock_bank != nullptr) {
        return backend.atomic_lock_bank;
    }
    const std::size_t bytes = cumetal::ptx::kAtomicLockBankSlots * sizeof(std::uint32_t);
    std::string alloc_error;
    std::shared_ptr<Buffer> bank;
    if (allocate_buffer(bytes, &bank, &alloc_error) != cudaSuccess || bank == nullptr ||
        bank->contents() == nullptr) {
        if (error_message != nullptr) {
            *error_message = "64-bit atomic lock bank allocation failed: " + alloc_error;
        }
        return nullptr;
    }
    std::memset(bank->contents(), 0, bytes);
    backend.atomic_lock_bank = bank;
    return bank;
}

// Public Metal exposes no shader-visible cycle counter. Kernels containing PTX
// clock/globaltimer reads instead share this atomic counter. The compiler adds a
// fixed quantum on each read, preserving unsigned monotonic/wraparound control
// flow while intentionally not promising cycle-accurate measurements.
std::shared_ptr<Buffer> ensure_device_clock(std::string* error_message) {
    static std::mutex clock_mutex;
    std::lock_guard<std::mutex> guard(clock_mutex);
    BackendState& backend = state();
    if (backend.device_clock != nullptr) {
        return backend.device_clock;
    }
    std::string alloc_error;
    std::shared_ptr<Buffer> counter;
    if (allocate_buffer(sizeof(std::uint32_t), &counter, &alloc_error) != cudaSuccess ||
        counter == nullptr || counter->contents() == nullptr) {
        if (error_message != nullptr) {
            *error_message = "device clock counter allocation failed: " + alloc_error;
        }
        return nullptr;
    }
    std::memset(counter->contents(), 0, sizeof(std::uint32_t));
    backend.device_clock = counter;
    return counter;
}

std::shared_ptr<Buffer> allocate_grid_barrier(std::string* error_message) {
    std::string alloc_error;
    std::shared_ptr<Buffer> barrier;
    constexpr std::size_t kBytes = cumetal::abi::kGridBarrierWords * sizeof(std::uint32_t);
    if (allocate_buffer(kBytes, &barrier, &alloc_error) != cudaSuccess ||
        barrier == nullptr || barrier->contents() == nullptr) {
        if (error_message != nullptr) {
            *error_message = "cooperative grid barrier allocation failed: " + alloc_error;
        }
        return nullptr;
    }
    std::memset(barrier->contents(), 0, kBytes);
    return barrier;
}

cudaError_t check_command_buffer_status(id<MTLCommandBuffer> command_buffer, std::string* error_message) {
    if ([command_buffer status] != MTLCommandBufferStatusError) {
        return cudaSuccess;
    }

    NSError* command_error = [command_buffer error];
    const cudaError_t mapped_error = map_command_buffer_error(command_error);
    std::string msg = "command buffer failed";
    if (command_error != nil) {
        msg += " (" + std::string([[command_error localizedDescription] UTF8String]) + ")";
    }
    if (error_message != nullptr) {
        *error_message = msg;
    }
    // Always log command buffer failures to stderr so they are visible.
    std::fprintf(stderr, "cumetal: MTL command buffer error: %s\n", msg.c_str());
    return mapped_error;
}

cudaError_t map_command_buffer_error(NSError* command_error) {
    if (command_error == nil) {
        return cudaErrorUnknown;
    }

    if (![[command_error domain] isEqualToString:MTLCommandBufferErrorDomain]) {
        return cudaErrorUnknown;
    }

    const MTLCommandBufferError code = static_cast<MTLCommandBufferError>([command_error code]);
    switch (code) {
        case MTLCommandBufferErrorTimeout:
            return cudaErrorLaunchTimeout;
        case MTLCommandBufferErrorPageFault:
            return cudaErrorIllegalAddress;
        case MTLCommandBufferErrorAccessRevoked:
            return cudaErrorDevicesUnavailable;
        case MTLCommandBufferErrorInternal:
            return cudaErrorUnknown;
        default:
            return cudaErrorUnknown;
    }
}

std::vector<std::shared_ptr<StreamImpl>> collect_live_streams_locked(BackendState& backend) {
    std::vector<std::shared_ptr<StreamImpl>> live;
    std::vector<std::weak_ptr<StreamImpl>> retained;
    retained.reserve(backend.streams.size());
    live.reserve(backend.streams.size());

    for (const std::weak_ptr<StreamImpl>& weak_stream : backend.streams) {
        if (auto stream = weak_stream.lock()) {
            live.push_back(stream);
            retained.push_back(stream);
        }
    }

    backend.streams.swap(retained);
    return live;
}

// Metal gives encoder order inside a command buffer the force of a memory
// dependency only for hazard-tracked resources. An MTLHeapDescriptor leaves
// hazard tracking off by default and the resources allocated from it inherit
// that, so CuMetal's heap allocations -- everything above
// CUMETAL_MTLHEAP_THRESHOLD_BYTES -- were the untracked ones, while a buffer
// created straight from the device is tracked. Asking for tracking puts the
// heap back on the same footing as the rest.
//
// It was worth measuring rather than assuming, since tracking is off by default
// presumably because it is not free. On HiGHS's PDLP loop over datt256 it is
// not measurable: 4.33s against 4.40s with a batch held to one encoder kind,
// and 4.07s against 4.03s with mixed kinds allowed, median of 5 either way,
// which is the wrong side of the noise to call a cost.
//
// CUMETAL_MTLHEAP_TRACKED=0 turns it off, which also disables mixed-encoder
// batching below, because that would then be silently wrong.
bool heap_hazard_tracking_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("CUMETAL_MTLHEAP_TRACKED");
        return v == nullptr || v[0] == '\0' || env_truthy(v);
    }();
    return enabled;
}

// Whether one batch may hold a blit and a compute encoder in turn rather than
// starting a new command buffer for the other kind. Worth 7.5% on the same
// datt256 loop, 4.40s to 4.07s, because cuPDLP puts a device-to-device copy
// between its reduction kernels every iteration.
//
// Conditioned on hazard tracking, not merely defaulted alongside it: without it
// the copy and the kernel have no dependency and the reader sees whatever was
// in the buffer. That failure is silent and partial -- 93,383 of 4,194,304
// elements in the regression test -- so it is not a combination to leave
// reachable by setting one variable.
bool mixed_encoder_batching_enabled() {
    static const bool enabled = [] {
        if (!heap_hazard_tracking_enabled()) return false;
        const char* v = std::getenv("CUMETAL_BATCH_MIXED_ENCODERS");
        return v == nullptr || v[0] == '\0' || env_truthy(v);
    }();
    return enabled;
}

// Buffers reached through a raw 64-bit device address stored inside a struct
// are never bound with setBuffer, so Metal does not know the dispatch touches
// them and they are not made resident. The GPU then reads zeros and silently
// drops writes, with no fault and no validation error. PhysX reaches most of
// its solver state exactly this way, through pointers inside device-resident
// descriptor structs, so every live allocation has to be marked.
//
// Only in that mode, though. Marking every live allocation read-write on every
// dispatch tells Metal each dispatch may write every buffer, which serializes
// work that has no real dependency: with it on unconditionally, a kernel on a
// non-blocking stream is ordered against an unrelated null-stream kernel and
// the two null-stream ordering tests fail. Gate it on the same environment
// switch that puts raw Metal device addresses into kernel arguments in the
// first place -- CUMETAL_USE_METAL_DEVICE_ADDRESSES, read here rather than
// plumbed down so the backend does not depend on the runtime layer.
bool metal_device_addresses_enabled() {
    static const bool enabled = [] {
        // Same rule as the runtime layer's use_metal_device_addresses(): set
        // to anything but 0/false. The two must not disagree about whether
        // kernel arguments carry raw device addresses.
        const char* v = std::getenv("CUMETAL_USE_METAL_DEVICE_ADDRESSES");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
    }();
    return enabled;
}

// Adds or removes one allocation from the residency set; caller holds the
// backend mutex.
void track_residency_locked(BackendState& backend, id allocation, bool resident) {
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> set = backend.residency_set;
        if (set == nil || allocation == nil) return;
        if (resident) {
            [set addAllocation:(id<MTLAllocation>)allocation];
        } else {
            [set removeAllocation:(id<MTLAllocation>)allocation];
        }
        [set commit];
    }
}

void unregister_live_buffer(id<MTLBuffer> buffer) {
    if (buffer == nil) {
        return;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    track_residency_locked(backend, buffer, false);
    auto& live = backend.live_buffers;
    for (auto it = live.begin(); it != live.end(); ++it) {
        if (*it == buffer) {
            live.erase(it);
            return;
        }
    }
}

void mark_allocations_resident(id<MTLComputeCommandEncoder> encoder, BackendState& backend) {
    if (!metal_device_addresses_enabled()) {
        return;
    }
    if (backend.residency_set != nil) {
        // Every live allocation (heap arenas, standalone buffers, registered
        // host memory) is already in backend.residency_set, attached to every
        // command queue. Residency declares no usage, so kernels can follow
        // raw Metal device addresses without per-dispatch useResources and
        // without losing cross-stream concurrency (#224). Intra-stream
        // ordering for pointer-reached writes is preserved by the serial
        // compute encoder plus an intra-encoder buffer barrier between batched
        // dispatches and an intra-stream MTLFence across mixed encoders.
        return;
    }
    cumetal::warn_once(
        "metal_device_address_residency",
        "CUMETAL_USE_METAL_DEVICE_ADDRESSES marks every live allocation "
        "read-write on every dispatch so kernels can follow raw device "
        "addresses; this removes cross-stream concurrency.");
    std::vector<id<MTLHeap>> heaps;
    std::vector<id<MTLBuffer>> buffers;
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        heaps.reserve(backend.buffer_heaps.size());
        for (const BackendState::HeapArena& arena : backend.buffer_heaps) {
            if (arena.heap != nil) {
                heaps.push_back(arena.heap);
            }
        }
        buffers = backend.live_buffers;
    }
    for (id<MTLHeap> heap : heaps) {
        [encoder useHeap:heap];
    }
    if (!buffers.empty()) {
        [encoder useResources:buffers.data()
                        count:buffers.size()
                        usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    }
}

id<MTLBuffer> allocate_buffer_from_heap_locked(BackendState& backend,
                                               std::size_t size,
                                               std::string* error_message) {
    constexpr MTLResourceOptions kBufferOptions = MTLResourceStorageModeShared;
    const MTLSizeAndAlign size_and_align =
        [backend.device heapBufferSizeAndAlignWithLength:size options:kBufferOptions];
    const std::size_t aligned_size = align_up(
        static_cast<std::size_t>(size_and_align.size), static_cast<std::size_t>(size_and_align.align));
    for (BackendState::HeapArena& arena : backend.buffer_heaps) {
        // Asking a heap for more than it has left is a Metal validation
        // failure, not just a nil result; only try arenas that can fit it.
        if (aligned_size > [arena.heap maxAvailableSizeWithAlignment:size_and_align.align]) {
            continue;
        }
        id<MTLBuffer> buffer = [arena.heap newBufferWithLength:size options:kBufferOptions];
        if (buffer != nil) {
            return buffer;
        }
    }

    const std::size_t arena_size = std::max(backend.heap_chunk_bytes, aligned_size);
    if (arena_size == 0) {
        if (error_message != nullptr) {
            *error_message = "heapBufferSizeAndAlignWithLength returned invalid size";
        }
        return nil;
    }

    MTLHeapDescriptor* descriptor = [[MTLHeapDescriptor alloc] init];
    if (heap_hazard_tracking_enabled()) {
        [descriptor setHazardTrackingMode:MTLHazardTrackingModeTracked];
    }
    [descriptor setStorageMode:MTLStorageModeShared];
    [descriptor setSize:arena_size];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 110000
    [descriptor setType:MTLHeapTypeAutomatic];
#endif

    id<MTLHeap> heap = [backend.device newHeapWithDescriptor:descriptor];
    if (heap == nil) {
        if (error_message != nullptr) {
            *error_message = "newHeapWithDescriptor failed";
        }
        return nil;
    }

    backend.buffer_heaps.push_back(BackendState::HeapArena{.heap = heap, .size = arena_size});
    track_residency_locked(backend, heap, true);
    id<MTLBuffer> buffer = [heap newBufferWithLength:size options:kBufferOptions];
    if (buffer == nil && error_message != nullptr) {
        *error_message = "newBufferWithLength from heap failed";
    }
    return buffer;
}

bool checked_matrix_span_bytes(std::size_t offset_bytes,
                               std::size_t span_bytes,
                               std::size_t buffer_length,
                               const char* label,
                               std::string* error_message) {
    if (offset_bytes > buffer_length || span_bytes > (buffer_length - offset_bytes)) {
        if (error_message != nullptr) {
            *error_message = std::string("matrix span exceeds buffer bounds for ") + label;
        }
        return false;
    }
    return true;
}

cudaError_t resolve_queue_for_stream(const std::shared_ptr<Stream>& stream,
                                     std::shared_ptr<StreamImpl>* out_stream_impl,
                                     id<MTLCommandQueue>* out_queue,
                                     std::string* error_message) {
    if (out_queue == nullptr) {
        if (error_message != nullptr) {
            *error_message = "missing output queue";
        }
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    if (stream != nullptr) {
        stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
        if (stream_impl == nullptr) {
            if (error_message != nullptr) {
                *error_message = "received unknown stream type";
            }
            return cudaErrorInvalidValue;
        }
    }

    BackendState& backend = state();
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        if (stream_impl == nullptr) {
            stream_impl = backend.default_stream;
        }
        *out_queue = stream_impl != nullptr ? stream_impl->queue() : backend.queue;
    }

    if (out_stream_impl != nullptr) {
        *out_stream_impl = std::move(stream_impl);
    }
    return cudaSuccess;
}

}  // namespace

cudaError_t initialize(std::string* error_message) {
    return ensure_initialized(error_message) ? cudaSuccess : cudaErrorInitializationError;
}

cudaError_t query_device_properties(DeviceProperties* out_properties, std::string* error_message) {
    if (out_properties == nullptr) {
        if (error_message != nullptr) {
            *error_message = "query_device_properties missing output";
        }
        return cudaErrorInvalidValue;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    DeviceProperties props;
    BackendState& backend = state();
    {
        std::lock_guard<std::mutex> lock(backend.mutex);

        NSString* ns_name = [backend.device name];
        if (ns_name != nil) {
            props.name = [ns_name UTF8String];
        }
        if (props.name.empty()) {
            props.name = "Apple GPU";
        }

        props.total_global_mem = static_cast<std::size_t>([backend.device recommendedMaxWorkingSetSize]);
        if (props.total_global_mem == 0) {
            props.total_global_mem =
                static_cast<std::size_t>([[NSProcessInfo processInfo] physicalMemory]);
        }

        props.shared_mem_per_block =
            static_cast<int>([backend.device maxThreadgroupMemoryLength]);

        const MTLSize max_threads_per_group = [backend.device maxThreadsPerThreadgroup];
        const std::uint64_t max_threads_product =
            static_cast<std::uint64_t>(max_threads_per_group.width) *
            static_cast<std::uint64_t>(max_threads_per_group.height) *
            static_cast<std::uint64_t>(max_threads_per_group.depth);
        // maxThreadsPerThreadgroup is a per-dimension envelope, not three
        // independent dimensions that may all be saturated simultaneously.
        // CUDA's architectural per-block ceiling is 1024 threads.
        const std::uint64_t cuda_max_threads_per_block = 1024;
        props.max_threads_per_block = static_cast<int>(
            std::min(max_threads_product, cuda_max_threads_per_block));

        props.multi_processor_count = infer_multi_processor_count(props.name);
    }

    *out_properties = std::move(props);
    return cudaSuccess;
}

cudaError_t query_device_memory(DeviceMemoryInfo* out_info, std::string* error_message) {
    if (out_info == nullptr) {
        if (error_message != nullptr) {
            *error_message = "query_device_memory missing output";
        }
        return cudaErrorInvalidValue;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }
    DeviceMemoryInfo info;
    BackendState& backend = state();
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        NSString* ns_name = [backend.device name];
        if (ns_name != nil) {
            info.name = [ns_name UTF8String];
        }
        info.registry_id = [backend.device registryID];
        info.recommended_working_set_bytes = [backend.device recommendedMaxWorkingSetSize];
        info.current_allocated_bytes = [backend.device currentAllocatedSize];
    }
    *out_info = std::move(info);
    return cudaSuccess;
}

cudaError_t prepare_kernel_pipeline(const std::string& metallib_path,
                                    const std::string& kernel_name,
                                    std::string* error_message) {
    if (metallib_path.empty() || kernel_name.empty()) {
        if (error_message != nullptr) {
            *error_message = "prepare_kernel_pipeline invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    if (kernel_pipeline_is_ready(metallib_path, kernel_name)) {
        return cudaSuccess;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    // Concurrent preparation of one kernel coalesces here: the loser of the
    // race takes the cache hit inside load_pipeline_locked rather than
    // compiling a second time.
    if (load_pipeline_locked(backend, metallib_path, kernel_name, error_message) == nil) {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

bool kernel_pipeline_is_ready(const std::string& metallib_path,
                              const std::string& kernel_name) {
    if (metallib_path.empty() || kernel_name.empty()) {
        return false;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.ready_mutex);
    return backend.ready_pipelines.contains(metallib_path + "::" + kernel_name);
}

static std::optional<BackendState::SharedSpillVariant> find_shared_spill_variant_locked(
    BackendState& backend, const std::string& metallib_path, const std::string& kernel_name);

cudaError_t query_kernel_properties(const std::string& metallib_path,
                                    const std::string& kernel_name,
                                    KernelProperties* out_properties,
                                    std::string* error_message) {
    if (out_properties == nullptr || metallib_path.empty() || kernel_name.empty()) {
        if (error_message != nullptr) {
            *error_message = "query_kernel_properties invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    // A kernel whose static shared memory exceeds Metal's limit has no
    // pipeline of its own; its spill variant describes it instead.
    std::optional<BackendState::SharedSpillVariant> spill;
    bool spill_only = false;
    id<MTLComputePipelineState> pipeline =
        load_pipeline_locked(backend, metallib_path, kernel_name, error_message);
    if (pipeline == nil) {
        spill = find_shared_spill_variant_locked(backend, metallib_path, kernel_name);
        if (!spill.has_value()) {
            return cudaErrorInvalidValue;
        }
        spill_only = true;
        pipeline = load_pipeline_locked(backend, metallib_path, spill->function_name, error_message);
        if (pipeline == nil) {
            return cudaErrorInvalidValue;
        }
    }
    out_properties->max_threads_per_threadgroup =
        static_cast<int>(std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup, 1024));
    out_properties->thread_execution_width =
        static_cast<int>(pipeline.threadExecutionWidth);
    out_properties->static_threadgroup_memory_bytes =
        spill_only ? spill->static_bytes
                   : static_cast<std::size_t>(pipeline.staticThreadgroupMemoryLength);
    out_properties->metallib_path = metallib_path;
    out_properties->kernel_name = kernel_name;
    return cudaSuccess;
}

static cudaError_t allocate_buffer_impl(std::size_t size, bool allow_heap,
                                        std::shared_ptr<Buffer>* out_buffer,
                                        std::string* error_message);

cudaError_t allocate_buffer(std::size_t size,
                            std::shared_ptr<Buffer>* out_buffer,
                            std::string* error_message) {
    return allocate_buffer_impl(size, true, out_buffer, error_message);
}

// Per-launch scratch (shared-memory spill buffers) is a standalone buffer:
// sub-allocating thousands of short-lived, differently sized buffers from the
// long-lived heap arenas did not give their space back in reusable form, and
// PhysX's PBD drape ran Metal out of memory after about a thousand spilled
// launches.
static cudaError_t allocate_transient_buffer(std::size_t size,
                                             std::shared_ptr<Buffer>* out_buffer,
                                             std::string* error_message) {
    return allocate_buffer_impl(size, false, out_buffer, error_message);
}

static cudaError_t allocate_buffer_impl(std::size_t size, bool allow_heap,
                                        std::shared_ptr<Buffer>* out_buffer,
                                        std::string* error_message) {
    if (out_buffer == nullptr || size == 0) {
        if (error_message != nullptr) {
            *error_message = "allocate_buffer invalid argument";
        }
        return cudaErrorInvalidValue;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);

    id<MTLBuffer> buffer = nil;
    bool use_heap = allow_heap &&
                    ((backend.heap_mode == HeapMode::kAlways) ||
                     (backend.heap_mode == HeapMode::kAuto &&
                      size >= backend.heap_auto_threshold));
    if (use_heap) {
        buffer = allocate_buffer_from_heap_locked(backend, size, error_message);
    }
    if (buffer == nil) {
        // A standalone buffer is tracked like any other non-heap allocation.
        use_heap = false;
        buffer = [backend.device newBufferWithLength:size options:MTLResourceStorageModeShared];
    }
    if (buffer == nil) {
        if (error_message != nullptr) {
            *error_message = "newBufferWithLength failed";
        }
        return cudaErrorMemoryAllocation;
    }
    if (error_message != nullptr) {
        error_message->clear();
    }

    if (std::getenv("CUMETAL_DEBUG_ALLOC") != nullptr) {
        std::fprintf(stderr,
                     "CUMETAL_ALLOC size=%zu heap=%d gpuAddress=0x%llx end=0x%llx\n",
                     size, use_heap ? 1 : 0,
                     static_cast<unsigned long long>([buffer gpuAddress]),
                     static_cast<unsigned long long>([buffer gpuAddress]) + size);
    }

    if (!use_heap) {
        backend.live_buffers.push_back(buffer);
        track_residency_locked(backend, buffer, true);
    }

    *out_buffer = std::make_shared<BufferImpl>(buffer, use_heap);
    return cudaSuccess;
}

cudaError_t wrap_host_buffer(void* ptr,
                             std::size_t size,
                             std::shared_ptr<Buffer>* out_buffer,
                             std::string* error_message) {
    if (ptr == nullptr || size == 0 || out_buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "wrap_host_buffer invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 ||
        reinterpret_cast<std::uintptr_t>(ptr) % static_cast<std::uintptr_t>(page) != 0) {
        if (error_message != nullptr) {
            *error_message = "wrap_host_buffer requires page-aligned host memory";
        }
        return cudaErrorInvalidValue;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    const std::size_t rounded =
        ((size + static_cast<std::size_t>(page) - 1) / static_cast<std::size_t>(page)) *
        static_cast<std::size_t>(page);
    // Nil deallocator: the caller owns the memory and cudaHostUnregister
    // (or process teardown) ends the registration; Metal must not free it.
    id<MTLBuffer> buffer = [backend.device newBufferWithBytesNoCopy:ptr
                                                             length:rounded
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
    if (buffer == nil) {
        if (error_message != nullptr) {
            *error_message = "newBufferWithBytesNoCopy failed";
        }
        return cudaErrorMemoryAllocation;
    }
    if (error_message != nullptr) {
        error_message->clear();
    }
    backend.live_buffers.push_back(buffer);
    track_residency_locked(backend, buffer, true);
    *out_buffer = std::make_shared<BufferImpl>(buffer, false);
    return cudaSuccess;
}

cudaError_t create_stream(std::shared_ptr<Stream>* out_stream,
                          std::string* error_message,
                          bool participates_in_legacy_sync) {
    if (out_stream == nullptr) {
        if (error_message != nullptr) {
            *error_message = "create_stream invalid argument";
        }
        return cudaErrorInvalidValue;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);

    id<MTLCommandQueue> queue = [backend.device newCommandQueue];
    if (queue == nil) {
        if (error_message != nullptr) {
            *error_message = "failed to create stream command queue";
        }
        return cudaErrorUnknown;
    }
    if (@available(macOS 15.0, *)) {
        if (backend.residency_set != nil) {
            [queue addResidencySet:(id<MTLResidencySet>)backend.residency_set];
        }
    }
    id<MTLSharedEvent> access_event = [backend.device newSharedEvent];
    if (access_event == nil) {
        if (error_message != nullptr) {
            *error_message = "failed to create stream resource fence event";
        }
        return cudaErrorUnknown;
    }

    std::shared_ptr<StreamImpl> stream =
        std::make_shared<StreamImpl>(
            queue, access_event, participates_in_legacy_sync, false);
    backend.streams.push_back(stream);
    *out_stream = stream;
    return cudaSuccess;
}

std::shared_ptr<Stream> legacy_default_stream() {
    if (!ensure_initialized(nullptr)) {
        return nullptr;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    return backend.default_stream;
}

cudaError_t destroy_stream(const std::shared_ptr<Stream>& stream, std::string* error_message) {
    if (stream == nullptr) {
        if (error_message != nullptr) {
            *error_message = "destroy_stream invalid argument";
        }
        return cudaErrorInvalidValue;
    }

    return stream_synchronize(stream, error_message);
}

std::string stream_open_compute_encoder_label(const std::shared_ptr<Stream>& stream) {
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) return {};
    @autoreleasepool {
        return stream_impl->open_compute_encoder_label();
    }
}

cudaError_t stream_synchronize(const std::shared_ptr<Stream>& stream, std::string* error_message) {
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_synchronize received unknown stream type";
        }
        return cudaErrorInvalidValue;
    }

    stream_impl->wait_host_operations();
    return stream_impl->wait_ticket(stream_impl->tail_ticket(), error_message);
}

cudaError_t stream_tail_ticket(const std::shared_ptr<Stream>& stream,
                               std::uint64_t* out_ticket,
                               std::string* error_message) {
    if (out_ticket == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_tail_ticket missing output";
        }
        return cudaErrorInvalidValue;
    }

    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_tail_ticket received unknown stream type";
        }
        return cudaErrorInvalidValue;
    }

    *out_ticket = stream_impl->tail_ticket();
    return cudaSuccess;
}

cudaError_t stream_query_ticket(const std::shared_ptr<Stream>& stream,
                                std::uint64_t ticket,
                                bool* out_complete,
                                std::string* error_message) {
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_query_ticket received unknown stream type";
        }
        return cudaErrorInvalidValue;
    }

    return stream_impl->query_ticket(ticket, out_complete, error_message);
}

cudaError_t stream_wait_ticket(const std::shared_ptr<Stream>& stream,
                               std::uint64_t ticket,
                               std::string* error_message) {
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_wait_ticket received unknown stream type";
        }
        return cudaErrorInvalidValue;
    }

    return stream_impl->wait_ticket(ticket, error_message);
}

cudaError_t stream_record_marker(const std::shared_ptr<Stream>& stream,
                                 std::uint64_t* out_ticket,
                                 std::shared_ptr<EventMarker>* out_marker,
                                 std::string* error_message) {
    if (out_ticket == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_record_marker missing output";
        }
        return cudaErrorInvalidValue;
    }
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "stream_record_marker received unknown stream type";
        }
        return cudaErrorInvalidValue;
    }

    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);

    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);
    @autoreleasepool {
        id<MTLCommandBuffer> marker = [stream_impl->queue() commandBuffer];
        if (marker == nil) {
            if (error_message != nullptr) {
                *error_message = "stream_record_marker failed to create command buffer";
            }
            return cudaErrorUnknown;
        }
        const auto fences = encode_submission_waits(marker, stream_impl, {});
        encode_resource_signals(marker, fences);
        *out_ticket = stream_impl->add_pending(marker);
        if (out_marker != nullptr) {
            *out_marker = std::make_shared<EventMarkerImpl>(marker);
        }
        [marker commit];
    }
    return cudaSuccess;
}

cudaError_t enqueue_host_function(const std::shared_ptr<Stream>& stream,
                                  std::function<void()> function,
                                  std::string* error_message) {
    if (!function) {
        if (error_message != nullptr) {
            *error_message = "enqueue_host_function missing function";
        }
        return cudaErrorInvalidValue;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    std::shared_ptr<StreamImpl> stream_impl =
        std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream_impl == nullptr) {
        stream_impl = std::dynamic_pointer_cast<StreamImpl>(legacy_default_stream());
    }
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "enqueue_host_function received unknown stream type";
        }
        return cudaErrorInvalidValue;
    }

    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);

    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);
    id<MTLCommandQueue> queue = stream_impl->queue();
    @autoreleasepool {
        // The marker inherits all prior same-stream and legacy-default waits.
        id<MTLCommandBuffer> marker = [queue commandBuffer];
        if (marker == nil) {
            if (error_message != nullptr) {
                *error_message = "enqueue_host_function failed to create marker";
            }
            return cudaErrorUnknown;
        }
        const auto marker_fences = encode_submission_waits(marker, stream_impl, {});
        encode_resource_signals(marker, marker_fences);
        stream_impl->add_pending(marker);
        [marker commit];

        // Reserve a CPU-signalled event value. A completion command buffer
        // waits on it, making the host function a real stream operation:
        // later submissions and stream synchronization cannot overtake it.
        id<MTLSharedEvent> event = stream_impl->access_event();
        std::uint64_t host_done_value = 0;
        {
            BackendState& backend = state();
            std::scoped_lock lock(backend.mutex, backend.submission_fence_mutex);
            host_done_value = stream_impl->reserve_access_value();
            stream_impl->set_latest_host_barrier_value(host_done_value);
        }

        id<MTLCommandBuffer> completion = [queue commandBuffer];
        if (completion == nil) {
            // Release any future same-stream wait even on allocation failure.
            event.signaledValue = host_done_value;
            if (error_message != nullptr) {
                *error_message = "enqueue_host_function failed to create completion";
            }
            return cudaErrorUnknown;
        }
        const auto completion_fences =
            encode_submission_waits(completion, stream_impl, {});
        encode_resource_signals(completion, completion_fences);
        // encode_submission_waits reserves the completion command buffer's
        // later GPU signal and normally publishes it as the stream tail. For a
        // host function, however, cross-stream CUDA ordering is satisfied only
        // when the CPU callback itself has returned. Re-publish that
        // CPU-signalled value so a legacy-default submission waits on the host
        // barrier directly instead of relying on a same-event wait/signal
        // command buffer to relay it across queues.
        {
            BackendState& backend = state();
            std::scoped_lock lock(backend.mutex, backend.submission_fence_mutex);
            stream_impl->set_latest_host_barrier_value(host_done_value);
        }
        stream_impl->add_pending(completion);
        [completion commit];

        stream_impl->add_pending_host_operation();
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
            [marker waitUntilCompleted];
            try {
                function();
            } catch (...) {
                // CUDA host functions have no exception channel. Preserve
                // stream progress even if foreign C++ code throws.
            }
            event.signaledValue = host_done_value;
            stream_impl->complete_pending_host_operation();
        });
    }
    return cudaSuccess;
}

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
                     std::string* error_message) {
    const bool synchronous_default = stream == nullptr;
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || a_buffer == nullptr ||
        b_buffer == nullptr || c_buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_f32 invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    if (m == 0 || n == 0 || k == 0) {
        return cudaSuccess;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    auto* a_impl = dynamic_cast<BufferImpl*>(a_buffer.get());
    auto* b_impl = dynamic_cast<BufferImpl*>(b_buffer.get());
    auto* c_impl = dynamic_cast<BufferImpl*>(c_buffer.get());
    if (a_impl == nullptr || b_impl == nullptr || c_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_f32 unexpected buffer type";
        }
        return cudaErrorInvalidValue;
    }

    const std::size_t a_cols = static_cast<std::size_t>(transa ? m : k);
    const std::size_t b_cols = static_cast<std::size_t>(transb ? k : n);
    const std::size_t c_cols = static_cast<std::size_t>(n);
    const std::size_t a_span = static_cast<std::size_t>(lda) * a_cols * sizeof(float);
    const std::size_t b_span = static_cast<std::size_t>(ldb) * b_cols * sizeof(float);
    const std::size_t c_span = static_cast<std::size_t>(ldc) * c_cols * sizeof(float);

    if (!checked_matrix_span_bytes(a_offset_bytes, a_span, a_impl->length(), "A", error_message) ||
        !checked_matrix_span_bytes(b_offset_bytes, b_span, b_impl->length(), "B", error_message) ||
        !checked_matrix_span_bytes(c_offset_bytes, c_span, c_impl->length(), "C", error_message)) {
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    id<MTLCommandQueue> queue = nil;
    const cudaError_t queue_status =
        resolve_queue_for_stream(stream, &stream_impl, &queue, error_message);
    if (queue_status != cudaSuccess) {
        return queue_status;
    }
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_f32 failed to create command buffer";
            }
            return cudaErrorUnknown;
        }

        const NSUInteger left_rows = static_cast<NSUInteger>(b_cols);
        const NSUInteger left_cols = static_cast<NSUInteger>(transb ? n : k);
        const NSUInteger right_rows = static_cast<NSUInteger>(a_cols);
        const NSUInteger right_cols = static_cast<NSUInteger>(transa ? k : m);
        const NSUInteger result_rows = static_cast<NSUInteger>(n);
        const NSUInteger result_cols = static_cast<NSUInteger>(m);
        const NSUInteger interior_cols = static_cast<NSUInteger>(k);

        MPSMatrixDescriptor* left_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:left_rows
                                                  columns:left_cols
                                                 rowBytes:static_cast<NSUInteger>(ldb) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* right_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:right_rows
                                                  columns:right_cols
                                                 rowBytes:static_cast<NSUInteger>(lda) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* result_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:result_rows
                                                  columns:result_cols
                                                 rowBytes:static_cast<NSUInteger>(ldc) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];

        MPSMatrix* left =
            [[MPSMatrix alloc] initWithBuffer:b_impl->handle()
                                       offset:static_cast<NSUInteger>(b_offset_bytes)
                                   descriptor:left_desc];
        MPSMatrix* right =
            [[MPSMatrix alloc] initWithBuffer:a_impl->handle()
                                       offset:static_cast<NSUInteger>(a_offset_bytes)
                                   descriptor:right_desc];
        MPSMatrix* result =
            [[MPSMatrix alloc] initWithBuffer:c_impl->handle()
                                       offset:static_cast<NSUInteger>(c_offset_bytes)
                                   descriptor:result_desc];

        MPSMatrixMultiplication* op =
            [[MPSMatrixMultiplication alloc] initWithDevice:state().device
                                              transposeLeft:(transb ? YES : NO)
                                             transposeRight:(transa ? YES : NO)
                                                resultRows:result_rows
                                             resultColumns:result_cols
                                           interiorColumns:interior_cols
                                                      alpha:static_cast<double>(alpha)
                                                       beta:static_cast<double>(beta)];
        if (op == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_f32 failed to create MPSMatrixMultiplication";
            }
            return cudaErrorUnknown;
        }

        const auto fences =
            encode_submission_waits(command_buffer, stream_impl, {a_impl, b_impl, c_impl});
        [op encodeToCommandBuffer:command_buffer leftMatrix:left rightMatrix:right resultMatrix:result];
        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];

        if (!synchronous_default) {
            stream_impl->add_pending(command_buffer);
            return cudaSuccess;
        }

        [command_buffer waitUntilCompleted];
        return check_command_buffer_status(command_buffer, error_message);
    }
}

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
                              std::string* error_message) {
    const bool synchronous_default = stream == nullptr;
    const bool has_bias = epilogue == GemmEpilogue::kBias ||
                          epilogue == GemmEpilogue::kReluBias ||
                          epilogue == GemmEpilogue::kGeluBias;
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || ldd <= 0 ||
        a_buffer == nullptr || b_buffer == nullptr || c_buffer == nullptr ||
        d_buffer == nullptr || (has_bias && bias_buffer == nullptr) ||
        epilogue == GemmEpilogue::kNone) {
        if (error_message != nullptr) *error_message = "gemm_f32_epilogue invalid argument";
        return cudaErrorInvalidValue;
    }
    if (m == 0 || n == 0 || k == 0) return cudaSuccess;
    if (!ensure_initialized(error_message)) return cudaErrorInitializationError;

    auto* a_impl = dynamic_cast<BufferImpl*>(a_buffer.get());
    auto* b_impl = dynamic_cast<BufferImpl*>(b_buffer.get());
    auto* c_impl = dynamic_cast<BufferImpl*>(c_buffer.get());
    auto* d_impl = dynamic_cast<BufferImpl*>(d_buffer.get());
    auto* bias_impl = bias_buffer ? dynamic_cast<BufferImpl*>(bias_buffer.get()) : nullptr;
    if (a_impl == nullptr || b_impl == nullptr || c_impl == nullptr || d_impl == nullptr ||
        (has_bias && bias_impl == nullptr)) {
        if (error_message != nullptr) *error_message = "gemm_f32_epilogue unexpected buffer type";
        return cudaErrorInvalidValue;
    }
    const std::size_t a_cols = static_cast<std::size_t>(transa ? m : k);
    const std::size_t b_cols = static_cast<std::size_t>(transb ? k : n);
    if (!checked_matrix_span_bytes(a_offset_bytes,
                                   static_cast<std::size_t>(lda) * a_cols * sizeof(float),
                                   a_impl->length(), "A", error_message) ||
        !checked_matrix_span_bytes(b_offset_bytes,
                                   static_cast<std::size_t>(ldb) * b_cols * sizeof(float),
                                   b_impl->length(), "B", error_message) ||
        !checked_matrix_span_bytes(c_offset_bytes,
                                   static_cast<std::size_t>(ldc) * static_cast<std::size_t>(n) * sizeof(float),
                                   c_impl->length(), "C", error_message) ||
        !checked_matrix_span_bytes(d_offset_bytes,
                                   static_cast<std::size_t>(ldd) * static_cast<std::size_t>(n) * sizeof(float),
                                   d_impl->length(), "D", error_message) ||
        (has_bias && !checked_matrix_span_bytes(bias_offset_bytes,
                                                static_cast<std::size_t>(m) * sizeof(float),
                                                bias_impl->length(), "bias", error_message))) {
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    id<MTLCommandQueue> queue = nil;
    const cudaError_t queue_status =
        resolve_queue_for_stream(stream, &stream_impl, &queue, error_message);
    if (queue_status != cudaSuccess) return queue_status;
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) *error_message = "gemm_f32_epilogue failed to create command buffer";
            return cudaErrorUnknown;
        }

        // MPSMatrix views of column-major storage are the transposed
        // matrices; the graph transposes back where the math requires it.
        const int a_stored_rows = transa ? k : m;
        const int a_stored_cols = transa ? m : k;
        const int b_stored_rows = transb ? n : k;
        const int b_stored_cols = transb ? k : n;
        auto shape2 = [](int rows, int cols) {
            return @[ @(rows), @(cols) ];
        };

        // Compiled executables are cached per (shape, transpose, epilogue);
        // leading dimensions and buffer offsets are per-call tensor data.
        static std::mutex cache_mutex;
        static NSMutableDictionary<NSString*, NSDictionary*>* cache = nil;
        NSString* key = [NSString stringWithFormat:@"%d,%d,%d,%d,%d,%d",
                                                   m, n, k, transa ? 1 : 0,
                                                   transb ? 1 : 0,
                                                   static_cast<int>(epilogue)];
        NSDictionary* entry = nil;
        {
            std::lock_guard<std::mutex> guard(cache_mutex);
            if (cache == nil) cache = [[NSMutableDictionary alloc] init];
            entry = cache[key];
        }
        MPSGraphExecutable* executable = nil;
        NSArray<MPSGraphTensor*>* graph_inputs = nil;
        MPSGraphTensor* graph_target = nil;
        if (entry != nil) {
            executable = entry[@"exec"];
            graph_inputs = entry[@"inputs"];
            graph_target = entry[@"target"];
        } else {
            MPSGraph* graph = [[MPSGraph alloc] init];
            MPSGraphTensor* a_ph = [graph placeholderWithShape:shape2(a_stored_cols, a_stored_rows)
                                                      dataType:MPSDataTypeFloat32 name:@"a"];
            MPSGraphTensor* b_ph = [graph placeholderWithShape:shape2(b_stored_cols, b_stored_rows)
                                                      dataType:MPSDataTypeFloat32 name:@"b"];
            MPSGraphTensor* c_ph = [graph placeholderWithShape:shape2(n, m)
                                                      dataType:MPSDataTypeFloat32 name:@"c"];
            MPSGraphTensor* bias_ph = nil;
            if (has_bias) {
                bias_ph = [graph placeholderWithShape:shape2(m, 1)
                                             dataType:MPSDataTypeFloat32 name:@"bias"];
            }
            MPSGraphTensor* op_a = transa ? a_ph
                                          : [graph transposeTensor:a_ph dimension:0
                                                     withDimension:1 name:@"op_a"];
            MPSGraphTensor* op_b = transb ? b_ph
                                          : [graph transposeTensor:b_ph dimension:0
                                                     withDimension:1 name:@"op_b"];
            MPSGraphTensor* product = [graph matrixMultiplicationWithPrimaryTensor:op_a
                                                                   secondaryTensor:op_b
                                                                              name:@"gemm"];
            MPSGraphTensor* scaled = [graph multiplicationWithPrimaryTensor:product
                                                            secondaryTensor:[graph constantWithScalar:alpha
                                                                                             dataType:MPSDataTypeFloat32]
                                                                       name:@"alpha"];
            MPSGraphTensor* c_math = [graph transposeTensor:c_ph dimension:0
                                              withDimension:1 name:@"c_math"];
            MPSGraphTensor* beta_c = [graph multiplicationWithPrimaryTensor:c_math
                                                            secondaryTensor:[graph constantWithScalar:beta
                                                                                             dataType:MPSDataTypeFloat32]
                                                                       name:@"beta"];
            MPSGraphTensor* value = [graph additionWithPrimaryTensor:scaled
                                                     secondaryTensor:beta_c name:@"accumulate"];
            if (has_bias) {
                value = [graph additionWithPrimaryTensor:value
                                         secondaryTensor:bias_ph name:@"bias_add"];
            }
            if (epilogue == GemmEpilogue::kRelu || epilogue == GemmEpilogue::kReluBias) {
                value = [graph reLUWithTensor:value name:@"relu"];
            } else if (epilogue == GemmEpilogue::kGelu || epilogue == GemmEpilogue::kGeluBias) {
                // tanh-approximation GELU, matching the host epilogue.
                MPSGraphTensor* x2 = [graph multiplicationWithPrimaryTensor:value
                                                            secondaryTensor:value name:@"x2"];
                MPSGraphTensor* x3 = [graph multiplicationWithPrimaryTensor:x2
                                                            secondaryTensor:value name:@"x3"];
                MPSGraphTensor* inner_term = [graph multiplicationWithPrimaryTensor:x3
                                                                    secondaryTensor:[graph constantWithScalar:0.044715
                                                                                                     dataType:MPSDataTypeFloat32]
                                                                               name:@"x3_scaled"];
                MPSGraphTensor* inner_sum = [graph additionWithPrimaryTensor:value
                                                             secondaryTensor:inner_term name:@"gelu_sum"];
                MPSGraphTensor* inner = [graph multiplicationWithPrimaryTensor:inner_sum
                                                               secondaryTensor:[graph constantWithScalar:0.7978845608
                                                                                                dataType:MPSDataTypeFloat32]
                                                                          name:@"gelu_inner"];
                MPSGraphTensor* tanh_inner = [graph tanhWithTensor:inner name:@"gelu_tanh"];
                MPSGraphTensor* one_plus = [graph additionWithPrimaryTensor:tanh_inner
                                                            secondaryTensor:[graph constantWithScalar:1.0
                                                                                             dataType:MPSDataTypeFloat32]
                                                                       name:@"gelu_one_plus"];
                MPSGraphTensor* half_x = [graph multiplicationWithPrimaryTensor:value
                                                                secondaryTensor:[graph constantWithScalar:0.5
                                                                                                 dataType:MPSDataTypeFloat32]
                                                                           name:@"gelu_half"];
                value = [graph multiplicationWithPrimaryTensor:half_x
                                               secondaryTensor:one_plus name:@"gelu"];
            }
            graph_target = [graph transposeTensor:value dimension:0
                                    withDimension:1 name:@"d_transposed"];
            NSMutableArray<MPSGraphTensor*>* inputs = [NSMutableArray arrayWithObjects:a_ph, b_ph, c_ph, nil];
            NSMutableDictionary<MPSGraphTensor*, MPSGraphShapedType*>* feeds =
                [NSMutableDictionary dictionary];
            feeds[a_ph] = [[MPSGraphShapedType alloc] initWithShape:shape2(a_stored_cols, a_stored_rows)
                                                           dataType:MPSDataTypeFloat32];
            feeds[b_ph] = [[MPSGraphShapedType alloc] initWithShape:shape2(b_stored_cols, b_stored_rows)
                                                           dataType:MPSDataTypeFloat32];
            feeds[c_ph] = [[MPSGraphShapedType alloc] initWithShape:shape2(n, m)
                                                           dataType:MPSDataTypeFloat32];
            if (bias_ph != nil) {
                [inputs addObject:bias_ph];
                feeds[bias_ph] = [[MPSGraphShapedType alloc] initWithShape:shape2(m, 1)
                                                                  dataType:MPSDataTypeFloat32];
            }
            graph_inputs = inputs;
            executable = [graph compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:state().device]
                                            feeds:feeds
                                    targetTensors:@[ graph_target ]
                                 targetOperations:nil
                            compilationDescriptor:nil];
            if (executable == nil) {
                if (error_message != nullptr) *error_message = "gemm_f32_epilogue failed to compile MPSGraph";
                return cudaErrorUnknown;
            }
            std::lock_guard<std::mutex> guard(cache_mutex);
            cache[key] = @{@"exec" : executable, @"inputs" : graph_inputs, @"target" : graph_target};
        }

        auto make_matrix = [](BufferImpl* impl, std::size_t offset, int rows, int cols, int ld) {
            MPSMatrixDescriptor* descriptor =
                [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                                      columns:static_cast<NSUInteger>(cols)
                                                     rowBytes:static_cast<NSUInteger>(ld) * sizeof(float)
                                                     dataType:MPSDataTypeFloat32];
            return [[MPSMatrix alloc] initWithBuffer:impl->handle()
                                              offset:static_cast<NSUInteger>(offset)
                                          descriptor:descriptor];
        };
        MPSMatrix* matrix_a = make_matrix(a_impl, a_offset_bytes, a_stored_cols, a_stored_rows, lda);
        MPSMatrix* matrix_b = make_matrix(b_impl, b_offset_bytes, b_stored_cols, b_stored_rows, ldb);
        MPSMatrix* matrix_c = make_matrix(c_impl, c_offset_bytes, n, m, ldc);
        MPSMatrix* matrix_d = make_matrix(d_impl, d_offset_bytes, n, m, ldd);
        NSMutableArray<MPSGraphTensorData*>* input_data =
            [NSMutableArray arrayWithObjects:[[MPSGraphTensorData alloc] initWithMPSMatrix:matrix_a],
                                             [[MPSGraphTensorData alloc] initWithMPSMatrix:matrix_b],
                                             [[MPSGraphTensorData alloc] initWithMPSMatrix:matrix_c],
                                             nil];
        if (has_bias) {
            MPSMatrix* matrix_bias = make_matrix(bias_impl, bias_offset_bytes, m, 1, 1);
            [input_data addObject:[[MPSGraphTensorData alloc] initWithMPSMatrix:matrix_bias]];
        }
        MPSGraphTensorData* result_data = [[MPSGraphTensorData alloc] initWithMPSMatrix:matrix_d];

        MPSCommandBuffer* mps_buffer = [MPSCommandBuffer commandBufferWithCommandBuffer:command_buffer];
        std::vector<BufferImpl*> fence_buffers{a_impl, b_impl, c_impl, d_impl};
        if (bias_impl != nullptr) fence_buffers.push_back(bias_impl);
        const auto fences = encode_submission_waits(command_buffer, stream_impl, fence_buffers);
        [executable encodeToCommandBuffer:mps_buffer
                              inputsArray:input_data
                             resultsArray:@[ result_data ]
                      executionDescriptor:nil];
        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];

        if (!synchronous_default) {
            stream_impl->add_pending(command_buffer);
            return cudaSuccess;
        }
        [command_buffer waitUntilCompleted];
        return check_command_buffer_status(command_buffer, error_message);
    }
}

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
                     std::string* error_message) {
    const bool synchronous_default = stream == nullptr;
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 ||
        a_buffer == nullptr || b_buffer == nullptr || c_buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_f16 invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    if (m == 0 || n == 0 || k == 0) {
        return cudaSuccess;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    auto* a_impl = dynamic_cast<BufferImpl*>(a_buffer.get());
    auto* b_impl = dynamic_cast<BufferImpl*>(b_buffer.get());
    auto* c_impl = dynamic_cast<BufferImpl*>(c_buffer.get());
    if (a_impl == nullptr || b_impl == nullptr || c_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_f16 unexpected buffer type";
        }
        return cudaErrorInvalidValue;
    }

    constexpr std::size_t element_bytes = sizeof(std::uint16_t);
    const std::size_t a_cols = static_cast<std::size_t>(transa ? m : k);
    const std::size_t b_cols = static_cast<std::size_t>(transb ? k : n);
    const std::size_t c_cols = static_cast<std::size_t>(n);
    const std::size_t a_span = static_cast<std::size_t>(lda) * a_cols * element_bytes;
    const std::size_t b_span = static_cast<std::size_t>(ldb) * b_cols * element_bytes;
    const std::size_t c_span = static_cast<std::size_t>(ldc) * c_cols * element_bytes;
    if (!checked_matrix_span_bytes(a_offset_bytes, a_span, a_impl->length(), "A", error_message) ||
        !checked_matrix_span_bytes(b_offset_bytes, b_span, b_impl->length(), "B", error_message) ||
        !checked_matrix_span_bytes(c_offset_bytes, c_span, c_impl->length(), "C", error_message)) {
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    id<MTLCommandQueue> queue = nil;
    const cudaError_t queue_status =
        resolve_queue_for_stream(stream, &stream_impl, &queue, error_message);
    if (queue_status != cudaSuccess) {
        return queue_status;
    }
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_f16 failed to create command buffer";
            }
            return cudaErrorUnknown;
        }

        const NSUInteger left_rows = static_cast<NSUInteger>(b_cols);
        const NSUInteger left_cols = static_cast<NSUInteger>(transb ? n : k);
        const NSUInteger right_rows = static_cast<NSUInteger>(a_cols);
        const NSUInteger right_cols = static_cast<NSUInteger>(transa ? k : m);
        const NSUInteger result_rows = static_cast<NSUInteger>(n);
        const NSUInteger result_cols = static_cast<NSUInteger>(m);
        const NSUInteger interior_cols = static_cast<NSUInteger>(k);

        MPSMatrixDescriptor* left_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:left_rows
                                                  columns:left_cols
                                                 rowBytes:static_cast<NSUInteger>(ldb) * element_bytes
                                                 dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* right_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:right_rows
                                                  columns:right_cols
                                                 rowBytes:static_cast<NSUInteger>(lda) * element_bytes
                                                 dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* result_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:result_rows
                                                  columns:result_cols
                                                 rowBytes:static_cast<NSUInteger>(ldc) * element_bytes
                                                 dataType:MPSDataTypeFloat16];

        MPSMatrix* left = [[MPSMatrix alloc]
            initWithBuffer:b_impl->handle()
                     offset:static_cast<NSUInteger>(b_offset_bytes)
                 descriptor:left_desc];
        MPSMatrix* right = [[MPSMatrix alloc]
            initWithBuffer:a_impl->handle()
                     offset:static_cast<NSUInteger>(a_offset_bytes)
                 descriptor:right_desc];
        MPSMatrix* result = [[MPSMatrix alloc]
            initWithBuffer:c_impl->handle()
                     offset:static_cast<NSUInteger>(c_offset_bytes)
                 descriptor:result_desc];

        MPSMatrixMultiplication* op = [[MPSMatrixMultiplication alloc]
            initWithDevice:state().device
             transposeLeft:(transb ? YES : NO)
            transposeRight:(transa ? YES : NO)
               resultRows:result_rows
            resultColumns:result_cols
          interiorColumns:interior_cols
                     alpha:static_cast<double>(alpha)
                      beta:static_cast<double>(beta)];
        if (op == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_f16 failed to create MPSMatrixMultiplication";
            }
            return cudaErrorUnknown;
        }

        const auto fences =
            encode_submission_waits(command_buffer, stream_impl, {a_impl, b_impl, c_impl});
        [op encodeToCommandBuffer:command_buffer
                       leftMatrix:left
                      rightMatrix:right
                     resultMatrix:result];
        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];
        if (!synchronous_default) {
            stream_impl->add_pending(command_buffer);
            return cudaSuccess;
        }
        [command_buffer waitUntilCompleted];
        return check_command_buffer_status(command_buffer, error_message);
    }
}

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
                         std::string* error_message) {
    const bool synchronous_default = stream == nullptr;
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 ||
        a_buffer == nullptr || b_buffer == nullptr || c_buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_f16_f32 invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    if (m == 0 || n == 0 || k == 0) {
        return cudaSuccess;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    auto* a_impl = dynamic_cast<BufferImpl*>(a_buffer.get());
    auto* b_impl = dynamic_cast<BufferImpl*>(b_buffer.get());
    auto* c_impl = dynamic_cast<BufferImpl*>(c_buffer.get());
    if (a_impl == nullptr || b_impl == nullptr || c_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_f16_f32 unexpected buffer type";
        }
        return cudaErrorInvalidValue;
    }

    const std::size_t a_cols = static_cast<std::size_t>(transa ? m : k);
    const std::size_t b_cols = static_cast<std::size_t>(transb ? k : n);
    const std::size_t c_cols = static_cast<std::size_t>(n);
    const std::size_t a_span = static_cast<std::size_t>(lda) * a_cols * sizeof(std::uint16_t);
    const std::size_t b_span = static_cast<std::size_t>(ldb) * b_cols * sizeof(std::uint16_t);
    const std::size_t c_span = static_cast<std::size_t>(ldc) * c_cols * sizeof(float);
    if (!checked_matrix_span_bytes(a_offset_bytes, a_span, a_impl->length(), "A", error_message) ||
        !checked_matrix_span_bytes(b_offset_bytes, b_span, b_impl->length(), "B", error_message) ||
        !checked_matrix_span_bytes(c_offset_bytes, c_span, c_impl->length(), "C", error_message)) {
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    id<MTLCommandQueue> queue = nil;
    const cudaError_t queue_status =
        resolve_queue_for_stream(stream, &stream_impl, &queue, error_message);
    if (queue_status != cudaSuccess) {
        return queue_status;
    }
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_f16_f32 failed to create command buffer";
            }
            return cudaErrorUnknown;
        }

        const NSUInteger left_rows = static_cast<NSUInteger>(b_cols);
        const NSUInteger left_cols = static_cast<NSUInteger>(transb ? n : k);
        const NSUInteger right_rows = static_cast<NSUInteger>(a_cols);
        const NSUInteger right_cols = static_cast<NSUInteger>(transa ? k : m);
        const NSUInteger result_rows = static_cast<NSUInteger>(n);
        const NSUInteger result_cols = static_cast<NSUInteger>(m);

        MPSMatrixDescriptor* left_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:left_rows
                                                  columns:left_cols
                                                 rowBytes:static_cast<NSUInteger>(ldb) * sizeof(std::uint16_t)
                                                 dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* right_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:right_rows
                                                  columns:right_cols
                                                 rowBytes:static_cast<NSUInteger>(lda) * sizeof(std::uint16_t)
                                                 dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* result_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:result_rows
                                                  columns:result_cols
                                                 rowBytes:static_cast<NSUInteger>(ldc) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];

        MPSMatrix* left = [[MPSMatrix alloc] initWithBuffer:b_impl->handle()
                                                     offset:static_cast<NSUInteger>(b_offset_bytes)
                                                 descriptor:left_desc];
        MPSMatrix* right = [[MPSMatrix alloc] initWithBuffer:a_impl->handle()
                                                      offset:static_cast<NSUInteger>(a_offset_bytes)
                                                  descriptor:right_desc];
        MPSMatrix* result = [[MPSMatrix alloc] initWithBuffer:c_impl->handle()
                                                       offset:static_cast<NSUInteger>(c_offset_bytes)
                                                   descriptor:result_desc];
        MPSMatrixMultiplication* op = [[MPSMatrixMultiplication alloc]
            initWithDevice:state().device
             transposeLeft:(transb ? YES : NO)
            transposeRight:(transa ? YES : NO)
               resultRows:result_rows
            resultColumns:result_cols
          interiorColumns:static_cast<NSUInteger>(k)
                     alpha:static_cast<double>(alpha)
                      beta:static_cast<double>(beta)];
        if (op == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_f16_f32 failed to create MPSMatrixMultiplication";
            }
            return cudaErrorUnknown;
        }

        const auto fences =
            encode_submission_waits(command_buffer, stream_impl, {a_impl, b_impl, c_impl});
        [op encodeToCommandBuffer:command_buffer
                       leftMatrix:left
                      rightMatrix:right
                     resultMatrix:result];
        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];
        if (!synchronous_default) {
            stream_impl->add_pending(command_buffer);
            return cudaSuccess;
        }
        [command_buffer waitUntilCompleted];
        return check_command_buffer_status(command_buffer, error_message);
    }
}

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
                                     std::string* error_message) {
    const bool synchronous_default = stream == nullptr;
    if (batch_count < 0) {
        if (error_message != nullptr) {
            *error_message = "gemm_strided_batched_f32 invalid batch_count";
        }
        return cudaErrorInvalidValue;
    }
    if (batch_count == 0 || m == 0 || n == 0 || k == 0) {
        return cudaSuccess;
    }

    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || a_buffer == nullptr ||
        b_buffer == nullptr || c_buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_strided_batched_f32 invalid argument";
        }
        return cudaErrorInvalidValue;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    auto* a_impl = dynamic_cast<BufferImpl*>(a_buffer.get());
    auto* b_impl = dynamic_cast<BufferImpl*>(b_buffer.get());
    auto* c_impl = dynamic_cast<BufferImpl*>(c_buffer.get());
    if (a_impl == nullptr || b_impl == nullptr || c_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "gemm_strided_batched_f32 unexpected buffer type";
        }
        return cudaErrorInvalidValue;
    }

    const std::size_t a_cols = static_cast<std::size_t>(transa ? m : k);
    const std::size_t b_cols = static_cast<std::size_t>(transb ? k : n);
    const std::size_t c_cols = static_cast<std::size_t>(n);
    const std::size_t a_span = static_cast<std::size_t>(lda) * a_cols * sizeof(float);
    const std::size_t b_span = static_cast<std::size_t>(ldb) * b_cols * sizeof(float);
    const std::size_t c_span = static_cast<std::size_t>(ldc) * c_cols * sizeof(float);
    const std::size_t batch_index = static_cast<std::size_t>(batch_count - 1);
    const std::size_t a_total_span = batch_index * stridea_bytes + a_span;
    const std::size_t b_total_span = batch_index * strideb_bytes + b_span;
    const std::size_t c_total_span = batch_index * stridec_bytes + c_span;

    if (!checked_matrix_span_bytes(a_offset_bytes, a_total_span, a_impl->length(), "A", error_message) ||
        !checked_matrix_span_bytes(b_offset_bytes, b_total_span, b_impl->length(), "B", error_message) ||
        !checked_matrix_span_bytes(c_offset_bytes, c_total_span, c_impl->length(), "C", error_message)) {
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    id<MTLCommandQueue> queue = nil;
    const cudaError_t queue_status =
        resolve_queue_for_stream(stream, &stream_impl, &queue, error_message);
    if (queue_status != cudaSuccess) {
        return queue_status;
    }
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)stream_impl->flush_open_batch_locked();
    flush_other_open_batches(stream_impl);

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_strided_batched_f32 failed to create command buffer";
            }
            return cudaErrorUnknown;
        }

        const NSUInteger left_rows = static_cast<NSUInteger>(b_cols);
        const NSUInteger left_cols = static_cast<NSUInteger>(transb ? n : k);
        const NSUInteger right_rows = static_cast<NSUInteger>(a_cols);
        const NSUInteger right_cols = static_cast<NSUInteger>(transa ? k : m);
        const NSUInteger result_rows = static_cast<NSUInteger>(n);
        const NSUInteger result_cols = static_cast<NSUInteger>(m);
        const NSUInteger interior_cols = static_cast<NSUInteger>(k);

        MPSMatrixDescriptor* left_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:left_rows
                                                  columns:left_cols
                                                 rowBytes:static_cast<NSUInteger>(ldb) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* right_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:right_rows
                                                  columns:right_cols
                                                 rowBytes:static_cast<NSUInteger>(lda) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* result_desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:result_rows
                                                  columns:result_cols
                                                 rowBytes:static_cast<NSUInteger>(ldc) * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];

        MPSMatrixMultiplication* op =
            [[MPSMatrixMultiplication alloc] initWithDevice:state().device
                                              transposeLeft:(transb ? YES : NO)
                                             transposeRight:(transa ? YES : NO)
                                                resultRows:result_rows
                                             resultColumns:result_cols
                                           interiorColumns:interior_cols
                                                      alpha:static_cast<double>(alpha)
                                                       beta:static_cast<double>(beta)];
        if (op == nil) {
            if (error_message != nullptr) {
                *error_message = "gemm_strided_batched_f32 failed to create MPSMatrixMultiplication";
            }
            return cudaErrorUnknown;
        }

        const auto fences =
            encode_submission_waits(command_buffer, stream_impl, {a_impl, b_impl, c_impl});
        for (int batch = 0; batch < batch_count; ++batch) {
            const std::size_t bindex = static_cast<std::size_t>(batch);
            MPSMatrix* left =
                [[MPSMatrix alloc] initWithBuffer:b_impl->handle()
                                           offset:static_cast<NSUInteger>(b_offset_bytes + bindex * strideb_bytes)
                                       descriptor:left_desc];
            MPSMatrix* right =
                [[MPSMatrix alloc] initWithBuffer:a_impl->handle()
                                           offset:static_cast<NSUInteger>(a_offset_bytes + bindex * stridea_bytes)
                                       descriptor:right_desc];
            MPSMatrix* result =
                [[MPSMatrix alloc] initWithBuffer:c_impl->handle()
                                           offset:static_cast<NSUInteger>(c_offset_bytes + bindex * stridec_bytes)
                                       descriptor:result_desc];
            [op encodeToCommandBuffer:command_buffer leftMatrix:left rightMatrix:right resultMatrix:result];
        }

        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];
        if (!synchronous_default) {
            stream_impl->add_pending(command_buffer);
            return cudaSuccess;
        }

        [command_buffer waitUntilCompleted];
        return check_command_buffer_status(command_buffer, error_message);
    }
}

cudaError_t blit_copy(const std::shared_ptr<Buffer>& dst_buffer,
                      std::size_t dst_offset,
                      const std::shared_ptr<Buffer>& src_buffer,
                      std::size_t src_offset,
                      std::size_t bytes,
                      const std::shared_ptr<Stream>& stream,
                      std::string* error_message) {
    if (bytes == 0) {
        return cudaSuccess;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }
    auto* dst_impl = dynamic_cast<BufferImpl*>(dst_buffer.get());
    auto* src_impl = dynamic_cast<BufferImpl*>(src_buffer.get());
    if (dst_impl == nullptr || src_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "blit_copy received unexpected buffer type";
        }
        return cudaErrorInvalidValue;
    }

    std::shared_ptr<StreamImpl> stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    BackendState& backend = state();
    if (stream_impl == nullptr) {
        std::lock_guard<std::mutex> lock(backend.mutex);
        stream_impl = backend.default_stream;
    }
    if (stream_impl == nullptr) {
        if (error_message != nullptr) {
            *error_message = "blit_copy has no stream to submit on";
        }
        return cudaErrorInvalidValue;
    }

    std::unique_lock<std::mutex> batch_lock(backend.batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());

    @autoreleasepool {
        std::vector<BufferImpl*> fence_buffers{dst_impl, src_impl};
        id<MTLBlitCommandEncoder> encoder = nil;
        if (max_batch_dispatches() > 0 && stream_impl->has_open_batch() &&
            (mixed_encoder_batching_enabled() ||
             stream_impl->batch_kind_is(StreamImpl::EncoderKind::kBlit)) &&
            stream_impl->open_batch_dispatches() < max_batch_dispatches() &&
            try_extend_submission(stream_impl, fence_buffers, stream_impl->open_batch_value(),
                                  stream_impl->open_batch_waits())) {
            encoder = stream_impl->batch_blit_encoder();
            if (encoder != nil) {
                stream_impl->note_batch_dispatch();
            }
        }

        id<MTLCommandBuffer> command_buffer = nil;
        std::vector<ResourceFenceReservation> fences;
        if (encoder == nil) {
            (void)stream_impl->flush_open_batch_locked();
            flush_other_open_batches(stream_impl);
            command_buffer = [stream_impl->queue() commandBuffer];
            if (command_buffer == nil) {
                if (error_message != nullptr) {
                    *error_message = "blit_copy failed to create command buffer";
                }
                return cudaErrorUnknown;
            }
            std::vector<ResourceFenceReservation> waits;
            fences = encode_submission_waits(command_buffer, stream_impl,
                                             std::move(fence_buffers), &waits);
            encoder = [command_buffer blitCommandEncoder];
            if (encoder == nil) {
                if (error_message != nullptr) {
                    *error_message = "blit_copy failed to create blit encoder";
                }
                return cudaErrorUnknown;
            }
            if (max_batch_dispatches() > 0) {
                stream_impl->begin_batch(command_buffer, encoder,
                                         StreamImpl::EncoderKind::kBlit, fences,
                                         std::move(waits),
                                         fences.empty() ? 0 : fences.front().signal_value);
            }
        }

        [encoder copyFromBuffer:src_impl->handle()
                   sourceOffset:src_offset
                       toBuffer:dst_impl->handle()
              destinationOffset:dst_offset
                           size:bytes];

        if (max_batch_dispatches() > 0) {
            return cudaSuccess;
        }
        [encoder endEncoding];
        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];
        stream_impl->add_pending(command_buffer);
        return cudaSuccess;
    }
}

// The hidden buffers for grid Y offset, cooperative grid barrier, device
// clock and atomic lock bank bind at fixed reserved indices (26-29). The
// pipeline reflection that sets the corresponding needs_* flags matches on
// index alone -- precompiled libraries may strip parameter names -- so a
// kernel whose own arguments reach those indices is misdetected: a user
// argument at e.g. buffer(28) reads as a device-clock request and the hidden
// buffer then overwrites the caller's binding. The lowering refuses to place
// a hidden argument where launch arguments already reach (lower_to_llvm.cpp
// checks params.size() against each reserved index before appending), so an
// argument in this launch's own list bound to a reserved index proves the
// flag spurious and it must be cleared rather than clobber the argument.
static bool launch_arg_binds_index(const std::vector<KernelArg>& args,
                                   std::size_t index) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::size_t binding =
            args[i].binding_index == std::numeric_limits<std::size_t>::max()
                ? i
                : args[i].binding_index;
        if (binding == index) return true;
    }
    return false;
}

// The kernel's shared-memory spill variant, `<kernel>__cm_spill_s<static>`,
// if its library has one. Only a library that is already loaded is searched,
// so a failed load is never retried here; the answer is cached once known.
static std::optional<BackendState::SharedSpillVariant> find_shared_spill_variant_locked(
    BackendState& backend, const std::string& metallib_path, const std::string& kernel_name) {
    const std::string key = metallib_path + "::" + kernel_name;
    const auto cached = backend.shared_spill_variants.find(key);
    if (cached != backend.shared_spill_variants.end()) return cached->second;
    const auto loaded = backend.library_cache.find(metallib_path);
    if (loaded == backend.library_cache.end()) return std::nullopt;
    std::optional<BackendState::SharedSpillVariant> variant;
    id<MTLLibrary> library = loaded->second;
    if (library != nil) {
        @autoreleasepool {
            const std::string prefix = kernel_name + cumetal::abi::kSharedSpillKernelInfix;
            for (NSString* candidate in [library functionNames]) {
                const char* utf8 = [candidate UTF8String];
                if (utf8 == nullptr) continue;
                const std::string name(utf8);
                if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0)
                    continue;
                const std::string number = name.substr(prefix.size());
                if (number.find_first_not_of("0123456789") != std::string::npos) continue;
                variant = BackendState::SharedSpillVariant{
                    .function_name = name,
                    .static_bytes = static_cast<std::size_t>(std::stoull(number)),
                };
                break;
            }
        }
    }
    return backend.shared_spill_variants.emplace(key, std::move(variant)).first->second;
}

// CUDA refuses a launch whose static plus dynamic shared memory exceeds what
// the block may use (cudaErrorInvalidValue, nothing runs). Metal's limit is
// the device's maxThreadgroupMemoryLength, which the runtime also reports as
// sharedMemPerBlock and sharedMemPerBlockOptin. Passing a larger length to
// setThreadgroupMemoryLength is a Metal API violation: the validation layer
// aborts and the release driver may run the kernel with less memory than
// asked for, so the request is checked here, before anything is encoded.
static cudaError_t check_threadgroup_memory_locked(BackendState& backend,
                                                   id<MTLComputePipelineState> pipeline,
                                                   std::size_t dynamic_bytes,
                                                   std::string* error_message) {
    const std::size_t static_bytes =
        static_cast<std::size_t>(pipeline.staticThreadgroupMemoryLength);
    const std::size_t limit =
        static_cast<std::size_t>([backend.device maxThreadgroupMemoryLength]);
    if (dynamic_bytes > limit || static_bytes > limit - dynamic_bytes) {
        if (error_message != nullptr) {
            *error_message = "launch requests " + std::to_string(dynamic_bytes) +
                             " bytes of dynamic and " + std::to_string(static_bytes) +
                             " bytes of static threadgroup memory; the device limit is " +
                             std::to_string(limit);
        }
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

static cudaError_t select_launch_pipeline_locked(BackendState& backend,
                                                 const std::string& metallib_path,
                                                 const std::string& kernel_name,
                                                 std::size_t dynamic_bytes,
                                                 const BackendState::CachedPipeline** out_entry,
                                                 std::optional<std::size_t>* spill_static_bytes,
                                                 bool* out_cache_hit,
                                                 std::string* error_message);

cudaError_t validate_threadgroup_memory(const std::string& metallib_path,
                                        const std::string& kernel_name,
                                        std::size_t dynamic_bytes,
                                        bool* exceeds_limit,
                                        std::size_t* static_bytes,
                                        std::string* error_message) {
    if (static_bytes != nullptr) *static_bytes = 0;
    if (exceeds_limit == nullptr) {
        if (error_message != nullptr) {
            *error_message = "validate_threadgroup_memory invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    *exceeds_limit = false;
    if (metallib_path.empty() || kernel_name.empty()) {
        if (error_message != nullptr) {
            *error_message = "validate_threadgroup_memory invalid argument";
        }
        return cudaErrorInvalidValue;
    }
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }
    BackendState& backend = state();
    std::lock_guard<std::mutex> lock(backend.mutex);
    const BackendState::CachedPipeline* entry = nullptr;
    std::optional<std::size_t> spill_static;
    const cudaError_t status = select_launch_pipeline_locked(
        backend, metallib_path, kernel_name, dynamic_bytes, &entry, &spill_static, nullptr,
        error_message);
    if (entry == nullptr) {
        return status == cudaSuccess ? cudaErrorInvalidValue : status;
    }
    *exceeds_limit = status != cudaSuccess;
    if (static_bytes != nullptr) {
        *static_bytes = spill_static.has_value()
                            ? *spill_static
                            : entry->static_threadgroup_memory_length;
    }
    return cudaSuccess;
}

// Chooses the pipeline for a launch with `dynamic_bytes` of dynamic shared
// memory. The kernel's own pipeline is used whenever its static plus dynamic
// shared memory fits Metal's threadgroup limit, so such launches are
// unaffected by spilling. Otherwise its spill variant runs with __shared__
// storage in a device buffer; *spill_static_bytes is then set to the
// variant's static layout size. Without a variant the launch is refused.
// Metal accepts more threadgroup memory than maxThreadgroupMemoryLength, and
// Apple GPUs run such launches up to this size. Past it (measured on an M4 Pro)
// every threadgroup access returns wrong data, while the command buffer still
// completes without an error.
static constexpr std::size_t kUsableThreadgroupBytes = 64 * 1024;

static bool exceeds_usable_threadgroup_memory(id<MTLComputePipelineState> pipeline,
                                              std::size_t dynamic_bytes) {
    const auto static_bytes = static_cast<std::size_t>(pipeline.staticThreadgroupMemoryLength);
    return dynamic_bytes > kUsableThreadgroupBytes ||
           static_bytes > kUsableThreadgroupBytes - dynamic_bytes;
}

static bool strict_threadgroup_limit_enabled() {
    static const bool enabled = env_truthy(std::getenv("CUMETAL_STRICT_THREADGROUP_LIMIT"));
    return enabled;
}

static bool shared_spill_forced() {
    static const bool enabled = env_truthy(std::getenv("CUMETAL_SHARED_SPILL")) ||
                                env_truthy(std::getenv("MTL_DEBUG_LAYER")) ||
                                strict_threadgroup_limit_enabled();
    return enabled;
}

static cudaError_t select_launch_pipeline_locked(BackendState& backend,
                                                 const std::string& metallib_path,
                                                 const std::string& kernel_name,
                                                 std::size_t dynamic_bytes,
                                                 const BackendState::CachedPipeline** out_entry,
                                                 std::optional<std::size_t>* spill_static_bytes,
                                                 bool* out_cache_hit,
                                                 std::string* error_message) {
    *spill_static_bytes = std::nullopt;
    const std::size_t limit = backend.max_threadgroup_memory_length;
    std::string cache_key;
    cache_key.reserve(metallib_path.size() + 2 + kernel_name.size());
    cache_key.append(metallib_path);
    cache_key.append("::");
    cache_key.append(kernel_name);

    // Hot path: pipeline is already cached and fits within Metal's threadgroup
    // memory limit — one hash lookup, no Obj-C calls, no spill-variant scan.
    const auto fast_it = backend.pipeline_cache.find(cache_key);
    if (out_cache_hit != nullptr) {
        *out_cache_hit = (fast_it != backend.pipeline_cache.end());
    }
    if (fast_it != backend.pipeline_cache.end()) {
        const BackendState::CachedPipeline& entry = fast_it->second;
        if (dynamic_bytes <= limit &&
            entry.static_threadgroup_memory_length <= limit - dynamic_bytes) {
            *out_entry = &entry;
            return cudaSuccess;
        }
    }

    // A known variant whose static layout alone exceeds the limit means the
    // kernel's own pipeline cannot be created; do not retry it every launch.
    const auto known = backend.shared_spill_variants.find(cache_key);
    const bool spill_only = known != backend.shared_spill_variants.end() &&
                            known->second.has_value() && known->second->static_bytes > limit;
    cudaError_t status = cudaErrorInvalidValue;
    const BackendState::CachedPipeline* own = nullptr;
    if (!spill_only) {
        own = load_cached_pipeline_locked(backend, metallib_path, kernel_name, cache_key, error_message);
        if (own != nullptr) {
            status = check_threadgroup_memory_locked(backend, own->pipeline, dynamic_bytes, error_message);
            if (status == cudaSuccess) {
                *out_entry = own;
                return cudaSuccess;
            }
        }
    }
    const auto spill = find_shared_spill_variant_locked(backend, metallib_path, kernel_name);
    // The spill variant keeps __shared__ data in device memory: always correct,
    // but tile-heavy kernels (tensor-core GEMMs) run many times slower than
    // with Metal's oversized threadgroup memory. It is used when the kernel
    // has no pipeline of its own (static shared memory past the limit), when
    // the size is past what the GPU can address, under MTL_DEBUG_LAYER (which
    // rejects the oversized length), or on request.
    const bool own_unusable =
        own == nullptr || strict_threadgroup_limit_enabled() ||
        exceeds_usable_threadgroup_memory(own->pipeline, dynamic_bytes);
    const bool spill_preferred = own_unusable || shared_spill_forced();
    if (!spill.has_value() || !spill_preferred) {
        *out_entry = own;
        // No spill variant (legacy PTX lowering, hand-written Metal): keep the
        // pre-0.9 behaviour and hand the size to Metal. The request is still
        // within CUDA's limits (checked by the runtime), and Apple GPUs run
        // such launches in practice, but Metal does not promise it; warn once
        // per kernel so the dependence is visible (docs/known-gaps/runtime.md).
        if (!own_unusable && status == cudaErrorInvalidValue) {
            static std::unordered_set<std::string> warned;
            if (warned.insert(cache_key).second) {
                std::fprintf(stderr,
                             "cumetal: warning: kernel '%s': passing %zu bytes of dynamic shared "
                             "memory to Metal above its %zu-byte threadgroup limit%s\n",
                             kernel_name.c_str(), dynamic_bytes, limit,
                             spill.has_value() ? " (set CUMETAL_SHARED_SPILL=1 to spill to device memory)"
                                               : "; the kernel has no spill variant");
            }
            return cudaSuccess;
        }
        return status;
    }
    std::string spill_error;
    std::string spill_key;
    spill_key.reserve(metallib_path.size() + 2 + spill->function_name.size());
    spill_key.append(metallib_path);
    spill_key.append("::");
    spill_key.append(spill->function_name);
    const BackendState::CachedPipeline* spill_entry =
        load_cached_pipeline_locked(backend, metallib_path, spill->function_name, spill_key, &spill_error);
    if (spill_entry == nullptr) {
        // A spill variant that does not build must not make the launch worse
        // than having no variant: use the kernel's own pipeline as above.
        if (!own_unusable) {
            static std::unordered_set<std::string> warned;
            if (warned.insert(cache_key).second) {
                std::fprintf(stderr,
                             "cumetal: warning: shared-memory spill variant of '%s' failed to "
                             "build (%s); passing %zu bytes of dynamic shared memory to Metal\n",
                             kernel_name.c_str(), spill_error.c_str(), dynamic_bytes);
            }
            *out_entry = own;
            return cudaSuccess;
        }
        if (error_message != nullptr) *error_message = spill_error;
        return cudaErrorInvalidValue;
    }
    *out_entry = spill_entry;
    *spill_static_bytes = spill->static_bytes;
    return cudaSuccess;
}

cudaError_t launch_kernel(const std::string& metallib_path,
                          const std::string& kernel_name,
                          const LaunchConfig& config,
                          const std::vector<KernelArg>& args,
                          const std::shared_ptr<Stream>& stream,
                          std::string* error_message) {
    if (metallib_path.empty() || kernel_name.empty()) {
        if (error_message != nullptr) {
            *error_message = "launch_kernel requires metallib path and kernel name";
        }
        return cudaErrorInvalidValue;
    }

    if (args.size() > 31) {
        if (error_message != nullptr) {
            *error_message = "kernel argument count exceeds Metal argument index limit (31)";
        }
        return cudaErrorInvalidValue;
    }

    if (config.grid.x == 0 || config.grid.y == 0 || config.grid.z == 0 || config.block.x == 0 ||
        config.block.y == 0 || config.block.z == 0) {
        if (error_message != nullptr) {
            *error_message = "launch dimensions must be non-zero";
        }
        return cudaErrorInvalidValue;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    std::shared_ptr<StreamImpl> stream_impl;
    if (stream != nullptr) {
        stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
        if (stream_impl == nullptr) {
            if (error_message != nullptr) {
                *error_message = "launch_kernel received unknown stream type";
            }
            return cudaErrorInvalidValue;
        }
    }

    BackendState& backend = state();
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLCommandQueue> queue = nil;
    std::string lowering_source;
    std::string math_mode;
    bool compile_cache_hit = false;
    const bool trace_gpu = trace_gpu_enabled();
    std::shared_ptr<Buffer> trap_status;
    bool needs_trap_status = false;
    bool needs_lock_bank = false;
    bool needs_device_clock = false;
    bool needs_grid_barrier = false;
    bool needs_grid_y_offset = false;
    std::shared_ptr<Buffer> lock_bank;
    std::shared_ptr<Buffer> device_clock;
    std::shared_ptr<Buffer> grid_barrier;
    std::optional<std::size_t> spill_static_bytes;
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        const BackendState::CachedPipeline* cached = nullptr;
        const cudaError_t shared_status = select_launch_pipeline_locked(
            backend, metallib_path, kernel_name, config.shared_memory_bytes, &cached,
            &spill_static_bytes, &compile_cache_hit, error_message);
        if (shared_status != cudaSuccess || cached == nullptr) {
            return shared_status != cudaSuccess ? shared_status : cudaErrorInvalidValue;
        }
        pipeline = cached->pipeline;
        needs_trap_status = cached->uses_trap_status;
        needs_lock_bank = cached->uses_lock_bank;
        needs_device_clock = cached->uses_device_clock;
        needs_grid_barrier = cached->uses_grid_barrier;
        needs_grid_y_offset = cached->uses_grid_y_offset;
        if (trace_gpu) {
            lowering_source = "unknown";
            math_mode = "precompiled";
            const auto source_it = backend.library_lowering_source.find(metallib_path);
            if (source_it != backend.library_lowering_source.end()) {
                lowering_source = source_it->second;
            }
            const auto math_mode_it = backend.library_math_mode.find(metallib_path);
            if (math_mode_it != backend.library_math_mode.end()) {
                math_mode = math_mode_it->second;
            }
            if (!config.provenance.empty()) {
                lowering_source = config.provenance;
            }
        }

        if (stream_impl == nullptr) {
            stream_impl = backend.default_stream;
        }
        queue = stream_impl != nullptr ? stream_impl->queue() : backend.queue;
    }
    if (needs_lock_bank &&
        launch_arg_binds_index(args, cumetal::ptx::kAtomicLockBankBindingIndex)) {
        needs_lock_bank = false;
    }
    if (needs_device_clock &&
        launch_arg_binds_index(args, cumetal::ptx::kDeviceClockBindingIndex)) {
        needs_device_clock = false;
    }
    if (needs_grid_barrier &&
        launch_arg_binds_index(args, cumetal::ptx::kGridBarrierBindingIndex)) {
        needs_grid_barrier = false;
    }
    if (needs_grid_y_offset &&
        launch_arg_binds_index(args, cumetal::ptx::kGridYOffsetBindingIndex)) {
        needs_grid_y_offset = false;
    }
    if (needs_trap_status) {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto binding = args[i].binding_index == std::numeric_limits<std::size_t>::max()
                                     ? i : args[i].binding_index;
            if (binding == cumetal::abi::kTrapStatusBindingIndex) {
                if (error_message) *error_message = "kernel argument conflicts with trap status binding";
                return cudaErrorInvalidValue;
            }
        }
        const auto status = allocate_buffer(sizeof(std::uint32_t), &trap_status, error_message);
        if (status != cudaSuccess) return status;
        std::memset(trap_status->contents(), 0, sizeof(std::uint32_t));
    }
    // A spill variant's __shared__ storage: one slice per threadgroup of this
    // dispatch, sized for the whole grid and released when the command
    // buffer completes. Word 0 tells the kernel the slice stride.
    std::shared_ptr<Buffer> shared_spill;
    if (spill_static_bytes.has_value()) {
        if (launch_arg_binds_index(args, cumetal::abi::kSharedSpillBindingIndex)) {
            if (error_message) *error_message = "kernel argument conflicts with shared spill binding";
            return cudaErrorInvalidValue;
        }
        const std::uint64_t groups = static_cast<std::uint64_t>(config.grid.x) *
                                     config.grid.y * config.grid.z;
        const std::uint64_t stride =
            *spill_static_bytes + ((config.shared_memory_bytes + 15u) & ~std::uint64_t{15u});
        const std::uint64_t max_length = [state().device maxBufferLength];
        if (stride > std::numeric_limits<std::uint32_t>::max() ||
            groups > (max_length - cumetal::abi::kSharedSpillHeaderBytes) / std::max<std::uint64_t>(stride, 1)) {
            if (error_message) {
                *error_message = "shared memory for " + std::to_string(groups) +
                                 " threadgroups of " + std::to_string(stride) +
                                 " bytes exceeds the largest Metal buffer";
            }
            return cudaErrorMemoryAllocation;
        }
        const cudaError_t status = allocate_transient_buffer(
            cumetal::abi::kSharedSpillHeaderBytes + groups * stride, &shared_spill, error_message);
        if (status != cudaSuccess) return cudaErrorMemoryAllocation;
        auto* header = static_cast<std::uint32_t*>(shared_spill->contents());
        std::memset(header, 0, cumetal::abi::kSharedSpillHeaderBytes);
        header[0] = static_cast<std::uint32_t>(stride);
    }
    if (needs_lock_bank) {
        lock_bank = ensure_atomic_lock_bank(error_message);
        if (lock_bank == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    if (needs_device_clock) {
        device_clock = ensure_device_clock(error_message);
        if (device_clock == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    if (needs_grid_barrier) {
        grid_barrier = allocate_grid_barrier(error_message);
        if (grid_barrier == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    // Large WMMA grids can exceed macOS's per-command-buffer watchdog even
    // though every individual threadgroup is valid. Kernels opting into the
    // hidden block-Y offset ABI may be divided into independently committed
    // slices while retaining their original CUDA blockIdx.y values.
    constexpr unsigned int kMaxChunkGridY = 16;
    // A grid-sync kernel must stay one dispatch: slices committed one after
    // another can never all be resident, and each slice would count only its
    // own threadgroups at the barrier.
    if (needs_grid_y_offset && !needs_grid_barrier && config.grid.y > kMaxChunkGridY) {
        for (unsigned int y = 0; y < config.grid.y; y += kMaxChunkGridY) {
            LaunchConfig chunk = config;
            chunk.grid.y = std::min(kMaxChunkGridY, config.grid.y - y);
            chunk.grid_y_offset = config.grid_y_offset + y;
            chunk.disable_batching = true;
            const cudaError_t status = launch_kernel(
                metallib_path, kernel_name, chunk, args, stream, error_message);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());

    @autoreleasepool {
        std::vector<BufferImpl*> fence_buffers;
        fence_buffers.reserve(args.size() + config.resident_buffers.size());
        std::unordered_set<BufferImpl*> seen_fence_buffers;
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (args[i].kind == KernelArg::Kind::kBytes) {
                // Upper bound is CUDA's kernel parameter limit, not setBytes'
                // 4 KB cap; bind_byte_argument stages anything larger.
                if (args[i].bytes.empty() || args[i].bytes.size() > 32764) {
                    if (error_message != nullptr) {
                        *error_message = "kernel arg " + std::to_string(i) +
                                         " has invalid byte payload";
                    }
                    return cudaErrorInvalidValue;
                }
                continue;
            }
            if (args[i].buffer == nullptr) {
                continue;
            }
            auto* buffer_impl = dynamic_cast<BufferImpl*>(args[i].buffer.get());
            if (buffer_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "kernel arg " + std::to_string(i) +
                                     " has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            if (seen_fence_buffers.insert(buffer_impl).second) {
                fence_buffers.push_back(buffer_impl);
            }
        }
        for (std::size_t i = 0; i < config.resident_buffers.size(); ++i) {
            if (config.resident_buffers[i] == nullptr) continue;
            auto* buffer_impl =
                dynamic_cast<BufferImpl*>(config.resident_buffers[i].get());
            if (buffer_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "resident buffer " + std::to_string(i) +
                                     " has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            if (seen_fence_buffers.insert(buffer_impl).second) {
                fence_buffers.push_back(buffer_impl);
            }
        }
        // A per-launch completion handler needs a command buffer per launch, so
        // tracing turns batching off rather than reporting one buffer's timing
        // as if it were one kernel's.
        const bool trace_async =
            stream_impl != nullptr && trace_gpu_enabled();
        const bool batching_allowed =
            stream_impl != nullptr && !trap_status && !grid_barrier && !shared_spill && !trace_async &&
            !config.disable_batching && max_batch_dispatches() > 0;

        id<MTLComputeCommandEncoder> encoder = nil;
        bool batched = false;
        if (batching_allowed && stream_impl->has_open_batch() &&
            (mixed_encoder_batching_enabled() ||
             stream_impl->batch_kind_is(StreamImpl::EncoderKind::kCompute)) &&
            stream_impl->open_batch_dispatches() < max_batch_dispatches() &&
            try_extend_submission(stream_impl, fence_buffers,
                                  stream_impl->open_batch_value(),
                                  stream_impl->open_batch_waits())) {
            encoder = stream_impl->batch_compute_encoder();
            if (encoder != nil) {
                stream_impl->note_batch_dispatch();
                batched = true;
            }
        }

        id<MTLCommandBuffer> command_buffer = nil;
        std::vector<ResourceFenceReservation> fences;
        if (!batched) {
            // Whatever is open cannot serve this launch, and a fresh buffer must
            // come after it: it will wait on this stream's latest submission
            // value, which the open batch holds and has not signalled yet -- and
            // the same is true of every other stream it may wait on.
            (void)stream_impl->flush_open_batch_locked();
            flush_other_open_batches(stream_impl);
            command_buffer = [queue commandBuffer];
            if (command_buffer == nil) {
                if (error_message != nullptr) {
                    *error_message = "failed to create command buffer";
                }
                return cudaErrorUnknown;
            }
            std::vector<ResourceFenceReservation> waits;
            fences = encode_submission_waits(command_buffer, stream_impl,
                                             std::move(fence_buffers), &waits);
            encoder = [command_buffer computeCommandEncoder];
            if (encoder == nil) {
                if (error_message != nullptr) {
                    *error_message = "failed to create compute encoder";
                }
                return cudaErrorUnknown;
            }
            if (batching_allowed) {
                stream_impl->begin_batch(command_buffer, encoder,
                                         StreamImpl::EncoderKind::kCompute, fences,
                                         std::move(waits),
                                         fences.empty() ? 0 : fences.front().signal_value);
            }
        }

        label_compute_encoder_once(encoder, kernel_name);
        [encoder setComputePipelineState:pipeline];
        if (trap_status) {
            auto* buffer = dynamic_cast<BufferImpl*>(trap_status.get());
            [encoder setBuffer:buffer->handle() offset:0 atIndex:cumetal::abi::kTrapStatusBindingIndex];
        }
        if (shared_spill) {
            auto* buffer = dynamic_cast<BufferImpl*>(shared_spill.get());
            [encoder setBuffer:buffer->handle()
                        offset:0
                       atIndex:cumetal::abi::kSharedSpillBindingIndex];
        }
        if (batched && metal_device_addresses_enabled() && backend.residency_set != nil) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        mark_allocations_resident(encoder, backend);

        // Metal cannot infer residency for a resource referenced only by a GPU
        // virtual address loaded from another buffer. Texture/surface software
        // descriptors use exactly that pattern, so declare their payloads
        // explicitly while leaving the kernel's public argument ABI unchanged.
        for (const auto& resident : config.resident_buffers) {
            if (resident == nullptr) continue;
            auto* buffer_impl = dynamic_cast<BufferImpl*>(resident.get());
            [encoder useResource:buffer_impl->handle()
                         usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }

        for (std::size_t i = 0; i < args.size(); ++i) {
            const KernelArg& arg = args[i];
            const std::size_t binding_index =
                arg.binding_index == SIZE_MAX ? i : arg.binding_index;
            if (binding_index > 30) {
                if (error_message != nullptr) {
                    *error_message = "kernel arg " + std::to_string(i) +
                                     " has invalid Metal buffer index";
                }
                return cudaErrorInvalidValue;
            }
            if (arg.kind == KernelArg::Kind::kBuffer) {
                if (arg.buffer == nullptr) {
                    [encoder setBuffer:nil offset:0 atIndex:binding_index];
                    continue;
                }

                auto* buffer_impl = dynamic_cast<BufferImpl*>(arg.buffer.get());
                if (buffer_impl == nullptr) {
                    if (error_message != nullptr) {
                        *error_message = "kernel arg " + std::to_string(i) + " has unexpected buffer type";
                    }
                    return cudaErrorInvalidValue;
                }

                [encoder setBuffer:buffer_impl->handle() offset:arg.offset atIndex:binding_index];
            } else {
                if (arg.bytes.empty()) {
                    if (error_message != nullptr) {
                        *error_message = "kernel arg " + std::to_string(i) + " has empty byte payload";
                    }
                    return cudaErrorInvalidValue;
                }
                if (!bind_byte_argument(encoder, backend.device, arg.bytes, binding_index,
                                        "kernel arg " + std::to_string(i), error_message)) {
                    return cudaErrorInvalidValue;
                }
            }
        }

        if (lock_bank != nullptr) {
            auto* bank_impl = dynamic_cast<BufferImpl*>(lock_bank.get());
            if (bank_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "atomic lock bank has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            [encoder setBuffer:bank_impl->handle()
                        offset:0
                       atIndex:cumetal::ptx::kAtomicLockBankBindingIndex];
        }
        if (device_clock != nullptr) {
            auto* clock_impl = dynamic_cast<BufferImpl*>(device_clock.get());
            if (clock_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "device clock has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            [encoder setBuffer:clock_impl->handle()
                        offset:0
                       atIndex:cumetal::ptx::kDeviceClockBindingIndex];
        }
        if (grid_barrier != nullptr) {
            auto* barrier_impl = dynamic_cast<BufferImpl*>(grid_barrier.get());
            if (barrier_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "cooperative grid barrier has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            [encoder setBuffer:barrier_impl->handle()
                        offset:0
                       atIndex:cumetal::ptx::kGridBarrierBindingIndex];
        }
        if (needs_grid_y_offset) {
            const std::uint32_t offset = config.grid_y_offset;
            [encoder setBytes:&offset
                       length:sizeof(offset)
                      atIndex:cumetal::ptx::kGridYOffsetBindingIndex];
        }

        // A spill variant has no threadgroup(0) argument: its dynamic shared
        // memory is part of the spill buffer.
        if (config.shared_memory_bytes > 0 && !shared_spill) {
            [encoder setThreadgroupMemoryLength:config.shared_memory_bytes atIndex:0];
        }

        const MTLSize threadgroups = MTLSizeMake(config.grid.x, config.grid.y, config.grid.z);
        const MTLSize threads_per_threadgroup =
            MTLSizeMake(config.block.x, config.block.y, config.block.z);
        dispatch_threadgroups_named(encoder, kernel_name, threadgroups, threads_per_threadgroup);

        // The batch keeps the encoder open; flush ends it, signals and commits.
        if (batching_allowed) {
            return cudaSuccess;
        }

        [encoder endEncoding];
        encode_resource_signals(command_buffer, fences);

        if (trace_async) {
            const std::string trace_kernel = kernel_name;
            const std::string trace_source = lowering_source;
            const std::string trace_legacy_source =
                legacy_source_for_provenance(lowering_source);
            const std::string trace_semantic_quality =
                config.semantic_quality.empty()
                    ? semantic_quality_for_provenance(lowering_source)
                    : config.semantic_quality;
            const std::string trace_math_mode = math_mode;
            NSString* trace_device_name = [[backend.device name] description];
            const bool trace_cache_hit = compile_cache_hit;
            const unsigned int grid_x = config.grid.x;
            const unsigned int grid_y = config.grid.y;
            const unsigned int grid_z = config.grid.z;
            const unsigned int block_x = config.block.x;
            const unsigned int block_y = config.block.y;
            const unsigned int block_z = config.block.z;
            [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
              @autoreleasepool {
                cudaError_t completion_status =
                    check_launch_status(completed, trap_status, nullptr);
                if (completion_status == cudaSuccess) {
                    completion_status = check_grid_barrier_status(grid_barrier, nullptr);
                }
                const double duration_seconds =
                    [completed GPUEndTime] - [completed GPUStartTime];
                const long long duration_ns =
                    duration_seconds > 0.0
                        ? static_cast<long long>(duration_seconds * 1000000000.0)
                        : -1;
                const char* device_name = [trace_device_name UTF8String];
                std::fprintf(
                    stderr,
                    "CUMETAL_PROVENANCE event=kernel_launch kernel=\"%s\" "
                    "source=%s provenance=%s semantic_quality=%s "
                    "device=apple_gpu device_name=\"%s\" "
                    "math_mode=%s compile_cache_hit=%s launch_success=%s duration_ns=%lld "
                    "grid=(%u,%u,%u) block=(%u,%u,%u) unsupported_reason=\"\"\n",
                    trace_kernel.c_str(),
                    trace_legacy_source.c_str(),
                    trace_source.c_str(),
                    trace_semantic_quality.c_str(),
                    device_name != nullptr ? device_name : "Apple Metal GPU",
                    trace_math_mode.c_str(),
                    trace_cache_hit ? "true" : "false",
                    completion_status == cudaSuccess ? "true" : "false",
                    duration_ns,
                    grid_x,
                    grid_y,
                    grid_z,
                    block_x,
                    block_y,
                    block_z);
                std::fflush(stderr);
              }
            }];
        }

        if (stream_impl != nullptr && shared_spill) {
            // Release the spill buffer as soon as the GPU is done with it.
            // Holding it until the host next polls the stream lets a long run
            // of spilled launches between synchronizations pile up a
            // grid-sized buffer per launch until Metal runs out of memory.
            __block std::shared_ptr<Buffer> spill_hold = shared_spill;
            [command_buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
              spill_hold.reset();
            }];
        }

        [command_buffer commit];

        if (stream_impl != nullptr) {
            stream_impl->add_pending(command_buffer, trap_status, grid_barrier);
            shared_spill.reset();
            return cudaSuccess;
        }

        [command_buffer waitUntilCompleted];
        cudaError_t completion_status =
            check_launch_status(command_buffer, trap_status, error_message);
        if (completion_status == cudaSuccess) {
            completion_status = check_grid_barrier_status(grid_barrier, error_message);
        }
        if (trace_gpu_enabled()) {
            const char* device_name = [[[backend.device name] description] UTF8String];
            const char* legacy_source =
                legacy_source_for_provenance(lowering_source);
            const std::string semantic_quality =
                config.semantic_quality.empty()
                    ? semantic_quality_for_provenance(lowering_source)
                    : config.semantic_quality;
            const double duration_seconds =
                [command_buffer GPUEndTime] - [command_buffer GPUStartTime];
            const long long duration_ns =
                duration_seconds > 0.0
                    ? static_cast<long long>(duration_seconds * 1000000000.0)
                    : -1;
            std::fprintf(stderr,
                         "CUMETAL_PROVENANCE event=kernel_launch kernel=\"%s\" "
                         "source=%s provenance=%s semantic_quality=%s "
                         "device=apple_gpu device_name=\"%s\" "
                         "math_mode=%s compile_cache_hit=%s launch_success=%s duration_ns=%lld "
                         "grid=(%u,%u,%u) block=(%u,%u,%u) unsupported_reason=\"\"\n",
                         kernel_name.c_str(),
                         legacy_source,
                         lowering_source.c_str(),
                         semantic_quality.c_str(),
                         device_name != nullptr ? device_name : "Apple Metal GPU",
                         math_mode.c_str(),
                         compile_cache_hit ? "true" : "false",
                         completion_status == cudaSuccess ? "true" : "false",
                         duration_ns,
                         config.grid.x,
                         config.grid.y,
                         config.grid.z,
                         config.block.x,
                         config.block.y,
                         config.block.z);
            std::fflush(stderr);
        }
        return completion_status;
    }

    return cudaSuccess;
}

cudaError_t prepare_fft_r2c_3d_f32(const Fft3dR2CConfig& config,
                                   const std::shared_ptr<Stream>& stream,
                                   std::string* error_message) {
    if (!ensure_initialized(error_message)) return cudaErrorInitializationError;
    std::size_t real_span = 0;
    std::size_t complex_span = 0;
    if (!validate_fft_r2c_config(config, &real_span, &complex_span, error_message)) {
        return cudaErrorInvalidValue;
    }
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (stream != nullptr && stream_impl == nullptr) {
        if (error_message != nullptr) *error_message = "VkFFT received an unknown stream";
        return cudaErrorInvalidValue;
    }
    BackendState& backend = state();
    id<MTLCommandQueue> queue = nil;
    id<MTLDevice> device = nil;
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        if (stream_impl == nullptr) stream_impl = backend.default_stream;
        queue = stream_impl != nullptr ? stream_impl->queue() : backend.queue;
        device = backend.device;
    }
    if (queue == nil || device == nil) return cudaErrorInitializationError;

    std::lock_guard<std::mutex> plan_lock(vkfft_mutex());
    return get_or_create_vkfft_plan_locked(config, 0, 0, real_span, complex_span,
                                           device, queue, error_message) != nullptr
               ? cudaSuccess
               : cudaErrorInvalidValue;
}

cudaError_t fft_r2c_3d_f32(const Fft3dR2CConfig& config,
                           const std::shared_ptr<Buffer>& real_buffer,
                           std::size_t real_offset,
                           const std::shared_ptr<Buffer>& complex_buffer,
                           std::size_t complex_offset,
                           const std::shared_ptr<Stream>& stream,
                           std::string* error_message) {
    if (!ensure_initialized(error_message)) return cudaErrorInitializationError;
    if (real_buffer == nullptr || complex_buffer == nullptr) {
        if (error_message != nullptr) *error_message = "VkFFT requires real and complex buffers";
        return cudaErrorInvalidValue;
    }
    std::size_t real_span = 0;
    std::size_t complex_span = 0;
    if (!validate_fft_r2c_config(config, &real_span, &complex_span, error_message)) {
        return cudaErrorInvalidValue;
    }
    if (real_offset > real_buffer->length() ||
        real_span > real_buffer->length() - real_offset ||
        complex_offset > complex_buffer->length() ||
        complex_span > complex_buffer->length() - complex_offset) {
        if (error_message != nullptr) *error_message = "VkFFT layout exceeds buffer bounds";
        return cudaErrorInvalidValue;
    }

    auto* real_impl = dynamic_cast<BufferImpl*>(real_buffer.get());
    auto* complex_impl = dynamic_cast<BufferImpl*>(complex_buffer.get());
    auto stream_impl = std::dynamic_pointer_cast<StreamImpl>(stream);
    if (real_impl == nullptr || complex_impl == nullptr || (stream != nullptr && stream_impl == nullptr)) {
        if (error_message != nullptr) *error_message = "VkFFT received an unknown backend object";
        return cudaErrorInvalidValue;
    }

    BackendState& backend = state();
    id<MTLCommandQueue> queue = nil;
    id<MTLDevice> device = nil;
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        if (stream_impl == nullptr) stream_impl = backend.default_stream;
        queue = stream_impl != nullptr ? stream_impl->queue() : backend.queue;
        device = backend.device;
    }
    if (stream_impl == nullptr || queue == nil || device == nil) {
        if (error_message != nullptr) *error_message = "VkFFT has no Metal stream";
        return cudaErrorInitializationError;
    }

    std::unique_lock<std::mutex> plan_lock(vkfft_mutex());
    VkFftPlan* plan = get_or_create_vkfft_plan_locked(
        config, real_offset, complex_offset, real_span, complex_span,
        device, queue, error_message);
    if (plan == nullptr) return cudaErrorInvalidValue;

    std::unique_lock<std::mutex> batch_lock(backend.batch_mutex);
    std::unique_lock<std::mutex> submission_lock(stream_impl->submission_mutex());
    @autoreleasepool {
        (void)stream_impl->flush_open_batch_locked();
        flush_other_open_batches(stream_impl);

        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) *error_message = "VkFFT failed to create command buffer";
            return cudaErrorUnknown;
        }
        std::vector<ResourceFenceReservation> fences =
            encode_submission_waits(command_buffer, stream_impl, {real_impl, complex_impl});
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (encoder == nil) {
            if (error_message != nullptr) *error_message = "VkFFT failed to create compute encoder";
            return cudaErrorUnknown;
        }
        encoder.label = config.inverse ? @"VkFFT c2r_3d_f32" : @"VkFFT r2c_3d_f32";

        MTL::Buffer* real_handle =
            reinterpret_cast<MTL::Buffer*>((__bridge void*)real_impl->handle());
        MTL::Buffer* complex_handle =
            reinterpret_cast<MTL::Buffer*>((__bridge void*)complex_impl->handle());
        VkFFTLaunchParams launch{};
        launch.commandBuffer =
            reinterpret_cast<MTL::CommandBuffer*>((__bridge void*)command_buffer);
        launch.commandEncoder =
            reinterpret_cast<MTL::ComputeCommandEncoder*>((__bridge void*)encoder);
        launch.inputBuffer = &real_handle;
        launch.buffer = &complex_handle;
        launch.inputBufferOffset = real_offset;
        launch.bufferOffset = complex_offset;

        const VkFFTResult appended =
            VkFFTAppend(&plan->application, config.inverse ? 1 : -1, &launch);
        if (appended != VKFFT_SUCCESS) {
            [encoder endEncoding];
            encode_resource_signals(command_buffer, fences);
            [command_buffer commit];
            stream_impl->add_pending(command_buffer);
            if (error_message != nullptr) {
                *error_message = std::string("VkFFT dispatch failed: ") +
                                 getVkFFTErrorString(appended);
            }
            return cudaErrorUnknown;
        }
        [encoder endEncoding];
        encode_resource_signals(command_buffer, fences);
        if (trace_gpu_enabled()) {
            const bool inverse = config.inverse;
            NSString* device_name = [[device name] description];
            [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
              @autoreleasepool {
                const double duration_seconds =
                    [completed GPUEndTime] - [completed GPUStartTime];
                const long long duration_ns =
                    duration_seconds > 0.0
                        ? static_cast<long long>(duration_seconds * 1000000000.0)
                        : -1;
                std::fprintf(stderr,
                             "CUMETAL_PROVENANCE event=library_launch library=VkFFT "
                             "operation=%s source=specialized_msl provenance=library_substitution "
                             "semantic_quality=exact device=apple_gpu device_name=\"%s\" "
                             "launch_success=%s duration_ns=%lld\n",
                             inverse ? "c2r_3d_f32" : "r2c_3d_f32",
                             [device_name UTF8String],
                             check_command_buffer_status(completed, nullptr) == cudaSuccess
                                 ? "true" : "false",
                             duration_ns);
                std::fflush(stderr);
              }
            }];
        }
        [command_buffer commit];
        stream_impl->add_pending(command_buffer);
    }
    return cudaSuccess;
}

cudaError_t launch_kernel_timed(const std::string& metallib_path,
                                const std::string& kernel_name,
                                const LaunchConfig& config,
                                const std::vector<KernelArg>& args,
                                GpuTimingResult* out_timing,
                                std::string* error_message) {
    if (metallib_path.empty() || kernel_name.empty()) {
        if (error_message != nullptr) {
            *error_message = "launch_kernel_timed requires metallib path and kernel name";
        }
        return cudaErrorInvalidValue;
    }

    if (args.size() > 31) {
        if (error_message != nullptr) {
            *error_message = "kernel argument count exceeds Metal argument index limit (31)";
        }
        return cudaErrorInvalidValue;
    }

    if (config.grid.x == 0 || config.grid.y == 0 || config.grid.z == 0 || config.block.x == 0 ||
        config.block.y == 0 || config.block.z == 0) {
        if (error_message != nullptr) {
            *error_message = "launch dimensions must be non-zero";
        }
        return cudaErrorInvalidValue;
    }

    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    BackendState& backend = state();
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLCommandQueue> queue = nil;
    bool needs_lock_bank = false;
    bool needs_device_clock = false;
    bool needs_grid_barrier = false;
    bool needs_grid_y_offset = false;
    std::shared_ptr<Buffer> lock_bank;
    std::shared_ptr<Buffer> device_clock;
    std::shared_ptr<Buffer> grid_barrier;
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        const std::string pipeline_cache_key = metallib_path + "::" + kernel_name;
        const BackendState::CachedPipeline* cached =
            load_cached_pipeline_locked(backend, metallib_path, kernel_name, pipeline_cache_key, error_message);
        if (cached == nullptr) {
            return cudaErrorInvalidValue;
        }
        pipeline = cached->pipeline;
        const cudaError_t shared_status =
            check_threadgroup_memory_locked(backend, pipeline, config.shared_memory_bytes, error_message);
        // This path has no spill variant; as in select_launch_pipeline_locked,
        // a size within CUDA's limits but above Metal's goes to Metal unless
        // CUMETAL_STRICT_THREADGROUP_LIMIT is set or the GPU cannot address it.
        if (shared_status != cudaSuccess &&
            (strict_threadgroup_limit_enabled() ||
             exceeds_usable_threadgroup_memory(pipeline, config.shared_memory_bytes))) {
            return shared_status;
        }
        if (cached->uses_trap_status) {
            if (error_message) *error_message = "trap reporting unsupported on direct dispatch path";
            return cudaErrorNotSupported;
        }
        needs_lock_bank = cached->uses_lock_bank;
        needs_device_clock = cached->uses_device_clock;
        needs_grid_barrier = cached->uses_grid_barrier;
        needs_grid_y_offset = cached->uses_grid_y_offset;
        queue = backend.queue;
    }
    if (needs_lock_bank &&
        launch_arg_binds_index(args, cumetal::ptx::kAtomicLockBankBindingIndex)) {
        needs_lock_bank = false;
    }
    if (needs_device_clock &&
        launch_arg_binds_index(args, cumetal::ptx::kDeviceClockBindingIndex)) {
        needs_device_clock = false;
    }
    if (needs_grid_barrier &&
        launch_arg_binds_index(args, cumetal::ptx::kGridBarrierBindingIndex)) {
        needs_grid_barrier = false;
    }
    if (needs_grid_y_offset &&
        launch_arg_binds_index(args, cumetal::ptx::kGridYOffsetBindingIndex)) {
        needs_grid_y_offset = false;
    }
    if (needs_lock_bank) {
        lock_bank = ensure_atomic_lock_bank(error_message);
        if (lock_bank == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    if (needs_device_clock) {
        device_clock = ensure_device_clock(error_message);
        if (device_clock == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    if (needs_grid_barrier) {
        grid_barrier = allocate_grid_barrier(error_message);
        if (grid_barrier == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    const std::shared_ptr<StreamImpl> default_stream =
        std::dynamic_pointer_cast<StreamImpl>(legacy_default_stream());
    std::unique_lock<std::mutex> batch_lock(state().batch_mutex);
    std::unique_lock<std::mutex> submission_lock(default_stream->submission_mutex());
    // Any command buffer other than the open batch has to come after it: it
    // will wait on this stream's latest submission value, which the batch holds
    // and has not signalled yet -- and the same is true of every other stream it
    // may wait on.
    (void)default_stream->flush_open_batch_locked();
    flush_other_open_batches(default_stream);

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            if (error_message != nullptr) {
                *error_message = "launch_kernel_timed failed to create command buffer";
            }
            return cudaErrorUnknown;
        }

        std::vector<BufferImpl*> fence_buffers;
        fence_buffers.reserve(args.size());
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (args[i].kind == KernelArg::Kind::kBytes) {
                // Upper bound is CUDA's kernel parameter limit, not setBytes'
                // 4 KB cap; bind_byte_argument stages anything larger.
                if (args[i].bytes.empty() || args[i].bytes.size() > 32764) {
                    if (error_message != nullptr) {
                        *error_message = "launch_kernel_timed arg " + std::to_string(i) +
                                         " has invalid byte payload";
                    }
                    return cudaErrorInvalidValue;
                }
                continue;
            }
            if (args[i].buffer == nullptr) {
                continue;
            }
            auto* buffer_impl = dynamic_cast<BufferImpl*>(args[i].buffer.get());
            if (buffer_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "launch_kernel_timed arg " + std::to_string(i) +
                                     " has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            fence_buffers.push_back(buffer_impl);
        }
        const auto fences = encode_submission_waits(
            command_buffer, std::shared_ptr<StreamImpl>{}, std::move(fence_buffers));

        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (encoder == nil) {
            if (error_message != nullptr) {
                *error_message = "launch_kernel_timed failed to create compute encoder";
            }
            return cudaErrorUnknown;
        }

        label_compute_encoder_once(encoder, kernel_name);
        [encoder setComputePipelineState:pipeline];
        mark_allocations_resident(encoder, backend);

        for (std::size_t i = 0; i < args.size(); ++i) {
            const KernelArg& arg = args[i];
            const std::size_t binding_index =
                arg.binding_index == SIZE_MAX ? i : arg.binding_index;
            if (binding_index > 30) {
                if (error_message != nullptr) {
                    *error_message = "kernel arg " + std::to_string(i) +
                                     " has invalid Metal buffer index";
                }
                return cudaErrorInvalidValue;
            }
            if (arg.kind == KernelArg::Kind::kBuffer) {
                if (arg.buffer == nullptr) {
                    [encoder setBuffer:nil offset:0 atIndex:binding_index];
                    continue;
                }
                auto* buffer_impl = dynamic_cast<BufferImpl*>(arg.buffer.get());
                if (buffer_impl == nullptr) {
                    if (error_message != nullptr) {
                        *error_message = "launch_kernel_timed arg " + std::to_string(i) +
                                         " has unexpected buffer type";
                    }
                    return cudaErrorInvalidValue;
                }
                [encoder setBuffer:buffer_impl->handle() offset:arg.offset atIndex:binding_index];
            } else {
                if (arg.bytes.empty()) {
                    if (error_message != nullptr) {
                        *error_message = "launch_kernel_timed arg " + std::to_string(i) +
                                         " has empty byte payload";
                    }
                    return cudaErrorInvalidValue;
                }
                if (!bind_byte_argument(encoder, backend.device, arg.bytes, binding_index,
                                        "launch_kernel_timed arg " + std::to_string(i),
                                        error_message)) {
                    return cudaErrorInvalidValue;
                }
            }
        }

        if (lock_bank != nullptr) {
            auto* bank_impl = dynamic_cast<BufferImpl*>(lock_bank.get());
            if (bank_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "atomic lock bank has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            [encoder setBuffer:bank_impl->handle()
                        offset:0
                       atIndex:cumetal::ptx::kAtomicLockBankBindingIndex];
        }
        if (device_clock != nullptr) {
            auto* clock_impl = dynamic_cast<BufferImpl*>(device_clock.get());
            if (clock_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "device clock has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            [encoder setBuffer:clock_impl->handle()
                        offset:0
                       atIndex:cumetal::ptx::kDeviceClockBindingIndex];
        }
        if (grid_barrier != nullptr) {
            auto* barrier_impl = dynamic_cast<BufferImpl*>(grid_barrier.get());
            if (barrier_impl == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "cooperative grid barrier has unexpected buffer type";
                }
                return cudaErrorInvalidValue;
            }
            [encoder setBuffer:barrier_impl->handle()
                        offset:0
                       atIndex:cumetal::ptx::kGridBarrierBindingIndex];
        }
        if (needs_grid_y_offset) {
            const std::uint32_t offset = config.grid_y_offset;
            [encoder setBytes:&offset
                       length:sizeof(offset)
                      atIndex:cumetal::ptx::kGridYOffsetBindingIndex];
        }

        if (config.shared_memory_bytes > 0) {
            [encoder setThreadgroupMemoryLength:config.shared_memory_bytes atIndex:0];
        }

        const MTLSize threadgroups = MTLSizeMake(config.grid.x, config.grid.y, config.grid.z);
        const MTLSize threads_per_threadgroup =
            MTLSizeMake(config.block.x, config.block.y, config.block.z);
        dispatch_threadgroups_named(encoder, kernel_name, threadgroups, threads_per_threadgroup);
        [encoder endEncoding];
        encode_resource_signals(command_buffer, fences);
        [command_buffer commit];
        [command_buffer waitUntilCompleted];

        cudaError_t status = check_command_buffer_status(command_buffer, error_message);
        if (status == cudaSuccess) {
            status = check_grid_barrier_status(grid_barrier, error_message);
        }
        if (status == cudaSuccess && out_timing != nullptr) {
            out_timing->gpu_start_s = [command_buffer GPUStartTime];
            out_timing->gpu_end_s   = [command_buffer GPUEndTime];
        }
        return status;
    }
}

cudaError_t synchronize(std::string* error_message) {
    if (!ensure_initialized(error_message)) {
        return cudaErrorInitializationError;
    }

    BackendState& backend = state();
    std::vector<std::shared_ptr<StreamImpl>> streams;
    {
        std::lock_guard<std::mutex> lock(backend.mutex);
        streams = collect_live_streams_locked(backend);
        if (backend.default_stream != nullptr) {
            streams.push_back(backend.default_stream);
        }
    }

    for (const std::shared_ptr<StreamImpl>& stream : streams) {
        const cudaError_t status = stream_synchronize(stream, error_message);
        if (status != cudaSuccess) {
            return status;
        }
    }

    return cudaSuccess;
}

}  // namespace cumetal::metal_backend
