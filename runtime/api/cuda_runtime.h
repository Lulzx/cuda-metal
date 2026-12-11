#pragma once
// CuMetal: define CUDA's canonical include-guard macros. Third-party code
// (NVIDIA's own Common/helper_cuda.h, among others) feature-detects on these
// to decide whether to declare its CUDA-dependent helpers, so a header that
// only uses `#pragma once` silently compiles to nothing useful downstream.
#ifndef __CUDA_RUNTIME_H__
#define __CUDA_RUNTIME_H__ 1
#endif
// cuda_runtime.h is CuMetal's umbrella header: the headers below are pure
// forwarders back to it, so anything that includes this one has already got
// their contents and must see their guards defined too. helper_cuda.h keys
// checkCudaErrors()/_cudaGetErrorEnum() off __DRIVER_TYPES_H__ specifically.
#ifndef __DRIVER_TYPES_H__
#define __DRIVER_TYPES_H__ 1
#endif
#ifndef __CUDA_RUNTIME_API_H__
#define __CUDA_RUNTIME_API_H__ 1
#endif
#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__ 1
#endif
#ifndef __VECTOR_FUNCTIONS_H__
#define __VECTOR_FUNCTIONS_H__ 1
#endif
#ifndef __CHANNEL_DESCRIPTOR_H__
#define __CHANNEL_DESCRIPTOR_H__ 1
#endif
#ifndef __DEVICE_LAUNCH_PARAMETERS_H__
#define __DEVICE_LAUNCH_PARAMETERS_H__ 1
#endif
#ifndef __MATH_FUNCTIONS_H__
#define __MATH_FUNCTIONS_H__ 1
#endif
#ifndef __CUDA_PROFILER_API_H__
#define __CUDA_PROFILER_API_H__ 1
#endif
// Under clang CUDA, CuMetal's __half is a _Float16 typedef, not the struct
// CCCL forward-declares when it finds cuda_fp16.h. Keep CCCL's NV fp16
// integration off so its `struct __half;` does not collide with the typedef.
#if defined(__clang__) && defined(__CUDA__) && !defined(CCCL_DISABLE_FP16_SUPPORT)
#define CCCL_DISABLE_FP16_SUPPORT 1
#endif
// CuMetal's NVTX is a no-op subset of the C API; CCCL's C++ range wrappers
// need all of NVTX v3, and would record nothing here anyway.
#if !defined(CCCL_DISABLE_NVTX)
#define CCCL_DISABLE_NVTX 1
#endif
// Metal has no programmatic dependent launch; CCCL then launches with <<<>>>
// and never reaches cudaLaunchKernelEx.
#if !defined(CCCL_DISABLE_PDL)
#define CCCL_DISABLE_PDL 1
#endif


#include <stddef.h>
#include <stdint.h>
// Host samples often omit <stdlib.h> because nvcc's CUDA headers transitively
// declare malloc/free/exit. cumetalc force-includes this header, so pull those
// declarations in here for source compatibility.
#include <stdlib.h>
#include <math.h>

#include "cuda.h"

// Special device ids accepted by memory-advice and prefetch APIs.
#ifndef cudaCpuDeviceId
#define cudaCpuDeviceId ((int)-1)
#define cudaInvalidDeviceId ((int)-2)
#endif

#ifndef CUDARTAPI
#define CUDARTAPI
#endif

// CUDART_CB — calling convention for host callbacks (__stdcall on Windows, empty
// elsewhere). Samples spell callbacks `void CUDART_CB fn(void *)`; with the macro
// undeclared that parses as a variable of type void.
#ifndef CUDART_CB
#define CUDART_CB
#endif

// __grid_constant__ marks a by-value kernel parameter as read-only and uniform
// across the grid. CuMetal already copies kernel arguments into Metal's argument
// buffer, so the annotation carries no codegen difference here.
#ifndef __grid_constant__
#define __grid_constant__
#endif

#if defined(__clang__) && defined(__CUDA__)
#ifndef CUDA_VERSION
#define CUDA_VERSION 12000
#endif
#ifndef CUDART_VERSION
#define CUDART_VERSION CUDA_VERSION
#endif

#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __managed__
#define __managed__ __attribute__((managed))
#endif
#ifndef __forceinline__
#define __forceinline__ __inline__ __attribute__((always_inline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#endif
#ifndef __builtin_align__
#define __builtin_align__(n) __attribute__((aligned(n)))
#endif
#else
// CUDA's public headers keep shared host/device declarations parseable when
// included by an ordinary C++ compiler.  Projects such as PhysX rely on this
// for headers containing __host__ __device__ helpers.
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __builtin_align__
#define __builtin_align__(n) __attribute__((aligned(n)))
#endif
#ifndef __device_builtin__
#define __device_builtin__
#endif
#endif

#ifndef __align__
#if defined(__clang__) || defined(__GNUC__)
#define __align__(n) __attribute__((aligned(n)))
#else
#define __align__(n)
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Clang's CUDA device frontend needs a device declaration in scope before a
// kernel can call printf. The host libc declaration remains host-only; CUDA
// overload resolution selects this declaration in device code, which Clang
// lowers to PTX vprintf for CuMetal's bounded ring-buffer backend.
#if defined(__clang__) && defined(__CUDA__)
__device__ int printf(const char* format, ...);
// Clang's CUDA <new> wrapper implements device new/delete in terms of these
// C allocation entry points. The definitions are supplied by CuMetal's device
// heap lowering rather than the host libc symbols with the same signatures.
__device__ void* malloc(size_t size);
__device__ void free(void* pointer);
#endif

typedef enum cudaError {
    // CUDA 12 numbering. Values are ABI: binaries built against an older
    // CuMetal header (which used pre-CUDA-10.1 numbers for NotReady,
    // InvalidDevice, LaunchTimeout and others) must be rebuilt.
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorCudartUnloading = 4,
    cudaErrorProfilerDisabled = 5,
    cudaErrorProfilerNotInitialized = 6,
    cudaErrorProfilerAlreadyStarted = 7,
    cudaErrorProfilerAlreadyStopped = 8,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidPitchValue = 12,
    cudaErrorInvalidSymbol = 13,
    cudaErrorInvalidHostPointer = 16,
    cudaErrorInvalidDevicePointer = 17,
    cudaErrorInvalidTexture = 18,
    cudaErrorInvalidTextureBinding = 19,
    cudaErrorInvalidChannelDescriptor = 20,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorAddressOfConstant = 22,
    cudaErrorTextureFetchFailed = 23,
    cudaErrorTextureNotBound = 24,
    cudaErrorSynchronizationError = 25,
    cudaErrorInvalidFilterSetting = 26,
    cudaErrorInvalidNormSetting = 27,
    cudaErrorMixedDeviceExecution = 28,
    cudaErrorNotYetImplemented = 31,
    cudaErrorMemoryValueTooLarge = 32,
    cudaErrorStubLibrary = 34,
    cudaErrorInsufficientDriver = 35,
    cudaErrorCallRequiresNewerDriver = 36,
    cudaErrorInvalidSurface = 37,
    cudaErrorDuplicateVariableName = 43,
    cudaErrorDuplicateTextureName = 44,
    cudaErrorDuplicateSurfaceName = 45,
    cudaErrorDevicesUnavailable = 46,
    cudaErrorIncompatibleDriverContext = 49,
    cudaErrorMissingConfiguration = 52,
    cudaErrorPriorLaunchFailure = 53,
    cudaErrorLaunchMaxDepthExceeded = 65,
    cudaErrorLaunchFileScopedTex = 66,
    cudaErrorLaunchFileScopedSurf = 67,
    cudaErrorSyncDepthExceeded = 68,
    cudaErrorLaunchPendingCountExceeded = 69,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorDeviceNotLicensed = 102,
    cudaErrorSoftwareValidityNotEstablished = 103,
    cudaErrorStartupFailure = 127,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorDeviceUninitialized = 201,
    cudaErrorMapBufferObjectFailed = 205,
    cudaErrorUnmapBufferObjectFailed = 206,
    cudaErrorArrayIsMapped = 207,
    cudaErrorAlreadyMapped = 208,
    cudaErrorNoKernelImageForDevice = 209,
    cudaErrorAlreadyAcquired = 210,
    cudaErrorNotMapped = 211,
    cudaErrorNotMappedAsArray = 212,
    cudaErrorNotMappedAsPointer = 213,
    cudaErrorECCUncorrectable = 214,
    cudaErrorUnsupportedLimit = 215,
    cudaErrorDeviceAlreadyInUse = 216,
    cudaErrorPeerAccessUnsupported = 217,
    cudaErrorInvalidPtx = 218,
    cudaErrorInvalidGraphicsContext = 219,
    cudaErrorNvlinkUncorrectable = 220,
    cudaErrorJitCompilerNotFound = 221,
    cudaErrorUnsupportedPtxVersion = 222,
    cudaErrorJitCompilationDisabled = 223,
    cudaErrorUnsupportedExecAffinity = 224,
    cudaErrorUnsupportedDevSideSync = 225,
    cudaErrorInvalidSource = 300,
    cudaErrorFileNotFound = 301,
    cudaErrorSharedObjectSymbolNotFound = 302,
    cudaErrorSharedObjectInitFailed = 303,
    cudaErrorOperatingSystem = 304,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorIllegalState = 401,
    cudaErrorLossyQuery = 402,
    cudaErrorSymbolNotFound = 500,
    cudaErrorNotReady = 600,
    cudaErrorIllegalAddress = 700,
    cudaErrorLaunchOutOfResources = 701,
    cudaErrorLaunchTimeout = 702,
    cudaErrorLaunchIncompatibleTexturing = 703,
    cudaErrorPeerAccessAlreadyEnabled = 704,
    cudaErrorPeerAccessNotEnabled = 705,
    cudaErrorSetOnActiveProcess = 708,
    cudaErrorContextIsDestroyed = 709,
    cudaErrorAssert = 710,
    cudaErrorTooManyPeers = 711,
    cudaErrorHostMemoryAlreadyRegistered = 712,
    cudaErrorHostMemoryNotRegistered = 713,
    cudaErrorHardwareStackError = 714,
    cudaErrorIllegalInstruction = 715,
    cudaErrorMisalignedAddress = 716,
    cudaErrorInvalidAddressSpace = 717,
    cudaErrorInvalidPc = 718,
    cudaErrorLaunchFailure = 719,
    cudaErrorCooperativeLaunchTooLarge = 720,
    cudaErrorNotPermitted = 800,
    cudaErrorNotSupported = 801,
    cudaErrorSystemNotReady = 802,
    cudaErrorSystemDriverMismatch = 803,
    cudaErrorCompatNotSupportedOnDevice = 804,
    cudaErrorMpsConnectionFailed = 805,
    cudaErrorMpsRpcFailure = 806,
    cudaErrorMpsServerNotReady = 807,
    cudaErrorMpsMaxClientsReached = 808,
    cudaErrorMpsMaxConnectionsReached = 809,
    cudaErrorMpsClientTerminated = 810,
    cudaErrorCdpNotSupported = 811,
    cudaErrorCdpVersionMismatch = 812,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorStreamCaptureInvalidated = 901,
    cudaErrorStreamCaptureMerge = 902,
    cudaErrorStreamCaptureUnmatched = 903,
    cudaErrorStreamCaptureUnjoined = 904,
    cudaErrorStreamCaptureIsolation = 905,
    cudaErrorStreamCaptureImplicit = 906,
    cudaErrorCapturedEvent = 907,
    cudaErrorStreamCaptureWrongThread = 908,
    cudaErrorTimeout = 909,
    cudaErrorGraphExecUpdateFailure = 910,
    cudaErrorExternalDevice = 911,
    cudaErrorInvalidClusterSize = 912,
    cudaErrorUnknown = 999,
    cudaErrorApiFailureBase = 10000,
} cudaError_t;

typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
} cudaMemcpyKind;

typedef struct uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
#ifdef __cplusplus
    constexpr uint3(unsigned int vx = 0, unsigned int vy = 0, unsigned int vz = 0)
        : x(vx), y(vy), z(vz) {}
#endif
} uint3;

typedef struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
#ifdef __cplusplus
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    constexpr operator uint3(void) const { return uint3{x, y, z}; }
#endif
} dim3;

typedef struct __align__(16) float4 {
    float x;
    float y;
    float z;
    float w;
} float4;

// ── CUDA vector types ────────────────────────────────────────────────────────
// One-component vectors (CUB derives its CubVector<T, 1> from these)
typedef struct { char x; }                    char1;
typedef struct { unsigned char x; }           uchar1;
typedef struct { short x; }                   short1;
typedef struct { unsigned short x; }          ushort1;
typedef struct { int x; }                     int1;
typedef struct { unsigned int x; }            uint1;
typedef struct { long int x; }                long1;
typedef struct { unsigned long int x; }       ulong1;
typedef struct { long long int x; }           longlong1;
typedef struct { unsigned long long int x; }  ulonglong1;
typedef struct { float x; }                   float1;
typedef struct { double x; }                  double1;
// Signed integer vectors
typedef struct { char x, y; }             char2;
typedef struct { char x, y, z; }          char3;
typedef struct { char x, y, z, w; }       char4;
typedef struct { short x, y; }            short2;
typedef struct { short x, y, z; }         short3;
typedef struct { short x, y, z, w; }      short4;
typedef struct { int x, y; }              int2;
typedef struct { int x, y, z; }           int3;
typedef struct __align__(16) { int x, y, z, w; } int4;
typedef struct { long int x, y; }         long2;
typedef struct { long int x, y, z; }      long3;
typedef struct { long int x, y, z, w; }   long4;
typedef struct { long long int x, y; }    longlong2;
typedef struct { long long int x, y, z; } longlong3;
typedef struct { long long int x, y, z, w; } longlong4;
// Unsigned integer vectors
typedef struct { unsigned char x, y; }           uchar2;
typedef struct { unsigned char x, y, z; }         uchar3;
typedef struct { unsigned char x, y, z, w; }      uchar4;
typedef struct { unsigned short x, y; }           ushort2;
typedef struct { unsigned short x, y, z; }        ushort3;
typedef struct { unsigned short x, y, z, w; }     ushort4;
typedef struct { unsigned int x, y; }                        uint2;
typedef struct __align__(16) { unsigned int x, y, z, w; }   uint4;  // uint3 already defined above
typedef struct { unsigned long int x, y; }        ulong2;
typedef struct { unsigned long int x, y, z; }     ulong3;
typedef struct { unsigned long int x, y, z, w; }  ulong4;
typedef struct { unsigned long long int x, y; }   ulonglong2;
typedef struct { unsigned long long int x, y, z; } ulonglong3;
typedef struct { unsigned long long int x, y, z, w; } ulonglong4;
// Floating-point vectors
typedef struct { float x, y; }   float2;
typedef struct { float x, y, z; } float3;
typedef struct { double x, y; }  double2;
typedef struct { double x, y, z; } double3;
typedef struct { double x, y, z, w; } double4;

#ifndef CUMETAL_CUDA_VECTOR_TYPES_DEFINED
#define CUMETAL_CUDA_VECTOR_TYPES_DEFINED 1
#endif

#ifdef __cplusplus
static inline constexpr char2   make_char2(char x, char y)   { return {x, y}; }
static inline constexpr char4   make_char4(char x, char y, char z, char w) { return {x,y,z,w}; }
static inline constexpr short2  make_short2(short x, short y) { return {x, y}; }
static inline constexpr short4  make_short4(short x, short y, short z, short w) { return {x,y,z,w}; }
static inline constexpr int2    make_int2(int x, int y)       { return {x, y}; }
static inline constexpr int3    make_int3(int x, int y, int z) { return {x, y, z}; }
static inline constexpr int4    make_int4(int x, int y, int z, int w) { return {x,y,z,w}; }
static inline constexpr long2   make_long2(long int x, long int y) { return {x, y}; }
static inline constexpr longlong2 make_longlong2(long long int x, long long int y) { return {x, y}; }
static inline constexpr uchar2  make_uchar2(unsigned char x, unsigned char y) { return {x, y}; }
static inline constexpr uchar4  make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { return {x,y,z,w}; }
static inline constexpr ushort2 make_ushort2(unsigned short x, unsigned short y) { return {x, y}; }
static inline constexpr ushort4 make_ushort4(unsigned short x, unsigned short y, unsigned short z, unsigned short w) { return {x,y,z,w}; }
static inline constexpr uint2   make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
static inline constexpr uint3   make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }
static inline constexpr uint4   make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x,y,z,w}; }
static inline constexpr ulong2  make_ulong2(unsigned long int x, unsigned long int y) { return {x, y}; }
static inline constexpr ulonglong2 make_ulonglong2(unsigned long long int x, unsigned long long int y) { return {x, y}; }
static inline constexpr float2  make_float2(float x, float y) { return {x, y}; }
static inline constexpr float3  make_float3(float x, float y, float z) { return {x, y, z}; }
static inline constexpr float4  make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
static inline constexpr double2 make_double2(double x, double y) { return {x, y}; }
static inline constexpr double4 make_double4(double x, double y, double z, double w) { return {x,y,z,w}; }
#endif

// CUDA declares the identity bytes as plain char.
typedef struct cudaUUID_t { char bytes[16]; } cudaUUID_t;

// Field order, types and the reserved tail follow the CUDA 12 runtime
// definition. Callers compiled against NVIDIA's header (the binary-shim path)
// stack-allocate this struct and read fields by offset, and source callers
// read every member by name, so a CuMetal-private layout is wrong for both.
// tests/functional/runtime_device_properties_ext_test.cpp pins the offsets.
typedef struct cudaDeviceProp {
    char name[256];
    cudaUUID_t uuid;
    char luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor;
    int managedMemory;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported;
    int sparseCudaArraySupported;
    int hostRegisterReadOnlySupported;
    int timelineSemaphoreInteropSupported;
    int memoryPoolsSupported;
    int gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int gpuDirectRDMAWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int deferredMappingCudaArraySupported;
    int ipcEventSupported;
    int clusterLaunch;
    int unifiedFunctionPointers;
    int reserved2[2];
    int reserved1[1];
    int reserved[60];
} cudaDeviceProp;

typedef enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1,
    cudaDevAttrMaxBlockDimX = 2,
    cudaDevAttrMaxBlockDimY = 3,
    cudaDevAttrMaxBlockDimZ = 4,
    cudaDevAttrMaxGridDimX = 5,
    cudaDevAttrMaxGridDimY = 6,
    cudaDevAttrMaxGridDimZ = 7,
    cudaDevAttrMaxSharedMemoryPerBlock = 8,
    cudaDevAttrWarpSize = 10,
    cudaDevAttrMaxRegistersPerBlock = 12,
    cudaDevAttrClockRate = 13,
    cudaDevAttrTextureAlignment = 14,
    cudaDevAttrGpuOverlap = 15,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrUnifiedAddressing = 41,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrManagedMemory = 83,
    cudaDevAttrConcurrentManagedAccess = 89,
    // Additional attributes corresponding to cudaDeviceProp fields.
    cudaDevAttrMemoryBusWidth = 37,
    cudaDevAttrL2CacheSize = 38,
    cudaDevAttrMaxThreadsPerMultiProcessor = 39,
    cudaDevAttrMaxRegistersPerMultiprocessor = 82,
    cudaDevAttrMaxBlocksPerMultiprocessor = 106,
    cudaDevAttrIntegrated = 18,
    cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeMode = 20,
    cudaDevAttrConcurrentKernels = 31,
    cudaDevAttrPciBusId = 33,
    cudaDevAttrPciDeviceId = 34,
    cudaDevAttrTccDriver = 35,
    cudaDevAttrMemoryClockRate = 36,
    cudaDevAttrKernelExecTimeout = 17,
    cudaDevAttrAsyncEngineCount = 40,
    cudaDevAttrPageableMemoryAccess = 92,
    cudaDevAttrPageableMemoryAccessUsesHostPageTables = 93,
    cudaDevAttrPciDomainId = 50,
    cudaDevAttrCooperativeLaunch = 95,
    // CUDA's name for attribute 97; the shorter spelling is kept for existing callers.
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
    cudaDevAttrSharedMemPerBlockOptin = cudaDevAttrMaxSharedMemoryPerBlockOptin,
    cudaDevAttrMemoryPoolsSupported = 115,
} cudaDeviceAttr;

typedef enum cudaComputeMode {
    cudaComputeModeDefault         = 0,  // Multiple threads can use device simultaneously
    cudaComputeModeExclusive       = 1,  // Only one thread can use device at a time
    cudaComputeModeProhibited      = 2,  // No thread can use device
    cudaComputeModeExclusiveProcess = 3, // Only one process can use device at a time
} cudaComputeMode;

typedef enum cudaFuncCache {
    cudaFuncCachePreferNone = 0,
    cudaFuncCachePreferShared = 1,
    cudaFuncCachePreferL1 = 2,
    cudaFuncCachePreferEqual = 3,
} cudaFuncCache;

typedef enum cudaSharedMemConfig {
    cudaSharedMemBankSizeDefault = 0,
    cudaSharedMemBankSizeFourByte = 1,
    cudaSharedMemBankSizeEightByte = 2,
} cudaSharedMemConfig;

typedef struct cudaFuncAttributes {
    size_t sharedSizeBytes;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
    int cacheModeCA;
    int maxDynamicSharedSizeBytes;
    int preferredShmemCarveout;
} cudaFuncAttributes;

typedef enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3,
} cudaMemoryType;

typedef struct cudaPointerAttributes {
    cudaMemoryType type;
    int device;
    void* devicePointer;
    void* hostPointer;
} cudaPointerAttributes;

#ifndef CUMETAL_CUDA_STREAM_T_DEFINED
#define CUMETAL_CUDA_STREAM_T_DEFINED 1
typedef struct CUstream_st* cudaStream_t;
#endif  // CUMETAL_CUDA_STREAM_T_DEFINED
typedef struct CUevent_st* cudaEvent_t;
#if defined(__clang__) && defined(__CUDA__)
// Clang resolves device-side `<<<...>>>` syntax through this declaration when
// relocatable device code is enabled. CuMetal lowers the resulting PTX call to
// its device-launch queue rather than linking NVIDIA's cudadevrt.
__device__ void* cudaGetParameterBuffer(size_t alignment, size_t size);
__device__ cudaError_t cudaLaunchDevice(void*, void**, dim3, dim3,
                                        unsigned int, cudaStream_t);
#endif
typedef void (*cudaStreamCallback_t)(cudaStream_t stream, cudaError_t status, void* user_data);

typedef enum cudaAccessProperty {
    cudaAccessPropertyNormal = 0,
    cudaAccessPropertyStreaming = 1,
    cudaAccessPropertyPersisting = 2,
} cudaAccessProperty;

typedef struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp;
    cudaAccessProperty missProp;
} cudaAccessPolicyWindow;

typedef enum cudaStreamAttrID {
    cudaStreamAttributeAccessPolicyWindow = 1,
} cudaStreamAttrID;

typedef union cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
} cudaStreamAttrValue;

#define cudaStreamLegacy ((cudaStream_t)0x1)
#define cudaStreamPerThread ((cudaStream_t)0x2)

enum {
    cudaEventDefault = 0x0,
    cudaEventBlockingSync = 0x1,
    cudaEventDisableTiming = 0x2,
    cudaEventInterprocess = 0x4,
};

// Flags for cudaEventRecordWithFlags / cudaStreamWaitEvent. The External
// variants only mean anything inside a stream capture, where they mark an
// event as crossing the captured graph's boundary. CuMetal records and waits
// the same way either way; the names exist because GROMACS passes them
// unconditionally.
enum {
    cudaEventRecordDefault = 0x0,
    cudaEventRecordExternal = 0x1,
};

enum {
    cudaEventWaitDefault = 0x0,
    cudaEventWaitExternal = 0x1,
};

// cudaMallocManaged attachment flags.
enum {
    cudaMemAttachGlobal = 0x01,
    cudaMemAttachHost = 0x02,
    cudaMemAttachSingle = 0x04,
};

enum {
    cudaStreamDefault = 0x0,
    cudaStreamNonBlocking = 0x1,
};

enum {
    cudaHostAllocDefault = 0x0,
    cudaHostAllocPortable = 0x1,
    cudaHostAllocMapped = 0x2,
    cudaHostAllocWriteCombined = 0x4,
};

enum {
    cudaHostRegisterDefault = 0x0,
    cudaHostRegisterPortable = 0x1,
    cudaHostRegisterMapped = 0x2,
    cudaHostRegisterIoMemory = 0x4,
    cudaHostRegisterReadOnly = 0x8,
};

typedef enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
} cudaStreamCaptureMode;

typedef enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2,
} cudaStreamCaptureStatus;

// ── CUDA Graphs ──────────────────────────────────────────────────────────────
typedef struct cudaGraph_st* cudaGraph_t;
typedef struct cudaGraphExec_st* cudaGraphExec_t;
typedef struct cudaGraphNode_st* cudaGraphNode_t;

typedef enum cudaGraphNodeType {
    cudaGraphNodeTypeKernel = 0x00,
    cudaGraphNodeTypeMemcpy = 0x01,
    cudaGraphNodeTypeMemset = 0x02,
    cudaGraphNodeTypeHost = 0x03,
    cudaGraphNodeTypeGraph = 0x04,
    cudaGraphNodeTypeEmpty = 0x05,
    cudaGraphNodeTypeWaitEvent = 0x06,
    cudaGraphNodeTypeEventRecord = 0x07,
    cudaGraphNodeTypeExtSemaphoreSignal = 0x08,
    cudaGraphNodeTypeExtSemaphoreWait = 0x09,
    cudaGraphNodeTypeMemAlloc = 0x0a,
    cudaGraphNodeTypeMemFree = 0x0b,
    cudaGraphNodeTypeConditional = 0x0d,
    cudaGraphNodeTypeReserved16 = 0x10,
    cudaGraphNodeTypeCount,
} cudaGraphNodeType;

typedef enum cudaGraphMemAttributeType {
    cudaGraphMemAttrUsedMemCurrent = 0x0,
    cudaGraphMemAttrUsedMemHigh = 0x1,
    cudaGraphMemAttrReservedMemCurrent = 0x2,
    cudaGraphMemAttrReservedMemHigh = 0x3,
} cudaGraphMemAttributeType;

typedef enum cudaGraphInstantiateFlags {
    cudaGraphInstantiateFlagAutoFreeOnLaunch = 1,
    cudaGraphInstantiateFlagUpload = 2,
    cudaGraphInstantiateFlagDeviceLaunch = 4,
    cudaGraphInstantiateFlagUseNodePriority = 8,
} cudaGraphInstantiateFlags;

typedef enum cudaGraphExecUpdateResult {
    cudaGraphExecUpdateSuccess = 0,
    cudaGraphExecUpdateError = 1,
    cudaGraphExecUpdateErrorTopologyChanged = 2,
    cudaGraphExecUpdateErrorNodeTypeChanged = 3,
    cudaGraphExecUpdateErrorFunctionChanged = 4,
    cudaGraphExecUpdateErrorParametersChanged = 5,
    cudaGraphExecUpdateErrorNotSupported = 6,
    cudaGraphExecUpdateErrorUnsupportedFunctionChange = 7,
    cudaGraphExecUpdateErrorAttributesChanged = 8,
} cudaGraphExecUpdateResult;

// CUDA 12 replaced cudaGraphExecUpdate's out-parameter with this struct.
// GROMACS's mdgraph_gpu_impl.cu reads .result to tell a topology change (which
// it recovers from by re-instantiating) from a real failure.
typedef struct cudaGraphExecUpdateResultInfo {
    cudaGraphExecUpdateResult result;
    cudaGraphNode_t errorNode;
    cudaGraphNode_t errorFromNode;
} cudaGraphExecUpdateResultInfo;

enum {
    cudaDeviceScheduleAuto = 0x00,
    cudaDeviceScheduleSpin = 0x01,
    cudaDeviceScheduleYield = 0x02,
    cudaDeviceScheduleBlockingSync = 0x04,
    cudaDeviceMapHost = 0x08,
    cudaDeviceLmemResizeToMax = 0x10,
    cudaDeviceScheduleMask = 0x07,
    cudaDeviceMask = 0x1f,
    // Deprecated spellings kept by real CUDA for source compatibility.
    cudaDeviceBlockingSync = 0x04,
};

typedef enum cumetalArgKind {
    CUMETAL_ARG_BUFFER = 0,
    CUMETAL_ARG_BYTES = 1,
} cumetalArgKind_t;

typedef struct cumetalKernelArgInfo {
    cumetalArgKind_t kind;
    uint32_t size_bytes;
} cumetalKernelArgInfo_t;

typedef struct cumetalKernel {
    const char* metallib_path;
    const char* kernel_name;
    uint32_t arg_count;
    const cumetalKernelArgInfo_t* arg_info;
} cumetalKernel_t;

cudaError_t cudaInit(unsigned int flags);
cudaError_t cudaDriverGetVersion(int* driver_version);

// Driver entry points by name, through cuGetProcAddress. A symbol CuMetal does
// not export returns cudaSuccess with cudaDriverEntryPointSymbolNotFound and a
// null pointer, as CUDA does.
typedef enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess = 0,
    cudaDriverEntryPointSymbolNotFound = 1,
    cudaDriverEntryPointVersionNotSufficent = 2,
} cudaDriverEntryPointQueryResult;
enum cudaGetDriverEntryPointFlags {
    cudaEnableDefault = 0x0,
    cudaEnableLegacyStream = 0x1,
    cudaEnablePerThreadDefaultStream = 0x2,
};
#ifdef __cplusplus
cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* driverStatus = NULL);
cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr,
                                             unsigned int cudaVersion, unsigned long long flags,
                                             cudaDriverEntryPointQueryResult* driverStatus = NULL);
#else
cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* driverStatus);
cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr,
                                             unsigned int cudaVersion, unsigned long long flags,
                                             cudaDriverEntryPointQueryResult* driverStatus);
#endif
cudaError_t cudaRuntimeGetVersion(int* runtime_version);
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaSetDeviceFlags(unsigned int flags);
cudaError_t cudaGetDeviceFlags(unsigned int* flags);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
cudaError_t cudaDeviceGetAttribute(int* value, int attr, int device);
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes);
// ── 3D memory types ──────────────────────────────────────────────────────────
typedef struct cudaExtent {
    size_t width;    // Width in bytes (for pitched) or elements (for arrays)
    size_t height;   // Height in elements
    size_t depth;    // Depth in elements
} cudaExtent;

typedef struct cudaPitchedPtr {
    void*  ptr;
    size_t pitch;    // Row pitch in bytes
    size_t xsize;    // Logical width in bytes
    size_t ysize;    // Logical height in elements
} cudaPitchedPtr;

typedef struct cudaPos {
    size_t x;
    size_t y;
    size_t z;
} cudaPos;

// Opaque CUDA array handle.
struct cudaArray;
typedef struct cudaArray* cudaArray_t;
typedef const struct cudaArray* cudaArray_const_t;

// ── Texture / Surface objects ────────────────────────────────────────────────
typedef unsigned long long cudaTextureObject_t;
typedef unsigned long long cudaSurfaceObject_t;

typedef enum cudaChannelFormatKind {
    cudaChannelFormatKindSigned = 0,
    cudaChannelFormatKindUnsigned = 1,
    cudaChannelFormatKindFloat = 2,
    cudaChannelFormatKindNone = 3,
} cudaChannelFormatKind;

typedef struct cudaChannelFormatDesc {
    int x, y, z, w;
    cudaChannelFormatKind f;
} cudaChannelFormatDesc;

enum {
    cudaArrayDefault = 0,
    cudaArrayLayered = 0x01,
    cudaArraySurfaceLoadStore = 0x02,
    cudaArrayCubemap = 0x04,
};

typedef enum cudaSurfaceBoundaryMode {
    cudaBoundaryModeZero = 0,
    cudaBoundaryModeClamp = 1,
    cudaBoundaryModeTrap = 2,
} cudaSurfaceBoundaryMode;

typedef enum cudaTextureAddressMode {
    cudaAddressModeWrap = 0,
    cudaAddressModeClamp = 1,
    cudaAddressModeMirror = 2,
    cudaAddressModeBorder = 3,
} cudaTextureAddressMode;

typedef enum cudaTextureFilterMode {
    cudaFilterModePoint = 0,
    cudaFilterModeLinear = 1,
} cudaTextureFilterMode;

typedef enum cudaTextureReadMode {
    cudaReadModeElementType = 0,
    cudaReadModeNormalizedFloat = 1,
} cudaTextureReadMode;

typedef struct cudaResourceDesc {
    enum { cudaResourceTypeArray = 0, cudaResourceTypeMipmappedArray = 1,
           cudaResourceTypeLinear = 2, cudaResourceTypePitch2D = 3 } resType;
    union {
        struct { cudaArray_t array; } array;
        struct { void* devPtr; cudaChannelFormatDesc desc; size_t sizeInBytes; } linear;
        struct { void* devPtr; cudaChannelFormatDesc desc; size_t width; size_t height;
                 size_t pitchInBytes; } pitch2D;
    } res;
} cudaResourceDesc;

#ifdef __cplusplus
// The CUDA Toolkit declares the resource-type constants as `enum cudaResourceType`
// at namespace scope, and ordinary CUDA code spells them unqualified. CuMetal grew
// them as an anonymous enum nested in cudaResourceDesc, so stock sources failed to
// compile until they qualified every use. Re-export both spellings.
typedef decltype(cudaResourceDesc::cudaResourceTypeArray) cudaResourceType;

constexpr cudaResourceType cudaResourceTypeArray = cudaResourceDesc::cudaResourceTypeArray;
constexpr cudaResourceType cudaResourceTypeMipmappedArray = cudaResourceDesc::cudaResourceTypeMipmappedArray;
constexpr cudaResourceType cudaResourceTypeLinear = cudaResourceDesc::cudaResourceTypeLinear;
constexpr cudaResourceType cudaResourceTypePitch2D = cudaResourceDesc::cudaResourceTypePitch2D;
#endif  // __cplusplus

typedef struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3];
    cudaTextureFilterMode filterMode;
    cudaTextureReadMode readMode;
    int sRGB;
    float borderColor[4];
    int normalizedCoords;
    unsigned int maxAnisotropy;
    cudaTextureFilterMode mipmapFilterMode;
    float mipmapLevelBias;
    float minMipmapLevelClamp;
    float maxMipmapLevelClamp;
    int disableTrilinearOptimization;
} cudaTextureDesc;

typedef struct cudaResourceViewDesc {
    enum { cudaResViewFormatNone = 0 } format;
    size_t width;
    size_t height;
    size_t depth;
    unsigned int firstMipmapLevel;
    unsigned int lastMipmapLevel;
    unsigned int firstLayer;
    unsigned int lastLayer;
} cudaResourceViewDesc;

typedef struct cudaMemcpy3DParms {
    cudaArray_t      srcArray;
    struct cudaPos   srcPos;
    struct cudaPitchedPtr srcPtr;
    cudaArray_t      dstArray;
    struct cudaPos   dstPos;
    struct cudaPitchedPtr dstPtr;
    struct cudaExtent extent;
    cudaMemcpyKind   kind;
} cudaMemcpy3DParms;

typedef struct cudaMemcpy3DPeerParms {
    struct cudaPos srcPos;
    struct cudaPitchedPtr srcPtr;
    int srcDevice;
    struct cudaPos dstPos;
    struct cudaPitchedPtr dstPtr;
    int dstDevice;
    struct cudaExtent extent;
} cudaMemcpy3DPeerParms;

#ifdef __cplusplus
static inline cudaExtent make_cudaExtent(size_t w, size_t h, size_t d) {
    cudaExtent e; e.width = w; e.height = h; e.depth = d; return e;
}
static inline cudaPos make_cudaPos(size_t x, size_t y, size_t z) {
    cudaPos p; p.x = x; p.y = y; p.z = z; return p;
}
static inline cudaPitchedPtr make_cudaPitchedPtr(void* d, size_t p,
                                                  size_t xsz, size_t ysz) {
    cudaPitchedPtr pp; pp.ptr = d; pp.pitch = p; pp.xsize = xsz; pp.ysize = ysz; return pp;
}
#endif

cudaError_t cudaMalloc(void** dev_ptr, size_t size);
cudaError_t cudaMallocManaged(void** dev_ptr, size_t size, unsigned int flags);
// Pitched 2D allocation — on UMA returns a contiguous allocation with pitch = width rounded
// up to the device's alignment requirement (spec §6.2).
cudaError_t cudaMallocPitch(void** dev_ptr, size_t* pitch, size_t width, size_t height);
// 3D pitched allocation.
cudaError_t cudaMalloc3D(cudaPitchedPtr* pitchedDevPtr, cudaExtent extent);
cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags);
cudaError_t cudaMallocHost(void** ptr, size_t size);
cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags);
cudaError_t cudaHostUnregister(void* ptr);
cudaError_t cudaHostGetDevicePointer(void** dev_ptr, void* host_ptr, unsigned int flags);
cudaError_t cudaHostGetFlags(unsigned int* flags, void* host_ptr);
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaFree(void* dev_ptr);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
__host__ __device__ cudaError_t cudaMemcpyAsync(void* dst,
                            const void* src,
                            size_t count,
                            cudaMemcpyKind kind,
                            cudaStream_t stream);
cudaError_t cudaMemcpyToSymbol(const void* symbol,
                               const void* src,
                               size_t count,
                               size_t offset,
                               cudaMemcpyKind kind);
// Internal source-overload bridge: preserves a registered pointer variable's
// identity while ordinary pointer arguments retain the C API spelling.
const void* __cumetalResolveSymbolReference(const void* reference, const void* pointerValue);
cudaError_t cudaMemcpyFromSymbol(void* dst,
                                 const void* symbol,
                                 size_t count,
                                 size_t offset,
                                 cudaMemcpyKind kind);
cudaError_t cudaMemcpyToSymbolAsync(const void* symbol,
                                    const void* src,
                                    size_t count,
                                    size_t offset,
                                    cudaMemcpyKind kind,
                                    cudaStream_t stream);
cudaError_t cudaMemcpyFromSymbolAsync(void* dst,
                                      const void* symbol,
                                      size_t count,
                                      size_t offset,
                                      cudaMemcpyKind kind,
                                      cudaStream_t stream);
cudaError_t cudaMemset(void* dev_ptr, int value, size_t count);
cudaError_t cudaMemsetAsync(void* dev_ptr, int value, size_t count, cudaStream_t stream);
// 2D pitched memcpy — on UMA, copy row-by-row (width bytes per row).
cudaError_t cudaMemcpy2D(void* dst, size_t dpitch,
                          const void* src, size_t spitch,
                          size_t width, size_t height,
                          cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch,
                               const void* src, size_t spitch,
                               size_t width, size_t height,
                               cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemset2D(void* dev_ptr, size_t pitch,
                          int value, size_t width, size_t height);
cudaError_t cudaMemset2DAsync(void* dev_ptr, size_t pitch,
                               int value, size_t width, size_t height,
                               cudaStream_t stream);
// 3D pitched fill — fills each row of each plane with value.
cudaError_t cudaMemset3D(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent);
cudaError_t cudaMemset3DAsync(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent,
                               cudaStream_t stream);
// 3D pitched copy — on UMA, copies plane-by-row.
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p);
cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms* p, cudaStream_t stream);
cudaError_t cudaMemcpy3DPeerAsync(const cudaMemcpy3DPeerParms* p, cudaStream_t stream);
// Unified Memory advisory APIs — no-ops on Apple Silicon UMA (all memory is already managed).
typedef enum cudaMemoryAdvise {
    cudaMemAdviseSetReadMostly = 1,
    cudaMemAdviseUnsetReadMostly = 2,
    cudaMemAdviseSetPreferredLocation = 3,
    cudaMemAdviseUnsetPreferredLocation = 4,
    cudaMemAdviseSetAccessedBy = 5,
    cudaMemAdviseUnsetAccessedBy = 6,
} cudaMemoryAdvise;
typedef enum cudaMemRangeAttribute {
    cudaMemRangeAttributeReadMostly = 1,
    cudaMemRangeAttributePreferredLocation = 2,
    cudaMemRangeAttributeAccessedBy = 3,
    cudaMemRangeAttributeLastPrefetchLocation = 4,
} cudaMemRangeAttribute;
cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count, int dstDevice, cudaStream_t stream);
cudaError_t cudaMemAdvise(const void* devPtr, size_t count, cudaMemoryAdvise advice, int device);
cudaError_t cudaMemRangeGetAttribute(void* data, size_t dataSize, cudaMemRangeAttribute attribute,
                                     const void* devPtr, size_t count);
cudaError_t cudaStreamAttachMemAsync(cudaStream_t stream, void* devPtr, size_t length,
                                     unsigned int flags);
cudaError_t cudaDeviceReset(void);
cudaError_t cudaStreamCreate(cudaStream_t* stream);
__host__ __device__ cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int flags, int priority);
cudaError_t cudaStreamGetFlags(cudaStream_t stream, unsigned int* flags);
// Metal has no stream priorities; every stream reports the single level 0
// that cudaDeviceGetStreamPriorityRange advertises.
cudaError_t cudaStreamGetPriority(cudaStream_t stream, int* priority);
cudaError_t cudaStreamSetAttribute(cudaStream_t stream, cudaStreamAttrID attr,
                                   const cudaStreamAttrValue* value);
cudaError_t cudaStreamGetAttribute(cudaStream_t stream, cudaStreamAttrID attr,
                                   cudaStreamAttrValue* value);
cudaError_t cudaCtxResetPersistingL2Cache(void);
cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority);
__host__ __device__ cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamQuery(cudaStream_t stream);
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph);
cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus);
cudaError_t cudaGraphCreate(cudaGraph_t* pGraph, unsigned int flags);
cudaError_t cudaGraphClone(cudaGraph_t* pGraphClone, cudaGraph_t originalGraph);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
// CUDA 12's exported form: flags as in cudaGraphInstantiateWithFlags. CUDA
// 11's 5-argument spelling is a C++ inline overload further down, as in
// NVIDIA's CUDA 12 cuda_runtime.h, so the exported symbol has the ABI a CUDA 12
// caller expects.
#ifdef __cplusplus
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                  unsigned long long flags = 0);
#else
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                  unsigned long long flags);
#endif
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec,
                                           cudaGraph_t graph,
                                           unsigned long long flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream);
// Upload an instantiated graph to the device ahead of its first launch. On
// CUDA this front-loads work the first launch would otherwise pay for, and a
// host that mutates graph nodes must upload explicitly so the edits are in
// place before the launch reads them.
cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream);
// Write a graph's structure to `path` as a Graphviz DOT file.
cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char* path, unsigned int flags);
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
                                cudaGraphNode_t* hErrorNode_out,
                                cudaGraphExecUpdateResult* updateResult_out);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);
cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes);
cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t* pRootNodes, size_t* pNumRootNodes);
cudaError_t cudaStreamAddCallback(cudaStream_t stream,
                                  cudaStreamCallback_t callback,
                                  void* user_data,
                                  unsigned int flags);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags);
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventQuery(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
__host__ __device__ cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaLaunchKernel(const void* func,
                             dim3 grid_dim,
                             dim3 block_dim,
                             void** args,
                             size_t shared_mem,
                             cudaStream_t stream);
cudaError_t cudaConfigureCall(dim3 grid_dim,
                              dim3 block_dim,
#ifdef __cplusplus
                              size_t shared_mem = 0,
                              cudaStream_t stream = nullptr);
#else
                              size_t shared_mem,
                              cudaStream_t stream);
#endif
cudaError_t cudaSetupArgument(const void* arg, size_t size, size_t offset);
cudaError_t cudaLaunch(const void* func);
__host__ __device__ cudaError_t cudaGetLastError(void);
__host__ __device__ cudaError_t cudaPeekAtLastError(void);
const char* cudaGetErrorName(cudaError_t error);
__host__ __device__ const char* cudaGetErrorString(cudaError_t error);
cudaError_t cudaProfilerStart(void);
cudaError_t cudaProfilerStop(void);
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func);
cudaError_t cudaFuncSetCacheConfig(const void* func, cudaFuncCache cacheConfig);
cudaError_t cudaFuncSetSharedMemConfig(const void* func, cudaSharedMemConfig config);
// cudaFuncAttribute: per-function attributes that programs may set.
// Metal has no per-function register limits; accepted as no-ops.
typedef enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9,
} cudaFuncAttribute;
cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks,
                                                          const void* func,
                                                          int blockSize,
                                                          size_t dynamicSMemSize);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks,
                                                                    const void* func,
                                                                    int blockSize,
                                                                    size_t dynamicSMemSize,
                                                                    unsigned int flags);
cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGridSize,
                                               int* blockSize,
                                               const void* func,
                                               size_t dynamicSMemSize,
                                               int blockSizeLimit);
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr);
cudaError_t cudaChooseDevice(int* device, const cudaDeviceProp* prop);
// Peer access — Apple Silicon has a single GPU; peer access is unsupported (spec §2.2).
cudaError_t cudaDeviceCanAccessPeer(int* can_access_peer, int device, int peer_device);
// The one CuMetal device has the PCI identity 0000:00:00.0 that
// cudaGetDeviceProperties reports.
cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device);
cudaError_t cudaDeviceGetByPCIBusId(int* device, const char* pciBusId);

// Interprocess memory and event sharing: a Metal buffer cannot be opened from
// another process through this path, so every IPC call is cudaErrorNotSupported.
#define CUDA_IPC_HANDLE_SIZE 64
#define cudaIpcMemLazyEnablePeerAccess 0x01
typedef struct cudaIpcEventHandle_st {
    char reserved[CUDA_IPC_HANDLE_SIZE];
} cudaIpcEventHandle_t;
typedef struct cudaIpcMemHandle_st {
    char reserved[CUDA_IPC_HANDLE_SIZE];
} cudaIpcMemHandle_t;
cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event);
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle);
cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr);
cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags);
cudaError_t cudaIpcCloseMemHandle(void* devPtr);
cudaError_t cudaDeviceEnablePeerAccess(int peer_device, unsigned int flags);
cudaError_t cudaDeviceDisablePeerAccess(int peer_device);
// Peer memcpy — single GPU on Apple Silicon; peer copies are local copies.
cudaError_t cudaMemcpyPeer(void* dst, int dstDevice,
                            const void* src, int srcDevice,
                            size_t count);
cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice,
                                 const void* src, int srcDevice,
                                 size_t count, cudaStream_t stream);
// Device-level L1/shared-memory config — no-ops on Metal (no configurable split).
cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache cacheConfig);
cudaError_t cudaDeviceGetCacheConfig(cudaFuncCache* pCacheConfig);
cudaError_t cudaDeviceSetSharedMemConfig(cudaSharedMemConfig config);
cudaError_t cudaDeviceGetSharedMemConfig(cudaSharedMemConfig* pConfig);
// Symbol address/size queries for __device__ variables.
cudaError_t cudaGetSymbolAddress(void** devPtr, const void* symbol);
cudaError_t cudaGetSymbolSize(size_t* size, const void* symbol);

typedef enum cudaLimit {
    cudaLimitStackSize = 0x00,
    cudaLimitPrintfFifoSize = 0x01,
    cudaLimitMallocHeapSize = 0x02,
    cudaLimitDevRuntimeSyncDepth = 0x03,
    cudaLimitDevRuntimePendingLaunchCount = 0x04,
    cudaLimitMaxL2FetchGranularity = 0x05,
    cudaLimitPersistingL2CacheSize = 0x06,
} cudaLimit;

cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value);
cudaError_t cudaDeviceGetLimit(size_t* pValue, cudaLimit limit);
// cudaLaunchHostFunc — enqueues a host callback on the stream (spec §6.9).
typedef void (*cudaHostFn_t)(void* userData);
cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData);

// ── Graph user objects ───────────────────────────────────────────────────────
// A user object ties a host-side resource to a graph's lifetime: the graph
// holds references, and the destructor runs once the last one goes away. Hosts
// use it to free bookkeeping that must outlive every launch of a graph but not
// the process.
typedef struct cudaUserObject_st* cudaUserObject_t;

typedef enum cudaUserObjectFlags {
    // The destructor may run without synchronizing against the caller. CuMetal
    // runs destructors synchronously on the thread that drops the last
    // reference, which satisfies both this flag and its absence.
    cudaUserObjectNoDestructorSync = 1,
} cudaUserObjectFlags;

typedef enum cudaUserObjectRetainFlags {
    // Transfer the caller's reference to the graph instead of taking a new one.
    cudaGraphUserObjectMove = 1,
} cudaUserObjectRetainFlags;

cudaError_t cudaUserObjectCreate(cudaUserObject_t* object_out, void* ptr,
                                 cudaHostFn_t destroy, unsigned int initialRefcount,
                                 unsigned int flags);
cudaError_t cudaUserObjectRetain(cudaUserObject_t object, unsigned int count);
cudaError_t cudaUserObjectRelease(cudaUserObject_t object, unsigned int count);
cudaError_t cudaGraphRetainUserObject(cudaGraph_t graph, cudaUserObject_t object,
                                      unsigned int count, unsigned int flags);
cudaError_t cudaGraphReleaseUserObject(cudaGraph_t graph, cudaUserObject_t object,
                                       unsigned int count);

cudaError_t cudaLaunchCooperativeKernel(const void* func,
                                         dim3 gridDim,
                                         dim3 blockDim,
                                         void** args,
                                         size_t sharedMem,
                                         cudaStream_t stream);

// ── Texture / Surface API ────────────────────────────────────────────────────
cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc,
                             size_t width, size_t height, unsigned int flags);
cudaError_t cudaMalloc3DArray(cudaArray_t* array, const cudaChannelFormatDesc* desc,
                              cudaExtent extent, unsigned int flags);
cudaError_t cudaFreeArray(cudaArray_t array);
cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset,
                                 const void* src, size_t spitch, size_t width,
                                 size_t height, cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src,
                                   size_t wOffset, size_t hOffset, size_t width,
                                   size_t height, cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset,
                                     const void* src, size_t spitch, size_t width,
                                     size_t height, cudaMemcpyKind kind,
                                     cudaStream_t stream);
cudaError_t cudaMemcpy2DFromArrayAsync(void* dst, size_t dpitch, cudaArray_const_t src,
                                       size_t wOffset, size_t hOffset, size_t width,
                                       size_t height, cudaMemcpyKind kind,
                                       cudaStream_t stream);
cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc* desc, cudaArray_const_t array);
cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset,
                               const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t wOffset,
                                 size_t hOffset, size_t count, cudaMemcpyKind kind);
cudaError_t cudaCreateTextureObject(cudaTextureObject_t* pTexObject,
                                     const cudaResourceDesc* pResDesc,
                                     const cudaTextureDesc* pTexDesc,
                                     const cudaResourceViewDesc* pResViewDesc);
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t texObject);
cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc* pResDesc,
                                              cudaTextureObject_t texObject);
cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc* pTexDesc,
                                             cudaTextureObject_t texObject);
cudaError_t cudaGetTextureObjectResourceViewDesc(cudaResourceViewDesc* pResViewDesc,
                                                  cudaTextureObject_t texObject);
cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t* pSurfObject,
                                     const cudaResourceDesc* pResDesc);
cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject);
cudaError_t cudaGetSurfaceObjectResourceDesc(cudaResourceDesc* pResDesc,
                                              cudaSurfaceObject_t surfObject);
cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w,
                                             cudaChannelFormatKind f);

// Async memory pool API — allocation is host-side on UMA, while frees and
// lifetime transitions remain ordered by the selected CUDA stream.
typedef struct cudaMemPool_st* cudaMemPool_t;

typedef enum cudaMemAllocationType {
    cudaMemAllocationTypeInvalid = 0,
    cudaMemAllocationTypePinned = 1,
    cudaMemAllocationTypeManaged = 2,
} cudaMemAllocationType;

typedef enum cudaMemAllocationHandleType {
    cudaMemHandleTypeNone = 0,
    cudaMemHandleTypePosixFileDescriptor = 1,
    cudaMemHandleTypeWin32 = 2,
    cudaMemHandleTypeWin32Kmt = 4,
} cudaMemAllocationHandleType;

typedef enum cudaMemLocationType {
    cudaMemLocationTypeInvalid = 0,
    cudaMemLocationTypeDevice = 1,
    cudaMemLocationTypeHost = 2,
} cudaMemLocationType;

typedef struct cudaMemLocation {
    cudaMemLocationType type;
    int id;
} cudaMemLocation;

typedef enum cudaMemAccessFlags {
    cudaMemAccessFlagsProtNone = 0,
    cudaMemAccessFlagsProtRead = 1,
    cudaMemAccessFlagsProtReadWrite = 3,
} cudaMemAccessFlags;

typedef struct cudaMemAccessDesc {
    cudaMemLocation location;
    cudaMemAccessFlags flags;
} cudaMemAccessDesc;

typedef enum cudaMemPoolAttr {
    cudaMemPoolReuseFollowEventDependencies = 1,
    cudaMemPoolReuseAllowOpportunistic = 2,
    cudaMemPoolReuseAllowInternalDependencies = 3,
    cudaMemPoolAttrReleaseThreshold = 4,
    cudaMemPoolAttrReservedMemCurrent = 5,
    cudaMemPoolAttrReservedMemHigh = 6,
    cudaMemPoolAttrUsedMemCurrent = 7,
    cudaMemPoolAttrUsedMemHigh = 8,
} cudaMemPoolAttr;

typedef struct cudaMemPoolProps {
    cudaMemAllocationType allocType;
    cudaMemAllocationHandleType handleTypes;
    cudaMemLocation location;
    void* win32SecurityAttributes;
    unsigned char reserved[64];
} cudaMemPoolProps;

typedef struct cudaMemAllocNodeParams {
    cudaMemPoolProps poolProps;
    cudaMemAccessDesc* accessDescs;
    size_t accessDescCount;
    size_t bytesize;
    void* dptr;
} cudaMemAllocNodeParams;

cudaError_t cudaMallocAsync(void** dev_ptr, size_t size, cudaStream_t stream);
cudaError_t cudaFreeAsync(void* dev_ptr, cudaStream_t stream);
cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* poolProps);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value);
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value);
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int device);
cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* pool, int device);
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t minBytesToKeep);
cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t pool);
cudaError_t cudaMallocFromPoolAsync(void** dev_ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream);
// Peer access control for a memory pool. CuMetal presents one device, so the
// only location that can be granted access is device 0, which always has
// read-write access to its own pool.
cudaError_t cudaMemPoolSetAccess(cudaMemPool_t pool, const cudaMemAccessDesc* descList,
                                 size_t count);
cudaError_t cudaMemPoolGetAccess(cudaMemAccessFlags* flags, cudaMemPool_t pool,
                                 cudaMemLocation* location);

// Graph node addition APIs
typedef struct cudaKernelNodeParams {
    const void* func;
    dim3 gridDim;
    dim3 blockDim;
    void** kernelParams;
    unsigned int sharedMemBytes;
    void* extra;
} cudaKernelNodeParams;

typedef struct cudaMemsetParams {
    void* dst;
    size_t pitch;
    unsigned int value;
    unsigned int elementSize;
    size_t width;
    size_t height;
} cudaMemsetParams;

typedef struct cudaHostNodeParams {
    cudaHostFn_t fn;
    void* userData;
} cudaHostNodeParams;

cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                    const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                    const cudaKernelNodeParams* pNodeParams);
cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                 const cudaGraphNode_t* pDependencies, size_t numDependencies);
cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from,
                                    const cudaGraphNode_t* to, size_t numDependencies);
cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                      const cudaGraphNode_t* pDependencies,
                                      size_t numDependencies, cudaGraph_t childGraph);
cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                    const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                    const cudaMemcpy3DParms* pCopyParams);
cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* pGraphNode,
                                      cudaGraph_t graph,
                                      const cudaGraphNode_t* pDependencies,
                                      size_t numDependencies,
                                      void* dst,
                                      const void* src,
                                      size_t count,
                                      cudaMemcpyKind kind);
cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                    const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                    const cudaMemsetParams* pMemsetParams);
cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                  const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                  const cudaHostNodeParams* pNodeParams);
cudaError_t cudaGraphAddMemAllocNode(cudaGraphNode_t* pGraphNode,
                                     cudaGraph_t graph,
                                     const cudaGraphNode_t* pDependencies,
                                     size_t numDependencies,
                                     cudaMemAllocNodeParams* nodeParams);
cudaError_t cudaGraphAddMemFreeNode(cudaGraphNode_t* pGraphNode,
                                    cudaGraph_t graph,
                                    const cudaGraphNode_t* pDependencies,
                                    size_t numDependencies,
                                    void* dptr);
cudaError_t cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node,
                                           cudaMemAllocNodeParams* params_out);
cudaError_t cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void** dptr_out);
cudaError_t cudaDeviceGetGraphMemAttribute(int device,
                                            cudaGraphMemAttributeType attr,
                                            void* value);
cudaError_t cudaDeviceSetGraphMemAttribute(int device,
                                            cudaGraphMemAttributeType attr,
                                            void* value);
cudaError_t cudaDeviceGraphMemTrim(int device);
cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node,
                                          const cudaKernelNodeParams* nodeParams);
cudaError_t cudaGraphMemcpyNodeSetParams(cudaGraphNode_t node,
                                          const cudaMemcpy3DParms* params);
cudaError_t cudaGraphMemcpyNodeSetParams1D(cudaGraphNode_t node, void* dst,
                                            const void* src, size_t count,
                                            cudaMemcpyKind kind);
cudaError_t cudaGraphMemsetNodeSetParams(cudaGraphNode_t node,
                                          const cudaMemsetParams* params);
cudaError_t cudaGraphHostNodeSetParams(cudaGraphNode_t node,
                                        const cudaHostNodeParams* params);
cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec,
                                              cudaGraphNode_t hNode,
                                              const cudaKernelNodeParams* nodeParams);
cudaError_t cudaGraphExecMemcpyNodeSetParams(cudaGraphExec_t graphExec,
                                              cudaGraphNode_t node,
                                              const cudaMemcpy3DParms* params);
cudaError_t cudaGraphExecMemcpyNodeSetParams1D(cudaGraphExec_t graphExec,
                                                cudaGraphNode_t node, void* dst,
                                                const void* src, size_t count,
                                                cudaMemcpyKind kind);
cudaError_t cudaGraphExecMemsetNodeSetParams(cudaGraphExec_t graphExec,
                                              cudaGraphNode_t node,
                                              const cudaMemsetParams* params);
cudaError_t cudaGraphExecHostNodeSetParams(cudaGraphExec_t graphExec,
                                            cudaGraphNode_t node,
                                            const cudaHostNodeParams* params);
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType* pType);
// How cudaStreamUpdateCaptureDependencies treats the node list it is handed:
// append to the stream's current capture dependencies, or replace them.
typedef enum cudaStreamUpdateCaptureDependenciesFlags {
    cudaStreamAddCaptureDependencies = 0x0,
    cudaStreamSetCaptureDependencies = 0x1,
} cudaStreamUpdateCaptureDependenciesFlags;

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus,
                                      unsigned long long* pId);

// Legacy thread API — deprecated aliases retained for source compatibility.
cudaError_t cudaThreadExit(void);
cudaError_t cudaThreadSynchronize(void);
cudaError_t cudaThreadGetCacheConfig(cudaFuncCache* pCacheConfig);
cudaError_t cudaThreadSetCacheConfig(cudaFuncCache cacheConfig);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
// CUDA headers provide C++ overloads for kernel-function pointers on several
// runtime APIs. CuMetal's core C ABI uses `const void *`; these wrappers keep
// source compatibility with code that passes typed kernel pointers directly.
#include <type_traits>

// Two-argument cudaEventCreate. In the real CUDA headers this is a C++-only
// overload sitting outside the extern "C" block, not a separate entry point;
// it forwards to cudaEventCreateWithFlags. GROMACS's gpuregiontimer.cuh calls
// it to build timing events with cudaEventDefault.
static inline cudaError_t cudaEventCreate(cudaEvent_t* event, unsigned int flags) {
    return cudaEventCreateWithFlags(event, flags);
}

// CUDA 11's 5-argument cudaGraphInstantiate, kept for C++ source as NVIDIA's
// CUDA 12 cuda_runtime.h keeps it: an inline overload of the exported 3-argument
// function. No instantiation diagnostics are produced, so the error node is
// cleared and the log left empty.
static inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec,
                                               cudaGraph_t graph,
                                               cudaGraphNode_t* pErrorNode,
                                               char* pLogBuffer,
                                               size_t bufferSize) {
    if (pErrorNode != NULL) *pErrorNode = NULL;
    if (pLogBuffer != NULL && bufferSize != 0) pLogBuffer[0] = '\0';
    return cudaGraphInstantiate(pGraphExec, graph, 0ull);
}

// Device-side graph launch sentinels (CUDA 12 device graph launch API).
#ifndef cudaStreamGraphTailLaunch
#define cudaStreamGraphTailLaunch ((cudaStream_t)0x0100000000000000)
#endif
#ifndef cudaStreamGraphFireAndForget
#define cudaStreamGraphFireAndForget ((cudaStream_t)0x0200000000000000)
#endif

#if defined(__clang__) && defined(__CUDA__)
// Device graph execution is not supported on CuMetal. These inline device
// overloads give kernels the honest capability surface CUDA documents: the
// probe reports no current graph, and an attempted device launch returns
// cudaErrorNotSupported instead of being an unresolved call. They are real
// bodies rather than declarations so dead-code elimination cannot hide an
// unresolved reference; the extern "C" host cudaGraphLaunch keeps its own
// behaviour.
static __device__ __forceinline__ cudaGraphExec_t cudaGetCurrentGraphExec(void) {
    return nullptr;
}
static __device__ __forceinline__ cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec,
                                                            cudaStream_t stream) {
    return cudaErrorNotSupported;
}
#endif

static inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec,
                                              cudaGraph_t hGraph,
                                              cudaGraphExecUpdateResultInfo* resultInfo_out) {
    cudaGraphNode_t error_node = nullptr;
    cudaGraphExecUpdateResult result = cudaGraphExecUpdateSuccess;
    const cudaError_t status = cudaGraphExecUpdate(hGraphExec, hGraph, &error_node, &result);
    if (resultInfo_out != nullptr) {
        resultInfo_out->result = result;
        resultInfo_out->errorNode = error_node;
        resultInfo_out->errorFromNode = nullptr;
    }
    // CUDA 12 reports an unsuccessful update through the return code as well as
    // the struct; the CUDA 11 entry point only sets the out-parameter. GROMACS
    // keys its re-instantiate path on the return code, so translate.
    if (status == cudaSuccess && result != cudaGraphExecUpdateSuccess) {
        return cudaErrorGraphExecUpdateFailure;
    }
    return status;
}

struct __cumetal_texture_descriptor {
    unsigned long long data;
    unsigned long long width;
    unsigned long long height;
    unsigned long long depth;
    unsigned long long pitch_bytes;
    unsigned int element_bytes;
    unsigned int channel_kind;
    unsigned int read_mode;
    unsigned int filter_mode;
    unsigned int normalized_coords;
    unsigned int address_mode[3];
};

template <typename T>
static inline cudaChannelFormatDesc cudaCreateChannelDesc() {
    cudaChannelFormatDesc desc{};
    desc.x = static_cast<int>(sizeof(T) * 8);
    desc.f = std::is_floating_point<T>::value
                 ? cudaChannelFormatKindFloat
                 : (std::is_signed<T>::value ? cudaChannelFormatKindSigned
                                             : cudaChannelFormatKindUnsigned);
    return desc;
}

static inline cudaError_t cudaMallocArray(cudaArray_t* array,
                                          const cudaChannelFormatDesc* desc,
                                          size_t width, size_t height = 0) {
    return ::cudaMallocArray(array, desc, width, height, cudaArrayDefault);
}

static inline cudaError_t cudaMalloc3DArray(cudaArray_t* array,
                                            const cudaChannelFormatDesc* desc,
                                            cudaExtent extent) {
    return ::cudaMalloc3DArray(array, desc, extent, cudaArrayDefault);
}

__device__ __forceinline__ int __cumetal_texture_index(float coordinate,
                                                        unsigned long long size,
                                                        unsigned int normalized,
                                                        unsigned int address_mode) {
    float scaled = normalized ? coordinate * static_cast<float>(size) : coordinate;
    int index = static_cast<int>(scaled);
    if (static_cast<float>(index) > scaled) --index;
    const int extent = static_cast<int>(size);
    if (address_mode == cudaAddressModeWrap && extent > 0) {
        index %= extent;
        if (index < 0) index += extent;
    } else if (address_mode == cudaAddressModeMirror && extent > 0) {
        const int period = extent * 2;
        index %= period;
        if (index < 0) index += period;
        if (index >= extent) index = period - 1 - index;
    } else if (address_mode == cudaAddressModeBorder) {
        // Outside the texture: the caller fetches the border colour (zero).
        if (index < 0 || index >= extent) return -1;
    } else {
        if (index < 0) index = 0;
        if (index >= extent) index = extent - 1;
    }
    return index;
}

// The address mode CUDA applies on one axis. Border and clamp hold for
// unnormalized coordinates too; wrap and mirror need normalized coordinates
// and otherwise behave as clamp.
__device__ __forceinline__ unsigned int __cumetal_texture_address_mode(
    const __cumetal_texture_descriptor* descriptor, int axis) {
    const unsigned int mode = descriptor->address_mode[axis];
    if (!descriptor->normalized_coords &&
        (mode == cudaAddressModeWrap || mode == cudaAddressModeMirror))
        return cudaAddressModeClamp;
    return mode;
}

template <typename T>
__device__ __forceinline__ T __cumetal_texture_load(
    const __cumetal_texture_descriptor* descriptor, int x, int y, int z) {
    // A negative index is a border-mode texel outside the texture.
    if (x < 0 || y < 0 || z < 0) return T{};
    const unsigned long long offset =
        static_cast<unsigned long long>(z) * descriptor->pitch_bytes * descriptor->height +
        static_cast<unsigned long long>(y) * descriptor->pitch_bytes +
        static_cast<unsigned long long>(x) * descriptor->element_bytes;
    const unsigned char* bytes =
        reinterpret_cast<const unsigned char*>(descriptor->data + offset);
    if constexpr (std::is_arithmetic<T>::value) {
        if (descriptor->read_mode == cudaReadModeNormalizedFloat &&
            descriptor->channel_kind == cudaChannelFormatKindUnsigned &&
            descriptor->element_bytes == 1) {
            return static_cast<T>(static_cast<float>(*bytes) / 255.0f);
        }
    }
    return *reinterpret_cast<const T*>(bytes);
}

// Linear filtering runs in software here, so the texel arithmetic must be
// spelled for every fetch type. Real CUDA only permits linear filtering on
// float-returning fetches, which is why the vector overloads stop at float
// vectors; integer fetches route through the scalar template unchanged.
template <typename T>
__device__ __forceinline__ T __cumetal_texture_mix(T a, T b, float t) {
    return static_cast<T>((1.0f - t) * a + t * b);
}
__device__ __forceinline__ float2 __cumetal_texture_mix(float2 a, float2 b, float t) {
    return make_float2((1.0f - t) * a.x + t * b.x, (1.0f - t) * a.y + t * b.y);
}
__device__ __forceinline__ float4 __cumetal_texture_mix(float4 a, float4 b, float t) {
    return make_float4((1.0f - t) * a.x + t * b.x, (1.0f - t) * a.y + t * b.y,
                       (1.0f - t) * a.z + t * b.z, (1.0f - t) * a.w + t * b.w);
}

// Floor of a (possibly negative) sample coordinate and its fractional part.
// floor is one instruction; converting first and correcting downwards costs
// a saturating float-to-int conversion more per axis.
__device__ __forceinline__ int __cumetal_texture_floor(float value, float* fraction) {
    const float whole = __builtin_floorf(value);
    *fraction = value - whole;
    return static_cast<int>(whole);
}

template <typename T>
__device__ __forceinline__ T tex1Dfetch(cudaTextureObject_t texture, int x) {
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(texture);
    const int extent = static_cast<int>(descriptor->width);
    if (descriptor->address_mode[0] == cudaAddressModeBorder &&
        (x < 0 || x >= extent)) {
        return T{};
    }
    const int ix = x < 0 ? 0 : (x >= extent ? extent - 1 : x);
    return __cumetal_texture_load<T>(descriptor, ix, 0, 0);
}

template <typename T>
__device__ __forceinline__ T tex1D(cudaTextureObject_t texture, float x) {
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(texture);
    if (descriptor->filter_mode == cudaFilterModeLinear) {
        const float sx = (descriptor->normalized_coords
                              ? x * static_cast<float>(descriptor->width) : x) - 0.5f;
        float fx = 0.0f;
        const int x0 = __cumetal_texture_floor(sx, &fx);
        const unsigned int address_x = __cumetal_texture_address_mode(descriptor, 0);
        const int ix0 = __cumetal_texture_index(static_cast<float>(x0), descriptor->width,
                                                0, address_x);
        const int ix1 = __cumetal_texture_index(static_cast<float>(x0 + 1), descriptor->width,
                                                0, address_x);
        const T p0 = __cumetal_texture_load<T>(descriptor, ix0, 0, 0);
        const T p1 = __cumetal_texture_load<T>(descriptor, ix1, 0, 0);
        return __cumetal_texture_mix(p0, p1, fx);
    }
    const int ix = __cumetal_texture_index(x, descriptor->width,
                                           descriptor->normalized_coords,
                                           __cumetal_texture_address_mode(descriptor, 0));
    return __cumetal_texture_load<T>(descriptor, ix, 0, 0);
}

// A texture's fields, read once and unconditionally so a sampling loop can
// keep them in registers: a load under a filter-mode branch cannot be hoisted,
// and reloading the descriptor before every texel doubles a fetch's latency.
struct __cumetal_texture_view {
    const unsigned char* data;
    int width, height, depth;
    // Byte offsets within one layer are 32-bit: cudaCreateTextureObject
    // refuses a texture whose layer reaches 4 GiB. 64-bit integer multiplies
    // cost several instructions each on Apple GPUs.
    unsigned int pitch;
    unsigned int layer_bytes;
    unsigned int element_bytes;
    bool normalized_8bit;
    bool linear;
    bool normalized_coords;
    unsigned int mode_x, mode_y;
};

__device__ __forceinline__ __cumetal_texture_view __cumetal_texture_view_of(cudaTextureObject_t texture) {
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(texture);
    __cumetal_texture_view view;
    view.data = reinterpret_cast<const unsigned char*>(descriptor->data);
    view.width = static_cast<int>(descriptor->width);
    view.height = static_cast<int>(descriptor->height);
    view.depth = static_cast<int>(descriptor->depth);
    view.pitch = static_cast<unsigned int>(descriptor->pitch_bytes);
    view.layer_bytes = static_cast<unsigned int>(descriptor->pitch_bytes * descriptor->height);
    view.element_bytes = descriptor->element_bytes;
    // Bitwise, not short-circuit: a field read under a branch cannot be
    // hoisted out of the caller's sampling loop.
    view.normalized_8bit = (descriptor->read_mode == cudaReadModeNormalizedFloat) &
                           (descriptor->channel_kind == cudaChannelFormatKindUnsigned) &
                           (descriptor->element_bytes == 1);
    view.linear = descriptor->filter_mode == cudaFilterModeLinear;
    view.normalized_coords = descriptor->normalized_coords != 0;
    view.mode_x = __cumetal_texture_address_mode(descriptor, 0);
    view.mode_y = __cumetal_texture_address_mode(descriptor, 1);
    return view;
}

// Index of texel `index` along an axis of `extent` texels for unnormalized
// coordinates, where only clamp and border apply; -1 is a border texel.
__device__ __forceinline__ int __cumetal_texture_unnormalized_index(int index, int extent, unsigned int mode) {
    if (mode == cudaAddressModeBorder) return (index < 0 || index >= extent) ? -1 : index;
    return index < 0 ? 0 : (index >= extent ? extent - 1 : index);
}

template <typename T>
__device__ __forceinline__ T __cumetal_texture_view_load(const __cumetal_texture_view& view,
                                                         const unsigned char* layer, int x, int y) {
    if (x < 0 || y < 0) return T{};
    const unsigned char* bytes = layer + (static_cast<unsigned int>(y) * view.pitch +
                                          static_cast<unsigned int>(x) * view.element_bytes);
    if constexpr (std::is_arithmetic<T>::value) {
        if (view.normalized_8bit) return static_cast<T>(static_cast<float>(*bytes) * (1.0f / 255.0f));
    }
    return *reinterpret_cast<const T*>(bytes);
}

// Bilinear fetch of the 2x2 block at (x0, y0) for unnormalized coordinates,
// without a branch per tap: every index is clamped to a real texel, all four
// loads are issued, and border taps are zeroed afterwards. Straight-line code
// lets the GPU keep several fetches in flight; a branch per tap serialized
// them, which dominated COLMAP's PatchMatch sweep.
template <typename T>
__device__ __forceinline__ T __cumetal_texture_bilinear(const __cumetal_texture_view& view,
                                                        const unsigned char* plane,
                                                        int x0, int y0, float fx, float fy) {
    const bool border_x = view.mode_x == cudaAddressModeBorder;
    const bool border_y = view.mode_y == cudaAddressModeBorder;
    const int last_x = view.width - 1;
    const int last_y = view.height - 1;
    const int cx0 = x0 < 0 ? 0 : (x0 > last_x ? last_x : x0);
    const int cx1 = x0 + 1 < 0 ? 0 : (x0 + 1 > last_x ? last_x : x0 + 1);
    const int cy0 = y0 < 0 ? 0 : (y0 > last_y ? last_y : y0);
    const int cy1 = y0 + 1 < 0 ? 0 : (y0 + 1 > last_y ? last_y : y0 + 1);
    // One unsigned compare per tap tests both ends of the range. A fetch's
    // instruction count is what a PatchMatch sweep, at one SIMD-group per
    // core, actually waits on.
    const unsigned int width = static_cast<unsigned int>(view.width);
    const unsigned int height = static_cast<unsigned int>(view.height);
    const bool in_x0 = !border_x || static_cast<unsigned int>(x0) < width;
    const bool in_x1 = !border_x || static_cast<unsigned int>(x0 + 1) < width;
    const bool in_y0 = !border_y || static_cast<unsigned int>(y0) < height;
    const bool in_y1 = !border_y || static_cast<unsigned int>(y0 + 1) < height;
    const unsigned int pitch = view.pitch;
    const unsigned int row0 = static_cast<unsigned int>(cy0) * pitch;
    const unsigned int row1 = static_cast<unsigned int>(cy1) * pitch;
    T p00, p10, p01, p11;
    bool loaded = false;
    if constexpr (std::is_arithmetic<T>::value) {
        if (view.normalized_8bit) {
            constexpr float kScale = 1.0f / 255.0f;
            p00 = static_cast<T>(static_cast<float>(plane[row0 + static_cast<unsigned int>(cx0)]) * kScale);
            p10 = static_cast<T>(static_cast<float>(plane[row0 + static_cast<unsigned int>(cx1)]) * kScale);
            p01 = static_cast<T>(static_cast<float>(plane[row1 + static_cast<unsigned int>(cx0)]) * kScale);
            p11 = static_cast<T>(static_cast<float>(plane[row1 + static_cast<unsigned int>(cx1)]) * kScale);
            loaded = true;
        }
    }
    if (!loaded) {
        const unsigned int element = view.element_bytes;
        p00 = *reinterpret_cast<const T*>(plane + (row0 + static_cast<unsigned int>(cx0) * element));
        p10 = *reinterpret_cast<const T*>(plane + (row0 + static_cast<unsigned int>(cx1) * element));
        p01 = *reinterpret_cast<const T*>(plane + (row1 + static_cast<unsigned int>(cx0) * element));
        p11 = *reinterpret_cast<const T*>(plane + (row1 + static_cast<unsigned int>(cx1) * element));
    }
    p00 = in_x0 && in_y0 ? p00 : T{};
    p10 = in_x1 && in_y0 ? p10 : T{};
    p01 = in_x0 && in_y1 ? p01 : T{};
    p11 = in_x1 && in_y1 ? p11 : T{};
    return __cumetal_texture_mix(__cumetal_texture_mix(p00, p10, fx),
                                 __cumetal_texture_mix(p01, p11, fx), fy);
}

template <typename T>
__device__ __forceinline__ T tex2D(cudaTextureObject_t texture, float x, float y) {
    const __cumetal_texture_view view = __cumetal_texture_view_of(texture);
    if (!view.normalized_coords) {
        // Unnormalized coordinates (COLMAP reads its poses and reference
        // image this way): clamp/border only, descriptor fields in registers.
        if (view.linear) {
            float fx = 0.0f;
            float fy = 0.0f;
            const int x0 = __cumetal_texture_floor(x - 0.5f, &fx);
            const int y0 = __cumetal_texture_floor(y - 0.5f, &fy);
            return __cumetal_texture_bilinear<T>(view, view.data, x0, y0, fx, fy);
        }
        float unused = 0.0f;
        return __cumetal_texture_view_load<T>(
            view, view.data,
            __cumetal_texture_unnormalized_index(__cumetal_texture_floor(x, &unused), view.width, view.mode_x),
            __cumetal_texture_unnormalized_index(__cumetal_texture_floor(y, &unused), view.height, view.mode_y));
    }
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(texture);
    if (descriptor->filter_mode == cudaFilterModeLinear) {
        const float sx = (descriptor->normalized_coords
                              ? x * static_cast<float>(descriptor->width) : x) - 0.5f;
        const float sy = (descriptor->normalized_coords
                              ? y * static_cast<float>(descriptor->height) : y) - 0.5f;
        int x0 = static_cast<int>(sx); if (static_cast<float>(x0) > sx) --x0;
        int y0 = static_cast<int>(sy); if (static_cast<float>(y0) > sy) --y0;
        const float fx = sx - static_cast<float>(x0);
        const float fy = sy - static_cast<float>(y0);
        const unsigned int address_x = __cumetal_texture_address_mode(descriptor, 0);
        const unsigned int address_y = __cumetal_texture_address_mode(descriptor, 1);
        const int ix0 = __cumetal_texture_index(static_cast<float>(x0), descriptor->width,
                                                0, address_x);
        const int ix1 = __cumetal_texture_index(static_cast<float>(x0 + 1), descriptor->width,
                                                0, address_x);
        const int iy0 = __cumetal_texture_index(static_cast<float>(y0), descriptor->height,
                                                0, address_y);
        const int iy1 = __cumetal_texture_index(static_cast<float>(y0 + 1), descriptor->height,
                                                0, address_y);
        const T p00 = __cumetal_texture_load<T>(descriptor, ix0, iy0, 0);
        const T p10 = __cumetal_texture_load<T>(descriptor, ix1, iy0, 0);
        const T p01 = __cumetal_texture_load<T>(descriptor, ix0, iy1, 0);
        const T p11 = __cumetal_texture_load<T>(descriptor, ix1, iy1, 0);
        return __cumetal_texture_mix(__cumetal_texture_mix(p00, p10, fx),
                                     __cumetal_texture_mix(p01, p11, fx), fy);
    }
    const int ix = __cumetal_texture_index(x, descriptor->width,
                                           descriptor->normalized_coords,
                                           __cumetal_texture_address_mode(descriptor, 0));
    const int iy = __cumetal_texture_index(y, descriptor->height,
                                           descriptor->normalized_coords,
                                           __cumetal_texture_address_mode(descriptor, 1));
    return __cumetal_texture_load<T>(descriptor, ix, iy, 0);
}

template <typename T>
__device__ __forceinline__ T tex2DLayered(cudaTextureObject_t texture,
                                          float x, float y, int layer) {
    const __cumetal_texture_view view = __cumetal_texture_view_of(texture);
    // The layer index is never filtered or wrapped: CUDA clamps it.
    const int iz = layer < 0 ? 0 : (layer >= view.depth ? view.depth - 1 : layer);
    // A 32x32->64-bit multiply: the layer's base may lie beyond 4 GiB.
    const unsigned char* plane = view.data + static_cast<unsigned long long>(static_cast<unsigned int>(iz)) *
                                                 view.layer_bytes;
    if (!view.normalized_coords) {
        // The common case (COLMAP's PatchMatch): unnormalized coordinates,
        // so only clamp and border addressing can apply.
        if (view.linear) {
            float fx = 0.0f;
            float fy = 0.0f;
            const int x0 = __cumetal_texture_floor(x - 0.5f, &fx);
            const int y0 = __cumetal_texture_floor(y - 0.5f, &fy);
            return __cumetal_texture_bilinear<T>(view, plane, x0, y0, fx, fy);
        }
        float unused = 0.0f;
        return __cumetal_texture_view_load<T>(
            view, plane,
            __cumetal_texture_unnormalized_index(__cumetal_texture_floor(x, &unused), view.width, view.mode_x),
            __cumetal_texture_unnormalized_index(__cumetal_texture_floor(y, &unused), view.height, view.mode_y));
    }
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(texture);
    if (view.linear) {
        // Bilinear within the layer, each of the four taps addressed on its
        // own so border taps contribute the border colour, as on hardware.
        float fx = 0.0f;
        float fy = 0.0f;
        const int x0 = __cumetal_texture_floor(x * static_cast<float>(view.width) - 0.5f, &fx);
        const int y0 = __cumetal_texture_floor(y * static_cast<float>(view.height) - 0.5f, &fy);
        const int ix0 = __cumetal_texture_index(static_cast<float>(x0), descriptor->width, 0, view.mode_x);
        const int ix1 = __cumetal_texture_index(static_cast<float>(x0 + 1), descriptor->width, 0, view.mode_x);
        const int iy0 = __cumetal_texture_index(static_cast<float>(y0), descriptor->height, 0, view.mode_y);
        const int iy1 = __cumetal_texture_index(static_cast<float>(y0 + 1), descriptor->height, 0, view.mode_y);
        const T p00 = __cumetal_texture_view_load<T>(view, plane, ix0, iy0);
        const T p10 = __cumetal_texture_view_load<T>(view, plane, ix1, iy0);
        const T p01 = __cumetal_texture_view_load<T>(view, plane, ix0, iy1);
        const T p11 = __cumetal_texture_view_load<T>(view, plane, ix1, iy1);
        return __cumetal_texture_mix(__cumetal_texture_mix(p00, p10, fx),
                                     __cumetal_texture_mix(p01, p11, fx), fy);
    }
    const int ix = __cumetal_texture_index(x, descriptor->width, 1, view.mode_x);
    const int iy = __cumetal_texture_index(y, descriptor->height, 1, view.mode_y);
    return __cumetal_texture_view_load<T>(view, plane, ix, iy);
}

template <typename T>
__device__ __forceinline__ T tex3D(cudaTextureObject_t texture,
                                   float x, float y, float z) {
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(texture);
    const int ix = __cumetal_texture_index(x, descriptor->width,
                                           descriptor->normalized_coords,
                                           __cumetal_texture_address_mode(descriptor, 0));
    const int iy = __cumetal_texture_index(y, descriptor->height,
                                           descriptor->normalized_coords,
                                           __cumetal_texture_address_mode(descriptor, 1));
    const int iz = __cumetal_texture_index(z, descriptor->depth,
                                           descriptor->normalized_coords,
                                           __cumetal_texture_address_mode(descriptor, 2));
    return __cumetal_texture_load<T>(descriptor, ix, iy, iz);
}

template <typename T>
__device__ __forceinline__ T texCubemap(cudaTextureObject_t texture,
                                        float x, float y, float z) {
    const float ax = x < 0.0f ? -x : x;
    const float ay = y < 0.0f ? -y : y;
    const float az = z < 0.0f ? -z : z;
    int face = 0;
    float sc = 0.0f;
    float tc = 0.0f;
    float major = 1.0f;
    if (ax >= ay && ax >= az) {
        major = ax;
        if (x >= 0.0f) {
            face = 0;
            sc = -z;
            tc = -y;
        } else {
            face = 1;
            sc = z;
            tc = -y;
        }
    } else if (ay >= az) {
        major = ay;
        if (y >= 0.0f) {
            face = 2;
            sc = x;
            tc = z;
        } else {
            face = 3;
            sc = x;
            tc = -z;
        }
    } else {
        major = az;
        if (z >= 0.0f) {
            face = 4;
            sc = x;
            tc = -y;
        } else {
            face = 5;
            sc = -x;
            tc = -y;
        }
    }
    const float u = 0.5f * (sc / major + 1.0f);
    const float v = 0.5f * (tc / major + 1.0f);
    return tex2DLayered<T>(texture, u, v, face);
}

template <typename T>
__device__ __forceinline__ void surf2Dwrite(T value, cudaSurfaceObject_t surface,
                                            int x_byte, int y,
                                            cudaSurfaceBoundaryMode = cudaBoundaryModeTrap) {
    const auto* descriptor = reinterpret_cast<const __cumetal_texture_descriptor*>(surface);
    unsigned char* destination = reinterpret_cast<unsigned char*>(
        descriptor->data + static_cast<unsigned long long>(y) * descriptor->pitch_bytes +
        static_cast<unsigned int>(x_byte));
    *reinterpret_cast<T*>(destination) = value;
}

template <typename KernelFn>
static inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, KernelFn* func) {
    return ::cudaFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}

template <typename KernelFn>
static inline cudaError_t cudaFuncSetCacheConfig(KernelFn* func, cudaFuncCache cacheConfig) {
    return ::cudaFuncSetCacheConfig(reinterpret_cast<const void*>(func), cacheConfig);
}

template <typename KernelFn>
static inline cudaError_t cudaFuncSetSharedMemConfig(KernelFn* func, cudaSharedMemConfig config) {
    return ::cudaFuncSetSharedMemConfig(reinterpret_cast<const void*>(func), config);
}

template <typename KernelFn>
static inline cudaError_t cudaFuncSetAttribute(KernelFn* func, cudaFuncAttribute attr, int value) {
    return ::cudaFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

template <typename KernelFn>
static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        int* numBlocks, KernelFn* func, int blockSize, size_t dynamicSMemSize = 0) {
    return ::cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, reinterpret_cast<const void*>(func), blockSize, dynamicSMemSize);
}

template <typename KernelFn>
static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        int* numBlocks, KernelFn* func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
    return ::cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, reinterpret_cast<const void*>(func), blockSize, dynamicSMemSize, flags);
}

template <typename KernelFn>
static inline cudaError_t cudaOccupancyMaxPotentialBlockSize(
        int* minGridSize, int* blockSize, KernelFn* func, size_t dynamicSMemSize = 0,
        int blockSizeLimit = 0) {
    return ::cudaOccupancyMaxPotentialBlockSize(
        minGridSize, blockSize, reinterpret_cast<const void*>(func), dynamicSMemSize, blockSizeLimit);
}

static inline cudaError_t cudaMallocManaged(void** dev_ptr, size_t size) {
    return ::cudaMallocManaged(dev_ptr, size, cudaMemAttachGlobal);
}

// Typed cudaMalloc overload — matches the real CUDA SDK signature so that
// code written as `cudaMalloc(&d_ptr, size)` compiles without explicit casts.
template <typename T>
static inline cudaError_t cudaMalloc(T** dev_ptr, size_t size) {
    return ::cudaMalloc(reinterpret_cast<void**>(dev_ptr), size);
}

static inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event) {
    return ::cudaStreamWaitEvent(stream, event, 0);
}

// Real CUDA declares these in cuda_runtime.h as typed C++ templates with default
// arguments layered over the C ABI. Without them, ordinary CUDA source that calls
// `cudaMallocHost(&h_ptr, bytes)` or `cudaEventRecord(evt)` does not compile.
template <typename T>
static inline cudaError_t cudaMallocHost(T** ptr, size_t size, unsigned int flags = 0) {
    return flags ? ::cudaHostAlloc(reinterpret_cast<void**>(ptr), size, flags)
                 : ::cudaMallocHost(reinterpret_cast<void**>(ptr), size);
}

template <typename T>
static inline cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned int flags) {
    return ::cudaHostAlloc(reinterpret_cast<void**>(ptr), size, flags);
}

template <typename T>
static inline cudaError_t cudaHostGetDevicePointer(T** dev_ptr, void* host_ptr,
                                                    unsigned int flags) {
    return ::cudaHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), host_ptr, flags);
}

// CUDA 13 accepts a typed memory location plus flags and an optional stream.
// CuMetal maps both host and device locations onto the same UMA allocation.
static inline cudaError_t cudaMemPrefetchAsync(const void* dev_ptr, size_t count,
                                                cudaMemLocation location,
                                                unsigned int flags = 0,
                                                cudaStream_t stream = nullptr) {
    if (flags != 0 ||
        (location.type != cudaMemLocationTypeHost &&
         location.type != cudaMemLocationTypeDevice)) {
        return cudaErrorInvalidValue;
    }
    const int destination = location.type == cudaMemLocationTypeHost ? -1 : location.id;
    return ::cudaMemPrefetchAsync(dev_ptr, count, destination, stream);
}

template <typename T>
static inline cudaError_t cudaMallocManaged(T** dev_ptr, size_t size,
                                            unsigned int flags = cudaMemAttachGlobal) {
    return ::cudaMallocManaged(reinterpret_cast<void**>(dev_ptr), size, flags);
}

template <typename T>
static inline cudaError_t cudaMallocAsync(T** dev_ptr, size_t size, cudaStream_t stream) {
    return ::cudaMallocAsync(reinterpret_cast<void**>(dev_ptr), size, stream);
}

// 4-argument pool overload matching CUDA's cuda_runtime.h forwarding to
// cudaMallocFromPoolAsync (used by AMReX's PArena when __CUDACC_VER_MAJOR__ >= 11).
template <typename T>
static inline cudaError_t cudaMallocAsync(T** dev_ptr, size_t size, cudaMemPool_t mem_pool,
                                          cudaStream_t stream) {
    return ::cudaMallocFromPoolAsync(reinterpret_cast<void**>(dev_ptr), size, mem_pool, stream);
}

template <typename T>
static inline cudaError_t cudaMallocFromPoolAsync(T** dev_ptr, size_t size, cudaMemPool_t mem_pool,
                                                  cudaStream_t stream) {
    return ::cudaMallocFromPoolAsync(reinterpret_cast<void**>(dev_ptr), size, mem_pool, stream);
}

static inline cudaError_t cudaEventRecord(cudaEvent_t event) {
    return ::cudaEventRecord(event, 0);
}

static inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                          cudaMemcpyKind kind) {
    return ::cudaMemcpyAsync(dst, src, count, kind, 0);
}

static inline cudaError_t cudaMemsetAsync(void* dev_ptr, int value, size_t count) {
    return ::cudaMemsetAsync(dev_ptr, value, count, 0);
}

static inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream) {
    return ::cudaStreamCreateWithFlags(stream, cudaStreamDefault);
}

// __device__ variables are passed to the symbol APIs by reference, not by address:
// `cudaMemcpyToSymbol(devVar, &host, n)`. The C entry point takes the address.
//
// Pointer-valued device symbols need the address of the registered host shadow,
// while ordinary pointer arguments need their value. Resolve that distinction
// through registration without touching the CUDA per-thread error state.
template <typename T>
struct cumetal_symbol_by_ref { static const bool value = true; };
template <>
struct cumetal_symbol_by_ref<decltype(nullptr)> { static const bool value = false; };

template <bool B, typename T = void>
struct cumetal_symbol_enable_if {};
template <typename T>
struct cumetal_symbol_enable_if<true, T> { typedef T type; };

#define CUMETAL_SYMBOL_BY_REF(T) \
    typename cumetal_symbol_enable_if<cumetal_symbol_by_ref<T>::value, cudaError_t>::type

template <typename T>
static inline const void* cumetal_symbol_address(const T& symbol) {
    return reinterpret_cast<const void*>(&symbol);
}
template <typename T>
static inline const void* cumetal_symbol_address(T* const& symbol) {
    return __cumetalResolveSymbolReference(reinterpret_cast<const void*>(&symbol),
                                           reinterpret_cast<const void*>(symbol));
}

template <typename T>
static inline CUMETAL_SYMBOL_BY_REF(T) cudaMemcpyToSymbol(const T& symbol, const void* src, size_t count,
                                             size_t offset = 0,
                                             cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    return ::cudaMemcpyToSymbol(cumetal_symbol_address(symbol), src, count, offset, kind);
}

template <typename T>
static inline CUMETAL_SYMBOL_BY_REF(T) cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count,
                                               size_t offset = 0,
                                               cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return ::cudaMemcpyFromSymbol(dst, cumetal_symbol_address(symbol), count, offset, kind);
}

template <typename T>
static inline CUMETAL_SYMBOL_BY_REF(T) cudaMemcpyToSymbolAsync(const T& symbol, const void* src, size_t count,
                                                  size_t offset, cudaMemcpyKind kind,
                                                  cudaStream_t stream) {
    return ::cudaMemcpyToSymbolAsync(cumetal_symbol_address(symbol), src, count, offset,
                                     kind, stream);
}

template <typename T>
static inline CUMETAL_SYMBOL_BY_REF(T) cudaGetSymbolAddress(void** devPtr, const T& symbol) {
    return ::cudaGetSymbolAddress(devPtr, cumetal_symbol_address(symbol));
}
#endif

#if defined(__cplusplus) && defined(__clang__) && defined(__CUDA__)

// nvcc's `--extended-lambda` mode gives __device__ lambdas a distinct closure
// type that cannot be invoked on the host, and exposes this compiler builtin so
// libraries can detect one. CuMetal compiles device code with Clang, whose
// __device__ lambdas are ordinary closure types, so the answer is `false` for
// every type. It must still be spelled as an expression that depends on T:
// AMReX feeds it to `std::enable_if_t` in a partial specialization, and a
// non-dependent `false` there is a hard error rather than a substitution
// failure. CuMetal defines __NVCC__ for source compatibility, which is what
// leads a library here at all: AMReX gates MaybeHostDeviceRunnable on
// `defined(AMREX_USE_CUDA) && defined(__NVCC__)` and would otherwise fail to
// compile on an undeclared identifier rather than on anything semantic.
#if !defined(__nv_is_extended_device_lambda_closure_type)
#define __nv_is_extended_device_lambda_closure_type(T) (sizeof(T) == 0)
#endif

// Every SDK header device-visible code commonly pulls in is included here,
// ahead of anything a --device-as-default-execution-space region could cover.
// Their declarations therefore keep their host execution space, and a later
// include from inside the region is guard-skipped instead of re-declaring
// (for example) memcpy as a __host__ __device__ function that collides with
// Clang's device builtin.
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

// libc++ 21 in C++20 mode leaves <cmath> with the C macros from <math.h>
// removed, so a .cu that writes INFINITY or NAN -- which every CUDA source may,
// since nvcc's headers always leave them visible -- stops compiling on that
// toolchain alone. cumetalc force-includes this header and defaults to C++20,
// so restore them here rather than making each source work around a libc++
// version.
#ifndef INFINITY
#define INFINITY __builtin_inff()
#endif
#ifndef NAN
#define NAN __builtin_nanf("")
#endif

#include <__clang_cuda_builtin_vars.h>
#include <__clang_cuda_libdevice_declares.h>
#include <__clang_cuda_device_functions.h>
#include <__clang_cuda_math.h>

// Generic-pointer address-space predicates used by CUDA atomic libraries.
static __device__ __forceinline__ unsigned int __isGlobal(const void* pointer) {
    return __nvvm_isspacep_global(pointer);
}
static __device__ __forceinline__ unsigned int __isShared(const void* pointer) {
    return __nvvm_isspacep_shared(pointer);
}
static __device__ __forceinline__ unsigned int __isConstant(const void* pointer) {
    return __nvvm_isspacep_const(pointer);
}
static __device__ __forceinline__ unsigned int __isLocal(const void* pointer) {
    return __nvvm_isspacep_local(pointer);
}

// Apple's assert() expands to __assert_rtn, which is __host__, so any assert
// inside a __global__/__device__ function is rejected -- in both compilation
// passes, since clang parses device bodies during the host pass too. CUDA solves
// this by shipping a __device__ assert that traps. The device overload here is
// empty on purpose: cumetalc's NVVM importer recognizes a call to it (which
// assert() only makes when the condition fails) and replaces it with a
// report-only trap, so the launch reports cudaErrorAssert. Declaring a
// __device__ overload rather than neutering the assert macro keeps host-side
// assertions in .cu files working normally.
#include <cassert>
#if defined(__APPLE__)
__device__ inline void __assert_rtn(const char*, const char*, int, const char*) {}
#else
__device__ inline void __assert_fail(const char*, const char*, unsigned, const char*) {}
#endif

// Optional workaround for CUDA codepaths that reference device-side printf in
// unreachable branches while building with -nocudalib. Use a device stub
// instead of a macro so system headers can still declare host-side printf.
#if defined(CUMETAL_NO_DEVICE_PRINTF)
template <typename... Args>
static __device__ __forceinline__ int printf(const char*, Args...) {
    return 0;
}
#endif

// Device classification overloads. libc++ declares host-only
// `bool isnan(float)` and friends, so an unqualified `::isnan(x)` in device
// code resolves to a __host__ function and is rejected. These are __device__
// overloads of the same signatures (a host and a device overload of one
// signature are legal, a __host__ __device__ one would not be) built on the
// __nv_* classification calls the compiler lowers to Metal's bit-pattern
// builtins, which are immune to fast-math folding.
static __device__ __forceinline__ bool isnan(float x) { return __isnanf(x) != 0; }
static __device__ __forceinline__ bool isnan(double x) { return __isnan(x) != 0; }
static __device__ __forceinline__ bool isinf(float x) { return __isinff(x) != 0; }
static __device__ __forceinline__ bool isinf(double x) { return __isinf(x) != 0; }
static __device__ __forceinline__ bool isfinite(float x) { return __finitef(x) != 0; }
static __device__ __forceinline__ bool isfinite(double x) { return __isfinited(x) != 0; }
static __device__ __forceinline__ bool signbit(float x) { return __signbitf(x) != 0; }
static __device__ __forceinline__ bool signbit(double x) { return __signbitd(x) != 0; }
namespace std {
using ::isfinite;
using ::isinf;
using ::isnan;
using ::signbit;
}  // namespace std

// NVIDIA's CUDA math overlay provides C++ float overloads in addition to the
// C `*f` spellings. Clang's standalone CUDA overlay only declares
// `double sqrt(double)`, so unqualified `sqrt(float)` would otherwise promote
// to FP64 and emit an unnecessary __nv_sqrt libdevice call.
static __device__ __forceinline__ float sqrt(float x) {
    return __builtin_sqrtf(x);
}

// NVIDIA's C++ math overlay also overloads the unsuffixed spellings for
// binary32. Clang's standalone CUDA overlay exposes only rsqrt(double) and
// fma(double,double,double), plus the C-style rsqrtf/fmaf functions. Without
// these overloads an unqualified FP32 call silently promotes every operand to
// software FP64 and converts the result back, which is both the wrong overload
// contract and catastrophic in inner GPU loops.
static __device__ __forceinline__ float rsqrt(float x) {
    return rsqrtf(x);
}

static __device__ __forceinline__ float fma(float x, float y, float z) {
    return fmaf(x, y, z);
}

static __device__ __forceinline__ float fabs(float x) {
    return __builtin_fabsf(x);
}

// CUDA's C++ math overlay overloads unqualified abs for floating-point
// operands. Clang's standalone CUDA overlay only provides abs(int), which
// otherwise silently converts convergence deltas to integers before taking
// their magnitude.
static __device__ __forceinline__ float abs(float x) {
    return __builtin_fabsf(x);
}

static __device__ __forceinline__ double abs(double x) {
    return __builtin_fabs(x);
}

// Host-only: in device code clang already declares __device__ int min/max, and
// a __host__ __device__ overload of the same signature is rejected outright.
static __host__ __forceinline__ int max(int a, int b) {
    return a > b ? a : b;
}

static __host__ __forceinline__ int min(int a, int b) {
    return a < b ? a : b;
}

// CUDA's math overlay overloads unqualified min/max for floating-point operands,
// the same way it does for abs above. Without these, `min(x, ub)` on two doubles
// picks min(int, int): the PTX comes out as
//     cvt.rzi.s32.f64 -> __nv_min -> cvt.rn.f64.s32
// which truncates both operands to integers and writes the result back as a
// double. That is a silent wrong answer wherever a kernel clamps floating-point
// values, e.g. bound projection in an LP solver.
static __host__ __device__ __forceinline__ float max(float a, float b) {
    return __builtin_fmaxf(a, b);
}

static __host__ __device__ __forceinline__ float min(float a, float b) {
    return __builtin_fminf(a, b);
}

static __host__ __device__ __forceinline__ double max(double a, double b) {
    return __builtin_fmax(a, b);
}

static __host__ __device__ __forceinline__ double min(double a, double b) {
    return __builtin_fmin(a, b);
}

// CUDA promotes mixed float/double arguments to double rather than letting the
// call become ambiguous.
static __host__ __device__ __forceinline__ double max(float a, double b) {
    return __builtin_fmax((double) a, b);
}

static __host__ __device__ __forceinline__ double max(double a, float b) {
    return __builtin_fmax(a, (double) b);
}

static __host__ __device__ __forceinline__ double min(float a, double b) {
    return __builtin_fmin((double) a, b);
}

static __host__ __device__ __forceinline__ double min(double a, float b) {
    return __builtin_fmin(a, (double) b);
}

// ── C++ math overlay: binary32 overloads, promotions, and the `std::` names ──
//
// Clang's standalone CUDA math header declares the C surface -- `double log(double)`
// and `float logf(float)` -- in the global namespace only. Three things portable
// CUDA C++ depends on are missing, and NVIDIA's own C++ overlay supplies all of
// them:
//
//   1. Unsuffixed binary32 overloads. Without `float log(float)`, an unqualified
//      `log(x)` on a float promotes to binary64 -- which Metal has no hardware
//      for, so a hot kernel silently runs through software FP64 and rounds the
//      result through a wider type.
//   2. C++'s usual arithmetic promotions for <cmath>: if every argument is float
//      the result is float, and otherwise -- including any integral argument --
//      everything promotes to double. Without these, `std::pow(2, n)` is not
//      merely unpromoted, it is ambiguous between the float and double
//      overloads and fails to compile.
//   3. The `std::` names. libc++ only ever nominated the __host__ declarations,
//      so `std::sqrt(x)` inside a __device__ function fails to compile outright.
//      Frameworks that write one source for host and device -- AMReX's
//      ParallelFor bodies are `std::`-qualified throughout -- cannot compile at
//      all without this.
//
// sqrt, fabs, abs, fma, rsqrt, min and max already have their binary32 overloads
// above; they pick up promotions and the `std` re-export here.

template <class T>
using __cumetal_math_if_integral = ::std::enable_if_t<::std::is_integral<T>::value>;

// Everything except (float, float) and (double, double), which already have an
// exact overload. Pairs containing an integral type land here too.
template <class T, class U>
using __cumetal_math_if_promote2 = ::std::enable_if_t<
    ::std::is_arithmetic<T>::value && ::std::is_arithmetic<U>::value &&
    !(::std::is_same<T, float>::value && ::std::is_same<U, float>::value) &&
    !(::std::is_same<T, double>::value && ::std::is_same<U, double>::value)>;

#define CUMETAL_DEVICE_MATH_PROMOTE1(name)                                     \
    template <class T, class = __cumetal_math_if_integral<T>>                  \
    static __device__ __forceinline__ double name(T x) {                       \
        return name(static_cast<double>(x));                                   \
    }

#define CUMETAL_DEVICE_MATH_F1(name)                                           \
    static __device__ __forceinline__ float name(float x) { return name##f(x); } \
    CUMETAL_DEVICE_MATH_PROMOTE1(name)

#define CUMETAL_DEVICE_MATH_F2(name)                                           \
    static __device__ __forceinline__ float name(float x, float y) {           \
        return name##f(x, y);                                                  \
    }                                                                          \
    template <class T, class U, class = __cumetal_math_if_promote2<T, U>>      \
    static __device__ __forceinline__ double name(T x, U y) {                  \
        return name(static_cast<double>(x), static_cast<double>(y));           \
    }

CUMETAL_DEVICE_MATH_F1(acos)
CUMETAL_DEVICE_MATH_F1(acosh)
CUMETAL_DEVICE_MATH_F1(asin)
CUMETAL_DEVICE_MATH_F1(asinh)
CUMETAL_DEVICE_MATH_F1(atan)
CUMETAL_DEVICE_MATH_F1(atanh)
CUMETAL_DEVICE_MATH_F1(cbrt)
CUMETAL_DEVICE_MATH_F1(ceil)
CUMETAL_DEVICE_MATH_F1(cos)
CUMETAL_DEVICE_MATH_F1(cosh)
CUMETAL_DEVICE_MATH_F1(erf)
CUMETAL_DEVICE_MATH_F1(erfc)
CUMETAL_DEVICE_MATH_F1(exp)
CUMETAL_DEVICE_MATH_F1(exp10)
CUMETAL_DEVICE_MATH_F1(exp2)
CUMETAL_DEVICE_MATH_F1(expm1)
CUMETAL_DEVICE_MATH_F1(floor)
CUMETAL_DEVICE_MATH_F1(lgamma)
CUMETAL_DEVICE_MATH_F1(log)
CUMETAL_DEVICE_MATH_F1(log10)
CUMETAL_DEVICE_MATH_F1(log1p)
CUMETAL_DEVICE_MATH_F1(log2)
CUMETAL_DEVICE_MATH_F1(logb)
CUMETAL_DEVICE_MATH_F1(nearbyint)
CUMETAL_DEVICE_MATH_F1(rint)
CUMETAL_DEVICE_MATH_F1(round)
CUMETAL_DEVICE_MATH_F1(sin)
CUMETAL_DEVICE_MATH_F1(sinh)
CUMETAL_DEVICE_MATH_F1(tan)
CUMETAL_DEVICE_MATH_F1(tanh)
CUMETAL_DEVICE_MATH_F1(tgamma)
CUMETAL_DEVICE_MATH_F1(trunc)

CUMETAL_DEVICE_MATH_F2(atan2)
CUMETAL_DEVICE_MATH_F2(copysign)
CUMETAL_DEVICE_MATH_F2(fdim)
CUMETAL_DEVICE_MATH_F2(fmax)
CUMETAL_DEVICE_MATH_F2(fmin)
CUMETAL_DEVICE_MATH_F2(fmod)
CUMETAL_DEVICE_MATH_F2(hypot)
CUMETAL_DEVICE_MATH_F2(nextafter)
CUMETAL_DEVICE_MATH_F2(pow)
CUMETAL_DEVICE_MATH_F2(remainder)

CUMETAL_DEVICE_MATH_PROMOTE1(fabs)
CUMETAL_DEVICE_MATH_PROMOTE1(sqrt)

#undef CUMETAL_DEVICE_MATH_F1
#undef CUMETAL_DEVICE_MATH_F2
#undef CUMETAL_DEVICE_MATH_PROMOTE1

// Clang declares abs(int), labs(long) and llabs(long long); CuMetal adds the
// two floating-point overloads above. `abs` on a long is then ambiguous between
// the int and the floating overloads rather than picking labs.
static __device__ __forceinline__ long abs(long x) { return labs(x); }
static __device__ __forceinline__ long long abs(long long x) { return llabs(x); }

static __device__ __forceinline__ float ldexp(float x, int e) { return ldexpf(x, e); }
// Integral mantissas follow the C++ math promotion to double.
template <class T, class = __cumetal_math_if_integral<T>>
static __device__ __forceinline__ double ldexp(T x, int e) { return ldexp(static_cast<double>(x), e); }
template <class T, class = __cumetal_math_if_integral<T>>
static __device__ __forceinline__ double scalbn(T x, int e) { return scalbn(static_cast<double>(x), e); }
template <class T, class = __cumetal_math_if_integral<T>>
static __device__ __forceinline__ double scalbln(T x, long e) { return scalbln(static_cast<double>(x), e); }
static __device__ __forceinline__ float scalbn(float x, int e) { return scalbnf(x, e); }
static __device__ __forceinline__ float scalbln(float x, long e) { return scalblnf(x, e); }
static __device__ __forceinline__ float frexp(float x, int* e) { return frexpf(x, e); }
static __device__ __forceinline__ float modf(float x, float* i) { return modff(x, i); }
static __device__ __forceinline__ float remquo(float x, float y, int* q) { return remquof(x, y, q); }
static __device__ __forceinline__ int ilogb(float x) { return ilogbf(x); }
static __device__ __forceinline__ long lrint(float x) { return lrintf(x); }
static __device__ __forceinline__ long lround(float x) { return lroundf(x); }
static __device__ __forceinline__ long long llrint(float x) { return llrintf(x); }
static __device__ __forceinline__ long long llround(float x) { return llroundf(x); }

// Re-export into `std`. These name the entities libc++ already nominated plus
// the __device__ overloads above; CUDA treats a __host__ and a __device__
// declaration of one signature as distinct functions, so both survive and
// ordinary host compilation is unaffected.
namespace std {
using ::abs;
using ::acos;
using ::acosh;
using ::asin;
using ::asinh;
using ::atan;
using ::atan2;
using ::atanh;
using ::cbrt;
using ::ceil;
using ::copysign;
using ::cos;
using ::cosh;
using ::erf;
using ::erfc;
using ::exp;
using ::exp2;
using ::expm1;
using ::fabs;
using ::fdim;
using ::floor;
using ::fma;
using ::fmax;
using ::fmin;
using ::fmod;
using ::frexp;
using ::hypot;
using ::ilogb;
using ::ldexp;
using ::lgamma;
using ::llrint;
using ::llround;
using ::log;
using ::log10;
using ::log1p;
using ::log2;
using ::logb;
using ::lrint;
using ::lround;
using ::modf;
using ::nearbyint;
using ::nextafter;
using ::pow;
using ::remainder;
using ::remquo;
using ::rint;
using ::round;
using ::scalbln;
using ::scalbn;
using ::sin;
using ::sinh;
using ::sqrt;
using ::tan;
using ::tanh;
using ::tgamma;
using ::trunc;
}  // namespace std

template <typename T>
static __device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}
template <typename T>
static __device__ __forceinline__ T __ldca(const T* ptr) {
    return *ptr;
}
template <typename T>
static __device__ __forceinline__ T __ldcg(const T* ptr) {
    return *ptr;
}
template <typename T>
static __device__ __forceinline__ T __ldlu(const T* ptr) {
    return *ptr;
}
template <typename T>
static __device__ __forceinline__ T __ldcv(const T* ptr) {
    return *ptr;
}
template <typename T>
static __device__ __forceinline__ void __stwb(T* ptr, T value) {
    *ptr = value;
}
template <typename T>
static __device__ __forceinline__ void __stcg(T* ptr, T value) {
    *ptr = value;
}
template <typename T>
static __device__ __forceinline__ void __stcs(T* ptr, T value) {
    *ptr = value;
}
template <typename T>
static __device__ __forceinline__ void __stwt(T* ptr, T value) {
    *ptr = value;
}

static __device__ __forceinline__ unsigned int __cvta_generic_to_shared(const void* generic_ptr) {
    unsigned int shared_ptr;
    asm("cvta.to.shared.u32 %0, %1;" : "=r"(shared_ptr) : "l"(generic_ptr));
    return shared_ptr;
}
static __device__ __forceinline__ size_t __cvta_generic_to_global(const void* generic_ptr) {
    size_t global_ptr;
    asm("cvta.to.global.u64 %0, %1;" : "=l"(global_ptr) : "l"(generic_ptr));
    return global_ptr;
}
static __device__ __forceinline__ void* __cvta_global_to_generic(size_t global_ptr) {
    void* generic_ptr;
    asm("cvta.global.u64 %0, %1;" : "=l"(generic_ptr) : "l"(global_ptr));
    return generic_ptr;
}
static __device__ __forceinline__ void* __cvta_shared_to_generic(size_t shared_ptr) {
    void* generic_ptr;
    asm("cvta.shared.u64 %0, %1;" : "=l"(generic_ptr) : "l"(shared_ptr));
    return generic_ptr;
}

// __ldg: load via read-only (texture) cache. On UMA Apple Silicon there is no
// dedicated read-only cache, so this is a plain load — identical semantics,
// no performance difference (spec §8).
template <typename T>
static __device__ __forceinline__ T __ldg(const T* ptr) {
    return *ptr;
}

// ── Atomic operations ────────────────────────────────────────────────────────

static __device__ __forceinline__ float atomicAdd(float* ptr, float val) {
    // Clang lowers its generic NVVM floating atomic to a system-scope CAS loop
    // for this standalone CUDA overlay. That is correct but catastrophic for
    // force accumulation: a native CUDA float atomic is directly representable
    // in PTX and AIR. Spell it explicitly so the PTX-to-AIR path can select
    // Metal's native atomic_float add instead of executing the retry loop.
    float old;
    asm volatile("atom.global.add.f32 %0, [%1], %2;"
                 : "=f"(old) : "l"(ptr), "f"(val) : "memory");
    return old;
}
static __device__ __forceinline__ int atomicAdd(int* ptr, int val) {
    return __iAtomicAdd(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicAdd(unsigned int* ptr, unsigned int val) {
    return __uAtomicAdd(ptr, val);
}
static __device__ __forceinline__ unsigned long long atomicAdd(unsigned long long* ptr,
                                                                unsigned long long val) {
    return __ullAtomicAdd(ptr, val);
}
// double atomicAdd via CAS loop (CUDA Volta+ semantics; Apple Silicon UMA has no native FP64 atomic).
static __device__ __forceinline__ double atomicAdd(double* addr, double val) {
    unsigned long long* base = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long assumed;
    unsigned long long old = *base;
    do {
        assumed = old;
        double cur;
        __builtin_memcpy(&cur, &assumed, 8);
        double updated = cur + val;
        unsigned long long updated_bits;
        __builtin_memcpy(&updated_bits, &updated, 8);
        old = __ullAtomicCAS(base, assumed, updated_bits);
    } while (old != assumed);
    double result;
    __builtin_memcpy(&result, &old, 8);
    return result;
}

static __device__ __forceinline__ int atomicSub(int* ptr, int val) {
    return __iAtomicAdd(ptr, -val);
}
static __device__ __forceinline__ unsigned int atomicSub(unsigned int* ptr, unsigned int val) {
    return __uAtomicAdd(ptr, static_cast<unsigned int>(-static_cast<int>(val)));
}

static __device__ __forceinline__ int atomicExch(int* ptr, int val) {
    return __iAtomicExch(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicExch(unsigned int* ptr, unsigned int val) {
    return __uAtomicExch(ptr, val);
}
static __device__ __forceinline__ float atomicExch(float* ptr, float val) {
    return __fAtomicExch(ptr, val);
}

static __device__ __forceinline__ int atomicMin(int* ptr, int val) {
    return __iAtomicMin(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicMin(unsigned int* ptr, unsigned int val) {
    return __uAtomicMin(ptr, val);
}

static __device__ __forceinline__ int atomicMax(int* ptr, int val) {
    return __iAtomicMax(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicMax(unsigned int* ptr, unsigned int val) {
    return __uAtomicMax(ptr, val);
}

static __device__ __forceinline__ unsigned int atomicCAS(unsigned int* ptr,
                                                          unsigned int cmp,
                                                          unsigned int val) {
    return __uAtomicCAS(ptr, cmp, val);
}
static __device__ __forceinline__ int atomicCAS(int* ptr, int cmp, int val) {
    return __iAtomicCAS(ptr, cmp, val);
}
static __device__ __forceinline__ unsigned long long atomicCAS(unsigned long long* ptr,
                                                                unsigned long long cmp,
                                                                unsigned long long val) {
    return __ullAtomicCAS(ptr, cmp, val);
}

static __device__ __forceinline__ int atomicAnd(int* ptr, int val) {
    return __iAtomicAnd(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicAnd(unsigned int* ptr, unsigned int val) {
    return __uAtomicAnd(ptr, val);
}

static __device__ __forceinline__ int atomicOr(int* ptr, int val) {
    return __iAtomicOr(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicOr(unsigned int* ptr, unsigned int val) {
    return __uAtomicOr(ptr, val);
}

static __device__ __forceinline__ int atomicXor(int* ptr, int val) {
    return __iAtomicXor(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicXor(unsigned int* ptr, unsigned int val) {
    return __uAtomicXor(ptr, val);
}

// The rest of CUDA's 64-bit atomic surface. These were missing outright, so a
// program that used them failed to compile rather than failing to lower -- and
// they are ordinary CUDA, not an exotic corner. Metal still has no atomic this
// wide; each one arrives at the PTX lowering as an atom.*.b64/u64 and is
// serialized behind the address-hashed lock bank.
static __device__ __forceinline__ unsigned long long atomicExch(unsigned long long* ptr,
                                                                 unsigned long long val) {
    return __ullAtomicExch(ptr, val);
}
static __device__ __forceinline__ unsigned long long atomicMin(unsigned long long* ptr,
                                                                unsigned long long val) {
    return __ullAtomicMin(ptr, val);
}
static __device__ __forceinline__ unsigned long long atomicMax(unsigned long long* ptr,
                                                                unsigned long long val) {
    return __ullAtomicMax(ptr, val);
}
static __device__ __forceinline__ unsigned long long atomicAnd(unsigned long long* ptr,
                                                                unsigned long long val) {
    return __ullAtomicAnd(ptr, val);
}
static __device__ __forceinline__ unsigned long long atomicOr(unsigned long long* ptr,
                                                               unsigned long long val) {
    return __ullAtomicOr(ptr, val);
}
static __device__ __forceinline__ unsigned long long atomicXor(unsigned long long* ptr,
                                                                unsigned long long val) {
    return __ullAtomicXor(ptr, val);
}
static __device__ __forceinline__ long long atomicAnd(long long* ptr, long long val) {
    return __llAtomicAnd(ptr, val);
}
static __device__ __forceinline__ long long atomicOr(long long* ptr, long long val) {
    return __llAtomicOr(ptr, val);
}
static __device__ __forceinline__ long long atomicXor(long long* ptr, long long val) {
    return __llAtomicXor(ptr, val);
}
// Clang exposes no signed 64-bit min/max builtin, so these take the CAS loop --
// the same construction CUDA itself uses below sm_35, and the same one clang
// gives atomicAdd(double*).
static __device__ __forceinline__ long long atomicMin(long long* ptr, long long val) {
    unsigned long long* base = reinterpret_cast<unsigned long long*>(ptr);
    unsigned long long old = *base;
    unsigned long long assumed;
    do {
        assumed = old;
        const long long cur = static_cast<long long>(assumed);
        if (cur <= val) break;
        old = __ullAtomicCAS(base, assumed, static_cast<unsigned long long>(val));
    } while (old != assumed);
    return static_cast<long long>(old);
}
static __device__ __forceinline__ long long atomicMax(long long* ptr, long long val) {
    unsigned long long* base = reinterpret_cast<unsigned long long*>(ptr);
    unsigned long long old = *base;
    unsigned long long assumed;
    do {
        assumed = old;
        const long long cur = static_cast<long long>(assumed);
        if (cur >= val) break;
        old = __ullAtomicCAS(base, assumed, static_cast<unsigned long long>(val));
    } while (old != assumed);
    return static_cast<long long>(old);
}

// atomicInc/atomicDec are the wrapping counters CUDA exposes only for unsigned.
// There is no single Metal instruction for them, so build them on a CAS loop --
// same construction the double-precision atomicAdd above uses.
static __device__ __forceinline__ unsigned int atomicInc(unsigned int* ptr, unsigned int val) {
    unsigned int old = *ptr;
    unsigned int assumed;
    do {
        assumed = old;
        unsigned int next = (assumed >= val) ? 0u : (assumed + 1u);
        old = __uAtomicCAS(ptr, assumed, next);
    } while (assumed != old);
    return old;
}

static __device__ __forceinline__ unsigned int atomicDec(unsigned int* ptr, unsigned int val) {
    unsigned int old = *ptr;
    unsigned int assumed;
    do {
        assumed = old;
        unsigned int next = (assumed == 0u || assumed > val) ? val : (assumed - 1u);
        old = __uAtomicCAS(ptr, assumed, next);
    } while (assumed != old);
    return old;
}

// Block-scope variants. Metal atomics are device scope, which is strictly
// stronger than CUDA's thread-block scope, so each forwards to the
// device-scope overload of the same name and argument types.
#define CUMETAL_BLOCK_SCOPE_ATOMIC(name)                                       \
    template <typename T, typename... U>                                       \
    static __device__ __forceinline__ auto name##_block(T* ptr, U... vals)     \
        -> decltype(name(ptr, vals...)) {                                      \
        return name(ptr, vals...);                                             \
    }
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicAdd)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicSub)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicExch)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicMin)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicMax)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicInc)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicDec)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicCAS)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicAnd)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicOr)
CUMETAL_BLOCK_SCOPE_ATOMIC(atomicXor)
#undef CUMETAL_BLOCK_SCOPE_ATOMIC

// System-scope variants use Clang's documented CUDA NVVM wrappers. On Apple
// Silicon, managed allocations are shared UMA buffers, so these reach the same
// bytes as host atomics. Keep the `_system` spelling distinct: collapsing it to
// ordinary device-scope helpers would compile but would not express host/device
// atomic visibility in the generated PTX.
static __device__ __forceinline__ int atomicAdd_system(int* ptr, int val) {
    return __iAtomicAdd_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicAdd_system(unsigned int* ptr,
                                                                 unsigned int val) {
    return __uAtomicAdd_system(ptr, val);
}
static __device__ __forceinline__ int atomicExch_system(int* ptr, int val) {
    return __iAtomicExch_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicExch_system(unsigned int* ptr,
                                                                  unsigned int val) {
    return __uAtomicExch_system(ptr, val);
}
static __device__ __forceinline__ int atomicMin_system(int* ptr, int val) {
    return __iAtomicMin_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicMin_system(unsigned int* ptr,
                                                                 unsigned int val) {
    // Older Clang maps unsigned scoped min/max to signed NVVM intrinsics
    // (llvm-project#200735). Keep the unsigned comparison in source instead.
    unsigned int old = __uAtomicCAS_system(ptr, 0u, 0u);
    unsigned int assumed;
    do {
        assumed = old;
        old = __uAtomicCAS_system(ptr, assumed, assumed < val ? assumed : val);
    } while (old != assumed);
    return old;
}
static __device__ __forceinline__ int atomicMax_system(int* ptr, int val) {
    return __iAtomicMax_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicMax_system(unsigned int* ptr,
                                                                 unsigned int val) {
    unsigned int old = __uAtomicCAS_system(ptr, 0u, 0u);
    unsigned int assumed;
    do {
        assumed = old;
        old = __uAtomicCAS_system(ptr, assumed, assumed > val ? assumed : val);
    } while (old != assumed);
    return old;
}
static __device__ __forceinline__ int atomicCAS_system(int* ptr, int cmp, int val) {
    return __iAtomicCAS_system(ptr, cmp, val);
}
static __device__ __forceinline__ unsigned int atomicCAS_system(unsigned int* ptr,
                                                                 unsigned int cmp,
                                                                 unsigned int val) {
    return __uAtomicCAS_system(ptr, cmp, val);
}
static __device__ __forceinline__ int atomicAnd_system(int* ptr, int val) {
    return __iAtomicAnd_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicAnd_system(unsigned int* ptr,
                                                                 unsigned int val) {
    return __uAtomicAnd_system(ptr, val);
}
static __device__ __forceinline__ int atomicOr_system(int* ptr, int val) {
    return __iAtomicOr_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicOr_system(unsigned int* ptr,
                                                                unsigned int val) {
    return __uAtomicOr_system(ptr, val);
}
static __device__ __forceinline__ int atomicXor_system(int* ptr, int val) {
    return __iAtomicXor_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicXor_system(unsigned int* ptr,
                                                                 unsigned int val) {
    return __uAtomicXor_system(ptr, val);
}
static __device__ __forceinline__ unsigned int atomicInc_system(unsigned int* ptr,
                                                                 unsigned int val) {
    unsigned int old = *ptr;
    unsigned int assumed;
    do {
        assumed = old;
        const unsigned int next = (assumed >= val) ? 0u : (assumed + 1u);
        old = __uAtomicCAS_system(ptr, assumed, next);
    } while (assumed != old);
    return old;
}
static __device__ __forceinline__ unsigned int atomicDec_system(unsigned int* ptr,
                                                                 unsigned int val) {
    unsigned int old = *ptr;
    unsigned int assumed;
    do {
        assumed = old;
        const unsigned int next = (assumed == 0u || assumed > val) ? val : (assumed - 1u);
        old = __uAtomicCAS_system(ptr, assumed, next);
    } while (assumed != old);
    return old;
}

// ── Synchronization, memory fences, bit ops, FMA ────────────────────────────
// Sync shuffle/vote/reduce wrappers live in clang's __clang_cuda_intrinsics.h.
// When building with -nocudainc we don't include that header, so provide them.
#ifndef __CLANG_CUDA_INTRINSICS_H__

static __device__ __forceinline__ void __syncwarp(unsigned int mask = 0xffffffffu) {
    __nvvm_bar_warp_sync(mask);
}

static __device__ __forceinline__ int __cumetal_shfl_clamp(int width, int lane_mask) {
    return ((32 - width) << 8) | lane_mask;
}

static __device__ __forceinline__ int __cumetal_shfl_sync_idx_i32(unsigned int mask, int val, int srcLane, int clamp) {
    int out;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, %4;"
                 : "=r"(out)
                 : "r"(val), "r"(srcLane), "r"(clamp), "r"(mask));
    return out;
}

static __device__ __forceinline__ int __cumetal_shfl_sync_down_i32(unsigned int mask, int val, unsigned int delta, int clamp) {
    int out;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;"
                 : "=r"(out)
                 : "r"(val), "r"(delta), "r"(clamp), "r"(mask));
    return out;
}

// __shfl_xor_sync is a real butterfly, not an indexed shuffle of lane^mask:
// PTX shfl.bfly lets a lane read an earlier width-segment and keeps its own
// value only when the partner lies past the end of its segment. An indexed
// shuffle wraps the partner back into the caller's segment instead.
static __device__ __forceinline__ int __cumetal_shfl_sync_bfly_i32(unsigned int mask, int val, int laneMask, int clamp) {
    int out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, %4;"
                 : "=r"(out)
                 : "r"(val), "r"(laneMask), "r"(clamp), "r"(mask));
    return out;
}

static __device__ __forceinline__ int __cumetal_shfl_sync_up_i32(unsigned int mask, int val, unsigned int delta, int clamp) {
    int out;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, %3, %4;"
                 : "=r"(out)
                 : "r"(val), "r"(delta), "r"(clamp), "r"(mask));
    return out;
}

static __device__ __forceinline__ float __cumetal_shfl_i32_bits_to_f32(int bits) {
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

static __device__ __forceinline__ int __cumetal_shfl_f32_bits_to_i32(float val) {
    int bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    return bits;
}

static __device__ __forceinline__ int __cumetal_shfl_u32_bits_to_i32(unsigned int val) {
    int bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    return bits;
}

static __device__ __forceinline__ unsigned int __cumetal_shfl_i32_bits_to_u32(int bits) {
    unsigned int out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

// Warp shuffle intrinsics (spec §5.3).
// On Apple Silicon the full warp participates; partial masks are conservative no-ops.
static __device__ __forceinline__ int __shfl_sync(unsigned int mask, int val, int srcLane, int width = 32) {
    return __cumetal_shfl_sync_idx_i32(mask, val, srcLane, __cumetal_shfl_clamp(width, 0x1f));
}
static __device__ __forceinline__ float __shfl_sync(unsigned int mask, float val, int srcLane, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_idx_i32(mask, __cumetal_shfl_f32_bits_to_i32(val), srcLane,
                                                     __cumetal_shfl_clamp(width, 0x1f));
    return __cumetal_shfl_i32_bits_to_f32(out_bits);
}
static __device__ __forceinline__ unsigned int __shfl_sync(unsigned int mask, unsigned int val, int srcLane, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_idx_i32(mask, __cumetal_shfl_u32_bits_to_i32(val), srcLane,
                                                     __cumetal_shfl_clamp(width, 0x1f));
    return __cumetal_shfl_i32_bits_to_u32(out_bits);
}
static __device__ __forceinline__ unsigned long long __shfl_sync(
    unsigned int mask, unsigned long long val, int srcLane, int width = 32) {
    const unsigned int lo = static_cast<unsigned int>(val);
    const unsigned int hi = static_cast<unsigned int>(val >> 32);
    return static_cast<unsigned long long>(__shfl_sync(mask, lo, srcLane, width)) |
           (static_cast<unsigned long long>(__shfl_sync(mask, hi, srcLane, width)) << 32);
}
static __device__ __forceinline__ long long __shfl_sync(
    unsigned int mask, long long val, int srcLane, int width = 32) {
    return static_cast<long long>(
        __shfl_sync(mask, static_cast<unsigned long long>(val), srcLane, width));
}
static __device__ __forceinline__ double __shfl_sync(
    unsigned int mask, double val, int srcLane, int width = 32) {
    unsigned long long bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    bits = __shfl_sync(mask, bits, srcLane, width);
    double out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}
static __device__ __forceinline__ int __shfl_down_sync(unsigned int mask, int val, unsigned int delta, int width = 32) {
    return __cumetal_shfl_sync_down_i32(mask, val, delta, __cumetal_shfl_clamp(width, 0x1f));
}
static __device__ __forceinline__ float __shfl_down_sync(unsigned int mask, float val, unsigned int delta, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_down_i32(mask, __cumetal_shfl_f32_bits_to_i32(val), delta,
                                                      __cumetal_shfl_clamp(width, 0x1f));
    return __cumetal_shfl_i32_bits_to_f32(out_bits);
}
static __device__ __forceinline__ unsigned int __shfl_down_sync(unsigned int mask, unsigned int val, unsigned int delta, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_down_i32(mask, __cumetal_shfl_u32_bits_to_i32(val), delta,
                                                      __cumetal_shfl_clamp(width, 0x1f));
    return __cumetal_shfl_i32_bits_to_u32(out_bits);
}
static __device__ __forceinline__ unsigned long long __shfl_down_sync(
    unsigned int mask, unsigned long long val, unsigned int delta, int width = 32) {
    const unsigned int lo = static_cast<unsigned int>(val);
    const unsigned int hi = static_cast<unsigned int>(val >> 32);
    return static_cast<unsigned long long>(__shfl_down_sync(mask, lo, delta, width)) |
           (static_cast<unsigned long long>(__shfl_down_sync(mask, hi, delta, width)) << 32);
}
static __device__ __forceinline__ long long __shfl_down_sync(
    unsigned int mask, long long val, unsigned int delta, int width = 32) {
    return static_cast<long long>(
        __shfl_down_sync(mask, static_cast<unsigned long long>(val), delta, width));
}
static __device__ __forceinline__ double __shfl_down_sync(
    unsigned int mask, double val, unsigned int delta, int width = 32) {
    unsigned long long bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    bits = __shfl_down_sync(mask, bits, delta, width);
    double out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}
static __device__ __forceinline__ int __shfl_up_sync(unsigned int mask, int val, unsigned int delta, int width = 32) {
    return __cumetal_shfl_sync_up_i32(mask, val, delta, __cumetal_shfl_clamp(width, 0));
}
static __device__ __forceinline__ float __shfl_up_sync(unsigned int mask, float val, unsigned int delta, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_up_i32(mask, __cumetal_shfl_f32_bits_to_i32(val), delta,
                                                    __cumetal_shfl_clamp(width, 0));
    return __cumetal_shfl_i32_bits_to_f32(out_bits);
}
static __device__ __forceinline__ unsigned int __shfl_up_sync(unsigned int mask, unsigned int val, unsigned int delta, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_up_i32(mask, __cumetal_shfl_u32_bits_to_i32(val), delta,
                                                    __cumetal_shfl_clamp(width, 0));
    return __cumetal_shfl_i32_bits_to_u32(out_bits);
}
static __device__ __forceinline__ unsigned long long __shfl_up_sync(
    unsigned int mask, unsigned long long val, unsigned int delta, int width = 32) {
    const unsigned int lo = static_cast<unsigned int>(val);
    const unsigned int hi = static_cast<unsigned int>(val >> 32);
    return static_cast<unsigned long long>(__shfl_up_sync(mask, lo, delta, width)) |
           (static_cast<unsigned long long>(__shfl_up_sync(mask, hi, delta, width)) << 32);
}
static __device__ __forceinline__ long long __shfl_up_sync(
    unsigned int mask, long long val, unsigned int delta, int width = 32) {
    return static_cast<long long>(
        __shfl_up_sync(mask, static_cast<unsigned long long>(val), delta, width));
}
static __device__ __forceinline__ double __shfl_up_sync(
    unsigned int mask, double val, unsigned int delta, int width = 32) {
    unsigned long long bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    bits = __shfl_up_sync(mask, bits, delta, width);
    double out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}
static __device__ __forceinline__ int __shfl_xor_sync(unsigned int mask, int val, int laneMask, int width = 32) {
    return __cumetal_shfl_sync_bfly_i32(mask, val, laneMask, __cumetal_shfl_clamp(width, 0x1f));
}
static __device__ __forceinline__ float __shfl_xor_sync(unsigned int mask, float val, int laneMask, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_bfly_i32(mask, __cumetal_shfl_f32_bits_to_i32(val), laneMask,
                                                      __cumetal_shfl_clamp(width, 0x1f));
    return __cumetal_shfl_i32_bits_to_f32(out_bits);
}
static __device__ __forceinline__ unsigned int __shfl_xor_sync(unsigned int mask, unsigned int val, int laneMask, int width = 32) {
    const int out_bits = __cumetal_shfl_sync_bfly_i32(mask, __cumetal_shfl_u32_bits_to_i32(val), laneMask,
                                                      __cumetal_shfl_clamp(width, 0x1f));
    return __cumetal_shfl_i32_bits_to_u32(out_bits);
}
static __device__ __forceinline__ unsigned long long __shfl_xor_sync(
    unsigned int mask, unsigned long long val, int laneMask, int width = 32) {
    const unsigned int lo = static_cast<unsigned int>(val);
    const unsigned int hi = static_cast<unsigned int>(val >> 32);
    return static_cast<unsigned long long>(__shfl_xor_sync(mask, lo, laneMask, width)) |
           (static_cast<unsigned long long>(__shfl_xor_sync(mask, hi, laneMask, width)) << 32);
}
static __device__ __forceinline__ long long __shfl_xor_sync(
    unsigned int mask, long long val, int laneMask, int width = 32) {
    return static_cast<long long>(
        __shfl_xor_sync(mask, static_cast<unsigned long long>(val), laneMask, width));
}
static __device__ __forceinline__ double __shfl_xor_sync(
    unsigned int mask, double val, int laneMask, int width = 32) {
    unsigned long long bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    bits = __shfl_xor_sync(mask, bits, laneMask, width);
    double out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

// `long` overloads. CUDA's headers declare the shuffle family for long as well
// as long long, and on LP64 -- every Apple target -- those are distinct types of
// the same width. Without these, a shuffle of a `long` is ambiguous between the
// int and the long long overloads rather than narrowing or widening; AMReX's
// warpReduce over a `long` counter hits exactly that.
static __device__ __forceinline__ long __shfl_sync(unsigned int mask, long val, int srcLane, int width = 32) {
    return static_cast<long>(__shfl_sync(mask, static_cast<long long>(val), srcLane, width));
}
static __device__ __forceinline__ unsigned long __shfl_sync(unsigned int mask, unsigned long val, int srcLane, int width = 32) {
    return static_cast<unsigned long>(
        __shfl_sync(mask, static_cast<unsigned long long>(val), srcLane, width));
}
static __device__ __forceinline__ long __shfl_down_sync(unsigned int mask, long val, unsigned int delta, int width = 32) {
    return static_cast<long>(__shfl_down_sync(mask, static_cast<long long>(val), delta, width));
}
static __device__ __forceinline__ unsigned long __shfl_down_sync(unsigned int mask, unsigned long val, unsigned int delta, int width = 32) {
    return static_cast<unsigned long>(
        __shfl_down_sync(mask, static_cast<unsigned long long>(val), delta, width));
}
static __device__ __forceinline__ long __shfl_up_sync(unsigned int mask, long val, unsigned int delta, int width = 32) {
    return static_cast<long>(__shfl_up_sync(mask, static_cast<long long>(val), delta, width));
}
static __device__ __forceinline__ unsigned long __shfl_up_sync(unsigned int mask, unsigned long val, unsigned int delta, int width = 32) {
    return static_cast<unsigned long>(
        __shfl_up_sync(mask, static_cast<unsigned long long>(val), delta, width));
}
static __device__ __forceinline__ long __shfl_xor_sync(unsigned int mask, long val, int laneMask, int width = 32) {
    return static_cast<long>(__shfl_xor_sync(mask, static_cast<long long>(val), laneMask, width));
}
static __device__ __forceinline__ unsigned long __shfl_xor_sync(unsigned int mask, unsigned long val, int laneMask, int width = 32) {
    return static_cast<unsigned long>(
        __shfl_xor_sync(mask, static_cast<unsigned long long>(val), laneMask, width));
}

// Warp vote intrinsics (spec §5.3).
static __device__ __forceinline__ int __any_sync(unsigned int mask, int predicate) {
    return __nvvm_vote_any_sync(mask, predicate);
}
static __device__ __forceinline__ int __all_sync(unsigned int mask, int predicate) {
    return __nvvm_vote_all_sync(mask, predicate);
}
static __device__ __forceinline__ unsigned int __ballot_sync(unsigned int mask, int predicate) {
    return __nvvm_vote_ballot_sync(mask, predicate);
}

static __device__ __forceinline__ unsigned int __activemask(void) {
    unsigned int active;
    asm("mov.u32 %0, %%activemask;" : "=r"(active));
    return active;
}

// Lane mask special registers: bitmasks of lanes with index R relative to current lane.
static __device__ __forceinline__ unsigned int __lanemask_eq(void) {
    unsigned int laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    return 1u << laneid;
}
static __device__ __forceinline__ unsigned int __lanemask_lt(void) {
    unsigned int laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    return (1u << laneid) - 1u;
}
static __device__ __forceinline__ unsigned int __lanemask_le(void) {
    unsigned int laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    return (2u << laneid) - 1u;
}
static __device__ __forceinline__ unsigned int __lanemask_gt(void) {
    return ~__lanemask_le();
}
static __device__ __forceinline__ unsigned int __lanemask_ge(void) {
    return ~__lanemask_lt();
}

// Warp-wide reduction intrinsics (Ampere+, __reduce_*_sync).
// Implement via warp shuffles for broad clang/PTX compatibility.
static __device__ __forceinline__ unsigned int __reduce_add_sync(unsigned int mask, unsigned int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset);
    }
    return val;
}
static __device__ __forceinline__ int __reduce_add_sync(unsigned int mask, int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset);
    }
    return val;
}
static __device__ __forceinline__ unsigned int __reduce_and_sync(unsigned int mask, unsigned int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val &= __shfl_xor_sync(mask, val, offset);
    }
    return val;
}
static __device__ __forceinline__ unsigned int __reduce_or_sync(unsigned int mask, unsigned int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val |= __shfl_xor_sync(mask, val, offset);
    }
    return val;
}
static __device__ __forceinline__ unsigned int __reduce_xor_sync(unsigned int mask, unsigned int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val ^= __shfl_xor_sync(mask, val, offset);
    }
    return val;
}
static __device__ __forceinline__ unsigned int __reduce_min_sync(unsigned int mask, unsigned int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned int other = __shfl_xor_sync(mask, val, offset);
        val = other < val ? other : val;
    }
    return val;
}
static __device__ __forceinline__ int __reduce_min_sync(unsigned int mask, int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int other = __shfl_xor_sync(mask, val, offset);
        val = other < val ? other : val;
    }
    return val;
}
static __device__ __forceinline__ unsigned int __reduce_max_sync(unsigned int mask, unsigned int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned int other = __shfl_xor_sync(mask, val, offset);
        val = other > val ? other : val;
    }
    return val;
}
static __device__ __forceinline__ int __reduce_max_sync(unsigned int mask, int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int other = __shfl_xor_sync(mask, val, offset);
        val = other > val ? other : val;
    }
    return val;
}

#endif  // !__CLANG_CUDA_INTRINSICS_H__

// Only define when clang's __clang_cuda_device_functions.h hasn't already
// provided these (it uses the guard __CLANG_CUDA_DEVICE_FUNCTIONS_H__).
#ifndef __CLANG_CUDA_DEVICE_FUNCTIONS_H__

static __device__ __forceinline__ void __threadfence(void) { __nvvm_membar_gl(); }
static __device__ __forceinline__ void __threadfence_block(void) { __nvvm_membar_cta(); }
static __device__ __forceinline__ void __threadfence_system(void) { __nvvm_membar_sys(); }

// Bit manipulation intrinsics
static __device__ __forceinline__ int __popc(unsigned int x) {
    return __builtin_popcount(x);
}
static __device__ __forceinline__ int __popcll(unsigned long long x) {
    return __builtin_popcountll(x);
}
static __device__ __forceinline__ int __clz(int x) {
    return x == 0 ? 32 : __builtin_clz(static_cast<unsigned int>(x));
}
static __device__ __forceinline__ int __clzll(long long x) {
    return x == 0 ? 64 : __builtin_clzll(static_cast<unsigned long long>(x));
}
static __device__ __forceinline__ unsigned int __brev(unsigned int x) {
    return __builtin_bitreverse32(x);
}
static __device__ __forceinline__ unsigned long long __brevll(unsigned long long x) {
    return __builtin_bitreverse64(x);
}
static __device__ __forceinline__ int __ffs(int x) { return __builtin_ffs(x); }

static __device__ __forceinline__ int __ffsll(long long x) { return __builtin_ffsll(x); }

// FMA helpers
static __device__ __forceinline__ float __fmaf_rn(float x, float y, float z) {
    return __builtin_fmaf(x, y, z);
}
static __device__ __forceinline__ double __fma_rn(double x, double y, double z) {
    return __builtin_fma(x, y, z);
}

// Type-punning intrinsics (reinterpret bit pattern, no conversion).
static __device__ __forceinline__ float __int_as_float(int x) {
    float r; __builtin_memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ int __float_as_int(float x) {
    int r; __builtin_memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ float __uint_as_float(unsigned int x) {
    float r; __builtin_memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ unsigned int __float_as_uint(float x) {
    unsigned int r; __builtin_memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ double __longlong_as_double(long long x) {
    double r; __builtin_memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ long long __double_as_longlong(double x) {
    long long r; __builtin_memcpy(&r, &x, sizeof(r)); return r;
}

// Integer device intrinsics.
static __device__ __forceinline__ int __mulhi(int a, int b) {
    return static_cast<int>(static_cast<long long>(a) * b >> 32);
}
static __device__ __forceinline__ unsigned int __umulhi(unsigned int a, unsigned int b) {
    return static_cast<unsigned int>(static_cast<unsigned long long>(a) * b >> 32);
}
static __device__ __forceinline__ int __mul24(int a, int b) {
    return (a & 0xFFFFFF) * (b & 0xFFFFFF);
}
static __device__ __forceinline__ unsigned int __umul24(unsigned int a, unsigned int b) {
    return (a & 0xFFFFFFu) * (b & 0xFFFFFFu);
}
static __device__ __forceinline__ int __sad(int a, int b, int c) {
    return __builtin_abs(a - b) + c;
}
static __device__ __forceinline__ unsigned int __usad(unsigned int a, unsigned int b, unsigned int c) {
    return (a > b ? a - b : b - a) + c;
}

// Fast (reduced-precision) math intrinsics — on Apple Silicon Metal, these map
// directly to the standard FP32 hardware operations (no separate fast-math path).
static __device__ __forceinline__ float __sinf(float x)  { return __builtin_sinf(x); }
static __device__ __forceinline__ float __cosf(float x)  { return __builtin_cosf(x); }
static __device__ __forceinline__ float __tanf(float x)  { return __builtin_tanf(x); }
static __device__ __forceinline__ float __expf(float x)  { return __builtin_expf(x); }

static __device__ __forceinline__ float __exp2f(float x) { return __builtin_exp2f(x); }
static __device__ __forceinline__ float __logf(float x)  { return __builtin_logf(x); }
static __device__ __forceinline__ float __log2f(float x) { return __builtin_log2f(x); }
static __device__ __forceinline__ float __log10f(float x){ return __builtin_log10f(x); }
static __device__ __forceinline__ float __powf(float x, float y) { return __builtin_powf(x, y); }
static __device__ __forceinline__ float __sqrtf(float x) { return __builtin_sqrtf(x); }
static __device__ __forceinline__ float __rsqrtf(float x){ return 1.0f / __builtin_sqrtf(x); }
static __device__ __forceinline__ float __fdividef(float x, float y) { return x / y; }
static __device__ __forceinline__ float __frcp_rn(float x){ return 1.0f / x; }
static __device__ __forceinline__ float __fsqrt_rn(float x){ return __builtin_sqrtf(x); }

#endif  // !__CLANG_CUDA_DEVICE_FUNCTIONS_H__

// Kept outside __CLANG_CUDA_DEVICE_FUNCTIONS_H__ (recent Clang defines that guard
// without supplying them).
// Funnel shifts: the 64-bit value hi:lo shifted, keeping one 32-bit half.
// The plain forms take the shift mod 32; the _c forms clamp it to 32.
static __device__ __forceinline__ unsigned int __funnelshift_l(unsigned int lo, unsigned int hi,
                                                               unsigned int shift) {
    const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
    return static_cast<unsigned int>((v << (shift & 31u)) >> 32);
}
static __device__ __forceinline__ unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi,
                                                                unsigned int shift) {
    const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
    return static_cast<unsigned int>((v << (shift < 32u ? shift : 32u)) >> 32);
}
static __device__ __forceinline__ unsigned int __funnelshift_r(unsigned int lo, unsigned int hi,
                                                               unsigned int shift) {
    const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
    return static_cast<unsigned int>(v >> (shift & 31u));
}
static __device__ __forceinline__ unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi,
                                                                unsigned int shift) {
    const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
    return static_cast<unsigned int>(v >> (shift < 32u ? shift : 32u));
}

// __match_all_sync: every lane in mask holds the same value. Compared
// bit-for-bit against the lowest lane's value (so -0.0 and 0.0 differ, as in
// PTX match.all.b32/b64).
template <typename T>
static __device__ __forceinline__ unsigned int __cumetal_match_all_bits(unsigned int mask, T bits,
                                                                        int* pred) {
    const T first = __shfl_sync(mask, bits, __ffs(static_cast<int>(mask)) - 1);
    const bool all = __all_sync(mask, bits == first) != 0;
    *pred = all ? 1 : 0;
    return all ? mask : 0u;
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, unsigned int value,
                                                                int* pred) {
    return __cumetal_match_all_bits(mask, value, pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, int value, int* pred) {
    return __cumetal_match_all_bits(mask, static_cast<unsigned int>(value), pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, float value,
                                                                int* pred) {
    return __cumetal_match_all_bits(mask, __builtin_bit_cast(unsigned int, value), pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask,
                                                                unsigned long long value, int* pred) {
    return __cumetal_match_all_bits(mask, value, pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, long long value,
                                                                int* pred) {
    return __cumetal_match_all_bits(mask, static_cast<unsigned long long>(value), pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, unsigned long value,
                                                                int* pred) {
    return __cumetal_match_all_bits(mask, static_cast<unsigned long long>(value), pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, long value, int* pred) {
    return __cumetal_match_all_bits(mask, static_cast<unsigned long long>(value), pred);
}
static __device__ __forceinline__ unsigned int __match_all_sync(unsigned int mask, double value,
                                                                int* pred) {
    return __cumetal_match_all_bits(mask, __builtin_bit_cast(unsigned long long, value), pred);
}

// __match_any_sync: the lanes in mask whose value equals this lane's. One
// shuffle per lane; the loop bound is uniform, so every lane takes each one.
template <typename T>
static __device__ __forceinline__ unsigned int __cumetal_match_any_bits(unsigned int mask, T bits) {
    unsigned int result = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (((mask >> lane) & 1u) == 0u) continue;
        if (__shfl_sync(mask, bits, lane) == bits) result |= 1u << lane;
    }
    return result;
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, unsigned int value) {
    return __cumetal_match_any_bits(mask, value);
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, int value) {
    return __cumetal_match_any_bits(mask, static_cast<unsigned int>(value));
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, float value) {
    return __cumetal_match_any_bits(mask, __builtin_bit_cast(unsigned int, value));
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask,
                                                                unsigned long long value) {
    return __cumetal_match_any_bits(mask, value);
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, long long value) {
    return __cumetal_match_any_bits(mask, static_cast<unsigned long long>(value));
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, unsigned long value) {
    return __cumetal_match_any_bits(mask, static_cast<unsigned long long>(value));
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, long value) {
    return __cumetal_match_any_bits(mask, static_cast<unsigned long long>(value));
}
static __device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, double value) {
    return __cumetal_match_any_bits(mask, __builtin_bit_cast(unsigned long long, value));
}

// CUDA's math headers make nan() callable from device code, but Clang's
// -nocudainc wrapper leaves libc's declaration host-only. Keep this outside
// __CLANG_CUDA_DEVICE_FUNCTIONS_H__: recent Clang defines that guard without
// supplying nan().
#if defined(__CUDA_ARCH__)
static __device__ __forceinline__ double __cumetal_nan(const char*) {
    return __builtin_nan("");
}
#define nan __cumetal_nan
#endif

// sm_70's `nanosleep.u32`: a backoff hint used inside device-side spin loops
// (AMReX's FillBoundary lock loop is one). Metal exposes no sleep or yield
// instruction, so the delay itself cannot be honoured. The empty asm still
// carries its weight: it is an optimization barrier, so the spin loop around
// the call keeps its iterations instead of being collapsed or hoisted.
static __device__ __forceinline__ void __nanosleep(unsigned int) {
    __asm__ __volatile__("" ::: "memory");
}

// Integer dot-product intrinsic (4x int8 -> int32 accumulate). Clang's CUDA
// headers may not provide __dp4a in CUDA mode without NVIDIA headers.
static __device__ __forceinline__ int __dp4a(int a, int b, int c) {
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return c + a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
}

#endif  // device code section
