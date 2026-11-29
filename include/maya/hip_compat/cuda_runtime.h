#pragma once
// Included only by MAYA_ENABLE_HIP builds. CUDA builds use NVIDIA headers.
#ifdef MAYA_HIP_WAVE64
// On wave64 cards (gfx908) HIP's own warp-sync builtins would run across the whole 64-lane wavefront and break
// every kernel's reduction order; disable them and let intrinsics.hpp supply the logical-32-lane-half mapping.
// Must come before hip_runtime.h. Wave32 builds leave HIP's builtins alone: they compile exactly as before.
#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#endif
#endif  // MAYA_HIP_WAVE64
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#include "pinned_lock.hpp"   // MAYA_HIP_MLOCK_PINNED: registered host memory locked against KFD evictions
// CUDA's annotation avoids per-thread copies of const kernel parameters. HIP
// passes the same const values without this CUDA-only optimization annotation.
#ifndef __grid_constant__
#define __grid_constant__
#endif
// Do not let HIP's legacy macro corrupt libstdc++ attribute names.
#ifdef __noinline__
#undef __noinline__
#endif
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrKernelExecTimeout hipDeviceAttributeKernelExecTimeout
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrCanUseHostPointerForRegisteredMem hipDeviceAttributeCanUseHostPointerForRegisteredMem
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost(p) (::maya::hip_compat::free_host(p))   // (+ munlock: pinned_lock.hpp)
// cudaHostAlloc: hipHostMalloc, then the pinned lock (pinned_lock.hpp).  Mapped host memory is how the GPU and the CPU
// talk inside a running graph (the doorbells, the staging buffers): a kernel spins on a word the CPU writes and the CPU
// on a word the kernel writes. On AMD that needs FINE-GRAINED (coherent) memory — coarse-grained host memory may sit in
// the GPU's L2 for the whole kernel and the spin never sees the other side. Wave64 builds make every mapped allocation
// coherent; wave32 builds keep the plain hipHostMalloc of old (the Strix Halo / RDNA and APU paths depend on that
// behaviour).
#define cudaHostAlloc ::maya::hip_compat::host_alloc
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraph_t hipGraph_t
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister ::maya::hip_compat::host_register   // (+ the pinned lock: pinned_lock.hpp)
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostUnregister(p) (::maya::hip_compat::host_unregister(p))
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMalloc hipMalloc
#define cudaMallocHost(...) (::maya::hip_compat::malloc_host(__VA_ARGS__))
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamLegacy hipStreamLegacy
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

namespace maya::hip_compat {
// MAYA_HIP_MLOCK_PINNED (pinned_lock.hpp): decided once a process, at its first pinned allocation or registration -
// auto: on where a discrete gfx10x GPU (RDNA 1 / RDNA 2) is visible
inline bool pinned_lock_on() {
    static const bool on = [] {
        const int m = pinned::mode_of(std::getenv("MAYA_HIP_MLOCK_PINNED"));
        if (m != 2) return m == 1;
        int n = 0;
        if (hipGetDeviceCount(&n) != hipSuccess) {
            (void) hipGetLastError();   // (this lookup's own failure: never left for a later launch check to read)
            return false;
        }
        std::vector<std::pair<std::string, bool>> gpus;
        for (int i = 0; i < n; ++i) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, i) == hipSuccess) gpus.emplace_back(prop.gcnArchName, prop.integrated != 0);
            else (void) hipGetLastError();
        }
        return pinned::auto_on(gpus);
    }();
    return on;
}

inline hipError_t host_register(void* p, size_t bytes, unsigned int flags) {
    const hipError_t e = hipHostRegister(p, bytes, flags);
    if (e == hipSuccess) pinned::lock(p, bytes, pinned_lock_on());
    return e;
}
inline hipError_t host_unregister(void* p) {
    pinned::unlock(p);
    return hipHostUnregister(p);
}
inline hipError_t host_alloc(void** p, size_t bytes, unsigned int flags) {
#ifdef MAYA_HIP_WAVE64
    if (flags & hipHostMallocMapped) flags |= hipHostMallocCoherent;
#endif
    const hipError_t e = hipHostMalloc(p, bytes, flags);
    if (e == hipSuccess) pinned::lock(*p, bytes, pinned_lock_on());
    return e;
}
template <typename T>
inline hipError_t host_alloc(T** p, size_t bytes, unsigned int flags) {
    return host_alloc(reinterpret_cast<void**>(p), bytes, flags);
}
inline hipError_t free_host(void* p) {
    pinned::unlock(p);
    return hipHostFree(p);
}
template <typename T>
inline hipError_t malloc_host(T** pointer, size_t bytes) {
    return host_alloc(reinterpret_cast<void**>(pointer), bytes, hipHostMallocDefault);
}
}  // namespace maya::hip_compat

template <typename Kernel>
inline hipError_t cudaFuncSetAttribute(Kernel kernel, hipFuncAttribute attribute, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                     hipGraphNode_t* error, char* log, size_t size) {
    return hipGraphInstantiate(exec, graph, error, log, size);
}
#define __trap() __builtin_trap()   // the compiled-out sm_80 paths (never selected on AMD)
#define cudaMemcpyToSymbol(symbol, ...) hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__)
#define cudaMemcpyFromSymbol(dst, symbol, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__)

#include "intrinsics.hpp"
