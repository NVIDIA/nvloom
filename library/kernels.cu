/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernels.cuh"
#include "error.h"
#include "nvloom.h"
#include <curand_kernel.h>
#include <cuda/ptx>
#include <algorithm>
#include <utility>
#include <cuda_awbarrier_primitives.h>

constexpr unsigned int defaultNumThreadPerBlock = 512;
constexpr unsigned int multicastNumThreadPerBlock = 1024;
// Fill and check kernels use fixed launch configurations, because the patterns they generate depend on them
constexpr unsigned int fillCheckNumBlocks = 1024;
constexpr unsigned int fillCheckNumThreadsPerBlock = 256;
// The per-word generator of the group patterns gets more expensive to set up with every thread, so those kernels stay smaller
constexpr unsigned int groupFillCheckNumBlocks = 256;
// Number of chunks the TMA and CFT unicast copies keep in flight per block
constexpr unsigned int unicastPipelineStages = 4;

template<typename T>
using write_to_memory = void (*)(T*, T);

template<typename T>
using read_from_memory = T (*)(T*);

template<typename T>
__device__ void write_to_regular_memory(T *dst, T val) {
    *dst = val;
}

template<typename T>
__device__ T read_from_regular_memory(T *src) {
    return *src;
}

__device__ void write_to_multicast_memory(uint4 *dst, uint4 val) {
#if __CUDA_ARCH__ >= 900
    // Stores move bits unchanged, so the .f32 vector form copies any 16 bytes
    asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
#endif
}

// Returns the sum of the value across all GPUs of the multicast object
__device__ uint read_from_multicast_ld_reduce(uint *src) {
#if __CUDA_ARCH__ >= 900
    return cuda::ptx::multimem_ld_reduce(cuda::ptx::sem_weak, cuda::ptx::op_add, src);
#else
    return 0;
#endif
}

__device__ void write_to_multicast_red(uint *dst, uint val) {
#if __CUDA_ARCH__ >= 900
    cuda::ptx::multimem_red(cuda::ptx::sem_relaxed, cuda::ptx::scope_cta, cuda::ptx::op_add, dst, val);
#endif
}

// Every warp copies chunks of 32 * UNROLL consecutive elements, with UNROLL reads in flight per thread.
// The chunks of all loopCount iterations are dealt out round robin, so every warp gets the same
// amount of work, starting from the chunk at rotationInElement. Elements past the last full chunk are
// copied one by one.
// The bounds keep register use low enough to launch 1024 threads per block on every architecture.
template<typename T, int UNROLL, read_from_memory<T> read, write_to_memory<T> write>
__global__ void __launch_bounds__(1024) memcpyKernel(unsigned long long loopCount, T* dst, T* src, size_t sizeInElement, size_t rotationInElement) {
    constexpr size_t chunkSizeInElement = 32 * UNROLL;
    const size_t globalThreadId = (size_t) blockDim.x * blockIdx.x + threadIdx.x;
    const size_t totalThreadCount = (size_t) blockDim.x * gridDim.x;
    const size_t warpId = globalThreadId / 32;
    const size_t warpCount = totalThreadCount / 32;
    const unsigned int lane = threadIdx.x % 32;
    const size_t chunkCount = sizeInElement / chunkSizeInElement;

    if (chunkCount > 0) {
        const size_t rotation = (rotationInElement / chunkSizeInElement) % chunkCount;
        // chunk tracks (c + rotation) % chunkCount
        size_t chunk = (warpId % chunkCount + rotation) % chunkCount;
        const size_t chunkStep = warpCount % chunkCount;
        for (unsigned long long c = warpId; c < loopCount * chunkCount; c += warpCount) {
            T *csrc = src + chunk * chunkSizeInElement + lane;
            T *cdst = dst + chunk * chunkSizeInElement + lane;

            T pipe[UNROLL];
#pragma unroll
            for (int i = 0; i < UNROLL; i++) {
                pipe[i] = read(csrc + i * 32);
            }
#pragma unroll
            for (int i = 0; i < UNROLL; i++) {
                write(cdst + i * 32, pipe[i]);
            }

            chunk += chunkStep;
            if (chunk >= chunkCount) {
                chunk -= chunkCount;
            }
        }
    }

    const size_t tailStart = chunkCount * chunkSizeInElement + globalThreadId;
    if (tailStart < sizeInElement) {
        for (unsigned long long i = 0; i < loopCount; i++) {
            for (size_t e = tailStart; e < sizeInElement; e += totalThreadCount) {
                write(dst + e, read(src + e));
            }
        }
    }
}

static size_t getRotation(size_t size) {
    return (size_t(MPIWrapper::getWorldRank()) * 32 * 1024 * 1024) % size;
}

// Launches kernel with NVLink utilization centric scheduling and smemBytes of dynamic shared memory per block
template<auto kernel, typename... Args>
static void launchKernel(int numBlocks, int numThreadPerBlock, int smemBytes, CUstream stream, Args... args) {
    ASSERT(smemBytes >= 0 && smemBytes <= (int)MAX_SMEM_CAPACITY_SIZE);
    if (smemBytes > 0) {
        CUDA_ASSERT(cudaFuncSetAttribute((void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes));
    }

    cudaLaunchConfig_t config = {0};
    config.gridDim = dim3(numBlocks, 1, 1);
    config.blockDim = dim3(numThreadPerBlock, 1, 1);
    config.dynamicSmemBytes = static_cast<unsigned int>(smemBytes);
    config.stream = stream;
    cudaLaunchAttribute cudaAttr;
    cudaAttr.id = cudaLaunchAttributeNvlinkUtilCentricScheduling;
    cudaAttr.val.nvlinkUtilCentricScheduling = 1;
    config.attrs = &cudaAttr;
    config.numAttrs = 1;

    CUDA_ASSERT(cudaLaunchKernelEx(&config, kernel, args...));
}

template<typename T, auto kernel>
void launchCopyKernel(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount, unsigned int numThreadPerBlock, int numBlocks) {
    ASSERT(numThreadPerBlock % 32 == 0);
    // The kernel copies whole elements, trailing bytes would be skipped silently
    ASSERT(size % sizeof(T) == 0);
    size_t sizeInElement = size / sizeof(T);

    launchKernel<kernel>(numBlocks, (int) numThreadPerBlock, 0, stream, loopCount, (T *) dstBuffer, (T *) srcBuffer, sizeInElement, getRotation(size) / sizeof(T));
}

#if __CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1
#define TMA_MULTICAST_SUPPORTED 1
#elif __CUDACC_VER_MAJOR__ > 13
#define TMA_MULTICAST_SUPPORTED 1
#else
#define TMA_MULTICAST_SUPPORTED 0
#endif

#if __CUDACC_VER_MAJOR__ >= 13 && __CUDACC_VER_MINOR__ >= 3
#define CFT_SUPPORTED 1
#elif __CUDACC_VER_MAJOR__ > 13
#define CFT_SUPPORTED 1
#else
#define CFT_SUPPORTED 0
#endif

#if __CUDA_ARCH__ >= 900
inline __device__ void cp_async_bulk_global_to_shared(void *dest, void * src, __mbarrier_t *barrier, int size)
{
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(dest));
  uint64_t gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(src));
  uint32_t smem_barrier_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));

  asm volatile(
    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
    :
    : "r"(smem_ptr),
      "l"(gmem_ptr),
      "r"(size),
      "r"(smem_barrier_ptr)
    : "memory");
}

inline __device__ __mbarrier_token_t barrier_arrive1_tx(__mbarrier_t *barrier, uint32_t expected_tx_count)
{
    __mbarrier_token_t token;

    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;"
                 : "=l"(token)
                 : "r"(static_cast<unsigned int>(__cvta_generic_to_shared(barrier))), "r"(expected_tx_count)
                 : "memory");
    return token;
}

// Returns whether the barrier completed the phase with the given parity
inline __device__ bool barrier_try_wait_parity(__mbarrier_t *barrier, uint32_t parity)
{
  // This function returns a bool, so that software can retry.
  //
  //  The HW only provides best-effort waiting support. The wait time is limited
  //  by the HW capability, after which a fail occurs, in which case the SW is
  //  responsible for retrying.
  int __ready;
  asm volatile("{\n\t"
               ".reg .pred p;\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
               "selp.b32 %0, 1, 0, p;\n\t"
               "}"
               : "=r"(__ready)
               : "r"(static_cast<unsigned int>(__cvta_generic_to_shared(barrier))),
                 "r"(parity)
               : "memory");
  return __ready;
}

// mbarrier.init goes through the generic proxy, while complete_tx from cp.async.bulk and the
// fabric operations arrive through the async proxy. The two proxies are not ordered with each
// other, so the initialized barrier has to be fenced before it is handed to an async operation.
inline __device__ void fence_proxy_async_shared_cta()
{
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

inline __device__ void cp_async_bulk_commit_group()
{
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

inline __device__ void cp_async_bulk_wait_all_read()
{
  // The optional .read modifier indicates that the waiting has to be done until
  // all the bulk async operations in the specified bulk async-group have
  // completed reading from their source locations.
  asm volatile("cp.async.bulk.wait_group.read 0; \n" ::: "memory");
}

inline __device__ void cp_async_bulk_wait_all()
{
  // Without the .read modifier, the waiting lasts until the writes have been performed too
  asm volatile("cp.async.bulk.wait_group 0; \n" ::: "memory");
}
#endif // __CUDA_ARCH__ >= 900

using cp_async_bulk_shared_to_global_func = void (*)(void*, void*, int);

inline __device__ void cp_async_bulk_shared_to_global(void *dest, void * src, int size)
{
#if __CUDA_ARCH__ >= 900
  uint64_t dest_gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(dest));
  uint32_t src_smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(src));

  asm volatile(
    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
    :
    : "l"(dest_gmem_ptr),
      "r"(src_smem_ptr),
      "r"(size)
    : "memory");
#endif
}

inline __device__ void cp_async_bulk_shared_to_global_multicast(void *dest, void * src, int size)
{
#if __CUDA_ARCH__ >= 900
#if TMA_MULTICAST_SUPPORTED
  uint64_t dest_gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(dest));
  uint32_t src_smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(src));

  asm volatile(
    "multimem.cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
    :
    : "l"(dest_gmem_ptr),
      "r"(src_smem_ptr),
      "r"(size)
    : "memory");
#endif
#endif
}

inline __device__ void cp_async_bulk_shared_to_global_multicast_red(void *dest, void * src, int size)
{
#if __CUDA_ARCH__ >= 900
#if TMA_MULTICAST_SUPPORTED
  uint64_t dest_gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(dest));
  uint32_t src_smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(src));

  asm volatile(
    "multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%0], [%1], %2;\n"
    :
    : "l"(dest_gmem_ptr),
      "r"(src_smem_ptr),
      "r"(size)
    : "memory");
#endif
#endif
}

// The TMA and CFT kernels copy the buffer in chunks of chunkSize bytes. By default, block b copies
// chunks b, b + gridDim.x, ... of each iteration in turn. With interleaveIterations, the chunks of all
// loopCount iterations are dealt out round robin instead, so every block gets the same amount of work.
// Chunk indices are counted from the chunk at rotationBytes, wrapping around the end of the buffer.
struct ChunkSchedule {
    size_t size;
    unsigned int chunkSize;
    bool interleaveIterations;
    unsigned long long chunksPerIteration;
    unsigned long long rotation;
    // How far the chunk index advances from one chunk of this block to the next
    unsigned long long step;
    // Number of chunks copied by this block
    unsigned long long blockChunks;

    __device__ ChunkSchedule(unsigned long long loopCount, size_t _size, unsigned int _chunkSize, bool _interleaveIterations, size_t rotationBytes) :
        size(_size), chunkSize(_chunkSize), interleaveIterations(_interleaveIterations) {
        chunksPerIteration = (size + chunkSize - 1) / chunkSize;
        rotation = (rotationBytes / chunkSize) % chunksPerIteration;
        if (interleaveIterations) {
            unsigned long long totalChunks = loopCount * chunksPerIteration;
            blockChunks = (blockIdx.x < totalChunks) ? (totalChunks - 1 - blockIdx.x) / gridDim.x + 1 : 0;
            step = gridDim.x % chunksPerIteration;
        } else {
            unsigned long long blockChunksPerIteration = (blockIdx.x < chunksPerIteration) ? (chunksPerIteration - 1 - blockIdx.x) / gridDim.x + 1 : 0;
            blockChunks = loopCount * blockChunksPerIteration;
            step = gridDim.x;
        }
    }

    // Index of the first chunk of this block, valid if blockChunks > 0
    __device__ unsigned long long first() const {
        return blockIdx.x % chunksPerIteration;
    }

    __device__ unsigned long long next(unsigned long long chunk) const {
        chunk += step;
        if (chunk >= chunksPerIteration) {
            chunk = interleaveIterations ? chunk - chunksPerIteration : blockIdx.x;
        }
        return chunk;
    }

    __device__ size_t offset(unsigned long long chunk) const {
        chunk += rotation;
        if (chunk >= chunksPerIteration) {
            chunk -= chunksPerIteration;
        }
        return size_t(chunk) * chunkSize;
    }

    __device__ unsigned int bytes(unsigned long long chunk) const {
        return (unsigned int) min((size_t) chunkSize, size - offset(chunk));
    }
};

// Walks through the chunks of a block and the stages they go to, without divisions
struct ChunkCursor {
    unsigned long long chunk;
    unsigned int stage = 0;
    unsigned int parity = 0;

    __device__ ChunkCursor(const ChunkSchedule &schedule) : chunk(schedule.first()) {}

    __device__ void advance(const ChunkSchedule &schedule, unsigned int numStages) {
        chunk = schedule.next(chunk);
        if (++stage == numStages) {
            stage = 0;
            parity ^= 1;
        }
    }
};

// Every block pipelines its chunks through numStages shared memory stages: while one chunk is being
// stored, the loads of the following ones are already in flight. A stage gets its next chunk once the
// store has finished reading it.
template<cp_async_bulk_shared_to_global_func write>
__global__ void memcpyKernelTma(unsigned long long loopCount, char* dst, char* src, size_t size, unsigned int chunkSize, unsigned int numStages,
                                bool interleaveIterations, size_t rotationBytes) {
#if __CUDA_ARCH__ >= 900
    assert(chunkSize > 0 && chunkSize % 16 == 0 && "TMA chunk size must be a positive multiple of 16B");
    assert(size % 16 == 0 && "TMA memcpy kernels require copy size to be a multiple of 16B");
    assert(blockDim.x == 1 && "There is zero reason to run this kernel with more than 1 thread / block.");

    extern __shared__ char smem_bytes[];
    __mbarrier_t *bars = reinterpret_cast<__mbarrier_t*>(smem_bytes + size_t(numStages) * chunkSize);
    for (unsigned int stage = 0; stage < numStages; stage++) {
        __mbarrier_init(&bars[stage], 1);
    }
    fence_proxy_async_shared_cta();

    ChunkSchedule schedule(loopCount, size, chunkSize, interleaveIterations, rotationBytes);
    ChunkCursor loads(schedule);
    auto load = [&]() {
        unsigned int bytes = schedule.bytes(loads.chunk);
        barrier_arrive1_tx(&bars[loads.stage], bytes);
        cp_async_bulk_global_to_shared(smem_bytes + size_t(loads.stage) * chunkSize, src + schedule.offset(loads.chunk), &bars[loads.stage], bytes);
        loads.advance(schedule, numStages);
    };

    for (unsigned long long k = 0; k < numStages && k < schedule.blockChunks; k++) {
        load();
    }

    ChunkCursor stores(schedule);
    for (unsigned long long k = 0; k < schedule.blockChunks; k++) {
        // Retry in case of false, waiting can time out
        while (!barrier_try_wait_parity(&bars[stores.stage], stores.parity)) {}

        write(dst + schedule.offset(stores.chunk), smem_bytes + size_t(stores.stage) * chunkSize, schedule.bytes(stores.chunk));
        cp_async_bulk_commit_group();

        // Only the reads of the stage have to complete before it is reused, the writes may still be in flight
        cp_async_bulk_wait_all_read();
        if (k + numStages < schedule.blockChunks) {
            load();
        }
        stores.advance(schedule, numStages);
    }

    // Shared memory must not be released while the stores are still in flight
    cp_async_bulk_wait_all();
#endif
}

// Splits stagingBufferSize bytes of shared memory into at most numStages chunks, leaving room for
// barrierBytesPerStage bytes of barriers per stage. Returns the chunk size and the number of stages.
static std::pair<unsigned int, unsigned int> getPipelineShape(unsigned int stagingBufferSize, unsigned int numStages,
                                                              unsigned int barrierBytesPerStage) {
    const unsigned int usableBytes = std::min(stagingBufferSize, (unsigned int) MAX_SMEM_CAPACITY_SIZE - numStages * barrierBytesPerStage);
    const unsigned int stages = std::max(1u, std::min(numStages, usableBytes / 16));
    const unsigned int chunkSize = std::max(16u, usableBytes / stages / 16 * 16);
    return {chunkSize, stages};
}

// Every block uses --tmaChunkSize bytes of shared memory, split into numStages chunks
template<cp_async_bulk_shared_to_global_func write>
void launchCopyKernelTma(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount,
                         unsigned int numStages, int numBlocks, bool interleaveIterations) {
    // Bulk copies move 16B units, the kernel asserts the same on the device
    ASSERT(size % 16 == 0);
    auto [chunkSize, stages] = getPipelineShape(NvLoom::getTmaChunkSize(), numStages, sizeof(__mbarrier_t));
    int smemBytes = stages * (chunkSize + sizeof(__mbarrier_t));
    launchKernel<memcpyKernelTma<write> >(numBlocks, 1, smemBytes, stream,
                                          loopCount, (char *) dstBuffer, (char *) srcBuffer, size, chunkSize, stages, interleaveIterations,
                                          getRotation(size));
}

// Number of blocks (one per SM) the unicast sm, tma and cft copies run with, per compute capability
// range. Architectures missing from the table run with the default of min(SM count, 128) blocks.
static int getUnicastCopyBlockCount() {
    const int smCount = NvLoom::getLocalMultiprocessorCount();
    const int defaultBlockCount = std::min(smCount, 128);
    const int computeCapability = NvLoom::getLocalComputeCapability();
    const struct { int minComputeCapability, maxComputeCapability, blockCount; } policies[] = {
        {100, 106, smCount},            // every SM
        {107, 107, defaultBlockCount},  // 128 blocks
    };
    for (const auto &policy : policies) {
        if (policy.minComputeCapability <= computeCapability && computeCapability <= policy.maxComputeCapability) {
            return policy.blockCount;
        }
    }
    return defaultBlockCount;
}

void copyKernel(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernel<uint4, memcpyKernel<uint4, 8, read_from_regular_memory, write_to_regular_memory> >(dstBuffer, srcBuffer, size, stream, loopCount,
        defaultNumThreadPerBlock, NvLoom::getCopyKernelBlockCount(getUnicastCopyBlockCount()));
}

void copyKernelTma(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernelTma<cp_async_bulk_shared_to_global>(dstBuffer, srcBuffer, size, stream, loopCount,
        unicastPipelineStages, NvLoom::getCopyKernelBlockCount(getUnicastCopyBlockCount()), true);
}

// Multicast copies are fastest and most stable with the original schedule, one whole staging buffer at a time
void copyKernelMulticastTma(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernelTma<cp_async_bulk_shared_to_global_multicast>(dstBuffer, srcBuffer, size, stream, loopCount, 1, NvLoom::getCopyKernelBlockCount(), false);
}

void copyKernelMulticastRedTma(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernelTma<cp_async_bulk_shared_to_global_multicast_red>(dstBuffer, srcBuffer, size, stream, loopCount, 1, NvLoom::getCopyKernelBlockCount(), false);
}

void copyKernelMulticast(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernel<uint4, memcpyKernel<uint4, 8, read_from_regular_memory, write_to_multicast_memory> >(dstBuffer, srcBuffer, size, stream, loopCount,
        multicastNumThreadPerBlock, NvLoom::getCopyKernelBlockCount());
}

// The multicast reductions nvloom uses add 4B integers, which have no vector form, so these kernels keep
// more of them in flight instead
void copyKernelMulticastLdReduce(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernel<uint, memcpyKernel<uint, 16, read_from_multicast_ld_reduce, write_to_regular_memory> >(dstBuffer, srcBuffer, size, stream, loopCount,
        multicastNumThreadPerBlock, NvLoom::getCopyKernelBlockCount(NvLoom::getLocalMultiprocessorCount()));
}

void copyKernelMulticastRed(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCopyKernel<uint, memcpyKernel<uint, 16, read_from_regular_memory, write_to_multicast_red> >(dstBuffer, srcBuffer, size, stream, loopCount,
        multicastNumThreadPerBlock, NvLoom::getCopyKernelBlockCount());
}

#if CUDA_VERSION >= 13030
// The CFT kernels keep two 16B-aligned mbarriers per stage after their staging buffer
constexpr unsigned int CFT_BARRIER_SLOT_SIZE = 16;
constexpr unsigned int CFT_BARRIERS_PER_STAGE = 2;
// Upper bound of numStages, sizes the arrays of barrier tokens
constexpr unsigned int CFT_MAX_PIPELINE_STAGES = 8;
// Shape of the CFT pullred kernel: blocks per SM, and chunks in flight per block
constexpr unsigned int pullredBlocksPerSm = 4;
constexpr unsigned int pullredPipelineStages = 2;

inline __device__ __mbarrier_t *cftBarrier(char *smem_bytes, unsigned int chunkSize, unsigned int numStages, unsigned int index) {
    return reinterpret_cast<__mbarrier_t*>(smem_bytes + size_t(numStages) * chunkSize + index * CFT_BARRIER_SLOT_SIZE);
}

inline __device__ void fabric_try_put(unsigned int dstLeId, unsigned long long dstDataOff,
                                      void *src, unsigned int size, __mbarrier_t *barrier) {
#if __CUDA_ARCH__ >= 1000
    uint32_t src_smem = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    uint32_t bar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 "
        "[%0, %1], [%2], %3, [%4];\n"
        :
        : "r"(dstLeId), "l"(dstDataOff), "r"(src_smem), "r"(size), "r"(bar_smem)
        : "memory");
#endif
}

inline __device__ void fabric_try_put_multicast(unsigned int dstLeId, unsigned long long dstDataOff,
    void *src, unsigned int size, __mbarrier_t *barrier) {
#if __CUDA_ARCH__ >= 1000
    uint32_t src_smem = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    uint32_t bar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 "
        "[%0, %1], [%2], %3, [%4];\n"
        :
        : "r"(dstLeId), "l"(dstDataOff), "r"(src_smem), "r"(size), "r"(bar_smem)
        : "memory");
#endif
}


inline __device__ void fabric_try_red_multicast(unsigned int dstLeId, unsigned long long dstDataOff,
    void *src, unsigned int size, __mbarrier_t *barrier) {
#if __CUDA_ARCH__ >= 1000
    uint32_t src_smem = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    uint32_t bar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u32 "
        "[%0, %1], [%2], %3, [%4];\n"
        :
        : "r"(dstLeId), "l"(dstDataOff), "r"(src_smem), "r"(size), "r"(bar_smem)
        : "memory");
#endif
}

inline __device__ void fabric_try_get(void *dst, unsigned int srcLeId, unsigned long long srcDataOff,
    unsigned int size, __mbarrier_t *barrier) {
#if __CUDA_ARCH__ >= 1000
    uint32_t dst_smem = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t bar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes.mbarrier::report::fabric.relaxed.sys.b128 "
        "[%0], [%1, %2], %3, [%4];\n"
        :
        : "r"(dst_smem), "r"(srcLeId), "l"(srcDataOff), "r"(size), "r"(bar_smem)
        : "memory");
#endif
}

inline __device__ void fabric_try_pullred_multicast(void *dst, unsigned int srcLeId, unsigned long long srcDataOff,
unsigned int size, __mbarrier_t *barrier) {
#if __CUDA_ARCH__ >= 1000
    uint32_t dst_smem = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t bar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "fabric.try_pullred.async.multimem.shared::cta.mbarrier::complete_tx::bytes.mbarrier::report::fabric.add.u32.sync.relaxed.sys "
        "[%0], [%1, %2], %3, [%4], 0xFFFFFFFF;\n"
        :
        : "r"(dst_smem), "r"(srcLeId), "l"(srcDataOff), "r"(size), "r"(bar_smem)
        : "memory");
#endif
}

#if __CUDA_ARCH__ >= 1000
inline __device__ void mbarrier_init_v1(__mbarrier_t *barrier, uint32_t expected_count) {
    uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.init.layout::v1.shared::cta.b64 [%0], %1;\n"
                 :
                 : "r"(bar), "r"(expected_count)
                 : "memory");
}

inline __device__ void fabric_submit() {
    asm volatile("fabric.submit;\n" ::: "memory");
}

inline __device__ __mbarrier_token_t fabric_arrive_expect_tx(__mbarrier_t *barrier, uint32_t txCount) {
    __mbarrier_token_t token;
    uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;\n"
                 : "=l"(token)
                 : "r"(bar), "r"(txCount)
                 : "memory");
    return token;
}

inline __device__ bool fabric_try_wait_primary(__mbarrier_t *barrier, __mbarrier_token_t token,
                                               bool *reportError) {
    uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    int complete;
    int errorPred;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .pred q;\n\t"
        "mbarrier.try_wait.phase_type::primary.acquire.cta.shared::cta.b64 p|q, [%2], %3;\n\t"
        "selp.b32 %0, 1, 0, p;\n\t"
        "selp.b32 %1, 1, 0, q;\n\t"
        "}\n"
        : "=r"(complete), "=r"(errorPred)
        : "r"(bar), "l"(token)
        : "memory");
    if (complete) {
        *reportError = (errorPred != 0);
    }
    return complete != 0;
}
#endif // __CUDA_ARCH__ >= 1000

// Stages cycle through a TMA load and a fabric put. Puts are issued one at a time,
// while the following chunks are loaded into the other stages.
template<auto fabric_try_put_func>
__global__ void cftPutKernel(unsigned long long loopCount, char* src,
                             unsigned int dstLeId, size_t dstLeOffset, size_t size, unsigned int chunkSize, unsigned int numStages,
                             bool interleaveIterations, size_t rotationBytes) {
#if __CUDA_ARCH__ >= 1000
    assert(chunkSize > 0 && chunkSize % 16 == 0 && "CFT chunk size must be a positive multiple of 16B");
    assert(size % 16 == 0 && "CFT put kernel requires copy size to be a multiple of 16B");
    assert(blockDim.x == 1 && "cftPutKernel must be launched with one thread per block.");

    extern __shared__ char smem_bytes[];
    // Barriers 0 to numStages - 1 track the loads of the stages
    __mbarrier_t *fabricBar = cftBarrier(smem_bytes, chunkSize, numStages, numStages);
    for (unsigned int stage = 0; stage < numStages; stage++) {
        __mbarrier_init(cftBarrier(smem_bytes, chunkSize, numStages, stage), 1);
    }
    mbarrier_init_v1(fabricBar, 1);
    fence_proxy_async_shared_cta();

    ChunkSchedule schedule(loopCount, size, chunkSize, interleaveIterations, rotationBytes);
    ChunkCursor loads(schedule);
    auto load = [&]() {
        unsigned int bytes = schedule.bytes(loads.chunk);
        __mbarrier_t *tmaBar = cftBarrier(smem_bytes, chunkSize, numStages, loads.stage);
        barrier_arrive1_tx(tmaBar, bytes);
        cp_async_bulk_global_to_shared(smem_bytes + size_t(loads.stage) * chunkSize, src + schedule.offset(loads.chunk), tmaBar, bytes);
        loads.advance(schedule, numStages);
    };

    for (unsigned long long k = 0; k < numStages && k < schedule.blockChunks; k++) {
        load();
    }

    ChunkCursor puts(schedule);
    for (unsigned long long k = 0; k < schedule.blockChunks; k++) {
        while (!barrier_try_wait_parity(cftBarrier(smem_bytes, chunkSize, numStages, puts.stage), puts.parity)) {}

        size_t offset = schedule.offset(puts.chunk);
        unsigned int bytes = schedule.bytes(puts.chunk);
        fabric_try_put_func(dstLeId, /*dstDataOff=*/dstLeOffset + offset, smem_bytes + size_t(puts.stage) * chunkSize, bytes, fabricBar);

        fabric_submit();
        __mbarrier_token_t putToken = fabric_arrive_expect_tx(fabricBar, bytes / 16);

        bool reportError = false;
        while (!fabric_try_wait_primary(fabricBar, putToken, &reportError)) {}
        if (reportError) {
            printf("CFT write: fabric error reported at offset %llu (leId %u)\n",
                   (unsigned long long) offset, dstLeId);
        }

        // The put has completed, so the stage can take the next chunk
        if (k + numStages < schedule.blockChunks) {
            load();
        }
        puts.advance(schedule, numStages);
    }
#endif // __CUDA_ARCH__ >= 1000
}

// Stages cycle through a fabric get and a TMA store. The gets of all stages are in flight at once.
__global__ void cftGetKernel(unsigned long long loopCount, char* dst,
                             unsigned int srcLeId, size_t srcLeOffset, size_t size, unsigned int chunkSize, unsigned int numStages,
                             bool interleaveIterations, size_t rotationBytes) {
#if __CUDA_ARCH__ >= 1000
    assert(chunkSize > 0 && chunkSize % 16 == 0 && "CFT chunk size must be a positive multiple of 16B");
    assert(size % 16 == 0 && "CFT get kernel requires copy size to be a multiple of 16B");
    assert(blockDim.x == 1 && "cftGetKernel must be launched with one thread per block.");
    assert(numStages <= CFT_MAX_PIPELINE_STAGES);

    extern __shared__ char smem_bytes[];
    for (unsigned int stage = 0; stage < numStages; stage++) {
        mbarrier_init_v1(cftBarrier(smem_bytes, chunkSize, numStages, stage), 1);
    }
    fence_proxy_async_shared_cta();
    __mbarrier_token_t getTokens[CFT_MAX_PIPELINE_STAGES] = {};

    ChunkSchedule schedule(loopCount, size, chunkSize, interleaveIterations, rotationBytes);
    ChunkCursor gets(schedule);
    auto get = [&]() {
        __mbarrier_t *fabricBar = cftBarrier(smem_bytes, chunkSize, numStages, gets.stage);
        fabric_try_get(smem_bytes + size_t(gets.stage) * chunkSize, srcLeId, /*srcDataOff=*/srcLeOffset + schedule.offset(gets.chunk),
                       schedule.bytes(gets.chunk), fabricBar);

        fabric_submit();
        getTokens[gets.stage] = fabric_arrive_expect_tx(fabricBar, schedule.bytes(gets.chunk));
        gets.advance(schedule, numStages);
    };

    for (unsigned long long k = 0; k < numStages && k < schedule.blockChunks; k++) {
        get();
    }

    ChunkCursor stores(schedule);
    for (unsigned long long k = 0; k < schedule.blockChunks; k++) {
        size_t offset = schedule.offset(stores.chunk);

        bool reportError = false;
        while (!fabric_try_wait_primary(cftBarrier(smem_bytes, chunkSize, numStages, stores.stage), getTokens[stores.stage], &reportError)) {}
        if (reportError) {
            printf("CFT read: fabric error reported at offset %llu (leId %u)\n",
                   (unsigned long long) offset, srcLeId);
        }

        cp_async_bulk_shared_to_global(dst + offset, smem_bytes + size_t(stores.stage) * chunkSize, schedule.bytes(stores.chunk));
        cp_async_bulk_commit_group();
        cp_async_bulk_wait_all_read();
        if (k + numStages < schedule.blockChunks) {
            get();
        }
        stores.advance(schedule, numStages);
    }

    // Shared memory must not be released while the stores are still in flight
    cp_async_bulk_wait_all();
#endif // __CUDA_ARCH__ >= 1000
}

// Like cftGetKernel, but the pullreds are issued collectively by the whole warp.
// Lane 0 waits for them and stores the stages.
__global__ void cftPullredKernel(unsigned long long loopCount, char* dst,
                                 unsigned int srcLeId, size_t srcLeOffset, size_t size, unsigned int chunkSize, unsigned int numStages,
                                 bool interleaveIterations, size_t rotationBytes) {
#if __CUDA_ARCH__ >= 1000
    assert(chunkSize > 0 && chunkSize % 16 == 0 && "CFT chunk size must be a positive multiple of 16B");
    assert(size % 16 == 0 && "CFT pullred kernel requires copy size to be a multiple of 16B");
    assert(blockDim.x == 32 && "cftPullredKernel must be launched with one full warp per block.");
    assert(numStages <= CFT_MAX_PIPELINE_STAGES);

    extern __shared__ char smem_bytes[];
    if (threadIdx.x == 0) {
        for (unsigned int stage = 0; stage < numStages; stage++) {
            mbarrier_init_v1(cftBarrier(smem_bytes, chunkSize, numStages, stage), 1);
        }
        fence_proxy_async_shared_cta();
    }
    __syncwarp();
    __mbarrier_token_t pullTokens[CFT_MAX_PIPELINE_STAGES] = {};

    ChunkSchedule schedule(loopCount, size, chunkSize, interleaveIterations, rotationBytes);
    ChunkCursor pullreds(schedule);
    auto pullred = [&]() {
        __mbarrier_t *fabricBar = cftBarrier(smem_bytes, chunkSize, numStages, pullreds.stage);
        fabric_try_pullred_multicast(smem_bytes + size_t(pullreds.stage) * chunkSize, srcLeId, /*srcDataOff=*/srcLeOffset + schedule.offset(pullreds.chunk),
                                     schedule.bytes(pullreds.chunk), fabricBar);

        fabric_submit();
        if (threadIdx.x == 0) {
            pullTokens[pullreds.stage] = fabric_arrive_expect_tx(fabricBar, schedule.bytes(pullreds.chunk));
        }
        pullreds.advance(schedule, numStages);
    };

    for (unsigned long long k = 0; k < numStages && k < schedule.blockChunks; k++) {
        pullred();
    }

    ChunkCursor stores(schedule);
    for (unsigned long long k = 0; k < schedule.blockChunks; k++) {
        if (threadIdx.x == 0) {
            size_t offset = schedule.offset(stores.chunk);

            bool reportError = false;
            while (!fabric_try_wait_primary(cftBarrier(smem_bytes, chunkSize, numStages, stores.stage), pullTokens[stores.stage], &reportError)) {}
            if (reportError) {
                printf("CFT pullred: fabric error reported at offset %llu (leId %u)\n",
                       (unsigned long long) offset, srcLeId);
            }

            cp_async_bulk_shared_to_global(dst + offset, smem_bytes + size_t(stores.stage) * chunkSize, schedule.bytes(stores.chunk));
            cp_async_bulk_commit_group();
            cp_async_bulk_wait_all_read();
        }
        // The next collective pullred overwrites the stage; lanes 1-31 must not issue it
        // before lane 0's writeback has read the stage.
        __syncwarp();
        if (k + numStages < schedule.blockChunks) {
            pullred();
        }
        stores.advance(schedule, numStages);
    }

    // Shared memory must not be released while the stores are still in flight
    if (threadIdx.x == 0) {
        cp_async_bulk_wait_all();
    }
#endif // __CUDA_ARCH__ >= 1000
}

// Every block uses stagingBufferSize bytes of shared memory, split into numStages chunks
template<auto kernel>
static void launchCFTKernel(CUdeviceptr localBuffer, CUlogicalEndpointId remoteEndpointId,
                            size_t remoteEndpointOffset, size_t size, CUstream stream, unsigned long long loopCount,
                            unsigned int stagingBufferSize, unsigned int numStages, int numBlocks, bool interleaveIterations,
                            int numThreadsPerBlock = 1) {
    // Fabric transfers move 16B units, the kernels assert the same on the device
    ASSERT(size % 16 == 0);
    auto [chunkSize, stages] = getPipelineShape(stagingBufferSize, numStages, CFT_BARRIERS_PER_STAGE * CFT_BARRIER_SLOT_SIZE);
    ASSERT(stages <= CFT_MAX_PIPELINE_STAGES);
    int smemBytes = stages * (chunkSize + CFT_BARRIERS_PER_STAGE * CFT_BARRIER_SLOT_SIZE);
    launchKernel<kernel>(numBlocks, numThreadsPerBlock, smemBytes, stream,
                         loopCount, (char *) localBuffer, (unsigned int) remoteEndpointId, remoteEndpointOffset, size,
                         chunkSize, stages, interleaveIterations, getRotation(size));
}

void copyKernelCFTRead(CUdeviceptr dstBuffer, CUlogicalEndpointId srcEndpointId, size_t srcEndpointOffset, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCFTKernel<cftGetKernel>(dstBuffer, srcEndpointId, srcEndpointOffset, size, stream, loopCount,
        NvLoom::getTmaChunkSize(), unicastPipelineStages, NvLoom::getCopyKernelBlockCount(getUnicastCopyBlockCount()), true);
}

void copyKernelCFTWrite(CUlogicalEndpointId dstEndpointId, size_t dstEndpointOffset, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCFTKernel<cftPutKernel<fabric_try_put>>(srcBuffer, dstEndpointId, dstEndpointOffset, size, stream, loopCount,
        NvLoom::getTmaChunkSize(), unicastPipelineStages, NvLoom::getCopyKernelBlockCount(getUnicastCopyBlockCount()), true);
}

// Multicast copies are fastest and most stable with the original schedule, one whole staging buffer at a time
void copyKernelCFTWriteMulticast(CUlogicalEndpointId dstEndpointId, size_t dstEndpointOffset, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCFTKernel<cftPutKernel<fabric_try_put_multicast>>(srcBuffer, dstEndpointId, dstEndpointOffset, size, stream, loopCount,
        NvLoom::getTmaChunkSize(), 1, NvLoom::getCopyKernelBlockCount(), false);
}

void copyKernelCFTReduceMulticast(CUlogicalEndpointId dstEndpointId, size_t dstEndpointOffset, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    launchCFTKernel<cftPutKernel<fabric_try_red_multicast>>(srcBuffer, dstEndpointId, dstEndpointOffset, size, stream, loopCount,
        NvLoom::getTmaChunkSize(), 1, NvLoom::getCopyKernelBlockCount(), false);
}

// The more warps issue pullreds, the faster they go, so every SM runs several blocks with a share of the staging buffer each
void copyKernelCFTPullredMulticast(CUdeviceptr dstBuffer, CUlogicalEndpointId srcEndpointId, size_t srcEndpointOffset, size_t size, CUstream stream, unsigned long long loopCount) {
    const int smCount = NvLoom::getLocalMultiprocessorCount();
    const int numBlocks = NvLoom::getCopyKernelBlockCount(pullredBlocksPerSm * smCount);
    // A --blockCount override changes how many blocks share an SM, and with it the share of the staging buffer each block gets
    const int blocksPerSm = std::max(1, (numBlocks + smCount - 1) / smCount);

    int smemPerSm, reservedSmemPerBlock;
    CU_ASSERT(cuDeviceGetAttribute(&smemPerSm, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, NvLoom::getLocalCuDevice()));
    CU_ASSERT(cuDeviceGetAttribute(&reservedSmemPerBlock, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, NvLoom::getLocalCuDevice()));
    // Keep all blocks of an SM resident, even with the largest staging buffer
    const int barrierBytes = pullredPipelineStages * CFT_BARRIERS_PER_STAGE * CFT_BARRIER_SLOT_SIZE;
    const int residentShare = smemPerSm / blocksPerSm - reservedSmemPerBlock - barrierBytes;
    const unsigned int stagingBufferSize = std::max(16, std::min(NvLoom::getTmaChunkSize() / blocksPerSm, residentShare));
    launchCFTKernel<cftPullredKernel>(dstBuffer, srcEndpointId, srcEndpointOffset, size, stream, loopCount,
        stagingBufferSize, pullredPipelineStages, numBlocks, true, 32);
}
#endif

__global__ void spinKernelDeviceMultistage(volatile int *latch1, volatile int *latch2, const unsigned long long timeoutClocks) {
    if (latch1) {
        register unsigned long long endTime = clock64() + timeoutClocks;
        while (!*latch1) {
            if (timeoutClocks != ~0ULL && clock64() > endTime) {
                return;
            }
        }

        *latch2 = 1;
    }

    register unsigned long long endTime = clock64() + timeoutClocks;
    while (!*latch2) {
        if (timeoutClocks != ~0ULL && clock64() > endTime) {
            break;
        }
    }
}

// Implement a 2-stage spin kernel for multi-node synchronization.
// One of the host nodes releases the first latch. Subsequently,
// the second latch is released, that is polled by all other devices
// latch1 argument is optional. If defined, kernel will spin on it until released, and then will release latch2.
// latch2 argument is mandatory. Kernel will spin on it until released.
// timeoutMs argument applies to each stage separately.
// However, since each kernel will spin on only one stage, total runtime is still limited by timeoutMs
CUresult spinKernelMultistage(volatile int *latch1, volatile int *latch2, CUstream stream, unsigned long long timeoutMs) {
    ASSERT(latch2 != nullptr);

    unsigned long long timeoutClocks = NvLoom::getLocalClockRate() * timeoutMs;
    spinKernelDeviceMultistage<<<1, 1, 0, stream>>>(latch1, latch2, timeoutClocks);
    CUDA_ASSERT(cudaPeekAtLastError());

    return CUDA_SUCCESS;
}

__device__ __host__ inline uint getConstantFillValue(FillPattern fillPattern, int allocationId) {
    return (fillPattern == FILL_PATTERN_ONES) ? 1u : (uint) allocationId;
}

// Buffers that hold the pattern of a single allocation are filled and verified in 16-byte vectors.
// The pseudorandom pattern comes from the Philox generator: every thread owns one subsequence, seeded
// with the allocation id and the thread id, and consumes it in order, one 4-word block per vector it
// handles. Initializing a subsequence takes constant time, and the thread-to-vector mapping only depends
// on the fixed launch configuration, so a buffer filled on one GPU can be verified on another one.
enum class PatternKind {
    PSEUDORANDOM,   // --fillPattern pseudorandom
    CONSTANT,       // --fillPattern ones or allocationId
};

template <PatternKind kind>
__global__ void patternFillKernel(uint4 *dst, size_t vectorCount, int seed, uint constantValue) {
    size_t threadId = blockDim.x * blockIdx.x + threadIdx.x;
    size_t totalThreadCount = gridDim.x * blockDim.x;

    curandStatePhilox4_32_10_t state;
    if constexpr (kind == PatternKind::PSEUDORANDOM) {
        curand_init(seed, threadId, 0, &state);
    }

    for (size_t i = threadId; i < vectorCount; i += totalThreadCount) {
        if constexpr (kind == PatternKind::PSEUDORANDOM) {
            dst[i] = curand4(&state);
        } else {
            dst[i] = make_uint4(constantValue, constantValue, constantValue, constantValue);
        }
    }
}

// Multicast reductions sum the sources of all the GPUs of the group into the destination. Member groupId
// of the group takes every groupSize-th value of the stream of each thread, so that the data of every
// member stays independent, and the verification regenerates the whole stream to sum the shares up.
__global__ void groupPatternFillKernel(uint* dst, int seed, size_t bufferSize, int groupId, int groupSize) {
    unsigned long long threadId = blockDim.x * blockIdx.x + threadIdx.x;
    size_t totalThreadCount = gridDim.x * blockDim.x;
    char* dstEnd = ((char *) dst) + bufferSize;
    dst += threadId;

    curandStateXORWOW_t state;
    curand_init(seed, 0, threadId, &state);

    for (int i = 0; i < groupId; i++) {
        curand(&state);
    }

    while ((char *) dst < dstEnd) {
        *dst = curand(&state);
        dst += totalThreadCount;

        for (int i = 0; i < groupSize - 1; i++) {
            curand(&state);
        }
    }
}

// The vectorized kernels work on whole 16-byte vectors
static size_t getVectorCount(void *ptr, size_t size) {
    ASSERT((size_t) ptr % sizeof(uint4) == 0);
    ASSERT(size % sizeof(uint4) == 0);
    return size / sizeof(uint4);
}

void memsetBuffer(void *ptr, int seed, size_t size, CUstream stream, int groupId, int groupSize) {
    FillPattern fillPattern = NvLoom::getFillPattern();

    if (fillPattern == FILL_PATTERN_PSEUDORANDOM && groupSize > 1) {
        dim3 gridDim(groupFillCheckNumBlocks, 1, 1);
        dim3 blockDim(defaultNumThreadPerBlock, 1, 1);
        groupPatternFillKernel<<<gridDim, blockDim, 0, stream>>>((uint *) ptr, seed, size, groupId, groupSize);
    } else {
        size_t vectorCount = getVectorCount(ptr, size);
        dim3 gridDim(fillCheckNumBlocks, 1, 1);
        dim3 blockDim(fillCheckNumThreadsPerBlock, 1, 1);
        if (fillPattern == FILL_PATTERN_PSEUDORANDOM) {
            patternFillKernel<PatternKind::PSEUDORANDOM><<<gridDim, blockDim, 0, stream>>>((uint4 *) ptr, vectorCount, seed, 0);
        } else {
            patternFillKernel<PatternKind::CONSTANT><<<gridDim, blockDim, 0, stream>>>((uint4 *) ptr, vectorCount, seed, getConstantFillValue(fillPattern, seed));
        }
    }
    CUDA_ASSERT(cudaPeekAtLastError());
}

void zeroOutBuffer(void *ptr, size_t size, CUstream stream) {
    CU_ASSERT(cuMemsetD8Async((CUdeviceptr) ptr, 0, size, stream));
}

void memsetBuffer(void *ptr, int seed, size_t size, CUstream stream, CopyType copyType, MemoryPurpose memoryPurpose) {
    if (copyType == COPY_TYPE_MULTICAST_LD_REDUCE || copyType == COPY_TYPE_CFT_MULTICAST_PULLRED) {
        memsetBuffer(ptr, seed, size, stream, MPIWrapper::getWorldRank(), MPIWrapper::getWorldSize());
    } else if (copyType == COPY_TYPE_MULTICAST_RED_ALL || copyType == COPY_TYPE_TMA_MULTICAST_RED_ALL || copyType == COPY_TYPE_CFT_MULTICAST_RED_ALL) {
        if (memoryPurpose == MemoryPurpose::MEMORY_SOURCE) {
            memsetBuffer(ptr, seed, size, stream, MPIWrapper::getWorldRank(), MPIWrapper::getWorldSize());
        } else {
            zeroOutBuffer(ptr, size, stream);
        }
    } else if (copyType == COPY_TYPE_MULTICAST_RED_SINGLE || copyType == COPY_TYPE_TMA_MULTICAST_RED_SINGLE || copyType == COPY_TYPE_CFT_MULTICAST_RED_SINGLE) {
        if (memoryPurpose == MemoryPurpose::MEMORY_SOURCE) {
            memsetBuffer(ptr, seed, size, stream, 0, 1);
        } else {
            zeroOutBuffer(ptr, size, stream);
        }
    } else if (isLatencyCopyType(copyType)) {
        pointerChaseFill(ptr, size, stream);
    } else {
        memsetBuffer(ptr, seed, size, stream, 0, 1);
    }
}

// Every thread verifies this many vectors per loop iteration, issuing all of their loads before it
// computes any expected value, so that enough reads are in flight to saturate the memory
constexpr unsigned int checkVectorsPerIteration = 4;

__device__ __forceinline__ bool equalVectors(uint4 a, uint4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

__device__ __noinline__ void reportMismatch(size_t vectorIndex, uint4 actual, uint4 expected, unsigned long long *errorCount) {
    uint actualWords[4] = {actual.x, actual.y, actual.z, actual.w};
    uint expectedWords[4] = {expected.x, expected.y, expected.z, expected.w};
    for (int word = 0; word < 4; word++) {
        if (actualWords[word] != expectedWords[word]) {
            unsigned long long byteOffset = vectorIndex * sizeof(uint4) + word * sizeof(uint);
            printf("Error found at byte offset %llu: expected %u but got %u\n", byteOffset, expectedWords[word], actualWords[word]);
            break;
        }
    }
    atomicAdd(errorCount, 1);
}

// Verifies a buffer that accumulated multiplier copies or reductions of a single allocation's pattern
template <PatternKind kind>
__global__ void patternCheckKernel(const uint4 *buffer, size_t vectorCount, int seed, uint multiplier, uint expectedConstant, unsigned long long *errorCount) {
    size_t threadId = blockDim.x * blockIdx.x + threadIdx.x;
    size_t totalThreadCount = gridDim.x * blockDim.x;

    curandStatePhilox4_32_10_t state;
    if constexpr (kind == PatternKind::PSEUDORANDOM) {
        curand_init(seed, threadId, 0, &state);
    }

    for (size_t i = threadId; i < vectorCount; i += checkVectorsPerIteration * totalThreadCount) {
        uint4 actual[checkVectorsPerIteration];
        #pragma unroll
        for (int j = 0; j < checkVectorsPerIteration; j++) {
            size_t index = i + j * totalThreadCount;
            if (index < vectorCount) {
                actual[j] = buffer[index];
            }
        }

        uint4 expected[checkVectorsPerIteration];
        bool mismatch = false;
        #pragma unroll
        for (int j = 0; j < checkVectorsPerIteration; j++) {
            size_t index = i + j * totalThreadCount;
            if (index < vectorCount) {
                if constexpr (kind == PatternKind::PSEUDORANDOM) {
                    uint4 value = curand4(&state);
                    // overflow for uint is well defined
                    expected[j] = make_uint4(value.x * multiplier, value.y * multiplier, value.z * multiplier, value.w * multiplier);
                } else {
                    expected[j] = make_uint4(expectedConstant, expectedConstant, expectedConstant, expectedConstant);
                }
                mismatch |= !equalVectors(actual[j], expected[j]);
            }
        }

        if (mismatch) {
            #pragma unroll
            for (int j = 0; j < checkVectorsPerIteration; j++) {
                size_t index = i + j * totalThreadCount;
                if (index < vectorCount && !equalVectors(actual[j], expected[j])) {
                    reportMismatch(index, actual[j], expected[j], errorCount);
                    break;
                }
            }
            // Only report one error per thread to avoid spamming prints
            return;
        }
    }
}

__global__ void groupPatternCheckKernel(uint* buffer, int seed, size_t bufferSize, unsigned long long *errorCount, int groupSize, int multiplier) {
    uint* originalBuffer = buffer;
    unsigned long long threadId = blockDim.x * blockIdx.x + threadIdx.x;
    size_t totalThreadCount = gridDim.x * blockDim.x;
    char* bufferEnd = ((char *) buffer) + bufferSize;
    buffer += threadId;

    curandStateXORWOW_t state;
    curand_init(seed, 0, threadId, &state);

    while ((char *) buffer < bufferEnd) {
        uint expectedValue = 0;

        for (int i = 0; i < groupSize; i++) {
            // overflow for uint is well defined
            expectedValue += curand(&state);
        }

        expectedValue *= multiplier;

        uint actualValue = *buffer;
        if (actualValue != expectedValue) {
            printf("Error found at byte offset %llu: expected %u but got %u\n", (char *) buffer - (char *) originalBuffer, expectedValue, actualValue);
            atomicAdd(errorCount, 1);
            // Only report one error per thread to avoid spamming prints
            break;
        }
        buffer += totalThreadCount;
    }
}

unsigned long long checkBuffer(void *ptr, int seed, size_t size, CUstream stream, int groupSize, int multiplier = 1) {
    // Cache the error count pointer to avoid reallocating it on every call
    // We can't use AllocationPool here because checkBuffer is not called uniconditionally by every single process
    // Otherwise the uniqueId of memory allocations would be different for each process, and the check would fail
    static unsigned long long *errorCount;
    if (errorCount == nullptr) {
        CU_ASSERT(cuMemAlloc((CUdeviceptr *) &errorCount, sizeof(*errorCount)));
    }
    CU_ASSERT(cuMemsetD8((CUdeviceptr) errorCount, 0, sizeof(*errorCount)));

    FillPattern fillPattern = NvLoom::getFillPattern();

    if (fillPattern == FILL_PATTERN_PSEUDORANDOM && groupSize > 1) {
        dim3 gridDim(groupFillCheckNumBlocks, 1, 1);
        dim3 blockDim(defaultNumThreadPerBlock, 1, 1);
        groupPatternCheckKernel<<<gridDim, blockDim, 0, stream>>>((uint *) ptr, seed, size, errorCount, groupSize, multiplier);
    } else {
        size_t vectorCount = getVectorCount(ptr, size);
        dim3 gridDim(fillCheckNumBlocks, 1, 1);
        dim3 blockDim(fillCheckNumThreadsPerBlock, 1, 1);
        if (fillPattern == FILL_PATTERN_PSEUDORANDOM) {
            patternCheckKernel<PatternKind::PSEUDORANDOM><<<gridDim, blockDim, 0, stream>>>((const uint4 *) ptr, vectorCount, seed, multiplier, 0, errorCount);
        } else {
            // overflow for uint is well defined
            uint expectedValue = getConstantFillValue(fillPattern, seed) * (uint) groupSize * (uint) multiplier;
            patternCheckKernel<PatternKind::CONSTANT><<<gridDim, blockDim, 0, stream>>>((const uint4 *) ptr, vectorCount, seed, multiplier, expectedValue, errorCount);
        }
    }
    CUDA_ASSERT(cudaPeekAtLastError());
    CU_ASSERT(cuStreamSynchronize(stream));

    unsigned long long errorCountCopy;
    CU_ASSERT(cuMemcpy((CUdeviceptr) &errorCountCopy, (CUdeviceptr) errorCount, sizeof(errorCountCopy)));

    return errorCountCopy;
}

unsigned long long checkBuffer(void *ptr, int seed, size_t size, CUstream stream, CopyType copyType, int iterations) {
    if (copyType == COPY_TYPE_MULTICAST_LD_REDUCE || copyType == COPY_TYPE_CFT_MULTICAST_PULLRED) {
        return checkBuffer(ptr, seed, size, stream, MPIWrapper::getWorldSize(), 1);
    } else if (copyType == COPY_TYPE_MULTICAST_RED_ALL || copyType == COPY_TYPE_TMA_MULTICAST_RED_ALL || copyType == COPY_TYPE_CFT_MULTICAST_RED_ALL) {
        return checkBuffer(ptr, seed, size, stream, MPIWrapper::getWorldSize(), iterations);
    } else if (copyType == COPY_TYPE_MULTICAST_RED_SINGLE || copyType == COPY_TYPE_TMA_MULTICAST_RED_SINGLE || copyType == COPY_TYPE_CFT_MULTICAST_RED_SINGLE) {
        return checkBuffer(ptr, seed, size, stream, 1, iterations);
    } else if (isLatencyCopyType(copyType)) {
        // Latency measurement is read-only, so there's nothing to verify
        return 0;
    } else {
        return checkBuffer(ptr, seed, size, stream, 1);
    }
}

__global__ void pointerChaseFillKernel(size_t* dst, size_t bufferSize) {
    unsigned long long threadId = blockDim.x * blockIdx.x + threadIdx.x;
    size_t totalThreadCount = gridDim.x * blockDim.x;
    char* dstEnd = ((char *) dst) + bufferSize;
    dst += threadId;

    while ((char *) dst < dstEnd) {
        *dst = LATENCY_JUMP_SIZE;
        dst += totalThreadCount;
    }
}

void pointerChaseFill(void *ptr, size_t size, CUstream stream) {
    dim3 gridDim(groupFillCheckNumBlocks, 1, 1);
    dim3 blockDim(defaultNumThreadPerBlock, 1, 1);
    pointerChaseFillKernel<<<gridDim, blockDim, 0, stream>>>((size_t *)ptr, size);
    CUDA_ASSERT(cudaPeekAtLastError());
}

__global__ void pointerChaseKernel(size_t* dst, unsigned long long iterations, size_t offset, int targetBlock) {
    if (cuda::ptx::get_sreg_smid() != targetBlock) {
        return;
    }

    size_t *ptr = (size_t *) ((char *) dst + offset);
    for (unsigned long long i = 0; i < iterations; i++) {
        ptr = (size_t *) ((char *) ptr + *ptr);
    }

    if (ptr == 0) {
        __trap();
    }
}

void pointerChase(CUdeviceptr ptr, size_t size, unsigned long long iterations, size_t previouslyExecutedIterations, int targetBlock, CUstream stream) {
    dim3 gridDim(NvLoom::getLocalMultiprocessorCount(), 1, 1);
    dim3 blockDim(1, 1, 1);
    pointerChaseKernel<<<gridDim, blockDim, 0, stream>>>((size_t *)ptr, iterations, previouslyExecutedIterations * LATENCY_JUMP_SIZE, targetBlock);
    CUDA_ASSERT(cudaPeekAtLastError());
}

#if CUDA_VERSION >= 13030
// CFT version of pointerChaseKernel: every hop fabric-gets the 16B unit at the current offset into shared memory
// and adds the jump it holds to the offset. Each get needs the result of the previous one, so they run one at a time.
__global__ void cftPointerChaseKernel(unsigned int srcLeId, size_t srcLeOffset, unsigned long long iterations, size_t offset, int targetBlock) {
#if __CUDA_ARCH__ >= 1000
    if (cuda::ptx::get_sreg_smid() != targetBlock) {
        return;
    }

    // A single 16B stage for the hop, followed by its barrier
    constexpr unsigned int hopSize = 16;
    __shared__ alignas(16) char smem_bytes[hopSize + CFT_BARRIER_SLOT_SIZE];
    size_t *hop = reinterpret_cast<size_t *>(smem_bytes);
    __mbarrier_t *fabricBar = cftBarrier(smem_bytes, hopSize, 1, 0);
    mbarrier_init_v1(fabricBar, 1);
    fence_proxy_async_shared_cta();

    for (unsigned long long i = 0; i < iterations; i++) {
        fabric_try_get(hop, srcLeId, /*srcDataOff=*/srcLeOffset + offset, hopSize, fabricBar);
        fabric_submit();
        __mbarrier_token_t getToken = fabric_arrive_expect_tx(fabricBar, hopSize);

        bool reportError = false;
        while (!fabric_try_wait_primary(fabricBar, getToken, &reportError)) {}
        if (reportError) {
            // The hop holds no valid jump, so the chase can't go on
            printf("CFT latency: fabric error reported at offset %llu (leId %u)\n", (unsigned long long) offset, srcLeId);
            __trap();
        }

        // The next get can't be issued before this read returns its offset, so it can't overwrite the hop early
        offset += *hop;
    }
#endif // __CUDA_ARCH__ >= 1000
}

void pointerChaseCFT(CUlogicalEndpointId srcEndpointId, size_t srcEndpointOffset, unsigned long long iterations, size_t previouslyExecutedIterations, int targetBlock, CUstream stream) {
    dim3 gridDim(NvLoom::getLocalMultiprocessorCount(), 1, 1);
    dim3 blockDim(1, 1, 1);
    cftPointerChaseKernel<<<gridDim, blockDim, 0, stream>>>((unsigned int) srcEndpointId, srcEndpointOffset, iterations,
                                                            previouslyExecutedIterations * LATENCY_JUMP_SIZE, targetBlock);
    CUDA_ASSERT(cudaPeekAtLastError());
}
#endif

__global__ void getSmIdsKernel(int* smIds) {
    smIds[blockIdx.x] = cuda::ptx::get_sreg_smid();
}

std::vector<int> getSmIds() {
    int smCount = NvLoom::getLocalMultiprocessorCount();

    std::vector<int> smIds(smCount);
    int *smIdsDevice;
    CU_ASSERT(cuMemAlloc((CUdeviceptr *) &smIdsDevice, sizeof(int) * smCount));
    CU_ASSERT(cuMemsetD8((CUdeviceptr) smIdsDevice, 0, sizeof(int) * smCount));

    dim3 gridDim(smCount, 1, 1);
    dim3 blockDim(1, 1, 1);
    getSmIdsKernel<<<gridDim, blockDim>>>(smIdsDevice);
    CUDA_ASSERT(cudaPeekAtLastError());
    CU_ASSERT(cuCtxSynchronize());

    CU_ASSERT(cuMemcpy((CUdeviceptr) smIds.data(), (CUdeviceptr) smIdsDevice, sizeof(int) * smCount));
    CU_ASSERT(cuMemFree((CUdeviceptr) smIdsDevice));

    std::sort(smIds.begin(), smIds.end());

    return smIds;
}

// This utility function has to be defined in a .cu file because it uses nvcc compiler macros
std::string getNvccVersion() {
    return std::to_string(__CUDACC_VER_MAJOR__) + "." + std::to_string(__CUDACC_VER_MINOR__);
}

bool tmaMulticastSupported() {
    return TMA_MULTICAST_SUPPORTED;
}

bool cftSupported() {
    return CFT_SUPPORTED;
}
