#pragma once

#include <cstddef>
#include <cstdint>
#include <hggc_runtime.h>
#include <hggc_pipeline_primitives.h>

template<typename T>
__device__ __forceinline__ T warp_level_inclusive_prefix_sum(T x) {
    static_assert(sizeof(T) == 4);
    #pragma unroll
    for (uint32_t i = 1; i <= 16; i <<= 1) {
        asm volatile (
            "{\n"
            ".reg .pred p;\n"
            ".reg .b32 t;\n"
            "ppu.shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff;\n"
            "@p ppu.add.u32 %0, %0, t;\n"
            "}\n"
            : "+r"(x)
            : "r"(i)
        );
    }
    return x;
}

template<typename T>
__device__ __forceinline__ T warp_level_exclusive_prefix_sum(T x) {
    T inclusive_prefix_sum = warp_level_inclusive_prefix_sum(x);
    return inclusive_prefix_sum - x;
}

template<typename T>
__device__ __forceinline__ T warp_level_inclusive_suffix_sum(T x) {
    static_assert(sizeof(T) == 4);
    #pragma unroll
    for (uint32_t i = 1; i <= 16; i <<= 1) {
        asm volatile (
            "{\n"
            ".reg .pred p;\n"
            ".reg .b32 t;\n"
            "ppu.shfl.sync.down.b32 t|p, %0, %1, 31, 0xffffffff;\n"
            "@p ppu.add.u32 %0, %0, t;\n"
            "}\n"
            : "+r"(x)
            : "r"(i)
        );
    }
    return x;
}

template<typename T>
__device__ __forceinline__ T warp_level_exclusive_suffix_sum(T x) {
    T inclusive_suffix_sum = warp_level_inclusive_suffix_sum(x);
    return inclusive_suffix_sum - x;
}

namespace topk_select_common {

struct Prefix { uint32_t exclusive, total; };

template<bool SYNC_AFTER = true, size_t NUM_WARPS>
__device__ __forceinline__ Prefix block_prefix(uint32_t (&warp_cnt)[NUM_WARPS], uint32_t value) {
    static_assert(NUM_WARPS <= 32);
    uint32_t lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    uint32_t inclusive = warp_level_inclusive_prefix_sum(value);
    if (lane == 31) warp_cnt[warp] = inclusive;
    __syncthreads();
    uint32_t warp_value = lane < NUM_WARPS ? warp_cnt[lane] : 0u;
    uint32_t warp_scan = warp_level_inclusive_prefix_sum(warp_value);
    uint32_t before = __shfl_sync(0xffffffffu, warp_scan, warp ? warp - 1 : 0);
    Prefix result{inclusive - value + (warp ? before : 0u),
                  __shfl_sync(0xffffffffu, warp_scan, NUM_WARPS - 1)};
    if constexpr (SYNC_AFTER) __syncthreads();
    return result;
}

#if defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__) && \
    (__HGGCCC_VER_MAJOR__ > 2 || (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3)) && \
    defined(__has_include) && __has_include(<sail/cooperative_groups.h>)
#define DEEPSELECT_USE_HGGC_PIPELINE_API 1
#else
#define DEEPSELECT_USE_HGGC_PIPELINE_API 0
#endif

template<size_t BYTES>
__device__ __forceinline__ void copy_async(void* dst, const void* src) {
    static_assert(BYTES == 4 || BYTES == 16);
#if DEEPSELECT_USE_HGGC_PIPELINE_API
    __hggc_pipeline_memcpy_async(dst, src, BYTES);
#else
    __pipeline_memcpy_async(dst, src, BYTES);
#endif
}

__device__ __forceinline__ void arrive_copy(__mbarrier_t* bar) {
    // Native async arrival adds pending work; the ordinary lane arrival closes this phase.
#if DEEPSELECT_USE_HGGC_PIPELINE_API
    __hggc_pipeline_arrive_on(bar);
    __hggc_mbarrier_arrive(bar);
#else
    __pipeline_arrive_on(bar);
    __mbarrier_arrive(bar);
#endif
}

__device__ __forceinline__ void wait_full(__mbarrier_t* bar, uint32_t phase) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{ .reg .pred done; wait_loop: "
        "ppu.mbarrier.test_wait.parity.shared.b64 done, [%0], %1; "
        "@!done ppu.bra wait_loop; }"
        :: "r"(addr), "r"(phase & 1u) : "memory");
}

struct alignas(8) pipeline_bar_t {
    __mbarrier_t state;

    __device__ __forceinline__ void init(uint32_t count) {
#if DEEPSELECT_USE_HGGC_PIPELINE_API
        __hggc_mbarrier_init(&state, count);
#else
        __mbarrier_init(&state, count);
#endif
    }
};
static_assert(sizeof(pipeline_bar_t) == sizeof(__mbarrier_t));

#undef DEEPSELECT_USE_HGGC_PIPELINE_API

}
