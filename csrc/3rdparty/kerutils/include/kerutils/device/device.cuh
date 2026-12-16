#pragma once

#include <cstdint>
#include <type_traits>
#include "kerutils/common/common.h"


namespace kerutils {

#if defined(__HGGC_ARCH__)
inline constexpr unsigned kDeviceArch = __HGGC_ARCH__;
#else
inline constexpr unsigned kDeviceArch = 0;
#endif

__device__ __forceinline__ uint32_t shared_address(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one() {
    return (threadIdx.x % warpSize) == (__ffs(__activemask()) - 1);
}

__device__ __forceinline__
void trap() {
    asm volatile("ppu.trap;\n");
}

__device__ __forceinline__
void st_shared(void* ptr, __int128_t val) {
    asm volatile("ppu.st.shared.b128 [%0], %1;" :: "r"(ku::shared_address(ptr)), "q"(val));
}

__device__ __forceinline__
void st_shared(void* ptr, float4 val) {
    st_shared(ptr, *(__int128_t*)&val);
}

__device__ __forceinline__
__int128_t ld_shared(const void* ptr) {
    __int128_t val;
    asm volatile("ppu.ld.shared.b128 %0, [%1];" : "=q"(val) : "r"(ku::shared_address(ptr)));
    return val;
}

} // namespace kerutils

#define KU_LDG_128(global_addr, result, NC_STR, L1_CACHE_HINT_STR, L2_PREFETCH_SIZE_STR) \
    { \
        static_assert(std::is_pointer_v<decltype(global_addr)> || std::is_array_v<decltype(global_addr)>, "`global_addr` must be a pointer"); \
        static_assert(std::is_pointer_v<decltype(result)> || std::is_array_v<decltype(result)>, "`result` must be a pointer"); \
        uint64_t* result_as_uint64_ptr = (uint64_t*)(result); \
        asm volatile( \
            "ppu.ld.global" NC_STR ".L1::" L1_CACHE_HINT_STR ".L2::" L2_PREFETCH_SIZE_STR ".v2.u64 {%0, %1}, [%2];\n" \
            : "=l"(result_as_uint64_ptr[0]), "=l"(result_as_uint64_ptr[1]) \
            : "l"(global_addr) \
        ); \
    }

#define KU_STG_128(global_addr, src, L1_CACHE_HINT_STR, L2_CACHE_HINT_STR) \
    { \
        static_assert(std::is_pointer_v<decltype(global_addr)> || std::is_array_v<decltype(global_addr)>, "`global_addr` must be a pointer"); \
        static_assert(std::is_pointer_v<decltype(src)> || std::is_array_v<decltype(src)>, "`src` must be a pointer"); \
        uint64_t const* src_as_uint64_ptr = (uint64_t const*)(src); \
        asm volatile( \
            "ppu.st.global.L1::" L1_CACHE_HINT_STR L2_CACHE_HINT_STR ".v2.u64 [%0], {%1, %2};\n" \
            : \
            : "l"(global_addr), "l"(src_as_uint64_ptr[0]), "l"(src_as_uint64_ptr[1]) \
        ); \
    }
