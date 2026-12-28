#pragma once

#include <cstdint>
#include <hggc_bf16.h>

namespace topk_select_common {

__device__ __forceinline__
uint32_t bf16x2_to_u32(const ppu_bfloat162 &v) {
    static_assert(sizeof(ppu_bfloat162) == sizeof(uint32_t));
    return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__
ppu_bfloat16 u16_to_bf16(uint16_t u) {
    static_assert(sizeof(ppu_bfloat16) == sizeof(uint16_t));
    ppu_bfloat16 v;
    *reinterpret_cast<uint16_t *>(&v) = u;
    return v;
}

__device__ __forceinline__
ppu_bfloat162 u32_to_bf16x2(uint32_t u) {
    static_assert(sizeof(ppu_bfloat162) == sizeof(uint32_t));
    ppu_bfloat162 v;
    *reinterpret_cast<uint32_t *>(&v) = u;
    return v;
}

// Convert two packed BF16 values to unsigned sort keys.
__device__ __forceinline__
uint32_t distort_x2(uint32_t packed) {
    uint32_t keys;
    asm volatile (
        "{"
        ".reg .u32 mask;"
        "ppu.prmt.b32 mask, %1, 0, 0xbb99;"
        "ppu.or.b32 mask, mask, 0x80008000;"
        "ppu.xor.b32 %0, mask, %1;"
        "}"
        : "=r"(keys)
        : "r"(packed)
    );
    return keys;
}

__device__ __forceinline__
uint16_t un_distort(uint16_t key) {
    return key ^ ((key & 0x8000) ? 0x8000 : 0xffff);
}

__device__ __forceinline__ bool is_nan_bits(uint32_t bits) {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}
// Integer keys preserve subnormals under FTZ; only the comparison key merges signed zero.
__device__ __forceinline__ uint32_t key_from_bits(uint32_t bits) {
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}
__device__ __forceinline__ uint32_t census_key(uint32_t bits) {
    return key_from_bits(is_nan_bits(bits) ? 0xff800000u : bits);
}

}
