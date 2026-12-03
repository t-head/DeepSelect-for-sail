#pragma once

#include "structs.h"

namespace topk_select_fp32 {

template<uint32_t SHIFT, uint32_t MASK, uint32_t PAIR = 0>
__device__ __forceinline__ void transpose_stage(uint32_t (&values)[32]) {
    constexpr uint32_t low = (PAIR / SHIFT) * (2 * SHIFT) + PAIR % SHIFT;
    uint32_t t = ((values[low] >> SHIFT) ^ values[low + SHIFT]) & MASK;
    values[low] ^= t << SHIFT;
    values[low + SHIFT] ^= t;
    if constexpr (PAIR < 15) transpose_stage<SHIFT, MASK, PAIR + 1>(values);
}

__device__ __forceinline__ void transpose_radix_keys(uint32_t (&values)[32]) {
    transpose_stage<16, 0x0000ffffu>(values);
    transpose_stage<8, 0x00ff00ffu>(values);
    transpose_stage<4, 0x0f0f0f0fu>(values);
    transpose_stage<2, 0x33333333u>(values);
    transpose_stage<1, 0x55555555u>(values);
}

__device__ __forceinline__ bool candidate_count_valid(uint32_t count, uint32_t k, uint32_t capacity) {
    return count >= k && count <= capacity;
}

template<typename Index, uint32_t THREADS>
__device__ __forceinline__ void write_short_indices(Index* output, uint32_t k, uint32_t length,
                                                  int offset, int fill) {
    for (uint32_t i = threadIdx.x; i < k; i += THREADS) {
        if constexpr (sizeof(Index) == 4)
            output[i] = i < length ? Index(i + uint32_t(offset)) : Index(fill);
        else
            output[i] = i < length ? Index(i) + offset : Index(fill);
    }
}

template<typename Index>
__device__ __forceinline__ void write_value_index(Index* indices, uint32_t* values, uint32_t position,
                                                 uint32_t index, uint32_t bits, int64_t offset) {
    indices[position] = Index(int64_t(index) + offset);
    values[position] = bits;
}

template<typename Index>
__device__ __forceinline__ void write_value_index(const TopkSelectArgs& args, uint32_t row,
                                                 uint32_t position, uint32_t index, uint32_t bits) {
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    auto* indices = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    write_value_index(indices, values, position, index, bits, offset);
}

}  // namespace topk_select_fp32
