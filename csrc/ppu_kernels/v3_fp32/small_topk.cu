#include "structs.h"
#include "general_topk_common.cuh"
#include "ppu_kernels/bit_utils.cuh"
#include <cassert>
#include <climits>
#include <stdexcept>

namespace topk_select_fp32::small_k {

using topk_select_common::key_from_bits;

struct Candidate { uint32_t key, bits, index; };
constexpr Candidate INVALID{0, 0xff800000u, INT_MAX};
constexpr uint32_t FULL = 0xffffffffu;

// key_from_bits without merging -0 into +0; strict tests against normalized keys are unchanged.
__device__ __forceinline__ uint32_t order_key(uint32_t bits) {
    return bits ^ (uint32_t(int32_t(bits) >> 31) | 0x80000000u);
}

__device__ __forceinline__ void insert(Candidate (&top)[5], Candidate incoming) {
    #pragma unroll
    for (uint32_t i = 0; i < 5; ++i) {
        if (incoming.key > top[i].key) {
            Candidate previous = top[i];
            top[i] = incoming;
            incoming = previous;
        }
    }
}

__device__ __forceinline__ Candidate warp_pop(Candidate (&values)[5]) {
    uint32_t key = values[0].key, index = values[0].index;
    #pragma unroll
    for (uint32_t delta = 16; delta; delta >>= 1) {
        uint32_t other_key = __shfl_xor_sync(FULL, key, delta);
        uint32_t other_index = __shfl_xor_sync(FULL, index, delta);
        if (other_key > key || (other_key == key && other_index < index)) {
            key = other_key;
            index = other_index;
        }
    }
    uint32_t winners = __ballot_sync(FULL, values[0].index == index);
    uint32_t bits = __shfl_sync(FULL, values[0].bits, __ffs(winners) - 1);
    if (values[0].index == index) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) values[i] = values[i + 1];
        values[4] = INVALID;
    }
    return Candidate{key, bits, index};
}

// A replicated warp Top5 limits each load batch to at most five insertions.
template<typename Index, uint32_t THREADS, uint32_t UNROLL>
__global__ __launch_bounds__(THREADS) void top5_kernel(TopkSelectArgs args) {
    constexpr uint32_t WARPS = THREADS / 32, STEP = THREADS * 4, ITEMS = UNROLL * 4;
    static_assert(THREADS % 32 == 0 && WARPS <= 32);
    __shared__ Candidate partial[WARPS][5];
    Candidate top[5];
    #pragma unroll
    for (uint32_t i = 0; i < 5; ++i) top[i] = INVALID;
    uint32_t row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint32_t* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    uint32_t largest = 0;
    auto batch = [&](uint32_t base, uint32_t floor) {
        uint32_t bits[ITEMS], keys[ITEMS];
        #pragma unroll
        for (uint32_t r = 0; r < UNROLL; ++r) {
            uint32_t column = base + r * STEP;
            uint4 word = column < args.vocab_size ? *reinterpret_cast<const uint4*>(input + column)
                                                  : make_uint4(0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u);
            bits[r * 4] = word.x;
            bits[r * 4 + 1] = word.y;
            bits[r * 4 + 2] = word.z;
            bits[r * 4 + 3] = word.w;
        }
        uint32_t threshold = max(top[4].key, floor), hits = 0;
        #pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            largest = max(largest, bits[i] & 0x7fffffffu);
            keys[i] = order_key(bits[i]);
            hits |= uint32_t(keys[i] > threshold) << i;
        }
        while (__any_sync(FULL, hits)) {
            uint32_t best = 0, slot = 0, value = 0;
            #pragma unroll
            for (uint32_t i = 0; i < ITEMS; ++i) {
                if (((hits >> i) & 1u) && keys[i] > best) {
                    best = keys[i];
                    slot = i;
                    value = bits[i];
                }
            }
            uint32_t chosen = best;
            #pragma unroll
            for (uint32_t delta = 16; delta; delta >>= 1) chosen = max(chosen, __shfl_xor_sync(FULL, chosen, delta));
            uint32_t source = __ffs(__ballot_sync(FULL, best == chosen)) - 1;
            value = __shfl_sync(FULL, value, source);
            uint32_t item = __shfl_sync(FULL, slot, source);
            if (lane == source) hits &= ~(1u << slot);
            insert(top, Candidate{key_from_bits(value), value, base - lane * 4 + source * 4 + item / 4 * STEP + item % 4});
            threshold = max(top[4].key, floor);
            #pragma unroll
            for (uint32_t i = 0; i < ITEMS; ++i)
                if (keys[i] <= threshold) hits &= ~(1u << i);
        }
    };
    // The sample's exact Top5 remains in the warp lists, making its fifth key a safe floor.
    batch(threadIdx.x * 4, 0);
    if (lane == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < 5; ++i) partial[warp][i] = top[i];
    }
    __syncthreads();
    Candidate sample[5];
    #pragma unroll
    for (uint32_t i = 0; i < 5; ++i) sample[i] = lane < WARPS ? partial[lane][i] : INVALID;
    uint32_t floor = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 5; ++i) floor = warp_pop(sample).key;
    __syncthreads();
    // Tail loads are masked, but every lane must participate in the warp collectives.
    for (uint32_t base = threadIdx.x * 4 + STEP * UNROLL; base - lane * 4 < args.vocab_size; base += STEP * UNROLL)
        batch(base, floor);
    if (lane == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < 5; ++i) partial[warp][i] = top[i];
    }
    if (__syncthreads_or(largest > 0x7f800000u)) {
        if (threadIdx.x == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else (static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch)[0] = 0x3f3f3f3f;
        }
        return;
    }
    if (warp == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < 5; ++i) top[i] = lane < WARPS ? partial[lane][i] : INVALID;
        int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
        Index* indices = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        uint32_t* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
        #pragma unroll
        for (uint32_t i = 0; i < 5; ++i) {
            Candidate selected = warp_pop(top);
            if (lane == 0) {
                write_value_index(indices, values, i, selected.index, selected.bits, offset);
            }
        }
    }
}

}  // namespace topk_select_fp32::small_k

namespace topk_select_fp32 {

template<typename Index>
void launch_small_topk(const TopkSelectArgs& args) {
    small_k::top5_kernel<Index, 1024, 2><<<args.batch_size, 1024, 0, args.stream>>>(args);
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

template void launch_small_topk<int32_t>(const TopkSelectArgs& args);
template void launch_small_topk<int64_t>(const TopkSelectArgs& args);

}  // namespace topk_select_fp32
