#pragma once

#include "../topk_select_common.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <thrust/functional.h>
#include <kerutils/device/device.cuh>
#include <cassert>
#include <climits>
#include <type_traits>

namespace topk_select_fp32::sampler {

using topk_select_common::census_key;
using topk_select_common::is_nan_bits;

constexpr uint64_t INVALID_PAIR = (uint64_t(0xff800000u) << 32) | uint32_t(INT_MAX);

__device__ __forceinline__ uint4 load_tail(const uint32_t* input, uint32_t column, uint32_t width) {
    constexpr uint32_t minus_infinity = 0xff800000u;
    if (column + 3 < width) return *reinterpret_cast<const uint4*>(input + column);
    return make_uint4(column < width ? input[column] : minus_infinity,
                      column + 1 < width ? input[column + 1] : minus_infinity,
                      column + 2 < width ? input[column + 2] : minus_infinity,
                      minus_infinity);
}

using topk_select_fp32::sampler_column;

// Also keep the column in the reduction so a tie picks one source value.
template<uint32_t Threads>
__device__ uint64_t best_below(const uint32_t* scores, uint32_t width, uint32_t limit) {
    using Reduction = cub::BlockReduce<uint64_t, Threads>;
    __shared__ typename Reduction::TempStorage storage;
    __shared__ uint64_t output;
    uint64_t best = 0;
    auto consider = [&](uint32_t raw, uint32_t col) {
        const uint32_t key = canonical_key_from_bits(raw);
        const uint64_t ranked = key < limit ? (uint64_t(key) << 32) | col : 0;
        best = ranked > best ? ranked : best;
    };
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const uint32_t end = width & ~3u;
    for (uint32_t col = 4u * threadIdx.x; col < end; col += 4u * Threads) {
        const uint4 raw = aligned ? *reinterpret_cast<const uint4*>(scores + col) :
            make_uint4(scores[col], scores[col + 1], scores[col + 2], scores[col + 3]);
        consider(raw.x, col);
        consider(raw.y, col + 1);
        consider(raw.z, col + 2);
        consider(raw.w, col + 3);
    }
    if (threadIdx.x < width - end) consider(scores[end + threadIdx.x], end + threadIdx.x);
    best = Reduction(storage).Reduce(best, thrust::maximum<uint64_t>());
    if (threadIdx.x == 0) {
        const uint32_t col = uint32_t(best);
        output = (uint64_t(scores[col]) << 32) | col;
    }
    __syncthreads();
    return output;
}

template<typename Index>
__device__ __forceinline__ void signal_nan(const TopkSelectArgs& args, uint32_t row) {
    if (threadIdx.x != 0) return;
    if (args.abort_when_nan_found) kerutils::trap();
    else static_cast<Index*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
}

struct RowScores {
    const uint32_t* scores;
    uint32_t width;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        for (uint32_t col = threadIdx.x; col < width; col += Threads) visit(scores[col], col);
    }
};

template<typename Reader>
struct SavedCandidates {
    Reader read;
    uint32_t size;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        for (uint32_t pos = threadIdx.x; pos < size; pos += Threads) {
            const uint64_t pair = read[pos];
            visit(uint32_t(pair >> 32), uint32_t(pair));
        }
    }
};

template<typename Mask, typename Column>
struct FlaggedCandidates {
    const uint32_t* scores;
    const Mask* flags;
    uint32_t words;
    Column column;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        for (uint32_t word = threadIdx.x; word < words; word += Threads) {
            for (uint32_t flags_left = flags[word]; flags_left; flags_left &= flags_left - 1) {
                const uint32_t col = column(word, __ffs(flags_left) - 1);
                visit(scores[col], col);
            }
        }
    }
};

template<typename Index, uint32_t Capacity>
struct ExactRecovery {
    static constexpr uint32_t THREADS = 512;
    static constexpr uint32_t ITEMS = Capacity / THREADS;
    using Sort = cub::BlockRadixSort<uint32_t, THREADS, ITEMS, uint32_t>;

    union Shared {
        struct {
            uint32_t bins[256];
            uint32_t prefix, rank, higher, ties;
            uint64_t pairs[Capacity];
        } select;
        typename Sort::TempStorage sort;
    };

    template<typename Pairs>
    __device__ __forceinline__ static void write_pairs(const TopkSelectArgs& args, Shared& shared,
                                                       uint32_t row, Pairs pairs) {
        if (!args.sorted_value) {
            for (uint32_t pos = threadIdx.x; pos < args.topk; pos += THREADS) {
                const uint64_t pair = pairs(pos);
                write_value_index<Index>(args, row, pos, uint32_t(pair), uint32_t(pair >> 32));
            }
            __syncthreads();
            return;
        }
        uint32_t keys[ITEMS], indices[ITEMS];
        #pragma unroll
        for (uint32_t j = 0; j < ITEMS; ++j) {
            const uint32_t pos = threadIdx.x + j * THREADS;
            const uint64_t pair = pos < args.topk ? pairs(pos) : INVALID_PAIR;
            keys[j] = pos < args.topk ? ordered_key_from_bits(uint32_t(pair >> 32)) : 0;
            indices[j] = uint32_t(pair);
        }
        __syncthreads();
        Sort(shared.sort).SortDescendingBlockedToStriped(keys, indices);
        #pragma unroll
        for (uint32_t j = 0; j < ITEMS; ++j) {
            const uint32_t pos = threadIdx.x + j * THREADS;
            if (pos < args.topk) {
                const uint32_t key = keys[j];
                const uint32_t raw = key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu);
                write_value_index<Index>(args, row, pos, indices[j], raw);
            }
        }
        __syncthreads();
    }

    template<typename Candidates>
    __device__ __forceinline__ static void select(const TopkSelectArgs& args, Shared& shared,
                                                   uint32_t row, const Candidates& candidates) {
        auto& state = shared.select;
        if (threadIdx.x == 0) {
            state.prefix = 0;
            state.rank = args.topk;
            state.higher = 0;
            state.ties = 0;
        }
        __syncthreads();
        uint32_t prefix_mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            const uint32_t prefix = state.prefix;
            if (threadIdx.x < 256) state.bins[threadIdx.x] = 0;
            __syncthreads();
            candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
                const uint32_t key = canonical_key_from_bits(bits);
                if ((key & prefix_mask) == prefix) {
                    const uint32_t digit = (key >> shift) & 255u;
                    const uint32_t peers = __match_any_sync(__activemask(), digit);
                    if ((threadIdx.x & 31u) == uint32_t(__ffs(peers) - 1))
                        atomicAdd(&state.bins[digit], __popc(peers));
                }
            });
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t rank = state.rank;
                uint32_t digit = 255;
                while (rank > state.bins[digit]) rank -= state.bins[digit--];
                state.prefix |= digit << shift;
                state.rank = rank;
            }
            prefix_mask |= 255u << shift;
            __syncthreads();
        }

        const uint32_t threshold = state.prefix;
        const uint32_t above = args.topk - state.rank;
        const uint32_t ties = state.rank;
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t col) {
            const uint32_t key = canonical_key_from_bits(bits);
            const uint64_t pair = (uint64_t(bits) << 32) | col;
            if (key > threshold) {
                const uint32_t pos = atomicAdd(&state.higher, 1u);
                state.pairs[pos] = pair;
            } else if (key == threshold) {
                const uint32_t pos = atomicAdd(&state.ties, 1u);
                if (pos < ties) state.pairs[above + pos] = pair;
            }
        });
        __syncthreads();
        write_pairs(args, shared, row, [&](uint32_t pos) { return state.pairs[pos]; });
    }
};

}  // namespace topk_select_fp32::sampler

namespace topk_select_fp32::small_k {

using sampler::load_tail;

struct Candidate { uint32_t key, bits, index; };
constexpr Candidate INVALID{0, 0xff800000u, INT_MAX};
constexpr uint32_t FULL = 0xffffffffu;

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
            uint4 word = load_tail(input, column, args.vocab_size);
            bits[r * 4] = word.x;
            bits[r * 4 + 1] = word.y;
            bits[r * 4 + 2] = word.z;
            bits[r * 4 + 3] = word.w;
        }
        uint32_t threshold = max(top[4].key, floor), hits = 0;
        #pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            largest = max(largest, bits[i] & 0x7fffffffu);
            keys[i] = ordered_key_from_bits(bits[i]);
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
            insert(top, Candidate{canonical_key_from_bits(value), value, base - lane * 4 + source * 4 + item / 4 * STEP + item % 4});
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
        sampler::signal_nan<Index>(args, row);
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

template<typename Index>
__global__ __launch_bounds__(1024) void warp_small_topk(TopkSelectArgs args) {
    constexpr uint32_t THREADS = 1024;
    __shared__ Candidate partial[THREADS / 32][32];
    const uint32_t row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    // Each lane owns one rank in its warp's descending list.
    Candidate local = INVALID;
    uint32_t cutoff = 0;
    bool has_nan = false;
    for (uint32_t column = threadIdx.x; column - lane < args.vocab_size; column += THREADS) {
        const bool valid = column < args.vocab_size;
        const uint32_t raw = valid ? scores[column] : INVALID.bits;
        has_nan |= valid && sampler::is_nan_bits(raw);
        const uint32_t key = valid ? canonical_key_from_bits(raw) : 0;
        bool active = key > cutoff;
        while (__any_sync(FULL, active)) {
            uint32_t highest = active ? key : 0;
            #pragma unroll
            for (uint32_t delta = 16; delta; delta >>= 1)
                highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
            const uint32_t origin = __ffs(__ballot_sync(FULL, active && key == highest)) - 1;
            const uint32_t incoming_raw = __shfl_sync(FULL, raw, origin);
            const uint32_t incoming_col = __shfl_sync(FULL, column, origin);
            const Candidate previous{__shfl_up_sync(FULL, local.key, 1),
                                     __shfl_up_sync(FULL, local.bits, 1),
                                     __shfl_up_sync(FULL, local.index, 1)};
            if (highest > local.key) {
                if (!lane || highest <= previous.key) local = {highest, incoming_raw, incoming_col};
                else local = previous;
            }
            cutoff = __shfl_sync(FULL, local.key, args.topk - 1);
            active &= lane != origin && key > cutoff;
        }
    }
    partial[warp][lane] = local;
    if (__syncthreads_or(has_nan)) {
        sampler::signal_nan<Index>(args, row);
        return;
    }
    if (warp != 0) return;

    uint32_t cursor = 0;
    Candidate head = partial[lane][0];
    for (uint32_t rank = 0; rank < args.topk; ++rank) {
        uint32_t highest = head.key;
        #pragma unroll
        for (uint32_t delta = 16; delta; delta >>= 1)
            highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
        const uint32_t winner = __ffs(__ballot_sync(FULL, head.key == highest)) - 1;
        const uint32_t bits = __shfl_sync(FULL, head.bits, winner);
        const uint32_t index = __shfl_sync(FULL, head.index, winner);
        if (lane == 0) write_value_index<Index>(args, row, rank, index, bits);
        if (lane == winner) {
            ++cursor;
            head = cursor < args.topk ? partial[lane][cursor] : INVALID;
        }
    }
}

}  // namespace topk_select_fp32::small_k

