#pragma once

#include "../topk_arch_traits.cuh"
#include "../topk_select_common.cuh"
#include "../topk_select_public.cuh"
#include "ppu_kernels/utils.cuh"

#include <cub/block/block_radix_sort.cuh>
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

__device__ __forceinline__ void signal_nan(const TopkSelectArgs& args, uint32_t row, uint32_t out_index_bytes) {
    if (threadIdx.x != 0) return;
    if (args.abort_when_nan_found) {
        kerutils::trap();
    } else if (out_index_bytes == 8u) {
        static_cast<int64_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
    } else {
        static_cast<int32_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
    }
}

__device__ __forceinline__ void write_value_index_ptr(
    void* indices, uint32_t* values, uint32_t pos, uint32_t col, uint32_t bits,
    int64_t offset, uint32_t out_index_bytes) {
    if (out_index_bytes == 8u) {
        static_cast<int64_t*>(indices)[pos] = int64_t(col) + offset;
    } else {
        static_cast<int32_t*>(indices)[pos] = int32_t(int64_t(col) + offset);
    }
    values[pos] = bits;
}

__device__ __forceinline__ void write_value_index_dyn(
    const TopkSelectArgs& args, uint32_t row, uint32_t pos, uint32_t col, uint32_t bits,
    uint32_t out_index_bytes) {
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    if (out_index_bytes == 8u) {
        auto* indices = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        indices[pos] = int64_t(col) + offset;
    } else {
        auto* indices = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        indices[pos] = int32_t(int64_t(col) + offset);
    }
    values[pos] = bits;
}

struct RowScores {
    const uint32_t* scores;
    uint32_t width;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
        const uint32_t vec_end = aligned ? (width & ~3u) : 0u;
        for (uint32_t col = 4u * threadIdx.x; col < vec_end; col += 4u * Threads) {
            const uint4 v = *reinterpret_cast<const uint4*>(scores + col);
            visit(v.x, col);
            visit(v.y, col + 1);
            visit(v.z, col + 2);
            visit(v.w, col + 3);
        }
        for (uint32_t col = vec_end + threadIdx.x; col < width; col += Threads) visit(scores[col], col);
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

struct LowVgprRecovery {
    static constexpr uint32_t THREADS = 512;
    static constexpr uint32_t WARPS = THREADS / 32;

    struct Shared {
        uint32_t bins[4096];
        uint32_t warp_cnt[WARPS];
        uint32_t prefix, rank, higher, ties;
        uint32_t min_k, max_k, threshold;
    };

    template<uint32_t NumBins>
    __device__ __forceinline__ static void find_bin_desc(Shared& shared, uint32_t shift) {
        constexpr uint32_t PER_THREAD = NumBins / THREADS;
        const uint32_t tid = threadIdx.x;
        const uint32_t cur_rank = shared.rank;
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < PER_THREAD; ++j) {
            sum += shared.bins[NumBins - 1u - (tid * PER_THREAD + j)];
        }
        const auto p = topk_select_common::block_prefix(shared.warp_cnt, sum);
        if (p.exclusive < cur_rank && cur_rank <= p.exclusive + sum) {
            uint32_t rem = cur_rank - p.exclusive;
            #pragma unroll
            for (uint32_t j = 0u; j < PER_THREAD; ++j) {
                const uint32_t d = NumBins - 1u - (tid * PER_THREAD + j);
                const uint32_t c = shared.bins[d];
                if (rem <= c) {
                    shared.prefix |= d << shift;
                    shared.rank = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    __device__ __forceinline__ static void sort_and_emit(
        const TopkSelectArgs& args, Shared& shared, uint32_t row, uint32_t out_index_bytes,
        uint64_t* buf0, uint64_t* buf1) {
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t k = args.topk;
        const uint32_t chunk = (k + WARPS - 1u) / WARPS;
        const uint32_t w_begin = min(warp * chunk, k);
        const uint32_t w_end = min(w_begin + chunk, k);
        uint32_t* my_hist = shared.bins + warp * 256u;

        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t shift = pass * 8u;
            const uint64_t* src = (pass & 1u) ? buf1 : buf0;
            uint64_t* dst = (pass & 1u) ? buf0 : buf1;
            for (uint32_t i = tid; i < 4096u; i += THREADS) shared.bins[i] = 0u;
            __syncthreads();
            for (uint32_t i = w_begin + lane; i < w_end; i += 32u) {
                const uint32_t d = 255u - ((uint32_t(src[i] >> 32) >> shift) & 255u);
                atomicAdd(&my_hist[d], 1u);
            }
            __syncthreads();
            uint32_t total_d = 0u;
            if (tid < 256u) {
                #pragma unroll
                for (uint32_t w = 0u; w < WARPS; ++w) total_d += shared.bins[w * 256u + tid];
            }
            const auto p = topk_select_common::block_prefix(shared.warp_cnt, total_d);
            if (tid < 256u) {
                uint32_t cur = p.exclusive;
                #pragma unroll
                for (uint32_t w = 0u; w < WARPS; ++w) {
                    const uint32_t c = shared.bins[w * 256u + tid];
                    shared.bins[w * 256u + tid] = cur;
                    cur += c;
                }
            }
            __syncthreads();
            for (uint32_t base = w_begin; base < w_end; base += 32u) {
                const uint32_t idx = base + lane;
                const bool active = idx < w_end;
                const uint64_t pair = active ? src[idx] : 0ull;
                const uint32_t d = active ? (255u - ((uint32_t(pair >> 32) >> shift) & 255u)) : 0u;
                uint32_t todo = __ballot_sync(0xffffffffu, active);
                while (todo) {
                    const int leader = __ffs(todo) - 1;
                    const uint32_t ld = __shfl_sync(0xffffffffu, d, leader);
                    const uint32_t eq = todo & __ballot_sync(0xffffffffu, active && d == ld);
                    const uint32_t rk = __popc(eq & ((1u << lane) - 1u));
                    uint32_t pos_base = 0u;
                    if (int(lane) == leader) {
                        pos_base = my_hist[ld];
                        my_hist[ld] = pos_base + __popc(eq);
                    }
                    pos_base = __shfl_sync(0xffffffffu, pos_base, leader);
                    if (active && d == ld) dst[pos_base + rk] = pair;
                    todo &= ~eq;
                }
            }
            __syncthreads();
        }
        for (uint32_t pos = tid; pos < k; pos += THREADS) {
            const uint64_t pair = buf0[pos];
            const uint32_t key = uint32_t(pair >> 32);
            const uint32_t raw = key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu);
            write_value_index_dyn(args, row, pos, uint32_t(pair), raw, out_index_bytes);
        }
        __syncthreads();
    }

    template<typename Candidates>
    __device__ __forceinline__ static void select(const TopkSelectArgs& args, Shared& shared,
                                                  uint32_t row, uint32_t out_index_bytes,
                                                  const Candidates& candidates,
                                                  uint64_t* buf0, uint64_t* buf1) {
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;
        if (tid == 0u) {
            shared.prefix = 0u;
            shared.rank = args.topk;
            shared.higher = 0u;
            shared.ties = 0u;
            shared.min_k = 0xffffffffu;
            shared.max_k = 0u;
            shared.threshold = 0u;
        }
        for (uint32_t i = tid; i < 4096u; i += THREADS) shared.bins[i] = 0u;
        __syncthreads();

        // Pass 1: 12-bit coarse histogram (4096 bins).
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
            const uint32_t key = canonical_key_from_bits(bits);
            atomicAdd(&shared.bins[key >> 20], 1u);
        });
        __syncthreads();
        find_bin_desc<4096u>(shared, 20u);

        // Pass 2: 10-bit mid histogram + [min_k, max_k] early exit for ties.
        const uint32_t prefix0 = shared.prefix;
        for (uint32_t i = tid; i < 1024u; i += THREADS) shared.bins[i] = 0u;
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
            const uint32_t key = canonical_key_from_bits(bits);
            if ((key & 0xfff00000u) == prefix0) {
                atomicAdd(&shared.bins[(key >> 10) & 1023u], 1u);
                lmin = min(lmin, key);
                lmax = max(lmax, key);
            }
        });
        #pragma unroll
        for (uint32_t delta = 16u; delta; delta >>= 1) {
            lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, delta));
            lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, delta));
        }
        if (lane == 0u && lmin <= lmax) {
            atomicMin(&shared.min_k, lmin);
            atomicMax(&shared.max_k, lmax);
        }
        __syncthreads();

        if (shared.min_k == shared.max_k) {
            if (tid == 0u) shared.threshold = shared.min_k;
            __syncthreads();
        } else {
            find_bin_desc<1024u>(shared, 10u);
            const uint32_t prefix1 = shared.prefix;
            for (uint32_t i = tid; i < 1024u; i += THREADS) shared.bins[i] = 0u;
            __syncthreads();
            candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
                const uint32_t key = canonical_key_from_bits(bits);
                if ((key & 0xfffffc00u) == prefix1) {
                    atomicAdd(&shared.bins[key & 1023u], 1u);
                }
            });
            __syncthreads();
            find_bin_desc<1024u>(shared, 0u);
            if (tid == 0u) shared.threshold = shared.prefix;
            __syncthreads();
        }

        const uint32_t threshold = shared.threshold;
        const uint32_t above = args.topk - shared.rank;
        const uint32_t ties = shared.rank;
        if (!args.sorted_value) {
            candidates.template visit<THREADS>([&](uint32_t bits, uint32_t col) {
                const uint32_t key = canonical_key_from_bits(bits);
                if (key > threshold) {
                    const uint32_t pos = atomicAdd(&shared.higher, 1u);
                    write_value_index_dyn(args, row, pos, col, bits, out_index_bytes);
                } else if (key == threshold) {
                    const uint32_t pos = atomicAdd(&shared.ties, 1u);
                    if (pos < ties) write_value_index_dyn(args, row, above + pos, col, bits, out_index_bytes);
                }
            });
            __syncthreads();
            return;
        }
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t col) {
            const uint32_t key = canonical_key_from_bits(bits);
            if (key > threshold) {
                const uint32_t pos = atomicAdd(&shared.higher, 1u);
                buf0[pos] = (uint64_t(ordered_key_from_bits(bits)) << 32) | col;
            } else if (key == threshold) {
                const uint32_t pos = atomicAdd(&shared.ties, 1u);
                if (pos < ties) {
                    buf0[above + pos] = (uint64_t(ordered_key_from_bits(bits)) << 32) | col;
                }
            }
        });
        __syncthreads();
        sort_and_emit(args, shared, row, out_index_bytes, buf0, buf1);
    }
};

// Workspace allocation failed before the normal sampler could scan for NaNs.
// Unsorted rows are independent. Sorted rows share one pair of radix buffers.
__global__ __launch_bounds__(LowVgprRecovery::THREADS) void recover_full_rows(
    TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ LowVgprRecovery::Shared smem;
    auto* scratch = static_cast<uint64_t*>(args.ppu_workspace);
    for (uint32_t row = blockIdx.x; row < args.batch_size; row += gridDim.x) {
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        const RowScores input{scores, args.vocab_size};
        bool nan = false;
        input.visit<LowVgprRecovery::THREADS>([&](uint32_t bits, uint32_t) { nan |= is_nan_bits(bits); });
        if (__syncthreads_or(nan)) {
            signal_nan(args, row, out_index_bytes);
            continue;
        }
        LowVgprRecovery::select(args, smem, row, out_index_bytes, input,
                                scratch, args.sorted_value ? scratch + args.topk : nullptr);
    }
}

}  // namespace topk_select_fp32::sampler

namespace topk_select_fp32::small_k {

using sampler::load_tail;

struct Candidate { uint32_t key, bits, index; };
constexpr Candidate INVALID{0, 0xff800000u, INT_MAX};
constexpr uint32_t FULL = 0xffffffffu;

__global__ __launch_bounds__(1024) void warp_small_topk(TopkSelectArgs args, uint32_t out_index_bytes) {
    constexpr uint32_t THREADS = 1024, WARPS = THREADS / 32;
    constexpr uint32_t UNROLL = 2, STEP = THREADS * 4, ITEMS = UNROLL * 4;
    __shared__ Candidate partial[WARPS][32];
    __shared__ uint32_t block_floor;
    const uint32_t row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    const uint32_t width = args.vocab_size;
    // Each lane owns one rank in its warp's descending list (supports any 1 <= K <= 32).
    Candidate local = INVALID;
    uint32_t cutoff = 0;
    uint32_t largest = 0;

    auto process_batch = [&]<bool FULL_BATCH>(uint32_t base, uint32_t floor) {
        uint32_t bits[ITEMS], keys[ITEMS];
        #pragma unroll
        for (uint32_t r = 0; r < UNROLL; ++r) {
            const uint32_t col = base + r * STEP;
            const uint4 word = FULL_BATCH ? *reinterpret_cast<const uint4*>(scores + col)
                                          : load_tail(scores, col, width);
            bits[r * 4 + 0] = word.x;
            bits[r * 4 + 1] = word.y;
            bits[r * 4 + 2] = word.z;
            bits[r * 4 + 3] = word.w;
            if constexpr (FULL_BATCH) {
                keys[r * 4 + 0] = ordered_key_from_bits(word.x);
                keys[r * 4 + 1] = ordered_key_from_bits(word.y);
                keys[r * 4 + 2] = ordered_key_from_bits(word.z);
                keys[r * 4 + 3] = ordered_key_from_bits(word.w);
            } else {
                keys[r * 4 + 0] = col + 0 < width ? ordered_key_from_bits(word.x) : 0u;
                keys[r * 4 + 1] = col + 1 < width ? ordered_key_from_bits(word.y) : 0u;
                keys[r * 4 + 2] = col + 2 < width ? ordered_key_from_bits(word.z) : 0u;
                keys[r * 4 + 3] = col + 3 < width ? ordered_key_from_bits(word.w) : 0u;
            }
        }
        uint32_t threshold = max(cutoff, floor);
        uint32_t hits = 0;
        #pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            largest = max(largest, bits[i] & 0x7fffffffu);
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
            uint32_t highest = best;
            #pragma unroll
            for (uint32_t delta = 16; delta; delta >>= 1)
                highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
            const uint32_t origin = __ffs(__ballot_sync(FULL, hits != 0 && best == highest)) - 1;
            const uint32_t incoming_raw = __shfl_sync(FULL, value, origin);
            const uint32_t incoming_slot = __shfl_sync(FULL, slot, origin);
            const uint32_t incoming_col = (base - lane * 4) + origin * 4 +
                                          (incoming_slot / 4) * STEP + (incoming_slot & 3u);
            const uint32_t canon = canonical_key_from_bits(incoming_raw);
            if (lane == origin) hits &= ~(1u << slot);
            const Candidate previous{__shfl_up_sync(FULL, local.key, 1),
                                     __shfl_up_sync(FULL, local.bits, 1),
                                     __shfl_up_sync(FULL, local.index, 1)};
            if (canon > local.key) {
                if (!lane || canon <= previous.key) local = {canon, incoming_raw, incoming_col};
                else local = previous;
            }
            cutoff = __shfl_sync(FULL, local.key, args.topk - 1);
            threshold = max(cutoff, floor);
            #pragma unroll
            for (uint32_t i = 0; i < ITEMS; ++i)
                if (keys[i] <= threshold) hits &= ~(1u << i);
        }
    };

    // First batch establishes the exact block K-th largest key as a safe pruning floor.
    process_batch.template operator()<true>(threadIdx.x * 4, 0);
    partial[warp][lane] = local;
    __syncthreads();
    if (warp == 0) {
        uint32_t cursor = 0;
        uint32_t head_key = partial[lane][0].key;
        uint32_t kth = 0;
        for (uint32_t rank = 0; rank < args.topk; ++rank) {
            uint32_t highest = head_key;
            #pragma unroll
            for (uint32_t delta = 16; delta; delta >>= 1)
                highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
            const uint32_t winner = __ffs(__ballot_sync(FULL, head_key == highest)) - 1;
            kth = highest;
            if (lane == winner) {
                ++cursor;
                head_key = cursor < args.topk ? partial[lane][cursor].key : 0u;
            }
        }
        if (lane == 0) block_floor = kth;
    }
    __syncthreads();
    const uint32_t floor = block_floor;

    constexpr uint32_t BATCH = STEP * UNROLL;
    const uint32_t full_end = width / BATCH * BATCH;
    uint32_t batch_start = BATCH;
    for (; batch_start < full_end; batch_start += BATCH)
        process_batch.template operator()<true>(batch_start + threadIdx.x * 4, floor);
    if (batch_start < width)
        process_batch.template operator()<false>(batch_start + threadIdx.x * 4, floor);

    partial[warp][lane] = local;
    if (__syncthreads_or(largest > 0x7f800000u)) {
        sampler::signal_nan(args, row, out_index_bytes);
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
        if (lane == 0) sampler::write_value_index_dyn(args, row, rank, index, bits, out_index_bytes);
        if (lane == winner) {
            ++cursor;
            head = cursor < args.topk ? partial[lane][cursor] : INVALID;
        }
    }
}

}  // namespace topk_select_fp32::small_k


namespace topk_select_fp32::bucket {

constexpr uint32_t BINS = 16;
// Keep moderate k1024 overflow for local sorting instead of retrying the row.
constexpr uint32_t MIN_CAPACITY = 2048;
constexpr uint32_t RETAINED_MULTIPLIER = 2;
constexpr uint32_t THREADS = 256;
constexpr uint32_t SMALL_K_SCAN_ITEMS = 16;
constexpr uint32_t LARGE_K_SCAN_ITEMS = 8;
constexpr uint32_t MASK_BITS_PER_WORD = 32;
struct Header {
    uint32_t floor[BINS];
    uint32_t count[BINS + 1];
    uint32_t nan, retry, above_top;
};

using sampler::FlaggedCandidates;
using sampler::LowVgprRecovery;
using sampler::RowScores;
using sampler::SavedCandidates;
using sampler::census_key;
using sampler::is_nan_bits;
using sampler::sampler_column;
using sampler::signal_nan;
using sampler::write_value_index_dyn;
using sampler::write_value_index_ptr;

constexpr uint32_t ITEMS = LARGE_K_SCAN_ITEMS;
constexpr uint32_t TILE = THREADS * ITEMS;
constexpr uint32_t FINISH_SORT_CAPACITY = 2048;

__device__ size_t row_words(const TopkSelectArgs& args) {
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    return sizeof(Header) / sizeof(uint32_t) + (BINS + 1) * capacity;
}

__device__ Header* row_state(const TopkSelectArgs& args, uint32_t row) {
    return reinterpret_cast<Header*>(static_cast<uint32_t*>(args.ppu_workspace) + row * row_words(args));
}

template<uint32_t ScanItems>
using TopMask = std::conditional_t<ScanItems == SMALL_K_SCAN_ITEMS, uint16_t, uint8_t>;

template<uint32_t ScanItems>
__device__ TopMask<ScanItems>* top_bucket_masks(const TopkSelectArgs& args, uint32_t row, uint32_t stride) {
    auto* base = static_cast<uint32_t*>(args.ppu_workspace) + args.batch_size * row_words(args);
    return reinterpret_cast<TopMask<ScanItems>*>(base) + uint64_t(row) * stride;
}

using SampleSort = cub::BlockRadixSort<uint32_t, THREADS, ITEMS>;
struct SampleStorage {
    SampleSort::TempStorage temp;
    uint32_t ordered[TILE];
};

// Sampled ranks control the load per CTA. Only the full-row counts can
// certify that the buckets contain all winners.
static __global__ __launch_bounds__(THREADS) void sample_bounds(TopkSelectArgs args, uint32_t small_k) {
    const unsigned rank_numerator = small_k ? 5u : 3u;
    constexpr unsigned sample_low_bit = 16;
    __shared__ SampleStorage storage;
    auto& ordered = storage.ordered;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t keys[ITEMS];
    for (unsigned j = 0; j < ITEMS; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        keys[j] = census_key(input[sampler_column<TILE>(i, args.vocab_size, blockIdx.x)]);
    }
    SampleSort(storage.temp).SortDescendingBlockedToStriped(keys, sample_low_bit, 32);
    for (unsigned j = 0; j < ITEMS; ++j) ordered[threadIdx.x + j * THREADS] = keys[j];
    __syncthreads();
    auto rank_for_weight = [&](uint32_t weight) {
        return (uint64_t(weight) * args.topk * TILE - 1) / (2 * BINS * args.vocab_size);
    };
    uint32_t lower_margin = 0;
    if (!small_k) {
        lower_margin = 6;
        if (args.topk > FINISH_SORT_CAPACITY) {
            const unsigned base = rank_for_weight(BINS * rank_numerator);
            const unsigned wider = rank_for_weight(BINS * rank_numerator + BINS / 2);
            const unsigned witness = min(TILE - 1, wider + (wider - base));
            // Only widen if the sampled tail moves down and continues past
            // the proposed floor. A flat digit across the extra rank span
            // cannot estimate the population of a wider finish bucket.
            const uint32_t floor_digit = ordered[wider] >> sample_low_bit;
            lower_margin = (ordered[base] >> sample_low_bit) > floor_digit &&
                           floor_digit > (ordered[witness] >> sample_low_bit);
        }
    }
    auto sampled_rank = [&](uint32_t bins) {
        return rank_for_weight(bins * rank_numerator + lower_margin * (max(bins, BINS / 2) - BINS / 2));
    };
    // A coarse sort cannot separate any of the target ranks when they all
    // lie in the same digit. Resolve their full keys before picking floors.
    const uint32_t first_key = ordered[sampled_rank(1)];
    const uint32_t digit = first_key >> sample_low_bit;
    const bool same_digit = digit == (ordered[sampled_rank(BINS)] >> sample_low_bit);
    const uint32_t digit_base = digit << sample_low_bit;
    bool refine = false;
    if (same_digit) {
        bool distinct = false;
        #pragma unroll
        for (unsigned j = 0; j < ITEMS; ++j)
            distinct |= (keys[j] >> sample_low_bit) == digit && keys[j] != first_key;
        refine = __syncthreads_or(distinct);
        if (refine) {
            // Preserve the rank of items outside this digit with sentinels.
            // The selected ranks only need the 16 within-digit bits.
            constexpr uint32_t digit_size = 1u << sample_low_bit;
            #pragma unroll
            for (unsigned j = 0; j < ITEMS; ++j)
                keys[j] = keys[j] < digit_base ? 0 : min(keys[j] - digit_base, digit_size) + 1;
            SampleSort(storage.temp).SortDescendingBlockedToStriped(keys, 0, sample_low_bit + 1);
            for (unsigned j = 0; j < ITEMS; ++j) ordered[threadIdx.x + j * THREADS] = keys[j];
            __syncthreads();
        }
    }
    Header* state = row_state(args, blockIdx.x);
    if (threadIdx.x < BINS) {
        unsigned rank = sampled_rank(threadIdx.x + 1);
        // Represent a sampled digit by its first key. Cutoffs stay
        // monotone, and a uniform digit retains its original value.
        if (!same_digit) {
            const uint32_t digit = ordered[rank] >> sample_low_bit;
            unsigned first = 0;
            while (first < rank) {
                const unsigned mid = first + (rank - first) / 2;
                if ((ordered[mid] >> sample_low_bit) > digit) first = mid + 1;
                else rank = mid;
            }
            rank = first;
        }
        const uint32_t key = ordered[rank];
        state->floor[threadIdx.x] = refine ? digit_base + key - 1 : key;
    }
    if (threadIdx.x <= BINS) state->count[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
        state->nan = 0;
        state->retry = 0;
        state->above_top = 0;
    }
}

template<unsigned ScanItems>
static __global__ __launch_bounds__(THREADS) void partition_tiles(TopkSelectArgs args) {
    __shared__ uint32_t floors[BINS], counts[BINS + 1], bases[BINS + 1];
    Header* state = row_state(args, blockIdx.y);
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(blockIdx.y) * args.stride_input_batch;
    auto* columns = reinterpret_cast<uint32_t*>(state + 1);
    if (threadIdx.x < BINS) floors[threadIdx.x] = state->floor[threadIdx.x];
    if (threadIdx.x <= BINS) counts[threadIdx.x] = 0;
    __syncthreads();

    uint32_t bins[ScanItems], positions[ScanItems];
    bool nan = false, above_top = false;
    uint32_t tile = blockIdx.x * THREADS * ScanItems;
    const unsigned capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    #pragma unroll
    for (unsigned j = 0; j < ScanItems; ++j) {
        unsigned bin = BINS + 1;
        uint32_t col = tile + j * THREADS + threadIdx.x;
        if (col < args.vocab_size) {
            uint32_t bits = input[col], key = canonical_key_from_bits(bits);
            nan |= is_nan_bits(bits);
            above_top |= key > floors[0];
            if (key >= floors[BINS - 1]) {
                // Equal-to-cutoff keys have their own bin. Repeated interior
                // floors assign a key to the first matching descending range.
                bin = BINS;
                if (key > floors[BINS - 1]) {
                    bin = 0;
                    #pragma unroll
                    for (int step = BINS / 2; step; step /= 2) {
                        if (key < floors[bin + step - 1]) bin += step;
                    }
                }
                positions[j] = atomicAdd(&counts[bin], 1u);
            }
        }
        bins[j] = bin;
    }
    if (__syncthreads_or(nan) && threadIdx.x == 0) atomicExch(&state->nan, 1u);
    if (__syncthreads_or(above_top) && threadIdx.x == 0) atomicExch(&state->above_top, 1u);
    if (threadIdx.x <= BINS) {
        uint32_t count = counts[threadIdx.x];
        bases[threadIdx.x] = count ? atomicAdd(&state->count[threadIdx.x], count) : 0;
    }
    __syncthreads();
    uint32_t top_hits = 0;
    #pragma unroll
    for (unsigned j = 0; j < ScanItems; ++j) {
        unsigned bin = bins[j];
        top_hits |= uint32_t(bin == 0) << j;
        if (bin <= BINS) {
            unsigned dest = bases[bin] + positions[j];
            if (dest < capacity) columns[bin * capacity + dest] = tile + j * THREADS + threadIdx.x;
        }
    }
    static_assert(sizeof(TopMask<ScanItems>) * 8 == ScanItems);
    top_bucket_masks<ScanItems>(args, blockIdx.y, gridDim.x * THREADS)[blockIdx.x * THREADS + threadIdx.x] =
        static_cast<TopMask<ScanItems>>(top_hits);
}

template<unsigned Capacity>
using BucketSort = cub::BlockRadixSort<uint32_t, THREADS, Capacity / THREADS, uint32_t>;

template<unsigned Capacity>
__device__ void sort_bucket(const uint32_t* input, const uint32_t* columns, uint32_t count, uint32_t emit,
                            uint32_t* values, void* indices, int64_t offset, uint32_t out_index_bytes,
                            typename BucketSort<Capacity>::TempStorage& temp) {
    constexpr unsigned items = Capacity / THREADS;
    uint32_t keys[items], cols[items];
    #pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        cols[j] = i < count ? columns[i] : 0;
        keys[j] = i < count ? canonical_key_from_bits(input[cols[j]]) : 0;  // Padding sorts below -inf.
    }
    BucketSort<Capacity>(temp).SortDescendingBlockedToStriped(keys, cols);
    #pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        if (i < emit) {
            write_value_index_ptr(indices, values, i, cols[j], input[cols[j]], offset, out_index_bytes);
        }
    }
}

template<bool SmallK>
__global__ __launch_bounds__(THREADS) void finish_buckets(TopkSelectArgs args, uint32_t out_index_bytes) {
    unsigned row = blockIdx.y, bin = blockIdx.x;
    Header* state = row_state(args, row);
    if (state->nan) return;
    unsigned count = state->count[bin], start = 0;
    for (unsigned q = 0; q < bin; ++q) start += state->count[q];
    if (bin == BINS && start + count < args.topk && threadIdx.x == 0) atomicExch(&state->retry, 1u);
    if (start >= args.topk || count == 0) return;

    unsigned capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    const auto* columns = reinterpret_cast<const uint32_t*>(state + 1) + bin * capacity;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch + start;
    void* indices = static_cast<uint8_t*>(args.output_index) +
        (uint64_t(row) * args.stride_output_index_batch + start) * out_index_bytes;
    int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    unsigned emit = min(count, args.topk - start);
    bool uniform = bin == BINS || (bin == 0 && !state->above_top);
    // Counts cover the full bin; the workspace has a bounded overflow reserve.
    // An uncertified, truncated bin may have discarded winners.
    if (!uniform && count > capacity) {
        if (threadIdx.x == 0) atomicExch(&state->retry, 1u);
        return;
    }
    if (!args.sorted_value && emit == count) uniform = true;
    if (!uniform && count > FINISH_SORT_CAPACITY) {
        bool mixed = false;
        uint32_t first = canonical_key_from_bits(input[columns[0]]);
        for (unsigned i = threadIdx.x; i < count; i += THREADS)
            mixed |= canonical_key_from_bits(input[columns[i]]) != first;
        if (__syncthreads_or(mixed)) {
            if (threadIdx.x == 0) atomicExch(&state->retry, 1u);
            return;
        }
        uniform = true;
    }
    if (uniform) {
        for (unsigned i = threadIdx.x; i < emit; i += THREADS) {
            uint32_t col = columns[i];
            write_value_index_ptr(indices, values, i, col, input[col], offset, out_index_bytes);
        }
        return;
    }
    __shared__ union {
        BucketSort<256>::TempStorage tiny;
        BucketSort<1024>::TempStorage small;
        BucketSort<2048>::TempStorage large;
    } temp;
    if constexpr (SmallK) {
        if (count <= 256) {
            sort_bucket<256>(input, columns, count, emit, values, indices, offset, out_index_bytes, temp.tiny);
            return;
        }
    }
    if (count <= 1024)
        sort_bucket<1024>(input, columns, count, emit, values, indices, offset, out_index_bytes, temp.small);
    else
        sort_bucket<2048>(input, columns, count, emit, values, indices, offset, out_index_bytes, temp.large);
}

template<bool SmallK>
constexpr unsigned RETRY_THREADS = 512;

struct ColumnPairs {
    const uint32_t* scores;
    const uint32_t* columns;

    __device__ uint64_t operator[](uint32_t position) const {
        const uint32_t col = columns[position];
        return (uint64_t(scores[col]) << 32) | col;
    }
};

template<typename Kernel>
__device__ bool recover_from_buckets(TopkSelectArgs args, typename Kernel::Shared& smem,
                                     Header* state, uint32_t row, uint32_t out_index_bytes) {
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    uint32_t prefix = 0, pending = 0;
    for (uint32_t bin = 0; bin <= BINS && prefix < args.topk; ++bin) {
        const uint32_t count = state->count[bin];
        const bool uniform = bin == BINS || (bin == 0 && !state->above_top);
        if (!uniform && count > capacity) return false;
        if (!uniform && count > FINISH_SORT_CAPACITY) pending |= 1u << bin;
        prefix += count;
    }
    if (prefix < args.topk) return false;
    if (args.sorted_value && __popc(pending) > 1) return false;

    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* columns = reinterpret_cast<uint32_t*>(state + 1);
    while (pending) {
        const uint32_t bin = __ffs(pending) - 1;
        pending &= pending - 1;
        uint32_t start = 0;
        for (uint32_t q = 0; q < bin; ++q) start += state->count[q];
        const uint32_t count = state->count[bin];
        auto slice = args;
        slice.topk = min(args.topk - start, count);
        slice.output_index = static_cast<uint8_t*>(args.output_index) + uint64_t(start) * out_index_bytes;
        slice.output_value = static_cast<uint32_t*>(args.output_value) + start;
        const uint32_t scratch_bin = bin >= 2u ? 0u : 2u;
        auto* scratch = reinterpret_cast<uint64_t*>(columns + scratch_bin * capacity);
        Kernel::select(slice, smem, row, out_index_bytes,
                       SavedCandidates{ColumnPairs{scores, columns + bin * capacity}, count},
                       scratch, scratch + slice.topk);
        __syncthreads();
    }
    return true;
}

template<bool SmallK>
__global__ PPU_FP32_LAUNCH_BOUNDS(RETRY_THREADS<SmallK>, 2) void retry_rows(
    TopkSelectArgs args, uint32_t out_index_bytes) {
    using Kernel = LowVgprRecovery;
    __shared__ typename Kernel::Shared smem;
    Header* state = row_state(args, blockIdx.x);
    if (state->nan) signal_nan(args, blockIdx.x, out_index_bytes);
    else if (state->retry) {
        auto* scratch = reinterpret_cast<uint64_t*>(state + 1);
        const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
        if (state->count[0] > capacity && state->count[0] <= args.vocab_size / 4) {
            constexpr uint32_t items = SmallK ? SMALL_K_SCAN_ITEMS : LARGE_K_SCAN_ITEMS;
            constexpr uint32_t tile = THREADS * items;
            const uint32_t words = ((args.vocab_size + tile - 1) / tile) * THREADS;
            const auto* masks = top_bucket_masks<items>(args, blockIdx.x, words);
            auto column = [](uint32_t word, uint32_t bit) {
                return (word / THREADS) * tile + bit * THREADS + word % THREADS;
            };
            const auto* scores = static_cast<const uint32_t*>(args.input) +
                                 uint64_t(blockIdx.x) * args.stride_input_batch;
            Kernel::select(args, smem, blockIdx.x, out_index_bytes,
                           FlaggedCandidates{scores, masks, words, column},
                           scratch, scratch + args.topk);
        } else if (!recover_from_buckets<Kernel>(args, smem, state, blockIdx.x, out_index_bytes)) {
            const auto* scores = static_cast<const uint32_t*>(args.input) +
                                 uint64_t(blockIdx.x) * args.stride_input_batch;
            Kernel::select(args, smem, blockIdx.x, out_index_bytes,
                           RowScores{scores, args.vocab_size},
                           scratch, scratch + args.topk);
        }
    }
}
}  // namespace topk_select_fp32::bucket

namespace topk_select_fp32 {
template<bool SmallK>
static void plan_bucket_passes(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t out_index_bytes) {
    constexpr unsigned scan_items = SmallK ? bucket::SMALL_K_SCAN_ITEMS : bucket::LARGE_K_SCAN_ITEMS;
    constexpr unsigned tile = bucket::THREADS * scan_items;
    uint32_t rows = args.batch_size;
    dim3 tiles((args.vocab_size + tile - 1) / tile, rows);
    sequence.add(bucket::sample_bounds, rows, bucket::THREADS, 0, args, uint32_t(SmallK));
    sequence.add(bucket::partition_tiles<scan_items>, tiles, bucket::THREADS, 0, args);
    sequence.add(bucket::finish_buckets<SmallK>, dim3(bucket::BINS + 1, rows), bucket::THREADS, 0, args, out_index_bytes);
    sequence.add(bucket::retry_rows<SmallK>, rows, bucket::RETRY_THREADS<SmallK>, 0, args, out_index_bytes);
}
}  // namespace topk_select_fp32

namespace topk_select_fp32 {

constexpr uint32_t PIVOT_STATE_WORDS = 4;
constexpr uint32_t PIVOT_GREATER_CAPACITY_MULTIPLIER = 8;
constexpr uint32_t PIVOT_WORDS_PER_K = 2 * (PIVOT_GREATER_CAPACITY_MULTIPLIER + 1);
constexpr int64_t PIVOT_WORKSPACE_LIMIT_WORDS = (128 * 1024 * 1024) / sizeof(uint32_t);
constexpr uint32_t PIVOT_MASK_ALIGN = 256;

constexpr uint32_t pivot_mask_stride(uint32_t width, uint32_t batch, uint32_t k) {
    const uint32_t stride = ((width + 32 * PIVOT_MASK_ALIGN - 1) / (32 * PIVOT_MASK_ALIGN)) * PIVOT_MASK_ALIGN;
    const int64_t words = int64_t(batch) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * k + stride);
    return words <= PIVOT_WORKSPACE_LIMIT_WORDS ? stride : 0;
}

namespace pivot {

using sampler::FlaggedCandidates;
using sampler::LowVgprRecovery;
using sampler::RowScores;
using sampler::SavedCandidates;
using sampler::census_key;
using sampler::sampler_column;
using sampler::signal_nan;
using sampler::write_value_index_dyn;

struct Row {
    uint32_t pivot, greater, equal, nan;
};
static_assert(sizeof(Row) == PIVOT_STATE_WORDS * sizeof(uint32_t));
static_assert((PIVOT_GREATER_CAPACITY_MULTIPLIER + 1) * sizeof(uint64_t) ==
              PIVOT_WORDS_PER_K * sizeof(uint32_t));
static_assert(sizeof(Row) % sizeof(uint64_t) == 0);
static_assert(PIVOT_WORDS_PER_K * sizeof(uint32_t) % sizeof(uint64_t) == 0);

__device__ __forceinline__ Row* row_state(const TopkSelectArgs& args, uint32_t row) {
    return reinterpret_cast<Row*>(static_cast<uint32_t*>(args.ppu_workspace) +
                                  uint64_t(row) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk));
}

constexpr int THREADS = 256;
constexpr uint32_t FINISH_CAPACITY_MULTIPLIER = 4;
constexpr uint32_t FINISH_CAPACITY_MAX = 3072;
static_assert(PIVOT_GREATER_CAPACITY_MULTIPLIER > FINISH_CAPACITY_MULTIPLIER);
static_assert(PIVOT_MASK_ALIGN % THREADS == 0);

__device__ __forceinline__ uint32_t finish_capacity_limit(uint32_t k) {
    return min(FINISH_CAPACITY_MULTIPLIER * k, FINISH_CAPACITY_MAX);
}

__device__ __forceinline__ uint32_t* greater_masks(const TopkSelectArgs& args, uint32_t row, uint32_t stride) {
    auto* storage = static_cast<uint32_t*>(args.ppu_workspace);
    return storage + uint64_t(args.batch_size) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk) +
           uint64_t(row) * stride;
}

__device__ __forceinline__ uint32_t rank_sample_key(uint32_t key, uint32_t* exchange) {
    const uint32_t tid = threadIdx.x;
    #pragma unroll
    for (uint32_t width = 2; width <= THREADS; width *= 2) {
        #pragma unroll
        for (uint32_t distance = width / 2; distance; distance /= 2) {
            uint32_t peer;
            if (distance < 32) {
                peer = __shfl_xor_sync(0xffffffffu, key, distance);
            } else {
                exchange[tid] = key;
                __syncthreads();
                peer = exchange[tid ^ distance];
                __syncthreads();
            }
            bool descending = (tid & width) == 0;
            bool first = (tid & distance) == 0;
            key = descending == first ? max(key, peer) : min(key, peer);
        }
    }
    return key;
}

template<bool MIDPOINT_VEC, uint32_t SampleRankOverride = 0>
__global__ __launch_bounds__(THREADS) void estimate_pivot(TopkSelectArgs args) {
    __shared__ uint32_t exchange[THREADS];
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t key = 0;
    if constexpr (MIDPOINT_VEC) {
        constexpr uint32_t SAMPLE = 8192;
        constexpr uint32_t span = 256;
        constexpr uint32_t chunks = SAMPLE / span;
        #pragma unroll
        for (int j = 0; j < SAMPLE / (4 * THREADS); ++j) {
            uint32_t i = (threadIdx.x + j * THREADS) * 4;
            uint32_t base = (((i / span) * args.vocab_size + args.vocab_size / 2) / chunks) & ~3u;
            uint4 v = *reinterpret_cast<const uint4*>(input + base + i % span);
            key = max(key, max(max(census_key(v.x), census_key(v.y)), max(census_key(v.z), census_key(v.w))));
        }
        key = rank_sample_key(key, exchange);
        // Row-independent midpoint rank targeting ~1.48x K candidates (+3.3 sigma above K).
        const float lambda = (47.5f * float(args.topk)) / float(args.vocab_size);
        const float prob = 1.0f - __expf(-lambda);
        const uint32_t rank = min(uint32_t(THREADS - 1), uint32_t(prob * float(THREADS) + 0.5f));
        if (threadIdx.x == rank) *row_state(args, blockIdx.x) = {key, 0, 0, 0};
        return;
    }
    constexpr uint32_t SAMPLE = 4096;
    #pragma unroll
    for (int j = 0; j < SAMPLE / THREADS; ++j) {
        uint32_t i = threadIdx.x + j * THREADS;
        key = max(key, census_key(input[sampler_column<SAMPLE>(i, args.vocab_size, blockIdx.x)]));
    }
    key = rank_sample_key(key, exchange);
    uint32_t sample_hits = args.topk * SAMPLE;
    Row* state = row_state(args, blockIdx.x);
    uint32_t rank;
    if (args.topk == 512 && sample_hits > 16ull * args.vocab_size &&
        sample_hits <= 24ull * args.vocab_size) {
        rank = (7 * sample_hits - 1) / (4 * args.vocab_size);
    } else {
        uint32_t factor = sample_hits <= 16u * args.vocab_size ? 4 : 3;
        rank = (factor * sample_hits - 1) / (2 * args.vocab_size);
    }
    if (args.topk <= 512) rank += (rank + 7) / 8;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    if constexpr (SampleRankOverride != 0) rank = SampleRankOverride;
#endif
    if (threadIdx.x == rank) *state = {key, 0, 0, 0};
}

// Only for the M890 unordered, int32, K1024/V129280 route. More row-jittered
// strata make the initial cutoff less sensitive to the sampled locations.
__global__ __launch_bounds__(THREADS) void estimate_pivot_stratified(TopkSelectArgs args) {
    constexpr uint32_t samples = 8192;
    constexpr uint32_t pivot_rank = 88;
    __shared__ uint32_t exchange[THREADS];
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t key = 0;
    #pragma unroll
    for (uint32_t j = 0; j < samples / (4 * THREADS); ++j) {
        const auto col = sampler_column<samples>(4 * (threadIdx.x + j * THREADS),
                                                  args.vocab_size, blockIdx.x);
        const auto v = *reinterpret_cast<const uint4*>(input + col);
        key = max(key, max(max(census_key(v.x), census_key(v.y)),
                           max(census_key(v.z), census_key(v.w))));
    }
    key = rank_sample_key(key, exchange);
    if (threadIdx.x == pivot_rank) *row_state(args, blockIdx.x) = {key, 0, 0, 0};
}

template<int VECTORS, int BLOCK_THREADS, bool NONNEGATIVE_PIVOT, bool FULL_TILE, bool DUAL_MASK>
__device__ __forceinline__ void collect_tiles_impl(TopkSelectArgs args, uint32_t mask_stride) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    static_assert(VECTORS * 4 == 32 && PIVOT_MASK_ALIGN % BLOCK_THREADS == 0);
    Row* state = row_state(args, blockIdx.y);
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.y) * args.stride_input_batch;
    uint32_t pivot = state->pivot;
    const uint32_t raw_pivot = NONNEGATIVE_PIVOT ? pivot ^ 0x80000000u : ~pivot;
    const uint32_t equal_mask = raw_pivot == 0 ? 0x7fffffffu : 0xffffffffu;

    uint32_t max_abs = 0, valid = 0;
    uint32_t greater = 0, equal = 0;
    #pragma unroll
    for (int j = 0; j < VECTORS; ++j) {
        uint32_t col = blockIdx.x * TILE + (threadIdx.x + j * BLOCK_THREADS) * 4;
        if (FULL_TILE || col < args.vocab_size) {
            uint4 v = *reinterpret_cast<const uint4*>(input + col);
            uint32_t bits[4]{v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t raw = bits[e];
                if constexpr (DUAL_MASK) {
                    // Neither predicate accepts a NaN. Keep both failure masks
                    // so unordered lanes can be detected without a max reduction.
                    const float value = __uint_as_float(raw);
                    const float threshold = __uint_as_float(raw_pivot);
                    const int bit = 4 * j + e;
                    valid |= 1u << bit;
                    greater |= uint32_t(!(value <= threshold)) << bit;
                    equal |= uint32_t(!(value >= threshold)) << bit;
                } else {
                    max_abs = max(max_abs, raw & 0x7fffffffu);
                    bool gt, eq;
                    if constexpr (NONNEGATIVE_PIVOT) {
                        gt = static_cast<int32_t>(raw) > static_cast<int32_t>(raw_pivot);
                        eq = (raw & equal_mask) == raw_pivot;
                    } else {
                        gt = raw < raw_pivot;
                        eq = raw == raw_pivot;
                    }
                    greater |= uint32_t(gt) << (4 * j + e);
                    equal |= uint32_t(eq) << (4 * j + e);
                }
            }
        }
    }
    bool has_nan;
    if constexpr (DUAL_MASK) {
        // Both failed: NaN. Neither failed: equal, including signed zeros.
        const uint32_t unordered = greater & equal;
        equal = valid & ~(greater | equal);
        greater &= ~unordered;
        has_nan = unordered != 0;
    } else {
        has_nan = max_abs > 0x7f800000u;
    }
    if (mask_stride)
        greater_masks(args, blockIdx.y, mask_stride)[blockIdx.x * BLOCK_THREADS + threadIdx.x] = greater;

    uint32_t flags = __ballot_sync(0xffffffffu, has_nan);
    uint32_t lane = threadIdx.x & 31;
    if (flags && !lane) atomicExch(&state->nan, 1u);
    auto* pairs = reinterpret_cast<uint64_t*>(state + 1);
    if (!__any_sync(0xffffffffu, greater | equal)) return;
    uint32_t counts = (__popc(greater) << 16) | __popc(equal);
    uint32_t scan = warp_level_inclusive_prefix_sum(counts);
    uint32_t total = __shfl_sync(0xffffffffu, scan, 31);
    uint32_t gt_base = 0, eq_base = 0;
    if (lane == 0 && (total >> 16)) gt_base = atomicAdd(&state->greater, total >> 16);
    if (lane == 0 && (total & 65535)) eq_base = atomicAdd(&state->equal, total & 65535);
    uint32_t gt = __shfl_sync(0xffffffffu, gt_base, 0) + ((scan - counts) >> 16);
    uint32_t eq = __shfl_sync(0xffffffffu, eq_base, 0) + ((scan - counts) & 65535);
    const uint32_t capacity = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
    uint32_t mask = (gt < capacity ? greater : 0) | (eq < args.topk ? equal : 0);
    while (mask) {
        uint32_t pos = __ffs(mask) - 1;
        uint32_t col = blockIdx.x * TILE + (threadIdx.x + (pos / 4) * BLOCK_THREADS) * 4 + pos % 4;
        if (greater & (1u << pos)) {
            if (gt < capacity) pairs[gt] = (uint64_t(input[col]) << 32) | col;
            ++gt;
        } else {
            if (eq < args.topk) pairs[capacity + eq] = (uint64_t(input[col]) << 32) | col;
            ++eq;
        }
        mask &= mask - 1;
    }
}

template<int VECTORS, int BLOCK_THREADS = THREADS, bool DUAL_MASK = false>
__global__ __launch_bounds__(BLOCK_THREADS) void collect_tiles(TopkSelectArgs args, uint32_t mask_stride) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    bool full = (blockIdx.x + 1) * TILE <= args.vocab_size;
    if (row_state(args, blockIdx.y)->pivot >= 0x80000000u) {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, true, true, DUAL_MASK>(args, mask_stride);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, true, false, DUAL_MASK>(args, mask_stride);
    } else {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, false, true, DUAL_MASK>(args, mask_stride);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, false, false, DUAL_MASK>(args, mask_stride);
    }
}

__device__ __forceinline__ bool needs_retry(const Row& state, uint32_t k) {
    return state.greater > finish_capacity_limit(k) || state.greater + state.equal < k;
}

constexpr int FINISH_THREADS = THREADS;

template<int CAPACITY>
using CandidateSort = cub::BlockRadixSort<uint32_t, FINISH_THREADS, CAPACITY / FINISH_THREADS, uint32_t>;

template<int CAPACITY>
__device__ void write_sorted(TopkSelectArgs args, const Row* state, uint32_t count,
                             uint32_t out_index_bytes,
                             typename CandidateSort<CAPACITY>::TempStorage& temp) {
    constexpr int ITEMS = CAPACITY / FINISH_THREADS;
    const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
    uint32_t keys[ITEMS], indices[ITEMS];
    uint32_t origin = state->pivot - 2;
    bool needs_all_bits = false;
    const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        uint32_t i = threadIdx.x + j * FINISH_THREADS;
        uint64_t pair = i < count ? pairs[i < state->greater ? i : equal_offset + i - state->greater] : sampler::INVALID_PAIR;
        uint32_t bits = uint32_t(pair >> 32);
        uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
        keys[j] = i < count ? ordered - origin : 0;
        needs_all_bits |= keys[j] >= (1u << 24);
        indices[j] = uint32_t(pair);
    }
    if (__syncthreads_or(needs_all_bits)) {
        CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices);
    } else {
        CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, 24);
    }
    uint32_t row = blockIdx.x;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        uint32_t i = threadIdx.x + j * FINISH_THREADS;
        if (i < args.topk) {
            uint32_t ordered = keys[j] + origin;
            write_value_index_dyn(args, row, i, indices[j],
                                  ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu),
                                  out_index_bytes);
        }
    }
}

// The exact collector can retain more than k strictly higher scores. Select
// the boundary among those scores without sorting the winners.
__device__ void write_unsorted_topk(TopkSelectArgs args, const Row* state, uint32_t out_index_bytes) {
    constexpr uint32_t WARPS = FINISH_THREADS / 32;
    constexpr uint32_t ITEMS = FINISH_CAPACITY_MAX / FINISH_THREADS;
    static_assert(ITEMS <= 32 && FINISH_CAPACITY_MAX % FINISH_THREADS == 0);
    __shared__ RowShared<WARPS, false> scratch;
    const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
    const uint32_t count = state->greater;
    const uint32_t thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    uint32_t planes[32]{};
    uint32_t candidates = 0, lo = UINT32_MAX, hi = 0;
    #pragma unroll
    for (uint32_t item = 0; item < ITEMS; ++item) {
        const uint32_t i = item * FINISH_THREADS + thread;
        if (i < count) {
            const uint32_t key = ordered_key_from_bits(uint32_t(pairs[i] >> 32));
            planes[item] = key;
            candidates |= 1u << item;
            lo = min(lo, key);
            hi = max(hi, key);
        }
    }
    lo = __reduce_min_sync(0xffffffffu, lo);
    hi = __reduce_max_sync(0xffffffffu, hi);
    if (lane == 0) {
        scratch.minima[warp] = lo;
        scratch.maxima[warp] = hi;
    }
    __syncthreads();
    lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? scratch.minima[lane] : UINT32_MAX);
    hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? scratch.maxima[lane] : 0u);

    uint32_t accepted = 0, remaining = args.topk, population = count;
    if (lo != hi) {
        transpose_radix_keys(planes);
        select_digit<30, WARPS, false, false, true, false>(
            planes, scratch, 31 - __clz(lo ^ hi), warp, lane, candidates,
            accepted, remaining, population, nullptr, 0);
    }
    const auto prefix = topk_select_common::block_prefix(
        scratch.counts[0], (__popc(accepted) << 16) | __popc(candidates));
    const uint32_t prior_ties = min(remaining, prefix.exclusive & 0xffffu);
    const uint32_t extra = min(remaining - prior_ties, uint32_t(__popc(candidates)));
    for (uint32_t i = 0; i < extra; ++i) {
        accepted |= candidates & (0u - candidates);
        candidates &= candidates - 1;
    }
    uint32_t dest = (prefix.exclusive >> 16) + prior_ties;
    while (accepted) {
        const uint32_t item = __ffs(accepted) - 1;
        const uint64_t pair = pairs[item * FINISH_THREADS + thread];
        write_value_index_dyn(args, blockIdx.x, dest++, uint32_t(pair), uint32_t(pair >> 32), out_index_bytes);
        accepted &= accepted - 1;
    }
}

template<bool Unordered>
__global__ __launch_bounds__(FINISH_THREADS) void finish_pivot_candidates(TopkSelectArgs args, uint32_t mode_packed) {
    const uint32_t out_index_bytes = mode_packed & 0xffu;
    const Row* state = row_state(args, blockIdx.x);
    if (state->nan) {
        signal_nan(args, blockIdx.x, out_index_bytes);
        return;
    }
    if (needs_retry(*state, args.topk)) return;
    uint32_t count = max(args.topk, state->greater);
    if (count == args.topk) {
        const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
        bool direct_write = true;
        if constexpr (!Unordered) {
            uint32_t first = state->greater ? canonical_key_from_bits(uint32_t(pairs[0] >> 32)) : 0;
            bool differs = false;
            for (uint32_t i = threadIdx.x; i < state->greater; i += FINISH_THREADS)
                differs |= canonical_key_from_bits(uint32_t(pairs[i] >> 32)) != first;
            direct_write = !__syncthreads_or(differs);
        }
        if (direct_write) {
            uint32_t row = blockIdx.x;
            const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
            for (uint32_t i = threadIdx.x; i < count; i += FINISH_THREADS) {
                uint64_t pair = pairs[i < state->greater ? i : equal_offset + i - state->greater];
                write_value_index_dyn(args, row, i, uint32_t(pair), uint32_t(pair >> 32), out_index_bytes);
            }
            return;
        }
    }
    if constexpr (Unordered) {
        write_unsorted_topk(args, state, out_index_bytes);
    } else {
        __shared__ union {
            CandidateSort<1024>::TempStorage small;
            CandidateSort<1280>::TempStorage n1280;
            CandidateSort<1536>::TempStorage n1536;
            CandidateSort<1792>::TempStorage n1792;
            CandidateSort<2048>::TempStorage medium;
            CandidateSort<3072>::TempStorage large;
        } temp;
        if (count <= 1024) write_sorted<1024>(args, state, count, out_index_bytes, temp.small);
        else if (count <= 1280) write_sorted<1280>(args, state, count, out_index_bytes, temp.n1280);
        else if (count <= 1536) write_sorted<1536>(args, state, count, out_index_bytes, temp.n1536);
        else if (count <= 1792) write_sorted<1792>(args, state, count, out_index_bytes, temp.n1792);
        else if (count <= 2048) write_sorted<2048>(args, state, count, out_index_bytes, temp.medium);
        else write_sorted<3072>(args, state, count, out_index_bytes, temp.large);
    }
}

template<typename Kernel, uint32_t ScanThreads>
__device__ __forceinline__ void recover_greater_mask(
    const TopkSelectArgs& args, typename Kernel::Shared& smem, Row* state, uint32_t row,
    uint32_t mask_stride, uint32_t out_index_bytes) {
    constexpr uint32_t tile = 32 * ScanThreads;
    const uint32_t words = ((args.vocab_size + tile - 1) / tile) * ScanThreads;
    const auto* masks = greater_masks(args, row, mask_stride);
    auto column = [](uint32_t word, uint32_t bit) {
        return (word / ScanThreads) * tile + ((bit / 4) * ScanThreads + word % ScanThreads) * 4 + bit % 4;
    };
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* scratch = reinterpret_cast<uint64_t*>(state + 1);
    Kernel::select(args, smem, row, out_index_bytes,
                   FlaggedCandidates{scores, masks, words, column},
                   scratch, scratch + args.topk);
}

template<typename Kernel, uint32_t ScanThreads, typename FullRow>
__device__ __forceinline__ void recover_row(TopkSelectArgs args, typename Kernel::Shared& smem,
                                            Row* state, uint32_t row,
                                            uint32_t mask_stride, uint32_t out_index_bytes,
                                            const FullRow& full_row) {
    const uint32_t greater = state->greater;
    auto* pairs = reinterpret_cast<uint64_t*>(state + 1);
    if (greater > finish_capacity_limit(args.topk) && greater <= PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk) {
        uint64_t* buf0 = pairs + PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
        Kernel::select(args, smem, row, out_index_bytes,
                       SavedCandidates{static_cast<const uint64_t*>(pairs), greater},
                       buf0, pairs);
    } else if (mask_stride && greater > PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk &&
               greater <= args.vocab_size / 4) {
        recover_greater_mask<Kernel, ScanThreads>(args, smem, state, row, mask_stride, out_index_bytes);
    } else {
        full_row(row);
    }
}

struct RetryStorage {
    LowVgprRecovery::Shared smem;
    uint32_t retries;
};

// Share the public row selector's current implementation, not the removed
// legacy sampler. The two storage layouts are used on disjoint paths.
using StreamingRow = TopkSelectKernelFP32<kPublicLarge512T>;
union StreamingRetryStorage {
    RetryStorage recovery;
    StreamingRow::SharedMemoryPlanFP32 scan;
};

template<uint32_t RowsPerCta, uint32_t ScanThreads, bool StreamFullRow = false>
__global__ PPU_FP32_LAUNCH_BOUNDS(512, 2) void retry_rows(TopkSelectArgs args, uint32_t packed_stride) {
    static_assert(!StreamFullRow || RowsPerCta == 1);
    const uint32_t mask_stride = packed_stride >> 1;
    const uint32_t out_index_bytes = (packed_stride & 1u) ? 8u : 4u;
    using Kernel = LowVgprRecovery;
    using Storage = std::conditional_t<StreamFullRow, StreamingRetryStorage, RetryStorage>;
    __shared__ Storage workspace;
    auto& storage = [&]() -> RetryStorage& {
        if constexpr (StreamFullRow) return workspace.recovery;
        else return workspace;
    }();
    auto& smem = storage.smem;
    auto full_row = [&](uint32_t row) {
        if constexpr (StreamFullRow) {
            StreamingRow::template topk_select_kernel_devfunc<false>(args, workspace.scan, out_index_bytes, row);
        } else {
            auto* pairs = reinterpret_cast<uint64_t*>(row_state(args, row) + 1);
            const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
            Kernel::select(args, smem, row, out_index_bytes, RowScores{scores, args.vocab_size},
                           pairs, pairs + args.topk);
        }
    };
    if constexpr (RowsPerCta == 1) {
        Row* state = row_state(args, blockIdx.x);
        if (state->nan || !needs_retry(*state, args.topk)) return;
        recover_row<Kernel, ScanThreads>(args, smem, state, blockIdx.x, mask_stride, out_index_bytes, full_row);
    } else {
        auto& retries = storage.retries;
        const uint32_t first = blockIdx.x * RowsPerCta;
        if (threadIdx.x < 32) {
            const uint32_t row = first + threadIdx.x;
            bool failed = false;
            if (threadIdx.x < RowsPerCta && row < args.batch_size) {
                const Row* state = row_state(args, row);
                failed = !state->nan && needs_retry(*state, args.topk);
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, failed);
            if (threadIdx.x == 0) retries = mask;
        }
        __syncthreads();
        for (uint32_t mask = retries; mask; mask &= mask - 1) {
            const uint32_t row = first + __ffs(mask) - 1;
            recover_row<Kernel, ScanThreads>(args, smem, row_state(args, row), row, mask_stride, out_index_bytes,
                                             full_row);
            __syncthreads();
        }
    }
}

}  // namespace pivot

static void plan_row_split_pivot(KernelSequence& sequence, const TopkSelectArgs& args,
                                uint32_t out_index_bytes, const ArchPolicy& policy,
                                bool stratified_pivot, bool ordered_draft_pivot) {
    const uint32_t mask_stride = pivot_mask_stride(args.vocab_size, args.batch_size, args.topk);
    const uint32_t packed_stride = (mask_stride << 1) | uint32_t(out_index_bytes == 8u);
    const bool large_score_matrix = args.batch_size >= 512 ||
        uint64_t(args.batch_size) * args.vocab_size >= 256ull * 160 * 1024;
    const uint32_t large = uint32_t(large_score_matrix && args.topk == 1024 &&
                                    args.topk * 4096u > 16u * args.vocab_size);
    const bool stream_full_row = policy.target == PpuTarget::Ppu15 && out_index_bytes == 4 &&
        args.vocab_size == 129280 && args.topk == 1024 &&
        (!large || (!args.sorted_value && (args.batch_size == 512 || args.batch_size == 1024))) &&
        policy.can_fit_static_smem(sizeof(pivot::StreamingRetryStorage));
    // Retry must decode mask words with the same tile width as the collector.
    // Keep the small-batch pivot, finish and retry grouping for compact tiles.
    auto launch = [&]<bool LARGE, bool COMPACT = false>() {
        constexpr int vectors = 8;
        constexpr int scan_threads = (LARGE || COMPACT) ? 32 : pivot::THREADS;
        constexpr int tile = scan_threads * vectors * 4;
        constexpr uint32_t rows_per_retry = LARGE ? 16 : 1;
        if constexpr (!LARGE) {
            if (stratified_pivot && out_index_bytes == 4) {
                sequence.add(pivot::estimate_pivot_stratified, args.batch_size,
                             pivot::THREADS, 0, args);
            } else if (ordered_draft_pivot && out_index_bytes == 4) {
                // The stratified pivot above covers unordered Draft and Verify.
                sequence.add(pivot::estimate_pivot<false, 54>, args.batch_size,
                             pivot::THREADS, 0, args);
            } else {
                sequence.add(pivot::estimate_pivot<false>, args.batch_size, pivot::THREADS, 0, args);
            }
        } else {
            sequence.add(pivot::estimate_pivot<true>, args.batch_size, pivot::THREADS, 0, args);
        }
        dim3 tiles((args.vocab_size + tile - 1) / tile, args.batch_size);
        sequence.add(pivot::collect_tiles<vectors, scan_threads, COMPACT>, tiles, scan_threads, 0, args, mask_stride);
        if (args.sorted_value) {
            sequence.add(pivot::finish_pivot_candidates<false>, args.batch_size, pivot::FINISH_THREADS, 0,
                         args, (uint32_t(LARGE) << 8) | out_index_bytes);
        } else {
            sequence.add(pivot::finish_pivot_candidates<true>, args.batch_size, pivot::FINISH_THREADS, 0,
                         args, (uint32_t(LARGE) << 8) | out_index_bytes);
        }
        if (stream_full_row) {
            sequence.add(pivot::retry_rows<1, scan_threads, true>, args.batch_size, 512, 0, args, packed_stride);
            return;
        }
        const uint32_t retry_groups = (args.batch_size + rows_per_retry - 1) / rows_per_retry;
        sequence.add(pivot::retry_rows<rows_per_retry, scan_threads>, retry_groups, 512, 0,
                     args, packed_stride);
    };
    if (large) launch.template operator()<true>();
    else if (stratified_pivot && out_index_bytes == 4 && args.batch_size == 256) launch.template operator()<false, true>();
    else launch.template operator()<false>();
}

}  // namespace topk_select_fp32
