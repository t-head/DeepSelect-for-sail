#include "topk_select.cuh"
#include "general_topk_common.cuh"

namespace topk_select_fp32 {

namespace pivot {

struct Row {
    uint32_t pivot, greater, equal, nan;
};
static_assert(sizeof(Row) == PIVOT_STATE_WORDS * sizeof(uint32_t));
static_assert(5 * sizeof(uint64_t) == PIVOT_WORDS_PER_K * sizeof(uint32_t));
static_assert(sizeof(Row) % sizeof(uint64_t) == 0);
static_assert(PIVOT_WORDS_PER_K * sizeof(uint32_t) % sizeof(uint64_t) == 0);

__device__ __forceinline__ Row* row_state(const TopkSelectArgs& args, uint32_t row) {
    return reinterpret_cast<Row*>(static_cast<uint32_t*>(args.ppu_workspace) +
                                  uint64_t(row) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk));
}

constexpr int THREADS = 256;

// One group maximum per thread. Bitonic compare-exchanges rank the full key;
// only exchanges between warps need shared memory.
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

template<int SAMPLE, bool GROUPED = false>
__global__ void estimate_pivot(TopkSelectArgs args) {
    __shared__ uint32_t exchange[THREADS];
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t key = 0;
    // Spread the sample across the row. The dense large-batch path loads
    // 256-element spans in vectors; every lane contributes one group maximum.
    if constexpr (GROUPED) {
        constexpr uint32_t span = 256;
        #pragma unroll
        for (int j = 0; j < SAMPLE / (4 * THREADS); ++j) {
            uint32_t i = (threadIdx.x + j * THREADS) * 4;
            uint32_t base = (((i / span) * args.vocab_size + args.vocab_size / 2) / (SAMPLE / span)) & ~3u;
            uint4 v = *reinterpret_cast<const uint4*>(input + base + i % span);
            key = max(key, max(max(census_key(v.x), census_key(v.y)), max(census_key(v.z), census_key(v.w))));
        }
    } else {
        static_assert(SAMPLE == 4096);
        constexpr uint32_t span = 32;
        #pragma unroll
        for (int j = 0; j < SAMPLE / THREADS; ++j) {
            uint32_t i = threadIdx.x + j * THREADS;
            uint32_t base = (((i / span) * args.vocab_size + args.vocab_size / 2) / (SAMPLE / span)) & ~3u;
            key = max(key, census_key(input[base + i % span]));
        }
    }
    key = rank_sample_key(key, exchange);
    uint32_t sample_hits = args.topk * SAMPLE;
    Row* state = row_state(args, blockIdx.x);
    if constexpr (GROUPED) {
        // The next kernel replaces these three sampled bounds with the final
        // pivot and zero counters. No collector runs until that launch completes.
        uint32_t conservative = (2 * sample_hits - 1) / args.vocab_size;
        uint32_t proposal = (9 * sample_hits - 1) / (8 * args.vocab_size);
        uint32_t upper = (sample_hits - 1) / (2 * args.vocab_size);
        if (threadIdx.x == conservative) state->pivot = key;
        if (threadIdx.x == proposal) state->greater = key;
        if (threadIdx.x == upper) state->equal = key;
    } else {
        uint32_t rank;
        if (args.topk == 512 && sample_hits > 16ull * args.vocab_size &&
            sample_hits <= 24ull * args.vocab_size) {
            rank = (7 * sample_hits - 1) / (4 * args.vocab_size);
        } else {
            uint32_t factor = sample_hits <= 16u * args.vocab_size ? 4 : 3;
            rank = (factor * sample_hits - 1) / (2 * args.vocab_size);
        }
        if (threadIdx.x == rank) *state = {key, 0, 0, 0};
    }
}

// Independent row estimates occasionally undershoot k. A group median reduces
// this variation on similarly distributed rows. Rows outside their own sampled
// interval use their conservative estimate; the full scan certifies every row.
static __global__ void choose_group_pivots(TopkSelectArgs args) {
    __shared__ uint32_t exchange[THREADS];
    uint32_t first = blockIdx.x * THREADS;
    uint32_t count = min(uint32_t(THREADS), args.batch_size - first);
    bool valid = threadIdx.x < count;
    Row* state = valid ? row_state(args, first + threadIdx.x) : nullptr;
    uint32_t conservative = valid ? state->pivot : 0;
    uint32_t selected = conservative;
    if (count >= 32) {
        uint32_t proposal = valid ? state->greater : 0;
        uint32_t upper = valid ? state->equal : 0;
        uint32_t key = rank_sample_key(proposal, exchange);
        if (threadIdx.x == count / 2) exchange[0] = key;
        __syncthreads();
        uint32_t median = exchange[0];
        if (conservative <= median && median <= upper) selected = median;
    }
    if (valid) *state = {selected, 0, 0, 0};
}

template<int VECTORS, int BLOCK_THREADS, bool POSITIVE_PIVOT, bool FULL_TILE>
__device__ __forceinline__ void collect_tiles_impl(TopkSelectArgs args) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    Row* state = row_state(args, blockIdx.y);
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.y) * args.stride_input_batch;
    uint32_t pivot = state->pivot;
    int32_t raw_pivot = static_cast<int32_t>(pivot ^ 0x80000000u);

    uint32_t max_abs = 0;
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
                max_abs = max(max_abs, raw & 0x7fffffffu);
                bool gt, eq;
                if constexpr (POSITIVE_PIVOT) {
                    gt = static_cast<int32_t>(raw) > raw_pivot;
                    eq = static_cast<int32_t>(raw) == raw_pivot;
                } else {
                    uint32_t key = key_from_bits(raw);
                    gt = key > pivot;
                    eq = key == pivot;
                }
                greater |= uint32_t(gt) << (4 * j + e);
                equal |= uint32_t(eq) << (4 * j + e);
            }
        }
    }
    // Each warp reserves a consecutive range only for the class it observed.
    uint32_t flags = __ballot_sync(0xffffffffu, max_abs > 0x7f800000u);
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
    uint32_t mask = (gt < 4 * args.topk ? greater : 0) | (eq < args.topk ? equal : 0);
    while (mask) {
        uint32_t pos = __ffs(mask) - 1;
        uint32_t col = blockIdx.x * TILE + (threadIdx.x + (pos / 4) * BLOCK_THREADS) * 4 + pos % 4;
        if (greater & (1u << pos)) {
            if (gt < 4 * args.topk) pairs[gt] = (uint64_t(input[col]) << 32) | col;
            ++gt;
        } else {
            if (eq < args.topk) pairs[4 * args.topk + eq] = (uint64_t(input[col]) << 32) | col;
            ++eq;
        }
        mask &= mask - 1;
    }
}

// Equal values are stored up to k, independently of the greater-value cap.
// If either certificate fails, the bounded lists cannot establish exact top-k.
template<int VECTORS, int BLOCK_THREADS = THREADS>
__global__ void collect_tiles(TopkSelectArgs args) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    bool full = (blockIdx.x + 1) * TILE <= args.vocab_size;
    if (row_state(args, blockIdx.y)->pivot > 0x80000000u) {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, true, true>(args);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, true, false>(args);
    } else {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, false, true>(args);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, false, false>(args);
    }
}

__device__ __forceinline__ bool needs_retry(const Row& state, uint32_t k) {
    return state.greater > 4 * k || state.greater + state.equal < k;
}

// Sorting raw FP32 with a reversible sign transform preserves each returned
// value's original bits, including signed zeros. Key zero is below -infinity.
template<int CAPACITY>
using CandidateSort = cub::BlockRadixSort<uint32_t, THREADS, CAPACITY / THREADS, uint32_t>;

template<int CAPACITY, typename Index>
__device__ void write_sorted(TopkSelectArgs args, const Row* state, uint32_t count,
                             typename CandidateSort<CAPACITY>::TempStorage& temp) {
    constexpr int ITEMS = CAPACITY / THREADS;
    const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
    uint32_t keys[ITEMS], indices[ITEMS];
    // Padding gets key zero. Raw -0 sorts one below the normalized zero
    // pivot; subtract two so every valid key remains strictly positive.
    uint32_t origin = state->pivot - 2;
    bool needs_all_bits = false;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        uint32_t i = threadIdx.x + j * THREADS;
        uint64_t pair = i < count ? pairs[i < state->greater ? i : 4 * args.topk + i - state->greater] : INVALID_PAIR;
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
        uint32_t i = threadIdx.x + j * THREADS;
        if (i < args.topk) {
            uint32_t ordered = keys[j] + origin;
            write_value_index<Index>(args, row, i, indices[j],
                                    ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
        }
    }
}

template<typename Index, bool LARGE = false>
__global__ void finish_pivot_candidates(TopkSelectArgs args) {
    const Row* state = row_state(args, blockIdx.x);
    using Config = TopkSelectConfig<float, Index, true, false, true, 1024, 512, 1, 8192, 4096, 3>;
    if (state->nan) {
        topk_select_common::TopkSelectKernelBase<Config>::take_action_when_have_nan(args, blockIdx.x);
        return;
    }
    if (needs_retry(*state, args.topk)) return;
    uint32_t count = max(args.topk, state->greater);
    // Greater keys precede equal keys in the two collectors. When the
    // greater group is constant, both groups are already value-sorted.
    if (count == args.topk) {
        const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
        uint32_t first = state->greater ? key_from_bits(uint32_t(pairs[0] >> 32)) : 0;
        bool differs = false;
        for (uint32_t i = threadIdx.x; i < state->greater; i += THREADS)
            differs |= key_from_bits(uint32_t(pairs[i] >> 32)) != first;
        if (!args.sorted_value || !__syncthreads_or(differs)) {
            uint32_t row = blockIdx.x;
            for (uint32_t i = threadIdx.x; i < count; i += THREADS) {
                uint64_t pair = pairs[i < state->greater ? i : 4 * args.topk + i - state->greater];
                write_value_index<Index>(args, row, i, uint32_t(pair), uint32_t(pair >> 32));
            }
            return;
        }
    }
    __shared__ union {
        CandidateSort<1024>::TempStorage small;
        CandidateSort<1280>::TempStorage n1280;
        CandidateSort<1536>::TempStorage n1536;
        CandidateSort<1792>::TempStorage n1792;
        CandidateSort<2048>::TempStorage medium;
        CandidateSort<3072>::TempStorage mid_large;
        CandidateSort<4096>::TempStorage large;
    } temp;
    // Most dense-sample rows contain 1280–1792 candidates. Round these
    // sorts up to a single additional item per thread instead of 2048.
    if constexpr (LARGE) {
        if (count > 1024 && count <= 1792) {
            if (count <= 1280) write_sorted<1280, Index>(args, state, count, temp.n1280);
            else if (count <= 1536) write_sorted<1536, Index>(args, state, count, temp.n1536);
            else write_sorted<1792, Index>(args, state, count, temp.n1792);
            return;
        }
    }
    if (count <= 1024) write_sorted<1024, Index>(args, state, count, temp.small);
    else if (count <= 2048) write_sorted<2048, Index>(args, state, count, temp.medium);
    else if (count <= 3072) write_sorted<3072, Index>(args, state, count, temp.mid_large);
    else write_sorted<4096, Index>(args, state, count, temp.large);
}

template<typename Config, int ROWS = 1>
__global__ __launch_bounds__(Config::num_threads, 1) void retry_rows(TopkSelectArgs args) {
    using Kernel = TopkSelectKernelFP32<Config>;
    __shared__ typename Kernel::SharedMemoryPlanBase smem;
    if constexpr (ROWS == 1) {
        const Row* state = row_state(args, blockIdx.x);
        if (state->nan || !needs_retry(*state, args.topk)) return;
        Kernel::template topk_select_kernel_devfunc<false>(args, smem);
    } else {
        static_assert(ROWS <= 32);
        // One warp checks a group at once. Only uncertified rows pay for a rescan.
        uint32_t first = blockIdx.x * ROWS;
        __shared__ uint32_t retries;
        if (threadIdx.x < 32) {
            uint32_t row = first + threadIdx.x;
            bool failed = false;
            if (threadIdx.x < ROWS && row < args.batch_size) {
                const Row* state = row_state(args, row);
                failed = !state->nan && needs_retry(*state, args.topk);
            }
            uint32_t mask = __ballot_sync(0xffffffffu, failed);
            if (threadIdx.x == 0) retries = mask;
        }
        __syncthreads();
        for (uint32_t mask = retries; mask; mask &= mask - 1) {
            Kernel::template topk_select_kernel_devfunc<false>(args, smem, first + __ffs(mask) - 1);
            __syncthreads();
        }
    }
}

}  // namespace pivot

template<typename Index>
void launch_row_split_pivot(const TopkSelectArgs& args) {
    hggcStream_t stream = args.stream;
    auto launch = [&]<bool LARGE>() {
        constexpr int vectors = 8;
        constexpr int scan_threads = LARGE ? 32 : pivot::THREADS;
        constexpr int tile = scan_threads * vectors * 4;
        constexpr int rows_per_retry = LARGE ? 16 : 1;
        pivot::estimate_pivot<4096, LARGE><<<args.batch_size, pivot::THREADS, 0, stream>>>(args);
        check_launch();
        if constexpr (LARGE) {
            uint32_t groups = (args.batch_size + pivot::THREADS - 1) / pivot::THREADS;
            pivot::choose_group_pivots<<<groups, pivot::THREADS, 0, stream>>>(args);
            check_launch();
        }
        dim3 tiles((args.vocab_size + tile - 1) / tile, args.batch_size);
        pivot::collect_tiles<vectors, scan_threads><<<tiles, scan_threads, 0, stream>>>(args);
        check_launch();
        pivot::finish_pivot_candidates<Index, LARGE><<<args.batch_size, pivot::THREADS, 0, stream>>>(args);
        check_launch();
        uint32_t groups = (args.batch_size + rows_per_retry - 1) / rows_per_retry;
        auto retry = [&]<typename Config>() {
            pivot::retry_rows<Config, rows_per_retry><<<groups, Config::num_threads, 0, stream>>>(args);
        };
        if (args.sorted_value)
            dispatch_small_row<Index, true, false, true>(args.topk, retry);
        else
            dispatch_small_row<Index, false, false, true>(args.topk, retry);
        check_launch();
    };
    // Keep the sparse-sample policy for rows with few expected top-k hits.
    if (args.batch_size >= 512 && args.topk == 1024 && args.topk * 4096u > 16u * args.vocab_size)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

template void launch_row_split_pivot<int32_t>(const TopkSelectArgs&);
template void launch_row_split_pivot<int64_t>(const TopkSelectArgs&);

}  // namespace topk_select_fp32
