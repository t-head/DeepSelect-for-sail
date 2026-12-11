#pragma once

#include "sampler.cuh"
#include "ppu_kernels/utils.cuh"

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

using sampler::ExactRecovery;
using sampler::FlaggedCandidates;
using sampler::RowScores;
using sampler::SavedCandidates;
using sampler::best_below;
using sampler::census_key;
using sampler::is_nan_bits;
using sampler::sampler_column;
using sampler::signal_nan;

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

// Sampled ranks control the load per CTA. Only the full-row counts can
// certify that the buckets contain all winners.
template<bool SmallK>
static __global__ void sample_bounds(TopkSelectArgs args) {
    constexpr unsigned rank_numerator = SmallK ? 5 : 3;
    constexpr unsigned sample_low_bit = 16;
    using Sort = cub::BlockRadixSort<uint32_t, THREADS, ITEMS>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ uint32_t ordered[TILE];
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t keys[ITEMS];
    for (unsigned j = 0; j < ITEMS; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        keys[j] = census_key(input[sampler_column<TILE>(i, args.vocab_size, blockIdx.x)]);
    }
    Sort(temp).SortDescendingBlockedToStriped(keys, sample_low_bit, 32);
    for (unsigned j = 0; j < ITEMS; ++j) ordered[threadIdx.x + j * THREADS] = keys[j];
    __syncthreads();
    auto rank_for_weight = [&](uint32_t weight) {
        return (uint64_t(weight) * args.topk * TILE - 1) / (2 * BINS * args.vocab_size);
    };
    uint32_t lower_margin = 0;
    if constexpr (!SmallK) {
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
            Sort(temp).SortDescendingBlockedToStriped(keys, 0, sample_low_bit + 1);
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
static __global__ void partition_tiles(TopkSelectArgs args) {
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

template<unsigned Capacity, typename Index>
__device__ void sort_bucket(const uint32_t* input, const uint32_t* columns, uint32_t count, uint32_t emit,
                            uint32_t* values, Index* indices, int64_t offset,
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
            write_value_index(indices, values, i, cols[j], input[cols[j]], offset);
        }
    }
}

template<typename Index, bool SmallK>
__global__ void finish_buckets(TopkSelectArgs args) {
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
    auto* indices = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch + start;
    int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    unsigned emit = min(count, args.topk - start);
    bool uniform = bin == BINS || (bin == 0 && !state->above_top);
    // Counts cover the full bin; the workspace has a bounded overflow reserve.
    // An uncertified, truncated bin may have discarded winners.
    if (!uniform && count > capacity) {
        if (threadIdx.x == 0) atomicExch(&state->retry, 1u);
        return;
    }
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
            write_value_index(indices, values, i, col, input[col], offset);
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
            sort_bucket<256>(input, columns, count, emit, values, indices, offset, temp.tiny);
            return;
        }
    }
    if (count <= 1024)
        sort_bucket<1024>(input, columns, count, emit, values, indices, offset, temp.small);
    else
        sort_bucket<2048>(input, columns, count, emit, values, indices, offset, temp.large);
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

template<typename Index, typename Kernel>
__device__ bool recover_from_buckets(TopkSelectArgs args, typename Kernel::Shared& smem,
                                     const Header* state, uint32_t row) {
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    uint32_t prefix = 0, pending = 0;
    for (uint32_t bin = 0; bin <= BINS && prefix < args.topk; ++bin) {
        const uint32_t count = state->count[bin];
        const bool uniform = bin == BINS || (bin == 0 && !state->above_top);
        if (!uniform && count > capacity) return false;
        if (!uniform && count > FINISH_SORT_CAPACITY) pending |= 1u << bin;
        prefix += count;
    }
    if (prefix + 1 < args.topk) return false;

    // Complete higher buckets already contain every possible winner.
    // Repair only bins that the normal epilogue could not order directly.
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    const auto* columns = reinterpret_cast<const uint32_t*>(state + 1);
    while (pending) {
        const uint32_t bin = __ffs(pending) - 1;
        pending &= pending - 1;
        uint32_t start = 0;
        for (uint32_t q = 0; q < bin; ++q) start += state->count[q];
        const uint32_t count = state->count[bin];
        auto slice = args;
        slice.topk = min(args.topk - start, count);
        slice.output_index = static_cast<Index*>(args.output_index) + start;
        slice.output_value = static_cast<uint32_t*>(args.output_value) + start;
        Kernel::select(slice, smem, row, SavedCandidates{ColumnPairs{scores, columns + bin * capacity}, count});
        __syncthreads();
    }
    if (prefix < args.topk) {
        const uint64_t last = best_below<Kernel::THREADS>(scores, args.vocab_size, state->floor[BINS - 1]);
        if (threadIdx.x == 0)
            write_value_index<Index>(args, row, prefix, uint32_t(last), uint32_t(last >> 32));
    }
    return true;
}

template<typename Index, bool SmallK>
__global__ __launch_bounds__(RETRY_THREADS<SmallK>, 1) void retry_rows(TopkSelectArgs args) {
    // Severe overflow and underflow still require exact full-row selection.
    using Kernel = ExactRecovery<Index, SmallK ? 1024 : 4096>;
    __shared__ typename Kernel::Shared smem;
    const Header* state = row_state(args, blockIdx.x);
    if (state->nan) signal_nan<Index>(args, blockIdx.x);
    else if (state->retry) {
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
            Kernel::select(args, smem, blockIdx.x, FlaggedCandidates{scores, masks, words, column});
        } else if (!recover_from_buckets<Index, Kernel>(args, smem, state, blockIdx.x)) {
            const auto* scores = static_cast<const uint32_t*>(args.input) +
                                 uint64_t(blockIdx.x) * args.stride_input_batch;
            Kernel::select(args, smem, blockIdx.x, RowScores{scores, args.vocab_size});
        }
    }
}
}  // namespace topk_select_fp32::bucket

namespace topk_select_fp32 {
template<typename Index, bool SmallK>
static void plan_bucket_passes(KernelSequence& sequence, const TopkSelectArgs& args) {
    constexpr unsigned scan_items = SmallK ? bucket::SMALL_K_SCAN_ITEMS : bucket::LARGE_K_SCAN_ITEMS;
    constexpr unsigned tile = bucket::THREADS * scan_items;
    uint32_t rows = args.batch_size;
    dim3 tiles((args.vocab_size + tile - 1) / tile, rows);
    sequence.add(bucket::sample_bounds<SmallK>, rows, bucket::THREADS, 0, args);
    sequence.add(bucket::partition_tiles<scan_items>, tiles, bucket::THREADS, 0, args);
    sequence.add(bucket::finish_buckets<Index, SmallK>, dim3(bucket::BINS + 1, rows), bucket::THREADS, 0, args);
    sequence.add(bucket::retry_rows<Index, SmallK>, rows, bucket::RETRY_THREADS<SmallK>, 0, args);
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

using sampler::ExactRecovery;
using sampler::FlaggedCandidates;
using sampler::RowScores;
using sampler::SavedCandidates;
using sampler::best_below;
using sampler::census_key;
using sampler::sampler_column;
using sampler::signal_nan;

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
static_assert(PIVOT_GREATER_CAPACITY_MULTIPLIER > FINISH_CAPACITY_MULTIPLIER);
static_assert(PIVOT_MASK_ALIGN % THREADS == 0);

__device__ __forceinline__ uint32_t* greater_masks(const TopkSelectArgs& args, uint32_t row, uint32_t stride) {
    auto* storage = static_cast<uint32_t*>(args.ppu_workspace);
    return storage + uint64_t(args.batch_size) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk) +
           uint64_t(row) * stride;
}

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
        #pragma unroll
        for (int j = 0; j < SAMPLE / THREADS; ++j) {
            uint32_t i = threadIdx.x + j * THREADS;
            key = max(key, census_key(input[sampler_column<SAMPLE>(i, args.vocab_size, blockIdx.x)]));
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
        // The smaller selections benefit from extra slack. Larger selections
        // already retain more candidates and keep the original sample rank.
        if (args.topk <= 512) rank += (rank + 7) / 8;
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

template<int VECTORS, int BLOCK_THREADS, bool NONNEGATIVE_PIVOT, bool FULL_TILE>
__device__ __forceinline__ void collect_tiles_impl(TopkSelectArgs args, uint32_t mask_stride) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    static_assert(VECTORS * 4 == 32 && PIVOT_MASK_ALIGN % BLOCK_THREADS == 0);
    Row* state = row_state(args, blockIdx.y);
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.y) * args.stride_input_batch;
    uint32_t pivot = state->pivot;
    const uint32_t raw_pivot = NONNEGATIVE_PIVOT ? pivot ^ 0x80000000u : ~pivot;
    const uint32_t equal_mask = raw_pivot == 0 ? 0x7fffffffu : 0xffffffffu;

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
                if constexpr (NONNEGATIVE_PIVOT) {
                    gt = static_cast<int32_t>(raw) > static_cast<int32_t>(raw_pivot);
                    eq = (raw & equal_mask) == raw_pivot;
                } else {
                    // Below zero, unsigned raw bits are reversed among negative scores.
                    // Every nonnegative score also precedes the negative pivot.
                    gt = raw < raw_pivot;
                    eq = raw == raw_pivot;
                }
                greater |= uint32_t(gt) << (4 * j + e);
                equal |= uint32_t(eq) << (4 * j + e);
            }
        }
    }
    if (mask_stride)
        greater_masks(args, blockIdx.y, mask_stride)[blockIdx.x * BLOCK_THREADS + threadIdx.x] = greater;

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

// Equal values are stored up to k, independently of the greater-value cap.
// If either certificate fails, the bounded lists cannot establish exact top-k.
template<int VECTORS, int BLOCK_THREADS = THREADS>
__global__ void collect_tiles(TopkSelectArgs args, uint32_t mask_stride) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    bool full = (blockIdx.x + 1) * TILE <= args.vocab_size;
    if (row_state(args, blockIdx.y)->pivot >= 0x80000000u) {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, true, true>(args, mask_stride);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, true, false>(args, mask_stride);
    } else {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, false, true>(args, mask_stride);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, false, false>(args, mask_stride);
    }
}

__device__ __forceinline__ bool needs_retry(const Row& state, uint32_t k) {
    return state.greater > FINISH_CAPACITY_MULTIPLIER * k || state.greater + state.equal < k;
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
    const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        uint32_t i = threadIdx.x + j * THREADS;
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
        uint32_t i = threadIdx.x + j * THREADS;
        if (i < args.topk) {
            uint32_t ordered = keys[j] + origin;
            write_value_index<Index>(args, row, i, indices[j],
                                    ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
        }
    }
}

// The collector can retain more than k strictly-greater candidates. Select
// the exact kth key before writing, without ordering the selected values.
template<typename Index>
__device__ void write_unsorted_topk(TopkSelectArgs args, const Row* state) {
    constexpr uint32_t WARPS = THREADS / 32;
    constexpr uint32_t ITEMS = FINISH_CAPACITY_MULTIPLIER * 1024 / THREADS;
    static_assert(ITEMS <= 32);
    __shared__ RowShared<WARPS, false> scratch;
    const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
    const uint32_t count = state->greater;
    const uint32_t thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    uint32_t planes[32]{};
    uint32_t candidates = 0, lo = UINT32_MAX, hi = 0;
    #pragma unroll
    for (uint32_t item = 0; item < ITEMS; ++item) {
        const uint32_t i = item * THREADS + thread;
        if (i < count) {
            const uint32_t bits = uint32_t(pairs[i] >> 32);
            // Match write_sorted's key ordering, including signed zero.
            const uint32_t key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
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
    // After selection, candidates are all tied at the boundary. Keep just
    // enough in thread/item order, the same order as the stable block sort.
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
        const uint64_t pair = pairs[item * THREADS + thread];
        write_value_index<Index>(args, blockIdx.x, dest++, uint32_t(pair), uint32_t(pair >> 32));
        accepted &= accepted - 1;
    }
}

template<typename Index, bool LARGE = false, bool UNORDERED = false>
__global__ void finish_pivot_candidates(TopkSelectArgs args) {
    const Row* state = row_state(args, blockIdx.x);
    if (state->nan) {
        signal_nan<Index>(args, blockIdx.x);
        return;
    }
    if (needs_retry(*state, args.topk)) return;
    uint32_t count = max(args.topk, state->greater);
    // Greater keys precede equal keys in the two collectors. When the
    // greater group is constant, both groups are already value-sorted.
    if (count == args.topk) {
        const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
        uint32_t first = state->greater ? canonical_key_from_bits(uint32_t(pairs[0] >> 32)) : 0;
        bool differs = false;
        for (uint32_t i = threadIdx.x; i < state->greater; i += THREADS)
            differs |= canonical_key_from_bits(uint32_t(pairs[i] >> 32)) != first;
        if (UNORDERED || !__syncthreads_or(differs)) {
            uint32_t row = blockIdx.x;
            const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
            for (uint32_t i = threadIdx.x; i < count; i += THREADS) {
                uint64_t pair = pairs[i < state->greater ? i : equal_offset + i - state->greater];
                write_value_index<Index>(args, row, i, uint32_t(pair), uint32_t(pair >> 32));
            }
            return;
        }
    }
    if constexpr (UNORDERED) {
        write_unsorted_topk<Index>(args, state);
        return;
    }
    __shared__ union {
        CandidateSort<1024>::TempStorage small;
        CandidateSort<1280>::TempStorage n1280;
        CandidateSort<1536>::TempStorage n1536;
        CandidateSort<1792>::TempStorage n1792;
        CandidateSort<2048>::TempStorage medium;
        CandidateSort<2304>::TempStorage n2304;
        CandidateSort<2560>::TempStorage n2560;
        CandidateSort<3072>::TempStorage mid_large;
        CandidateSort<4096>::TempStorage large;
    } temp;
    // In the smaller and grouped selections these counts are common.
    // Round up by one item per lane rather than to the next power of two.
    if ((LARGE || args.topk <= 512) && count > 1024 && count <= 1792) {
        if (count <= 1280) write_sorted<1280, Index>(args, state, count, temp.n1280);
        else if (count <= 1536) write_sorted<1536, Index>(args, state, count, temp.n1536);
        else write_sorted<1792, Index>(args, state, count, temp.n1792);
        return;
    }
    if (count <= 1024) write_sorted<1024, Index>(args, state, count, temp.small);
    else if (count <= 2048) write_sorted<2048, Index>(args, state, count, temp.medium);
    else if (count <= 2304) write_sorted<2304, Index>(args, state, count, temp.n2304);
    else if (count <= 2560) write_sorted<2560, Index>(args, state, count, temp.n2560);
    else if (count <= 3072) write_sorted<3072, Index>(args, state, count, temp.mid_large);
    else write_sorted<4096, Index>(args, state, count, temp.large);
}

template<typename Kernel, uint32_t ScanThreads>
__device__ __forceinline__ void recover_greater_mask(
    const TopkSelectArgs& args, typename Kernel::Shared& smem, uint32_t row, uint32_t mask_stride) {
    constexpr uint32_t tile = 32 * ScanThreads;
    const uint32_t words = ((args.vocab_size + tile - 1) / tile) * ScanThreads;
    const auto* masks = greater_masks(args, row, mask_stride);
    auto column = [](uint32_t word, uint32_t bit) {
        return (word / ScanThreads) * tile + ((bit / 4) * ScanThreads + word % ScanThreads) * 4 + bit % 4;
    };
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    Kernel::select(args, smem, row, FlaggedCandidates{scores, masks, words, column});
}

template<typename Kernel, uint32_t ScanThreads>
__device__ __forceinline__ void recover_row(TopkSelectArgs args, typename Kernel::Shared& smem,
                                            const Row* state, uint32_t row, uint32_t mask_stride) {
    // The parallel collectors count all qualifying values. If every higher
    // pair fit in the reserve, those pairs already contain the exact TopK.
    const uint32_t greater = state->greater;
    if (greater > FINISH_CAPACITY_MULTIPLIER * args.topk && greater <= PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk) {
        const auto* retained = reinterpret_cast<const uint64_t*>(state + 1);
        Kernel::select(args, smem, row, SavedCandidates{retained, greater});
    } else if (mask_stride && greater > PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk &&
               greater <= args.vocab_size / 4) {
        recover_greater_mask<Kernel, ScanThreads>(args, smem, row, mask_stride);
    } else if (greater + state->equal + 1 == args.topk) {
        // All pairs above or equal to the pivot are retained. Preserve those
        // winners and reduce just the missing rank below the pivot.
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        const uint64_t last = best_below<Kernel::THREADS>(scores, args.vocab_size, state->pivot);
        const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
        const auto* retained = reinterpret_cast<const uint64_t*>(state + 1);
        auto pairs = [=](uint32_t pos) {
            if (pos + 1 == args.topk) return last;
            return retained[pos < greater ? pos : equal_offset + pos - greater];
        };
        Kernel::write_pairs(args, smem, row, pairs);
    } else {
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        Kernel::select(args, smem, row, RowScores{scores, args.vocab_size});
    }
}

template<typename Index, int ROWS, uint32_t ScanThreads>
__global__ __launch_bounds__(512, 1) void retry_rows(TopkSelectArgs args, uint32_t mask_stride) {
    using Kernel = ExactRecovery<Index, 1024>;
    __shared__ typename Kernel::Shared smem;
    if constexpr (ROWS == 1) {
        const Row* state = row_state(args, blockIdx.x);
        if (state->nan || !needs_retry(*state, args.topk)) return;
        recover_row<Kernel, ScanThreads>(args, smem, state, blockIdx.x, mask_stride);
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
            const uint32_t row = first + __ffs(mask) - 1;
            recover_row<Kernel, ScanThreads>(args, smem, row_state(args, row), row, mask_stride);
            __syncthreads();
        }
    }
}

}  // namespace pivot

template<typename Index>
void plan_row_split_pivot(KernelSequence& sequence, const TopkSelectArgs& args) {
    const uint32_t mask_stride = pivot_mask_stride(args.vocab_size, args.batch_size, args.topk);
    auto launch = [&]<bool LARGE>() {
        constexpr int vectors = 8;
        constexpr int scan_threads = LARGE ? 32 : pivot::THREADS;
        constexpr int tile = scan_threads * vectors * 4;
        constexpr int rows_per_retry = LARGE ? 16 : 1;
        sequence.add(pivot::estimate_pivot<4096, LARGE>, args.batch_size, pivot::THREADS, 0, args);
        if constexpr (LARGE) {
            uint32_t groups = (args.batch_size + pivot::THREADS - 1) / pivot::THREADS;
            sequence.add(pivot::choose_group_pivots, groups, pivot::THREADS, 0, args);
        }
        dim3 tiles((args.vocab_size + tile - 1) / tile, args.batch_size);
        sequence.add(pivot::collect_tiles<vectors, scan_threads>, tiles, scan_threads, 0, args, mask_stride);
        if (args.sorted_value)
            sequence.add(pivot::finish_pivot_candidates<Index, LARGE>, args.batch_size, pivot::THREADS, 0, args);
        else
            sequence.add(pivot::finish_pivot_candidates<Index, LARGE, true>, args.batch_size, pivot::THREADS, 0, args);
        uint32_t groups = (args.batch_size + rows_per_retry - 1) / rows_per_retry;
        sequence.add(pivot::retry_rows<Index, rows_per_retry, scan_threads>, groups, 512, 0, args, mask_stride);
    };
    // Group sparse estimates once the score matrix is large enough for the
    // additional launch to amortize across rows.
    const bool large_score_matrix = args.batch_size >= 512 ||
        uint64_t(args.batch_size) * args.vocab_size >= 256ull * 160 * 1024;
    if (large_score_matrix && args.topk == 1024 && args.topk * 4096u > 16u * args.vocab_size)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

}  // namespace topk_select_fp32


