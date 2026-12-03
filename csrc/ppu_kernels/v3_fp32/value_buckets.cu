// Parallel value-sorted TopK for long FP32 rows and mid-sized batches.
#include "topk_select.cuh"
#include "general_topk_common.cuh"

namespace topk_select_fp32::bucket {

constexpr uint32_t THREADS = 256;
constexpr uint32_t ITEMS = 8;
constexpr uint32_t TILE = THREADS * ITEMS;

__device__ Header* row_state(const TopkSelectArgs& args, uint32_t row) {
    size_t words = sizeof(Header) / sizeof(uint32_t) + (BINS + 1) * max(args.topk, MIN_CAPACITY);
    return reinterpret_cast<Header*>(static_cast<uint32_t*>(args.ppu_workspace) + row * words);
}

// Sampled ranks control the load per CTA. Only the full-row counts can
// certify that the buckets contain all winners.
template<bool SmallK>
static __global__ void sample_bounds(TopkSelectArgs args) {
    // Short spans avoid oversampling a contiguous cluster of winners at k=1024.
    constexpr unsigned span = SmallK ? 8 : 32;
    constexpr unsigned rank_numerator = SmallK ? 5 : 3;
    using Sort = cub::BlockRadixSort<uint32_t, THREADS, ITEMS>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ uint32_t ordered[TILE];
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t keys[ITEMS];
    for (unsigned j = 0; j < ITEMS; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        unsigned base = (i / span) * args.vocab_size / (TILE / span);
        keys[j] = census_key(input[base + i % span]);
    }
    Sort(temp).SortDescendingBlockedToStriped(keys);
    for (unsigned j = 0; j < ITEMS; ++j) ordered[threadIdx.x + j * THREADS] = keys[j];
    __syncthreads();
    Header* state = row_state(args, blockIdx.x);
    if (threadIdx.x < BINS) {
        // Target rank 2.5k for sparse winners and 1.5k for larger k.
        unsigned rank = (uint64_t(threadIdx.x + 1) * rank_numerator * args.topk * TILE - 1) / (2 * BINS * args.vocab_size);
        state->floor[threadIdx.x] = ordered[rank];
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
    #pragma unroll
    for (unsigned j = 0; j < ScanItems; ++j) {
        unsigned bin = BINS + 1;
        uint32_t col = tile + j * THREADS + threadIdx.x;
        if (col < args.vocab_size) {
            uint32_t bits = input[col], key = key_from_bits(bits);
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
    #pragma unroll
    for (unsigned j = 0; j < ScanItems; ++j) {
        unsigned bin = bins[j];
        if (bin <= BINS) {
            unsigned dest = bases[bin] + positions[j];
            unsigned capacity = max(args.topk, MIN_CAPACITY);
            if (dest < capacity) columns[bin * capacity + dest] = tile + j * THREADS + threadIdx.x;
        }
    }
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
        keys[j] = i < count ? key_from_bits(input[cols[j]]) : 0;  // Padding sorts below -inf.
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

    unsigned capacity = max(args.topk, MIN_CAPACITY);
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
    if (!uniform && count > 2048) {
        bool mixed = false;
        uint32_t first = key_from_bits(input[columns[0]]);
        for (unsigned i = threadIdx.x; i < count; i += THREADS)
            mixed |= key_from_bits(input[columns[i]]) != first;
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
constexpr unsigned RETRY_THREADS = SmallK ? 512 : THREADS;

template<typename Index, bool SmallK>
__global__ __launch_bounds__(RETRY_THREADS<SmallK>, 1) void retry_rows(TopkSelectArgs args) {
    // Severe overflow and underflow still require exact full-row selection.
    using Config = TopkSelectConfig<float, Index, true, false, true,
        SmallK ? 1024 : 4096, RETRY_THREADS<SmallK>, 1, SmallK ? 8192 : 4096, 4096, 3>;
    using Kernel = TopkSelectKernelFP32<Config>;
    __shared__ typename Kernel::SharedMemoryPlanBase smem;
    const Header* state = row_state(args, blockIdx.x);
    if (state->nan) Kernel::take_action_when_have_nan(args, blockIdx.x);
    else if (state->retry) Kernel::template topk_select_kernel_devfunc<false>(args, smem);
}
}  // namespace topk_select_fp32::bucket

namespace topk_select_fp32 {
template<typename Index, bool SmallK>
static void launch_bucket_passes(const TopkSelectArgs& args) {
    constexpr unsigned scan_items = SmallK ? 16 : bucket::ITEMS;
    constexpr unsigned tile = bucket::THREADS * scan_items;
    hggcStream_t stream = args.stream;
    uint32_t rows = args.batch_size;
    dim3 tiles((args.vocab_size + tile - 1) / tile, rows);
    bucket::sample_bounds<SmallK><<<rows, bucket::THREADS, 0, stream>>>(args);
    check_launch();
    bucket::partition_tiles<scan_items><<<tiles, bucket::THREADS, 0, stream>>>(args);
    check_launch();
    bucket::finish_buckets<Index, SmallK><<<dim3(bucket::BINS + 1, rows), bucket::THREADS, 0, stream>>>(args);
    check_launch();
    bucket::retry_rows<Index, SmallK><<<rows, bucket::RETRY_THREADS<SmallK>, 0, stream>>>(args);
    check_launch();
}
template<typename Index>
void launch_value_buckets(const TopkSelectArgs& args) {
    if (args.topk == 1024) launch_bucket_passes<Index, true>(args);
    else launch_bucket_passes<Index, false>(args);
}

template void launch_value_buckets<int32_t>(const TopkSelectArgs&);
template void launch_value_buckets<int64_t>(const TopkSelectArgs&);
}  // namespace topk_select_fp32
