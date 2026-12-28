#pragma once

#include "ppu_kernels/compat_cub.cuh"

#include "ppu_kernels/common_parts.cuh"

namespace topk_select_bf16_normal {

template<bool Paged>
__device__ __forceinline__ uint32_t get_row_end(const TopkSelectArgs &args, uint32_t row) {
    if (!args.end_ptr) return args.vocab_size;
    const int32_t end = __ldg(args.end_ptr + row);
    if constexpr (Paged) return min(static_cast<uint32_t>(max(end, 0)), args.vocab_size);
    return end;
}

template<typename Out, typename Map>
__device__ __forceinline__ Out output_position(uint32_t logical, int32_t offset, Map map) {
    if constexpr (std::is_same_v<Map, std::nullptr_t>) return static_cast<Out>(logical) + offset;
    else return map(logical);
}

template<typename Config, uint32_t CAPACITY, uint32_t THREADS = 256, bool FULL_ROW = false, bool FAST_PIVOT = false,
         uint32_t REGISTER_PAIRS = 0, uint32_t RADIX_BITS = 11, bool FORCE_COARSE = false,
         bool MERGE_COARSE_PAIRS = false, bool SINGLE_FINE_PLANE = false, bool DIRECT_OUTPUT = false, bool PADDED_INPUT = false,
         bool ALIGNED_WIDTH = false, bool ENABLE_VECTOR_FINE_CLEAR = true>
class TopkSelectKernelBF16Short {
    using BF16Base = topk_select_common::TopkSelectKernelBF16Base<Config>;
public:
    using ValueT = typename Config::ValueT;
    using OutIdxT = typename Config::OutIdxT;
    static constexpr bool USE_COARSE = CAPACITY >= 8192 || FORCE_COARSE;
    static constexpr uint32_t COARSE_BITS = RADIX_BITS;
    static constexpr uint32_t FINE_BITS = 16 - COARSE_BITS;
    static constexpr uint32_t NUM_COARSE_BINS = 1u << COARSE_BITS;
    static constexpr uint32_t NUM_FINE_BINS = 1u << FINE_BITS;
    static constexpr uint32_t FINE_PLANES = USE_COARSE && RADIX_BITS >= 10 && !SINGLE_FINE_PLANE ? 4u : 1u;
    static_assert(COARSE_BITS >= 9 && COARSE_BITS <= 11);
    static constexpr uint32_t NUM_THREADS = THREADS;
    static constexpr uint32_t NUM_WARPS = THREADS / 32;
    static constexpr uint32_t FINE_GROUP_WARPS = ALIGNED_WIDTH && SINGLE_FINE_PLANE && THREADS == 128 ? 4u : 1u;
    static constexpr uint32_t FINE_GROUPS = NUM_WARPS / FINE_GROUP_WARPS;
    static constexpr uint32_t COARSE_WARPS = !FULL_ROW && THREADS <= 256 ? 8 : 4;
    static constexpr uint32_t COARSE_PLANES = (NUM_WARPS + COARSE_WARPS - 1) / COARSE_WARPS;
    // The final numeric comparison treats signed zeros as equal.
    static constexpr bool RAW_KEYS = !FULL_ROW && USE_COARSE && (THREADS <= 256 || PADDED_INPUT);
    static_assert(!PADDED_INPUT || RAW_KEYS);
    static_assert(!ALIGNED_WIDTH || PADDED_INPUT);
    static constexpr uint32_t MAX_TOPK = Config::max_topk;
    static constexpr bool VECTOR_FINE_CLEAR = ENABLE_VECTOR_FINE_CLEAR && PADDED_INPUT && CAPACITY <= 4096 && MAX_TOPK == 512;
    static constexpr uint32_t NUM_PACKED_VALUES = CAPACITY / (NUM_THREADS * 2);
    static constexpr uint32_t WORDS_PER_VECTOR = CAPACITY == 1024 ? 2 : 4;
    static constexpr uint32_t NUM_REGISTER_KEYS =
        REGISTER_PAIRS ? (REGISTER_PAIRS < NUM_PACKED_VALUES ? REGISTER_PAIRS : NUM_PACKED_VALUES)
        : FULL_ROW && CAPACITY == 16384 ? (THREADS == 256 ? 14 : (THREADS == 1024 ? 8 : 0))
        : (CAPACITY == 1024 ? (THREADS == 256 ? 2 : (THREADS == 128 ? 4 : (THREADS == 64 ? 8 : 0))) : 0);
    static constexpr uint32_t NUM_SHARED_KEYS = NUM_PACKED_VALUES - NUM_REGISTER_KEYS;
    static constexpr uint32_t NUM_SHARED_KEY_SLOTS = NUM_SHARED_KEYS == 0 ? 1 : NUM_SHARED_KEYS;
    static constexpr uint32_t REGISTER_STORAGE = NUM_REGISTER_KEYS == 0 ? 1 : NUM_REGISTER_KEYS;
    static constexpr uint32_t NUM_SORT_KEYS = (MAX_TOPK + NUM_THREADS - 1) / NUM_THREADS;
    static_assert(THREADS == 64 || THREADS == 128 || THREADS == 256 || THREADS == 384 || THREADS == 512
                  || THREADS == 640 || THREADS == 768 || THREADS == 896 || THREADS == 1024);
    static_assert(CAPACITY == 1024 || CAPACITY == 2048 || CAPACITY == 3072 || CAPACITY == 4096
                  || CAPACITY == 6144 || CAPACITY == 7168 || CAPACITY == 8192 || CAPACITY == 10240
                  || CAPACITY == 12288 || CAPACITY == 14336 || CAPACITY == 16384 || CAPACITY == 24576
                  || CAPACITY == 32768);
    static_assert(!FULL_ROW || CAPACITY == 16384);
    static_assert(MAX_TOPK == 512 || MAX_TOPK == 1024 || MAX_TOPK == 2048);
    static_assert(NUM_PACKED_VALUES > 0);
    using BlockRadixSortT = sail::cub::BlockRadixSort<uint32_t, NUM_THREADS, NUM_SORT_KEYS>;

    struct SharedMemoryPlan {
        union {
            uint32_t histogram[NUM_WARPS][256];
            uint32_t coarse_hist[USE_COARSE ? COARSE_PLANES : NUM_WARPS][USE_COARSE ? NUM_COARSE_BINS+1 : 256];
            alignas(VECTOR_FINE_CLEAR ? alignof(uint4) : alignof(uint32_t)) uint32_t fine_hist[FINE_GROUPS * FINE_PLANES]
                [USE_COARSE ? NUM_FINE_BINS + (VECTOR_FINE_CLEAR ? 4u : 1u) : 256u];
            static_assert(USE_COARSE ||
                          (sizeof(coarse_hist) == sizeof(histogram) && sizeof(fine_hist) == sizeof(histogram)),
                          "Small-capacity histogram storage must not grow");
            uint32_t selected_indices[MAX_TOPK];
            typename BlockRadixSortT::TempStorage radix_sort;
        } workspace;
        uint32_t merged[256];
        uint32_t warp_counts[NUM_WARPS];
        uint32_t pivot_bucket;
        uint32_t rank_in_bucket;
    };

    struct EqGtPrefix { uint32_t start_pos; uint32_t eq_quota; };

    static __device__ __forceinline__
    uint32_t ordered_key(uint32_t raw16) {
        uint32_t key = (raw16 ^ (0x8000u | (0u - (raw16 >> 15)))) & 0xffffu;
        return key + (raw16 == 0x8000u);
    }

    static __device__ __forceinline__
    uint32_t packed_element_index(uint32_t packed_idx, uint32_t tid) {
        static_assert(NUM_PACKED_VALUES % WORDS_PER_VECTOR == 0);
        return (packed_idx / WORDS_PER_VECTOR * NUM_THREADS + tid) * (2 * WORDS_PER_VECTOR)
            + (packed_idx % WORDS_PER_VECTOR) * 2;
    }

    static __device__ __forceinline__
    uint32_t read_packed_key(uint32_t (&packed_keys)[NUM_SHARED_KEY_SLOTS][NUM_THREADS], uint32_t packed_idx, uint32_t tid) {
        if constexpr (USE_COARSE) {
            // Volatile keeps full-row keys from staying in registers across stages.
            return reinterpret_cast<volatile uint32_t*>(packed_keys[packed_idx])[tid];
        } else {
            return packed_keys[packed_idx][tid];
        }
    }

    static __device__ __forceinline__
    void clear_histogram(SharedMemoryPlan &smem, uint32_t tid) {
        clear_histogram_no_sync(smem, tid);
        __syncthreads();
    }

    static __device__ __forceinline__
    void clear_histogram_no_sync(SharedMemoryPlan &smem, uint32_t tid) {
        _Pragma("unroll")
        for (uint32_t round = 0; round < NUM_WARPS * 256 / NUM_THREADS; ++round) {
            uint32_t i = round * NUM_THREADS + tid;
            smem.workspace.histogram[i / 256][i % 256] = 0;
        }
    }

    static __device__ __forceinline__
    void find_pivot_and_clear(SharedMemoryPlan &smem, uint32_t rank, uint32_t tid, uint32_t lane_idx) {
        __syncthreads();
        if (tid < 32) {
            uint32_t counts[8];
            uint32_t local_sum = 0;
            _Pragma("unroll")
            for (uint32_t j = 0; j < 8; ++j) {
                uint32_t bin = lane_idx * 8 + j;
                uint32_t count = 0;
                _Pragma("unroll")
                for (uint32_t warp = 0; warp < NUM_WARPS; ++warp) {
                    count += smem.workspace.histogram[warp][bin];
                    smem.workspace.histogram[warp][bin] = 0;
                }
                counts[j] = count;
                local_sum += count;
            }
            uint32_t suffix = warp_level_exclusive_suffix_sum(local_sum);
            _Pragma("unroll")
            for (int32_t j = 7; j >= 0; --j) {
                if (suffix < rank && rank <= suffix + counts[j]) {
                    smem.pivot_bucket = lane_idx * 8 + j;
                    smem.rank_in_bucket = rank - suffix;
                }
                suffix += counts[j];
            }
        }
        __syncthreads();
    }

    static __device__ __forceinline__
    void count_bucket(SharedMemoryPlan &smem, uint32_t bucket, uint32_t warp_idx, uint32_t lane_idx) {
        uint32_t active = __activemask();
        uint32_t peers = __match_any_sync(active, bucket);
        if (lane_idx == __ffs(peers) - 1u)
            atomicAdd(smem.workspace.histogram[warp_idx] + bucket, __popc(peers));
    }

    // The final barrier orders the clear before the next histogram update.
    template<bool CLEAR_AFTER = false>
    static __device__ __forceinline__
    void merge_and_find_pivot(SharedMemoryPlan &smem, uint32_t rank, uint32_t tid, uint32_t lane_idx) {
        if constexpr (NUM_THREADS >= 256) {
            if (tid < 256) {
                uint32_t count = 0;
                _Pragma("unroll")
                for (uint32_t warp = 0; warp < NUM_WARPS; ++warp)
                    count += smem.workspace.histogram[warp][tid];
                smem.merged[tid] = count;
            }
        } else {
            _Pragma("unroll")
            for (uint32_t round = 0; round < 256 / NUM_THREADS; ++round) {
                uint32_t bin = round * NUM_THREADS + tid;
                uint32_t count = 0;
                _Pragma("unroll")
                for (uint32_t warp = 0; warp < NUM_WARPS; ++warp)
                    count += smem.workspace.histogram[warp][bin];
                smem.merged[bin] = count;
            }
        }
        __syncthreads();
        if (tid < 32) {
            uint32_t counts[8];
            uint32_t local_sum = 0;
            _Pragma("unroll")
            for (uint32_t j = 0; j < 8; ++j) {
                counts[j] = smem.merged[lane_idx * 8 + j];
                local_sum += counts[j];
            }
            uint32_t suffix = warp_level_exclusive_suffix_sum(local_sum);
            _Pragma("unroll")
            for (int32_t j = 7; j >= 0; --j) {
                if (suffix < rank && rank <= suffix + counts[j]) {
                    smem.pivot_bucket = lane_idx * 8 + j;
                    smem.rank_in_bucket = rank - suffix;
                }
                suffix += counts[j];
            }
        }
        if constexpr (CLEAR_AFTER)
            clear_histogram_no_sync(smem, tid);
        __syncthreads();
    }

    template<uint32_t FIRST, uint32_t BINS, bool CAN_UNDERFILL>
    static __device__ __forceinline__
    void find_coarse_range(SharedMemoryPlan &smem, uint32_t rank, uint32_t tid, uint32_t warp_idx, uint32_t lane_idx) {
        _Pragma("unroll")
        for (uint32_t round = 0; round < (BINS + NUM_THREADS - 1) / NUM_THREADS; ++round) {
            uint32_t bin = round * NUM_THREADS + tid;
            uint32_t bucket = FIRST + bin;
            if constexpr (BINS % NUM_THREADS != 0) {
                if (bin >= BINS)
                    continue;
            }
            uint32_t count = 0;
            _Pragma("unroll")
            for (uint32_t rep = 0; rep < COARSE_PLANES; ++rep)
                count += smem.workspace.coarse_hist[rep][bucket];
            smem.workspace.coarse_hist[0][bucket] = count;
            uint32_t group_count = __reduce_add_sync(0xffffffffu, count);
            if (lane_idx == 0)
                smem.merged[bin / 32] = group_count;
        }
        __syncthreads();
        if (warp_idx == 0) {
            uint32_t c0 = 2 * lane_idx < BINS / 32 ? smem.merged[2 * lane_idx] : 0;
            uint32_t c1 = 2 * lane_idx + 1 < BINS / 32 ? smem.merged[2 * lane_idx + 1] : 0;
            uint32_t higher_pair_suffix = warp_level_exclusive_suffix_sum(c0 + c1);
            bool owns_rank = higher_pair_suffix < rank && rank <= higher_pair_suffix + c0 + c1;
            bool upper_group = rank <= higher_pair_suffix + c1;
            uint32_t group = 2 * lane_idx + uint32_t(upper_group);
            uint32_t group_rank = rank - higher_pair_suffix - (upper_group ? 0u : c1);
            uint32_t owners = __ballot_sync(0xffffffffu, owns_rank);
            if (!CAN_UNDERFILL || owners != 0) {
                uint32_t owner = __ffs(owners) - 1;
                group = __shfl_sync(0xffffffffu, group, owner);
                group_rank = __shfl_sync(0xffffffffu, group_rank, owner);
                uint32_t bucket = FIRST + group * 32 + lane_idx;
                uint32_t count = smem.workspace.coarse_hist[0][bucket];
                uint32_t suffix = warp_level_exclusive_suffix_sum(count);
                if (suffix < group_rank && group_rank <= suffix + count) {
                    smem.pivot_bucket = bucket;
                    smem.rank_in_bucket = group_rank - suffix;
                }
            } else if constexpr (CAN_UNDERFILL) {
                uint32_t count = __reduce_add_sync(0xffffffffu, c0 + c1);
                if (lane_idx == 0) {
                    smem.pivot_bucket = 0xffffffffu;
                    smem.rank_in_bucket = rank - count;
                }
            }
        }
        __syncthreads();
    }

    static __device__ __forceinline__
    uint32_t find_pivot_coarse_fine(SharedMemoryPlan &smem, uint32_t (&packed_keys)[NUM_SHARED_KEY_SLOTS][NUM_THREADS],
                             uint32_t (&register_keys)[REGISTER_STORAGE], uint32_t rank,
                             uint32_t end_vocab_idx, uint32_t tid, uint32_t warp_idx, uint32_t lane_idx) {
        static_assert(USE_COARSE);
        if constexpr (FINE_GROUP_WARPS > 1 && MAX_TOPK == 512 && CAPACITY <= 4096) {
            constexpr uint32_t split = NUM_COARSE_BINS * 5 / 8;
            find_coarse_range<split, NUM_COARSE_BINS - split, true>(smem, rank, tid, warp_idx, lane_idx);
            if (smem.pivot_bucket == 0xffffffffu) {
                uint32_t remaining = smem.rank_in_bucket;
                find_coarse_range<0, split, false>(smem, remaining, tid, warp_idx, lane_idx);
            }
        } else {
            find_coarse_range<0, NUM_COARSE_BINS, false>(smem, rank, tid, warp_idx, lane_idx);
        }
        uint32_t high_bucket = smem.pivot_bucket;
        uint32_t high_rank = smem.rank_in_bucket;

        uint32_t fine_group = warp_idx / FINE_GROUP_WARPS;
        if (warp_idx % FINE_GROUP_WARPS == 0) {
            if constexpr (VECTOR_FINE_CLEAR) {
                constexpr uint32_t vectors_per_plane = NUM_FINE_BINS / 4u;
                for (uint32_t i = lane_idx; i < FINE_PLANES * vectors_per_plane; i += 32) {
                    auto *plane = smem.workspace.fine_hist[fine_group * FINE_PLANES + i / vectors_per_plane];
                    reinterpret_cast<uint4*>(plane)[i % vectors_per_plane] = make_uint4(0, 0, 0, 0);
                }
            } else {
                for (uint32_t i = lane_idx; i < FINE_PLANES * NUM_FINE_BINS; i += 32)
                    smem.workspace.fine_hist[fine_group * FINE_PLANES + i / NUM_FINE_BINS][i % NUM_FINE_BINS] = 0;
            }
        }
        __syncthreads();
        uint32_t compare_bucket = RAW_KEYS
                                      ? (high_bucket < NUM_COARSE_BINS / 2 ? (~high_bucket & (NUM_COARSE_BINS - 1))
                                                                           : (high_bucket ^ (NUM_COARSE_BINS / 2)))
                                      : high_bucket;
        uint32_t fine_flip = RAW_KEYS && high_bucket < NUM_COARSE_BINS / 2 ? (NUM_FINE_BINS - 1) : 0u;
        _Pragma("unroll")
        for (uint32_t p = 0; p < NUM_PACKED_VALUES; ++p) {
            uint32_t index = packed_element_index(p, tid);
            uint32_t packed_key =
                p < NUM_REGISTER_KEYS
                    ? register_keys[p]
                    : reinterpret_cast<volatile uint32_t *>(packed_keys[p - NUM_REGISTER_KEYS])[tid];
            _Pragma("unroll")
            for (uint32_t half = 0; half < 2; ++half) {
                if (PADDED_INPUT || FULL_ROW || index + half < end_vocab_idx) {
                    uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                    if ((key >> FINE_BITS) == compare_bucket)
                        atomicAdd(
                            smem.workspace.fine_hist[fine_group * FINE_PLANES + (lane_idx & (FINE_PLANES - 1u))] +
                                ((key & (NUM_FINE_BINS - 1)) ^ fine_flip),
                            1u);
                }
            }
        }
        __syncthreads();
        if constexpr (FINE_PLANES > 1) {
            static_assert(FINE_GROUP_WARPS == 1);
            for (uint32_t bin = lane_idx; bin < NUM_FINE_BINS; bin += 32) {
                uint32_t count = 0;
                _Pragma("unroll")
                for (uint32_t plane = 0; plane < FINE_PLANES; ++plane)
                    count += smem.workspace.fine_hist[warp_idx * FINE_PLANES + plane][bin];
                smem.workspace.fine_hist[warp_idx * FINE_PLANES][bin] = count;
            }
            __syncthreads();
        }
        if (warp_idx == 0) {
            uint32_t counts[NUM_FINE_BINS / 32], total = 0;
            _Pragma("unroll")
            for (uint32_t j = 0; j < NUM_FINE_BINS / 32; ++j) {
                uint32_t count = 0;
                _Pragma("unroll")
                for (uint32_t w = 0; w < FINE_GROUPS; ++w)
                    count += smem.workspace.fine_hist[w * FINE_PLANES][lane_idx * (NUM_FINE_BINS / 32) + j];
                counts[j] = count;
                total += count;
            }
            uint32_t suffix = warp_level_exclusive_suffix_sum(total);
            _Pragma("unroll")
            for (int j = NUM_FINE_BINS / 32 - 1; j >= 0; --j) {
                if (suffix < high_rank && high_rank <= suffix + counts[j]) {
                    smem.pivot_bucket = lane_idx * (NUM_FINE_BINS / 32) + j;
                    smem.rank_in_bucket = high_rank - suffix;
                }
                suffix += counts[j];
            }
        }
        __syncthreads();
        return (high_bucket << FINE_BITS) | smem.pivot_bucket;
    }

    static __device__ __forceinline__
    EqGtPrefix compute_equal_quota_and_prefix(SharedMemoryPlan &smem, uint32_t cnt_gt, uint32_t cnt_eq,
                                             uint32_t topk, uint32_t warp_idx, uint32_t lane_idx) {
        uint32_t cnt_packed = (cnt_gt << 16) | cnt_eq;
        uint32_t warp_total_packed = __reduce_add_sync(0xffffffffu, cnt_packed);
        if (lane_idx == 0)
            smem.warp_counts[warp_idx] = warp_total_packed;
        __syncthreads();
        uint32_t off_lane_packed = warp_level_exclusive_prefix_sum(cnt_packed);
        uint32_t stored_warp_packed = lane_idx < NUM_WARPS ? smem.warp_counts[lane_idx] : 0u;
        uint32_t off_warp_packed = __reduce_add_sync(0xffffffffu, lane_idx < warp_idx ? stored_warp_packed : 0u);
        uint32_t total_packed = __reduce_add_sync(0xffffffffu, stored_warp_packed);
        uint32_t total_eq_quota = topk - (total_packed >> 16);
        uint32_t off_packed = off_warp_packed + off_lane_packed;
        uint32_t gt_before = off_packed >> 16;
        uint32_t eq_before = off_packed & 0xffffu;
        return {gt_before + min(eq_before, total_eq_quota),
                total_eq_quota > eq_before ? total_eq_quota - eq_before : 0u};
    }

    template<typename Map = std::nullptr_t>
    static __device__ __forceinline__
    void topk_select_kernel_devfunc(const TopkSelectArgs &args, uint32_t row_id = 0xffffffffu, Map map = nullptr) {
        uint32_t tid = threadIdx.x;
        uint32_t warp_idx = tid / 32;
        uint32_t lane_idx = tid % 32;
        uint32_t batch_idx = row_id == 0xffffffffu ? blockIdx.x : row_id;
        constexpr bool paged = !std::is_same_v<Map, std::nullptr_t>;
        uint32_t end_vocab_idx = FULL_ROW ? CAPACITY : get_row_end<paged>(args, batch_idx);
        if constexpr (ALIGNED_WIDTH)
            end_vocab_idx = min(end_vocab_idx, args.vocab_size);
        const ValueT *input_values = reinterpret_cast<const ValueT*>(args.input) + (uint64_t)batch_idx * args.stride_input_batch;
        OutIdxT *result_indices = reinterpret_cast<OutIdxT*>(args.output_index) + (uint64_t)batch_idx * args.stride_output_index_batch;
        ValueT *result_values = Config::return_value
            ? reinterpret_cast<ValueT*>(args.output_value) + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
        int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;

        if (end_vocab_idx <= args.topk) {
            for (uint32_t i = tid; i < args.topk; i += NUM_THREADS) {
                result_indices[i] = i < end_vocab_idx ? output_position<OutIdxT>(i, output_idx_offset, map) : (OutIdxT)args.idx_oob_fill_value;
                if constexpr (Config::return_value)
                    result_values[i] = i < end_vocab_idx ? input_values[i] : (ValueT)args.value_oob_fill_value;
            }
            return;
        }

        extern __shared__ __align__(16) char short_wksp_buf[];
        SharedMemoryPlan &smem = *reinterpret_cast<SharedMemoryPlan*>(short_wksp_buf);
        __shared__ uint32_t packed_keys[NUM_SHARED_KEYS == 0 ? 1 : NUM_SHARED_KEYS][NUM_THREADS];
        uint32_t register_keys[REGISTER_STORAGE];
        if constexpr (USE_COARSE) {
            static_assert((COARSE_PLANES * NUM_COARSE_BINS) % NUM_THREADS == 0);
            _Pragma("unroll")
            for (uint32_t round = 0; round < COARSE_PLANES * NUM_COARSE_BINS / NUM_THREADS; ++round) {
                uint32_t i = round * NUM_THREADS + tid;
                smem.workspace.coarse_hist[i / NUM_COARSE_BINS][i % NUM_COARSE_BINS] = 0;
            }
            __syncthreads();
        } else {
            // Ordered by the __syncthreads_or(have_nan) barrier that follows the load loop.
            clear_histogram_no_sync(smem, tid);
        }
        bool have_nan = false;
        constexpr uint32_t NUM_MASK_WORDS = (NUM_PACKED_VALUES * 2 + 31) / 32;
        uint32_t valid_masks[NUM_MASK_WORDS] = {};
        _Pragma("unroll")
        for (uint32_t vector_round = 0; vector_round < NUM_PACKED_VALUES / WORDS_PER_VECTOR; ++vector_round) {
            uint32_t base = (vector_round * NUM_THREADS + tid) * (2 * WORDS_PER_VECTOR);
            uint32_t words[WORDS_PER_VECTOR];
            if constexpr (WORDS_PER_VECTOR == 2) {
                uint2 raw = make_uint2(0xff80ff80u, 0xff80ff80u);
                if (base < end_vocab_idx && base + 4 <= args.vocab_size)
                    raw = __ldg(reinterpret_cast<const uint2*>(input_values + base));
                words[0] = raw.x;
                words[1] = raw.y;
            } else {
                uint4 raw = make_uint4(0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u);
                if (FULL_ROW || (base < end_vocab_idx && (ALIGNED_WIDTH || base + 8 <= args.vocab_size)))
                    raw = __ldg(reinterpret_cast<const uint4*>(input_values + base));
                words[0] = raw.x;
                words[1] = raw.y;
                words[2] = raw.z;
                words[3] = raw.w;
            }
            if constexpr (!FULL_ROW && !ALIGNED_WIDTH) {
                if (base < end_vocab_idx && base + 2 * WORDS_PER_VECTOR > args.vocab_size) {
                    _Pragma("unroll")
                    for (uint32_t word = 0; word < WORDS_PER_VECTOR; ++word) {
                        uint32_t index = base + word * 2;
                        uint32_t lo = index < end_vocab_idx
                            ? __ldg(reinterpret_cast<const uint16_t*>(input_values) + index) : 0xff80u;
                        uint32_t hi = index + 1 < end_vocab_idx
                            ? __ldg(reinterpret_cast<const uint16_t*>(input_values) + index + 1) : 0xff80u;
                        words[word] = lo | (hi << 16);
                    }
                }
            }
            uint32_t count = 0;
            if constexpr (PADDED_INPUT) {
                count = base < end_vocab_idx ? min(8u, end_vocab_idx - base) : 0u;
                valid_masks[vector_round / 4] |= ((1u << count) - 1u) << (8 * (vector_round % 4));
                if (count != 0 && count < 8) {
                    _Pragma("unroll")
                    for (uint32_t word = 0; word < WORDS_PER_VECTOR; ++word) {
                        if (count <= word * 2)
                            words[word] = 0xff80ff80u;
                        else if (count == word * 2 + 1)
                            words[word] = (words[word] & 0xffffu) | 0xff800000u;
                    }
                }
            }
            _Pragma("unroll")
            for (uint32_t word = 0; word < WORDS_PER_VECTOR; ++word) {
                uint32_t index = base + word * 2;
                uint32_t lo = words[word] & 0xffffu;
                uint32_t hi = words[word] >> 16;
                if constexpr (FULL_ROW || PADDED_INPUT) {
                    // SWAR: per 16-bit lane, NaN iff magnitude > 0x7F80, i.e. lane + 0x7F sets bit 15.
                    uint32_t magnitude = words[word] & 0x7fff7fffu;
                    have_nan |= ((magnitude + 0x007f007fu) & 0x80008000u) != 0u;
                } else {
                    have_nan |= index < end_vocab_idx && (lo & 0x7fffu) > 0x7f80u;
                    have_nan |= index + 1 < end_vocab_idx && (hi & 0x7fffu) > 0x7f80u;
                }
                uint32_t raw_pair = words[word];
                uint32_t lane_signs = (raw_pair >> 15) & 0x00010001u;
                uint32_t keys_pair = raw_pair ^ (0x80008000u | lane_signs * 0xffffu);
                if constexpr (!RAW_KEYS)
                    keys_pair += (raw_pair & ~((raw_pair | 0x80008000u) - 0x00010001u) & 0x80008000u) >> 15;
                uint32_t key_lo = keys_pair & 0xffffu;
                uint32_t key_hi = keys_pair >> 16;
                if constexpr (USE_COARSE) {
                    uint32_t lo_bucket = key_lo >> FINE_BITS;
                    uint32_t hi_bucket = key_hi >> FINE_BITS;
                    auto *histogram = smem.workspace.coarse_hist[warp_idx / COARSE_WARPS];
                    bool hi_valid = FULL_ROW || (PADDED_INPUT ? count != 0 : index + 1 < end_vocab_idx);
                    bool merge_pair = MERGE_COARSE_PAIRS && hi_valid && lo_bucket == hi_bucket;
                    if (FULL_ROW || (PADDED_INPUT ? count != 0 : index < end_vocab_idx))
                        atomicAdd(histogram + lo_bucket, 1u + uint32_t(merge_pair));
                    if (hi_valid && !merge_pair)
                        atomicAdd(histogram + hi_bucket, 1u);
                }
                uint32_t p = vector_round * WORDS_PER_VECTOR + word;
                if (p < NUM_REGISTER_KEYS)
                    register_keys[p] = RAW_KEYS ? raw_pair : key_lo | (key_hi << 16);
                else
                    packed_keys[p - NUM_REGISTER_KEYS][tid] = RAW_KEYS ? raw_pair : key_lo | (key_hi << 16);
            }
        }
        if (__syncthreads_or(have_nan)) {
            BF16Base::take_action_when_have_nan(args, batch_idx, map);
            return;
        }

        uint32_t pivot;
        if constexpr (USE_COARSE) {
            pivot = find_pivot_coarse_fine(smem, packed_keys, register_keys, args.topk, end_vocab_idx, tid, warp_idx, lane_idx);
        } else {
            _Pragma("unroll")
            for (uint32_t p = 0; p < NUM_PACKED_VALUES; ++p) {
                uint32_t index = packed_element_index(p, tid);
                uint32_t packed_key = p < NUM_REGISTER_KEYS ? register_keys[p]
                    : read_packed_key(packed_keys, p - NUM_REGISTER_KEYS, tid);
                _Pragma("unroll")
                for (uint32_t half = 0; half < 2; ++half) {
                    if (index + half < end_vocab_idx) {
                        uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                        atomicAdd(smem.workspace.histogram[warp_idx] + (key >> 8), 1u);
                    }
                }
            }
            if constexpr (FAST_PIVOT) {
                find_pivot_and_clear(smem, args.topk, tid, lane_idx);
            } else {
                __syncthreads();
                merge_and_find_pivot<true>(smem, args.topk, tid, lane_idx);
            }
            uint32_t high_bucket = smem.pivot_bucket;
            uint32_t high_rank = smem.rank_in_bucket;

            _Pragma("unroll")
            for (uint32_t p = 0; p < NUM_PACKED_VALUES; ++p) {
                uint32_t index = packed_element_index(p, tid);
                uint32_t packed_key = p < NUM_REGISTER_KEYS ? register_keys[p]
                    : read_packed_key(packed_keys, p - NUM_REGISTER_KEYS, tid);
                _Pragma("unroll")
                for (uint32_t half = 0; half < 2; ++half) {
                    if (index + half < end_vocab_idx) {
                        uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                        if ((key >> 8) == high_bucket)
                            atomicAdd(smem.workspace.histogram[warp_idx] + (key & 0xffu), 1u);
                    }
                }
            }
            if constexpr (FAST_PIVOT) {
                find_pivot_and_clear(smem, high_rank, tid, lane_idx);
            } else {
                __syncthreads();
                merge_and_find_pivot(smem, high_rank, tid, lane_idx);
            }
            pivot = (high_bucket << 8) | smem.pivot_bucket;
        }

        if constexpr (USE_COARSE) {
            uint32_t gt_masks[NUM_MASK_WORDS] = {};
            uint32_t eq_masks[NUM_MASK_WORDS] = {};
            uint32_t raw_pivot = pivot < 0x8000u ? (~pivot & 65535u) : (pivot ^ 0x8000u);
            uint32_t pivot_x2 = raw_pivot | (raw_pivot << 16);
            _Pragma("unroll")
            for (uint32_t p = 0; p < NUM_PACKED_VALUES; ++p) {
                uint32_t index = packed_element_index(p, tid);
                uint32_t packed_key = p < NUM_REGISTER_KEYS ? register_keys[p]
                    : reinterpret_cast<volatile uint32_t*>(packed_keys[p - NUM_REGISTER_KEYS])[tid];
                if constexpr (RAW_KEYS) {
                    uint32_t lo_bit = 1u << ((2 * p) % 32);
                    uint32_t hi_bit = 1u << ((2 * p + 1) % 32);
                    uint32_t greater, equal;
                    asm volatile(
                        "{ .reg .pred p0, p1; .reg .b32 lo, hi;\n"
                        "ppu.setp.gtu.bf16x2 p0|p1, %2, %3;\n"
                        "ppu.selp.b32 lo, %4, 0, p0; ppu.selp.b32 hi, %5, 0, p1; ppu.or.b32 %0, lo, hi;\n"
                        "ppu.setp.eq.bf16x2 p0|p1, %2, %3;\n"
                        "ppu.selp.b32 lo, %4, 0, p0; ppu.selp.b32 hi, %5, 0, p1; ppu.or.b32 %1, lo, hi; }\n"
                        : "=&r"(greater), "=&r"(equal)
                        : "r"(packed_key), "r"(pivot_x2), "r"(lo_bit), "r"(hi_bit));
                    if constexpr (!PADDED_INPUT) {
                        uint32_t valid = (index < end_vocab_idx ? lo_bit : 0u) | (index + 1 < end_vocab_idx ? hi_bit : 0u);
                        greater &= valid;
                        equal &= valid;
                    }
                    gt_masks[2 * p / 32] |= greater;
                    eq_masks[2 * p / 32] |= equal;
                } else {
                    _Pragma("unroll")
                    for (uint32_t half = 0; half < 2; ++half) {
                        if (FULL_ROW || index + half < end_vocab_idx) {
                            uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                            uint32_t bit = 2 * p + half;
                            uint32_t mask_word = bit / 32;
                            uint32_t mask_bit = 1u << (bit % 32);
                            if (key > pivot)
                                gt_masks[mask_word] |= mask_bit;
                            if (key == pivot)
                                eq_masks[mask_word] |= mask_bit;
                        }
                    }
                }
            }
            uint32_t cnt_gt = 0;
            uint32_t cnt_eq = 0;
            _Pragma("unroll")
            for (uint32_t word = 0; word < NUM_MASK_WORDS; ++word) {
                if constexpr (PADDED_INPUT) {
                    gt_masks[word] &= valid_masks[word];
                    eq_masks[word] &= valid_masks[word];
                }
                cnt_gt += __popc(gt_masks[word]);
                cnt_eq += __popc(eq_masks[word]);
            }
            EqGtPrefix selection = compute_equal_quota_and_prefix(smem, cnt_gt, cnt_eq, args.topk, warp_idx, lane_idx);
            uint32_t selected_pos = selection.start_pos;
            uint32_t eq_quota = selection.eq_quota;
            _Pragma("unroll")
            for (uint32_t word = 0; word < NUM_MASK_WORDS; ++word) {
                uint32_t eq_mask = eq_masks[word];
                uint32_t eq_count = __popc(eq_mask);
                if (eq_count > eq_quota) {
                    uint32_t retained_eq = 0;
                    for (uint32_t i = 0; i < eq_quota; ++i) {
                        retained_eq |= eq_mask & (0u - eq_mask);
                        eq_mask &= eq_mask - 1u;
                    }
                    eq_mask = retained_eq;
                    eq_count = eq_quota;
                }
                eq_quota -= eq_count;
                uint32_t selected_mask = gt_masks[word] | eq_mask;
                while (selected_mask != 0) {
                    uint32_t logical_element = word * 32 + __ffs(selected_mask) - 1;
                    uint32_t index = packed_element_index(logical_element / 2, tid) + logical_element % 2;
                    if constexpr (DIRECT_OUTPUT)
                        result_indices[selected_pos++] = output_position<OutIdxT>(index, output_idx_offset, map);
                    else
                        smem.workspace.selected_indices[selected_pos++] = index;
                    selected_mask &= selected_mask - 1u;
                }
            }
        } else {
            uint32_t cnt_gt = 0;
            uint32_t cnt_eq = 0;
            _Pragma("unroll")
            for (uint32_t p = 0; p < NUM_PACKED_VALUES; ++p) {
                uint32_t index = packed_element_index(p, tid);
                uint32_t packed_key = p < NUM_REGISTER_KEYS ? register_keys[p]
                    : read_packed_key(packed_keys, p - NUM_REGISTER_KEYS, tid);
                _Pragma("unroll")
                for (uint32_t half = 0; half < 2; ++half) {
                    if (index + half < end_vocab_idx) {
                        uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                        cnt_gt += key > pivot;
                        cnt_eq += key == pivot;
                    }
                }
            }
            EqGtPrefix selection = compute_equal_quota_and_prefix(smem, cnt_gt, cnt_eq, args.topk, warp_idx, lane_idx);
            uint32_t selected_pos = selection.start_pos;
            uint32_t eq_quota = selection.eq_quota;
            _Pragma("unroll")
            for (uint32_t p = 0; p < NUM_PACKED_VALUES; ++p) {
                uint32_t index = packed_element_index(p, tid);
                uint32_t packed_key = p < NUM_REGISTER_KEYS ? register_keys[p]
                    : read_packed_key(packed_keys, p - NUM_REGISTER_KEYS, tid);
                _Pragma("unroll")
                for (uint32_t half = 0; half < 2; ++half) {
                    if (index + half < end_vocab_idx) {
                        uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                        bool take_equal = key == pivot && eq_quota != 0;
                        if (key > pivot || take_equal)
                            smem.workspace.selected_indices[selected_pos++] = index + half;
                        eq_quota -= (uint32_t)take_equal;
                    }
                }
            }
        }
        if constexpr (DIRECT_OUTPUT) {
            static_assert(USE_COARSE && !Config::sorted_index && !Config::return_value);
            return;
        }
        __syncthreads();

        if constexpr (Config::sorted_index) {
            uint32_t keys[NUM_SORT_KEYS];
            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_SORT_KEYS; ++i) {
                uint32_t pos = tid * NUM_SORT_KEYS + i;
                keys[i] = pos < args.topk ? smem.workspace.selected_indices[pos] : 16384u;
            }
            __syncthreads();
            BlockRadixSortT(smem.workspace.radix_sort).Sort(keys, 0, 15);
            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_SORT_KEYS; ++i) {
                uint32_t pos = tid * NUM_SORT_KEYS + i;
                if (pos < args.topk) {
                    result_indices[pos] = output_position<OutIdxT>(keys[i], output_idx_offset, map);
                    if constexpr (Config::return_value)
                        result_values[pos] = input_values[keys[i]];
                }
            }
        } else {
            for (uint32_t pos = tid; pos < args.topk; pos += NUM_THREADS) {
                uint32_t index = smem.workspace.selected_indices[pos];
                result_indices[pos] = output_position<OutIdxT>(index, output_idx_offset, map);
                if constexpr (Config::return_value)
                    result_values[pos] = input_values[index];
            }
        }
    }
};

template<typename Kernel>
__launch_bounds__(Kernel::NUM_THREADS)
__global__ void topk_short_kernel(__grid_constant__ const TopkSelectArgs args) {
    Kernel::topk_select_kernel_devfunc(args);
}

template<typename Kernel, uint32_t Residency>
__launch_bounds__(Kernel::NUM_THREADS, Residency)
__global__ void topk_short_resident_kernel(__grid_constant__ const TopkSelectArgs args) {
    Kernel::topk_select_kernel_devfunc(args);
}

template<typename Config, uint32_t THREADS>
using RaggedTiny = TopkSelectKernelBF16Short<Config, 1024, THREADS>;

template<typename Config, uint32_t THREADS>
using RaggedMedium = TopkSelectKernelBF16Short<Config, 4096, THREADS, false, false, 16, 9, true>;

template<typename Config, uint32_t THREADS>
using RaggedLarge = TopkSelectKernelBF16Short<Config, 8192, THREADS, false, false, 16, 10, false, true, true, true>;

template<typename Config, uint32_t THREADS, uint32_t CAPACITY, bool ALIGNED = false>
using FittedRagged = TopkSelectKernelBF16Short<Config, CAPACITY, THREADS, false, false,
    CAPACITY / (2 * THREADS), CAPACITY == 2048 ? 9 : 10, true, true, true, true, true, ALIGNED>;

template<typename Config, uint32_t THREADS, bool FIT = false, bool ALIGNED = false>
__launch_bounds__(THREADS, FIT ? 8 : 4)
__global__ void topk_ragged_short_kernel(__grid_constant__ const TopkSelectArgs args) {
    using Medium = std::conditional_t<FIT, FittedRagged<Config, THREADS, 4096, ALIGNED>, RaggedMedium<Config, THREADS>>;
    using Large = std::conditional_t<FIT, FittedRagged<Config, THREADS, 8192, ALIGNED>, RaggedLarge<Config, THREADS>>;
    uint32_t end = __ldg(args.end_ptr + blockIdx.x);
    if (end <= 1024) {
        RaggedTiny<Config, THREADS>::topk_select_kernel_devfunc(args);
        return;
    }
    if constexpr (FIT) {
        if (end <= 2048) {
            FittedRagged<Config, THREADS, 2048, ALIGNED>::topk_select_kernel_devfunc(args);
            return;
        }
    }
    if (end <= 4096)
        Medium::topk_select_kernel_devfunc(args);
    else
        Large::topk_select_kernel_devfunc(args);
}

template<typename Config, uint32_t THREADS, bool FIT = false>
void run_topk_ragged_short(const TopkSelectArgs &args) {
    using Medium = std::conditional_t<FIT, FittedRagged<Config, THREADS, 4096>, RaggedMedium<Config, THREADS>>;
    using Large = std::conditional_t<FIT, FittedRagged<Config, THREADS, 8192>, RaggedLarge<Config, THREADS>>;
    constexpr size_t tiny = sizeof(typename RaggedTiny<Config, THREADS>::SharedMemoryPlan);
    constexpr size_t medium = sizeof(typename Medium::SharedMemoryPlan);
    constexpr size_t large = sizeof(typename Large::SharedMemoryPlan);
    constexpr size_t smaller = tiny > medium ? tiny : medium;
    constexpr size_t smem = smaller > large ? smaller : large;
    auto kernel = topk_ragged_short_kernel<Config, THREADS, FIT>;
    if constexpr (FIT) {
        static_assert(sizeof(typename FittedRagged<Config, THREADS, 2048>::SharedMemoryPlan) <= smem);
        static_assert(sizeof(typename FittedRagged<Config, THREADS, 2048, true>::SharedMemoryPlan) <= smem);
        static_assert(sizeof(typename FittedRagged<Config, THREADS, 4096, true>::SharedMemoryPlan) <= smem);
        static_assert(sizeof(typename FittedRagged<Config, THREADS, 8192, true>::SharedMemoryPlan) <= smem);
        if (args.vocab_size % 8 == 0)
            kernel = topk_ragged_short_kernel<Config, THREADS, true, true>;
    }
    ku::launch_kernel(ku::KernelLaunchConfig{dim3(args.batch_size), dim3(THREADS), smem, args.stream}, kernel, args);
}

template<typename Config, uint32_t THREADS, uint32_t CAPACITY, bool FULL_ROW, uint32_t REGISTER_PAIRS = 0, uint32_t RADIX_BITS = 11, bool FORCE_COARSE = false, bool MERGE_COARSE_PAIRS = false,
         bool SINGLE_FINE_PLANE = false, bool DIRECT_OUTPUT = false, bool PADDED_INPUT = false, uint32_t RESIDENCY = 0>
void run_topk_short_select_kernel_impl(const TopkSelectArgs &args) {
    using Kernel = TopkSelectKernelBF16Short<Config, CAPACITY, THREADS, FULL_ROW, (THREADS < 256), REGISTER_PAIRS, RADIX_BITS, FORCE_COARSE,
        MERGE_COARSE_PAIRS, SINGLE_FINE_PLANE, DIRECT_OUTPUT, PADDED_INPUT>;
    auto kernel = topk_short_kernel<Kernel>;
    if constexpr (RESIDENCY > 0)
        kernel = topk_short_resident_kernel<Kernel, RESIDENCY>;
    if constexpr (PADDED_INPUT) {
        if (args.vocab_size % 8 == 0) {
            using Aligned = TopkSelectKernelBF16Short<Config, CAPACITY, THREADS, FULL_ROW, (THREADS < 256),
                REGISTER_PAIRS, RADIX_BITS, FORCE_COARSE, MERGE_COARSE_PAIRS, SINGLE_FINE_PLANE,
                DIRECT_OUTPUT, PADDED_INPUT, true>;
            static_assert(sizeof(typename Aligned::SharedMemoryPlan) == sizeof(typename Kernel::SharedMemoryPlan));
            if constexpr (RESIDENCY > 0)
                kernel = topk_short_resident_kernel<Aligned, RESIDENCY>;
            else
                kernel = topk_short_kernel<Aligned>;
        }
    }
    constexpr size_t smem_size = sizeof(typename Kernel::SharedMemoryPlan);
    KU_ASSERT(smem_size <= args.shared_memory_size_per_sm);
    ku::launch_kernel(ku::KernelLaunchConfig {
        dim3(args.batch_size),
        dim3(Kernel::NUM_THREADS),
        smem_size,
        args.stream
    }, kernel, args);
}

template<typename Config>
void run_topk_narrow_short(const TopkSelectArgs &args) {
    constexpr uint32_t NARROW_RADIX_BITS = Config::max_topk == 2048 ? 10 : 11;
    if (args.vocab_size <= 10240)
        run_topk_short_select_kernel_impl<Config, 256, 10240, false, 20, NARROW_RADIX_BITS>(args);
    else if (args.vocab_size <= 12288)
        run_topk_short_select_kernel_impl<Config, 256, 12288, false, 24, NARROW_RADIX_BITS>(args);
    else if (args.vocab_size <= 14336) {
        constexpr bool direct = Config::max_topk == 2048 && !Config::return_value && !Config::sorted_index;
        run_topk_short_select_kernel_impl<Config, 256, 14336, false, 28, 11, false, false, false, direct>(args);
    }
    else
        run_topk_short_select_kernel_impl<Config, 256, 16384, false, 32>(args);
}

template<typename Config, uint32_t CAPACITY, bool FULL_ROW = false>
void run_topk_short_select_kernel(const TopkSelectArgs &args, bool single_wave) {
    if constexpr (CAPACITY >= 8192) {
        if (single_wave) {
            run_topk_short_select_kernel_impl<Config, 1024, CAPACITY, FULL_ROW>(args);
        } else {
            run_topk_short_select_kernel_impl<Config, 256, CAPACITY, FULL_ROW>(args);
        }
    } else {
        if (args.batch_size > topk_arch::Bf16ArchPolicy::short_large_batch_limit(args.num_sms)) {
            constexpr uint32_t THREADS = CAPACITY == 1024 ? 64 : 128;
            run_topk_short_select_kernel_impl<Config, THREADS, CAPACITY, FULL_ROW>(args);
        } else if (args.batch_size > (CAPACITY == 1024 ? 32 : topk_arch::Bf16ArchPolicy::short_seven_wave_limit(args.num_sms))) {
            constexpr uint32_t THREADS = CAPACITY == 1024 ? 128 : 64;
            run_topk_short_select_kernel_impl<Config, THREADS, CAPACITY, FULL_ROW>(args);
        } else {
            run_topk_short_select_kernel_impl<Config, 256, CAPACITY, FULL_ROW>(args);
        }
    }
}

}   // topk_select_bf16_normal
