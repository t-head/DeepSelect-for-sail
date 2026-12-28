#pragma once

#include "ppu_kernels/compat_cg.cuh"

#include "ppu_kernels/arch_traits.cuh"
#include "topk_short.cuh"

namespace topk_select_bf16_normal {

template<typename Config, uint32_t THREADS = 256, uint32_t SAMPLE = 4096, uint32_t PIPELINE_DEPTH = 6,
         uint32_t CANDIDATE_LIMIT = 0, uint32_t RESIDENT_BLOCKS = 0, uint32_t OVERFETCH = 0,
         bool COMPLETE_TIES = true, bool ADAPTIVE_RETRY = (Config::max_topk == 512 && COMPLETE_TIES),
         bool CACHE_CANDIDATE_VALUES = false, uint32_t OVERFETCH_DENOM = 1,
         uint32_t REUSE_PIVOT_MARGIN = 0, uint32_t WINDOW_BINS = 128, bool STRATIFIED_FIRST = false,
         bool TUNE_RAGGED = false, uint32_t SHORT_ROW_LIMIT = 0, bool ADAPT_MARGIN = false, bool GROUP_SAMPLE = false, uint32_t GROUP_SPREAD_RANK = 29, uint32_t FIT_SPREAD_SAMPLES = 0>
class TopkSelectKernelBF16SampledLong {
    using BF16Base = topk_select_common::TopkSelectKernelBF16Base<Config>;
    using Small = TopkSelectKernelBF16Short<Config, 4096, THREADS>;
public:
    using ValueT = typename Config::ValueT;
    using OutIdxT = typename Config::OutIdxT;
    using BlockRadixSortT = typename Small::BlockRadixSortT;
    static constexpr bool PACKED = REUSE_PIVOT_MARGIN != 0 && !TUNE_RAGGED;
    static constexpr bool DIRECT_WINDOW = REUSE_PIVOT_MARGIN != 0 && !Config::sorted_index && !Config::return_value;
    static constexpr uint32_t NUM_THREADS = THREADS;
    static constexpr uint32_t NUM_WARPS = THREADS / 32;
    static constexpr uint32_t MAX_TOPK = Config::max_topk;
    static constexpr uint32_t SAMPLE_SIZE = SAMPLE;
    static constexpr uint32_t SAMPLE_TILES = SAMPLE_SIZE / 256;
    static constexpr bool ENABLE_TIE_COMPLETION = COMPLETE_TIES;
    static constexpr uint32_t PPU10_PERSISTENT_BLOCKS =
        THREADS == 128 || (RESIDENT_BLOCKS == 8 && !TUNE_RAGGED) ? 4 : 2;
    static constexpr uint32_t TARGET_OCCUPANCY = RESIDENT_BLOCKS ? RESIDENT_BLOCKS : (THREADS >= 512 ? 1 : 4);
    static constexpr uint32_t CANDIDATE_CAPACITY = CANDIDATE_LIMIT ? CANDIDATE_LIMIT
        : (MAX_TOPK == 2048 ? 6144 : PPU_TOPK_CANDIDATE_CAPACITY);
    static_assert(CANDIDATE_CAPACITY >= MAX_TOPK && CANDIDATE_CAPACITY >= SAMPLE / 2);
    static constexpr uint32_t CACHE_MAX = MAX_TOPK == 2048 ? 4096 : 4 * MAX_TOPK;
    static constexpr uint32_t REGISTER_CACHE_SIZE = REUSE_PIVOT_MARGIN && CANDIDATE_CAPACITY < CACHE_MAX
        ? CANDIDATE_CAPACITY : CACHE_MAX;
    static constexpr uint32_t NUM_SORT_KEYS = (MAX_TOPK + NUM_THREADS - 1) / NUM_THREADS;
    static constexpr uint32_t VALUES_PER_THREAD = 8;
    static constexpr uint32_t VALUES_PER_ROUND = NUM_THREADS * VALUES_PER_THREAD;
    static_assert(WINDOW_BINS >= 32 && WINDOW_BINS <= 128 && WINDOW_BINS % 32 == 0);
    static_assert(THREADS == 128 || THREADS == 256 || THREADS == 512 || THREADS == 1024);
    static_assert(SAMPLE_TILES * 256 == SAMPLE_SIZE && (SAMPLE_SIZE == 1024 || SAMPLE_SIZE == 2048 || SAMPLE_SIZE == 4096));
    static_assert(MAX_TOPK > 0 && MAX_TOPK <= 2048 && (MAX_TOPK % NUM_THREADS == 0 || MAX_TOPK < NUM_THREADS));

    struct alignas(16) SharedMemoryPlan {
        typename Small::SharedMemoryPlan small;
        uint32_t candidate_indices[CANDIDATE_CAPACITY];
        uint32_t candidate_count;
        uint32_t output_count;
        uint32_t eq_seen;
    };

    struct alignas(16) SplitSharedMemoryPlan {
        SharedMemoryPlan base;
        uint16_t candidate_raw[PACKED ? 1 : CANDIDATE_CAPACITY];
    };

    static __device__ __forceinline__
    uint32_t candidate_index(const SharedMemoryPlan& smem, uint32_t pos) {
        uint32_t entry = smem.candidate_indices[pos];
        return PACKED ? entry & 0xffffu : entry;
    }

    static __device__ __forceinline__
    uint32_t candidate_key(const SharedMemoryPlan& smem, const uint16_t *raw, uint32_t pos) {
        if constexpr (PACKED)
            return smem.candidate_indices[pos] >> 16;
        else
            return raw[pos];
    }

    static __device__ __forceinline__
    uint4 load_values(const ValueT *input_values, uint32_t base, uint32_t end_vocab_idx, uint32_t vocab_size) {
        if (base < end_vocab_idx && base + VALUES_PER_THREAD <= vocab_size)
            return __ldg(reinterpret_cast<const uint4*>(input_values + base));
        uint32_t words[4];
        _Pragma("unroll")
        for (uint32_t word = 0; word < 4; ++word) {
            uint32_t index = base + word * 2;
            uint32_t lo = index < end_vocab_idx && index < vocab_size
                ? __ldg(reinterpret_cast<const uint16_t*>(input_values) + index) : 0xff80u;
            uint32_t hi = index + 1 < end_vocab_idx && index + 1 < vocab_size
                ? __ldg(reinterpret_cast<const uint16_t*>(input_values) + index + 1) : 0xff80u;
            words[word] = lo | (hi << 16);
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }

    static __device__ __forceinline__
    uint32_t group_max_threshold(const ValueT* input, uint32_t end, SharedMemoryPlan& smem) {
        static_assert(NUM_THREADS == 512 && MAX_TOPK == 512);
        static_assert(MAX_VOCAB_SIZE <= (1u << 23));
        uint32_t tid = threadIdx.x;
        uint32_t lane = tid % 32;
        constexpr uint32_t GROUP_SIZE = 16;
        constexpr uint32_t GROUPS = 32;
        uint32_t slot = tid % GROUP_SIZE;
        uint32_t group = tid / GROUP_SIZE;
        uint32_t tiles_per_group = min(GROUP_SIZE, max(1u, end / (16u * MAX_TOPK)));
        uint32_t key = 0;
        if (slot < tiles_per_group) {
            uint32_t tile = slot * GROUPS + group;
            uint32_t numerator = tile * (end - 8u);
            uint32_t divisor = (tiles_per_group * GROUPS - 1u) * 8u;
            uint32_t vector_index = __float2uint_rz(__uint2float_rn(numerator) * __frcp_rn(float(divisor)));
            uint32_t pos = min(vector_index * 8u, (end - 8u) & ~7u);
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(input + pos));
            uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            _Pragma("unroll")
            for (uint32_t word : words) {
                key = max(key, Small::ordered_key(word & 0xffffu));
                key = max(key, Small::ordered_key(word >> 16));
            }
        }
        _Pragma("unroll")
        for (uint32_t step = GROUP_SIZE / 2; step != 0; step /= 2)
            key = max(key, __shfl_xor_sync(0xffffffffu, key, step));
        if (slot == 0) smem.small.merged[group] = key;
        __syncthreads();
        if (tid < 32) {
            uint32_t key = smem.small.merged[lane];
            _Pragma("unroll")
            for (uint32_t n = 2; n <= 32; n *= 2) {
                _Pragma("unroll")
                for (uint32_t d = n / 2; d > 0; d /= 2) {
                    uint32_t other = __shfl_xor_sync(0xffffffffu, key, d);
                    bool low = ((lane & n) == 0) == ((lane & d) == 0);
                    key = low ? min(key, other) : max(key, other);
                }
            }
            uint32_t lower = __shfl_sync(0xffffffffu, key, 9);
            uint32_t upper = __shfl_sync(0xffffffffu, key, GROUP_SPREAD_RANK);
            if (lane == 0)
                smem.small.pivot_bucket = upper - lower > 160u ? 0x10000u : lower;
        }
        __syncthreads();
        return smem.small.pivot_bucket;
    }

    static __device__ __forceinline__
    uint32_t sample_threshold(const ValueT *input_values, uint32_t end_vocab_idx, uint32_t rank,
                              SharedMemoryPlan &smem, bool stratified = false) {
        uint32_t tid = threadIdx.x;
        uint32_t warp_idx = tid / 32;
        uint32_t lane_idx = tid % 32;
        if constexpr (REUSE_PIVOT_MARGIN != 0) {
            if (!stratified) {
                if (warp_idx == 0) {
                    uint32_t pos = (lane_idx * end_vocab_idx + end_vocab_idx / 2) / 32;
                    uint32_t raw = __ldg(reinterpret_cast<const uint16_t*>(input_values) + pos);
                    uint32_t key = Small::ordered_key(raw);
                    _Pragma("unroll")
                    for (uint32_t size = 2; size <= 32; size *= 2) {
                        _Pragma("unroll")
                        for (uint32_t step = size / 2; step != 0; step /= 2) {
                            uint32_t other = __shfl_xor_sync(0xffffffffu, key, step);
                            bool low = ((lane_idx & size) == 0) == ((lane_idx & step) == 0);
                            key = low ? min(key, other) : max(key, other);
                        }
                    }
                    uint32_t sample_rank = min(31u, (rank * 32 + SAMPLE_SIZE - 1) / SAMPLE_SIZE);
                    uint32_t pivot = __shfl_sync(0xffffffffu, key, 31u-sample_rank);
                    if (lane_idx == 0) smem.small.pivot_bucket = pivot;
                }
                __syncthreads();
                return smem.small.pivot_bucket;
            }
        }
        bool have_nan = false;
        _Pragma("unroll")
        for (uint32_t tile = warp_idx; tile < SAMPLE_TILES; tile += NUM_WARPS) {
            uint32_t start = (tile * (end_vocab_idx - 256) / (SAMPLE_TILES - 1)) & ~7u;
            uint32_t base = start + lane_idx * 8;
            if (stratified) {
                // Spread recovery samples across the valid prefix to avoid contiguous-tile bias.
                uint32_t group = tile * 32 + lane_idx;
                base = min((group * end_vocab_idx / (SAMPLE_SIZE / 8)) & ~7u,
                           (end_vocab_idx - 8u) & ~7u);
            }
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(input_values + base));
            uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            _Pragma("unroll")
            for (uint32_t word = 0; word < 4; ++word) {
                uint32_t lo = words[word] & 0xffffu;
                uint32_t hi = words[word] >> 16;
                have_nan |= (lo & 0x7fffu) > 0x7f80u || (hi & 0x7fffu) > 0x7f80u;
                uint32_t packed_key = Small::ordered_key(lo) | (Small::ordered_key(hi) << 16);
                smem.candidate_indices[((tile / NUM_WARPS) * 4 + word) * (min(NUM_WARPS, SAMPLE_TILES) * 32) + tid] = packed_key;
            }
        }

        Small::clear_histogram(smem.small, tid);
        _Pragma("unroll")
        for (uint32_t p = 0; p < SAMPLE_SIZE / (NUM_THREADS * 2); ++p) {
            uint32_t packed_key = reinterpret_cast<volatile uint32_t*>(smem.candidate_indices)[p * NUM_THREADS + tid];
            Small::count_bucket(smem.small, (packed_key >> 8) & 0xffu, warp_idx, lane_idx);
            Small::count_bucket(smem.small, packed_key >> 24, warp_idx, lane_idx);
        }
        if (__syncthreads_or(have_nan))
            return 0x10000u;
        Small::template merge_and_find_pivot<true>(smem.small, rank, tid, lane_idx);
        uint32_t high_bucket = smem.small.pivot_bucket;
        uint32_t high_rank = smem.small.rank_in_bucket;

        _Pragma("unroll")
        for (uint32_t p = 0; p < SAMPLE_SIZE / (NUM_THREADS * 2); ++p) {
            uint32_t packed_key = reinterpret_cast<volatile uint32_t*>(smem.candidate_indices)[p * NUM_THREADS + tid];
            _Pragma("unroll")
            for (uint32_t half = 0; half < 2; ++half) {
                uint32_t key = (packed_key >> (half * 16)) & 0xffffu;
                if ((key >> 8) == high_bucket)
                    atomicAdd(smem.small.workspace.histogram[warp_idx] + (key & 0xffu), 1u);
            }
        }
        __syncthreads();
        Small::merge_and_find_pivot(smem.small, high_rank, tid, lane_idx);
        return (high_bucket << 8) | smem.small.pivot_bucket;
    }

    static __device__ __forceinline__
    uint32_t reserve_warp(uint32_t *counter, uint32_t count, uint32_t lane_idx) {
        uint32_t prefix = warp_level_exclusive_prefix_sum(count);
        uint32_t total = __reduce_add_sync(0xffffffffu, count);
        uint32_t start = 0;
        if (lane_idx == 0)
            start = atomicAdd(counter, total);
        return __shfl_sync(0xffffffffu, start, 0) + prefix;
    }

    template<uint32_t DEPTH = PIPELINE_DEPTH>
    static __device__ __forceinline__
    void collect_candidates(const ValueT *input_values, uint32_t end_vocab_idx, uint32_t vocab_size,
                            uint32_t threshold, SharedMemoryPlan &smem, uint16_t *candidate_raw = nullptr) {
        static_assert(DEPTH == 4 || DEPTH == 6);
        uint32_t tid = threadIdx.x;
        uint32_t lane_idx = tid % 32;
        if (tid == 0)
            smem.candidate_count = 0;
        __syncthreads();
        uint32_t threshold_raw = threshold < 0x8000u ? (~threshold & 0xffffu) : (threshold ^ 0x8000u);
        uint32_t threshold_x2 = threshold_raw | (threshold_raw << 16);
        uint32_t num_rounds = (end_vocab_idx + VALUES_PER_ROUND - 1) / VALUES_PER_ROUND;
        for (uint32_t round = 0; round < num_rounds; round += DEPTH) {
            bool full_round = (round + DEPTH) * VALUES_PER_ROUND <= min(end_vocab_idx, vocab_size);
            uint4 prefetched[DEPTH];
            if (full_round) {
                _Pragma("unroll")
                for (uint32_t stage = 0; stage < DEPTH; ++stage) {
                    uint32_t base = ((round + stage) * NUM_THREADS + tid) * VALUES_PER_THREAD;
                    prefetched[stage] = __ldg(reinterpret_cast<const uint4*>(input_values + base));
                }
            } else {
                _Pragma("unroll")
                for (uint32_t stage = 0; stage < DEPTH; ++stage) {
                    uint32_t base = ((round + stage) * NUM_THREADS + tid) * VALUES_PER_THREAD;
                    prefetched[stage] = load_values(input_values, base, end_vocab_idx, vocab_size);
                }
            }
            uint32_t hits_words[(DEPTH + 3) / 4] = {0u};
            _Pragma("unroll")
            for (uint32_t stage = 0; stage < DEPTH; ++stage) {
                uint32_t base = ((round + stage) * NUM_THREADS + tid) * VALUES_PER_THREAD;
                uint4 raw = prefetched[stage];
                uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                uint32_t hits = 0;
                _Pragma("unroll")
                for (uint32_t word = 0; word < 4; ++word) {
                    uint32_t pair_mask;
                    asm volatile(
                        "{\n"
                        ".reg .pred p0, p1;\n"
                        ".reg .b32 b0, b1;\n"
                        "ppu.setp.gtu.bf16x2 p0|p1, %1, %2;\n"
                        "ppu.selp.b32 b0, %3, 0, p0;\n"
                        "ppu.selp.b32 b1, %4, 0, p1;\n"
                        "ppu.or.b32 %0, b0, b1;\n"
                        "}\n"
                        : "=r"(pair_mask)
                        : "r"(words[word]), "r"(threshold_x2),
                          "r"(1u << (word * 2)), "r"(1u << (word * 2 + 1))
                    );
                    hits |= pair_mask;
                }
                if (!full_round) {
                    uint32_t valid_count = base < end_vocab_idx ? min(VALUES_PER_THREAD, end_vocab_idx - base) : 0u;
                    hits &= (1u << valid_count) - 1u;
                }
                hits_words[stage >> 2] |= hits << ((stage & 3) * VALUES_PER_THREAD);
            }
            // Unordered comparison retains NaNs for exact selection or its full-row fallback.
            uint32_t ballot_word = hits_words[0];
            uint32_t total_hits = __popc(hits_words[0]);
            if constexpr ((DEPTH + 3) / 4 > 1) {
                ballot_word |= hits_words[(DEPTH + 3) / 4 - 1];
                total_hits += __popc(hits_words[(DEPTH + 3) / 4 - 1]);
            }
            if (__ballot_sync(0xffffffffu, ballot_word != 0) != 0) {
                uint32_t pos = reserve_warp(&smem.candidate_count, total_hits, lane_idx);
                uint32_t base = (round * NUM_THREADS + tid) * VALUES_PER_THREAD;
                _Pragma("unroll")
                for (uint32_t word = 0; word < (DEPTH + 3) / 4; ++word) {
                    uint32_t hits_word = hits_words[word];
                    while (hits_word != 0) {
                        uint32_t element = __ffs(hits_word) - 1u;
                        uint32_t index = base + (word * 4 + element / VALUES_PER_THREAD) * VALUES_PER_ROUND
                                       + element % VALUES_PER_THREAD;
                        if (pos < CANDIDATE_CAPACITY) {
                            if constexpr (PACKED) {
                                uint32_t raw = __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
                                smem.candidate_indices[pos] = index | (raw << 16);
                            } else {
                                smem.candidate_indices[pos] = index;
                                if constexpr (CACHE_CANDIDATE_VALUES) {
                                    if (candidate_raw != nullptr)
                                        candidate_raw[pos] = __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
                                }
                            }
                        }
                        ++pos;
                        hits_word &= hits_word - 1;
                    }
                }
            }
        }
        __syncthreads();
    }

    static __device__ __forceinline__
    void collect_candidates_main(const ValueT *input_values, uint32_t end_vocab_idx, uint32_t vocab_size,
                                 uint32_t threshold, SharedMemoryPlan &smem, uint16_t *candidate_raw) {
        if constexpr (MAX_TOPK == 512 && PIPELINE_DEPTH == 6 && SAMPLE_SIZE == 1024) {
            if (end_vocab_idx <= 16 * VALUES_PER_ROUND) {
                collect_candidates<4>(input_values, end_vocab_idx, vocab_size, threshold, smem, candidate_raw);
                return;
            }
        }
        collect_candidates(input_values, end_vocab_idx, vocab_size, threshold, smem, candidate_raw);
    }

    // Strict comparison retained NaNs. Return -1 for NaN, 0 to retry, 1 when K slots are filled.
    static __device__ __forceinline__
    int complete_threshold_ties(const ValueT *input_values, uint32_t end_vocab_idx,
                                uint32_t vocab_size, uint32_t threshold, uint32_t topk,
                                SharedMemoryPlan &smem, bool exact_threshold = false) {
        uint32_t tid = threadIdx.x;
        uint32_t lane_idx = tid % 32;
        uint32_t greater_count = smem.candidate_count;
        uint32_t quota = topk - greater_count;
        bool have_nan = false;
        for (uint32_t pos = tid; pos < greater_count; pos += NUM_THREADS) {
            uint32_t index = candidate_index(smem, pos);
            uint32_t raw = __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
            have_nan |= (raw & 0x7fffu) > 0x7f80u;
            smem.small.workspace.selected_indices[pos] = index;
        }
        if (tid == 0)
            smem.eq_seen = 0;
        if (__syncthreads_or(have_nan))
            return -1;
        uint32_t threshold_raw = threshold < 0x8000u ? (~threshold & 0xffffu) : (threshold ^ 0x8000u);
        uint32_t threshold_x2 = threshold_raw | (threshold_raw << 16);
        // Only an exact pivot guarantees enough ties beyond the observed prefix.
        uint32_t scan_limit = min(end_vocab_idx, max(VALUES_PER_ROUND, topk * 32u));
        uint32_t base_round = 0;
        for (;;) {
            while (base_round < scan_limit) {
                uint32_t seen = lane_idx == 0 ? *reinterpret_cast<volatile uint32_t*>(&smem.eq_seen) : 0u;
                seen = __shfl_sync(0xffffffffu, seen, 0);
                if (seen >= quota) break;
                constexpr uint32_t DEPTH = 4;
                uint32_t rounds = base_round == 0 ? 1u : min(DEPTH, (scan_limit - base_round + VALUES_PER_ROUND - 1u) / VALUES_PER_ROUND);
                uint4 prefetched[DEPTH];
                _Pragma("unroll")
                for (uint32_t stage = 0; stage < DEPTH; ++stage) {
                    uint32_t base = base_round + stage * VALUES_PER_ROUND + tid * VALUES_PER_THREAD;
                    prefetched[stage] = stage < rounds ? load_values(input_values, base, end_vocab_idx, vocab_size)
                                                      : make_uint4(0,0,0,0);
                }
                uint32_t hits = 0;
                _Pragma("unroll")
                for (uint32_t stage = 0; stage < DEPTH; ++stage) {
                    uint4 raw = prefetched[stage];
                    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    uint32_t stage_hits = 0;
                    _Pragma("unroll")
                    for (uint32_t word = 0; word < 4; ++word) {
                        uint32_t pair_mask;
                        asm volatile("{\n.reg .pred p0, p1;\n.reg .b32 b0, b1;\n"
                                     "ppu.setp.eq.bf16x2 p0|p1, %1, %2;\n"
                                     "ppu.selp.b32 b0, %3, 0, p0;\n"
                                     "ppu.selp.b32 b1, %4, 0, p1;\n"
                                     "ppu.or.b32 %0, b0, b1;\n}\n"
                                     : "=r"(pair_mask)
                                     : "r"(words[word]), "r"(threshold_x2), "r"(1u << (word * 2)),
                                       "r"(1u << (word * 2 + 1)));
                        stage_hits |= pair_mask;
                    }
                    uint32_t base = base_round + stage * VALUES_PER_ROUND + tid * VALUES_PER_THREAD;
                    uint32_t valid =
                        stage < rounds && base < end_vocab_idx ? min(VALUES_PER_THREAD, end_vocab_idx - base) : 0u;
                    stage_hits &= (1u << valid) - 1u;
                    hits |= stage_hits << (stage * VALUES_PER_THREAD);
                }
                if (__ballot_sync(0xffffffffu, hits != 0) != 0) {
                    uint32_t pos = reserve_warp(&smem.eq_seen, __popc(hits), lane_idx);
                    while (hits && pos < quota) {
                        uint32_t element = __ffs(hits) - 1u;
                        smem.small.workspace.selected_indices[greater_count + pos] =
                            base_round + (element / VALUES_PER_THREAD) * VALUES_PER_ROUND +
                            tid * VALUES_PER_THREAD + element % VALUES_PER_THREAD;
                        ++pos;
                        hits &= hits - 1u;
                    }
                }
                base_round += rounds * VALUES_PER_ROUND;
            }
            __syncthreads();
            uint32_t found = *reinterpret_cast<volatile uint32_t*>(&smem.eq_seen);
            // All warps must snapshot the same count before any resumes collecting.
            __syncthreads();
            if (found >= quota) return 1;
            uint32_t covered = min(end_vocab_idx, base_round);
            if (covered == end_vocab_idx || (!exact_threshold && (found == 0 ||
                uint64_t(found + 2u) * end_vocab_idx < uint64_t(quota) * covered)))
                return 0;
            scan_limit = min(end_vocab_idx, covered * 2u);
        }
    }

    template<bool USE_CANDIDATES, bool LOW_BYTE, bool USE_CACHED_VALUES>
    static __device__ __forceinline__
    bool histogram(const ValueT *input_values, uint32_t count, uint32_t high_bucket, SharedMemoryPlan &smem,
                   const uint16_t *candidate_raw) {
        static_assert(!USE_CACHED_VALUES || USE_CANDIDATES);
        uint32_t tid = threadIdx.x;
        uint32_t warp_idx = tid / 32;
        uint32_t lane_idx = tid % 32;
        bool have_nan = false;
        for (uint32_t pos = tid; pos < count; pos += NUM_THREADS) {
            uint32_t index = USE_CANDIDATES ? candidate_index(smem, pos) : pos;
            uint32_t raw16 = USE_CACHED_VALUES ? candidate_key(smem, candidate_raw, pos)
                : __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
            uint32_t key = Small::ordered_key(raw16);
            if constexpr (LOW_BYTE) {
                if ((key >> 8) == high_bucket)
                    atomicAdd(smem.small.workspace.histogram[warp_idx] + (key & 0xffu), 1u);
            } else {
                have_nan |= (raw16 & 0x7fffu) > 0x7f80u;
                Small::count_bucket(smem.small, key >> 8, warp_idx, lane_idx);
            }
        }
        return have_nan;
    }

    template<bool USE_CANDIDATES, bool USE_CACHED_VALUES = false>
    static __device__ __forceinline__
    bool select_exact(const ValueT *input_values, uint32_t end_vocab_idx, uint32_t topk, SharedMemoryPlan &smem,
                      const uint16_t *candidate_raw = nullptr) {
        static_assert(!USE_CACHED_VALUES || USE_CANDIDATES);
        uint32_t tid = threadIdx.x;
        uint32_t lane_idx = tid % 32;
        uint32_t count = USE_CANDIDATES ? smem.candidate_count : end_vocab_idx;
        Small::clear_histogram(smem.small, tid);
        bool have_nan = histogram<USE_CANDIDATES, false, USE_CACHED_VALUES>(input_values, count, 0, smem, candidate_raw);
        if (__syncthreads_or(have_nan))
            return false;
        Small::template merge_and_find_pivot<true>(smem.small, topk, tid, lane_idx);
        uint32_t high_bucket = smem.small.pivot_bucket;
        uint32_t high_rank = smem.small.rank_in_bucket;

        histogram<USE_CANDIDATES, true, USE_CACHED_VALUES>(input_values, count, high_bucket, smem, candidate_raw);
        __syncthreads();
        Small::merge_and_find_pivot(smem.small, high_rank, tid, lane_idx);
        uint32_t pivot = (high_bucket << 8) | smem.small.pivot_bucket;
        uint32_t eq_quota = smem.small.rank_in_bucket;
        if (tid == 0) {
            smem.output_count = 0;
            smem.eq_seen = 0;
        }
        __syncthreads();

        uint32_t lane_mask = (1u << lane_idx) - 1u;
        uint32_t num_rounds = (count + NUM_THREADS - 1) / NUM_THREADS;
        for (uint32_t round = 0; round < num_rounds; ++round) {
            uint32_t pos = round * NUM_THREADS + tid;
            uint32_t index = 0;
            uint32_t key = 0;
            bool valid = pos < count;
            if (valid) {
                index = USE_CANDIDATES ? candidate_index(smem, pos) : pos;
                uint32_t raw16 = USE_CACHED_VALUES ? candidate_key(smem, candidate_raw, pos)
                    : __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
                key = Small::ordered_key(raw16);
            }
            uint32_t eq_mask = __ballot_sync(0xffffffffu, valid && key == pivot);
            bool take = valid && key > pivot;
            if (eq_mask != 0) {
                uint32_t eq_start = 0;
                if (lane_idx == 0)
                    eq_start = atomicAdd(&smem.eq_seen, (uint32_t)__popc(eq_mask));
                eq_start = __shfl_sync(0xffffffffu, eq_start, 0);
                take |= valid && key == pivot && eq_start + (uint32_t)__popc(eq_mask & lane_mask) < eq_quota;
            }
            uint32_t selected_mask = __ballot_sync(0xffffffffu, take);
            if (selected_mask != 0) {
                uint32_t output_start = 0;
                if (lane_idx == 0)
                    output_start = atomicAdd(&smem.output_count, (uint32_t)__popc(selected_mask));
                output_start = __shfl_sync(0xffffffffu, output_start, 0);
                if (take)
                    smem.small.workspace.selected_indices[output_start + (uint32_t)__popc(selected_mask & lane_mask)] = index;
            }
        }
        __syncthreads();
        return true;
    }

    template<typename Map>
    static __device__ __forceinline__
    bool select_cached_candidates_window(uint32_t topk, SharedMemoryPlan &smem, const uint16_t *candidate_raw, uint32_t lower_bound,
                                         uint32_t &exact_pivot, OutIdxT *direct_out,
                                         int32_t idx_offset, Map map) {
        constexpr uint32_t kCacheSize = REGISTER_CACHE_SIZE;
        constexpr uint32_t kItems = (kCacheSize + NUM_THREADS - 1) / NUM_THREADS;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid % 32;
        const uint32_t warp = tid / 32;
        const uint32_t count = smem.candidate_count;
        uint32_t keys[kItems];
        uint32_t flags = 0, high_count = 0;
        constexpr uint32_t BINS = REUSE_PIVOT_MARGIN ? WINDOW_BINS : 256u;
        if constexpr (REUSE_PIVOT_MARGIN != 0) {
            _Pragma("unroll")
            for (uint32_t j = lane; j < BINS; j += 32)
                smem.small.workspace.histogram[warp][j] = 0;
            __syncthreads();
        } else
            Small::clear_histogram(smem.small, tid);
        _Pragma("unroll")
        for (uint32_t i = 0; i < kItems; ++i) {
            uint32_t pos = i * NUM_THREADS + tid;
            uint32_t key = 0;
            if (pos < count) {
                uint32_t raw = candidate_key(smem, candidate_raw, pos);
                flags |= (raw & 0x7fffu) > 0x7f80u ? 1u : 0u;
                key = Small::ordered_key(raw);
                if constexpr (REUSE_PIVOT_MARGIN != 0) {
                    if (key >= lower_bound + BINS)
                        ++high_count;
                    else if (key >= lower_bound)
                        atomicAdd(smem.small.workspace.histogram[warp] + (key - lower_bound), 1u);
                    else
                        flags |= 2u;
                } else {
                    flags |= key - lower_bound >= 256u ? 2u : 0u;
                    atomicAdd(smem.small.workspace.histogram[warp] + ((key - lower_bound) & 255u), 1u);
                }
            }
            keys[i] = key;
        }
        uint32_t warp_flags = __reduce_or_sync(0xffffffffu, flags);
        if constexpr (REUSE_PIVOT_MARGIN != 0)
            warp_flags |= __reduce_add_sync(0xffffffffu, high_count) << 8;
        if (lane == 0) smem.small.warp_counts[warp] = warp_flags;
        __syncthreads();
        flags = 0;
        high_count = 0;
        _Pragma("unroll")
        for (uint32_t w = 0; w < NUM_WARPS; ++w) {
            uint32_t value = smem.small.warp_counts[w];
            flags |= value & 255u;
            if constexpr (REUSE_PIVOT_MARGIN != 0)
                high_count += value >> 8;
        }
        if (flags & 1u) return false;
        uint32_t pivot;
        if (!(flags & 2u) && high_count < topk) {
            if constexpr (REUSE_PIVOT_MARGIN != 0) {
                if (tid < BINS) {
                    uint32_t sum = 0;
                    _Pragma("unroll")
                    for (uint32_t w = 0; w < NUM_WARPS; ++w)
                        sum += smem.small.workspace.histogram[w][tid];
                    smem.small.merged[tid] = sum;
                }
                __syncthreads();
                if (warp == 0) {
                    constexpr uint32_t BINS_PER_LANE = BINS / 32;
                    uint32_t counts[BINS_PER_LANE], sum = 0;
                    _Pragma("unroll")
                    for (uint32_t j = 0; j < BINS_PER_LANE; ++j) {
                        counts[j] = smem.small.merged[lane * BINS_PER_LANE + j];
                        sum += counts[j];
                    }
                    uint32_t suffix = high_count + warp_level_exclusive_suffix_sum(sum);
                    _Pragma("unroll")
                    for (int j = BINS_PER_LANE - 1; j >= 0; --j) {
                        if (suffix < topk && topk <= suffix + counts[j])
                            smem.small.pivot_bucket = lane * BINS_PER_LANE + j;
                        suffix += counts[j];
                    }
                }
                __syncthreads();
            } else {
                Small::merge_and_find_pivot(smem.small, topk - high_count, tid, lane);
            }
            pivot = lower_bound + smem.small.pivot_bucket;
        } else {
            Small::clear_histogram(smem.small, tid);
            _Pragma("unroll")
            for (uint32_t i = 0; i < kItems; ++i)
                if (i * NUM_THREADS + tid < count)
                    Small::count_bucket(smem.small, keys[i] >> 8, warp, lane);
            __syncthreads();
            Small::template merge_and_find_pivot<true>(smem.small, topk, tid, lane);
            uint32_t high = smem.small.pivot_bucket;
            uint32_t rank = smem.small.rank_in_bucket;
            _Pragma("unroll")
            for (uint32_t i = 0; i < kItems; ++i)
                if (i * NUM_THREADS + tid < count && (keys[i] >> 8) == high)
                    atomicAdd(smem.small.workspace.histogram[warp] + (keys[i] & 255u), 1u);
            __syncthreads();
            Small::merge_and_find_pivot(smem.small, rank, tid, lane);
            pivot = (high << 8) | smem.small.pivot_bucket;
        }
        exact_pivot = pivot;
        uint32_t gt = 0, eq = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < kItems; ++i) {
            bool valid = i * NUM_THREADS + tid < count;
            gt += valid && keys[i] > pivot;
            eq += valid && keys[i] == pivot;
        }
        auto selection = Small::compute_equal_quota_and_prefix(smem.small, gt, eq, topk, warp, lane);
        uint32_t out = selection.start_pos;
        uint32_t quota = selection.eq_quota;
        _Pragma("unroll")
        for (uint32_t i = 0; i < kItems; ++i) {
            uint32_t pos = i * NUM_THREADS + tid;
            bool take_equal = pos < count && keys[i] == pivot && quota != 0;
            if (pos < count && (keys[i] > pivot || take_equal)) {
                uint32_t index = candidate_index(smem, pos);
                if constexpr (DIRECT_WINDOW)
                    direct_out[out++] = output_position<OutIdxT>(index, idx_offset, map);
                else
                    smem.small.workspace.selected_indices[out++] = index;
            }
            quota -= take_equal;
        }
        if constexpr (!DIRECT_WINDOW)
            __syncthreads();
        return true;
    }

    static __device__ __forceinline__
    bool select_cached_candidates_compact(uint32_t topk, SharedMemoryPlan &smem,
                                          const uint16_t *candidate_raw, uint32_t lower_bound) {
        constexpr uint32_t kItems = (REGISTER_CACHE_SIZE + NUM_THREADS - 1) / NUM_THREADS;
        const uint32_t tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
        const uint32_t count = smem.candidate_count;
        const uint32_t first_key = Small::ordered_key(candidate_raw[0]);
        uint32_t keys[kItems], flags = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < kItems; ++i) {
            uint32_t pos = i * NUM_THREADS + tid, key = 0;
            if (pos < count) {
                uint32_t raw = candidate_key(smem, candidate_raw, pos);
                key = Small::ordered_key(raw);
                flags |= (raw & 0x7fffu) > 0x7f80u ? 1u : 0u;
                flags |= key - lower_bound >= 256u ? 2u : 0u;
                flags |= key != first_key ? 4u : 0u;
            }
            keys[i] = key;
        }
        uint32_t warp_flags = __reduce_or_sync(0xffffffffu, flags);
        if (lane == 0) smem.small.warp_counts[warp] = warp_flags;
        __syncthreads();
        flags = 0;
        _Pragma("unroll")
        for (uint32_t w = 0; w < NUM_WARPS; ++w) flags |= smem.small.warp_counts[w];
        if (flags & 1u) return false;
        if (!(flags & 4u)) {
            for (uint32_t pos = tid; pos < topk; pos += NUM_THREADS)
                smem.small.workspace.selected_indices[pos] = candidate_index(smem, pos);
            __syncthreads();
            return true;
        }
        uint32_t pivot;
        if (!(flags & 2u)) {
            for (uint32_t bin = tid; bin < 256; bin += NUM_THREADS) smem.small.merged[bin] = 0;
            __syncthreads();
            _Pragma("unroll")
            for (uint32_t i = 0; i < kItems; ++i)
                if (i * NUM_THREADS + tid < count)
                    atomicAdd(smem.small.merged + (keys[i] - lower_bound), 1u);
            __syncthreads();
            if (tid < 32) {
                uint32_t counts[8], total = 0;
                _Pragma("unroll")
                for (uint32_t j = 0; j < 8; ++j) { counts[j] = smem.small.merged[lane * 8 + j]; total += counts[j]; }
                uint32_t suffix = warp_level_exclusive_suffix_sum(total);
                _Pragma("unroll")
                for (int32_t j = 7; j >= 0; --j) {
                    if (suffix < topk && topk <= suffix + counts[j]) smem.small.pivot_bucket = lane * 8 + j;
                    suffix += counts[j];
                }
            }
            __syncthreads();
            pivot = lower_bound + smem.small.pivot_bucket;
        } else {
            Small::clear_histogram(smem.small, tid);
            _Pragma("unroll")
            for (uint32_t i = 0; i < kItems; ++i)
                if (i * NUM_THREADS + tid < count) Small::count_bucket(smem.small, keys[i] >> 8, warp, lane);
            __syncthreads();
            Small::template merge_and_find_pivot<true>(smem.small, topk, tid, lane);
            uint32_t high = smem.small.pivot_bucket, rank = smem.small.rank_in_bucket;
            _Pragma("unroll")
            for (uint32_t i = 0; i < kItems; ++i)
                if (i * NUM_THREADS + tid < count && (keys[i] >> 8) == high)
                    atomicAdd(smem.small.workspace.histogram[warp] + (keys[i] & 255u), 1u);
            __syncthreads();
            Small::merge_and_find_pivot(smem.small, rank, tid, lane);
            pivot = (high << 8) | smem.small.pivot_bucket;
        }
        uint32_t gt = 0, eq = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < kItems; ++i) {
            bool valid = i * NUM_THREADS + tid < count;
            gt += valid && keys[i] > pivot;
            eq += valid && keys[i] == pivot;
        }
        auto selection = Small::compute_equal_quota_and_prefix(smem.small, gt, eq, topk, warp, lane);
        uint32_t out = selection.start_pos, quota = selection.eq_quota;
        _Pragma("unroll")
        for (uint32_t i = 0; i < kItems; ++i) {
            uint32_t pos = i * NUM_THREADS + tid;
            bool take_equal = pos < count && keys[i] == pivot && quota != 0;
            if (pos < count && (keys[i] > pivot || take_equal))
                smem.small.workspace.selected_indices[out++] = candidate_index(smem, pos);
            quota -= take_equal;
        }
        __syncthreads();
        return true;
    }

    static constexpr uint32_t SPLIT_MIN_LENGTH = 16384;

    static __device__ __forceinline__
    uint32_t split_sample_rank(uint32_t k, uint32_t length) {
        return min(SAMPLE_SIZE, max(1u, (4u * k * SAMPLE_SIZE + length - 1) / length));
    }

    template<bool Paged = false>
    static __device__ __forceinline__
    void filter_split_devfunc(const TopkSelectArgs &args, uint32_t retry_rank = 0) {
        uint32_t tid = threadIdx.x;
        uint32_t batch_idx = blockIdx.x;
        uint32_t split = blockIdx.y;
        uint32_t end_vocab_idx = get_row_end<Paged>(args, batch_idx);
        uint32_t *split_output = reinterpret_cast<uint32_t*>(args.ppu_workspace)
            + ((uint64_t)batch_idx * PPU_TOPK_SPLIT_COUNT + split) * PPU_TOPK_SPLIT_WORKSPACE_SLOTS;
        if (end_vocab_idx <= SPLIT_MIN_LENGTH) {
            if (tid == 0) {
                split_output[2 * CANDIDATE_CAPACITY] = end_vocab_idx <= args.topk ? 0u : CANDIDATE_CAPACITY + 1;
                split_output[2 * CANDIDATE_CAPACITY + 1] = 0;
            }
            return;
        }

        const ValueT *input_values = reinterpret_cast<const ValueT*>(args.input) + (uint64_t)batch_idx * args.stride_input_batch;
        extern __shared__ __align__(16) char split_filter_wksp_buf[];
        SharedMemoryPlan &smem = *reinterpret_cast<SharedMemoryPlan*>(split_filter_wksp_buf);
        uint32_t rank = retry_rank ? retry_rank : split_sample_rank(args.topk, end_vocab_idx);
        uint32_t threshold = sample_threshold(input_values, end_vocab_idx, rank, smem);
        if (threshold > 0xffffu) {
            if (tid == 0) {
                split_output[2 * CANDIDATE_CAPACITY] = 0;
                split_output[2 * CANDIDATE_CAPACITY + 1] = 1;
            }
            return;
        }

        uint32_t split_size = ((args.vocab_size + args.ppu_split_count * 8 - 1) / (args.ppu_split_count * 8)) * 8;
        uint32_t start = split * split_size;
        uint32_t local_vocab = min(split_size, args.vocab_size - start);
        uint32_t local_end = end_vocab_idx > start ? min(end_vocab_idx - start, local_vocab) : 0u;
        collect_candidates(input_values + start, local_end, local_vocab, threshold, smem);
        uint32_t count = smem.candidate_count;
        for (uint32_t pos = tid; pos < min(count, CANDIDATE_CAPACITY); pos += NUM_THREADS) {
            uint32_t index = smem.candidate_indices[pos] + start;
            split_output[pos] = index;
            split_output[CANDIDATE_CAPACITY + pos] = __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
        }
        if (tid == 0) {
            split_output[2 * CANDIDATE_CAPACITY] = count;
            split_output[2 * CANDIDATE_CAPACITY + 1] = 0;
        }
    }

    static __device__ __forceinline__ uint32_t workspace_load(const uint32_t *ptr) {
        return *reinterpret_cast<const volatile uint32_t*>(ptr);
    }
    static __device__ __forceinline__ uint4 workspace_load4(const uint4 *ptr) {
        const volatile uint32_t *p = reinterpret_cast<const volatile uint32_t*>(ptr);
        return make_uint4(p[0], p[1], p[2], p[3]);
    }

    template<uint32_t CAPACITY, bool FIT = false, typename Map = std::nullptr_t>
    static __device__ __forceinline__
    void select_short_row(const TopkSelectArgs &args, uint32_t row, Map map = nullptr) {
        using Short = std::conditional_t<FIT,
            TopkSelectKernelBF16Short<Config, CAPACITY, NUM_THREADS, false, false,
                CAPACITY / (2 * NUM_THREADS), CAPACITY <= 2048 ? 9 : 10, true, true, true, true, true, false, false>,
            TopkSelectKernelBF16Short<Config, CAPACITY, NUM_THREADS, false, false, 16, 11, true>>;
        static_assert(sizeof(typename Short::SharedMemoryPlan) <= sizeof(SplitSharedMemoryPlan));
        Short::topk_select_kernel_devfunc(args, row, map);
    }

    template<uint32_t SAMPLES>
    static __device__ __forceinline__
    bool has_spread_for_exact(const ValueT *input, uint32_t end) {
        uint32_t low = 0xffffu, high = 0u;
        bool finite = true;
        _Pragma("unroll")
        for (uint32_t i = 0; i < SAMPLES; ++i) {
            uint32_t raw = __ldg(reinterpret_cast<const uint16_t*>(input) + i * (end - 1) / (SAMPLES - 1));
            uint32_t exponent = raw & 0x7f80u;
            uint32_t key = Small::ordered_key(raw);
            finite &= exponent != 0u && exponent != 0x7f80u;
            low = min(low, key);
            high = max(high, key);
        }
        return finite && high - low >= 64u;
    }

    template<bool USE_SPLIT, bool REUSE_THRESHOLD = false, typename Map = std::nullptr_t>
    static __device__ __forceinline__
    void topk_select_kernel_devfunc(const TopkSelectArgs &args, uint32_t row_id = 0xffffffffu, uint32_t *cached_threshold = nullptr, Map map = nullptr) {
        constexpr bool paged = !std::is_same_v<Map, std::nullptr_t>;
        static_assert(!paged || (!Config::return_value && (SHORT_ROW_LIMIT == 0 || SHORT_ROW_LIMIT == 3072)));
        uint32_t tid = threadIdx.x;
        uint32_t batch_idx = row_id == 0xffffffffu ? blockIdx.x : row_id;
        uint32_t end_vocab_idx = get_row_end<paged>(args, batch_idx);
        const ValueT *input_values = reinterpret_cast<const ValueT*>(args.input) + (uint64_t)batch_idx * args.stride_input_batch;

        if (end_vocab_idx <= args.topk) {
            OutIdxT *result_indices = reinterpret_cast<OutIdxT*>(args.output_index) + (uint64_t)batch_idx * args.stride_output_index_batch;
            ValueT *result_values = Config::return_value
                ? reinterpret_cast<ValueT*>(args.output_value) + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
            int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;
            for (uint32_t i = tid; i < args.topk; i += NUM_THREADS) {
                result_indices[i] = i < end_vocab_idx ? output_position<OutIdxT>(i, output_idx_offset, map) : (OutIdxT)args.idx_oob_fill_value;
                if constexpr (Config::return_value)
                    result_values[i] = i < end_vocab_idx ? input_values[i] : (ValueT)args.value_oob_fill_value;
            }
            return;
        }

        if constexpr (SHORT_ROW_LIMIT == 8192) {
            static_assert(MAX_TOPK == 512 && NUM_THREADS == 512);
            if (end_vocab_idx <= 4096) {
                select_short_row<4096, true>(args, batch_idx);
                return;
            }
            if (end_vocab_idx <= 8192) {
                select_short_row<8192, true>(args, batch_idx);
                return;
            }
        }
        if constexpr (SHORT_ROW_LIMIT == 3072) {
            static_assert(MAX_TOPK == 512 && NUM_THREADS == 128);
            if (end_vocab_idx <= 1024) {
                RaggedTiny<Config, NUM_THREADS>::topk_select_kernel_devfunc(args, batch_idx, map);
                return;
            }
            if (end_vocab_idx <= 2048) {
                select_short_row<2048, true>(args, batch_idx, map);
                return;
            }
            if (end_vocab_idx <= SHORT_ROW_LIMIT) {
                select_short_row<SHORT_ROW_LIMIT, true>(args, batch_idx, map);
                return;
            }
        }
        if constexpr (!paged && MAX_TOPK == 512 && NUM_THREADS == 256 && !PACKED) {
            if constexpr (TUNE_RAGGED) {
                if (end_vocab_idx <= 1024) {
                    RaggedTiny<Config, NUM_THREADS>::topk_select_kernel_devfunc(args, batch_idx);
                    return;
                }
                if (end_vocab_idx <= 2048) {
                    select_short_row<2048, true>(args, batch_idx);
                    return;
                }
            }
            if (end_vocab_idx <= 4096) {
                select_short_row<4096, TUNE_RAGGED>(args, batch_idx);
                return;
            }
            if (end_vocab_idx <= 8192) {
                select_short_row<8192>(args, batch_idx);
                return;
            }
            if constexpr (TUNE_RAGGED) {
                if (end_vocab_idx <= 10240) {
                    select_short_row<10240, true>(args, batch_idx);
                    return;
                }
                if constexpr (FIT_SPREAD_SAMPLES != 0) {
                    if (end_vocab_idx <= 12288 && has_spread_for_exact<FIT_SPREAD_SAMPLES>(input_values, end_vocab_idx)) {
                        select_short_row<12288, true>(args, batch_idx);
                        return;
                    }
                }
            }
        }

        extern __shared__ __align__(16) char sampled_long_wksp_buf[];
        SharedMemoryPlan &smem = reinterpret_cast<SplitSharedMemoryPlan*>(sampled_long_wksp_buf)->base;
        uint16_t *candidate_raw = reinterpret_cast<SplitSharedMemoryPlan*>(sampled_long_wksp_buf)->candidate_raw;
        bool use_candidates = false;
        bool threshold_completed = false;
        uint32_t candidate_lower_bound = 0;
        if constexpr (USE_SPLIT) {
            static_assert(!PACKED);
            const uint32_t *row_workspace = reinterpret_cast<const uint32_t*>(args.ppu_workspace)
                + (uint64_t)batch_idx * PPU_TOPK_SPLIT_COUNT * PPU_TOPK_SPLIT_WORKSPACE_SLOTS;
            bool sample_have_nan = false;
            if (tid < args.ppu_split_count) {
                const uint32_t *metadata = row_workspace + tid * PPU_TOPK_SPLIT_WORKSPACE_SLOTS + 2 * CANDIDATE_CAPACITY;
                smem.small.merged[tid] = workspace_load(metadata);
                sample_have_nan = workspace_load(metadata + 1) != 0;
            }
            if (__syncthreads_or(sample_have_nan)) {
                BF16Base::take_action_when_have_nan(args, batch_idx, map);
                return;
            }
            if (tid == 0) {
                uint32_t count = 0;
                _Pragma("unroll")
                for (uint32_t split = 0; split < args.ppu_split_count; ++split) {
                    smem.small.merged[PPU_TOPK_SPLIT_COUNT + split] = count;
                    count += smem.small.merged[split];
                }
                smem.candidate_count = count;
            }
            __syncthreads();
            use_candidates = smem.candidate_count >= args.topk && smem.candidate_count <= CANDIDATE_CAPACITY;
            if constexpr (paged) {
                if (!use_candidates && end_vocab_idx > SPLIT_MIN_LENGTH) {
                    using Recovery = TopkSelectKernelBF16SampledLong<Config, NUM_THREADS, 4096, 4,
                        CANDIDATE_CAPACITY, 1, 2, true, true, true, 1, 0, 128, true>;
                    static_assert(sizeof(typename Recovery::SplitSharedMemoryPlan) <= sizeof(SplitSharedMemoryPlan));
                    return Recovery::template topk_select_kernel_devfunc<false>(args, batch_idx, nullptr, map);
                }
            }
            if (use_candidates) {
                _Pragma("unroll")
                for (uint32_t split = tid / 32; split < args.ppu_split_count; split += NUM_WARPS) {
                    uint32_t count = smem.small.merged[split];
                    uint32_t prefix = smem.small.merged[PPU_TOPK_SPLIT_COUNT + split];
                    const uint32_t *split_input = row_workspace + split * PPU_TOPK_SPLIT_WORKSPACE_SLOTS;
                    const uint4 *idx4 = reinterpret_cast<const uint4*>(split_input);
                    const uint4 *raw4 = reinterpret_cast<const uint4*>(split_input + CANDIDATE_CAPACITY);
                    uint32_t lane = tid % 32;
                    uint32_t full = count & ~127u;
                    for (uint32_t pos = lane * 4; pos < full; pos += 128) {
                        uint4 idx = workspace_load4(idx4 + (pos >> 2));
                        uint4 raw = workspace_load4(raw4 + (pos >> 2));
                        smem.candidate_indices[prefix + pos] = idx.x;
                        smem.candidate_indices[prefix + pos + 1] = idx.y;
                        smem.candidate_indices[prefix + pos + 2] = idx.z;
                        smem.candidate_indices[prefix + pos + 3] = idx.w;
                        candidate_raw[prefix + pos] = (uint16_t)raw.x;
                        candidate_raw[prefix + pos + 1] = (uint16_t)raw.y;
                        candidate_raw[prefix + pos + 2] = (uint16_t)raw.z;
                        candidate_raw[prefix + pos + 3] = (uint16_t)raw.w;
                    }
                    for (uint32_t pos = full + lane; pos < count; pos += 32) {
                        smem.candidate_indices[prefix + pos] = workspace_load(split_input + pos);
                        candidate_raw[prefix + pos] = (uint16_t)workspace_load(split_input + CANDIDATE_CAPACITY + pos);
                    }
                }
            }
            __syncthreads();
        } else if (end_vocab_idx > SAMPLE_SIZE) {
            if constexpr (REUSE_THRESHOLD) {
                if (*cached_threshold <= 0xffffu) {
                    collect_candidates_main(input_values, end_vocab_idx, args.vocab_size, *cached_threshold, smem, candidate_raw);
                    candidate_lower_bound = *cached_threshold + 1u;
                    use_candidates = smem.candidate_count >= args.topk && smem.candidate_count <= CANDIDATE_CAPACITY;
                    if constexpr ((MAX_TOPK == 512 || ADAPTIVE_RETRY) && COMPLETE_TIES) {
                        if (smem.candidate_count < args.topk) {
                            int status = complete_threshold_ties(input_values, end_vocab_idx, args.vocab_size,
                                                                 *cached_threshold, args.topk, smem);
                            if (status < 0) {
                                BF16Base::take_action_when_have_nan(args, batch_idx, map);
                                return;
                            }
                            threshold_completed = status == 1;
                        }
                    }
                }
                if (!use_candidates && !threshold_completed)
                    *cached_threshold = 0x10000u;
            }
            if (!use_candidates && !threshold_completed) {
                uint32_t rank;
                if constexpr (MAX_TOPK == 2048) {
                    rank = (3u * args.topk * SAMPLE_SIZE + 2u * end_vocab_idx - 1) / (2u * end_vocab_idx);
                } else {
                    uint32_t overfetch = OVERFETCH ? OVERFETCH : (args.vocab_size > 131072 ? 4u : 2u);
                    const uint32_t denominator = OVERFETCH_DENOM * end_vocab_idx;
                    rank = (overfetch * args.topk * SAMPLE_SIZE + denominator - 1) / denominator;
                }
                rank = min(SAMPLE_SIZE, max(1u, rank));
                constexpr uint32_t SAMPLE_ATTEMPTS = 4;
                constexpr uint32_t MAX_ATTEMPTS = ADAPTIVE_RETRY ? SAMPLE_ATTEMPTS + 16 : 3;
                uint32_t previous_threshold = 0x10000u;
                uint32_t lower_key = 0, upper_key = 0xffffu;
                if constexpr (GROUP_SAMPLE) {
                    if (end_vocab_idx >= 8192) {
                        uint32_t threshold = group_max_threshold(input_values, end_vocab_idx, smem);
                        if (threshold <= 0xffffu) {
                            collect_candidates_main(input_values, end_vocab_idx, args.vocab_size, threshold, smem, candidate_raw);
                            candidate_lower_bound = threshold + 1;
                            use_candidates = smem.candidate_count >= args.topk && smem.candidate_count <= CANDIDATE_CAPACITY;
                            if (smem.candidate_count < args.topk) {
                                int status = complete_threshold_ties(input_values, end_vocab_idx, args.vocab_size,
                                                                     threshold, args.topk, smem);
                                if (status < 0) {
                                    BF16Base::take_action_when_have_nan(args, batch_idx, map);
                                    return;
                                }
                                threshold_completed = status == 1;
                            }
                        }
                    }
                }
                for (uint32_t attempt = 0; attempt < MAX_ATTEMPTS && !use_candidates && !threshold_completed; ++attempt) {
                    uint32_t threshold;
                    if constexpr (ADAPTIVE_RETRY) {
                        if (attempt >= SAMPLE_ATTEMPTS) {
                            // Bisection skips the sample barrier. Finish reading the count before the next reset.
                            __syncthreads();
                            threshold = (lower_key + upper_key) / 2u;
                        } else {
                            threshold = sample_threshold(input_values, end_vocab_idx, rank, smem, STRATIFIED_FIRST || attempt != 0);
                        }
                        if (threshold <= 0xffffu && lower_key > 0 && upper_key < 0xffffu &&
                            (threshold < lower_key || threshold > upper_key || threshold == previous_threshold))
                            threshold = (lower_key + upper_key) / 2u;
                    } else {
                        threshold = sample_threshold(input_values, end_vocab_idx, rank, smem, STRATIFIED_FIRST || attempt != 0);
                    }
                    if (threshold > 0xffffu) {
                        BF16Base::take_action_when_have_nan(args, batch_idx, map);
                        return;
                    }
                    if (threshold == previous_threshold && !(ADAPTIVE_RETRY && lower_key > 0 && upper_key < 0xffffu)) {
                        // Equal BF16 thresholds would repeat the same scan.
                        uint32_t next = smem.candidate_count < args.topk
                            ? min(SAMPLE_SIZE, rank * 2u) : max(1u, rank / 2u);
                        if (next == rank) break;
                        rank = next;
                        continue;
                    }
                    collect_candidates_main(input_values, end_vocab_idx, args.vocab_size, threshold, smem, candidate_raw);
                    candidate_lower_bound = threshold + 1u;
                    if constexpr (ADAPTIVE_RETRY) {
                        if (smem.candidate_count < args.topk)
                            upper_key = min(upper_key, threshold);
                        else if (smem.candidate_count > CANDIDATE_CAPACITY)
                            lower_key = max(lower_key, threshold + 1u);
                    }
                    use_candidates = smem.candidate_count >= args.topk && smem.candidate_count <= CANDIDATE_CAPACITY;
                    if constexpr ((MAX_TOPK == 512 || ADAPTIVE_RETRY) && COMPLETE_TIES) {
                        if (smem.candidate_count < args.topk) {
                            int status = complete_threshold_ties(input_values, end_vocab_idx, args.vocab_size,
                                                                 threshold, args.topk, smem, ADAPTIVE_RETRY && lower_key == upper_key);
                            if (status < 0) {
                                BF16Base::take_action_when_have_nan(args, batch_idx, map);
                                return;
                            }
                            threshold_completed = status == 1;
                        }
                    }
                    if constexpr (REUSE_THRESHOLD) {
                        if (use_candidates || threshold_completed)
                            *cached_threshold = threshold;
                    }
                    if (use_candidates || threshold_completed || attempt + 1 == MAX_ATTEMPTS)
                        break;
                    if constexpr (ADAPTIVE_RETRY) {
                        if (attempt + 1 >= SAMPLE_ATTEMPTS) {
                            if (lower_key == 0 || upper_key == 0xffffu) break;
                            previous_threshold = threshold;
                            continue;
                        }
                    }
                    uint32_t next_rank;
                    if constexpr (ADAPTIVE_RETRY) {
                        uint32_t target = MAX_TOPK == 2048 ? 3u * args.topk / 2u : 2u * args.topk;
                        uint32_t scaled = (uint64_t(rank) * target + smem.candidate_count / 2u)
                            / max(1u, smem.candidate_count);
                        next_rank = smem.candidate_count < args.topk
                            ? min(SAMPLE_SIZE, max(rank + 1, scaled))
                            : max(1u, min(rank - 1, scaled));
                    } else {
                        next_rank = smem.candidate_count < args.topk
                            ? min(SAMPLE_SIZE, rank * 2) : max(1u, rank / 2);
                    }
                    if (attempt == 0 && !STRATIFIED_FIRST) next_rank = rank;
                    if (next_rank == rank && attempt != 0 && !(ADAPTIVE_RETRY && lower_key > 0 && upper_key < 0xffffu))
                        break;
                    previous_threshold = threshold;
                    rank = next_rank;
                }
            }
            if (use_candidates && !CACHE_CANDIDATE_VALUES) {
                for (uint32_t pos = tid; pos < smem.candidate_count; pos += NUM_THREADS) {
                    uint32_t index = candidate_index(smem, pos);
                    candidate_raw[pos] = __ldg(reinterpret_cast<const uint16_t*>(input_values) + index);
                }
                __syncthreads();
            }
        }
        bool selected;
        uint32_t exact_pivot = 0x10000u;
        OutIdxT *direct_out = nullptr;
        int32_t direct_offset = 0;
        if constexpr (DIRECT_WINDOW) {
            direct_out = reinterpret_cast<OutIdxT*>(args.output_index) +
                         uint64_t(batch_idx) * args.stride_output_index_batch;
            if (args.output_idx_offset != nullptr)
                direct_offset = __ldg(args.output_idx_offset + batch_idx);
        }

        if (threshold_completed)
            selected = true;
        else if (!USE_SPLIT && use_candidates && smem.candidate_count <= REGISTER_CACHE_SIZE) {
            if constexpr (MAX_TOPK > 512 && REUSE_PIVOT_MARGIN == 0)
                selected = select_cached_candidates_compact(args.topk, smem, candidate_raw, candidate_lower_bound);
            else
                selected = select_cached_candidates_window(args.topk, smem, candidate_raw, candidate_lower_bound, exact_pivot, direct_out, direct_offset, map);
        } else
            selected = use_candidates
                ? select_exact<true, true>(input_values, end_vocab_idx, args.topk, smem, candidate_raw)
                : select_exact<false>(input_values, end_vocab_idx, args.topk, smem);
        if (!selected) {
            BF16Base::take_action_when_have_nan(args, batch_idx, map);
            return;
        }

        if constexpr (REUSE_THRESHOLD && REUSE_PIVOT_MARGIN != 0) {
            if (exact_pivot <= 0xffffu) {
                uint32_t margin = REUSE_PIVOT_MARGIN;
                if constexpr (ADAPT_MARGIN) {
                    // Limit the margin using the candidate count below the exact pivot.
                    uint32_t span = exact_pivot + 1u - candidate_lower_bound;
                    uint32_t extra = smem.candidate_count - args.topk;
                    uint32_t budget = ((CANDIDATE_CAPACITY - args.topk) / 2u) * span;
                    _Pragma("unroll")
                    for (uint32_t step = REUSE_PIVOT_MARGIN / 2u; step != 0; step /= 2u) {
                        if (extra * margin > budget)
                            margin = step;
                    }
                }
                *cached_threshold = exact_pivot - min(exact_pivot, margin);
            }
        }
        if constexpr (DIRECT_WINDOW) {
            if (exact_pivot <= 0xffffu)
                return;
        }
        if constexpr (Config::sorted_index) {
            uint32_t keys[NUM_SORT_KEYS];
            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_SORT_KEYS; ++i) {
                uint32_t pos = tid * NUM_SORT_KEYS + i;
                keys[i] = pos < args.topk ? smem.small.workspace.selected_indices[pos] : MAX_VOCAB_SIZE;
            }
            __syncthreads();
            BlockRadixSortT(smem.small.workspace.radix_sort).Sort(keys, 0, 24);
            __syncthreads();
            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_SORT_KEYS; ++i)
                smem.small.workspace.selected_indices[tid * NUM_SORT_KEYS + i] = keys[i];
            __syncthreads();
        }
        OutIdxT *result_indices = reinterpret_cast<OutIdxT*>(args.output_index) + (uint64_t)batch_idx * args.stride_output_index_batch;
        ValueT *result_values = Config::return_value
            ? reinterpret_cast<ValueT*>(args.output_value) + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
        int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;
        for (uint32_t pos = tid; pos < args.topk; pos += NUM_THREADS) {
            uint32_t index = smem.small.workspace.selected_indices[pos];
            result_indices[pos] = output_position<OutIdxT>(index, output_idx_offset, map);
            if constexpr (Config::return_value)
                result_values[pos] = input_values[index];
        }
    }
};

template<typename Kernel>
__launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY)
__global__ void topk_sampled_long_kernel(__grid_constant__ const TopkSelectArgs args) {
    Kernel::template topk_select_kernel_devfunc<false>(args);
}

template<typename Kernel, typename RowMap>
__device__ __forceinline__ void select_persistent_rows(const TopkSelectArgs &args, RowMap row_map) {
    constexpr bool paged = !std::is_same_v<decltype(row_map(uint32_t{})), std::nullptr_t>;
    uint32_t cached = 0x10000u, previous_end = 0;
    for (uint32_t i = 0; ; ++i) {
        uint32_t row = blockIdx.x + i * gridDim.x;
        if (row >= args.batch_size)
            break;
        uint32_t end = get_row_end<paged>(args, row);
        if constexpr (Kernel::ENABLE_TIE_COMPLETION) {
            // The current row revalidates a reused threshold before accepting it.
            uint32_t end_tolerance = max(512u, previous_end / 4);
            if (end + end_tolerance < previous_end || end > previous_end + end_tolerance)
                cached = 0x10000u;
        } else {
            if (end < previous_end || end > previous_end + max(512u, previous_end / 4))
                cached = 0x10000u;
        }
        Kernel::template topk_select_kernel_devfunc<false, true>(args, row, &cached, row_map(row));
        previous_end = end;
        __syncthreads();
    }
}

template<typename Kernel>
PPU_LAUNCH_BOUNDS(Kernel::NUM_THREADS, Kernel::PPU10_PERSISTENT_BLOCKS, Kernel::TARGET_OCCUPANCY)
__global__ void topk_persistent_kernel(__grid_constant__ const TopkSelectArgs args) {
    select_persistent_rows<Kernel>(args, [](uint32_t) { return nullptr; });
}

template<typename Config, uint32_t THREADS, uint32_t SAMPLE, uint32_t DEPTH = 6,
         uint32_t CANDIDATE_LIMIT = 0, uint32_t RESIDENT_BLOCKS = 0, uint32_t OVERFETCH = 0,
         bool ADAPTIVE_RETRY = (Config::max_topk == 512), bool CACHE_CANDIDATE_VALUES = false,
         bool STRATIFIED_FIRST = false, uint32_t SHORT_ROW_LIMIT = 0, bool TUNE_RAGGED = false, uint32_t FIT_SPREAD_SAMPLES = 0>
void run_topk_single_select_impl(const TopkSelectArgs &args) {
    using Kernel = TopkSelectKernelBF16SampledLong<Config, THREADS, SAMPLE, DEPTH, CANDIDATE_LIMIT, RESIDENT_BLOCKS, OVERFETCH,
                                                  true, ADAPTIVE_RETRY, CACHE_CANDIDATE_VALUES, 1, 0, 128, STRATIFIED_FIRST, TUNE_RAGGED, SHORT_ROW_LIMIT, false, false, 29, FIT_SPREAD_SAMPLES>;
    auto kernel = topk_sampled_long_kernel<Kernel>;
    uint32_t threads = Kernel::NUM_THREADS;
    size_t smem_size = sizeof(typename Kernel::SplitSharedMemoryPlan);
    if constexpr (THREADS == 256 && (Config::max_topk == 512 || Config::max_topk == 2048)) {
        // Wide CTAs need long rows to amortize block synchronization.
        if (args.batch_size > 16 && args.batch_size <= 128 && args.vocab_size >= 262144) {
            using WideKernel = TopkSelectKernelBF16SampledLong<Config, 1024, SAMPLE, 4, CANDIDATE_LIMIT, 0, OVERFETCH,
                                                               true, ADAPTIVE_RETRY, CACHE_CANDIDATE_VALUES, 1, 0, 128, STRATIFIED_FIRST, TUNE_RAGGED>;
            kernel = topk_sampled_long_kernel<WideKernel>;
            threads = WideKernel::NUM_THREADS;
            smem_size = sizeof(typename WideKernel::SplitSharedMemoryPlan);
        }
    }
    KU_ASSERT(smem_size <= args.shared_memory_size_per_sm);
    ku::launch_kernel(ku::KernelLaunchConfig {
        dim3(args.batch_size),
        dim3(threads),
        smem_size,
        args.stream
    }, kernel, args);
}

template<typename Config, uint32_t Capacity, uint32_t Radix, bool Aligned>
using WideExact = TopkSelectKernelBF16Short<Config, Capacity, 1024, false, false, Capacity / 2048, Radix,
    true, true, true, true, true, Aligned>;

template<typename Config>
using WideExactSampled = TopkSelectKernelBF16SampledLong<Config, 1024, 2048, 4, 3072, 1, 2,
    true, true, true, 1, 0, 128, true>;

template<typename Config, uint32_t Capacity, uint32_t Radix, bool Aligned>
__launch_bounds__(1024, 1)
__global__ void topk_wide_exact_kernel(__grid_constant__ const TopkSelectArgs args) {
    using Exact = WideExact<Config, Capacity, Radix, Aligned>;
    using Sampled = WideExactSampled<Config>;
    uint32_t row = blockIdx.x;
    uint32_t end = __ldg(args.end_ptr + row);
    if (end <= args.topk) {
        Exact::topk_select_kernel_devfunc(args);
        return;
    }

    const uint16_t *values = reinterpret_cast<const uint16_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    __shared__ uint32_t range[2];
    uint32_t tid = threadIdx.x;
    if (tid < 32) {
        constexpr uint32_t samples_per_tile = 8;
        constexpr uint32_t sample_tiles = 32 / samples_per_tile;
        uint32_t pos = (tid / samples_per_tile) * (end - samples_per_tile) / (sample_tiles - 1)
                     + tid % samples_per_tile;
        uint32_t key = Exact::ordered_key(__ldg(values + pos));
        uint32_t low = __reduce_min_sync(0xffffffffu, key);
        uint32_t high = __reduce_max_sync(0xffffffffu, key);
        if (tid == 0) {
            range[0] = low;
            range[1] = high;
        }
    }
    __syncthreads();

    uint32_t low = range[0], high = range[1];
    if (low == high && low >= 0x007fu && low <= 0xff80u) {
        uint32_t raw = low < 0x8000u ? (~low & 0xffffu) : (low ^ 0x8000u);
        uint32_t pair = raw | (raw << 16);
        bool mismatch = false;
        for (uint32_t pos = tid * 8u; pos < end; pos += 8192u) {
            if (pos + 8u <= end) {
                uint4 vec = __ldg(reinterpret_cast<const uint4*>(values + pos));
                if (raw == 0) {
                    vec.x &= 0x7fff7fffu;
                    vec.y &= 0x7fff7fffu;
                    vec.z &= 0x7fff7fffu;
                    vec.w &= 0x7fff7fffu;
                }
                mismatch |= ((vec.x ^ pair) | (vec.y ^ pair) | (vec.z ^ pair) | (vec.w ^ pair)) != 0u;
            } else {
                for (uint32_t col = pos; col < end; ++col) {
                    uint32_t key = __ldg(values + col);
                    mismatch |= (raw == 0 ? key & 0x7fffu : key) != raw;
                }
            }
        }
        if (!__syncthreads_or(mismatch)) {
            if (tid < args.topk) {
                int32_t offset = args.output_idx_offset ? __ldg(args.output_idx_offset + row) : 0;
                auto *output = reinterpret_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
                output[tid] = int32_t(tid) + offset;
            }
            return;
        }
    }
    if (high - low <= 384u)
        Sampled::template topk_select_kernel_devfunc<false>(args);
    else
        Exact::topk_select_kernel_devfunc(args);
}

template<typename Config, uint32_t Capacity = 32768, uint32_t Radix = 11>
void run_topk_wide_exact(const TopkSelectArgs &args) {
    constexpr size_t exact_size = sizeof(typename WideExact<Config, Capacity, Radix, false>::SharedMemoryPlan);
    static_assert(exact_size == sizeof(typename WideExact<Config, Capacity, Radix, true>::SharedMemoryPlan));
    constexpr size_t sampled_size = sizeof(typename WideExactSampled<Config>::SplitSharedMemoryPlan);
    constexpr size_t size = exact_size > sampled_size ? exact_size : sampled_size;
    KU_ASSERT(size <= args.shared_memory_size_per_sm);
    auto kernel = args.vocab_size % 8 == 0 ? topk_wide_exact_kernel<Config, Capacity, Radix, true>
                                         : topk_wide_exact_kernel<Config, Capacity, Radix, false>;
    KU_PPU_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, size));
    ku::launch_kernel(ku::KernelLaunchConfig {dim3(args.batch_size), dim3(1024), size, args.stream}, kernel, args);
}

template<typename Config, uint32_t GROUP_SPREAD_RANK = 29>
void run_topk_group_sampled(const TopkSelectArgs &args) {
    using Kernel = TopkSelectKernelBF16SampledLong<Config, 512, 2048, 4, 3072, 4, 2,
        true, true, true, 1, 0, 128, true, false, 8192, false, true, GROUP_SPREAD_RANK>;
    constexpr size_t smem_size = sizeof(typename Kernel::SplitSharedMemoryPlan);
    KU_ASSERT(smem_size <= args.shared_memory_size_per_sm);
    ku::launch_kernel(ku::KernelLaunchConfig {dim3(args.batch_size), dim3(Kernel::NUM_THREADS), smem_size, args.stream},
        topk_sampled_long_kernel<Kernel>, args);
}

template<typename Kernel>
void launch_topk_persistent(const TopkSelectArgs &args, uint32_t waves = 1) {
    auto kernel = topk_persistent_kernel<Kernel>;
    constexpr size_t smem_size = sizeof(typename Kernel::SplitSharedMemoryPlan);
    KU_PPU_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    const uint32_t sm_count = args.num_sms;
    int active = 0;
    KU_PPU_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, Kernel::NUM_THREADS, smem_size));
    uint32_t blocks = min(args.batch_size, (uint32_t)(sm_count * active) * waves);
    ku::launch_kernel(ku::KernelLaunchConfig {dim3(blocks), dim3(Kernel::NUM_THREADS), smem_size, args.stream}, kernel, args);
}

template<typename Config, uint32_t SAMPLE, uint32_t LIMIT, uint32_t RESIDENT,
         uint32_t OVERFETCH, bool COMPLETE_TIES = true, bool TUNE_RAGGED = false>
void run_topk_persistent(const TopkSelectArgs &args) {
    using Kernel = std::conditional_t<TUNE_RAGGED,
        TopkSelectKernelBF16SampledLong<Config, 256, SAMPLE, 4, LIMIT, RESIDENT, OVERFETCH,
            true, true, true, 1, 8, 128, true, true>,
        TopkSelectKernelBF16SampledLong<Config, 256, SAMPLE, 6, LIMIT, RESIDENT, OVERFETCH, COMPLETE_TIES>>;
    launch_topk_persistent<Kernel>(args);
}

template<typename Config>
void run_topk_wide_persistent(const TopkSelectArgs &args) {
    using Kernel = TopkSelectKernelBF16SampledLong<Config, 128, 2048, 4, 1536, 6, 2,
        true, true, true, 1, 8, 128, true, true, 3072, true>;
    launch_topk_persistent<Kernel>(args, args.batch_size >= 8192 ? 2u : 1u);
}

template<typename Config>
using PackedPersistent = TopkSelectKernelBF16SampledLong<Config, 128, 1024, 4, 1536, 6, 2,
    true, true, true, 1, 8, 128, true, false, 3072>;

template<typename Config>
void run_topk_packed_persistent(const TopkSelectArgs &args) {
    launch_topk_persistent<PackedPersistent<Config>>(args);
}

template<typename Config, typename Sampled, typename Short>
PPU_LAUNCH_BOUNDS(Sampled::NUM_THREADS, Config::max_topk == 512 ? 4 : 2, Config::max_topk == 512 ? 6 : 4)
__global__ void topk_mid_persistent_kernel(__grid_constant__ const TopkSelectArgs args) {
    const uint32_t dense_end = args.vocab_size - args.vocab_size / 4;
    if (__ldg(args.end_ptr) >= dense_end &&
        __ldg(args.end_ptr + args.batch_size / 2) >= dense_end &&
        __ldg(args.end_ptr + args.batch_size - 1) >= dense_end) {
        select_persistent_rows<Sampled>(args, [](uint32_t) { return nullptr; });
        return;
    }
    for (uint32_t row = blockIdx.x; row < args.batch_size; row += gridDim.x) {
        if constexpr (Config::max_topk == 512) {
            uint32_t end = __ldg(args.end_ptr + row);
            if (end <= 1024)
                RaggedTiny<Config, Sampled::NUM_THREADS>::topk_select_kernel_devfunc(args, row);
            else if (end <= 4096)
                RaggedMedium<Config, Sampled::NUM_THREADS>::topk_select_kernel_devfunc(args, row);
            else
                Short::topk_select_kernel_devfunc(args, row);
        } else {
            constexpr uint32_t T = Sampled::NUM_THREADS;
            uint32_t end = __ldg(args.end_ptr + row);
            if (end <= 4096)
                TopkSelectKernelBF16Short<Config,4096, T, false, false, 8,10, true, true, true, true,true>::topk_select_kernel_devfunc(args, row);
            else if (end <= 8192)
                TopkSelectKernelBF16Short<Config,8192, T, false, false, 16,10, true, true, true, true,true>::topk_select_kernel_devfunc(args, row);
            else if (end <= 12288)
                TopkSelectKernelBF16Short<Config,12288, T, false, false, 24,11, true,  false, false,true>::topk_select_kernel_devfunc(args, row);
            else
                Short::topk_select_kernel_devfunc(args, row);
        }
        if (row + gridDim.x < args.batch_size) __syncthreads();
    }
}

template<typename Config>
void run_topk_mid_persistent(const TopkSelectArgs &args) {
    constexpr bool small_k = Config::max_topk == 512;
    constexpr uint32_t threads = small_k ? 128u : 256u;
    using Sampled = TopkSelectKernelBF16SampledLong<Config, threads, 1024, 4,
        small_k ? 1152u : 4096u, 6, 3, true, true, true, 2, 8, small_k ? 128u : 64u>;
    using Short = std::conditional_t<small_k, RaggedLarge<Config, threads>,
        TopkSelectKernelBF16Short<Config, 14336, threads, false, false, 28, 11, false, false, false, true>>;
    constexpr size_t short_size = sizeof(typename Short::SharedMemoryPlan);
    constexpr size_t sample_size = sizeof(typename Sampled::SplitSharedMemoryPlan);
    constexpr size_t smem_size = sample_size > short_size ? sample_size : short_size;
    static_assert(!small_k || sizeof(typename RaggedMedium<Config, threads>::SharedMemoryPlan) <= smem_size);
    static_assert(!small_k || sizeof(typename RaggedTiny<Config, threads>::SharedMemoryPlan) <= smem_size);
    auto kernel = topk_mid_persistent_kernel<Config, Sampled, Short>;
    KU_PPU_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    const uint32_t units = args.num_sms;
    int active = 0;
    KU_PPU_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, smem_size));
    if (active == 0) {
        if constexpr (small_k)
            run_topk_ragged_short<Config, threads>(args);
        else
            run_topk_narrow_short<Config>(args);
        return;
    }
    uint32_t blocks = min(args.batch_size, uint32_t(units * active) *
                          (small_k ? args.bf16.small_k_mid_persistent_waves : 1u));
    ku::launch_kernel(ku::KernelLaunchConfig {dim3(blocks), dim3(threads), smem_size, args.stream},
        kernel, args);
}

template<typename Kernel>
__launch_bounds__(Kernel::NUM_THREADS, 1)
__global__ void topk_cooperative_kernel(__grid_constant__ const TopkSelectArgs args) {
    Kernel::filter_split_devfunc(args);
    sail::cooperative_groups::this_grid().sync();
    if (blockIdx.y == 0)
        Kernel::template topk_select_kernel_devfunc<true>(args);
}

template<typename Config, uint32_t THREADS, uint32_t SAMPLE>
void run_topk_cooperative_select_impl(const TopkSelectArgs &input_args) {
    using Kernel = TopkSelectKernelBF16SampledLong<Config, THREADS, SAMPLE, 4>;
    auto kernel = topk_cooperative_kernel<Kernel>;
    constexpr size_t smem_size = sizeof(typename Kernel::SplitSharedMemoryPlan);
    KU_PPU_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    const uint32_t num_sm = input_args.num_sms;
    int active = 0;
    KU_PPU_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, Kernel::NUM_THREADS, smem_size));
    TopkSelectArgs args = input_args;
    args.ppu_split_count = min(PPU_TOPK_SPLIT_COUNT, (uint32_t)(num_sm * active) / args.batch_size);
    if (args.ppu_split_count < 2) {
        args.ppu_workspace = nullptr;
        args.ppu_split_count = 1;
        if (args.batch_size <= 16 && args.vocab_size >= 65536)
            return run_topk_single_select_impl<Config, 1024, 4096, 4>(args);
        return run_topk_single_select_impl<Config, 256, 2048>(args);
    }
    void *params[] = {&args};
    KU_PPU_CHECK(hggcLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
        dim3(args.batch_size, args.ppu_split_count), dim3(Kernel::NUM_THREADS), params, smem_size, args.stream));
}

template<typename Config>
void run_topk_sampled_long_select_kernel(const TopkSelectArgs &args) {
    if constexpr (Config::max_topk == 2048) {
        run_topk_single_select_impl<Config, 256, 2048>(args);
    } else {
        if (args.ppu_workspace != nullptr) {
            if (args.vocab_size >= 524288)
                run_topk_cooperative_select_impl<Config, 1024, 4096>(args);
            else
                run_topk_cooperative_select_impl<Config, 512, 2048>(args);
        } else if (args.batch_size <= 16 && args.vocab_size >= 65536)
            run_topk_single_select_impl<Config, 1024, 4096, 4>(args);
        else
            run_topk_single_select_impl<Config, 256, 2048>(args);
    }
}

}   // topk_select_bf16_normal
