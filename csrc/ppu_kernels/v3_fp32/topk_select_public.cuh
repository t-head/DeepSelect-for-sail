#pragma once

#include "topk_arch_traits.cuh"
#include "topk_select_common.cuh"

#include "ppu_kernels/compat_cub.cuh"
#include <kerutils/device/device.cuh>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"

namespace topk_select_fp32 {

constexpr uint64_t INVALID_PAIR = (uint64_t(0xff800000u) << 32) | uint32_t(INT_MAX);
constexpr uint32_t INVALID_KEY = 0u;
constexpr uint32_t NEG_ZERO_TAG = 0x80000000u;

__device__ __forceinline__ uint32_t encode_tagged_idx(uint32_t col, uint32_t bits) {
    return col | (bits == 0x80000000u ? NEG_ZERO_TAG : 0u);
}

__device__ __forceinline__ uint32_t raw_col(uint32_t tagged_idx) {
    return tagged_idx & 0x7fffffffu;
}

__device__ __forceinline__ uint32_t decode_float_bits(uint32_t key, uint32_t tagged_idx) {
    if (tagged_idx & NEG_ZERO_TAG) return 0x80000000u;
    return key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu);
}

using topk_select_common::Prefix;
using topk_select_common::block_prefix;
using topk_select_common::is_nan_bits;
using topk_select_common::key_from_bits;
using topk_select_common::census_key;
using ::warp_level_exclusive_prefix_sum;
using ::warp_level_exclusive_suffix_sum;

__device__ __forceinline__ void write_public_nan_sentinel(
    const TopkSelectArgs& args, uint32_t row, uint32_t out_index_bytes) {
    if (args.abort_when_nan_found) {
        if (threadIdx.x == 0) kerutils::trap();
        return;
    }
    if (out_index_bytes == 8u) {
        auto* out = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        write_nan_sentinel_cta<int64_t>(args, out);
    } else {
        auto* out = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        write_nan_sentinel_cta<int32_t>(args, out);
    }
}

template<PublicRowSpec Spec>
class TopkSelectKernelFP32 {
public:
    static constexpr uint32_t NUM_THREADS = Spec.threads;
    static constexpr uint32_t NUM_WARPS = NUM_THREADS / 32;
    static constexpr uint32_t MAX_TOPK = Spec.max_topk;
    static constexpr uint32_t NUM_ELEMS_PER_SEG = 512;
    static constexpr uint32_t NUM_ELEMS_PER_ROUND = Spec.elements_per_round;
    static constexpr uint32_t NUM_SEGS_PER_ROUND = NUM_ELEMS_PER_ROUND / NUM_ELEMS_PER_SEG;
    static constexpr uint32_t VECS_PER_ROUND = NUM_ELEMS_PER_ROUND / (NUM_THREADS * 4);
    static constexpr uint32_t NUM_ELEMS_IN_INIT_WINDOW = Spec.init_elements;
    static constexpr uint32_t NUM_INIT_SEGS = NUM_ELEMS_IN_INIT_WINDOW / NUM_ELEMS_PER_SEG;
    static constexpr uint32_t RECONSTRUCT_THRESHOLD = Spec.reconstruct_threshold;
    static constexpr uint32_t INIT_VECS_PER_THREAD = NUM_ELEMS_IN_INIT_WINDOW / (NUM_THREADS * 4);
    static constexpr uint32_t SURV_ITEMS = MAX_TOPK / NUM_THREADS;
    // Keep K <= 2048 single-buffered (<= 4 uint64/thread in registers during reconstruct)
    // and K = 4096 double-buffered to avoid high register pressure while staying <= 128 KiB.
    static constexpr uint32_t SURVIVOR_BUFS = MAX_TOPK <= 2048 ? 1u : 2u;
    static constexpr uint32_t TARGET_OCCUPANCY = (MAX_TOPK <= 2048 && NUM_THREADS == 512) ? 4u : 2u;

    static constexpr uint32_t NUM_RECONSTRUCT_BUCKETS = 256;

    using BlockRadixSortT = sail::cub::BlockRadixSort<uint32_t, NUM_THREADS,
        MAX_TOPK / NUM_THREADS, uint32_t, 4, true>;
    using BlockRadixSortTempStorageT = typename BlockRadixSortT::TempStorage;

    static constexpr uint32_t MIN_SORT_SLOTS =
        uint32_t((sizeof(BlockRadixSortTempStorageT) + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    static constexpr uint32_t RAW_EXTRA_SLOTS = RECONSTRUCT_THRESHOLD + NUM_ELEMS_PER_ROUND;
    static constexpr uint32_t NUM_EXTRA_SLOTS =
        RAW_EXTRA_SLOTS > MIN_SORT_SLOTS ? RAW_EXTRA_SLOTS : MIN_SORT_SLOTS;
    static constexpr uint32_t MERGE_EXTRA_SLOTS =
        (Spec.allow_split && 8192u > NUM_EXTRA_SLOTS) ? 8192u : NUM_EXTRA_SLOTS;

    static_assert(NUM_THREADS == 256 || NUM_THREADS == 512);
    static_assert(MAX_TOPK % NUM_THREADS == 0);
    static_assert(VECS_PER_ROUND == 1 || VECS_PER_ROUND == 2);
    static_assert(NUM_ELEMS_PER_ROUND == NUM_THREADS * 4 * VECS_PER_ROUND);
    static_assert(NUM_ELEMS_PER_ROUND % NUM_ELEMS_PER_SEG == 0);
    static_assert(NUM_ELEMS_IN_INIT_WINDOW >= MAX_TOPK);
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % (NUM_THREADS * 4) == 0);
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % NUM_ELEMS_PER_SEG == 0);
    static_assert(RECONSTRUCT_THRESHOLD >= MAX_TOPK);
    static_assert(MAX_TOPK + NUM_EXTRA_SLOTS <= 0xFFFFu);
    static_assert(MAX_TOPK + MERGE_EXTRA_SLOTS <= 0xFFFFu);

    struct InputLayout {
        uint32_t length, num_input_segs;

        __device__ void init(uint32_t n) {
            length = n;
            num_input_segs = (n + NUM_ELEMS_PER_SEG - 1) / NUM_ELEMS_PER_SEG;
        }

        // Permute only the initial window in fast mode. Sample MAX_TOPK scores from the
        // tail so ascending rows start with a high cutoff. Increase must see earlier ties first.
        template<bool DET_MODE>
        __device__ __forceinline__ uint32_t window_col(uint32_t col, uint32_t window) const {
            if constexpr (!DET_MODE) {
                if (length > window && col >= window - MAX_TOPK) return length - window + col;
            }
            return col;
        }
    };

    template<uint32_t ExtraSlots>
    struct SharedMemoryPlanBase {
        alignas(128) uint32_t surviving_keys[SURVIVOR_BUFS][MAX_TOPK];
        union {
            struct {
                alignas(128) uint32_t keys[ExtraSlots];
                alignas(128) uint32_t indices[ExtraSlots];
            } incoming;
            BlockRadixSortTempStorageT sort_temp;
        };
        alignas(128) uint32_t surviving_indices[SURVIVOR_BUFS][MAX_TOPK];
        // Contiguous 3x256 histograms: [0]=r0/even, [1]=odd, [2]=persistent surviving_msb_hist.
        alignas(16) uint32_t hist[3][NUM_RECONSTRUCT_BUCKETS];
        alignas(16) uint4 warp_stats[NUM_WARPS];
        uint32_t warp_cnt[NUM_WARPS];
        uint32_t reconstruct_pivot_bucket;
        uint32_t reconstruct_num_should_select;
        uint32_t surv_min;
        uint32_t surv_max;
        uint32_t global_min;
        uint32_t skip_bytes;
        uint32_t whole_bucket;
        uint32_t pivot_col;
        InputLayout layout;
    };
    using SharedMemoryPlanFP32 = SharedMemoryPlanBase<NUM_EXTRA_SLOTS>;
    using MergeSharedMemoryPlanFP32 = SharedMemoryPlanBase<MERGE_EXTRA_SLOTS>;

    static_assert(sizeof(BlockRadixSortTempStorageT) <= sizeof(uint32_t) * 2 * NUM_EXTRA_SLOTS);
    static_assert(sizeof(SharedMemoryPlanFP32) <= 128 * 1024);
    static_assert(sizeof(MergeSharedMemoryPlanFP32) <= 128 * 1024);

    struct EqGtPrefix {
        uint32_t start_pos_in_collector;
        uint32_t eq_quota;
        uint32_t total_gt;
        uint32_t total_eq;
    };
    struct PivotAndQuota { uint32_t pivot_key, start_pos_in_collector, eq_quota; };

    template<uint32_t ExtraSlots>
    static __device__ __forceinline__ void clear_surviving_msb_hist(SharedMemoryPlanBase<ExtraSlots>& smem) {
        const uint4 zero{0u, 0u, 0u, 0u};
        for (uint32_t i = threadIdx.x; i < NUM_RECONSTRUCT_BUCKETS / 4; i += NUM_THREADS) {
            reinterpret_cast<uint4*>(smem.hist[2])[i] = zero;
        }
        if (threadIdx.x == 0u) {
            smem.surv_min = 0xffffffffu;
            smem.surv_max = 0u;
            smem.pivot_col = 0xffffffffu;
        }
    }

    static __device__ __forceinline__ void warp_hist_add_all32(uint32_t* dst, bool match, uint32_t bin) {
        const uint32_t b = match ? bin : 256u;
        const uint32_t b0 = __shfl_sync(0xffffffffu, b, 0);
        if (b0 < 256u && __ballot_sync(0xffffffffu, b != b0) == 0u) {
            if ((threadIdx.x & 31u) == 0u) atomicAdd(dst + b0, 32u);
        } else if (match) {
            atomicAdd(dst + bin, 1u);
        }
    }

    static __device__ __forceinline__ EqGtPrefix compute_equal_quota_and_prefix(
        uint32_t cnt_gt, uint32_t cnt_eq, uint32_t topk, uint32_t* warp_cnt) {
        const uint32_t warp_idx = threadIdx.x >> 5;
        const uint32_t lane_idx = threadIdx.x & 31u;
        const uint32_t cnt_packed = (cnt_gt << 16) | cnt_eq;
        const uint32_t warp_total_packed = __reduce_add_sync(0xffffffffu, cnt_packed);
        if (lane_idx == 0) warp_cnt[warp_idx] = warp_total_packed;
        __syncthreads();

        const uint32_t off_lane_packed = warp_level_exclusive_prefix_sum(cnt_packed);
        const uint32_t stored_warp_packed = lane_idx < NUM_WARPS ? warp_cnt[lane_idx] : 0u;
        const uint32_t off_warp_packed = __reduce_add_sync(0xffffffffu, lane_idx < warp_idx ? stored_warp_packed : 0u);
        const uint32_t total_packed = __reduce_add_sync(0xffffffffu, stored_warp_packed);
        const uint32_t num_total_gt = total_packed >> 16;
        const uint32_t num_total_eq = total_packed & 0xffffu;
        const uint32_t num_total_eq_quota = topk - num_total_gt;
        const uint32_t off_packed = off_warp_packed + off_lane_packed;
        const uint32_t num_gt_before = off_packed >> 16;
        const uint32_t num_eq_before = off_packed & 0xffffu;
        const uint32_t eq_quota = num_total_eq_quota > num_eq_before ? num_total_eq_quota - num_eq_before : 0u;
        const uint32_t start_pos = num_gt_before + min(num_eq_before, num_total_eq_quota);
        return {start_pos, eq_quota, num_total_gt, num_total_eq};
    }

    template<uint32_t ExtraSlots>
    static __device__ __forceinline__ void find_col_bin_asc(
        SharedMemoryPlanBase<ExtraSlots>& smem, const uint32_t* histogram, uint32_t rank) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint4 lo = reinterpret_cast<const uint4*>(histogram)[lane * 2u];
        const uint4 hi = reinterpret_cast<const uint4*>(histogram)[lane * 2u + 1u];
        const uint32_t counts[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const uint32_t local_sum = (lo.x + lo.y) + (lo.z + lo.w) + (hi.x + hi.y) + (hi.z + hi.w);

        uint32_t pref[9];
        pref[0] = warp_level_exclusive_prefix_sum(local_sum);
        #pragma unroll
        for (int m = 0; m < 8; ++m) pref[m + 1] = pref[m] + counts[m];

        if (pref[0] < rank && rank <= pref[8]) {
            uint32_t j = 0u;
            #pragma unroll
            for (uint32_t m = 1u; m < 8u; ++m) j += uint32_t(pref[m] < rank);
            uint32_t b0 = (j & 1u) ? pref[1] : pref[0], b1 = (j & 1u) ? pref[3] : pref[2];
            uint32_t b2 = (j & 1u) ? pref[5] : pref[4], b3 = (j & 1u) ? pref[7] : pref[6];
            b0 = (j & 2u) ? b1 : b0;
            b2 = (j & 2u) ? b3 : b2;
            const uint32_t pref_j = (j & 4u) ? b2 : b0;
            if (threadIdx.x < 32u) {
                smem.reconstruct_pivot_bucket = lane * 8u + j;
                smem.reconstruct_num_should_select = rank - pref_j;
            }
        }
    }

    template<uint32_t ExtraSlots>
    static __device__ __forceinline__ void find_pivot_in_histogram(
        SharedMemoryPlanBase<ExtraSlots>& smem, const uint32_t* histogram, uint32_t rank) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint4 lo = reinterpret_cast<const uint4*>(histogram)[lane * 2u];
        const uint4 hi = reinterpret_cast<const uint4*>(histogram)[lane * 2u + 1u];
        const uint32_t counts[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const uint32_t local_sum = (lo.x + lo.y) + (lo.z + lo.w) + (hi.x + hi.y) + (hi.z + hi.w);

        uint32_t suffix[9];
        suffix[8] = warp_level_exclusive_suffix_sum(local_sum);
        #pragma unroll
        for (int m = 7; m >= 0; --m) suffix[m] = suffix[m + 1] + counts[m];

        bool whole = false;
        if (suffix[8] < rank && rank <= suffix[0]) {
            uint32_t j = 0u;
            #pragma unroll
            for (uint32_t m = 1u; m < 8u; ++m) j += uint32_t(suffix[m] >= rank);
            uint32_t b0 = (j & 1u) ? suffix[2] : suffix[1], b1 = (j & 1u) ? suffix[4] : suffix[3];
            uint32_t b2 = (j & 1u) ? suffix[6] : suffix[5], b3 = (j & 1u) ? suffix[8] : suffix[7];
            b0 = (j & 2u) ? b1 : b0;
            b2 = (j & 2u) ? b3 : b2;
            const uint32_t suffix_j_plus_1 = (j & 4u) ? b2 : b0;
            if (threadIdx.x < 32u) {
                smem.reconstruct_pivot_bucket = lane * 8u + j;
                smem.reconstruct_num_should_select = rank - suffix_j_plus_1;
            }
            uint32_t d0 = (j & 1u) ? suffix[1] : suffix[0], d1 = (j & 1u) ? suffix[3] : suffix[2];
            uint32_t d2 = (j & 1u) ? suffix[5] : suffix[4], d3 = (j & 1u) ? suffix[7] : suffix[6];
            d0 = (j & 2u) ? d1 : d0;
            d2 = (j & 2u) ? d3 : d2;
            const uint32_t suffix_j = (j & 4u) ? d2 : d0;
            whole = (rank == suffix_j);
        }
        const bool any_whole = __ballot_sync(0xffffffffu, whole) != 0u;
        if (threadIdx.x == 0u) smem.whole_bucket = any_whole;
    }

    template<uint32_t ExtraSlots, typename ForEach>
    static __device__ __forceinline__ uint32_t find_pivot_key(
        SharedMemoryPlanBase<ExtraSlots>& smem, uint32_t k, const ForEach& for_each) {
        const uint32_t r0_piv = smem.reconstruct_pivot_bucket;
        const uint32_t r0_sel = smem.reconstruct_num_should_select;
        if (threadIdx.x < NUM_RECONSTRUCT_BUCKETS / 4) {
            const uint4 h = reinterpret_cast<const uint4*>(smem.hist[0])[threadIdx.x];
            const uint32_t base = threadIdx.x * 4u;
            const auto upd = [&](uint32_t b, uint32_t cnt) {
                return b > r0_piv ? cnt : (b == r0_piv ? r0_sel : 0u);
            };
            reinterpret_cast<uint4*>(smem.hist[2])[threadIdx.x] = uint4{
                upd(base + 0u, h.x), upd(base + 1u, h.y), upd(base + 2u, h.z), upd(base + 3u, h.w)};
            reinterpret_cast<uint4*>(smem.hist[0])[threadIdx.x] = uint4{0u, 0u, 0u, 0u};
        }
        const uint32_t skip_bytes = smem.skip_bytes;
        if (skip_bytes == 4u) return smem.global_min;
        uint32_t prefix = r0_piv;
        uint32_t rank = r0_sel;
        uint32_t bytes = 1u;
        if (skip_bytes > 1u) {
            prefix = smem.global_min >> ((4u - skip_bytes) * 8u);
            rank = k;
            bytes = skip_bytes;
        }
        uint32_t h_idx = 1u;
        #pragma unroll 1
        for (uint32_t r = 1u; r < 4u; ++r) {
            if (smem.whole_bucket) break;
            if (r < skip_bytes) continue;
            uint32_t* dst = smem.hist[h_idx];
            for_each([&](uint32_t key) {
                if (key != INVALID_KEY && (key >> (32u - r * 8u)) == prefix) {
                    atomicAdd(dst + ((key >> (24u - r * 8u)) & 255u), 1u);
                }
            });
            if (h_idx == 0u && threadIdx.x < NUM_RECONSTRUCT_BUCKETS / 4) {
                reinterpret_cast<uint4*>(smem.hist[1])[threadIdx.x] = uint4{0u, 0u, 0u, 0u};
            }
            __syncthreads();
            find_pivot_in_histogram(smem, dst, rank);
            __syncthreads();
            prefix = (prefix << 8) | smem.reconstruct_pivot_bucket;
            rank = smem.reconstruct_num_should_select;
            ++bytes;
            h_idx ^= 1u;
        }
        return prefix << ((4u - bytes) * 8u);
    }

    static __device__ __forceinline__ bool select_key(uint32_t key, uint32_t pivot, uint32_t& quota) {
        if (key == INVALID_KEY) return false;
        const bool equal = key == pivot && quota != 0u;
        quota -= equal;
        return key > pivot || equal;
    }

    static __device__ __forceinline__ uint4 load_vec4(
        const uint32_t* input, uint32_t col, uint32_t length, bool aligned) {
        if (aligned && col + 3 < length) return *reinterpret_cast<const uint4*>(input + col);
        constexpr uint32_t neg_inf = 0xff800000u;
        return uint4{
            col + 0 < length ? input[col + 0] : neg_inf,
            col + 1 < length ? input[col + 1] : neg_inf,
            col + 2 < length ? input[col + 2] : neg_inf,
            col + 3 < length ? input[col + 3] : neg_inf,
        };
    }

    template<bool DET_MODE>
    static __device__ __forceinline__ uint32_t load_init_to_incoming(
        SharedMemoryPlanFP32& smem, const uint32_t* input, const InputLayout& layout,
        bool aligned, bool& have_nan) {
        const uint32_t init_elems = min(layout.length, NUM_ELEMS_IN_INIT_WINDOW);
        #pragma unroll
        for (uint32_t v = 0; v < INIT_VECS_PER_THREAD; ++v) {
            const uint32_t elem_base = (v * NUM_THREADS + threadIdx.x) * 4;
            const uint32_t seg = elem_base / NUM_ELEMS_PER_SEG;
            if (seg < layout.num_input_segs) {
                const uint32_t col = layout.template window_col<DET_MODE>(elem_base, NUM_ELEMS_IN_INIT_WINDOW);
                const uint4 word = load_vec4(input, col, layout.length, aligned);
                const uint32_t vals[4]{word.x, word.y, word.z, word.w};
                #pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    const uint32_t slot = elem_base + e;
                    if (slot < init_elems) {
                        const bool valid = (col + e) < layout.length;
                        if (valid) {
                            have_nan |= is_nan_bits(vals[e]);
                            smem.incoming.keys[slot] = census_key(vals[e]);
                            smem.incoming.indices[slot] = encode_tagged_idx(col + e, vals[e]);
                        } else {
                            smem.incoming.keys[slot] = INVALID_KEY;
                            smem.incoming.indices[slot] = uint32_t(INT_MAX);
                        }
                    }
                }
            }
        }
        return init_elems;
    }

    // Parameterized wide initial sampling prefilter for all large K >= 1024 (K=1024, 2048, 4096).
    // Scans 8 * MAX_TOPK elements via a 4096-bin 12-bit histogram in incoming.keys, then
    // compacts the top >= b_piv candidates (when <= NUM_EXTRA_SLOTS) so initial threshold jumps to ~top 1/8.
    static constexpr uint32_t PREFILTER_SEGS = (8u * MAX_TOPK) / NUM_ELEMS_PER_SEG;
    static constexpr uint32_t PREFILTER_BINS = 4096u;
    static constexpr uint32_t PREFILTER_SHIFT = 20u;

    static __device__ __forceinline__ void warp_hist_add_all32_4096(uint32_t* dst, uint32_t bin) {
        const uint32_t b0 = __shfl_sync(0xffffffffu, bin, 0);
        if (__ballot_sync(0xffffffffu, bin != b0) == 0u) {
            if ((threadIdx.x & 31u) == 0u) atomicAdd(dst + b0, 32u);
        } else {
            atomicAdd(dst + bin, 1u);
        }
    }

    template<bool DET_MODE>
    static __device__ __forceinline__ uint32_t try_prefilter_init(
        SharedMemoryPlanFP32& smem, const uint32_t* input, uint32_t topk,
        bool aligned, bool& have_nan) {
        constexpr uint32_t WINDOW = PREFILTER_SEGS * NUM_ELEMS_PER_SEG;
        constexpr uint32_t PREFILTER_STEPS = WINDOW / (NUM_THREADS * 4u);
        const auto sample_col = [&](uint32_t step) {
            return smem.layout.template window_col<DET_MODE>((step * NUM_THREADS + threadIdx.x) * 4u, WINDOW);
        };

        const uint4 zero{0u, 0u, 0u, 0u};
        for (uint32_t i = threadIdx.x; i < PREFILTER_BINS / 4u; i += NUM_THREADS) {
            reinterpret_cast<uint4*>(smem.incoming.keys)[i] = zero;
        }
        __syncthreads();

        bool pre_nan = false;
        #pragma unroll 1
        for (uint32_t step = 0u; step < PREFILTER_STEPS; ++step) {
            const uint32_t col = sample_col(step);
            const uint4 w = load_vec4(input, col, smem.layout.length, aligned);
            pre_nan |= is_nan_bits(w.x) || is_nan_bits(w.y) || is_nan_bits(w.z) || is_nan_bits(w.w);
            warp_hist_add_all32_4096(smem.incoming.keys, census_key(w.x) >> PREFILTER_SHIFT);
            warp_hist_add_all32_4096(smem.incoming.keys, census_key(w.y) >> PREFILTER_SHIFT);
            warp_hist_add_all32_4096(smem.incoming.keys, census_key(w.z) >> PREFILTER_SHIFT);
            warp_hist_add_all32_4096(smem.incoming.keys, census_key(w.w) >> PREFILTER_SHIFT);
        }
        if (__syncthreads_or(pre_nan)) {
            have_nan = true;
            return 0xffffffffu;
        }

        if (threadIdx.x < NUM_RECONSTRUCT_BUCKETS) {
            const uint32_t base4 = threadIdx.x * 4u;
            const uint4 a = reinterpret_cast<const uint4*>(smem.incoming.keys)[base4 + 0u];
            const uint4 b = reinterpret_cast<const uint4*>(smem.incoming.keys)[base4 + 1u];
            const uint4 c = reinterpret_cast<const uint4*>(smem.incoming.keys)[base4 + 2u];
            const uint4 d = reinterpret_cast<const uint4*>(smem.incoming.keys)[base4 + 3u];
            smem.hist[0][threadIdx.x] =
                (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w) +
                (c.x + c.y + c.z + c.w) + (d.x + d.y + d.z + d.w);
        }
        __syncthreads();

        find_pivot_in_histogram(smem, smem.hist[0], topk);
        __syncthreads();

        if (threadIdx.x == 0u) {
            const uint32_t c_piv = smem.reconstruct_pivot_bucket;
            const uint32_t c_rank = smem.reconstruct_num_should_select;
            uint32_t fine_cum = 0u;
            uint32_t b_piv = c_piv * 16u;
            #pragma unroll 1
            for (int f = 15; f >= 0; --f) {
                fine_cum += smem.incoming.keys[c_piv * 16u + uint32_t(f)];
                if (fine_cum >= c_rank) {
                    b_piv = c_piv * 16u + uint32_t(f);
                    break;
                }
            }
            smem.reconstruct_pivot_bucket = b_piv;
            smem.reconstruct_num_should_select = (topk - c_rank) + fine_cum;
        }
        __syncthreads();

        const uint32_t b_piv = smem.reconstruct_pivot_bucket;
        const uint32_t total_ge = smem.reconstruct_num_should_select;
        if (total_ge < topk || total_ge > NUM_EXTRA_SLOTS) return 0u;

        const uint32_t key_lb = b_piv << PREFILTER_SHIFT;
        uint32_t out_count = 0u;
        #pragma unroll 1
        for (uint32_t step = 0u; step < PREFILTER_STEPS; ++step) {
            const uint32_t col = sample_col(step);
            const uint4 w = load_vec4(input, col, smem.layout.length, aligned);
            const uint32_t k0 = census_key(w.x), k1 = census_key(w.y);
            const uint32_t k2 = census_key(w.z), k3 = census_key(w.w);
            const uint32_t hits =
                (uint32_t(k0 >= key_lb) << 0) | (uint32_t(k1 >= key_lb) << 1) |
                (uint32_t(k2 >= key_lb) << 2) | (uint32_t(k3 >= key_lb) << 3);
            if (!__syncthreads_or(hits != 0u)) continue;
            const Prefix prefix = block_prefix<false>(smem.warp_cnt, __popc(hits));
            uint32_t out = out_count + prefix.exclusive;
            if (hits & 0x01u) { smem.incoming.keys[out] = k0; smem.incoming.indices[out] = encode_tagged_idx(col + 0u, w.x); ++out; }
            if (hits & 0x02u) { smem.incoming.keys[out] = k1; smem.incoming.indices[out] = encode_tagged_idx(col + 1u, w.y); ++out; }
            if (hits & 0x04u) { smem.incoming.keys[out] = k2; smem.incoming.indices[out] = encode_tagged_idx(col + 2u, w.z); ++out; }
            if (hits & 0x08u) { smem.incoming.keys[out] = k3; smem.incoming.indices[out] = encode_tagged_idx(col + 3u, w.w); ++out; }
            __syncthreads();
            out_count += prefix.total;
        }
        return out_count;
    }

    template<bool ALLOW_DIRECT, uint32_t ExtraSlots, bool DET_MODE = true>
    static __device__ __forceinline__ uint32_t reconstruct(
        SharedMemoryPlanBase<ExtraSlots>& smem, uint32_t extra, uint32_t k,
        uint32_t& survivor_buf, bool direct_out = false,
        const TopkSelectArgs* direct_args = nullptr, uint32_t direct_row = 0u,
        uint32_t direct_out_index_bytes = 4u, bool det = false) {
        const uint32_t extra_rounds = (extra + NUM_THREADS - 1u) / NUM_THREADS;
        const uint32_t lane_idx = threadIdx.x & 31u;

        // Copy persistent surviving_msb_hist (hist[2]) into hist[0] and clear hist[1].
        if (threadIdx.x < NUM_RECONSTRUCT_BUCKETS / 4) {
            reinterpret_cast<uint4*>(smem.hist[0])[threadIdx.x] =
                reinterpret_cast<const uint4*>(smem.hist[2])[threadIdx.x];
            reinterpret_cast<uint4*>(smem.hist[1])[threadIdx.x] = uint4{0u, 0u, 0u, 0u};
        }
        __syncthreads();

        // Single pass over incoming.keys[0..extra-1] ONLY (32-bit SoA): MSB hist + min/max.
        uint32_t t_min = 0xffffffffu, t_max = 0u;
        #pragma unroll 1
        for (uint32_t step = 0; step < extra_rounds; ++step) {
            const uint32_t i = step * NUM_THREADS + threadIdx.x;
            const uint32_t key = i < extra ? smem.incoming.keys[i] : INVALID_KEY;
            const bool valid = key != INVALID_KEY;
            uint32_t b = 256u;
            if (valid) {
                t_min = min(t_min, key);
                t_max = max(t_max, key);
                b = key >> 24;
            }
            warp_hist_add_all32(smem.hist[0], valid, b);
        }

        const uint32_t w_min = __reduce_min_sync(0xffffffffu, t_min);
        const uint32_t w_max = __reduce_max_sync(0xffffffffu, t_max);
        if (lane_idx == 0u) {
            smem.warp_stats[threadIdx.x >> 5] = uint4{w_min, w_max, 0u, 0u};
        }
        __syncthreads();

        // Cache 32-bit surviving keys in registers (half the VGPRs of uint64 pairs!) while finding r=0 pivot.
        uint32_t surv_keys_reg[SURVIVOR_BUFS == 1 ? SURV_ITEMS : 1];
        if constexpr (SURVIVOR_BUFS == 1) {
            #pragma unroll
            for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                surv_keys_reg[j] = smem.surviving_keys[0][threadIdx.x + j * NUM_THREADS];
            }
        }
        find_pivot_in_histogram(smem, smem.hist[0], k);
        const uint4 st = lane_idx < NUM_WARPS
            ? smem.warp_stats[lane_idx]
            : uint4{0xffffffffu, 0u, 0u, 0u};
        const uint32_t g_min = min(smem.surv_min, __reduce_min_sync(0xffffffffu, st.x));
        const uint32_t g_max = max(smem.surv_max, __reduce_max_sync(0xffffffffu, st.y));
        if (threadIdx.x == 0u) {
            const uint32_t g_diff = g_min ^ g_max;
            const uint32_t sb = g_diff == 0u ? 4u : (uint32_t(__clz(g_diff)) >> 3);
            smem.global_min = g_min;
            smem.surv_max = g_max;
            smem.skip_bytes = sb;
            if (sb == 4u) smem.whole_bucket = 1u;
        }
        __syncthreads();

        auto for_each_key = [&](const auto& fn) {
            if constexpr (SURVIVOR_BUFS == 1) {
                #pragma unroll
                for (uint32_t j = 0; j < SURV_ITEMS; ++j) fn(surv_keys_reg[j]);
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                    fn(smem.surviving_keys[survivor_buf][threadIdx.x + j * NUM_THREADS]);
                }
            }
            for (uint32_t i = threadIdx.x; i < extra; i += NUM_THREADS) {
                fn(smem.incoming.keys[i]);
            }
        };

        const uint32_t pivot_key = find_pivot_key(smem, k, for_each_key);

        // Count gt/eq on 32-bit keys only.
        uint32_t gt = 0u, eq = 0u;
        for_each_key([&](uint32_t key) {
            if (key != INVALID_KEY) {
                gt += key > pivot_key;
                eq += key == pivot_key;
            }
        });
        // Load surviving indices into registers BEFORE compute_equal_quota_and_prefix's __syncthreads()
        // so in-place SURVIVOR_BUFS == 1 compaction writes have zero data races and zero extra barriers.
        uint32_t surv_idx_reg[SURVIVOR_BUFS == 1 ? SURV_ITEMS : 1];
        if constexpr (SURVIVOR_BUFS == 1) {
            #pragma unroll
            for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                surv_idx_reg[j] = smem.surviving_indices[0][threadIdx.x + j * NUM_THREADS];
            }
        }
        int64_t direct_offset = 0;
        if constexpr (ALLOW_DIRECT) {
            if (direct_out && direct_args->output_idx_offset) {
                direct_offset = int64_t(direct_args->output_idx_offset[direct_row]);
            }
        }
        const auto quotas = compute_equal_quota_and_prefix(gt, eq, k, smem.warp_cnt);
        uint32_t out = quotas.start_pos_in_collector, quota = quotas.eq_quota;
        const uint32_t dst_buf = SURVIVOR_BUFS == 1 ? 0u : (survivor_buf ^ 1u);

        uint32_t det_col_cutoff = 0xffffffffu;
        if constexpr (DET_MODE) {
            if (det) {
                auto for_each_pair = [&](const auto& fn) {
                    if constexpr (SURVIVOR_BUFS == 1) {
                        #pragma unroll
                        for (uint32_t j = 0; j < SURV_ITEMS; ++j) fn(surv_keys_reg[j], surv_idx_reg[j]);
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                            const uint32_t slot = threadIdx.x + j * NUM_THREADS;
                            fn(smem.surviving_keys[survivor_buf][slot], smem.surviving_indices[survivor_buf][slot]);
                        }
                    }
                    for (uint32_t i = threadIdx.x; i < extra; i += NUM_THREADS) {
                        fn(smem.incoming.keys[i], smem.incoming.indices[i]);
                    }
                };
                const uint32_t needed_eq = k - quotas.total_gt;
                if (quotas.total_eq > needed_eq) {
                    uint32_t max_eq_col = 0u;
                    for_each_pair([&](uint32_t key, uint32_t tidx) {
                        if (key == pivot_key) max_eq_col = max(max_eq_col, raw_col(tidx));
                    });
                    const uint32_t w_mcol = __reduce_max_sync(0xffffffffu, max_eq_col);
                    if (lane_idx == 0u) smem.warp_stats[threadIdx.x >> 5].x = w_mcol;
                    __syncthreads();
                    const uint32_t g_mcol = __reduce_max_sync(
                        0xffffffffu, lane_idx < NUM_WARPS ? smem.warp_stats[lane_idx].x : 0u);
                    const uint32_t start_byte = g_mcol >= (1u << 24) ? 0u : 1u;
                    uint32_t col_prefix = 0u;
                    uint32_t rem_rank = needed_eq;
                    #pragma unroll 1
                    for (uint32_t r = start_byte; r < 4u; ++r) {
                        if (threadIdx.x < NUM_RECONSTRUCT_BUCKETS / 4) {
                            reinterpret_cast<uint4*>(smem.hist[0])[threadIdx.x] = uint4{0u, 0u, 0u, 0u};
                        }
                        __syncthreads();
                        const uint32_t shift = (3u - r) * 8u;
                        for_each_pair([&](uint32_t key, uint32_t tidx) {
                            if (key == pivot_key) {
                                const uint32_t c = raw_col(tidx);
                                if (r == start_byte || (c >> (shift + 8u)) == col_prefix) {
                                    atomicAdd(smem.hist[0] + ((c >> shift) & 255u), 1u);
                                }
                            }
                        });
                        __syncthreads();
                        find_col_bin_asc(smem, smem.hist[0], rem_rank);
                        __syncthreads();
                        col_prefix = (col_prefix << 8) | smem.reconstruct_pivot_bucket;
                        rem_rank = smem.reconstruct_num_should_select;
                    }
                    det_col_cutoff = col_prefix;
                    if (threadIdx.x == 0u) smem.pivot_col = det_col_cutoff;
                    uint32_t my_sel = 0u;
                    for_each_pair([&](uint32_t key, uint32_t tidx) {
                        if (key != INVALID_KEY && (key > pivot_key || (key == pivot_key && raw_col(tidx) <= det_col_cutoff))) {
                            ++my_sel;
                        }
                    });
                    out = block_prefix<false>(smem.warp_cnt, my_sel).exclusive;
                } else {
                    uint32_t max_eq_col = 0u;
                    for_each_pair([&](uint32_t key, uint32_t tidx) {
                        if (key == pivot_key) max_eq_col = max(max_eq_col, raw_col(tidx));
                    });
                    const uint32_t w_mcol = __reduce_max_sync(0xffffffffu, max_eq_col);
                    if (lane_idx == 0u) smem.warp_stats[threadIdx.x >> 5].x = w_mcol;
                    __syncthreads();
                    const uint32_t g_mcol = __reduce_max_sync(
                        0xffffffffu, lane_idx < NUM_WARPS ? smem.warp_stats[lane_idx].x : 0u);
                    if (threadIdx.x == 0u) smem.pivot_col = quotas.total_eq ? g_mcol : 0xffffffffu;
                }
            }
        }

        auto accept_pair = [&](uint32_t key, uint32_t tidx) -> bool {
            if constexpr (DET_MODE) {
                if (det) {
                    return key != INVALID_KEY &&
                        (key > pivot_key || (key == pivot_key && raw_col(tidx) <= det_col_cutoff));
                }
            }
            return select_key(key, pivot_key, quota);
        };

        if constexpr (ALLOW_DIRECT) {
            if (direct_out) {
                auto emit_direct = [&](uint32_t key, uint32_t tagged_idx) {
                    if (accept_pair(key, tagged_idx)) {
                        const int64_t val = int64_t(raw_col(tagged_idx)) + direct_offset;
                        if (direct_out_index_bytes == 8u) {
                            (static_cast<int64_t*>(direct_args->output_index) +
                             uint64_t(direct_row) * direct_args->stride_output_index_batch)[out++] = val;
                        } else {
                            (static_cast<int32_t*>(direct_args->output_index) +
                             uint64_t(direct_row) * direct_args->stride_output_index_batch)[out++] = int32_t(val);
                        }
                    }
                };
                if constexpr (SURVIVOR_BUFS == 1) {
                    #pragma unroll
                    for (uint32_t j = 0; j < SURV_ITEMS; ++j) emit_direct(surv_keys_reg[j], surv_idx_reg[j]);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                        const uint32_t slot = threadIdx.x + j * NUM_THREADS;
                        emit_direct(smem.surviving_keys[survivor_buf][slot], smem.surviving_indices[survivor_buf][slot]);
                    }
                }
                for (uint32_t i = threadIdx.x; i < extra; i += NUM_THREADS) {
                    emit_direct(smem.incoming.keys[i], smem.incoming.indices[i]);
                }
                return pivot_key;
            }
        }

        if constexpr (SURVIVOR_BUFS == 1) {
            #pragma unroll
            for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                if (accept_pair(surv_keys_reg[j], surv_idx_reg[j])) {
                    smem.surviving_keys[0][out] = surv_keys_reg[j];
                    smem.surviving_indices[0][out] = surv_idx_reg[j];
                    ++out;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                const uint32_t slot = threadIdx.x + j * NUM_THREADS;
                const uint32_t key = smem.surviving_keys[survivor_buf][slot];
                const uint32_t tidx = smem.surviving_indices[survivor_buf][slot];
                if (accept_pair(key, tidx)) {
                    smem.surviving_keys[dst_buf][out] = key;
                    smem.surviving_indices[dst_buf][out] = tidx;
                    ++out;
                }
            }
        }
        for (uint32_t i = threadIdx.x; i < extra; i += NUM_THREADS) {
            const uint32_t key = smem.incoming.keys[i];
            const uint32_t tidx = smem.incoming.indices[i];
            if (accept_pair(key, tidx)) {
                smem.surviving_keys[dst_buf][out] = key;
                smem.surviving_indices[dst_buf][out] = tidx;
                ++out;
            }
        }
        if (threadIdx.x == 0u) smem.surv_min = max(smem.global_min, pivot_key);
        __syncthreads();
        survivor_buf = dst_buf;
        return pivot_key;
    }

    template<typename OutIdx, uint32_t ExtraSlots>
    static __device__ __forceinline__ void write_unordered_typed(
        const SharedMemoryPlanBase<ExtraSlots>& smem, const TopkSelectArgs& args, uint32_t row,
        uint32_t count, uint32_t survivor_buf, int64_t offset, uint32_t fill_bits, uint32_t* out_val) {
        auto* out_idx = static_cast<OutIdx*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        const OutIdx oob_idx = static_cast<OutIdx>(args.idx_oob_fill_value);
        for (uint32_t i = threadIdx.x; i < args.topk; i += NUM_THREADS) {
            if (i < count) {
                const uint32_t tidx = smem.surviving_indices[survivor_buf][i];
                out_idx[i] = static_cast<OutIdx>(int64_t(raw_col(tidx)) + offset);
                if (out_val) out_val[i] = decode_float_bits(smem.surviving_keys[survivor_buf][i], tidx);
            } else {
                out_idx[i] = oob_idx;
                if (out_val) out_val[i] = fill_bits;
            }
        }
    }

    template<typename OutIdx, uint32_t ExtraSlots>
    static __device__ __forceinline__ void write_sorted_typed(
        const SharedMemoryPlanBase<ExtraSlots>& smem, const TopkSelectArgs& args, uint32_t row,
        uint32_t count, uint32_t survivor_buf, int64_t offset, uint32_t fill_bits, uint32_t* out_val,
        const uint32_t (&slots)[SURV_ITEMS]) {
        auto* out_idx = static_cast<OutIdx*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        const OutIdx oob_idx = static_cast<OutIdx>(args.idx_oob_fill_value);
        #pragma unroll
        for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
            const uint32_t i = threadIdx.x * SURV_ITEMS + j;
            if (i < args.topk) {
                if (i < count) {
                    const uint32_t s = slots[j];
                    const uint32_t tidx = smem.surviving_indices[survivor_buf][s];
                    out_idx[i] = static_cast<OutIdx>(int64_t(raw_col(tidx)) + offset);
                    if (out_val) out_val[i] = decode_float_bits(smem.surviving_keys[survivor_buf][s], tidx);
                } else {
                    out_idx[i] = oob_idx;
                    if (out_val) out_val[i] = fill_bits;
                }
            }
        }
    }

    template<uint32_t ExtraSlots, bool DET_MODE = true>
    static __device__ __forceinline__ void write_public_outputs(
        SharedMemoryPlanBase<ExtraSlots>& smem, const TopkSelectArgs& args, uint32_t row,
        uint32_t count, uint32_t survivor_buf, uint32_t out_index_bytes) {
        const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
        const uint32_t fill_bits = __float_as_uint(args.value_oob_fill_value);
        auto* out_val = args.return_value
            ? static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch
            : nullptr;
        constexpr bool det = DET_MODE;
        const bool sort_idx = args.sorted_index || det;
        if (!args.sorted_value && !sort_idx) {
            if (out_index_bytes == 8u) {
                write_unordered_typed<int64_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val);
            } else {
                write_unordered_typed<int32_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val);
            }
            return;
        }
        const bool sort_by_value = args.sorted_value;
        if constexpr (MAX_TOPK <= 512 && NUM_THREADS == 512 && SURV_ITEMS == 1) {
            static_assert(ExtraSlots >= 2560u);
            const uint32_t tid = threadIdx.x;
            const bool valid = tid < count;
            if (!sort_by_value && count > 64u && args.vocab_size <= 262144u) {
                // Straight-line 1-item/thread 10+8 radix sort on (col << 9) | slot inside smem.incoming.
                const uint32_t lane = tid & 31u, warp = tid >> 5;
                const uint32_t lm = (1u << lane) - 1u;
                uint32_t* h0 = smem.incoming.keys;
                uint32_t* wsum = smem.incoming.keys + 1024u;
                uint8_t* wh = reinterpret_cast<uint8_t*>(smem.incoming.keys + 1056u);
                uint32_t* buf1 = smem.incoming.indices;
                uint16_t* wo16 = reinterpret_cast<uint16_t*>(smem.incoming.indices + 512u);
                h0[tid] = 0u;
                h0[tid + 512u] = 0u;
                reinterpret_cast<uint32_t*>(wh)[tid] = 0u;
                reinterpret_cast<uint32_t*>(wh)[tid + 512u] = 0u;
                __syncthreads();
                const uint32_t col = valid ? raw_col(smem.surviving_indices[survivor_buf][tid]) : 0u;
                const uint32_t entry = (col << 9) | tid;
                const uint32_t d0 = col & 1023u;
                const uint32_t loc0 = valid ? atomicAdd(&h0[d0], 1u) : 0u;
                __syncthreads();
                const uint32_t c0 = h0[2u * tid], c1 = h0[2u * tid + 1u], tot0 = c0 + c1;
                const uint32_t inc0 = warp_level_inclusive_prefix_sum(tot0);
                if (lane == 31u) wsum[warp] = inc0;
                __syncthreads();
                const uint32_t wv0 = lane < 16u ? wsum[lane] : 0u;
                const uint32_t ex0 = __reduce_add_sync(0xffffffffu, lane < warp ? wv0 : 0u) + inc0 - tot0;
                h0[2u * tid] = ex0;
                h0[2u * tid + 1u] = ex0 + c0;
                __syncthreads();
                if (valid) buf1[h0[d0] + loc0] = entry;
                __syncthreads();
                const uint32_t v1 = valid ? buf1[tid] : 0u;
                const uint32_t d1 = (v1 >> 19) & 255u;
                const uint32_t m = __match_any_sync(0xffffffffu, valid ? d1 : 0xffffffffu);
                const uint32_t eq = valid ? m : 0u;
                const uint32_t rk = uint32_t(__popc(eq & lm));
                if (valid && rk == 0u) wh[warp * 256u + d1] = uint8_t(__popc(eq));
                __syncthreads();
                uint8_t cs[16];
                uint32_t tot1 = 0u, inc1 = 0u;
                if (tid < 256u) {
                    #pragma unroll
                    for (uint32_t p = 0u; p < 16u; ++p) { const uint8_t c = wh[p * 256u + tid]; cs[p] = c; tot1 += c; }
                    inc1 = warp_level_inclusive_prefix_sum(tot1);
                    if (lane == 31u) wsum[warp] = inc1;
                }
                __syncthreads();
                if (tid < 256u) {
                    const uint32_t wv1 = lane < 8u ? wsum[lane] : 0u;
                    uint32_t cur = __reduce_add_sync(0xffffffffu, lane < warp ? wv1 : 0u) + inc1 - tot1;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 16u; ++p) { wo16[p * 256u + tid] = uint16_t(cur); cur += cs[p]; }
                }
                __syncthreads();
                if (valid) h0[wo16[warp * 256u + d1] + rk] = v1;
                __syncthreads();
                if (tid < args.topk) {
                    if (tid < count) {
                        const uint32_t e = h0[tid];
                        const uint32_t scol = e >> 9;
                        const uint32_t sslot = e & 511u;
                        if (out_index_bytes == 8u) {
                            auto* out_idx = static_cast<int64_t*>(args.output_index)
                                + uint64_t(row) * args.stride_output_index_batch;
                            out_idx[tid] = int64_t(scol) + offset;
                        } else {
                            auto* out_idx = static_cast<int32_t*>(args.output_index)
                                + uint64_t(row) * args.stride_output_index_batch;
                            out_idx[tid] = int32_t(int64_t(scol) + offset);
                        }
                        if (out_val) {
                            out_val[tid] = decode_float_bits(
                                smem.surviving_keys[survivor_buf][sslot],
                                smem.surviving_indices[survivor_buf][sslot]);
                        }
                    } else {
                        if (out_index_bytes == 8u) {
                            auto* out_idx = static_cast<int64_t*>(args.output_index)
                                + uint64_t(row) * args.stride_output_index_batch;
                            out_idx[tid] = int64_t(args.idx_oob_fill_value);
                        } else {
                            auto* out_idx = static_cast<int32_t*>(args.output_index)
                                + uint64_t(row) * args.stride_output_index_batch;
                            out_idx[tid] = int32_t(args.idx_oob_fill_value);
                        }
                        if (out_val) out_val[tid] = fill_bits;
                    }
                }
                return;
            }
            const uint32_t pow2 = (count <= 32u) ? 32u : (1u << (32u - __clz(count - 1u)));
            uint32_t tidx = valid ? smem.surviving_indices[survivor_buf][tid] : 0x7fffffffu;
            uint32_t key = valid ? smem.surviving_keys[survivor_buf][tid] : 0u;
            auto peer_better = [&](uint32_t p_key, uint32_t p_tidx) -> bool {
                const uint32_t c = raw_col(tidx);
                const uint32_t pc = raw_col(p_tidx);
                if (sort_by_value) {
                    const bool me_v = (tidx != 0x7fffffffu);
                    const bool p_v = (p_tidx != 0x7fffffffu);
                    if (me_v != p_v) return p_v;
                    if (p_key != key) return p_key > key;
                    return pc < c;
                }
                return pc < c;
            };
            if (pow2 == 32u) {
                if (tid < 32u) {
                    #pragma unroll 1
                    for (uint32_t size = 2u; size <= 32u; size <<= 1) {
                        const bool dir_asc = (tid & size) == 0u;
                        #pragma unroll 1
                        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                            const uint32_t p_key = __shfl_xor_sync(0xffffffffu, key, stride);
                            const uint32_t p_tidx = __shfl_xor_sync(0xffffffffu, tidx, stride);
                            const bool want_better = ((tid & stride) == 0u) == dir_asc;
                            if (want_better ? peer_better(p_key, p_tidx) : !peer_better(p_key, p_tidx)) {
                                key = p_key;
                                tidx = p_tidx;
                            }
                        }
                    }
                }
            } else {
                uint32_t sbuf = 0u;
                #pragma unroll 1
                for (uint32_t size = 2u; size <= pow2; size <<= 1) {
                    const bool dir_asc = (tid & size) == 0u;
                    #pragma unroll 1
                    for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                        uint32_t p_key = 0u, p_tidx = 0x7fffffffu;
                        if (stride < 32u) {
                            p_key = __shfl_xor_sync(0xffffffffu, key, stride);
                            p_tidx = __shfl_xor_sync(0xffffffffu, tidx, stride);
                        } else {
                            const uint32_t boff = sbuf * 512u;
                            if (tid < pow2) {
                                smem.incoming.keys[boff + tid] = key;
                                smem.incoming.indices[boff + tid] = tidx;
                            }
                            __syncthreads();
                            if (tid < pow2) {
                                const uint32_t peer = boff + (tid ^ stride);
                                p_key = smem.incoming.keys[peer];
                                p_tidx = smem.incoming.indices[peer];
                            }
                            sbuf ^= 1u;
                        }
                        if (tid < pow2) {
                            const bool want_better = ((tid & stride) == 0u) == dir_asc;
                            if (want_better ? peer_better(p_key, p_tidx) : !peer_better(p_key, p_tidx)) {
                                key = p_key;
                                tidx = p_tidx;
                            }
                        }
                    }
                }
            }
            if (tid < args.topk) {
                if (tid < count) {
                    const uint32_t col = raw_col(tidx);
                    if (out_index_bytes == 8u) {
                        auto* out_idx = static_cast<int64_t*>(args.output_index)
                            + uint64_t(row) * args.stride_output_index_batch;
                        out_idx[tid] = int64_t(col) + offset;
                    } else {
                        auto* out_idx = static_cast<int32_t*>(args.output_index)
                            + uint64_t(row) * args.stride_output_index_batch;
                        out_idx[tid] = int32_t(int64_t(col) + offset);
                    }
                    if (out_val) out_val[tid] = decode_float_bits(key, tidx);
                } else {
                    if (out_index_bytes == 8u) {
                        auto* out_idx = static_cast<int64_t*>(args.output_index)
                            + uint64_t(row) * args.stride_output_index_batch;
                        out_idx[tid] = int64_t(args.idx_oob_fill_value);
                    } else {
                        auto* out_idx = static_cast<int32_t*>(args.output_index)
                            + uint64_t(row) * args.stride_output_index_batch;
                        out_idx[tid] = int32_t(args.idx_oob_fill_value);
                    }
                    if (out_val) out_val[tid] = fill_bits;
                }
            }
            return;
        } else {
        uint32_t keys[SURV_ITEMS], slots[SURV_ITEMS];
        // Single BlockRadixSortT call site keeps VGPR <= 64 (0 stack spill) across all PublicRowSpec.
        int stage = 0;
        #pragma unroll 1
        while (true) {
            const bool by_key = (stage == 0) ? sort_by_value : (stage == 2);
            int end_bit = 32;
            if (by_key) {
                #pragma unroll
                for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                    const uint32_t s = (stage == 2) ? slots[j] : (threadIdx.x * SURV_ITEMS + j);
                    keys[j] = s < count ? smem.surviving_keys[survivor_buf][s] : 0u;
                    slots[j] = s;
                }
            } else {
                const uint32_t pad_col = args.vocab_size < 0x80000000u ? max(args.vocab_size, 1u) : 0xffffffffu;
                end_bit = pad_col == 0xffffffffu ? 32 : int(32u - __clz(pad_col));
                const uint32_t col_mask = end_bit == 32 ? 0xffffffffu : ((1u << end_bit) - 1u);
                #pragma unroll
                for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                    const uint32_t slot = threadIdx.x * SURV_ITEMS + j;
                    keys[j] = slot < count
                        ? (col_mask - raw_col(smem.surviving_indices[survivor_buf][slot]))
                        : 0u;
                    slots[j] = slot;
                }
            }
            __syncthreads();
            BlockRadixSortT(smem.sort_temp).SortDescending(keys, slots, 0, end_bit);
            if constexpr (DET_MODE) {
                if (stage == 0 && sort_by_value && det) {
                    __syncthreads();
                    smem.incoming.keys[threadIdx.x] = keys[0];
                    __syncthreads();
                    bool local_tie = false;
                    #pragma unroll
                    for (uint32_t j = 0; j + 1 < SURV_ITEMS; ++j) {
                        const uint32_t pos = threadIdx.x * SURV_ITEMS + j;
                        if (pos + 1u < count && keys[j] == keys[j + 1]) local_tie = true;
                    }
                    const uint32_t last_pos = threadIdx.x * SURV_ITEMS + (SURV_ITEMS - 1u);
                    if (last_pos + 1u < count && threadIdx.x + 1u < NUM_THREADS) {
                        if (keys[SURV_ITEMS - 1u] == smem.incoming.keys[threadIdx.x + 1u]) local_tie = true;
                    }
                    if (__syncthreads_or(local_tie)) {
                        stage = 1;
                        continue;
                    }
                } else if (stage == 1) {
                    stage = 2;
                    continue;
                }
            }
            break;
        }
        if (out_index_bytes == 8u) {
            write_sorted_typed<int64_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val, slots);
        } else {
            write_sorted_typed<int32_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val, slots);
        }
        }
    }

    template<bool PARTIAL, bool DET_MODE = true>
    static __device__ __forceinline__ void finish(
        SharedMemoryPlanFP32& smem, const TopkSelectArgs& args, uint32_t row,
        uint32_t first, uint32_t length, uint32_t survivor_buf, uint32_t count, bool have_nan,
        uint32_t out_index_bytes) {
        if constexpr (PARTIAL) {
            auto output = static_cast<uint64_t*>(args.ppu_workspace) + uint64_t(blockIdx.x) * args.topk;
            for (uint32_t i = threadIdx.x; i < args.topk; i += NUM_THREADS) {
                uint64_t pair = INVALID_PAIR;
                if (have_nan) {
                    if (i == 0) pair = uint64_t(0x7fc00000u) << 32;
                } else if (i < count) {
                    const uint32_t key = smem.surviving_keys[survivor_buf][i];
                    const uint32_t tidx = smem.surviving_indices[survivor_buf][i];
                    const uint32_t bits = decode_float_bits(key, tidx);
                    pair = (uint64_t(bits) << 32) | (raw_col(tidx) + first);
                }
                output[i] = pair;
            }
        } else {
            if (have_nan) write_public_nan_sentinel(args, row, out_index_bytes);
            else write_public_outputs<NUM_EXTRA_SLOTS, DET_MODE>(smem, args, row, min(length, args.topk), survivor_buf, out_index_bytes);
        }
    }

    template<bool PARTIAL, bool DET_MODE = true>
    static __device__ __forceinline__ void topk_select_kernel_devfunc(
        const TopkSelectArgs& args, SharedMemoryPlanFP32& smem, uint32_t out_index_bytes,
        uint32_t block = blockIdx.x) {
        const uint32_t shift = PARTIAL ? __ffs(args.ppu_split_count) - 1 : 0;
        const uint32_t row = block >> shift;
        const uint32_t row_length = resolve_row_length(args, row);
        if constexpr (PARTIAL) {
            if (row_length <= args.topk && __builtin_expect(topk_decode_skip_short_nan(args), 0)) return;
        }
        uint32_t length = row_length;
        uint32_t first = 0;
        if constexpr (PARTIAL) {
            const uint32_t segment_size = (((args.vocab_size + args.ppu_split_count - 1) >> shift) + 511u) & ~511u;
            first = min((block & (args.ppu_split_count - 1)) * segment_size, length);
            length = min(length - first, segment_size);
        }
        const uint32_t* input = static_cast<const uint32_t*>(args.input) +
            uint64_t(row) * args.stride_input_batch + first;

        if constexpr (!PARTIAL) {
            if (length <= args.topk && __builtin_expect(topk_decode_skip_short_nan(args), 0)) {
                const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
                if (out_index_bytes == 8u) {
                    auto* out = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
                    write_short_indices<int64_t, NUM_THREADS>(out, args.topk, length, offset, args.idx_oob_fill_value);
                } else {
                    auto* out = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
                    write_short_indices<int32_t, NUM_THREADS>(out, args.topk, length, offset, args.idx_oob_fill_value);
                }
                return;
            }
        }
        if (length <= args.topk) {
            bool have_nan = false;
            for (uint32_t i = threadIdx.x; i < length; i += NUM_THREADS) {
                const uint32_t bits = input[i];
                smem.surviving_keys[0][i] = census_key(bits);
                smem.surviving_indices[0][i] = encode_tagged_idx(i, bits);
                have_nan |= is_nan_bits(bits);
            }
            have_nan = __syncthreads_or(have_nan) != 0;
            finish<PARTIAL, DET_MODE>(smem, args, row, first, length, 0, length, have_nan, out_index_bytes);
            return;
        }

        #pragma unroll
        for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
            smem.surviving_keys[0][j * NUM_THREADS + threadIdx.x] = INVALID_KEY;
            smem.surviving_indices[0][j * NUM_THREADS + threadIdx.x] = uint32_t(INT_MAX);
            if constexpr (SURVIVOR_BUFS == 2) {
                smem.surviving_keys[1][j * NUM_THREADS + threadIdx.x] = INVALID_KEY;
                smem.surviving_indices[1][j * NUM_THREADS + threadIdx.x] = uint32_t(INT_MAX);
            }
        }
        constexpr bool det = DET_MODE;
        clear_surviving_msb_hist(smem);
        if (threadIdx.x == 0) smem.layout.init(length);
        __syncthreads();

        bool have_nan = false;
        uint32_t survivor_buf = 0;
        uint32_t base_seg = NUM_INIT_SEGS;
        uint32_t incoming_count = 0u;
        const bool init_aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0 &&
                                  (DET_MODE || (length & 3u) == 0);
        if constexpr (!PARTIAL && MAX_TOPK >= 1024u) {
            const bool can_prefilter = smem.layout.num_input_segs > PREFILTER_SEGS;
            if (can_prefilter) {
                const uint32_t pf = try_prefilter_init<DET_MODE>(smem, input, args.topk, init_aligned, have_nan);
                if (pf == 0xffffffffu) {
                    write_public_nan_sentinel(args, row, out_index_bytes);
                    return;
                }
                if (pf > 0u) {
                    incoming_count = pf;
                    base_seg = PREFILTER_SEGS;
                }
            }
        }
        if (incoming_count == 0u) {
            incoming_count = load_init_to_incoming<DET_MODE>(smem, input, smem.layout, init_aligned, have_nan);
        }
        // The window covered [0, window - tail) and [length - tail, length).
        // Scan the remaining interval linearly, without a per-segment modulo or tail branch.
        constexpr uint32_t TAIL_SEGS = MAX_TOPK / NUM_ELEMS_PER_SEG;
        static_assert(MAX_TOPK % NUM_ELEMS_PER_SEG == 0);
        const uint32_t tail_segs = !DET_MODE && length > NUM_ELEMS_IN_INIT_WINDOW ? TAIL_SEGS : 0u;
        base_seg -= tail_segs;
        const uint32_t scan_segs = smem.layout.num_input_segs - tail_segs;
        const uint32_t scan_length = length - tail_segs * NUM_ELEMS_PER_SEG;
        uint32_t threshold = 0;
        bool need_init = true;
        bool wrote_direct = false;

        constexpr uint32_t SEGS_PER_VEC = (NUM_THREADS * 4) / NUM_ELEMS_PER_SEG;
        while (true) {
            if (need_init || incoming_count >= RECONSTRUCT_THRESHOLD || base_seg >= scan_segs) {
                const bool is_end = base_seg >= scan_segs;
                if (is_end) {
                    have_nan = __syncthreads_or(have_nan) != 0;
                    if (have_nan) break;
                }
                if (incoming_count) {
                    const bool can_direct = !PARTIAL && is_end &&
                        !args.return_value && !args.sorted_value && !args.sorted_index && !det;
                    threshold = reconstruct<!PARTIAL, NUM_EXTRA_SLOTS, DET_MODE>(
                        smem, incoming_count, args.topk, survivor_buf,
                        can_direct, &args, row, out_index_bytes, det);
                    incoming_count = 0;
                    if (can_direct) {
                        wrote_direct = true;
                        break;
                    }
                }
                need_init = false;
                if (is_end) break;
            }
            const bool aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
            const uint32_t local_seg = (threadIdx.x * 4) / NUM_ELEMS_PER_SEG;
            const uint32_t off_in_seg = (threadIdx.x * 4) & (NUM_ELEMS_PER_SEG - 1u);
            const uint32_t seg0 = base_seg + local_seg;
            base_seg += NUM_SEGS_PER_ROUND;
            const bool v0 = seg0 < scan_segs;
            const uint32_t col0 = v0 ? (seg0 * NUM_ELEMS_PER_SEG + off_in_seg) : 0u;
            uint4 w0{0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u};
            uint4 w1{0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u};
            uint32_t col1 = 0u;
            uint32_t hits = 0;
            const auto test_lane = [&](uint32_t col, uint32_t bits_val) {
                if (col >= scan_length) return false;
                if (is_nan_bits(bits_val)) {
                    have_nan = true;
                    return true;
                }
                const uint32_t kv = key_from_bits(bits_val);
                return kv > threshold;
            };
            if constexpr (VECS_PER_ROUND == 2) {
                const uint32_t seg1 = seg0 + SEGS_PER_VEC;
                const bool v1 = seg1 < scan_segs;
                col1 = v1 ? (seg1 * NUM_ELEMS_PER_SEG + off_in_seg) : 0u;
                if (aligned && v0 && v1 && col0 + 3 < scan_length && col1 + 3 < scan_length) {
                    load_global_pair(input + col0, input + col1, w0, w1);
                } else {
                    if (v0) w0 = load_vec4(input, col0, scan_length, aligned);
                    if (v1) w1 = load_vec4(input, col1, scan_length, aligned);
                }
                if (v0) {
                    hits |= uint32_t(test_lane(col0 + 0u, w0.x)) << 0;
                    hits |= uint32_t(test_lane(col0 + 1u, w0.y)) << 1;
                    hits |= uint32_t(test_lane(col0 + 2u, w0.z)) << 2;
                    hits |= uint32_t(test_lane(col0 + 3u, w0.w)) << 3;
                }
                if (v1) {
                    hits |= uint32_t(test_lane(col1 + 0u, w1.x)) << 4;
                    hits |= uint32_t(test_lane(col1 + 1u, w1.y)) << 5;
                    hits |= uint32_t(test_lane(col1 + 2u, w1.z)) << 6;
                    hits |= uint32_t(test_lane(col1 + 3u, w1.w)) << 7;
                }
            } else {
                if (v0) {
                    w0 = load_vec4(input, col0, scan_length, aligned);
                    hits |= uint32_t(test_lane(col0 + 0u, w0.x)) << 0;
                    hits |= uint32_t(test_lane(col0 + 1u, w0.y)) << 1;
                    hits |= uint32_t(test_lane(col0 + 2u, w0.z)) << 2;
                    hits |= uint32_t(test_lane(col0 + 3u, w0.w)) << 3;
                }
            }
            if (!__syncthreads_or(hits != 0)) continue;

            const Prefix prefix = block_prefix<false>(smem.warp_cnt, __popc(hits));
            uint32_t out = incoming_count + prefix.exclusive;
            const auto push_soa = [&](uint32_t bits_val, uint32_t col_val) {
                smem.incoming.keys[out] = census_key(bits_val);
                smem.incoming.indices[out] = encode_tagged_idx(col_val, bits_val);
                ++out;
            };
            if (hits & 0x01u) push_soa(w0.x, col0 + 0u);
            if (hits & 0x02u) push_soa(w0.y, col0 + 1u);
            if (hits & 0x04u) push_soa(w0.z, col0 + 2u);
            if (hits & 0x08u) push_soa(w0.w, col0 + 3u);
            if constexpr (VECS_PER_ROUND == 2) {
                if (hits & 0x10u) push_soa(w1.x, col1 + 0u);
                if (hits & 0x20u) push_soa(w1.y, col1 + 1u);
                if (hits & 0x40u) push_soa(w1.z, col1 + 2u);
                if (hits & 0x80u) push_soa(w1.w, col1 + 3u);
            }
            __syncthreads();
            incoming_count += prefix.total;
        }
        if (wrote_direct) return;
        have_nan = __syncthreads_or(have_nan) != 0;
        finish<PARTIAL, DET_MODE>(smem, args, row, first, length, survivor_buf, args.topk, have_nan, out_index_bytes);
    }

    template<bool DET_MODE = true>
    static __device__ __forceinline__ void merge_kernel_devfunc(
        const TopkSelectArgs& args, MergeSharedMemoryPlanFP32& smem, uint32_t out_index_bytes) {
        const uint32_t row = blockIdx.x;
        const uint32_t length = resolve_row_length(args, row);
        if (length <= args.topk && __builtin_expect(topk_decode_skip_short_nan(args), 0)) {
            const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
            if (out_index_bytes == 8u) {
                auto* out = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
                write_short_indices<int64_t, NUM_THREADS>(out, args.topk, length, offset, args.idx_oob_fill_value);
            } else {
                auto* out = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
                write_short_indices<int32_t, NUM_THREADS>(out, args.topk, length, offset, args.idx_oob_fill_value);
            }
            return;
        }
        const uint32_t count = min(length, args.topk);
        const uint32_t candidates = args.ppu_split_count * args.topk;
        const auto* input = static_cast<const uint64_t*>(args.ppu_workspace) + uint64_t(row) * candidates;

        #pragma unroll
        for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
            smem.surviving_keys[0][j * NUM_THREADS + threadIdx.x] = INVALID_KEY;
            smem.surviving_indices[0][j * NUM_THREADS + threadIdx.x] = uint32_t(INT_MAX);
            if constexpr (SURVIVOR_BUFS == 2) {
                smem.surviving_keys[1][j * NUM_THREADS + threadIdx.x] = INVALID_KEY;
                smem.surviving_indices[1][j * NUM_THREADS + threadIdx.x] = uint32_t(INT_MAX);
            }
        }
        clear_surviving_msb_hist(smem);
        __syncthreads();

        uint32_t survivor_buf = 0;
        if (count) {
            for (uint32_t base = 0; base < candidates; base += MERGE_EXTRA_SLOTS) {
                const uint32_t size = min(candidates - base, MERGE_EXTRA_SLOTS);
                bool have_nan = false;
                for (uint32_t i = threadIdx.x; i < size; i += NUM_THREADS) {
                    const uint64_t pair = input[base + i];
                    const uint32_t col = uint32_t(pair);
                    if (col != uint32_t(INT_MAX)) {
                        const uint32_t bits = uint32_t(pair >> 32);
                        have_nan |= is_nan_bits(bits);
                        smem.incoming.keys[i] = census_key(bits);
                        smem.incoming.indices[i] = encode_tagged_idx(col, bits);
                    } else {
                        smem.incoming.keys[i] = INVALID_KEY;
                        smem.incoming.indices[i] = uint32_t(INT_MAX);
                    }
                }
                if (__syncthreads_or(have_nan)) {
                    write_public_nan_sentinel(args, row, out_index_bytes);
                    return;
                }
                reconstruct<false, MERGE_EXTRA_SLOTS, DET_MODE>(smem, size, count, survivor_buf, false, nullptr, 0u, 4u,
                                   DET_MODE);
            }
        }
        write_public_outputs<MERGE_EXTRA_SLOTS, DET_MODE>(smem, args, row, count, survivor_buf, out_index_bytes);
    }
};

template<PublicRowSpec Spec, bool PARTIAL = false, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(Spec.threads, TopkSelectKernelFP32<Spec>::TARGET_OCCUPANCY)
void topk_kernel(TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ typename TopkSelectKernelFP32<Spec>::SharedMemoryPlanFP32 smem;
    TopkSelectKernelFP32<Spec>::template topk_select_kernel_devfunc<PARTIAL, DET_MODE>(args, smem, out_index_bytes);
}

template<PublicRowSpec Spec, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(Spec.threads, 2)
void merge_topk_kernel(TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ typename TopkSelectKernelFP32<Spec>::MergeSharedMemoryPlanFP32 smem;
    TopkSelectKernelFP32<Spec>::template merge_kernel_devfunc<DET_MODE>(args, smem, out_index_bytes);
}

template<PublicRowSpec Spec>
bool plan_row_ctas(KernelSequence& sequence, const TopkSelectArgs& args,
                   const ArchPolicy& policy, uint32_t out_index_bytes) {
    using Kernel = TopkSelectKernelFP32<Spec>;
    if (!policy.can_fit_static_smem(sizeof(typename Kernel::SharedMemoryPlanFP32))) return false;
    const bool det = topk_increase(args);
    if constexpr (Spec.allow_split) {
        if (args.ppu_split_count > 1 &&
            policy.can_fit_static_smem(sizeof(typename Kernel::MergeSharedMemoryPlanFP32))) {
            if (det) {
                sequence.add(topk_kernel<Spec, true, true>, args.batch_size * args.ppu_split_count,
                             Kernel::NUM_THREADS, 0, args, out_index_bytes);
                sequence.add(merge_topk_kernel<Spec, true>, args.batch_size, Kernel::NUM_THREADS, 0, args, out_index_bytes);
            } else {
                sequence.add(topk_kernel<Spec, true, false>, args.batch_size * args.ppu_split_count,
                             Kernel::NUM_THREADS, 0, args, out_index_bytes);
                sequence.add(merge_topk_kernel<Spec, false>, args.batch_size, Kernel::NUM_THREADS, 0, args, out_index_bytes);
            }
            return true;
        }
    }
    sequence.num_splits = 1;
    sequence.workspace_words = 0;
    if (det)
        sequence.add(topk_kernel<Spec, false, true>, args.batch_size, Kernel::NUM_THREADS, 0, args, out_index_bytes);
    else
        sequence.add(topk_kernel<Spec, false, false>, args.batch_size, Kernel::NUM_THREADS, 0, args, out_index_bytes);
    return true;
}

template<typename Index>
bool plan_public_row_ctas(KernelSequence& sequence, const TopkSelectArgs& args,
                          const ArchPolicy& policy) {
    constexpr uint32_t out_index_bytes = sizeof(Index);
    const auto add = [&]<PublicRowSpec Spec>() {
        return plan_row_ctas<Spec>(sequence, args, policy, out_index_bytes);
    };
    if (args.topk > 2048) return add.template operator()<kPublicK4096_256T>();
    if (args.topk > 1024) return add.template operator()<kPublicK2048_512T>();
    const bool compact_first = !policy.use_tuned_public &&
        policy.waves(args.batch_size) > policy.wide_cta_max_waves;
    if (!compact_first) {
        const bool fits = args.topk <= 512 ? add.template operator()<kPublicSmall512T>() :
                                             add.template operator()<kPublicLarge512T>();
        if (fits) return true;
    }
    return add.template operator()<kPublicCompact256T>();
}

// Register-bitplane short-row fast path for high-wave public return_value=true requests (<= 16 Ki).
__device__ __forceinline__ uint2 sort_short_tile_output(uint2 pair, uint32_t count, uint2* exchange) {
    constexpr uint32_t Full = 0xffffffffu;
    const uint32_t thread = threadIdx.x;
    for (uint32_t width = 2; width < 2 * count; width *= 2) {
        for (uint32_t distance = width / 2; distance; distance /= 2) {
            uint2 peer;
            if (distance < 32) {
                peer = {__shfl_xor_sync(Full, pair.x, distance), __shfl_xor_sync(Full, pair.y, distance)};
            } else {
                store_shared_pair(exchange + thread, pair.x, pair.y);
                __syncthreads();
                peer = load_shared_pair(exchange + (thread ^ distance));
                __syncthreads();
            }
            const bool descending_half = ((thread & width) == 0) == ((thread & distance) == 0);
            const bool lower = pair.x < peer.x || (pair.x == peer.x && pair.y > peer.y);
            const bool higher = pair.x > peer.x || (pair.x == peer.x && pair.y < peer.y);
            if (descending_half ? lower : higher) pair = peer;
        }
    }
    return pair;
}

template<uint32_t Capacity, uint32_t Threads, uint32_t MaxK>
union PublicShortTileScratch {
    static constexpr uint32_t NWORDS = Capacity / 32;
    using Sort = sail::cub::BlockRadixSort<uint32_t, Threads, MaxK / Threads, uint32_t, 4, true>;
    using SortScratch = std::conditional_t<Threads == 512 && MaxK == 512,
                                           uint2[MaxK], typename Sort::TempStorage>;
    RowShared<Threads / 32, false> rank;
    struct {
        uint32_t words[NWORDS];
        uint32_t warp_tot[Threads / 32];
    } emit;
    SortScratch sort;
};

template<uint32_t Capacity, uint32_t Threads, uint32_t MaxK, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(Threads, 2) void public_short_tile(TopkSelectArgs args, uint32_t out_index_bytes) {
    constexpr uint32_t Warps = Threads / 32;
    constexpr uint32_t Items = Capacity / Threads;
    constexpr uint32_t NWORDS = Capacity / 32;
    constexpr uint32_t OutItems = MaxK / Threads;
    static_assert(NWORDS <= Threads);
    using Sort = typename PublicShortTileScratch<Capacity, Threads, MaxK>::Sort;
    constexpr bool CompactSort = Threads == 512 && OutItems == 1;
    __shared__ PublicShortTileScratch<Capacity, Threads, MaxK> temporary;
    __shared__ uint32_t columns[MaxK];

    const uint32_t row = blockIdx.x, thread = threadIdx.x;
    const uint32_t warp = thread / 32, lane = thread % 32;
    const uint32_t width = args.vocab_size, count = min(width, args.topk);
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;

    constexpr uint32_t KeyStorage = Items >= 16 ? 32 : Items;
    uint32_t keys[KeyStorage]{};
    uint32_t active = 0, low = 0xffffffffu, high = 0;
    bool has_nan = false;
    #pragma unroll
    for (uint32_t item = 0; item < Items; ++item) {
        const uint32_t column = item * Threads + thread;
        if (column < width) {
            const uint32_t bits = scores[column];
            const uint32_t key = canonical_key_from_bits(bits);
            keys[item] = key;
            active |= 1u << item;
            low = min(low, key);
            high = max(high, key);
            has_nan |= is_nan_bits(bits);
        }
    }
    if (__syncthreads_or(has_nan)) {
        write_public_nan_sentinel(args, row, out_index_bytes);
        return;
    }

    const uint2 bounds = reduce_key_bounds(temporary.rank, low, high, warp, lane);
    low = bounds.x;
    high = bounds.y;
    constexpr bool det = DET_MODE;
    if (count == width || low == high) {
        for (uint32_t i = thread; i < count; i += Threads) columns[i] = i;
    } else {
        uint32_t above = 0, ties = 0;
        if constexpr (Items >= 16) {
            transpose_radix_keys(keys);
            uint32_t remaining = count, population = width;
            ties = active;
            select_digit<30, Warps, false, false, true, false>(
                keys, temporary.rank, 31 - __clz(low ^ high), warp, lane, ties, above,
                remaining, population, scores, 0);
        } else {
            while (low < high) {
                const uint32_t distance = high - low;
                const uint32_t pivot = low + (distance >> 1) + (distance & 1u);
                uint32_t local = 0;
                #pragma unroll
                for (uint32_t item = 0; item < Items; ++item) local += keys[item] >= pivot;
                const uint32_t total = __reduce_add_sync(0xffffffffu, local);
                if (lane == 0) temporary.rank.counts[0][warp] = total;
                __syncthreads();
                const uint32_t rank = __reduce_add_sync(0xffffffffu, lane < Warps ? temporary.rank.counts[0][lane] : 0u);
                __syncthreads();
                if (rank >= count) low = pivot;
                else high = pivot - 1;
                if (rank == count) break;
            }
            #pragma unroll
            for (uint32_t item = 0; item < Items; ++item) {
                const uint32_t valid = (active >> item) & 1u;
                above |= uint32_t(valid && keys[item] > low) << item;
                ties |= uint32_t(valid && keys[item] == low) << item;
            }
        }
        if (det) {
            const uint32_t warp_at = __reduce_add_sync(
                0xffffffffu, (uint32_t(__popc(above)) << 16) | uint32_t(__popc(ties)));
            if (lane == 0) temporary.rank.counts[0][warp] = warp_at;
            __syncthreads();
            const uint32_t tot_at = __reduce_add_sync(
                0xffffffffu, lane < Warps ? temporary.rank.counts[0][lane] : 0u);
            __syncthreads();
            const uint32_t total_above = tot_at >> 16;
            const uint32_t total_ties = tot_at & 0xffffu;
            const uint32_t rem_ties = count - total_above;
            uint32_t selected = above;
            if (rem_ties > 0u) {
                if (total_ties <= rem_ties) {
                    selected |= ties;
                } else {
                    #pragma unroll
                    for (uint32_t item = 0; item < Items; ++item) {
                        const uint32_t mask = __ballot_sync(0xffffffffu, (ties >> item) & 1u);
                        if (lane == 0) temporary.emit.words[item * Warps + warp] = mask;
                    }
                    __syncthreads();
                    const uint32_t my_word = thread < NWORDS ? temporary.emit.words[thread] : 0u;
                    const uint32_t my_cnt = __popc(my_word);
                    const uint32_t my_exc = warp_level_exclusive_prefix_sum(my_cnt);
                    const uint32_t w_sum = __reduce_add_sync(0xffffffffu, my_cnt);
                    if (lane == 0) temporary.emit.warp_tot[warp] = w_sum;
                    __syncthreads();
                    const uint32_t w_exc = __reduce_add_sync(
                        0xffffffffu, lane < warp ? temporary.emit.warp_tot[lane] : 0u);
                    const uint32_t word_exc = w_exc + my_exc;
                    if (thread < NWORDS) {
                        uint32_t keep = 0u;
                        if (word_exc < rem_ties) {
                            const uint32_t take = rem_ties - word_exc;
                            if (take >= my_cnt) {
                                keep = my_word;
                            } else {
                                uint32_t m = my_word;
                                for (uint32_t r = 0; r < take; ++r) {
                                    const uint32_t lsb = m & (0u - m);
                                    keep |= lsb;
                                    m ^= lsb;
                                }
                            }
                        }
                        temporary.emit.words[thread] = keep;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (uint32_t item = 0; item < Items; ++item) {
                        const uint32_t keep_mask = temporary.emit.words[item * Warps + warp];
                        selected |= ((keep_mask >> lane) & 1u) << item;
                    }
                    __syncthreads();
                }
            }
            #pragma unroll
            for (uint32_t item = 0; item < Items; ++item) {
                const uint32_t mask = __ballot_sync(0xffffffffu, (selected >> item) & 1u);
                if (lane == 0) temporary.emit.words[item * Warps + warp] = mask;
            }
            __syncthreads();
            const uint32_t my_word = thread < NWORDS ? temporary.emit.words[thread] : 0u;
            const uint32_t my_cnt = __popc(my_word);
            const uint32_t my_exc = warp_level_exclusive_prefix_sum(my_cnt);
            const uint32_t w_sum = __reduce_add_sync(0xffffffffu, my_cnt);
            if (lane == 0) temporary.emit.warp_tot[warp] = w_sum;
            __syncthreads();
            const uint32_t w_exc = __reduce_add_sync(
                0xffffffffu, lane < warp ? temporary.emit.warp_tot[lane] : 0u);
            if (thread < NWORDS && my_word != 0u) {
                uint32_t out = w_exc + my_exc;
                uint32_t m = my_word;
                const uint32_t col_base = thread << 5;
                while (m) {
                    const uint32_t bit = uint32_t(__ffs(m) - 1);
                    columns[out++] = col_base + bit;
                    m &= m - 1u;
                }
            }
        } else {
            SelectedMask selected = pack_selected_mask(temporary.rank.counts[0], above, ties, count);
            while (selected.mask) {
                columns[selected.offset++] = uint32_t(__ffs(selected.mask) - 1) * Threads + thread;
                selected.mask &= selected.mask - 1;
            }
        }
    }
    __syncthreads();
    const uint32_t fill_bits = __float_as_uint(args.value_oob_fill_value);
    // Increase already emits columns in ascending order.
    if (!args.sorted_value && (!args.sorted_index || det)) {
        if (out_index_bytes == 8u) {
            auto* out_idx = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
            for (uint32_t i = thread; i < args.topk; i += Threads) {
                if (i < count) {
                    const uint32_t col = columns[i];
                    out_idx[i] = int64_t(col) + offset;
                    values[i] = scores[col];
                } else {
                    out_idx[i] = int64_t(args.idx_oob_fill_value);
                    values[i] = fill_bits;
                }
            }
        } else {
            auto* out_idx = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
            for (uint32_t i = thread; i < args.topk; i += Threads) {
                if (i < count) {
                    const uint32_t col = columns[i];
                    out_idx[i] = int32_t(int64_t(col) + offset);
                    values[i] = scores[col];
                } else {
                    out_idx[i] = int32_t(args.idx_oob_fill_value);
                    values[i] = fill_bits;
                }
            }
        }
        return;
    }
    uint32_t order[OutItems], index[OutItems];
    #pragma unroll
    for (uint32_t j = 0; j < OutItems; ++j) {
        const uint32_t pos = thread * OutItems + j;
        index[j] = pos < count ? columns[pos] : 0;
        if (args.sorted_value) {
            order[j] = pos < count
                ? (det ? canonical_key_from_bits(scores[index[j]]) : ordered_key_from_bits(scores[index[j]]))
                : 0;
        } else {
            order[j] = pos < count ? ~index[j] : 0;
        }
    }
    if constexpr (CompactSort) {
        const uint2 sorted = sort_short_tile_output({order[0], index[0]}, count, temporary.sort);
        order[0] = sorted.x;
        index[0] = sorted.y;
    } else {
        Sort(temporary.sort).SortDescending(order, index);
    }
    uint32_t raw[OutItems];
    #pragma unroll
    for (uint32_t j = 0; j < OutItems; ++j) {
        const uint32_t pos = thread * OutItems + j;
        if (pos < count) {
            const uint32_t key = order[j];
            raw[j] = (args.sorted_value && !det)
                ? (key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu))
                : scores[index[j]];
        }
    }
    __syncthreads();
    if (out_index_bytes == 8u) {
        auto* out_idx = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        #pragma unroll
        for (uint32_t j = 0; j < OutItems; ++j) {
            const uint32_t pos = thread * OutItems + j;
            if (pos < args.topk) {
                out_idx[pos] = pos < count ? int64_t(index[j]) + offset : int64_t(args.idx_oob_fill_value);
                values[pos] = pos < count ? raw[j] : fill_bits;
            }
        }
    } else {
        auto* out_idx = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        #pragma unroll
        for (uint32_t j = 0; j < OutItems; ++j) {
            const uint32_t pos = thread * OutItems + j;
            if (pos < args.topk) {
                out_idx[pos] = pos < count ? int32_t(int64_t(index[j]) + offset) : int32_t(args.idx_oob_fill_value);
                values[pos] = pos < count ? raw[j] : fill_bits;
            }
        }
    }
}

template<typename Index>
bool plan_public_short_tile(KernelSequence& sequence, const TopkSelectArgs& args,
                            const ArchPolicy& policy) {
    constexpr uint32_t out_index_bytes = sizeof(Index);
    const bool det = topk_increase(args);
    const auto add = [&]<uint32_t Capacity, uint32_t Threads, uint32_t MaxK>() {
        if (!policy.can_fit_static_smem(sizeof(PublicShortTileScratch<Capacity, Threads, MaxK>) + sizeof(uint32_t) * MaxK)) return false;
        if (det)
            sequence.add(public_short_tile<Capacity, Threads, MaxK, true>, args.batch_size, Threads, 0, args, out_index_bytes);
        else
            sequence.add(public_short_tile<Capacity, Threads, MaxK, false>, args.batch_size, Threads, 0, args, out_index_bytes);
        return true;
    };
    const auto select = [&]<uint32_t Capacity, uint32_t Threads>() {
        if (args.topk <= 512) return add.template operator()<Capacity, Threads, 512>();
        return add.template operator()<Capacity, Threads, 1024>();
    };
    if (args.vocab_size <= 1024 && args.topk <= 512) return add.template operator()<1024, 256, 512>();
    if (args.vocab_size <= 4096) return select.template operator()<4096, 256>();
    if (args.vocab_size <= 8192) return select.template operator()<8192, 256>();
    return select.template operator()<16384, 512>();
}

}  // namespace topk_select_fp32
