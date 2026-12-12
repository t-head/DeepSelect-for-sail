#pragma once

#include "topk_arch_policy.h"
#include "topk_arch_traits.cuh"
#include "topk_select_common.cuh"

#include <cub/block/block_radix_sort.cuh>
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
    if (threadIdx.x != 0) return;
    if (args.abort_when_nan_found) {
        kerutils::trap();
    } else if (out_index_bytes == 8u) {
        static_cast<int64_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
    } else {
        static_cast<int32_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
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

    static constexpr uint32_t PERM_ADD_BASE = 0x22262226u;
    static constexpr uint32_t PERM_MUL_PRIME = 0xB559EB75u;
    static constexpr uint32_t NUM_RECONSTRUCT_BUCKETS = 256;

    using BlockRadixSortT = cub::BlockRadixSort<uint32_t, NUM_THREADS,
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

    static __device__ __forceinline__ uint32_t gcd_u32(uint32_t a, uint32_t b) {
        #pragma unroll 1
        while (b != 0u) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    static __device__ __forceinline__ uint32_t choose_perm_mul(uint32_t perm_len) {
        if (perm_len <= 1u) return 1u;
        uint32_t mul = PERM_MUL_PRIME % perm_len;
        const uint32_t lo = perm_len >> 3;
        const uint32_t hi = perm_len - lo;
        const bool bad_step = (perm_len > 16u) && (mul < lo || mul > hi);
        if (mul != 0u && !bad_step && gcd_u32(mul, perm_len) == 1u) return mul;
        // Golden-ratio coprime stride avoids small-step clustering on monotonic inputs (e.g. N=384000).
        const uint32_t target = max(1u, uint32_t((uint64_t(perm_len) * 2654435769ull) >> 32));
        #pragma unroll 1
        for (uint32_t d = 0u; d < perm_len; ++d) {
            if (target + d < perm_len) {
                const uint32_t c = target + d;
                if (gcd_u32(c, perm_len) == 1u) return c;
            }
            if (d > 0u && d < target) {
                const uint32_t c = target - d;
                if (gcd_u32(c, perm_len) == 1u) return c;
            }
        }
        return 1u;
    }

    struct InputLayout {
        uint32_t length, num_input_segs, num_perm_segs, num_perm_elems;
        uint32_t perm_len, perm_mul, perm_reciprocal;

        __device__ void init(uint32_t n) {
            length = n;
            num_input_segs = (n + NUM_ELEMS_PER_SEG - 1) / NUM_ELEMS_PER_SEG;
            // When the row exceeds the init window, permute all full 512-element segments
            // and place the single partial tail segment last so init always holds >= MAX_TOPK valid items.
            num_perm_segs = num_input_segs > NUM_INIT_SEGS ? (num_input_segs - 1) : 0;
            num_perm_elems = num_perm_segs * NUM_ELEMS_PER_SEG;
            perm_len = max(num_perm_segs, 1u);
            perm_mul = num_perm_segs ? choose_perm_mul(perm_len) : 1u;
            perm_reciprocal = num_perm_segs ? permutation_reciprocal(perm_len) : 0u;
        }

        __device__ __forceinline__ uint32_t segment_base(uint32_t logical_seg) const {
            if (!num_perm_segs) return logical_seg * NUM_ELEMS_PER_SEG;
            if (logical_seg < num_perm_segs)
                return get_permuted_seg_idx(logical_seg, perm_len, perm_mul, perm_reciprocal) * NUM_ELEMS_PER_SEG;
            return num_perm_elems;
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
        InputLayout layout;
    };
    using SharedMemoryPlanFP32 = SharedMemoryPlanBase<NUM_EXTRA_SLOTS>;
    using MergeSharedMemoryPlanFP32 = SharedMemoryPlanBase<MERGE_EXTRA_SLOTS>;

    static_assert(sizeof(BlockRadixSortTempStorageT) <= sizeof(uint32_t) * 2 * NUM_EXTRA_SLOTS);
    static_assert(sizeof(SharedMemoryPlanFP32) <= 128 * 1024);
    static_assert(sizeof(MergeSharedMemoryPlanFP32) <= 128 * 1024);

    static __device__ __forceinline__ uint32_t get_permuted_seg_idx(
        uint32_t linear, uint32_t len, uint32_t mul, uint32_t reciprocal) {
        uint32_t mixed = linear * mul + PERM_ADD_BASE;
        uint32_t remainder = mixed - __umulhi(mixed, reciprocal) * len;
        return remainder >= len ? remainder - len : remainder;
    }

    static __device__ __forceinline__ uint32_t permutation_reciprocal(uint32_t divisor) {
        uint32_t quotient = 0, remainder = 0;
        #pragma unroll 1
        for (int bit = 31; bit >= 0; --bit) {
            remainder = (remainder << 1) | 1u;
            bool take = remainder >= divisor;
            remainder -= take ? divisor : 0u;
            quotient = (quotient << 1) | uint32_t(take);
        }
        return quotient;
    }

    struct EqGtPrefix { uint32_t start_pos_in_collector; uint32_t eq_quota; };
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
        const uint32_t num_total_eq_quota = topk - num_total_gt;
        const uint32_t off_packed = off_warp_packed + off_lane_packed;
        const uint32_t num_gt_before = off_packed >> 16;
        const uint32_t num_eq_before = off_packed & 0xffffu;
        const uint32_t eq_quota = num_total_eq_quota > num_eq_before ? num_total_eq_quota - num_eq_before : 0u;
        const uint32_t start_pos = num_gt_before + min(num_eq_before, num_total_eq_quota);
        return {start_pos, eq_quota};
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

    static __device__ __forceinline__ uint32_t load_init_to_incoming(
        SharedMemoryPlanFP32& smem, const uint32_t* input, const InputLayout& layout,
        bool aligned, bool& have_nan) {
        uint32_t init_elems = min(layout.length, NUM_ELEMS_IN_INIT_WINDOW);
        if (layout.num_perm_segs) init_elems = NUM_ELEMS_IN_INIT_WINDOW;
        #pragma unroll
        for (uint32_t v = 0; v < INIT_VECS_PER_THREAD; ++v) {
            const uint32_t elem_base = (v * NUM_THREADS + threadIdx.x) * 4;
            const uint32_t seg = elem_base / NUM_ELEMS_PER_SEG;
            const uint32_t off = elem_base & (NUM_ELEMS_PER_SEG - 1u);
            if (seg < layout.num_input_segs) {
                const uint32_t col = layout.segment_base(seg) + off;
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
    // Scans 8 * MAX_TOPK permuted elements via a 4096-bin 12-bit histogram in incoming.keys, then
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

    static __device__ __forceinline__ uint32_t try_prefilter_init(
        SharedMemoryPlanFP32& smem, const uint32_t* input, uint32_t topk,
        bool aligned, bool& have_nan) {
        constexpr uint32_t SEGS_PER_VEC = (NUM_THREADS * 4u) / NUM_ELEMS_PER_SEG;
        constexpr uint32_t PREFILTER_STEPS = PREFILTER_SEGS / SEGS_PER_VEC;
        const uint32_t local_seg = (threadIdx.x * 4u) / NUM_ELEMS_PER_SEG;
        const uint32_t off_in_seg = (threadIdx.x * 4u) & (NUM_ELEMS_PER_SEG - 1u);

        const uint4 zero{0u, 0u, 0u, 0u};
        for (uint32_t i = threadIdx.x; i < PREFILTER_BINS / 4u; i += NUM_THREADS) {
            reinterpret_cast<uint4*>(smem.incoming.keys)[i] = zero;
        }
        __syncthreads();

        bool pre_nan = false;
        #pragma unroll 1
        for (uint32_t step = 0u; step < PREFILTER_STEPS; ++step) {
            const uint32_t col = smem.layout.segment_base(step * SEGS_PER_VEC + local_seg) + off_in_seg;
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
            const uint32_t col = smem.layout.segment_base(step * SEGS_PER_VEC + local_seg) + off_in_seg;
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

    template<bool ALLOW_DIRECT, uint32_t ExtraSlots>
    static __device__ __forceinline__ uint32_t reconstruct(
        SharedMemoryPlanBase<ExtraSlots>& smem, uint32_t extra, uint32_t k,
        uint32_t& survivor_buf, bool direct_out = false,
        const TopkSelectArgs* direct_args = nullptr, uint32_t direct_row = 0u,
        uint32_t direct_out_index_bytes = 4u) {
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

        if constexpr (ALLOW_DIRECT) {
            if (direct_out) {
                auto emit_direct = [&](uint32_t key, uint32_t tagged_idx) {
                    if (select_key(key, pivot_key, quota)) {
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
                    const uint32_t key = smem.incoming.keys[i];
                    if (select_key(key, pivot_key, quota)) {
                        const int64_t val = int64_t(raw_col(smem.incoming.indices[i])) + direct_offset;
                        if (direct_out_index_bytes == 8u) {
                            (static_cast<int64_t*>(direct_args->output_index) +
                             uint64_t(direct_row) * direct_args->stride_output_index_batch)[out++] = val;
                        } else {
                            (static_cast<int32_t*>(direct_args->output_index) +
                             uint64_t(direct_row) * direct_args->stride_output_index_batch)[out++] = int32_t(val);
                        }
                    }
                }
                return pivot_key;
            }
        }

        if constexpr (SURVIVOR_BUFS == 1) {
            #pragma unroll
            for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
                if (select_key(surv_keys_reg[j], pivot_key, quota)) {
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
                if (select_key(key, pivot_key, quota)) {
                    smem.surviving_keys[dst_buf][out] = key;
                    smem.surviving_indices[dst_buf][out] = smem.surviving_indices[survivor_buf][slot];
                    ++out;
                }
            }
        }
        for (uint32_t i = threadIdx.x; i < extra; i += NUM_THREADS) {
            const uint32_t key = smem.incoming.keys[i];
            if (select_key(key, pivot_key, quota)) {
                smem.surviving_keys[dst_buf][out] = key;
                smem.surviving_indices[dst_buf][out] = smem.incoming.indices[i];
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

    template<uint32_t ExtraSlots>
    static __device__ __forceinline__ void write_public_outputs(
        SharedMemoryPlanBase<ExtraSlots>& smem, const TopkSelectArgs& args, uint32_t row,
        uint32_t count, uint32_t survivor_buf, uint32_t out_index_bytes) {
        const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
        const uint32_t fill_bits = __float_as_uint(args.value_oob_fill_value);
        auto* out_val = args.return_value
            ? static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch
            : nullptr;
        if (!args.sorted_value && !args.sorted_index) {
            if (out_index_bytes == 8u) {
                write_unordered_typed<int64_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val);
            } else {
                write_unordered_typed<int32_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val);
            }
            return;
        }
        uint32_t keys[SURV_ITEMS], slots[SURV_ITEMS];
        const bool sort_by_value = args.sorted_value;
        #pragma unroll
        for (uint32_t j = 0; j < SURV_ITEMS; ++j) {
            const uint32_t slot = threadIdx.x * SURV_ITEMS + j;
            if (slot < count) {
                keys[j] = sort_by_value
                    ? smem.surviving_keys[survivor_buf][slot]
                    : ~raw_col(smem.surviving_indices[survivor_buf][slot]);
            } else {
                keys[j] = 0u;
            }
            slots[j] = slot;
        }
        __syncthreads();
        BlockRadixSortT(smem.sort_temp).SortDescending(keys, slots);
        if (out_index_bytes == 8u) {
            write_sorted_typed<int64_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val, slots);
        } else {
            write_sorted_typed<int32_t>(smem, args, row, count, survivor_buf, offset, fill_bits, out_val, slots);
        }
    }

    template<bool PARTIAL>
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
            else write_public_outputs(smem, args, row, min(length, args.topk), survivor_buf, out_index_bytes);
        }
    }

    template<bool PARTIAL>
    static __device__ __forceinline__ void topk_select_kernel_devfunc(
        const TopkSelectArgs& args, SharedMemoryPlanFP32& smem, uint32_t out_index_bytes,
        uint32_t block = blockIdx.x) {
        const uint32_t shift = PARTIAL ? __ffs(args.ppu_split_count) - 1 : 0;
        const uint32_t row = block >> shift;
        int length_signed = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (length_signed < 0 || uint32_t(length_signed) > args.vocab_size) {
            if (threadIdx.x == 0) kerutils::trap();
            return;
        }
        uint32_t length = uint32_t(length_signed);
        uint32_t first = 0;
        if constexpr (PARTIAL) {
            const uint32_t segment_size = (((args.vocab_size + args.ppu_split_count - 1) >> shift) + 511u) & ~511u;
            first = min((block & (args.ppu_split_count - 1)) * segment_size, length);
            length = min(length - first, segment_size);
        }
        const uint32_t* input = static_cast<const uint32_t*>(args.input) +
            uint64_t(row) * args.stride_input_batch + first;

        if (length <= args.topk) {
            bool have_nan = false;
            for (uint32_t i = threadIdx.x; i < length; i += NUM_THREADS) {
                const uint32_t bits = input[i];
                smem.surviving_keys[0][i] = census_key(bits);
                smem.surviving_indices[0][i] = encode_tagged_idx(i, bits);
                have_nan |= is_nan_bits(bits);
            }
            have_nan = __syncthreads_or(have_nan) != 0;
            finish<PARTIAL>(smem, args, row, first, length, 0, length, have_nan, out_index_bytes);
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
        clear_surviving_msb_hist(smem);
        if (threadIdx.x == 0) smem.layout.init(length);
        __syncthreads();

        bool have_nan = false;
        uint32_t survivor_buf = 0;
        uint32_t base_seg = NUM_INIT_SEGS;
        uint32_t incoming_count = 0u;
        const bool init_aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
        if constexpr (!PARTIAL && MAX_TOPK >= 1024u) {
            if (smem.layout.num_perm_segs >= PREFILTER_SEGS) {
                const uint32_t pf = try_prefilter_init(smem, input, args.topk, init_aligned, have_nan);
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
            incoming_count = load_init_to_incoming(smem, input, smem.layout, init_aligned, have_nan);
        }
        uint32_t threshold = 0;
        bool need_init = true;
        bool wrote_direct = false;

        constexpr uint32_t SEGS_PER_VEC = (NUM_THREADS * 4) / NUM_ELEMS_PER_SEG;
        while (true) {
            if (need_init || incoming_count >= RECONSTRUCT_THRESHOLD || base_seg >= smem.layout.num_input_segs) {
                const bool is_end = base_seg >= smem.layout.num_input_segs;
                if (is_end) {
                    have_nan = __syncthreads_or(have_nan) != 0;
                    if (have_nan) break;
                }
                if (incoming_count) {
                    const bool can_direct = !PARTIAL && is_end &&
                        !args.return_value && !args.sorted_value && !args.sorted_index;
                    threshold = reconstruct<!PARTIAL>(
                        smem, incoming_count, args.topk, survivor_buf,
                        can_direct, &args, row, out_index_bytes);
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
            const bool v0 = seg0 < smem.layout.num_input_segs;
            const uint32_t col0 = v0 ? (smem.layout.segment_base(seg0) + off_in_seg) : 0u;
            uint4 w0{0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u};
            uint4 w1{0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u};
            uint32_t col1 = 0u;
            uint32_t hits = 0;
            const auto test_lane = [&](uint32_t col, uint32_t bits_val) {
                if (col >= length) return false;
                if (is_nan_bits(bits_val)) {
                    have_nan = true;
                    return true;
                }
                return key_from_bits(bits_val) > threshold;
            };
            if constexpr (VECS_PER_ROUND == 2) {
                const uint32_t seg1 = seg0 + SEGS_PER_VEC;
                const bool v1 = seg1 < smem.layout.num_input_segs;
                col1 = v1 ? (smem.layout.segment_base(seg1) + off_in_seg) : 0u;
                if (aligned && v0 && v1 && col0 + 3 < length && col1 + 3 < length) {
                    load_global_pair(input + col0, input + col1, w0, w1);
                } else {
                    if (v0) w0 = load_vec4(input, col0, length, aligned);
                    if (v1) w1 = load_vec4(input, col1, length, aligned);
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
                    w0 = load_vec4(input, col0, length, aligned);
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
        finish<PARTIAL>(smem, args, row, first, length, survivor_buf, args.topk, have_nan, out_index_bytes);
    }

    static __device__ __forceinline__ void merge_kernel_devfunc(
        const TopkSelectArgs& args, MergeSharedMemoryPlanFP32& smem, uint32_t out_index_bytes) {
        const uint32_t row = blockIdx.x;
        const int length_signed = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (length_signed < 0 || uint32_t(length_signed) > args.vocab_size) {
            if (threadIdx.x == 0) kerutils::trap();
            return;
        }
        const uint32_t length = uint32_t(length_signed);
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
                reconstruct<false>(smem, size, count, survivor_buf);
            }
        }
        write_public_outputs(smem, args, row, count, survivor_buf, out_index_bytes);
    }
};

template<PublicRowSpec Spec, bool PARTIAL = false>
__global__ PPU_FP32_LAUNCH_BOUNDS(Spec.threads, TopkSelectKernelFP32<Spec>::TARGET_OCCUPANCY)
void topk_kernel(TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ typename TopkSelectKernelFP32<Spec>::SharedMemoryPlanFP32 smem;
    TopkSelectKernelFP32<Spec>::template topk_select_kernel_devfunc<PARTIAL>(args, smem, out_index_bytes);
}

template<PublicRowSpec Spec>
__global__ PPU_FP32_LAUNCH_BOUNDS(Spec.threads, 2)
void merge_topk_kernel(TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ typename TopkSelectKernelFP32<Spec>::MergeSharedMemoryPlanFP32 smem;
    TopkSelectKernelFP32<Spec>::merge_kernel_devfunc(args, smem, out_index_bytes);
}

template<PublicRowSpec Spec>
bool plan_row_ctas(KernelSequence& sequence, const TopkSelectArgs& args,
                   const ArchPolicy& policy, uint32_t out_index_bytes) {
    using Kernel = TopkSelectKernelFP32<Spec>;
    if (!policy.can_fit_static_smem(sizeof(typename Kernel::SharedMemoryPlanFP32))) return false;
    if constexpr (Spec.allow_split) {
        if (args.ppu_split_count > 1 &&
            policy.can_fit_static_smem(sizeof(typename Kernel::MergeSharedMemoryPlanFP32))) {
            sequence.add(topk_kernel<Spec, true>, args.batch_size * args.ppu_split_count,
                         Kernel::NUM_THREADS, 0, args, out_index_bytes);
            sequence.add(merge_topk_kernel<Spec>, args.batch_size, Kernel::NUM_THREADS, 0, args, out_index_bytes);
            return true;
        }
    }
    sequence.num_splits = 1;
    sequence.workspace_words = 0;
    sequence.add(topk_kernel<Spec, false>, args.batch_size, Kernel::NUM_THREADS, 0, args, out_index_bytes);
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

template<uint32_t Threads, uint32_t MaxK>
union PublicShortTileScratch {
    using Sort = cub::BlockRadixSort<uint32_t, Threads, MaxK / Threads, uint32_t, 4, true>;
    using SortScratch = std::conditional_t<Threads == 512 && MaxK == 512,
                                           uint2[MaxK], typename Sort::TempStorage>;
    RowShared<Threads / 32, false> rank;
    SortScratch sort;
};

template<uint32_t Capacity, uint32_t Threads, uint32_t MaxK>
__global__ PPU_FP32_LAUNCH_BOUNDS(Threads, 2) void public_short_tile(TopkSelectArgs args, uint32_t out_index_bytes) {
    constexpr uint32_t Warps = Threads / 32;
    constexpr uint32_t Items = Capacity / Threads;
    constexpr uint32_t OutItems = MaxK / Threads;
    using Sort = typename PublicShortTileScratch<Threads, MaxK>::Sort;
    constexpr bool CompactSort = Threads == 512 && OutItems == 1;
    __shared__ PublicShortTileScratch<Threads, MaxK> temporary;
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

    low = __reduce_min_sync(0xffffffffu, low);
    high = __reduce_max_sync(0xffffffffu, high);
    if (lane == 0) {
        temporary.rank.minima[warp] = low;
        temporary.rank.maxima[warp] = high;
    }
    __syncthreads();
    low = __reduce_min_sync(0xffffffffu, lane < Warps ? temporary.rank.minima[lane] : 0xffffffffu);
    high = __reduce_max_sync(0xffffffffu, lane < Warps ? temporary.rank.maxima[lane] : 0u);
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
        const auto prefix = block_prefix(temporary.rank.counts[0], (__popc(above) << 16) | __popc(ties));
        const uint32_t budget = count - (prefix.total >> 16);
        const uint32_t ties_before = min(budget, prefix.exclusive & 65535u);
        uint32_t out = (prefix.exclusive >> 16) + ties_before;
        const uint32_t take = min(uint32_t(__popc(ties)), budget - ties_before);
        for (uint32_t i = 0; i < take; ++i) {
            above |= ties & (0u - ties);
            ties &= ties - 1;
        }
        while (above) {
            columns[out++] = uint32_t(__ffs(above) - 1) * Threads + thread;
            above &= above - 1;
        }
    }
    __syncthreads();
    const uint32_t fill_bits = __float_as_uint(args.value_oob_fill_value);
    if (!args.sorted_value && !args.sorted_index) {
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
        if (args.sorted_value) order[j] = pos < count ? ordered_key_from_bits(scores[index[j]]) : 0;
        else order[j] = pos < count ? ~index[j] : 0;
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
            raw[j] = args.sorted_value ? key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu) : scores[index[j]];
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
    const auto add = [&]<uint32_t Capacity, uint32_t Threads, uint32_t MaxK>() {
        if (!policy.can_fit_static_smem(sizeof(PublicShortTileScratch<Threads, MaxK>) + sizeof(uint32_t) * MaxK)) return false;
        sequence.add(public_short_tile<Capacity, Threads, MaxK>, args.batch_size, Threads, 0, args, out_index_bytes);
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
