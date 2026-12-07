#pragma once

#include "topk_arch_policy.h"
#include "topk_arch_traits.cuh"

#include "topk_select_common.cuh"
#include "ppu_kernels/config.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <kerutils/device/device.cuh>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/common_parts.cuh"

namespace topk_select_fp32 {

// Both direct selection and pivot retries use these row kernels for k <= 1024.
template<typename Index, bool SV, bool SI, bool RV, typename Launch>
void dispatch_small_row(uint32_t k, Launch launch) {
    if (k <= 512)
        launch.template operator()<TopkSelectConfig<float, Index, SV, SI, RV, 512, 512, 1, 8192, 4096, 3>>();
    else
        launch.template operator()<TopkSelectConfig<float, Index, SV, SI, RV, 1024, 512, 1, 8192, 4096, 3>>();
}

constexpr uint64_t INVALID_PAIR = (uint64_t(0xff800000u) << 32) | uint32_t(INT_MAX);

using topk_select_common::Prefix;
using topk_select_common::block_prefix;
using topk_select_common::copy_async;
using topk_select_common::arrive_copy;
using topk_select_common::wait_full;
using topk_select_common::is_nan_bits;
using topk_select_common::key_from_bits;
using topk_select_common::census_key;

template<typename Config>
class TopkSelectKernelFP32 : public topk_select_common::TopkSelectKernelBase<Config> {
    using Base = topk_select_common::TopkSelectKernelBase<Config>;
public:
    using OutIdxT = typename Base::OutIdxT;
    using EpilogueT = typename Base::EpilogueT;
    using Base::NUM_THREADS;
    using Base::NUM_WARPS;
    using Base::MAX_TOPK;
    using Base::TARGET_OCCUPANCY;
    using Base::NUM_ELEMS_PER_ROUND;
    using Base::NUM_ELEMS_PER_THREAD_PER_ROUND;
    using Base::NUM_ELEMS_PER_SEG;
    using Base::NUM_LOAD_BUFS;
    static constexpr uint32_t PREFETCH_DEPTH = NUM_LOAD_BUFS - 1;
    using Base::RECONSTRUCT_THRESHOLD;
    using Base::NUM_EXTRA_SLOTS;
    using Base::NUM_RECONSTRUCT_BUCKET_SLOTS;
    using Base::compute_equal_quota_and_prefix;
    using Base::clear_reconstruct_histograms;
    static __device__ __forceinline__ void take_action_when_have_nan(const TopkSelectArgs& args, uint32_t row) {
        if (threadIdx.x != 0) return;
        if (args.abort_when_nan_found) {
            kerutils::trap();
        } else {
            static_cast<OutIdxT*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
        }
    }
    using Base::NUM_TAIL_ELEMS;
    using Base::NUM_TAIL_SEGS;
    using Base::NUM_ELEMS_IN_INIT_WINDOW;
    using Base::NUM_INIT_ROUNDS_MAX;
    using Base::NUM_SEGS_PER_ROUND;
    using Base::NUM_ISSUE_WARPS;
    using Base::NUM_SEGS_PER_ISSUE_WARP;
    using Base::sw_msk;
    using Base::sw_elem;
    using Base::sw_b128;
    static constexpr uint32_t NUM_INIT_VALUES_PER_THREAD = NUM_ELEMS_IN_INIT_WINDOW / NUM_THREADS;
    static constexpr uint32_t NUM_RECONSTRUCT_WORDS_PER_THREAD =
        (((MAX_TOPK + NUM_EXTRA_SLOTS) / 2 + NUM_THREADS - 1) / NUM_THREADS) | 1u;
    using Base::PERM_ADD_BASE;
    using Base::PERM_MUL_PRIME;
    using BlockRadixSortT = cub::BlockRadixSort<uint32_t, NUM_THREADS,
        MAX_TOPK / NUM_THREADS, uint32_t, 4, true>;
    using BlockRadixSortTempStorageT = typename BlockRadixSortT::TempStorage;
    static_assert(NUM_THREADS == 256 || NUM_THREADS == 512);
    static_assert(MAX_TOPK == 512 || MAX_TOPK == 1024 || MAX_TOPK == 4096);
    static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND == 16 && NUM_SEGS_PER_ROUND == NUM_WARPS);
    static_assert(NUM_LOAD_BUFS == 2 && PREFETCH_DEPTH == 1 && RECONSTRUCT_THRESHOLD == 4096);
    static_assert(NUM_ELEMS_PER_SEG == 512 && TARGET_OCCUPANCY == 1);
    static_assert(sizeof(BlockRadixSortTempStorageT) <= NUM_EXTRA_SLOTS * sizeof(uint64_t));
    static_assert(MAX_VOCAB_SIZE / NUM_ELEMS_PER_SEG <= NUM_EXTRA_SLOTS * 2);

    using SharedMemoryPlanBase = typename Base::SharedMemoryPlanBase;
    static_assert(sizeof(SharedMemoryPlanBase) <= 256 * 1024);

    static __device__ __forceinline__ uint32_t get_permuted_seg_idx(
        uint32_t linear, uint32_t len, uint32_t mul, uint32_t reciprocal) {
        // original_index bounds the segment to [0, len). With reciprocal =
        // floor((2^32 - 1) / len), the quotient is at most one below the exact
        // quotient for any uint32_t numerator, so one subtraction is sufficient.
        uint32_t mixed = linear * mul + PERM_ADD_BASE;
        uint32_t remainder = mixed - __umulhi(mixed, reciprocal) * len;
        return remainder >= len ? remainder - len : remainder;
    }
    static __device__ __forceinline__ uint32_t permutation_reciprocal(uint32_t divisor) {
        // Generate floor(UINT32_MAX / divisor) with exact bounded integer steps.
        // The direct division candidate failed full-kernel validation on PPU.
        uint32_t quotient = 0, remainder = 0;
        #pragma unroll
        for (int bit = 31; bit >= 0; --bit) {
            remainder = (remainder << 1) | 1u;
            bool take = remainder >= divisor;
            remainder -= take ? divisor : 0u;
            quotient = (quotient << 1) | uint32_t(take);
        }
        return quotient;
    }
    struct InputLayout {
        uint32_t length, num_input_segs, num_perm_segs, num_perm_elems;
        uint32_t tail_padded, total_padded, num_rounds, num_init_rounds;
        uint32_t init_padded, perm_len, perm_mul, perm_reciprocal;
        __device__ explicit InputLayout(uint32_t n) : length(n) {
            num_input_segs = (n + NUM_ELEMS_PER_SEG - 1) / NUM_ELEMS_PER_SEG;
            num_perm_segs = num_input_segs > 16 ? (num_input_segs - 1) / NUM_TAIL_SEGS * NUM_TAIL_SEGS : 0;
            num_perm_elems = num_perm_segs * NUM_ELEMS_PER_SEG;
            tail_padded = num_perm_segs ? NUM_TAIL_ELEMS : num_input_segs * NUM_ELEMS_PER_SEG;
            total_padded = tail_padded + num_perm_elems;
            num_rounds = (total_padded + NUM_ELEMS_PER_ROUND - 1) / NUM_ELEMS_PER_ROUND;
            num_init_rounds = min(num_rounds, NUM_INIT_ROUNDS_MAX);
            init_padded = min(total_padded, NUM_ELEMS_IN_INIT_WINDOW);
            perm_len = max(num_perm_segs, 1u);
            perm_mul = PERM_MUL_PRIME % perm_len;
            perm_reciprocal = num_perm_segs ? permutation_reciprocal(perm_len) : 0u;
        }
        __device__ __forceinline__ uint32_t original_index(uint32_t logical) const {
            if (logical >= total_padded) return INT_MAX;
            if (!num_perm_segs) return logical < length ? logical : uint32_t(INT_MAX);
            if (logical < tail_padded) {
                uint32_t index = num_perm_elems + logical;
                return index < length ? index : uint32_t(INT_MAX);
            }
            uint32_t e = logical - tail_padded;
            return get_permuted_seg_idx(e / NUM_ELEMS_PER_SEG, perm_len, perm_mul, perm_reciprocal) * NUM_ELEMS_PER_SEG
                + e % NUM_ELEMS_PER_SEG;
        }
    };
    struct PivotAndQuota { uint32_t pivot_key, start_pos_in_collector, eq_quota, cnt_nan; };

    // Issue loads for a single round of NUM_ELEMS_PER_ROUND elements, which is
    static __device__ __forceinline__ void issue_loads_for_round(
        uint32_t* dst, __mbarrier_t* full, const uint32_t* input,
        const InputLayout& layout, uint32_t absolute_round) {
        uint32_t warp = threadIdx.x / 32, lane = threadIdx.x & 31;
        if (warp >= NUM_ISSUE_WARPS) return;
        bool aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
        #pragma unroll
        for (uint32_t s = 0; s < NUM_SEGS_PER_ISSUE_WARP; ++s) {
            uint32_t local_seg = warp + s * NUM_ISSUE_WARPS;
            uint32_t logical_base = absolute_round * NUM_ELEMS_PER_ROUND + local_seg * NUM_ELEMS_PER_SEG;
            // Each physical segment is contiguous, including the possibly partial tail.
            uint32_t segment_base = layout.original_index(logical_base);
            #pragma unroll
            for (uint32_t w = 0; w < 4; ++w) {
                uint32_t e = local_seg * NUM_ELEMS_PER_SEG + (lane + w * 32) * 4;
                uint32_t index = segment_base == uint32_t(INT_MAX) ? uint32_t(INT_MAX) :
                    segment_base + (lane + w * 32) * 4;
                uint32_t* dest = dst + sw_elem(e);
                if (aligned && index != uint32_t(INT_MAX) && index + 3 < layout.length) {
                    copy_async<16>(dest, input + index);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0; j < 4; ++j) {
                        uint32_t idx = index + j;
                        if (segment_base != uint32_t(INT_MAX) && idx < layout.length)
                            copy_async<4>(dest + j, input + idx);
                        else dest[j] = uint32_t(INVALID_PAIR >> 32);
                    }
                }
            }
        }
        arrive_copy(full);
    }
    static __device__ __forceinline__ void find_pivot_in_histogram(
        SharedMemoryPlanBase& smem, const uint32_t* histogram, uint32_t rank) {
        if (threadIdx.x < 32) {
            bool whole = Base::template find_pivot_in_histogram<true>(smem, histogram, rank, threadIdx.x);
            if (threadIdx.x == 0) smem.whole_bucket = whole;
        }
    }

    template<typename ForEach>
    static __device__ __forceinline__ PivotAndQuota compute_pivot_and_quota(
        SharedMemoryPlanBase& smem, uint32_t k, const ForEach& for_each) {
        find_pivot_in_histogram(smem, smem.reconstruct_bucket_counter[0], k);
        __syncthreads();
        uint32_t prefix = smem.reconstruct_pivot_bucket, rank = smem.reconstruct_num_should_select, bytes = 1;
        #pragma unroll
        for (uint32_t r = 1; r < 4; ++r) {
            if (smem.whole_bucket) break;
            uint32_t* dst = smem.reconstruct_bucket_counter[r & 1];
            uint32_t* clear = smem.reconstruct_bucket_counter[(r & 1) ^ 1];
            for_each([&](uint64_t pair) {
                if (uint32_t(pair) != uint32_t(INT_MAX)) {
                    uint32_t key = census_key(uint32_t(pair >> 32));
                    // Only the current radix prefix contributes to the next pivot.
                    if ((key >> (32 - r * 8)) == prefix) {
                        uint32_t bucket = (key >> (24 - r * 8)) & 255u;
                        atomicAdd(dst + bucket, 1u);
                    }
                }
            });
            if (threadIdx.x < 65) reinterpret_cast<uint4*>(clear)[threadIdx.x] = uint4{0, 0, 0, 0};
            __syncthreads();
            find_pivot_in_histogram(smem, dst, rank);
            __syncthreads();
            prefix = (prefix << 8) | smem.reconstruct_pivot_bucket;
            rank = smem.reconstruct_num_should_select;
            ++bytes;
        }
        uint32_t pivot = prefix << ((4 - bytes) * 8), gt = 0, eq = 0, nan = 0;
        for_each([&](uint64_t pair) {
            if (uint32_t(pair) != uint32_t(INT_MAX)) {
                uint32_t key = census_key(uint32_t(pair >> 32));
                gt += key > pivot;
                eq += key == pivot;
                nan += is_nan_bits(uint32_t(pair >> 32));
            }
        });
        auto quotas = compute_equal_quota_and_prefix(gt, eq, k, threadIdx.x / 32, threadIdx.x & 31, smem.warp_cnt);
        return {pivot, quotas.start_pos_in_collector, quotas.eq_quota, nan};
    }
    static __device__ __forceinline__ bool select_pair(uint64_t pair, uint32_t pivot, uint32_t& quota) {
        if (uint32_t(pair) == uint32_t(INT_MAX)) return false;
        uint32_t key = census_key(uint32_t(pair >> 32));
        bool equal = key == pivot && quota != 0;
        quota -= equal;
        return key > pivot || equal;
    }
    static __device__ __forceinline__ uint32_t initialize_survivors(
        SharedMemoryPlanBase& smem, const InputLayout& layout, uint32_t k, bool& have_nan) {
        const uint32_t* init = reinterpret_cast<const uint32_t*>(smem.incoming_topk_pairs);
        uint32_t words = layout.init_padded / 4;
        for (uint32_t r = 0; r < layout.num_init_rounds; ++r) {
            wait_full(&smem.init_full_bar[r].state, 0);
            #pragma unroll
            for (uint32_t j = 0; j < NUM_ELEMS_PER_ROUND / (4 * NUM_THREADS); ++j) {
                uint32_t word = threadIdx.x + (r * NUM_ELEMS_PER_ROUND / (4 * NUM_THREADS) + j) * NUM_THREADS;
                if (word < words) {
                    uint4 values = reinterpret_cast<const uint4*>(init)[sw_b128(word)];
                    uint32_t bits[4]{values.x, values.y, values.z, values.w};
                    #pragma unroll
                    for (uint32_t e = 0; e < 4; ++e)
                        if (layout.original_index(word * 4 + e) != uint32_t(INT_MAX))
                            atomicAdd(smem.reconstruct_bucket_counter[0] + (census_key(bits[e]) >> 24), 1u);
                }
            }
        }
        uint32_t floor = words / NUM_THREADS, rem = words % NUM_THREADS;
        uint32_t start = (threadIdx.x * floor + min(uint32_t(threadIdx.x), rem)) * 4;
        uint32_t size = (floor + (threadIdx.x < rem)) * 4;
        uint32_t local[NUM_INIT_VALUES_PER_THREAD];
        #pragma unroll
        for (uint32_t j = 0; j < NUM_INIT_VALUES_PER_THREAD / 4; ++j) {
            if (j * 4 == size) break;
            uint4 values = reinterpret_cast<const uint4*>(init)[sw_b128(start / 4 + j)];
            local[j * 4] = values.x;
            local[j * 4 + 1] = values.y;
            local[j * 4 + 2] = values.z;
            local[j * 4 + 3] = values.w;
        }
        __syncthreads();
        auto for_each = [&](const auto& fn) {
            #pragma unroll
            for (uint32_t j = 0; j < NUM_INIT_VALUES_PER_THREAD; ++j) {
                if (j == size) break;
                fn((uint64_t(local[j]) << 32) | layout.original_index(start + j));
            }
        };
        PivotAndQuota pivot = compute_pivot_and_quota(smem, k, for_each);
        have_nan |= pivot.cnt_nan != 0;
        uint32_t out = pivot.start_pos_in_collector, quota = pivot.eq_quota;
        for_each([&](uint64_t pair) {
            if (select_pair(pair, pivot.pivot_key, quota)) smem.surviving_topk_pairs[0][out++] = pair;
        });
        __syncthreads();
        return pivot.pivot_key;
    }
    static __device__ __forceinline__ uint4 load_candidate_word(
        const SharedMemoryPlanBase& smem, uint32_t survivor_buf, uint32_t word) {
        const uint64_t* source = word < MAX_TOPK / 2 ? smem.surviving_topk_pairs[survivor_buf] + word * 2 :
            smem.incoming_topk_pairs + (word * 2 - MAX_TOPK);
        return *reinterpret_cast<const uint4*>(source);
    }
    static __device__ __forceinline__ uint32_t reconstruct(
        SharedMemoryPlanBase& smem, uint32_t extra, uint32_t k, uint32_t& survivor_buf, bool& have_nan) {
        clear_reconstruct_histograms(smem, threadIdx.x);
        if (threadIdx.x == 0 && (extra & 1u)) smem.incoming_topk_pairs[extra] = INVALID_PAIR;
        __syncthreads();
        uint32_t words = (MAX_TOPK + ((extra + 1u) & ~1u)) / 2;
        uint32_t per_thread = ((words + NUM_THREADS - 1) / NUM_THREADS) | 1u;
        uint32_t start = threadIdx.x * per_thread;
        uint32_t count = start < words ? min(per_thread, words - start) : 0u;
        auto for_each = [&](const auto& fn) {
            // Re-read the shared combined view each pass, keeping only one b128 word live.
            #pragma unroll 1
            for (uint32_t j = 0; j < NUM_RECONSTRUCT_WORDS_PER_THREAD; ++j) {
                if (j == count) break;
                uint4 word = load_candidate_word(smem, survivor_buf, start + j);
                fn((uint64_t(word.y) << 32) | word.x);
                fn((uint64_t(word.w) << 32) | word.z);
            }
        };
        for_each([&](uint64_t pair) {
            if (uint32_t(pair) != uint32_t(INT_MAX))
                atomicAdd(smem.reconstruct_bucket_counter[0] + (census_key(uint32_t(pair >> 32)) >> 24), 1u);
        });
        __syncthreads();
        PivotAndQuota pivot = compute_pivot_and_quota(smem, k, for_each);
        have_nan |= pivot.cnt_nan != 0;
        uint32_t out = pivot.start_pos_in_collector, quota = pivot.eq_quota;
        for_each([&](uint64_t pair) {
            if (select_pair(pair, pivot.pivot_key, quota)) smem.surviving_topk_pairs[survivor_buf ^ 1][out++] = pair;
        });
        __syncthreads();
        survivor_buf ^= 1;
        return pivot.pivot_key;
    }
    static __device__ __forceinline__ uint32_t collect_round(
        SharedMemoryPlanBase& smem, const InputLayout& layout, uint32_t main_round,
        uint32_t incoming_count, uint32_t threshold) {
        uint32_t slot = main_round % NUM_LOAD_BUFS;
        wait_full(&smem.aiu_load_full_bar[slot].state, main_round / NUM_LOAD_BUFS);
        uint32_t chunk = threadIdx.x * NUM_ELEMS_PER_THREAD_PER_ROUND;
        uint32_t mask = sw_msk(chunk), chunk_mask = mask & 15u;
        uint32_t base = chunk ^ (mask & ~15u);
        uint32_t absolute_round = layout.num_init_rounds + main_round;
        uint32_t logical = absolute_round * NUM_ELEMS_PER_ROUND + chunk, hits = 0;
        // Initialization consumes the tail. Main rounds contain only complete
        // permuted segments; a thread's 16-element chunk never crosses a segment.
        static_assert(NUM_ELEMS_IN_INIT_WINDOW >= NUM_TAIL_ELEMS);
        static_assert(NUM_ELEMS_IN_INIT_WINDOW % NUM_ELEMS_PER_SEG == 0);
        static_assert(NUM_ELEMS_PER_SEG % NUM_ELEMS_PER_THREAD_PER_ROUND == 0);
        if (logical < layout.total_padded) {
            #pragma unroll
            for (uint32_t j = 0; j < NUM_ELEMS_PER_THREAD_PER_ROUND; j += 4) {
                // The swizzle only exchanges whole four-element groups.
                uint4 word = *reinterpret_cast<const uint4*>(
                    smem.aiu_load_buf[slot] + base + (j ^ chunk_mask));
                uint32_t values[4]{word.x, word.y, word.z, word.w};
                #pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    uint32_t bits = values[e];
                    if (is_nan_bits(bits) || key_from_bits(bits) > threshold) hits |= 1u << (j + e);
                }
            }
        }
        // The final barrier below protects warp_cnt until every reader has finished.
        Prefix prefix = block_prefix<false>(smem.warp_cnt, __popc(hits));
        uint32_t out = incoming_count + prefix.exclusive;
        uint32_t offset_in_segment = chunk % NUM_ELEMS_PER_SEG;
        uint32_t segment_base = hits ? layout.original_index(logical - offset_in_segment) : 0u;
        while (hits) {
            uint32_t j = __ffs(hits) - 1;
            hits &= hits - 1u;
            smem.incoming_topk_pairs[out++] = (uint64_t(smem.aiu_load_buf[slot][base + (j ^ chunk_mask)]) << 32) |
                                   (segment_base + offset_in_segment + j);
        }
        __syncthreads();
        return incoming_count + prefix.total;
    }
    template<bool PARTIAL>
    static __device__ __forceinline__ void finish(
        SharedMemoryPlanBase& smem, const TopkSelectArgs& args, uint32_t row,
        uint32_t first, uint32_t length, uint32_t survivor_buf, uint32_t count, bool have_nan) {
        if constexpr (PARTIAL) {
            auto output = static_cast<uint64_t*>(args.ppu_workspace) + uint64_t(blockIdx.x) * args.topk;
            for (uint32_t i = threadIdx.x; i < args.topk; i += NUM_THREADS) {
                uint64_t pair = INVALID_PAIR;
                if (have_nan) {
                    if (i == 0) pair = uint64_t(0x7fc00000u) << 32;
                } else if (i < count) {
                    pair = smem.surviving_topk_pairs[survivor_buf][i];
                    pair = (pair & 0xffffffff00000000ull) | (uint32_t(pair) + first);
                }
                output[i] = pair;
            }
        } else {
            if (have_nan) take_action_when_have_nan(args, row);
            else Base::template stage_output_and_epilogue<Config::sorted_index>(
                smem, args, row, length, survivor_buf, threadIdx.x / 32, threadIdx.x & 31);
        }
    }
    template<bool PARTIAL>
    static __device__ __forceinline__ void shortcut(
        SharedMemoryPlanBase& smem, const TopkSelectArgs& args, const InputLayout& layout,
        uint32_t row, uint32_t first) {
        const uint32_t* init = reinterpret_cast<const uint32_t*>(smem.incoming_topk_pairs);
        for (uint32_t r = 0; r < layout.num_init_rounds; ++r) wait_full(&smem.init_full_bar[r].state, 0);
        bool have_nan = false;
        for (uint32_t i = threadIdx.x; i < layout.length; i += NUM_THREADS) {
            uint32_t bits = init[sw_elem(i)];
            smem.surviving_topk_pairs[0][i] = (uint64_t(bits) << 32) | i;
            have_nan |= is_nan_bits(bits);
        }
        have_nan = __syncthreads_or(have_nan) != 0;
        finish<PARTIAL>(smem, args, row, first, layout.length, 0, layout.length, have_nan);
    }
    // Partial top-k selection is used when the input is split into multiple segments.
    template<bool PARTIAL>
    static __device__ __forceinline__ void topk_select_kernel_devfunc(
        const TopkSelectArgs& args, SharedMemoryPlanBase& smem, uint32_t block = blockIdx.x) {
        uint32_t shift = PARTIAL ? __ffs(args.ppu_split_count) - 1 : 0;
        uint32_t row = block >> shift;
        int length = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (length < 0 || uint32_t(length) > args.vocab_size) {
            if (threadIdx.x == 0) kerutils::trap();
            return;
        }
        uint32_t first = 0;
        if constexpr (PARTIAL) {
            uint32_t segment_size = (((args.vocab_size + args.ppu_split_count - 1) >> shift) + 511u) & ~511u;
            first = min((block & (args.ppu_split_count - 1)) * segment_size, uint32_t(length));
            length = min(uint32_t(length) - first, segment_size);
        }
        InputLayout layout{uint32_t(length)};
        const uint32_t* input = static_cast<const uint32_t*>(args.input) +
            uint64_t(row) * args.stride_input_batch + first;
        Base::init_shared_memory(smem, threadIdx.x / 32, INVALID_PAIR);
        for (uint32_t r = 0; r < layout.num_init_rounds; ++r)
            issue_loads_for_round(reinterpret_cast<uint32_t*>(smem.incoming_topk_pairs) + r * NUM_ELEMS_PER_ROUND,
                &smem.init_full_bar[r].state, input, layout, r);
        if (uint32_t(length) <= args.topk) {
            shortcut<PARTIAL>(smem, args, layout, row, first);
            return;
        }
        uint32_t main_rounds = layout.num_rounds - layout.num_init_rounds;
        for (uint32_t r = 0; r < PREFETCH_DEPTH; ++r)
            if (r < main_rounds) issue_loads_for_round(smem.aiu_load_buf[r], &smem.aiu_load_full_bar[r].state,
                input, layout, layout.num_init_rounds + r);
        bool have_nan = false;
        uint32_t threshold = initialize_survivors(smem, layout, args.topk, have_nan);
        uint32_t incoming_count = 0, survivor_buf = 0;
        for (uint32_t r = 0; r < main_rounds; ++r) {
            if (r + PREFETCH_DEPTH < main_rounds) {
                uint32_t next = r + PREFETCH_DEPTH, slot = next % NUM_LOAD_BUFS;
                issue_loads_for_round(smem.aiu_load_buf[slot], &smem.aiu_load_full_bar[slot].state,
                    input, layout, layout.num_init_rounds + next);
            }
            incoming_count = collect_round(smem, layout, r, incoming_count, threshold);
            if (incoming_count >= RECONSTRUCT_THRESHOLD) {
                threshold = reconstruct(smem, incoming_count, args.topk, survivor_buf, have_nan);
                incoming_count = 0;
            }
        }
        if (incoming_count) reconstruct(smem, incoming_count, args.topk, survivor_buf, have_nan);
        have_nan = __syncthreads_or(have_nan) != 0;
        finish<PARTIAL>(smem, args, row, first, length, survivor_buf, args.topk, have_nan);
    }
    template<bool CertifiedNanFree = false, typename Pairs>
    static __device__ __forceinline__ void select_candidate_pairs(
        const TopkSelectArgs& args, SharedMemoryPlanBase& smem, uint32_t row, uint32_t length,
        Pairs input, uint32_t candidates) {
        uint32_t count = min(length, args.topk), survivor_buf = 0;
        Base::init_shared_memory(smem, threadIdx.x / 32, INVALID_PAIR);
        if (count) {
            for (uint32_t base = 0; base < candidates; base += NUM_EXTRA_SLOTS) {
                uint32_t size = min(candidates - base, NUM_EXTRA_SLOTS);
                bool have_nan = false;
                for (uint32_t i = threadIdx.x; i < size; i += NUM_THREADS) {
                    uint64_t pair = input[base + i];
                    smem.incoming_topk_pairs[i] = pair;
                    if constexpr (!CertifiedNanFree)
                        have_nan |= uint32_t(pair) != uint32_t(INT_MAX) && is_nan_bits(uint32_t(pair >> 32));
                }
                if constexpr (CertifiedNanFree) {
                    __syncthreads();
                } else {
                    if (__syncthreads_or(have_nan)) {
                        take_action_when_have_nan(args, row);
                        return;
                    }
                }
                reconstruct(smem, size, count, survivor_buf, have_nan);
            }
        }
        if constexpr (Config::sorted_index) {
            constexpr uint32_t ITEMS = MAX_TOPK / NUM_THREADS;
            uint32_t keys[ITEMS], values[ITEMS];
            #pragma unroll
            for (uint32_t j = 0; j < ITEMS; ++j) {
                uint64_t pair = smem.surviving_topk_pairs[survivor_buf][threadIdx.x * ITEMS + j];
                keys[j] = uint32_t(pair);
                values[j] = uint32_t(pair >> 32);
            }
            __syncthreads();
            auto& temp = *reinterpret_cast<BlockRadixSortTempStorageT*>(smem.incoming_topk_pairs);
            BlockRadixSortT(temp).Sort(keys, values);
            uint32_t* raw_values = reinterpret_cast<uint32_t*>(smem.surviving_topk_pairs[survivor_buf ^ 1]);
            uint32_t* indices = raw_values + MAX_TOPK;
            #pragma unroll
            for (uint32_t j = 0; j < ITEMS; ++j) {
                uint32_t i = threadIdx.x * ITEMS + j;
                indices[i] = keys[j];
                raw_values[i] = values[j];
            }
            __syncthreads();
            EpilogueT::write_outputs(args, row, count, indices, raw_values, __float_as_uint(args.value_oob_fill_value));
        } else {
            Base::template stage_output_and_epilogue<Config::sorted_index>(
                smem, args, row, length, survivor_buf, threadIdx.x / 32, threadIdx.x & 31);
        }
    }

    // The caller has certified that the flags cover all winners and no NaN.
    template<typename Mask, typename Column>
    static __device__ __forceinline__ void select_flagged_pairs(
        const TopkSelectArgs& args, SharedMemoryPlanBase& smem, uint32_t row,
        const Mask* masks, uint32_t words, Column column) {
        constexpr uint32_t mask_bits = sizeof(Mask) * 8;
        constexpr uint32_t round_capacity = NUM_ELEMS_PER_ROUND / mask_bits;
        constexpr uint32_t words_per_round = round_capacity < NUM_THREADS ? round_capacity : NUM_THREADS;
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        const uint32_t warp = threadIdx.x / 32;
        Base::init_shared_memory(smem, warp, INVALID_PAIR);
        uint32_t incoming = 0, survivors = 0;
        bool have_nan = false;
        for (uint32_t base = 0; base < words; base += words_per_round) {
            const uint32_t word = base + threadIdx.x;
            uint32_t mask = threadIdx.x < words_per_round && word < words ? masks[word] : 0;
            const Prefix prefix = block_prefix<false>(smem.warp_cnt, __popc(mask));
            uint32_t out = incoming + prefix.exclusive;
            while (mask) {
                const uint32_t bit = __ffs(mask) - 1;
                const uint32_t col = column(word, bit);
                smem.incoming_topk_pairs[out++] = (uint64_t(scores[col]) << 32) | col;
                mask &= mask - 1;
            }
            __syncthreads();
            incoming += prefix.total;
            if (incoming >= RECONSTRUCT_THRESHOLD) {
                reconstruct(smem, incoming, args.topk, survivors, have_nan);
                incoming = 0;
            }
        }
        if (incoming) reconstruct(smem, incoming, args.topk, survivors, have_nan);
        Base::template stage_output_and_epilogue<false>(
            smem, args, row, args.vocab_size, survivors, warp, threadIdx.x & 31);
    }

    static __device__ __forceinline__ void merge_kernel_devfunc(
        const TopkSelectArgs& args, SharedMemoryPlanBase& smem) {
        const uint32_t row = blockIdx.x;
        const int length = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (length < 0 || uint32_t(length) > args.vocab_size) {
            if (threadIdx.x == 0) kerutils::trap();
            return;
        }
        const uint32_t candidates = args.ppu_split_count * args.topk;
        const auto* input = static_cast<const uint64_t*>(args.ppu_workspace) + uint64_t(row) * candidates;
        select_candidate_pairs(args, smem, row, uint32_t(length), input, candidates);
    }
};

template<typename Kernel, bool PARTIAL = false>
__global__ __launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY)
void topk_kernel(TopkSelectArgs args) {
    __shared__ typename Kernel::SharedMemoryPlanBase smem;
    Kernel::template topk_select_kernel_devfunc<PARTIAL>(args, smem);
}

template<typename Kernel>
__global__ __launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY)
void merge_topk_kernel(TopkSelectArgs args) {
    __shared__ typename Kernel::SharedMemoryPlanBase smem;
    Kernel::merge_kernel_devfunc(args, smem);
}

template<typename Config>
bool plan_row_ctas(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    static_assert(std::is_same_v<typename Config::ValueT, float>);
    using Kernel = TopkSelectKernelFP32<Config>;
    if (!policy.can_fit_static_smem(sizeof(typename Kernel::SharedMemoryPlanBase))) return false;
    if constexpr (Config::max_topk <= 1024) {
        if (args.ppu_split_count > 1) {
            using PartialConfig = TopkSelectConfig<float, int32_t, false, false, true,
                Config::max_topk, Config::num_threads, 1, Config::elements_per_round, 4096, 3>;
            using PartialKernel = TopkSelectKernelFP32<PartialConfig>;
            if (!policy.can_fit_static_smem(sizeof(typename PartialKernel::SharedMemoryPlanBase))) return false;
            sequence.add(topk_kernel<PartialKernel, true>, args.batch_size * args.ppu_split_count,
                         Kernel::NUM_THREADS, 0, args);
            sequence.add(merge_topk_kernel<Kernel>, args.batch_size, Kernel::NUM_THREADS, 0, args);
            return true;
        }
    }
    sequence.add(topk_kernel<Kernel>, args.batch_size, Kernel::NUM_THREADS, 0, args);
    return true;
}

// Small outputs need only the leading levels of the sorting network.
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

template<typename Index, uint32_t Capacity, uint32_t Threads, uint32_t MaxK>
__global__ PPU_FP32_LAUNCH_BOUNDS(Threads, 2) void public_short_tile(TopkSelectArgs args) {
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
    auto* indices = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;

    uint32_t keys[Items >= 16 ? 32 : Items]{};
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
        if (thread == 0) {
            if (args.abort_when_nan_found) kerutils::trap();
            else indices[0] = 0x3f3f3f3f;
        }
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
    uint32_t order[OutItems], index[OutItems];
    #pragma unroll
    for (uint32_t j = 0; j < OutItems; ++j) {
        const uint32_t pos = thread * OutItems + j;
        index[j] = pos < count ? columns[pos] : 0;
        if (args.sorted_value) order[j] = pos < count ? ordered_key_from_bits(scores[index[j]]) : 0;
        else order[j] = pos < count ? ~index[j] : 0;
    }
    if (args.sorted_value || args.sorted_index) {
        if constexpr (CompactSort) {
            const uint2 sorted = sort_short_tile_output({order[0], index[0]}, count, temporary.sort);
            order[0] = sorted.x;
            index[0] = sorted.y;
        } else {
            Sort(temporary.sort).SortDescending(order, index);
        }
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
    #pragma unroll
    for (uint32_t j = 0; j < OutItems; ++j) {
        const uint32_t pos = thread * OutItems + j;
        if (pos < args.topk) {
            indices[pos] = pos < count ? Index(int64_t(index[j]) + offset) : Index(args.idx_oob_fill_value);
            values[pos] = pos < count ? raw[j] : __float_as_uint(args.value_oob_fill_value);
        }
    }
}

template<typename Index, bool SV, bool SI, bool RV, PublicRowSpec Spec>
using PublicConfig = TopkSelectConfig<float, Index, SV, SI, RV, Spec.max_topk,
    Spec.threads, 1, Spec.elements_per_round, Spec.reconstruct_threshold, 3>;

template<typename Index>
bool plan_public_row_ctas(KernelSequence& sequence, const TopkSelectArgs& args,
                          const ArchPolicy& policy) {
    const auto select = [&]<bool SV, bool SI, bool RV>() {
        const auto add = [&]<PublicRowSpec Spec>() {
            return plan_row_ctas<PublicConfig<Index, SV, SI, RV, Spec>>(sequence, args, policy);
        };
        if (args.topk > 1024) return add.template operator()<kPublicK4096_256T>();
        const bool compact_first = !policy.use_m890_tuned_routes &&
            policy.waves(args.batch_size) > policy.wide_cta_max_waves;
        if (!compact_first) {
            const bool fits = args.topk <= 512 ? add.template operator()<kPublicSmall512T>() :
                                                 add.template operator()<kPublicLarge512T>();
            if (fits) return true;
        }
        return add.template operator()<kPublicCompact256T>();
    };
    if (args.sorted_value) return select.template operator()<true, false, true>();
    if (args.sorted_index) {
        if (args.return_value) return select.template operator()<false, true, true>();
        return select.template operator()<false, true, false>();
    }
    if (args.return_value) return select.template operator()<false, false, true>();
    return select.template operator()<false, false, false>();
}

template<typename Index>
bool plan_public_short_tile(KernelSequence& sequence, const TopkSelectArgs& args,
                            const ArchPolicy& policy) {
    const auto add = [&]<uint32_t Capacity, uint32_t Threads, uint32_t MaxK>() {
        if (!policy.can_fit_static_smem(sizeof(PublicShortTileScratch<Threads, MaxK>) + sizeof(uint32_t) * MaxK)) return false;
        sequence.add(public_short_tile<Index, Capacity, Threads, MaxK>, args.batch_size, Threads, 0, args);
        return true;
    };
    const auto select = [&]<uint32_t Capacity, uint32_t Threads>() {
        if (args.topk <= 512) return add.template operator()<Capacity, Threads, 512>();
        return add.template operator()<Capacity, Threads, 1024>();
    };
    if (args.vocab_size <= 1024) return select.template operator()<1024, 256>();
    if (args.vocab_size <= 4096) return select.template operator()<4096, 256>();
    if (args.vocab_size <= 8192) return select.template operator()<8192, 256>();
    return select.template operator()<16384, 512>();
}

}  // namespace topk_select_fp32
