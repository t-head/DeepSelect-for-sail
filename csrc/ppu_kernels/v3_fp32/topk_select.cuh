#pragma once

#include "structs.h"
#include "general_topk.h"
#include "ppu_kernels/config.h"

#include <cub/block/block_radix_sort.cuh>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/common_parts.cuh"

namespace topk_select_fp32 {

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
    using Base::take_action_when_have_nan;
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
            assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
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
    static __device__ __forceinline__ void merge_kernel_devfunc(
        const TopkSelectArgs& args, SharedMemoryPlanBase& smem) {
        uint32_t row = blockIdx.x;
        int length = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (length < 0 || uint32_t(length) > args.vocab_size) {
            assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
            return;
        }
        uint32_t count = min(uint32_t(length), args.topk), survivor_buf = 0;
        Base::init_shared_memory(smem, threadIdx.x / 32, INVALID_PAIR);
        uint32_t candidates = args.ppu_split_count * args.topk;
        const auto input = static_cast<const uint64_t*>(args.ppu_workspace) + uint64_t(row) * candidates;
        if (count) {
            for (uint32_t base = 0; base < candidates; base += NUM_EXTRA_SLOTS) {
                uint32_t size = min(candidates - base, NUM_EXTRA_SLOTS);
                bool have_nan = false;
                for (uint32_t i = threadIdx.x; i < size; i += NUM_THREADS) {
                    uint64_t pair = input[base + i];
                    smem.incoming_topk_pairs[i] = pair;
                    have_nan |= uint32_t(pair) != uint32_t(INT_MAX) && is_nan_bits(uint32_t(pair >> 32));
                }
                if (__syncthreads_or(have_nan)) {
                    take_action_when_have_nan(args, row);
                    return;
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

inline void check_launch() {
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

template<typename Config>
void launch_row_ctas(const TopkSelectArgs& args) {
    static_assert(std::is_same_v<typename Config::ValueT, float>);
    using Kernel = TopkSelectKernelFP32<Config>;
    hggcStream_t stream = args.stream;
    if constexpr (Config::max_topk <= 1024) {
        if (args.ppu_split_count > 1) {
            using PartialConfig = TopkSelectConfig<float, int32_t, false, false, true,
                Config::max_topk, Config::num_threads, 1, Config::elements_per_round, 4096, 3>;
            using PartialKernel = TopkSelectKernelFP32<PartialConfig>;
            bool bounded_merge = false;
            if constexpr (std::is_same_v<typename Config::OutIdxT, int32_t> &&
                          !Config::sorted_value && !Config::sorted_index && !Config::return_value) {
                bounded_merge = args.end_ptr && args.topk == 512 &&
                    args.vocab_size > 16384 && args.vocab_size <= 131072 && args.ppu_split_count <= 16;
            }
            if (!bounded_merge || !launch_fixed_bounded_partial(args))
                topk_kernel<PartialKernel, true><<<args.batch_size * args.ppu_split_count, Kernel::NUM_THREADS, 0, stream>>>(args);
            check_launch();
            if (bounded_merge)
                launch_fixed_bounded_merge(args);
            else
                merge_topk_kernel<Kernel><<<args.batch_size, Kernel::NUM_THREADS, 0, stream>>>(args);
            check_launch();
            return;
        }
    }
    topk_kernel<Kernel><<<args.batch_size, Kernel::NUM_THREADS, 0, stream>>>(args);
    check_launch();
}

}  // namespace topk_select_fp32
