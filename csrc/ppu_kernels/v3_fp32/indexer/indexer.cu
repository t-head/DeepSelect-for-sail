#include "../topk_arch_traits.cuh"
#include "../topk_select_common.cuh"
#include "indexer.h"

#include <cassert>

namespace topk_select_fp32 {

template<typename Index, bool SEGMENTED = false, bool GUARD_ALIGNMENT = false>
__device__ __forceinline__ void write_short_row_warp(TopkSelectArgs args, uint32_t row,
                                                      uint32_t length) {
    const uint32_t lane = threadIdx.x & 31u, k = args.topk;
    auto input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    uint32_t magnitude = 0;
    uint32_t full = length / SGLANG_SHORT_ROW_TILE * SGLANG_SHORT_ROW_TILE;
    if constexpr (GUARD_ALIGNMENT) {
        if (reinterpret_cast<uintptr_t>(input) % 16 != 0) full = 0;
    }
    for (uint32_t base = 0; base < full; base += SGLANG_SHORT_ROW_TILE) {
        uint4 w = *reinterpret_cast<const uint4*>(input + base + lane * 4);
        magnitude = max(magnitude, max(max(w.x & 0x7fffffffu, w.y & 0x7fffffffu),
                                       max(w.z & 0x7fffffffu, w.w & 0x7fffffffu)));
    }
    for (uint32_t i = full + lane; i < length; i += 32)
        magnitude = max(magnitude, input[i] & 0x7fffffffu);
    bool have_nan = magnitude > 0x7f800000u;
    if (__any_sync(0xffffffffu, have_nan)) {
        if (lane == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
        return;
    }
    if constexpr (GUARD_ALIGNMENT) {
        if (reinterpret_cast<uintptr_t>(output) % 16 != 0 || k % (16 / sizeof(Index)) != 0) {
            for (uint32_t i = lane; i < k; i += 32) {
                output[i] = i < length ? Index(int64_t(i) + offset) : Index(args.idx_oob_fill_value);
            }
            return;
        }
    }
    if constexpr (SEGMENTED && sizeof(Index) == 4) {
        if (k == 2048) {
            const uint32_t kept = min(length, k);
            const uint32_t full_vectors = kept / 4;
            const uint32_t output_vectors = k / 4;
            const uint32_t offset_bits = uint32_t(offset);
            auto* vectors = reinterpret_cast<int4*>(output);
            uint32_t vector = lane;
            for (; vector < full_vectors; vector += 32) {
                const uint32_t first = vector * 4 + offset_bits;
                vectors[vector] = {int32_t(first), int32_t(first + 1),
                                   int32_t(first + 2), int32_t(first + 3)};
            }
            const int32_t fill = args.idx_oob_fill_value;
            const uint32_t tail = kept % 4;
            if (vector == full_vectors && tail) {
                const uint32_t first = vector * 4 + offset_bits;
                vectors[vector] = {int32_t(first), tail >= 2 ? int32_t(first + 1) : fill,
                                   tail == 3 ? int32_t(first + 2) : fill, fill};
                vector += 32;
            }
            for (; vector < output_vectors; vector += 32)
                vectors[vector] = {fill, fill, fill, fill};
            return;
        }
    }
    constexpr uint32_t PER_STORE = 16 / sizeof(Index);
    for (uint32_t i = lane * PER_STORE; i < k; i += 32 * PER_STORE) {
        Index values[PER_STORE];
        #pragma unroll
        for (uint32_t e = 0; e < PER_STORE; ++e)
            values[e] = i + e < length ? Index(i + e) + offset : Index(args.idx_oob_fill_value);
        *reinterpret_cast<uint4*>(output + i) = *reinterpret_cast<const uint4*>(values);
    }
}

}  // namespace topk_select_fp32

#if defined(PPU_TOPK_REGISTER)

#include "indexer_register.cuh"

namespace topk_select_fp32 {

template<typename Index>
void plan_bounded_short_subset(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (args.topk == 512)
        sequence.add(bounded_short_register256<Index>, args.batch_size, 256, 0, args);
    else
        sequence.add(bounded_topk_kernel<Index, BoundedRegisterSpec{.capacity = 16384, .threads = 512, .skip_long = true}>, args.batch_size, 512, 0, args, 16384);
}

template<bool PIPELINE>
void plan_fixed_bounded_small(KernelSequence& sequence, const TopkSelectArgs& args) {
    const auto launch = [&]<uint32_t CAPACITY, uint32_t THREADS>() {
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = CAPACITY, .threads = THREADS, .fixed_steps = true, .pipeline = PIPELINE, .narrow_k2048 = PIPELINE}>, args.batch_size, THREADS, 0, args, 0);
    };
    if constexpr (!PIPELINE) {
        if (args.vocab_size <= 1024) return launch.template operator()<1024, 64>();
        if (args.vocab_size <= 1536) return launch.template operator()<1536, 96>();
        if (args.vocab_size <= 2048) return launch.template operator()<2048, 128>();
    }
    // Keep the existing K512 boundary. The K2048 pipeline can use the entire tile.
    constexpr uint32_t small_tile_limit = PIPELINE ? 2560u : 2559u;
    if (args.vocab_size <= small_tile_limit) {
        if constexpr (!PIPELINE) {
            if (args.topk == 512) return launch.template operator()<2560, 128>();
        }
        return launch.template operator()<2560, 160>();
    }
    if (args.vocab_size <= 3072) {
        if constexpr (!PIPELINE) {
            if (args.topk == 512) return launch.template operator()<3072, 128>();
        }
        return launch.template operator()<3072, 192>();
    }
    if (args.vocab_size <= 3584) return launch.template operator()<3584, 224>();
    if (args.vocab_size <= 4096) return launch.template operator()<4096, 256>();
    if (args.vocab_size <= 5120) return launch.template operator()<5120, 160>();
    if (args.vocab_size <= 6144) return launch.template operator()<6144, 192>();
    if (args.vocab_size <= 7168) return launch.template operator()<7168, 224>();
    launch.template operator()<8192, 256>();
}

void plan_register_bitplane(KernelSequence& sequence, const TopkSelectArgs& args, bool split_short_rows) {
    if (args.vocab_size <= 8192) {
        if (args.topk == 2048 && args.vocab_size > 7168) {
            sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.fixed_steps = true, .narrow_k2048 = true}>, args.batch_size, 256, 0, args, 0);
        } else if (args.topk == 2048) {
            plan_fixed_bounded_small<true>(sequence, args);
        } else {
            plan_fixed_bounded_small<false>(sequence, args);
        }
    }
    else if (args.vocab_size <= 10240)
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 12288, .threads = 384, .fixed_steps = true}>, args.batch_size, 384, 0, args, 0);
    else if (args.vocab_size <= 12288) {
        const auto launch = [&]<uint32_t CAPACITY>() {
            constexpr uint32_t THREADS = CAPACITY / 32;
            if (split_short_rows) {
                const uint32_t short_blocks = (args.batch_size - 1) / K512_SHORT_ROWS_PER_CTA + 1;
                sequence.add(bounded_k512_short_subset, short_blocks, 64, 0, args, K512_SHORT_SUBSET_CAPACITY);
                sequence.add(bounded_topk_above<CAPACITY, THREADS, true>,
                             args.batch_size, THREADS, 0, args, K512_SHORT_SUBSET_CAPACITY);
            } else {
                sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = CAPACITY, .threads = THREADS, .fixed_steps = true, .pipeline = true}>, args.batch_size, THREADS, 0, args, 0);
            }
        };
        if (args.topk == 512 && args.vocab_size <= 11u * 1024) launch.template operator()<11u * 1024>();
        else launch.template operator()<12288>();
    } else if (args.vocab_size <= 16384)
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 16384, .threads = 512, .fixed_steps = true}>, args.batch_size, 512, 0, args, 0);
    else if (args.vocab_size <= 18432)
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 18432, .threads = 576, .fixed_steps = true, .pipeline = true}>, args.batch_size, 576, 0, args, 0);
    else if (args.vocab_size <= 20480)
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 20480, .threads = 640, .fixed_steps = true, .pipeline = true}>, args.batch_size, 640, 0, args, 0);
    else if (args.vocab_size <= 24576)
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 24576, .threads = 768, .fixed_steps = true}>, args.batch_size, 768, 0, args, 0);
    else
        sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 32768, .threads = 1024, .fixed_steps = true}>, args.batch_size, 1024, 0, args, 0);
}

void plan_fixed_low_wave_medium(KernelSequence& sequence, const TopkSelectArgs& args) {
    sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.capacity = 16384, .threads = 1024, .fixed_steps = true, .pipeline = true}>, args.batch_size, 1024, 0, args, 0);
}

void plan_fixed_low_wave_narrow(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (args.vocab_size <= 2560)
        sequence.add(bounded_topk_kernel_low_wave<2560, 128>, args.batch_size, 128, 0, args);
    else if (args.vocab_size <= 5120)
        sequence.add(bounded_topk_kernel_low_wave<5120>, args.batch_size, 160, 0, args);
    else if (args.vocab_size <= 6144)
        sequence.add(bounded_topk_kernel_low_wave<6144>, args.batch_size, 192, 0, args);
    else if (args.vocab_size <= 7168)
        sequence.add(bounded_topk_kernel_low_wave<7168>, args.batch_size, 224, 0, args);
    else
        sequence.add(bounded_topk_kernel_low_wave<8192>, args.batch_size, 256, 0, args);
}

void plan_fixed_high_wave_narrow(KernelSequence& sequence, const TopkSelectArgs& args) {
    const auto launch = [&]<uint32_t CAPACITY, uint32_t THREADS>() {
        sequence.add(bounded_topk_kernel_low_wave<CAPACITY, THREADS, true>, args.batch_size, THREADS, 0, args);
    };
    if (args.vocab_size <= 2560u) launch.template operator()<2560, 128>();
    else if (args.vocab_size <= 3072u) launch.template operator()<3072, 192>();
    else if (args.vocab_size <= 4096u) launch.template operator()<4096, 128>();
    else if (args.vocab_size <= 5120u) launch.template operator()<5120, 160>();
    else if (args.vocab_size <= 6144u) launch.template operator()<6144, 192>();
    else if (args.vocab_size <= 7168u) launch.template operator()<7168, 224>();
    else launch.template operator()<8192, 256>();
}

void plan_fixed_bounded_long_subset(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (args.vocab_size <= 12288)
        sequence.add(bounded_topk_above<12288, 384, false>,
                     args.batch_size, 384, 0, args, FIXED_MEDIUM_RADIX_MAX_END);
    else
        sequence.add(bounded_topk_above<16384, 512, false>,
                     args.batch_size, 512, 0, args, FIXED_MEDIUM_RADIX_MAX_END);
}

void plan_fixed_bounded_8k_subsets(KernelSequence& sequence, const TopkSelectArgs& args) {
    // An extra key per lane covers the columns just beyond the 8 Ki tile.
    if (args.vocab_size <= 8192u + 256u) {
        // A separate short-row grid keeps its register usage off the long-row path.
        if (args.topk == 512 && reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
            args.stride_output_index_batch % 4 == 0) {
            const uint32_t short_blocks = (args.batch_size + K512_TAIL_ROWS_PER_CTA - 1) /
                                          K512_TAIL_ROWS_PER_CTA;
            sequence.add(bounded_k512_tail_warp_rows, short_blocks, K512_TAIL_THREADS, 0, args, K512_TAIL_WARP_CAPACITY);
            sequence.add(bounded_topk_single_tail<true>, args.batch_size, K512_TAIL_THREADS, 0, args, K512_TAIL_WARP_CAPACITY);
        } else {
            sequence.add(bounded_topk_single_tail<false>, args.batch_size, K512_TAIL_THREADS, 0, args, K512_TAIL_WARP_CAPACITY);
        }
        return;
    }
    sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.skip_long = true, .fixed_steps = true}>, args.batch_size, 256, 0, args, SGLANG_SAMPLE_CAPACITY);
    plan_fixed_bounded_long_subset(sequence, args);
}

void plan_fixed_prefill_short_rows(KernelSequence& sequence, const TopkSelectArgs& args) {
    sequence.add(bounded_topk_kernel<int32_t, BoundedRegisterSpec{.skip_long = true, .fixed_steps = true}>, args.batch_size, 256, 0, args, SGLANG_SAMPLE_CAPACITY);
}

void plan_fixed_medium_k512(KernelSequence& sequence, const TopkSelectArgs& args) {
    sequence.add(bounded_k512_medium_rows<false>, args.batch_size, 512, 0, args, 0);
}

void plan_bounded_short_16k(KernelSequence& sequence, const TopkSelectArgs& args) {
    sequence.add(bounded_k512_medium_rows<true>, args.batch_size, 512, 0, args, 2 * SGLANG_SAMPLE_CAPACITY);
}

void plan_short_identity(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t exec_units) {
    // One CTA per row keeps parallel stores available when a warp-per-row grid is small.
    if (args.topk == 2048 && args.batch_size < 8u * exec_units) {
        if (args.batch_size < 4u * exec_units)
            sequence.add(short_identity_cta<512>, args.batch_size, 512, 0, args);
        else
            sequence.add(short_identity_cta<256>, args.batch_size, 256, 0, args);
        return;
    }
    if (args.topk == 2048)
        sequence.add(short_identity<true, 4>, (args.batch_size + 3) / 4, 128, 0, args);
    else
        sequence.add(short_identity<false>, (args.batch_size + 7) / 8, 256, 0, args);
}

void plan_register_split(KernelSequence& sequence, const TopkSelectArgs& args) {
    const uint32_t splits = args.ppu_split_count;
    const uint32_t span = ((args.vocab_size + splits - 1) / splits + 511u) & ~511u;
    const uint32_t grid = args.batch_size * splits;
    if (span <= 4096)
        sequence.add(bounded_split_with_short_rows<4096, 256, false>, grid, 256, 0, args);
    else if (span <= 8192)
        sequence.add(bounded_split_with_short_rows<8192, 256, false>, grid, 256, 0, args);
    else if (span <= 12288)
        sequence.add(bounded_split_with_short_rows<12288, 384, false>, grid, 384, 0, args);
    else if (span <= 16384)
        sequence.add(bounded_split_with_short_rows<16384, 512, false>, grid, 512, 0, args);
    else
        throw std::invalid_argument("unsupported Indexer split capacity");

    switch (splits * args.topk) {
        case 1024:
            sequence.add(bounded_split_with_short_rows<1024, 64, true>, args.batch_size, 64, 0, args);
            return;
        case 2048:
            sequence.add(bounded_split_with_short_rows<2048, 128, true>, args.batch_size, 128, 0, args);
            return;
        case 4096:
            sequence.add(bounded_split_with_short_rows<4096, 256, true>, args.batch_size, 256, 0, args);
            return;
        case 8192:
            sequence.add(bounded_split_with_short_rows<8192, 256, true>, args.batch_size, 256, 0, args);
            return;
        default:
            throw std::invalid_argument("unsupported Indexer merge capacity");
    }
}

template void plan_bounded_short_subset<int32_t>(KernelSequence& sequence, const TopkSelectArgs&);

}  // namespace topk_select_fp32

#elif defined(PPU_TOPK_HISTOGRAM)

#include <cassert>
#include <stdexcept>
#include <hggc_fp16.h>
#include "indexer.h"
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"

namespace topk_select_fp32 {
constexpr unsigned K512_COMPACT_VECTORS = 4;
constexpr uint32_t kShortRowSplit = 2 * SGLANG_SAMPLE_CAPACITY;

#include "indexer_stream_exact.cuh"
#include "indexer_speculative.cuh"
#include "indexer_cooperative.cuh"


void plan_grouped_sample_topk(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    const uint32_t num_cus = policy.sched_units;
    const uint32_t resident512 = policy.ctas_per_unit(512) * num_cus;
    const uint32_t resident1024 = policy.ctas_per_unit(1024) * num_cus;
    const auto padded = [&](uint32_t resident) {
        return ((args.batch_size + resident - 1) / resident) * resident;
    };
    const uint32_t slots512 = padded(resident512), slots1024 = padded(resident1024);
    const bool use_1024 = args.batch_size <= 4u * num_cus || uint64_t(slots1024) * 10 < uint64_t(slots512) * 9;
    if (args.vocab_size <= 131072) {
        if (use_1024) {
            const uint32_t grid = args.batch_size + (args.batch_size + 31) / 32;
            sequence.add(indexer::sample_collect_compacted_rows<1024>, grid, 1024, 0, args);
        } else {
            const uint32_t grid = args.batch_size + (args.batch_size + 15) / 16;
            sequence.add(indexer::sample_collect_compacted_rows<512>, grid, 512, 0, args);
        }
    } else if (use_1024) {
        sequence.add(indexer::sample_collect_grouped_short_rows<1024>, args.batch_size, 1024, 0, args);
    } else {
        sequence.add(indexer::sample_collect_grouped_short_rows<512>, args.batch_size, 512, 0, args);
    }
    sequence.add(indexer::sample_recover_compact_row<512, int32_t, false, false, true>, args.batch_size, 512, 0, args, 0);
}

void plan_fixed_medium_k512(KernelSequence& sequence, const TopkSelectArgs& args);

void plan_fixed_radix_topk(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t num_cus) {
    const bool unaligned = !fixed_radix_input_aligned(args);
    if (!unaligned && args.vocab_size > 8192 && args.vocab_size <= FIXED_RADIX_RESIDENT_CAPACITY &&
        args.batch_size >= 8u * num_cus) {
        plan_fixed_bounded_8k_subsets(sequence, args);
        return;
    }
    const bool adaptive_grid = args.batch_size >= (args.vocab_size <= 32768 ? 8u : 4u) * num_cus;
    if (!unaligned && args.vocab_size > FIXED_RADIX_RESIDENT_CAPACITY && adaptive_grid) {
        if (args.vocab_size <= 12288) {
            // Cover at least two short-grid blocks per CU to amortize the second launch.
            const bool split_short = args.batch_size >= 2u * K512_SHORT_ROWS_PER_CTA * num_cus;
            plan_register_bitplane(sequence, args, split_short);
        } else if (args.vocab_size <= 16384) {
            // Near 12 Ki, very deep grids can amortize the separate short-row pass.
            if (args.batch_size < 512u * num_cus || args.vocab_size > 13u * 1024u) {
                plan_fixed_medium_k512(sequence, args);
                return;
            }
            sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.threads = 128, .candidate_cap = SGLANG_LOCAL_CAPACITY, .columns_only = true, .short_subset = true}>, args.batch_size, 128, 0, args, SGLANG_SAMPLE_CAPACITY - 1);
            sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.threads = 256, .skip_short = true, .candidate_cap = 4096}>, args.batch_size, 256, 0, args, SGLANG_SAMPLE_CAPACITY - 1);
        } else if (args.vocab_size <= 65536 && args.batch_size >= 8u * num_cus) {
            sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.threads = 256, .candidate_cap = 4096, .columns_only = true}>, args.batch_size, 256, 0, args, 0);
        } else if (args.vocab_size > 65536 && args.batch_size >= 64u * num_cus) {
            // Deeper grids benefit from processing four times as many short rows per wave.
            if (args.batch_size >= 128u * num_cus)
                sequence.add(indexer::exact_short_subset<int32_t, ExactShortSpec{.try_sparse = true}>,
                             args.batch_size, 128, 0, args, RowLengthWindow::packed_short(0, kShortRowSplit));
            else if (args.end_ptr && !args.return_value && !args.sorted_value && !args.sorted_index &&
                     reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
                     args.stride_output_index_batch % 4 == 0)
                plan_bounded_short_16k(sequence, args);
            else
                sequence.add(indexer::exact_short_subset<int32_t, ExactShortSpec{.threads = 512, .try_sparse = true}>,
                             args.batch_size, 512, 0, args, RowLengthWindow::packed_short(0, kShortRowSplit));
            sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.skip_short = true, .candidate_cap = 4096, .columns_only = true}>,
                         args.batch_size, 512, 0, args, kShortRowSplit);
        } else if (args.vocab_size > 32768) {
            // A full compacted stripe spans four vectors per thread.
            constexpr uint32_t compacted_stripe = 512u * 4u * K512_COMPACT_VECTORS;
            if (args.vocab_size % compacted_stripe == 0 && args.batch_size < 8u * num_cus) {
                sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.candidate_cap = 4096, .retain_under = true, .dense_rank = true}>, args.batch_size, 512, 0, args, 0);
            } else {
                sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.candidate_cap = 4096, .retain_under = true}>, args.batch_size, 512, 0, args, 0);
            }
        } else {
            sequence.add(indexer::adaptive_speculative_topk<int32_t, AdaptiveSpeculativeSpec{.candidate_cap = 4096}>, args.batch_size, 512, 0, args, 0);
        }
        return;
    }
    constexpr uint32_t fixed_bounded_capacity = 32768;
    // Prefer the original vector scan at very high occupancy in the
    // middle width band, where reserving more registers can cost a wave.
    const bool bounded_grid = args.vocab_size <= FIXED_RADIX_RESIDENT_CAPACITY ||
                              args.vocab_size > 16384 || args.batch_size < 8u * num_cus;
    const bool four_warp_narrow = args.topk == 512 && args.vocab_size > 2048;
    const bool narrow_grid = (four_warp_narrow || args.batch_size >= 8u * num_cus) &&
                             args.vocab_size >= 2u * args.topk && args.vocab_size < 5u * args.topk;
    const bool regular_bounded = args.batch_size >= 2u * num_cus &&
        (narrow_grid || (args.vocab_size >= 5u * args.topk &&
                         args.vocab_size <= fixed_bounded_capacity && bounded_grid));
    const bool narrow_one_wave = args.batch_size >= num_cus && args.topk == 512 &&
                                 args.vocab_size > 1536 && args.vocab_size <= 2048;
    const bool low_occupancy_bounded = args.batch_size < 2u * num_cus &&
        (narrow_one_wave || (args.vocab_size > 4096 && args.vocab_size <= 16384));
    if (!unaligned && (regular_bounded || low_occupancy_bounded)) {
        plan_register_bitplane(sequence, args);
        return;
    }
    if (unaligned) {
        if (args.batch_size < 2u * num_cus)
            sequence.add(indexer::exact_topk<512, int32_t>, args.batch_size, 512, 0, args);
        else
            sequence.add(indexer::exact_topk<256, int32_t>, args.batch_size, 256, 0, args);
    } else if (args.vocab_size <= 16384u) {
        plan_register_bitplane(sequence, args);
    } else if (args.batch_size < 2u * num_cus) {
        sequence.add(indexer::stream_exact_midwidth<1024, int32_t>, args.batch_size, 1024, 0, args);
    } else if (args.batch_size < 4u * num_cus) {
        sequence.add(indexer::stream_exact_midwidth<512, int32_t>, args.batch_size, 512, 0, args);
    } else {
        sequence.add(indexer::stream_exact_midwidth<256, int32_t>, args.batch_size, 256, 0, args);
    }
}

template<typename Index>
void plan_sglang_topk(KernelSequence& sequence, const TopkSelectArgs& a, uint32_t num_cus) {
    const bool compact_rank = a.topk <= SGLANG_LOCAL_CAPACITY / 2;
    const uintptr_t output_start = reinterpret_cast<uintptr_t>(a.output_index);
    const bool adaptive_layout = sglang_adaptive_layout<Index>(a, num_cus);
    const bool adaptive = a.batch_size >= 4u * num_cus && adaptive_layout;
    // At low occupancy the existing exact CTA uses more threads per row.
    const bool medium_width = a.vocab_size > 16384 && a.vocab_size <= 32768;
    if constexpr (sizeof(Index) == 4) {
        if (use_k2048_large_prefill_exact<Index>(a, num_cus)) {
            plan_fixed_prefill_short_rows(sequence, a);
            sequence.add(indexer::stream_exact_prefill_long_rows<256, Index>, a.batch_size, 256, 0, a, SGLANG_SAMPLE_CAPACITY);
            return;
        }
        if (use_k2048_low_wave_exact<Index>(a, num_cus)) {
            sequence.add(indexer::stream_exact_midwidth<1024, Index>, a.batch_size, 1024, 0, a);
            return;
        }
        if (use_k2048_midwidth_exact<Index>(a, num_cus)) {
            const bool use_wide_cta = a.batch_size >= 4u * num_cus && a.batch_size < 8u * num_cus &&
                                      a.vocab_size >= 7u * SGLANG_SAMPLE_CAPACITY;
            if (use_midwidth_tail_cta(a, num_cus) || use_wide_cta)
                sequence.add(indexer::stream_exact_midwidth<1024, Index, false>, a.batch_size, 1024, 0, a);
            else if (a.batch_size >= 8u * num_cus && a.batch_size < 12u * num_cus) {
                if (a.batch_size < 11u * num_cus && a.vocab_size > 7u * SGLANG_SAMPLE_CAPACITY &&
                    a.vocab_size < 8u * SGLANG_SAMPLE_CAPACITY)
                    sequence.add(indexer::stream_exact_midwidth<1024, Index>, a.batch_size, 1024, 0, a);
                else
                    sequence.add(indexer::stream_exact_midwidth<512, Index>, a.batch_size, 512, 0, a);
            }
            else
                sequence.add(indexer::stream_exact_midwidth<512, Index, false>, a.batch_size, 512, 0, a);
            return;
        }
        if (a.topk == 2048 && a.vocab_size > 4096 && a.vocab_size <= 6144 &&
            a.batch_size < num_cus && a.end_ptr && !a.return_value && !a.sorted_value && !a.sorted_index) {
            plan_register_bitplane(sequence, a);
            return;
        }
        if (a.topk == 2048 && a.vocab_size > 8192 && a.vocab_size <= 16384 &&
            a.batch_size < num_cus && a.end_ptr && !a.return_value &&
            !a.sorted_value && !a.sorted_index) {
            if (a.vocab_size > 12288 && reinterpret_cast<uintptr_t>(a.input) % 16 == 0 &&
                a.stride_input_batch % 4 == 0 && output_start % 16 == 0) {
                plan_fixed_low_wave_medium(sequence, a);
                return;
            }
            plan_register_bitplane(sequence, a);
            return;
        }
        if (a.topk == 2048 && a.vocab_size > 8192 && a.vocab_size <= 8192u + 256u &&
            a.batch_size >= 4u * num_cus && a.batch_size < 8u * num_cus && a.end_ptr && !a.return_value &&
            !a.sorted_value && !a.sorted_index && output_start % 16 == 0) {
            plan_fixed_bounded_8k_subsets(sequence, a);
            return;
        }
        // Keep the eight-wave threshold at the widest tile of this band.
        const uint32_t stream_min_waves = medium_width && a.vocab_size < 32768u ? 4u : 8u;
        if (a.topk == 2048 && a.vocab_size > 8192 && a.vocab_size <= 32768 &&
            a.batch_size >= stream_min_waves * num_cus && adaptive_layout && output_start % 16 == 0) {
            if (a.batch_size <= 32u * num_cus)
                sequence.add(indexer::stream_exact_long_subset<int, ExactLongSpec{.aggregate_vector = true}>, a.batch_size, 256, 0, a, a.vocab_size > 32768 ? kShortRowSplit + 1 : 0);
            else
                sequence.add(indexer::stream_exact_long_subset<int, ExactLongSpec{}>, a.batch_size, 256, 0, a, a.vocab_size > 32768 ? kShortRowSplit + 1 : 0);
            return;
        }
    }
    if (compact_rank && a.vocab_size > 32768 && a.batch_size < 8u * num_cus) {
        if (sizeof(Index) == 4 && a.topk == 512 && adaptive_layout &&
            a.vocab_size <= 65536 && a.batch_size >= 2u * num_cus && a.batch_size < 4u * num_cus) {
            sequence.add(indexer::adaptive_speculative_topk<Index, AdaptiveSpeculativeSpec{.candidate_cap = 4096, .distributed = true}>, a.batch_size, 512, 0, a, 0);
        } else {
            sequence.add(indexer::exact_topk<256, Index>, a.batch_size, 256, 0, a);
        }
    } else if (!sequence.workspace_words && !compact_rank && adaptive && a.batch_size >= 8u * num_cus &&
               a.vocab_size >= 32768 && a.vocab_size < 131072) {
        // Amortize the second short-row launch across at least 32 rows per CU.
        if (a.batch_size >= 32u * num_cus) {
            sequence.add(indexer::register_short_rows<512, Index>, a.batch_size, 512, 0, a, SGLANG_SAMPLE_CAPACITY);
            sequence.add(indexer::exact_short_subset<Index, ExactShortSpec{}>, a.batch_size, 128, 0, a, RowLengthWindow::packed_short(SGLANG_SAMPLE_CAPACITY + 1, kShortRowSplit));
        } else {
            sequence.add(indexer::exact_short_subset<Index, ExactShortSpec{}>, a.batch_size, 128, 0, a, RowLengthWindow::packed_short(0, kShortRowSplit));
        }
        sequence.add(indexer::stream_exact_long_subset<int, ExactLongSpec{}>, a.batch_size, 256, 0, a, a.vocab_size > 32768 ? kShortRowSplit + 1 : 0);
    } else if (sequence.workspace_words && a.ppu_split_count > 1) {
        if (sizeof(Index)==4 && a.topk==2048 && !a.return_value && !a.sorted_value && !a.sorted_index && adaptive_layout) {
            constexpr uint32_t finish_split = 65536;
            const uint32_t finish_grid = a.vocab_size <= finish_split ? a.batch_size : num_cus;
            const auto launch = [&]<bool CERTIFY_SPLIT_BOUNDARY>() {
                if (a.batch_size >= 2u * num_cus && a.vocab_size > 262144u && a.vocab_size <= 524288u) {
                    sequence.add(indexer::sample_pivot<512, 8192>, a.batch_size, 512, 0, a);
                } else if (a.vocab_size <= 262144u) {
                    // Up to 256 Ki, 4096 pivot samples maintain >= 32 top-K samples (K=2048) at 24v/96s latency.
                    sequence.add(indexer::sample_pivot<1024, 4096>, a.batch_size, 1024, 0, a);
                } else if (a.vocab_size <= 524288u) {
                    // 256 Ki..512 Ki uses 8192 pivot samples to keep >= 32 top-K samples and avoid L24 variance recovery.
                    sequence.add(indexer::sample_pivot<1024, 8192>, a.batch_size, 1024, 0, a);
                } else {
                    sequence.add(indexer::sample_pivot<1024>, a.batch_size, 1024, 0, a);
                }
                const dim3 grid(a.batch_size, a.ppu_split_count);
                const uint32_t split_width = (a.vocab_size + a.ppu_split_count - 1) / a.ppu_split_count;
                if (a.batch_size < 8u && split_width <= 8192u)
                    sequence.add(indexer::sample_collect<512, false>, grid, 512, 0, a);
                else if (!CERTIFY_SPLIT_BOUNDARY && a.batch_size >= 2u * num_cus &&
                         a.vocab_size > 262144u && a.vocab_size <= 524288u)
                    sequence.add(indexer::sample_collect<512, false, false, true>, grid, 512, 0, a);
                else
                    sequence.add(indexer::sample_collect<1024, false, CERTIFY_SPLIT_BOUNDARY>, grid, 1024, 0, a);
                sequence.add(indexer::sample_finish_failed_band<1024, CERTIFY_SPLIT_BOUNDARY>, finish_grid, 1024, 0, a, finish_split);
            };
            if (a.vocab_size > 65536 && a.vocab_size <= 131072) launch.template operator()<true>();
            else launch.template operator()<false>();
        } else
            sequence.add(indexer::exact_topk<1024, Index>, a.batch_size, 1024, 0, a);
    } else if (sequence.workspace_words) {
        if (sizeof(Index) == 4 && a.topk == 2048 && adaptive_layout &&
            !a.return_value && !a.sorted_value && !a.sorted_index &&
            a.batch_size >= 8u * num_cus && a.vocab_size >= 32768 && a.vocab_size <= 65536) {
            // Retain this path in the width band protected by the training inputs.
            sequence.add(indexer::exact_short_subset<Index, ExactShortSpec{.classify_lengths = true}>, a.batch_size, 128, 0, a, RowLengthWindow::packed_short(0, kShortRowSplit));
            sequence.add(indexer::stream_exact_long_subset<int, ExactLongSpec{.filter_batch = true}>, a.batch_size, 256, 0, a, a.vocab_size > 32768 ? kShortRowSplit + 1 : 0);
            sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.filter_short = true, .paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .filter_batch = true, .max_samples = 2048u, .positive_columns = true}>, a.batch_size, 512, 0, a, kShortRowSplit);
            sequence.add(indexer::sample_recover_compact_row<512, Index, true, true>, a.batch_size, 512, 0, a, kShortRowSplit);
        } else if (a.batch_size >= 8 * num_cus) {
            const bool use_simt_short = sizeof(Index) == 4 && adaptive_layout && !a.return_value &&
                !a.sorted_value && !a.sorted_index && a.end_ptr &&
                output_start % 16 == 0 && a.stride_output_index_batch % 4 == 0;
            if (use_simt_short && (a.batch_size <= 16u * num_cus || a.batch_size >= 64u * num_cus))
                plan_bounded_short_16k(sequence, a);
            else if (a.batch_size <= 16u * num_cus)
                sequence.add(indexer::register_short_rows<512, Index, false, true>, a.batch_size, 512, 0, a, kShortRowSplit);
            else if (a.batch_size >= 64u * num_cus)
                sequence.add(indexer::exact_short_subset<Index, ExactShortSpec{.threads = 512, .try_sparse = true}>,
                             a.batch_size, 512, 0, a, RowLengthWindow::packed_short(0, kShortRowSplit));
            else
                sequence.add(indexer::exact_short_subset<Index, ExactShortSpec{}>, a.batch_size, 128, 0, a, RowLengthWindow::packed_short(0, kShortRowSplit));
            // For one split, the 48-column sample spacing needs at most
            // 2,048 slots up to 96 Ki. The spread retry uses the same bound.
            if (a.vocab_size <= 48u * 2048u)
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.filter_short = true, .paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 2048u, .positive_columns = true}>, a.batch_size, 512, 0, a, kShortRowSplit);
            else if (a.vocab_size < 262144u)
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.filter_short = true, .paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 4096u, .positive_columns = true}>, a.batch_size, 512, 0, a, kShortRowSplit);
            else
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.filter_short = true, .paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 8192u, .positive_columns = true}>, a.batch_size, 512, 0, a, kShortRowSplit);
            sequence.add(indexer::sample_recover_compact_row<512, Index, true>, a.batch_size, 512, 0, a, kShortRowSplit);
        } else {
            const uint32_t slots512 = ((a.batch_size + 4 * num_cus - 1) / (4 * num_cus)) * (4 * num_cus);
            const uint32_t slots1024 = ((a.batch_size + 2 * num_cus - 1) / (2 * num_cus)) * (2 * num_cus);
            if (a.batch_size <= 4 * num_cus || uint64_t(slots1024) * 10 < uint64_t(slots512) * 9) {
                // Below 256 Ki, a single split uses at most 4,096 pivot samples.
                if ((a.batch_size >= 4u * num_cus && a.vocab_size >= 98304u && a.vocab_size < 262144u) ||
                    (a.vocab_size > 128000u && a.vocab_size < 262144u))
                    sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 1024, .paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 4096u, .positive_columns = true}>, a.batch_size, 1024, 0, a, kShortRowSplit);
                else
                    sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 1024, .paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 8192u, .positive_columns = true}>, a.batch_size, 1024, 0, a, kShortRowSplit);
            } else {
                // Below 256 Ki, a single split uses at most 4,096 pivot samples.
                if (a.vocab_size < 262144u)
                    sequence.add(indexer::sample_collect_finish<int32_t, SampleCollectSpec{.paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 4096u, .positive_columns = true}>, a.batch_size, 512, 0, a, kShortRowSplit);
                else
                    sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.paired_loads = true, .dense_mid_sample = true, .skip_empty_tiles = true, .max_samples = 8192u, .positive_columns = true}>, a.batch_size, 512, 0, a, kShortRowSplit);
            }
            sequence.add(indexer::sample_recover_compact_row<512, Index>, a.batch_size, 512, 0, a, kShortRowSplit);
        }
    } else if (a.batch_size >= 8 * num_cus && a.vocab_size < 16384) {
        sequence.add(indexer::exact_topk<128, Index>, a.batch_size, 128, 0, a);
    } else if (a.batch_size >= 4 * num_cus) {
        sequence.add(indexer::exact_topk<256, Index>, a.batch_size, 256, 0, a);
    } else {
        sequence.add(indexer::exact_topk<1024, Index>, a.batch_size, 1024, 0, a);
    }
}
void plan_wide_sample(KernelSequence& sequence, const TopkSelectArgs& args,
                      const ArchPolicy& policy, WideSampleMode mode) {
    switch (mode) {
        case WideSampleMode::grouped:
            plan_grouped_sample_topk(sequence, args, policy);
            return;
        case WideSampleMode::automatic:
            plan_sglang_topk<int32_t>(sequence, args, policy.sched_units);
            return;
    }
    throw std::invalid_argument("unsupported Indexer sampling mode");
}

template<uint32_t Threads>
static bool can_fit_indexer_stream(const ArchPolicy& policy) {
    using Shared = indexer::detail::Shared<Threads>;
    using Histogram = indexer::detail::StreamingHistogram<Threads>;
    return policy.can_fit_static_smem(sizeof(Shared) + sizeof(Histogram));
}

bool plan_indexer_oom(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    if (policy.use_tuned_indexer) {
        // M890P keeps its fixed recovery launches. Check the budget for 810E.
        const bool ppu15 = policy.target == PpuTarget::Ppu15;
        if (policy.waves(args.batch_size) < 4.0f) {
            if (ppu15 || can_fit_indexer_stream<1024>(policy)) {
                sequence.add(indexer::stream_exact_midwidth<1024, int32_t>, args.batch_size, 1024, 0, args);
                return true;
            }
        } else if (ppu15 || can_fit_indexer_stream<512>(policy)) {
            sequence.add(indexer::stream_exact_midwidth<512, int32_t>, args.batch_size, 512, 0, args);
            return true;
        }
        // A missing fallback must not prevent a launch with an available workspace.
        return try_plan_indexer_stream(sequence, args, policy);
    }
    if (!try_plan_indexer_stream(sequence, args, policy))
        throw std::runtime_error("DeepSelect PPU: insufficient static shared memory for Indexer recovery");
    return true;
}

bool try_plan_indexer_stream(KernelSequence& sequence, const TopkSelectArgs& args,
                            const ArchPolicy& policy) {
    const auto add = [&]<uint32_t Threads>() {
        if (!can_fit_indexer_stream<Threads>(policy)) return false;
        sequence.num_splits = 1;
        sequence.workspace_words = 0;
        sequence.add(indexer::stream_exact_midwidth<Threads, int32_t>, args.batch_size, Threads, 0, args);
        return true;
    };
    return (policy.waves(args.batch_size) <= policy.wide_cta_max_waves &&
            add.template operator()<512>()) || add.template operator()<256>();
}

void plan_indexer_stream(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    if (!try_plan_indexer_stream(sequence, args, policy))
        throw std::runtime_error("DeepSelect PPU: insufficient static shared memory for Indexer");
}

void plan_generic_indexer(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    constexpr uint32_t register_tile = 16384;
    const bool aligned_input = reinterpret_cast<uintptr_t>(args.input) % 16 == 0 &&
        args.stride_input_batch % 4 == 0;
    const auto waves = policy.waves(args.batch_size);
    if (aligned_input && args.topk == 512 && args.vocab_size > register_tile &&
        args.vocab_size <= 16 * register_tile && waves < policy.split_max_waves) {
        uint32_t splits = 2;
        while (args.vocab_size > splits * register_tile) splits *= 2;
        sequence.num_splits = splits;
        sequence.workspace_words = int64_t(args.batch_size) * splits * args.topk * 2;
        auto split_args = args;
        split_args.ppu_split_count = splits;
        plan_register_split(sequence, split_args);
        return;
    }
    if (aligned_input && args.vocab_size <= std::min(policy.max_reg_bitplane_elems, 8192u) &&
        args.topk == 2048) {
        plan_register_bitplane(sequence, args);
        return;
    }
    // Grouped sampling needs the M890 shared-memory layout. Other devices
    // use the exact streaming kernels below.
    if (policy.target == PpuTarget::Ppu15 && aligned_input && args.topk == 2048 &&
        args.vocab_size >= policy.wide_sample_min_elems &&
        waves >= policy.split_max_waves && policy.can_fit_static_smem(128 * 1024)) {
        sequence.workspace_words = int64_t(args.batch_size) * SGLANG_WORKSPACE_WORDS;
        plan_grouped_sample_topk(sequence, args, policy);
        return;
    }
    if (!aligned_input && policy.can_fit_static_smem(sizeof(indexer::detail::Shared<256>))) {
        sequence.add(indexer::exact_topk<256, int32_t>, args.batch_size, 256, 0, args);
        return;
    }
    plan_indexer_stream(sequence, args, policy);
}

template void plan_sglang_topk<int32_t>(KernelSequence& sequence, const TopkSelectArgs&, uint32_t);
} // namespace topk_select_fp32

#else
#error "Select a native FP32 TopK compilation group"
#endif
