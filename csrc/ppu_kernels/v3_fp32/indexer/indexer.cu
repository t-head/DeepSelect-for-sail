#include "../topk_arch_traits.cuh"
#include "../topk_select_common.cuh"
#include "indexer.h"

#include <cassert>

namespace topk_select_fp32 {

template<typename Index, bool SEGMENTED = false, bool GUARD_ALIGNMENT = false, bool DECODE_MODE = true>
__device__ __forceinline__ void write_short_row_warp(TopkSelectArgs args, uint32_t row,
                                                      uint32_t length) {
    const uint32_t lane = threadIdx.x & 31u, k = args.topk;
    auto input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    if (!DECODE_MODE || !topk_decode_skip_short_nan(args)) {
        uint32_t magnitude = 0;
        uint32_t head = 0;
        if constexpr (GUARD_ALIGNMENT) {
            const uint32_t misalign = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(input) >> 2) & 3u);
            head = min((4u - misalign) & 3u, length);
            if (lane < head) magnitude = max(magnitude, input[lane] & 0x7fffffffu);
        }
        const uint32_t* aligned_in = input + head;
        const uint32_t rem = length - head;
        const uint32_t full = rem / SGLANG_SHORT_ROW_TILE * SGLANG_SHORT_ROW_TILE;
        for (uint32_t base = 0; base < full; base += SGLANG_SHORT_ROW_TILE) {
            uint4 w = *reinterpret_cast<const uint4*>(aligned_in + base + lane * 4);
            magnitude = max(magnitude, max(max(w.x & 0x7fffffffu, w.y & 0x7fffffffu),
                                           max(w.z & 0x7fffffffu, w.w & 0x7fffffffu)));
        }
        for (uint32_t i = full + lane; i < rem; i += 32)
            magnitude = max(magnitude, aligned_in[i] & 0x7fffffffu);
        bool have_nan = magnitude > 0x7f800000u;
        if (__any_sync(0xffffffffu, have_nan)) {
            write_nan_sentinel_warp<Index, DECODE_MODE>(args, output, lane);
            return;
        }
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

template<BoundedRegisterSpec Spec>
static inline void add_bounded_topk(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t last_length) {
    if (topk_increase(args))
        sequence.add(bounded_topk_kernel<int32_t, Spec, true>, args.batch_size, Spec.threads, 0, args, last_length);
    else
        sequence.add(bounded_topk_kernel<int32_t, Spec, false>, args.batch_size, Spec.threads, 0, args, last_length);
}

template<uint32_t CAPACITY, uint32_t THREADS, bool MERGE>
static inline void add_bounded_split(KernelSequence& sequence, uint32_t grid, const TopkSelectArgs& args) {
    if (topk_increase(args))
        sequence.add(bounded_split_with_short_rows<CAPACITY, THREADS, MERGE, true>, grid, THREADS, 0, args);
    else
        sequence.add(bounded_split_with_short_rows<CAPACITY, THREADS, MERGE, false>, grid, THREADS, 0, args);
}

static inline void add_bounded_k512_short_subset(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t short_blocks) {
    // Keep fast bounded_k512_short_subset<false, *> free of cold decode_next_n div/mod so VGPR stays <= 64
    // (4 CTAs/CU). Rare k=512 decode-fast calls reuse <true, *> (valid superset of fast semantics).
    const bool use_det = topk_increase(args) || topk_is_decode_mode(args);
    const bool coalesced = args.batch_size >= 512u;
    if (use_det && coalesced)
        sequence.add(bounded_k512_short_subset<true, true>, short_blocks, 256, 0, args, K512_SHORT_SUBSET_CAPACITY);
    else if (use_det)
        sequence.add(bounded_k512_short_subset<true, false>, short_blocks, 256, 0, args, K512_SHORT_SUBSET_CAPACITY);
    else if (coalesced)
        sequence.add(bounded_k512_short_subset<false, true>, short_blocks, 256, 0, args, K512_SHORT_SUBSET_CAPACITY);
    else
        sequence.add(bounded_k512_short_subset<false, false>, short_blocks, 256, 0, args, K512_SHORT_SUBSET_CAPACITY);
}

void plan_register_bitplane(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (args.vocab_size <= 1024 && args.topk == 512 && args.batch_size >= 128) {
        const uint32_t short_blocks = (args.batch_size - 1) / K512_SHORT_ROWS_PER_CTA + 1;
        add_bounded_k512_short_subset(sequence, args, short_blocks);
    } else if (args.vocab_size <= 2048 && args.topk == 512) {
        add_bounded_topk<BoundedRegisterSpec{.capacity = 2048, .threads = 128, .pipeline = true}>(sequence, args, 0);
    } else if (args.vocab_size <= 4096) {
        if (args.topk == 2048) {
            add_bounded_topk<BoundedRegisterSpec{.capacity = 4096, .threads = 256, .pipeline = true}>(sequence, args, 0);
        } else {
            add_bounded_topk<BoundedRegisterSpec{.capacity = 4096, .threads = 128, .pipeline = true}>(sequence, args, 0);
        }
    } else if (args.vocab_size <= 8192) {
        add_bounded_topk<BoundedRegisterSpec{.capacity = 8192, .threads = 256}>(sequence, args, 0);
    } else if (args.vocab_size <= 16384) {
        if (topk_increase(args) && !args.return_value && !args.sorted_value && !args.sorted_index &&
            args.topk <= 2048u) {
            add_bounded_topk<BoundedRegisterSpec{
                .capacity = 16384, .threads = 512, .pipeline = true, .raw_low_wave = true}>(sequence, args, 0);
        } else {
            add_bounded_topk<BoundedRegisterSpec{.capacity = 16384, .threads = 512, .pipeline = true}>(sequence, args, 0);
        }
    } else {
        add_bounded_topk<BoundedRegisterSpec{.capacity = 32768, .threads = 1024}>(sequence, args, 0);
    }
}

void plan_fixed_low_wave_medium(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (!args.return_value && !args.sorted_value && !args.sorted_index &&
        args.topk <= 2048u && args.vocab_size <= 16384u) {
        add_bounded_topk<BoundedRegisterSpec{
            .capacity = 16384, .threads = 512, .pipeline = true, .raw_low_wave = true}>(sequence, args, 0);
        return;
    }
    add_bounded_topk<BoundedRegisterSpec{.capacity = 16384, .threads = 1024, .pipeline = true}>(sequence, args, 0);
}

void plan_fixed_low_wave_narrow(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (args.vocab_size <= 4096) {
        add_bounded_topk<BoundedRegisterSpec{
            .capacity = 4096, .threads = 256, .pipeline = true, .raw_low_wave = true}>(sequence, args, 0);
    } else {
        add_bounded_topk<BoundedRegisterSpec{
            .capacity = 8192, .threads = 256, .pipeline = true, .raw_low_wave = true}>(sequence, args, 0);
    }
}

void plan_fixed_high_wave_narrow(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (args.vocab_size <= 4096) {
        add_bounded_topk<BoundedRegisterSpec{
            .capacity = 4096, .threads = 128, .pipeline = true,
            .raw_low_wave = true, .group_short = true}>(sequence, args, 0);
    } else {
        add_bounded_topk<BoundedRegisterSpec{
            .capacity = 8192, .threads = 256, .pipeline = true,
            .raw_low_wave = true, .group_short = true}>(sequence, args, 0);
    }
}

void plan_fixed_prefill_short_rows(KernelSequence& sequence, const TopkSelectArgs& args) {
    add_bounded_topk<BoundedRegisterSpec{.skip_long = true}>(sequence, args, SGLANG_SAMPLE_CAPACITY);
}

void plan_fixed_medium_k512(KernelSequence& sequence, const TopkSelectArgs& args) {
    const uint32_t short_blocks = (args.batch_size - 1) / K512_SHORT_ROWS_PER_CTA + 1;
    add_bounded_k512_short_subset(sequence, args, short_blocks);
    if (args.vocab_size <= 8192u + 256u) {
        add_bounded_topk<BoundedRegisterSpec{.single_tail = true}>(sequence, args, K512_SHORT_SUBSET_CAPACITY);
        return;
    }
    if (topk_increase(args))
        sequence.add(bounded_k512_medium_rows<true>, args.batch_size, 512, 0, args,
                     RowLengthWindow::packed_short(K512_SHORT_SUBSET_CAPACITY + 1u, 2 * SGLANG_SAMPLE_CAPACITY));
    else
        sequence.add(bounded_k512_medium_rows<false>, args.batch_size, 512, 0, args,
                     RowLengthWindow::packed_short(K512_SHORT_SUBSET_CAPACITY + 1u, 2 * SGLANG_SAMPLE_CAPACITY));
}

void plan_bounded_short_16k(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (topk_increase(args))
        sequence.add(bounded_k512_medium_rows<true>, args.batch_size, 512, 0, args,
                     RowLengthWindow::packed_short(0u, 2 * SGLANG_SAMPLE_CAPACITY));
    else
        sequence.add(bounded_k512_medium_rows<false>, args.batch_size, 512, 0, args,
                     RowLengthWindow::packed_short(0u, 2 * SGLANG_SAMPLE_CAPACITY));
}

void plan_short_identity(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t exec_units) {
    // One CTA per row keeps parallel vectorized stores available when a warp-per-row grid is small.
    if (args.topk == 2048 && args.batch_size < 8u * exec_units) {
        sequence.add(short_identity_cta, args.batch_size, 256u, 0, args);
        return;
    }
    sequence.add(short_identity, (args.batch_size + 3) / 4, 128, 0, args);
}

void plan_register_split(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t exec_units) {
    const uint32_t splits = args.ppu_split_count;
    const uint32_t span = ((args.vocab_size + splits - 1) / splits + 511u) & ~511u;
    const uint32_t grid = args.batch_size * splits;
    const uint32_t merge_items = splits * args.topk;
    if (span <= 4096)
        add_bounded_split<4096, 256, false>(sequence, grid, args);
    else if (span <= 8192) {
        if (grid <= 2u * exec_units)
            add_bounded_split<8192, 512, false>(sequence, grid, args);
        else
            add_bounded_split<8192, 256, false>(sequence, grid, args);
    } else if (span <= 16384) {
        if (grid <= exec_units)
            add_bounded_split<16384, 1024, false>(sequence, grid, args);
        else
            add_bounded_split<16384, 512, false>(sequence, grid, args);
    } else if (span <= 32768)
        add_bounded_split<32768, 1024, false>(sequence, grid, args);
    else
        throw std::invalid_argument("unsupported Indexer split capacity");

    if (merge_items <= 2048)
        add_bounded_split<2048, 128, true>(sequence, args.batch_size, args);
    else if (merge_items <= 4096)
        add_bounded_split<4096, 256, true>(sequence, args.batch_size, args);
    else if (merge_items <= 8192)
        add_bounded_split<8192, 512, true>(sequence, args.batch_size, args);
    else if (merge_items <= 16384)
        add_bounded_split<16384, 1024, true>(sequence, args.batch_size, args);
    else
        throw std::invalid_argument("unsupported Indexer merge capacity");
}

void plan_reg_bitplane(KernelSequence& sequence, const TopkSelectArgs& args, RegBitplaneMode mode,
                       const ArchPolicy& policy) {
    // A bounded kernel can instantiate two tile sizes with distinct row scratch (or 8-warp K=512 output staging).
    constexpr std::size_t kRegMaxStaticSmem =
        std::max<std::size_t>(2 * sizeof(RowShared<32, true>) + 512 * sizeof(int32_t),
                              K512_SHORT_ROWS_PER_CTA * 512 * sizeof(int32_t));
    if (!policy.can_fit_static_smem(kRegMaxStaticSmem))
        throw std::runtime_error("DeepSelect PPU: insufficient static shared memory for Indexer");
    switch (mode) {
        case RegBitplaneMode::standard:
            plan_register_bitplane(sequence, args);
            return;
        case RegBitplaneMode::low_wave_medium:
            plan_fixed_low_wave_medium(sequence, args);
            return;
        case RegBitplaneMode::low_wave_narrow:
            plan_fixed_low_wave_narrow(sequence, args);
            return;
        case RegBitplaneMode::high_wave_narrow:
            plan_fixed_high_wave_narrow(sequence, args);
            return;
        case RegBitplaneMode::medium_k512:
            plan_fixed_medium_k512(sequence, args);
            return;
        case RegBitplaneMode::split_merge:
            plan_register_split(sequence, args, policy.sched_units);
            return;
    }
    throw std::invalid_argument("unsupported Indexer register bitplane mode");
}

}  // namespace topk_select_fp32

#elif defined(PPU_TOPK_HISTOGRAM)

#include "ppu_kernels/compat_cub.cuh"
#include <cassert>
#include <type_traits>
#include <kerutils/device/device.cuh>
#include <stdexcept>
#include <hggc_fp16.h>
#include "indexer.h"
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"

namespace topk_select_fp32 {
constexpr uint32_t kShortRowSplit = 2 * SGLANG_SAMPLE_CAPACITY;

#include "indexer_stream_exact.cuh"
#include "indexer_cooperative.cuh"


void plan_fixed_medium_k512(KernelSequence& sequence, const TopkSelectArgs& args);

constexpr uint32_t kRefineThreads = 1024;

template<uint32_t Threads>
static bool can_fit_indexer_stream(const ArchPolicy& policy) {
    using namespace indexer::detail;
    // The midwidth and long kernels reuse one union, plus try_stream_smallk_1pass scratch.
    constexpr size_t first = std::max(sizeof(IncreaseState<Threads>), sizeof(StreamingHistogram<Threads>)) +
                             sizeof(unsigned) * (6 + 2 * (Threads / 32));
    return policy.can_fit_static_smem(std::max(first, refine_smem<kRefineThreads>));
}

template<uint32_t Threads, typename Index>
static void add_stream_exact_midwidth(KernelSequence& sequence, const TopkSelectArgs& args) {
    if (topk_increase(args))
        sequence.add(indexer::stream_exact_midwidth_increase<Threads, Index>, args.batch_size, Threads, 0, args);
    else if constexpr (Threads >= 512u) {
        if (topk_is_decode_mode(args))
            sequence.add(indexer::stream_exact_midwidth<Threads, Index, true>, args.batch_size, Threads, 0, args);
        else
            sequence.add(indexer::stream_exact_midwidth<Threads, Index, false>, args.batch_size, Threads, 0, args);
    } else {
        sequence.add(indexer::stream_exact_midwidth<Threads, Index, true>, args.batch_size, Threads, 0, args);
    }
}

template<typename Index, ExactLongSpec Spec>
static void add_stream_exact_long_subset(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t first_length) {
    if (topk_increase(args))
        sequence.add(indexer::stream_exact_long_subset_increase<Index, Spec>, args.batch_size, Spec.threads, 0, args, first_length);
    else
        sequence.add(indexer::stream_exact_long_subset<Index, Spec>, args.batch_size, Spec.threads, 0, args, first_length);
}

static void append_stream_overflow_refine(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t num_cus) {
    if (args.batch_size > 0) {
        if (topk_increase(args))
            sequence.add(indexer::stream_exact_overflow_refine<kRefineThreads, int32_t, true>,
                         std::min(args.batch_size, num_cus * 2u), kRefineThreads, 0, args);
        else
            sequence.add(indexer::stream_exact_overflow_refine<kRefineThreads, int32_t, false>,
                         std::min(args.batch_size, num_cus * 2u), kRefineThreads, 0, args);
    }
}

template<uint32_t Threads>
static void plan_exact_topk(KernelSequence& sequence, const TopkSelectArgs& args) {
    // The final row kernel replaces any tentative split or streaming plan.
    sequence.num_splits = 1;
    sequence.workspace_words = 0;
    if (topk_increase(args))
        sequence.add(indexer::exact_topk<Threads, int32_t, true>, args.batch_size, Threads, 0, args);
    else
        sequence.add(indexer::exact_topk<Threads, int32_t, false>, args.batch_size, Threads, 0, args);
}

template<typename Index, ExactShortSpec Spec>
static void add_exact_short_subset(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t bounds) {
    if (topk_increase(args))
        sequence.add(indexer::exact_short_subset<Index, Spec, true>, args.batch_size, Spec.threads, 0, args, bounds);
    else
        sequence.add(indexer::exact_short_subset<Index, Spec, false>, args.batch_size, Spec.threads, 0, args, bounds);
}

void plan_fixed_stream_k512(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    if (!can_fit_indexer_stream<1024>(policy)) return plan_indexer_stream(sequence, args, policy);
    const auto num_cus = policy.sched_units;
    const bool unaligned = !fixed_radix_input_aligned(args);
    if (unaligned) {
        if (args.batch_size < 2u * num_cus)
            plan_exact_topk<512>(sequence, args);
        else
            plan_exact_topk<256>(sequence, args);
        return;
    }
    if (args.vocab_size > 65536 && args.batch_size >= 64u * num_cus && args.end_ptr &&
        !args.return_value && !args.sorted_value && !args.sorted_index &&
        reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
        args.stride_output_index_batch % 4 == 0) {
        if (args.batch_size >= 128u * num_cus)
            add_exact_short_subset<int32_t, ExactShortSpec{}>(sequence, args, RowLengthWindow::packed_short(0, kShortRowSplit));
        else
            plan_bounded_short_16k(sequence, args);
        add_stream_exact_long_subset<int, ExactLongSpec{}>(sequence, args, kShortRowSplit + 1);
        append_stream_overflow_refine(sequence, args, num_cus);
        return;
    }
    if (args.vocab_size > 8192 && args.vocab_size <= 65536 &&
        args.batch_size >= 64u * num_cus && args.end_ptr &&
        !args.return_value && !args.sorted_value && !args.sorted_index &&
        reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
        args.stride_output_index_batch % 4 == 0) {
        plan_fixed_prefill_short_rows(sequence, args);
        add_stream_exact_long_subset<int, ExactLongSpec{}>(sequence, args, SGLANG_SAMPLE_CAPACITY + 1);
        append_stream_overflow_refine(sequence, args, num_cus);
        return;
    }
    const uint32_t wide_cta_limit = 2u * num_cus;
    if (args.batch_size < wide_cta_limit) {
        add_stream_exact_midwidth<1024, int32_t>(sequence, args);
    } else if (args.batch_size <= 4u * num_cus) {
        add_stream_exact_midwidth<512, int32_t>(sequence, args);
    } else {
        add_stream_exact_midwidth<256, int32_t>(sequence, args);
    }
    append_stream_overflow_refine(sequence, args, num_cus);
}

void plan_sglang_stream(KernelSequence& sequence, const TopkSelectArgs& a, const ArchPolicy& policy) {
    if (!can_fit_indexer_stream<1024>(policy)) return plan_indexer_stream(sequence, a, policy);
    const auto num_cus = policy.sched_units;
    using Index = int32_t;
    const bool compact_rank = a.topk <= SGLANG_LOCAL_CAPACITY / 2;
    const uintptr_t output_start = reinterpret_cast<uintptr_t>(a.output_index);
    const bool adaptive_layout = sglang_adaptive_layout<Index>(a, num_cus);
    const bool adaptive = a.batch_size >= 4u * num_cus && adaptive_layout;
    // At low occupancy the existing exact CTA uses more threads per row.
    const bool medium_width = a.vocab_size > 16384 && a.vocab_size <= 32768;
    if (use_k2048_large_prefill_exact<Index>(a, num_cus)) {
        plan_bounded_short_16k(sequence, a);
        add_stream_exact_long_subset<int, ExactLongSpec{}>(sequence, a, kShortRowSplit + 1);
        append_stream_overflow_refine(sequence, a, num_cus);
        return;
    }
    if (use_k2048_midwidth_exact<Index>(a, num_cus)) {
        const bool use_wide_cta = a.batch_size >= 4u * num_cus && a.batch_size < 6u * num_cus &&
                                  a.vocab_size >= 7u * SGLANG_SAMPLE_CAPACITY;
        const bool use_1024_mid = a.batch_size >= 8u * num_cus && a.batch_size < 11u * num_cus &&
                                  a.vocab_size > 7u * SGLANG_SAMPLE_CAPACITY &&
                                  a.vocab_size < 8u * SGLANG_SAMPLE_CAPACITY;
        if (a.batch_size >= 6u * num_cus && a.batch_size < 8u * num_cus && a.vocab_size >= 7u * SGLANG_SAMPLE_CAPACITY)
            add_stream_exact_midwidth<256, Index>(sequence, a);
        else if (use_midwidth_tail_cta(a, num_cus) || use_wide_cta || use_1024_mid)
            add_stream_exact_midwidth<1024, Index>(sequence, a);
        else
            add_stream_exact_midwidth<512, Index>(sequence, a);
        append_stream_overflow_refine(sequence, a, num_cus);
        return;
    }
    if (a.topk == 2048 && a.vocab_size >= 32768 && a.vocab_size <= 40960u &&
        a.batch_size >= num_cus && a.batch_size < 4u * num_cus && adaptive_layout) {
        add_stream_exact_midwidth<512, Index>(sequence, a);
        append_stream_overflow_refine(sequence, a, num_cus);
        return;
    }
    // Keep the eight-wave threshold at the widest tile of this band.
    const uint32_t stream_min_waves = medium_width && a.vocab_size < 32768u ? 4u : 8u;
    if (a.topk == 2048 && a.vocab_size > 8192 && a.vocab_size <= 32768 &&
        a.batch_size >= stream_min_waves * num_cus && adaptive_layout && output_start % 16 == 0) {
        add_stream_exact_long_subset<int, ExactLongSpec{}>(sequence, a, 0);
        append_stream_overflow_refine(sequence, a, num_cus);
        return;
    }
    if (compact_rank && a.vocab_size > 32768 && a.batch_size < 8u * num_cus) {
        if (a.topk == 512 && adaptive_layout &&
            a.vocab_size <= 65536 && a.batch_size >= 2u * num_cus && a.batch_size < 4u * num_cus) {
            add_stream_exact_midwidth<512, Index>(sequence, a);
            append_stream_overflow_refine(sequence, a, num_cus);
        } else {
            plan_exact_topk<256>(sequence, a);
        }
    } else if (!compact_rank && adaptive &&
               a.batch_size >= ((topk_increase(a) && a.topk == 2048 && num_cus >= 64u &&
                                 a.vocab_size >= 65536u && a.vocab_size < 12u * SGLANG_SAMPLE_CAPACITY) ? 4u : 8u) * num_cus &&
               a.vocab_size >= 32768 && a.vocab_size < 131072) {
        if (topk_increase(a) && a.topk == 2048 &&
            a.batch_size < 32u * num_cus &&
            output_start % 16 == 0 && a.stride_output_index_batch % 4 == 0) {
            plan_bounded_short_16k(sequence, a);
            add_stream_exact_long_subset<int, ExactLongSpec{}>(sequence, a, kShortRowSplit + 1);
            append_stream_overflow_refine(sequence, a, num_cus);
            return;
        }
        // Amortize the second short-row launch across at least 32 rows per CU.
        if (a.batch_size >= 32u * num_cus) {
            plan_fixed_prefill_short_rows(sequence, a);
            add_exact_short_subset<Index, ExactShortSpec{}>(sequence, a, RowLengthWindow::packed_short(SGLANG_SAMPLE_CAPACITY + 1, kShortRowSplit));
        } else {
            add_exact_short_subset<Index, ExactShortSpec{}>(sequence, a, RowLengthWindow::packed_short(0, kShortRowSplit));
        }
        add_stream_exact_long_subset<int, ExactLongSpec{}>(sequence, a, a.vocab_size > 32768 ? kShortRowSplit + 1 : 0);
        append_stream_overflow_refine(sequence, a, num_cus);
    } else if (a.batch_size >= 4 * num_cus) {
        plan_exact_topk<256>(sequence, a);
    } else {
        plan_exact_topk<1024>(sequence, a);
    }
}

template <bool IN_PLACE>
static void append_sample_recover_m2(KernelSequence& sequence, const TopkSelectArgs& a, uint32_t num_cus,
                                     bool is_ppu15 = false) {
    const uint32_t desired_grid = num_cus * 2u;
    const bool inc = topk_increase(a);
    // Only pay for a second recovery launch on very wide, low-batch rows.
    if constexpr (!IN_PLACE) {
        // At 1 Mi elements, a single failed row can use all 64 stripes of 16 Ki.
        const bool very_wide = a.vocab_size >= 1048576u && a.batch_size <= desired_grid;
        const bool use_split_rec = is_ppu15
            ? ((a.batch_size >= 16u && a.vocab_size > 245760u) || a.vocab_size > 262144u)
            : (a.vocab_size > 393216u);
        if ((a.batch_size <= num_cus || very_wide) && use_split_rec && desired_grid > 1u) {
            if (inc) {
                sequence.add(indexer::sample_recover_m2_stage1<512, false, true>, desired_grid, 512, 0, a);
                sequence.add(indexer::sample_recover_m2_stage2<512, false, true>, desired_grid, 512, 0, a);
            } else {
                sequence.add(indexer::sample_recover_m2_stage1<512, false, false>, desired_grid, 512, 0, a);
                sequence.add(indexer::sample_recover_m2_stage2<512, false, false>, desired_grid, 512, 0, a);
            }
            return;
        }
    }
    if (inc)
        sequence.add(indexer::sample_recover_m2_single<512, IN_PLACE, true>, std::min(a.batch_size, desired_grid), 512, 0, a);
    else
        sequence.add(indexer::sample_recover_m2_single<512, IN_PLACE, false>, std::min(a.batch_size, desired_grid), 512, 0, a);
}

void plan_coop_wide_auto(KernelSequence& sequence, const TopkSelectArgs& a, const ArchPolicy& policy) {
    const auto num_cus = policy.sched_units;
    using Index = int32_t;
    const uintptr_t output_start = reinterpret_cast<uintptr_t>(a.output_index);
    const bool adaptive_layout = sglang_adaptive_layout<Index>(a, num_cus);
    const bool inc = topk_increase(a);
    const uint32_t collect_512_min_waves = policy.fp32.sample_collect_512_min_waves;
    const bool use_collect_512 =
        a.batch_size >= collect_512_min_waves * num_cus && (!inc || a.vocab_size <= (1u << 24));
    // The largest step in fast mode is split recovery: refinement plus failed_chunk,
    // is_fail, nf_shared and four parameters shared by the two stages.
    constexpr size_t recovery = indexer::detail::refine_smem<512> +
        256 * (sizeof(unsigned) + sizeof(uint8_t)) + 5 * sizeof(unsigned);
    size_t required_smem = recovery;
    if (inc) {
        if (a.ppu_split_count > 1) {
            if (a.topk == 2048 && !a.return_value && !a.sorted_value && !a.sorted_index && adaptive_layout) {
                constexpr size_t finish_certified_inc =
                    sizeof(topk_select_fp32::R9SortScratch<512>) +
                    sizeof(topk_select_fp32::RowShared<16, true>) +
                    sizeof(unsigned) * (512 + 16 + 1);
                required_smem = std::max(required_smem, finish_certified_inc);
            }
        } else if (!use_collect_512) {
            constexpr size_t collect_finish_1024_inc =
                sizeof(indexer::detail::CollectWorkUnion<1024, true>) +
                sizeof(indexer::detail::CollectStageBuf<false>) +
                sizeof(unsigned) * (4 + 2 + 1);
            required_smem = std::max(required_smem, collect_finish_1024_inc);
        }
    }
    if (!policy.can_fit_static_smem(required_smem)) return plan_indexer_stream(sequence, a, policy);
    if (a.ppu_split_count > 1) {
        if (a.topk == 2048 && !a.return_value && !a.sorted_value && !a.sorted_index && adaptive_layout) {
            const bool decode = topk_is_decode_mode(a);
            if (indexer::use_bimodal_short_rows(a)) {
                if (inc) {
                    if (decode) sequence.add(indexer::sample_pivot<512, 4096, true, true>, a.batch_size, 512, 0, a);
                    else sequence.add(indexer::sample_pivot<512, 4096, true, false>, a.batch_size, 512, 0, a);
                } else {
                    if (decode) sequence.add(indexer::sample_pivot<512, 4096, false, true>, a.batch_size, 512, 0, a);
                    else sequence.add(indexer::sample_pivot<512, 4096, false, false>, a.batch_size, 512, 0, a);
                }
            } else if (a.vocab_size <= 262144u) {
                if (decode) sequence.add(indexer::sample_pivot<1024, 4096, false, true>, a.batch_size, 1024, 0, a);
                else sequence.add(indexer::sample_pivot<1024, 4096, false, false>, a.batch_size, 1024, 0, a);
            } else if (a.vocab_size <= 524288u) {
                if (decode) sequence.add(indexer::sample_pivot<1024, 8192, false, true>, a.batch_size, 1024, 0, a);
                else sequence.add(indexer::sample_pivot<1024, 8192, false, false>, a.batch_size, 1024, 0, a);
            } else {
                if (decode) sequence.add(indexer::sample_pivot<1024, 16384u, false, true>, a.batch_size, 1024, 0, a);
                else sequence.add(indexer::sample_pivot<1024, 16384u, false, false>, a.batch_size, 1024, 0, a);
            }
            if (indexer::use_balanced_collect(a)) {
                const uint32_t max_tiles = static_cast<uint32_t>(
                    std::min<uint64_t>(uint64_t(num_cus) * 4u,
                                       uint64_t(a.batch_size) * ((a.vocab_size + 4095u) / 4096u)));
                sequence.add(indexer::sample_collect_balanced<512, true>, std::max(1u, max_tiles), 512, 0, a);
            } else {
                const dim3 grid(a.batch_size, a.ppu_split_count);
                sequence.add(indexer::sample_collect<1024, false, true>, grid, 1024, 0, a);
            }
            if (inc) {
                const uint32_t finish_grid =
                    (policy.fp32.finish_certified_inc_max_waves == 1u &&
                     a.end_ptr && a.vocab_size <= 131072u && a.batch_size >= 2u * num_cus)
                        ? num_cus
                        : std::min(a.batch_size, num_cus * 2u);
                sequence.add(indexer::sample_finish_certified<512, true, true>, finish_grid, 512, 0, a);
            } else if (decode) {
                sequence.add(indexer::sample_finish_certified<512, false, true>, std::min(a.batch_size, num_cus * 2u), 512, 0, a);
            } else {
                sequence.add(indexer::sample_finish_certified<512, false, false>, std::min(a.batch_size, num_cus * 2u), 512, 0, a);
            }
            append_sample_recover_m2<false>(sequence, a, num_cus, policy.fp32.prefer_single_cta_recover_m2);
        } else {
            plan_exact_topk<1024>(sequence, a);
        }
        return;
    }
    if (use_collect_512) {
        const bool use_simt_short = adaptive_layout && !a.return_value &&
            !a.sorted_value && !a.sorted_index && a.end_ptr &&
            output_start % 16 == 0 && a.stride_output_index_batch % 4 == 0;
        if (use_simt_short)
            plan_bounded_short_16k(sequence, a);
        else
            add_exact_short_subset<Index, ExactShortSpec{}>(sequence, a, RowLengthWindow::packed_short(0, kShortRowSplit));
        if (a.vocab_size < 262144u) {
            if (inc)
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 512, .filter_short = true, .max_samples = 4096u}, true>, a.batch_size, 512, 0, a, kShortRowSplit);
            else
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 512, .filter_short = true, .max_samples = 4096u}, false>, a.batch_size, 512, 0, a, kShortRowSplit);
        } else {
            if (inc)
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 512, .filter_short = true, .max_samples = 8192u}, true>, a.batch_size, 512, 0, a, kShortRowSplit);
            else
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 512, .filter_short = true, .max_samples = 8192u}, false>, a.batch_size, 512, 0, a, kShortRowSplit);
        }
    } else {
        if (a.vocab_size < 262144u) {
            if (inc)
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 1024, .max_samples = 4096u}, true>, a.batch_size, 1024, 0, a, kShortRowSplit);
            else
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 1024, .max_samples = 4096u}, false>, a.batch_size, 1024, 0, a, kShortRowSplit);
        } else {
            if (inc)
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 1024, .max_samples = 8192u}, true>, a.batch_size, 1024, 0, a, kShortRowSplit);
            else
                sequence.add(indexer::sample_collect_finish<Index, SampleCollectSpec{.threads = 1024, .max_samples = 8192u}, false>, a.batch_size, 1024, 0, a, kShortRowSplit);
        }
    }
    append_sample_recover_m2<true>(sequence, a, num_cus, policy.fp32.prefer_single_cta_recover_m2);
}

bool plan_indexer_oom(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    if (policy.can_fit_static_smem(sizeof(indexer::detail::Shared<1024>)) && policy.waves(args.batch_size) < 4.0f) {
        plan_exact_topk<1024>(sequence, args);
        return true;
    }
    if (policy.can_fit_static_smem(sizeof(indexer::detail::Shared<512>)) && policy.waves(args.batch_size) <= policy.wide_cta_max_waves) {
        plan_exact_topk<512>(sequence, args);
        return true;
    }
    if (policy.can_fit_static_smem(sizeof(indexer::detail::Shared<256>))) {
        plan_exact_topk<256>(sequence, args);
        return true;
    }
    return false;
}

bool try_plan_indexer_stream(KernelSequence& sequence, const TopkSelectArgs& args,
                            const ArchPolicy& policy) {
    // streaming_exact loads full vectors with uint4 on every row.
    if (reinterpret_cast<uintptr_t>(args.input) % 16 != 0 ||
        (args.batch_size > 1 && args.stride_input_batch % 4 != 0))
        return false;
    const auto add = [&]<uint32_t Threads>() {
        if (!can_fit_indexer_stream<Threads>(policy)) return false;
        sequence.num_splits = 1;
        sequence.workspace_words = int64_t(args.batch_size) * STREAM_OVERFLOW_WORDS_PER_ROW;
        add_stream_exact_midwidth<Threads, int32_t>(sequence, args);
        append_stream_overflow_refine(sequence, args, policy.sched_units);
        return true;
    };
    return (policy.waves(args.batch_size) <= policy.wide_cta_max_waves &&
            add.template operator()<512>()) || add.template operator()<256>();
}

void plan_indexer_stream(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy) {
    if (!try_plan_indexer_stream(sequence, args, policy) && !plan_indexer_oom(sequence, args, policy))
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
        plan_reg_bitplane(sequence, split_args, RegBitplaneMode::split_merge, policy);
        return;
    }
    if (aligned_input && args.vocab_size <= std::min(policy.max_reg_bitplane_elems, 8192u) &&
        args.topk == 2048) {
        plan_reg_bitplane(sequence, args, RegBitplaneMode::standard, policy);
        return;
    }
    // Wide sampling needs the high-SMEM shared-memory layout. Other devices
    // use the exact streaming kernels below.
    if (policy.fp32.enable_generic_wide_coop && aligned_input && args.topk == 2048 &&
        args.vocab_size >= policy.wide_sample_min_elems &&
        waves >= policy.split_max_waves && policy.can_fit_static_smem(128 * 1024)) {
        sequence.num_splits = 1;
        sequence.workspace_words = int64_t(args.batch_size) * (SGLANG_WORKSPACE_WORDS + 1) + 2;
        auto coop_args = args;
        coop_args.ppu_split_count = 1;
        plan_coop_wide_auto(sequence, coop_args, policy);
        return;
    }
    if (!aligned_input && policy.can_fit_static_smem(sizeof(indexer::detail::Shared<256>))) {
        plan_exact_topk<256>(sequence, args);
        return;
    }
    plan_indexer_stream(sequence, args, policy);
}

} // namespace topk_select_fp32

#else
#error "Select a native FP32 TopK compilation group"
#endif
