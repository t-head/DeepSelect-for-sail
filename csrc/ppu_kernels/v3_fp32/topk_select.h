#pragma once

#include <ATen/ATen.h>
#include "ppu_kernels/config.h"
#include "structs.h"
#include "general_topk.h"

namespace topk_select_fp32 {

enum class Backend { row_cta, row_split_merge, row_split_pivot, value_buckets, histogram, bounded, small_topk, fixed_radix };

struct LaunchPlan {
    Backend backend;
    uint32_t num_splits;
    int64_t workspace_words;
};

constexpr int64_t PIVOT_WORKSPACE_LIMIT_WORDS = (128 * 1024 * 1024) / sizeof(uint32_t);

template<typename Index>
inline bool use_fixed_radix(const TopkSelectArgs& args) {
    return sizeof(Index) == 4 && !args.return_value && !args.sorted_value && !args.sorted_index &&
        args.end_ptr && args.topk == 512 &&
        args.vocab_size > args.topk && args.vocab_size <= 131072 &&
        args.stride_output_index_batch >= args.topk;
}

template<typename Index>
inline LaunchPlan select_plan(const TopkSelectArgs& args, uint32_t num_multiprocessors) {
    if (use_fixed_radix<Index>(args)) {
        constexpr uint32_t stride_alignment = INPUT_STRIDE_ALIGNMENT_REQUIREMENT / sizeof(float);
        const bool aligned = args.stride_input_batch % stride_alignment == 0 &&
                             reinterpret_cast<uintptr_t>(args.input) % 16 == 0;
        // Split an underfilled second wave if the two-part scan fits
        // within 48 Ki elements per CTA.
        const bool medium_grid = args.vocab_size <= 32768 && args.batch_size < 2u * num_multiprocessors;
        const bool partial_grid = medium_grid || args.batch_size < num_multiprocessors ||
            (uint64_t(args.batch_size) * 4 < uint64_t(num_multiprocessors) * 5 &&
             args.vocab_size <= 96u * 1024);
        if (aligned && args.batch_size > 0 && partial_grid &&
            args.vocab_size > 16384) {
            uint32_t splits = 2;
            while (splits < 16 && splits * args.batch_size < 2 * num_multiprocessors &&
                   splits * 2 * 4096 <= args.vocab_size)
                splits *= 2;
            // Also keep each partial CTA within the register capacity.
            while (args.vocab_size > splits * 16384u) splits *= 2;
            return {Backend::row_split_merge, splits, int64_t(args.batch_size) * splits * args.topk * 2};
        }
        return {Backend::fixed_radix, 1, 0};
    }
    const bool index_only = !args.return_value && !args.sorted_value && !args.sorted_index;
    const bool aligned = reinterpret_cast<uintptr_t>(args.input) % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0;
    const bool reusable_output = index_only || args.vocab_size <= 16384 ||
        (args.end_ptr && aligned && args.topk <= SGLANG_LOCAL_CAPACITY / 2) ||
        (args.topk == 2048 && args.vocab_size <= 32768);
    const bool compact_rank = reusable_output && args.end_ptr && args.topk <= SGLANG_LOCAL_CAPACITY / 2;
    const bool low_occupancy_exact = args.vocab_size > args.topk && args.batch_size < 2 * num_multiprocessors &&
        (args.vocab_size <= 3072 ||
         (args.vocab_size > 4096 && args.vocab_size <= 6144) ||
         (args.vocab_size > 8192 && args.vocab_size <= 12288) ||
         (args.vocab_size > 16384 && args.vocab_size <= 24576));
    const bool use_histogram = compact_rank && aligned && args.vocab_size <= 131072 &&
        (low_occupancy_exact || args.vocab_size > 32768 ||
         (args.vocab_size > args.topk && args.batch_size >= 2 * num_multiprocessors) ||
         (args.vocab_size <= args.topk && args.batch_size >= 8 * num_multiprocessors));
    if (use_bounded_short_subset<Index>(args, num_multiprocessors))
        return {Backend::histogram, 1, 0};
    if (index_only && aligned && args.end_ptr &&
        (args.batch_size >= 8 * num_multiprocessors ||
         (sizeof(Index) == 4 && args.topk == 512 && args.batch_size >= 4 * num_multiprocessors)) &&
        ((args.topk >= 1024 && args.vocab_size > args.topk && args.vocab_size <= 16384) || (args.topk <= SGLANG_LOCAL_CAPACITY / 2 && args.topk >= 256 && args.vocab_size >= 4u * args.topk && args.vocab_size <= 8192)))
        return {Backend::bounded, 1, 0};
    // Below four rows per CU, partition wide K2048 scans using the existing
    // certified candidate workspace. Bound the new route to disjoint buffers.
    bool use_midwidth_workspace = false;
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        args.vocab_size >= 32768 && args.vocab_size < 65536 && args.stride_input_batch % 4 == 0 &&
        args.batch_size > 0 && args.batch_size < 4u * num_multiprocessors) {
        const auto input_begin = reinterpret_cast<uintptr_t>(args.input);
        const auto output_begin = reinterpret_cast<uintptr_t>(args.output_index);
        const uint64_t last_row = args.batch_size - 1;
        const auto input_end = input_begin + (last_row * args.stride_input_batch + args.vocab_size) * sizeof(float);
        const auto output_end = output_begin + (last_row * args.stride_output_index_batch + args.topk) * sizeof(Index);
        use_midwidth_workspace = input_end <= output_begin || output_end <= input_begin;
    }
    if ((reusable_output && args.topk == 2048) || use_histogram) {
        if (compact_rank) {
            if (args.vocab_size > 32768 && args.batch_size < 8 * num_multiprocessors) {
                uint32_t splits = args.batch_size >= num_multiprocessors ? 4u :
                    2u * args.batch_size >= num_multiprocessors ? 8u :
                    args.batch_size >= 8 ? (args.vocab_size <= 65536 ? 8u : 16u) :
                    (args.vocab_size <= 65536 ? 16u : 32u);
                return {Backend::histogram, splits, int64_t(args.batch_size) * splits * SGLANG_PART_WORDS};
            }
        } else if (use_midwidth_workspace || args.vocab_size >= 65536 ||
                   (args.vocab_size >= 32768 && args.batch_size >= 8 * num_multiprocessors)) {
            uint32_t splits = args.batch_size >= 2 * num_multiprocessors ? 1u :
                std::min(64u, std::max(1u, (num_multiprocessors * 8 + args.batch_size - 1) / args.batch_size));
            return {Backend::histogram, splits, int64_t(args.batch_size) * SGLANG_WORKSPACE_WORDS};
        }
        return {Backend::histogram, 1, 0};
    }

    constexpr uint32_t bounded_capacity = sizeof(Index) == 4 ? 32768u : 16384u;
    if ((compact_rank && args.vocab_size <= bounded_capacity) ||
        (reusable_output && args.vocab_size <= 16384 && args.batch_size >= 2 * num_multiprocessors))
        return {Backend::bounded, 1, 0};

    if (args.topk == 5 && args.batch_size >= 16 && args.batch_size <= 64 &&
        args.vocab_size >= 65536 && args.vocab_size <= 131072 &&
        args.sorted_value && !args.sorted_index && args.return_value &&
        !args.end_ptr && args.vocab_size % 4 == 0 &&
        args.stride_input_batch % 4 == 0 && reinterpret_cast<uintptr_t>(args.input) % 16 == 0)
        return {Backend::small_topk, 1, 0};

    const bool small_buckets = args.batch_size < 32 && args.topk == 1024 && args.vocab_size <= 128 * 1024;
    const bool large_buckets = args.topk >= 2048 && args.topk <= 4096 && args.vocab_size <= 64 * args.topk;
    const bool bucket_batch = args.batch_size > 8 || (args.batch_size > 0 && small_buckets);
    if (bucket_batch && args.batch_size <= 32 && args.sorted_value && !args.end_ptr &&
        args.vocab_size >= 65536 && (small_buckets || large_buckets)) {
        int64_t words = sizeof(bucket::Header) / sizeof(uint32_t) + (bucket::BINS + 1) * std::max(args.topk, bucket::MIN_CAPACITY);
        return {Backend::value_buckets, 1, args.batch_size * words};
    }

    if (args.batch_size >= 32 && args.batch_size <= 65535 && args.vocab_size >= 65536 &&
        args.topk >= 256 && args.topk <= 1024 && args.vocab_size <= 1024 * args.topk &&
        args.return_value && !args.sorted_index && !args.end_ptr &&
        args.vocab_size % 4 == 0 && args.stride_input_batch % 4 == 0 &&
        reinterpret_cast<uintptr_t>(args.input) % 16 == 0) {
        int64_t row_words = PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk;
        int64_t words = args.batch_size * row_words;
        if (words <= PIVOT_WORKSPACE_LIMIT_WORDS)
            return {Backend::row_split_pivot, 1, words};
    }

    if (args.batch_size > 0 && args.batch_size <= 8 && args.vocab_size >= 65536 && args.topk <= 1024) {
        uint32_t splits = 1;
        while (splits < 32 && splits * 2 * args.batch_size <= num_multiprocessors &&
               splits * 2 * 8192 <= args.vocab_size)
            splits *= 2;
        if (splits > 1)
            return {Backend::row_split_merge, splits, int64_t(args.batch_size) * splits * args.topk * 2};
    }
    return {Backend::row_cta, 1, 0};
}

template<typename Config>
void launch_row_ctas(const TopkSelectArgs& args);

template<typename Index>
void launch_value_buckets(const TopkSelectArgs& args);

template<typename Index>
void launch_row_split_pivot(const TopkSelectArgs& args);

template<typename Index>
void launch_small_topk(const TopkSelectArgs& args);

template<typename Index>
void launch_bounded_topk(const TopkSelectArgs& args);

template<typename Index>
void run_topk_select_kernel(TopkSelectArgs args, const at::Tensor& input, uint32_t num_multiprocessors) {
    auto plan = select_plan<Index>(args, num_multiprocessors);
    const bool finalize = args.return_value || args.sorted_value || args.sorted_index;
    const bool fixed_radix = use_fixed_radix<Index>(args);
    const bool specialized = plan.backend == Backend::histogram || plan.backend == Backend::bounded || fixed_radix;
    at::Tensor end_snapshot, offset_snapshot;
    if (specialized || args.batch_size > 1) {
        const uintptr_t input_begin = reinterpret_cast<uintptr_t>(args.input);
        const uintptr_t index_begin = reinterpret_cast<uintptr_t>(args.output_index);
        const uintptr_t input_end = input_begin + (uint64_t(args.batch_size - 1) * args.stride_input_batch + args.vocab_size) * sizeof(float);
        const uintptr_t index_end = index_begin + (uint64_t(args.batch_size - 1) * args.stride_output_index_batch + args.topk) * sizeof(Index);
        const uintptr_t end_begin = reinterpret_cast<uintptr_t>(args.end_ptr);
        const uintptr_t offset_begin = reinterpret_cast<uintptr_t>(args.output_idx_offset);
        const uint64_t metadata_bytes = uint64_t(args.batch_size) * sizeof(int32_t);
        const bool end_overlap = args.end_ptr && end_begin < index_end && index_begin < end_begin + metadata_bytes;
        const bool offset_overlap = args.output_idx_offset && offset_begin < index_end && index_begin < offset_begin + metadata_bytes;
        const bool input_overlap = args.vocab_size && input_begin < index_end && index_begin < input_end;
        if (specialized && (end_overlap || offset_overlap || ((finalize || fixed_radix) && input_overlap))) {
            TORCH_CHECK(!fixed_radix || args.stride_input_batch % (INPUT_STRIDE_ALIGNMENT_REQUIREMENT / sizeof(float)) == 0,
                        "FP32 TopK requires disjoint input, output and metadata for unaligned row strides");
            plan = {Backend::row_cta, 1, 0};
        }
        // A row can overwrite another row's metadata before its CTA starts.
        if (args.batch_size > 1 && end_overlap) {
            end_snapshot = at::from_blob(const_cast<int32_t*>(args.end_ptr), {int64_t(args.batch_size)}, input.options().dtype(at::kInt)).clone();
            args.end_ptr = end_snapshot.data_ptr<int32_t>();
        }
        if (args.batch_size > 1 && offset_overlap) {
            offset_snapshot = at::from_blob(const_cast<int32_t*>(args.output_idx_offset), {int64_t(args.batch_size)}, input.options().dtype(at::kInt)).clone();
            args.output_idx_offset = offset_snapshot.data_ptr<int32_t>();
        }
    }
    at::Tensor workspace;
    args.ppu_workspace = nullptr;
    if (plan.workspace_words) {
        try {
            workspace = at::empty({plan.workspace_words}, input.options().dtype(at::kInt));
            args.ppu_workspace = workspace.data_ptr();
        } catch (const c10::OutOfMemoryError&) {
            if (plan.backend == Backend::row_split_merge && fixed_radix)
                plan = {Backend::fixed_radix, 1, 0};
            else if (plan.backend == Backend::histogram)
                plan.workspace_words = 0;
            else if (plan.backend == Backend::row_split_pivot || plan.backend == Backend::value_buckets)
                plan = {Backend::row_cta, 1, 0};
            else
                throw;
        }
    }
    args.ppu_split_count = plan.num_splits;
    auto selection_args = args;
    if (finalize) selection_args.output_idx_offset = nullptr;

    switch (plan.backend) {
        case Backend::fixed_radix:
            launch_fixed_radix_topk(selection_args, num_multiprocessors);
            return;
        case Backend::histogram:
            launch_sglang_topk<Index>(selection_args, num_multiprocessors);
            if (finalize) launch_topk_output<Index>(args);
            return;
        case Backend::bounded:
            launch_bounded_topk<Index>(selection_args);
            if (finalize) launch_topk_output<Index>(args);
            return;
        case Backend::small_topk:
            launch_small_topk<Index>(args);
            return;
        case Backend::value_buckets:
            launch_value_buckets<Index>(args);
            return;
        case Backend::row_split_pivot:
            launch_row_split_pivot<Index>(args);
            return;
        case Backend::row_cta:
        case Backend::row_split_merge: {
            auto dispatch_capacity = [&]<bool SV, bool SI, bool RV>() {
                if (args.topk <= 1024) {
                    dispatch_small_row<Index, SV, SI, RV>(args.topk, [&]<typename Config>() {
                        launch_row_ctas<Config>(args);
                    });
                } else {
                    launch_row_ctas<TopkSelectConfig<float, Index, SV, SI, RV, 4096, 256, 1, 4096, 4096, 3>>(args);
                }
            };
            if (args.sorted_value) {
                dispatch_capacity.template operator()<true, false, true>();
            } else if (args.sorted_index) {
                if (args.return_value) dispatch_capacity.template operator()<false, true, true>();
                else                   dispatch_capacity.template operator()<false, true, false>();
            } else {
                if (args.return_value) dispatch_capacity.template operator()<false, false, true>();
                else                   dispatch_capacity.template operator()<false, false, false>();
            }
            return;
        }
    }
    TORCH_INTERNAL_ASSERT(false, "unknown PPU FP32 TopK backend");
}

}  // namespace topk_select_fp32
