#pragma once

#include <cstdint>
#include "structs.h"
#include "../topk_arch_policy.h"

namespace topk_select_fp32 {

enum class WideSampleMode { automatic, grouped };

void plan_register_split(KernelSequence& sequence, const TopkSelectArgs& args);
void plan_wide_sample(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy, WideSampleMode mode);
void plan_short_identity(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t exec_units);
bool plan_indexer_oom(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy);
bool try_plan_indexer_stream(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy);
void plan_indexer_stream(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy);
void plan_generic_indexer(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy);

inline bool fixed_radix_input_aligned(const TopkSelectArgs& args) {
    constexpr uint32_t stride_alignment = INPUT_STRIDE_ALIGNMENT_REQUIREMENT / sizeof(float);
    return args.stride_input_batch % stride_alignment == 0 &&
        reinterpret_cast<uintptr_t>(args.input) % 16 == 0;
}

// On-chip exact refinement supports K up to half the available candidate slots.
constexpr uint32_t SGLANG_LOCAL_CAPACITY = 1024;
constexpr uint32_t SGLANG_SHORT_ROW_TILE = 32 * 4;

// A row owns its metadata and bounded candidate key/index arrays.
constexpr uint32_t SGLANG_SAMPLE_CAPACITY = 8192;
constexpr uint32_t SGLANG_WORKSPACE_WORDS = 8 + 2 * SGLANG_SAMPLE_CAPACITY;
// Extra per-row 4096-bin histogram and control block for cross-split recovery.
constexpr uint32_t SGLANG_SPLIT_HIST_WORDS = 4096;
constexpr uint32_t SGLANG_SPLIT_CTRL_WORDS = 16;
constexpr uint32_t SGLANG_SPLIT_EXTRA_WORDS = SGLANG_SPLIT_HIST_WORDS + SGLANG_SPLIT_CTRL_WORDS;

template<typename Index>
inline bool sglang_adaptive_layout(const TopkSelectArgs& args, uint32_t num_cus) {
    if (!args.batch_size) return false;
    const bool compact_rank = args.topk <= SGLANG_LOCAL_CAPACITY / 2;
    const bool width_allows_adaptation = args.vocab_size > 16384 ||
        (args.vocab_size > 8192 &&
         ((compact_rank && args.batch_size >= 4u * num_cus) ||
          (sizeof(Index) == 4 && args.topk == 2048 && args.batch_size >= 8u * num_cus)));
    if (!width_allows_adaptation || !args.end_ptr || args.topk < 256 ||
        args.return_value || args.sorted_value || args.sorted_index ||
        args.stride_input_batch % 4 != 0)
        return false;
    const uintptr_t input = reinterpret_cast<uintptr_t>(args.input);
    const uintptr_t output = reinterpret_cast<uintptr_t>(args.output_index);
    const uint64_t last_row = args.batch_size - 1;
    const uintptr_t input_end = input + (last_row * args.stride_input_batch + args.vocab_size) * sizeof(float);
    const uintptr_t output_end = output + (last_row * args.stride_output_index_batch + args.topk) * sizeof(Index);
    return input % 16 == 0 && (output >= input_end || input >= output_end);
}

inline bool use_midwidth_tail_cta(const TopkSelectArgs& args, uint32_t num_cus) {
    return args.batch_size >= 2u * num_cus && args.batch_size < 4u * num_cus &&
           args.vocab_size > 7u * SGLANG_SAMPLE_CAPACITY && args.vocab_size <= 8u * SGLANG_SAMPLE_CAPACITY;
}

template<typename Index>
inline bool use_k2048_midwidth_exact(const TopkSelectArgs& args, uint32_t num_cus) {
    const bool lower_waves = args.batch_size >= 2u * num_cus && args.batch_size < 4u * num_cus &&
        args.vocab_size >= 6u * SGLANG_SAMPLE_CAPACITY &&
        (args.batch_size >= 3u * num_cus || args.vocab_size <= 7u * SGLANG_SAMPLE_CAPACITY);
    const bool higher_waves = args.batch_size > 16u * num_cus && args.batch_size <= 24u * num_cus &&
        args.vocab_size >= 61440u;
    const bool existing_waves = args.batch_size >= 4u * num_cus && (args.batch_size < 8u * num_cus ||
         (args.batch_size <= 16u * num_cus && args.vocab_size >= 6u * SGLANG_SAMPLE_CAPACITY &&
          (args.vocab_size <= 13u * 4096u || args.vocab_size >= 7u * SGLANG_SAMPLE_CAPACITY)));
    return sizeof(Index) == 4 && args.topk == 2048 && args.vocab_size >= 32768 && args.vocab_size <= 65536 &&
        (lower_waves || existing_waves || higher_waves || use_midwidth_tail_cta(args, num_cus)) &&
        sglang_adaptive_layout<Index>(args, num_cus);
}

template<typename Index>
inline bool use_k2048_low_wave_exact(const TopkSelectArgs& args, uint32_t num_cus) {
    const bool sparse_grid = args.batch_size >= num_cus / 4 && args.batch_size <= num_cus / 2;
    const bool two_wave_grid = args.batch_size >= num_cus && args.batch_size < 2u * num_cus;
    return sizeof(Index) == 4 && args.topk == 2048 &&
        (sparse_grid || two_wave_grid) &&
        args.vocab_size > 65536 && args.vocab_size <= 81920 && sglang_adaptive_layout<Index>(args, num_cus);
}

template<typename Index>
inline bool use_k2048_large_prefill_exact(const TopkSelectArgs& args, uint32_t num_cus) {
    const bool middle_width = args.vocab_size > 32768u && args.vocab_size <= 65536u;
    const bool wide = args.vocab_size >= 81920u && args.vocab_size < 98304u;
    return sizeof(Index) == 4 && args.topk == 2048 && args.batch_size >= 192u * num_cus &&
           (middle_width || wide) && sglang_adaptive_layout<Index>(args, num_cus);
}

void plan_fixed_prefill_short_rows(KernelSequence& sequence, const TopkSelectArgs& args);
void plan_bounded_short_16k(KernelSequence& sequence, const TopkSelectArgs& args);

template<typename Index>
void plan_bounded_short_subset(KernelSequence& sequence, const TopkSelectArgs& args);

template<typename Index>
void plan_sglang_topk(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t num_cus);

constexpr uint32_t FIXED_RADIX_RESIDENT_CAPACITY = 10240;
constexpr uint32_t FIXED_MEDIUM_RADIX_MAX_END = 8192;
constexpr uint32_t K512_SHORT_ROWS_PER_CTA = 8;
void plan_register_bitplane(KernelSequence& sequence, const TopkSelectArgs& args, bool split_short_rows = false);
void plan_fixed_low_wave_medium(KernelSequence& sequence, const TopkSelectArgs& args);
void plan_fixed_bounded_long_subset(KernelSequence& sequence, const TopkSelectArgs& args);
void plan_fixed_bounded_8k_subsets(KernelSequence& sequence, const TopkSelectArgs& args);
void plan_fixed_radix_topk(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t num_cus);

} // namespace topk_select_fp32
