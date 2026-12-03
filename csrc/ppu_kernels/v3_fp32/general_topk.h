#pragma once

#include <cstdint>
#include "structs.h"

namespace topk_select_fp32 {

// On-chip exact refinement supports K up to half the available candidate slots.
constexpr uint32_t SGLANG_LOCAL_CAPACITY = 1024;
constexpr uint32_t SGLANG_PART_CAPACITY = SGLANG_LOCAL_CAPACITY / 2;
constexpr uint32_t SGLANG_PART_WORDS = 2 + 2 * SGLANG_PART_CAPACITY;

// A row owns its metadata and bounded candidate key/index arrays.
constexpr uint32_t SGLANG_SAMPLE_CAPACITY = 8192;
constexpr uint32_t SGLANG_WORKSPACE_WORDS = 8 + 2 * SGLANG_SAMPLE_CAPACITY;

template<typename Index>
inline bool use_bounded_short_subset(const TopkSelectArgs& args, uint32_t num_cus) {
    if (sizeof(Index) != 4 || args.topk != 2048 || !args.end_ptr || args.return_value ||
        args.sorted_value || args.sorted_index || args.vocab_size <= 16384 ||
        args.vocab_size > 32768 || args.batch_size < 8u * num_cus ||
        args.stride_input_batch % 4 || args.stride_output_index_batch < args.topk)
        return false;
    const uintptr_t input = reinterpret_cast<uintptr_t>(args.input);
    const uintptr_t output = reinterpret_cast<uintptr_t>(args.output_index);
    const uintptr_t input_end = input + ((args.batch_size - 1) * args.stride_input_batch + args.vocab_size) * sizeof(float);
    const uintptr_t output_end = output + ((args.batch_size - 1) * args.stride_output_index_batch + args.topk) * sizeof(Index);
    return input % 16 == 0 && output % 16 == 0 && (output >= input_end || input >= output_end);
}

template<typename Index>
void launch_bounded_short_subset(const TopkSelectArgs& args);

template<typename Index>
void launch_sglang_topk(const TopkSelectArgs& args, uint32_t num_cus);

template<typename Index>
void launch_topk_output(const TopkSelectArgs& args);

constexpr uint32_t FIXED_RADIX_RESIDENT_CAPACITY = 10240;
void launch_fixed_bounded_topk(const TopkSelectArgs& args);
bool launch_fixed_bounded_partial(const TopkSelectArgs& args);
void launch_fixed_bounded_merge(const TopkSelectArgs& args);
void launch_fixed_radix_topk(const TopkSelectArgs& args, uint32_t num_cus);

} // namespace topk_select_fp32
