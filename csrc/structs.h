#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <hggc_runtime_api.h>

#include "ppu_kernels/arch_policy.h"

static constexpr uint32_t INPUT_STRIDE_ALIGNMENT_REQUIREMENT = 1024; // In number of bytes
static constexpr uint32_t OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT = 32; // In number of bytes

static constexpr uint32_t MAX_INT_ADDITION_RANGE_BY_FP32_SIMULATION = 1u << 23;
static constexpr uint32_t MAX_VOCAB_SIZE = 1u << 23;
static_assert(MAX_VOCAB_SIZE <= MAX_INT_ADDITION_RANGE_BY_FP32_SIMULATION);

constexpr uint32_t PPU_TOPK_SPLIT_COUNT = 16;
constexpr uint32_t PPU_TOPK_MAX_SPLIT_BATCH = 16;
constexpr uint32_t PPU_TOPK_CANDIDATE_CAPACITY = 8192;
constexpr uint32_t PPU_TOPK_SPLIT_WORKSPACE_SLOTS = 2 * PPU_TOPK_CANDIDATE_CAPACITY + 4;

struct TopkSelectArgs {
    uint32_t batch_size;
    uint32_t vocab_size;
    uint32_t topk;
    uint32_t num_sms;

    void* input;
    void* output_value;
    void* output_index;
    int* end_ptr;
    int* output_idx_offset;

    // All strides are in number of elements, not bytes
    uint64_t stride_input_batch;
    uint64_t stride_output_value_batch;
    uint64_t stride_output_index_batch;

    bool sorted_value;
    bool sorted_index;
    bool return_value;
    int idx_oob_fill_value;
    float value_oob_fill_value;
    bool abort_when_nan_found;
    // Bit 0: FP32 increase (smallest indices at the cutoff, index order unless sorted by score).
    // Bits 1 and 2 are reserved. Decode flags are independent of the ordering mode.
    // Bit 3 (0x8): decode contract - skip NaN check on short rows (0 < len <= topk)
    // Bit 4 (0x10): decode contract - on NaN write 0x3F3F3F3F at slot 0 and idx_oob_fill_value at 1..topk-1
    uint8_t deterministic_mode = 0;
    // 0: regular end_ptr[row]; >= 1: MTP decode seq_lens[row / next_n] - next_n + (row % next_n) + 1
    uint16_t decode_next_n = 0;

    uint64_t shared_memory_size_per_sm;
    hggcStream_t stream;
    void* ppu_workspace = nullptr;
    uint32_t ppu_split_count = PPU_TOPK_SPLIT_COUNT;
    topk_arch::Bf16LaunchPolicy bf16{};
};
static_assert(sizeof(TopkSelectArgs) == 128 && offsetof(TopkSelectArgs, ppu_split_count) == 120);

static constexpr uint8_t DET_INCREASE_FLAG = 0x1u;
static constexpr uint8_t DET_DECODE_SKIP_SHORT_NAN_FLAG = 0x8u;
static constexpr uint8_t DET_DECODE_NAN_FILL_TAIL_FLAG = 0x10u;
static constexpr uint8_t DET_DECODE_FLAGS =
    DET_DECODE_SKIP_SHORT_NAN_FLAG | DET_DECODE_NAN_FILL_TAIL_FLAG;

__host__ __device__ __forceinline__ constexpr bool topk_increase(const TopkSelectArgs& args) {
    return (args.deterministic_mode & DET_INCREASE_FLAG) != 0u;
}
__host__ __device__ __forceinline__ constexpr bool topk_decode_skip_short_nan(const TopkSelectArgs& args) {
    return (args.deterministic_mode & DET_DECODE_SKIP_SHORT_NAN_FLAG) != 0u;
}
__host__ __device__ __forceinline__ constexpr bool topk_decode_nan_fill_tail(const TopkSelectArgs& args) {
    return (args.deterministic_mode & DET_DECODE_NAN_FILL_TAIL_FLAG) != 0u;
}
__host__ __device__ __forceinline__ constexpr bool topk_is_decode_mode(const TopkSelectArgs& args) {
    return (args.deterministic_mode & DET_DECODE_FLAGS) != 0u || args.decode_next_n != 0u;
}

namespace topk_select_fp32 {

using topk_arch::ArchPolicy;
using topk_arch::PpuTarget;

// The launchers in the device translation units supply the registered host stub,
// launch dimensions and the optional 32-bit scalar argument. ATen stays in
// topk_select.h, and no kernel is submitted while the plan is being assembled.
class KernelSequence {
    struct Step {
        const void* kernel;
        dim3 grid;
        dim3 block;
        size_t shared_bytes;
        uint32_t scalar;
        bool has_scalar;
        bool use_index_offset;
    };

    std::array<Step, 6> steps_{};
    size_t size_ = 0;

    void append(Step step) {
        if (size_ == steps_.size())
            throw std::logic_error("too many FP32 TopK launches in an execution plan");
        steps_[size_++] = step;
    }

public:
    uint32_t num_splits = 1;
    int64_t workspace_words = 0;

    template <typename Kernel>
    void add(Kernel kernel, dim3 grid, dim3 block, size_t shared_bytes, const TopkSelectArgs& args) {
        append({reinterpret_cast<const void*>(kernel), grid, block, shared_bytes,
                0, false, args.output_idx_offset != nullptr});
    }

    template <typename Kernel>
    void add(Kernel kernel, dim3 grid, dim3 block, size_t shared_bytes,
             const TopkSelectArgs& args, uint32_t scalar) {
        append({reinterpret_cast<const void*>(kernel), grid, block, shared_bytes,
                scalar, true, args.output_idx_offset != nullptr});
    }

    void run(TopkSelectArgs args) const {
        if (!size_) throw std::logic_error("empty FP32 TopK kernel sequence");
        if (workspace_words && !args.ppu_workspace)
            throw std::logic_error("missing workspace for FP32 TopK kernel sequence");
        args.ppu_split_count = num_splits;
        for (size_t i = 0; i < size_; ++i) {
            const auto& step = steps_[i];
            auto kernel_args = args;
            if (!step.use_index_offset) kernel_args.output_idx_offset = nullptr;
            auto scalar = step.scalar;
            void* parameters[] = {&kernel_args, step.has_scalar ? &scalar : nullptr};
            auto status = hggcLaunchKernel(step.kernel, step.grid, step.block, parameters,
                                           step.shared_bytes, args.stream);
            if (status == hggcSuccess) status = hggcGetLastError();
            if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
        }
    }
};

}  // namespace topk_select_fp32
