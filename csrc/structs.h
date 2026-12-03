#pragma once

#include <cstdint>

#include <hggc_runtime_api.h>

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

    uint64_t shared_memory_size_per_sm;
    hggcStream_t stream;
    void* ppu_workspace = nullptr;
    uint32_t ppu_split_count = PPU_TOPK_SPLIT_COUNT;
};
