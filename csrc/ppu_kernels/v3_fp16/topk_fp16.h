#pragma once

#include <cstdint>
#include <hggc_runtime.h>

namespace topk_select_fp16 {

static constexpr uint32_t kMaxTopkFp16 = 128;

struct TopkFp16Args {
    const void* score;            // FP16 [rows, blocks], contiguous
    int32_t* output;              // int32 [rows, topk], contiguous
    const int32_t* valid;         // optional int32 [rows], contiguous
    int32_t* output_length;       // optional int32 [rows], contiguous
    uint32_t rows;
    uint32_t blocks;
    uint32_t topk;
    uint32_t force_begin;
    uint32_t force_end;
    uint32_t valid_capacity;
    hggcStream_t stream;
};

hggcError_t run_topk_fp16(const TopkFp16Args& args);

}  // namespace topk_select_fp16
