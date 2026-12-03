#pragma once

#include <hggc_bf16.h>

#include "ppu_kernels/config.h"
#include "structs.h"

namespace topk_select_bf16_normal {

template<typename OutIdxT, bool SortedIndex, bool ReturnValue>
using Config512 = TopkSelectConfig<ppu_bfloat16, OutIdxT, false, SortedIndex, ReturnValue,
                                   512, 256, 2, 4096, 4096, 4>;

template<typename OutIdxT, bool SortedIndex, bool ReturnValue>
using Config1024 = TopkSelectConfig<ppu_bfloat16, OutIdxT, false, SortedIndex, ReturnValue,
                                    1024, 256, 2, 4096, 4096, 3>;

template<typename OutIdxT, bool SortedIndex, bool ReturnValue>
using Config4096 = TopkSelectConfig<ppu_bfloat16, OutIdxT, false, SortedIndex, ReturnValue,
                                    4096, 512, 1, 8192, 4096, 3>;

inline bool can_use_paged_k512(const TopkSelectArgs &args) {
    return args.topk == 512 && !args.sorted_index && args.vocab_size > args.topk &&
           reinterpret_cast<uintptr_t>(args.input) % 16 == 0 && args.stride_input_batch % 8 == 0;
}

void run_paged_topk(const TopkSelectArgs &args, const int32_t *pages, uint64_t page_stride, uint32_t bits);

template<typename Config>
void run_topk_select_kernel(const TopkSelectArgs &args, bool single_wave);

}
