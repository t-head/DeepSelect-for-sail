#pragma once

#include "structs.h"

namespace topk_select_fp32 {

enum class SamplerRoute { none, small_warp, cooperative };

struct SamplerPlan {
    SamplerRoute route = SamplerRoute::none;
    int64_t workspace_words = 0;
    bool multi_bin = false;
    bool stratified_pivot = false;
    bool ordered_draft_pivot = false;
    bool dual_mask = false;
};

SamplerPlan plan_sampler(const TopkSelectArgs& args, const ArchPolicy& policy, uint32_t out_index_bytes);
void plan_sampler_oom(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t out_index_bytes);

template<typename Index>
void plan_sampler_kernels(KernelSequence& sequence, const SamplerPlan& plan, const TopkSelectArgs& args,
                          const ArchPolicy& policy);

}  // namespace topk_select_fp32
