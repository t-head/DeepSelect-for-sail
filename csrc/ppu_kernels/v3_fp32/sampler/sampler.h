#pragma once

#include "structs.h"
#include "../topk_arch_policy.h"

namespace topk_select_fp32 {

enum class SamplerRoute { none, small, small_warp, buckets, pivot, pivot_streaming_retry };

struct SamplerPlan {
    SamplerRoute route = SamplerRoute::none;
    int64_t workspace_words = 0;
};

SamplerPlan plan_sampler(const TopkSelectArgs& args, const ArchPolicy& policy);

template<typename Index>
void plan_sampler_kernels(KernelSequence& sequence, SamplerRoute route, const TopkSelectArgs& args);

}  // namespace topk_select_fp32
