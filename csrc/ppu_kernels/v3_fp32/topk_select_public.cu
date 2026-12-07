#include "topk_select_public.cuh"

namespace topk_select_fp32 {

template bool plan_public_row_ctas<int32_t>(KernelSequence&, const TopkSelectArgs&, const ArchPolicy&);
template bool plan_public_row_ctas<int64_t>(KernelSequence&, const TopkSelectArgs&, const ArchPolicy&);
template bool plan_public_short_tile<int32_t>(KernelSequence&, const TopkSelectArgs&, const ArchPolicy&);
template bool plan_public_short_tile<int64_t>(KernelSequence&, const TopkSelectArgs&, const ArchPolicy&);

}  // namespace topk_select_fp32
