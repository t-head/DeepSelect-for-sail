#include "../topk_select.cuh"

namespace topk_select_fp32 {

template
void launch_row_ctas<
    TopkSelectConfig<float, int32_t, false, false, false, 4096, 256, 1, 4096, 4096, 3, 512>
>(const TopkSelectArgs &args);

}   // topk_select_fp32
