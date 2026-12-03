#include "../topk_select.cuh"

namespace topk_select_bf16_normal {

template void run_topk_select_kernel<Config4096<int64_t, false, false>>(const TopkSelectArgs &, bool);

}
