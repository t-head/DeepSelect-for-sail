#include "../topk_select.cuh"

namespace topk_select_bf16_normal {

template void run_topk_select_kernel<Config1024<int64_t, true, false>>(const TopkSelectArgs &, bool);

}
