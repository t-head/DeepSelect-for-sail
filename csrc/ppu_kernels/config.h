#pragma once

#include <cstdint>

template<
    typename ValueT_, typename OutIdxT_,
    bool sorted_value_, bool sorted_index_, bool return_value_,
    uint32_t max_topk_,
    uint32_t num_threads_, uint32_t target_occupancy_,
    uint32_t elements_per_round_, uint32_t reconstruct_threshold_, uint32_t aiu_buffer_depth_, uint32_t elements_per_segment_ = 512
>
struct TopkSelectConfig {
    using ValueT = ValueT_;
    using OutIdxT = OutIdxT_;
    static constexpr bool sorted_value = sorted_value_;
    static constexpr bool sorted_index = sorted_index_;
    static constexpr bool return_value = return_value_;
    static constexpr uint32_t max_topk = max_topk_;
    static constexpr uint32_t num_threads = num_threads_;
    static constexpr uint32_t target_occupancy = target_occupancy_; // Number of CTAs per SM
    static constexpr uint32_t elements_per_round = elements_per_round_;
    static constexpr uint32_t reconstruct_threshold = reconstruct_threshold_;
    static constexpr uint32_t aiu_buffer_depth = aiu_buffer_depth_;
    static constexpr uint32_t elements_per_segment = elements_per_segment_;
};

namespace topk_select_fp32 {
namespace bucket {
constexpr uint32_t BINS = 16;
// Keep moderate k1024 overflow for local sorting instead of retrying the row.
constexpr uint32_t MIN_CAPACITY = 2048;
struct Header {
    uint32_t floor[BINS];
    uint32_t count[BINS + 1];
    uint32_t nan, retry, above_top;
};
}  // namespace bucket

constexpr uint32_t PIVOT_STATE_WORDS = 4;
constexpr uint32_t PIVOT_WORDS_PER_K = 10;  // 4k greater pairs and k equal pairs.

// Both direct selection and pivot retries use these row kernels for k <= 1024.
template<typename Index, bool SV, bool SI, bool RV, typename Launch>
void dispatch_small_row(uint32_t k, Launch launch) {
    if (k <= 512)
        launch.template operator()<TopkSelectConfig<float, Index, SV, SI, RV, 512, 512, 1, 8192, 4096, 3>>();
    else
        launch.template operator()<TopkSelectConfig<float, Index, SV, SI, RV, 1024, 512, 1, 8192, 4096, 3>>();
}
}  // namespace topk_select_fp32
