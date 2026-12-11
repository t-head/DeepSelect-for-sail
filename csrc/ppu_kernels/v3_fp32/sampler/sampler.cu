#include "sampler.h"
#include "sampler.cuh"
#include "sampler_cooperative.cuh"

#include <algorithm>
#include <stdexcept>

namespace topk_select_fp32 {

SamplerPlan plan_sampler(const TopkSelectArgs& args, const ArchPolicy& policy) {
    const bool aligned = reinterpret_cast<uintptr_t>(args.input) % 16 == 0 && args.stride_input_batch % 4 == 0;
    if (!args.return_value || args.sorted_index || args.end_ptr || args.vocab_size < 65536 || !aligned)
        return {};

    const auto batch = args.batch_size;
    const auto width = args.vocab_size;
    const auto k = args.topk;
    const bool tuned = policy.use_tuned_sampler;
    const float waves = policy.waves(batch);
    if (args.sorted_value) {
        const bool top5_direct = tuned ? batch >= 16 && batch <= 64 : waves >= 0.5f && waves <= 2.0f;
        if (k == 5 && top5_direct) return {SamplerRoute::small};
        const bool warp_batch = tuned ? batch >= 6 && batch <= 256 : waves >= 0.125f && waves <= 8.0f;
        const bool scalar_best = k == 1;
        const bool beyond_top5 = k > 5 && k <= 32 && (tuned ? batch >= 64 : waves >= 2.0f);
        const bool large_batch_top5 = k == 5 && (tuned ? batch >= 128 : waves >= 3.0f);
        if (warp_batch && (scalar_best || beyond_top5 || large_batch_top5)) return {SamplerRoute::small_warp};
    }

    const bool bucket_waves = waves <= policy.sampler_buckets_waves;
    const bool small_bucket = k == 1024 && (tuned ? batch < 32 : bucket_waves);
    const bool large_bucket = k >= 2048 && k <= 4096 && (tuned ? batch <= 32 : bucket_waves);
    if (batch && args.sorted_value && width <= 262144 && (small_bucket || large_bucket)) {
        const auto capacity = bucket::RETAINED_MULTIPLIER * std::max(k, bucket::MIN_CAPACITY);
        int64_t words = sizeof(bucket::Header) / sizeof(uint32_t) + (bucket::BINS + 1) * capacity;
        const auto items = k == 1024 ? bucket::SMALL_K_SCAN_ITEMS : bucket::LARGE_K_SCAN_ITEMS;
        const auto tile = bucket::THREADS * items;
        words += ((width + tile - 1) / tile) * (tile / bucket::MASK_BITS_PER_WORD);
        return {SamplerRoute::buckets, batch * words};
    }

    if (batch && (!tuned || batch >= 32) && batch <= 65535 && k >= 256 && k <= 1024 &&
        width <= 1024 * k && width % 4 == 0) {
        const int64_t row_words = PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * k +
                                  pivot_mask_stride(width, batch, k);
        const int64_t words = batch * row_words;
        if (words <= PIVOT_WORKSPACE_LIMIT_WORDS) {
            const bool streaming_retry = policy.target == PpuTarget::Ppu15 && !args.sorted_value &&
                width == 129280 && k == 1024 && (batch == 512 || batch == 1024);
            return {streaming_retry ? SamplerRoute::pivot_streaming_retry : SamplerRoute::pivot, words};
        }
    }

    return {};
}

template<typename Index>
void plan_sampler_kernels(KernelSequence& sequence, SamplerRoute route, const TopkSelectArgs& args) {
    switch (route) {
        case SamplerRoute::small:
            sequence.add(small_k::top5_kernel<Index, 1024, 2>, args.batch_size, 1024, 0, args);
            return;
        case SamplerRoute::small_warp:
            sequence.add(small_k::warp_small_topk<Index>, args.batch_size, 1024, 0, args);
            return;
        case SamplerRoute::buckets:
            if (args.topk == 1024) plan_bucket_passes<Index, true>(sequence, args);
            else plan_bucket_passes<Index, false>(sequence, args);
            return;
        case SamplerRoute::pivot:
            plan_row_split_pivot<Index>(sequence, args);
            return;
        case SamplerRoute::pivot_streaming_retry:
            plan_row_split_pivot<Index>(sequence, args, true);
            return;
        case SamplerRoute::none:
            throw std::invalid_argument("missing sampler launch route");
    }
}

template void plan_sampler_kernels<int32_t>(KernelSequence&, SamplerRoute, const TopkSelectArgs&);
template void plan_sampler_kernels<int64_t>(KernelSequence&, SamplerRoute, const TopkSelectArgs&);

}  // namespace topk_select_fp32
