#include "sampler.h"
#include "sampler.cuh"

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
        const bool warp_batch = tuned ? batch >= 6 && batch <= 256 : waves >= 0.125f && waves <= 8.0f;
        const bool scalar_best = k == 1;
        const bool beyond_top5 = k > 5 && k <= 32 && (tuned ? batch >= 64 : waves >= 2.0f);
        const bool top5_warp = k == 5 && (tuned ? batch >= 16 : waves >= 0.5f);
        constexpr size_t warp_smem = sizeof(small_k::Candidate) * 32 * 32 + sizeof(uint2);
        if (warp_batch && (scalar_best || beyond_top5 || top5_warp) && policy.can_fit_static_smem(warp_smem))
            return {SamplerRoute::small_warp};
    }

    const bool bucket_waves = waves <= policy.sampler_buckets_waves;
    const bool small_bucket = args.sorted_value && k == 1024 && (tuned ? batch < 32 : bucket_waves);
    const bool large_bucket = k >= 2048 && k <= 4096 && (tuned ? batch <= 32 : bucket_waves);
    // Budget the largest step of each sequence independently of its OOM fallback.
    constexpr size_t bucket_base_smem = std::max({
        sizeof(bucket::SampleStorage),
        sizeof(bucket::BucketSort<bucket::FINISH_SORT_CAPACITY>::TempStorage),
        sizeof(bucket::BucketTieScratch<bucket::FINISH_SORT_CAPACITY>),
        sizeof(sampler::LowVgprRecovery::Shared)}) + sizeof(uint32_t) * (bucket::THREADS / 32u * 2u + bucket::FINISH_SORT_CAPACITY / 32u);
    size_t bucket_smem = bucket_base_smem;
    if (!args.sorted_value && topk_increase(args)) {
        const size_t sort_smem = (k <= 4096u && width <= 262144u)
            ? std::max(sizeof(sampler::LowVgprRecovery::Shared), sizeof(bucket::Bm8kCoalescedScratch))
            : std::max({sizeof(bucket::Bm8kCoalescedScratch),
                        sizeof(bucket::R10_8_6_4K_Scratch),
                        sizeof(sampler::LowVgprRecovery::Shared)});
        bucket_smem = std::max(bucket_smem, sort_smem);
    }
    if (batch && width <= 262144 && (small_bucket || large_bucket) && policy.can_fit_static_smem(bucket_smem)) {
        const auto capacity = bucket::RETAINED_MULTIPLIER * std::max(k, bucket::MIN_CAPACITY);
        int64_t words = sizeof(bucket::Header) / sizeof(uint32_t) + (bucket::BINS + 1) * capacity;
        const auto items = k == 1024 ? bucket::SMALL_K_SCAN_ITEMS : bucket::LARGE_K_SCAN_ITEMS;
        const auto tile = bucket::THREADS * items;
        words += ((width + tile - 1) / tile) * (tile / bucket::MASK_BITS_PER_WORD);
        return {SamplerRoute::cooperative, int64_t(batch) * words, true};
    }

    constexpr size_t pivot_smem = std::max({sizeof(pivot::CandidateSort<pivot::FINISH_CAPACITY_MAX>::TempStorage),
                                            sizeof(pivot::PivotTieScratch<pivot::FINISH_CAPACITY_MAX>),
                                            sizeof(pivot::RetryStorage)}) +
                                  sizeof(uint32_t) * (pivot::FINISH_CAPACITY_MAX / 32u);
    if (batch && (!tuned || batch >= 32) && batch <= 65535 && k >= 256 && k <= 1024 &&
        policy.can_fit_static_smem(pivot_smem) &&
        width <= 1024 * k && width % 4 == 0) {
        const int64_t row_words = PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * k +
                                  pivot_mask_stride(width, batch, k);
        const int64_t words = int64_t(batch) * row_words;
        if (words <= PIVOT_WORKSPACE_LIMIT_WORDS) return {SamplerRoute::cooperative, words, false};
    }

    return {};
}

void plan_sampler_oom(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t out_index_bytes) {
    // Both cooperative routes already budget LowVgprRecovery::Shared.
    constexpr int64_t words_per_pair = sizeof(uint64_t) / sizeof(uint32_t);
    constexpr int64_t max_oom_scratch_words = (16ll * 1024ll * 1024ll) / sizeof(uint32_t);
    const bool need_sort_buf = args.sorted_value || topk_increase(args);
    const int64_t row_words = 2 * words_per_pair * int64_t(args.topk);
    const uint32_t max_ctas = (need_sort_buf && row_words > 0)
        ? std::max(1u, uint32_t(max_oom_scratch_words / row_words))
        : args.batch_size;
    const uint32_t grid = need_sort_buf ? std::min(args.batch_size, max_ctas) : args.batch_size;
    sequence.workspace_words = need_sort_buf ? int64_t(grid) * row_words : 0;
    sequence.add(sampler::recover_full_rows, grid,
                 sampler::LowVgprRecovery::THREADS, 0, args, out_index_bytes);
}

template<typename Index>
void plan_sampler_kernels(KernelSequence& sequence, const SamplerPlan& plan, const TopkSelectArgs& args) {
    constexpr uint32_t out_index_bytes = sizeof(Index);
    switch (plan.route) {
        case SamplerRoute::small_warp:
            if (topk_increase(args))
                sequence.add(small_k::warp_small_topk<true>, args.batch_size, 1024, 0, args, out_index_bytes);
            else
                sequence.add(small_k::warp_small_topk<false>, args.batch_size, 1024, 0, args, out_index_bytes);
            return;
        case SamplerRoute::cooperative:
            if (plan.multi_bin) {
                if (args.topk == 1024) plan_bucket_passes<true>(sequence, args, out_index_bytes);
                else plan_bucket_passes<false>(sequence, args, out_index_bytes);
            } else {
                plan_row_split_pivot(sequence, args, out_index_bytes);
            }
            return;
        case SamplerRoute::none:
            throw std::invalid_argument("missing sampler launch route");
    }
}

template void plan_sampler_kernels<int32_t>(KernelSequence&, const SamplerPlan&, const TopkSelectArgs&);
template void plan_sampler_kernels<int64_t>(KernelSequence&, const SamplerPlan&, const TopkSelectArgs&);

}  // namespace topk_select_fp32
