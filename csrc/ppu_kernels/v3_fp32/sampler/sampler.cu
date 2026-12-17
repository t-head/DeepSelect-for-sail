#include "sampler.h"
#include "sampler.cuh"

#include <algorithm>
#include <stdexcept>

namespace topk_select_fp32 {

SamplerPlan plan_sampler(const TopkSelectArgs& args, const ArchPolicy& policy, uint32_t out_index_bytes) {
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
        constexpr size_t warp_smem = sizeof(small_k::Candidate) * 32 * 32 + sizeof(uint32_t);
        if (warp_batch && (scalar_best || beyond_top5 || top5_warp) && policy.can_fit_static_smem(warp_smem))
            return {SamplerRoute::small_warp};
    }

    const bool bucket_waves = waves <= policy.sampler_buckets_waves;
    const bool small_bucket = args.sorted_value && k == 1024 && (tuned ? batch < 32 : bucket_waves);
    const bool large_bucket = k >= 2048 && k <= 4096 && (tuned ? batch <= 32 : bucket_waves);
    // Budget the largest step of each sequence independently of its OOM fallback.
    constexpr size_t bucket_smem = std::max({
        sizeof(bucket::SampleStorage),
        sizeof(bucket::BucketSort<bucket::FINISH_SORT_CAPACITY>::TempStorage),
        sizeof(sampler::LowVgprRecovery::Shared)});
    if (batch && width <= 262144 && (small_bucket || large_bucket) && policy.can_fit_static_smem(bucket_smem)) {
        const auto capacity = bucket::RETAINED_MULTIPLIER * std::max(k, bucket::MIN_CAPACITY);
        int64_t words = sizeof(bucket::Header) / sizeof(uint32_t) + (bucket::BINS + 1) * capacity;
        const auto items = k == 1024 ? bucket::SMALL_K_SCAN_ITEMS : bucket::LARGE_K_SCAN_ITEMS;
        const auto tile = bucket::THREADS * items;
        words += ((width + tile - 1) / tile) * (tile / bucket::MASK_BITS_PER_WORD);
        return {SamplerRoute::cooperative, int64_t(batch) * words, true};
    }

    constexpr size_t pivot_smem = std::max(sizeof(pivot::CandidateSort<pivot::FINISH_CAPACITY_MAX>::TempStorage),
                                           sizeof(pivot::RetryStorage));
    // Count score rows, not requests: Draft uses B rows and Verify uses 4B.
    const bool tuned_vocab = policy.target == PpuTarget::Ppu15 && out_index_bytes == 4 &&
                             k == 1024 && width == 129280;
    const bool unordered_vocab = tuned_vocab && !args.sorted_value;
    const bool small_draft = unordered_vocab && (batch == 8 || batch == 16);
    if (batch && (!tuned || batch >= 32 || small_draft) && batch <= 65535 && k >= 256 && k <= 1024 &&
        policy.can_fit_static_smem(pivot_smem) &&
        width <= 1024 * k && width % 4 == 0) {
        const int64_t row_words = PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * k +
                                  pivot_mask_stride(width, batch, k);
        const int64_t words = int64_t(batch) * row_words;
        if (words <= PIVOT_WORKSPACE_LIMIT_WORDS) {
            // Small Draft keeps the wide collector. Large Verify keeps the midpoint pivot.
            const bool mid_rows = unordered_vocab &&
                                  (batch == 32 || batch == 64 || batch == 128 || batch == 256);
            const bool large_verify = unordered_vocab && (batch == 512 || batch == 1024);
            const bool ordered_draft = tuned_vocab && args.sorted_value && batch == 64;
            return {SamplerRoute::cooperative, words, false, small_draft || mid_rows,
                    ordered_draft, mid_rows || large_verify};
        }
    }

    return {};
}

void plan_sampler_oom(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t out_index_bytes) {
    // Both cooperative routes already budget LowVgprRecovery::Shared.
    constexpr int64_t words_per_pair = sizeof(uint64_t) / sizeof(uint32_t);
    sequence.workspace_words = args.sorted_value ? 2 * words_per_pair * args.topk : 0;
    sequence.add(sampler::recover_full_rows, args.sorted_value ? 1u : args.batch_size,
                 sampler::LowVgprRecovery::THREADS, 0, args, out_index_bytes);
}

template<typename Index>
void plan_sampler_kernels(KernelSequence& sequence, const SamplerPlan& plan, const TopkSelectArgs& args,
                          const ArchPolicy& policy) {
    constexpr uint32_t out_index_bytes = sizeof(Index);
    switch (plan.route) {
        case SamplerRoute::small_warp:
            sequence.add(small_k::warp_small_topk, args.batch_size, 1024, 0, args, out_index_bytes);
            return;
        case SamplerRoute::cooperative:
            if (plan.multi_bin) {
                if (args.topk == 1024) plan_bucket_passes<true>(sequence, args, out_index_bytes);
                else plan_bucket_passes<false>(sequence, args, out_index_bytes);
            } else {
                plan_row_split_pivot(sequence, args, out_index_bytes, policy, plan);
            }
            return;
        case SamplerRoute::none:
            throw std::invalid_argument("missing sampler launch route");
    }
}

template void plan_sampler_kernels<int32_t>(KernelSequence&, const SamplerPlan&, const TopkSelectArgs&, const ArchPolicy&);
template void plan_sampler_kernels<int64_t>(KernelSequence&, const SamplerPlan&, const TopkSelectArgs&, const ArchPolicy&);

}  // namespace topk_select_fp32
