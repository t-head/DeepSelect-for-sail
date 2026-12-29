#pragma once

#include <ATen/ATen.h>
#include <algorithm>
#include <optional>
#include "structs.h"
#include "indexer/indexer.h"
#include "sampler/sampler.h"

namespace topk_select_fp32 {

enum class Backend {
    short_passthrough,
    reg_bitplane,
    stream_exact,
    coop_wide,
    public_topk,
};

struct LaunchPlan {
    Backend backend;
    uint32_t num_splits = 1;
    int64_t workspace_words = 0;
    RegBitplaneMode reg_mode = RegBitplaneMode::standard;
    StreamExactMode stream_mode = StreamExactMode::sglang_stream;
    bool public_short_tile = false;
};

template<typename Index>
inline bool use_fixed_radix(const TopkSelectArgs& args) {
    return sizeof(Index) == 4 && !args.return_value && !args.sorted_value && !args.sorted_index &&
        args.end_ptr && args.topk == 512 &&
        args.vocab_size > args.topk && args.vocab_size <= 131072 &&
        args.stride_output_index_batch >= args.topk;
}

inline bool use_fixed_medium_tile(const TopkSelectArgs& args, uint32_t num_multiprocessors) {
    return args.vocab_size > 8192 && args.vocab_size <= 16384 &&
           args.batch_size >= num_multiprocessors && args.batch_size < 8u * num_multiprocessors;
}

inline bool use_fixed_low_wave_tile(const TopkSelectArgs& args, uint32_t num_multiprocessors) {
    return args.batch_size < num_multiprocessors &&
           args.vocab_size > 4096u &&
           args.vocab_size <= 8192;
}

inline bool use_fixed_wide_tile(const TopkSelectArgs& args, uint32_t num_multiprocessors) {
    return args.batch_size < 4u * num_multiprocessors && args.vocab_size > 16384 &&
           args.vocab_size <= 32768;
}

inline bool use_packed_small_k2048(const TopkSelectArgs& args, uint32_t num_cus) {
    const bool middle = args.batch_size >= 2u * num_cus && args.batch_size < 5u * num_cus;
    const bool narrow = args.batch_size >= 7u * num_cus && args.batch_size < 8u * num_cus;
    return (middle && args.vocab_size > 4096 && args.vocab_size <= 7168) ||
           (narrow && args.vocab_size > 2048 && args.vocab_size <= 2560);
}

inline LaunchPlan select_public_plan(const TopkSelectArgs& args, const ArchPolicy& policy) {
    const uint32_t num_multiprocessors = policy.sched_units;
    if (!args.end_ptr && args.return_value && args.batch_size >= 2 * num_multiprocessors &&
        args.vocab_size <= 16384 && args.topk <= 1024)
        return {.backend = Backend::public_topk, .public_short_tile = true};

    const bool split_batch = policy.use_tuned_public ? args.batch_size <= 8 :
                             policy.waves(args.batch_size) <= policy.split_max_waves;
    if (args.batch_size && split_batch && args.vocab_size >= 65536 && args.topk <= 1024) {
        uint32_t splits = 1;
        const uint32_t max_ctas = (policy.use_tuned_public && args.batch_size > 1 && args.vocab_size >= 262144)
            ? (2u * num_multiprocessors) : num_multiprocessors;
        while (splits < 32 && splits * 2 * args.batch_size <= max_ctas &&
               splits * 2 * 8192 <= args.vocab_size)
            splits *= 2;
        if (splits > 1)
            return {.backend = Backend::public_topk, .num_splits = splits,
                    .workspace_words = int64_t(args.batch_size) * splits * args.topk * 2};
    }
    return {.backend = Backend::public_topk};
}

template<typename Index>
inline RegBitplaneMode select_reg_bitplane_mode(const TopkSelectArgs& args, uint32_t num_multiprocessors) {
    if constexpr (sizeof(Index) == 4) {
        const bool wide_short_tile = args.vocab_size > 2560u && args.vocab_size <= 4096u;
        const bool use_raw_narrow = args.vocab_size > 4096u ||
            (args.batch_size >= 32u * num_multiprocessors &&
             (!wide_short_tile || args.batch_size >= 64u * num_multiprocessors));
        if (args.end_ptr && args.topk == 2048 &&
            args.batch_size >= 8u * num_multiprocessors && args.vocab_size <= 8192u &&
            use_raw_narrow) {
            return RegBitplaneMode::high_wave_narrow;
        }
        if (args.end_ptr && args.topk == 2048 &&
            (use_fixed_low_wave_tile(args, num_multiprocessors) ||
             use_packed_small_k2048(args, num_multiprocessors))) {
            return RegBitplaneMode::low_wave_narrow;
        }
    }
    return RegBitplaneMode::standard;
}

template<typename Index>
inline LaunchPlan select_indexer_plan(const TopkSelectArgs& args, const ArchPolicy& policy) {
    const uint32_t num_multiprocessors = policy.sched_units;
    const auto reg_plan = [&](RegBitplaneMode mode) {
        return LaunchPlan{.backend = Backend::reg_bitplane, .reg_mode = mode};
    };
    const auto stream_plan = [&](StreamExactMode mode) {
        return LaunchPlan{.backend = Backend::stream_exact,
                          .workspace_words = int64_t(args.batch_size) * STREAM_OVERFLOW_WORDS_PER_ROW,
                          .stream_mode = mode};
    };
    // Streaming reduces shared histogram group conflicts in this decode band.
    if (args.topk == 2048 &&
        policy.k2048_stream_band.matches(args.vocab_size, args.batch_size, num_multiprocessors))
        return stream_plan(StreamExactMode::arch_stream);

    if (use_fixed_radix<Index>(args)) {
        if (!fixed_radix_input_aligned(args))
            return {.backend = Backend::stream_exact, .stream_mode = StreamExactMode::fixed_k512};
        // A single streaming kernel avoids the short-row and tail launches in this band.
        if (policy.k512_stream_band.matches(args.vocab_size, args.batch_size, num_multiprocessors))
            return stream_plan(StreamExactMode::arch_stream);
        // Split rows when the next wave would be mostly empty. The
        // per-partition size limit below bounds register use for wide rows.
        const bool aligned_output = reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
                                    args.stride_output_index_batch % 4 == 0;
        const bool partial_grid = args.batch_size * 3u < num_multiprocessors ||
            (aligned_output && args.batch_size <= 32u && args.vocab_size > 32768u);
        if (args.batch_size > 0 && partial_grid && args.vocab_size > 16384) {
            uint32_t splits;
            if (aligned_output && args.vocab_size > 32768u) {
                if (args.vocab_size <= 65536u) {
                    splits = std::min(8u, std::max(4u, (args.vocab_size + 8191u) / 8192u));
                } else if (args.batch_size <= 19u) {
                    splits = std::min(8u, std::max(5u, (args.vocab_size + 16383u) / 16384u));
                } else {
                    splits = std::min(16u, std::max(9u, (args.vocab_size + 8191u) / 8192u));
                }
            } else {
                splits = 2;
                while (splits < 16 && splits * args.batch_size < 2 * num_multiprocessors &&
                       splits * 2 * 4096 <= args.vocab_size)
                    splits *= 2;
                // Keep each partial CTA within the 8 Ki register capacity.
                while (args.vocab_size > splits * 8192u) splits *= 2;
            }
            return {.backend = aligned_output ? Backend::reg_bitplane : Backend::public_topk,
                    .num_splits = splits,
                    .workspace_words = int64_t(args.batch_size) * splits * args.topk * 2,
                    .reg_mode = RegBitplaneMode::split_merge};
        }
        if (args.vocab_size > 32768 && args.vocab_size <= 65536 &&
            args.batch_size >= 3u * num_multiprocessors && args.batch_size < 4u * num_multiprocessors &&
            sglang_adaptive_layout<Index>(args, num_multiprocessors))
            return stream_plan(StreamExactMode::sglang_stream);
        const bool adaptive_grid = args.batch_size >= (args.vocab_size <= 16384 ? 8u : 4u) * num_multiprocessors;
        if (args.vocab_size > 8192 && adaptive_grid) {
            if (args.vocab_size <= 16384) {
                if (((args.vocab_size <= 12288 && args.batch_size >= 256u * num_multiprocessors) ||
                     (args.vocab_size <= 13u * 1024u && args.batch_size >= 512u * num_multiprocessors)) &&
                    reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
                    args.stride_output_index_batch % 4 == 0)
                    return stream_plan(StreamExactMode::fixed_k512);
                return reg_plan(RegBitplaneMode::medium_k512);
            }
            return stream_plan(StreamExactMode::fixed_k512);
        }
        constexpr uint32_t fixed_bounded_capacity = 32768;
        const bool bounded_grid = args.vocab_size <= 8192 ||
                                  args.vocab_size > 16384 || args.batch_size < 8u * num_multiprocessors;
        const bool four_warp_narrow = args.topk == 512 && args.vocab_size > 2048;
        const bool narrow_grid = (four_warp_narrow || args.batch_size >= 8u * num_multiprocessors) &&
                                 args.vocab_size >= 2u * args.topk && args.vocab_size < 5u * args.topk;
        const bool regular_bounded = args.batch_size >= 2u * num_multiprocessors &&
            (narrow_grid || (args.vocab_size >= 5u * args.topk &&
                             args.vocab_size <= fixed_bounded_capacity && bounded_grid));
        const bool narrow_one_wave = args.batch_size >= num_multiprocessors && args.topk == 512 &&
                                     args.vocab_size > 1536 && args.vocab_size <= 2048;
        const bool low_occupancy_bounded = args.batch_size < 2u * num_multiprocessors &&
            (narrow_one_wave || (args.vocab_size > 4096 && args.vocab_size <= 16384));
        if (regular_bounded || low_occupancy_bounded || args.vocab_size <= 16384u)
            return reg_plan(RegBitplaneMode::standard);
        return stream_plan(StreamExactMode::fixed_k512);
    }
    if (use_k2048_midwidth_exact<Index>(args, num_multiprocessors) ||
        use_k2048_large_prefill_exact<Index>(args, num_multiprocessors))
        return stream_plan(StreamExactMode::sglang_stream);
    const bool index_only = !args.return_value && !args.sorted_value && !args.sorted_index;
    const bool aligned = reinterpret_cast<uintptr_t>(args.input) % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0;
    const uint32_t small_tile = args.batch_size < num_multiprocessors ? 4096u : 8192u;
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        args.batch_size < 8u * num_multiprocessors && args.vocab_size > args.topk && args.vocab_size <= small_tile) {
        return reg_plan(RegBitplaneMode::low_wave_narrow);
    }
    const bool reusable_output = index_only || args.vocab_size <= 16384 ||
        (args.end_ptr && aligned && args.topk <= SGLANG_LOCAL_CAPACITY / 2) ||
        (args.topk == 2048 && args.vocab_size <= 32768);
    const bool compact_rank = reusable_output && args.end_ptr && args.topk <= SGLANG_LOCAL_CAPACITY / 2;
    const bool low_occupancy_exact = args.vocab_size > args.topk && args.batch_size < 2 * num_multiprocessors &&
        (args.vocab_size <= 3072 ||
         (args.vocab_size > 4096 && args.vocab_size <= 6144) ||
         (args.vocab_size > 8192 && args.vocab_size <= 12288) ||
         (args.vocab_size > 16384 && args.vocab_size <= 24576));
    const uint32_t hist_max_vocab = policy.fp32.hist_max_vocab;
    const bool use_histogram = compact_rank && aligned && args.vocab_size <= hist_max_vocab &&
        (low_occupancy_exact || args.vocab_size > 32768 ||
         (args.vocab_size > args.topk && args.batch_size >= 2 * num_multiprocessors) ||
         (args.vocab_size <= args.topk && args.batch_size >= 8 * num_multiprocessors));
    if (index_only && aligned && args.end_ptr &&
        (args.batch_size >= 8 * num_multiprocessors ||
         (sizeof(Index) == 4 && args.topk == 512 && args.batch_size >= 4 * num_multiprocessors)) &&
        ((args.topk >= 1024 && args.vocab_size > args.topk &&
          args.vocab_size <= (sizeof(Index) == 4 && args.topk == 2048 && args.batch_size > 32u * num_multiprocessors ? 8192u : 16384u)) ||
         (args.topk <= SGLANG_LOCAL_CAPACITY / 2 && args.topk >= 256 && args.vocab_size >= 4u * args.topk && args.vocab_size <= 8192)))
        return reg_plan(select_reg_bitplane_mode<Index>(args, num_multiprocessors));
    // One-wave grids can use register selection up to the 8 Ki tile.
    const uint32_t narrow_capacity = args.batch_size < 2u * num_multiprocessors ? 8192u : 7168u;
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        args.batch_size >= num_multiprocessors && args.vocab_size > args.topk &&
        args.vocab_size <= narrow_capacity)
        return reg_plan(select_reg_bitplane_mode<Index>(args, num_multiprocessors));
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        args.batch_size < num_multiprocessors && args.vocab_size > args.topk &&
        args.vocab_size <= 2u * args.topk) {
        // Two column partitions would each contain at most K elements.
        // Select from the row directly and skip the identity workspace copy.
        return reg_plan(select_reg_bitplane_mode<Index>(args, num_multiprocessors));
    }
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        use_fixed_low_wave_tile(args, num_multiprocessors))
        return reg_plan(select_reg_bitplane_mode<Index>(args, num_multiprocessors));
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        (use_fixed_medium_tile(args, num_multiprocessors) || use_fixed_wide_tile(args, num_multiprocessors)))
        return reg_plan(select_reg_bitplane_mode<Index>(args, num_multiprocessors));
    // Split low-wave long rows into register-resident tiles, with at most
    // 8 Ki candidates in the exact merge for K=1024.
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 1024 &&
        args.stride_input_batch % 4 == 0 && args.stride_output_index_batch % 4 == 0 &&
        args.vocab_size > 65536 && args.vocab_size <= 131072 &&
        args.batch_size * 2u >= num_multiprocessors &&
        args.batch_size < 2u * num_multiprocessors) {
        constexpr uint32_t splits = 8;
        return {.backend = Backend::reg_bitplane, .num_splits = splits,
                .workspace_words = int64_t(args.batch_size) * splits * args.topk * 2,
                .reg_mode = RegBitplaneMode::split_merge};
    }
    // Low-batch mid/long-width K=2048 (32Ki..256Ki): register split-merge avoids
    // multi-kernel sampling latency and handles mixed short/long rows without M2 fallback.
    if (sizeof(Index) == 4 && index_only && aligned && args.end_ptr && args.topk == 2048 &&
        args.stride_input_batch % 4 == 0 && args.stride_output_index_batch % 4 == 0 &&
        args.batch_size > 0 && args.batch_size < 36u &&
        args.vocab_size > 32768 && args.vocab_size <= 262144) {
        // Wider 32Ki tiles must fit in a single wave. Otherwise keep sampling.
        const bool wide = args.vocab_size > 131072u;
        const uint32_t span = wide ? 32768u : 16384u;
        const uint32_t min_splits = args.vocab_size <= 65536u
            ? 4u
            : std::min(8u, std::max(5u, (args.vocab_size + span - 1u) / span));
        if (!wide || args.batch_size * min_splits <= num_multiprocessors) {
            const uint32_t splits = wide && args.batch_size * 8u <= num_multiprocessors ? 8u : min_splits;
            return {.backend = Backend::reg_bitplane, .num_splits = splits,
                    .workspace_words = int64_t(args.batch_size) * splits * args.topk * 2,
                    .reg_mode = RegBitplaneMode::split_merge};
        }
    }
    const bool adaptive_layout = sglang_adaptive_layout<Index>(args, num_multiprocessors);
    const bool split_widest_rows = args.batch_size >= 2u * num_multiprocessors &&
        args.batch_size < 6u * num_multiprocessors &&
        (args.vocab_size > 196608u ||
         (args.batch_size <= 3u * num_multiprocessors && args.vocab_size > 114688u && args.vocab_size < 128000u));
    if (sizeof(Index) == 4 && args.topk == 2048 && adaptive_layout && aligned &&
        args.stride_output_index_batch % 4 == 0 && split_widest_rows) {
        const uint32_t min_splits = (args.vocab_size > 196608u && args.vocab_size <= 262144u) ? 5u : 4u;
        const uint32_t splits = std::max(min_splits, (12u * num_multiprocessors + args.batch_size - 1u) / args.batch_size);
        return {.backend = Backend::coop_wide, .num_splits = splits,
                .workspace_words = int64_t(args.batch_size) * (SGLANG_WORKSPACE_WORDS + SGLANG_SPLIT_EXTRA_WORDS + 1) + 2};
    }
    if constexpr (sizeof(Index) == 4) {
        // Direct single-layer reg_bitplane routing for low-wave K=2048 (8Ki..16Ki) and 8Ki..8448 bands.
        // T1: <1 wave 4Ki..6Ki K=2048 falls through to exact_topk<1024> instead of 160t/192t small tiles.
        const bool aligned_low_wave = aligned && args.stride_input_batch % 4 == 0;
        if (args.topk == 2048 && args.vocab_size > 8192 && args.vocab_size <= 16384 &&
            args.batch_size < num_multiprocessors && args.end_ptr && index_only) {
            return reg_plan(args.vocab_size > 12288 && aligned_low_wave
                                ? RegBitplaneMode::low_wave_medium
                                : RegBitplaneMode::standard);
        }
    }
    // Below four rows per CU, partition wide K2048 scans using the existing
    // certified candidate workspace. Bound the new route to disjoint buffers.
    const bool use_midwidth_workspace = sizeof(Index) == 4 && index_only && aligned && args.end_ptr &&
        args.topk == 2048 && args.vocab_size >= 32768 && args.vocab_size < 65536 &&
        args.batch_size > 0 && args.batch_size < 4u * num_multiprocessors && adaptive_layout &&
        !(args.batch_size >= num_multiprocessors && args.vocab_size <= 40960u);
    const bool wide_k512_k1024_coop = policy.fp32.enable_wide_k512_k1024_indexer && sizeof(Index) == 4 &&
        index_only && aligned && args.end_ptr && args.stride_input_batch % 4 == 0 &&
        args.vocab_size > 131072u && args.vocab_size <= 262144u &&
        (args.topk == 512 || args.topk == 1024) && args.batch_size >= 2u * num_multiprocessors;
    if (wide_k512_k1024_coop) {
        return {.backend = Backend::coop_wide, .num_splits = 1,
                .workspace_words = int64_t(args.batch_size) * (SGLANG_WORKSPACE_WORDS + 1) + 2};
    }
    const bool wide_k1024_stream = policy.fp32.enable_wide_k512_k1024_indexer && sizeof(Index) == 4 &&
        index_only && aligned && args.end_ptr && args.stride_input_batch % 4 == 0 &&
        args.topk == 1024 && args.vocab_size > 16384u && args.vocab_size <= 131072u &&
        args.batch_size >= 4u * num_multiprocessors;
    if ((reusable_output && args.topk == 2048) || use_histogram || wide_k1024_stream) {
        if (!compact_rank) {
            // A fused row reserves two words per candidate. Amortize this
            // traffic over a longer scan once the grid exceeds sixteen CU waves.
            const bool fused_long_rows = sizeof(Index) == 4 &&
                args.vocab_size >= (args.batch_size <= 16u * num_multiprocessors ? 6u : 10u) *
                                   SGLANG_SAMPLE_CAPACITY;
            const bool inc_mid_long_stream =
                topk_increase(args) &&
                sizeof(Index) == 4 && args.topk == 2048 &&
                num_multiprocessors >= 64u &&
                args.vocab_size >= 65536u && args.vocab_size < 12u * SGLANG_SAMPLE_CAPACITY &&
                args.batch_size >= 4u * num_multiprocessors && args.batch_size < 8u * num_multiprocessors;
            const bool stream_exact_band = (!fused_long_rows || inc_mid_long_stream) &&
                adaptive_layout &&
                (inc_mid_long_stream || args.batch_size >= 8u * num_multiprocessors) &&
                args.vocab_size >= (sizeof(Index) == 4 && args.topk == 2048 ? 8193u : 32768u) &&
                args.vocab_size < 131072;
            const bool split_sample_band = sizeof(Index) == 4 && index_only && adaptive_layout &&
                args.topk == 2048 && (use_midwidth_workspace || args.vocab_size >= 65536);
            if (args.batch_size < 2u * num_multiprocessors) {
                if (split_sample_band) {
                    const uint32_t target_ctas =
                        (uint64_t(args.batch_size) * args.vocab_size <= uint64_t(num_multiprocessors) * 131072u)
                            ? (num_multiprocessors * 2u)
                            : (num_multiprocessors * 4u);
                    const uint32_t width_splits = std::max(1u, args.vocab_size / 4096u);
                    const uint32_t cta_splits = std::max(1u, target_ctas / args.batch_size);
                    const uint32_t splits = std::min({64u, width_splits, cta_splits});
                    return {.backend = Backend::coop_wide, .num_splits = splits,
                            .workspace_words = int64_t(args.batch_size) * (SGLANG_WORKSPACE_WORDS + SGLANG_SPLIT_EXTRA_WORDS + 1) + 2};
                }
            } else if (!stream_exact_band &&
                       (use_midwidth_workspace || args.vocab_size >= 65536 ||
                        (args.vocab_size >= 32768 && args.batch_size >= 8u * num_multiprocessors))) {
                return {.backend = Backend::coop_wide, .num_splits = 1,
                        .workspace_words = int64_t(args.batch_size) * (SGLANG_WORKSPACE_WORDS + 1) + 2};
            }
        }
        return stream_plan(StreamExactMode::sglang_stream);
    }

    constexpr uint32_t bounded_capacity = sizeof(Index) == 4 ? 32768u : 16384u;
    if ((compact_rank && args.vocab_size <= bounded_capacity) ||
        (reusable_output && args.vocab_size <= 16384 && args.batch_size >= 2 * num_multiprocessors))
        return reg_plan(select_reg_bitplane_mode<Index>(args, num_multiprocessors));

    return select_public_plan(args, policy);
}

template<typename Index>
bool plan_public_row_ctas(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy);

template<typename Index>
bool plan_public_short_tile(KernelSequence& sequence, const TopkSelectArgs& args, const ArchPolicy& policy);

inline void validate_arch_policy(const ArchPolicy& policy) {
    TORCH_CHECK(policy.sched_units && policy.max_threads_per_unit,
                "DeepSelect PPU: invalid compute unit or thread count");
    TORCH_CHECK(policy.max_reg_bitplane_elems && policy.max_reg_bitplane_elems <= 32768,
                "DeepSelect PPU: invalid FP32 register capacity");
    TORCH_CHECK(policy.max_optin_smem_bytes, "DeepSelect PPU: unavailable shared memory budget");
    TORCH_CHECK(policy.split_max_waves > 0 && policy.wide_cta_max_waves > 0 &&
                    policy.wide_sample_min_elems && policy.sampler_buckets_waves > 0,
                "DeepSelect PPU: invalid FP32 scheduling thresholds");
}

enum class BackendDomain { indexer, sampler, public_topk };

struct ExecutionPlan {
    BackendDomain domain;
    KernelSequence primary;
    std::optional<KernelSequence> oom;
};

template<typename Index>
inline bool supports_indexer_fallback(const TopkSelectArgs& args) {
    return sizeof(Index) == 4 && args.end_ptr && !args.return_value &&
        !args.sorted_value && !args.sorted_index && args.topk <= 2048;
}

template<typename Index>
void plan_kernel_sequence(KernelSequence& sequence, LaunchPlan plan, TopkSelectArgs args,
                          const ArchPolicy& policy) {
    const uint32_t num_multiprocessors = policy.sched_units;
    sequence.num_splits = plan.num_splits;
    sequence.workspace_words = plan.workspace_words;
    args.ppu_split_count = plan.num_splits;

    switch (plan.backend) {
        case Backend::short_passthrough:
            plan_short_identity(sequence, args, num_multiprocessors);
            return;
        case Backend::reg_bitplane:
            plan_reg_bitplane(sequence, args, plan.reg_mode, policy);
            return;
        case Backend::stream_exact:
            switch (plan.stream_mode) {
                case StreamExactMode::arch_stream:
                    plan_indexer_stream(sequence, args, policy);
                    return;
                case StreamExactMode::fixed_k512:
                    plan_fixed_stream_k512(sequence, args, policy);
                    return;
                case StreamExactMode::sglang_stream:
                    if constexpr (sizeof(Index) == 4) {
                        plan_sglang_stream(sequence, args, policy);
                        return;
                    }
                    break;
            }
            break;
        case Backend::coop_wide:
            plan_coop_wide_auto(sequence, args, policy);
            return;
        case Backend::public_topk:
            if (plan.public_short_tile && plan_public_short_tile<Index>(sequence, args, policy)) return;
            if (plan_public_row_ctas<Index>(sequence, args, policy)) return;
            if (supports_indexer_fallback<Index>(args) &&
                (try_plan_indexer_stream(sequence, args, policy) || plan_indexer_oom(sequence, args, policy)))
                return;
            TORCH_CHECK(false, "DeepSelect PPU: TopK K=", args.topk,
                " exceeds the available static shared memory budget of ",
                policy.max_optin_smem_bytes, " bytes");
    }
    TORCH_INTERNAL_ASSERT(false, "unknown PPU FP32 TopK backend");
}

template<typename Index>
bool is_indexer_request(const TopkSelectArgs& args, const ArchPolicy& policy) {
    if constexpr (sizeof(Index) == 4) {
        const auto input = reinterpret_cast<uintptr_t>(args.input);
        const auto output = reinterpret_cast<uintptr_t>(args.output_index);
        const bool aligned_output = output % 16 == 0 && args.stride_output_index_batch % 4 == 0;
        const bool aligned_input = input % 16 == 0 && args.stride_input_batch % 4 == 0;
        const uint32_t k512_max_vocab = policy.fp32.k512_max_vocab;
        const bool k512_width = args.topk == 512 && args.vocab_size <= k512_max_vocab;
        const bool k1024_width = args.topk == 1024 &&
            (args.vocab_size <= 16384 ||
             (args.vocab_size > 65536 && args.vocab_size <= 131072 &&
              uint64_t(args.batch_size) * 2 >= policy.sched_units && args.batch_size < 2u * policy.sched_units) ||
             (policy.fp32.enable_wide_k512_k1024_indexer && args.vocab_size <= 262144u &&
              args.batch_size >= 4u * policy.sched_units));
        const bool short_passthrough_ok = args.vocab_size <= args.topk &&
            (args.topk == 512 || args.topk == 1024 || args.topk == 2048) &&
            input % 4 == 0;
        if (args.batch_size && args.end_ptr && aligned_output &&
            !args.return_value && !args.sorted_value && !args.sorted_index &&
            ((aligned_input && (k512_width || k1024_width || args.topk == 2048)) ||
             (k512_width && args.vocab_size > args.topk) ||
             short_passthrough_ok)) {
            const auto rows = uint64_t(args.batch_size - 1);
            const auto input_end = input + (rows * args.stride_input_batch + args.vocab_size) * sizeof(float);
            const auto output_end = output + (rows * args.stride_output_index_batch + args.topk) * sizeof(Index);
            if (input_end <= output || output_end <= input) return true;
        }
    }
    return false;
}

template<typename Index>
ExecutionPlan select_execution_plan(const TopkSelectArgs& args, const ArchPolicy& policy) {
    if (is_indexer_request<Index>(args, policy)) {
        ExecutionPlan result{BackendDomain::indexer, {}, std::nullopt};
        if (args.vocab_size <= args.topk) {
            plan_kernel_sequence<Index>(result.primary, {.backend = Backend::short_passthrough}, args, policy);
            return result;
        }
        if (!policy.use_tuned_indexer) {
            plan_generic_indexer(result.primary, args, policy);
        } else {
            const auto launch = select_indexer_plan<Index>(args, policy);
            plan_kernel_sequence<Index>(result.primary, launch, args, policy);
        }
        if (result.primary.workspace_words && !plan_indexer_oom(result.oom.emplace(), args, policy))
            result.oom.reset();
        return result;
    }

    const auto sampler = plan_sampler(args, policy);
    constexpr LaunchPlan single_row{.backend = Backend::public_topk};
    if (sampler.route != SamplerRoute::none) {
        ExecutionPlan result{BackendDomain::sampler, {}, std::nullopt};
        result.primary.num_splits = 1;
        result.primary.workspace_words = sampler.workspace_words;
        auto sampler_args = args;
        sampler_args.ppu_split_count = 1;
        plan_sampler_kernels<Index>(result.primary, sampler, sampler_args);
        if (sampler.workspace_words) {
            auto& fallback = result.oom.emplace();
            if (!plan_public_row_ctas<Index>(fallback, sampler_args, policy))
                plan_sampler_oom(fallback, sampler_args, sizeof(Index));
        }
        return result;
    }

    ExecutionPlan result{BackendDomain::public_topk, {}, std::nullopt};
    const bool misaligned_indices = reinterpret_cast<uintptr_t>(args.output_index) % 16 != 0 ||
        args.stride_output_index_batch % (16 / sizeof(Index)) != 0;
    const bool unaligned_ragged = args.end_ptr && !args.return_value && !args.sorted_value &&
        !args.sorted_index && misaligned_indices;
    const auto launch = unaligned_ragged ? single_row : select_public_plan(args, policy);
    plan_kernel_sequence<Index>(result.primary, launch, args, policy);
    // A small SMEM budget can turn even a single-row launch into a workspace-backed stream.
    if (result.primary.workspace_words) {
        auto& fallback = result.oom.emplace();
        if (supports_indexer_fallback<Index>(args)) {
            if (!plan_indexer_oom(fallback, args, policy)) result.oom.reset();
        } else {
            plan_kernel_sequence<Index>(fallback, single_row, args, policy);
        }
    }
    return result;
}

template<typename Index>
void run_topk_select_kernel(TopkSelectArgs args, const at::Tensor& input, const ArchPolicy& policy) {
    args.ppu_workspace = nullptr;
    const auto plan = select_execution_plan<Index>(args, policy);
    const KernelSequence* sequence = &plan.primary;
    at::Tensor workspace;
    if (sequence->workspace_words) {
        const auto allocate_workspace = [&] {
            workspace = at::empty({sequence->workspace_words}, input.options().dtype(at::kInt));
            args.ppu_workspace = workspace.data_ptr();
        };
        try {
            allocate_workspace();
        } catch (const c10::OutOfMemoryError&) {
            if (!plan.oom) throw;
            sequence = &*plan.oom;
            if (sequence->workspace_words) allocate_workspace();
        }
    }
    sequence->run(args);
}

}  // namespace topk_select_fp32
