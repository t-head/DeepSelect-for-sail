#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace topk_select_fp32 {

enum class PpuTarget : uint32_t { Ppu10 = 100, Ppu15 = 150 };

struct StreamBand {
    uint32_t min_vocab_exclusive = 0;
    uint32_t max_vocab_inclusive = 0;
    uint32_t min_waves = 0;
    uint32_t max_waves_exclusive = 0;  // Zero means no upper limit.

    constexpr bool matches(uint32_t vocab_size, uint32_t batch_size, uint32_t sched_units) const {
        return vocab_size > min_vocab_exclusive && vocab_size <= max_vocab_inclusive &&
            uint64_t(batch_size) >= uint64_t(min_waves) * sched_units &&
            (!max_waves_exclusive || uint64_t(batch_size) < uint64_t(max_waves_exclusive) * sched_units);
    }
};

struct ArchPolicy {
    PpuTarget target;
    uint32_t sched_units;
    uint32_t max_optin_smem_bytes;
    uint32_t max_threads_per_unit;
    uint32_t max_reg_bitplane_elems;
    bool use_tuned_indexer;
    bool use_tuned_sampler;
    bool use_tuned_public;
    float split_max_waves = 2.0f;
    float wide_cta_max_waves = 2.0f;
    uint32_t wide_sample_min_elems = 65536;
    float sampler_buckets_waves = 1.0f;
    StreamBand k512_stream_band{};
    StreamBand k2048_stream_band{};

    constexpr uint32_t ctas_per_unit(uint32_t threads) const {
        return max_threads_per_unit / threads;
    }

    constexpr bool can_fit_static_smem(std::size_t bytes) const {
        // Both PPU 1.0 and 1.5 allocate static shared memory in 128-byte units.
        constexpr uint32_t granularity = 128;
        return bytes <= max_optin_smem_bytes / granularity * granularity;
    }

    constexpr float waves(uint32_t batch) const {
        return float(batch) / float(sched_units);
    }
};

inline constexpr ArchPolicy make_arch_policy(PpuTarget target, uint32_t units, uint32_t optin_smem,
                                             uint32_t max_threads_per_unit) {
    switch (target) {
        case PpuTarget::Ppu10: {
            ArchPolicy policy{target, units, optin_smem, max_threads_per_unit, 32768,
                              /*use_tuned_indexer=*/true, /*use_tuned_sampler=*/false, /*use_tuned_public=*/false};
            policy.k512_stream_band = {8192, 8448, 8, 0};
            policy.k2048_stream_band = {12288, 16384, 7, 8};
            return policy;
        }
        case PpuTarget::Ppu15:
            return {target, units, optin_smem, 2048, 32768,
                    /*use_tuned_indexer=*/true, /*use_tuned_sampler=*/true, /*use_tuned_public=*/true};
    }
    throw std::invalid_argument("DeepSelect PPU: unsupported policy target");
}

}  // namespace topk_select_fp32
