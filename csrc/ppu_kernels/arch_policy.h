#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace topk_arch {

enum class PpuTarget : uint32_t { Ppu10 = 100, Ppu15 = 150, Ppu17 = 170 };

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

// Keep launch arguments within the existing kernel parameter layout.
struct Bf16LaunchPolicy {
    uint8_t paged_coop_row_limit = 16;
    uint8_t paged_persistent_waves = 1;
    uint8_t small_k_mid_persistent_waves = 1;
    bool use_k1024_compact_candidates = false;
};

struct Bf16ArchPolicy : Bf16LaunchPolicy {
    static constexpr bool single_wave(uint32_t rows, uint32_t units) { return rows <= units; }
    static constexpr uint32_t paged_short_wide_cta_limit(uint32_t units) { return units + 1; }
    static constexpr uint32_t short_seven_wave_limit(uint32_t units) { return 7 * units; }
    static constexpr uint32_t short_large_batch_limit(uint32_t units) { return (600 * units + 19) / 39; }
    static constexpr uint32_t k1024_coop_row_limit(uint32_t units) { return 16 * units / 39; }
};

struct Fp32ArchPolicy {
    uint32_t k512_max_vocab = 131072;
    uint32_t hist_max_vocab = 131072;
    uint32_t sample_collect_512_min_waves = 4;
    uint32_t finish_certified_inc_max_waves = 2;
    bool enable_wide_k512_k1024_indexer = false;
    bool prefer_single_cta_recover_m2 = false;
    bool enable_generic_wide_coop = false;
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
    Bf16ArchPolicy bf16{};
    Fp32ArchPolicy fp32{};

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
            if (units > UINT8_MAX) throw std::invalid_argument("PPU scheduling unit count exceeds BF16 policy range");
            ArchPolicy policy{target, units, optin_smem, max_threads_per_unit, 32768,
                              /*use_tuned_indexer=*/true, /*use_tuned_sampler=*/false, /*use_tuned_public=*/false};
            policy.bf16.paged_coop_row_limit = static_cast<uint8_t>(units);
            policy.bf16.paged_persistent_waves = 4;
            policy.bf16.small_k_mid_persistent_waves = 2;
            policy.bf16.use_k1024_compact_candidates = true;
            policy.k512_stream_band = {8192, 8448, 8, 0};
            policy.k2048_stream_band = {12288, 16384, 7, 8};
            return policy;
        }
        case PpuTarget::Ppu15: {
            ArchPolicy policy{target, units, optin_smem, 2048, 32768,
                              /*use_tuned_indexer=*/true, /*use_tuned_sampler=*/true, /*use_tuned_public=*/true};
            policy.k512_stream_band = {8192, 8448, 8, 0};
            policy.fp32.k512_max_vocab = 262144;
            policy.fp32.hist_max_vocab = 262144;
            policy.fp32.sample_collect_512_min_waves = 2;
            policy.fp32.finish_certified_inc_max_waves = 1;
            policy.fp32.enable_wide_k512_k1024_indexer = true;
            policy.fp32.prefer_single_cta_recover_m2 = true;
            policy.fp32.enable_generic_wide_coop = true;
            return policy;
        }
        case PpuTarget::Ppu17:
            break;  // Reserved until hardware validation.
    }
    throw std::invalid_argument("DeepSelect PPU: unsupported policy target");
}

}  // namespace topk_arch
