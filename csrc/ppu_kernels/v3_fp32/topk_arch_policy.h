#pragma once

#include <cstddef>
#include <cstdint>

namespace topk_select_fp32 {

enum class PpuArch : uint32_t { ZHENWU_810E = 100, ZHENWU_M890 = 150 };

struct ArchPolicy {
    PpuArch arch;
    uint32_t sched_units;
    uint32_t max_optin_smem_bytes;
    uint32_t max_threads_per_unit;
    uint32_t max_reg_bitplane_elems;
    bool use_m890_tuned_routes;
    float split_max_waves = 2.0f;
    float wide_cta_max_waves = 2.0f;
    uint32_t wide_sample_min_elems = 65536;
    float sampler_buckets_waves = 1.0f;

    constexpr uint32_t ctas_per_unit(uint32_t threads) const {
        return max_threads_per_unit / threads;
    }

    constexpr bool can_fit_static_smem(std::size_t bytes) const {
        return bytes <= max_optin_smem_bytes;
    }

    constexpr float waves(uint32_t batch) const {
        return float(batch) / float(sched_units);
    }
};

inline constexpr ArchPolicy make_arch_policy(PpuArch arch, uint32_t units, uint32_t optin_smem,
                                             uint32_t max_threads_per_unit) {
    if (arch == PpuArch::ZHENWU_810E)
        return {arch, units, optin_smem, max_threads_per_unit, 32768, false};
    return {arch, units, optin_smem, 2048, 32768, true};
}

}  // namespace topk_select_fp32
