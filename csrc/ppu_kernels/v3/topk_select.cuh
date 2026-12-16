#pragma once

#include "topk_select.h"
#include "topk_short.cuh"
#include "topk_sampled_long.cuh"

namespace topk_select_bf16_normal {

template<typename Config>
class TopkSelectKernelBF16Normal : public topk_select_common::TopkSelectKernelBF16Base<Config> {
    using BF16Base = topk_select_common::TopkSelectKernelBF16Base<Config>;
public:
    using ValueT = typename BF16Base::ValueT;
    using AiuParams = typename BF16Base::AiuParams;
    using SharedMemoryPlanBase = typename BF16Base::SharedMemoryPlanBase;
    using EpilogueT = typename BF16Base::EpilogueT;
    using BF16Base::NUM_THREADS;
    using BF16Base::MAX_TOPK;
    using BF16Base::NUM_ELEMS_PER_SEG;
    using BF16Base::NUM_ELEMS_PER_ROUND;
    using BF16Base::NUM_SEGS_IN_INIT_WINDOW;
    using BF16Base::NUM_INIT_ROUNDS_MAX;
    using BF16Base::NUM_TAIL_ELEMS;
    using BF16Base::NUM_TAIL_SEGS;
    using BF16Base::NUM_SEGS_PER_ROUND;

    static_assert(Config::target_occupancy >= 1 && Config::target_occupancy <= 8);
    static_assert(MAX_TOPK == 512 || MAX_TOPK == 1024 || MAX_TOPK == 4096);
    static constexpr bool HAS_PARTIAL_ROUNDS = NUM_SEGS_PER_ROUND > NUM_TAIL_SEGS;
    struct SharedMemoryPlan : SharedMemoryPlanBase {};

    static __device__ __forceinline__
    void topk_select_kernel_devfunc(const TopkSelectArgs &args, const AiuParams &aiu_params) {
        uint32_t batch_idx = blockIdx.x;
        uint32_t end_vocab_idx = args.end_ptr == nullptr ? args.vocab_size : __ldg(args.end_ptr + batch_idx);

        extern __shared__ __align__(1024) char wksp_buf[];
        SharedMemoryPlan &smem = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

        uint32_t warp_idx = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
        uint32_t lane_idx = threadIdx.x % 32;

        if (end_vocab_idx <= args.topk) {
            EpilogueT::template topk_select_epilogue<true>(
                (ValueT*)smem.surviving_topk_pairs[0],
                (uint32_t*)(smem.surviving_topk_pairs[1]),
                args,
                batch_idx, end_vocab_idx
            );
            return;
        }

        uint32_t survivor_buf_idx = 0;
        bool have_nan = false;

        BF16Base::init_shared_memory(smem, warp_idx);

        uint32_t num_input_segs = ku::ceil_div(end_vocab_idx, (uint32_t)NUM_ELEMS_PER_SEG);
        uint32_t num_perm_segs = num_input_segs <= NUM_SEGS_IN_INIT_WINDOW ? 0u : (num_input_segs - 1) / NUM_TAIL_SEGS * NUM_TAIL_SEGS;
        uint32_t num_perm_elems = num_perm_segs * NUM_ELEMS_PER_SEG;
        uint32_t num_tail_elems_padded = num_perm_segs != 0 ? (uint32_t)NUM_TAIL_ELEMS : num_input_segs * NUM_ELEMS_PER_SEG;
        uint32_t num_rounds = ku::ceil_div(num_tail_elems_padded + num_perm_elems, (uint32_t)NUM_ELEMS_PER_ROUND);
        uint32_t num_init_rounds = min(num_rounds, (uint32_t)NUM_INIT_ROUNDS_MAX);

        BF16Base::scan_segs(
            aiu_params, smem,
            batch_idx, end_vocab_idx, args.topk,
            warp_idx, lane_idx,
            num_perm_segs,
            num_tail_elems_padded,
            end_vocab_idx - num_perm_elems,
            survivor_buf_idx,
            have_nan,
            [&](uint32_t m) {
                if constexpr (HAS_PARTIAL_ROUNDS) {
                    return (num_init_rounds + m) * NUM_SEGS_PER_ROUND + warp_idx < NUM_TAIL_SEGS + num_perm_segs;
                } else {
                    return true;
                }
            }
        );

        // Publish the final survivor buffer before the epilogue.
        have_nan = __syncthreads_or(have_nan) != 0;
        if (have_nan) {
            BF16Base::take_action_when_have_nan(args, batch_idx);
            return;
        }

        BF16Base::template stage_output_and_epilogue<Config::sorted_index>(
            smem, args,
            batch_idx, end_vocab_idx, survivor_buf_idx, warp_idx, lane_idx);
    }
};

template<typename Kernel>
__launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY)
__global__ void topk_kernel(__grid_constant__ const TopkSelectArgs args, __grid_constant__ const typename Kernel::AiuParams aiu_params) {
    Kernel::topk_select_kernel_devfunc(args, aiu_params);
}

template<typename Config, bool USE_VECTOR, uint32_t THREADS = 256>
__launch_bounds__(THREADS)
__global__ void topk_copy_kernel(__grid_constant__ const TopkSelectArgs args) {
    using ValueT = typename Config::ValueT;
    using OutIdxT = typename Config::OutIdxT;
    static_assert(THREADS == 128 || THREADS == 256);
    uint32_t batch_idx = blockIdx.x;
    uint32_t end_vocab_idx = args.end_ptr == nullptr ? args.vocab_size : __ldg(args.end_ptr + batch_idx);
    const ValueT *input_values = reinterpret_cast<const ValueT*>(args.input) + (uint64_t)batch_idx * args.stride_input_batch;
    OutIdxT *result_indices = reinterpret_cast<OutIdxT*>(args.output_index) + (uint64_t)batch_idx * args.stride_output_index_batch;
    ValueT *result_values = Config::return_value
        ? reinterpret_cast<ValueT*>(args.output_value) + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
    int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;
    if constexpr (USE_VECTOR && !Config::return_value) {
        if ((reinterpret_cast<uintptr_t>(result_indices) & 15u) == 0) {
            constexpr uint32_t WIDTH = 16 / sizeof(OutIdxT);
            for (uint32_t base = threadIdx.x * WIDTH; base < args.topk; base += THREADS * WIDTH) {
                OutIdxT indices[WIDTH];
                _Pragma("unroll")
                for (uint32_t i = 0; i < WIDTH; ++i)
                    indices[i] = base + i < end_vocab_idx ? (OutIdxT)(base + i) + output_idx_offset : (OutIdxT)args.idx_oob_fill_value;
                if (base + WIDTH <= args.topk) {
                    if constexpr (sizeof(OutIdxT) == 4)
                        *reinterpret_cast<uint4*>(result_indices + base) = make_uint4(
                            (uint32_t)indices[0], (uint32_t)indices[1], (uint32_t)indices[2], (uint32_t)indices[3]);
                    else
                        *reinterpret_cast<ulonglong2*>(result_indices + base) = make_ulonglong2(
                            (unsigned long long)indices[0], (unsigned long long)indices[1]);
                } else {
                    _Pragma("unroll")
                    for (uint32_t i = 0; i < WIDTH; ++i)
                        if (base + i < args.topk)
                            result_indices[base + i] = indices[i];
                }
            }
            return;
        }
    }
    for (uint32_t i = threadIdx.x; i < args.topk; i += THREADS) {
        result_indices[i] = i < end_vocab_idx ? (OutIdxT)i + output_idx_offset : (OutIdxT)args.idx_oob_fill_value;
        if constexpr (Config::return_value)
            result_values[i] = i < end_vocab_idx ? input_values[i] : (ValueT)args.value_oob_fill_value;
    }
}

template<typename Config>
void run_topk_select_kernel(const TopkSelectArgs &args, bool single_wave) {
    KU_ASSERT(args.sorted_value == Config::sorted_value, "Dispatch failure");
    KU_ASSERT(args.sorted_index == Config::sorted_index, "Dispatch failure");
    KU_ASSERT(args.return_value == Config::return_value, "Dispatch failure");
    static_assert(std::is_same_v<typename Config::ValueT, ppu_bfloat16>);
    KU_ASSERT(args.vocab_size < MAX_VOCAB_SIZE, "`vocab_size` is too big");

    KU_ASSERT(args.topk <= Config::max_topk, "topk is too large. Maximum allowed: %d\n", Config::max_topk);
    static_assert(INPUT_STRIDE_ALIGNMENT_REQUIREMENT % 16 == 0);
    KU_ASSERT(args.stride_input_batch % 8 == 0, "stride_input_batch must be 16B-aligned");

    if (args.vocab_size <= args.topk) {
        auto kernel = args.batch_size <= 6 ? topk_copy_kernel<Config, false> : topk_copy_kernel<Config, true>;
        uint32_t threads = 256;
        if constexpr (!Config::return_value && std::is_same_v<typename Config::OutIdxT, int32_t>) {
            if (args.batch_size > 6 && args.topk <= 512) {
                kernel = topk_copy_kernel<Config, true, 128>;
                threads = 128;
            }
        }
        ku::launch_kernel(ku::KernelLaunchConfig {
            dim3(args.batch_size),
            dim3(threads),
            0,
            args.stream
        }, kernel, args);
        return;
    }
    if constexpr (Config::max_topk == 512 && !Config::sorted_index && !Config::return_value
                  && std::is_same_v<typename Config::OutIdxT, int32_t>) {
        if (args.topk == 512 && args.end_ptr == nullptr && args.ppu_workspace == nullptr
            && args.batch_size >= 1024 && args.vocab_size > 16384 && args.vocab_size <= 131072) {
            run_topk_persistent<Config, 2048, 3072, 6, 2>(args);
            return;
        }
        if (args.topk == 512 && args.end_ptr != nullptr && args.ppu_workspace == nullptr) {
            if (args.batch_size > 128 && args.batch_size <= 1024
                && args.vocab_size > 4096 && args.vocab_size <= 8192) {
                run_topk_ragged_short<Config, 256, true>(args);
                return;
            }
            const uint32_t sampled_max_width = args.batch_size <= 512 ? 16384u : 32768u;
            if (args.batch_size > 256 && args.batch_size < 1024
                && args.vocab_size > 8192 && args.vocab_size <= sampled_max_width) {
                run_topk_single_select_impl<Config, 256, 1024, 4, 1536, 8, 2, true, true, true, 0, true, 4>(args);
                return;
            }
            const uint32_t group_sample_min_width = args.batch_size <= 48 ? 65536u : 32768u;
            if (args.batch_size > 16 && args.batch_size <= 128
                && args.vocab_size > group_sample_min_width && args.vocab_size <= 131072) {
                run_topk_group_sampled<Config, 31>(args);
                return;
            }
            if (args.batch_size <= 16 && args.vocab_size > 65536 && args.vocab_size <= 131072) {
                run_topk_single_select_impl<Config, 1024, 2048, 4, 3072, 1, 2, true, true>(args);
                return;
            }
            if (args.batch_size <= 32 && args.vocab_size > 16384 && args.vocab_size <= 32768) {
                if (args.vocab_size <= 24576)
                    run_topk_wide_exact<Config, 24576, 10>(args);
                else
                    run_topk_wide_exact<Config>(args);
                return;
            }
            if (args.batch_size <= 48 && args.vocab_size > 32768 && args.vocab_size <= 65536) {
                run_topk_group_sampled<Config>(args);
                return;
            }
            if (args.batch_size <= 128 && args.vocab_size > 16384 && args.vocab_size <= 131072) {
                if (args.vocab_size <= 32768 || args.batch_size <= 16)
                    run_topk_single_select_impl<Config, 512, 2048, 4, 3072, 4, 2, true, true, true>(args);
                else
                    run_topk_single_select_impl<Config, 512, 4096, 4, 3072, 3, 2, true, true, true>(args);
                return;
            }
            if (args.vocab_size > 1024 && args.vocab_size <= 2048) {
                if (args.batch_size <= topk_arch::Bf16ArchPolicy::short_seven_wave_limit(args.num_sms))
                    run_topk_short_select_kernel_impl<Config, 256, 2048, false, 4, 9, true, true, true, true, true>(args);
                else
                    run_topk_short_select_kernel_impl<Config, 64, 2048, false, 16, 9, true, true, true, true, true>(args);
                return;
            }
            if (args.vocab_size > 2048 && args.vocab_size <= 4096) {
                if (args.batch_size <= 128 && args.vocab_size <= 3072)
                    run_topk_short_select_kernel_impl<Config, 384, 3072, false, 4, 10, true, true, true, true, true, 2>(args);
                else if (args.batch_size <= 64)
                    run_topk_short_select_kernel_impl<Config, 512, 4096, false, 4, 10, true, true, true, true, true, 2>(args);
                else if (args.batch_size <= topk_arch::Bf16ArchPolicy::short_seven_wave_limit(args.num_sms))
                    run_topk_short_select_kernel_impl<Config, 256, 4096, false, 8, 10, true, true, true, true, true>(args);
                else if (args.vocab_size <= 3072)
                    run_topk_short_select_kernel_impl<Config, 128, 3072, false, 12, 10, true, true, true, true, true>(args);
                else
                    run_topk_short_select_kernel_impl<Config, 128, 4096, false, 16, 10, true, true, true, true, true>(args);
                return;
            }
            if (args.batch_size <= 128 && args.vocab_size > 4096 && args.vocab_size <= 8192) {
                if (args.batch_size <= 32 && args.vocab_size <= 6144)
                    run_topk_short_select_kernel_impl<Config, 768, 6144, false, 4, 10, true, true, true, true, true, 1>(args);
                else if (args.batch_size <= 32 && args.vocab_size <= 7168)
                    run_topk_short_select_kernel_impl<Config, 896, 7168, false, 4, 11, true, true, true, true, true, 1>(args);
                else
                    run_topk_short_select_kernel_impl<Config, 512, 8192, false, 8, 10, true, true, true, true, true, 2>(args);
                return;
            }
            if (args.batch_size <= 64 && args.vocab_size > 8192 && args.vocab_size <= 16384) {
                if (args.vocab_size <= 10240) {
                    if (args.batch_size <= 32)
                        run_topk_short_select_kernel_impl<Config, 640, 10240, false, 8, 10, true, true, true, true, true, 1>(args);
                    else
                        run_topk_short_select_kernel_impl<Config, 640, 10240, false, 8, 11, true, true, true, true, true, 1>(args);
                } else if (args.vocab_size <= 12288) {
                    run_topk_short_select_kernel_impl<Config, 768, 12288, false, 8, 11, true, true, true, true, true, 1>(args);
                } else {
                    run_topk_short_select_kernel_impl<Config, 1024, 16384, false, 8, 11, true, true, true, true, true, 1>(args);
                }
                return;
            }
            if (args.batch_size >= 4096 && args.vocab_size > 16384 && args.vocab_size <= 65536) {
                run_topk_packed_persistent<Config>(args);
                return;
            }
            if (args.vocab_size > 4096 && args.vocab_size <= 16384 &&
                args.batch_size >= (args.vocab_size <= 8192 ? 8192u : 2048u)) {
                run_topk_packed_persistent<Config>(args);
                return;
            }
            if (args.batch_size >= 1024 && args.vocab_size > 8192) {
                if (args.vocab_size <= 16384 && args.vocab_size > 14336)
                    run_topk_persistent<Config, 1024, 3072, 8, 2>(args);
                else if (args.vocab_size <= 16384)
                    run_topk_persistent<Config, 2048, 3072, 8, 2, false>(args);
                else if (args.vocab_size <= 65536)
                    run_topk_persistent<Config, 1024, 3072, 8, 2, true, true>(args);
                else if (args.vocab_size <= 131072) {
                    if (args.batch_size >= 4096)
                        run_topk_wide_persistent<Config>(args);
                    else
                        run_topk_persistent<Config, 2048, 3072, 6, 2>(args);
                } else if (args.vocab_size <= 524288)
                    run_topk_persistent<Config, 4096, 3072, 6, 2>(args);
                else
                    run_topk_persistent<Config, 4096, 4096, 6, 3>(args);
                return;
            }
            if (args.batch_size >= 2048 && args.vocab_size > 4096 && args.vocab_size <= 8192) {
                run_topk_mid_persistent<Config>(args);
                return;
            }
            if (args.batch_size > 6 && args.batch_size <= 128 &&
                args.vocab_size > 8192 && args.vocab_size <= 16384) {
                if (args.batch_size > 64 && args.vocab_size <= 12288)
                    run_topk_short_select_kernel_impl<Config, 512, 12288, false, 12, 10, true, true, true, true, true, 2>(args);
                else
                    run_topk_short_select_kernel_impl<Config, 512, 16384, false, 16, 10, false, true, true, true, true>(args);
                return;
            }
            if (args.batch_size > 128 && args.batch_size < 1024
                && args.vocab_size > 8192 && args.vocab_size <= 16384) {
                run_topk_narrow_short<Config>(args);
                return;
            }
            if (args.batch_size > topk_arch::Bf16ArchPolicy::short_large_batch_limit(args.num_sms) && args.vocab_size > 4096 && args.vocab_size <= 8192) {
                run_topk_short_select_kernel_impl<Config, 256, 8192, false, 16, 9>(args);
                return;
            }
        }
        if (args.topk == 512 && args.batch_size > 16 && args.vocab_size > 16384
            && args.end_ptr != nullptr && args.ppu_workspace == nullptr) {
            if (args.batch_size <= 128 && args.vocab_size > 131072 && args.vocab_size <= 262144) {
                run_topk_single_select_impl<Config, 512, 4096, 6, 2048, 4, 2, true, true, true, 8192>(args);
                return;
            }
            if (args.vocab_size <= 131072)
                run_topk_single_select_impl<Config, 256, 2048, 6, 3072, 8>(args);
            else if (args.vocab_size > 524288 || args.batch_size <= 256)
                run_topk_single_select_impl<Config, 256, 4096, 6, 4096, 6, 3>(args);
            else
                run_topk_single_select_impl<Config, 256, 4096, 6, 3072, 8, 2>(args);
            return;
        }
    }
    if constexpr (Config::max_topk == 4096 && !Config::sorted_index && !Config::return_value
                  && std::is_same_v<typename Config::OutIdxT, int32_t>) {
        if (args.topk == 2048 && args.ppu_workspace == nullptr) {
            using IndexConfig = TopkSelectConfig<typename Config::ValueT, typename Config::OutIdxT,
                false, false, false, 2048, 256, 2, 4096, 4096, 3>;
            if (args.batch_size >= 1024 && args.end_ptr != nullptr &&
                args.vocab_size > 12288 && args.vocab_size <= 14336) {
                run_topk_mid_persistent<IndexConfig>(args);
                return;
            }
            if (args.batch_size >= 128 && args.vocab_size > 8192 && args.vocab_size <= 16384) {
                run_topk_narrow_short<IndexConfig>(args);
                return;
            }
            if (args.vocab_size > 16384) {
                if (args.batch_size <= 64 && args.vocab_size <= 24576) {
                    run_topk_short_select_kernel_impl<IndexConfig, 1024, 24576, false, 12>(args);
                } else if (args.batch_size <= 64) {
                    run_topk_single_select_impl<IndexConfig, 512, 1024, 6, 6144, 1, 2, true, true>(args);
                } else if (args.vocab_size > 262144 ||
                           (args.batch_size >= 256 && args.batch_size < 512 && args.vocab_size > 65536)) {
                    run_topk_single_select_impl<IndexConfig, 256, 4096, 6, 4096, 6, 2, true, true>(args);
                } else {
                    run_topk_single_select_impl<IndexConfig, 256, 2048, 6, 4096, 6, 2, true, true>(args);
                }
                return;
            }
        }
    }
    if constexpr (Config::max_topk == 4096) {
        if (args.topk == 2048 && args.batch_size >= 128 && args.vocab_size <= 131072) {
            using K2048Config = TopkSelectConfig<typename Config::ValueT, typename Config::OutIdxT,
                false, Config::sorted_index, Config::return_value, 2048, 256, 2, 4096, 4096, 3>;
            if (args.vocab_size <= 4096)
                run_topk_short_select_kernel_impl<K2048Config, 256, 4096, false>(args);
            else if (args.vocab_size <= 8192)
                run_topk_short_select_kernel_impl<K2048Config, 256, 8192, false>(args);
            else if (args.vocab_size <= 16384)
                run_topk_short_select_kernel_impl<K2048Config, 256, 16384, false>(args);
            else {
                run_topk_sampled_long_select_kernel<K2048Config>(args);
            }
            return;
        }
    }
    if constexpr (Config::max_topk <= 1024) {
        if (args.vocab_size > 16384) {
            if constexpr (Config::max_topk == 1024 && !Config::sorted_index && !Config::return_value &&
                          std::is_same_v<typename Config::OutIdxT, int32_t>) {
                if (args.bf16.use_k1024_compact_candidates && args.end_ptr &&
                    args.batch_size >= 8 * args.num_sms && args.vocab_size <= 65536) {
                    run_topk_single_select_impl<Config, 256, 2048, 6, 4096>(args);
                    return;
                }
            }
            run_topk_sampled_long_select_kernel<Config>(args);
            return;
        }
        if (args.vocab_size > 4096 && args.vocab_size <= 8192) {
            if (args.end_ptr != nullptr && args.batch_size > 6 && args.batch_size <= 128)
                run_topk_short_select_kernel_impl<Config, 512, 8192, false>(args);
            else
                run_topk_short_select_kernel<Config, 8192>(args, single_wave);
            return;
        }
        if (args.end_ptr != nullptr && args.vocab_size > 8192 &&
            args.batch_size > 6 && args.batch_size <= 128) {
            run_topk_short_select_kernel_impl<Config, 512, 16384, false>(args);
            return;
        }
        if (args.vocab_size <= 1024)
            run_topk_short_select_kernel<Config, 1024>(args, single_wave);
        else if (args.vocab_size <= 4096)
            run_topk_short_select_kernel<Config, 4096>(args, single_wave);
        else if (args.vocab_size == 16384 && args.end_ptr == nullptr)
            run_topk_short_select_kernel<Config, 16384, true>(args, single_wave);
        else
            run_topk_short_select_kernel<Config, 16384>(args, single_wave);
    } else {
        using Kernel = TopkSelectKernelBF16Normal<Config>;
        auto kernel = topk_kernel<Kernel>;
        constexpr size_t smem_size = sizeof(typename Kernel::SharedMemoryPlan);
        KU_ASSERT(smem_size * Kernel::TARGET_OCCUPANCY <= args.shared_memory_size_per_sm);
        typename Kernel::AiuParams aiu_params = {Kernel::make_topk_tensor_map(args)};
        ku::launch_kernel(ku::KernelLaunchConfig {
            dim3(args.batch_size),
            dim3(Kernel::NUM_THREADS),
            smem_size,
            args.stream
        }, kernel, args, aiu_params);
    }
}

}   // topk_select_bf16_normal
