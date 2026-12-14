#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <algorithm>
#include <type_traits>
#include <cassert>
#include <cstddef>
#include <kerutils/kerutils.cuh>

#include "structs.h"
#include "ppu_kernels/arch_traits.cuh"
#include "utils.cuh"
#include "ppu_kernels/config.h"
#include "ppu_kernels/bit_utils.cuh"

struct transac_bar_t {
    uint64_t state;

    __device__ __forceinline__ void init(uint32_t count) {
        uint32_t addr = ku::shared_address(&state);
        asm volatile("ppu.mbarrier.init.shared.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
    }

    __device__ __forceinline__ void arrive() {
        uint32_t addr = ku::shared_address(&state);
        asm volatile("ppu.cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(addr) : "memory");
    }

    __device__ __forceinline__ void wait(uint32_t phase) const {
        uint32_t addr = ku::shared_address(&state);
        asm volatile(
            "{\n"
            ".reg .pred done;\n"
            "wait_loop:\n"
            "ppu.mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
            "@!done ppu.bra wait_loop;\n"
            "}\n"
            :: "r"(addr), "r"(phase) : "memory");
    }
};

namespace topk_select_common {

static constexpr uint32_t NUM_BYTES_PER_GMEM_STORE = 128 / 8;
#define LOAD_FROM_GMEM(src_ptr, dst_reg) KU_LDG_128(src_ptr, dst_reg, ".nc", "no_allocate", "256B")
#define STORE_TO_GMEM(dst_ptr, src_reg) KU_STG_128(dst_ptr, src_reg, "no_allocate", "")

static constexpr uint32_t NUM_BYTES_PER_SMEM_STORE = 16;

template<uint32_t NUM_VALUES, typename ValueT>
__device__ __forceinline__
void ld_shared(ValueT res[NUM_VALUES], const ValueT* ptr) {
    constexpr uint32_t NUM_BYTES_TO_LOAD = NUM_VALUES * sizeof(ValueT);
    static_assert(NUM_BYTES_TO_LOAD == 16 || NUM_BYTES_TO_LOAD == 8 || NUM_BYTES_TO_LOAD == 4 || NUM_BYTES_TO_LOAD == 2);
    uint32_t addr = ku::shared_address(ptr);
    if constexpr (NUM_BYTES_TO_LOAD == 16) {
        *(__int128_t*)res = ku::ld_shared(ptr);
    } else if constexpr (NUM_BYTES_TO_LOAD == 8) {
        asm volatile ("ppu.ld.weak.shared::cta.b64 %0, [%1];\n" : "=l"(*(int64_t*)res) : "r"(addr) : "memory");
    } else if constexpr (NUM_BYTES_TO_LOAD == 4) {
        asm volatile ("ppu.ld.weak.shared::cta.b32 %0, [%1];\n" : "=r"(*(int32_t*)res) : "r"(addr) : "memory");
    } else if constexpr (NUM_BYTES_TO_LOAD == 2) {
        asm volatile ("ppu.ld.weak.shared::cta.b16 %0, [%1];\n" : "=h"(*(int16_t*)res) : "r"(addr) : "memory");
    } else {
        __builtin_unreachable();
    }
}

template<uint32_t NUM_VALUES, typename ValueT>
__device__ __forceinline__
void st_global(ValueT* ptr, ValueT src[NUM_VALUES]) {
    constexpr uint32_t NUM_BYTES_TO_STORE = NUM_VALUES * sizeof(ValueT);
    static_assert(NUM_BYTES_TO_STORE == 16 || NUM_BYTES_TO_STORE == 8 || NUM_BYTES_TO_STORE == 4 || NUM_BYTES_TO_STORE == 2);
    if constexpr (NUM_BYTES_TO_STORE == 16) {
        KU_STG_128(ptr, src, "no_allocate", "");
    } else if constexpr (NUM_BYTES_TO_STORE == 8) {
        *(uint64_t*)ptr = *(uint64_t*)src;
    } else if constexpr (NUM_BYTES_TO_STORE == 4) {
        *(uint32_t*)ptr = *(uint32_t*)src;
    } else if constexpr (NUM_BYTES_TO_STORE == 2) {
        *(uint16_t*)ptr = *(uint16_t*)src;
    } else {
        __builtin_unreachable();
    }
}

template<typename Config>
struct EpilogueRunner {
    using ValueT = typename Config::ValueT;
    using OutIdxT = typename Config::OutIdxT;
    static_assert(std::is_same_v<ValueT, ppu_bfloat16> || std::is_same_v<ValueT, float>);
    static_assert(std::is_same_v<OutIdxT, int32_t> || std::is_same_v<OutIdxT, int64_t>);
    using UIntValueT = std::conditional_t<std::is_same_v<ValueT, float>, uint32_t, uint16_t>;
    static constexpr uint32_t NUM_THREADS = Config::num_threads;
    static constexpr uint32_t MAX_TOPK = Config::max_topk;
    static constexpr uint32_t NUM_VALUES_PER_LOAD_STORE = NUM_BYTES_PER_GMEM_STORE / sizeof(ValueT);
    using BlockRadixSortT = cub::BlockRadixSort<uint32_t, NUM_THREADS, MAX_TOPK / NUM_THREADS, uint32_t, 4, true>;
    using BlockRadixSortTempStorageT = std::conditional_t<Config::sorted_value, typename BlockRadixSortT::TempStorage, char>;

    template<typename ValueBitsT>
    static __device__ __forceinline__ void write_outputs(
        const TopkSelectArgs& args, uint32_t row, uint32_t count,
        const uint32_t* indices, const ValueBitsT* raw_values, ValueBitsT fill_bits) {
        static_assert(sizeof(ValueBitsT) == sizeof(ValueT));
        auto output_indices = static_cast<OutIdxT*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        ValueBitsT* output_values = Config::return_value ? static_cast<ValueBitsT*>(args.output_value) +
            uint64_t(row) * args.stride_output_value_batch : nullptr;
        int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
        for (uint32_t i = threadIdx.x; i < args.topk; i += NUM_THREADS) {
            output_indices[i] = i < count ? static_cast<OutIdxT>(int64_t(indices[i]) + offset) :
                static_cast<OutIdxT>(args.idx_oob_fill_value);
            if constexpr (Config::return_value) output_values[i] = i < count ? raw_values[i] : fill_bits;
        }
    }

    template<bool IS_SHORTCUT>  // "shortcut" means `end_vocab_idx` <= `topk`
    static __device__ __forceinline__ void topk_select_epilogue(
        typename Config::ValueT* smem_value_buf,    // [MAX_TOPK]
        uint32_t* smem_index_buf,   // [MAX_TOPK]
        const TopkSelectArgs &args,
        uint32_t batch_idx,
        uint32_t end_vocab_idx
    ) {
        static_assert(std::is_same_v<ValueT, ppu_bfloat16> && !Config::sorted_value);
        // Outside the shortcut, survivors must be visible in shared memory before entry.

        ValueT* input_values = Config::return_value ? (ValueT*)args.input + (uint64_t)batch_idx * args.stride_input_batch : nullptr;
        OutIdxT* result_indices = (OutIdxT*)args.output_index + (uint64_t)batch_idx * args.stride_output_index_batch;
        ValueT* result_values = Config::return_value ? (ValueT*)args.output_value + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
        int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;
        ValueT oob_fill_value = Config::return_value && IS_SHORTCUT ? (ValueT)args.value_oob_fill_value : (ValueT)0.0f;

        if constexpr (IS_SHORTCUT) {
            constexpr uint32_t NUM_OUTPUT_IDXS_PER_STORE = NUM_BYTES_PER_GMEM_STORE / sizeof(OutIdxT);
            #pragma unroll 2
            for (uint32_t i = threadIdx.x * NUM_OUTPUT_IDXS_PER_STORE; i < args.topk; i += NUM_THREADS * NUM_OUTPUT_IDXS_PER_STORE) {
                OutIdxT out[NUM_OUTPUT_IDXS_PER_STORE];
                _Pragma("unroll")
                for (uint32_t j = 0; j < NUM_OUTPUT_IDXS_PER_STORE; ++j)
                    out[j] = i+j < end_vocab_idx ? (OutIdxT)(i+j) + output_idx_offset : args.idx_oob_fill_value;
                STORE_TO_GMEM(result_indices + i, out);
            }
            if constexpr (Config::return_value) {
                #pragma unroll 2
                for (uint32_t i = threadIdx.x * NUM_VALUES_PER_LOAD_STORE; i < args.topk; i += NUM_THREADS * NUM_VALUES_PER_LOAD_STORE) {
                    ValueT values[NUM_VALUES_PER_LOAD_STORE];
                    if (i < end_vocab_idx) {
                        LOAD_FROM_GMEM(input_values + i, values);
                    }
                    _Pragma("unroll")
                    for (uint32_t j = 0; j < NUM_VALUES_PER_LOAD_STORE; ++j)
                        values[j] = i+j < end_vocab_idx ? values[j] : oob_fill_value;
                    STORE_TO_GMEM(result_values + i, values);
                }
            }
        } else {
            constexpr uint32_t NUM_OUTPUT_IDX_PER_ROUND = std::min(NUM_BYTES_PER_SMEM_STORE / sizeof(uint32_t), NUM_BYTES_PER_GMEM_STORE / sizeof(OutIdxT));
            #pragma unroll 2
            for (uint32_t i = threadIdx.x * NUM_OUTPUT_IDX_PER_ROUND; i < args.topk; i += NUM_THREADS * NUM_OUTPUT_IDX_PER_ROUND) {
                uint32_t indices_u32[NUM_OUTPUT_IDX_PER_ROUND];
                OutIdxT out[NUM_OUTPUT_IDX_PER_ROUND];
                ld_shared<NUM_OUTPUT_IDX_PER_ROUND>(indices_u32, smem_index_buf + i);
                _Pragma("unroll")
                for (uint32_t j = 0; j < NUM_OUTPUT_IDX_PER_ROUND; ++j)
                    out[j] = (OutIdxT)indices_u32[j] + output_idx_offset;
                st_global<NUM_OUTPUT_IDX_PER_ROUND>(result_indices + i, out);
            }

            if constexpr (Config::return_value) {
                constexpr uint32_t NUM_VALUES_PER_ROUND = std::min(NUM_BYTES_PER_SMEM_STORE, NUM_BYTES_PER_GMEM_STORE) / sizeof(ValueT);
                #pragma unroll 2
                for (uint32_t i = threadIdx.x * NUM_VALUES_PER_ROUND; i < args.topk; i += NUM_THREADS * NUM_VALUES_PER_ROUND) {
                    uint16_t values[NUM_VALUES_PER_ROUND];
                    ld_shared<NUM_VALUES_PER_ROUND>(values, (uint16_t*)(smem_value_buf + i));
                    st_global<NUM_VALUES_PER_ROUND>((uint16_t*)(result_values + i), values);
                }
            }
        }
    }

    static __device__ __forceinline__ void write_staged_outputs(
        const TopkSelectArgs &args, uint32_t batch_idx, uint32_t end_vocab_idx, uint32_t count,
        uint32_t* smem_index_buf, UIntValueT* raw_values,
        BlockRadixSortTempStorageT &sort_temp_storage
    ) {
        if constexpr (Config::sorted_value) {
            static_assert(std::is_same_v<ValueT, float>);
            uint32_t fill_bits = __float_as_uint(args.value_oob_fill_value);
            auto output_indices = static_cast<OutIdxT*>(args.output_index) + uint64_t(batch_idx) * args.stride_output_index_batch;
            UIntValueT* output_values = static_cast<UIntValueT*>(args.output_value) + uint64_t(batch_idx) * args.stride_output_value_batch;
            int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[batch_idx]) : 0;
            constexpr uint32_t ITEMS = MAX_TOPK / NUM_THREADS;
            uint32_t keys[ITEMS], positions[ITEMS];
            _Pragma("unroll")
            for (uint32_t j = 0; j < ITEMS; ++j) {
                uint32_t i = threadIdx.x * ITEMS + j;
                keys[j] = i < count ? key_from_bits(raw_values[i]) : 0;
                // Preserve signed-zero payloads separately from normalized sort keys.
                positions[j] = i;
            }
            __syncthreads();
            BlockRadixSortT(sort_temp_storage).SortDescending(keys, positions);
            _Pragma("unroll")
            for (uint32_t j = 0; j < ITEMS; ++j) {
                uint32_t i = threadIdx.x * ITEMS + j;
                if (i < args.topk) {
                    uint32_t pos = positions[j];
                    output_indices[i] = i < count ? static_cast<OutIdxT>(int64_t(smem_index_buf[pos]) + offset) :
                        static_cast<OutIdxT>(args.idx_oob_fill_value);
                    output_values[i] = i < count ? raw_values[pos] : fill_bits;
                }
            }
        } else if constexpr (std::is_same_v<ValueT, float>) {
            write_outputs(args, batch_idx, count, smem_index_buf, raw_values, __float_as_uint(args.value_oob_fill_value));
        } else {
            topk_select_epilogue<false>(reinterpret_cast<ValueT*>(raw_values), smem_index_buf, args, batch_idx, end_vocab_idx);
        }
    }
};

template<typename Config>
class TopkSelectKernelBase {
public:
    using ValueT = Config::ValueT;
    using OutIdxT = Config::OutIdxT;
    static_assert(std::is_same_v<ValueT, ppu_bfloat16> || std::is_same_v<ValueT, float>);

    static constexpr uint32_t PLACEHOLDER_U32 = 0xff80; // -INF
    static constexpr uint64_t PLACEHOLDER_B64 = 0xff80ff80ff80ff80;
    static constexpr uint64_t PLACEHOLDER_PAIR = (uint64_t)PLACEHOLDER_U32 << 32;

    static constexpr uint32_t TARGET_OCCUPANCY = Config::target_occupancy;
    static constexpr uint32_t NUM_THREADS = Config::num_threads;
    static constexpr uint32_t NUM_WARPS = NUM_THREADS / 32;
    static constexpr uint32_t MAX_TOPK = Config::max_topk;
    static_assert(NUM_THREADS == 256 || NUM_THREADS == 512);

    static constexpr uint32_t NUM_ELEMS_PER_128b = 16 / sizeof(ValueT);
    static constexpr uint32_t NUM_UINT32_PER_128b = 4;
    static constexpr uint32_t NUM_ELEMS_PER_ROUND = Config::elements_per_round;
    static constexpr uint32_t NUM_ELEMS_PER_THREAD_PER_ROUND = NUM_ELEMS_PER_ROUND / NUM_THREADS;
    static constexpr uint32_t NUM_128b_PER_THREAD_PER_ROUND = NUM_ELEMS_PER_THREAD_PER_ROUND / NUM_ELEMS_PER_128b;
    static_assert(NUM_ELEMS_PER_ROUND % (NUM_ELEMS_PER_128b * NUM_THREADS) == 0);
    static constexpr uint32_t ELEMS_PER_THREAD_PER_ROUND_MASK = NUM_ELEMS_PER_THREAD_PER_ROUND - 1;

    static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND == 16);

    static constexpr uint32_t NUM_ELEMS_PER_SEG = Config::elements_per_segment;
    static_assert(NUM_ELEMS_PER_SEG == 512);
    // The tail is visited sequentially.
    static constexpr uint32_t NUM_TAIL_ELEMS = 4096;
    static constexpr uint32_t NUM_TAIL_SEGS = NUM_TAIL_ELEMS / NUM_ELEMS_PER_SEG;
    static constexpr uint32_t NUM_ELEMS_IN_INIT_WINDOW = 32768 / sizeof(ValueT);
    static constexpr uint32_t NUM_INIT_ROUNDS_MAX = NUM_ELEMS_IN_INIT_WINDOW / NUM_ELEMS_PER_ROUND;
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % NUM_ELEMS_PER_ROUND == 0);
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % NUM_ELEMS_PER_SEG == 0);

    static constexpr uint32_t NUM_SEGS_PER_ROUND = NUM_ELEMS_PER_ROUND / NUM_ELEMS_PER_SEG;
    static_assert(NUM_ELEMS_PER_ROUND % NUM_ELEMS_PER_SEG == 0);
    static_assert(NUM_ELEMS_PER_SEG % NUM_ELEMS_PER_128b == 0);
    static constexpr uint32_t NUM_128b_PER_SEG = NUM_ELEMS_PER_SEG / NUM_ELEMS_PER_128b;
    static_assert(NUM_THREADS % NUM_128b_PER_SEG == 0);
    static_assert(NUM_128b_PER_SEG % 32 == 0);

    static constexpr uint32_t NUM_ISSUE_WARPS = NUM_SEGS_PER_ROUND < 4 ? NUM_SEGS_PER_ROUND : 4;
    static constexpr uint32_t NUM_SEGS_PER_ISSUE_WARP = NUM_SEGS_PER_ROUND / NUM_ISSUE_WARPS;
    static_assert(NUM_SEGS_PER_ROUND % NUM_ISSUE_WARPS == 0);
    static_assert(NUM_TAIL_SEGS % NUM_ISSUE_WARPS == 0);
    static_assert(NUM_WARPS >= NUM_ISSUE_WARPS);

    static constexpr uint32_t NUM_AIU_LOAD_BUFS = Config::aiu_buffer_depth;
    static constexpr uint32_t AIU_PREFETCH_DEPTH = NUM_AIU_LOAD_BUFS - 1;
    static_assert(NUM_AIU_LOAD_BUFS >= 2);
    static constexpr uint32_t NUM_LOAD_BUFS = std::is_same_v<ValueT, float> ? 2 : NUM_AIU_LOAD_BUFS;
    using LoadValueT = std::conditional_t<std::is_same_v<ValueT, float>, uint32_t, ValueT>;
    using LoadBarrierT = std::conditional_t<std::is_same_v<ValueT, float>, pipeline_bar_t, transac_bar_t>;
    static constexpr uint32_t NUM_LOAD_ARRIVALS = NUM_ISSUE_WARPS * (std::is_same_v<ValueT, float> ? 32 : 1);

    static constexpr uint32_t RECONSTRUCT_THRESHOLD =
        sizeof(ValueT) == 2 && NUM_THREADS == 256 && MAX_TOPK <= 1024 ? 1024 : Config::reconstruct_threshold;
    static_assert(RECONSTRUCT_THRESHOLD >= MAX_TOPK);

    static constexpr uint32_t PERM_ADD_BASE = 0x22262226u;
    static constexpr uint32_t PERM_MUL_PRIME = 0xB559EB75u;

    static constexpr uint32_t NUM_SEGS_IN_INIT_WINDOW = NUM_ELEMS_IN_INIT_WINDOW / NUM_ELEMS_PER_SEG;
    static constexpr uint32_t NUM_PERM_SEGS_IN_INIT_WINDOW =
        (NUM_ELEMS_IN_INIT_WINDOW - NUM_TAIL_ELEMS) / NUM_ELEMS_PER_SEG;
    static_assert(NUM_PERM_SEGS_IN_INIT_WINDOW % NUM_TAIL_SEGS == 0);
    static_assert(NUM_PERM_SEGS_IN_INIT_WINDOW > 0);
    static constexpr uint32_t NUM_UINT32_IN_INIT_WINDOW_PER_THREAD = NUM_ELEMS_IN_INIT_WINDOW * sizeof(ValueT) / sizeof(uint32_t) / NUM_THREADS;
    static constexpr uint32_t NUM_128b_INIT_PER_THREAD = NUM_UINT32_IN_INIT_WINDOW_PER_THREAD / NUM_UINT32_PER_128b;
    static_assert(NUM_ELEMS_IN_INIT_WINDOW % (sizeof(uint32_t) / sizeof(ValueT) * NUM_THREADS) == 0);
    static_assert(NUM_UINT32_IN_INIT_WINDOW_PER_THREAD % (16 * sizeof(ValueT) / sizeof(uint32_t)) == 0);
    static_assert(2 * NUM_UINT32_IN_INIT_WINDOW_PER_THREAD <= 256);

    static constexpr uint32_t NUM_EXTRA_SLOTS = RECONSTRUCT_THRESHOLD + NUM_ELEMS_PER_ROUND;

    static constexpr uint32_t NUM_RECONSTRUCT_RADIX_BITS = 8;
    static constexpr uint32_t NUM_RECONSTRUCT_BUCKETS = 1u << NUM_RECONSTRUCT_RADIX_BITS;
    // Reserve a sink bucket and keep each histogram row 16B-aligned.
    static constexpr uint32_t NUM_RECONSTRUCT_BUCKET_SLOTS = NUM_RECONSTRUCT_BUCKETS + 4;
    static_assert(sizeof(uint32_t) * NUM_RECONSTRUCT_BUCKET_SLOTS % 16 == 0);
    static_assert(MAX_TOPK + NUM_EXTRA_SLOTS <= 0xFFFF);
    static_assert(NUM_EXTRA_SLOTS % 2 == 0);

    static constexpr uint32_t NUM_RECONSTRUCT_UNITS_MAX = (MAX_TOPK + NUM_EXTRA_SLOTS) / 2;

    using EpilogueT = EpilogueRunner<Config>;

    static_assert(NUM_EXTRA_SLOTS * sizeof(uint64_t) >= NUM_ELEMS_IN_INIT_WINDOW * sizeof(ValueT),
                "the init window must fit in the extra pairs region");
    static_assert(2 * MAX_TOPK * sizeof(uint64_t) % 1024 == 0);

    static constexpr uint32_t SWIZZLE_SHIFT = 3;
    static constexpr uint32_t SWIZZLE_MASK = 7 * (16 / sizeof(ValueT));

    static constexpr uint32_t NUM_BYTES_PER_AIU_ROW = 128;  // Bound the AIU box width for padding and swizzling.
    static_assert(NUM_BYTES_PER_AIU_ROW <= INPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    static constexpr uint32_t NUM_ELEMS_PER_AIU_ROW = NUM_BYTES_PER_AIU_ROW / sizeof(ValueT);
    static_assert(NUM_ELEMS_PER_SEG % NUM_ELEMS_PER_AIU_ROW == 0);
    static constexpr uint32_t NUM_AIU_ROWS_PER_SEG = NUM_ELEMS_PER_SEG / NUM_ELEMS_PER_AIU_ROW;
    static_assert(SWIZZLE_MASK == ((1u << SWIZZLE_SHIFT) - 1) * NUM_ELEMS_PER_128b);
    static_assert(NUM_ELEMS_PER_AIU_ROW == (1u << SWIZZLE_SHIFT) * NUM_ELEMS_PER_128b);
    static_assert(NUM_AIU_ROWS_PER_SEG % (1u << SWIZZLE_SHIFT) == 0);

    static_assert(NUM_SEGS_PER_ROUND == NUM_WARPS);
    static_assert(NUM_SEGS_PER_ROUND >= NUM_TAIL_SEGS);
    static_assert(NUM_ELEMS_PER_SEG % (Config::elements_per_round/NUM_WARPS) == 0);

    struct TensorMap {
        const void *input;
        uint64_t stride_input_batch_bytes;
        uint32_t num_rows;
        uint32_t batch_size;
    };

    struct AiuParams {
        TensorMap tensor_map;
    };

    static TensorMap make_topk_tensor_map(const TopkSelectArgs &args) {
        return {args.input, args.stride_input_batch * sizeof(ValueT),
                ku::ceil_div(args.vocab_size, NUM_ELEMS_PER_AIU_ROW), args.batch_size};
    }

    struct SharedMemoryPlanBase {
        __align__(1024) uint64_t surviving_topk_pairs[2][MAX_TOPK];
        // The epilogue starts after every issued load and scan reader has completed.
        union {
            struct {
                __align__(1024) uint64_t incoming_topk_pairs[NUM_EXTRA_SLOTS];
                __align__(1024) LoadValueT aiu_load_buf[NUM_LOAD_BUFS][NUM_ELEMS_PER_ROUND];
            };
            __align__(1024) uint32_t window_delta_storage[MAX_VOCAB_SIZE / NUM_ELEMS_PER_SEG];
        };
        __align__(8) LoadBarrierT aiu_load_full_bar[NUM_LOAD_BUFS];
        __align__(8) LoadBarrierT init_full_bar[NUM_INIT_ROUNDS_MAX];
        uint32_t warp_cnt[NUM_WARPS];
        uint32_t reconstruct_pivot_bucket;
        uint32_t reconstruct_num_should_select;
        __align__(16) uint32_t reconstruct_bucket_counter[2][NUM_RECONSTRUCT_BUCKET_SLOTS];
        uint32_t whole_bucket;
    };

    static __device__ __forceinline__
    uint32_t get_permuted_seg_idx(uint32_t linear_id, uint32_t perm_len, uint32_t perm_mul) {
        return ((linear_id % perm_len) * perm_mul + PERM_ADD_BASE) % perm_len;
    }

    static __device__ __forceinline__
    void advance_perm_state(uint32_t &state, uint32_t stride, uint32_t perm_len) {
        state += stride;
        if (state >= perm_len) state -= perm_len;
    }

    static __device__ __forceinline__
    uint32_t sw_msk(uint32_t e) {
        if constexpr (!topk_arch::DeviceArchTraits::kUseAiuTileSwizzle) return 0;
        return (e >> SWIZZLE_SHIFT) & SWIZZLE_MASK;
    }
    static __device__ __forceinline__
    uint32_t sw_elem(uint32_t e) {
        return e ^ sw_msk(e);
    }
    static __device__ __forceinline__
    uint32_t sw_b128(uint32_t u) {
        if constexpr (!topk_arch::DeviceArchTraits::kUseAiuTileSwizzle) return u;
        return u ^ ((u >> 3) & (7));
    }

    struct EqGtPrefix { uint32_t start_pos_in_collector; uint32_t eq_quota; };
    // All threads participate; each count must fit in 16 bits.
    static __device__ __forceinline__
    EqGtPrefix compute_equal_quota_and_prefix(uint32_t cnt_gt, uint32_t cnt_eq, uint32_t topk, uint32_t warp_idx, uint32_t lane_idx, uint32_t *warp_cnt) {
        static_assert(NUM_WARPS <= 32);
        uint32_t cnt_packed = (cnt_gt << 16) | cnt_eq;
        uint32_t warp_total_packed = __reduce_add_sync(0xFFFFFFFF, cnt_packed);
        if (lane_idx == 0) {
            warp_cnt[warp_idx] = warp_total_packed;
        }
        __syncthreads();

        uint32_t off_lane_packed = warp_level_exclusive_prefix_sum(cnt_packed);
        uint32_t stored_warp_packed = lane_idx < NUM_WARPS ? warp_cnt[lane_idx] : 0u;
        uint32_t off_warp_packed = __reduce_add_sync(0xFFFFFFFF, lane_idx < warp_idx ? stored_warp_packed : 0u);
        uint32_t total_packed = __reduce_add_sync(0xFFFFFFFF, stored_warp_packed);
        uint32_t num_total_ge = total_packed >> 16;
        uint32_t num_total_eq_quota = topk - num_total_ge;
        uint32_t off_packed = off_warp_packed + off_lane_packed;
        uint32_t num_gt_before = off_packed >> 16;
        uint32_t num_eq_before = off_packed & 0xFFFFu;
        uint32_t eq_quota = num_total_eq_quota > num_eq_before ? num_total_eq_quota - num_eq_before : 0u;
        uint32_t num_elems_should_select_before = num_gt_before + min(num_eq_before, num_total_eq_quota);
        return {num_elems_should_select_before, eq_quota};
    }

    template<uint32_t NUM_128b>
    static __device__ __forceinline__
    void load_swizzled_slice(
        ValueT dst[NUM_128b * NUM_ELEMS_PER_128b],
        const ValueT *smem_buf,
        uint32_t smem_slice_elem_offset,
        uint32_t unit_swizzle_mask,
        uint32_t first_128b_unit_in_slice = 0
    ) {
        _Pragma("unroll")
        for (uint32_t u = 0; u < NUM_128b; ++u) {
            ld_shared<NUM_ELEMS_PER_128b>(
                dst + u * NUM_ELEMS_PER_128b,
                smem_buf + smem_slice_elem_offset +
                    (((first_128b_unit_in_slice + u) * NUM_ELEMS_PER_128b) ^ unit_swizzle_mask));
        }
    }

    // The whole warp participates in the pivot search.
    template<bool CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET, typename SharedMemory>
    static __device__ __forceinline__
    bool find_pivot_in_histogram(SharedMemory &smem, const uint32_t *bucket_counter, uint32_t topk, uint32_t lane_idx) {
        bool should_select_whole_bucket = false;
        static_assert(NUM_RECONSTRUCT_BUCKETS == 32 * 8);
        uint32_t counts[8];
        const uint32_t *bucket_ptr = bucket_counter + lane_idx * 8;
        ld_shared<4>(counts, bucket_ptr);
        ld_shared<4>(counts + 4, bucket_ptr + 4);

        uint32_t local_sum = 0;
        _Pragma("unroll")
        for (uint32_t j = 0; j < 8; ++j)
            local_sum += counts[j];

        uint32_t suffix_count[9];
        suffix_count[8] = warp_level_exclusive_suffix_sum(local_sum);
        _Pragma("unroll")
        for (int32_t j = 7; j >= 0; --j)
            suffix_count[j] = suffix_count[j + 1] + counts[j];

        if (suffix_count[8] < topk && topk <= suffix_count[0]) {
            uint32_t j = 0;
            _Pragma("unroll")
            for (uint32_t k = 1; k < 8; ++k)
                j += (uint32_t)(suffix_count[k] >= topk);

            uint32_t b0 = (j & 1) ? suffix_count[2] : suffix_count[1], b1 = (j & 1) ? suffix_count[4] : suffix_count[3];
            uint32_t b2 = (j & 1) ? suffix_count[6] : suffix_count[5], b3 = (j & 1) ? suffix_count[8] : suffix_count[7];
            b0 = (j & 2) ? b1 : b0;  b2 = (j & 2) ? b3 : b2;
            uint32_t suffix_count_j_plus_1 = (j & 4) ? b2 : b0;
            smem.reconstruct_pivot_bucket = lane_idx * 8 + j;
            smem.reconstruct_num_should_select = topk - suffix_count_j_plus_1;

            if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET) {
                // topk == suffix_count[j] means the whole pivot bucket is selected
                uint32_t d0 = (j & 1) ? suffix_count[1] : suffix_count[0], d1 = (j & 1) ? suffix_count[3] : suffix_count[2];
                uint32_t d2 = (j & 1) ? suffix_count[5] : suffix_count[4], d3 = (j & 1) ? suffix_count[7] : suffix_count[6];
                d0 = (j & 2) ? d1 : d0;  d2 = (j & 2) ? d3 : d2;
                uint32_t suffix_count_j = (j & 4) ? d2 : d0;
                should_select_whole_bucket = (topk == suffix_count_j);
            }
        }

        if constexpr (CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET) {
            return __reduce_or_sync(0xFFFFFFFFu, should_select_whole_bucket);
        }
        return false;
    }

    // All threads participate.
    template<typename SharedMemory>
    static __device__ __forceinline__
    void clear_reconstruct_histograms(SharedMemory &smem, uint32_t thread_idx) {
        static_assert((2 * NUM_RECONSTRUCT_BUCKET_SLOTS) % 4 == 0);
        __int128_t zero = (__int128_t)0ull;
        for (uint32_t i = thread_idx; i < (2 * NUM_RECONSTRUCT_BUCKET_SLOTS) / 4; i += NUM_THREADS) {
            reinterpret_cast<__int128_t*>(smem.reconstruct_bucket_counter)[i] = zero;
        }
    }

    static __device__ __forceinline__
    void init_shared_memory(SharedMemoryPlanBase &smem, uint32_t warp_idx, uint64_t placeholder = PLACEHOLDER_PAIR) {
        static_assert((2 * MAX_TOPK) % NUM_THREADS == 0);
        _Pragma("unroll")
        for (uint32_t i = 0; i < MAX_TOPK / NUM_THREADS; ++i) {
            smem.surviving_topk_pairs[0][i * NUM_THREADS + threadIdx.x] = placeholder;
            smem.surviving_topk_pairs[1][i * NUM_THREADS + threadIdx.x] = placeholder;
        }

        clear_reconstruct_histograms(smem, threadIdx.x);

        if (warp_idx == 0 && ku::elect_one()) {
            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_LOAD_BUFS; ++i) {
                smem.aiu_load_full_bar[i].init(NUM_LOAD_ARRIVALS);
            }
            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_INIT_ROUNDS_MAX; ++i) {
                smem.init_full_bar[i].init(NUM_LOAD_ARRIVALS);
            }
        }
        __syncthreads();
    }

    template<bool IS_INIT, bool HAVE_TAIL>
    static __device__ __forceinline__
    void issue_aiu_loads_for_round(SharedMemoryPlanBase &smem, const TensorMap &tensor_map,
                        uint32_t batch_idx, uint32_t end_vocab_idx,
                        uint32_t num_perm_segs, uint32_t round_idx,
                        uint32_t &next_aiu_permuted_segment, uint32_t aiu_permuted_segment_stride,
                        uint32_t warp_idx
    ) {
        uint32_t perm_len = max(num_perm_segs, 1u);
        uint32_t num_perm_elems = num_perm_segs * NUM_ELEMS_PER_SEG;

        static_assert(IS_INIT || !HAVE_TAIL);
        if (warp_idx >= NUM_ISSUE_WARPS) return;

        ValueT *dst_base;
        transac_bar_t *bar_ptr;
        if constexpr (IS_INIT) {
            // The initial loads reuse the incoming-pair buffer.
            dst_base = (ValueT*)smem.incoming_topk_pairs + round_idx * NUM_ELEMS_PER_ROUND;
            bar_ptr = &smem.init_full_bar[round_idx];
        } else {
            dst_base = smem.aiu_load_buf[round_idx % NUM_AIU_LOAD_BUFS];
            bar_ptr = &smem.aiu_load_full_bar[round_idx % NUM_AIU_LOAD_BUFS];
        }
        transac_bar_t &bar = *bar_ptr;
        auto copy_one_seg = [&](uint32_t dst_seg_idx, uint32_t global_seg_idx) {
            static_assert(sizeof(ValueT) == 2);
            uint32_t dst = ku::shared_address(dst_base + dst_seg_idx * NUM_ELEMS_PER_SEG);
            if constexpr (!topk_arch::DeviceArchTraits::kUseAiuTileSwizzle) {
                const auto* row = static_cast<const char*>(tensor_map.input) + uint64_t(batch_idx) * tensor_map.stride_input_batch_bytes;
                // On Zhenwu 810E, linear addressing is faster in BF16 TopK benchmarks despite more TSM bank conflicts for now.
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.padz.linear.b16 "
                    "[%0], [%1], {%2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11};\n"
                    :: "r"(dst), "l"(row), "r"(1), "r"(1), "r"(end_vocab_idx),
                       "r"(0), "r"(0), "r"(global_seg_idx * NUM_ELEMS_PER_SEG),
                       "r"(1), "r"(1), "r"(NUM_ELEMS_PER_SEG), "r"(1)
                    : "memory");
            } else {
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16 "
                    "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                    :: "r"(dst), "l"(tensor_map.input),
                       "r"(NUM_ELEMS_PER_AIU_ROW), "r"(tensor_map.num_rows), "r"(tensor_map.batch_size),
                       "r"(NUM_ELEMS_PER_AIU_ROW), "r"(NUM_AIU_ROWS_PER_SEG), "r"(1),
                       "l"((uint64_t)NUM_BYTES_PER_AIU_ROW), "l"(tensor_map.stride_input_batch_bytes),
                       "r"(0), "r"(global_seg_idx * NUM_AIU_ROWS_PER_SEG), "r"(batch_idx), "r"(0)
                    : "memory");
            }
        };

        if (IS_INIT && num_perm_segs == 0) {
            uint32_t num_global_segs = ku::ceil_div(end_vocab_idx, (uint32_t)NUM_ELEMS_PER_SEG);
            uint32_t num_segs_issued = 0;
            _Pragma("unroll")
            for (uint32_t k = 0; k < NUM_SEGS_PER_ISSUE_WARP; k++) {
                uint32_t local_seg_idx = warp_idx + k * NUM_ISSUE_WARPS;
                uint32_t global_seg_idx = round_idx * NUM_SEGS_PER_ROUND + local_seg_idx;
                if (global_seg_idx < num_global_segs) {
                    copy_one_seg(local_seg_idx, global_seg_idx);
                    num_segs_issued += 1;
                }
            }
        } else {
            static_assert(NUM_TAIL_SEGS % NUM_ISSUE_WARPS == 0);
            constexpr uint32_t NUM_TAIL_SEGS_PER_ISSUE_WARP = HAVE_TAIL ? NUM_TAIL_SEGS / NUM_ISSUE_WARPS : 0;
            if constexpr (HAVE_TAIL) {
                uint32_t num_tail_aiu_segs = ku::ceil_div(end_vocab_idx - num_perm_elems, (uint32_t)NUM_ELEMS_PER_SEG);
                uint32_t num_real_tail_segs_issued = 0;
                _Pragma("unroll")
                for (uint32_t i = 0; i < NUM_TAIL_SEGS_PER_ISSUE_WARP; i++) {
                    uint32_t cur_seg_idx = warp_idx + i * NUM_ISSUE_WARPS;
                    if (cur_seg_idx < num_tail_aiu_segs) {
                        copy_one_seg(cur_seg_idx, (num_perm_segs + cur_seg_idx));
                        num_real_tail_segs_issued += 1;
                    }
                }
            } else {
            }
            _Pragma("unroll")
            for (uint32_t i = NUM_TAIL_SEGS_PER_ISSUE_WARP; i < NUM_SEGS_PER_ISSUE_WARP; i++) {
                uint32_t cur_global_seg_idx = next_aiu_permuted_segment;
                uint32_t local_seg_idx = warp_idx + i * NUM_ISSUE_WARPS;
                copy_one_seg(local_seg_idx, cur_global_seg_idx);
                advance_perm_state(next_aiu_permuted_segment, aiu_permuted_segment_stride, perm_len);
            }
        }
        bar.arrive();
    }

    // AIU skips padded tail segments; initialize them to -INF.
    static __device__ __forceinline__ void fill_padded_tail_segments(ValueT *init_buf, uint32_t num_tail_elems) {
        uint32_t tail_covered_by_aiu = ku::ceil(num_tail_elems, (uint32_t)NUM_ELEMS_PER_SEG);
        constexpr __int128_t FILLER_128b = ((__int128_t)PLACEHOLDER_B64 << 64) | PLACEHOLDER_B64;
        for (uint32_t i = tail_covered_by_aiu + threadIdx.x * NUM_ELEMS_PER_128b; i < NUM_TAIL_ELEMS; i += NUM_THREADS * NUM_ELEMS_PER_128b) {
            ku::st_shared(init_buf + i, FILLER_128b);
        }
    }

    template<bool SORT_BY_INDEX>
    static __device__ __forceinline__
    void stage_output_and_epilogue(SharedMemoryPlanBase &smem,
                                   const TopkSelectArgs &args, uint32_t batch_idx, uint32_t end_vocab_idx,
                                   uint32_t survivor_buf_idx, uint32_t warp_idx, uint32_t lane_idx) {
        static_assert(MAX_TOPK <= NUM_ELEMS_IN_INIT_WINDOW);
        using ValueBitsT = typename EpilogueT::UIntValueT;
        uint32_t count = min(end_vocab_idx, args.topk);
        uint32_t staging_buf_idx = survivor_buf_idx ^ 1;
        bool is_already_sorted_in_index = end_vocab_idx <= NUM_ELEMS_IN_INIT_WINDOW;
        uint32_t* window_scatter_delta = smem.window_delta_storage;
        ValueT* smem_value_buf = (ValueT*)smem.surviving_topk_pairs[staging_buf_idx];
        ValueBitsT* raw_values = reinterpret_cast<ValueBitsT*>(smem_value_buf);
        uint32_t* smem_index_buf = (uint32_t*)(smem.surviving_topk_pairs[staging_buf_idx] + MAX_TOPK * (uint32_t)sizeof(ValueT) / 8);

        // Candidates are sorted within each window; reorder whole window groups.
        if constexpr (SORT_BY_INDEX) if (!is_already_sorted_in_index) {
            uint32_t num_windows = ku::ceil_div(end_vocab_idx, (uint32_t)NUM_ELEMS_PER_SEG);
            auto get_window_id = [&](uint32_t offset) -> uint32_t {
                return (uint32_t)smem.surviving_topk_pairs[survivor_buf_idx][offset] / NUM_ELEMS_PER_SEG;
            };

            for (uint32_t i = threadIdx.x; i < num_windows; i += NUM_THREADS) {
                window_scatter_delta[i] = 0;
            }
            __syncthreads();

            for (uint32_t i = threadIdx.x; i < count; i += NUM_THREADS) {
                atomicAdd_block(window_scatter_delta + get_window_id(i), 1u);
            }
            __syncthreads();

            uint32_t windows_per_thread = ku::ceil_div(num_windows, (uint32_t)NUM_THREADS);
            uint32_t w_lo = min(threadIdx.x * windows_per_thread, num_windows);
            uint32_t w_hi = min(w_lo + windows_per_thread, num_windows);
            uint32_t my_cnt = 0;
            for (uint32_t i = w_lo; i < w_hi; ++i) {
                my_cnt += window_scatter_delta[i];
            }
            uint32_t warp_total = __reduce_add_sync(0xFFFFFFFF, my_cnt);
            if (lane_idx == 0) {
                smem.warp_cnt[warp_idx] = warp_total;
            }
            __syncthreads();
            static_assert(NUM_WARPS <= 32);
            uint32_t cur_prefix_sum = __reduce_add_sync(0xFFFFFFFF, lane_idx < warp_idx ? smem.warp_cnt[lane_idx] : 0u) + warp_level_exclusive_prefix_sum(my_cnt);
            for (uint32_t i = w_lo; i < w_hi; ++i) {
                uint32_t cnt = window_scatter_delta[i];
                window_scatter_delta[i] = cur_prefix_sum;
                cur_prefix_sum += cnt;
            }
            __syncthreads();

            // Convert window offsets to scatter deltas.
            for (uint32_t i = threadIdx.x+1; i < count; i += NUM_THREADS) {
                uint32_t idx = (uint32_t)smem.surviving_topk_pairs[survivor_buf_idx][i];
                uint32_t window_idx = idx / NUM_ELEMS_PER_SEG;
                uint32_t prev_elem_window_id = get_window_id(i - 1u);
                if (window_idx != prev_elem_window_id) {
                    window_scatter_delta[window_idx] -= i;
                }
            }
            __syncthreads();
        }

        _Pragma("unroll")
        for (uint32_t i = threadIdx.x; i < MAX_TOPK; i += NUM_THREADS) {
            uint64_t pair = smem.surviving_topk_pairs[survivor_buf_idx][i];
            uint32_t idx = (uint32_t)pair;
            uint32_t dst_pos = i;
            if constexpr (SORT_BY_INDEX) {
                if (!is_already_sorted_in_index && i < count) {
                    dst_pos = (i + window_scatter_delta[idx / NUM_ELEMS_PER_SEG]) & (MAX_TOPK - 1);
                }
            }
            raw_values[dst_pos] = static_cast<ValueBitsT>(pair >> 32);
            smem_index_buf[dst_pos] = idx;
        }
        __syncthreads();

        using SortStorage = typename EpilogueT::BlockRadixSortTempStorageT;
        static_assert(sizeof(SortStorage) <= NUM_EXTRA_SLOTS * sizeof(uint64_t));
        auto& sort_temp_storage = *reinterpret_cast<SortStorage*>(smem.incoming_topk_pairs);
        EpilogueT::write_staged_outputs(
            args, batch_idx, end_vocab_idx, count, smem_index_buf, raw_values, sort_temp_storage);
    }

    template<typename Map = std::nullptr_t>
    static __device__ __forceinline__
    void take_action_when_have_nan(const TopkSelectArgs &args, uint32_t batch_idx, Map map = nullptr) {
        if (args.abort_when_nan_found) {
            if constexpr (std::is_same_v<ValueT, float>) {
                if (threadIdx.x == 0) assert(false && "DeepSelect PPU: NaN found");
                return;
            }
            if (threadIdx.x == 0) {
                printf("[topk_select] NaN detected. Calling `ppu.trap;` which will result in \"unspecified launch failure\"\n");
            }
            __syncthreads();
            ku::trap();
        } else {
            auto *out = static_cast<OutIdxT*>(args.output_index) + batch_idx * args.stride_output_index_batch;
            if constexpr (std::is_same_v<Map, std::nullptr_t>) {
                if (threadIdx.x == 0) out[0] = 0x3F3F3F3F;
            } else {
                const OutIdxT slot = map(0);
                for (uint32_t i = threadIdx.x; i < args.topk; i += blockDim.x) out[i] = slot;
            }
        }
    }
};

template<typename Config>
class TopkSelectKernelBF16Base : public TopkSelectKernelBase<Config> {
    using Base = TopkSelectKernelBase<Config>;
public:
    using ValueT = typename Base::ValueT;
    using AiuParams = typename Base::AiuParams;
    using SharedMemoryPlanBase = typename Base::SharedMemoryPlanBase;
    using EpilogueT = typename Base::EpilogueT;
    using Base::NUM_THREADS;
    using Base::NUM_WARPS;
    using Base::MAX_TOPK;
    using Base::NUM_ELEMS_PER_128b;
    using Base::NUM_UINT32_PER_128b;
    using Base::NUM_ELEMS_PER_ROUND;
    using Base::NUM_ELEMS_PER_THREAD_PER_ROUND;
    using Base::ELEMS_PER_THREAD_PER_ROUND_MASK;
    using Base::NUM_128b_PER_THREAD_PER_ROUND;
    using Base::NUM_ELEMS_PER_SEG;
    using Base::NUM_ELEMS_IN_INIT_WINDOW;
    using Base::NUM_SEGS_IN_INIT_WINDOW;
    using Base::NUM_INIT_ROUNDS_MAX;
    using Base::NUM_UINT32_IN_INIT_WINDOW_PER_THREAD;
    using Base::NUM_128b_INIT_PER_THREAD;
    using Base::NUM_SEGS_PER_ROUND;
    using Base::NUM_ISSUE_WARPS;
    using Base::NUM_AIU_LOAD_BUFS;
    using Base::AIU_PREFETCH_DEPTH;
    using Base::RECONSTRUCT_THRESHOLD;
    using Base::PERM_MUL_PRIME;
    using Base::PLACEHOLDER_PAIR;
    using Base::NUM_RECONSTRUCT_BUCKETS;
    using Base::NUM_RECONSTRUCT_UNITS_MAX;

    static_assert(std::is_same_v<ValueT, ppu_bfloat16>);
    static_assert(!Config::sorted_value);
    static constexpr uint32_t NUM_UINT32_RECONSTRUCT_PER_THREAD =
        ((NUM_RECONSTRUCT_UNITS_MAX + NUM_THREADS - 1) / NUM_THREADS) | 1u;
    static_assert(2 * NUM_UINT32_RECONSTRUCT_PER_THREAD <= 256);
    static constexpr uint16_t PLACEHOLDER = 0xff80; // -INF
    static constexpr uint32_t NEG_INF_X2_BITS = 0xFF80FF80u;

    // Packed histogram and census lengths must be multiples of their unroll alignment.
    template<uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
    static __device__ __forceinline__
    void histogram_radix_msb(uint32_t *bucket_counter, const ppu_bfloat162 (&packed_values)[N], uint32_t num_packed_values) {
        _Pragma("unroll")
        for (uint32_t i = 0; i < N; i++) {
            if (i % NUM_PACKED_VALUES_ALIGNMENT == 0 && i == num_packed_values) break;
            uint32_t raw = bf16x2_to_u32(packed_values[i]);
            uint32_t distorted = distort_x2(raw);
            uint32_t bucket0 = (distorted >> 8) & 0xffu;
            uint32_t bucket1 = distorted >> 24;
            uint32_t active = __activemask();
            uint32_t peers0 = __match_any_sync(active, bucket0);
            uint32_t peers1 = __match_any_sync(active, bucket1);
            if (threadIdx.x % 32 == __ffs(peers0) - 1u)
                atomicAdd(bucket_counter + bucket0, __popc(peers0));
            if (threadIdx.x % 32 == __ffs(peers1) - 1u)
                atomicAdd(bucket_counter + bucket1, __popc(peers1));
        }
    }

    template<uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
    static __device__ __forceinline__
    void histogram_radix_lsb_for_pivot_msb(uint32_t *bucket_counter, uint32_t pivot_hi8, const ppu_bfloat162 (&packed_values)[N], uint32_t num_packed_values) {
        bool bucket_negative = pivot_hi8 < 0x80;
        uint32_t orig_pivot_hi8 = bucket_negative ? 0xFF - pivot_hi8 : pivot_hi8 - 0x80;
        uint32_t low_byte_xor = bucket_negative ? 0xFFFFFFFFu : 0u;
        _Pragma("unroll")
        for (uint32_t i = 0; i < N; i++) {
            if (i % NUM_PACKED_VALUES_ALIGNMENT == 0 && i == num_packed_values) break;
            uint32_t raw = bf16x2_to_u32(packed_values[i]);
            if (((raw >> 8) & 0xffu) == orig_pivot_hi8)
                atomicAdd(bucket_counter + ((raw ^ low_byte_xor) & 0xffu), 1u);
            if ((raw >> 24) == orig_pivot_hi8)
                atomicAdd(bucket_counter + (((raw >> 16) ^ low_byte_xor) & 0xffu), 1u);
        }
    }

    struct CensusCounts { uint32_t cnt_gt; uint32_t cnt_eq; uint32_t cnt_nan; };
    template<uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
    static __device__ __forceinline__
    CensusCounts get_census_counts(const ppu_bfloat162 (&values)[N], uint32_t num_packed_values, uint32_t pivot_value_x2_bits) {
        static_assert(2 * N <= 256);    // Since we're going to use bf16 for accumulation
        ppu_bfloat162 gt_accum = {0.0f, 0.0f};
        ppu_bfloat162 eq_accum = {0.0f, 0.0f};
        ppu_bfloat162 nan_accum = {0.0f, 0.0f};
        _Pragma("unroll")
        for (uint32_t i = 0; i < N; i++) {
            if (i % NUM_PACKED_VALUES_ALIGNMENT == 0 && i == num_packed_values) break;
            uint32_t raw = bf16x2_to_u32(values[i]);
            asm volatile (
                "{\n"
                ".reg .b32 gt_result, eq_result;\n"
                "ppu.set.gt.bf16x2.bf16x2 gt_result, %3, %4;\n"
                "ppu.add.rn.bf16x2 %0, gt_result, %0;\n"
                "ppu.set.eq.bf16x2.bf16x2 eq_result, %3, %4;\n"
                "ppu.add.rn.bf16x2 %1, eq_result, %1;\n"
                "ppu.min.NaN.bf16x2 %2, %2, %3;\n"
                "}\n"
                : "+r"(*(uint32_t*)&gt_accum), "+r"(*(uint32_t*)&eq_accum), "+r"(*(uint32_t*)&nan_accum)
                : "r"(raw), "r"(pivot_value_x2_bits)
            );
        }
        uint32_t cnt_gt = (uint32_t)(float)(gt_accum.x + gt_accum.y);
        uint32_t cnt_eq = (uint32_t)(float)(eq_accum.x + eq_accum.y);
        uint32_t nan_flag;
        asm ("ppu.set.nan.bf16x2.bf16x2 %0, %1, %1;" : "=r"(nan_flag) : "r"(*(uint32_t*)&nan_accum));
        uint32_t cnt_nan = nan_flag != 0 ? 1u : 0u;
        return {cnt_gt, cnt_eq, cnt_nan};
    }

    static __device__ __forceinline__
    void copy_selected_pairs_to_survivor(
        uint32_t &dst_ptr,
        uint32_t &eq_quota,
        ppu_bfloat162 packed_values,
        uint32_t pivot_value_x2_bits,
        uint32_t src_ptr
    ) {
        uint32_t values_raw = bf16x2_to_u32(packed_values);
        asm volatile (
            "{\n"
            ".reg .pred g0, g1, e0, e1, t0, t1, s0, s1;\n"
            ".reg .b32 pair0_lo, pair0_hi, pair1_lo, pair1_hi;\n"
            "ppu.ld.shared.v4.b32 {pair0_lo, pair0_hi, pair1_lo, pair1_hi}, [%4];\n"
            "ppu.setp.gt.bf16x2 g0|g1, %2, %3;\n"
            "ppu.setp.eq.bf16x2 e0|e1, %2, %3;\n"
            "ppu.setp.ne.and.u32 t0, %1, 0, e0;\n"
            "@t0 ppu.sub.u32 %1, %1, 1;\n"
            "ppu.or.pred s0, g0, t0;\n"
            "@s0 ppu.st.shared.v2.b32 [%0], {pair0_lo, pair0_hi};\n"
            "@s0 ppu.add.f32 %0, %0, 0f00000008;\n"
            // Recheck the quota after consuming a low-half tie.
            "ppu.setp.ne.and.u32 t1, %1, 0, e1;\n"
            "@t1 ppu.sub.u32 %1, %1, 1;\n"
            "ppu.or.pred s1, g1, t1;\n"
            "@s1 ppu.st.shared.v2.b32 [%0], {pair1_lo, pair1_hi};\n"
            "@s1 ppu.add.f32 %0, %0, 0f00000008;\n"
            "}\n"
            : "+r"(dst_ptr), "+r"(eq_quota)
            : "r"(values_raw), "r"(pivot_value_x2_bits), "r"(src_ptr)
            : "memory"
        );
    }

    static __device__ __forceinline__
    void append_selected_pairs_from_registers(
        uint32_t &dst_ptr,
        uint32_t &eq_quota,
        ppu_bfloat162 packed_values,
        uint32_t pivot_value_x2_bits,
        uint32_t index0,
        uint32_t index1
    ) {
        uint32_t values_raw = bf16x2_to_u32(packed_values);
        uint32_t val_word1 = values_raw >> 16;
        asm volatile (
            "{\n"
            ".reg .pred g0, g1, e0, e1, t0, t1, s0, s1;\n"
            "ppu.setp.gt.bf16x2 g0|g1, %2, %3;\n"
            "ppu.setp.eq.bf16x2 e0|e1, %2, %3;\n"
            "ppu.setp.ne.and.u32 t0, %1, 0, e0;\n"
            "@t0 ppu.sub.u32 %1, %1, 1;\n"
            "ppu.or.pred s0, g0, t0;\n"
            "@s0 ppu.st.shared.v2.u32 [%0], {%4, %2};\n"
            "@s0 ppu.add.f32 %0, %0, 0f00000008;\n"
            "ppu.setp.ne.and.u32 t1, %1, 0, e1;\n"
            "@t1 ppu.sub.u32 %1, %1, 1;\n"
            "ppu.or.pred s1, g1, t1;\n"
            "@s1 ppu.st.shared.v2.u32 [%0], {%5, %6};\n"
            "@s1 ppu.add.f32 %0, %0, 0f00000008;\n"
            "}\n"
            : "+r"(dst_ptr), "+r"(eq_quota)
            : "r"(values_raw), "r"(pivot_value_x2_bits),
            "r"(index0), "r"(index1), "r"(val_word1)
            : "memory"
        );
    }

    struct PivotAndQuota {
        uint32_t pivot_value_x2_bits;
        uint32_t start_pos_in_collector;
        uint32_t eq_quota;
        uint32_t cnt_nan;
    };
    // The MSB histogram must be visible; num_values must be aligned to NUM_PACKED_VALUES_ALIGNMENT.
    template<uint32_t N, uint32_t NUM_PACKED_VALUES_ALIGNMENT = 1>
    static __device__ __forceinline__
    PivotAndQuota compute_pivot_and_quota(uint32_t topk, const ppu_bfloat162 (&values)[N],
                                       uint32_t num_values, uint32_t warp_idx, uint32_t lane_idx, SharedMemoryPlanBase &smem) {
        if (warp_idx == 0) {
            Base::template find_pivot_in_histogram<false>(smem, smem.reconstruct_bucket_counter[0], topk, lane_idx);
        }
        __syncthreads();
        uint32_t pivot_hi8 = smem.reconstruct_pivot_bucket;
        uint32_t num_elem_should_select_in_pivot_bucket = smem.reconstruct_num_should_select;

        histogram_radix_lsb_for_pivot_msb<N, NUM_PACKED_VALUES_ALIGNMENT>(smem.reconstruct_bucket_counter[1], pivot_hi8, values, num_values);
        __syncthreads();

        if (warp_idx == 0) {
            Base::template find_pivot_in_histogram<false>(smem, smem.reconstruct_bucket_counter[1], num_elem_should_select_in_pivot_bucket, lane_idx);
        }
        __syncthreads();
        uint32_t pivot_lo8 = smem.reconstruct_pivot_bucket;
        uint32_t pivot_distorted = (pivot_hi8 << 8) | pivot_lo8;
        uint16_t pivot_value = un_distort((uint16_t)pivot_distorted);
        uint32_t pivot_value_x2_bits = ((uint32_t)pivot_value << 16) | pivot_value;

        auto census = get_census_counts<N, NUM_PACKED_VALUES_ALIGNMENT>(values, num_values, pivot_value_x2_bits);

        static_assert(NUM_WARPS <= NUM_RECONSTRUCT_BUCKETS);
        auto eqgt = Base::compute_equal_quota_and_prefix(census.cnt_gt, census.cnt_eq, topk, warp_idx, lane_idx, smem.reconstruct_bucket_counter[0]);
        return {pivot_value_x2_bits, eqgt.start_pos_in_collector, eqgt.eq_quota, census.cnt_nan};
    }

    // Load the sequential tail and first permuted segments before scanning the remaining prefix.
    template<typename IsWarpActiveF>
    static __device__ __forceinline__
    void scan_segs(const AiuParams &aiu_params, SharedMemoryPlanBase &smem,
                       uint32_t batch_idx, uint32_t end_vocab_idx, uint32_t topk,
                       uint32_t warp_idx, uint32_t lane_idx,
                       uint32_t num_perm_segs,
                       uint32_t num_local_tail_elems_padded,
                       uint32_t num_local_tail_elems,
                       uint32_t &survivor_buf_idx,
                       bool &have_nan,
                       IsWarpActiveF &&is_warp_active_f) {
        uint32_t num_local_elems_padded = num_local_tail_elems_padded + num_perm_segs * NUM_ELEMS_PER_SEG;
        uint32_t num_local_rounds = ku::ceil_div(num_local_elems_padded, (uint32_t)NUM_ELEMS_PER_ROUND);
        uint32_t num_init_rounds = min(num_local_rounds, (uint32_t)NUM_INIT_ROUNDS_MAX);
        uint32_t num_local_tail_segs_padded = num_local_tail_elems_padded / NUM_ELEMS_PER_SEG;
        uint32_t num_main_rounds = num_local_rounds - num_init_rounds;

        uint32_t perm_len = max(num_perm_segs, 1u);
        uint32_t perm_mul = PERM_MUL_PRIME % perm_len;

        // Permutation state is valid only in the elected lane.
        uint32_t aiu_permuted_segment_stride = NUM_ISSUE_WARPS * perm_mul % perm_len;
        uint32_t linear_aiu_segment_start = warp_idx;
        uint32_t next_aiu_permuted_segment = Base::get_permuted_seg_idx(linear_aiu_segment_start, perm_len, perm_mul);

        auto issue_aiu_copy = [&]<bool IS_INIT, bool HAVE_TAIL>(uint32_t round_idx) {
            Base::template issue_aiu_loads_for_round<IS_INIT, HAVE_TAIL>(
                smem, aiu_params.tensor_map,
                batch_idx, end_vocab_idx,
                num_perm_segs, round_idx,
                next_aiu_permuted_segment, aiu_permuted_segment_stride,
                warp_idx
            );
        };
        auto issue_aiu_copy_for_main_rounds = [&](uint32_t round_idx) {
            issue_aiu_copy.template operator()<false, false>(round_idx);
        };

        uint32_t threshold_x2_bits = NEG_INF_X2_BITS;
        uint32_t num_incomers = 0;

        if (num_local_elems_padded != 0) {
            ValueT *init_buf = (ValueT*)smem.incoming_topk_pairs;
            if (ku::elect_one()) {
                if (num_local_tail_elems_padded != 0) {
                    issue_aiu_copy.template operator()<true, true>(0);
                } else {
                    issue_aiu_copy.template operator()<true, false>(0);
                }

                _Pragma("unroll")
                for (uint32_t i = 1; i < NUM_INIT_ROUNDS_MAX; i++) {
                    if (i < num_init_rounds) {
                        issue_aiu_copy.template operator()<true, false>(i);
                    }
                }

                _Pragma("unroll")
                for (uint32_t i = 0; i < AIU_PREFETCH_DEPTH; i++) {
                    if (i < num_main_rounds) {
                        issue_aiu_copy_for_main_rounds(i);
                    }
                }
            }

            if (num_perm_segs != 0 && num_local_tail_elems_padded != 0) {
                Base::fill_padded_tail_segments(init_buf, num_local_tail_elems);
                __syncthreads();
            }

            uint32_t num_elems_in_init_window_padded = num_local_tail_elems_padded + min(num_perm_segs, (uint32_t)NUM_SEGS_IN_INIT_WINDOW - num_local_tail_segs_padded) * NUM_ELEMS_PER_SEG;
            uint32_t num_128b_in_init_window_padded = num_elems_in_init_window_padded / NUM_ELEMS_PER_128b;
            uint32_t cnt_floor = num_128b_in_init_window_padded / NUM_THREADS;
            uint32_t cnt_rem = num_128b_in_init_window_padded % NUM_THREADS;
            uint32_t my_elem_start_idx = (threadIdx.x * cnt_floor + min(threadIdx.x, cnt_rem)) * NUM_ELEMS_PER_128b;
            uint32_t num_my_elems = NUM_ELEMS_PER_128b * cnt_floor + (threadIdx.x < cnt_rem ? NUM_ELEMS_PER_128b : 0u);
            uint32_t tail_padding_elems = num_local_tail_elems_padded - num_local_tail_elems;
            uint32_t num_real_init_elems = num_elems_in_init_window_padded - tail_padding_elems;

            _Pragma("unroll")
            for (uint32_t i = 0; i < NUM_INIT_ROUNDS_MAX; i++) {
                if (i == num_init_rounds) break;
                smem.init_full_bar[i].wait(0);

                if (num_local_tail_elems % NUM_ELEMS_PER_SEG != 0 && i == num_local_tail_elems / NUM_ELEMS_PER_ROUND) {
                    uint32_t box_end = ku::ceil_div(num_local_tail_elems, (uint32_t)NUM_ELEMS_PER_SEG) * NUM_ELEMS_PER_SEG;
                    for (uint32_t e = num_local_tail_elems + threadIdx.x; e < box_end; e += NUM_THREADS) {
                        init_buf[Base::sw_elem(e)] = __ushort_as_bfloat16(PLACEHOLDER);
                    }
                    __syncthreads();
                }
                ppu_bfloat162 my_values[4 * NUM_128b_PER_THREAD_PER_ROUND];
                uint32_t num_my_values = 0;
                _Pragma("unroll")
                for (uint32_t k = 0; k < NUM_128b_PER_THREAD_PER_ROUND; ++k) {
                    uint32_t pos = threadIdx.x + (i * NUM_128b_PER_THREAD_PER_ROUND + k) * NUM_THREADS;
                    if (pos < num_128b_in_init_window_padded) {
                        ld_shared<4>(my_values + k * 4, reinterpret_cast<const ppu_bfloat162*>(init_buf + Base::sw_b128(pos) * NUM_ELEMS_PER_128b));
                        num_my_values = 4 * (k + 1);
                    }
                }
                histogram_radix_msb<4 * NUM_128b_PER_THREAD_PER_ROUND, 4>(smem.reconstruct_bucket_counter[0], my_values, num_my_values);
            }

            ppu_bfloat162 init_values[NUM_UINT32_IN_INIT_WINDOW_PER_THREAD];
            _Pragma("unroll")
            for (uint32_t j = 0; j < NUM_128b_INIT_PER_THREAD; ++j) {
                if (j * NUM_ELEMS_PER_128b == num_my_elems) break;
                uint32_t u0 = my_elem_start_idx / NUM_ELEMS_PER_128b + j;
                ld_shared<4>(init_values + j * NUM_UINT32_PER_128b, reinterpret_cast<const ppu_bfloat162*>(init_buf + Base::sw_b128(u0) * NUM_ELEMS_PER_128b));
            }

            __syncthreads();    // publish the round-1 histogram

            static_assert(NUM_ELEMS_IN_INIT_WINDOW <= 0xFFFF);
            // Tail padding does not contribute to the pivot quota.
            uint32_t effective_topk = min(topk, num_real_init_elems);
            auto [pivot_value_x2_bits, start_pos_in_collector, eq_quota, cnt_nan] =
                compute_pivot_and_quota<NUM_UINT32_IN_INIT_WINDOW_PER_THREAD, 4>(effective_topk, init_values, num_my_elems / 2, warp_idx, lane_idx, smem);
            have_nan |= cnt_nan != 0;

            {
                uint32_t smem_base = ku::shared_address(smem.surviving_topk_pairs[0]);
                uint32_t out_ptr = smem_base + start_pos_in_collector * (uint32_t)sizeof(uint64_t);
                uint32_t s0 = (max(my_elem_start_idx, num_local_tail_elems_padded) - num_local_tail_elems_padded) / NUM_ELEMS_PER_SEG;
                uint32_t perm_state = Base::get_permuted_seg_idx(s0, perm_len, perm_mul);
                float unit_base_f = 0.0f;
                _Pragma("unroll")
                for (uint32_t i = 0; i < NUM_UINT32_IN_INIT_WINDOW_PER_THREAD; i++) {
                    // The extra condition permits four-way unrolling.
                    if (i % 4 == 0 && i*2 == num_my_elems) break;
                    if (i % 4 == 0) {
                        uint32_t g_u = my_elem_start_idx + i / 4 * NUM_ELEMS_PER_128b;
                        if (g_u < num_local_tail_elems_padded) {
                            unit_base_f = __uint_as_float(num_perm_segs * NUM_ELEMS_PER_SEG + g_u);
                        } else {
                            unit_base_f = __uint_as_float(perm_state * NUM_ELEMS_PER_SEG + g_u % NUM_ELEMS_PER_SEG);
                            if (g_u % NUM_ELEMS_PER_SEG == NUM_ELEMS_PER_SEG - NUM_ELEMS_PER_128b) {
                                Base::advance_perm_state(perm_state, perm_mul, perm_len);
                            }
                        }
                    }
                    // fp32-subnormal FP-pipe int-add: index = base + element offset
                    uint32_t index0 = __float_as_uint(unit_base_f + __uint_as_float(i % 4 * 2));
                    uint32_t index1 = __float_as_uint(unit_base_f + __uint_as_float(i % 4 * 2 + 1));
                    ppu_bfloat162 cur_value = init_values[i];
                    append_selected_pairs_from_registers(out_ptr, eq_quota, cur_value, pivot_value_x2_bits, index0, index1);
                }
            }

            threshold_x2_bits = pivot_value_x2_bits;
        }
        __syncthreads();

        uint32_t linear_segment_start =
            num_init_rounds * NUM_SEGS_PER_ROUND
            - num_local_tail_segs_padded
            + warp_idx;
        uint32_t current_permuted_segment = Base::get_permuted_seg_idx(linear_segment_start, perm_len, perm_mul);
        uint32_t permuted_segment_stride_per_round = NUM_SEGS_PER_ROUND % perm_len * perm_mul % perm_len;

        auto reconstruct = [&](uint32_t cur_extra_len) -> uint32_t {
            uint32_t tid = threadIdx.x;
            Base::clear_reconstruct_histograms(smem, tid);

            uint32_t padded_extra_len = ku::ceil(cur_extra_len, 2u);
            if (warp_idx == 0 && (cur_extra_len & 1u)) {
                smem.incoming_topk_pairs[cur_extra_len] = PLACEHOLDER_PAIR;
            }
            __syncthreads();

            uint32_t num_uint32 = (MAX_TOPK + padded_extra_len) / 2;
            uint32_t num_uint32_per_thread = ku::ceil_div(num_uint32, (uint32_t)NUM_THREADS) | 1u;   // force odd => bank-conflict-free smem gathers
            uint32_t unit_base = tid * num_uint32_per_thread;
            uint32_t num_my_units = unit_base < num_uint32 ? min(num_uint32_per_thread, num_uint32 - unit_base) : 0u;

            auto unit_to_pair_ptr = [&](uint32_t offset) {
                return offset < MAX_TOPK / 2
                     ? smem.surviving_topk_pairs[survivor_buf_idx] + 2 * offset
                     : smem.incoming_topk_pairs + (2 * offset - MAX_TOPK);
            };

            ppu_bfloat162 values[NUM_UINT32_RECONSTRUCT_PER_THREAD];
            _Pragma("unroll")
            for (uint32_t m = 0; m < NUM_UINT32_RECONSTRUCT_PER_THREAD; m++) {
                if (m == num_my_units) break;
                uint32_t pair2[4];
                ld_shared<4>(pair2, reinterpret_cast<const uint32_t*>(unit_to_pair_ptr(unit_base + m)));
                values[m] = u32_to_bf16x2(__byte_perm(pair2[1], pair2[3], 0x5410));
            }

            histogram_radix_msb(smem.reconstruct_bucket_counter[0], values, num_my_units);
            __syncthreads();

            auto [pivot_value_x2_bits, out_prefix, eq_quota, cnt_nan] =
                compute_pivot_and_quota(topk, values, num_my_units, warp_idx, lane_idx, smem);
            // The .gtu hit test retains NaNs for this census.
            have_nan |= cnt_nan != 0;

            {
                uint32_t out_ptr = ku::shared_address(smem.surviving_topk_pairs[survivor_buf_idx ^ 1]) + out_prefix * (uint32_t)sizeof(uint64_t);
                _Pragma("unroll")
                for (uint32_t m = 0; m < NUM_UINT32_RECONSTRUCT_PER_THREAD; m++) {
                    if (m == num_my_units) break;
                    copy_selected_pairs_to_survivor(out_ptr, eq_quota, values[m], pivot_value_x2_bits, ku::shared_address(unit_to_pair_ptr(unit_base + m)));
                }
            }

            survivor_buf_idx ^= 1;
            return pivot_value_x2_bits;
        };

        uint32_t logical_elem_offset = threadIdx.x * NUM_ELEMS_PER_THREAD_PER_ROUND;
        uint32_t offset_in_segment = logical_elem_offset % NUM_ELEMS_PER_SEG;

        uint32_t swizzle_mask = Base::sw_msk(logical_elem_offset);
        uint32_t chunk_swizzle_mask = swizzle_mask & ELEMS_PER_THREAD_PER_ROUND_MASK;
        uint32_t smem_read_offset = logical_elem_offset ^ (swizzle_mask & ~ELEMS_PER_THREAD_PER_ROUND_MASK);

        // Tighten the pivot earlier on long rows to limit candidate appends.
        uint32_t reconstruct_trigger = num_main_rounds > 16
            ? min(RECONSTRUCT_THRESHOLD, Config::reconstruct_threshold / 4u)
            : RECONSTRUCT_THRESHOLD;

        uint32_t aiu_buf_idx = 0;
        uint32_t aiu_buf_phase = 0;

        for (uint32_t main_round_idx = 0; main_round_idx < num_main_rounds; ++main_round_idx) {
            if (main_round_idx + AIU_PREFETCH_DEPTH < num_main_rounds && ku::elect_one()) {
                issue_aiu_copy_for_main_rounds(main_round_idx + AIU_PREFETCH_DEPTH);
            }

            bool is_warp_active = is_warp_active_f(main_round_idx);

            const ValueT *buf = smem.aiu_load_buf[aiu_buf_idx];
            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND <= 32);
            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND % 4 == 0);
            uint32_t hit_mask = 0;
            if (is_warp_active) {
                smem.aiu_load_full_bar[aiu_buf_idx].wait(aiu_buf_phase);
                ValueT values[NUM_ELEMS_PER_THREAD_PER_ROUND];
                Base::template load_swizzled_slice<NUM_128b_PER_THREAD_PER_ROUND>(values, buf, smem_read_offset, chunk_swizzle_mask);
                _Pragma("unroll")
                for (uint32_t j = 0; j < NUM_ELEMS_PER_THREAD_PER_ROUND; j += 2) {
                    uint32_t pair_mask;
                    asm volatile (
                        "{\n"
                        ".reg .pred p0, p1;\n"
                        ".reg .b32 b0, b1;\n"
                        "ppu.setp.gtu.bf16x2 p0|p1, %1, %2;\n"
                        "ppu.selp.b32 b0, %3, 0, p0;\n"
                        "ppu.selp.b32 b1, %4, 0, p1;\n"
                        "ppu.or.b32 %0, b0, b1;\n"
                        "}\n"
                        : "=r"(pair_mask)
                        : "r"(*(const uint32_t*)(values + j)),
                          "r"(threshold_x2_bits), "r"(1u << j), "r"(1u << (j + 1))
                    );
                    hit_mask |= pair_mask;
                }
            }
            uint32_t num_new_incomers = __popc(hit_mask);

            uint32_t warp_total_hits = __reduce_add_sync(0xFFFFFFFF, num_new_incomers);
            if (lane_idx == 0) {
                smem.warp_cnt[warp_idx] = warp_total_hits;
            }
            __syncthreads();

            static_assert(NUM_WARPS <= 32);
            uint32_t stored_warp_hits = lane_idx < NUM_WARPS ? smem.warp_cnt[lane_idx] : 0u;
            uint32_t num_total_hits_in_this_round = __reduce_add_sync(0xFFFFFFFF, stored_warp_hits);

            uint32_t seg_elem_base = current_permuted_segment * NUM_ELEMS_PER_SEG + offset_in_segment;

            // Element e of this thread's slice lives at smem_read_offset + (e ^ chunk_swizzle_mask)
            uint32_t elem_addr_base = ku::shared_address(buf + smem_read_offset);

            // Overlap the first load with the prefix scan.
            uint32_t first_hit_e = hit_mask != 0 ? __ffs(hit_mask) - 1u : 0u;
            uint32_t first_hit_val = 0;
            if (is_warp_active && warp_total_hits != 0) {
                asm volatile ("ppu.ld.shared.u16 %0, [%1];" : "=r"(first_hit_val) : "r"(elem_addr_base + ((first_hit_e ^ chunk_swizzle_mask) << 1)));
            }

            static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND < 32);
            uint32_t lane_prefix = 0;
            _Pragma("unroll")
            for (uint32_t k = 0; k < 5; ++k) {
                uint32_t bit = __ballot_sync(0xFFFFFFFF, (num_new_incomers >> k) & 1u) & ((1u << lane_idx) - 1u);
                lane_prefix += (uint32_t)__popc(bit) << k;
            }

            uint32_t dst_slot =
                num_incomers +
                __reduce_add_sync(0xFFFFFFFF, lane_idx < warp_idx ? stored_warp_hits : 0u) +
                lane_prefix;

            if (is_warp_active && warp_total_hits != 0) {
                uint32_t dst_ptr = ku::shared_address(smem.incoming_topk_pairs) + dst_slot * (uint32_t)sizeof(uint64_t);
                if (hit_mask != 0) {
                    asm volatile ("ppu.st.shared.v2.u32 [%0], {%1, %2};" :: "r"(dst_ptr), "r"(seg_elem_base + first_hit_e), "r"(first_hit_val) : "memory");
                    dst_ptr += (uint32_t)sizeof(uint64_t);
                }
                uint32_t mask = hit_mask & (hit_mask - 1u);
                while (mask != 0) {
                    uint32_t e = __ffs(mask) - 1u;
                    mask &= mask - 1u;
                    uint32_t val_word;
                    asm volatile ("ppu.ld.shared.u16 %0, [%1];" : "=r"(val_word) : "r"(elem_addr_base + ((e ^ chunk_swizzle_mask) << 1)));
                    asm volatile ("ppu.st.shared.v2.u32 [%0], {%1, %2};" :: "r"(dst_ptr), "r"(seg_elem_base + e), "r"(val_word) : "memory");
                    dst_ptr += (uint32_t)sizeof(uint64_t);
                }
            }
            Base::advance_perm_state(current_permuted_segment, permuted_segment_stride_per_round, perm_len);

            num_incomers += num_total_hits_in_this_round;
            // All readers must finish before reusing the AIU buffer and warp counts.
            __syncthreads();

            if (++aiu_buf_idx == NUM_AIU_LOAD_BUFS) {
                aiu_buf_idx = 0;
                aiu_buf_phase ^= 1u;
            }

            if (num_incomers >= reconstruct_trigger && main_round_idx + 1 < num_main_rounds) {
                threshold_x2_bits = reconstruct(num_incomers);
                num_incomers = 0;
            }
        }

        if (num_incomers > 0) {
            reconstruct(num_incomers);
        }
    }
};

} // namespace topk_select_common
