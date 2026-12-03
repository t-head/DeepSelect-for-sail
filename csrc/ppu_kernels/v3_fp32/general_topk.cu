#include "general_topk_common.cuh"
#include "general_topk.h"

#if defined(PPU_TOPK_REGISTER)
#include <cub/block/block_radix_sort.cuh>
#include <cassert>
#include <stdexcept>

#include "structs.h"
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"

namespace topk_select_fp32 {
namespace {

template<uint32_t WARPS, bool PIPELINE>
struct RowShared {
    uint32_t minima[WARPS];
    uint32_t maxima[WARPS];
    uint32_t counts[PIPELINE ? 2 : 1][WARPS];
    uint32_t counts_one[PIPELINE ? 2 : 1][WARPS];
    uint2 paired_counts[!PIPELINE && WARPS >= 24 ? WARPS : 1];
};

template<int BIT, uint32_t WARPS, bool FIXED_STEPS, bool PIPELINE>
__device__ __forceinline__ void select_digit(
    const uint32_t (&planes)[32], RowShared<WARPS, PIPELINE>& smem, int first_bit,
    uint32_t warp, uint32_t lane, uint32_t& candidates,
    uint32_t& accepted, uint32_t& remaining, uint32_t& total_candidates) {
    if (remaining) {
        if (BIT <= first_bit) {
            constexpr uint32_t buffer = PIPELINE ? (BIT / 2) % 2 : 0;
            uint32_t high = planes[BIT + 1], low = planes[BIT];
            uint32_t three = candidates & high & low;
            uint32_t two = candidates & high & ~low;
            uint32_t one = candidates & ~high & low;
            uint32_t packed = __popc(three) | (__popc(two) << 16);
            uint32_t warp_packed = __reduce_add_sync(0xffffffffu, packed);
            uint32_t warp_one = __reduce_add_sync(0xffffffffu, __popc(one));
            constexpr bool PAIRED = FIXED_STEPS && !PIPELINE && WARPS >= 24;
            if (lane == 0) {
                if constexpr (PAIRED) {
                    asm volatile("ppu.st.shared.v2.u32 [%0], {%1, %2};"
                                 :: "r"(uint32_t(__cvta_generic_to_shared(smem.paired_counts + warp))),
                                    "r"(warp_packed), "r"(warp_one) : "memory");
                } else {
                    smem.counts[buffer][warp] = warp_packed;
                    smem.counts_one[buffer][warp] = warp_one;
                }
            }
            __syncthreads();
            uint2 lane_counts{};
            if (lane < WARPS) {
                if constexpr (PAIRED) {
                    asm volatile("ppu.ld.shared.v2.b32 {%0, %1}, [%2];"
                                 : "=r"(lane_counts.x), "=r"(lane_counts.y)
                                 : "r"(uint32_t(__cvta_generic_to_shared(smem.paired_counts + lane)))
                                 : "memory");
                } else {
                    lane_counts = {smem.counts[buffer][lane], smem.counts_one[buffer][lane]};
                }
            }
            uint32_t packed_total = __reduce_add_sync(0xffffffffu, lane_counts.x);
            uint32_t c1 = __reduce_add_sync(0xffffffffu, lane_counts.y);
            if constexpr (!PIPELINE) __syncthreads();
            uint32_t c3 = packed_total & 0xffff, c2 = packed_total >> 16;
            if (remaining <= c3) {
                candidates = three;
                total_candidates = c3;
            } else if (remaining <= c3 + c2) {
                accepted |= three;
                candidates = two;
                remaining -= c3;
                total_candidates = c2;
            } else if (remaining <= c3 + c2 + c1) {
                accepted |= three | two;
                candidates = one;
                remaining -= c3 + c2;
                total_candidates = c1;
            } else {
                accepted |= three | two | one;
                candidates &= ~high & ~low;
                remaining -= c3 + c2 + c1;
                total_candidates -= c3 + c2 + c1;
            }
            if (!FIXED_STEPS && total_candidates == remaining) {
                accepted |= candidates;
                candidates = 0;
                remaining = 0;
            }
        }
        if constexpr (BIT > 0)
            select_digit<BIT - 2, WARPS, FIXED_STEPS, PIPELINE>(planes, smem, first_bit, warp, lane,
                                                              candidates, accepted, remaining, total_candidates);
    }
}

template<typename Index, uint32_t CAPACITY, uint32_t THREADS = (CAPACITY <= 8192 ? 256 : 512),
         bool SKIP_LONG = false, bool FIXED_STEPS = false, bool PIPELINE = false, bool MERGE_PARTIAL = false, bool WRITE_PARTIAL = false>
__device__ __forceinline__ void bounded_topk_body(TopkSelectArgs args) {
    constexpr uint32_t WARPS = THREADS / 32;
    constexpr uint32_t ITEMS = CAPACITY / THREADS;
    static_assert(ITEMS <= 32);
    // Padding a 24-key tile to 32 planes increases register pressure.
    constexpr bool TRANSPOSE = ITEMS >= 16 && ITEMS % 16 == 0;
    static_assert(!FIXED_STEPS || TRANSPOSE);
    static_assert(!(MERGE_PARTIAL && WRITE_PARTIAL));
    static_assert((!MERGE_PARTIAL && !WRITE_PARTIAL) || FIXED_STEPS);
    __shared__ RowShared<WARPS, PIPELINE> smem;
    const uint32_t row = WRITE_PARTIAL ? blockIdx.x / args.ppu_split_count : blockIdx.x;
    uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
    if (end < 0 || uint32_t(end) > args.vocab_size) {
        if (tid == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    uint32_t length = end, first = 0;
    uint64_t* partial_out = nullptr;
    if constexpr (WRITE_PARTIAL) {
        const uint32_t splits = args.ppu_split_count;
        const uint32_t segment = ((args.vocab_size + splits - 1) / splits + 511u) & ~511u;
        first = min((blockIdx.x % splits) * segment, length);
        length = min(segment, length - first);
        partial_out = static_cast<uint64_t*>(args.ppu_workspace) + uint64_t(blockIdx.x) * args.topk;
    }
    if constexpr (SKIP_LONG) {
        if (length > CAPACITY) return;
    }
    auto input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch + first;
    auto output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    const uint64_t* partial = nullptr;
    if constexpr (MERGE_PARTIAL)
        partial = static_cast<const uint64_t*>(args.ppu_workspace) + uint64_t(row) * CAPACITY;
    uint32_t keys[TRANSPOSE ? 32 : ITEMS]{}, valid_keys = 0;
    bool have_nan = false;
    #pragma unroll
    for (uint32_t j = 0; j < ITEMS; ++j) {
        uint32_t i = j * THREADS + tid;
        if constexpr (MERGE_PARTIAL) {
            const uint64_t pair = partial[i];
            const uint32_t bits = uint32_t(pair >> 32);
            const bool valid = uint32_t(pair) != uint32_t(INT_MAX);
            have_nan |= valid && topk_select_common::is_nan_bits(bits);
            keys[j] = topk_select_common::key_from_bits(bits);
            valid_keys |= uint32_t(valid) << j;
        } else {
            uint32_t bits = i < length ? input[i] : 0;
            have_nan |= i < length && topk_select_common::is_nan_bits(bits);
            uint32_t key = topk_select_common::key_from_bits(bits);
            keys[j] = i < length ? key : 0;
        }
    }
    constexpr uint64_t invalid = (uint64_t(0xff800000u) << 32) | uint32_t(INT_MAX);
    if (__syncthreads_or(have_nan)) {
        if constexpr (WRITE_PARTIAL) {
            for (uint32_t i = tid; i < args.topk; i += THREADS)
                partial_out[i] = i == 0 ? uint64_t(0x7fc00000u) << 32 : invalid;
        } else if (tid == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
        return;
    }
    if (length <= args.topk) {
        if constexpr (WRITE_PARTIAL) {
            for (uint32_t i = tid; i < args.topk; i += THREADS)
                partial_out[i] = i < length ? (uint64_t(input[i]) << 32) | (first + i) : invalid;
        } else {
            write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
        }
        return;
    }

    uint32_t lower = 0xffffffffu, upper = 0;
    if constexpr (!FIXED_STEPS) {
        #pragma unroll
        for (uint32_t j = 0; j < ITEMS; ++j) {
            if (j * THREADS + tid < length) {
                lower = min(lower, keys[j]);
                upper = max(upper, keys[j]);
            }
        }
        uint32_t warp_min = __reduce_min_sync(0xffffffffu, lower);
        uint32_t warp_max = __reduce_max_sync(0xffffffffu, upper);
        if (lane == 0) {
            smem.minima[warp] = warp_min;
            smem.maxima[warp] = warp_max;
        }
        __syncthreads();
        lower = __reduce_min_sync(0xffffffffu, lane < WARPS ? smem.minima[lane] : 0xffffffffu);
        upper = __reduce_max_sync(0xffffffffu, lane < WARPS ? smem.maxima[lane] : 0u);
        if (lower == upper) {
            for (uint32_t i = tid; i < args.topk; i += THREADS) output[i] = Index(i) + offset;
            return;
        }
    }
    uint32_t greater = 0, equal = 0, gt = 0, eq = 0;
    bool used_radix = false;
    if constexpr (TRANSPOSE) {
        if (FIXED_STEPS || __clz(lower ^ upper) <= 8) {
            uint32_t candidates = valid_keys;
            if constexpr (!MERGE_PARTIAL) {
                #pragma unroll
                for (uint32_t j = 0; j < ITEMS; ++j)
                    candidates |= uint32_t(j * THREADS + tid < length) << j;
            }
            int first_bit = FIXED_STEPS ? 31 : 31 - __clz(lower ^ upper);
            transpose_radix_keys(keys);
            uint32_t accepted = 0, remaining = args.topk, total_candidates = length;
            select_digit<30, WARPS, FIXED_STEPS, PIPELINE>(keys, smem, first_bit, warp, lane,
                                                          candidates, accepted, remaining, total_candidates);
            greater = accepted;
            equal = candidates;
            gt = __popc(accepted);
            eq = __popc(candidates);
            used_radix = true;
        }
    }
    if (!used_radix) {
        uint32_t buffer = 0;
        while (lower < upper) {
            uint32_t delta = upper - lower;
            uint32_t middle = lower + delta / 2 + delta % 2;
            uint32_t count = 0;
            #pragma unroll
            for (uint32_t j = 0; j < ITEMS; ++j)
                count += keys[j] >= middle;
            uint32_t warp_count = __reduce_add_sync(0xffffffffu, count);
            if (lane == 0) smem.counts[buffer][warp] = warp_count;
            __syncthreads();
            uint32_t total = __reduce_add_sync(0xffffffffu, lane < WARPS ? smem.counts[buffer][lane] : 0u);
            if constexpr (PIPELINE) buffer ^= 1u;
            else                    __syncthreads();
            if (total >= args.topk) lower = middle;
            else upper = middle - 1;
            if (total == args.topk) break;
        }
        uint32_t prefix = lower;

        #pragma unroll
        for (uint32_t j = 0; j < ITEMS; ++j) {
            bool valid = j * THREADS + tid < length;
            uint32_t key = keys[j];
            bool g = valid && key > prefix;
            bool e = valid && key == prefix;
            greater |= uint32_t(g) << j;
            equal |= uint32_t(e) << j;
            gt += g;
            eq += e;
        }
    }
    // Alternating buffers protect consecutive rank steps. The output scan
    // reuses buffer zero after every warp has consumed the final rank count.
    if constexpr (PIPELINE) __syncthreads();
    uint32_t packed = (gt << 16) | eq;
    uint32_t warp_total = __reduce_add_sync(0xffffffffu, packed);
    if (lane == 0) smem.counts[0][warp] = warp_total;
    uint32_t lane_prefix = warp_level_exclusive_prefix_sum(packed);
    __syncthreads();
    uint32_t totals = lane < WARPS ? smem.counts[0][lane] : 0;
    uint32_t preceding = __reduce_add_sync(0xffffffffu, lane < warp ? totals : 0) + lane_prefix;
    uint32_t needed = args.topk - (__reduce_add_sync(0xffffffffu, totals) >> 16);
    uint32_t eq_before = preceding & 65535;
    uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0;
    uint32_t out = (preceding >> 16) + min(eq_before, needed);
    uint32_t ties = equal;
    if (__popc(ties) > quota) {
        uint32_t retained = 0;
        for (uint32_t j = 0; j < quota; ++j) {
            retained |= ties & (0u - ties);
            ties &= ties - 1;
        }
        ties = retained;
    }
    uint32_t selected = greater | ties;
    while (selected) {
        uint32_t j = __ffs(selected) - 1;
        selected &= selected - 1;
        const uint32_t i = j * THREADS + tid;
        if constexpr (WRITE_PARTIAL)
            partial_out[out++] = (uint64_t(input[i]) << 32) | (first + i);
        else if constexpr (MERGE_PARTIAL)
            output[out++] = Index(uint32_t(partial[i])) + offset;
        else
            output[out++] = Index(i) + offset;
    }
}

template<typename Index, uint32_t CAPACITY, uint32_t THREADS = (CAPACITY <= 8192 ? 256 : 512),
         bool SKIP_LONG = false, bool FIXED_STEPS = false, bool PIPELINE = false, bool MERGE_PARTIAL = false, bool WRITE_PARTIAL = false>
__global__ __launch_bounds__(THREADS, 2)
void bounded_topk_kernel(TopkSelectArgs args) {
    if constexpr (FIXED_STEPS && !MERGE_PARTIAL && !WRITE_PARTIAL && CAPACITY >= 24576) {
        // The CTA still owns the entire row. Stripes past the effective end
        // need neither a load nor a register in the smaller tile.
        if (uint32_t(args.end_ptr[blockIdx.x]) <= CAPACITY / 2) {
            bounded_topk_body<Index, CAPACITY / 2, THREADS, SKIP_LONG, FIXED_STEPS,
                              PIPELINE, MERGE_PARTIAL, WRITE_PARTIAL>(args);
            return;
        }
    }
    bounded_topk_body<Index, CAPACITY, THREADS, SKIP_LONG, FIXED_STEPS, PIPELINE, MERGE_PARTIAL, WRITE_PARTIAL>(args);
}

template<typename Index>
__global__ __launch_bounds__(256, 2)
void bounded_short_register256(TopkSelectArgs args) {
    if (args.end_ptr[blockIdx.x] >= 8192) return;
    bounded_topk_body<Index, 8192, 256>(args);
}

}  // namespace

template<typename Index>
void launch_bounded_topk(const TopkSelectArgs& args) {
    if (!args.batch_size) return;
    const bool pipeline_rank = sizeof(Index) == 4 && args.topk == 2048 &&
                               !args.return_value && !args.sorted_value && !args.sorted_index;
    if (args.vocab_size <= 2048)
        bounded_topk_kernel<Index, 2048><<<args.batch_size, 256, 0, args.stream>>>(args);
    else if (args.vocab_size <= 4096)
        bounded_topk_kernel<Index, 4096><<<args.batch_size, 256, 0, args.stream>>>(args);
    else if (args.vocab_size <= 6144) {
        if constexpr (sizeof(Index) == 4) {
            if ((args.topk == 512 || args.topk == 2048) && !args.return_value && !args.sorted_value && !args.sorted_index)
                bounded_topk_kernel<Index, 6144, 192><<<args.batch_size, 192, 0, args.stream>>>(args);
            else
                bounded_topk_kernel<Index, 6144><<<args.batch_size, 256, 0, args.stream>>>(args);
        } else
            bounded_topk_kernel<Index, 6144><<<args.batch_size, 256, 0, args.stream>>>(args);
    }
    else if (args.vocab_size <= 8192)
        bounded_topk_kernel<Index, 8192><<<args.batch_size, 256, 0, args.stream>>>(args);
    else if (args.vocab_size <= 12288) {
        if (pipeline_rank)
            bounded_topk_kernel<Index, 12288, 384, false, false, true><<<args.batch_size, 384, 0, args.stream>>>(args);
        else
            bounded_topk_kernel<Index, 12288><<<args.batch_size, 512, 0, args.stream>>>(args);
    } else if (args.vocab_size <= 16384) {
        if (pipeline_rank)
            bounded_topk_kernel<Index, 16384, 512, false, false, true><<<args.batch_size, 512, 0, args.stream>>>(args);
        else
            bounded_topk_kernel<Index, 16384><<<args.batch_size, 512, 0, args.stream>>>(args);
    } else if constexpr (std::is_same_v<Index, int32_t>) {
        if (args.vocab_size > 32768) throw std::invalid_argument("bounded capacity exceeded");
        bounded_topk_kernel<Index, 32768, 1024><<<args.batch_size, 1024, 0, args.stream>>>(args);
    } else throw std::invalid_argument("unsupported bounded capacity");
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

template<typename Index>
void launch_bounded_short_subset(const TopkSelectArgs& args) {
    if (args.topk == 512)
        bounded_short_register256<Index><<<args.batch_size, 256, 0, args.stream>>>(args);
    else
        bounded_topk_kernel<Index, 16384, 512, true><<<args.batch_size, 512, 0, args.stream>>>(args);
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

void launch_fixed_bounded_topk(const TopkSelectArgs& args) {
    if (args.vocab_size <= 1024)
        bounded_topk_kernel<int32_t, 1024, 64, false, true><<<args.batch_size, 64, 0, args.stream>>>(args);
    else if (args.vocab_size <= 1536)
        bounded_topk_kernel<int32_t, 1536, 96, false, true><<<args.batch_size, 96, 0, args.stream>>>(args);
    else if (args.vocab_size <= 2048)
        bounded_topk_kernel<int32_t, 2048, 128, false, true><<<args.batch_size, 128, 0, args.stream>>>(args);
    else if (args.vocab_size < 5u * args.topk)
        bounded_topk_kernel<int32_t, 2560, 160, false, true><<<args.batch_size, 160, 0, args.stream>>>(args);
    else if (args.vocab_size <= 3072)
        bounded_topk_kernel<int32_t, 3072, 192, false, true><<<args.batch_size, 192, 0, args.stream>>>(args);
    else if (args.vocab_size <= 3584)
        bounded_topk_kernel<int32_t, 3584, 224, false, true><<<args.batch_size, 224, 0, args.stream>>>(args);
    else if (args.vocab_size <= 4096)
        bounded_topk_kernel<int32_t, 4096, 256, false, true><<<args.batch_size, 256, 0, args.stream>>>(args);
    else if (args.vocab_size <= 5120)
        bounded_topk_kernel<int32_t, 5120, 160, false, true><<<args.batch_size, 160, 0, args.stream>>>(args);
    else if (args.vocab_size <= 6144)
        bounded_topk_kernel<int32_t, 6144, 192, false, true><<<args.batch_size, 192, 0, args.stream>>>(args);
    else if (args.vocab_size <= 7168)
        bounded_topk_kernel<int32_t, 7168, 224, false, true><<<args.batch_size, 224, 0, args.stream>>>(args);
    else if (args.vocab_size <= 8192)
        bounded_topk_kernel<int32_t, 8192, 256, false, true><<<args.batch_size, 256, 0, args.stream>>>(args);
    else if (args.vocab_size <= 10240)
        bounded_topk_kernel<int32_t, 12288, 384, false, true><<<args.batch_size, 384, 0, args.stream>>>(args);
    else if (args.vocab_size <= 16384)
        bounded_topk_kernel<int32_t, 16384, 512, false, true><<<args.batch_size, 512, 0, args.stream>>>(args);
    else if (args.vocab_size <= 24576)
        bounded_topk_kernel<int32_t, 24576, 768, false, true><<<args.batch_size, 768, 0, args.stream>>>(args);
    else
        bounded_topk_kernel<int32_t, 32768, 1024, false, true><<<args.batch_size, 1024, 0, args.stream>>>(args);
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

bool launch_fixed_bounded_partial(const TopkSelectArgs& args) {
    const uint32_t splits = args.ppu_split_count;
    const uint32_t segment = ((args.vocab_size + splits - 1) / splits + 511u) & ~511u;
    const uint32_t grid = args.batch_size * splits;
    if (segment <= 4096)
        bounded_topk_kernel<int32_t, 4096, 256, false, true, false, false, true><<<grid, 256, 0, args.stream>>>(args);
    else if (segment <= 8192)
        bounded_topk_kernel<int32_t, 8192, 256, false, true, false, false, true><<<grid, 256, 0, args.stream>>>(args);
    else if (segment <= 12288)
        bounded_topk_kernel<int32_t, 12288, 384, false, true, false, false, true><<<grid, 384, 0, args.stream>>>(args);
    else if (segment <= 16384)
        bounded_topk_kernel<int32_t, 16384, 512, false, true, false, false, true><<<grid, 512, 0, args.stream>>>(args);
    else
        return false;
    return true;
}

// Partial CTAs write one fixed K512 range each, including padding.
void launch_fixed_bounded_merge(const TopkSelectArgs& args) {
    switch (args.ppu_split_count) {
        case 2:
            bounded_topk_kernel<int32_t, 1024, 64, false, true, false, true><<<args.batch_size, 64, 0, args.stream>>>(args);
            return;
        case 4:
            bounded_topk_kernel<int32_t, 2048, 128, false, true, false, true><<<args.batch_size, 128, 0, args.stream>>>(args);
            return;
        case 8:
            bounded_topk_kernel<int32_t, 4096, 256, false, true, false, true><<<args.batch_size, 256, 0, args.stream>>>(args);
            return;
        case 16:
            bounded_topk_kernel<int32_t, 8192, 256, false, true, false, true><<<args.batch_size, 256, 0, args.stream>>>(args);
            return;
        default:
            throw std::invalid_argument("fixed split merge supports 2, 4, 8 or 16 parts");
    }
}

template void launch_bounded_topk<int32_t>(const TopkSelectArgs&);
template void launch_bounded_topk<int64_t>(const TopkSelectArgs&);
template void launch_bounded_short_subset<int32_t>(const TopkSelectArgs&);

}  // namespace topk_select_fp32

namespace topk_select_fp32 {
namespace {

template<typename Index, uint32_t CAPACITY>
__global__ __launch_bounds__(256) void finalize_topk_output(TopkSelectArgs args) {
    constexpr uint32_t THREADS = 256, ITEMS = CAPACITY / THREADS;
    using Sort = cub::BlockRadixSort<uint32_t, THREADS, ITEMS, uint32_t, 4, true>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ uint32_t columns[CAPACITY], values[CAPACITY];
    const uint32_t row = blockIdx.x, t = threadIdx.x;
    const uint32_t length = args.end_ptr ? args.end_ptr[row] : args.vocab_size;
    const uint32_t count = min(length, args.topk);
    auto* output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    // Selection leaves unshifted columns, so the NaN sentinel cannot be a valid index.
    if (length && !args.abort_when_nan_found && output[0] == Index(0x3f3f3f3f)) return;
    uint32_t keys[ITEMS], positions[ITEMS];
    #pragma unroll
    for (uint32_t j = 0; j < ITEMS; ++j) {
        const uint32_t i = t * ITEMS + j;
        const uint32_t column = i < count ? uint32_t(output[i]) : 0;
        columns[i] = column;
        const uint32_t bits = i < count && args.return_value ? input[column] : 0;
        values[i] = bits;
        keys[j] = args.sorted_value ? (i < count ? topk_select_common::key_from_bits(bits) : 0u) :
                                      (i < count ? column : 0xffffffffu);
        positions[j] = i;
    }
    __syncthreads();
    if (args.sorted_value) Sort(temp).SortDescending(keys, positions);
    else if (args.sorted_index) Sort(temp).Sort(keys, positions);
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    auto* output_values = args.return_value ? static_cast<uint32_t*>(args.output_value) +
        uint64_t(row) * args.stride_output_value_batch : nullptr;
    #pragma unroll
    for (uint32_t j = 0; j < ITEMS; ++j) {
        const uint32_t i = t * ITEMS + j, position = positions[j];
        if (i < args.topk) {
            if (i < count && args.return_value) {
                write_value_index<Index>(args, row, i, columns[position], values[position]);
            } else {
                output[i] = i < count ? Index(int64_t(columns[position]) + offset) : Index(args.idx_oob_fill_value);
                if (args.return_value) output_values[i] = __float_as_uint(args.value_oob_fill_value);
            }
        }
    }
}

}  // namespace

template<typename Index>
void launch_topk_output(const TopkSelectArgs& args) {
    if (args.topk <= 512)
        finalize_topk_output<Index, 512><<<args.batch_size, 256, 0, args.stream>>>(args);
    else if (args.topk <= 1024)
        finalize_topk_output<Index, 1024><<<args.batch_size, 256, 0, args.stream>>>(args);
    else
        finalize_topk_output<Index, 4096><<<args.batch_size, 256, 0, args.stream>>>(args);
    const auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

template void launch_topk_output<int32_t>(const TopkSelectArgs&);
template void launch_topk_output<int64_t>(const TopkSelectArgs&);

}  // namespace topk_select_fp32

#elif defined(PPU_TOPK_HISTOGRAM)
// Adapted for PPU from SGLang TopK V2 exact mode (Apache-2.0).
// Copyright 2023-2024 SGLang Team.
// See README.md for upstream references and third_party/sglang/LICENSE-SGLang.
#include <cassert>
#include <stdexcept>
#include <hggc_fp16.h>
#include "general_topk.h"
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"

namespace topk_select_fp32 {
namespace cta128 {
#define PPU_TOPK_THREADS 128
#include "general_topk_impl.cuh"
#undef PPU_TOPK_THREADS
}
namespace cta256 {
#define PPU_TOPK_THREADS 256
#include "general_topk_impl.cuh"
#undef PPU_TOPK_THREADS
}
namespace cta512 {
#define PPU_TOPK_THREADS 512
#include "general_topk_impl.cuh"
#undef PPU_TOPK_THREADS
}
namespace cta1024 {
#define PPU_TOPK_THREADS 1024
#include "general_topk_impl.cuh"
#undef PPU_TOPK_THREADS
}

void launch_fixed_radix_topk(const TopkSelectArgs& args, uint32_t num_cus) {
    const bool unaligned = args.stride_input_batch % (INPUT_STRIDE_ALIGNMENT_REQUIREMENT / sizeof(float)) != 0 ||
                           reinterpret_cast<uintptr_t>(args.input) % 16 != 0;
    constexpr uint32_t fixed_bounded_capacity = 32768;
    // Prefer the original vector scan at very high occupancy in the
    // middle width band, where reserving more registers can cost a wave.
    const bool bounded_grid = args.vocab_size <= FIXED_RADIX_RESIDENT_CAPACITY ||
                              args.vocab_size > 16384 || args.batch_size < 8u * num_cus;
    const bool narrow_grid = args.batch_size >= 8u * num_cus &&
                             args.vocab_size >= 2u * args.topk && args.vocab_size < 5u * args.topk;
    if (!unaligned && args.batch_size >= 2u * num_cus &&
        (narrow_grid || (args.vocab_size >= 5u * args.topk &&
                         args.vocab_size <= fixed_bounded_capacity && bounded_grid))) {
        launch_fixed_bounded_topk(args);
        return;
    }
    const bool vectorized_rows = unaligned ||
        (args.batch_size >= 2u * num_cus && args.vocab_size > FIXED_RADIX_RESIDENT_CAPACITY);
    const auto launch = [&]<bool Vectorized>() {
        if (args.batch_size < 2u * num_cus) {
            if (!unaligned && args.batch_size >= num_cus &&
                args.vocab_size > fixed_bounded_capacity && args.vocab_size <= 96u * 1024)
                cta512::fixed_wide_cutoff_topk<int32_t><<<args.batch_size, 512, 0, args.stream>>>(args);
            else
                cta512::fixed_radix_topk<int32_t, false, Vectorized><<<args.batch_size, 512, 0, args.stream>>>(args);
        } else if (args.vocab_size > 4096 && args.vocab_size <= FIXED_RADIX_RESIDENT_CAPACITY)
            cta256::fixed_radix_topk<int32_t, true, Vectorized><<<args.batch_size, 256, 0, args.stream>>>(args);
        else if (!unaligned && args.vocab_size > FIXED_RADIX_RESIDENT_CAPACITY &&
                 args.vocab_size <= 16384 && args.batch_size >= 8u * num_cus)
            cta256::fixed_radix_topk<int32_t, false, true, true><<<args.batch_size, 256, 0, args.stream>>>(args);
        else if (!unaligned && args.batch_size < 4u * num_cus &&
                 args.vocab_size > fixed_bounded_capacity && args.vocab_size <= 96u * 1024)
            cta512::fixed_wide_cutoff_topk<int32_t><<<args.batch_size, 512, 0, args.stream>>>(args);
        else if (!unaligned && args.vocab_size > fixed_bounded_capacity)
            cta256::fixed_wide_cutoff_topk<int32_t><<<args.batch_size, 256, 0, args.stream>>>(args);
        else
            cta256::fixed_radix_topk<int32_t, false, Vectorized><<<args.batch_size, 256, 0, args.stream>>>(args);
    };
    if (vectorized_rows) launch.template operator()<true>();
    else                 launch.template operator()<false>();
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}

template<typename Index, uint32_t WARPS>
__global__ __launch_bounds__(WARPS * 32)
void sglang_short_rows(TopkSelectArgs args) {
    uint32_t warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * WARPS + warp;
    if (row >= args.batch_size) return;
    int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
    if (end < 0 || uint32_t(end) > args.vocab_size) {
        if (lane == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    const uint32_t length = end, k = args.topk;
    auto input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    uint32_t magnitude = 0;
    uint32_t full = length / 128 * 128;
    for (uint32_t base = 0; base < full; base += 128) {
        uint4 w = *reinterpret_cast<const uint4*>(input + base + lane * 4);
        magnitude = max(magnitude, max(max(w.x & 0x7fffffffu, w.y & 0x7fffffffu),
                                       max(w.z & 0x7fffffffu, w.w & 0x7fffffffu)));
    }
    for (uint32_t i = full + lane; i < length; i += 32)
        magnitude = max(magnitude, input[i] & 0x7fffffffu);
    bool have_nan = magnitude > 0x7f800000u;
    if (__any_sync(0xffffffffu, have_nan)) {
        if (lane == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
        return;
    }
    constexpr uint32_t PER_STORE = 16 / sizeof(Index);
    for (uint32_t i = lane * PER_STORE; i < k; i += 32 * PER_STORE) {
        Index values[PER_STORE];
        #pragma unroll
        for (uint32_t e = 0; e < PER_STORE; ++e)
            values[e] = i + e < length ? Index(i + e) + offset : Index(args.idx_oob_fill_value);
        *reinterpret_cast<uint4*>(output + i) = *reinterpret_cast<const uint4*>(values);
    }
}


template<typename Index>
void launch_recovered_speculative(const TopkSelectArgs& a) {
    if (sizeof(Index) == 4 && a.topk == 512) {
        cta256::recover_speculative_topk<int><<<a.batch_size, 256, 0, a.stream>>>(a);
        return;
    }
    cta256::adaptive_speculative_topk<Index, false, 4096><<<a.batch_size, 256, 0, a.stream>>>(a);
}

template<typename Index>
void launch_sglang_topk(const TopkSelectArgs& a, uint32_t num_cus) {
    const bool compact_rank=a.topk<=SGLANG_LOCAL_CAPACITY/2;
    const uintptr_t input_start = reinterpret_cast<uintptr_t>(a.input);
    const uintptr_t output_start = reinterpret_cast<uintptr_t>(a.output_index);
    const bool width_allows_adaptation = a.vocab_size > 16384 ||
        (a.vocab_size > 8192 && compact_rank && a.batch_size >= 4u * num_cus);
    const bool adaptive_layout = width_allows_adaptation &&
        a.end_ptr && a.topk >= 256 && !a.return_value && !a.sorted_value && !a.sorted_index &&
        input_start % 16 == 0 && a.stride_input_batch % 4 == 0 &&
        (output_start >= input_start + ((a.batch_size - 1) * a.stride_input_batch + a.vocab_size) * sizeof(float) ||
         input_start >= output_start + ((a.batch_size - 1) * a.stride_output_index_batch + a.topk) * sizeof(Index));
    const bool adaptive = a.batch_size >= 4u * num_cus && adaptive_layout;
    // At low occupancy the existing exact CTA uses more threads per row.
    const bool medium_width = a.vocab_size > 16384 && a.vocab_size <= 32768;
    const uint32_t compact_min_rows = (a.vocab_size <= 16384 && !adaptive ? 8u : 2u) * num_cus;
    if constexpr (sizeof(Index) == 4) {
        if (a.topk == 512 && a.vocab_size > 8192 && a.vocab_size <= 10240 && adaptive &&
            a.batch_size >= 8u * num_cus && output_start % 16 == 0 &&
            a.stride_output_index_batch >= a.topk) {
            launch_bounded_short_subset<Index>(a);
            cta256::adaptive_speculative_topk<Index, true, 4096><<<a.batch_size, 256, 0, a.stream>>>(a);
            auto status = hggcGetLastError();
            if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
            return;
        }
        if (use_bounded_short_subset<Index>(a, num_cus)) {
            launch_bounded_short_subset<Index>(a);
            cta256::adaptive_exact_topk<Index, true><<<a.batch_size, 256, 0, a.stream>>>(a);
            auto status = hggcGetLastError();
            if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
            return;
        }
    }
    if (compact_rank && a.ppu_workspace && a.ppu_split_count>1) {
        if constexpr (sizeof(Index) == 4) {
            if (a.topk == 512 && adaptive_layout && a.vocab_size > 32768 && a.vocab_size <= 65536 &&
                a.batch_size >= 2u * num_cus && a.batch_size < 4u * num_cus) {
                cta512::adaptive_speculative_topk<Index, false, 4096, true><<<a.batch_size, 512, 0, a.stream>>>(a);
                return;
            }
        }
        if (adaptive_layout && uint64_t(a.batch_size) * 2 >= num_cus && a.batch_size < 2u * num_cus) {
            if constexpr (sizeof(Index) == 4) {
                if (a.topk == 512 && a.vocab_size > 32768 && a.vocab_size <= 65536) {
                    cta1024::adaptive_speculative_topk<Index,false,4096,false,true><<<a.batch_size,1024,0,a.stream>>>(a);
                    return;
                }
            }
            cta1024::adaptive_speculative_topk<Index,false,4096><<<a.batch_size,1024,0,a.stream>>>(a);
            return;
        }
        if (adaptive) {
            // One CTA per row provides at least four waves on this device.
            launch_recovered_speculative<Index>(a);
            return;
        }
        // The reserve pass benefits grids that already provide one row
        // per CU. Keep the low-occupancy split and finish path intact.
        if (a.batch_size >= num_cus) {
            cta256::sample_collect<false,true,true><<<dim3(a.batch_size,a.ppu_split_count),256,0,a.stream>>>(a);
            cta256::sample_finish<Index,true,true><<<a.batch_size,256,0,a.stream>>>(a);
            return;
        }
        cta256::sample_collect<false,true><<<dim3(a.batch_size,a.ppu_split_count),256,0,a.stream>>>(a);
        // With fewer than half a grid of output rows, expose more
        // candidate lanes within the existing merge CTA.
        if (uint64_t(a.batch_size)*2<num_cus) {
            if (adaptive_layout)
                cta1024::sample_finish<Index,true,false,true><<<a.batch_size,1024,0,a.stream>>>(a);
            else
                cta1024::sample_finish<Index,true><<<a.batch_size,1024,0,a.stream>>>(a);
        } else {
            if (adaptive_layout)
                cta256::sample_finish<Index,true,false,true><<<a.batch_size,256,0,a.stream>>>(a);
            else
                cta256::sample_finish<Index,true><<<a.batch_size,256,0,a.stream>>>(a);
        }
    } else if (compact_rank && !a.ppu_workspace && a.vocab_size>65536 && a.vocab_size<=131072 &&
               a.batch_size>=64u*num_cus) {
        cta128::exact_short_subset<Index><<<a.batch_size, 128, 0, a.stream>>>(a);
        if (adaptive) {
            if constexpr (sizeof(Index) == 4) {
                if (a.topk == 512)
                    cta512::adaptive_speculative_topk<Index,true,4096,true><<<a.batch_size,512,0,a.stream>>>(a);
                else
                    cta512::adaptive_speculative_topk<Index,true,4096><<<a.batch_size,512,0,a.stream>>>(a);
            } else
                cta512::adaptive_speculative_topk<Index,true,4096><<<a.batch_size,512,0,a.stream>>>(a);
        } else cta512::exact_topk<Index,true,true><<<a.batch_size,512,0,a.stream>>>(a);
    } else if (compact_rank && !a.ppu_workspace && a.batch_size>=compact_min_rows && a.vocab_size>6144 && a.vocab_size<=131072) {
        if (a.vocab_size <= 16384) {
            if (adaptive) {
                cta128::compact_short_subset<Index><<<a.batch_size, 128, 0, a.stream>>>(a);
                cta256::adaptive_speculative_topk<Index,true,4096><<<a.batch_size, 256, 0, a.stream>>>(a);
            } else
                cta128::exact_topk<Index, true><<<a.batch_size, 128, 0, a.stream>>>(a);
        }
        else if (medium_width && adaptive && a.batch_size < 8u * num_cus) {
            cta512::compact_medium_select<Index><<<a.batch_size, 512, 0, a.stream>>>(a);
        }
        else if ((medium_width && a.batch_size >= 8u * num_cus) ||
                 (a.vocab_size > 32768 && a.vocab_size <= 65536 &&
                  (a.batch_size >= 128u * num_cus ||
                   (sizeof(Index) == 4 && a.topk == 512 && adaptive && a.batch_size >= 8u * num_cus)))) {
            if (adaptive)
                launch_recovered_speculative<Index>(a);
            else cta256::exact_topk<Index, true><<<a.batch_size, 256, 0, a.stream>>>(a);
        } else {
            if (adaptive && a.vocab_size > 32768)
                cta512::adaptive_speculative_topk<Index,false,4096><<<a.batch_size, 512, 0, a.stream>>>(a);
            else cta512::exact_topk<Index, true><<<a.batch_size, 512, 0, a.stream>>>(a);
        }
    } else if (a.vocab_size <= a.topk && a.topk % (16 / sizeof(Index)) == 0 && a.batch_size >= 8 * num_cus &&
        reinterpret_cast<uintptr_t>(a.input) % 16 == 0 && reinterpret_cast<uintptr_t>(a.output_index) % 16 == 0) {
        sglang_short_rows<Index, 8><<<(a.batch_size + 7) / 8, 256, 0, a.stream>>>(a);
    } else if (a.ppu_workspace && a.ppu_split_count > 1) {
        cta1024::sample_pivot<<<a.batch_size, 1024, 0, a.stream>>>(a);
        cta1024::sample_collect<false><<<dim3(a.batch_size, a.ppu_split_count), 1024, 0, a.stream>>>(a);
        if (sizeof(Index)==4 && a.topk==2048 && !a.return_value && !a.sorted_value && !a.sorted_index && adaptive_layout)
            cta1024::sample_finish_failed_band<<<a.batch_size,1024,0,a.stream>>>(a);
        else
            cta1024::sample_finish<Index><<<a.batch_size, 1024, 0, a.stream>>>(a);
    } else if (a.ppu_workspace) {
        if (adaptive && a.batch_size >= 8 * num_cus && a.vocab_size >= 32768 && a.vocab_size < 131072) {
            cta128::exact_short_subset<Index><<<a.batch_size, 128, 0, a.stream>>>(a);
            if (sizeof(Index) == 4 && a.topk == 2048) {
                cta256::stream_exact_long_subset<int><<<a.batch_size, 256, 0, a.stream>>>(a);
            } else {
                cta256::adaptive_exact_topk<Index,true><<<a.batch_size, 256, 0, a.stream>>>(a);
            }
        } else if (a.batch_size >= 8 * num_cus) {
            cta128::exact_short_subset<Index><<<a.batch_size, 128, 0, a.stream>>>(a);
            if (sizeof(Index) == 4 && a.topk == 2048 && !a.return_value && !a.sorted_value && !a.sorted_index)
                cta512::sample_collect_finish<Index, true, true><<<a.batch_size, 512, 0, a.stream>>>(a);
            else
                cta512::sample_collect_finish<Index, true><<<a.batch_size, 512, 0, a.stream>>>(a);
        } else {
            const uint32_t slots512 = ((a.batch_size + 4 * num_cus - 1) / (4 * num_cus)) * (4 * num_cus);
            const uint32_t slots1024 = ((a.batch_size + 2 * num_cus - 1) / (2 * num_cus)) * (2 * num_cus);
            if (a.batch_size <= 4 * num_cus || uint64_t(slots1024) * 10 < uint64_t(slots512) * 9)
                cta1024::sample_collect_finish<Index><<<a.batch_size, 1024, 0, a.stream>>>(a);
            else
                cta512::sample_collect_finish<Index><<<a.batch_size, 512, 0, a.stream>>>(a);
        }
    } else if (a.batch_size >= 8 * num_cus && a.vocab_size < 16384) {
        cta128::exact_topk<Index><<<a.batch_size, 128, 0, a.stream>>>(a);
    } else if (a.batch_size >= 4 * num_cus) {
        if (adaptive) cta256::adaptive_exact_topk<Index><<<a.batch_size, 256, 0, a.stream>>>(a);
        else cta256::exact_topk<Index><<<a.batch_size, 256, 0, a.stream>>>(a);
    } else {
        cta1024::exact_topk<Index><<<a.batch_size, 1024, 0, a.stream>>>(a);
    }
    auto status = hggcGetLastError();
    if (status != hggcSuccess) throw std::runtime_error(hggcGetErrorString(status));
}
template void launch_sglang_topk<int32_t>(const TopkSelectArgs&, uint32_t);
template void launch_sglang_topk<int64_t>(const TopkSelectArgs&, uint32_t);
} // namespace topk_select_fp32

#else
#error "Select a native FP32 TopK compilation group"
#endif
