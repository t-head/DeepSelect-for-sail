#pragma once

#include "structs.h"
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"
#include "topk_index_sort.cuh"

namespace topk_select_fp32 {

// Public/sampler numeric ties merge signed zeros (branchless; bit-exact for all 2^32 uint32 patterns).
__device__ __forceinline__ uint32_t canonical_key_from_bits(uint32_t bits) {
    bits &= -uint32_t(bits != 0x80000000u);
    return bits ^ (uint32_t(int32_t(bits) >> 31) | 0x80000000u);
}

// Both regular FP32 and MTP decode clamp signed lengths before any input load.
// Widen before subtracting the MTP lookback so INT32_MIN cannot wrap.
template <bool DECODE_MODE = true>
__device__ __forceinline__ uint32_t resolve_row_length(const TopkSelectArgs& args, uint32_t row) {
    if constexpr (DECODE_MODE) {
        const uint32_t nn = args.decode_next_n;
        if (__builtin_expect(nn > 1u, 0)) {
            const int64_t raw = int64_t(args.end_ptr[row / nn]) - nn + (row % nn) + 1;
            return raw <= 0 ? 0u : min(uint32_t(raw), args.vocab_size);
        }
    }
    if (!args.end_ptr) return args.vocab_size;
    return min(uint32_t(max(args.end_ptr[row], 0)), args.vocab_size);
}

template <typename Index, bool DECODE_MODE = true>
__device__ __forceinline__ void write_nan_sentinel_cta(const TopkSelectArgs& args, Index* out) {
    if (args.abort_when_nan_found) {
        if (threadIdx.x == 0u) assert(false && "DeepSelect PPU: NaN found");
        return;
    }
    if (threadIdx.x == 0u) out[0] = Index(0x3f3f3f3f);
    if constexpr (DECODE_MODE) {
        if (__builtin_expect(topk_decode_nan_fill_tail(args), 0)) {
            const Index fill = Index(args.idx_oob_fill_value);
            for (uint32_t i = threadIdx.x + 1u; i < args.topk; i += blockDim.x) {
                out[i] = fill;
            }
        }
    }
}

template <typename Index, bool DECODE_MODE = true>
__device__ __forceinline__ void write_nan_sentinel_warp(
    const TopkSelectArgs& args, Index* out, uint32_t lane) {
    if (args.abort_when_nan_found) {
        if (lane == 0u) assert(false && "DeepSelect PPU: NaN found");
        return;
    }
    if (lane == 0u) out[0] = Index(0x3f3f3f3f);
    if constexpr (DECODE_MODE) {
        if (__builtin_expect(topk_decode_nan_fill_tail(args), 0)) {
            const Index fill = Index(args.idx_oob_fill_value);
            for (uint32_t i = lane + 1u; i < args.topk; i += 32u) {
                out[i] = fill;
            }
        }
    }
}


// Take one contiguous span in each stratum. Jitter by stratum and row so
// adjacent samples cover memory sectors without sharing the same phase.
// Callers must guarantee width / (Samples / SAMPLER_SPAN) >= SAMPLER_SPAN + 3.
constexpr uint32_t SAMPLER_SPAN = 8;

template<uint32_t Samples>
__device__ __forceinline__ uint32_t sampler_column(uint32_t slot, uint32_t width, uint32_t row) {
    constexpr uint32_t strata = Samples / SAMPLER_SPAN;
    const uint32_t stratum = slot / SAMPLER_SPAN;
    const uint32_t first = (uint32_t(uint64_t(stratum) * width / strata) + 3u) & ~3u;
    const uint32_t last = uint32_t(uint64_t(stratum + 1) * width / strata);
    const uint32_t count = (last - first - SAMPLER_SPAN) / 4u + 1u;
    uint32_t key = stratum ^ (row * 0x9e3779b9u);
    key = (key ^ (key >> 16)) * 0x7feb352du;
    key = (key ^ (key >> 15)) * 0x846ca68bu;
    key ^= key >> 16;
    return first + 4u * __umulhi(key, count) + slot % SAMPLER_SPAN;
}

// Indexer histogram interval boundaries distinguish the two signed zeros.
__device__ __forceinline__ uint32_t ordered_key_from_bits(uint32_t bits) {
    return bits ^ (uint32_t(int32_t(bits) >> 31) | 0x80000000u);
}

__device__ __forceinline__ void store_shared_pair(uint2* address, uint32_t first, uint32_t second) {
    asm volatile("ppu.st.shared.v2.u32 [%0], {%1, %2};"
                 :: "r"(uint32_t(__cvta_generic_to_shared(address))),
                    "r"(first), "r"(second) : "memory");
}

__device__ __forceinline__ uint2 load_shared_pair(const uint2* address) {
    uint2 values;
    asm volatile("ppu.ld.shared.v2.b32 {%0, %1}, [%2];"
                 : "=r"(values.x), "=r"(values.y)
                 : "r"(uint32_t(__cvta_generic_to_shared(address))) : "memory");
    return values;
}

__device__ __forceinline__ void load_global_pair(const uint32_t* first, const uint32_t* second,
                                                uint4& u, uint4& v) {
    asm volatile(
        "ppu.ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
        "ppu.ld.global.v4.u32 {%4, %5, %6, %7}, [%9];"
        : "+r"(u.x), "+r"(u.y), "+r"(u.z), "+r"(u.w),
          "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
        : "l"(first), "l"(second) : "memory");
}

__device__ __forceinline__ void load_global_vectors(const uint32_t* first, const uint32_t* second,
                                                   const uint32_t* third, const uint32_t* fourth,
                                                   uint4& u, uint4& v, uint4& w, uint4& z) {
    asm volatile(
        "ppu.ld.global.v4.u32 {%0, %1, %2, %3}, [%16];\n"
        "ppu.ld.global.v4.u32 {%4, %5, %6, %7}, [%17];\n"
        "ppu.ld.global.v4.u32 {%8, %9, %10, %11}, [%18];\n"
        "ppu.ld.global.v4.u32 {%12, %13, %14, %15}, [%19];"
        : "+r"(u.x), "+r"(u.y), "+r"(u.z), "+r"(u.w),
          "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w),
          "+r"(w.x), "+r"(w.y), "+r"(w.z), "+r"(w.w),
          "+r"(z.x), "+r"(z.y), "+r"(z.z), "+r"(z.w)
        : "l"(first), "l"(second), "l"(third), "l"(fourth) : "memory");
}

__device__ __forceinline__ void load_predicated_global_pair(uintptr_t first, uintptr_t second,
                                                           bool load_first, bool load_second,
                                                           uint4& u, uint4& v) {
    asm volatile(
        "{ .reg .pred p; .reg .pred q;\n"
        "  ppu.cmpp.ne.b32 p, %10, 0;\n"
        "  ppu.cmpp.ne.b32 q, %11, 0;\n"
        "  @p ppu.ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
        "  @q ppu.ld.global.v4.u32 {%4, %5, %6, %7}, [%9]; }\n"
        : "+r"(u.x), "+r"(u.y), "+r"(u.z), "+r"(u.w),
          "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
        : "l"(first), "l"(second), "r"(int(load_first)), "r"(int(load_second)) : "memory");
}

template<uint32_t SHIFT, uint32_t MASK, bool Select, bool BytePermute, uint32_t PAIR = 0>
__device__ __forceinline__ void transpose_stage(uint32_t (&values)[32]) {
    constexpr uint32_t low = (PAIR / SHIFT) * (2 * SHIFT) + PAIR % SHIFT;
    if constexpr (BytePermute && (SHIFT == 16 || SHIFT == 8)) {
        // Swap byte-aligned fields in one permutation per output.
        constexpr uint32_t lo_select = SHIFT == 16 ? 0x5410u : 0x6240u;
        constexpr uint32_t hi_select = SHIFT == 16 ? 0x7632u : 0x7351u;
        const uint32_t lo = values[low], hi = values[low + SHIFT];
        asm("ppu.prmt.b32 %0, %1, %2, %3;"
            : "=r"(values[low]) : "r"(lo), "r"(hi), "n"(lo_select));
        asm("ppu.prmt.b32 %0, %1, %2, %3;"
            : "=r"(values[low + SHIFT]) : "r"(lo), "r"(hi), "n"(hi_select));
    } else if constexpr (Select) {
        // Each output selects from the same two original planes. Keeping
        // the two selects independent removes the serial XOR swap.
        const uint32_t lo = values[low], hi = values[low + SHIFT];
        asm("ppu.lop3.b32 %0, %1, %2, %3, 0xca;"
            : "=r"(values[low]) : "n"(MASK << SHIFT), "r"(hi << SHIFT), "r"(lo));
        asm("ppu.lop3.b32 %0, %1, %2, %3, 0xca;"
            : "=r"(values[low + SHIFT]) : "n"(MASK), "r"(lo >> SHIFT), "r"(hi));
    } else {
        const uint32_t t = ((values[low] >> SHIFT) ^ values[low + SHIFT]) & MASK;
        values[low] ^= t << SHIFT;
        values[low + SHIFT] ^= t;
    }
    if constexpr (PAIR < 15) transpose_stage<SHIFT, MASK, Select, BytePermute, PAIR + 1>(values);
}

template<bool Select = false, bool BytePermute = false>
__device__ __forceinline__ void transpose_radix_keys(uint32_t (&values)[32]) {
    transpose_stage<16, 0x0000ffffu, Select, BytePermute>(values);
    transpose_stage<8, 0x00ff00ffu, Select, BytePermute>(values);
    transpose_stage<4, 0x0f0f0f0fu, Select, BytePermute>(values);
    transpose_stage<2, 0x33333333u, Select, BytePermute>(values);
    transpose_stage<1, 0x55555555u, Select, BytePermute>(values);
}

__device__ __forceinline__ bool candidate_count_valid(uint32_t count, uint32_t k, uint32_t capacity) {
    return count >= k && count <= capacity;
}

template<typename Index, uint32_t THREADS>
__device__ __forceinline__ void write_short_indices(Index* output, uint32_t k, uint32_t length,
                                                  int offset, int fill) {
    for (uint32_t i = threadIdx.x; i < k; i += THREADS) {
        if constexpr (sizeof(Index) == 4)
            output[i] = i < length ? Index(i + uint32_t(offset)) : Index(fill);
        else
            output[i] = i < length ? Index(i) + offset : Index(fill);
    }
}

template<typename Index>
__device__ __forceinline__ void write_value_index(Index* indices, uint32_t* values, uint32_t position,
                                                 uint32_t index, uint32_t bits, int64_t offset) {
    indices[position] = Index(int64_t(index) + offset);
    values[position] = bits;
}

template<typename Index>
__device__ __forceinline__ void write_value_index(const TopkSelectArgs& args, uint32_t row,
                                                 uint32_t position, uint32_t index, uint32_t bits) {
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    auto* indices = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    write_value_index(indices, values, position, index, bits, offset);
}

template<uint32_t WARPS, bool PIPELINE>
struct RowShared {
    uint32_t minima[WARPS];
    uint32_t maxima[WARPS];
    uint32_t counts[PIPELINE ? 2 : 1][WARPS];
    uint32_t counts_one[PIPELINE ? 2 : 1][WARPS];
    uint2 paired_counts[!PIPELINE && WARPS >= 24 ? WARPS : 1];
};

template<uint32_t WARPS, bool PIPELINE>
__device__ __forceinline__ uint2 reduce_key_bounds(
    RowShared<WARPS, PIPELINE>& scratch, uint32_t lo, uint32_t hi,
    uint32_t warp, uint32_t lane) {
    lo = __reduce_min_sync(0xffffffffu, lo);
    hi = __reduce_max_sync(0xffffffffu, hi);
    if constexpr (WARPS > 1) {
        if (lane == 0) {
            scratch.minima[warp] = lo;
            scratch.maxima[warp] = hi;
        }
        __syncthreads();
        lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? scratch.minima[lane] : 0xffffffffu);
        hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? scratch.maxima[lane] : 0u);
    }
    return {lo, hi};
}

template<typename Mask>
__device__ __forceinline__ uint32_t rank_mask_count(Mask bits) {
    if constexpr (sizeof(Mask) == 8) return __popcll(bits);
    else return __popc(bits);
}

template<typename Mask>
__device__ __forceinline__ uint32_t rank_mask_first(Mask bits) {
    if constexpr (sizeof(Mask) == 8) return __ffsll(bits) - 1;
    else return __ffs(bits) - 1;
}

template<int BIT, uint32_t WARPS, bool FIXED_STEPS, bool PIPELINE, bool EARLY_FINISH,
         bool TINY_INTERVAL, typename Mask>
__device__ __forceinline__ void select_digit(
    const uint32_t (&planes)[32], RowShared<WARPS, PIPELINE>& smem, int first_bit,
    uint32_t warp, uint32_t lane, Mask& candidates,
    Mask& accepted, uint32_t& remaining, uint32_t& total_candidates,
    const uint32_t* input, uint32_t tail_key) {
    if (remaining) {
        if (BIT <= first_bit) {
            constexpr uint32_t buffer = PIPELINE ? (BIT / 2) % 2 : 0;
            Mask high = planes[BIT + 1], low = planes[BIT];
            if constexpr (sizeof(Mask) == 8) {
                high |= Mask((tail_key >> (BIT + 1)) & 1u) << 32;
                low |= Mask((tail_key >> BIT) & 1u) << 32;
            }
            Mask three = candidates & high & low;
            Mask two = candidates & high & ~low;
            Mask one = candidates & ~high & low;
            uint32_t packed = rank_mask_count(three) | (rank_mask_count(two) << 16);
            uint32_t warp_packed = __reduce_add_sync(0xffffffffu, packed);
            uint32_t warp_one = __reduce_add_sync(0xffffffffu, rank_mask_count(one));
            uint32_t packed_total = warp_packed, c1 = warp_one;
            if constexpr (WARPS > 1) {
                constexpr bool PAIRED = FIXED_STEPS && !PIPELINE && WARPS >= 24;
                if (lane == 0) {
                    if constexpr (PAIRED) {
                        store_shared_pair(smem.paired_counts + warp, warp_packed, warp_one);
                    } else {
                        smem.counts[buffer][warp] = warp_packed;
                        smem.counts_one[buffer][warp] = warp_one;
                    }
                }
                __syncthreads();
                uint2 lane_counts{};
                if (lane < WARPS) {
                    if constexpr (PAIRED) {
                        lane_counts = load_shared_pair(smem.paired_counts + lane);
                    } else {
                        lane_counts = {smem.counts[buffer][lane], smem.counts_one[buffer][lane]};
                    }
                }
                packed_total = __reduce_add_sync(0xffffffffu, lane_counts.x);
                c1 = __reduce_add_sync(0xffffffffu, lane_counts.y);
                if constexpr (!PIPELINE) __syncthreads();
            }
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
            if (EARLY_FINISH && total_candidates == remaining) {
                accepted |= candidates;
                candidates = 0;
                remaining = 0;
            }
        }
        if constexpr (TINY_INTERVAL && BIT == 24) {
            if (remaining && total_candidates <= 32) {
                constexpr uint32_t threads = WARPS * 32;
                const uint32_t tid = warp * 32 + lane;
                uint32_t lo = 0xffffffffu, hi = 0u;
                // The rank counts have established the complete interval.
                // Reread only its members to skip identical key bits.
                for (uint32_t mask = candidates; mask; mask &= mask - 1) {
                    const uint32_t j = __ffs(mask) - 1;
                    const uint32_t col = (j / 4 * threads + tid) * 4 + j % 4;
                    const uint32_t key = canonical_key_from_bits(input[col]);
                    lo = min(lo, key);
                    hi = max(hi, key);
                }
                const uint2 bounds = reduce_key_bounds(smem, lo, hi, warp, lane);
                if (bounds.x == bounds.y) return;
                first_bit = 31 - __clz(bounds.x ^ bounds.y);
            }
        }
        if constexpr (BIT > 0)
            select_digit<BIT - 2, WARPS, FIXED_STEPS, PIPELINE, EARLY_FINISH, TINY_INTERVAL>(
                planes, smem, first_bit, warp, lane, candidates, accepted, remaining, total_candidates, input, tail_key);
    }
}

struct SelectedMask {
    uint32_t mask;
    uint32_t offset;
};

template<bool SYNC_AFTER = true, size_t WARPS>
__device__ __forceinline__ SelectedMask pack_selected_mask(
    uint32_t (&warp_cnt)[WARPS], uint32_t accepted, uint32_t ties, uint32_t k) {
    const auto prefix = topk_select_common::block_prefix<SYNC_AFTER>(
        warp_cnt, (__popc(accepted) << 16) | __popc(ties));
    const uint32_t budget = k - (prefix.total >> 16);
    const uint32_t prior_ties = min(budget, prefix.exclusive & 0xffffu);
    const uint32_t extra = min(budget - prior_ties, uint32_t(__popc(ties)));
    for (uint32_t i = 0; i < extra; ++i) {
        accepted |= ties & (0u - ties);
        ties &= ties - 1;
    }
    return {accepted, (prefix.exclusive >> 16) + prior_ties};
}

template<uint32_t WARPS, bool SELECT_TRANSPOSE = false, bool BYTE_PERMUTE = false,
         bool FIXED_STEPS = false, bool PIPELINE = false, bool SYNC_AFTER = true>
__device__ __forceinline__ SelectedMask select_topk_bitplane(
    uint32_t (&planes)[32], RowShared<WARPS, PIPELINE>& scratch,
    uint32_t candidates, uint32_t count, uint32_t k,
    uint32_t lo, uint32_t hi, uint32_t warp, uint32_t lane) {
    const uint2 bounds = reduce_key_bounds(scratch, lo, hi, warp, lane);
    uint32_t accepted = 0, remaining = k, population = count;
    if (bounds.x != bounds.y) {
        transpose_radix_keys<SELECT_TRANSPOSE, BYTE_PERMUTE>(planes);
        select_digit<30, WARPS, FIXED_STEPS, PIPELINE, true, false>(
            planes, scratch, 31 - __clz(bounds.x ^ bounds.y), warp, lane,
            candidates, accepted, remaining, population, nullptr, 0);
        if constexpr (PIPELINE && WARPS > 1) __syncthreads();
    }
    return pack_selected_mask<SYNC_AFTER>(scratch.counts[0], accepted, candidates, k);
}

}  // namespace topk_select_fp32
