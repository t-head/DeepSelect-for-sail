#pragma once

#include "../topk_arch_traits.cuh"

#include <cassert>
#include <stdexcept>

#include "structs.h"
#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"

namespace topk_select_fp32 {
namespace {

__global__ __launch_bounds__(128) void short_identity(TopkSelectArgs args) {
    constexpr uint32_t WARPS = 4;
    const uint32_t row = blockIdx.x * WARPS + threadIdx.x / 32;
    if (row >= args.batch_size) return;
    const auto end = uint32_t(args.end_ptr[row]);
    if (end > args.vocab_size) {
        if ((threadIdx.x & 31u) == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    write_short_row_warp<int32_t, true, true>(args, row, end);
}

__global__ __launch_bounds__(256) void short_identity_cta(TopkSelectArgs args) {
    const uint32_t row = blockIdx.x;
    const auto end = uint32_t(args.end_ptr[row]);
    if (end > args.vocab_size) {
        if (threadIdx.x == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* output = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    uint32_t magnitude = 0;
    const uint32_t full_vectors = reinterpret_cast<uintptr_t>(input) % 16 == 0 ? end / 4 : 0;
    for (uint32_t i = threadIdx.x; i < full_vectors; i += blockDim.x) {
        const uint4 values = reinterpret_cast<const uint4*>(input)[i];
        magnitude = max(magnitude, max(max(values.x & 0x7fffffffu, values.y & 0x7fffffffu),
                                       max(values.z & 0x7fffffffu, values.w & 0x7fffffffu)));
    }
    for (uint32_t i = full_vectors * 4 + threadIdx.x; i < end; i += blockDim.x)
        magnitude = max(magnitude, input[i] & 0x7fffffffu);
    if (__syncthreads_or(magnitude > 0x7f800000u)) {
        if (threadIdx.x == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
        return;
    }
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    if (reinterpret_cast<uintptr_t>(output) % 16 == 0 && (args.topk & 3u) == 0u) {
        const uint32_t kept = min(end, args.topk);
        const uint32_t full_out = kept >> 2;
        const uint32_t total_out = args.topk >> 2;
        const int32_t fill = args.idx_oob_fill_value;
        const uint32_t off_bits = uint32_t(offset);
        auto* vec_out = reinterpret_cast<int4*>(output);
        for (uint32_t v = threadIdx.x; v < total_out; v += blockDim.x) {
            if (v < full_out) {
                const uint32_t first = (v << 2) + off_bits;
                vec_out[v] = {int32_t(first), int32_t(first + 1u), int32_t(first + 2u), int32_t(first + 3u)};
            } else if (v == full_out && (kept & 3u)) {
                const uint32_t tail = kept & 3u;
                const uint32_t first = (v << 2) + off_bits;
                vec_out[v] = {int32_t(first),
                              tail >= 2u ? int32_t(first + 1u) : fill,
                              tail == 3u ? int32_t(first + 2u) : fill,
                              fill};
            } else {
                vec_out[v] = {fill, fill, fill, fill};
            }
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < args.topk; i += blockDim.x) {
        output[i] = i < end ? int32_t(i + uint32_t(offset)) : args.idx_oob_fill_value;
    }
}

template<typename Index, uint32_t CAPACITY, uint32_t THREADS = (CAPACITY <= 8192 ? 256 : 512),
         bool SKIP_LONG = false, bool FIXED_STEPS = false, bool PIPELINE = false, bool MERGE_PARTIAL = false, bool WRITE_PARTIAL = false,
         bool SINGLE_TAIL = false, bool RAW_LOW_WAVE = false>
__device__ __forceinline__ void bounded_topk_body(TopkSelectArgs args, uint32_t block = blockIdx.x,
                                                 RowLengthWindow window = RowLengthWindow::all()) {
    constexpr uint32_t WARPS = THREADS / 32;
    constexpr uint32_t ITEMS = CAPACITY / THREADS;
    static_assert(ITEMS <= 32);
    // The four-warp short tiles pad each thread's keys to 32 planes.
    constexpr bool TRANSPOSE = ITEMS >= 16 &&
        (ITEMS % 16 == 0 || WARPS == 1 || (THREADS == 128 && CAPACITY > 2048 && CAPACITY <= 3072));
    static_assert(!FIXED_STEPS || TRANSPOSE);
    static_assert(!(MERGE_PARTIAL && WRITE_PARTIAL));
    static_assert((!MERGE_PARTIAL && !WRITE_PARTIAL) || FIXED_STEPS);
    static_assert(!SINGLE_TAIL || (CAPACITY == 8192 && THREADS == 256 && FIXED_STEPS &&
                                  !PIPELINE && !MERGE_PARTIAL && !WRITE_PARTIAL));
    static_assert(WARPS > 1 || (FIXED_STEPS && SKIP_LONG && !PIPELINE &&
                                  !MERGE_PARTIAL && !WRITE_PARTIAL && !SINGLE_TAIL));
    using RankMask = std::conditional_t<SINGLE_TAIL, uint64_t, uint32_t>;
    __shared__ RowShared<WARPS, PIPELINE> smem;
    const uint32_t row = WRITE_PARTIAL ? block / args.ppu_split_count : block;
    const uint32_t tid = WARPS == 1 ? threadIdx.x & 31u : threadIdx.x;
    const uint32_t warp = tid / 32, lane = tid & 31u;
    int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
    if (end < 0 || uint32_t(end) > args.vocab_size) {
        if (tid == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    if (!window.contains(uint32_t(end))) return;
    uint32_t length = end, first = 0;
    uint64_t* partial_out = nullptr;
    if constexpr (WRITE_PARTIAL) {
        const uint32_t splits = args.ppu_split_count;
        const uint32_t segment = ((args.vocab_size + splits - 1) / splits + 511u) & ~511u;
        first = min((block % splits) * segment, length);
        length = min(segment, length - first);
        partial_out = static_cast<uint64_t*>(args.ppu_workspace) + uint64_t(block) * args.topk;
    }
    if constexpr (SKIP_LONG) {
        if (!RowLengthWindow::up_to(CAPACITY + (SINGLE_TAIL ? THREADS : 0)).contains(length)) return;
    }
    auto input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch + first;
    auto output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    constexpr bool VARIABLE_PARTIAL = MERGE_PARTIAL;
    const uint64_t* partial = nullptr;
    uint32_t partial_len = CAPACITY;
    if constexpr (MERGE_PARTIAL) {
        partial_len = VARIABLE_PARTIAL ? args.ppu_split_count * args.topk : CAPACITY;
        partial = static_cast<const uint64_t*>(args.ppu_workspace) + uint64_t(row) * partial_len;
    }
    const auto write_nan = [&]() {
        if (tid == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
    };
    constexpr uint64_t invalid = uint32_t(INT_MAX);
    constexpr uint64_t nan_sentinel = uint64_t(0xffffffffu) << 32;
    if constexpr (WRITE_PARTIAL) {
        // A short segment contributes each valid word to the merge.
        if (length <= args.topk) {
            bool have_nan = false;
            for (uint32_t i = tid; i < args.topk; i += THREADS) {
                const uint32_t bits = i < length ? input[i] : 0u;
                have_nan |= i < length && topk_select_common::is_nan_bits(bits);
                partial_out[i] = i < length ? (uint64_t(canonical_key_from_bits(bits)) << 32) | (first + i) : invalid;
            }
            if (__syncthreads_or(have_nan) && tid == 0)
                partial_out[0] = nan_sentinel;
            return;
        }
    }
    constexpr bool CHECK_SHORT_FIRST = FIXED_STEPS && !WRITE_PARTIAL && !MERGE_PARTIAL;
    if constexpr (CHECK_SHORT_FIRST) {
        if (length <= args.topk) {
            if constexpr (WARPS == 1) {
                write_short_row_warp<Index, false, true>(args, row, length);
            } else {
                bool have_nan = false;
                for (uint32_t i = tid; i < length; i += THREADS)
                    have_nan |= topk_select_common::is_nan_bits(input[i]);
                if (__syncthreads_or(have_nan)) write_nan();
                else write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
            }
            return;
        }
    }
    constexpr bool RANGE_TILE = (CAPACITY == 8192 && THREADS == 256) ||
                                (CAPACITY == 16384 && THREADS == 1024);
    constexpr bool KNOW_KEY_RANGE = FIXED_STEPS && PIPELINE && RANGE_TILE &&
                                    !MERGE_PARTIAL && !WRITE_PARTIAL && !RAW_LOW_WAVE;
    constexpr bool STRIPED_RAW_TILE = !KNOW_KEY_RANGE &&
        ((!PIPELINE && ((ITEMS == 32 && (CAPACITY == 8192 || CAPACITY == 16384 || CAPACITY == 32768 ||
                                         (WARPS == 1 && CAPACITY == 1024))) ||
                        (ITEMS == 16 && (CAPACITY == 4096 || CAPACITY == 8192 || CAPACITY == 16384)))) ||
         (PIPELINE && !MERGE_PARTIAL && !WRITE_PARTIAL &&
          ((ITEMS == 32 && (CAPACITY == 4096 || CAPACITY == 8192 || CAPACITY == 16384 || CAPACITY == 32768)) ||
           (ITEMS == 16 && (CAPACITY == 2048 || CAPACITY == 4096 || CAPACITY == 16384)))));
    constexpr bool RAW_BITPLANES = FIXED_STEPS &&
        (MERGE_PARTIAL ? (ITEMS == 16 || ITEMS == 32) :
         WRITE_PARTIAL ? ((ITEMS == 16 && CAPACITY >= 4096) || (ITEMS == 32 && CAPACITY >= 8192)) :
         RAW_LOW_WAVE || STRIPED_RAW_TILE);
    static_assert(!RAW_BITPLANES || (TRANSPOSE && !KNOW_KEY_RANGE));
    static_assert(!WRITE_PARTIAL || RAW_BITPLANES);
    constexpr bool PACKED_COLUMNS = KNOW_KEY_RANGE || RAW_LOW_WAVE || (WRITE_PARTIAL && RAW_BITPLANES);
    constexpr bool PACKED_PAIRS = MERGE_PARTIAL && RAW_BITPLANES;
    const auto column = [&](uint32_t item) {
        if constexpr (SINGLE_TAIL) {
            if (item == ITEMS) return CAPACITY + tid;
        }
        if constexpr (PACKED_COLUMNS) return (item / 4 * THREADS + tid) * 4 + item % 4;
        if constexpr (PACKED_PAIRS) return (item / 2 * THREADS + tid) * 2 + (item & 1u);
        return item * THREADS + tid;
    };
    uint32_t keys[TRANSPOSE ? 32 : ITEMS]{};
    RankMask valid_keys = 0;
    uint32_t tail_key = 0;
    bool have_nan = false;
    if constexpr (SINGLE_TAIL) {
        const uint32_t col = CAPACITY + tid;
        if (col < length) {
            const uint32_t bits = input[col];
            have_nan = topk_select_common::is_nan_bits(bits);
            tail_key = canonical_key_from_bits(bits);
            valid_keys = RankMask(1) << 32;
        }
    }
    uint32_t lower = 0xffffffffu, upper = 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
    const bool aligned_pairs = (reinterpret_cast<uintptr_t>(partial) & 15u) == 0;
    uint4 tile{};
    #pragma unroll
    for (uint32_t j = 0; j < ITEMS; ++j) {
        const uint32_t i = column(j);
        if constexpr (MERGE_PARTIAL) {
            if constexpr (PACKED_PAIRS) {
                if ((j & 1u) == 0u) {
                    if (!VARIABLE_PARTIAL || i + 1u < partial_len) {
                        if (aligned_pairs)
                            tile = *reinterpret_cast<const uint4*>(partial + i);
                        else {
                            const uint64_t p0 = partial[i], p1 = partial[i + 1u];
                            tile = {uint32_t(p0), uint32_t(p0 >> 32), uint32_t(p1), uint32_t(p1 >> 32)};
                        }
                    } else if (i < partial_len) {
                        const uint64_t p0 = partial[i];
                        tile = {uint32_t(p0), uint32_t(p0 >> 32), uint32_t(INT_MAX), 0u};
                    } else {
                        tile = {uint32_t(INT_MAX), 0u, uint32_t(INT_MAX), 0u};
                    }
                }
                const uint32_t lo32 = (j & 1u) == 0u ? tile.x : tile.z;
                const uint32_t hi32 = (j & 1u) == 0u ? tile.y : tile.w;
                const bool valid = lo32 != uint32_t(INT_MAX);
                have_nan |= valid && (hi32 == 0xffffffffu);
                keys[j] = valid ? hi32 : 0u;
                valid_keys |= uint32_t(valid) << j;
                if (valid) {
                    lower = min(lower, hi32);
                    upper = max(upper, hi32);
                }
            } else {
                const uint64_t pair = (!VARIABLE_PARTIAL || i < partial_len) ? partial[i] : invalid;
                const uint32_t key = uint32_t(pair >> 32);
                const bool valid = uint32_t(pair) != uint32_t(INT_MAX);
                have_nan |= valid && (key == 0xffffffffu);
                keys[j] = valid ? key : 0u;
                valid_keys |= uint32_t(valid) << j;
                if (valid) {
                    lower = min(lower, key);
                    upper = max(upper, key);
                }
            }
        } else {
            uint32_t bits;
            if constexpr (PACKED_COLUMNS) {
                if (j % 4 == 0) {
                    if (i >= length)
                        tile = {0u, 0u, 0u, 0u};
                    else if (aligned && i + 3 < length)
                        tile = *reinterpret_cast<const uint4*>(input + i);
                    else
                        tile = {input[i], i + 1 < length ? input[i + 1] : 0u,
                                i + 2 < length ? input[i + 2] : 0u, i + 3 < length ? input[i + 3] : 0u};
                }
                const uint32_t values[4] = {tile.x, tile.y, tile.z, tile.w};
                bits = values[j % 4];
            } else {
                bits = i < length ? input[i] : 0;
            }
            if constexpr (RAW_BITPLANES) {
                keys[j] = bits;
            } else {
                const uint32_t key = canonical_key_from_bits(bits);
                keys[j] = i < length ? key : 0;
                if constexpr (KNOW_KEY_RANGE) {
                    lower = min(lower, i < length ? key : 0xffffffffu);
                    upper = max(upper, keys[j]);
                } else {
                    have_nan |= i < length && topk_select_common::is_nan_bits(bits);
                }
            }
        }
    }
    if constexpr (RAW_BITPLANES) {
        transpose_radix_keys<true, true>(keys);
        if constexpr (!MERGE_PARTIAL) {
            uint32_t mantissa = 0, exponent = 0, saturated_exponent = 0xffffffffu;
            #pragma unroll
            for (uint32_t bit = 0; bit < 23; ++bit) mantissa |= keys[bit];
            #pragma unroll
            for (uint32_t bit = 23; bit < 31; ++bit) {
                exponent |= keys[bit];
                saturated_exponent &= keys[bit];
            }
            have_nan |= (saturated_exponent & mantissa) != 0;
            // Fold all negative nonzero slots in parallel and canonicalize -0.
            const uint32_t negative = keys[31] & (exponent | mantissa);
            #pragma unroll
            for (uint32_t bit = 0; bit < 31; ++bit) keys[bit] ^= negative;
            keys[31] = ~negative;
        }
    }
    bool row_has_nan;
    if constexpr (KNOW_KEY_RANGE) {
        const uint32_t warp_lower = __reduce_min_sync(0xffffffffu, lower);
        const uint32_t warp_upper = __reduce_max_sync(0xffffffffu, upper);
        if (lane == 0) {
            smem.minima[warp] = warp_lower;
            smem.maxima[warp] = warp_upper;
        }
        __syncthreads();
        lower = __reduce_min_sync(0xffffffffu, lane < WARPS ? smem.minima[lane] : 0xffffffffu);
        upper = __reduce_max_sync(0xffffffffu, lane < WARPS ? smem.maxima[lane] : 0u);
        // The exact ordered range covers every valid key. NaN keys lie
        // strictly outside the ordered range of signed infinities.
        row_has_nan = lower < 0x007fffffu || upper > 0xff800000u;
    } else if constexpr (WARPS == 1) {
        row_has_nan = __any_sync(0xffffffffu, have_nan);
    } else {
        row_has_nan = __syncthreads_or(have_nan);
    }
    if (row_has_nan) {
        if constexpr (WRITE_PARTIAL) {
            for (uint32_t i = tid; i < args.topk; i += THREADS)
                partial_out[i] = i == 0 ? nan_sentinel : invalid;
        } else {
            write_nan();
        }
        return;
    }
    if constexpr (!CHECK_SHORT_FIRST && !WRITE_PARTIAL) {
        if (length <= args.topk) {
            write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
            return;
        }
    }

    if constexpr (KNOW_KEY_RANGE) {
        // A zero-bit rank interval has the first k valid indices as a
        // valid answer. Other rows start at the first differing bit.
        if (lower == upper) {
            write_short_indices<Index, THREADS>(output, args.topk, args.topk, offset, args.idx_oob_fill_value);
            return;
        }
    }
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
    RankMask greater = 0, equal = 0;
    uint32_t gt = 0, eq = 0;
    bool used_radix = false;
    if constexpr (TRANSPOSE) {
        if (FIXED_STEPS || __clz(lower ^ upper) <= 8) {
            RankMask candidates = valid_keys;
            if constexpr (RAW_BITPLANES && !MERGE_PARTIAL) {
                uint32_t active;
                if constexpr (PACKED_COLUMNS) {
                    constexpr uint32_t stride = 4 * THREADS;
                    const uint32_t remaining = length > tid * 4 ? length - tid * 4 : 0u;
                    active = min(ITEMS, remaining / stride * 4 + min(remaining % stride, 4u));
                } else {
                    active = min(ITEMS, (length + THREADS - 1u - tid) / THREADS);
                }
                candidates |= active ? 0xffffffffu >> (32u - active) : 0u;
            } else if constexpr (!MERGE_PARTIAL) {
                #pragma unroll
                for (uint32_t j = 0; j < ITEMS; ++j)
                    candidates |= uint32_t(column(j) < length) << j;
            }
            int first_bit = FIXED_STEPS && !KNOW_KEY_RANGE ? 31 : 31 - __clz(lower ^ upper);
            if constexpr (!RAW_BITPLANES) {
                if constexpr (FIXED_STEPS && MERGE_PARTIAL)
                    transpose_radix_keys<true, true>(keys);
                else
                    transpose_radix_keys<FIXED_STEPS && !MERGE_PARTIAL && !WRITE_PARTIAL && CAPACITY >= 8192>(keys);
            }
            RankMask accepted = 0;
            uint32_t remaining = args.topk, total_candidates = length;
            if constexpr (MERGE_PARTIAL) {
                const uint32_t warp_lo = __reduce_min_sync(0xffffffffu, lower);
                const uint32_t warp_hi = __reduce_max_sync(0xffffffffu, upper);
                const uint32_t warp_cnt = __reduce_add_sync(0xffffffffu, rank_mask_count(candidates));
                if (lane == 0) {
                    smem.minima[warp] = warp_lo;
                    smem.maxima[warp] = warp_hi;
                    smem.counts[0][warp] = warp_cnt;
                }
                __syncthreads();
                lower = __reduce_min_sync(0xffffffffu, lane < WARPS ? smem.minima[lane] : 0xffffffffu);
                upper = __reduce_max_sync(0xffffffffu, lane < WARPS ? smem.maxima[lane] : 0u);
                total_candidates = __reduce_add_sync(0xffffffffu, lane < WARPS ? smem.counts[0][lane] : 0u);
                __syncthreads();
                first_bit = (lower == upper) ? -1 : (31 - __clz(lower ^ upper));
            }
            select_digit<30, WARPS, FIXED_STEPS, PIPELINE, true, KNOW_KEY_RANGE>(
                keys, smem, first_bit, warp, lane, candidates, accepted, remaining, total_candidates, input, tail_key);
            greater = accepted;
            equal = candidates;
            gt = rank_mask_count(accepted);
            eq = rank_mask_count(candidates);
            used_radix = true;
        }
    }
    if (WARPS > 1 && !used_radix) {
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
            bool valid = column(j) < length;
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
    const uint32_t warp_total = __reduce_add_sync(0xffffffffu, packed);
    if constexpr (WARPS > 1) {
        if (lane == 0) smem.counts[0][warp] = warp_total;
    }
    uint32_t preceding = warp_level_exclusive_prefix_sum(packed);
    uint32_t total = warp_total;
    if constexpr (WARPS > 1) {
        __syncthreads();
        const uint32_t lane_total = lane < WARPS ? smem.counts[0][lane] : 0;
        preceding += __reduce_add_sync(0xffffffffu, lane < warp ? lane_total : 0);
        total = __reduce_add_sync(0xffffffffu, lane_total);
    }
    uint32_t needed = args.topk - (total >> 16);
    uint32_t eq_before = preceding & 65535;
    uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0;
    uint32_t out = (preceding >> 16) + min(eq_before, needed);
    RankMask ties = equal;
    if (rank_mask_count(ties) > quota) {
        RankMask retained = 0;
        for (uint32_t j = 0; j < quota; ++j) {
            retained |= ties & (0u - ties);
            ties &= ties - 1;
        }
        ties = retained;
    }
    RankMask selected = greater | ties;
    while (selected) {
        const uint32_t j = rank_mask_first(selected);
        selected &= selected - 1;
        const uint32_t i = column(j);
        if constexpr (WRITE_PARTIAL)
            partial_out[out++] = (uint64_t(canonical_key_from_bits(input[i])) << 32) | (first + i);
        else if constexpr (MERGE_PARTIAL)
            output[out++] = Index(uint32_t(partial[i])) + offset;
        else
            output[out++] = Index(i) + offset;
    }
}

template<typename Index, uint32_t THREADS>
__device__ __forceinline__ bool write_bounded_short_groups(const TopkSelectArgs& args, uint32_t block = blockIdx.x) {
    constexpr uint32_t ROWS_PER_GROUP = THREADS / 32;
    if (args.end_ptr && uint32_t(args.end_ptr[block]) <= args.topk &&
        reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
        args.stride_output_index_batch % 4 == 0) {
        const uint32_t first = block / ROWS_PER_GROUP * ROWS_PER_GROUP;
        const uint32_t lane = threadIdx.x & 31u, check = first + lane;
        const bool has_long = lane < ROWS_PER_GROUP && check < args.batch_size &&
                              uint32_t(args.end_ptr[check]) > args.topk;
        if (!__any_sync(0xffffffffu, has_long)) {
            if (block == first) {
                const uint32_t row = first + threadIdx.x / 32;
                if (row < args.batch_size) write_short_row_warp<Index>(args, row, args.end_ptr[row]);
            }
            return true;
        }
    }
    return false;
}

template<typename Index, BoundedRegisterSpec Spec>
__global__ PPU_FP32_LAUNCH_BOUNDS(Spec.threads, 2)
void bounded_topk_kernel(TopkSelectArgs args, uint32_t last_length) {
    constexpr auto CAPACITY = Spec.capacity, THREADS = Spec.threads;
    constexpr bool SKIP_LONG = Spec.skip_long, FIXED_STEPS = Spec.fixed_steps, PIPELINE = Spec.pipeline;
    constexpr bool MERGE_PARTIAL = Spec.merge_partial, WRITE_PARTIAL = Spec.write_partial;
    constexpr bool SINGLE_TAIL = Spec.single_tail;
    constexpr bool RAW_LOW_WAVE = Spec.raw_low_wave, GROUP_SHORT = Spec.group_short;
    if constexpr (SINGLE_TAIL) {
        const int end = args.end_ptr ? args.end_ptr[blockIdx.x] : int(args.vocab_size);
        if (!valid_row_length(end, args.vocab_size)) return;
        const uint32_t length = end;
        if (last_length) {
            if (!RowLengthWindow::above(last_length).contains(length)) return;
        } else if (write_bounded_short_groups<Index, THREADS>(args)) {
            return;
        }
        if (length <= 8192u) {
            bounded_topk_body<Index, 8192, THREADS, true, true>(args);
        } else {
            bounded_topk_body<Index, 8192, THREADS, true, true, false, false, false, true>(args);
        }
        return;
    }
    const uint32_t row = blockIdx.x;
    if constexpr (RAW_LOW_WAVE && GROUP_SHORT) {
        if (write_bounded_short_groups<Index, THREADS>(args, row)) return;
    }
    if constexpr (SKIP_LONG) {
        const int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (!valid_row_length(end, args.vocab_size) ||
            !RowLengthWindow::up_to(last_length).contains(uint32_t(end))) return;
    }
    if constexpr (SKIP_LONG && FIXED_STEPS && CAPACITY == 8192) {
        if (write_bounded_short_groups<Index, THREADS>(args)) return;
    }
    if constexpr (!RAW_LOW_WAVE && FIXED_STEPS && !MERGE_PARTIAL && !WRITE_PARTIAL &&
                  CAPACITY >= 32768 && CAPACITY / THREADS == 32) {
        // The CTA still owns the entire row. Stripes past the effective end
        // need neither a load nor a register in the smaller tile.
        const int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
        if (valid_row_length(end, args.vocab_size) && uint32_t(end) <= CAPACITY / 2) {
            bounded_topk_body<Index, CAPACITY / 2, THREADS, SKIP_LONG, FIXED_STEPS,
                              PIPELINE, MERGE_PARTIAL, WRITE_PARTIAL>(args, row);
            return;
        }
    }
    bounded_topk_body<Index, CAPACITY, THREADS, SKIP_LONG, FIXED_STEPS, PIPELINE, MERGE_PARTIAL,
                      WRITE_PARTIAL, false, RAW_LOW_WAVE>(args, row);
}

constexpr uint32_t K512_SHORT_SUBSET_CAPACITY = 1024;

template<uint32_t CAPACITY, uint32_t THREADS, bool MERGE>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, (THREADS == 1024 && (MERGE || CAPACITY >= 32768)) ? 1 : 2)
void bounded_split_with_short_rows(TopkSelectArgs args) {
    const uint32_t row = MERGE ? blockIdx.x : blockIdx.x / args.ppu_split_count;
    const uint32_t length = args.end_ptr[row];
    if (length <= args.topk) {
        if constexpr (MERGE) {
            if (threadIdx.x < 32) write_short_row_warp<int32_t>(args, row, length);
        }
        return;
    }
    bounded_topk_body<int32_t, CAPACITY, THREADS, false, true, true, MERGE, !MERGE>(args);
}

__global__ PPU_FP32_LAUNCH_BOUNDS(256, 2)
void bounded_k512_short_subset(TopkSelectArgs args, uint32_t split) {
    const uint32_t row = blockIdx.x * K512_SHORT_ROWS_PER_CTA + threadIdx.x / 32;
    if (row >= args.batch_size) return;
    const int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
    if (end < 0 || uint32_t(end) > args.vocab_size) {
        if ((threadIdx.x & 31u) == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    if (RowLengthWindow::up_to(split).contains(uint32_t(end)))
        bounded_topk_body<int32_t, K512_SHORT_SUBSET_CAPACITY, 32, true, true, false>(args, row);
}

__global__ PPU_FP32_LAUNCH_BOUNDS(512, 2)
void bounded_k512_medium_rows(TopkSelectArgs args, uint32_t bounds) {
    const auto window = RowLengthWindow::unpack_short(bounds);
    const int end = args.end_ptr[blockIdx.x];
    if (!valid_row_length(end, args.vocab_size) || !window.contains(uint32_t(end))) return;
    if (window.min_inclusive <= args.topk && write_bounded_short_groups<int32_t, 512>(args)) return;
    if (uint32_t(end) <= 8192u) {
        bounded_topk_body<int32_t, 8192, 512, true, true, false, false,
                          false, false, true>(args);
    } else {
        bounded_topk_body<int32_t, 16384, 512, true, true, false, false,
                          false, false, true>(args);
    }
}

}  // namespace

}  // namespace topk_select_fp32
