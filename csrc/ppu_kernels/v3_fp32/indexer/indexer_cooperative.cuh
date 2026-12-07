// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "indexer_stream_exact.cuh"
#include "indexer_speculative.cuh"

namespace indexer {
namespace detail {

template <uint32_t THREADS>
union SplitWorkUnion {
    Shared<THREADS> s;
    StreamingHistogram<THREADS> hist;
};

// The first coarse digit saturates negative and positive extremes. Refine only
// those two bins, using the original sample registers and rank.
template <uint32_t THREADS, unsigned ITEMS>
__device__ __forceinline__ unsigned refine_saturated_sample(
    Shared<THREADS>& s, const unsigned (&raw)[ITEMS], unsigned samples, unsigned wanted_bin, unsigned rank, int last_shift,
    unsigned stop_equal = 1u
) {
    const unsigned t = threadIdx.x, lane = t & 31;
    unsigned keys[ITEMS];
    bool present[ITEMS];
#pragma unroll
    for (unsigned i = 0; i < ITEMS; ++i) {
        present[i] = t + i * THREADS < samples && coarse(raw[i]) == wanted_bin;
        keys[i] = ordered_key_from_bits(raw[i]);
    }
    unsigned prefix = 0, mask = 0;
    for (int shift = 24; shift >= last_shift; shift -= 8) {
        for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
        __syncthreads();
    #pragma unroll
        for (unsigned i = 0; i < ITEMS; ++i) {
            const bool valid = present[i] && (keys[i] & mask) == prefix;
            const unsigned bin = (keys[i] >> shift) & 255u;
            const unsigned peers = __match_any_sync(0xffffffffu, valid ? bin : 256u);
            if (valid && lane == unsigned(__ffs(peers) - 1)) {
                atomicAdd(&s.hist[bin], unsigned(__popc(peers)));
            }
        }
        __syncthreads();
        select_hist<THREADS, BINS>(s, rank);
        rank -= s.above;
        prefix |= s.threshold << shift;
        mask |= 255u << shift;
        const bool unique = s.equal == 1;
        const bool tight_bf16 = shift == 16 && last_shift == 0 && s.equal <= stop_equal;
        __syncthreads();
        if (unique) {
        #pragma unroll
            for (unsigned i = 0; i < ITEMS; ++i) {
                if (present[i] && (keys[i] & mask) == prefix) s.hist[0] = keys[i];
            }
            __syncthreads();
            return s.hist[0];
        }
        if (tight_bf16) return max(0x007fffffu, prefix);
    }
    // The lower edge is sufficient for candidate certification. Clamp
    // the lower edge of the negative extreme so a rounded key stays numeric.
    return last_shift ? max(0x007fffffu, prefix) : prefix;
}

template <uint32_t THREADS, bool RETRY = false, bool DENSE_MID_SAMPLE = false, bool HIGH_BATCH = false, bool SPLIT_KERNEL = false,
         bool COARSE_MID_FLOOR = false, bool OPEN_ZERO_MID_FLOOR = false,
         unsigned MAX_SAMPLES = 16384u>
__device__ __forceinline__ void sample_pivot_body(TopkSelectArgs a, Shared<THREADS>& s, bool overflow_retry,
                                                 unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32;
    unsigned t = threadIdx.x;
    auto meta = sample_meta(a, row);
    if (t == 0) { meta[0] = meta[1] = meta[2] = meta[3] = meta[4] = meta[5] = meta[6] = meta[7] = 0; s.nan = 0; }
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size || unsigned(end) <= a.topk) return;
    unsigned len = end, samples = min(len, len >= 262144 ? 8192u : len >= 131072 ? 4096u : len >= 65536 ? 1024u : 512u);
    // A split scan spans several CUs. Increase sample coverage when its
    // expected upper tail contains only a few dozen observations.
    if (a.ppu_split_count > 1 && len >= 65536) {
        const unsigned power = 32u - __clz(len - 1u);
        samples = max(samples, min(16384u, 1u << (power - 5u)));
    }
    const bool spread = !SPLIT_KERNEL && RETRY && a.topk == 2048 && a.ppu_split_count == 1 &&
                        samples <= 2048 && len >= 16384;
    if (spread) samples = max(samples, 2048u);
    if constexpr (DENSE_MID_SAMPLE) {
        if (a.topk == 2048 && len >= 32768 && len < 65536) samples = max(samples, 1024u);
        if (a.topk == 2048 && len >= 65536 && len < 131072) {
            // Keep at least one sample per 48 columns. Power-of-two counts
            // preserve the aligned, distributed vector loads below.
            const unsigned power = 32u - __clz((len - 1u) / 48u);
            samples = max(samples, 1u << power);
        }
    }
    if constexpr (MAX_SAMPLES < 16384u) samples = min(samples, MAX_SAMPLES);
    const bool pow2_samples = (samples & (samples - 1u)) == 0u;
    const unsigned sample_shift = pow2_samples ? (31u - __clz(samples)) : 0u;
    for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
    __syncthreads();
    auto x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    unsigned invalid = 0;
    constexpr unsigned ITEMS = MAX_SAMPLES / THREADS;
    unsigned raw[ITEMS];
    auto run_sample = [&](auto pos_fn) {
        const unsigned lane = t & 31u;
    #pragma unroll
        for (unsigned i = 0; i < ITEMS; ++i) {
            const unsigned j = t + i * THREADS;
            if constexpr (SPLIT_KERNEL) {
                const bool active = j < samples;
                const unsigned bits = active ? x[pos_fn(j)] : 0u;
                raw[i] = bits;
                const bool is_nan = active && is_nan_bits(bits);
                if (is_nan) invalid = 1u;
                const bool valid = active && !is_nan;
                const unsigned bin = valid ? coarse(bits) : BINS;
                const unsigned peers = __match_any_sync(0xffffffffu, bin);
                if (valid && lane == unsigned(__ffs(peers) - 1)) {
                    atomicAdd(&s.hist[bin], unsigned(__popc(peers)));
                }
            } else {
                raw[i] = 0;
                if (j >= samples) continue;
                const unsigned bits = x[pos_fn(j)];
                raw[i] = bits;
                if (is_nan_bits(bits)) invalid = 1;
                else atomicAdd(&s.hist[coarse(bits)], 1u);
            }
        }
    };
    if constexpr (SPLIT_KERNEL) {
        // Standalone split pivot: only compile 32-wide (default, zero overhead)
        // and 4-wide (ultra-wide B>=8, len>=512K) shift-only loops.
        const bool split_4wide = a.batch_size >= 8 && len >= 524288u && samples <= 16384u;
        if (!pow2_samples || samples == len) {
            run_sample([&](unsigned j) -> uint64_t { return j; });
        } else if (split_4wide) {
            const unsigned sh = sample_shift - 2u;
            run_sample([&](unsigned j) -> uint64_t {
                return (((uint64_t(j >> 2) * len) >> sh) & ~3ull) + (j & 3u);
            });
        } else {
            const unsigned sh = sample_shift - 5u;
            run_sample([&](unsigned j) -> uint64_t {
                return ((uint64_t(j >> 5) * len) >> sh) + (j & 31u);
            });
        }
    } else {
        const bool fused_4wide = !RETRY && !HIGH_BATCH && a.topk == 2048 && a.ppu_split_count == 1 && len >= 16384u;
        const bool fused_8wide = !RETRY && HIGH_BATCH && a.topk == 2048 && a.ppu_split_count == 1 && len >= 16384u;
        const bool use_4wide = spread || fused_4wide;
        if (!pow2_samples || samples == len) {
            run_sample([&](unsigned j) -> uint64_t { return j; });
        } else if (use_4wide) {
            const unsigned sh = sample_shift - 2u;
            run_sample([&](unsigned j) -> uint64_t {
                return (((uint64_t(j >> 2) * len) >> sh) & ~3ull) + (j & 3u);
            });
        } else if (fused_8wide) {
            const unsigned sh = sample_shift - 3u;
            run_sample([&](unsigned j) -> uint64_t {
                return (((uint64_t(j >> 3) * len) >> sh) & ~7ull) + (j & 7u);
            });
        } else {
            const unsigned sh = sample_shift - 5u;
            run_sample([&](unsigned j) -> uint64_t {
                return ((uint64_t(j >> 5) * len) >> sh) + (j & 31u);
            });
        }
    }
    if (__any_sync(0xffffffffu, invalid) && (t & 31) == 0) atomicOr(&s.nan, 1u);
    __syncthreads();
    if (s.nan) { if (t == 0) meta[2] = 1; return; }
    // A wider margin for split rows reduces the risk of an undersized candidate list.
    const unsigned rank_scale = RETRY ? (spread ? (overflow_retry ? 10u : 13u) : 16u) : (a.ppu_split_count > 1 ? 11u : 10u);
    const uint64_t denominator = uint64_t(len) * 8u;
    const unsigned tail = unsigned((uint64_t(a.topk) * samples * rank_scale + denominator - 1) / denominator);
    const unsigned guard = len < 65536 ? 4u : 8u;
    unsigned rank = min(samples, tail + guard);
    if constexpr (!RETRY) {
        if (a.topk == 2048 && a.ppu_split_count == 1 &&
            (rank <= s.hist[255] || rank > samples - s.hist[0])) {
            const unsigned sat_tail = unsigned((uint64_t(a.topk) * samples * 11u + denominator - 1) / denominator);
            rank = min(samples, sat_tail + guard);
        }
        if (a.topk == 2048 && a.batch_size >= 8 && a.ppu_split_count > 1 &&
            len >= 65536 && len <= 32u * samples &&
            rank > s.hist[255] && rank <= samples - s.hist[0]) {
            const unsigned dense_tail = unsigned((uint64_t(a.topk) * samples * 12u + denominator - 1) / denominator);
            const unsigned dense_rank = min(samples, dense_tail + guard);
            if (dense_rank > s.hist[255] && dense_rank <= samples - s.hist[0]) rank = dense_rank;
        }
    }
    unsigned wider_rank = 0;
    // Coarse bins already have a generous lower bound. Expand the sample
    // rank only if the original bin would require FP32 saturation refinement.
    if (a.ppu_split_count > 1) {
        const bool saturated = rank <= s.hist[255] || rank > samples - s.hist[0];
        // When sampling density is below one in 32, reserve a 2.0x rank margin
        // (and allow saturated refinement rather than pinning rank too tight)
        // so spatially correlated tails do not underflow below K.
        if (saturated || len > 32u * samples) {
            const bool sparse_split = SPLIT_KERNEL && len > 32u * samples;
            const unsigned widened_scale = saturated && len < 65536 ? 20u :
                (sparse_split ? 16u : (!RETRY && saturated && a.batch_size >= 8 ? 14u : 13u));
            const unsigned tail_wide = unsigned((uint64_t(a.topk) * samples * widened_scale + denominator - 1) / denominator);
            const unsigned widened = min(samples, tail_wide + guard);
            if (saturated || sparse_split || (widened > s.hist[255] && widened <= samples - s.hist[0])) rank = widened;
            if (!saturated && !sparse_split) {
                const unsigned tail_extra = unsigned((uint64_t(a.topk) * samples * 15u + denominator - 1) / denominator);
                wider_rank = min(samples, tail_extra + guard);
                if (wider_rank <= s.hist[255] || wider_rank > samples - s.hist[0]) wider_rank = 0;
            }
        }
    }
    select_hist<THREADS, BINS>(s, rank);
    // A dense sample neighbourhood can hide a much larger full-row candidate list.
    if (wider_rank) {
        const unsigned initial_bin = s.threshold;
        unsigned nearby = s.above;
    #pragma unroll
        for (unsigned d = 0; d < 8; ++d)
            if (d <= initial_bin) nearby += s.hist[initial_bin - d];
        if (nearby < wider_rank) {
            rank = wider_rank;
            select_hist<THREADS, BINS>(s, rank);
        }
    }
    const unsigned selected_bin = s.threshold;
    const unsigned rank_in_bin = rank - s.above;
    unsigned lower = coarse_bounds(selected_bin).x;
    const bool bin_overflow = !SPLIT_KERNEL && selected_bin > 0u && selected_bin < 255u && selected_bin != 128u &&
                              uint64_t(s.above + s.equal) * len > uint64_t(SAMPLE_CAP * 3u / 4u) * samples;
    if (selected_bin == 0 || selected_bin == 255 || bin_overflow) {
        __syncthreads();
        const bool coarse_floor = !bin_overflow && (COARSE_MID_FLOOR ||
                                  (a.ppu_split_count > 1 && !(a.batch_size >= 8 && len >= 524288u)));
        const int last_shift = coarse_floor ? 16 : 0;
        const unsigned stop_equal = max(1u, unsigned((uint64_t(1024u) * samples) / len));
        lower = refine_saturated_sample<THREADS>(s, raw, samples, selected_bin, rank_in_bin, last_shift, stop_equal);
    }
    if constexpr (OPEN_ZERO_MID_FLOOR) {
        // Try a positive floor when the sample includes keys above the zero bin.
        // The collector still checks the full candidate count and retries underfill.
        constexpr unsigned zero_bin = 128u;
        constexpr unsigned smallest_normal_key = 0x80800000u;
        if (selected_bin == zero_bin && s.above) lower = smallest_normal_key;
    }
    if constexpr (SPLIT_KERNEL && MAX_SAMPLES > 4096u) {
        const unsigned sample_above = s.above, sample_ties = s.equal;
        if (len > 65536u && selected_bin > 128u && selected_bin < 255u &&
            s.equal * 8u >= samples * 7u) {
            // A populated coarse bin can hide a narrow FP32 mantissa range.
            // Refine only the sample; the collect pass still certifies the rank.
            __syncthreads();
            lower = refine_saturated_sample<THREADS>(s, raw, samples, selected_bin, rank_in_bin, 0);
        }
        if (selected_bin == 128u && s.above) lower = 0x80000001u;
        if (len > 65536u && selected_bin == 128u && s.above &&
            uint64_t(2u) * s.above * len >= uint64_t(a.topk) * samples) {
            constexpr unsigned tiny_positive = 0x38800000u;
            unsigned best = 0, next = 0;
        #pragma unroll
            for (unsigned i = 0; i < ITEMS; ++i) {
                const unsigned bits = t + i * THREADS < samples ? raw[i] : 0u;
                if (bits > best && bits <= tiny_positive) {
                    next = best;
                    best = bits;
                } else if (bits < best && bits > next) {
                    next = bits;
                }
            }
            const unsigned lane = t & 31u, warp = t >> 5;
            const unsigned maximum = __reduce_max_sync(0xffffffffu, best);
            const unsigned second = __reduce_max_sync(0xffffffffu, best < maximum ? best : next);
            if (lane == 0) {
                s.warps[warp] = maximum;
                s.minimum[warp] = second;
            }
            __syncthreads();
            const unsigned first = lane < WARPS ? s.warps[lane] : 0u;
            const unsigned highest = __reduce_max_sync(0xffffffffu, first);
            const unsigned chosen = __reduce_max_sync(0xffffffffu,
                lane >= WARPS ? 0u : first < highest ? first : s.minimum[lane]);
            if (chosen) lower = ordered_key_from_bits(chosen);
            else lower = 0x80000001u;
        }
        if (len > a.topk && selected_bin > 128u && selected_bin < 255u && sample_above &&
            sample_ties >= max(rank, samples / 8u)) {
            // A witness may supply one tie if the complete split count
            // proves that exactly K - 1 scores are strictly higher.
            unsigned witness = 0xffffffffu;
        #pragma unroll
            for (unsigned i = 0; i < ITEMS; ++i) {
                const unsigned j = t + i * THREADS;
                if (j < samples && ordered_key_from_bits(raw[i]) == lower) witness = min(witness, j);
            }
            const unsigned lane = t & 31u;
            witness = __reduce_min_sync(0xffffffffu, witness);
            if (lane == 0) s.warps[t >> 5] = witness;
            __syncthreads();
            witness = __reduce_min_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0xffffffffu);
            if (t == 0 && witness != 0xffffffffu) {
                unsigned column = witness;
                if (pow2_samples && samples != len) {
                    if (a.batch_size >= 8 && len >= 524288u) {
                        const auto start = (uint64_t(witness >> 2) * len) >> (sample_shift - 2u);
                        column = unsigned(start & ~3ull) + (witness & 3u);
                    } else {
                        const auto start = (uint64_t(witness >> 5) * len) >> (sample_shift - 5u);
                        column = unsigned(start) + (witness & 31u);
                    }
                }
                meta[7] = SPLIT_BOUNDARY_WITNESS | column;
                ++lower;
            }
        }
    }
    if constexpr (SPLIT_KERNEL && MAX_SAMPLES == 4096u) {
        const unsigned sample_above = s.above, sample_ties = s.equal;
        if (len > 65536u && selected_bin > 128u && selected_bin < 255u &&
            s.equal * 8u >= samples * 7u) {
            // A populated coarse bin can hide a narrow FP32 mantissa range.
            // Refine only the sample; the collect pass still certifies the rank.
            __syncthreads();
            lower = refine_saturated_sample<THREADS>(s, raw, samples, selected_bin, rank_in_bin, 0);
        }
        // The full-row candidate count and exact recovery enforce the rank.
        constexpr unsigned zero_bin = 128u;
        constexpr unsigned smallest_normal_key = 0x80800000u;
        if (selected_bin == zero_bin && s.above) {
            lower = smallest_normal_key;
            if (uint64_t(2u) * s.above * len >= uint64_t(a.topk) * samples) {
                // Keep a margin below the tiny positive cluster's sampled maximum.
                // Every split still supplies its full candidate count and NaN state.
                constexpr unsigned tiny_positive = 0x38800000u;
                unsigned peak = 0;
            #pragma unroll
                for (unsigned i = 0; i < ITEMS; ++i) {
                    const unsigned bits = raw[i];
                    if (t + i * THREADS < samples && bits < tiny_positive) peak = max(peak, bits);
                }
                const unsigned lane = t & 31u;
                peak = __reduce_max_sync(0xffffffffu, peak);
                if (!lane) s.warps[t >> 5] = peak;
                __syncthreads();
                peak = __reduce_max_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0u);
                const unsigned floor = __float_as_uint(0.95f * __uint_as_float(peak));
                if (floor >= 0x00800000u) lower = ordered_key_from_bits(floor);
            }
        }
        if (selected_bin > 128u && selected_bin < 255u && sample_above && sample_ties >= rank) {
            // A sampled index at the old floor proves the maximum possible
            // rejected key after advancing the positive floor by one bit.
            unsigned witness = 0xffffffffu;
        #pragma unroll
            for (unsigned i = 0; i < ITEMS; ++i) {
                const unsigned j = t + i * THREADS;
                if (j < samples && ordered_key_from_bits(raw[i]) == lower) witness = min(witness, j);
            }
            const unsigned lane = t & 31u;
            witness = __reduce_min_sync(0xffffffffu, witness);
            if (lane == 0) s.warps[t >> 5] = witness;
            __syncthreads();
            witness = __reduce_min_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0xffffffffu);
            if (t == 0 && witness != 0xffffffffu) {
                unsigned column = witness;
                if (pow2_samples && samples != len) {
                    if (a.batch_size >= 8 && len >= 524288u) {
                        const auto start = (uint64_t(witness >> 2) * len) >> (sample_shift - 2u);
                        column = unsigned(start & ~3ull) + (witness & 3u);
                    } else {
                        const auto start = (uint64_t(witness >> 5) * len) >> (sample_shift - 5u);
                        column = unsigned(start) + (witness & 31u);
                    }
                }
                meta[7] = SPLIT_BOUNDARY_WITNESS | column;
                ++lower;
            }
        }
    }
    if (t == 0) meta[0] = lower;
}

template <uint32_t THREADS, unsigned MAX_SAMPLES = 16384u>
__device__ __forceinline__ void sample_pivot(TopkSelectArgs a) {
    __shared__ Shared<THREADS> s;
    sample_pivot_body<THREADS, false, false, false, true, false, false, MAX_SAMPLES>(a, s, false);
}

template <uint32_t THREADS, bool LOCAL, bool PAIRED_LOADS = false, bool SKIP_EMPTY_TILES = false,
         bool POSITIVE_ONLY = false, bool CERTIFY_SPLIT_BOUNDARY = false, bool PREFETCH_FOUR = false>
__device__ __forceinline__ void sample_collect_body(TopkSelectArgs a, unsigned row = blockIdx.x) {
    __shared__ unsigned counters[2];
    unsigned part = blockIdx.y, t = threadIdx.x;
    if constexpr (LOCAL) { if (t == 0) counters[0] = counters[1] = 0; __syncthreads(); }
    auto meta = sample_meta(a, row);
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size || unsigned(end) <= a.topk) return;
    unsigned len = end, lower = POSITIVE_ONLY ? 0u : meta[0], maximum_magnitude = 0;
    float low = __uint_as_float(lower & 0x80000000u ? lower ^ 0x80000000u : ~lower);
    auto x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    unsigned full = len / (THREADS * 4) * (THREADS * 4);
    unsigned base = part * THREADS * 4;
    const unsigned step = a.ppu_split_count * THREADS * 4;
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    auto in_range = [&](unsigned bits) {
        // The strict-positive floor excludes signed zero and preserves subnormals.
        if constexpr (POSITIVE_ONLY) return bits != 0 && bits <= 0x7f800000u;
        else return __uint_as_float(bits) >= low;
    };
    const auto candidate_mask = [&](uint4 v) {
        unsigned vals[4] = {v.x, v.y, v.z, v.w}, em = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            maximum_magnitude = max(maximum_magnitude, vals[j] & 0x7fffffffu);
            em |= unsigned(in_range(vals[j])) << j;
        }
        return em;
    };
    const auto collect = [&](uint4 v, unsigned first) {
        const unsigned em = candidate_mask(v);
        if constexpr (SKIP_EMPTY_TILES) {
            if (!__any_sync(0xffffffffu, em != 0)) return;
        }
        uint4 pos = reserve_sample(LOCAL ? counters + 1 : meta + 1, em);
        const unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned positions[4] = {pos.x,pos.y,pos.z,pos.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if ((em >> j) & 1) {
            unsigned dst = positions[j];
            if (dst < SAMPLE_CAP) { reinterpret_cast<uint2*>(meta + 8)[dst] = uint2{ordered_key_from_bits(vals[j]), first + j}; }
        }
    };
    if constexpr (PAIRED_LOADS) {
        static_assert(LOCAL || !PREFETCH_FOUR);
        // Offsetting by step keeps the second vector in this CTA's split.
        if (aligned) {
            if constexpr (PREFETCH_FOUR) {
                for (; base + 3 * step < full; base += 4 * step) {
                    const unsigned first = base + t * 4;
                    const unsigned second = first + step, third = second + step, fourth = third + step;
                    uint4 u{}, v{}, w{}, z{};
                    load_global_vectors(x + first, x + second, x + third, x + fourth, u, v, w, z);
                    collect(u, first);
                    collect(v, second);
                    collect(w, third);
                    collect(z, fourth);
                }
            }
            for (; base + step < full; base += 2 * step) {
                const unsigned first = base + t * 4, second = first + step;
                uint4 first_words{}, second_words{};
                // Issue both vectors before consuming either load result.
                load_global_pair(x + first, x + second, first_words, second_words);
                if constexpr (!CERTIFY_SPLIT_BOUNDARY) {
                    const unsigned first_mask = candidate_mask(first_words);
                    const unsigned second_mask = candidate_mask(second_words);
                    const unsigned count = __popc(first_mask) + __popc(second_mask);
                    if (!__any_sync(0xffffffffu, count)) continue;
                    const unsigned lane = t & 31u;
                    unsigned scan = count;
                #pragma unroll
                    for (unsigned offset = 1; offset < 32; offset *= 2) {
                        const unsigned previous = __shfl_up_sync(0xffffffffu, scan, offset);
                        if (lane >= offset) scan += previous;
                    }
                    unsigned start = 0;
                    if (lane == 31u) start = atomicAdd(LOCAL ? counters + 1 : meta + 1, scan);
                    unsigned position = __shfl_sync(0xffffffffu, start, 31) + scan - count;
                    auto* candidates = reinterpret_cast<uint2*>(meta + 8);
                    const auto append = [&](uint4 words, unsigned mask, unsigned column) {
                        const unsigned values[4] = {words.x, words.y, words.z, words.w};
                    #pragma unroll
                        for (unsigned j = 0; j < 4; ++j) if (mask & (1u << j)) {
                            if (position < SAMPLE_CAP)
                                candidates[position] = {ordered_key_from_bits(values[j]), column + j};
                            ++position;
                        }
                    };
                    append(first_words, first_mask, first);
                    append(second_words, second_mask, second);
                } else {
                    collect(first_words, first);
                    collect(second_words, second);
                }
            }
        }
    }
    for (; base < full; base += step) {
        const unsigned first = base + t * 4;
        uint4 v = aligned ? *reinterpret_cast<const uint4*>(x + first)
                          : uint4{x[first], x[first+1], x[first+2], x[first+3]};
        collect(v, first);
    }
    if (base < len) {
        unsigned first = base + t * 4;
        uint4 v = load4(x, first, len);
        unsigned vals[4] = {v.x, v.y, v.z, v.w}, em = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            maximum_magnitude = max(maximum_magnitude, vals[j] & 0x7fffffffu);
            em |= unsigned(first + j < len && in_range(vals[j])) << j;
        }
        uint4 pos = reserve_sample(LOCAL ? counters + 1 : meta + 1, em);
        unsigned positions[4] = {pos.x,pos.y,pos.z,pos.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if ((em >> j) & 1) {
            unsigned dst = positions[j];
            if (dst < SAMPLE_CAP) { reinterpret_cast<uint2*>(meta + 8)[dst] = uint2{ordered_key_from_bits(vals[j]), first + j}; }
        }
    }
    if (__any_sync(0xffffffffu, maximum_magnitude > 0x7f800000u) && (t & 31) == 0) atomicOr(meta + 2, 1u);
    if constexpr (LOCAL) {
        __syncthreads();
        if (t == 0) meta[1] = counters[1];
    } else {
        // Preserve all disjoint split observations until the finish launch.
        if (lower == 0x80000000u && __syncthreads_or(maximum_magnitude != 0u) && t == 0)
            atomicOr(meta + 7, 1u);
    }
}

template <uint32_t THREADS, typename Index, bool HANDLE_INVALID = true>
__device__ __forceinline__ void finish_certified_candidates(TopkSelectArgs a, Shared<THREADS>& s, unsigned count,
                                                         bool invalid, const uint2* pairs,
                                                         unsigned row = blockIdx.x) {
    if constexpr (HANDLE_INVALID) {
        if (invalid || !candidate_count_valid(count, a.topk, SAMPLE_CAP)) {
            exact_body<THREADS, Index>(a, s, row);
            return;
        }
    }
    if (!invalid && count == a.topk && pairs && !a.return_value && !a.sorted_value && !a.sorted_index) {
        auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        for (unsigned i = threadIdx.x; i < a.topk; i += THREADS)
            out[i] = Index(pairs[i].y) + offset;
        return;
    }
    if (count <= 4096) sample_select_direct<THREADS, Index, 4096>(a, s, count, pairs, row);
    else if (a.ppu_split_count > 1 && count <= 5120)
        sample_select_direct<THREADS, Index, 5120>(a, s, count, pairs, row);
    else sample_select_direct<THREADS, Index, 8192>(a, s, count, pairs, row);
}

template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void sample_finish_body(TopkSelectArgs a, Shared<THREADS>& s) {
    unsigned t = threadIdx.x, row = blockIdx.x;
    auto meta = sample_meta(a, row);
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    unsigned count = meta[1];
    const bool invalid = end < 0 || unsigned(end) > a.vocab_size || unsigned(end) <= a.topk || meta[2];
    finish_certified_candidates<THREADS, Index>(a, s, count, invalid, reinterpret_cast<const uint2*>(meta + 8));
}

template <uint32_t THREADS, bool LOCAL, bool CERTIFY_SPLIT_BOUNDARY = false>
__device__ __forceinline__ void sample_collect(TopkSelectArgs a) {
    sample_collect_body<THREADS, LOCAL, false, false, false, CERTIFY_SPLIT_BOUNDARY>(a);
}

template <uint32_t THREADS, typename Index>
__device__ void try_positive_candidates(TopkSelectArgs a, Shared<THREADS>& s) {
    const unsigned row = blockIdx.x;
    const int end = a.end_ptr[row];
    if (end <= 16384 || unsigned(end) > a.vocab_size) return;
    unsigned* meta = sample_meta(a, row);
    if (!threadIdx.x) {
        meta[2] = 0;
        *candidate_state(a, row) = 0;
    }
    __syncthreads();
    sample_collect_body<THREADS, true, true, true, true>(a);
    __syncthreads();
    const unsigned count = meta[1];
    if (meta[2] || !candidate_count_valid(count, a.topk, SAMPLE_CAP)) return;
    finish_certified_candidates<THREADS, Index>(a, s, count, false, reinterpret_cast<const uint2*>(meta + 8));
    if (!threadIdx.x) *candidate_state(a, row) = 1u;
}

template <uint32_t THREADS, typename Index, bool PAIRED_LOADS>
__device__ bool collect_positive_columns(TopkSelectArgs a, Shared<THREADS>& state, unsigned row,
                                                 unsigned length, unsigned* meta,
                                                 unsigned* recovery_flag, bool require_negative_floor) {
    constexpr unsigned capacity = 2 * SAMPLE_CAP;
    constexpr unsigned samples = 512, warps = samples / 32;
    constexpr unsigned near_zero = 0x38800000u, infinity = 0x7f800000u;
    __shared__ unsigned captured, first[warps], second[warps], negative_min[2], negative_second[2];
    const unsigned t = threadIdx.x, lane = t & 31u;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    if (t == 0) captured = 0;
    constexpr unsigned negative_range = 0x37800000u;
    if (t < 64) {
        const unsigned sample = scores[(uint64_t(length) * (2 * t + 1)) / 128u];
        const unsigned absolute = sample & 0x7fffffffu;
        const unsigned trial = (sample >> 31) && absolute && absolute <= negative_range
                             ? absolute : 0xffffffffu;
        const unsigned first = __reduce_min_sync(0xffffffffu, trial);
        const unsigned second = __reduce_min_sync(0xffffffffu, trial > first ? trial : 0xffffffffu);
        if ((t & 31u) == 0) {
            negative_min[t >> 5] = first;
            negative_second[t >> 5] = second;
        }
    }
    bool high_sample = false;
    if (t < samples) {
        const unsigned bits = scores[(uint64_t(length) * (2 * t + 1)) / (2 * samples)];
        high_sample = bits > near_zero && bits <= infinity;
        const unsigned tiny = bits <= near_zero ? bits : 0u;
        const unsigned maximum = __reduce_max_sync(0xffffffffu, tiny);
        const unsigned runner_up = __reduce_max_sync(0xffffffffu, tiny < maximum ? tiny : 0u);
        if (lane == 0) {
            first[t >> 5] = maximum;
            second[t >> 5] = runner_up;
        }
    }
    const unsigned high = __syncthreads_count(high_sample);
    const unsigned candidate = lane < warps ? first[lane] : 0u;
    const unsigned maximum = __reduce_max_sync(0xffffffffu, candidate);
    const unsigned runner_up = __reduce_max_sync(0xffffffffu, lane >= warps ? 0u
                                        : candidate < maximum ? candidate : second[lane]);
    const unsigned peak_margin = __float_as_uint(0.85f * __uint_as_float(maximum));
    const bool enough_high = 2u * high * length >= a.topk * samples;
    // A margin below two distinct tiny positive samples avoids collecting only the sample extrema.
    const bool separated_tail = high >= 2u && peak_margin >= 0x00800000u && runner_up;
    const unsigned lower = separated_tail ? max(1u, min(runner_up, peak_margin)) :
                                            enough_high ? max(1u, runner_up) : 1u;
    const unsigned negative_runner_up = min(max(negative_min[0], negative_min[1]),
                                min(negative_second[0], negative_second[1]));
    const unsigned smallest = min(negative_min[0], negative_min[1]);
    const unsigned negative_floor = negative_runner_up <= negative_range ? negative_runner_up : smallest;
    const bool include_negative = negative_floor <= negative_range;
    if (require_negative_floor && !include_negative) return false;
    const bool use_pairs = lower > 1u;
    const unsigned limit = use_pairs ? SAMPLE_CAP : capacity;
    auto* pairs = reinterpret_cast<uint2*>(meta + 8);
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    unsigned magnitude = 0;
    const auto collect = [&](uint4 words, unsigned first, bool full_tile) {
        const unsigned bits[4] = {words.x, words.y, words.z, words.w};
        unsigned mask = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full_tile || first + j < length) {
                const unsigned abs = bits[j] & 0x7fffffffu;
                magnitude = max(magnitude, abs);
                const bool positive = bits[j] >= lower && bits[j] <= infinity;
                const bool near_negative = lower == 1u && include_negative && abs <= negative_floor &&
                                           (abs == 0u || bits[j] >> 31);
                mask |= unsigned(positive || near_negative) << j;
            }
        }
        if (!__any_sync(0xffffffffu, mask)) return;
        const uint4 slots = reserve_sample(&captured, mask);
        const unsigned pos[4] = {slots.x, slots.y, slots.z, slots.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((mask & (1u << j)) && pos[j] < limit) {
                if (use_pairs) pairs[pos[j]] = {ordered_key_from_bits(bits[j]), first + j};
                else meta[8 + pos[j]] = first + j;
            }
        }
    };
    constexpr unsigned tile_size = 4 * THREADS;
    unsigned tile = 0;
    if constexpr (PAIRED_LOADS) {
        if (aligned) {
            const auto pair_mask = [&](uint4 words) {
                const unsigned bits[4] = {words.x, words.y, words.z, words.w};
                unsigned mask = 0;
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned abs = bits[j] & 0x7fffffffu;
                    magnitude = max(magnitude, abs);
                    const bool positive = bits[j] >= lower && bits[j] <= infinity;
                    const bool near_negative = lower == 1u && include_negative && abs <= negative_floor &&
                                               (abs == 0u || bits[j] >> 31);
                    mask |= unsigned(positive || near_negative) << j;
                }
                return mask;
            };
            for (; tile + tile_size < full; tile += 2 * tile_size) {
                const unsigned first = tile + 4 * t;
                const unsigned second = first + tile_size;
                uint4 first_words{}, second_words{};
                load_global_pair(scores + first, scores + second, first_words, second_words);
                const unsigned first_mask = pair_mask(first_words);
                const unsigned second_mask = pair_mask(second_words);
                const unsigned count = __popc(first_mask) + __popc(second_mask);
                if (!__any_sync(0xffffffffu, count)) continue;
                unsigned scan = count;
            #pragma unroll
                for (unsigned offset = 1; offset < 32; offset <<= 1) {
                    const unsigned previous = __shfl_up_sync(0xffffffffu, scan, offset);
                    if (lane >= offset) scan += previous;
                }
                unsigned start = 0;
                if (lane == 31u) start = atomicAdd(&captured, scan);
                unsigned pos = __shfl_sync(0xffffffffu, start, 31) + scan - count;
                const auto append = [&](uint4 words, unsigned mask, unsigned column) {
                    const unsigned bits[4] = {words.x, words.y, words.z, words.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j) if (mask & (1u << j)) {
                        if (pos < limit) {
                            if (use_pairs) pairs[pos] = {ordered_key_from_bits(bits[j]), column + j};
                            else meta[8 + pos] = column + j;
                        }
                        ++pos;
                    }
                };
                append(first_words, first_mask, first);
                append(second_words, second_mask, second);
            }
        }
    }
    for (; tile < length; tile += tile_size) {
        const unsigned first = tile + 4 * t;
        const bool full_tile = tile < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + first)
                                                : load4(scores, first, length);
        collect(words, first, full_tile);
    }
    if (__syncthreads_or(magnitude > 0x7f800000u)) return false;
    if (!__syncthreads_or(magnitude != 0)) {
        auto* output = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        for (unsigned j = t; j < a.topk; j += THREADS) output[j] = Index(j) + offset;
        return true;
    }
    if (!candidate_count_valid(captured, a.topk, limit)) return false;
    if (use_pairs) {
        finish_certified_candidates<THREADS, Index>(a, state, captured, false, pairs, row);
        return true;
    }
    if (t == 0) {
        meta[1] = captured;
        meta[2] = 0u;
        meta[7] = 0u;
        *(recovery_flag ? recovery_flag : meta + 3) = 2u;
    }
    return true;
}

template <uint32_t THREADS, typename Index, bool FILTER_SHORT = false, bool PAIRED_LOADS = false,
         bool DENSE_MID_SAMPLE = false, bool SKIP_EMPTY_TILES = false, bool FILTER_BATCH = false, bool POSITIVE_CANDIDATES = false,
         unsigned MAX_SAMPLES = FILTER_BATCH && !POSITIVE_CANDIDATES ? 2048u : 16384u,
         bool PREFETCH_FOUR = false, bool POSITIVE_COLUMNS = false>
__device__ void sample_collect_finish_body(TopkSelectArgs a, Shared<THREADS>& s, unsigned row,
                                          unsigned* recovery_flag = nullptr, uint32_t split = 0) {
    if constexpr (FILTER_BATCH) {
        const unsigned policy = *batch_length_flag(a);
        if constexpr (POSITIVE_CANDIDATES) {
            if (policy == radix_rows) return;
            if (policy == positive_rows) {
                try_positive_candidates<THREADS, Index>(a, s);
                return;
            }
        } else if (policy) return;
    }
    if constexpr (FILTER_SHORT) {
        const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
        if (!valid_row_length(end, a.vocab_size) || !RowLengthWindow::above(split).contains(unsigned(end))) return;
    }
    constexpr bool refine_mid_floor = FILTER_BATCH && !POSITIVE_CANDIDATES;
    const int length = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    unsigned* meta = sample_meta(a, row);
    const bool valid_len = length >= 0 && unsigned(length) <= a.vocab_size && unsigned(length) > a.topk;
    unsigned integer_floor = 0;
    __shared__ unsigned probe_flags, probe_plateau, probe_witness;
    if constexpr (POSITIVE_COLUMNS) {
        const unsigned t = threadIdx.x;
        if (t == 0) { probe_flags = 0u; probe_plateau = 0u; probe_witness = 0u; }
        __syncthreads();
        if (valid_len && a.topk == 2048u && length >= 16384) {
            if (t < 32u) {
                const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                const unsigned col = unsigned((uint64_t(length) * (2u * t + 1u)) >> 6);
                const unsigned sample = scores[col];
                const unsigned magnitude = sample & 0x7fffffffu;
                const bool has_nan = __any_sync(0xffffffffu, is_nan_bits(sample));
                const unsigned key = ordered_key_from_bits(sample);
                const unsigned prev_key = __shfl_up_sync(0xffffffffu, key, 1);
                const bool increasing = !has_nan && __all_sync(0xffffffffu, !t || key > prev_key);
                const bool decreasing = !has_nan && __all_sync(0xffffffffu, !t || key < prev_key);
                const unsigned zeros = __popc(__ballot_sync(0xffffffffu, magnitude == 0u));
                const bool nonnegative = __all_sync(0xffffffffu, magnitude == 0u || sample <= 0x7f800000u);
                const bool has_tiny = __any_sync(0xffffffffu, sample > 0u && sample < 0x38800000u);
                const bool sparse_ok = (MAX_SAMPLES <= 4096u) && !has_tiny && nonnegative && zeros >= 24u &&
                                       uint64_t(32u - zeros) * unsigned(length) <= uint64_t(a.topk) * 96u;
                const bool direct_pos_cols = has_tiny && nonnegative && zeros >= 16u;
                const float value = __uint_as_float(sample);
                const unsigned low_k = __reduce_min_sync(0xffffffffu, key);
                const unsigned high_k = __reduce_max_sync(0xffffffffu, key);
                const float vlow = __uint_as_float(low_k & 0x80000000u ? low_k ^ 0x80000000u : ~low_k);
                const float vhigh = __uint_as_float(high_k & 0x80000000u ? high_k ^ 0x80000000u : ~high_k);
                const bool integral = __all_sync(0xffffffffu, magnitude < 0x4b000000u && value == truncf(value));
                const float span = vhigh - vlow;
                const bool int_ok = integral && span * 4.f >= float(length) && span <= 2.f * float(length);
                const unsigned matches = __match_any_sync(0xffffffffu, sample);
                const bool repeated = sample >= 0x00800000u && sample < 0x7f800000u && __popc(matches) >= 8u;
                const unsigned plateau = __reduce_max_sync(0xffffffffu, repeated ? sample : 0u);
                const unsigned matching = __ballot_sync(0xffffffffu, sample == plateau);
                const unsigned witness = plateau ? __shfl_sync(0xffffffffu, col, unsigned(__ffs(matching) - 1)) : 0u;
                if (t == 0) {
                    probe_flags = (unsigned(increasing) << 0) | (unsigned(decreasing) << 1) |
                                  (unsigned(sparse_ok) << 2) | (unsigned(direct_pos_cols) << 3) |
                                  (unsigned(int_ok) << 4);
                    probe_plateau = plateau;
                    probe_witness = witness;
                }
            }
            __syncthreads();
            const unsigned flags = probe_flags;
            if ((flags & 3u) && finish_monotone_indices<THREADS, Index>(a, unsigned(length), (flags & 1u) != 0u, row)) {
                if (!t) {
                    meta[3] = 0u;
                    if (recovery_flag) *recovery_flag = 0u;
                }
                return;
            }
            if (flags & 4u) {
                if (finish_sparse_positive_row<THREADS, Index, true>(a, unsigned(length), s.selected, row)) {
                    if (!t) {
                        meta[3] = 0u;
                        if (recovery_flag) *recovery_flag = 0u;
                    }
                    return;
                }
                __syncthreads();
            }
            if (flags & 8u) {
                if (!t) {
                    meta[3] = 0u;
                    if (recovery_flag) *recovery_flag = 0u;
                }
                __syncthreads();
                if (collect_positive_columns<THREADS, Index, PAIRED_LOADS>(
                        a, s, row, unsigned(length), meta, recovery_flag, false)) {
                    return;
                }
            }
            if (flags & 16u) {
                integer_floor = sample_integer_tail_floor<THREADS, true>(a, row, unsigned(length));
            }
        }
    }
    if (integer_floor) {
        if (threadIdx.x == 0) {
            meta[0] = integer_floor;
            for (unsigned i = 1; i < 8; ++i) meta[i] = 0;
        }
    } else {
        sample_pivot_body<THREADS, false, DENSE_MID_SAMPLE, FILTER_SHORT, false,
                          refine_mid_floor, refine_mid_floor, MAX_SAMPLES>(a, s, false, row);
    }
    __syncthreads();
    if constexpr (POSITIVE_COLUMNS) {
        const unsigned lower = meta[0];
        const bool negative_floor = lower == coarse_bounds(127u).x;
        if (valid_len && length >= 16384 && a.topk == 2048 && lower >= 0x80000000u && lower < 0xff800000u &&
            probe_plateau && lower <= (probe_plateau | 0x80000000u)) {
            if (threadIdx.x == 0) {
                meta[0] = (probe_plateau | 0x80000000u) + 1u;
                meta[7] = SPLIT_BOUNDARY_WITNESS | probe_witness;
            }
            __syncthreads();
        }
        const bool found_tie = (meta[7] & SPLIT_BOUNDARY_WITNESS) != 0u;
        if (valid_len && !found_tie && !(probe_flags & 8u) &&
            (lower == 0x80000000u || lower == 0x80800000u || negative_floor) &&
            collect_positive_columns<THREADS, Index, PAIRED_LOADS>(
                a, s, row, unsigned(length), meta, recovery_flag, negative_floor)) return;
        if (valid_len && !found_tie && lower >= 0x80800000u && lower < 0xff800000u) {
            const unsigned t = threadIdx.x;
            bool dense = false;
            if (t == 0) {
                const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                const unsigned digit = x[0] >> 12;
                dense = digit >= 0x800u && digit < 0x7f800u &&
                        x[length / 4] >> 12 == digit && x[length / 2] >> 12 == digit &&
                        x[length - 1] >> 12 == digit;
            }
            if (__syncthreads_or(dense)) {
                if (t == 0) *(recovery_flag ? recovery_flag : meta + 3) = 3u;
                return;
            }
        }
        if (valid_len && lower == 0xff800000u) {
            if (threadIdx.x == 0) *(recovery_flag ? recovery_flag : meta + 3) = 4u;
            return;
        }
    }
    sample_collect_body<THREADS, true, PAIRED_LOADS, SKIP_EMPTY_TILES, false, false, PREFETCH_FOUR>(a, row);
    // Each row has one producer CTA. Publish all of its global writes before
    // any of the same CTA's lanes start reading the candidate list.
    __syncthreads();
    if constexpr (POSITIVE_COLUMNS) {
        if (valid_len && !meta[2] && (meta[7] & SPLIT_BOUNDARY_WITNESS) && meta[1] + 1u == a.topk) {
            const auto* list = reinterpret_cast<const uint2*>(meta + 8);
            const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
            auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
            for (unsigned i = threadIdx.x; i < a.topk; i += THREADS) {
                const unsigned col = i + 1u == a.topk ? (meta[7] & ~SPLIT_BOUNDARY_WITNESS) : list[i].y;
                out[i] = Index(col) + offset;
            }
            return;
        }
    }
    if (valid_len && !meta[2] && meta[1] < a.topk && length >= 16384) {
        // Underfilled row: one spread retry often certifies in 2 total scans
        // while keeping overflow_retry compile-time false for full occupancy.
        const unsigned first_floor = meta[0];
        __syncthreads();
        sample_pivot_body<THREADS, true, DENSE_MID_SAMPLE, FILTER_SHORT, false,
                          false, refine_mid_floor, MAX_SAMPLES>(a, s, false, row);
        __syncthreads();
        if constexpr (POSITIVE_COLUMNS) {
            const unsigned retry_floor = meta[0];
            // Use the same bounded collector when the new estimate reaches
            // the zero interval for the first time. It still certifies the
            // candidate count over the whole row.
            if (a.topk == 2048u && !meta[2] && first_floor > 0x80800000u &&
                (retry_floor == 0x80000000u || retry_floor == 0x80800000u) &&
                collect_positive_columns<THREADS, Index, PAIRED_LOADS>(
                    a, s, row, unsigned(length), meta, recovery_flag, false)) return;
        }
        sample_collect_body<THREADS, true, PAIRED_LOADS, SKIP_EMPTY_TILES, false, false, PREFETCH_FOUR>(a, row);
        __syncthreads();
    }
    const unsigned count = meta[1];
    const bool invalid = !valid_len || meta[2];
    if (invalid) {
        if (length < 0 || unsigned(length) > a.vocab_size) {
            if (threadIdx.x == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
            return;
        }
        auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        bool row_nan = meta[2] != 0u;
        if (!row_nan) {
            const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
            bool lane_nan = false;
            for (unsigned col = threadIdx.x; col < unsigned(length); col += THREADS)
                lane_nan |= is_nan_bits(scores[col]);
            row_nan = __syncthreads_or(lane_nan);
        }
        if (row_nan) {
            if (threadIdx.x == 0) {
                if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
                else out[0] = 0x3f3f3f3f;
            }
            return;
        }
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        write_short_indices<Index, THREADS>(out, a.topk, unsigned(length), offset, a.idx_oob_fill_value);
        return;
    }
    if (!candidate_count_valid(count, a.topk, SAMPLE_CAP)) {
        // Defer persistently failed valid rows to dedicated cold 39-CTA
        // cooperative 4096-bin recovery so sample_collect_finish keeps full occupancy.
        if (threadIdx.x == 0) {
            if (recovery_flag) *recovery_flag = 1u;
            else meta[3] = 1u;
        }
        return;
    }
    finish_certified_candidates<THREADS, Index, false>(a, s, count, false, reinterpret_cast<const uint2*>(meta + 8), row);
}

template <uint32_t THREADS, typename Index, bool FILTER_SHORT = false, bool PAIRED_LOADS = false,
         bool DENSE_MID_SAMPLE = false, bool SKIP_EMPTY_TILES = false, bool FILTER_BATCH = false, bool POSITIVE_CANDIDATES = false,
         unsigned MAX_SAMPLES = FILTER_BATCH && !POSITIVE_CANDIDATES ? 2048u : 16384u, bool POSITIVE_COLUMNS = false>
__device__ __forceinline__ void sample_collect_finish(TopkSelectArgs a, uint32_t split) {
    __shared__ Shared<THREADS> s;
    sample_collect_finish_body<THREADS, Index, FILTER_SHORT, PAIRED_LOADS, DENSE_MID_SAMPLE, SKIP_EMPTY_TILES,
                               FILTER_BATCH, POSITIVE_CANDIDATES, MAX_SAMPLES, false, POSITIVE_COLUMNS>(a, s, blockIdx.x, nullptr, split);
}

template <uint32_t THREADS>
__device__ __forceinline__ bool select_short_sample_row(TopkSelectArgs a, Shared<THREADS>& state, unsigned row) {
    const unsigned length = a.end_ptr[row];
    if (length <= 4096u)
        sample_select_direct<THREADS, int32_t, 4096, false, false, false, true>(a, state, length, nullptr, row);
    else if (length <= 8192u)
        sample_select_direct<THREADS, int32_t, 8192, false, false, false, true>(a, state, length, nullptr, row);
    else
        return false;
    return true;
}

template <uint32_t THREADS>
__device__ __forceinline__ void sample_collect_grouped_short_rows(TopkSelectArgs a) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned row = blockIdx.x;
    if (unsigned(a.end_ptr[row]) <= a.topk) {
        const unsigned first = row / WARPS * WARPS;
        const unsigned candidate = first + (threadIdx.x & 31u);
        const unsigned mask = __ballot_sync(0xffffffffu, candidate < a.batch_size &&
                                           candidate < first + WARPS && unsigned(a.end_ptr[candidate]) <= a.topk);
        if (row == first + unsigned(__ffs(mask) - 1)) {
            const unsigned local = threadIdx.x >> 5;
            if (mask & (1u << local)) {
                const unsigned target = first + local;
                write_short_row_warp<int32_t, true>(a, target, unsigned(a.end_ptr[target]));
            }
        }
        return;
    }
    __shared__ Shared<THREADS> s;
    auto* flag = batch_length_flag(a) + row;
    if (threadIdx.x == 0) *flag = 0;
    if (select_short_sample_row<THREADS>(a, s, row)) return;
    if (THREADS == 512 && a.vocab_size < 262144)
        sample_collect_finish_body<THREADS, int32_t, false, true, true, true, false, false, 4096u, true, true>(a, s, row, flag);
    else
        sample_collect_finish_body<THREADS, int32_t, false, true, true, true, false, false, 16384u, true, true>(a, s, row, flag);
}

template <uint32_t THREADS>
__device__ __forceinline__ void sample_collect_compacted_rows(TopkSelectArgs a) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    __shared__ unsigned active_masks[WARPS], active_rows, selected_row;
    const unsigned active = __ballot_sync(0xffffffffu, t < a.batch_size && unsigned(a.end_ptr[t]) > a.topk);
    if (lane == 0) active_masks[warp] = active;
    __syncthreads();
    if (warp == 0) {
        unsigned mask = lane < WARPS ? active_masks[lane] : 0u;
        const unsigned count = unsigned(__popc(mask));
        unsigned inclusive = count;
    #pragma unroll
        for (unsigned offset = 1; offset < 32; offset <<= 1) {
            const unsigned previous = __shfl_up_sync(0xffffffffu, inclusive, offset);
            if (lane >= offset) inclusive += previous;
        }
        if (lane == 31) active_rows = inclusive;
        const unsigned first = inclusive - count;
        if (blockIdx.x >= first && blockIdx.x < inclusive) {
            unsigned rank = blockIdx.x - first;
            for (; rank; --rank) mask &= mask - 1u;
            selected_row = lane * 32 + unsigned(__ffs(mask) - 1);
        }
    }
    __syncthreads();
    if (blockIdx.x >= active_rows) {
        const unsigned row = (blockIdx.x - active_rows) * WARPS + warp;
        if (row < a.batch_size && unsigned(a.end_ptr[row]) <= a.topk)
            write_short_row_warp<int32_t, true>(a, row, unsigned(a.end_ptr[row]));
        return;
    }

    const unsigned row = selected_row;
    __shared__ Shared<THREADS> s;
    auto* flag = batch_length_flag(a) + row;
    if (t == 0) *flag = 0;
    if (select_short_sample_row<THREADS>(a, s, row)) return;
    sample_collect_finish_body<THREADS, int32_t, false, true, true, true, false, false, 4096u, true, true>(a, s, row, flag);
}

template <uint32_t THREADS, typename Index, bool IN_PLACE = false>
__device__ void recover_split_row_coop(TopkSelectArgs a, SplitWorkUnion<THREADS>& u,
                                       unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                       unsigned (&sm_params)[4],
                                       unsigned row, unsigned part, unsigned nsplits) {
    constexpr unsigned WARPS = THREADS / 32;
    constexpr unsigned BRANCH_B_CAP = IN_PLACE ? 6136u : SAMPLE_CAP;
    const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int length = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    const unsigned len = unsigned(length);
    unsigned* meta = sample_meta(a, row);
    const unsigned first = meta[1];
    const unsigned cutoff = meta[0] == 0x80000000u ? 0x7fffffffu : meta[0];
    const bool under = first < a.topk;
    const unsigned rank = under ? a.topk - first : a.topk;
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15) == 0;
    const unsigned full = len / (THREADS * 4) * (THREADS * 4);
    const unsigned step = nsplits * THREADS * 4;

    unsigned* row_hist = IN_PLACE ? (meta + 8u) : split_row_hist(a, row);
    unsigned* ctrl = IN_PLACE ? (meta + 8u + SGLANG_SPLIT_HIST_WORDS) : split_row_ctrl(a, row);
    if (nsplits > 1u) {
        for (unsigned i = part * THREADS + t; i < 4096; i += nsplits * THREADS) row_hist[i] = 0u;
        if (part == 0u && t < SGLANG_SPLIT_CTRL_WORDS)
            ctrl[t] = (t == 1u || t == 11u) ? 0xffffffffu : 0u;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            atomicAdd(&meta[4], 1u);
            while (atomicAdd(&meta[4], 0u) < nsplits) {}
        }
        __syncthreads();
    }

    for (unsigned i = t; i < 4096; i += THREADS) u.hist.hist[i] = 0u;
    __syncthreads();

    unsigned local_min = 0xffffffffu, local_max = 0u;
    const auto count_elem = [&](unsigned bits, bool valid) {
        const unsigned key = valid ? ordered_key_from_bits(bits) : 0u;
        const bool active = valid && ((key >= cutoff) != under);
        if (active) {
            local_min = min(local_min, key);
            local_max = max(local_max, key);
        }
        const unsigned bin = active ? recover_bin(bits) : 4096u;
        const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
        if (__all_sync(0xffffffffu, active && bin == b0)) {
            if (lane == 0) atomicAdd(&u.hist.hist[b0], 32u);
        } else if (active) {
            atomicAdd(&u.hist.hist[bin], 1u);
        }
    };
    for (unsigned base = part * THREADS * 4; base < len; base += step) {
        const unsigned col = base + t * 4;
        const bool full_vec = base < full;
        const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + col)
                                            : uint4{scores[col], scores[col + 1], scores[col + 2], scores[col + 3]})
                                 : load4(scores, col, len);
        count_elem(v.x, full_vec || col < len);
        count_elem(v.y, full_vec || col + 1 < len);
        count_elem(v.z, full_vec || col + 2 < len);
        count_elem(v.w, full_vec || col + 3 < len);
    }

    local_min = __reduce_min_sync(0xffffffffu, local_min);
    local_max = __reduce_max_sync(0xffffffffu, local_max);
    if (lane == 0) {
        sm_min[warp] = local_min;
        sm_max[warp] = local_max;
    }
    __syncthreads();

    if (nsplits == 1u) {
        const unsigned row_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
        const unsigned row_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
        select_hist<THREADS, 4096>(u.hist, rank);
        const unsigned population = u.hist.equal;
        const unsigned remaining = rank - u.hist.above;
        uint2 bounds = recover_bounds(u.hist.threshold);
        if (under) bounds.y = min(bounds.y, cutoff);
        else bounds.x = max(bounds.x, cutoff);
        if (row_min <= row_max) {
            bounds.x = max(bounds.x, row_min);
            if (row_max < 0xffffffffu) bounds.y = min(bounds.y, row_max + 1u);
        }
        __syncthreads();
        if (t == 0) { u.s.write = 0u; u.s.count = 0u; }
        __syncthreads();
        finish_failed_interval<THREADS, Index>(a, u.s, scores, out, len, offset, bounds, population, remaining, 0xffffffffu, row);
        return;
    }

    if (t < 32) {
        const unsigned cta_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
        const unsigned cta_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
        if (lane == 0 && cta_min <= cta_max) {
            atomicMin(&ctrl[1], cta_min);
            atomicMax(&ctrl[2], cta_max);
        }
    }
    for (unsigned i = t; i < 4096; i += THREADS) {
        const unsigned v = u.hist.hist[i];
        if (v) atomicAdd(&row_hist[i], v);
    }
    __threadfence();
    __syncthreads();
    if (t == 0) {
        atomicAdd(&meta[5], 1u);
        while (atomicAdd(&meta[5], 0u) < nsplits) {}
    }
    __syncthreads();

    if (part == 0u) {
        for (unsigned i = t; i < 4096; i += THREADS) u.hist.hist[i] = atomicAdd(&row_hist[i], 0u);
        __syncthreads();
        select_hist<THREADS, 4096>(u.hist, rank);
        const unsigned row_min = atomicAdd(&ctrl[1], 0u);
        const unsigned row_max = atomicAdd(&ctrl[2], 0u);
        uint2 bounds = recover_bounds(u.hist.threshold);
        if (under) bounds.y = min(bounds.y, cutoff);
        else bounds.x = max(bounds.x, cutoff);
        if (row_min <= row_max) {
            bounds.x = max(bounds.x, row_min);
            if (row_max < 0xffffffffu) bounds.y = min(bounds.y, row_max + 1u);
        }
        const unsigned population = u.hist.equal;
        const unsigned remaining = rank - u.hist.above;
        if (population > BRANCH_B_CAP && bounds.y - bounds.x > 1u && remaining < population) {
            if (t < BINS) row_hist[t] = 0u;
        }
        if (t == 0) {
            ctrl[3] = bounds.x;
            ctrl[4] = bounds.y;
            ctrl[5] = population;
            ctrl[6] = remaining;
        }
        __threadfence();
        __syncthreads();
        if (t == 0) atomicExch(&meta[6], 1u);
    } else {
        if (t == 0) while (atomicAdd(&meta[6], 0u) == 0u) {}
    }
    __syncthreads();
    if (t == 0) {
        sm_params[0] = atomicAdd(&ctrl[3], 0u);
        sm_params[1] = atomicAdd(&ctrl[4], 0u);
        sm_params[2] = atomicAdd(&ctrl[5], 0u);
        sm_params[3] = atomicAdd(&ctrl[6], 0u);
    }
    __syncthreads();

    const uint2 bounds = {sm_params[0], sm_params[1]};
    const unsigned population = sm_params[2];
    const unsigned remaining = sm_params[3];
    const unsigned higher = a.topk - remaining;

    const bool whole = remaining == population;
    const bool emit_ties = whole || (bounds.y - bounds.x <= 1u);
    if (emit_ties) {
        bool ties_full = false;
        for (unsigned base = part * THREADS * 4; base < len; base += step) {
            if (!whole && higher == 0) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&ctrl[9], 0u) : 0u, 0);
                if (cur >= remaining) break;
            }
            const unsigned start = base + t * 4;
            const bool full_vec = base < full;
            const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                     : load4(scores, start, len);
            const unsigned vals[4] = {v.x, v.y, v.z, v.w};
            unsigned gm = 0, em = 0;
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const bool valid = full_vec || (start + j < len);
                const unsigned key = valid ? ordered_key_from_bits(vals[j]) : 0u;
                gm |= unsigned(valid && key >= bounds.y) << j;
                em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&ctrl[8], gm);
                const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
            }
            if (whole) {
                if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&ctrl[9], em);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        if ((em >> j) & 1u) out[higher + slots[j]] = Index(start + j) + offset;
                }
            } else if (!ties_full) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&ctrl[9], 0u) : 0u, 0);
                if (cur >= remaining) {
                    ties_full = true;
                } else if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&ctrl[9], em);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        if ((em >> j) & 1u) {
                            if (slots[j] < remaining) out[higher + slots[j]] = Index(start + j) + offset;
                            if (slots[j] + 1u >= remaining) ties_full = true;
                        }
                }
            }
        }
        return;
    }

    if (population <= BRANCH_B_CAP) {
        auto* pairs = reinterpret_cast<uint2*>(IN_PLACE ? (meta + 8u + SGLANG_SPLIT_HIST_WORDS + SGLANG_SPLIT_CTRL_WORDS)
                                                        : (meta + 8u));
        for (unsigned base = part * THREADS * 4; base < len; base += step) {
            const unsigned start = base + t * 4;
            const bool full_vec = base < full;
            const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                     : load4(scores, start, len);
            const unsigned vals[4] = {v.x, v.y, v.z, v.w};
            unsigned keys[4];
            unsigned gm = 0, em = 0;
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const bool valid = full_vec || (start + j < len);
                keys[j] = valid ? ordered_key_from_bits(vals[j]) : 0u;
                gm |= unsigned(valid && keys[j] >= bounds.y) << j;
                em |= unsigned(valid && keys[j] >= bounds.x && keys[j] < bounds.y) << j;
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&ctrl[8], gm);
                const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
            }
            if (__any_sync(0xffffffffu, em)) {
                const uint4 pos = reserve_sample(&ctrl[9], em);
                const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    if ((em >> j) & 1u) pairs[slots[j]] = uint2{keys[j], start + j};
            }
        }
        __threadfence();
        __syncthreads();
        if (t == 0) u.s.count = atomicAdd(&ctrl[10], 1u) + 1u;
        __syncthreads();
        if (u.s.count != nsplits) return;

        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        if (population <= 4096) sample_select_direct<THREADS, Index, 4096, false, false, true>(selection, u.s, population, pairs, row);
        else sample_select_direct<THREADS, Index, 8192, false, false, true>(selection, u.s, population, pairs, row);
        return;
    }

    // Branch C: population > BRANCH_B_CAP, span > 1, remaining < population.
    const unsigned span = bounds.y - bounds.x;
    const unsigned digit_shift = unsigned(max(0, 24 - __clz(span - 1u)));
    for (unsigned b = t; b < BINS; b += THREADS) u.s.hist[b] = 0u;
    __syncthreads();
    unsigned sub_min = 0xffffffffu, sub_max = 0u;
    for (unsigned base = part * THREADS * 4; base < len; base += step) {
        const unsigned start = base + t * 4;
        const bool full_vec = base < full;
        const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                            : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                 : load4(scores, start, len);
        const unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned gm = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const bool valid = full_vec || (start + j < len);
            const unsigned key = valid ? ordered_key_from_bits(vals[j]) : 0u;
            const bool is_gt = valid && key >= bounds.y;
            const bool is_eq = valid && key >= bounds.x && key < bounds.y;
            gm |= unsigned(is_gt) << j;
            if (is_eq) {
                sub_min = min(sub_min, key);
                sub_max = max(sub_max, key);
            }
            const unsigned bin = is_eq ? ((key - bounds.x) >> digit_shift) : 256u;
            const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
            if (__all_sync(0xffffffffu, is_eq && bin == b0)) {
                if (lane == 0) atomicAdd(&u.s.hist[b0], 32u);
            } else if (is_eq) {
                atomicAdd(&u.s.hist[bin], 1u);
            }
        }
        if (__any_sync(0xffffffffu, gm)) {
            const uint4 pos = reserve_sample(&ctrl[8], gm);
            const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
        }
    }
    sub_min = __reduce_min_sync(0xffffffffu, sub_min);
    sub_max = __reduce_max_sync(0xffffffffu, sub_max);
    if (lane == 0) { sm_min[warp] = sub_min; sm_max[warp] = sub_max; }
    __syncthreads();
    if (t < 32) {
        const unsigned cta_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
        const unsigned cta_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
        if (lane == 0 && cta_min <= cta_max) {
            atomicMin(&ctrl[11], cta_min);
            atomicMax(&ctrl[12], cta_max);
        }
    }
    if (t < BINS) {
        const unsigned v = u.s.hist[t];
        if (v) atomicAdd(&row_hist[t], v);
    }
    __threadfence();
    __syncthreads();
    if (t == 0) u.s.count = atomicAdd(&ctrl[10], 1u) + 1u;
    __syncthreads();
    if (u.s.count != nsplits) return;

    if (t < BINS) u.s.hist[t] = atomicAdd(&row_hist[t], 0u);
    __syncthreads();
    select_hist<THREADS, BINS>(u.s, remaining);
    const unsigned digit = u.s.threshold;
    const unsigned next_remaining = remaining - u.s.above;
    const unsigned next_pop = u.s.equal;
    const unsigned previous_hi = bounds.y;
    uint2 next_bounds;
    next_bounds.x = bounds.x + (digit << digit_shift);
    next_bounds.y = next_bounds.x + min(previous_hi - next_bounds.x, 1u << digit_shift);
    const unsigned actual_min = atomicAdd(&ctrl[11], 0u);
    const unsigned actual_max = atomicAdd(&ctrl[12], 0u);
    if (actual_min <= actual_max) {
        next_bounds.x = max(next_bounds.x, actual_min);
        if (actual_max < 0xffffffffu) next_bounds.y = min(next_bounds.y, actual_max + 1u);
    }
    if (t == 0) { u.s.write = higher; u.s.count = 0u; }
    __syncthreads();
    finish_failed_interval<THREADS, Index>(a, u.s, scores, out, len, offset, next_bounds, next_pop, next_remaining, previous_hi, row);
}

template <uint32_t THREADS>
__device__ __forceinline__ unsigned complete_underfilled_band(
    const TopkSelectArgs& a, Shared<THREADS>& s, unsigned len, unsigned primary,
    unsigned higher, uint2* pairs, unsigned row) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x, lane = t & 31;
    const unsigned* x = static_cast<const unsigned*>(a.input) +
                        uint64_t(row) * a.stride_input_batch;
    unsigned samples = min(len, len >= 65536u ? 1024u : 512u);
    if (len >= 65536u) {
        const unsigned power = 32u - __clz(len - 1u);
        samples = max(samples, min(4096u, 1u << (power - 5u)));
    }
    const unsigned sh = (31u - __clz(samples)) - 5u;
    constexpr unsigned ITEMS = 4096u / THREADS;
    unsigned raw[ITEMS], local = 0;
    for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
    if (!t) s.count = 0;
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < ITEMS; ++j) {
        const unsigned i = t + j * THREADS;
        raw[j] = 0;
        if (i < samples) {
            const uint64_t col = ((uint64_t(i >> 5) * len) >> sh) + (i & 31u);
            raw[j] = x[col];
            local += ordered_key_from_bits(raw[j]) >= primary;
            atomicAdd(&s.hist[coarse(raw[j])], 1u);
        }
    }
    const unsigned within_warp = __reduce_add_sync(0xffffffffu, local);
    if (!lane) s.warps[t >> 5] = within_warp;
    __syncthreads();
    const unsigned observed = __reduce_add_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0u);
    const uint64_t scale = uint64_t(len) * 4u;
    const unsigned margin = unsigned((uint64_t(a.topk) * samples + scale - 1u) / scale);
    const unsigned rank = min(samples, observed + margin);
    __syncthreads();
    select_hist<THREADS, BINS>(s, rank);
    const unsigned bin = s.threshold, residual = rank - s.above;
    unsigned lower = coarse_bounds(bin).x;
    if (bin == 0 || bin == BINS - 1) {
        __syncthreads();
        lower = refine_saturated_sample<THREADS>(s, raw, samples, bin, residual, 16);
    }
    lower = min(primary, lower);
    const float low = __uint_as_float(lower & 0x80000000u ? lower ^ 0x80000000u : ~lower);
    const float high = __uint_as_float(primary & 0x80000000u ? primary ^ 0x80000000u : ~primary);
    const unsigned capacity = 8192u - higher;
    for (uint64_t base = 0; base < len; base += THREADS * 4) {
        const uint64_t col = base + 4u * t;
        const uint4 v = load4(x, unsigned(col), len);
        const unsigned bits[4] = {v.x, v.y, v.z, v.w};
        unsigned mask = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            mask |= unsigned(col + j < len && __uint_as_float(bits[j]) >= low &&
                             __uint_as_float(bits[j]) < high) << j;
        const uint4 positions = reserve_sample(&s.count, mask);
        const unsigned slots[4] = {positions.x, positions.y, positions.z, positions.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if ((mask & (1u << j)) && slots[j] < capacity)
                pairs[higher + slots[j]] = uint2{ordered_key_from_bits(bits[j]), unsigned(col + j)};
    }
    __syncthreads();
    const unsigned band_count = s.count;
    return band_count <= capacity && band_count >= a.topk - higher ? higher + band_count : higher;
}

template <uint32_t THREADS>
__device__ __forceinline__ void recover_short_band(
    TopkSelectArgs a, SplitWorkUnion<THREADS>& u, unsigned row, unsigned len, unsigned cutoff, unsigned first, bool under) {
    const unsigned t = threadIdx.x;
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const unsigned rank = under ? a.topk - first : a.topk;
    for (unsigned i = t; i < 4096; i += THREADS) u.hist.hist[i] = 0u;
    __syncthreads();
    const auto count = [&](unsigned bits) {
        if ((ordered_key_from_bits(bits) >= cutoff) != under) atomicAdd(&u.hist.hist[recover_bin(bits)], 1u);
    };
    for (unsigned col = 4 * t; col + 3 < len; col += 4 * THREADS) {
        const uint4 v = load4(scores, col, len);
        count(v.x); count(v.y); count(v.z); count(v.w);
    }
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    __syncthreads();
    select_hist<THREADS, 4096>(u.hist, rank);
    const unsigned population = u.hist.equal, remaining = rank - u.hist.above;
    uint2 bounds = recover_bounds(u.hist.threshold);
    if (under) bounds.y = min(bounds.y, cutoff);
    else bounds.x = max(bounds.x, cutoff);
    __syncthreads();
    if (!t) u.s.write = u.s.count = 0u;
    __syncthreads();
    finish_failed_interval<THREADS, int>(a, u.s, scores, out, len, offset, bounds, population, remaining, 0xffffffffu, row);
}

template <uint32_t THREADS, bool CERTIFY_SPLIT_BOUNDARY = false>
__device__ __forceinline__ void sample_finish_failed_band(TopkSelectArgs a, uint32_t split) {
    constexpr unsigned WARPS = THREADS / 32;
    __shared__ SplitWorkUnion<THREADS> u;
    __shared__ unsigned sm_min[WARPS], sm_max[WARPS], sm_params[4];
    __shared__ unsigned failed_chunk[256], nf_shared;
    __shared__ uint8_t is_fail[256];
    const unsigned t = threadIdx.x;

    // Phase 1: finish certified, invalid, and short (len <= 65536) rows in one overlapped wave.
    for (unsigned row = blockIdx.x; row < a.batch_size; row += gridDim.x) {
        const int length = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
        const unsigned* meta = sample_meta(a, row);
        const unsigned first = meta[1];
        const bool invalid = length < 0 || unsigned(length) > a.vocab_size ||
                             unsigned(length) <= a.topk || meta[2];
        const unsigned lower = meta[0];
        const bool direct_inf = !invalid && lower == 0xff800000u && first >= a.topk;
        const bool direct_zero = !invalid && lower == 0x80000000u && split_proved_zero_row(meta, unsigned(length));
        const bool witness = !invalid && first + 1u == a.topk && (meta[7] & SPLIT_BOUNDARY_WITNESS);
        const bool exact_k = !invalid && first == a.topk && !a.return_value && !a.sorted_value && !a.sorted_index;
        const auto* pairs = reinterpret_cast<const uint2*>(meta + 8);
        if (direct_inf || direct_zero || witness || exact_k) {
            auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
            const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
            for (unsigned i = t; i < a.topk; i += THREADS) {
                unsigned column = i;
                if (!direct_zero)
                    column = witness && i == first ? meta[7] & ~SPLIT_BOUNDARY_WITNESS : pairs[i].y;
                out[i] = int(column) + offset;
            }
        } else if (length >= 0 && unsigned(length) <= a.topk && !meta[2]) {
            if (t < 32u) write_short_row_warp<int, true>(a, row, unsigned(length));
            __syncthreads();
        } else if (invalid || candidate_count_valid(first, a.topk, SAMPLE_CAP)) {
            finish_certified_candidates<THREADS, int>(a, u.s, first, invalid, pairs, row);
            __syncthreads();
        } else if (first < a.topk && RowLengthWindow::up_to(split).contains(unsigned(length))) {
            auto* pairs = reinterpret_cast<uint2*>(sample_meta(a, row) + 8);
            const unsigned total = complete_underfilled_band<THREADS>(a, u.s, unsigned(length), meta[0], first, pairs, row);
            if (candidate_count_valid(total, a.topk, SAMPLE_CAP)) {
                finish_certified_candidates<THREADS, int>(a, u.s, total, false, pairs, row);
            } else {
                __syncthreads();
                const unsigned cutoff = meta[0] == 0x80000000u ? 0x7fffffffu : meta[0];
                recover_short_band<THREADS>(a, u, row, unsigned(length), cutoff, first, true);
            }
            __syncthreads();
        } else if (first > SAMPLE_CAP && RowLengthWindow::up_to(split).contains(unsigned(length))) {
            const unsigned cutoff = meta[0] == 0x80000000u ? 0x7fffffffu : meta[0];
            recover_short_band<THREADS>(a, u, row, unsigned(length), cutoff, first, false);
            __syncthreads();
        }
    }

    // All valid rows are in the first pass when the entire input fits its window.
    if (a.vocab_size <= split) return;

    // All blocks scan the same chunk before assigning its failed rows.
    for (unsigned base = 0; base < a.batch_size; base += 256u) {
        const unsigned chunk_size = min(a.batch_size - base, 256u);
        bool my_failed = false;
        if (t < chunk_size) {
            const unsigned row = base + t;
            const unsigned* meta = sample_meta(a, row);
            const unsigned count = meta[1];
            // The first pass already finished rows with enough candidates.
            if (!candidate_count_valid(count, a.topk, SAMPLE_CAP)) {
                const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
                const unsigned length = unsigned(end);
                if (end >= 0 && length <= a.vocab_size && length > a.topk && !meta[2] &&
                    !RowLengthWindow::up_to(split).contains(length)) {
                    const bool certified = split_proved_zero_row(meta, length) ||
                        (meta[0] == 0xff800000u && count >= a.topk) ||
                        (count + 1u == a.topk && (meta[7] & SPLIT_BOUNDARY_WITNESS));
                    my_failed = !certified;
                }
            }
            is_fail[t] = my_failed ? 1u : 0u;
        }
        if (!__syncthreads_or(my_failed)) continue;

        if (t == 0) {
            unsigned nf = 0u;
            for (unsigned r = 0; r < chunk_size; ++r)
                if (is_fail[r]) failed_chunk[nf++] = base + r;
            nf_shared = nf;
        }
        __syncthreads();
        const unsigned nf = nf_shared;

        // Phase 2: single unified cooperative recovery call site to keep register
        // pressure low on the Phase-1 certified fast path.
        const bool multi = nf <= gridDim.x;
        unsigned ri_start = blockIdx.x, ri_end = nf, ri_step = gridDim.x;
        unsigned my_split = 0u, my_nsplits = 1u;
        if (multi) {
            const unsigned base_q = gridDim.x / nf;
            const unsigned rem = gridDim.x % nf;
            const unsigned big_ctas = rem * (base_q + 1u);
            unsigned ri;
            if (blockIdx.x < big_ctas) {
                ri = blockIdx.x / (base_q + 1u);
                my_split = blockIdx.x % (base_q + 1u);
                my_nsplits = base_q + 1u;
            } else {
                const unsigned off = blockIdx.x - big_ctas;
                ri = rem + off / base_q;
                my_split = off % base_q;
                my_nsplits = base_q;
            }
            ri_start = ri;
            ri_end = ri + 1u;
            ri_step = 1u;
        }
        for (unsigned ri = ri_start; ri < ri_end; ri += ri_step) {
            const unsigned fr = failed_chunk[ri];
            unsigned eff_splits = 1u;
            if (multi) {
                const int row_len = a.end_ptr ? a.end_ptr[fr] : int(a.vocab_size);
                const unsigned width_cap = max(1u, unsigned(row_len) / 16384u);
                eff_splits = min(my_nsplits, width_cap);
                if (my_split >= eff_splits) break;
            }
            recover_split_row_coop<THREADS, int, false>(a, u, sm_min, sm_max, sm_params, fr, my_split, eff_splits);
            __syncthreads();
        }
    }
}

template <uint32_t THREADS, typename Index>
__device__ void finish_compact_columns(TopkSelectArgs a, Shared<THREADS>& state,
                                               unsigned row, const unsigned* columns, unsigned count) {
    const unsigned t = threadIdx.x;
    const auto* candidates = reinterpret_cast<const uint2*>(columns);
    if (count == a.topk) {
        auto* output = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        for (unsigned i = t; i < count; i += THREADS) output[i] = Index(columns[i]) + offset;
    } else if (count <= 4096)
        sample_select_direct<THREADS, Index, 4096, false, true>(a, state, count, candidates, row);
    else if (count <= 8192)
        sample_select_direct<THREADS, Index, 8192, false, true>(a, state, count, candidates, row);
    else
        sample_select_direct<THREADS, Index, 16384, false, true>(a, state, count, candidates, row);
}

template <uint32_t THREADS, typename Index>
__device__ bool try_compact_failed_candidates(TopkSelectArgs a, Shared<THREADS>& state,
                                                     unsigned row, unsigned length, unsigned* meta) {
    constexpr unsigned capacity = 2 * SAMPLE_CAP;
    const unsigned old_floor = meta[0], old_count = meta[1];
    const bool zero_floor = old_floor == 0x80000000u || old_floor == 0x7fffffffu;
    if (old_count < a.topk || (!zero_floor && old_count > capacity)) return false;
    __shared__ unsigned scanned;
    const unsigned t = threadIdx.x;
    if (t == 0) scanned = 0;
    __syncthreads();
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* columns = meta + 8;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    for (unsigned tile = 0; tile < length; tile += 4 * THREADS) {
        const unsigned first = tile + 4 * t;
        const bool full_tile = tile < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + first)
                                                : load4(scores, first, length);
        const unsigned bits[4] = {words.x, words.y, words.z, words.w};
        unsigned hits = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const bool selected = zero_floor ? (bits[j] != 0 && bits[j] <= 0x7f800000u)
                                             : canonical_key_from_bits(bits[j]) >= old_floor;
            if ((full_tile || first + j < length) && selected) hits |= 1u << j;
        }
        if (!__any_sync(0xffffffffu, hits)) continue;
        const uint4 slots = reserve_sample(&scanned, hits);
        const unsigned pos[4] = {slots.x, slots.y, slots.z, slots.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if ((hits & (1u << j)) && pos[j] < capacity) columns[pos[j]] = first + j;
    }
    __syncthreads();
    const unsigned count = scanned;
    if (!candidate_count_valid(count, a.topk, capacity)) return false;
    finish_compact_columns<THREADS, Index>(a, state, row, columns, count);
    return true;
}

template <uint32_t THREADS, typename Index>
__device__ bool finish_narrow_sample_row(TopkSelectArgs a, Shared<THREADS>& s,
                                                 const unsigned* scores, unsigned row, unsigned length) {
    constexpr unsigned bins = 1024, digit_shift = 2;
    static_assert(bins <= CAP);
    const unsigned origin = scores[0] & ~0xfffu;
    const unsigned t = threadIdx.x;
    for (unsigned bin = t; bin < bins; bin += THREADS) s.keys[bin] = 0;
    if (t == 0) s.write = s.count = 0;
    __syncthreads();
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    bool outside = false;
    for (unsigned tile = 0; tile < length; tile += 4 * THREADS) {
        const unsigned start = tile + 4 * t;
        const bool full_tile = tile < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : load4(scores, start, length);
        const unsigned bits[4] = {words.x, words.y, words.z, words.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const bool valid = full_tile || start + j < length;
            const unsigned digit = (bits[j] - origin) >> digit_shift;
            outside |= valid && digit >= bins;
            if (valid && digit < bins) atomicAdd(s.keys + digit, 1u);
        }
    }
    if (__syncthreads_or(outside)) return false;
    struct HistogramView {
        unsigned* hist;
        unsigned* warps;
        unsigned& threshold;
        unsigned& above;
        unsigned& equal;
    };
    HistogramView histogram{s.keys, s.warps, s.threshold, s.above, s.equal};
    select_hist<THREADS, bins>(histogram, a.topk);
    const unsigned lower = ordered_key_from_bits(origin + (s.threshold << digit_shift));
    const unsigned population = s.equal, remain = a.topk - s.above;
    auto* output = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    finish_failed_interval<THREADS, Index>(a, s, scores, output, length, offset,
        {lower, lower + (1u << digit_shift)}, population, remain, 0xffffffffu, row);
    return true;
}

template <uint32_t THREADS, typename Index, bool FILTER_SHORT, bool FILTER_BATCH, bool CONTIGUOUS_FLAGS>
__device__ __forceinline__ void sample_recover_compact_row(TopkSelectArgs a, uint32_t split) {
    constexpr unsigned WARPS = THREADS / 32;
    if constexpr (FILTER_BATCH) {
        const unsigned policy = *batch_length_flag(a);
        if (policy && policy != sampled_rows) return;
    }
    const unsigned row = blockIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end <= int(a.topk) || unsigned(end) > a.vocab_size) return;
    if constexpr (FILTER_SHORT) {
        if (!valid_row_length(end, a.vocab_size) || !RowLengthWindow::above(split).contains(unsigned(end))) return;
    }
    auto* meta = sample_meta(a, row);
    const unsigned failed = CONTIGUOUS_FLAGS ? batch_length_flag(a)[row] : meta[3];
    if (!failed) return;
    __shared__ SplitWorkUnion<THREADS> work;
    if (failed == 2u) {
        finish_compact_columns<THREADS, Index>(a, work.s, row, meta + 8, meta[1]);
        return;
    }
    if (failed >= 3u) {
        const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
        const bool done = failed == 3u
            ? finish_narrow_sample_row<THREADS, Index>(a, work.s, scores, row, unsigned(end))
            : finish_positive_infinity_indices<THREADS, Index>(a, work.s, scores, row, unsigned(end), meta + 8);
        if (!done) exact_body<THREADS, Index>(a, work.s, row);
        return;
    }
    // An overfull near-zero proposal can often be certified with a tighter
    // positive floor. Keep the full recovery for all other rows.
    if constexpr (THREADS == 512 && FILTER_SHORT && !CONTIGUOUS_FLAGS) {
        if (unsigned(end) >= 32768u && meta[1] > SAMPLE_CAP &&
            (meta[0] == 0x80000000u || meta[0] == 0x80800000u) &&
            finish_stream_near_zero_row<THREADS, Index, true, true>(
                a, unsigned(end), work.hist.hist, &work.s, 0.98f, row)) return;
    }
    // The producer only sets the failure flag after a NaN-free full scan.
    if (try_compact_failed_candidates<THREADS, Index>(a, work.s, row, unsigned(end), meta)) return;
    __shared__ unsigned minimum[WARPS], maximum[WARPS], params[4];
    recover_split_row_coop<THREADS, Index, true>(a, work, minimum, maximum, params, row, 0, 1);
}

}  // namespace detail

template <uint32_t THREADS, unsigned MAX_SAMPLES = 16384u>
__global__ void sample_pivot(TopkSelectArgs a) {
    detail::sample_pivot<THREADS, MAX_SAMPLES>(a);
}

template <uint32_t THREADS, bool LOCAL, bool CERTIFY_SPLIT_BOUNDARY = false, bool PAIRED_LOADS = false>
__global__ void sample_collect(TopkSelectArgs a) {
        if constexpr (!LOCAL && !CERTIFY_SPLIT_BOUNDARY) {
        if (detail::sample_meta(a, blockIdx.x)[0] == 0x80000001u) {
            detail::sample_collect_body<THREADS, false, PAIRED_LOADS, true, true>(a);
            return;
        }
    }
    if constexpr (PAIRED_LOADS)
        detail::sample_collect_body<THREADS, LOCAL, true, false, false, CERTIFY_SPLIT_BOUNDARY>(a);
    else
        detail::sample_collect<THREADS, LOCAL, CERTIFY_SPLIT_BOUNDARY>(a);
}

template <typename Index, SampleCollectSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1) void sample_collect_finish(TopkSelectArgs a, uint32_t split) {
    detail::sample_collect_finish<Spec.threads, Index, Spec.filter_short, Spec.paired_loads,
        Spec.dense_mid_sample, Spec.skip_empty_tiles, Spec.filter_batch, Spec.positive_candidates,
        Spec.max_samples, Spec.positive_columns>(a, split);
}

template <uint32_t THREADS>
__global__ __launch_bounds__(THREADS, 1) void sample_collect_grouped_short_rows(TopkSelectArgs a) {
    detail::sample_collect_grouped_short_rows<THREADS>(a);
}

template <uint32_t THREADS>
__global__ __launch_bounds__(THREADS, 1) void sample_collect_compacted_rows(TopkSelectArgs a) {
    detail::sample_collect_compacted_rows<THREADS>(a);
}

template <uint32_t THREADS, bool CERTIFY_SPLIT_BOUNDARY = false>
__global__ __launch_bounds__(THREADS, 1) void sample_finish_failed_band(TopkSelectArgs a, uint32_t split) {
    detail::sample_finish_failed_band<THREADS, CERTIFY_SPLIT_BOUNDARY>(a, split);
}

template <uint32_t THREADS, typename Index, bool FILTER_SHORT = false,
          bool FILTER_BATCH = false, bool CONTIGUOUS_FLAGS = false>
__global__ __launch_bounds__(THREADS, 1) void sample_recover_compact_row(TopkSelectArgs a, uint32_t split) {
    detail::sample_recover_compact_row<THREADS, Index, FILTER_SHORT, FILTER_BATCH, CONTIGUOUS_FLAGS>(a, split);
}

}  // namespace indexer
