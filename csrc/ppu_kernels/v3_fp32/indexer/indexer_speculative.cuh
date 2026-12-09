#pragma once

#include "indexer_stream_exact.cuh"

namespace indexer {
namespace detail {

__device__ __forceinline__ float estimate_tail_z(unsigned length,unsigned k,float target_factor=1.45f) {
    const float probability=fminf(.49f,target_factor*float(k)/float(length));
    const float t=sqrtf(-2.f*logf(probability));
    return t-(2.515517f+t*(.802853f+t*.010328f))/(1.f+t*(1.432788f+t*(.189269f+t*.001308f)));
}

template <uint32_t THREADS, typename Index>
__device__ void finish_failed_interval(TopkSelectArgs a, Shared<THREADS>& s, const unsigned* scores, Index* out,
                                       unsigned len, int offset, uint2 bounds, unsigned population,
                                       unsigned remaining, unsigned initial_previous_hi = 0xffffffffu,
                                       unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x, lane = t & 31;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15) == 0;
    unsigned previous_hi = initial_previous_hi;
    // Each oversized digit accounts for 8 more significant bits of the actual
    // interval. s.write accumulates disjoint higher bands over successive passes.
    for (unsigned pass = 0;; ++pass) {
        if (pass == 0 && population <= CAP && previous_hi == 0xffffffffu) {
            collect_exact<THREADS, Index, false>(a, s, scores, out, len, bounds, true, offset);
            __syncthreads();
            break;
        }
        const unsigned span = bounds.y - bounds.x;
        const bool whole = remaining == population;
        const bool emit_ties = whole || span <= 1u;
        const bool stage = !emit_ties && population <= CAP;
        const unsigned digit_shift = span > 1u ? unsigned(max(0, 24 - __clz(span - 1u))) : 0u;
        const unsigned higher = a.topk - remaining;
        for (unsigned bin = t; bin < BINS; bin += THREADS) s.hist[bin] = 0;
        if (!t) s.count = 0;
        __syncthreads();
        bool ties_full = false;
        unsigned bin_min = 0xffffffffu, bin_max = 0u;
        const unsigned full = len / (THREADS * 4) * (THREADS * 4);
        for (unsigned base = 0; base < len; base += THREADS * 4) {
            if (emit_ties && !whole && higher == 0) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? *static_cast<const volatile unsigned*>(&s.count) : 0u, 0);
                if (cur >= remaining) break;
            }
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
                const bool is_gt = valid && keys[j] >= bounds.y && keys[j] < previous_hi;
                const bool is_eq = valid && keys[j] >= bounds.x && keys[j] < bounds.y;
                gm |= unsigned(is_gt) << j;
                em |= unsigned(is_eq) << j;
                if (!emit_ties && !stage) {
                    if (is_eq) {
                        bin_min = min(bin_min, keys[j]);
                        bin_max = max(bin_max, keys[j]);
                    }
                    const unsigned bin = is_eq ? ((keys[j] - bounds.x) >> digit_shift) : 256u;
                    const unsigned peers = __match_any_sync(0xffffffffu, bin);
                    if (is_eq && lane == unsigned(__ffs(peers) - 1))
                        atomicAdd(&s.hist[bin], unsigned(__popc(peers)));
                }
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&s.write, gm);
                const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
            }
            if (stage) {
                if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&s.count, em);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        if ((em >> j) & 1u) {
                            s.keys[slots[j]] = keys[j];
                            s.indices[slots[j]] = start + j;
                        }
                }
            } else if (emit_ties) {
                if (whole) {
                    if (__any_sync(0xffffffffu, em)) {
                        const uint4 pos = reserve_sample(&s.count, em);
                        const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                    #pragma unroll
                        for (unsigned j = 0; j < 4; ++j)
                            if ((em >> j) & 1u) out[higher + slots[j]] = Index(start + j) + offset;
                    }
                } else if (!ties_full) {
                    const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? *static_cast<const volatile unsigned*>(&s.count) : 0u, 0);
                    if (cur >= remaining) {
                        ties_full = true;
                    } else if (__any_sync(0xffffffffu, em)) {
                        const uint4 pos = reserve_sample(&s.count, em);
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
        }
        __syncthreads();
        if (emit_ties) return;
        if (stage) break;
        bin_min = __reduce_min_sync(0xffffffffu, bin_min);
        bin_max = __reduce_max_sync(0xffffffffu, bin_max);
        if (lane == 0) { s.minimum[t >> 5] = bin_min; s.warps[t >> 5] = bin_max; }
        __syncthreads();
        const unsigned actual_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? s.minimum[lane] : 0xffffffffu);
        const unsigned actual_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0u);
        __syncthreads();
        select_hist<THREADS, BINS>(s, remaining);
        const unsigned digit = s.threshold;
        remaining -= s.above;
        population = s.equal;
        previous_hi = bounds.y;
        bounds.x += digit << digit_shift;
        bounds.y = bounds.x + min(previous_hi - bounds.x, 1u << digit_shift);
        if (actual_min <= actual_max) {
            bounds.x = max(bounds.x, actual_min);
            if (actual_max < 0xffffffffu) bounds.y = min(bounds.y, actual_max + 1u);
        }
        __syncthreads();
    }
    const unsigned higher = a.topk - remaining;
    if (remaining == population) {
        finish_small_rank_bucket<THREADS, Index, true>(out, offset, s, higher, population, remaining);
    } else if (population <= 64) {
        finish_small_rank_bucket<THREADS, Index, false>(out, offset, s, higher, population, remaining);
    } else {
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        sample_select_direct<THREADS, Index, CAP, true>(selection, s, population, nullptr, row);
    }
}

// A certified failed scan fixes the rank on one side of cutoff. Histogram only
// that side. Intersect its exact boundary with the known side before collecting.
template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void recover_failed_count(TopkSelectArgs a, Shared<THREADS>& s, StreamingHistogram<THREADS>& hist,
                                                  unsigned len, unsigned cutoff, unsigned total,
                                                  unsigned row = blockIdx.x) {
    const unsigned t = threadIdx.x;
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const bool under = total < a.topk;
    const unsigned rank = under ? a.topk - total : a.topk;
    for (unsigned i = t; i < 4096; i += THREADS) hist.hist[i] = 0;
    if (!t) s.write = s.count = 0;
    __syncthreads();
    const auto count = [&](unsigned bits) {
        const bool high = ordered_key_from_bits(bits) >= cutoff;
        if (high != under) atomicAdd(&hist.hist[stream_bin(bits)], 1u);
    };
    for (unsigned col = 4 * t; col + 3 < len; col += 4 * THREADS) {
        const uint4 v = load4(scores, col, len);
        count(v.x); count(v.y); count(v.z); count(v.w);
    }
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    __syncthreads();
    select_hist<THREADS, 4096>(hist, rank);
    const unsigned population = hist.equal, remaining = rank - hist.above;
    uint2 bounds = stream_bounds(hist.threshold);
    if (under) bounds.y = min(bounds.y, cutoff);
    else bounds.x = max(bounds.x, cutoff);
    // In an underfilled row the high side contributes exactly total indices.
    // Full-row collection of all keys >= bounds.y emits them exactly once.

    finish_failed_interval<THREADS, Index>(a, s, scores, out, len, offset, bounds, population, remaining, 0xffffffffu, row);
}

template <uint32_t THREADS, bool STRATIFIED = false, unsigned FIRST_PASS_CAPACITY = 0, unsigned SAMPLE_OVERRIDE = 0>
__device__ unsigned distributed_sample_pivot(const unsigned* scores, unsigned len, unsigned k, Shared<THREADS>& s) {
    constexpr bool FIRST_PASS = FIRST_PASS_CAPACITY != 0;
    constexpr unsigned SAMPLES = SAMPLE_OVERRIDE ? SAMPLE_OVERRIDE : STRATIFIED && !FIRST_PASS ? 4096u : 2048u;
    constexpr unsigned VECTORS = SAMPLES / 4;
    constexpr unsigned GROUPS = (VECTORS + THREADS - 1) / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31;
    unsigned raw[4 * GROUPS] = {};
#pragma unroll
    for (unsigned group = 0; group < GROUPS; ++group) {
        const unsigned vector = t + group * THREADS;
        if (vector < VECTORS) {
            unsigned start;
            if constexpr (STRATIFIED)
                start = sampler_column<SAMPLES>(4 * vector, len, blockIdx.x);
            else
                start = unsigned(uint64_t(vector) * len / VECTORS) & ~3u;
            const uint4 v = *reinterpret_cast<const uint4*>(scores + start);
            raw[4 * group] = ordered_key_from_bits(v.x);
            raw[4 * group + 1] = ordered_key_from_bits(v.y);
            raw[4 * group + 2] = ordered_key_from_bits(v.z);
            raw[4 * group + 3] = ordered_key_from_bits(v.w);
        }
    }
    if constexpr (FIRST_PASS) {
        // On uniform samples let the caller check the full row once.
        const unsigned first = ordered_key_from_bits(scores[0]);
        bool different = false;
    #pragma unroll
        for (unsigned j = 0; j < 4 * GROUPS; ++j) different |= raw[j] != first;
        if (!__syncthreads_or(different)) return 0xffffffffu;
    }
    // The full candidate count certifies the rank before selection.
    const uint64_t numerator = uint64_t(k) * SAMPLES * (FIRST_PASS ? 8u : STRATIFIED ? 7u : 10u);
    const uint64_t denominator = uint64_t(len) * 4;
    unsigned remain = min(SAMPLES, unsigned((numerator + denominator - 1) / denominator) +
                                   (FIRST_PASS ? 0u : STRATIFIED ? 4u : 8u));
    const unsigned target_rank = remain;
    unsigned prefix = 0, mask = 0;
#pragma unroll
    // The initial estimate can use a coarse floor. Recovery uses the exact sample rank.
    for (int bits_shift = 24; bits_shift >= (FIRST_PASS ? 8 : 0); bits_shift -= 8) {
        for (unsigned bin = t; bin < 256; bin += THREADS) s.hist[bin] = 0;
        __syncthreads();
    #pragma unroll
        for (unsigned group = 0; group < GROUPS; ++group) {
            const bool valid = t + group * THREADS < VECTORS;
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned key = raw[4 * group + j];
                const unsigned tag = valid && (key & mask) == prefix ? (key >> bits_shift) & 255u : 256u;
                const unsigned peers = __match_any_sync(0xffffffffu, tag);
                if (tag < 256 && lane == unsigned(__ffs(peers) - 1))
                    atomicAdd(&s.hist[tag], unsigned(__popc(peers)));
            }
        }
        __syncthreads();
        select_hist<THREADS, 256>(s, remain);
        remain -= s.above;
        prefix |= s.threshold << bits_shift;
        mask |= 255u << bits_shift;
        __syncthreads();
    }
    if constexpr (FIRST_PASS) {
        // The coarse floor includes every member of the boundary bucket.
        // Leave room for sampling error before attempting a full-row collection.
        const unsigned sampled_candidates = target_rank + s.equal - remain;
        if (2u * uint64_t(sampled_candidates) * len > uint64_t(FIRST_PASS_CAPACITY) * SAMPLES)
            return 0xffffffffu;
    }
    return prefix;
}

// The first scan kept every key at or above upper. In the stratified
// recovery, count strictly better keys separately from boundary ties.
template <uint32_t THREADS, unsigned Capacity, bool Stratified, typename Item>
__device__ __forceinline__ unsigned extend_underfilled(unsigned k, Shared<THREADS>& s,
                const unsigned* x, unsigned len, unsigned upper, Item (&candidates)[Capacity]) {
    constexpr unsigned WARPS = THREADS / 32;
    if constexpr (Stratified) {
        if (k > CAP) return s.eqwrite;
    }
    unsigned lower = 0;
    if constexpr (Stratified && THREADS == 512) {
        constexpr unsigned samples = 256, sample_warps = samples / 32;
        constexpr unsigned near_zero = 0x38800000u;
        const unsigned initial = s.eqwrite;
        if (initial < k && k - initial <= 32u && upper > 0x80000000u + near_zero) {
            const unsigned t = threadIdx.x, lane = t & 31u;
            if (t < samples) {
                const unsigned bits = x[(uint64_t(len) * (2u * t + 1u)) / (2u * samples)];
                const unsigned small = bits <= near_zero ? bits : 0u;
                const unsigned highest = __reduce_max_sync(0xffffffffu, small);
                const unsigned second = __reduce_max_sync(0xffffffffu, small < highest ? small : 0u);
                if (lane == 0) {
                    s.warps[t >> 5] = highest;
                    s.minimum[t >> 5] = second;
                }
            }
            __syncthreads();
            const unsigned first = lane < sample_warps ? s.warps[lane] : 0u;
            const unsigned maximum = __reduce_max_sync(0xffffffffu, first);
            const unsigned sampled = __reduce_max_sync(0xffffffffu,
                lane >= sample_warps ? 0u : first < maximum ? first : s.minimum[lane]);
            if (sampled) lower = ordered_key_from_bits(sampled);
        }
    }
    if (!lower) lower = distributed_sample_pivot<THREADS, Stratified>(x, len, k, s);
    if (lower >= upper) return s.eqwrite;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    auto store = [&](unsigned pos, unsigned key, unsigned col) {
        if constexpr (std::is_same_v<Item, uint2>) candidates[pos] = uint2{key, col};
        else candidates[pos] = col;
    };
    auto append = [&](uint4 values, unsigned col, bool full) {
        const unsigned bits[] = {values.x, values.y, values.z, values.w};
        unsigned keys[4], keep = 0, equal = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            keys[j] = ordered_key_from_bits(bits[j]);
            const bool in_range = (full || col+j < len) && keys[j] < upper;
            keep |= unsigned(in_range && (Stratified ? keys[j] > lower : keys[j] >= lower)) << j;
            if constexpr (Stratified) equal |= unsigned(in_range && keys[j] == lower) << j;
        }
        if (__any_sync(0xffffffffu, keep)) {
            const uint4 slots = reserve_sample(&s.eqwrite, keep);
            const unsigned positions[] = {slots.x, slots.y, slots.z, slots.w};
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if ((keep & (1u<<j)) && positions[j] < Capacity)
                    store(positions[j], keys[j], col+j);
        }
        if constexpr (Stratified) {
            if (__any_sync(0xffffffffu, equal)) {
                // Once K ties have been retained, later equal keys cannot
                // affect the result. Keep scanning for strictly better keys.
                const unsigned used = __shfl_sync(0xffffffffu, lane == 0 ?
                    *static_cast<const volatile unsigned*>(&s.count) : 0u, 0);
                if (used < k) {
                    const uint4 slots = reserve_sample(&s.count, equal);
                    const unsigned pos[] = {slots.x, slots.y, slots.z, slots.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        if ((equal & (1u<<j)) && pos[j] < k) s.indices[pos[j]] = col+j;
                }
            }
        }
    };
    const unsigned tiles = len / 128;
    for (unsigned tile = warp; tile < tiles; tile += WARPS) {
        const unsigned col = tile * 128 + lane * 4;
        append(*reinterpret_cast<const uint4*>(x + col), col, true);
    }
    if ((len % 128) && tiles % WARPS == warp) {
        const unsigned col = tiles * 128 + lane * 4;
        append(load4(x,col,len),col,false);
    }
    __syncthreads();
    if constexpr (Stratified) {
        const unsigned better = s.eqwrite;
        const unsigned take = better < k ? min(k - better, s.count) : 0;
        for (unsigned i = threadIdx.x; i < take; i += THREADS)
            store(better+i, lower, s.indices[i]);
        __syncthreads();
        if (!threadIdx.x) s.count = 0;
        __syncthreads();
        return better + take;
    }
    return s.eqwrite;
}

template <uint32_t THREADS, typename Index>
__device__ bool finish_positive_infinity_indices(TopkSelectArgs a, Shared<THREADS>& s,
                                                        const unsigned* scores,
                                                        unsigned row, unsigned length,
                                                        unsigned* scratch_indices) {
    if (a.return_value || a.sorted_value || a.sorted_index) return false;
    constexpr unsigned sample_count = 256;
    constexpr unsigned positive_infinity = 0x7f800000u;
    const unsigned t = threadIdx.x;
    const bool sampled_inf = t < sample_count &&
        scores[(uint64_t(length) * (2 * t + 1)) / (2 * sample_count)] == positive_infinity;
    const unsigned inf_count = __syncthreads_count(sampled_inf);
    // The sample only decides whether to try. The full scan below certifies
    // the count and checks every valid score for NaNs.
    if (2u * inf_count * length < sample_count * a.topk) return false;
    if (t == 0) s.count = 0;
    __syncthreads();
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const unsigned offset = a.output_idx_offset ? unsigned(a.output_idx_offset[row]) : 0u;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    bool have_nan = false;
    const auto collect = [&](uint4 input, unsigned start, bool full) {
        const unsigned bits[4] = {input.x, input.y, input.z, input.w};
        unsigned matches = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full || start + j < length) {
                have_nan |= is_nan_bits(bits[j]);
                matches |= unsigned(bits[j] == positive_infinity) << j;
            }
        }
        if (__any_sync(0xffffffffu, matches)) {
            const uint4 reserved = reserve_sample(&s.count, matches);
            const unsigned slots[4] = {reserved.x, reserved.y, reserved.z, reserved.w};
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if ((matches & (1u << j)) && slots[j] < a.topk)
                    scratch_indices[slots[j]] = start + j;
        }
    };
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    for (unsigned base = 0; base < length; base += 4 * THREADS) {
        const unsigned start = base + 4 * t;
        const bool full_tile = base < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                      : load4(scores, start, length);
        collect(words, start, full_tile);
    }
    if (__syncthreads_or(have_nan)) {
        if (t == 0) {
            if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else out[0] = 0x3f3f3f3f;
        }
        return true;
    }
    if (s.count < a.topk) return false;
    for (unsigned slot = t; slot < a.topk; slot += THREADS)
        out[slot] = Index(scratch_indices[slot] + offset);
    return true;
}

template <uint32_t THREADS>
__device__ unsigned sample_quantized_tail_floor(Shared<THREADS>& state,
                                                         const unsigned* scores, unsigned length) {
    constexpr unsigned samples = 256, sample_warps = samples / 32;
    const unsigned t = threadIdx.x, lane = t & 31u;
    __shared__ bool quantized;
    if (t < 32u) {
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
        const unsigned key = ordered_key_from_bits(bits) >> 16;
        const unsigned low = __reduce_min_sync(0xffffffffu,key);
        const unsigned high = __reduce_max_sync(0xffffffffu,key);
        const bool format = __all_sync(0xffffffffu, (bits & 0xffffu) == 0 && !is_nan_bits(bits));
        bool diverse = false;
        if (format && high - low >= 32u && high < 0xff80u) {
            unsigned previous = 0x8000u;
        #pragma unroll
            for (unsigned rank = 0; rank < 4; ++rank)
                previous = __reduce_min_sync(0xffffffffu, key > previous ? key : 0xffffffffu);
            diverse = previous != 0xffffffffu;
        }
        if (t == 0) quantized = diverse;
    }
    __syncthreads();
    if (!quantized) return 0;
    if (t < samples) {
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) / (2u * samples)];
        const unsigned key = __reduce_max_sync(0xffffffffu,
            (bits & 0xffffu) == 0 && !is_nan_bits(bits) ? ordered_key_from_bits(bits) >> 16 : 0u);
        if (lane == 0) state.warps[t >> 5] = key;
    }
    __syncthreads();
    const unsigned peak = __reduce_max_sync(0xffffffffu,lane < sample_warps ? state.warps[lane] : 0u);
    // Trial floor only. A successful candidate list still scans the entire
    // valid row, detects NaNs, and proves the required rank.
    return peak >= 4u && peak < 0xff80u ? (peak - 4u) << 16 : 0u;
}

// A degenerate moment estimate commonly signals equal scores. Verify the
// entire valid prefix before returning arbitrary tied indices. Each warp
// stops at its first mismatch so mixed rows can fall back promptly.
template <uint32_t THREADS, typename Index>
__device__ bool finish_uniform_indices(TopkSelectArgs a, const unsigned* scores,
                                       unsigned row, unsigned len) {
    if (a.return_value || a.sorted_value || a.sorted_index || a.topk != 512)
        return false;
    const unsigned first = scores[0];
    if (is_nan_bits(first)) return false;
    const unsigned t = threadIdx.x, lane = t & 31, vectors = len / 4;
    bool different = false;
    for (unsigned base = t - lane; base < vectors; base += THREADS) {
        const unsigned vec = base + lane;
        if (vec < vectors) {
            const uint4 v = load4(scores, 4 * vec, len);
            different = (v.x != first || v.y != first || v.z != first || v.w != first);
        }
        if (__any_sync(0xffffffffu, different)) break;
    }
    if (t < len % 4) different |= scores[4 * vectors + t] != first;
    if (__syncthreads_or(different)) return false;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    write_short_indices<Index, THREADS>(out, a.topk, len, offset, 0);
    return true;
}

template <uint32_t THREADS>
__device__ bool prefer_rank_sample(const unsigned* scores, unsigned length) {
    const unsigned t = threadIdx.x;
    __shared__ bool prefer;
    if (t < 32u) {
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
        const unsigned magnitude = bits & 0x7fffffffu;
        const unsigned peak = __reduce_max_sync(0xffffffffu, magnitude);
        const unsigned cutoff = peak > 0x02800000u ? peak - 0x02000000u : 0u;
        const unsigned small = __popc(__ballot_sync(0xffffffffu, magnitude && magnitude < cutoff));
        if (t == 0) prefer = peak < 0x7f800000u && small >= 16u;
    }
    __syncthreads();
    return prefer;
}

template <uint32_t THREADS>
__device__ unsigned sample_bimodal_floor(Shared<THREADS>& state, const unsigned* scores, unsigned length) {
    constexpr unsigned samples = 256u, sample_warps = samples / 32u;
    const unsigned t = threadIdx.x, lane = t & 31u;
    __shared__ bool try_band;
    if (t < 32u) {
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
        const unsigned tiny = __popc(__ballot_sync(0xffffffffu, bits > 0u && bits < TINY_POSITIVE_LIMIT));
        const unsigned negative = __popc(__ballot_sync(0xffffffffu, bits >= 0x80000000u + TINY_POSITIVE_LIMIT));
        if (t == 0) try_band = tiny >= 2u && negative >= 8u;
    }
    __syncthreads();
    if (!try_band) return 0;
    if (t < samples) {
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) / (2u * samples)];
        const unsigned peak = __reduce_max_sync(0xffffffffu, bits < TINY_POSITIVE_LIMIT ? bits : 0u);
        if (lane == 0) state.warps[t >> 5] = peak;
    }
    __syncthreads();
    const unsigned peak = __reduce_max_sync(0xffffffffu, lane < sample_warps ? state.warps[lane] : 0u);
    const unsigned floor = __float_as_uint(__uint_as_float(peak) * 0.875f);
    // The subsequent full-row scan still certifies rank, bounds and NaNs.
    return floor >= 0x00800000u ? floor | 0x80000000u : 0u;
}

template <uint32_t THREADS, bool SKIP_PROBE = false>
__device__ unsigned sample_integer_tail_floor(TopkSelectArgs a, unsigned row, unsigned length) {
    constexpr unsigned samples = 256, sample_warps = samples / 32;
    const unsigned t = threadIdx.x, lane = t & 31u;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    __shared__ unsigned enabled, maxima[sample_warps];
    if constexpr (!SKIP_PROBE) {
        if (t < 32u) {
            const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
            const float value = __uint_as_float(bits);
            const unsigned key = ordered_key_from_bits(bits);
            const unsigned low = __reduce_min_sync(0xffffffffu,key);
            const unsigned high = __reduce_max_sync(0xffffffffu,key);
            const float vlow = __uint_as_float(low & 0x80000000u ? low ^ 0x80000000u : ~low);
            const float vhigh = __uint_as_float(high & 0x80000000u ? high ^ 0x80000000u : ~high);
            const bool integral = __all_sync(0xffffffffu,(bits & 0x7fffffffu) < 0x4b000000u && value == truncf(value));
            const float span = vhigh - vlow;
            if (t == 0) enabled = integral && span * 4.f >= length && span <= 2.f * length;
        }
        __syncthreads();
        if (!enabled) return 0;
    }
    if (t < samples) {
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) / (2u * samples)];
        const unsigned local = __reduce_max_sync(0xffffffffu,
            (bits & 0x7fffffffu) < 0x4b000000u ? ordered_key_from_bits(bits) : 0u);
        if (lane == 0) maxima[t >> 5] = local;
    }
    __syncthreads();
    const unsigned max_key = __reduce_max_sync(0xffffffffu,lane < sample_warps ? maxima[lane] : 0u);
    const unsigned bits = max_key & 0x80000000u ? max_key ^ 0x80000000u : ~max_key;
    const float floor = __uint_as_float(bits) - float(a.topk + (a.topk / 4u));
    // Collection still counts every score above this floor over the entire row.
    return ordered_key_from_bits(__float_as_uint(floor));
}

// Try one scan for a complete list.
// If the count falls outside capacity, certify the rank using the same
// sample's histogram range and the full row.
template <uint32_t THREADS, typename Index, bool SKIP_SHORT, unsigned CANDIDATE_CAP, bool DISTRIBUTED,
         bool RETAIN_UNDER, bool DENSE_RANK, bool SHORT_SUBSET, typename Candidate, typename RecoveryHistogram>
__device__ void speculative_body(
        TopkSelectArgs a, Shared<THREADS>& s, unsigned& origin, unsigned& shift, unsigned& candidate_key,
        Candidate (&candidates)[CANDIDATE_CAP], unsigned* sparse_columns,
        RecoveryHistogram* recovery_histogram, uint32_t split) {
    constexpr unsigned WARPS = THREADS / 32;
    constexpr bool COLUMNS_ONLY = std::is_same_v<Candidate, unsigned>;
    constexpr bool SAMPLE_OUTLIER = !SHORT_SUBSET && (COLUMNS_ONLY || (DISTRIBUTED && RETAIN_UNDER));
    constexpr unsigned SAMPLE_COUNT = SHORT_SUBSET ? 1024u : 2048u;
    constexpr unsigned SEGMENT = 128;
    constexpr unsigned SEGMENTS = SAMPLE_COUNT / SEGMENT;
    constexpr unsigned INTERIOR = BINS - 2;
    static_assert(CANDIDATE_CAP == 4096 || CANDIDATE_CAP == 8192 || (SHORT_SUBSET && CANDIDATE_CAP == CAP));
    const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const bool reverse = SKIP_SHORT && COLUMNS_ONLY && a.end_ptr && a.end_ptr[0] < a.end_ptr[a.batch_size - 1];
    const unsigned row = reverse ? a.batch_size - 1u - blockIdx.x : blockIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (!valid_row_length(end, a.vocab_size)) return;
    if constexpr (SKIP_SHORT) {
        if (!RowLengthWindow::above(split).contains(unsigned(end))) return;
    }
    if constexpr (SHORT_SUBSET) {
        if (!RowLengthWindow::up_to(split).contains(unsigned(end))) return;
    }
    const unsigned resident_limit = COLUMNS_ONLY ? 24576u : 16384u;
    const unsigned minimum_length = SHORT_SUBSET ? 512u : (a.vocab_size <= resident_limit ? 8192u : 16384u);
    if (end < int(max(minimum_length, 4 * a.topk)) || unsigned(end) > a.vocab_size) {
        exact_body<THREADS, Index>(a, s, row);
        return;
    }
    const unsigned len = end;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;

    if constexpr ((COLUMNS_ONLY && !SHORT_SUBSET) || (THREADS == 512 && DISTRIBUTED && RETAIN_UNDER)) {
        if (a.topk == 512u && sample_sparse_positive<THREADS>(scores, len) &&
            finish_sparse_positive_row<THREADS, Index>(a, len, sparse_columns, row)) return;
    }
    __shared__ bool sampled_outlier;
    const auto estimate_moments = [&] {
        float sum = 0.f, squares = 0.f;
        unsigned max_magnitude = 0;
        for (unsigned vector = t; vector < SAMPLE_COUNT / 4; vector += THREADS) {
            const unsigned segment = (vector / (SEGMENT / 4) * len / SEGMENTS) & ~3u;
            const uint4 v = *reinterpret_cast<const uint4*>(scores + segment + (vector & 31) * 4);
            const float x0 = __uint_as_float(v.x), x1 = __uint_as_float(v.y);
            const float x2 = __uint_as_float(v.z), x3 = __uint_as_float(v.w);
            sum += (x0 + x1) + (x2 + x3);
            if constexpr (SAMPLE_OUTLIER) {
                max_magnitude = max(max_magnitude, max(max(v.x & 0x7fffffffu, v.y & 0x7fffffffu),
                                                       max(v.z & 0x7fffffffu, v.w & 0x7fffffffu)));
            }
            squares = fmaf(x0, x0, squares);
            squares = fmaf(x1, x1, squares);
            squares = fmaf(x2, x2, squares);
            squares = fmaf(x3, x3, squares);
        }
        for (unsigned step = 16; step; step >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, step);
            squares += __shfl_down_sync(0xffffffffu, squares, step);
        }
        if constexpr (SAMPLE_OUTLIER) {
            max_magnitude = __reduce_max_sync(0xffffffffu, max_magnitude);
            if (!lane) s.hist[warp] = max_magnitude;
        }
        if (!lane) {
            s.minimum[warp] = __float_as_uint(sum);
            s.warps[warp] = __float_as_uint(squares);
        }
        __syncthreads();
        if (!warp) {
            sum = lane < WARPS ? __uint_as_float(s.minimum[lane]) : 0.f;
            squares = lane < WARPS ? __uint_as_float(s.warps[lane]) : 0.f;
            for (unsigned step = 16; step; step >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, step);
                squares += __shfl_down_sync(0xffffffffu, squares, step);
            }
            unsigned peak = 0;
            if constexpr (SAMPLE_OUTLIER)
                peak = __reduce_max_sync(0xffffffffu, lane < WARPS ? s.hist[lane] : 0u);
            if (!lane) {
                constexpr unsigned INVALID_SHIFT = 32;
                const float mean = sum / SAMPLE_COUNT;
                const float sd = sqrtf(fmaxf(0.f, fmaf(-mean, mean, squares / SAMPLE_COUNT)));
                const unsigned lo = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, 4.f), sd, mean));
                const unsigned hi = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, .25f), sd, mean));
                const unsigned le = ordered_key_from_bits(lo), he = ordered_key_from_bits(hi);
                float limit = a.vocab_size <= 32768 ? 3.0f : 4.f;
                if constexpr (SAMPLE_OUTLIER) {
                    sampled_outlier = peak < 0x7f800000u && sd > 0.f &&
                                      __uint_as_float(peak) > fabsf(mean) + 7.f * sd;
                    // Tighten only the initial floor for rows whose sampled
                    // magnitudes fit the moment estimate. Capacity and the
                    // exact fallback stay available for any observed count.
                    if (!sampled_outlier && (!COLUMNS_ONLY || (a.topk == 512u && len > 32768u)))
                        limit = 2.f;
                }
                const float margin = SHORT_SUBSET ? 1.41421356f : fminf(limit, float(CANDIDATE_CAP) / (2.f * a.topk));
                candidate_key = ordered_key_from_bits(__float_as_uint(fmaf(estimate_tail_z(len, a.topk, margin),
                                                                  sd, mean)));
                origin = le;
                shift = INVALID_SHIFT;
                if ((lo & 0x7fffffffu) < 0x7f800000u && (hi & 0x7fffffffu) < 0x7f800000u && le < he) {
                    const unsigned sized = unsigned(max(0, 24 - __clz(he - le)));
                    if (uint64_t(le) + (uint64_t(INTERIOR) << sized) <= 0xffffffffu) shift = sized;
                }
                s.write = s.count = s.nan = s.eqwrite = 0;
            }
        }
        __syncthreads();
    };
    bool have_moments = true;
    if constexpr (DISTRIBUTED && RETAIN_UNDER) {
        unsigned floor = sample_integer_tail_floor<THREADS>(a, row, len);
        if (!floor && a.topk == 512) floor = sample_bimodal_floor<THREADS>(s, scores, len);
        if (floor) {
            if (!t) {
                candidate_key = floor;
                s.write = s.count = s.eqwrite = s.nan = 0;
            }
            __syncthreads();
            have_moments = false;
        }
    }
    if constexpr (DENSE_RANK || DISTRIBUTED && RETAIN_UNDER) {
        const bool prefer_rank = have_moments && ((DENSE_RANK && len == a.vocab_size) ||
                                  (DISTRIBUTED && RETAIN_UNDER && prefer_rank_sample<THREADS>(scores, len)));
        if (prefer_rank) {
            const unsigned pivot = distributed_sample_pivot<THREADS, true, CANDIDATE_CAP>(scores, len, a.topk, s);
            have_moments = pivot == 0xffffffffu;
            if (!have_moments) {
                if (!t) {
                    candidate_key = pivot;
                    s.write = s.count = s.eqwrite = s.nan = 0;
                }
                __syncthreads();
            }
        }
    }
    if (have_moments) estimate_moments();
    if constexpr (DISTRIBUTED && RETAIN_UNDER) {
        if (have_moments && shift < 32u) {
            unsigned floor = sample_quantized_tail_floor<THREADS>(s, scores, len);
            if (!floor && sampled_outlier) {
                const unsigned pivot = distributed_sample_pivot<THREADS, true, CANDIDATE_CAP, 1024u>(scores, len, a.topk, s);
                if (pivot != 0xffffffffu) floor = pivot;
            }
            if (floor) {
                if (t == 0) candidate_key = floor;
                __syncthreads();
            }
        }
    }
    auto* digits = reinterpret_cast<unsigned*>(candidates);
    if (have_moments && shift >= 32) {
        if (finish_uniform_indices<THREADS, Index>(a, scores, row, len) ||
            (a.topk * sizeof(unsigned) <= sizeof(candidates) &&
             finish_positive_infinity_indices<THREADS, Index>(a, s, scores, row, len, digits)))
            return;
        if constexpr (sizeof(candidates) >= 4096u * sizeof(unsigned)) {
            if (finish_narrow_indices<THREADS, Index>(a, s, scores, row, len, digits)) return;
        }
        exact_body<THREADS, Index>(a, s, row);
        return;
    }
    if constexpr (COLUMNS_ONLY && !SHORT_SUBSET) {
        if (a.topk == 512 && len > 32768u) {
            unsigned floor = sample_integer_tail_floor<THREADS>(a, row, len);
            if (!floor) floor = sample_bimodal_floor<THREADS>(s, scores, len);
            if (!floor) floor = sample_quantized_tail_floor<THREADS>(s, scores, len);
            if (!floor && (sampled_outlier || prefer_rank_sample<THREADS>(scores, len))) {
                const unsigned pivot = distributed_sample_pivot<THREADS, true, CANDIDATE_CAP, 1024u>(scores, len, a.topk, s);
                if (pivot != 0xffffffffu) floor = pivot;
            }
            if (floor) {
                if (t == 0) candidate_key = floor;
                __syncthreads();
            }
        }
    }
    const bool try_narrow = !COLUMNS_ONLY && have_moments && shift <= 6u;
    if (try_narrow && finish_narrow_indices<THREADS, Index>(a, s, scores, row, len, digits)) return;
    constexpr unsigned attempts = DISTRIBUTED && !COLUMNS_ONLY ? 2u : 1u;
    for (unsigned attempt = 0; attempt < attempts; ++attempt) {
        const unsigned capture_key = candidate_key;
        const bool safe_float_cmp = COLUMNS_ONLY ? capture_key != 0x80000000u :
            capture_key <= 0x7f800000u || (capture_key >= 0x80800000u && capture_key <= 0xff800000u);
        const float capture_val = __uint_as_float(capture_key & 0x80000000u ? capture_key ^ 0x80000000u : ~capture_key);
        unsigned magnitude = 0;
        auto histogram = [&](uint4 v, unsigned start, bool full) {
            const unsigned bits[4] = {v.x, v.y, v.z, v.w};
            unsigned keep = 0;
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (full || start + j < len) {
                    magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                    const bool hit = !COLUMNS_ONLY && safe_float_cmp ?
                        __uint_as_float(bits[j]) >= capture_val : ordered_key_from_bits(bits[j]) >= capture_key;
                    keep |= unsigned(hit) << j;
                }
            }
            if (__any_sync(0xffffffffu, keep)) {
                const uint4 assigned = reserve_sample(&s.eqwrite, keep);
                const unsigned positions[4] = {assigned.x, assigned.y, assigned.z, assigned.w};
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    if ((keep & (1u << j)) && positions[j] < CANDIDATE_CAP) {
                        if constexpr (COLUMNS_ONLY) candidates[positions[j]] = start + j;
                        else candidates[positions[j]] = uint2{ordered_key_from_bits(bits[j]), start + j};
                    }
                }
            }
        };
        const unsigned full = len / 128;
        unsigned tile = warp;
        if constexpr (!COLUMNS_ONLY && THREADS == 512 && RETAIN_UNDER && !DISTRIBUTED) {
            // One candidate reservation covers four vector loads per lane.
            constexpr unsigned vectors_per_lane = K512_COMPACT_VECTORS;
            for (; tile + (vectors_per_lane - 1) * WARPS < full; tile += vectors_per_lane * WARPS) {
                unsigned hits = 0;
            #pragma unroll
                for (unsigned i = 0; i < vectors_per_lane; ++i) {
                    const unsigned start = (tile + i * WARPS) * 128 + lane * 4;
                    const uint4 v = *reinterpret_cast<const uint4*>(scores + start);
                    const unsigned bits[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                        hits |= unsigned(ordered_key_from_bits(bits[j]) >= capture_key) << (4 * i + j);
                    }
                }
                if (!__any_sync(0xffffffffu, hits != 0)) continue;
                // Keep the full count even after the candidate buffer fills.
                const unsigned count = __popc(hits);
                unsigned inclusive = count;
            #pragma unroll
                for (unsigned offset = 1; offset < 32; offset <<= 1) {
                    const unsigned previous = __shfl_up_sync(0xffffffffu, inclusive, offset);
                    if (lane >= offset) inclusive += previous;
                }
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&s.eqwrite, inclusive);
                unsigned pos = __shfl_sync(0xffffffffu, base, 31) + inclusive - count;
                while (hits && pos < CANDIDATE_CAP) {
                    const unsigned j = __ffs(hits) - 1;
                    const unsigned index = (tile + (j / 4) * WARPS) * 128 + lane * 4 + (j % 4);
                    candidates[pos++] = uint2{ordered_key_from_bits(scores[index]), index};
                    hits &= hits - 1u;
                }
            }
        }
        if constexpr (COLUMNS_ONLY) {
            const auto keep_mask = [&](uint4 v) {
                const unsigned bits[4] = {v.x, v.y, v.z, v.w};
                unsigned keep = 0;
            #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                    const bool hit = safe_float_cmp ? (__uint_as_float(bits[j]) >= capture_val)
                                                    : (ordered_key_from_bits(bits[j]) >= capture_key);
                    keep |= unsigned(hit) << j;
                }
                return keep;
            };
            for (; tile + WARPS < full; tile += 2u * WARPS) {
                const unsigned first = tile * 128u + lane * 4u;
                const unsigned second = first + WARPS * 128u;
                uint4 first_words{}, second_words{};
                load_global_pair(scores + first, scores + second, first_words, second_words);
                const unsigned first_mask = keep_mask(first_words);
                const unsigned second_mask = keep_mask(second_words);
                const unsigned count = __popc(first_mask) + __popc(second_mask);
                if (!__any_sync(0xffffffffu, count)) continue;
                unsigned scan = count;
            #pragma unroll
                for (unsigned offset = 1; offset < 32; offset <<= 1) {
                    const unsigned previous = __shfl_up_sync(0xffffffffu, scan, offset);
                    if (lane >= offset) scan += previous;
                }
                unsigned start = 0;
                if (lane == 31u) start = atomicAdd(&s.eqwrite, scan);
                unsigned pos = __shfl_sync(0xffffffffu, start, 31) + scan - count;
                const auto append = [&](unsigned mask, unsigned column) {
                #pragma unroll
                    for (unsigned j = 0; j < 4; ++j) if (mask & (1u << j)) {
                        if (pos < CANDIDATE_CAP) candidates[pos] = column + j;
                        ++pos;
                    }
                };
                append(first_mask, first);
                append(second_mask, second);
            }
        } else if constexpr (THREADS == 512 && DISTRIBUTED && RETAIN_UNDER) {
            for (; tile + WARPS < full; tile += 2u * WARPS) {
                const unsigned first = tile * 128u + lane * 4u;
                const unsigned second = first + WARPS * 128u;
                uint4 first_words{}, second_words{};
                load_global_pair(scores + first, scores + second, first_words, second_words);
                histogram(first_words, first, true);
                histogram(second_words, second, true);
            }
        }
        for (; tile < full; tile += WARPS) {
            const unsigned start = tile * 128 + lane * 4;
            histogram(*reinterpret_cast<const uint4*>(scores + start), start, true);
        }
        if (len % 128 && full % WARPS == warp) {
            const unsigned start = full * 128 + lane * 4;
            histogram(load4(scores, start, len), start, false);
        }
        const bool nan = __any_sync(0xffffffffu, magnitude > 0x7f800000u);
        if (!lane) {
            if (nan) atomicOr(&s.nan, 1u);
        }
        __syncthreads();
        if (s.nan) {
            exact_body<THREADS, Index>(a, s, row);
            return;
        }
        const unsigned primary_count = s.eqwrite;
        unsigned total = primary_count;
        if constexpr (COLUMNS_ONLY || RETAIN_UNDER) {
            if (total < a.topk && (!COLUMNS_ONLY || (len >= 32768u && a.topk == 512u))) {
                total = extend_underfilled<THREADS, CANDIDATE_CAP, COLUMNS_ONLY || THREADS == 512>(
                    a.topk, s, scores, len, capture_key, candidates);
            }
        }
        // Certification uses the observed full-row count. An over-capacity
        // list cannot authorize output, regardless of how many items fit.
        if (candidate_count_valid(total, a.topk, CANDIDATE_CAP)) {
            const auto* pairs = reinterpret_cast<const uint2*>(candidates);
            if (total <= 1024)
                sample_select_direct<THREADS, Index, 1024, false, COLUMNS_ONLY>(a, s, total, pairs, row);
            else if constexpr (!SHORT_SUBSET) {
                if (total <= 2048)
                    sample_select_direct<THREADS, Index, 2048, false, COLUMNS_ONLY>(a, s, total, pairs, row);
                else if (total <= 4096)
                    sample_select_direct<THREADS, Index, 4096, false, COLUMNS_ONLY>(a, s, total, pairs, row);
                else if constexpr (CANDIDATE_CAP > 4096)
                    sample_select_direct<THREADS, Index, CANDIDATE_CAP, false, COLUMNS_ONLY>(a, s, total, pairs, row);
            }
            return;
        }
        if constexpr (SHORT_SUBSET) {
            exact_body<THREADS, Index>(a, s, row);
            return;
        } else if constexpr (COLUMNS_ONLY) {
            if (finish_narrow_indices<THREADS, Index>(a, s, scores, row, len, digits)) return;
            recover_failed_count<THREADS, Index>(a, s, *recovery_histogram, len, capture_key, primary_count, row);
            return;
        } else if constexpr (DISTRIBUTED) {
            if (attempt == 0) {
                const unsigned pivot = distributed_sample_pivot<THREADS>(scores, len, a.topk, s);
                if (!t) {
                    candidate_key = pivot;
                    s.eqwrite = 0;
                }
                __syncthreads();
            }
        }
    }
    if (!try_narrow && finish_narrow_indices<THREADS, Index>(a, s, scores, row, len, digits)) return;
    if (!have_moments) {
        estimate_moments();
        if (shift >= 32) {
            if (finish_uniform_indices<THREADS, Index>(a, scores, row, len) ||
                finish_positive_infinity_indices<THREADS, Index>(a, s, scores, row, len, digits)) return;
            exact_body<THREADS, Index>(a, s, row);
            return;
        }
    }
    for (unsigned bin = t; bin < BINS; bin += THREADS) s.hist[bin] = 0;
    __syncthreads();
    const unsigned base_key = origin, bits_shift = shift;
    unsigned below = 0, above = 0, magnitude = 0;
    auto histogram = [&](uint4 v, unsigned start, bool full) {
        const unsigned bits[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full || start + j < len) {
                magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                const unsigned key = ordered_key_from_bits(bits[j]);
                if (key < base_key) {
                    ++below;
                } else {
                    const unsigned bin = (key - base_key) >> bits_shift;
                    if (bin >= INTERIOR) ++above;
                    else atomicAdd(&s.hist[1 + bin], 1u);
                }
            }
        }
    };
    const unsigned full = len / 128;
    for (unsigned tile = warp; tile < full; tile += WARPS) {
        const unsigned start = tile * 128 + lane * 4;
        histogram(*reinterpret_cast<const uint4*>(scores + start), start, true);
    }
    if (len % 128 && full % WARPS == warp) {
        const unsigned start = full * 128 + lane * 4;
        histogram(load4(scores, start, len), start, false);
    }
    below = __reduce_add_sync(0xffffffffu, below);
    above = __reduce_add_sync(0xffffffffu, above);
    const bool nan = __any_sync(0xffffffffu, magnitude > 0x7f800000u);
    if (!lane) {
        if (below) atomicAdd(&s.hist[0], below);
        if (above) atomicAdd(&s.hist[BINS - 1], above);
        if (nan) atomicOr(&s.nan, 1u);
    }
    __syncthreads();
    if (s.nan) {
        exact_body<THREADS, Index>(a, s, row);
        return;
    }
    select_hist<THREADS, BINS>(s, a.topk);
    const unsigned bin = s.threshold, ties = s.equal;
    if (!bin || bin == BINS - 1 || ties > CAP) {
        exact_body<THREADS, Index>(a, s, row);
        return;
    }
    const unsigned start = base_key + ((bin - 1) << bits_shift);
    const uint2 bounds{start, start + (1u << bits_shift)};
    const unsigned higher = s.above, remaining = a.topk - s.above;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    collect_exact<THREADS, Index, false>(a, s, scores, out, len, bounds, true, offset);
    __syncthreads();
    if (ties == remaining) {
        finish_small_rank_bucket<THREADS, Index, true>(out, offset, s, higher, ties, remaining);
    } else if (ties <= 64) {
        finish_small_rank_bucket<THREADS, Index, false>(out, offset, s, higher, ties, remaining);
    } else {
        // The first two scans already wrote the higher ranks and filled
        // this complete boundary list. Select only the remaining ranks.
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        sample_select_direct<THREADS, Index, CAP, true>(selection, s, ties, nullptr);
    }
}

template <uint32_t THREADS, typename Index, bool SKIP_SHORT = false, unsigned CANDIDATE_CAP = 8192,
         bool DISTRIBUTED = false, bool RETAIN_UNDER = false, bool DENSE_RANK = false,
         bool COLUMNS_ONLY = false, bool SHORT_SUBSET = false>
__device__ __forceinline__ void adaptive_speculative_topk(TopkSelectArgs a, uint32_t split) {
    __shared__ Shared<THREADS> s;
    __shared__ unsigned origin, shift, candidate_key;
    if constexpr (SHORT_SUBSET) {
        static_assert(COLUMNS_ONLY && CANDIDATE_CAP == CAP);
        speculative_body<THREADS, Index, SKIP_SHORT, CANDIDATE_CAP, DISTRIBUTED, RETAIN_UNDER, DENSE_RANK, true>(
            a, s, origin, shift, candidate_key, s.indices, s.indices,
            static_cast<StreamingHistogram<THREADS>*>(nullptr), split);
    } else if constexpr (COLUMNS_ONLY) {
        __shared__ union {
            unsigned columns[CANDIDATE_CAP];
            StreamingHistogram<THREADS> histogram;
        } buffers;
        speculative_body<THREADS, Index, SKIP_SHORT, CANDIDATE_CAP, DISTRIBUTED, RETAIN_UNDER, DENSE_RANK, false>(
            a, s, origin, shift, candidate_key, buffers.columns, buffers.columns, &buffers.histogram, split);
    } else {
        __shared__ union {
            uint2 candidates[CANDIDATE_CAP];
            unsigned sparse_columns[512];
        } buffers;
        speculative_body<THREADS, Index, SKIP_SHORT, CANDIDATE_CAP, DISTRIBUTED, RETAIN_UNDER, DENSE_RANK, false>(
            a, s, origin, shift, candidate_key, buffers.candidates, buffers.sparse_columns,
            static_cast<StreamingHistogram<THREADS>*>(nullptr), split);
    }
}

}  // namespace detail

template <typename Index, AdaptiveSpeculativeSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1) void adaptive_speculative_topk(TopkSelectArgs a, uint32_t split) {
    detail::adaptive_speculative_topk<Spec.threads, Index, Spec.skip_short, Spec.candidate_cap,
        Spec.distributed, Spec.retain_under, Spec.dense_rank, Spec.columns_only, Spec.short_subset>(a, split);
}

}  // namespace indexer
