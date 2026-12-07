// SPDX-License-Identifier: Apache-2.0
// Adapted for PPU from SGLang TopK V2 exact mode.
// Copyright 2023-2024 SGLang Team.
// See README.md and third_party/sglang/LICENSE-SGLang.

#pragma once

namespace indexer {

using topk_select_common::is_nan_bits;

namespace detail {

constexpr unsigned BINS = 256;
constexpr unsigned CAP = SGLANG_LOCAL_CAPACITY;
constexpr unsigned SAMPLE_CAP = SGLANG_SAMPLE_CAPACITY;
constexpr unsigned SPLIT_BOUNDARY_WITNESS = 1u << 31;
constexpr unsigned TINY_POSITIVE_LIMIT = 0x38800000u;

enum LongRowPolicy : unsigned { irregular_rows, radix_rows, positive_rows, sampled_rows };

enum StreamSamplePolicy : unsigned {
    baseline_range, separated_positive_range, sparse_positive_range, near_zero_range, narrow_mantissa_range,
    increasing_order, decreasing_order, maximum_fp32_range
};

struct Histogram {
    unsigned data[BINS];
    __device__ unsigned& operator[](unsigned i) { return data[i]; }
};

template <uint32_t THREADS, unsigned BucketCount>
struct StreamingRank {
    static constexpr unsigned WARPS = THREADS / 32;
    unsigned hist[BucketCount], warps[WARPS];
    unsigned threshold, above, equal;
};

template <uint32_t THREADS>
struct Shared {
    static constexpr unsigned WARPS = THREADS / 32;
    Histogram hist;
    union {
        struct {
            unsigned keys[CAP], indices[CAP];
        };
        unsigned selected[2 * CAP];
    };
    unsigned warps[WARPS], minimum[WARPS];
    unsigned threshold, above, equal, nan, write, count, eqwrite;
};

template <uint32_t THREADS>
using StreamingHistogram = StreamingRank<THREADS, 4096>;

template <uint32_t THREADS>
struct NarrowRankState {
    unsigned warps[THREADS / 32], minimum[THREADS / 32], threshold, above, equal, write, eqwrite;
};

template <uint32_t THREADS, typename Index, bool AGGREGATE_COARSE = false>
__device__ void exact_body(TopkSelectArgs a, Shared<THREADS>& s, unsigned row = blockIdx.x);

__device__ uint4 load4(const unsigned* x, unsigned i, unsigned len) {
    if (i + 3 < len && (reinterpret_cast<uintptr_t>(x + i) & 15) == 0)
        return *reinterpret_cast<const uint4*>(x + i);
    return {i < len ? x[i] : 0u, i + 1 < len ? x[i+1] : 0u, i + 2 < len ? x[i+2] : 0u, i + 3 < len ? x[i+3] : 0u};
}

// Monotone exponent/mantissa bins. Saturation is exact because an oversized
// boundary bucket uses the FP32 refinement path, never truncation.
__device__ __forceinline__ unsigned coarse(unsigned bits) {
    unsigned mag = bits & 0x7fffffffu;
    unsigned q = min(127u, unsigned(max(0, int(mag >> 19) - 1952)));
    return (q | 128u) ^ (unsigned(int(bits) >> 31) & 255u);
}

__device__ uint2 coarse_bounds(unsigned b) {
    if (b >= 128) {
        unsigned q = b - 128;
        return {q ? 0x80000000u + ((q + 1952) << 19) : 0x80000000u,
                q == 127 ? 0xffffffffu : 0x80000000u + ((q + 1953) << 19)};
    }
    unsigned q = 127 - b;
    return {q == 127 ? 0u : 0x80000000u - ((q + 1953) << 19),
            q == 0 ? 0x80000000u : 0x80000000u - ((q + 1952) << 19)};
}

// Reserve all four vector elements together: two atomics per warp/tile.
__device__ uint2 reserve_vector(unsigned* greater, unsigned* equal, unsigned gm, unsigned em) {
    unsigned lane = threadIdx.x & 31, lower = (1u << lane) - 1;
    unsigned g0 = __ballot_sync(0xffffffffu, gm & 1), g1 = __ballot_sync(0xffffffffu, gm & 2);
    unsigned g2 = __ballot_sync(0xffffffffu, gm & 4), g3 = __ballot_sync(0xffffffffu, gm & 8);
    unsigned e0 = __ballot_sync(0xffffffffu, em & 1), e1 = __ballot_sync(0xffffffffu, em & 2);
    unsigned e2 = __ballot_sync(0xffffffffu, em & 4), e3 = __ballot_sync(0xffffffffu, em & 8);
    if (!(g0 | g1 | g2 | g3 | e0 | e1 | e2 | e3)) return {0, 0};
    unsigned ng = __popc(g0) + __popc(g1) + __popc(g2) + __popc(g3);
    unsigned ne = __popc(e0) + __popc(e1) + __popc(e2) + __popc(e3);
    unsigned gb = 0, eb = 0;
    if (lane == 0) {
        if (ng) gb = atomicAdd(greater, ng);
        if (ne) eb = atomicAdd(equal, ne);
    }
    unsigned gp = __popc(g0 & lower) + __popc(g1 & lower) + __popc(g2 & lower) + __popc(g3 & lower);
    unsigned ep = __popc(e0 & lower) + __popc(e1 & lower) + __popc(e2 & lower) + __popc(e3 & lower);
    return {__shfl_sync(0xffffffffu, gb, 0) + gp, __shfl_sync(0xffffffffu, eb, 0) + ep};
}

__device__ __forceinline__ uint4 reserve_sample(unsigned* count, unsigned mask) {
    unsigned lane = threadIdx.x & 31, lower = (1u << lane) - 1;
    unsigned b0 = __ballot_sync(0xffffffffu, mask & 1), b1 = __ballot_sync(0xffffffffu, mask & 2);
    unsigned b2 = __ballot_sync(0xffffffffu, mask & 4), b3 = __ballot_sync(0xffffffffu, mask & 8);
    unsigned n0 = __popc(b0), n1 = __popc(b1), n2 = __popc(b2), n3 = __popc(b3);
    unsigned base = 0, total = n0+n1+n2+n3;
    if (lane == 0 && total) base = atomicAdd(count,total);
    base = __shfl_sync(0xffffffffu,base,0);
    return {base+__popc(b0&lower),base+n0+__popc(b1&lower),
            base+n0+n1+__popc(b2&lower),base+n0+n1+n2+__popc(b3&lower)};
}

// All lanes have a valid vector in the main scan. Reserve one
// shared histogram update for lanes contributing to the same coarse bin.
__device__ __forceinline__ void count_coarse_vector(
        unsigned (&hist)[BINS], unsigned bits, bool aggregate) {
    const unsigned bin = coarse(bits);
    if (aggregate) {
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if ((threadIdx.x & 31) == unsigned(__ffs(peers) - 1))
            atomicAdd(&hist[bin], unsigned(__popc(peers)));
    } else {
        atomicAdd(&hist[bin], 1u);
    }
}

// Classify rows on device: the tensor width is not each row's valid length.
__device__ __forceinline__ unsigned* batch_length_flag(TopkSelectArgs a) {
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(a.batch_size) * SGLANG_WORKSPACE_WORDS;
}

__device__ unsigned* sample_meta(TopkSelectArgs a, unsigned row) {
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(row) * SGLANG_WORKSPACE_WORDS;
}

__device__ __forceinline__ unsigned* split_row_hist(TopkSelectArgs a, unsigned row) {
    return static_cast<unsigned*>(a.ppu_workspace) +
           uint64_t(a.batch_size) * SGLANG_WORKSPACE_WORDS +
           uint64_t(row) * SGLANG_SPLIT_EXTRA_WORDS;
}

__device__ __forceinline__ unsigned* split_row_ctrl(TopkSelectArgs a, unsigned row) {
    return split_row_hist(a, row) + SGLANG_SPLIT_HIST_WORDS;
}

__device__ __forceinline__ unsigned* candidate_state(TopkSelectArgs a, unsigned row) {
    return batch_length_flag(a) + 1 + row;
}

// Each split checks the magnitude of every valid value before finish.
__device__ __forceinline__ bool split_proved_zero_row(const unsigned* meta, unsigned length) {
    return meta[0] == 0x80000000u && meta[1] == length && !meta[7];
}

__device__ __forceinline__ unsigned stream_bin(unsigned bits) {
    constexpr int FIRST = (127 - 16) * 64;
    const unsigned magnitude = bits & 0x7fffffffu;
    const unsigned digit = unsigned(min(2047, max(0, int(magnitude >> 17) - FIRST)));
    return (bits >> 31) ? 2047u - digit : 2048u + digit;
}

__device__ uint2 stream_bounds(unsigned bin) {
    constexpr unsigned FIRST = (127 - 16) * 64;
    const bool negative = bin < 2048;
    const unsigned digit = negative ? 2047u - bin : bin - 2048u;
    const unsigned lo = digit == 0 ? 0u : (FIRST + digit) << 17;
    const unsigned hi = digit == 2047 ? 0x80000000u : (FIRST + digit + 1) << 17;
    if (negative) return {0x80000000u - hi, 0x80000000u - lo};
    return {0x80000000u + lo, digit == 2047 ? 0xffffffffu : 0x80000000u + hi};
}

// Recovery histogram isolates exact +/-0.0f into singleton bins (span == 1)
// so sparse-positive and zero-heavy rows finish without multi-pass refinement.
__device__ __forceinline__ unsigned recover_bin(unsigned bits) {
    constexpr int FIRST = (127 - 16) * 64;
    const unsigned magnitude = bits & 0x7fffffffu;
    const unsigned digit = magnitude == 0u ? 0u :
        unsigned(min(2047, max(1, int(magnitude >> 17) - FIRST + 1)));
    return (bits >> 31) ? 2047u - digit : 2048u + digit;
}

__device__ uint2 recover_bounds(unsigned bin) {
    constexpr unsigned FIRST = (127 - 16) * 64;
    const bool negative = bin < 2048;
    const unsigned digit = negative ? 2047u - bin : bin - 2048u;
    const unsigned lo = digit == 0 ? 0u : digit == 1 ? 1u : (FIRST + digit - 1u) << 17;
    const unsigned hi = digit == 0 ? 1u : digit == 2047 ? 0x80000000u : (FIRST + digit) << 17;
    if (negative) return {0x80000000u - hi, 0x80000000u - lo};
    return {0x80000000u + lo, digit == 2047 ? 0xffffffffu : 0x80000000u + hi};
}

template<unsigned ITEMS>
__device__ void select_stream_rank_warp(const unsigned* bins, unsigned k, unsigned lane,
                                        unsigned& threshold, unsigned& above, unsigned& equal) {
    unsigned total = 0;
#pragma unroll
    for (unsigned j = 0; j < ITEMS; ++j) total += bins[lane * ITEMS + j];
    unsigned suffix = total;
#pragma unroll
    for (unsigned distance = 1; distance < 32; distance *= 2) {
        const unsigned next = __shfl_down_sync(0xffffffffu, suffix, distance);
        if (lane + distance < 32) suffix += next;
    }
    unsigned higher = suffix - total;
    if (higher >= k || suffix < k) return;
    for (unsigned j = ITEMS; j != 0; --j) {
        const unsigned digit = lane * ITEMS + j - 1;
        const unsigned count = bins[digit];
        if (higher + count >= k) {
            threshold = digit;
            above = higher;
            equal = count;
            return;
        }
        higher += count;
    }
}

__device__ __forceinline__ bool sample_has_maximum_fp32(unsigned bits, unsigned length, unsigned k) {
    const unsigned maxima = __popc(__ballot_sync(0xffffffffu, bits == 0x7f800000u || bits == 0x7f7fffffu));
    return uint64_t(maxima) * length >= 32ull * k;
}

// Suffix scan of histogram groups. The one group containing rank k writes
// the exact threshold and counts; all threads take the same barriers.
template <uint32_t THREADS, unsigned N, typename S>
__device__ void select_hist(S& s, unsigned k) {
    constexpr unsigned ITEMS=N<THREADS?1:N/THREADS;
    constexpr unsigned ACTIVE_WARPS=(N<THREADS?N:THREADS)/32;
    unsigned t=threadIdx.x,lane=t&31,warp=t>>5,sum=0,suffix=0;
    if(warp<ACTIVE_WARPS){
    #pragma unroll
        for(unsigned j=0;j<ITEMS;++j)sum+=s.hist[t*ITEMS+j];
        suffix=sum;
    #pragma unroll
        for(unsigned d=1;d<32;d*=2){
            unsigned v=__shfl_down_sync(0xffffffffu,suffix,d);
            if(lane+d<32)suffix+=v;
        }
        if(lane==0)s.warps[warp]=suffix;
    }
    __syncthreads();
    if(warp<ACTIVE_WARPS){
        unsigned higher=suffix-sum+__reduce_add_sync(0xffffffffu,
            lane>warp && lane<ACTIVE_WARPS?s.warps[lane]:0u);
        if(higher<k && higher+sum>=k){
            for(int j=ITEMS-1;j>=0;--j){
                unsigned b=t*ITEMS+j,n=s.hist[b];
                if(higher<k && higher+n>=k){s.threshold=b;s.above=higher;s.equal=n;break;}
                higher+=n;
            }
        }
    }
    __syncthreads();
}

template <uint32_t THREADS, typename Index, bool FP, bool PRECOUNT_RANK = false>
__device__ __forceinline__ void collect_exact(TopkSelectArgs a, Shared<THREADS>& s, const unsigned* x, Index* out, unsigned len, uint2 bounds, bool buffered, int offset) {
    static_assert(!PRECOUNT_RANK || !FP);
    unsigned t = threadIdx.x;
    const unsigned lane = t & 31u;
    const auto precount = [&](unsigned key, bool valid) {
        const unsigned digit = valid && key >= bounds.x && key < bounds.y ? key >> 24 : BINS;
        const unsigned peers = __match_any_sync(0xffffffffu, digit);
        if (digit < BINS && lane == unsigned(__ffs(peers) - 1))
            atomicAdd(&s.hist[digit], unsigned(__popc(peers)));
    };
    float low = __uint_as_float(bounds.x & 0x80000000u ? bounds.x ^ 0x80000000u : ~bounds.x);
    float high = __uint_as_float(bounds.y & 0x80000000u ? bounds.y ^ 0x80000000u : ~bounds.y);
    unsigned full = len / (THREADS * 4) * (THREADS * 4), base = 0;
    for (; base < full; base += THREADS * 4) {
        unsigned start = base + t * 4;
        uint4 v = (reinterpret_cast<uintptr_t>(x) & 15) == 0 ? *reinterpret_cast<const uint4*>(x + start) : uint4{x[start], x[start+1], x[start+2], x[start+3]};
        unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned gm = 0, em = 0, keys[4];
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if constexpr (!FP) keys[j] = ordered_key_from_bits(vals[j]);
            if constexpr (PRECOUNT_RANK) precount(keys[j], true);
            gm |= unsigned((FP ? __uint_as_float(vals[j]) >= high : keys[j] >= bounds.y)) << j;
            em |= unsigned((FP ? (__uint_as_float(vals[j]) >= low && __uint_as_float(vals[j]) < high) : (keys[j] >= bounds.x && keys[j] < bounds.y)) && buffered) << j;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, gm, em);
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((gm >> j) & 1) out[pos.x++] = Index(start + j) + offset;
            if ((em >> j) & 1) { s.keys[pos.y] = FP ? ordered_key_from_bits(vals[j]) : keys[j]; s.indices[pos.y++] = start + j; }
        }
    }
    if (base < len) {
        unsigned start = base + t * 4;
        uint4 v = load4(x, start, len);
        unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned gm = 0, em = 0, keys[4];
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if constexpr (!FP) keys[j] = ordered_key_from_bits(vals[j]);
            if constexpr (PRECOUNT_RANK) precount(keys[j], start + j < len);
            gm |= unsigned(start + j < len && (FP ? __uint_as_float(vals[j]) >= high : keys[j] >= bounds.y)) << j;
            em |= unsigned(start + j < len && (FP ? (__uint_as_float(vals[j]) >= low && __uint_as_float(vals[j]) < high) : (keys[j] >= bounds.x && keys[j] < bounds.y)) && buffered) << j;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, gm, em);
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((gm >> j) & 1) out[pos.x++] = Index(start + j) + offset;
            if ((em >> j) & 1) { s.keys[pos.y] = FP ? ordered_key_from_bits(vals[j]) : keys[j]; s.indices[pos.y++] = start + j; }
        }
    }
}

// All direct streaming rows satisfy the aligned index-only contract.
template <uint32_t THREADS, typename Index, bool FP, bool WHOLE_RANK = false, bool PAIR_RESERVATION = false>
__device__ __forceinline__ void collect_paired_direct(Shared<THREADS>& s, const unsigned* scores,
                                                      Index* out, unsigned len, uint2 bounds,
                                                      int offset) {
    const float low = __uint_as_float(bounds.x & 0x80000000u ? bounds.x ^ 0x80000000u : ~bounds.x);
    const float high = __uint_as_float(bounds.y & 0x80000000u ? bounds.y ^ 0x80000000u : ~bounds.y);
    auto masks = [&]<bool FULL>(uint4 values, unsigned first) {
        const unsigned bits[4] = {values.x, values.y, values.z, values.w};
        unsigned high_mask = 0, boundary_mask = 0, keys[4];
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const bool valid = FULL || first + j < len;
            if constexpr (!FP) keys[j] = ordered_key_from_bits(bits[j]);
            const bool higher = FP ? __uint_as_float(bits[j]) >= high : keys[j] >= bounds.y;
            high_mask |= unsigned(valid && higher) << j;
            if constexpr (!WHOLE_RANK) {
                const bool in_range = FP ? __uint_as_float(bits[j]) >= low : keys[j] >= bounds.x;
                boundary_mask |= unsigned(valid && in_range && !higher) << j;
            }
        }
        return uint2{high_mask, boundary_mask};
    };
    const auto append = [&](uint4 values, unsigned first, uint2 mask, uint2& pos) {
        const unsigned bits[4] = {values.x, values.y, values.z, values.w};
        const unsigned high_mask = mask.x, boundary_mask = mask.y;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((high_mask >> j) & 1u) out[pos.x++] = Index(first + j) + offset;
            if ((boundary_mask >> j) & 1u) {
                s.keys[pos.y] = ordered_key_from_bits(bits[j]);
                s.indices[pos.y++] = first + j;
            }
        }
    };
    const auto collect = [&]<bool FULL>(uint4 values, unsigned first) {
        const uint2 mask = masks.template operator()<FULL>(values, first);
        if constexpr (WHOLE_RANK) {
            if (!__any_sync(0xffffffffu, mask.x)) return;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, mask.x, mask.y);
        append(values, first, mask, pos);
    };
    constexpr unsigned STRIDE = 4 * THREADS;
    const unsigned full = len / STRIDE * STRIDE;
    const unsigned stripe = 4 * threadIdx.x;
    unsigned base = 0;
    for (; base + STRIDE < full; base += 2 * STRIDE) {
        const unsigned first = base + stripe, second = first + STRIDE;
        const uint4 u = *reinterpret_cast<const uint4*>(scores + first);
        const uint4 v = *reinterpret_cast<const uint4*>(scores + second);
        if constexpr (PAIR_RESERVATION) {
            const uint2 first_mask = masks.template operator()<true>(u, first);
            const uint2 second_mask = masks.template operator()<true>(v, second);
            // A pair has at most 256 candidates per warp in either output band.
            const unsigned total =
                ((__popc(first_mask.x) + __popc(second_mask.x)) << 16) |
                (__popc(first_mask.y) + __popc(second_mask.y));
            if (!__any_sync(0xffffffffu, total)) continue;
            const unsigned lane = threadIdx.x & 31u;
            unsigned inclusive = total;
        #pragma unroll
            for (unsigned distance = 1; distance < 32; distance *= 2) {
                const unsigned before = __shfl_up_sync(0xffffffffu, inclusive, distance);
                if (lane >= distance) inclusive += before;
            }
            unsigned high_start = 0, boundary_start = 0;
            if (lane == 31u) {
                if (inclusive >> 16) high_start = atomicAdd(&s.write, inclusive >> 16);
                if (inclusive & 0xffffu) boundary_start = atomicAdd(&s.count, inclusive & 0xffffu);
            }
            const unsigned exclusive = inclusive - total;
            uint2 position{__shfl_sync(0xffffffffu, high_start, 31) + (exclusive >> 16),
                          __shfl_sync(0xffffffffu, boundary_start, 31) + (exclusive & 0xffffu)};
            append(u, first, first_mask, position);
            append(v, second, second_mask, position);
        } else {
            collect.template operator()<true>(u, first);
            collect.template operator()<true>(v, second);
        }
    }
    if (base < full) {
        const unsigned first = base + stripe;
        collect.template operator()<true>(*reinterpret_cast<const uint4*>(scores + first), first);
        base += STRIDE;
    }
    if (base < len) {
        const unsigned first = base + stripe;
        collect.template operator()<false>(load4(scores, first, len), first);
    }
}

template <uint32_t THREADS, typename Index, bool WHOLE>
__device__ __forceinline__ void finish_small_rank_bucket(Index* out, int offset, Shared<THREADS>& s,
                                                       unsigned above, unsigned ties, unsigned remaining) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if constexpr (WHOLE) {
        for (unsigned i = t; i < ties; i += THREADS) out[above + i] = Index(s.indices[i]) + offset;
        return;
    }
    const unsigned k0 = lane < ties ? s.keys[lane] : 0;
    const unsigned k1 = lane + 32 < ties ? s.keys[lane + 32] : 0;
    const unsigned i0 = lane < ties ? s.indices[lane] : 0;
    const unsigned i1 = lane + 32 < ties ? s.indices[lane + 32] : 0;
    for (unsigned j = warp; j < ties; j += WARPS) {
        const unsigned key = s.keys[j], index = s.indices[j];
        const unsigned rank = __popc(__ballot_sync(0xffffffffu, lane < ties &&
            (k0 > key || (k0 == key && i0 < index)))) +
            __popc(__ballot_sync(0xffffffffu, lane + 32 < ties &&
            (k1 > key || (k1 == key && i1 < index))));
        if (lane == 0 && rank < remaining) out[above + rank] = Index(index) + offset;
    }
}

template <uint32_t THREADS, typename Index, unsigned LIMIT, bool STAGED = false, bool INDEX_ONLY = false,
         bool VOLATILE_READ = false, bool FULL_ROW = false, bool ALIASED_SHARED_COLUMNS = false>
__device__ void sample_select_direct(TopkSelectArgs a, Shared<THREADS>& s, unsigned count,
                          const uint2* pairs, unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32;
    unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
    auto out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    unsigned keys[LIMIT / THREADS], indices[FULL_ROW ? 1 : LIMIT / THREADS];
    unsigned lo=0xffffffffu, hi=0;
    unsigned magnitude = 0;
    constexpr bool VECTOR_COLUMN = FULL_ROW && THREADS == 512;
    const auto column = [&](unsigned slot) {
        if constexpr (VECTOR_COLUMN) return 4u * t + (slot & ~3u) * THREADS + (slot & 3u);
        else return t + slot * THREADS;
    };
    uint4 words{};
#pragma unroll
    for (unsigned j=0;j<LIMIT/THREADS;++j) {
        const unsigned p = column(j);
        uint2 entry{0,0};
        if (p<count) {
            if constexpr (FULL_ROW) {
                const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                unsigned bits;
                if constexpr (VECTOR_COLUMN) {
                    if ((j & 3u) == 0u)
                        words = p + 3u < count && (reinterpret_cast<uintptr_t>(x) & 15u) == 0
                            ? *reinterpret_cast<const uint4*>(x + p)
                            : load4(x, p, count);
                    const unsigned lanes[4] = {words.x, words.y, words.z, words.w};
                    bits = lanes[j & 3u];
                } else {
                    bits = x[p];
                }
                magnitude = max(magnitude, bits & 0x7fffffffu);
                entry.x = ordered_key_from_bits(bits);
            } else if constexpr (INDEX_ONLY) {
                const unsigned idx = reinterpret_cast<const unsigned*>(pairs)[p];
                const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                entry = uint2{ordered_key_from_bits(x[idx]), idx};
            } else if constexpr (STAGED) {
                entry=uint2{s.keys[p],s.indices[p]};
            } else if constexpr (VOLATILE_READ) {
                const volatile unsigned* vp = reinterpret_cast<const volatile unsigned*>(pairs);
                entry = uint2{vp[2u * p], vp[2u * p + 1u]};
            } else {
                entry=pairs[p];
            }
        }
        keys[j] = entry.x;
        if constexpr (!FULL_ROW) indices[j] = entry.y;
        if(p<count){lo=min(lo,entry.x);hi=max(hi,entry.x);}
    }
    if constexpr (FULL_ROW) {
        if (__syncthreads_or(magnitude > 0x7f800000u)) {
            if (!t) {
                if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
                else out[0] = 0x3f3f3f3f;
            }
            return;
        }
    }
    // The shared column list can overlap the per-warp extrema slots.
    if constexpr (ALIASED_SHARED_COLUMNS) __syncthreads();
    lo=__reduce_min_sync(0xffffffffu,lo);hi=__reduce_max_sync(0xffffffffu,hi);
    if(lane==0){s.minimum[warp]=lo;s.warps[warp]=hi;}
    __syncthreads();
    lo=__reduce_min_sync(0xffffffffu,lane<WARPS?s.minimum[lane]:0xffffffffu);
    hi=__reduce_max_sync(0xffffffffu,lane<WARPS?s.warps[lane]:0);
    unsigned diff=lo^hi;
    int first_shift=diff?((31-__clz(diff))&~7):-8;
    unsigned mask=first_shift==24?0:first_shift<0?0xffffffffu:0xffffffffu<<(first_shift+8);
    unsigned prefix=lo&mask,remain=a.topk;
    bool accept_bucket=false;
    for(int shift=first_shift;shift>=0 && !accept_bucket;){
        for(unsigned b=t;b<256;b+=THREADS)s.hist[b]=0;
        __syncthreads();
    #pragma unroll
        for(unsigned j=0;j<LIMIT/THREADS;++j){
            unsigned key=keys[j];bool valid=column(j)<count && (key&mask)==prefix;
            unsigned bin=(key>>shift)&255;
            if(shift==first_shift){
                unsigned peers=__match_any_sync(0xffffffffu,valid?bin:256u);
                if(valid && lane==unsigned(__ffs(peers)-1))atomicAdd(&s.hist[bin],unsigned(__popc(peers)));
            } else if(valid) atomicAdd(&s.hist[bin],1u);
        }
        __syncthreads();select_hist<THREADS, 256>(s,remain);
        remain-=s.above;prefix|=s.threshold<<shift;mask|=255u<<shift;
        accept_bucket=remain==s.equal;__syncthreads();
        if (shift==0) break;
        shift=max(0,shift-8);
    }
    uint64_t greater = 0, equal = 0;
#pragma unroll
    for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
        bool valid = column(j) < count;
        greater |= uint64_t(valid && (keys[j] > prefix || (accept_bucket && keys[j] == prefix))) << j;
        equal |= uint64_t(valid && !accept_bucket && keys[j] == prefix) << j;
    }
    unsigned packed = (__popcll(greater) << 16) + __popcll(equal), scan = packed;
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        unsigned v = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += v;
    }
    // The radix histogram is dead here. Keep the warp maxima intact for
    // warps still reading them when equal keys skip the radix loop.
    if (lane == 31) s.hist[warp] = scan;
    __syncthreads();
    unsigned totals = lane < WARPS ? s.hist[lane] : 0;
    unsigned preceding = __reduce_add_sync(0xffffffffu, lane < warp ? totals : 0) + scan - packed;
    unsigned all = __reduce_add_sync(0xffffffffu, totals);
    unsigned need = a.topk - (all >> 16), eq_before = preceding & 65535;
    unsigned quota = need > eq_before ? min(need - eq_before, unsigned(__popcll(equal))) : 0;
    unsigned pos = (preceding >> 16) + min(need, eq_before);
#pragma unroll
    for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
        bool keep = (greater >> j) & 1;
        if (((equal >> j) & 1) && quota) { keep = true; --quota; }
        if (keep) {
            if constexpr (FULL_ROW) out[pos++] = Index(column(j)) + offset;
            else out[pos++] = Index(indices[j]) + offset;
        }
    }
}

template <uint32_t THREADS, typename Index, bool STREAMING = false, typename State>
__device__ bool finish_narrow_indices(TopkSelectArgs a, State& s, const unsigned* scores,
                                             unsigned row, unsigned length, unsigned* digits) {
    constexpr unsigned WARPS = THREADS / 32;
    if (a.return_value || a.sorted_value || a.sorted_index || (!STREAMING && a.topk != 512)) return false;
    constexpr unsigned bins = 4096, samples = 256;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const unsigned sample = t < samples ? scores[(uint64_t(length) * (2 * t + 1)) / (2 * samples)] : 0u;
    const unsigned lo = __reduce_min_sync(0xffffffffu, t < samples ? sample : 0xffffffffu);
    const unsigned hi = __reduce_max_sync(0xffffffffu, sample);
    if (lane == 0) {
        s.minimum[warp] = lo;
        s.warps[warp] = hi;
    }
    __syncthreads();
    const unsigned low = __reduce_min_sync(0xffffffffu, lane < WARPS ? s.minimum[lane] : 0xffffffffu);
    const unsigned high = __reduce_max_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0u);
    const unsigned origin = low & ~(bins - 1u);
    // A single normal positive exponent/aligned mantissa interval supplies
    // exact digits. The full scan proves containment before any output.
    if (origin < 0x00800000u || high >= 0x7f800000u || high - origin >= bins || low == high)
        return false;
    for (unsigned bin = t; bin < bins; bin += THREADS) digits[bin] = 0;
    if (t == 0) s.write = s.eqwrite = 0;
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
            if (full_tile || start + j < length) {
                const unsigned digit = bits[j] - origin;
                outside |= digit >= bins;
                if (digit < bins) atomicAdd(digits + digit, 1u);
            }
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
    HistogramView histogram{digits, s.warps, s.threshold, s.above, s.equal};
    select_hist<THREADS, bins>(histogram, a.topk);
    const unsigned threshold = origin + s.threshold, higher = s.above;
    auto* output = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    for (unsigned tile = 0; tile < length; tile += 4 * THREADS) {
        const unsigned start = tile + 4 * t;
        const bool full_tile = tile < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : load4(scores, start, length);
        const unsigned bits[4] = {words.x, words.y, words.z, words.w};
        unsigned greater = 0, equal = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const bool valid = full_tile || start + j < length;
            greater |= unsigned(valid && bits[j] > threshold) << j;
            equal |= unsigned(valid && bits[j] == threshold) << j;
        }
        if (!__any_sync(0xffffffffu, greater | equal)) continue;
        uint2 slots = reserve_vector(&s.write, &s.eqwrite, greater, equal);
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const Index index = Index(start + j) + offset;
            if (greater & (1u << j)) output[slots.x++] = index;
            if (equal & (1u << j)) {
                const unsigned slot = higher + slots.y++;
                if (slot < a.topk) output[slot] = index;
            }
        }
    }
    return true;
}

template <uint32_t THREADS, typename Index>
__device__ bool finish_certified_infinity_indices(TopkSelectArgs a,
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
    // The preceding histogram has already certified the row as NaN-free.
    // The sample only decides whether to try an exact count.
    if (2u * inf_count * length < sample_count * a.topk) return false;
    __shared__ unsigned count;
    if (t == 0) count = 0;
    __syncthreads();
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const unsigned offset = a.output_idx_offset ? unsigned(a.output_idx_offset[row]) : 0u;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const auto collect = [&](uint4 input, unsigned start, bool full) {
        const unsigned bits[4] = {input.x, input.y, input.z, input.w};
        unsigned matches = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full || start + j < length) {
                matches |= unsigned(bits[j] == positive_infinity) << j;
            }
        }
        if (__any_sync(0xffffffffu, matches)) {
            const uint4 reserved = reserve_sample(&count, matches);
            const unsigned slots[4] = {reserved.x, reserved.y, reserved.z, reserved.w};
        #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if ((matches & (1u << j)) && slots[j] < a.topk)
                    scratch_indices[slots[j]] = start + j;
        }
    };
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    for (unsigned base = 0; base < length; base += 4 * THREADS) {
        const unsigned current = __shfl_sync(0xffffffffu,
            (t & 31u) == 0 ? *static_cast<const volatile unsigned*>(&count) : 0u, 0);
        if (current >= a.topk) break;
        const unsigned start = base + 4 * t;
        const bool full_tile = base < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                      : load4(scores, start, length);
        collect(words, start, full_tile);
    }
    __syncthreads();
    if (count < a.topk) return false;
    for (unsigned slot = t; slot < a.topk; slot += THREADS)
        out[slot] = Index(scratch_indices[slot] + offset);
    return true;
}

template <uint32_t THREADS, typename Index>
__device__ bool finish_monotone_indices(TopkSelectArgs a, unsigned length, bool increasing,
                                               unsigned row = blockIdx.x) {
    if (a.return_value || a.sorted_value || a.sorted_index) return false;
    const unsigned t = threadIdx.x, lane = t & 31u;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    if ((reinterpret_cast<uintptr_t>(scores) & 15u) != 0) return false;
    bool invalid = false;
    const unsigned full = length / (4u * THREADS) * (4u * THREADS);
    for (unsigned tile = 0; tile < length; tile += 4u * THREADS) {
        const unsigned start = tile + 4u * t;
        const bool full_tile = tile < full;
        const uint4 v = full_tile ? *reinterpret_cast<const uint4*>(scores + start)
                                  : load4(scores, start, length);
        const unsigned bits[4] = {v.x, v.y, v.z, v.w};
        const unsigned previous_lane = __shfl_up_sync(0xffffffffu, v.w, 1);
        unsigned previous = lane == 0u && start && start < length ? scores[start - 1u] : previous_lane;
    #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (full_tile || start + j < length) {
                const unsigned key = ordered_key_from_bits(bits[j]);
                const unsigned prior_key = ordered_key_from_bits(previous);
                invalid |= is_nan_bits(bits[j]) ||
                    ((start + j) && (increasing ? key < prior_key : key > prior_key));
                previous = bits[j];
            }
        }
    }
    if (__syncthreads_or(invalid)) return false;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const unsigned first = increasing ? length - a.topk : 0u;
    for (unsigned j = t; j < a.topk; j += THREADS) out[j] = Index(first + j) + offset;
    return true;
}

template <uint32_t THREADS, typename Index, bool FAST_WARP_WRITE = false>
__device__ bool finish_sparse_positive_row(TopkSelectArgs a, unsigned length, unsigned* columns,
                                                 unsigned row = blockIdx.x) {
    if (a.topk > 4096u || a.return_value || a.sorted_index || a.sorted_value) return false;
    const unsigned t = threadIdx.x;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    __shared__ unsigned positives;
    if (t == 0) positives = 0;
    __syncthreads();
    unsigned magnitude = 0;
    for (unsigned tile = 0; tile < length; tile += 4 * THREADS) {
        const unsigned start = tile + 4 * t;
        const bool full_tile = tile < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : load4(scores, start, length);
        const unsigned bits[] = {words.x, words.y, words.z, words.w};
        unsigned mask = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full_tile || start + j < length) {
                magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                mask |= unsigned(bits[j] && bits[j] <= 0x7f800000u) << j;
            }
        }
        if constexpr (FAST_WARP_WRITE) {
            const unsigned active = __ballot_sync(0xffffffffu, mask != 0u);
            if (!active) continue;
            if (!__any_sync(0xffffffffu, (mask & (mask - 1u)) != 0u)) {
                const unsigned lane = t & 31u;
                unsigned base = 0;
                if (!lane) base = atomicAdd(&positives, unsigned(__popc(active)));
                base = __shfl_sync(0xffffffffu, base, 0);
                const unsigned position = base + unsigned(__popc(active & ((1u << lane) - 1u)));
                if (mask && position < a.topk) columns[position] = start + unsigned(__ffs(mask) - 1);
                continue;
            }
        } else if (!__any_sync(0xffffffffu, mask)) {
            continue;
        }
        const uint4 slots = reserve_sample(&positives, mask);
        const unsigned pos[] = {slots.x, slots.y, slots.z, slots.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if ((mask & (1u << j)) && pos[j] < a.topk) columns[pos[j]] = start + j;
    }
    if (__syncthreads_or(magnitude > 0x7f800000u)) return false;
    const bool all_zero = !__syncthreads_or(magnitude != 0);
    if (!all_zero && positives != a.topk) return false;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    for (unsigned j = t; j < a.topk; j += THREADS)
        out[j] = Index(all_zero ? j : columns[j]) + offset;
    return true;
}

template <uint32_t THREADS, typename Index>
__device__ bool finish_stream_narrow_mantissa(TopkSelectArgs a, unsigned length, unsigned* digits) {
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(blockIdx.x) * a.stride_input_batch;
    __shared__ NarrowRankState<THREADS> rank;
    return finish_narrow_indices<THREADS, Index,true>(a, rank, scores, blockIdx.x, length, digits);
}

template <uint32_t THREADS, bool CHECK_ORDER = false, bool CHECK_MAXIMUM_FP32 = false>
__device__ StreamSamplePolicy inspect_stream_sample(TopkSelectArgs a, unsigned length) {
    if (length <= a.topk || length > a.vocab_size) return baseline_range;
    __shared__ StreamSamplePolicy chosen;
    const unsigned t = threadIdx.x;
    if (t < 32u) {
        const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(blockIdx.x) * a.stride_input_batch;
        const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
        const unsigned zeros = __popc(__ballot_sync(0xffffffffu, (bits & 0x7fffffffu) == 0));
        const bool tiny = bits > 0u && bits < TINY_POSITIVE_LIMIT;
        const bool large = bits >= TINY_POSITIVE_LIMIT && bits <= 0x7f800000u;
        const unsigned n = __popc(__ballot_sync(0xffffffffu, tiny));
        const bool have_large = __any_sync(0xffffffffu, large);
        const bool distant_negative = __any_sync(0xffffffffu, bits > 0xb7800000u && bits <= 0xff800000u);
        const unsigned small_negative = __popc(__ballot_sync(0xffffffffu,
            bits > 0x80000000u && bits <= 0xb7800000u));
        const unsigned first = __shfl_sync(0xffffffffu, bits, 0);
        const unsigned mantissa_group = first & ~4095u;
        const bool narrow = mantissa_group >= 0x00800000u && mantissa_group < 0x7f800000u &&
            __all_sync(0xffffffffu, (bits & ~4095u) == mantissa_group) &&
            __any_sync(0xffffffffu, bits != first);
        const bool maximum_fp32 = CHECK_MAXIMUM_FP32 && sample_has_maximum_fp32(bits, length, a.topk);
        bool increasing = false, decreasing = false;
        if constexpr (CHECK_ORDER) {
            const unsigned key = ordered_key_from_bits(bits);
            const unsigned prev = __shfl_up_sync(0xffffffffu, key, 1);
            increasing = __all_sync(0xffffffffu, !is_nan_bits(bits) && (!t || key > prev));
            decreasing = __all_sync(0xffffffffu, !is_nan_bits(bits) && (!t || key < prev));
        }
        if (t == 0) {
            if (maximum_fp32) chosen = maximum_fp32_range;
            else if (increasing) chosen = increasing_order;
            else if (decreasing) chosen = decreasing_order;
            else if (zeros >= 24u) chosen = sparse_positive_range;
            else if (narrow) chosen = narrow_mantissa_range;
            else if (small_negative >= 20u && have_large) chosen = near_zero_range;
            else if (aligned && n >= 2u && (have_large || distant_negative)) chosen = separated_positive_range;
            else chosen = baseline_range;
        }
    }
    __syncthreads();
    return chosen;
}

template <uint32_t THREADS, typename Index>
__device__ bool finish_maximum_fp32_values(TopkSelectArgs a, unsigned length, unsigned* columns) {
    if (a.topk > 2048u || a.return_value || a.sorted_value || a.sorted_index) return false;
    constexpr unsigned infinity = 0x7f800000u, max_finite = 0x7f7fffffu;
    const unsigned t = threadIdx.x, row = blockIdx.x;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    __shared__ unsigned inf_count, max_count;
    if (t == 0) inf_count = max_count = 0;
    __syncthreads();
    const unsigned full = length / (4u * THREADS) * (4u * THREADS);
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    unsigned magnitude = 0;
    for (unsigned tile = 0; tile < length; tile += 4u * THREADS) {
        const unsigned start = tile + 4u * t;
        const bool full_tile = tile < full;
        const uint4 v = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                            : load4(scores, start, length);
        const unsigned bits[4] = {v.x,v.y,v.z,v.w};
        unsigned inf = 0, max_value = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (full_tile || start + j < length) {
                magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                inf |= unsigned(bits[j] == infinity) << j;
                max_value |= unsigned(bits[j] == max_finite) << j;
            }
        }
        if (__any_sync(0xffffffffu, inf)) {
            const uint4 slots = reserve_sample(&inf_count, inf);
            const unsigned pos[4] = {slots.x, slots.y, slots.z, slots.w};
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if ((inf & (1u<<j)) && pos[j] < a.topk) columns[pos[j]] = start+j;
        }
        if (__any_sync(0xffffffffu, max_value)) {
            const uint4 slots = reserve_sample(&max_count, max_value);
            const unsigned pos[4] = {slots.x, slots.y, slots.z, slots.w};
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if ((max_value & (1u<<j)) && pos[j] < a.topk) columns[a.topk+pos[j]] = start+j;
        }
    }
    if (__syncthreads_or(magnitude > infinity) || inf_count + max_count < a.topk) return false;
    const unsigned first = min(a.topk, inf_count);
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    for (unsigned i = t; i < a.topk; i += THREADS) {
        const unsigned column = i < first ? columns[i] : columns[a.topk+i-first];
        out[i] = Index(column) + offset;
    }
    return true;
}

template <uint32_t THREADS, typename Index, bool POSITIVE = false, bool REGISTER_CANDIDATES = false>
__device__ bool finish_stream_near_zero_row(TopkSelectArgs a, unsigned length,
                                                    unsigned* histogram, Shared<THREADS>* rank_state = nullptr,
                                                    float positive_margin = REGISTER_CANDIDATES ? 0.98f : 0.875f,
                                                    unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32;
    constexpr unsigned capacity = 4096u - BINS;
    constexpr unsigned samples = 256u, sample_warps = samples / 32u;
    const unsigned t = threadIdx.x, lane = t & 31u;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    __shared__ unsigned first[sample_warps], count, greater, equal;
    unsigned floor;
    if constexpr (POSITIVE) {
        if (t < samples) {
            const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) / (2u * samples)];
            const unsigned peak = __reduce_max_sync(0xffffffffu, bits < TINY_POSITIVE_LIMIT ? bits : 0u);
            if (lane == 0) first[t >> 5] = peak;
        }
        if (t == 0) count = 0;
        __syncthreads();
        const unsigned peak = __reduce_max_sync(0xffffffffu, lane < sample_warps ? first[lane] : 0u);
        floor = __float_as_uint(__uint_as_float(peak) * positive_margin);
        if (!floor) return false;
    } else {
        __shared__ unsigned second[sample_warps];
        if (t < samples) {
            const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) / (2u * samples)];
            const unsigned absolute = bits & 0x7fffffffu;
            const unsigned value = (bits >> 31) && absolute && absolute <= 0x37800000u ? absolute : 0xffffffffu;
            const unsigned low = __reduce_min_sync(0xffffffffu, value);
            const unsigned next = __reduce_min_sync(0xffffffffu, value > low ? value : 0xffffffffu);
            if (lane == 0) {
                first[t >> 5] = low;
                second[t >> 5] = next;
            }
        }
        if (t == 0) count = 0;
        __syncthreads();
        const unsigned sample_low = lane < sample_warps ? first[lane] : 0xffffffffu;
        const unsigned smallest = __reduce_min_sync(0xffffffffu, sample_low);
        floor = __reduce_min_sync(0xffffffffu,
            lane >= sample_warps ? 0xffffffffu : sample_low > smallest ? sample_low : second[lane]);
        if (floor > 0x37800000u) return false;
    }
    auto* columns = histogram + BINS;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const unsigned full = length / (4 * THREADS) * (4 * THREADS);
    bool nan = false;
    auto append = [&](uint4 words, unsigned start, bool full_tile) {
        const unsigned bits[] = {words.x, words.y, words.z, words.w};
        unsigned mask = 0;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full_tile || start + j < length) {
                nan |= is_nan_bits(bits[j]);
                const bool keep = POSITIVE ? bits[j] >= floor && bits[j] <= 0x7f800000u
                                           : bits[j] <= 0x7f800000u || bits[j] <= (0x80000000u | floor);
                mask |= unsigned(keep) << j;
            }
        }
        if constexpr (POSITIVE && REGISTER_CANDIDATES) {
            const unsigned active = __ballot_sync(0xffffffffu, mask != 0);
            if (!active) return;
            if (!__any_sync(0xffffffffu, (mask & (mask - 1u)) != 0)) {
                unsigned first_slot = 0;
                if (!lane) first_slot = atomicAdd(&count, unsigned(__popc(active)));
                first_slot = __shfl_sync(0xffffffffu, first_slot, 0);
                const unsigned slot = first_slot + unsigned(__popc(active & ((1u << lane) - 1u)));
                if (mask && slot < capacity) columns[slot] = start + unsigned(__ffs(mask) - 1);
                return;
            }
        } else if (!__any_sync(0xffffffffu, mask)) {
            return;
        }
        const uint4 slots = reserve_sample(&count, mask);
        const unsigned pos[] = {slots.x,slots.y,slots.z,slots.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if ((mask & (1u << j)) && pos[j] < capacity) columns[pos[j]] = start + j;
    };
    unsigned tile = 0;
    if constexpr (POSITIVE && REGISTER_CANDIDATES) {
        if (aligned) {
            for (; tile + 4u * THREADS < full; tile += 8u * THREADS) {
                const unsigned first = tile + 4u * t, second = first + 4u * THREADS;
                uint4 head{}, tail{};
                load_global_pair(scores + first, scores + second, head, tail);
                append(head, first, true);
                append(tail, second, true);
            }
        }
    }
    for (; tile < length; tile += 4u * THREADS) {
        const unsigned first = tile + 4u * t;
        const bool full_tile = tile < full;
        const uint4 words = full_tile && aligned ? *reinterpret_cast<const uint4*>(scores + first)
                                                : load4(scores, first, length);
        append(words, first, full_tile);
    }
    if (__syncthreads_or(nan)) return false;
    const unsigned total = count;
    if (!candidate_count_valid(total,a.topk,capacity)) return false;
    if constexpr (REGISTER_CANDIDATES) {
        sample_select_direct<THREADS, Index, 4096, false, true, false, false, true>(
            a, *rank_state, total, reinterpret_cast<const uint2*>(columns), row);
        return true;
    }
    __shared__ unsigned warps[WARPS], threshold, above, tied;
    struct HistogramView {
        unsigned* hist;
        unsigned* warps;
        unsigned& threshold;
        unsigned& above;
        unsigned& equal;
    };
    HistogramView rank{histogram,warps,threshold,above,tied};
    unsigned prefix = 0, mask = 0, remain = a.topk;
    bool whole = false;
    if (t == 0) greater = equal = 0;
    for (int shift = 24; shift >= 0 && !whole; shift -= 8) {
        for (unsigned i = t; i < BINS; i += THREADS) histogram[i] = 0;
        __syncthreads();
        for (unsigned i = t; i < total; i += THREADS) {
            const unsigned key = ordered_key_from_bits(scores[columns[i]]);
            if ((key & mask) == prefix) atomicAdd(histogram + ((key >> shift) & 255u),1u);
        }
        __syncthreads();
        select_hist<THREADS, BINS>(rank,remain);
        remain -= above;
        prefix |= threshold << shift;
        mask |= 255u << shift;
        whole = remain == tied;
        __syncthreads();
    }
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    for (unsigned tile = 0; tile < total; tile += THREADS) {
        const unsigned i = tile + t;
        const unsigned column = i < total ? columns[i] : 0u;
        const unsigned key = i < total ? ordered_key_from_bits(scores[column]) & mask : 0u;
        const bool high = i < total && key > prefix, tie = i < total && key == prefix;
        if (!__any_sync(0xffffffffu,high || tie)) continue;
        const uint2 slot = reserve_vector(&greater,&equal,unsigned(high),unsigned(tie));
        if (high) out[slot.x] = Index(column) + offset;
        if (tie && (whole || slot.y < remain)) out[a.topk - remain + slot.y] = Index(column) + offset;
    }
    return true;
}

template <uint32_t THREADS, bool SINGLE_WARP = false>
__device__ void select_stream_rank_grouped(StreamingHistogram<THREADS>& histogram, unsigned k) {
    constexpr unsigned WARPS = THREADS / 32;
    constexpr unsigned group_size = 32;
    constexpr unsigned groups = 4096 / group_size;
    __shared__ unsigned totals[groups];
    const unsigned t = threadIdx.x, lane = t & 31u;
    for (unsigned group = t / group_size; group < groups; group += WARPS) {
        const unsigned total = __reduce_add_sync(0xffffffffu, histogram.hist[group * group_size + lane]);
        if (lane == 0) totals[group] = total;
    }
    __syncthreads();
    if constexpr (SINGLE_WARP) {
        __shared__ unsigned selected_group, above_group, group_population;
        if (t < 32) select_stream_rank_warp<groups / 32>(totals, k, lane, selected_group,
                                                        above_group, group_population);
        __syncthreads();
        const unsigned offset = selected_group * group_size;
        if (t < 32) {
            unsigned bin = 0, above = 0, equal = 0;
            select_stream_rank_warp<1>(histogram.hist + offset, k - above_group, lane, bin, above, equal);
            if (equal) {
                histogram.threshold = offset + bin;
                histogram.above = above_group + above;
                histogram.equal = equal;
            }
        }
        __syncthreads();
        return;
    }
    struct RankView {
        unsigned* hist;
        unsigned (&warps)[WARPS];
        unsigned &threshold, &above, &equal;
    };
    RankView group_rank{totals, histogram.warps, histogram.threshold, histogram.above, histogram.equal};
    select_hist<THREADS, groups>(group_rank, k);
    const unsigned offset = group_rank.threshold * group_size;
    const unsigned above = group_rank.above;
    __syncthreads();
    RankView bin_rank{histogram.hist + offset, histogram.warps,
                     histogram.threshold, histogram.above, histogram.equal};
    select_hist<THREADS, group_size>(bin_rank, k - above);
    if (t == 0) {
        histogram.threshold += offset;
        histogram.above += above;
    }
    __syncthreads();
}

template <uint32_t THREADS, typename Index, bool DIRECT, bool LOCAL_ZERO = false, bool AGGREGATE_VECTOR = false,
         bool GROUP_RANK = false, bool FAST_GROUP_RANK = GROUP_RANK, bool PAIR_RESERVATION = false,
         bool RANGED = false, bool PROVE_RANK = false>
__device__ void streaming_exact(TopkSelectArgs a, Shared<THREADS>& s,
                                       StreamingHistogram<THREADS>& coarse_hist, unsigned row = blockIdx.x) {
    static_assert(!RANGED || (DIRECT && !LOCAL_ZERO));
    const unsigned t = threadIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size) {
        if (t == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    const unsigned len = unsigned(end);
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const auto reject_nan = [&] {
        if (t == 0) {
            if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else out[0] = 0x3f3f3f3f;
        }
    };
    if (len <= a.topk) {
        bool invalid = false;
        for (unsigned col = t; col < len; col += THREADS) invalid |= is_nan_bits(scores[col]);
        if (__syncthreads_or(invalid)) reject_nan();
        else write_short_indices<Index, THREADS>(out, a.topk, len, offset, a.idx_oob_fill_value);
        return;
    }
    for (unsigned b = t; b < 4096; b += THREADS) coarse_hist.hist[b] = 0;
    if constexpr (!DIRECT) {
        if (!t) s.write = s.count = 0;
    }
    if constexpr (RANGED) {
        if (t < 32) {
            const unsigned sample_bits = scores[(uint64_t(2u * t + 1u) * len) >> 6];
            unsigned key = ordered_key_from_bits(sample_bits);
            const unsigned highest_tiny = __reduce_max_sync(0xffffffffu,
                sample_bits && sample_bits < TINY_POSITIVE_LIMIT ? key : 0u);
            const bool have_large = __any_sync(0xffffffffu,
                sample_bits >= TINY_POSITIVE_LIMIT && sample_bits <= 0x7f800000u);
        #pragma unroll
            for (unsigned size=2; size<=32; size*=2) {
            #pragma unroll
                for (unsigned step=size/2; step; step/=2) {
                    unsigned peer = __shfl_xor_sync(0xffffffffu,key,step);
                    key = ((t & size) == 0) == ((t & step) == 0) ? min(key,peer) : max(key,peer);
                }
            }
            const unsigned rank = min(31u, 2u + (48u*a.topk + len-1)/len);
            const unsigned pivot = __shfl_sync(0xffffffffu,key,31u-rank);
            const unsigned first = __reduce_min_sync(0xffffffffu,key>pivot ? key : 0xffffffffu);
            const unsigned maximum = __shfl_sync(0xffffffffu,key,31);
            const unsigned hi = have_large && highest_tiny > first ? highest_tiny : maximum;
            if (!t) {
                coarse_hist.threshold = pivot;
                coarse_hist.above = min(first,0xfffffffeu);
                coarse_hist.equal = hi > first ? unsigned(max(0, 21-__clz(hi-first))) : 0u;
            }
        }
    }
    __syncthreads();
    const unsigned pivot = RANGED ? coarse_hist.threshold : 0u;
    const unsigned first = RANGED ? max(pivot + 1u, coarse_hist.above) : 0u;
    const unsigned shift = RANGED ? coarse_hist.equal : 0u;
    unsigned below = 0, at_pivot = 0, at_first = 0;
    unsigned magnitude = 0, positive_zero = 0, negative_zero = 0;
    auto count = [&](unsigned bits) {
        const unsigned absolute = bits & 0x7fffffffu;
        magnitude = max(magnitude, absolute);
        if constexpr (RANGED) {
            const unsigned key = ordered_key_from_bits(bits);
            if (key <= pivot) {
                below += key < pivot;
                at_pivot += key == pivot;
            } else if (key == first) {
                ++at_first;
            } else {
                const unsigned bin = key < first ? 2u : 4u + min(4091u, (key - first - 1u) >> shift);
                atomicAdd(&coarse_hist.hist[bin], 1u);
            }
            return;
        }
        if constexpr (LOCAL_ZERO) {
            if (!absolute) {
                negative_zero += bits >> 31;
                positive_zero += 1u ^ (bits >> 31);
                return;
            }
        }
        atomicAdd(&coarse_hist.hist[stream_bin(bits)], 1u);
    };
    const auto count_vector = [&](uint4 words) {
        if constexpr (AGGREGATE_VECTOR) {
            if constexpr (LOCAL_ZERO && GROUP_RANK) {
                const bool zero = !(words.x & 0x7fffffffu) || !(words.y & 0x7fffffffu) ||
                                  !(words.z & 0x7fffffffu) || !(words.w & 0x7fffffffu);
                if (__all_sync(__activemask(), zero)) {
                    count(words.x); count(words.y); count(words.z); count(words.w);
                    return;
                }
            }
            const uint4 bins{stream_bin(words.x), stream_bin(words.y), stream_bin(words.z), stream_bin(words.w)};
            const unsigned magnitude_lo = max(words.x & 0x7fffffffu, words.y & 0x7fffffffu);
            const unsigned magnitude_hi = max(words.z & 0x7fffffffu, words.w & 0x7fffffffu);
            magnitude = max(magnitude, max(magnitude_lo, magnitude_hi));
            const unsigned active = GROUP_RANK ? __activemask() : 0xffffffffu;
            if (__all_sync(active, bins.x == bins.y && bins.x == bins.z && bins.x == bins.w)) {
                const unsigned peers = __match_any_sync(active, bins.x);
                if ((t & 31u) == unsigned(__ffs(peers) - 1))
                    atomicAdd(&coarse_hist.hist[bins.x], 4u * __popc(peers));
                return;
            }
            atomicAdd(&coarse_hist.hist[bins.x], 1u);
            atomicAdd(&coarse_hist.hist[bins.y], 1u);
            atomicAdd(&coarse_hist.hist[bins.z], 1u);
            atomicAdd(&coarse_hist.hist[bins.w], 1u);
        } else {
            count(words.x); count(words.y); count(words.z); count(words.w);
        }
    };
    if constexpr (RANGED) {
        for (unsigned col = 4u * t; col + 3u < len; col += 4u * THREADS)
            count_vector(*reinterpret_cast<const uint4*>(scores + col));
    } else if constexpr (DIRECT) {
        // Issue the next aligned vector load before updating this tile's counters.
        constexpr unsigned STRIPE = 4 * THREADS;
        unsigned col = 4 * t;
        for (; col + STRIPE + 3 < len; col += 2 * STRIPE) {
            const uint4 u = *reinterpret_cast<const uint4*>(scores + col);
            const uint4 v = *reinterpret_cast<const uint4*>(scores + col + STRIPE);
            count_vector(u);
            count_vector(v);
        }
        if (col + 3 < len) {
            const uint4 v = *reinterpret_cast<const uint4*>(scores + col);
            count_vector(v);
        }
    } else {
        for (unsigned col = 4 * t; col + 3 < len; col += 4 * THREADS) {
            // The adaptive index-only layout guarantees a 16-byte aligned row.
            const uint4 v = load4(scores, col, len);
            count_vector(v);
        }
    }
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    if constexpr (LOCAL_ZERO) {
        const unsigned negative = __reduce_add_sync(0xffffffffu, negative_zero);
        const unsigned positive = __reduce_add_sync(0xffffffffu, positive_zero);
        if ((t & 31u) == 0) {
            if (negative) atomicAdd(&coarse_hist.hist[2047], negative);
            if (positive) atomicAdd(&coarse_hist.hist[2048], positive);
        }
    }
    if (__syncthreads_or(magnitude > 0x7f800000u)) {
        reject_nan();
        return;
    }
    if constexpr (RANGED) {
        at_first = __reduce_add_sync(0xffffffffu, at_first);
        below = __reduce_add_sync(0xffffffffu, below);
        at_pivot = __reduce_add_sync(0xffffffffu, at_pivot);
        if ((t & 31u) == 0) {
            atomicAdd(&coarse_hist.hist[0], below);
            atomicAdd(&coarse_hist.hist[1], at_pivot);
            atomicAdd(&coarse_hist.hist[3], at_first);
        }
        __syncthreads();
        if constexpr (PROVE_RANK) {
            const unsigned below_pivot = coarse_hist.hist[0], at_pivot = coarse_hist.hist[1];
            const unsigned above_pivot = len - below_pivot - at_pivot;
            if (above_pivot == a.topk || above_pivot + at_pivot == a.topk) {
                const unsigned cutoff = pivot + unsigned(above_pivot == a.topk);
                __syncthreads();
                if (!t) s.write = 0;
                __syncthreads();
                collect_paired_direct<THREADS, Index, false, true>(s, scores, out, len, {cutoff, cutoff}, offset);
                return;
            }
        }
        select_hist<THREADS, 4096>(coarse_hist, a.topk);
    } else if (GROUP_RANK || (THREADS == 256 && a.vocab_size >= 32768 && a.vocab_size <= 65536)) {
        select_stream_rank_grouped<THREADS, FAST_GROUP_RANK>(coarse_hist, a.topk);
    } else {
        select_hist<THREADS, 4096>(coarse_hist, a.topk);
    }
    const unsigned bin = coarse_hist.threshold;
    uint2 bounds;
    if constexpr (RANGED) {
        bounds = bin == 0 ? uint2{0u, pivot} :
                 bin == 1 ? uint2{pivot, pivot + 1u} :
                 bin == 2 ? uint2{pivot + 1u, first} :
                 bin == 3 ? uint2{first, first + 1u} :
                 uint2{first + 1u + ((bin - 4u) << shift),
                       bin == 4095 ? 0xffffffffu :
                       unsigned(min(uint64_t(0xffffffffu), uint64_t(first) + 1u +
                                    (uint64_t(bin - 3u) << shift)))};
    } else {
        bounds = stream_bounds(bin);
    }
    unsigned population = coarse_hist.equal, remaining = a.topk - coarse_hist.above;
    if constexpr (RANGED) {
        if (bin == 1 && population == len) {
            for (unsigned j = t; j < a.topk; j += THREADS) out[j] = Index(j) + offset;
            return;
        }
    }
    if (!RANGED && bin == 4095 && a.topk <= 4096) {
        // Every lane retains the rank before this cold path reuses the
        // histogram as a provisional index array.
        __syncthreads();
        if (finish_certified_infinity_indices<THREADS, Index>(a, scores, row, len, coarse_hist.hist)) return;
    }
    if constexpr (DIRECT) {
        // All threads have copied the coarse rank before reusing its shared storage.
        __syncthreads();
        if (!t) s.write = s.count = 0;
        __syncthreads();
        if (population > CAP) {
            finish_failed_interval<THREADS>(a, s, scores, out, len, offset, bounds, population, remaining);
            return;
        }
        // The two zero-adjacent bins and saturated bins need integer endpoints.
        const bool compare_float = RANGED ? bounds.x > 0x80000000u && bounds.y <= 0xff800000u :
                                            bin != 0 && bin != 2047 && bin != 2048 && bin != 4095;
        if (compare_float)
            collect_paired_direct<THREADS, Index, true, false, PAIR_RESERVATION>(s, scores, out, len, bounds, offset);
        else
            collect_paired_direct<THREADS, Index, false, false, PAIR_RESERVATION>(s, scores, out, len, bounds, offset);
        __syncthreads();
    } else {
        unsigned previous_hi = 0xffffffffu;
        // Each oversized digit accounts for 8 more significant bits of the actual
        // interval. s.write accumulates disjoint higher bands over successive passes.
        for (unsigned pass = 0;; ++pass) {

            if (pass == 0 && population <= CAP) {
                collect_exact<THREADS, Index, false>(a, s, scores, out, len, bounds, true, offset);
                __syncthreads();
                break;
            }
            const unsigned span = bounds.y - bounds.x;
            const bool whole = remaining == population;
            const bool emit_ties = whole || span == 1;
            const bool stage = !emit_ties && population <= CAP;
            const unsigned digit_shift = unsigned(max(0, 24 - __clz(span - 1u | 1u)));
            for (unsigned bin = t; bin < BINS; bin += THREADS) s.hist[bin] = 0;
            if (!t) s.count = 0;
            __syncthreads();
            for (unsigned col = t; col < len; col += THREADS) {
                const unsigned key = ordered_key_from_bits(scores[col]);
                if (key >= bounds.y && key < previous_hi) {
                    out[atomicAdd(&s.write, 1u)] = Index(col) + offset;
                } else if (key >= bounds.x && key < bounds.y) {
                    if (emit_ties || stage) {
                        const unsigned slot = atomicAdd(&s.count, 1u);
                        if (stage) {
                            s.keys[slot] = key;
                            s.indices[slot] = col;
                        } else if (slot < remaining) {
                            out[a.topk - remaining + slot] = Index(col) + offset;
                        }
                    } else {
                        atomicAdd(&s.hist[(key - bounds.x) >> digit_shift], 1u);
                    }
                }
            }
            __syncthreads();
            if (emit_ties) return;
            if (stage) break;
            select_hist<THREADS, BINS>(s, remaining);
            const unsigned digit = s.threshold;
            remaining -= s.above;
            population = s.equal;
            previous_hi = bounds.y;
            bounds.x += digit << digit_shift;
            bounds.y = bounds.x + min(previous_hi - bounds.x, 1u << digit_shift);
            __syncthreads();
        }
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

template <uint32_t THREADS, typename Index, bool AGGREGATE_COARSE>
__device__ void exact_body(TopkSelectArgs a, Shared<THREADS>& s, unsigned row) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size) {
        if (t == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    const unsigned len = unsigned(end);
    const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (t == 0) s.nan = s.write = s.count = s.eqwrite = 0;
    for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
    __syncthreads();
    bool aggregate_short = false;
    if constexpr (AGGREGATE_COARSE) {
        if (len > a.topk) {
            const unsigned bits = x[unsigned((2u * (t & 31u) + 1u) * len) >> 6];
            const unsigned peers = __match_any_sync(0xffffffffu, coarse(bits));
            aggregate_short = __any_sync(0xffffffffu, __popc(peers) >= 12) &&
                              !__any_sync(0xffffffffu, (bits & 0x7fffffffu) == 0);
        }
    }
    unsigned maximum_magnitude = 0;
    const unsigned full = len / (THREADS * 4) * (THREADS * 4);
    if (len > a.topk) {
        for (unsigned base = 0; base < full; base += THREADS * 4) {
            const unsigned i = base + t * 4;
            const uint4 v = (reinterpret_cast<uintptr_t>(x) & 15) == 0
                ? *reinterpret_cast<const uint4*>(x + i) : uint4{x[i], x[i + 1], x[i + 2], x[i + 3]};
            maximum_magnitude = max(maximum_magnitude,
                max(max(v.x & 0x7fffffffu, v.y & 0x7fffffffu), max(v.z & 0x7fffffffu, v.w & 0x7fffffffu)));
            const bool aggregate = aggregate_short || len >= 32768u;
            count_coarse_vector(s.hist.data, v.x, aggregate);
            count_coarse_vector(s.hist.data, v.y, aggregate);
            count_coarse_vector(s.hist.data, v.z, aggregate);
            count_coarse_vector(s.hist.data, v.w, aggregate);
        }
        for (unsigned i = full + t; i < len; i += THREADS) {
            const unsigned bits = x[i];
            maximum_magnitude = max(maximum_magnitude, bits & 0x7fffffffu);
            atomicAdd(&s.hist[coarse(bits)], 1u);
        }
    } else {
        for (unsigned i = t; i < len; i += THREADS) maximum_magnitude = max(maximum_magnitude, x[i] & 0x7fffffffu);
    }
    if (__any_sync(0xffffffffu, maximum_magnitude > 0x7f800000u) && (t & 31) == 0) atomicOr(&s.nan, 1u);
    __syncthreads();
    if (s.nan) {
        if (t == 0) {
            if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else out[0] = 0x3f3f3f3f;
        }
        return;
    }
    if (len <= a.topk) {
        write_short_indices<Index, THREADS>(out, a.topk, len, offset, a.idx_oob_fill_value);
        return;
    }
    select_hist<THREADS, BINS>(s, a.topk);
    const unsigned bin = s.threshold, ties = s.equal;
    unsigned remaining = a.topk - s.above;
    const uint2 bounds = coarse_bounds(bin);
    const bool buffered = ties <= CAP;
    if (bin != 0 && bin != 127 && bin != 128 && bin != 255)
        collect_exact<THREADS, Index, true>(a, s, x, out, len, bounds, buffered, offset);
    else
        collect_exact<THREADS, Index, false>(a, s, x, out, len, bounds, buffered, offset);
    __syncthreads();
    if (buffered && ties == remaining) {
        finish_small_rank_bucket<THREADS, Index, true>(out, offset, s, s.above, ties, remaining);
        return;
    }
    if (buffered && ties <= 64) {
        finish_small_rank_bucket<THREADS, Index, false>(out, offset, s, s.above, ties, remaining);
        return;
    }
    unsigned prefix = 0, mask = 0;
    unsigned rk[CAP / THREADS], ri[CAP / THREADS];
    int first_shift = 24;
    bool accept_bucket = false;
    if (buffered) {
        unsigned lo = 0xffffffffu, hi = 0;
    #pragma unroll
        for (unsigned j = 0; j < CAP / THREADS; ++j) {
            const unsigned pos = t + j * THREADS;
            rk[j] = pos < ties ? s.keys[pos] : 0;
            ri[j] = pos < ties ? s.indices[pos] : 0;
            if (pos < ties) { lo = min(lo, rk[j]); hi = max(hi, rk[j]); }
        }
        lo = __reduce_min_sync(0xffffffffu, lo);
        hi = __reduce_max_sync(0xffffffffu, hi);
        if ((t & 31) == 0) { s.minimum[t >> 5] = lo; s.warps[t >> 5] = hi; }
        __syncthreads();
        if (t < 32) {
            lo = __reduce_min_sync(0xffffffffu, t < WARPS ? s.minimum[t] : 0xffffffffu);
            hi = __reduce_max_sync(0xffffffffu, t < WARPS ? s.warps[t] : 0);
            if (t == 0) { s.threshold = lo; s.count = hi; }
        }
        __syncthreads();
        const unsigned diff = s.threshold ^ s.count;
        first_shift = diff ? ((31 - __clz(diff)) & ~7) : -8;
        mask = first_shift == 24 ? 0 : first_shift < 0 ? 0xffffffffu : 0xffffffffu << (first_shift + 8);
        prefix = s.threshold & mask;
    }
    for (int shift = first_shift; shift >= 0; shift -= 8) {
        for (unsigned b = t; b < 256; b += THREADS) s.hist[b] = 0;
        __syncthreads();
        const unsigned limit = buffered ? ties : len;
        for (unsigned j = t; j < limit; j += 2 * THREADS) {
            const unsigned next = j + THREADS;
            const unsigned bits0 = buffered ? 0 : x[j];
            const unsigned bits1 = !buffered && next < limit ? x[next] : 0;
            const unsigned key0 = buffered ? rk[j / THREADS] : ordered_key_from_bits(bits0);
            const unsigned key1 = next < limit ? (buffered ? rk[next / THREADS] : ordered_key_from_bits(bits1)) : 0;
            if ((buffered || coarse(bits0) == bin) && (key0 & mask) == prefix)
                atomicAdd(&s.hist[(key0 >> shift) & 255u], 1u);
            if (next < limit && (buffered || coarse(bits1) == bin) && (key1 & mask) == prefix)
                atomicAdd(&s.hist[(key1 >> shift) & 255u], 1u);
        }
        __syncthreads();
        select_hist<THREADS, 256>(s, remaining);
        remaining -= s.above;
        prefix |= s.threshold << shift;
        mask |= 255u << shift;
        if (remaining == s.equal) { accept_bucket = true; break; }
        __syncthreads();
    }
    for (unsigned j = t; j < (buffered ? ties : len); j += THREADS) {
        const unsigned bits = buffered ? 0 : x[j];
        const unsigned key = buffered ? rk[j / THREADS] : ordered_key_from_bits(bits);
        const unsigned index = buffered ? ri[j / THREADS] : j;
        if (buffered || coarse(bits) == bin) {
            if (key > prefix || (accept_bucket && key == prefix)) {
                out[atomicAdd(&s.write, 1u)] = Index(index) + offset;
            } else if (!accept_bucket && key == prefix) {
                const unsigned pos = atomicAdd(&s.eqwrite, 1u);
                if (pos < remaining) out[a.topk - remaining + pos] = Index(index) + offset;
            }
        }
    }
}

template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void exact_topk(TopkSelectArgs a) {
    __shared__ Shared<THREADS> s;
    exact_body<THREADS, Index>(a, s);
}

template <uint32_t THREADS, bool TRACK_SPARSE = false>
__device__ __forceinline__ bool prefer_register_short(TopkSelectArgs a, int end,
                                                                 bool* sparse = nullptr) {
    if (end < 0) return false;
    const unsigned length = unsigned(end);
    if (length <= a.topk) return true;
    __shared__ bool selected, sampled_sparse;
    const unsigned t = threadIdx.x;
    if (t < 32u) {
        const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(blockIdx.x) * a.stride_input_batch;
        const unsigned bits = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
        const unsigned key = ordered_key_from_bits(bits);
        const unsigned absolute = bits & 0x7fffffffu;
        const unsigned low = __reduce_min_sync(0xffffffffu, key);
        const unsigned high = __reduce_max_sync(0xffffffffu, key);
        const bool special = __any_sync(0xffffffffu, absolute >= 0x7f800000u);
        const bool quantized = __all_sync(0xffffffffu, (bits & 0xffffu) == 0u);
        const float value = __uint_as_float(bits);
        const bool integer = __all_sync(0xffffffffu, absolute < 0x4b000000u && value == truncf(value));
        const unsigned peers = __match_any_sync(0xffffffffu, bits);
        const bool repeated = __any_sync(0xffffffffu, __popc(peers) >= 8u);
        const unsigned sat_high = __popc(__ballot_sync(0xffffffffu, bits >= 0x40f80000u && bits <= 0x7f800000u));
        const bool saturated = uint64_t(sat_high) * length >= uint64_t(a.topk) * 24u;
        const unsigned tiny = __popc(__ballot_sync(0xffffffffu, bits && bits < 0x38800000u));
        if constexpr (TRACK_SPARSE) {
            const unsigned zeros = __popc(__ballot_sync(0xffffffffu, absolute == 0u));
            const bool nonnegative = __all_sync(0xffffffffu, absolute == 0u || bits <= 0x7f800000u);
            if (!t) sampled_sparse = zeros >= 28u && nonnegative;
        }
        if (t == 0)
            selected = special || quantized || integer || repeated || saturated || high - low <= 4095u || tiny >= 2u;
    }
    __syncthreads();
    if constexpr (TRACK_SPARSE) *sparse = sampled_sparse;
    return selected;
}

template <uint32_t THREADS>
__device__ __forceinline__ bool sample_sparse_positive(const unsigned* scores, unsigned length) {
    __shared__ bool sparse;
    const unsigned t = threadIdx.x;
    if (t < 32u) {
        const unsigned sample = scores[(uint64_t(length) * (2u * t + 1u)) >> 6];
        const unsigned magnitude = sample & 0x7fffffffu;
        const unsigned zeros = __popc(__ballot_sync(0xffffffffu, magnitude == 0u));
        const bool nonnegative = __all_sync(0xffffffffu,
            magnitude == 0u || sample <= 0x7f800000u);
        if (!t) sparse = zeros >= 28u && nonnegative;
    }
    __syncthreads();
    return sparse;
}

template <uint32_t THREADS>
__device__ __forceinline__ LongRowPolicy long_row_policy(TopkSelectArgs a, bool& ordered) {
    // Each warp examines eight coalesced tiles from one representative row.
    // Sampling only selects a speculative floor. Every output is proved by a
    // full-row count or by the exact fallback, including on mixed batches.
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    constexpr unsigned warps = THREADS / 32, samples = 256;
    const unsigned row = (2u * warp + 1u) * a.batch_size / (2u * warps);
    const int length = a.end_ptr[row];
    const bool valid = length > 16384 && unsigned(length) <= a.vocab_size;
    unsigned positive = 0, saturated = 0, lo = 255, hi = 0;
    bool nondecreasing = true, nonincreasing = true;
    if (valid) {
        const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    #pragma unroll
        for (unsigned group = 0; group < samples / 32; ++group) {
            const unsigned first = (unsigned(length) - 32) * (2u * group + 1u) / (2u * (samples / 32));
            const unsigned bits = scores[first + lane], bin = coarse(bits);
            const unsigned key = ordered_key_from_bits(bits);
            const unsigned previous = __shfl_up_sync(0xffffffffu, key, 1);
            const bool number = !is_nan_bits(bits);
            nondecreasing &= number && (!lane || key >= previous);
            nonincreasing &= number && (!lane || key <= previous);
            positive += bits != 0 && bits <= 0x7f800000u;
            saturated += bin == 255;
            lo = min(lo, bin);
            hi = max(hi, bin);
        }
        positive = __reduce_add_sync(0xffffffffu, positive);
        saturated = __reduce_add_sync(0xffffffffu, saturated);
        lo = __reduce_min_sync(0xffffffffu, lo);
        hi = __reduce_max_sync(0xffffffffu, hi);
        nondecreasing = __all_sync(0xffffffffu, nondecreasing);
        nonincreasing = __all_sync(0xffffffffu, nonincreasing);
    }
    const bool feasible = valid && positive && lo != hi && saturated * unsigned(length) < samples * a.topk;
    const bool sparse = feasible && positive * unsigned(length) <= samples * SAMPLE_CAP;
    const unsigned rows = __syncthreads_count(!lane && valid);
    const unsigned positives = __syncthreads_count(!lane && sparse);
    const unsigned sampled = __syncthreads_count(!lane && feasible && !sparse);
    const unsigned ordered_rows = __syncthreads_count(
        !lane && valid && lo != hi && (nondecreasing || nonincreasing));
    ordered = rows && ordered_rows * 4 >= rows * 3;
    if (rows && positives * 4 >= rows * 3) return positive_rows;
    if (rows && sampled * 4 >= rows * 3) return sampled_rows;
    return radix_rows;
}

template <uint32_t THREADS, typename Index>
__device__ void select_all_except_minimum(TopkSelectArgs a, Shared<THREADS>& s, unsigned length) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned row = blockIdx.x, t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* output = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    unsigned minimum = 0xffffffffu, column = 0xffffffffu;
    bool nan = false;
    for (unsigned i = t; i < length; i += THREADS) {
        const unsigned bits = scores[i], key = ordered_key_from_bits(bits);
        nan |= is_nan_bits(bits);
        if (key < minimum) {
            minimum = key;
            column = i;
        }
    }
    if (__syncthreads_or(nan)) {
        if (t == 0) {
            if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
        return;
    }
    const unsigned lo = __reduce_min_sync(0xffffffffu, minimum);
    const unsigned pos = __reduce_min_sync(0xffffffffu, minimum == lo ? column : 0xffffffffu);
    if (lane == 0) {
        s.minimum[warp] = lo;
        s.warps[warp] = pos;
    }
    __syncthreads();
    const unsigned key = lane < WARPS ? s.minimum[lane] : 0xffffffffu;
    const unsigned minimum_key = __reduce_min_sync(0xffffffffu, key);
    const unsigned excluded = __reduce_min_sync(0xffffffffu, lane < WARPS && key == minimum_key
                                                            ? s.warps[lane] : 0xffffffffu);
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    for (unsigned i = t; i < a.topk; i += THREADS)
        output[i] = Index(i + unsigned(i >= excluded)) + offset;
}

template <uint32_t THREADS, typename Index, bool CLASSIFY_LONG_ROWS = false, bool BUILD_SHORT_SUBSET = false,
         bool FILTER_REGISTER_POLICY = false>
__device__ __forceinline__ void register_short_rows(TopkSelectArgs a, uint32_t last_length) {
    if constexpr (CLASSIFY_LONG_ROWS) {
        if (blockIdx.x == 0) {
            const int first_length = a.end_ptr[0];
            bool variable = false;
            bool irregular = false;
            for (unsigned r = threadIdx.x; r < a.batch_size; r += THREADS) {
                const int length = a.end_ptr[r];
                variable |= length != first_length;
                irregular |= length > int(last_length) &&
                             unsigned(length) < a.vocab_size - last_length;
            }
            const bool has_variable_length = __syncthreads_or(variable);
            bool ordered = false;
            auto policy = has_variable_length ? long_row_policy<THREADS>(a, ordered) : irregular_rows;
            const bool has_irregular_long = __syncthreads_or(irregular);
            // Prefer full-row certification for a sampled ordered cohort.
            // Other irregular batches keep fusion unless the positive collector can certify them.
            if (has_irregular_long && policy != positive_rows)
                policy = ordered ? radix_rows : irregular_rows;
            if (!threadIdx.x) *batch_length_flag(a) = policy;
        }
    }
    const int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (!valid_row_length(end, a.vocab_size) || !RowLengthWindow::up_to(last_length).contains(unsigned(end))) return;
    __shared__ Shared<THREADS> s;
    if constexpr (FILTER_REGISTER_POLICY) {
        bool sparse = false;
        if (!prefer_register_short<THREADS, true>(a, end, &sparse)) {
            exact_body<THREADS, Index>(a, s);
            return;
        }
        if (sparse && a.topk <= CAP && unsigned(end) <= a.vocab_size &&
            finish_sparse_positive_row<THREADS, Index>(a, unsigned(end), s.indices)) return;
    }
    if constexpr (BUILD_SHORT_SUBSET) {
        if (end >= 0 && unsigned(end) <= a.topk) {
            if (threadIdx.x < 32) write_short_row_warp<Index, true>(a, blockIdx.x, unsigned(end));
            return;
        }
        if (end == int(a.topk + 1u)) {
            select_all_except_minimum<THREADS, Index>(a, s, unsigned(end));
            return;
        }
    }
    if constexpr (BUILD_SHORT_SUBSET || CLASSIFY_LONG_ROWS) {
        if (end > 8192 && unsigned(end) <= a.vocab_size) {
            if constexpr (CLASSIFY_LONG_ROWS) {
                if (!prefer_register_short<THREADS>(a, end)) {
                    exact_body<THREADS, Index>(a, s);
                    return;
                }
            }
            sample_select_direct<THREADS, Index, 16384, false, false, false, true>(a, s, unsigned(end), nullptr);
            return;
        }
    }
    if (end <= int(a.topk) || (CLASSIFY_LONG_ROWS && end > 8192)) exact_body<THREADS, Index>(a, s);
    else if (end <= 4096) sample_select_direct<THREADS, Index,4096,false,false,false,true>(a,s,unsigned(end),nullptr);
    else sample_select_direct<THREADS, Index,8192,false,false,false,true>(a,s,unsigned(end),nullptr);
}

template <uint32_t THREADS, typename Index, bool CLASSIFY_LENGTHS = false, bool AGGREGATE_COARSE = false, bool TRY_SPARSE = false>
__device__ __forceinline__ void exact_short_subset(TopkSelectArgs a, uint32_t bounds) {
    if constexpr (TRY_SPARSE && THREADS == 512) {
        register_short_rows<THREADS, Index, false, true, true>(a, RowLengthWindow::unpack_short(bounds).max_inclusive);
        return;
    }
    if constexpr (CLASSIFY_LENGTHS) {
        if (blockIdx.x == 0) {
            bool has_short_row = false;
            for (unsigned r = threadIdx.x; r < a.batch_size; r += THREADS)
                has_short_row |= a.end_ptr[r] <= int(a.vocab_size / 2);
            const bool use_stream = __syncthreads_or(has_short_row);
            if (threadIdx.x == 0) *batch_length_flag(a) = use_stream;
        }
    }
    int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (!valid_row_length(end, a.vocab_size)) return;
    if (!RowLengthWindow::unpack_short(bounds).contains(unsigned(end))) return;
    __shared__ Shared<THREADS> s;
    if constexpr (TRY_SPARSE) {
        if (end > int(a.topk) && unsigned(end) <= a.vocab_size) {
            const auto* scores = static_cast<const unsigned*>(a.input) +
                uint64_t(blockIdx.x) * a.stride_input_batch;
            if (sample_sparse_positive<THREADS>(scores, unsigned(end)) &&
                finish_sparse_positive_row<THREADS, Index, true>(a, unsigned(end), s.indices)) return;
        }
    }
    exact_body<THREADS, Index, AGGREGATE_COARSE>(a, s);
}

// Use a stratified warp sample to place a monotone histogram around the
// upper tail. The two saturation bins still cover every unsampled key.
template <uint32_t THREADS, typename Index, bool PROVE_RANK = false>
__device__ void ranged_stream(TopkSelectArgs a, Shared<THREADS>& s, StreamingHistogram<THREADS>& histogram) {
    streaming_exact<THREADS, Index, true, false, false, false, false, false, true, PROVE_RANK>(a, s, histogram);
}

template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void stream_exact_prefill_long_rows(TopkSelectArgs a, uint32_t split) {
    const int end = a.end_ptr[blockIdx.x];
    if (!valid_row_length(end, a.vocab_size) || !RowLengthWindow::above(split).contains(unsigned(end))) return;
    const unsigned length = end;
    __shared__ union { Shared<THREADS> state; StreamingHistogram<THREADS> histogram; } work;
    const auto policy = inspect_stream_sample<THREADS, true, true>(a, length);
    if (policy == maximum_fp32_range && finish_maximum_fp32_values<THREADS, Index>(a, length, work.histogram.hist)) return;
    if ((policy == increasing_order || policy == decreasing_order) &&
        finish_monotone_indices<THREADS, Index>(a, length, policy == increasing_order)) return;
    if (policy == narrow_mantissa_range &&
        finish_stream_narrow_mantissa<THREADS, Index>(a, length, work.histogram.hist)) return;
    if (policy == sparse_positive_range && finish_sparse_positive_row<THREADS, Index>(a, length, work.histogram.hist)) return;
    if (policy == near_zero_range && finish_stream_near_zero_row<THREADS, Index>(a, length, work.histogram.hist)) return;
    if (policy == separated_positive_range) {
        if (finish_stream_near_zero_row<THREADS, Index, true>(a, length, work.histogram.hist, nullptr, 0.98f)) return;
        ranged_stream<THREADS, Index, true>(a, work.state, work.histogram);
        return;
    }
    streaming_exact<THREADS, Index, true, true, true, false, false, true>(a, work.state, work.histogram);
}

template <uint32_t THREADS, typename Index, bool LOCAL_ZERO = true>
__device__ __forceinline__ void stream_exact_midwidth(TopkSelectArgs a) {
    const uint32_t row = blockIdx.x;
    const int length = a.end_ptr[row];
    if (uint32_t(length) <= a.topk && reinterpret_cast<uintptr_t>(a.output_index) % 16 == 0 &&
        a.stride_output_index_batch % 4 == 0) {
        if (threadIdx.x < 32) write_short_row_warp<Index, true>(a, row, length);
        return;
    }
    __shared__ union { Shared<THREADS> state; StreamingHistogram<THREADS> histogram; } work;
    const auto policy = inspect_stream_sample<THREADS, true>(a, unsigned(length));
    if ((policy == increasing_order || policy == decreasing_order) &&
        finish_monotone_indices<THREADS, Index>(a, unsigned(length), policy == increasing_order)) return;
    if (policy == narrow_mantissa_range &&
        finish_stream_narrow_mantissa<THREADS, Index>(a, unsigned(length), work.histogram.hist)) return;
    if (policy == sparse_positive_range &&
        finish_sparse_positive_row<THREADS, Index>(a, unsigned(length), work.histogram.hist)) return;
    if (policy == near_zero_range) {
        if constexpr (THREADS >= 512) {
            if (finish_stream_near_zero_row<THREADS, Index, false, true>(
                    a, unsigned(length), work.histogram.hist, &work.state)) return;
        } else if (finish_stream_near_zero_row<THREADS, Index>(a, unsigned(length), work.histogram.hist)) {
            return;
        }
    }
    if (policy == separated_positive_range) {
        if constexpr (THREADS >= 512) {
            if (finish_stream_near_zero_row<THREADS, Index, true, true>(
                    a, unsigned(length), work.histogram.hist, &work.state)) return;
        } else if (finish_stream_near_zero_row<THREADS, Index, true>(a, unsigned(length), work.histogram.hist)) {
            return;
        }
        ranged_stream<THREADS, Index, true>(a, work.state, work.histogram);
        return;
    }
    streaming_exact<THREADS, Index, true, LOCAL_ZERO, true, true, LOCAL_ZERO>(a, work.state, work.histogram);
}
}  // namespace detail

template <uint32_t THREADS, typename Index>
__global__ __launch_bounds__(THREADS, 1) void exact_topk(TopkSelectArgs a) {
    detail::exact_topk<THREADS, Index>(a);
}

template <typename Index, ExactShortSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1)
void exact_short_subset(TopkSelectArgs a, uint32_t bounds) {
    detail::exact_short_subset<Spec.threads, Index, Spec.classify_lengths,
        Spec.aggregate_coarse, Spec.try_sparse>(a, bounds);
}

template <uint32_t THREADS, typename Index, bool CLASSIFY_LONG_ROWS = false, bool BUILD_SHORT_SUBSET = false,
          bool FILTER_REGISTER_POLICY = false>
__global__ __launch_bounds__(THREADS, 1) void register_short_rows(TopkSelectArgs a, uint32_t last_length) {
    detail::register_short_rows<THREADS, Index, CLASSIFY_LONG_ROWS, BUILD_SHORT_SUBSET, FILTER_REGISTER_POLICY>(a, last_length);
}

template <typename Index, ExactLongSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1)
void stream_exact_long_subset(TopkSelectArgs a, uint32_t first_length) {
    constexpr auto THREADS = Spec.threads;
    constexpr bool FILTER_BATCH = Spec.filter_batch, REGULAR_LONG_ROWS = Spec.regular_long_rows;
    constexpr bool FAILED_ONLY = Spec.failed_only, AGGREGATE_VECTOR = Spec.aggregate_vector;
    using Shared = detail::Shared<THREADS>;
    using StreamingHistogram = detail::StreamingHistogram<THREADS>;
    unsigned policy = detail::radix_rows;
    if constexpr (FAILED_ONLY) {
        if (*detail::batch_length_flag(a) || !detail::sample_meta(a, blockIdx.x)[3]) return;
    } else if constexpr (FILTER_BATCH) {
        policy = *detail::batch_length_flag(a);
        if (!policy || (REGULAR_LONG_ROWS && policy == detail::sampled_rows)) return;
    }
    const int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (!valid_row_length(end, a.vocab_size)) return;
    if (!RowLengthWindow{first_length, UINT32_MAX}.contains(unsigned(end))) return;
    if constexpr (REGULAR_LONG_ROWS) {
        if (policy == detail::positive_rows && unsigned(end) <= a.vocab_size && *detail::candidate_state(a, blockIdx.x)) return;
    }
    if constexpr (FILTER_BATCH && !REGULAR_LONG_ROWS) {
        __shared__ union { Shared state; StreamingHistogram coarse_hist; } work;
        detail::streaming_exact<THREADS, Index, true, false, false>(a, work.state, work.coarse_hist);
    } else {
        __shared__ union { Shared state; StreamingHistogram coarse_hist; } work;
        if (end <= int(a.topk)) {
            detail::exact_body<THREADS, Index>(a, work.state);
            return;
        }
        if constexpr (THREADS == 256 && !FILTER_BATCH && !FAILED_ONLY && AGGREGATE_VECTOR) {
            if (unsigned(end) <= min(4096u, a.vocab_size) && end == int(a.topk + 1u)) {
                detail::select_all_except_minimum<THREADS, Index>(a, work.state, unsigned(end));
                return;
            }
        }
        // Estimate occupied coarse bins from one stratified warp. Select the
        // radix representation for the full-row exact histogram.
        __shared__ unsigned radix_mode;
        if (unsigned(end) <= a.vocab_size && threadIdx.x < 32) {
            const unsigned* row = static_cast<const unsigned*>(a.input) +
                                  uint64_t(blockIdx.x)*a.stride_input_batch;
            const unsigned bits=row[(unsigned(end)*(2u*threadIdx.x+1u))>>6];
            const unsigned key=ordered_key_from_bits(bits);
            const unsigned lo=__reduce_min_sync(0xffffffffu,key);
            const unsigned hi=__reduce_max_sync(0xffffffffu,key);
            const unsigned zeros=__popc(__ballot_sync(0xffffffffu,(bits&0x7fffffffu)==0));
            const unsigned tiny = __popc(__ballot_sync(0xffffffffu, bits > 0u && bits < detail::TINY_POSITIVE_LIMIT));
            const bool large = __any_sync(0xffffffffu, bits >= detail::TINY_POSITIVE_LIMIT && bits <= 0x7f800000u);
            unsigned certified_band = 0;
            if constexpr (THREADS == 256 && !FILTER_BATCH && !FAILED_ONLY && AGGREGATE_VECTOR) {
                const bool special = __any_sync(0xffffffffu, (bits & 0x7fffffffu) >= 0x7f800000u);
                const unsigned first = __shfl_sync(0xffffffffu, bits, 0);
                const unsigned digit = first & ~4095u;
                const bool narrow = __all_sync(0xffffffffu, (bits & ~4095u) == digit) &&
                                    __any_sync(0xffffffffu, bits != first);
                const unsigned small_negative = __popc(__ballot_sync(
                    0xffffffffu, bits > 0x80000000u && bits <= 0xb7800000u));
                const bool distant_negative = __any_sync(0xffffffffu, bits > 0xb7800000u && bits <= 0xff800000u);
                const unsigned previous = __shfl_up_sync(0xffffffffu, key, 1);
                const bool increasing = __all_sync(0xffffffffu, !(threadIdx.x & 31u) || key > previous);
                const bool decreasing = __all_sync(0xffffffffu, !(threadIdx.x & 31u) || key < previous);
                if (special && detail::sample_has_maximum_fp32(bits, unsigned(end), a.topk)) {
                    certified_band = 7;
                } else if (!special) {
                    if (increasing) certified_band = 5;
                    else if (decreasing) certified_band = 6;
                    else if (zeros >= 24u) certified_band = 1;
                    else if (small_negative >= 20u && large) certified_band = 2;
                    else if (tiny >= 2u && (large || distant_negative)) certified_band = 3;
                    else if (narrow && digit >= 0x00800000u && digit < 0x7f800000u) certified_band = 4;
                }
            } else if constexpr (REGULAR_LONG_ROWS) {
                const bool nan = __any_sync(0xffffffffu, is_nan_bits(bits));
                const unsigned prior = __shfl_up_sync(0xffffffffu, key, 1);
                const bool increasing = __all_sync(0xffffffffu, !threadIdx.x || key > prior);
                const bool decreasing = __all_sync(0xffffffffu, !threadIdx.x || key < prior);
                if (!nan) certified_band = increasing ? 5u : decreasing ? 6u : 0u;
            }
            if (!threadIdx.x) {
                const bool ranged = hi - lo < (1u << 17) || (tiny >= 2u && large) ||
                                    (lo >= 0x7fffffffu && 32u-zeros <= 2u+(48u*a.topk+unsigned(end)-1u)/unsigned(end));
                radix_mode = (certified_band << 2) | (ranged ? 2u : zeros ? 1u : 0u);
            }
        }
        __syncthreads();
        if constexpr (THREADS == 256 && !FILTER_BATCH && !FAILED_ONLY && AGGREGATE_VECTOR) {
            if (unsigned(end) <= a.vocab_size) {
                const unsigned band = radix_mode >> 2;
                if (band == 1 && detail::finish_sparse_positive_row<THREADS, Index>(
                        a, unsigned(end), work.coarse_hist.hist)) return;
                if (band == 2 && detail::finish_stream_near_zero_row<THREADS, Index>(
                        a, unsigned(end), work.coarse_hist.hist)) return;
                if (band == 3 && detail::finish_stream_near_zero_row<THREADS, Index, true, true>(
                        a, unsigned(end), work.coarse_hist.hist, &work.state)) return;
                if (band == 4 && detail::finish_stream_narrow_mantissa<THREADS, Index>(
                        a, unsigned(end), work.coarse_hist.hist)) return;
                if ((band == 5 || band == 6) && detail::finish_monotone_indices<THREADS, Index>(
                        a, unsigned(end), band == 5)) return;
                if (band == 7 && detail::finish_maximum_fp32_values<THREADS, Index>(
                        a, unsigned(end), work.coarse_hist.hist)) return;
            }
        }
        if constexpr (REGULAR_LONG_ROWS) {
            if (unsigned(end) <= a.vocab_size) {
                const unsigned band = radix_mode >> 2;
                if ((band == 5u || band == 6u) && detail::finish_monotone_indices<THREADS, Index>(
                        a, unsigned(end), band == 5u)) return;
            }
        }
        if (unsigned(end)>a.vocab_size) detail::exact_body<THREADS, Index>(a, work.state);
        else if ((radix_mode & 3u) == 2u)
            detail::ranged_stream<THREADS, Index, FAILED_ONLY || AGGREGATE_VECTOR>(a, work.state, work.coarse_hist);
        else if ((radix_mode & 3u) == 1u)
            detail::streaming_exact<THREADS, Index, true, true>(a, work.state, work.coarse_hist);
        else
            detail::streaming_exact<THREADS, Index, true, false, AGGREGATE_VECTOR>(a, work.state, work.coarse_hist);
    }
}

template <uint32_t THREADS, typename Index>
__global__ __launch_bounds__(THREADS, 1) void stream_exact_prefill_long_rows(TopkSelectArgs a, uint32_t split) {
    detail::stream_exact_prefill_long_rows<THREADS, Index>(a, split);
}

template <uint32_t THREADS, typename Index, bool LOCAL_ZERO = true>
__global__ __launch_bounds__(THREADS, 1) void stream_exact_midwidth(TopkSelectArgs a) {
    detail::stream_exact_midwidth<THREADS, Index, LOCAL_ZERO>(a);
}
}  // namespace indexer
