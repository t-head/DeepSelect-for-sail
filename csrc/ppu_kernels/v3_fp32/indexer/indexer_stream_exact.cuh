// SPDX-License-Identifier: Apache-2.0
// Adapted for PPU from SGLang TopK V2 exact mode.
// Copyright 2023-2024 SGLang Team.
// See README.md and third_party/sglang/LICENSE-SGLang.

#pragma once
namespace indexer {
using topk_select_common::is_nan_bits;
namespace detail {
constexpr unsigned BINS = 256, CAP = SGLANG_LOCAL_CAPACITY, SAMPLE_CAP = SGLANG_SAMPLE_CAPACITY;
struct Histogram {
    unsigned data[BINS];
    __device__ unsigned& operator[](unsigned i) { return data[i]; }
};
template <uint32_t THREADS, unsigned BucketCount>
struct StreamingRank {
    static constexpr unsigned WARPS = THREADS / 32;
    unsigned hist[BucketCount], warps[WARPS], threshold, above, equal;
    unsigned pad[256];
};
template <uint32_t THREADS>
struct Shared {
    static constexpr unsigned WARPS = THREADS / 32;
    Histogram hist;
    union { struct { unsigned keys[CAP], indices[CAP]; }; unsigned selected[2 * CAP]; };
    unsigned warps[WARPS], minimum[WARPS], threshold, above, equal, nan, write, count, eqwrite;
};
template <uint32_t THREADS> using StreamingHistogram = StreamingRank<THREADS, 4096>;

template <uint32_t THREADS>
union SplitWorkUnion {
    Shared<THREADS> s;
    StreamingHistogram<THREADS> hist;
    uint2 pairs[2048];
};

// Refinement also uses per-warp min/max, two counters and the grouped rank scratch.
constexpr unsigned RANK_GROUPS = 4096 / 32;
template <uint32_t THREADS>
constexpr size_t refine_smem = sizeof(SplitWorkUnion<THREADS>) +
    sizeof(unsigned) * (2 * (THREADS / 32) + 2 + RANK_GROUPS + 3);

template <uint32_t THREADS, typename Index>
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

__device__ __forceinline__ uint4 reserve_sample(unsigned* count, unsigned mask, unsigned* warp_end = nullptr) {
    unsigned lane = threadIdx.x & 31, lower = (1u << lane) - 1;
    unsigned b0 = __ballot_sync(0xffffffffu, mask & 1), b1 = __ballot_sync(0xffffffffu, mask & 2);
    unsigned b2 = __ballot_sync(0xffffffffu, mask & 4), b3 = __ballot_sync(0xffffffffu, mask & 8);
    unsigned n0 = __popc(b0), n1 = __popc(b1), n2 = __popc(b2), n3 = __popc(b3);
    unsigned base = 0, total = n0+n1+n2+n3;
    if (lane == 0 && total) base = atomicAdd(count,total);
    base = __shfl_sync(0xffffffffu,base,0);
    // The exclusive reservation end is uniform even when only some lanes write.
    if (warp_end) *warp_end = base + total;
    return {base+__popc(b0&lower),base+n0+__popc(b1&lower),
            base+n0+n1+__popc(b2&lower),base+n0+n1+n2+__popc(b3&lower)};
}

// All lanes have a valid vector in the main scan. Reserve one
// shared histogram update for lanes contributing to the same coarse bin.
__device__ __forceinline__ void count_coarse_vector(
        unsigned (&hist)[BINS], unsigned bits, bool aggregate) {
    const unsigned bin = coarse(bits);
    if (aggregate) {
        const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
        if (__all_sync(0xffffffffu, bin == b0)) { if ((threadIdx.x & 31) == 0) atomicAdd(&hist[b0], 32u); }
        else atomicAdd(&hist[bin], 1u);
    } else {
        atomicAdd(&hist[bin], 1u);
    }
}

__device__ __forceinline__ unsigned* batch_length_flag(TopkSelectArgs a) {
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(a.batch_size) * SGLANG_WORKSPACE_WORDS;
}
__device__ unsigned* sample_meta(TopkSelectArgs a, unsigned row) {
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(row) * SGLANG_WORKSPACE_WORDS;
}
__device__ __forceinline__ unsigned* split_row_hist(TopkSelectArgs a, unsigned row) {
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(a.batch_size) * SGLANG_WORKSPACE_WORDS +
           uint64_t(row) * SGLANG_SPLIT_EXTRA_WORDS;
}
__device__ __forceinline__ unsigned* split_row_ctrl(TopkSelectArgs a, unsigned row) { return split_row_hist(a, row) + SGLANG_SPLIT_HIST_WORDS; }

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

// Suffix scan of histogram groups. The one group containing rank k writes
// the exact threshold and counts; all threads take the same barriers.
template <uint32_t THREADS, unsigned N, typename S>
__device__ void select_hist(S& s, unsigned k) {
    constexpr unsigned ITEMS=N<THREADS?1:N/THREADS;
    constexpr unsigned ACTIVE_WARPS=(N<THREADS?(N+31u):THREADS)/32u;
    unsigned t=threadIdx.x,lane=t&31,warp=t>>5,sum=0,suffix=0;
    if(warp<ACTIVE_WARPS){
    #pragma unroll
        for(unsigned j=0;j<ITEMS;++j)if(N>=32u||t*ITEMS+j<N)sum+=s.hist[t*ITEMS+j];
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
                unsigned b=t*ITEMS+j,n=(N>=32u||b<N)?s.hist[b]:0u;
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
                const unsigned idx = reinterpret_cast<const volatile unsigned*>(pairs)[p];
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
                const unsigned b0=__shfl_sync(0xffffffffu,valid?bin:256u,0);
                if(b0<256u && __all_sync(0xffffffffu,valid && bin==b0)){
                    if(lane==0u) atomicAdd(&s.hist[b0],32u);
                } else if(valid) atomicAdd(&s.hist[bin],1u);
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
        if (keep && pos < a.topk) {
            if constexpr (FULL_ROW) out[pos++] = Index(column(j)) + offset;
            else out[pos++] = Index(indices[j]) + offset;
        }
    }
}

template <uint32_t THREADS, bool SINGLE_WARP = false>
__device__ void select_stream_rank_grouped(StreamingHistogram<THREADS>& histogram, unsigned k) {
    constexpr unsigned WARPS = THREADS / 32;
    constexpr unsigned group_size = 32;
    constexpr unsigned groups = RANK_GROUPS;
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

template <uint32_t THREADS, typename Index>
__device__ void finish_overflow_12bit(TopkSelectArgs a, Shared<THREADS>& s, StreamingHistogram<THREADS>& h,
                                      uint2* cold_pairs, unsigned& sm_write, unsigned& sm_count,
                                      unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                      const unsigned* scores, Index* out, unsigned len, int offset,
                                      uint2 bounds, unsigned population, unsigned remaining, unsigned row,
                                      unsigned initial_write = 0u, unsigned initial_prev_hi = 0xffffffffu) {
    constexpr unsigned WARPS = THREADS / 32, CAP_COLD = 2048u, S_ITERS = 1024u / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    unsigned previous_hi = initial_prev_hi;
    if (t == 0) sm_write = initial_write;
    __syncthreads();
    if (initial_prev_hi == 0xffffffffu && remaining > 1u && remaining <= 256u && population > CAP_COLD && bounds.y - bounds.x > 1u) {
        const unsigned higher = a.topk - remaining;
        unsigned sk[S_ITERS], sv = 0u, s_lo = 0xffffffffu, s_hi = 0u;
        bool sok[S_ITERS];
    #pragma unroll
        for (unsigned it = 0; it < S_ITERS; ++it) {
            const unsigned idx = t + it * THREADS;
            const unsigned k = ordered_key_from_bits(scores[unsigned((uint64_t(idx) * len) >> 10)]);
            const bool ok = k >= bounds.x && k < bounds.y;
            sok[it] = ok; sk[it] = k;
            if (ok) { ++sv; s_lo = min(s_lo, k); s_hi = max(s_hi, k); }
        }
        s_lo = __reduce_min_sync(0xffffffffu, s_lo); s_hi = __reduce_max_sync(0xffffffffu, s_hi);
        sv = __reduce_add_sync(0xffffffffu, sv);
        if (lane == 0) { sm_min[warp] = s_lo; sm_max[warp] = s_hi; h.warps[warp] = sv; }
        __syncthreads();
        const unsigned glo = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
        const unsigned ghi = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
        const unsigned gcnt = __reduce_add_sync(0xffffffffu, lane < WARPS ? h.warps[lane] : 0u);
        if (gcnt >= 32u && ghi > glo) {
            // Both extrema are samples, so the largest offset is ghi - glo inclusive.
            const unsigned s_span = ghi - glo, s_sh = unsigned(max(0, 20 - __clz(s_span)));
            for (unsigned b = t; b < 4096u; b += THREADS) h.hist[b] = 0u;
            if (t == 0) sm_count = 0u;
            __syncthreads();
        #pragma unroll
            for (unsigned it = 0; it < S_ITERS; ++it)
                if (sok[it]) atomicAdd(h.hist + ((sk[it] - glo) >> s_sh), 1u);
            __syncthreads();
            const unsigned s_rank = min(gcnt, max(unsigned((uint64_t(remaining) * gcnt * 3u) / (population * 2u)) + 6u, 8u));
            select_stream_rank_grouped<THREADS, true>(h, s_rank);
            const unsigned cut = glo + (h.threshold << s_sh);
            __syncthreads();
            const auto process_vec = [&](uint4 v, unsigned start, bool full_vec) {
                const unsigned vals[4] = {v.x, v.y, v.z, v.w}; unsigned keys[4], gm = 0u, em = 0u;
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const bool valid = full_vec || (start + j < len);
                    keys[j] = valid ? ordered_key_from_bits(vals[j]) : 0u;
                    gm |= unsigned(valid && keys[j] >= bounds.y) << j;
                    em |= unsigned(valid && keys[j] >= cut && keys[j] < bounds.y) << j;
                }
                if (__any_sync(0xffffffffu, gm)) {
                    const uint4 pos = reserve_sample(&sm_write, gm); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) if (((gm >> j) & 1u) && slots[j] < a.topk) out[slots[j]] = Index(start + j) + offset;
                }
                if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&sm_count, em); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) if (((em >> j) & 1u) && slots[j] < CAP_COLD) cold_pairs[slots[j]] = {keys[j], start + j};
                }
            };
            const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
            unsigned base = 0u;
            if (aligned) {
                for (; base + THREADS * 4u < full; base += THREADS * 8u) {
                    const unsigned first = base + t * 4u, second = first + THREADS * 4u;
                    uint4 u{}, v{};
                    load_global_pair(scores + first, scores + second, u, v);
                    process_vec(u, first, true);
                    process_vec(v, second, true);
                }
            }
            for (; base < len; base += THREADS * 4u) {
                const unsigned start = base + t * 4u; const bool full_vec = base < full;
                const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                    : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                         : load4(scores, start, len);
                process_vec(v, start, full_vec);
            }
            __syncthreads();
            const unsigned staged = sm_count;
            if (staged >= remaining && staged <= CAP_COLD) {
                if (staged == remaining) {
                    for (unsigned i = t; i < staged; i += THREADS) out[higher + i] = Index(cold_pairs[i].y) + offset;
                } else {
                    auto selection = a; selection.topk = remaining; selection.output_index = out + higher; selection.stride_output_index_batch = 0;
                    if (staged <= 1024u)
                        sample_select_direct<THREADS, Index, 1024u, false, false, false, false, true>(selection, s, staged, cold_pairs, row);
                    else
                        sample_select_direct<THREADS, Index, CAP_COLD, false, false, false, false, true>(selection, s, staged, cold_pairs, row);
                }
                return;
            }
            previous_hi = bounds.y;
            if (staged > CAP_COLD) { bounds.x = max(bounds.x, cut); population = staged; }
            __syncthreads();
        }
    }
    for (unsigned pass = 0;; ++pass) {
        const unsigned span = bounds.y - bounds.x, higher = a.topk - remaining;
        const bool whole = remaining == population, emit_ties = whole || span <= 1u;
        const bool single_max = !emit_ties && remaining == 1u;
        const bool stage = !emit_ties && !single_max && population <= CAP_COLD;
        const unsigned digit_shift = span > 1u ? unsigned(max(0, 20 - __clz(span - 1u))) : 0u;
        if (!emit_ties && !single_max && !stage)
            for (unsigned bin = t; bin < 4096u; bin += THREADS) h.hist[bin] = 0u;
        if (t == 0) sm_count = 0u;
        __syncthreads();
        bool ties_full = false;
        unsigned bin_min = 0xffffffffu, bin_max = 0u, max_col = 0xffffffffu, run_bin = 0xffffffffu, run_cnt = 0u;
        const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
        for (unsigned base = 0; base < len; base += THREADS * 4u) {
            if (emit_ties && !whole && (higher == 0u || bounds.y >= previous_hi)) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&sm_count, 0u) : 0u, 0);
                if (cur >= remaining) break;
            }
            const unsigned start = base + t * 4u;
            const bool full_vec = base < full;
            const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                     : load4(scores, start, len);
            const unsigned vals[4] = {v.x, v.y, v.z, v.w};
            unsigned keys[4], gm = 0u, em = 0u;
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const bool valid = full_vec || (start + j < len);
                keys[j] = valid ? ordered_key_from_bits(vals[j]) : 0u;
                const bool is_gt = valid && keys[j] >= bounds.y && keys[j] < previous_hi;
                const bool is_eq = valid && keys[j] >= bounds.x && keys[j] < bounds.y;
                gm |= unsigned(is_gt) << j; em |= unsigned(is_eq) << j;
                if (single_max && is_eq) {
                    if (max_col == 0xffffffffu || keys[j] > bin_max) { bin_max = keys[j]; max_col = start + j; }
                } else if (!emit_ties && !single_max && !stage && is_eq) {
                    bin_min = min(bin_min, keys[j]); bin_max = max(bin_max, keys[j]);
                    const unsigned rb = (keys[j] - bounds.x) >> digit_shift;
                    if (rb == run_bin) { ++run_cnt; }
                    else { if (run_cnt) atomicAdd(h.hist + run_bin, run_cnt); run_bin = rb; run_cnt = 1u; }
                }
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&sm_write, gm);
                const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j)
                    if (((gm >> j) & 1u) && slots[j] < a.topk) out[slots[j]] = Index(start + j) + offset;
            }
            if (stage) {
                if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&sm_count, em);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j)
                        if (((em >> j) & 1u) && slots[j] < CAP_COLD) cold_pairs[slots[j]] = {keys[j], start + j};
                }
            } else if (emit_ties) {
                if (whole) {
                    if (__any_sync(0xffffffffu, em)) {
                        const uint4 pos = reserve_sample(&sm_count, em);
                        const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                    #pragma unroll
                        for (unsigned j = 0; j < 4u; ++j)
                            if (((em >> j) & 1u) && higher + slots[j] < a.topk) out[higher + slots[j]] = Index(start + j) + offset;
                    }
                } else if (!ties_full) {
                    const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&sm_count, 0u) : 0u, 0);
                    if (cur >= remaining) { ties_full = true; }
                    else if (__any_sync(0xffffffffu, em)) {
                        unsigned warp_end;
                        const uint4 pos = reserve_sample(&sm_count, em, &warp_end);
                        ties_full = warp_end >= remaining;
                        const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                    #pragma unroll
                        for (unsigned j = 0; j < 4u; ++j)
                            if ((em >> j) & 1u) {
                                if (slots[j] < remaining) out[higher + slots[j]] = Index(start + j) + offset;
                            }
                    }
                }
            }
        }
        if (single_max) {
            const unsigned wmax = __reduce_max_sync(0xffffffffu, max_col != 0xffffffffu ? bin_max : 0u);
            const unsigned win_mask = __ballot_sync(0xffffffffu, max_col != 0xffffffffu && bin_max == wmax);
            const unsigned wcol = win_mask ? __shfl_sync(0xffffffffu, max_col, unsigned(__ffs(win_mask) - 1)) : 0xffffffffu;
            if (lane == 0) { sm_max[warp] = wmax; sm_min[warp] = wcol; }
            __syncthreads();
            if (warp == 0) {
                const unsigned col = lane < WARPS ? sm_min[lane] : 0xffffffffu;
                const bool ok = col != 0xffffffffu;
                const unsigned gmax = __reduce_max_sync(0xffffffffu, ok ? sm_max[lane] : 0u);
                const unsigned gmask = __ballot_sync(0xffffffffu, ok && sm_max[lane] == gmax);
                const unsigned gcol = gmask ? __shfl_sync(0xffffffffu, col, unsigned(__ffs(gmask) - 1)) : 0u;
                if (lane == 0 && higher < a.topk) out[higher] = Index(gcol) + offset;
            }
            return;
        }
        if (!emit_ties && !stage) {
            const unsigned active_flush = __ballot_sync(0xffffffffu, run_cnt != 0u);
            if (active_flush) {
                const unsigned l0 = unsigned(__ffs(active_flush) - 1), b0 = __shfl_sync(0xffffffffu, run_bin, l0);
                if (__all_sync(0xffffffffu, run_cnt == 0u || run_bin == b0)) {
                    const unsigned wsum = __reduce_add_sync(0xffffffffu, run_cnt);
                    if (lane == l0) atomicAdd(h.hist + b0, wsum);
                } else if (run_cnt) { atomicAdd(h.hist + run_bin, run_cnt); }
            }
        }
        __syncthreads();
        if (emit_ties) return;
        if (stage) break;
        bin_min = __reduce_min_sync(0xffffffffu, bin_min); bin_max = __reduce_max_sync(0xffffffffu, bin_max);
        if (lane == 0) { sm_min[warp] = bin_min; sm_max[warp] = bin_max; }
        __syncthreads();
        const unsigned actual_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
        const unsigned actual_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
        if (actual_min == actual_max) {
            const unsigned next_hi = actual_min < 0xffffffffu ? actual_min + 1u : actual_min;
            previous_hi = next_hi; bounds.x = actual_min; bounds.y = next_hi;
            __syncthreads(); continue;
        }
        select_stream_rank_grouped<THREADS, true>(h, remaining);
        const unsigned digit = h.threshold;
        remaining -= h.above; population = h.equal; previous_hi = bounds.y;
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
        for (unsigned i = t; i < population; i += THREADS) out[higher + i] = Index(cold_pairs[i].y) + offset;
    } else {
        auto selection = a; selection.topk = remaining; selection.output_index = out + higher; selection.stride_output_index_batch = 0;
        sample_select_direct<THREADS, Index, CAP_COLD, false, false, false, false, true>(selection, s, population, cold_pairs, row);
    }
}

template <uint32_t THREADS, typename Index, bool DIRECT,
         bool GROUP_RANK = false, bool FAST_GROUP_RANK = GROUP_RANK, bool PAIR_RESERVATION = false,
         bool DEFER_OVERFLOW = true>
__device__ void streaming_exact(TopkSelectArgs a, Shared<THREADS>& s,
                                StreamingHistogram<THREADS>& coarse_hist, unsigned row = blockIdx.x) {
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
    __syncthreads();
    unsigned magnitude = 0;
    auto count = [&](unsigned bits) {
        const unsigned absolute = bits & 0x7fffffffu;
        magnitude = max(magnitude, absolute);
        atomicAdd(&coarse_hist.hist[recover_bin(bits)], 1u);
    };
    const auto count_vector = [&](uint4 words) {
        count(words.x); count(words.y); count(words.z); count(words.w);
    };
    // Issue the next aligned vector load before updating this tile's counters.
    constexpr unsigned STRIPE = 4 * THREADS;
    unsigned col = 4 * t;
    for (; col + STRIPE + 3 < len; col += 2 * STRIPE) {
        const uint4 u = *reinterpret_cast<const uint4*>(scores + col);
        const uint4 v = *reinterpret_cast<const uint4*>(scores + col + STRIPE);
        count_vector(u); count_vector(v);
    }
    if (col + 3 < len) count_vector(*reinterpret_cast<const uint4*>(scores + col));
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    if (__syncthreads_or(magnitude > 0x7f800000u)) {
        reject_nan();
        return;
    }
    if (GROUP_RANK) {
        select_stream_rank_grouped<THREADS, FAST_GROUP_RANK>(coarse_hist, a.topk);
    } else {
        select_hist<THREADS, 4096>(coarse_hist, a.topk);
    }
    const unsigned bin = coarse_hist.threshold;
    const uint2 bounds = recover_bounds(bin);
    unsigned population = coarse_hist.equal, remaining = a.topk - coarse_hist.above;
    static_assert(DIRECT, "streaming_exact requires DIRECT=true");
    // All threads have copied the coarse rank before reusing its shared storage.
    __syncthreads();
    if (!t) s.write = s.count = 0;
    __syncthreads();
    if (population > CAP) {
        if (bounds.y - bounds.x <= 1u || remaining == population) {
            const unsigned higher = a.topk - remaining;
            const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
            const bool whole = remaining == population;
            for (unsigned base = 0; base < len; base += THREADS * 4u) {
                if (!whole && higher == 0u) {
                    const unsigned cur = __shfl_sync(0xffffffffu, (t & 31u) == 0 ? atomicAdd(&s.count, 0u) : 0u, 0);
                    if (cur >= remaining) break;
                }
                const unsigned start = base + t * 4u;
                const bool full_vec = base < full;
                const uint4 v = full_vec ? *reinterpret_cast<const uint4*>(scores + start) : load4(scores, start, len);
                const unsigned vals[4] = {v.x, v.y, v.z, v.w};
                unsigned gm = 0u, em = 0u;
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const bool valid = full_vec || (start + j < len);
                    const unsigned key = valid ? ordered_key_from_bits(vals[j]) : 0u;
                    gm |= unsigned(valid && key >= bounds.y) << j;
                    em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
                }
                if (__any_sync(0xffffffffu, gm)) {
                    const uint4 pos = reserve_sample(&s.write, gm);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j)
                        if (((gm >> j) & 1u) && slots[j] < a.topk) out[slots[j]] = Index(start + j) + offset;
                }
                if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&s.count, em);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j)
                        if (((em >> j) & 1u) && slots[j] < remaining) out[higher + slots[j]] = Index(start + j) + offset;
                }
            }
            return;
        }
        if constexpr (DEFER_OVERFLOW) {
            if (a.ppu_workspace) {
                if (t == 0) {
                    auto* flags = static_cast<unsigned*>(a.ppu_workspace);
                    auto* m = flags + a.batch_size + uint64_t(row) * 4u;
                    m[0] = bounds.x;
                    m[1] = bounds.y;
                    m[2] = population;
                    m[3] = remaining;
                    flags[row] = 1u;
                }
                return;
            }
        }
        if (t == 0) kerutils::trap();
        return;
    }
    // The zero, zero-adjacent, and saturated bins need integer endpoints.
    const bool compare_float = (bin > 0u && bin < 2046u) || (bin > 2049u && bin < 4095u);
    if (compare_float)
        collect_paired_direct<THREADS, Index, true, false, PAIR_RESERVATION>(s, scores, out, len, bounds, offset);
    else
        collect_paired_direct<THREADS, Index, false, false, PAIR_RESERVATION>(s, scores, out, len, bounds, offset);
    __syncthreads();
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

template <uint32_t THREADS, typename Index>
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
    unsigned maximum_magnitude = 0;
    const unsigned full = len / (THREADS * 4) * (THREADS * 4);
    if (len > a.topk) {
        for (unsigned base = 0; base < full; base += THREADS * 4) {
            const unsigned i = base + t * 4;
            const uint4 v = (reinterpret_cast<uintptr_t>(x) & 15) == 0
                ? *reinterpret_cast<const uint4*>(x + i) : uint4{x[i], x[i + 1], x[i + 2], x[i + 3]};
            maximum_magnitude = max(maximum_magnitude,
                max(max(v.x & 0x7fffffffu, v.y & 0x7fffffffu), max(v.z & 0x7fffffffu, v.w & 0x7fffffffu)));
            const bool aggregate = len >= 32768u;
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
    const unsigned limit = buffered ? ties : len;
    for (unsigned base = 0; base < limit; base += THREADS) {
        const unsigned j = base + t;
        const bool active = j < limit;
        const unsigned bits = active && !buffered ? x[j] : 0u;
        const unsigned key = active ? (buffered ? rk[j / THREADS] : ordered_key_from_bits(bits)) : 0u;
        const unsigned index = active ? (buffered ? ri[j / THREADS] : j) : 0u;
        const bool in_bin = active && (buffered || coarse(bits) == bin);
        const bool is_gt = in_bin && (key > prefix || (accept_bucket && key == prefix));
        const bool is_eq = in_bin && !accept_bucket && key == prefix;
        if (!__any_sync(0xffffffffu, is_gt || is_eq)) continue;
        const uint2 slot = reserve_vector(&s.write, &s.eqwrite, unsigned(is_gt), unsigned(is_eq));
        if (is_gt && slot.x < a.topk) out[slot.x] = Index(index) + offset;
        if (is_eq && slot.y < remaining) out[a.topk - remaining + slot.y] = Index(index) + offset;
    }
}

template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void exact_topk(TopkSelectArgs a) {
    __shared__ Shared<THREADS> s;
    exact_body<THREADS, Index>(a, s);
}

template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void exact_short_subset(TopkSelectArgs a, uint32_t bounds) {
    int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (!valid_row_length(end, a.vocab_size)) return;
    if (!RowLengthWindow::unpack_short(bounds).contains(unsigned(end))) return;
    __shared__ Shared<THREADS> s;
    exact_body<THREADS, Index>(a, s);
}

template <uint32_t THREADS, typename Index>
__device__ bool try_stream_smallk_1pass(TopkSelectArgs a, unsigned length, Shared<THREADS>& state,
                                        unsigned* histogram, unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32, VEC_SAMPLES = 512u, CAPACITY = 4096u - BINS;
    if (a.topk * 7u > CAPACITY || length <= 16384u || a.return_value || a.sorted_value || a.sorted_index) return false;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    if ((reinterpret_cast<uintptr_t>(scores) & 15u) != 0u) return false;
    constexpr unsigned VEC_ITERS = (VEC_SAMPLES + THREADS - 1u) / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    __shared__ unsigned count, greater, equal, warps[WARPS], min_warps[WARPS], threshold, above, tied;
    for (unsigned b = t; b < 4096u; b += THREADS) histogram[b] = 0u;
    if (t == 0) count = threshold = above = tied = 0u;
    __syncthreads();
    const unsigned stride4 = max(1u, length >> 11), max_pos4 = (length - 4u) & ~3u;
    uint4 sample_vecs[VEC_ITERS];
#pragma unroll
    for (unsigned it = 0; it < VEC_ITERS; ++it) {
        const unsigned g = t + it * THREADS; const bool active = g < VEC_SAMPLES;
        uint4 w{0u, 0u, 0u, 0u};
        if (active) {
            const unsigned base = unsigned(((uint64_t(g) * length) >> 9) & ~3ull), h = ((g * 2654435761u) >> 16) & 0xffffu;
            w = *reinterpret_cast<const uint4*>(scores + min(base + (unsigned((uint64_t(h) * stride4) >> 16) << 2), max_pos4));
        }
        const unsigned raw4[4] = {w.x, w.y, w.z, w.w}; unsigned k4[4];
    #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const bool ok = active && !is_nan_bits(raw4[j]);
            const unsigned key = ok ? canonical_key_from_bits(raw4[j]) : 0u; k4[j] = key;
            const unsigned bin = ok ? (key >> 20) : 4096u, b0 = __shfl_sync(0xffffffffu, bin, 0);
            if (__all_sync(0xffffffffu, ok && bin == b0)) { if (lane == 0) atomicAdd(histogram + b0, 32u); }
            else if (ok) atomicAdd(histogram + bin, 1u);
        }
        sample_vecs[it] = {k4[0], k4[1], k4[2], k4[3]};
    }
    __syncthreads();
    struct HistogramView { unsigned *hist, *warps, &threshold, &above, &equal; };
    HistogramView rank_view{histogram, warps, threshold, above, tied};
    const unsigned tail = unsigned((uint64_t(a.topk) * 2048u * 18u + uint64_t(length) * 8u - 1u) / (uint64_t(length) * 8u));
    const unsigned rank0 = min(2048u, tail + 14u);
    select_hist<THREADS, 4096>(rank_view, rank0);
    unsigned rem_rank = rank0 - above, s_prefix = threshold << 20, s_mask = 0xfff00000u, sampled_ge = above + tied, eq_cnt = tied;
    const unsigned stop_eq = max(1u, unsigned((uint64_t(a.topk) * 2048u) / length));
    __syncthreads();
    for (int shift = 12; shift >= 4 && eq_cnt > stop_eq && eq_cnt > 1u && uint64_t(sampled_ge) * length > uint64_t(3u * a.topk) * 2048u; shift -= 8) {
        for (unsigned b = t; b < BINS; b += THREADS) histogram[b] = 0u;
        __syncthreads();
    #pragma unroll
        for (unsigned it = 0; it < VEC_ITERS; ++it) {
            const bool active = t + it * THREADS < VEC_SAMPLES;
            const unsigned k4[4] = {sample_vecs[it].x, sample_vecs[it].y, sample_vecs[it].z, sample_vecs[it].w};
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const bool ok = active && (k4[j] & s_mask) == s_prefix;
                const unsigned bin = ok ? ((k4[j] >> shift) & 255u) : 256u, b0 = __shfl_sync(0xffffffffu, bin, 0);
                if (__all_sync(0xffffffffu, ok && bin == b0)) { if (lane == 0) atomicAdd(histogram + b0, 32u); }
                else if (ok) atomicAdd(histogram + bin, 1u);
            }
        }
        __syncthreads(); select_hist<THREADS, BINS>(rank_view, rem_rank);
        rem_rank -= above; s_prefix |= threshold << shift; s_mask |= 255u << shift;
        eq_cnt = tied; sampled_ge = (rank0 - rem_rank) + tied; __syncthreads();
    }
    if (uint64_t(sampled_ge) * length > uint64_t(CAPACITY - 440u) * 2048u) { __syncthreads(); return false; }
    const unsigned lower = max(0x007fffffu, s_prefix); auto* columns = histogram + BINS; unsigned magnitude = 0u;
    const float low_f = __uint_as_float(lower & 0x80000000u ? lower ^ 0x80000000u : ~lower);
    const auto keep = [&](unsigned b) { return __uint_as_float(b) >= low_f; };
    const auto vec_mask = [&](uint4 w) {
        magnitude = max(magnitude, max(max(w.x & 0x7fffffffu, w.y & 0x7fffffffu), max(w.z & 0x7fffffffu, w.w & 0x7fffffffu)));
        return (unsigned(keep(w.x)) << 0) | (unsigned(keep(w.y)) << 1) | (unsigned(keep(w.z)) << 2) | (unsigned(keep(w.w)) << 3);
    };
    const auto emit_mask = [&](unsigned m, unsigned base_col) {
        if (!__any_sync(0xffffffffu, m)) return;
        const uint4 slots = reserve_sample(&count, m); const unsigned pos[4] = {slots.x, slots.y, slots.z, slots.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if ((m & (1u << j)) && pos[j] < CAPACITY) columns[pos[j]] = base_col + j;
    };
    const unsigned full = length / (4u * THREADS) * (4u * THREADS); unsigned tile = 0u;
    for (; tile + 4u * THREADS < full; tile += 8u * THREADS) {
        const unsigned first = tile + 4u * t, second = first + 4u * THREADS; uint4 head{}, tail_v{};
        load_global_pair(scores + first, scores + second, head, tail_v);
        const unsigned m0 = vec_mask(head), m1 = vec_mask(tail_v), cnt = __popc(m0) + __popc(m1);
        if (!__any_sync(0xffffffffu, cnt)) continue;
        unsigned scan = cnt, base_slot = 0u;
    #pragma unroll
        for (unsigned off = 1; off < 32; off <<= 1) { const unsigned prev = __shfl_up_sync(0xffffffffu, scan, off); if (lane >= off) scan += prev; }
        if (lane == 31u) base_slot = atomicAdd(&count, scan);
        unsigned pos = __shfl_sync(0xffffffffu, base_slot, 31) + scan - cnt;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if (m0 & (1u << j)) { if (pos < CAPACITY) columns[pos] = first + j; ++pos; }
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if (m1 & (1u << j)) { if (pos < CAPACITY) columns[pos] = second + j; ++pos; }
    }
    for (; tile < full; tile += 4u * THREADS) emit_mask(vec_mask(*reinterpret_cast<const uint4*>(scores + tile + 4u * t)), tile + 4u * t);
    if (tile < length) {
        const unsigned first = tile + 4u * t; const uint4 w = load4(scores, first, length);
        const unsigned vals[4] = {w.x, w.y, w.z, w.w}; unsigned m = 0u;
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if (first + j < length) { magnitude = max(magnitude, vals[j] & 0x7fffffffu); m |= unsigned(keep(vals[j])) << j; }
        emit_mask(m, first);
    }
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (__syncthreads_or(magnitude > 0x7f800000u)) {
        if (t == 0) { if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found"); else out[0] = 0x3f3f3f3f; }
        return true;
    }
    const unsigned total = count;
    if (total < a.topk || total > CAPACITY) { __syncthreads(); return false; }
    if (total == a.topk) { for (unsigned i = t; i < total; i += THREADS) out[i] = Index(columns[i]) + offset; return true; }
    if (total <= 1024u) { sample_select_direct<THREADS, Index, 1024, false, true, false, false, true>(a, state, total, reinterpret_cast<const uint2*>(columns), row); return true; }
    if (total <= 2048u) { sample_select_direct<THREADS, Index, 2048, false, true, false, false, true>(a, state, total, reinterpret_cast<const uint2*>(columns), row); return true; }
    unsigned lo = 0xffffffffu, hi = 0u;
    for (unsigned i = t; i < total; i += THREADS) { const unsigned k = ordered_key_from_bits(scores[columns[i]]); lo = min(lo, k); hi = max(hi, k); }
    lo = __reduce_min_sync(0xffffffffu, lo); hi = __reduce_max_sync(0xffffffffu, hi);
    if (lane == 0) { min_warps[warp] = lo; warps[warp] = hi; }
    if (t == 0) greater = equal = 0u;
    __syncthreads();
    lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? min_warps[lane] : 0xffffffffu);
    hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? warps[lane] : 0u);
    const unsigned diff = lo ^ hi; const int first_shift = diff ? ((31 - __clz(diff)) & ~7) : -8;
    unsigned mask = first_shift == 24 ? 0u : first_shift < 0 ? 0xffffffffu : 0xffffffffu << (first_shift + 8), prefix = lo & mask, remain = a.topk;
    bool whole = false;
    for (int shift = first_shift; shift >= 0 && !whole; shift -= 8) {
        for (unsigned i = t; i < BINS; i += THREADS) histogram[i] = 0u;
        __syncthreads();
        for (unsigned i = t; i < total; i += THREADS) {
            const unsigned key = ordered_key_from_bits(scores[columns[i]]);
            if ((key & mask) == prefix) atomicAdd(histogram + ((key >> shift) & 255u), 1u);
        }
        __syncthreads(); select_hist<THREADS, BINS>(rank_view, remain);
        remain -= above; prefix |= threshold << shift; mask |= 255u << shift; whole = remain == tied; __syncthreads();
    }
    for (unsigned base_i = 0; base_i < total; base_i += THREADS) {
        const unsigned i = base_i + t, col = i < total ? columns[i] : 0u;
        const unsigned key = i < total ? (ordered_key_from_bits(scores[col]) & mask) : 0u;
        const bool is_gt = i < total && key > prefix, is_eq = i < total && key == prefix;
        if (!__any_sync(0xffffffffu, is_gt || is_eq)) continue;
        const uint2 slot = reserve_vector(&greater, &equal, unsigned(is_gt), unsigned(is_eq));
        if (is_gt) out[slot.x] = Index(col) + offset;
        if (is_eq && (whole || slot.y < remain)) out[a.topk - remain + slot.y] = Index(col) + offset;
    }
    return true;
}

template <uint32_t THREADS, typename Index>
__device__ __forceinline__ void stream_exact_midwidth(TopkSelectArgs a) {
    if (a.ppu_workspace && threadIdx.x == 0) static_cast<unsigned*>(a.ppu_workspace)[blockIdx.x] = 0u;
    const uint32_t row = blockIdx.x;
    const int length = a.end_ptr[row];
    if (length < 0 || unsigned(length) > a.vocab_size) {
        if (threadIdx.x == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    if (unsigned(length) <= a.topk) {
        const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
        auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        bool lane_nan = false;
        const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
        const unsigned vec_end = aligned ? (unsigned(length) & ~3u) : 0u;
        for (unsigned col = threadIdx.x * 4u; col < vec_end; col += THREADS * 4u) {
            const uint4 v = *reinterpret_cast<const uint4*>(scores + col);
            lane_nan |= is_nan_bits(v.x) | is_nan_bits(v.y) | is_nan_bits(v.z) | is_nan_bits(v.w);
        }
        for (unsigned col = vec_end + threadIdx.x; col < unsigned(length); col += THREADS)
            lane_nan |= is_nan_bits(scores[col]);
        if (__syncthreads_or(lane_nan)) {
            if (threadIdx.x == 0) {
                if (a.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
                else out[0] = 0x3f3f3f3f;
            }
        } else {
            const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
            write_short_indices<Index, THREADS>(out, a.topk, unsigned(length), offset, a.idx_oob_fill_value);
        }
        return;
    }
    __shared__ union { Shared<THREADS> state; StreamingHistogram<THREADS> histogram; } work;
    if (length > int(a.topk) && try_stream_smallk_1pass<THREADS, Index>(a, unsigned(length), work.state, work.histogram.hist, row)) return;
    streaming_exact<THREADS, Index, true, false, false, false, true>(a, work.state, work.histogram);
}
}  // namespace detail

template <uint32_t THREADS, typename Index>
__global__ __launch_bounds__(THREADS, 1) void exact_topk(TopkSelectArgs a) { detail::exact_topk<THREADS, Index>(a); }

template <typename Index, ExactShortSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1) void exact_short_subset(TopkSelectArgs a, uint32_t bounds) {
    detail::exact_short_subset<Spec.threads, Index>(a, bounds);
}

template <typename Index, ExactLongSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1)
void stream_exact_long_subset(TopkSelectArgs a, uint32_t first_length) {
    constexpr auto THREADS = Spec.threads;
    using Shared = detail::Shared<THREADS>;
    using StreamingHistogram = detail::StreamingHistogram<THREADS>;
    if (a.ppu_workspace && threadIdx.x == 0) static_cast<unsigned*>(a.ppu_workspace)[blockIdx.x] = 0u;
    const int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (!valid_row_length(end, a.vocab_size)) return;
    if (!RowLengthWindow{first_length, UINT32_MAX}.contains(unsigned(end))) return;
    __shared__ union { Shared state; StreamingHistogram coarse_hist; } work;
    if (end <= int(a.topk) || unsigned(end) > a.vocab_size) {
        detail::exact_body<THREADS, Index>(a, work.state);
        return;
    }
    if (detail::try_stream_smallk_1pass<THREADS, Index>(a, unsigned(end), work.state, work.coarse_hist.hist)) return;
    detail::streaming_exact<THREADS, Index, true, false, false, false, true>(
        a, work.state, work.coarse_hist);
}

template <uint32_t THREADS, typename Index>
__global__ __launch_bounds__(THREADS, 1) void stream_exact_midwidth(TopkSelectArgs a) {
    detail::stream_exact_midwidth<THREADS, Index>(a);
}

template <uint32_t THREADS, typename Index>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, 2) void stream_exact_overflow_refine(TopkSelectArgs a) {
    const auto* flags = static_cast<const unsigned*>(a.ppu_workspace);
    const unsigned t = threadIdx.x, lane = t & 31u;
    bool any_ovf = false;
    for (unsigned r = t; r < a.batch_size; r += THREADS) any_ovf |= (flags[r] != 0u);
    if (!__syncthreads_or(any_ovf)) return;
    __shared__ detail::SplitWorkUnion<THREADS> work;
    __shared__ unsigned sm_write, sm_count, sm_min[THREADS / 32], sm_max[THREADS / 32];
    unsigned ovf_idx = 0u;
    for (unsigned r0 = 0u; r0 < a.batch_size; r0 += 32u) {
        const bool flagged = (r0 + lane < a.batch_size) && (flags[r0 + lane] != 0u);
        unsigned mask = __ballot_sync(0xffffffffu, flagged);
        while (mask) {
            const unsigned bit = unsigned(__ffs(mask) - 1);
            mask &= mask - 1u;
            if ((ovf_idx % gridDim.x) == blockIdx.x) {
                const unsigned row = r0 + bit;
                const unsigned* m = flags + a.batch_size + uint64_t(row) * 4u;
                const uint2 bounds{m[0], m[1]}; const unsigned population = m[2], remaining = m[3];
                const unsigned len = a.end_ptr ? unsigned(a.end_ptr[row]) : a.vocab_size;
                const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
                const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
                detail::finish_overflow_12bit<THREADS, Index>(a, work.s, work.hist, work.pairs, sm_write, sm_count, sm_min, sm_max, scores, out, len, offset, bounds, population, remaining, row);
                __syncthreads();
            }
            ++ovf_idx;
        }
    }
}
}  // namespace indexer
