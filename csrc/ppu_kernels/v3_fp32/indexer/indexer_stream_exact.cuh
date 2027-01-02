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
struct alignas(16) StreamingRank {
    static constexpr unsigned WARPS = THREADS / 32;
    unsigned hist[BucketCount], warps[WARPS], threshold, above, equal;
    unsigned pad[256];
};
template <uint32_t THREADS>
struct alignas(16) Shared {
    static constexpr unsigned WARPS = THREADS / 32;
    Histogram hist;
    union { struct { unsigned keys[CAP], indices[CAP]; }; unsigned selected[2 * CAP]; };
    unsigned warps[WARPS], minimum[WARPS], threshold, above, equal, nan, write, count, eqwrite;
};
template <uint32_t THREADS> using StreamingHistogram = StreamingRank<THREADS, 4096>;
template <uint32_t THREADS>
struct alignas(16) IncreaseState {
    Shared<THREADS> s;
    alignas(16) unsigned gt_buf[2 * CAP];
};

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

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
__device__ void exact_body(TopkSelectArgs a, Shared<THREADS>& s, unsigned row = blockIdx.x);

__device__ uint4 load4(const unsigned* x, unsigned i, unsigned len) {
    if (i + 3 < len && (reinterpret_cast<uintptr_t>(x + i) & 15) == 0)
        return *reinterpret_cast<const uint4*>(x + i);
    return {i < len ? x[i] : 0u, i + 1 < len ? x[i+1] : 0u, i + 2 < len ? x[i+2] : 0u, i + 3 < len ? x[i+3] : 0u};
}

// Monotone exponent/mantissa bins. Saturation is exact because an oversized
// boundary bucket uses the FP32 refinement path, never truncation.
__device__ __forceinline__ unsigned coarse(unsigned bits, bool det = false) {
    if (det && (bits & 0x7fffffffu) == 0u) bits = 0u;
    unsigned mag = bits & 0x7fffffffu;
    unsigned q = min(127u, unsigned(max(0, int(mag >> 19) - 1952)));
    return (q | 128u) ^ (unsigned(int(bits) >> 31) & 255u);
}

__device__ __forceinline__ unsigned stream_key_from_bits(unsigned bits, bool det) {
    return det ? topk_select_fp32::canonical_key_from_bits(bits)
               : topk_select_fp32::ordered_key_from_bits(bits);
}

template <uint32_t THREADS, typename Index, bool VOLATILE_READ = false>
__device__ __forceinline__ void sort_selected_output_indices(
    Index* out, unsigned count, int offset, Shared<THREADS>& s,
    unsigned* scratch_buf1 = nullptr, unsigned max_bound = 0xffffffffu) {
    if (count <= 1u) return;
    const unsigned t = threadIdx.x;
    __syncthreads();
    if constexpr (THREADS >= 1024u) {
        // Cold 1024-thread bucket-overflow kernel runs under LAUNCH_BOUNDS(1024, 2) (64-VGPR cap).
        for (unsigned i = t; i < count; i += THREADS) {
            Index raw;
            if constexpr (VOLATILE_READ) {
                raw = static_cast<const volatile Index*>(out)[i];
            } else {
                raw = out[i];
            }
            s.selected[i] = unsigned(int64_t(raw) - int64_t(offset));
        }
        __syncthreads();
        topk_select_fp32::sort_indices_bitonic_smem<THREADS, 1u>(s.selected, count);
        for (unsigned i = t; i < count; i += THREADS) {
            out[i] = Index(int64_t(s.selected[i]) + int64_t(offset));
        }
        __syncthreads();
        return;
    }
    const bool vec4_ok = (sizeof(Index) == 4u) && ((count & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const unsigned vecs = count >> 2;
        auto* sel4 = reinterpret_cast<uint4*>(s.selected);
        const uint32_t uoff = uint32_t(offset);
        for (unsigned i = t; i < vecs; i += THREADS) {
            uint4 v;
            if constexpr (VOLATILE_READ) {
                const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(out) + (i << 2);
                v = make_uint4(vp[0], vp[1], vp[2], vp[3]);
            } else {
                v = reinterpret_cast<const uint4*>(out)[i];
            }
            if (uoff != 0u) {
                v.x -= uoff; v.y -= uoff; v.z -= uoff; v.w -= uoff;
            }
            sel4[i] = v;
        }
    } else {
        for (unsigned i = t; i < count; i += THREADS) {
            Index raw;
            if constexpr (VOLATILE_READ) {
                raw = static_cast<const volatile Index*>(out)[i];
            } else {
                raw = out[i];
            }
            s.selected[i] = unsigned(int64_t(raw) - int64_t(offset));
        }
    }
    __syncthreads();
    topk_select_fp32::sort_indices_bitonic_smem<THREADS>(s.selected, count);
    topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(s.selected, count, out, offset);
    __syncthreads();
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
        unsigned (&hist)[BINS], unsigned bits, bool aggregate, bool det = false) {
    const unsigned bin = coarse(bits, det);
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
__device__ __forceinline__ unsigned recover_bin(unsigned bits, bool det = false) {
    if (det && (bits & 0x7fffffffu) == 0u) bits = 0u;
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
    const bool det = topk_increase(a);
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
            if constexpr (!FP) keys[j] = stream_key_from_bits(vals[j], det);
            if constexpr (PRECOUNT_RANK) precount(keys[j], true);
            gm |= unsigned((FP ? __uint_as_float(vals[j]) >= high : keys[j] >= bounds.y)) << j;
            em |= unsigned((FP ? (__uint_as_float(vals[j]) >= low && __uint_as_float(vals[j]) < high) : (keys[j] >= bounds.x && keys[j] < bounds.y)) && buffered) << j;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, gm, em);
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((gm >> j) & 1) out[pos.x++] = Index(start + j) + offset;
            if ((em >> j) & 1) { s.keys[pos.y] = FP ? stream_key_from_bits(vals[j], det) : keys[j]; s.indices[pos.y++] = start + j; }
        }
    }
    if (base < len) {
        unsigned start = base + t * 4;
        uint4 v = load4(x, start, len);
        unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned gm = 0, em = 0, keys[4];
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if constexpr (!FP) keys[j] = stream_key_from_bits(vals[j], det);
            if constexpr (PRECOUNT_RANK) precount(keys[j], start + j < len);
            gm |= unsigned(start + j < len && (FP ? __uint_as_float(vals[j]) >= high : keys[j] >= bounds.y)) << j;
            em |= unsigned(start + j < len && (FP ? (__uint_as_float(vals[j]) >= low && __uint_as_float(vals[j]) < high) : (keys[j] >= bounds.x && keys[j] < bounds.y)) && buffered) << j;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, gm, em);
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((gm >> j) & 1) out[pos.x++] = Index(start + j) + offset;
            if ((em >> j) & 1) { s.keys[pos.y] = FP ? stream_key_from_bits(vals[j], det) : keys[j]; s.indices[pos.y++] = start + j; }
        }
    }
}

// All direct streaming rows satisfy the aligned index-only contract (fast mode only).
template <uint32_t THREADS, typename Index, bool FP>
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
            if constexpr (!FP) keys[j] = stream_key_from_bits(bits[j], false);
            const bool higher = FP ? __uint_as_float(bits[j]) >= high : keys[j] >= bounds.y;
            const bool in_range = FP ? __uint_as_float(bits[j]) >= low : keys[j] >= bounds.x;
            high_mask |= unsigned(valid && higher) << j;
            boundary_mask |= unsigned(valid && in_range && !higher) << j;
        }
        return uint2{high_mask, boundary_mask};
    };
    const auto collect = [&]<bool FULL>(uint4 values, unsigned first) {
        const uint2 mask = masks.template operator()<FULL>(values, first);
        uint2 pos = reserve_vector(&s.write, &s.count, mask.x, mask.y);
        const unsigned bits[4] = {values.x, values.y, values.z, values.w};
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((mask.x >> j) & 1u) out[pos.x++] = Index(first + j) + offset;
            if ((mask.y >> j) & 1u) {
                s.keys[pos.y] = stream_key_from_bits(bits[j], false);
                s.indices[pos.y++] = first + j;
            }
        }
    };
    constexpr unsigned STRIDE = 4 * THREADS;
    const unsigned full = len / STRIDE * STRIDE;
    const unsigned stripe = 4 * threadIdx.x;
    unsigned base = 0;
    for (; base + STRIDE < full; base += 2 * STRIDE) {
        const unsigned first = base + stripe, second = first + STRIDE;
        const uint4 u = *reinterpret_cast<const uint4*>(scores + first);
        const uint4 v = *reinterpret_cast<const uint4*>(scores + second);
        collect.template operator()<true>(u, first);
        collect.template operator()<true>(v, second);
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

template <uint32_t THREADS, typename Index, bool ALLOW_RB4 = (THREADS == 256u)>
__device__ __forceinline__ bool sort_indices_cub_to_output(
    void* smem_tmp, const uint32_t* src, uint32_t count,
    Index* out, int offset, uint32_t max_bound = 0xffffffffu) {
    if (count == 0u) return true;
    if (count == 1u) {
        if (threadIdx.x == 0u) out[0] = Index(int64_t(src[0]) + int64_t(offset));
        return true;
    }
    if (!smem_tmp || count <= 64u || count > 2048u || max_bound > (1u << 24)) return false;
    if constexpr (THREADS == 256u || THREADS == 512u || THREADS == 1024u) {
        // Non-windowed direct bitmap sort when `smem_tmp` (4132 words = 16,528 B) is disjoint from `src`.
        if (max_bound <= 131104u) {
            const uintptr_t bm_lo = reinterpret_cast<uintptr_t>(smem_tmp);
            const uintptr_t bm_hi = bm_lo + 4132u * sizeof(uint32_t);
            const uintptr_t src_lo = reinterpret_cast<uintptr_t>(src);
            const uintptr_t src_hi = src_lo + uint64_t(count) * sizeof(uint32_t);
            if (src_hi <= bm_lo || bm_hi <= src_lo) {
                auto* bm = reinterpret_cast<uint32_t*>(smem_tmp);
                if (topk_select_fp32::bm_sort_unique_from_array<THREADS, Index, false>(
                        bm, bm + 4100u, src, count, out, offset, max_bound)) {
                    return true;
                }
            }
        }
    }
    if constexpr (THREADS == 256u || THREADS == 512u) {
        constexpr uint32_t RB = ALLOW_RB4 ? 4u : 3u;
        const int end_bit = (max_bound <= 4096u) ? 12 :
                            (max_bound <= 65536u) ? 16 :
                            (max_bound <= 262144u) ? 18 :
                            (max_bound <= 1048576u) ? 20 : 24;
        const uint32_t tid = threadIdx.x;
        const auto run_cap = [&](auto cap_tag) {
            constexpr uint32_t CAP = decltype(cap_tag)::value;
            constexpr uint32_t ITEMS = CAP / THREADS;
            using Sorter = sail::cub::BlockRadixSort<uint32_t, THREADS, ITEMS, sail::cub::NullType, RB>;
            uint32_t vals[ITEMS];
            #pragma unroll
            for (uint32_t j = 0u; j < ITEMS; ++j) {
                const uint32_t idx = tid * ITEMS + j;
                vals[j] = idx < count ? src[idx] : 0xffffffffu;
            }
            // Wait until every thread has copied `src` before `TempStorage` overwrites aliased SMEM.
            __syncthreads();
            auto& temp = *reinterpret_cast<typename Sorter::TempStorage*>(smem_tmp);
            Sorter(temp).Sort(vals, 0, end_bit);
            if constexpr (sizeof(Index) == 4u && ITEMS >= 4u && (ITEMS % 4u) == 0u) {
                if (count == CAP && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
                    const uint32_t uoff = uint32_t(offset);
                    #pragma unroll
                    for (uint32_t g = 0u; g < ITEMS; g += 4u) {
                        uint4 v{vals[g], vals[g + 1u], vals[g + 2u], vals[g + 3u]};
                        if (uoff != 0u) { v.x += uoff; v.y += uoff; v.z += uoff; v.w += uoff; }
                        *reinterpret_cast<uint4*>(out + tid * ITEMS + g) = v;
                    }
                    return;
                }
            }
            #pragma unroll
            for (uint32_t j = 0u; j < ITEMS; ++j) {
                const uint32_t idx = tid * ITEMS + j;
                if (idx < count) out[idx] = Index(int64_t(vals[j]) + int64_t(offset));
            }
        };
        if (count <= 512u) run_cap(std::integral_constant<uint32_t, 512u>{});
        else if (count <= 1024u) run_cap(std::integral_constant<uint32_t, 1024u>{});
        else run_cap(std::integral_constant<uint32_t, 2048u>{});
        return true;
    }
    return false;
}

template <uint32_t THREADS, typename Index, unsigned LIMIT, bool STAGED = false, bool INDEX_ONLY = false,
         bool VOLATILE_READ = false, bool ALIASED_SHARED_COLUMNS = false,
         bool ALLOW_ORDER = true, bool DET_MODE = true, bool USE_R10_8_6 = false>
__device__ bool sample_select_direct(TopkSelectArgs a, Shared<THREADS>& s, unsigned count,
                          const uint2* pairs, unsigned row = blockIdx.x,
                          unsigned* radix_buf1 = nullptr) {
    constexpr unsigned WARPS = THREADS / 32;
    unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
    constexpr bool det = DET_MODE;
    const bool sort_out = det && ALLOW_ORDER;
    auto out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    unsigned keys[LIMIT / THREADS], indices[LIMIT / THREADS];
    unsigned lo=0xffffffffu, hi=0;
#pragma unroll
    for (unsigned j=0;j<LIMIT/THREADS;++j) {
        const unsigned p = t + j * THREADS;
        uint2 entry{0,0};
        if (p<count) {
            if constexpr (INDEX_ONLY) {
                const unsigned idx = reinterpret_cast<const volatile unsigned*>(pairs)[p];
                const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                entry = uint2{stream_key_from_bits(x[idx], det), idx};
            } else if constexpr (STAGED) {
                entry=uint2{s.keys[p],s.indices[p]};
            } else if constexpr (VOLATILE_READ) {
                const volatile unsigned* vp = reinterpret_cast<const volatile unsigned*>(pairs);
                unsigned k0 = vp[2u * p];
                if constexpr (DET_MODE) {
                    if (k0 == 0x7fffffffu) k0 = 0x80000000u;
                }
                entry = uint2{k0, vp[2u * p + 1u]};
            } else {
                entry=pairs[p];
            }
        }
        keys[j] = entry.x;
        indices[j] = entry.y;
        if(p<count){lo=min(lo,entry.x);hi=max(hi,entry.x);}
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
            unsigned key=keys[j];bool valid=(t+j*THREADS)<count && (key&mask)==prefix;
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
        accept_bucket=remain==s.equal;
        if constexpr (DET_MODE) {
            if (t == 0u) s.minimum[0] = 0u;
        }
        __syncthreads();
        if (shift==0) break;
        shift=max(0,shift-8);
    }
    using MaskT = typename std::conditional<(LIMIT / THREADS <= 32u), unsigned, uint64_t>::type;
    MaskT greater = 0, equal = 0;
    if (det && !accept_bucket && remain > 0u) {
        // Resolve excess ties at `prefix` by smallest column index.
        // Fast 2-barrier small-tie path (eq <= 64, covers >99% of real Kimi rows vs 12 barriers).
        unsigned max_tie_col = 0u;
        if (first_shift >= 0 && s.equal <= 64u) {
            const unsigned eq_total = s.equal;
        #pragma unroll
            for (unsigned j = 0u; j < LIMIT / THREADS; ++j) {
                const unsigned p = t + j * THREADS;
                if (p < count && keys[j] == prefix) {
                    const unsigned slot = atomicAdd(&s.minimum[0], 1u);
                    s.hist[slot] = indices[j];
                }
            }
            __syncthreads();
            if (t < eq_total) {
                const unsigned my_col = s.hist[t];
                unsigned rk = 0u;
            #pragma unroll 1
                for (unsigned k = 0u; k < eq_total; ++k) {
                    rk += unsigned(s.hist[k] < my_col);
                }
                if (rk == remain - 1u) s.minimum[0] = my_col;
            }
            __syncthreads();
            max_tie_col = s.minimum[0];
        } else {
            // Skip leading 0xff bytes when max column index <= 65536 (or <= 256).
            const unsigned max_col_bound = a.vocab_size;
            const int first_tie_shift = (max_col_bound > 65536u) ? 16 : ((max_col_bound > 256u) ? 8 : 0);
            unsigned inv_idx_prefix = (first_tie_shift < 16 ? 0xff0000u : 0u) | (first_tie_shift < 8 ? 0x00ff00u : 0u);
            unsigned inv_idx_mask = inv_idx_prefix, tie_rem = remain;
            for (int shift = first_tie_shift; shift >= 0; shift -= 8) {
                for (unsigned b = t; b < 256; b += THREADS) s.hist[b] = 0;
                __syncthreads();
            #pragma unroll
                for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
                    const unsigned p = t + j * THREADS;
                    const unsigned inv_col = (~indices[j]) & 0xffffffu;
                    if (p < count && keys[j] == prefix && (inv_col & inv_idx_mask) == inv_idx_prefix) {
                        atomicAdd(&s.hist[(inv_col >> shift) & 255u], 1u);
                    }
                }
                __syncthreads();
                select_hist<THREADS, 256>(s, tie_rem);
                tie_rem -= s.above;
                inv_idx_prefix |= s.threshold << shift;
                inv_idx_mask |= 255u << shift;
                __syncthreads();
                if (tie_rem == s.equal) break;
            }
            max_tie_col = (~inv_idx_prefix) & 0xffffffu;
        }
    #pragma unroll
        for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
            const unsigned p = t + j * THREADS;
            const bool keep = (p < count) && (keys[j] > prefix || (keys[j] == prefix && indices[j] <= max_tie_col));
            greater |= MaskT(keep) << j;
        }
    } else {
    #pragma unroll
        for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
            const bool valid = (t + j * THREADS) < count;
            greater |= MaskT(valid && (keys[j] > prefix || (accept_bucket && keys[j] == prefix))) << j;
            equal |= MaskT(valid && !accept_bucket && keys[j] == prefix) << j;
        }
    }
    if constexpr (USE_R10_8_6 && ALLOW_ORDER && (THREADS == 512u || THREADS == 1024u)) {
        if (sort_out && det && radix_buf1 && a.topk <= 2048u && a.vocab_size <= (1u << 24)) {
            // In deterministic select, `equal` is always 0 and `greater` holds the exact `a.topk` winners.
            // Fuse directly into Pass 0 of r10_8_6, reusing dead `keys[]` registers for Pass-0 slots
            // (skips gt/eq block prefix sum, intermediate buf0 pack+reload, and 3 CTA barriers).
            // Always sync unconditionally before reusing `radix_buf1` as R10_8_6 scratch:
            // conditional `if (first_shift < 0) __syncthreads()` triggers an HGGC PPU1.5
            // scalar-register clobber on `sreg5` across the tie-break diamond, desyncing warps.
            __syncthreads();
            auto& sc = *reinterpret_cast<topk_select_fp32::R10_8_6_Scratch<THREADS>*>(radix_buf1);
            for (uint32_t i = t; i < 1024u; i += THREADS) sc.h0[i] = 0u;
            __syncthreads();
            #pragma unroll
            for (unsigned j = 0u; j < LIMIT / THREADS; ++j) {
                if ((greater >> j) & 1u) keys[j] = atomicAdd(&sc.h0[indices[j] & 1023u], 1u);
            }
            __syncthreads();
            topk_select_fp32::r10_prefix_1024<THREADS>(sc.h0, sc.wsum);
            #pragma unroll
            for (unsigned j = 0u; j < LIMIT / THREADS; ++j) {
                if ((greater >> j) & 1u) sc.buf0[sc.h0[indices[j] & 1023u] + keys[j]] = indices[j];
            }
            static_assert(sizeof(sc.wh) % sizeof(uint32_t) == 0u);
            constexpr uint32_t WH_U32 = uint32_t(sizeof(sc.wh)) >> 2;
            for (uint32_t i = t; i < WH_U32; i += THREADS) reinterpret_cast<uint32_t*>(sc.wh)[i] = 0u;
            __syncthreads();
            return true;
        }
    }
    const unsigned gt_cnt = sizeof(MaskT) == 4 ? unsigned(__popc(unsigned(greater))) : unsigned(__popcll(uint64_t(greater)));
    const unsigned eq_cnt = sizeof(MaskT) == 4 ? unsigned(__popc(unsigned(equal))) : unsigned(__popcll(uint64_t(equal)));
    unsigned packed = (gt_cnt << 16) + eq_cnt, scan = packed;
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
    unsigned quota = need > eq_before ? min(need - eq_before, eq_cnt) : 0;
    unsigned pos = (preceding >> 16) + min(need, eq_before);
    if constexpr (ALLOW_ORDER && !(USE_R10_8_6 && (THREADS == 512u || THREADS == 1024u))) {
        if (sort_out && a.topk <= 2u * CAP) {
            if (radix_buf1 && a.vocab_size <= 131104u) {
                __syncthreads();
                if (topk_select_fp32::bm_sort_unique_direct<THREADS, Index, false>(
                        radix_buf1, radix_buf1 + 4100u, out, offset, a.vocab_size,
                        [&](uint32_t* bm) {
                            uint32_t eq_q = quota;
                            uint32_t p = pos;
                            #pragma unroll
                            for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
                                bool keep = (greater >> j) & 1;
                                if (((equal >> j) & 1) && eq_q) { keep = true; --eq_q; }
                                if (keep && p < a.topk) {
                                    const unsigned col = indices[j];
                                    atomicOr(&bm[col >> 5], 1u << (col & 31u));
                                    ++p;
                                }
                            }
                        })) {
                    return false;
                }
            }
        #pragma unroll
            for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
                bool keep = (greater >> j) & 1;
                if (((equal >> j) & 1) && quota) { keep = true; --quota; }
                if (keep && pos < a.topk) s.selected[pos++] = indices[j];
            }
            __syncthreads();
            if (radix_buf1 && sort_indices_cub_to_output<THREADS, Index, false>(
                    radix_buf1, s.selected, a.topk, out, offset, a.vocab_size)) {
                return false;
            }
            const unsigned* sorted = topk_select_fp32::sort_indices_fast_smem<THREADS, (THREADS != 512u || INDEX_ONLY)>(
                s.selected, radix_buf1, s.hist.data, a.topk, a.vocab_size);
            topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(sorted, a.topk, out, offset);
            return false;
        }
    }
#pragma unroll
    for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
        bool keep = (greater >> j) & 1;
        if (((equal >> j) & 1) && quota) { keep = true; --quota; }
        if (keep && pos < a.topk) out[pos++] = Index(indices[j]) + offset;
    }
    if constexpr (ALLOW_ORDER && !(USE_R10_8_6 && (THREADS == 512u || THREADS == 1024u))) {
        if (sort_out) sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s);
    }
    return false;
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

template <uint32_t THREADS, typename Index, bool DET_MODE = true, bool SORT_IN_PLACE = DET_MODE>
__device__ void finish_overflow_12bit(TopkSelectArgs a, Shared<THREADS>& s, StreamingHistogram<THREADS>& h,
                                      uint2* cold_pairs, unsigned& sm_write, unsigned& sm_count,
                                      unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                      const unsigned* scores, Index* out, unsigned len, int offset,
                                      uint2 bounds, unsigned population, unsigned remaining, unsigned row,
                                      unsigned initial_write = 0u, unsigned initial_prev_hi = 0xffffffffu) {
    constexpr unsigned WARPS = THREADS / 32, CAP_COLD = 2048u, S_ITERS = 1024u / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    constexpr bool det = DET_MODE;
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
            const unsigned k = stream_key_from_bits(scores[unsigned((uint64_t(idx) * len) >> 10)], det);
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
                    keys[j] = valid ? stream_key_from_bits(vals[j], det) : 0u;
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
                        sample_select_direct<THREADS, Index, 1024u, false, false, false, true, false, DET_MODE>(selection, s, staged, cold_pairs, row);
                    else
                        sample_select_direct<THREADS, Index, CAP_COLD, false, false, false, true, false, DET_MODE>(selection, s, staged, cold_pairs, row);
                }
                if constexpr (SORT_IN_PLACE) {
                    sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s, h.hist + 2304u, len);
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
        unsigned det_eq_collected = 0u;
        unsigned bin_min = 0xffffffffu, bin_max = 0u, max_col = 0xffffffffu, run_bin = 0xffffffffu, run_cnt = 0u;
        const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
        for (unsigned base = 0; base < len; base += THREADS * 4u) {
            if (!det && emit_ties && !whole && (higher == 0u || bounds.y >= previous_hi)) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&sm_count, 0u) : 0u, 0);
                if (cur >= remaining) break;
            }
            if (det && emit_ties && !whole && (higher == 0u || bounds.y >= previous_hi) && det_eq_collected >= remaining) {
                break;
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
                keys[j] = valid ? stream_key_from_bits(vals[j], det) : 0u;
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
                } else if (det) {
                    if (det_eq_collected < remaining) {
                        if (__syncthreads_or(em != 0u)) {
                            const auto p = topk_select_common::block_prefix(sm_min, unsigned(__popc(em)));
                            unsigned slot = det_eq_collected + p.exclusive;
                        #pragma unroll
                            for (unsigned j = 0; j < 4u; ++j) {
                                if ((em >> j) & 1u) {
                                    if (slot < remaining) out[higher + slot] = Index(start + j) + offset;
                                    ++slot;
                                }
                            }
                            det_eq_collected += p.total;
                        }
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
            unsigned wcol;
            if (det) {
                wcol = __reduce_min_sync(0xffffffffu, (max_col != 0xffffffffu && bin_max == wmax) ? max_col : 0xffffffffu);
            } else {
                const unsigned win_mask = __ballot_sync(0xffffffffu, max_col != 0xffffffffu && bin_max == wmax);
                wcol = win_mask ? __shfl_sync(0xffffffffu, max_col, unsigned(__ffs(win_mask) - 1)) : 0xffffffffu;
            }
            if (lane == 0) { sm_max[warp] = wmax; sm_min[warp] = wcol; }
            __syncthreads();
            if (warp == 0) {
                const unsigned col = lane < WARPS ? sm_min[lane] : 0xffffffffu;
                const bool ok = col != 0xffffffffu;
                const unsigned gmax = __reduce_max_sync(0xffffffffu, ok ? sm_max[lane] : 0u);
                unsigned gcol;
                if (det) {
                    gcol = __reduce_min_sync(0xffffffffu, (ok && sm_max[lane] == gmax) ? col : 0xffffffffu);
                } else {
                    const unsigned gmask = __ballot_sync(0xffffffffu, ok && sm_max[lane] == gmax);
                    gcol = gmask ? __shfl_sync(0xffffffffu, col, unsigned(__ffs(gmask) - 1)) : 0u;
                }
                if (lane == 0 && higher < a.topk) out[higher] = Index(gcol) + offset;
            }
            if constexpr (SORT_IN_PLACE) {
                sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s, h.hist + 2304u, len);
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
        if (emit_ties) {
            if constexpr (SORT_IN_PLACE) {
                sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s, h.hist + 2304u, len);
            }
            return;
        }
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
        sample_select_direct<THREADS, Index, CAP_COLD, false, false, false, true, false, DET_MODE>(selection, s, population, cold_pairs, row);
    }
    if constexpr (SORT_IN_PLACE) {
        sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s, h.hist + 2304u, len);
    }
}

template <uint32_t THREADS, typename Index, bool DECODE = true>
__device__ __forceinline__ void emit_short_row_cta(
    const TopkSelectArgs& a, const unsigned* scores, Index* out, unsigned len, int offset) {
    if constexpr (DECODE) {
        if (__builtin_expect(topk_decode_skip_short_nan(a), 0)) {
            write_short_indices<Index, THREADS>(out, a.topk, len, offset, a.idx_oob_fill_value);
            return;
        }
    }
    bool invalid = false;
    for (unsigned col = threadIdx.x; col < len; col += THREADS) invalid |= is_nan_bits(scores[col]);
    if (__syncthreads_or(invalid)) topk_select_fp32::write_nan_sentinel_cta<Index, DECODE>(a, out);
    else write_short_indices<Index, THREADS>(out, a.topk, len, offset, a.idx_oob_fill_value);
}

template <uint32_t THREADS>
__device__ __forceinline__ bool build_coarse_hist_4096(
    const unsigned* scores, unsigned len, StreamingHistogram<THREADS>& coarse_hist) {
    const unsigned t = threadIdx.x;
    for (unsigned b = t; b < 4096u; b += THREADS) coarse_hist.hist[b] = 0u;
    __syncthreads();
    unsigned magnitude = 0u;
    const auto count = [&](unsigned bits) {
        magnitude = max(magnitude, bits & 0x7fffffffu);
        atomicAdd(&coarse_hist.hist[recover_bin(bits, false)], 1u);
    };
    const auto count_vector = [&](uint4 words) {
        count(words.x); count(words.y); count(words.z); count(words.w);
    };
    // Issue the next aligned vector load before updating this tile's counters.
    constexpr unsigned STRIPE = 4u * THREADS;
    unsigned col = 4u * t;
    for (; col + STRIPE + 3u < len; col += 2u * STRIPE) {
        const uint4 u = *reinterpret_cast<const uint4*>(scores + col);
        const uint4 v = *reinterpret_cast<const uint4*>(scores + col + STRIPE);
        count_vector(u); count_vector(v);
    }
    if (col + 3u < len) count_vector(*reinterpret_cast<const uint4*>(scores + col));
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    return __syncthreads_or(magnitude > 0x7f800000u);
}

template <uint32_t THREADS, typename Index, bool DET_MODE>
__device__ __forceinline__ void stream_bm_collect_and_emit(
    Shared<THREADS>& s, unsigned* bm, const unsigned* scores, Index* out,
    unsigned len, int offset, uint2 bounds, unsigned population, unsigned remaining,
    bool compare_float);

// Increase uses streaming_exact_increase. Fast (including fast MTP decode) keeps
// the histogram and bitmap on the same ordered signed-zero keys.
template <uint32_t THREADS, typename Index, bool DECODE = true>
__device__ void streaming_exact_fast(TopkSelectArgs a, Shared<THREADS>& s,
                                     StreamingHistogram<THREADS>& coarse_hist, unsigned row,
                                     unsigned* bm_opt, unsigned pre_len = UINT32_MAX) {
    const unsigned t = threadIdx.x;
    const unsigned len = pre_len != UINT32_MAX ? pre_len : topk_select_fp32::resolve_row_length<DECODE>(a, row);
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (pre_len == UINT32_MAX && len <= a.topk) {
        emit_short_row_cta<THREADS, Index, DECODE>(a, scores, out, len, offset);
        return;
    }
    if (build_coarse_hist_4096<THREADS>(scores, len, coarse_hist)) {
        topk_select_fp32::write_nan_sentinel_cta<Index, DECODE>(a, out);
        return;
    }
    select_hist<THREADS, 4096>(coarse_hist, a.topk);
    const unsigned bin = coarse_hist.threshold;
    const uint2 bounds = recover_bounds(bin);
    unsigned population = coarse_hist.equal, remaining = a.topk - coarse_hist.above;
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
                    const unsigned key = valid ? stream_key_from_bits(vals[j], false) : 0u;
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
        if (t == 0) kerutils::trap();
        return;
    }
    // The zero, zero-adjacent, and saturated bins need integer endpoints.
    const bool compare_float = (bin > 0u && bin < 2046u) || (bin > 2049u && bin < 4095u);
    if constexpr (DeviceArchTraits::kArchCode == 150) {
        if (bm_opt && len <= 65536u && a.topk <= 2u * CAP) {
            stream_bm_collect_and_emit<THREADS, Index, false>(
                s, bm_opt, scores, out, len, offset, bounds, population, remaining, compare_float);
            return;
        }
    }
    if (compare_float)
        collect_paired_direct<THREADS, Index, true>(s, scores, out, len, bounds, offset);
    else
        collect_paired_direct<THREADS, Index, false>(s, scores, out, len, bounds, offset);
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
        sample_select_direct<THREADS, Index, CAP, true, false, false, false, false, false>(selection, s, population, nullptr, row);
    }
}

template <uint32_t THREADS, bool FP>
__device__ __forceinline__ void collect_paired_smem(Shared<THREADS>& s, unsigned* gt_buf,
                                                    const unsigned* scores, unsigned len,
                                                    uint2 bounds) {
    const float low = __uint_as_float(bounds.x & 0x80000000u ? bounds.x ^ 0x80000000u : ~bounds.x);
    const float high = __uint_as_float(bounds.y & 0x80000000u ? bounds.y ^ 0x80000000u : ~bounds.y);
    auto masks = [&]<bool FULL>(uint4 values, unsigned first) {
        const unsigned bits[4] = {values.x, values.y, values.z, values.w};
        unsigned high_mask = 0u, boundary_mask = 0u, keys[4];
    #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const bool valid = FULL || first + j < len;
            if constexpr (!FP) keys[j] = canonical_key_from_bits(bits[j]);
            const bool higher = FP ? __uint_as_float(bits[j]) >= high : keys[j] >= bounds.y;
            const bool in_range = FP ? __uint_as_float(bits[j]) >= low : keys[j] >= bounds.x;
            high_mask |= unsigned(valid && higher) << j;
            boundary_mask |= unsigned(valid && in_range && !higher) << j;
        }
        return uint2{high_mask, boundary_mask};
    };
    const auto append = [&](uint4 values, unsigned first, uint2 mask, uint2& pos) {
        const unsigned bits[4] = {values.x, values.y, values.z, values.w};
        const unsigned high_mask = mask.x, boundary_mask = mask.y;
    #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            if ((high_mask >> j) & 1u) gt_buf[pos.x++] = first + j;
            if ((boundary_mask >> j) & 1u) {
                s.keys[pos.y] = canonical_key_from_bits(bits[j]);
                s.indices[pos.y++] = first + j;
            }
        }
    };
    const auto collect = [&]<bool FULL>(uint4 values, unsigned first) {
        const uint2 mask = masks.template operator()<FULL>(values, first);
        uint2 pos = reserve_vector(&s.write, &s.count, mask.x, mask.y);
        append(values, first, mask, pos);
    };
    constexpr unsigned STRIDE = 4u * THREADS;
    const unsigned full = (len / STRIDE) * STRIDE;
    const unsigned stripe = 4u * threadIdx.x;
    unsigned base = 0u;
    for (; base + STRIDE < full; base += 2u * STRIDE) {
        const unsigned first = base + stripe, second = first + STRIDE;
        uint4 u{}, v{};
        load_global_pair(scores + first, scores + second, u, v);
        collect.template operator()<true>(u, first);
        collect.template operator()<true>(v, second);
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

template <uint32_t THREADS, bool FP, bool DET_MODE = true>
__device__ __forceinline__ void collect_paired_bm(Shared<THREADS>& s, unsigned* bm,
                                                  const unsigned* scores, unsigned len,
                                                  uint2 bounds) {
    const float low = __uint_as_float(bounds.x & 0x80000000u ? bounds.x ^ 0x80000000u : ~bounds.x);
    const float high = __uint_as_float(bounds.y & 0x80000000u ? bounds.y ^ 0x80000000u : ~bounds.y);
    const auto collect = [&]<bool FULL>(uint4 values, unsigned first) {
        const unsigned bits[4] = {values.x, values.y, values.z, values.w};
        unsigned high_mask = 0u, boundary_mask = 0u;
    #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const bool valid = FULL || first + j < len;
            const unsigned key = FP ? 0u : stream_key_from_bits(bits[j], DET_MODE);
            const bool higher = FP ? __uint_as_float(bits[j]) >= high : key >= bounds.y;
            const bool in_range = FP ? __uint_as_float(bits[j]) >= low : key >= bounds.x;
            high_mask |= unsigned(valid && higher) << j;
            boundary_mask |= unsigned(valid && in_range && !higher) << j;
        }
        if (high_mask) atomicOr(&bm[first >> 5], high_mask << (first & 31u));
        if (__any_sync(0xffffffffu, boundary_mask)) {
            const uint4 pos = reserve_sample(&s.count, boundary_mask);
            const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
        #pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) {
                if ((boundary_mask >> j) & 1u) {
                    s.keys[slots[j]] = stream_key_from_bits(bits[j], DET_MODE);
                    s.indices[slots[j]] = first + j;
                }
            }
        }
    };
    constexpr unsigned STRIDE = 4u * THREADS;
    const unsigned full = (len / STRIDE) * STRIDE;
    const unsigned stripe = 4u * threadIdx.x;
    unsigned base = 0u;
    for (; base + STRIDE < full; base += 2u * STRIDE) {
        const unsigned first = base + stripe, second = first + STRIDE;
        uint4 u{}, v{};
        load_global_pair(scores + first, scores + second, u, v);
        collect.template operator()<true>(u, first);
        collect.template operator()<true>(v, second);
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

template <uint32_t THREADS, bool DET_MODE = true>
__device__ __forceinline__ void select_eq_to_bm(Shared<THREADS>& s, unsigned* bm,
                                              unsigned population, unsigned remaining,
                                              unsigned max_col_bound) {
    if (remaining == 0u || population == 0u) return;
    constexpr unsigned WARPS = THREADS / 32u;
    constexpr unsigned ITEMS = CAP / THREADS;
    static_assert(ITEMS >= 1u && ITEMS <= 4u);
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    if (remaining >= population) {
        for (unsigned i = t; i < population; i += THREADS) {
            const unsigned col = s.indices[i];
            atomicOr(&bm[col >> 5], 1u << (col & 31u));
        }
        return;
    }
    unsigned keys[ITEMS], idxs[ITEMS];
    unsigned lo = 0xffffffffu, hi = 0u;
#pragma unroll
    for (unsigned j = 0u; j < ITEMS; ++j) {
        const unsigned p = t + j * THREADS;
        if (p < population) {
            keys[j] = s.keys[p];
            idxs[j] = s.indices[p];
            lo = min(lo, keys[j]);
            hi = max(hi, keys[j]);
        } else {
            keys[j] = 0u;
            idxs[j] = 0u;
        }
    }
    lo = __reduce_min_sync(0xffffffffu, lo);
    hi = __reduce_max_sync(0xffffffffu, hi);
    if (lane == 0u) { s.minimum[warp] = lo; s.warps[warp] = hi; }
    __syncthreads();
    lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? s.minimum[lane] : 0xffffffffu);
    hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? s.warps[lane] : 0u);
    const unsigned diff = lo ^ hi;
    const int first_shift = diff ? ((31 - __clz(diff)) & ~7) : -8;
    unsigned mask = first_shift == 24 ? 0u : (first_shift < 0 ? 0xffffffffu : (0xffffffffu << (first_shift + 8)));
    unsigned prefix = lo & mask, remain = remaining;
    bool accept_bucket = false;
    for (int shift = first_shift; shift >= 0 && !accept_bucket;) {
        for (unsigned b = t; b < 256u; b += THREADS) s.hist[b] = 0u;
        __syncthreads();
    #pragma unroll
        for (unsigned j = 0u; j < ITEMS; ++j) {
            const unsigned p = t + j * THREADS;
            const bool valid = p < population && (keys[j] & mask) == prefix;
            const unsigned bin = (keys[j] >> shift) & 255u;
            if (valid) atomicAdd(&s.hist[bin], 1u);
        }
        __syncthreads();
        select_hist<THREADS, 256>(s, remain);
        remain -= s.above;
        prefix |= s.threshold << shift;
        mask |= 255u << shift;
        accept_bucket = (remain == s.equal);
        __syncthreads();
        if (shift == 0) break;
        shift = max(0, shift - 8);
    }
    if (accept_bucket || remain == 0u) {
    #pragma unroll
        for (unsigned j = 0u; j < ITEMS; ++j) {
            const unsigned p = t + j * THREADS;
            if (p < population && (keys[j] > prefix || (accept_bucket && keys[j] == prefix))) {
                const unsigned col = idxs[j];
                atomicOr(&bm[col >> 5], 1u << (col & 31u));
            }
        }
        return;
    }
    if constexpr (!DET_MODE) {
        if (t == 0u) s.write = 0u;
        __syncthreads();
    #pragma unroll
        for (unsigned j = 0u; j < ITEMS; ++j) {
            const unsigned p = t + j * THREADS;
            const bool is_gt = p < population && keys[j] > prefix;
            const bool is_eq = p < population && keys[j] == prefix;
            if (is_gt) {
                const unsigned col = idxs[j];
                atomicOr(&bm[col >> 5], 1u << (col & 31u));
            }
            if (is_eq) {
                const unsigned slot = atomicAdd(&s.write, 1u);
                if (slot < remain) {
                    const unsigned col = idxs[j];
                    atomicOr(&bm[col >> 5], 1u << (col & 31u));
                }
            }
        }
        return;
    }
    const int first_tie_shift = (max_col_bound > 65536u) ? 16 : ((max_col_bound > 256u) ? 8 : 0);
    unsigned inv_idx_prefix = (first_tie_shift < 16 ? 0xff0000u : 0u) | (first_tie_shift < 8 ? 0x00ff00u : 0u);
    unsigned inv_idx_mask = inv_idx_prefix, tie_rem = remain;
    for (int shift = first_tie_shift; shift >= 0; shift -= 8) {
        for (unsigned b = t; b < 256u; b += THREADS) s.hist[b] = 0u;
        __syncthreads();
    #pragma unroll
        for (unsigned j = 0u; j < ITEMS; ++j) {
            const unsigned p = t + j * THREADS;
            const unsigned inv_col = (~idxs[j]) & 0xffffffu;
            if (p < population && keys[j] == prefix && (inv_col & inv_idx_mask) == inv_idx_prefix) {
                atomicAdd(&s.hist[(inv_col >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        select_hist<THREADS, 256>(s, tie_rem);
        tie_rem -= s.above;
        inv_idx_prefix |= s.threshold << shift;
        inv_idx_mask |= 255u << shift;
        __syncthreads();
        if (tie_rem == s.equal) break;
    }
    const unsigned max_tie_col = (~inv_idx_prefix) & 0xffffffu;
#pragma unroll
    for (unsigned j = 0u; j < ITEMS; ++j) {
        const unsigned p = t + j * THREADS;
        if (p < population && (keys[j] > prefix || (keys[j] == prefix && idxs[j] <= max_tie_col))) {
            const unsigned col = idxs[j];
            atomicOr(&bm[col >> 5], 1u << (col & 31u));
        }
    }
}

template <uint32_t THREADS, typename Index, bool DET_MODE>
__device__ __forceinline__ void stream_bm_collect_and_emit(
    Shared<THREADS>& s, unsigned* bm, const unsigned* scores, Index* out,
    unsigned len, int offset, uint2 bounds, unsigned population, unsigned remaining,
    bool compare_float) {
    constexpr unsigned W0 = THREADS <= 512u ? 512u : 1024u;
    constexpr unsigned W2 = THREADS <= 512u ? 1536u : 2048u;
    if (len <= W0 * 32u) topk_select_fp32::bm_zero_words<THREADS, W0, false>(bm);
    else if (len <= 32768u) topk_select_fp32::bm_zero_words<THREADS, 1024u, false>(bm);
    else if (len <= W2 * 32u) topk_select_fp32::bm_zero_words<THREADS, W2, false>(bm);
    else topk_select_fp32::bm_zero_words<THREADS, 2048u, false>(bm);
    __syncthreads();
    if (compare_float) collect_paired_bm<THREADS, true, DET_MODE>(s, bm, scores, len, bounds);
    else collect_paired_bm<THREADS, false, DET_MODE>(s, bm, scores, len, bounds);
    __syncthreads();
    select_eq_to_bm<THREADS, DET_MODE>(s, bm, population, remaining, len);
    __syncthreads();
    if (len <= W0 * 32u) topk_select_fp32::bm_emit_sorted_unique<THREADS, Index, W0, false>(bm, s.warps, out, offset);
    else if (len <= 32768u) topk_select_fp32::bm_emit_sorted_unique<THREADS, Index, 1024u, false>(bm, s.warps, out, offset);
    else if (len <= W2 * 32u) topk_select_fp32::bm_emit_sorted_unique<THREADS, Index, W2, false>(bm, s.warps, out, offset);
    else topk_select_fp32::bm_emit_sorted_unique<THREADS, Index, 2048u, false>(bm, s.warps, out, offset);
}

template <uint32_t THREADS, typename Index>
__device__ void streaming_exact_increase(TopkSelectArgs a, IncreaseState<THREADS>& inc,
                                         StreamingHistogram<THREADS>& coarse_hist,
                                         unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32u;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const unsigned len = topk_select_fp32::resolve_row_length(a, row);
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (len <= a.topk) {
        emit_short_row_cta<THREADS, Index>(a, scores, out, len, offset);
        return;
    }
    if (build_coarse_hist_4096<THREADS>(scores, len, coarse_hist)) {
        topk_select_fp32::write_nan_sentinel_cta<Index>(a, out);
        return;
    }
    if (t == 0u && coarse_hist.hist[2047u] != 0u) {
        coarse_hist.hist[2048u] += coarse_hist.hist[2047u];
        coarse_hist.hist[2047u] = 0u;
    }
    __syncthreads();

    select_hist<THREADS, 4096>(coarse_hist, a.topk);
    const unsigned bin = coarse_hist.threshold;
    const uint2 bounds = recover_bounds(bin);
    const unsigned higher = coarse_hist.above;
    const unsigned population = coarse_hist.equal;
    const unsigned remaining = a.topk - higher;
    __syncthreads();

    Shared<THREADS>& s = inc.s;
    const bool compare_float = (bin > 0u && bin < 2046u) || (bin > 2049u && bin < 4095u);
    if (population <= CAP && len <= 65536u && a.topk <= 2u * CAP) {
        // Direct SMEM bitmap inside inc.gt_buf[2048] (65536 bits, 0 extra SMEM):
        // uses a single load_global_pair scan with 0 per-tile barriers and 0 Merge/CUB sort.
        if (!t) s.count = 0u;
        stream_bm_collect_and_emit<THREADS, Index, true>(
            s, inc.gt_buf, scores, out, len, offset, bounds, population, remaining, compare_float);
        return;
    }
    constexpr unsigned STRIPE = 4u * THREADS;
    if (population > CAP) {
        if (bounds.y - bounds.x <= 1u || remaining == population) {
            if (len <= (THREADS >= 512u ? 65536u : 32768u) || higher == 0u) {
                // Single-pass ordered direct emit via telescoping (gt, eq) prefix (0 sort, early exit).
                const unsigned aligned_full = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u
                    ? (len / STRIPE) * STRIPE : 0u;
                unsigned rem_eq = remaining, out_pos = 0u, pbuf = 0u;
                for (unsigned base = 0u; base < len && out_pos < a.topk; base += STRIPE) {
                    const unsigned start = base + 4u * t;
                    const uint4 v = base < aligned_full
                        ? *reinterpret_cast<const uint4*>(scores + start)
                        : load4(scores, start, len);
                    const unsigned vals[4] = {v.x, v.y, v.z, v.w};
                    unsigned gm = 0u, em = 0u;
                    #pragma unroll
                    for (unsigned j = 0u; j < 4u; ++j) {
                        const bool valid = start + j < len;
                        const unsigned key = valid ? canonical_key_from_bits(vals[j]) : 0u;
                        gm |= unsigned(valid && key >= bounds.y) << j;
                        em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
                    }
                    const unsigned pcnt = (unsigned(__popc(gm)) << 16) | unsigned(__popc(em));
                    const unsigned icnt = warp_level_inclusive_prefix_sum(pcnt);
                    unsigned* box = s.hist.data + pbuf * WARPS;
                    if (lane == 31u) box[warp] = icnt;
                    __syncthreads();
                    const unsigned wv = lane < WARPS ? box[lane] : 0u;
                    const unsigned pre = (icnt - pcnt) + __reduce_add_sync(0xffffffffu, lane < warp ? wv : 0u);
                    const unsigned rtot = __reduce_add_sync(0xffffffffu, wv);
                    pbuf ^= 1u;

                    const unsigned b_gt = pre >> 16, b_eq = pre & 0xffffu;
                    const unsigned t_gt = rtot >> 16, t_eq = min(rtot & 0xffffu, rem_eq);
                    unsigned my_eq = b_eq < rem_eq ? min(unsigned(__popc(em)), rem_eq - b_eq) : 0u;
                    unsigned pos = out_pos + b_gt + min(b_eq, rem_eq);
                    #pragma unroll
                    for (unsigned j = 0u; j < 4u; ++j) {
                        if ((gm >> j) & 1u) {
                            out[pos++] = Index(start + j) + offset;
                        } else if (((em >> j) & 1u) && my_eq) {
                            --my_eq;
                            out[pos++] = Index(start + j) + offset;
                        }
                    }
                    rem_eq -= t_eq;
                    out_pos += t_gt + t_eq;
                }
                return;
            }
            if (!t) s.write = s.count = 0u;
            __syncthreads();
            const unsigned full = (len / STRIPE) * STRIPE;
            const bool whole = (remaining == population);
            unsigned det_eq_collected = 0u;
            for (unsigned base = 0u; base < len; base += STRIPE) {
                const unsigned start = base + 4u * t;
                const bool full_vec = base < full;
                const uint4 v = full_vec ? *reinterpret_cast<const uint4*>(scores + start) : load4(scores, start, len);
                const unsigned vals[4] = {v.x, v.y, v.z, v.w};
                unsigned gm = 0u, em = 0u;
                #pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    const bool valid = full_vec || (start + j < len);
                    const unsigned key = valid ? canonical_key_from_bits(vals[j]) : 0u;
                    gm |= unsigned(valid && key >= bounds.y) << j;
                    em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
                }
                if (__any_sync(0xffffffffu, gm)) {
                    const uint4 pos = reserve_sample(&s.write, gm);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                    #pragma unroll
                    for (unsigned j = 0u; j < 4u; ++j)
                        if (((gm >> j) & 1u) && slots[j] < a.topk) inc.gt_buf[slots[j]] = start + j;
                }
                if (!whole) {
                    if (det_eq_collected < remaining) {
                        const auto p = topk_select_common::block_prefix(s.warps, unsigned(__popc(em)));
                        unsigned slot = det_eq_collected + p.exclusive;
                        #pragma unroll
                        for (unsigned j = 0u; j < 4u; ++j) {
                            if ((em >> j) & 1u) {
                                if (slot < remaining) inc.gt_buf[higher + slot] = start + j;
                                ++slot;
                            }
                        }
                        det_eq_collected += p.total;
                    }
                } else if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&s.count, em);
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                    #pragma unroll
                    for (unsigned j = 0u; j < 4u; ++j)
                        if (((em >> j) & 1u) && slots[j] < remaining) inc.gt_buf[higher + slots[j]] = start + j;
                }
            }
            __syncthreads();
            if (sort_indices_cub_to_output<THREADS, Index, false>(
                    &inc, inc.gt_buf, a.topk, out, offset, len)) {
                return;
            }
            const unsigned* sorted = topk_select_fp32::sort_indices_fast_smem<THREADS, (THREADS != 512u)>(
                inc.gt_buf, s.selected, s.hist.data, a.topk, len);
            topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(sorted, a.topk, out, offset);
            return;
        }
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
        if (t == 0) kerutils::trap();
        return;
    }

    // Tier-3 Fusion (N > 64K): Async SMEM gt_buf collection + SMEM boundary refinement + in-SMEM bitmap/sort.
    if (!t) s.write = s.count = 0u;
    __syncthreads();
    if (compare_float)
        collect_paired_smem<THREADS, true>(s, inc.gt_buf, scores, len, bounds);
    else
        collect_paired_smem<THREADS, false>(s, inc.gt_buf, scores, len, bounds);
    __syncthreads();
    if (remaining == population) {
        for (unsigned i = t; i < population; i += THREADS) inc.gt_buf[higher + i] = s.indices[i];
    } else if (population <= 64u) {
        finish_small_rank_bucket<THREADS, unsigned, false>(inc.gt_buf, 0, s, higher, population, remaining);
    } else {
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = inc.gt_buf + higher;
        selection.stride_output_index_batch = 0;
        selection.output_idx_offset = nullptr;
        sample_select_direct<THREADS, unsigned, CAP, true, false, false, false, false, true>(
            selection, s, population, nullptr, row);
    }
    __syncthreads();
    if (len <= 131104u && a.topk <= 2u * CAP) {
        static_assert(sizeof(IncreaseState<THREADS>) >= 4116u * sizeof(unsigned));
        constexpr unsigned K_IPT = (2u * CAP) / THREADS;
        unsigned my_cols[K_IPT];
        unsigned my_n = 0u;
    #pragma unroll
        for (unsigned j = 0u; j < K_IPT; ++j) {
            const unsigned idx = t + j * THREADS;
            if (idx < a.topk) my_cols[my_n++] = inc.gt_buf[idx];
        }
        __syncthreads();
        unsigned* bm = reinterpret_cast<unsigned*>(&inc);
        if (topk_select_fp32::bm_sort_unique_direct<THREADS, Index, false>(
                bm, bm + 4100u, out, offset, len,
                [&](uint32_t* b) {
                #pragma unroll
                    for (unsigned j = 0u; j < K_IPT; ++j) {
                        if (j < my_n) {
                            const unsigned col = my_cols[j];
                            atomicOr(&b[col >> 5], 1u << (col & 31u));
                        }
                    }
                })) {
            return;
        }
    }
    if (sort_indices_cub_to_output<THREADS, Index, false>(
            &inc, inc.gt_buf, a.topk, out, offset, len)) {
        return;
    }
    const unsigned* sorted = topk_select_fp32::sort_indices_fast_smem<THREADS, true>(
        inc.gt_buf, s.selected, s.hist.data, a.topk, len);
    topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(sorted, a.topk, out, offset);
}

template <uint32_t THREADS, typename Index, bool DET_MODE>
__device__ void exact_body(TopkSelectArgs a, Shared<THREADS>& s, unsigned row) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x;
    constexpr bool det = DET_MODE;
    const unsigned len = topk_select_fp32::resolve_row_length(a, row);
    const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (len <= a.topk && __builtin_expect(topk_decode_skip_short_nan(a), 0)) {
        write_short_indices<Index, THREADS>(out, a.topk, len, offset, a.idx_oob_fill_value);
        return;
    }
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
            count_coarse_vector(s.hist.data, v.x, aggregate, det);
            count_coarse_vector(s.hist.data, v.y, aggregate, det);
            count_coarse_vector(s.hist.data, v.z, aggregate, det);
            count_coarse_vector(s.hist.data, v.w, aggregate, det);
        }
        for (unsigned i = full + t; i < len; i += THREADS) {
            const unsigned bits = x[i];
            maximum_magnitude = max(maximum_magnitude, bits & 0x7fffffffu);
            atomicAdd(&s.hist[coarse(bits, det)], 1u);
        }
    } else {
        for (unsigned i = t; i < len; i += THREADS) maximum_magnitude = max(maximum_magnitude, x[i] & 0x7fffffffu);
    }
    if (__any_sync(0xffffffffu, maximum_magnitude > 0x7f800000u) && (t & 31) == 0) atomicOr(&s.nan, 1u);
    __syncthreads();
    if (s.nan) {
        topk_select_fp32::write_nan_sentinel_cta<Index>(a, out);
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
        if (det) sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s);
        return;
    }
    if (buffered && ties <= 64) {
        finish_small_rank_bucket<THREADS, Index, false>(out, offset, s, s.above, ties, remaining);
        if (det) sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s);
        return;
    }
    if (buffered && det) {
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + s.above;
        selection.stride_output_index_batch = 0;
        sample_select_direct<THREADS, Index, CAP, true, false, false, false, false, DET_MODE>(selection, s, ties, nullptr, row);
        if (det) sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s);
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
            const unsigned key0 = buffered ? rk[j / THREADS] : stream_key_from_bits(bits0, det);
            const unsigned key1 = next < limit ? (buffered ? rk[next / THREADS] : stream_key_from_bits(bits1, det)) : 0;
            if ((buffered || coarse(bits0, det) == bin) && (key0 & mask) == prefix)
                atomicAdd(&s.hist[(key0 >> shift) & 255u], 1u);
            if (next < limit && (buffered || coarse(bits1, det) == bin) && (key1 & mask) == prefix)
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
    unsigned det_eq_collected = 0u;
    for (unsigned base = 0; base < limit; base += THREADS) {
        const unsigned j = base + t;
        const bool active = j < limit;
        const unsigned bits = active && !buffered ? x[j] : 0u;
        const unsigned key = active ? (buffered ? rk[j / THREADS] : stream_key_from_bits(bits, det)) : 0u;
        const unsigned index = active ? (buffered ? ri[j / THREADS] : j) : 0u;
        const bool in_bin = active && (buffered || coarse(bits, det) == bin);
        const bool is_gt = in_bin && (key > prefix || (accept_bucket && key == prefix));
        const bool is_eq = in_bin && !accept_bucket && key == prefix;
        if (det && !buffered && !accept_bucket) {
            if (__any_sync(0xffffffffu, is_gt)) {
                const uint2 slot = reserve_vector(&s.write, &s.eqwrite, unsigned(is_gt), 0u);
                if (is_gt && slot.x < a.topk) out[slot.x] = Index(index) + offset;
            }
            if (det_eq_collected < remaining) {
                const auto p = topk_select_common::block_prefix(s.warps, unsigned(is_eq));
                if (is_eq && det_eq_collected + p.exclusive < remaining) {
                    out[a.topk - remaining + det_eq_collected + p.exclusive] = Index(index) + offset;
                }
                det_eq_collected += p.total;
            }
            continue;
        }
        if (!__any_sync(0xffffffffu, is_gt || is_eq)) continue;
        const uint2 slot = reserve_vector(&s.write, &s.eqwrite, unsigned(is_gt), unsigned(is_eq));
        if (is_gt && slot.x < a.topk) out[slot.x] = Index(index) + offset;
        if (is_eq && slot.y < remaining) out[a.topk - remaining + slot.y] = Index(index) + offset;
    }
    if (det) sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s);
}

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
__device__ __forceinline__ void exact_topk(TopkSelectArgs a) {
    __shared__ Shared<THREADS> s;
    exact_body<THREADS, Index, DET_MODE>(a, s);
}

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
__device__ __forceinline__ void exact_short_subset(TopkSelectArgs a, uint32_t bounds) {
    const unsigned len = topk_select_fp32::resolve_row_length(a, blockIdx.x);
    if (!RowLengthWindow::unpack_short(bounds).contains(len)) return;
    __shared__ Shared<THREADS> s;
    exact_body<THREADS, Index, DET_MODE>(a, s);
}

template <uint32_t THREADS, typename Index, bool ALLOW_ORDER = true, bool DECODE = true>
__device__ bool try_stream_smallk_1pass(TopkSelectArgs a, unsigned length, Shared<THREADS>& state,
                                        unsigned* histogram, unsigned row = blockIdx.x) {
    constexpr unsigned WARPS = THREADS / 32, VEC_SAMPLES = 512u, CAPACITY = 4096u - BINS;
    constexpr unsigned SMALLK_MAX = ALLOW_ORDER ? 512u : ((CAPACITY / 7u + 7u) & ~3u);
    constexpr unsigned COLLECT_CAP = ALLOW_ORDER ? (CAPACITY - SMALLK_MAX) : CAPACITY;
    static_assert(!ALLOW_ORDER ||
                  (BINS + COLLECT_CAP + SMALLK_MAX <= 4096u && SMALLK_MAX <= 512u && (COLLECT_CAP % 4u) == 0u));
    if (a.topk * 7u > CAPACITY || (ALLOW_ORDER && a.topk > SMALLK_MAX) || length <= 16384u ||
        a.return_value || a.sorted_value || a.sorted_index) return false;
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
    if (uint64_t(sampled_ge) * length > uint64_t(COLLECT_CAP - 440u) * 2048u) { __syncthreads(); return false; }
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
        for (unsigned j = 0; j < 4; ++j) if ((m & (1u << j)) && pos[j] < COLLECT_CAP) columns[pos[j]] = base_col + j;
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
        for (unsigned j = 0; j < 4; ++j) if (m0 & (1u << j)) { if (pos < COLLECT_CAP) columns[pos] = first + j; ++pos; }
    #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if (m1 & (1u << j)) { if (pos < COLLECT_CAP) columns[pos] = second + j; ++pos; }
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
        // Fast decode also fills the tail, independently of the sorting policy.
        topk_select_fp32::write_nan_sentinel_cta<Index, DECODE>(a, out);
        return true;
    }
    const unsigned total = count;
    constexpr bool det = ALLOW_ORDER;
    if (total < a.topk || total > COLLECT_CAP) { __syncthreads(); return false; }
    if (total == a.topk) {
        if constexpr (ALLOW_ORDER) {
            if (sort_indices_cub_to_output<THREADS, Index, false>(
                    histogram, columns, a.topk, out, offset, length)) {
                return true;
            }
            const unsigned* sorted = topk_select_fp32::sort_indices_fast_smem<THREADS, true>(
                columns, columns + 1024u, histogram, a.topk, length);
            topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(sorted, a.topk, out, offset);
            return true;
        }
        for (unsigned i = t; i < total; i += THREADS) out[i] = Index(columns[i]) + offset;
        return true;
    }
    if (total <= 1024u) {
        static_assert(sizeof(StreamingHistogram<THREADS>) >= (4100u + 64u) * sizeof(unsigned));
        sample_select_direct<THREADS, Index, 1024, false, true, false, true, ALLOW_ORDER, ALLOW_ORDER>(
            a, state, total, reinterpret_cast<const uint2*>(columns), row,
            ALLOW_ORDER ? histogram : nullptr);
        return true;
    }
    if (total <= 2048u) {
        static_assert(sizeof(StreamingHistogram<THREADS>) >= (4100u + 64u) * sizeof(unsigned));
        sample_select_direct<THREADS, Index, 2048, false, true, false, true, ALLOW_ORDER, ALLOW_ORDER>(
            a, state, total, reinterpret_cast<const uint2*>(columns), row,
            ALLOW_ORDER ? histogram : nullptr);
        return true;
    }
    unsigned lo = 0xffffffffu, hi = 0u;
    for (unsigned i = t; i < total; i += THREADS) { const unsigned k = stream_key_from_bits(scores[columns[i]], det); lo = min(lo, k); hi = max(hi, k); }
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
            const unsigned key = stream_key_from_bits(scores[columns[i]], det);
            if ((key & mask) == prefix) atomicAdd(histogram + ((key >> shift) & 255u), 1u);
        }
        __syncthreads(); select_hist<THREADS, BINS>(rank_view, remain);
        remain -= above; prefix |= threshold << shift; mask |= 255u << shift; whole = remain == tied; __syncthreads();
    }
    unsigned max_tie_col = 0xffffffffu;
    if (det && !whole && remain > 0u) {
        const int first_tie_shift = (length > 65536u) ? 16 : ((length > 256u) ? 8 : 0);
        unsigned inv_idx_prefix = (first_tie_shift < 16 ? 0xff0000u : 0u) | (first_tie_shift < 8 ? 0x00ff00u : 0u);
        unsigned inv_idx_mask = inv_idx_prefix, tie_rem = remain;
        for (int shift = first_tie_shift; shift >= 0; shift -= 8) {
            for (unsigned i = t; i < BINS; i += THREADS) histogram[i] = 0u;
            __syncthreads();
            for (unsigned i = t; i < total; i += THREADS) {
                const unsigned col = columns[i];
                const unsigned key = stream_key_from_bits(scores[col], true) & mask;
                const unsigned inv_col = (~col) & 0xffffffu;
                if (key == prefix && (inv_col & inv_idx_mask) == inv_idx_prefix) {
                    atomicAdd(histogram + ((inv_col >> shift) & 255u), 1u);
                }
            }
            __syncthreads();
            select_hist<THREADS, BINS>(rank_view, tie_rem);
            tie_rem -= above;
            inv_idx_prefix |= threshold << shift;
            inv_idx_mask |= 255u << shift;
            __syncthreads();
            if (tie_rem == tied) break;
        }
        max_tie_col = (~inv_idx_prefix) & 0xffffffu;
    }
    if constexpr (ALLOW_ORDER) {
        // Reuse the disjoint tail of `histogram[BINS..4095]` (`columns + COLLECT_CAP`, 16-byte aligned,
        // 512 words) as `sel_smallk`, adding 0 bytes of static SMEM to `stream_exact_*_increase`!
        unsigned* sel_smallk = columns + COLLECT_CAP;
        if (a.topk <= SMALLK_MAX) {
            for (unsigned base_i = 0; base_i < total; base_i += THREADS) {
                const unsigned i = base_i + t, col = i < total ? columns[i] : 0u;
                const unsigned key = i < total ? (stream_key_from_bits(scores[col], det) & mask) : 0u;
                const bool is_gt = i < total && (key > prefix || (det && !whole && key == prefix && col <= max_tie_col));
                const bool is_eq = i < total && !(det && !whole) && key == prefix;
                if (!__any_sync(0xffffffffu, is_gt || is_eq)) continue;
                const uint2 slot = reserve_vector(&greater, &equal, unsigned(is_gt), unsigned(is_eq));
                if (is_gt) sel_smallk[slot.x] = col;
                if (is_eq && (whole || slot.y < remain)) sel_smallk[a.topk - remain + slot.y] = col;
            }
            __syncthreads();
            if (sort_indices_cub_to_output<THREADS, Index, false>(
                    histogram, sel_smallk, a.topk, out, offset, length)) {
                return true;
            }
            const unsigned* sorted = topk_select_fp32::sort_indices_fast_smem<THREADS, true>(
                sel_smallk, columns, histogram, a.topk, length);
            topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(sorted, a.topk, out, offset);
            return true;
        }
    }
    for (unsigned base_i = 0; base_i < total; base_i += THREADS) {
        const unsigned i = base_i + t, col = i < total ? columns[i] : 0u;
        const unsigned key = i < total ? (stream_key_from_bits(scores[col], det) & mask) : 0u;
        const bool is_gt = i < total && (key > prefix || (det && !whole && key == prefix && col <= max_tie_col));
        const bool is_eq = i < total && !(det && !whole) && key == prefix;
        if (!__any_sync(0xffffffffu, is_gt || is_eq)) continue;
        const uint2 slot = reserve_vector(&greater, &equal, unsigned(is_gt), unsigned(is_eq));
        if (is_gt) out[slot.x] = Index(col) + offset;
        if (is_eq && (whole || slot.y < remain)) out[a.topk - remain + slot.y] = Index(col) + offset;
    }
    if constexpr (ALLOW_ORDER) {
        sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, state);
    }
    return true;
}

template <uint32_t THREADS, typename Index, bool FIXED_INCREASE = false, bool DECODE = true>
__device__ __forceinline__ void stream_exact_midwidth(TopkSelectArgs a) {
    if (a.ppu_workspace && threadIdx.x == 0) static_cast<unsigned*>(a.ppu_workspace)[blockIdx.x] = 0u;
    const uint32_t row = blockIdx.x;
    const unsigned length = topk_select_fp32::resolve_row_length<DECODE>(a, row);
    if (length <= a.topk) {
        const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
        auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        emit_short_row_cta<THREADS, Index, DECODE>(a, scores, out, length, offset);
        return;
    }
    if constexpr (FIXED_INCREASE) {
        __shared__ union { IncreaseState<THREADS> inc; StreamingHistogram<THREADS> histogram; } work;
        if (try_stream_smallk_1pass<THREADS, Index, true, DECODE>(a, length, work.inc.s, work.histogram.hist, row)) return;
        streaming_exact_increase<THREADS, Index>(a, work.inc, work.histogram);
    } else {
        __shared__ union { IncreaseState<THREADS> inc; StreamingHistogram<THREADS> histogram; } work;
        if (try_stream_smallk_1pass<THREADS, Index, false, DECODE>(a, length, work.inc.s, work.histogram.hist, row)) return;
        streaming_exact_fast<THREADS, Index, DECODE>(a, work.inc.s, work.histogram, row, work.inc.gt_buf, length);
    }
}
}  // namespace detail

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
__global__ __launch_bounds__(THREADS, 1) void exact_topk(TopkSelectArgs a) { detail::exact_topk<THREADS, Index, DET_MODE>(a); }

template <typename Index, ExactShortSpec Spec, bool DET_MODE = true>
__global__ __launch_bounds__(Spec.threads, 1) void exact_short_subset(TopkSelectArgs a, uint32_t bounds) {
    detail::exact_short_subset<Spec.threads, Index, DET_MODE>(a, bounds);
}

template <typename Index, ExactLongSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1)
void stream_exact_long_subset(TopkSelectArgs a, uint32_t first_length) {
    constexpr auto THREADS = Spec.threads;
    using IncreaseState = detail::IncreaseState<THREADS>;
    using StreamingHistogram = detail::StreamingHistogram<THREADS>;
    if (a.ppu_workspace && threadIdx.x == 0) static_cast<unsigned*>(a.ppu_workspace)[blockIdx.x] = 0u;
    const unsigned len = topk_select_fp32::resolve_row_length(a, blockIdx.x);
    if (!RowLengthWindow{first_length, UINT32_MAX}.contains(len)) return;
    __shared__ union { IncreaseState inc; StreamingHistogram coarse_hist; } work;
    if (len <= a.topk) {
        detail::exact_body<THREADS, Index, false>(a, work.inc.s);
        return;
    }
    if (detail::try_stream_smallk_1pass<THREADS, Index, false>(a, len, work.inc.s, work.coarse_hist.hist)) return;
    detail::streaming_exact_fast<THREADS, Index>(
        a, work.inc.s, work.coarse_hist, blockIdx.x, work.inc.gt_buf, len);
}

template <typename Index, ExactLongSpec Spec>
__global__ __launch_bounds__(Spec.threads, 1)
void stream_exact_long_subset_increase(TopkSelectArgs a, uint32_t first_length) {
    constexpr auto THREADS = Spec.threads;
    using IncreaseState = detail::IncreaseState<THREADS>;
    using StreamingHistogram = detail::StreamingHistogram<THREADS>;
    if (a.ppu_workspace && threadIdx.x == 0) static_cast<unsigned*>(a.ppu_workspace)[blockIdx.x] = 0u;
    const unsigned len = topk_select_fp32::resolve_row_length(a, blockIdx.x);
    if (!RowLengthWindow{first_length, UINT32_MAX}.contains(len)) return;
    __shared__ union { IncreaseState inc; StreamingHistogram coarse_hist; } work;
    if (len <= a.topk) {
        detail::exact_body<THREADS, Index, true>(a, work.inc.s);
        return;
    }
    if (detail::try_stream_smallk_1pass<THREADS, Index, true>(a, len, work.inc.s, work.coarse_hist.hist)) return;
    detail::streaming_exact_increase<THREADS, Index>(a, work.inc, work.coarse_hist);
}

template <uint32_t THREADS, typename Index, bool DECODE = true>
__global__ __launch_bounds__(THREADS, 1) void stream_exact_midwidth(TopkSelectArgs a) {
    detail::stream_exact_midwidth<THREADS, Index, false, DECODE>(a);
}

template <uint32_t THREADS, typename Index>
__global__ __launch_bounds__(THREADS, 1) void stream_exact_midwidth_increase(TopkSelectArgs a) {
    detail::stream_exact_midwidth<THREADS, Index, true>(a);
}

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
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
                const unsigned len = topk_select_fp32::resolve_row_length(a, row);
                const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
                const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
                detail::finish_overflow_12bit<THREADS, Index, DET_MODE>(a, work.s, work.hist, work.pairs, sm_write, sm_count, sm_min, sm_max, scores, out, len, offset, bounds, population, remaining, row);
                __syncthreads();
            }
            ++ovf_idx;
        }
    }
}
}  // namespace indexer
