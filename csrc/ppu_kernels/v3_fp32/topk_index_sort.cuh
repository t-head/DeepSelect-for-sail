#pragma once

// Pure post-selection index sorting primitives for FP32 deterministic TopK.
// Converged to 3 orthogonal primitives (Bitonic, Bitmap, Coalesced Counting Radix).
// All helpers are header-only, __device__ __forceinline__, and declare zero
// internal __shared__ arrays (callers pass aliased union scratch buffers).

#include <cstdint>
#include <type_traits>

namespace topk_select_fp32 {

// -----------------------------------------------------------------------------
// Shared coalesced uint4 index store helper
// -----------------------------------------------------------------------------

template<uint32_t THREADS, typename Index>
__device__ __forceinline__ void store_sorted_indices_vec4(
    const uint32_t* src, uint32_t count, Index* out, int offset) {
    const uint32_t t = threadIdx.x;
    const bool vec4_ok = (sizeof(Index) == 4u) && ((count & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t vecs = count >> 2;
        auto* out4 = reinterpret_cast<uint4*>(out);
        const auto* src4 = reinterpret_cast<const uint4*>(src);
        const uint32_t uoff = uint32_t(offset);
        for (uint32_t i = t; i < vecs; i += THREADS) {
            uint4 v = src4[i];
            if (uoff != 0u) { v.x += uoff; v.y += uoff; v.z += uoff; v.w += uoff; }
            out4[i] = v;
        }
        return;
    }
    for (uint32_t i = t; i < count; i += THREADS) {
        if constexpr (sizeof(Index) == 8u) out[i] = Index(int64_t(src[i]) + int64_t(offset));
        else out[i] = Index(src[i]) + offset;
    }
}

// -----------------------------------------------------------------------------
// Primitive 1: Register-tiled warp + SMEM bitonic sort (small K & cold fallback)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void warp_bitonic_cmp_swap(uint32_t& a, uint32_t& b, bool asc) {
    const uint32_t lo = min(a, b);
    const uint32_t hi = max(a, b);
    a = asc ? lo : hi;
    b = asc ? hi : lo;
}

__device__ __forceinline__ void warp_bitonic_build_32(uint32_t& v, uint32_t lane, bool final_asc) {
    #pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1) {
        const bool asc = (k == 32u) ? final_asc : ((lane & k) == 0u);
        #pragma unroll
        for (uint32_t j = k >> 1; j >= 1u; j >>= 1) {
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, j);
            const bool lower_lane = (lane & j) == 0u;
            v = (asc == lower_lane) ? min(v, peer) : max(v, peer);
        }
    }
}

__device__ __forceinline__ void warp_bitonic_merge_32(uint32_t& v, uint32_t lane, bool asc) {
    #pragma unroll
    for (uint32_t j = 16u; j >= 1u; j >>= 1) {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, j);
        const bool lower_lane = (lane & j) == 0u;
        v = (asc == lower_lane) ? min(v, peer) : max(v, peer);
    }
}

__device__ __forceinline__ void warp_bitonic_merge_64(
    uint32_t& v0, uint32_t& v1, uint32_t lane, bool asc) {
    warp_bitonic_cmp_swap(v0, v1, asc);
    warp_bitonic_merge_32(v0, lane, asc);
    warp_bitonic_merge_32(v1, lane, asc);
}

__device__ __forceinline__ void warp_bitonic_merge_128(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, uint32_t lane, bool asc) {
    warp_bitonic_cmp_swap(v0, v2, asc);
    warp_bitonic_cmp_swap(v1, v3, asc);
    warp_bitonic_merge_64(v0, v1, lane, asc);
    warp_bitonic_merge_64(v2, v3, lane, asc);
}

__device__ __forceinline__ void warp_bitonic_merge_256(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t& v4, uint32_t& v5, uint32_t& v6, uint32_t& v7, uint32_t lane, bool asc) {
    warp_bitonic_cmp_swap(v0, v4, asc);
    warp_bitonic_cmp_swap(v1, v5, asc);
    warp_bitonic_cmp_swap(v2, v6, asc);
    warp_bitonic_cmp_swap(v3, v7, asc);
    warp_bitonic_merge_128(v0, v1, v2, v3, lane, asc);
    warp_bitonic_merge_128(v4, v5, v6, v7, lane, asc);
}

template<uint32_t THREADS, uint32_t E, uint32_t ACTIVE_THREADS = THREADS>
__device__ __forceinline__ void warp_sort_tiles_smem(
    uint32_t* keys, uint32_t p, uint32_t dir_bit, bool full_build) {
    constexpr uint32_t ACTIVE_WARPS = ACTIVE_THREADS / 32u;
    constexpr uint32_t W = 32u * E;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (ACTIVE_THREADS == THREADS || warp < ACTIVE_WARPS) {
        const uint32_t num_tiles = p / W;
        #pragma unroll 1
        for (uint32_t tile = warp; tile < num_tiles; tile += ACTIVE_WARPS) {
            const uint32_t base = tile * W;
            const bool asc = (base & dir_bit) == 0u;
            uint32_t v[E];
            #pragma unroll
            for (uint32_t i = 0u; i < E; ++i) v[i] = keys[base + i * 32u + lane];
            if constexpr (E == 1u) {
                if (full_build) warp_bitonic_build_32(v[0], lane, asc);
                else warp_bitonic_merge_32(v[0], lane, asc);
            } else if constexpr (E == 2u) {
                if (full_build) {
                    warp_bitonic_build_32(v[0], lane, true);
                    warp_bitonic_build_32(v[1], lane, false);
                }
                warp_bitonic_merge_64(v[0], v[1], lane, asc);
            } else if constexpr (E == 4u) {
                if (full_build) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) warp_bitonic_build_32(v[i], lane, (i & 1u) == 0u);
                    warp_bitonic_merge_64(v[0], v[1], lane, true);
                    warp_bitonic_merge_64(v[2], v[3], lane, false);
                }
                warp_bitonic_merge_128(v[0], v[1], v[2], v[3], lane, asc);
            } else if constexpr (E == 8u) {
                if (full_build) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) warp_bitonic_build_32(v[i], lane, (i & 1u) == 0u);
                    warp_bitonic_merge_64(v[0], v[1], lane, true);
                    warp_bitonic_merge_64(v[2], v[3], lane, false);
                    warp_bitonic_merge_64(v[4], v[5], lane, true);
                    warp_bitonic_merge_64(v[6], v[7], lane, false);
                    warp_bitonic_merge_128(v[0], v[1], v[2], v[3], lane, true);
                    warp_bitonic_merge_128(v[4], v[5], v[6], v[7], lane, false);
                }
                warp_bitonic_merge_256(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], lane, asc);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < E; ++i) keys[base + i * 32u + lane] = v[i];
        }
    }
    __syncthreads();
}

template<uint32_t THREADS, uint32_t E, uint32_t ACTIVE_THREADS = THREADS>
__device__ __forceinline__ void sort_indices_bitonic_smem_tiled(uint32_t* keys, uint32_t p) {
    constexpr uint32_t W = 32u * E;
    const uint32_t tid = threadIdx.x;
    warp_sort_tiles_smem<THREADS, E, ACTIVE_THREADS>(keys, p, W, true);
    const uint32_t half_p = p >> 1;
    #pragma unroll 1
    for (uint32_t k = 2u * W; k <= p; k <<= 1) {
        #pragma unroll 1
        for (uint32_t j = k >> 1; j >= W; j >>= 1) {
            const uint32_t low_mask = j - 1u;
            #pragma unroll 1
            for (uint32_t pair_id = tid; pair_id < half_p; pair_id += THREADS) {
                const uint32_t i0 = ((pair_id & ~low_mask) << 1) | (pair_id & low_mask);
                const uint32_t i1 = i0 ^ j;
                const uint32_t a = keys[i0];
                const uint32_t b = keys[i1];
                const bool asc = (i0 & k) == 0u;
                if (asc ? (a > b) : (a < b)) {
                    keys[i0] = b;
                    keys[i1] = a;
                }
            }
            __syncthreads();
        }
        warp_sort_tiles_smem<THREADS, E, ACTIVE_THREADS>(keys, p, k, false);
    }
}

// In-place parallel register-tiled warp + SMEM bitonic sort for up to 4096 column indices.
// Requires `keys` buffer capacity >= next_pow2(max(count, 32)).
template<uint32_t THREADS, uint32_t MAX_E = (THREADS <= 256u ? 8u : (THREADS <= 512u ? 4u : 2u)),
         bool ALLOW_SUB_CTA_512 = false>
__device__ __forceinline__ void sort_indices_bitonic_smem(uint32_t* keys, uint32_t count) {
    if (count <= 1u) return;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    constexpr uint32_t ARCH_MAX_E = (THREADS <= 256u) ? 2u : 1u;
#else
    constexpr uint32_t ARCH_MAX_E = 8u;
#endif
    uint32_t p = 32u;
    while (p < count) p <<= 1;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = count + tid; i < p; i += THREADS) keys[i] = 0xffffffffu;
    __syncthreads();

    constexpr uint32_t EFF_MAX_E = MAX_E < ARCH_MAX_E ? MAX_E : ARCH_MAX_E;

    if constexpr (ALLOW_SUB_CTA_512 && THREADS > 256u) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ != 100
        if constexpr (THREADS > 512u) {
            if (p == 2048u) {
                sort_indices_bitonic_smem_tiled<THREADS, 4u, 512u>(keys, p);
                return;
            }
        }
        if (p == 512u) {
            sort_indices_bitonic_smem_tiled<THREADS, 4u, 128u>(keys, p);
            return;
        }
#else
        if constexpr (THREADS == 1024u) {
            if (p >= 2048u) {
                sort_indices_bitonic_smem_tiled<1024u, 2u, 1024u>(keys, p);
                return;
            }
        }
        if (p == 512u) {
            sort_indices_bitonic_smem_tiled<THREADS, 2u, 256u>(keys, p);
            return;
        }
#endif
    }

    if constexpr (EFF_MAX_E >= 8u && 4096u >= 8u * THREADS) {
        if (p >= 8u * THREADS) { sort_indices_bitonic_smem_tiled<THREADS, 8u>(keys, p); return; }
    }
    if constexpr (EFF_MAX_E >= 4u && 4096u >= 4u * THREADS) {
        if (p >= 4u * THREADS) { sort_indices_bitonic_smem_tiled<THREADS, 4u>(keys, p); return; }
    }
    if constexpr (EFF_MAX_E >= 2u && 4096u >= 2u * THREADS) {
        if (p >= 2u * THREADS) { sort_indices_bitonic_smem_tiled<THREADS, 2u>(keys, p); return; }
    }
    sort_indices_bitonic_smem_tiled<THREADS, 1u>(keys, p);
}

template<uint32_t THREADS, bool ALLOW_SUB_CTA_512 = false>
__device__ __forceinline__ const uint32_t* sort_indices_fast_smem(
    uint32_t* buf0, uint32_t* /*buf1*/, uint32_t* /*hist*/, uint32_t count, uint32_t /*max_val_bound*/) {
    if (count <= 1u) return buf0;
    sort_indices_bitonic_smem<THREADS, (THREADS <= 256u ? 8u : (THREADS <= 512u ? 4u : 2u)), ALLOW_SUB_CTA_512>(
        buf0, count);
    return buf0;
}

// -----------------------------------------------------------------------------
// Primitive 2: SMEM bitmap sort for unique column indices (N <= 262,144)
// -----------------------------------------------------------------------------

template<uint32_t THREADS, uint32_t WORDS, bool EXTRA_WORD = false>
__device__ __forceinline__ void bm_zero_words(uint32_t* bm) {
    static_assert((WORDS % THREADS) == 0u);
    if constexpr ((WORDS % (THREADS * 4u)) == 0u) {
        constexpr uint32_t VPT = WORDS / (THREADS * 4u);
        auto* bm4 = reinterpret_cast<uint4*>(bm);
        #pragma unroll
        for (uint32_t j = 0u; j < VPT; ++j) bm4[threadIdx.x + j * THREADS] = {0u, 0u, 0u, 0u};
    } else {
        constexpr uint32_t WPT = WORDS / THREADS;
        #pragma unroll
        for (uint32_t j = 0u; j < WPT; ++j) bm[threadIdx.x + j * THREADS] = 0u;
    }
    if constexpr (EXTRA_WORD) {
        if (threadIdx.x == 0u) bm[WORDS] = 0u;
    }
}

template<uint32_t THREADS, typename Index, uint32_t WORDS, bool EXTRA_WORD = false>
__device__ __forceinline__ void bm_emit_sorted_unique(
    const uint32_t* bm, uint32_t* ws, Index* out, int offset) {
    static_assert(THREADS >= 128u && THREADS <= 1024u && (WORDS % THREADS) == 0u);
    constexpr uint32_t WARPS = THREADS / 32u;
    constexpr uint32_t WPT = WORDS / THREADS;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    uint32_t w[WPT];
    uint32_t c = 0u;
    if constexpr ((WPT % 4u) == 0u) {
        constexpr uint32_t VPT = WPT / 4u;
        const auto* bm4 = reinterpret_cast<const uint4*>(bm);
        #pragma unroll
        for (uint32_t j = 0u; j < VPT; ++j) {
            const uint4 q = bm4[tid * VPT + j];
            w[j * 4u + 0u] = q.x; w[j * 4u + 1u] = q.y;
            w[j * 4u + 2u] = q.z; w[j * 4u + 3u] = q.w;
            c += uint32_t(__popc(q.x) + __popc(q.y) + __popc(q.z) + __popc(q.w));
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < WPT; ++j) {
            const uint32_t m = bm[tid * WPT + j];
            w[j] = m;
            c += uint32_t(__popc(m));
        }
    }
    uint32_t w_extra = 0u;
    if constexpr (EXTRA_WORD) {
        if (tid == THREADS - 1u) {
            w_extra = bm[WORDS];
            c += uint32_t(__popc(w_extra));
        }
    }
    uint32_t inc = c;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += prev;
    }
    if (lane == 31u) ws[warp] = inc;
    __syncthreads();
    const uint32_t wv = lane < WARPS ? ws[lane] : 0u;
    const uint32_t w_before = __reduce_add_sync(0xffffffffu, lane < warp ? wv : 0u);
    if (c == 0u) return;
    uint32_t pos = w_before + inc - c;
    auto emit_bits = [&](uint32_t m, uint32_t cb) {
        while (m) {
            const uint32_t b = uint32_t(__ffs(m) - 1);
            if constexpr (sizeof(Index) == 8u) out[pos++] = Index(int64_t(cb + b) + int64_t(offset));
            else out[pos++] = Index(cb + b) + offset;
            m &= m - 1u;
        }
    };
    #pragma unroll
    for (uint32_t j = 0u; j < WPT; ++j) emit_bits(w[j], (tid * WPT + j) << 5);
    if constexpr (EXTRA_WORD) {
        if (w_extra) emit_bits(w_extra, WORDS << 5);
    }
}

template<uint32_t THREADS, typename Index, uint32_t WORDS, bool EXTRA_WORD, typename FillFn>
__device__ __forceinline__ void bm_run_words(
    uint32_t* bm, uint32_t* ws, Index* out, int offset, FillFn&& fill) {
    bm_zero_words<THREADS, WORDS, EXTRA_WORD>(bm);
    __syncthreads();
    fill(bm);
    __syncthreads();
    bm_emit_sorted_unique<THREADS, Index, WORDS, EXTRA_WORD>(bm, ws, out, offset);
}

template<uint32_t THREADS, typename Index, bool ALLOW_8K = false, typename FillFn>
__device__ __forceinline__ bool bm_sort_unique_direct(
    uint32_t* bm, uint32_t* ws, Index* out, int offset, uint32_t max_bound, FillFn&& fill) {
    const uint32_t limit = ALLOW_8K ? 262144u : 131104u;
    if (!bm || !ws || max_bound > limit) return false;
    if (max_bound <= 32768u) {
        bm_run_words<THREADS, Index, 1024u, false>(bm, ws, out, offset, fill);
    } else if (max_bound <= 65536u) {
        bm_run_words<THREADS, Index, 2048u, false>(bm, ws, out, offset, fill);
    } else if (max_bound <= 131072u) {
        bm_run_words<THREADS, Index, 4096u, false>(bm, ws, out, offset, fill);
    } else if (max_bound <= 131104u) {
        bm_run_words<THREADS, Index, 4096u, true>(bm, ws, out, offset, fill);
    } else if constexpr (ALLOW_8K) {
        bm_run_words<THREADS, Index, 8192u, false>(bm, ws, out, offset, fill);
    } else {
        return false;
    }
    return true;
}

template<uint32_t THREADS, typename Index, bool ALLOW_8K = false>
__device__ __forceinline__ bool bm_sort_unique_from_array(
    uint32_t* bm, uint32_t* ws, const uint32_t* src, uint32_t count,
    Index* out, int offset, uint32_t max_bound) {
    if (count == 0u) return true;
    if (count == 1u) {
        if (threadIdx.x == 0u) {
            if constexpr (sizeof(Index) == 8u) out[0] = Index(int64_t(src[0]) + int64_t(offset));
            else out[0] = Index(src[0]) + offset;
        }
        return true;
    }
    return bm_sort_unique_direct<THREADS, Index, ALLOW_8K>(
        bm, ws, out, offset, max_bound, [&](uint32_t* b) {
            for (uint32_t i = threadIdx.x; i < count; i += THREADS) {
                const uint32_t v = src[i];
                atomicOr(&b[v >> 5], 1u << (v & 31u));
            }
        });
}

// Dynamic-width uint4-vectorized SMEM bitmap sort with caller-provided fill & emit callbacks.
// Covers arbitrary vocab_size <= MAX_U4PT * THREADS * 128 (e.g. 262,144 at 512t / 131,072 at 256t).
template<uint32_t THREADS, uint32_t MAX_U4PT = 4u, typename FillFn, typename EmitFn>
__device__ __forceinline__ void bm_sort_dynamic_emit(
    uint32_t* bm, uint32_t* wsum, uint32_t vocab_size, FillFn&& fill, EmitFn&& emit) {
    constexpr uint32_t WARPS = THREADS / 32u;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t nw = (vocab_size + 31u) >> 5;
    const uint32_t nw4 = (nw + 3u) >> 2;
    auto* bm4 = reinterpret_cast<uint4*>(bm);
    const uint4 zero{0u, 0u, 0u, 0u};
    for (uint32_t i = t; i < nw4; i += THREADS) bm4[i] = zero;
    __syncthreads();
    fill(bm);
    __syncthreads();
    const uint32_t w4pt = (nw4 + THREADS - 1u) / THREADS;
    const uint32_t w4_beg = min(t * w4pt, nw4);
    const uint32_t w4_end = min(w4_beg + w4pt, nw4);
    uint4 bm_reg[MAX_U4PT];
    uint32_t my_cnt = 0u;
    #pragma unroll
    for (uint32_t q = 0u; q < MAX_U4PT; ++q) {
        const uint32_t idx4 = w4_beg + q;
        if (idx4 < w4_end) {
            const uint4 v = bm4[idx4];
            bm_reg[q] = v;
            my_cnt += uint32_t(__popc(v.x) + __popc(v.y) + __popc(v.z) + __popc(v.w));
        }
    }
    uint32_t inc = my_cnt;
    #pragma unroll
    for (uint32_t o = 1u; o < 32u; o <<= 1) {
        const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += p;
    }
    if (lane == 31u) wsum[warp] = inc;
    __syncthreads();
    const uint32_t wv = lane < WARPS ? wsum[lane] : 0u;
    uint32_t pos = __reduce_add_sync(0xffffffffu, lane < warp ? wv : 0u) + inc - my_cnt;
    auto emit_word = [&](uint32_t m, uint32_t base) {
        while (m) {
            const uint32_t bit = uint32_t(__ffs(m) - 1);
            m &= m - 1u;
            emit(pos++, base + bit);
        }
    };
    #pragma unroll
    for (uint32_t q = 0u; q < MAX_U4PT; ++q) {
        const uint32_t idx4 = w4_beg + q;
        if (idx4 < w4_end) {
            const uint32_t b0 = idx4 << 7;
            const uint4 v = bm_reg[q];
            if (v.x) emit_word(v.x, b0);
            if (v.y) emit_word(v.y, b0 + 32u);
            if (v.z) emit_word(v.z, b0 + 64u);
            if (v.w) emit_word(v.w, b0 + 96u);
        }
    }
}

// -----------------------------------------------------------------------------
// Primitive 3: Coalesced counting radix sort (unified r10_8_6 + 11+9+5 r9)
// -----------------------------------------------------------------------------

// Shared 1024-bin CTA exclusive prefix sum in-place on `h0[0..1023]` for 256/512/1024 threads.
template<uint32_t THREADS>
__device__ __forceinline__ void r10_prefix_1024(uint32_t* h0, uint32_t* wsum) {
    static_assert(THREADS == 256u || THREADS == 512u || THREADS == 1024u);
    constexpr uint32_t WARPS = THREADS / 32u;
    constexpr uint32_t BPT = 1024u / THREADS;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    uint32_t c[BPT];
    uint32_t tot = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < BPT; ++j) {
        c[j] = h0[t * BPT + j];
        tot += c[j];
    }
    uint32_t inc = tot;
    #pragma unroll
    for (uint32_t o = 1u; o < 32u; o <<= 1) {
        const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += p;
    }
    if (lane == 31u) wsum[warp] = inc;
    __syncthreads();
    const uint32_t wv = lane < WARPS ? wsum[lane] : 0u;
    uint32_t ex = __reduce_add_sync(0xffffffffu, lane < warp ? wv : 0u) + inc - tot;
    #pragma unroll
    for (uint32_t j = 0u; j < BPT; ++j) {
        h0[t * BPT + j] = ex;
        ex += c[j];
    }
    __syncthreads();
}

// Stable per-warp __match_any_sync counting radix pass (BINS = 64 or 256) for 256/512/1024 threads.
// Caller must zero `wh` and load warp-blocked `vals[MAX_K / THREADS]` before entry.
// Note: `wo16` may alias `wh` safely because `wh` is cached in registers before `__syncthreads()`.
template<uint32_t THREADS, uint32_t MAX_K, uint32_t BINS, typename WhT>
__device__ __forceinline__ void r10_warp_match_pass(
    const uint32_t (&vals)[MAX_K / THREADS], uint32_t count, uint32_t shift,
    WhT* wh, uint16_t* wo16, uint32_t* wsum, uint32_t* dst) {
    static_assert(THREADS == 256u || THREADS == 512u || THREADS == 1024u);
    static_assert(BINS == 64u || BINS == 256u);
    constexpr uint32_t WARPS = THREADS / 32u;
    constexpr uint32_t IPT = MAX_K / THREADS;
    constexpr uint32_t BIN_WARPS = BINS / 32u;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t lm = (1u << lane) - 1u;
    WhT* my_h = wh + warp * BINS;
    uint32_t ds[IPT], loc[IPT];
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t idx = (warp * IPT + j) * 32u + lane;
        const bool active = idx < count;
        const uint32_t d = (vals[j] >> shift) & (BINS - 1u);
        ds[j] = d;
        const uint32_t m = __match_any_sync(0xffffffffu, active ? d : 0xffffffffu);
        const uint32_t eq = active ? m : 0u;
        const uint32_t rk = uint32_t(__popc(eq & lm));
        const uint32_t pv = active ? uint32_t(my_h[d]) : 0u;
        loc[j] = pv + rk;
        __syncwarp();
        if (active && rk == 0u) my_h[d] = WhT(pv + uint32_t(__popc(eq)));
        __syncwarp();
    }
    __syncthreads();
    if constexpr (WARPS == 32u && sizeof(WhT) == 1u) {
        uint32_t cs_p[8];
        uint32_t inc = 0u, tot = 0u;
        if (t < BINS) {
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t k0 = wh[(4u * g + 0u) * BINS + t];
                const uint32_t k1 = wh[(4u * g + 1u) * BINS + t];
                const uint32_t k2 = wh[(4u * g + 2u) * BINS + t];
                const uint32_t k3 = wh[(4u * g + 3u) * BINS + t];
                cs_p[g] = k0 | (k1 << 8) | (k2 << 16) | (k3 << 24);
                tot += k0 + k1 + k2 + k3;
            }
            inc = tot;
            #pragma unroll
            for (uint32_t o = 1u; o < 32u; o <<= 1) {
                const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += p;
            }
            if (lane == 31u) wsum[warp] = inc;
        }
        __syncthreads();
        if (t < BINS) {
            const uint32_t wbase = (BIN_WARPS == 2u)
                ? ((warp == 1u) ? wsum[0] : 0u)
                : __reduce_add_sync(0xffffffffu, lane < warp ? (lane < BIN_WARPS ? wsum[lane] : 0u) : 0u);
            uint32_t cur = wbase + inc - tot;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t pk = cs_p[g];
                wo16[(4u * g + 0u) * BINS + t] = uint16_t(cur); cur += pk & 255u;
                wo16[(4u * g + 1u) * BINS + t] = uint16_t(cur); cur += (pk >> 8) & 255u;
                wo16[(4u * g + 2u) * BINS + t] = uint16_t(cur); cur += (pk >> 16) & 255u;
                wo16[(4u * g + 3u) * BINS + t] = uint16_t(cur); cur += pk >> 24;
            }
        }
    } else {
        uint32_t cs[WARPS];
        uint32_t inc = 0u, tot = 0u;
        if (t < BINS) {
            #pragma unroll
            for (uint32_t p = 0u; p < WARPS; ++p) {
                const uint32_t c = wh[p * BINS + t];
                cs[p] = c;
                tot += c;
            }
            inc = tot;
            #pragma unroll
            for (uint32_t o = 1u; o < 32u; o <<= 1) {
                const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += p;
            }
            if (lane == 31u) wsum[warp] = inc;
        }
        __syncthreads();
        if (t < BINS) {
            const uint32_t wbase = (BIN_WARPS == 2u)
                ? ((warp == 1u) ? wsum[0] : 0u)
                : __reduce_add_sync(0xffffffffu, lane < warp ? (lane < BIN_WARPS ? wsum[lane] : 0u) : 0u);
            uint32_t cur = wbase + inc - tot;
            #pragma unroll
            for (uint32_t p = 0u; p < WARPS; ++p) {
                wo16[p * BINS + t] = uint16_t(cur);
                cur += cs[p];
            }
        }
    }
    __syncthreads();
    const uint16_t* my_o = wo16 + warp * BINS;
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t idx = (warp * IPT + j) * 32u + lane;
        if (idx < count) dst[my_o[ds[j]] + loc[j]] = vals[j];
    }
    __syncthreads();
}

// Unified scratch layout for 2-pass (10+8 bit, N<=262144) / 3-pass (10+8+6 bit, N<=16M) r10_8_6.
// - R10_8_6_Scratch<512, 2048>:  17,472 B <= SplitWorkUnion<512>
// - R10_8_6_Scratch<512, 4096>:  34,880 B (sampler sv=0 fallback)
// - R10_8_6_Scratch<1024, 2048>: 26,752 B (wo16 aliases buf0+wh)
template<uint32_t THREADS, uint32_t MAX_K = 2048u>
struct alignas(16) R10_8_6_Scratch {
    static constexpr uint32_t WARPS = THREADS / 32u;
    using WhT = std::conditional_t<(MAX_K / WARPS > 255u), uint16_t, uint8_t>;
    alignas(16) uint32_t buf0[MAX_K];
    union {
        struct {
            alignas(16) uint32_t h0[1024u];
            alignas(16) WhT wh[WARPS * 256u];
        };
        alignas(16) uint32_t out_s[MAX_K];
    };
    alignas(16) WhT wh2[WARPS * 64u];
    alignas(16) uint32_t wsum[WARPS];
};

template<>
struct alignas(16) R10_8_6_Scratch<1024u, 2048u> {
    static constexpr uint32_t WARPS = 32u;
    using WhT = uint8_t;
    union {
        struct {
            alignas(16) uint32_t buf0[2048u];
            alignas(16) uint8_t wh[WARPS * 256u];
        };
        alignas(16) uint16_t wo16[WARPS * 256u];
    };
    union {
        alignas(16) uint32_t out_s[2048u];
        alignas(16) uint32_t h0[1024u];
    };
    alignas(16) uint8_t wh2[WARPS * 64u];
    alignas(16) uint32_t wsum[WARPS];
};

// Pass 0 (10-bit CTA atomicAdd) from `sc.buf0[0..count-1]` back into `sc.buf0`, plus zeroing `sc.wh`.
// Caller must fill `sc.buf0[0..count-1]` and zero `sc.h0[0..1023]`, then call `__syncthreads()`.
template<uint32_t THREADS, uint32_t MAX_K>
__device__ __forceinline__ bool sort_indices_r10_8_6_pass0_from_buf0(
    R10_8_6_Scratch<THREADS, MAX_K>& sc, uint32_t count) {
    static_assert((THREADS == 512u || THREADS == 1024u) && MAX_K == 2048u);
    constexpr uint32_t IPT = MAX_K / THREADS;
    if (count <= 1u) return count == 1u;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    uint32_t vals[IPT], ds[IPT], loc[IPT];
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t idx = (warp * IPT + j) * 32u + lane;
        const uint32_t v = idx < count ? sc.buf0[idx] : 0u;
        vals[j] = v;
        const uint32_t d = v & 1023u;
        ds[j] = d;
        loc[j] = idx < count ? atomicAdd(&sc.h0[d], 1u) : 0u;
    }
    __syncthreads();
    r10_prefix_1024<THREADS>(sc.h0, sc.wsum);
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t idx = (warp * IPT + j) * 32u + lane;
        if (idx < count) sc.buf0[sc.h0[ds[j]] + loc[j]] = vals[j];
    }
    static_assert(sizeof(sc.wh) % sizeof(uint32_t) == 0u);
    constexpr uint32_t WH_U32 = uint32_t(sizeof(sc.wh)) >> 2;
    for (uint32_t i = t; i < WH_U32; i += THREADS) reinterpret_cast<uint32_t*>(sc.wh)[i] = 0u;
    __syncthreads();
    return true;
}

// Pass 1 (8-bit) + optional Pass 2 (6-bit for N>262144) + coalesced uint4 output store.
template<uint32_t THREADS, uint32_t MAX_K, typename Index>
__device__ __forceinline__ void sort_indices_r10_8_6_pass12(
    R10_8_6_Scratch<THREADS, MAX_K>& sc, uint32_t count, Index* out, int offset, uint32_t max_bound) {
    static_assert((THREADS == 512u || THREADS == 1024u) && MAX_K == 2048u);
    using WhT = typename R10_8_6_Scratch<THREADS, MAX_K>::WhT;
    constexpr uint32_t IPT = MAX_K / THREADS;
    if (count == 0u) return;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    if (count == 1u) {
        if (t == 0u) {
            if constexpr (sizeof(Index) == 8u) out[0] = Index(int64_t(sc.buf0[0]) + int64_t(offset));
            else out[0] = Index(sc.buf0[0]) + offset;
        }
        return;
    }
    uint32_t vals[IPT];
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t idx = (warp * IPT + j) * 32u + lane;
        vals[j] = idx < count ? sc.buf0[idx] : 0u;
    }
    uint16_t* wo1 = [&]() -> uint16_t* {
        if constexpr (THREADS == 1024u) return sc.wo16;
        else return reinterpret_cast<uint16_t*>(sc.buf0);
    }();
    r10_warp_match_pass<THREADS, MAX_K, 256u, WhT>(vals, count, 10u, sc.wh, wo1, sc.wsum, sc.out_s);
    const uint32_t* final_buf = sc.out_s;

    if (max_bound > (1u << 18)) {
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            vals[j] = idx < count ? sc.out_s[idx] : 0u;
        }
        static_assert(sizeof(sc.wh2) % sizeof(uint32_t) == 0u);
        constexpr uint32_t WH2_U32 = uint32_t(sizeof(sc.wh2)) >> 2;
        for (uint32_t i = t; i < WH2_U32; i += THREADS) reinterpret_cast<uint32_t*>(sc.wh2)[i] = 0u;
        __syncthreads();
        if constexpr (THREADS == 1024u) {
            r10_warp_match_pass<THREADS, MAX_K, 64u, WhT>(vals, count, 18u, sc.wh2, sc.wo16, sc.wsum, sc.out_s);
        } else {
            r10_warp_match_pass<THREADS, MAX_K, 64u, WhT>(
                vals, count, 18u, sc.wh2, reinterpret_cast<uint16_t*>(sc.out_s), sc.wsum, sc.buf0);
            final_buf = sc.buf0;
        }
    }
    store_sorted_indices_vec4<THREADS, Index>(final_buf, count, out, offset);
}

template<uint32_t THREADS, uint32_t MAX_K, typename Index>
__device__ __forceinline__ void sort_indices_r10_8_6_from_buf0(
    R10_8_6_Scratch<THREADS, MAX_K>& sc, uint32_t count, Index* out, int offset, uint32_t max_bound) {
    if (sort_indices_r10_8_6_pass0_from_buf0<THREADS, MAX_K>(sc, count)) {
        sort_indices_r10_8_6_pass12<THREADS, MAX_K, Index>(sc, count, out, offset, max_bound);
    }
}

// 2-pass 11+9 bit (N<=1M) / 3-pass 11+9+5 bit (N<=32M) counting radix sort for 1-wave
// `sample_finish_certified` (512t, K<=2048). Saves ~2 us vs r10_8_6 on N<=1M at 32.1 KiB SMEM.
template<uint32_t THREADS>
struct alignas(16) R9SortScratch {
    static constexpr uint32_t WARPS = THREADS / 32u;
    alignas(16) uint32_t buf0[2048u];
    alignas(16) uint32_t buf1[2048u];
    alignas(16) uint16_t wh[WARPS * 512u];
    alignas(16) uint32_t wsum[WARPS];
};

template<uint32_t THREADS, uint32_t MAX_K, typename Index>
__device__ __forceinline__ void sort_indices_r9_p0atom_impl(
    R9SortScratch<THREADS>& sc, const uint32_t* src_smem,
    uint32_t count, Index* out, int offset, uint32_t max_bound) {
    static_assert(THREADS == 512u && MAX_K == 2048u);
    constexpr uint32_t WARPS = THREADS / 32u;
    constexpr uint32_t IPT = MAX_K / THREADS;
    if (count == 0u) return;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t lm = (1u << lane) - 1u;
    const bool need_pass2 = max_bound > (1u << 20);
    uint16_t* my_h = sc.wh + warp * 512u;

    uint32_t vals[IPT];
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t idx = (warp * IPT + j) * 32u + lane;
        vals[j] = idx < count ? src_smem[idx] : 0u;
    }

    // PASS 0: 11-bit (2048-bin) CTA-wide atomicAdd in buf1[0..2047].
    __syncthreads();
    {
        uint32_t* h0 = sc.buf1;
        reinterpret_cast<uint4*>(h0)[t] = {0u, 0u, 0u, 0u};
        __syncthreads();
        uint32_t ds[IPT], loc[IPT];
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            const uint32_t d = vals[j] & 2047u;
            ds[j] = d;
            loc[j] = (count == MAX_K || idx < count) ? atomicAdd(&h0[d], 1u) : 0u;
        }
        __syncthreads();
        const uint4 c = reinterpret_cast<const uint4*>(h0)[t];
        const uint32_t s01 = c.x + c.y;
        const uint32_t tot0 = s01 + c.z + c.w;
        uint32_t inc = tot0;
        #pragma unroll
        for (uint32_t o = 1u; o < 32u; o <<= 1) {
            const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += p;
        }
        if (lane == 31u) sc.wsum[warp] = inc;
        __syncthreads();
        const uint32_t wv0 = lane < WARPS ? sc.wsum[lane] : 0u;
        const uint32_t ex = __reduce_add_sync(0xffffffffu, lane < warp ? wv0 : 0u) + inc - tot0;
        reinterpret_cast<uint4*>(h0)[t] = {ex, ex + c.x, ex + s01, ex + s01 + c.z};
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            if (count == MAX_K || idx < count) sc.buf0[h0[ds[j]] + loc[j]] = vals[j];
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            vals[j] = (count == MAX_K || idx < count) ? sc.buf0[idx] : 0u;
        }
    }

    // PASS 1: stable per-warp 9-bit ballot (bits 11..19).
    {
        #pragma unroll
        for (uint32_t i = lane; i < 512u; i += 32u) my_h[i] = 0u;
        __syncwarp();
        uint32_t ds[IPT], loc[IPT];
        if (count == MAX_K) {
            #pragma unroll
            for (uint32_t j = 0u; j < IPT; ++j) {
                const uint32_t d = (vals[j] >> 11) & 511u;
                ds[j] = d;
                uint32_t eq = 0xffffffffu;
                #pragma unroll
                for (uint32_t b = 0u; b < 9u; ++b) {
                    const uint32_t bm = __ballot_sync(0xffffffffu, (d >> b) & 1u);
                    eq &= ((d >> b) & 1u) ? bm : ~bm;
                }
                const uint32_t rk = uint32_t(__popc(eq & lm));
                const uint32_t pv = my_h[d];
                loc[j] = pv + rk;
                __syncwarp();
                if (rk == 0u) my_h[d] = uint16_t(pv + uint32_t(__popc(eq)));
                __syncwarp();
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < IPT; ++j) {
                const uint32_t idx = (warp * IPT + j) * 32u + lane;
                const bool active = idx < count;
                const uint32_t d = (vals[j] >> 11) & 511u;
                ds[j] = d;
                uint32_t eq = __ballot_sync(0xffffffffu, active);
                #pragma unroll
                for (uint32_t b = 0u; b < 9u; ++b) {
                    const uint32_t bm = __ballot_sync(0xffffffffu, active && ((d >> b) & 1u));
                    eq &= ((d >> b) & 1u) ? bm : ~bm;
                }
                const uint32_t rk = uint32_t(__popc(eq & lm));
                const uint32_t pv = active ? my_h[d] : 0u;
                loc[j] = pv + rk;
                __syncwarp();
                if (active && rk == 0u) my_h[d] = uint16_t(pv + uint32_t(__popc(eq)));
                __syncwarp();
            }
        }
        __syncthreads();
        uint32_t cs_p[WARPS / 2u];
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t p = 0u; p < WARPS / 2u; ++p) {
            const uint32_t c0 = sc.wh[(2u * p) * 512u + t];
            const uint32_t c1 = sc.wh[(2u * p + 1u) * 512u + t];
            cs_p[p] = c0 | (c1 << 16);
            tot += c0 + c1;
        }
        uint32_t inc = tot;
        #pragma unroll
        for (uint32_t o = 1u; o < 32u; o <<= 1) {
            const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += p;
        }
        if (lane == 31u) sc.wsum[warp] = inc;
        __syncthreads();
        const uint32_t wv1 = lane < WARPS ? sc.wsum[lane] : 0u;
        uint32_t cur = __reduce_add_sync(0xffffffffu, lane < warp ? wv1 : 0u) + inc - tot;
        #pragma unroll
        for (uint32_t p = 0u; p < WARPS / 2u; ++p) {
            const uint32_t pk = cs_p[p];
            sc.wh[(2u * p) * 512u + t] = uint16_t(cur);
            cur += pk & 0xffffu;
            sc.wh[(2u * p + 1u) * 512u + t] = uint16_t(cur);
            cur += pk >> 16;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            if (count == MAX_K || idx < count) sc.buf1[my_h[ds[j]] + loc[j]] = vals[j];
        }
        __syncthreads();
    }
    const uint32_t* final_buf = sc.buf1;

    // PASS 2 (only for N > 1,048,576): stable per-warp 5-bit match (bits 20..24, covers up to 32M).
    if (need_pass2) {
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            vals[j] = (count == MAX_K || idx < count) ? sc.buf1[idx] : 0u;
        }
        uint16_t* my_h2 = sc.wh + warp * 32u;
        my_h2[lane] = 0u;
        __syncwarp();
        uint32_t ds[IPT], loc[IPT];
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            const bool active = idx < count;
            const uint32_t d = (vals[j] >> 20) & 31u;
            ds[j] = d;
            const uint32_t m = __match_any_sync(0xffffffffu, active ? d : 0xffffffffu);
            const uint32_t eq = active ? m : 0u;
            const uint32_t rk = uint32_t(__popc(eq & lm));
            const uint32_t pv = active ? my_h2[d] : 0u;
            loc[j] = pv + rk;
            __syncwarp();
            if (active && rk == 0u) my_h2[d] = uint16_t(pv + uint32_t(__popc(eq)));
            __syncwarp();
        }
        __syncthreads();
        if (warp == 0u) {
            uint32_t cs_p[WARPS / 2u];
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < WARPS / 2u; ++p) {
                const uint32_t c0 = sc.wh[(2u * p) * 32u + lane];
                const uint32_t c1 = sc.wh[(2u * p + 1u) * 32u + lane];
                cs_p[p] = c0 | (c1 << 16);
                tot += c0 + c1;
            }
            uint32_t inc = tot;
            #pragma unroll
            for (uint32_t o = 1u; o < 32u; o <<= 1) {
                const uint32_t p = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += p;
            }
            uint32_t cur = inc - tot;
            #pragma unroll
            for (uint32_t p = 0u; p < WARPS / 2u; ++p) {
                const uint32_t pk = cs_p[p];
                sc.wh[(2u * p) * 32u + lane] = uint16_t(cur);
                cur += pk & 0xffffu;
                sc.wh[(2u * p + 1u) * 32u + lane] = uint16_t(cur);
                cur += pk >> 16;
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t idx = (warp * IPT + j) * 32u + lane;
            if (count == MAX_K || idx < count) sc.buf0[my_h2[ds[j]] + loc[j]] = vals[j];
        }
        __syncthreads();
        final_buf = sc.buf0;
    }
    store_sorted_indices_vec4<THREADS, Index>(final_buf, count, out, offset);
}

}  // namespace topk_select_fp32
