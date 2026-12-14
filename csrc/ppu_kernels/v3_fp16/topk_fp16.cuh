#pragma once

#include <cstdint>
#include <hggc_runtime.h>

#include "ppu_kernels/bit_utils.cuh"
#include "ppu_kernels/utils.cuh"
#include "ppu_kernels/v3_fp16/topk_fp16.h"

namespace topk_select_fp16 {

constexpr int32_t kTopkFp16FixupSentinel = -2;
constexpr uint32_t kCandCap = 768u;
constexpr uint32_t kPadNegInf = 0xfc00fc00u;

// Branch-free FP16 order key: NaN is canonicalized to -Inf (0xfc00 -> key 0x03ff),
// and -0 (0x8000 -> 0x7fff) ranks just below +0 (0x0000 -> 0x8000).
// All normalized keys lie in [0x03ff, 0xfc00], leaving 0x0000 (padding),
// 0xfffe (latest), and 0xffff / 0xffffffffu (empty-slot sentinel) disjoint.
__device__ __forceinline__ uint32_t sanitize_fp16_bits(uint32_t bits) {
    return ((bits & 0x7fffu) > 0x7c00u) ? 0xfc00u : (bits & 0xffffu);
}
__device__ __forceinline__ uint32_t sanitize_fp16x2_bits(uint32_t packed) {
    // SWAR NaN check per 16-bit lane: |x| > 0x7c00 iff (|x| + 0x03ff) sets bit 15.
    const uint32_t nan_hi = ((packed & 0x7fff7fffu) + 0x03ff03ffu) & 0x80008000u;
    if (nan_hi) {
        if (nan_hi & 0x00008000u) packed = (packed & 0xffff0000u) | 0xfc00u;
        if (nan_hi & 0x80000000u) packed = (packed & 0x0000ffffu) | 0xfc000000u;
    }
    return packed;
}
__device__ __forceinline__ uint32_t fp16_order_key(uint32_t bits) {
    bits = sanitize_fp16_bits(bits);
    return (bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u)) & 0xffffu;
}
__device__ __forceinline__ uint32_t fp16_order_key2(uint32_t packed) {
    return topk_select_common::distort_x2(sanitize_fp16x2_bits(packed));
}
__device__ __forceinline__ uint32_t key_to_fp16_bits(uint32_t key) {
    return (key ^ ((key & 0x8000u) ? 0x8000u : 0xffffu)) & 0xffffu;
}
__device__ __forceinline__ uint32_t pack_key_id(uint32_t key, uint32_t id) {
    return (key << 16) | (0xffffu - id);
}

// Pack (max_of_8_key << 16) | min_of_8_key into one uint32_t sample key.
__device__ __forceinline__ uint32_t sample_max_min_key(const uint4& r) {
    const uint32_t k0 = fp16_order_key2(r.x), k1 = fp16_order_key2(r.y);
    const uint32_t k2 = fp16_order_key2(r.z), k3 = fp16_order_key2(r.w);
    const uint32_t mx = max(max(max(k0 & 0xffffu, k0 >> 16), max(k1 & 0xffffu, k1 >> 16)),
                            max(max(k2 & 0xffffu, k2 >> 16), max(k3 & 0xffffu, k3 >> 16)));
    const uint32_t mn = min(min(min(k0 & 0xffffu, k0 >> 16), min(k1 & 0xffffu, k1 >> 16)),
                            min(min(k2 & 0xffffu, k2 >> 16), min(k3 & 0xffffu, k3 >> 16)));
    return (mx << 16) | mn;
}

template <int N>
__device__ __forceinline__ uint4 select_u4(const uint4* arr, uint32_t idx) {
    uint4 res = arr[0];
#pragma unroll
    for (int i = 1; i < N; ++i) {
        if (idx == static_cast<uint32_t>(i)) res = arr[i];
    }
    return res;
}

__device__ __forceinline__ uint32_t extract_u16(const uint4& r, uint32_t j) {
    const uint32_t w = (j < 2u) ? r.x : ((j < 4u) ? r.y : ((j < 6u) ? r.z : r.w));
    return (w >> ((j & 1u) * 16u)) & 0xffffu;
}

// Hardware ordered ppu.setp.gt.f16x2 comparison producing an 8-bit hit mask for 1 uint4 (8 FP16s).
// Ordered gt returns false for any NaN lane, matching NaN -> -Inf canonicalization with zero extra ops.
__device__ __forceinline__ uint32_t gt_mask_u4_f16x2(const uint4& raw, uint32_t thresh_x2) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t hits = 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t pm;
        asm volatile(
            "{\n.reg .pred p0, p1;\n.reg .b32 b0, b1;\n"
            "ppu.setp.gt.f16x2 p0|p1, %1, %2;\n"
            "ppu.selp.b32 b0, %3, 0, p0;\n"
            "ppu.selp.b32 b1, %4, 0, p1;\n"
            "ppu.or.b32 %0, b0, b1;\n}\n"
            : "=r"(pm) : "r"(words[w]), "r"(thresh_x2), "r"(1u << (w * 2)), "r"(1u << (w * 2 + 1)));
        hits |= pm;
    }
    return hits;
}

struct BlockPrefixResult { uint32_t exclusive, total; };

template <int NumWarps>
__device__ __forceinline__ BlockPrefixResult block_prefix(uint32_t* warp_sums, uint32_t val) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t exc = warp_level_exclusive_prefix_sum(val);
    if (lane == 31u) warp_sums[warp] = exc + val;
    __syncthreads();
    uint32_t warp_exc = 0u, total = 0u;
#pragma unroll
    for (int w = 0; w < NumWarps; ++w) {
        if (w < static_cast<int>(warp)) warp_exc += warp_sums[w];
        total += warp_sums[w];
    }
    return {warp_exc + exc, total};
}

struct RowSpan {
    const uint16_t* int_ptr;
    const uint16_t* aligned_base;
    int int_begin, int_len, lead, first_full, last_full, num_full, total_vecs;
};

__device__ __forceinline__ RowSpan make_row_span(const uint16_t* row_in, uint32_t force_begin, uint32_t tail_start) {
    const int int_begin = static_cast<int>(force_begin);
    const int int_len = static_cast<int>(tail_start - force_begin);
    const uint16_t* int_ptr = row_in + int_begin;
    const int lead = static_cast<int>((reinterpret_cast<uintptr_t>(int_ptr) & 15u) >> 1);
    const int first_full = (lead > 0) ? 1 : 0;
    const int last_full = (int_len + lead) >> 3;
    return {int_ptr, int_ptr - lead, int_begin, int_len, lead, first_full, last_full,
            last_full - first_full, (int_len + lead + 7) >> 3};
}

__device__ __forceinline__ uint32_t load_row_nvp(
    const int32_t* __restrict__ valid, uint32_t row, uint32_t blocks, uint32_t valid_capacity) {
    const int32_t raw = valid ? __ldg(valid + row) : static_cast<int32_t>(valid_capacity);
    return raw <= 0 ? 0u : min(static_cast<uint32_t>(raw), min(valid_capacity, blocks));
}

template <int Threads>
__device__ __forceinline__ void load_forced_window(
    const uint16_t* __restrict__ row_in, uint32_t* __restrict__ smem_packed,
    uint32_t force_begin, uint32_t force_end, uint32_t nvp, uint32_t tid) {
    for (uint32_t i = tid; i < force_begin; i += Threads) {
        smem_packed[i] = pack_key_id(fp16_order_key(__ldg(row_in + i)), i);
    }
    const uint32_t tail_start = nvp - force_end;
    for (uint32_t i = tid; i < force_end; i += Threads) {
        const uint32_t id = tail_start + i;
        smem_packed[force_begin + i] = pack_key_id(fp16_order_key(__ldg(row_in + id)), id);
    }
}

// =============================================================================
// Unified Warp & Ping-Pong Block Bitonic Sorts (32 / 64 / 128 / 256 keys)
// =============================================================================
template <int Slots>
__device__ __forceinline__ void warp_bitonic_merge(uint32_t* keys, uint32_t lane, bool asc) {
#pragma unroll
    for (int j = Slots * 16; j > 0; j >>= 1) {
        uint32_t prev[Slots];
#pragma unroll
        for (int s = 0; s < Slots; ++s) prev[s] = keys[s];
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            const int pos = static_cast<int>(lane) + s * 32;
            const uint32_t p = (j < 32) ? __shfl_xor_sync(0xffffffffu, prev[s], j) : prev[s ^ (j >> 5)];
            keys[s] = (((pos & j) == 0) == asc) ? min(prev[s], p) : max(prev[s], p);
        }
    }
}

template <int Slots>
__device__ __forceinline__ void warp_bitonic_sort(uint32_t* keys, uint32_t lane, bool final_asc) {
    constexpr int kN = Slots * 32;
#pragma unroll
    for (int k = 2; k <= kN; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t prev[Slots];
#pragma unroll
            for (int s = 0; s < Slots; ++s) prev[s] = keys[s];
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                const int pos = static_cast<int>(lane) + s * 32;
                const uint32_t p = (j < 32) ? __shfl_xor_sync(0xffffffffu, prev[s], j) : prev[s ^ (j >> 5)];
                const bool asc = (k == kN) ? final_asc : ((pos & k) == 0);
                keys[s] = (((pos & j) == 0) == asc) ? min(prev[s], p) : max(prev[s], p);
            }
        }
    }
}

// Ping-pong block sort: writes ascending result to the non-read buffer `cur` (zero extra barrier) and returns it.
template <int N, int Threads>
__device__ __forceinline__ uint32_t* block_bitonic_sort_asc(
    uint32_t* __restrict__ buf0, uint32_t* __restrict__ buf1, uint32_t* keys) {
    constexpr int kWarps = Threads / 32;
    constexpr int kSlots = N / Threads;
    constexpr uint32_t kWarpN = static_cast<uint32_t>(kSlots * 32);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;

    warp_bitonic_sort<kSlots>(keys, lane, (warp & 1u) == 0u);
    uint32_t* cur = buf0;
    uint32_t* nxt = buf1;
#pragma unroll
    for (int wk = 2; wk <= kWarps; wk <<= 1) {
        const bool asc = (wk == kWarps) ? true : ((warp & wk) == 0u);
#pragma unroll
        for (int wj = wk >> 1; wj >= 1; wj >>= 1) {
#pragma unroll
            for (int s = 0; s < kSlots; ++s) cur[warp * kWarpN + lane + s * 32u] = keys[s];
            __syncthreads();
            const uint32_t ob = (warp ^ static_cast<uint32_t>(wj)) * kWarpN + lane;
            const bool lower = ((warp & static_cast<uint32_t>(wj)) == 0u);
#pragma unroll
            for (int s = 0; s < kSlots; ++s) {
                const uint32_t p = cur[ob + s * 32u];
                keys[s] = (lower == asc) ? min(keys[s], p) : max(keys[s], p);
            }
            uint32_t* tmp = cur; cur = nxt; nxt = tmp;
        }
        warp_bitonic_merge<kSlots>(keys, lane, asc);
    }
#pragma unroll
    for (int s = 0; s < kSlots; ++s) cur[warp * kWarpN + lane + s * 32u] = keys[s];
    __syncthreads();
    return cur;
}

// Unified candidate folding sort for 32 / 64 / 128 / 256 threads; returns pointer to ascending top rem_topk.
template <int Threads>
__device__ __forceinline__ const uint32_t* sort_candidates_block(
    uint32_t* __restrict__ smem_buf, uint32_t* __restrict__ smem_sort1, uint32_t cand_cnt, uint32_t rem_topk) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if constexpr (Threads == 32) {
        __syncwarp();
        if (cand_cnt <= 128u) {
            uint32_t ck[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) ck[s] = (lane + s * 32u < cand_cnt) ? smem_buf[lane + s * 32u] : 0u;
            warp_bitonic_sort<4>(ck, lane, true);
#pragma unroll
            for (int s = 0; s < 4; ++s) smem_buf[lane + s * 32u] = ck[s];
            __syncwarp();
            return smem_buf + (128u - rem_topk);
        }
        uint32_t ck[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) ck[s] = (lane + s * 32u < cand_cnt) ? smem_buf[lane + s * 32u] : 0u;
        warp_bitonic_sort<8>(ck, lane, true);
        for (uint32_t base = 256u; base < cand_cnt; base += 128u) {
#pragma unroll
            for (int s = 0; s < 4; ++s) ck[s] = (base + lane + s * 32u < cand_cnt) ? smem_buf[base + lane + s * 32u] : 0u;
            warp_bitonic_sort<8>(ck, lane, true);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) smem_buf[lane + s * 32u] = ck[s];
        __syncwarp();
        return smem_buf + (256u - rem_topk);
    } else {
        if constexpr (Threads <= 128) {
            if (cand_cnt <= 128u) {
                constexpr int kS = 128 / Threads;
                constexpr uint32_t kWN = static_cast<uint32_t>(kS * 32);
                uint32_t sk[kS];
#pragma unroll
                for (int s = 0; s < kS; ++s) {
                    const uint32_t p = warp * kWN + lane + s * 32u;
                    sk[s] = p < cand_cnt ? smem_buf[p] : 0u;
                }
                __syncthreads();
                const uint32_t* out = block_bitonic_sort_asc<128, Threads>(smem_buf, smem_sort1, sk);
                return out + (128u - rem_topk);
            }
        }
        constexpr int kS = 256 / Threads;
        constexpr uint32_t kWN = static_cast<uint32_t>(kS * 32);
        constexpr uint32_t kHalfWarps = (Threads / 32) / 2;
        uint32_t sk[kS];
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            const uint32_t p = warp * kWN + lane + s * 32u;
            sk[s] = p < cand_cnt ? smem_buf[p] : 0u;
        }
        __syncthreads();
        const uint32_t* out = block_bitonic_sort_asc<256, Threads>(smem_buf, smem_sort1, sk);
        for (uint32_t base = 256u; base < cand_cnt; base += 128u) {
            if (warp < kHalfWarps) {
#pragma unroll
                for (int s = 0; s < kS; ++s) {
                    const uint32_t p = base + warp * kWN + lane + s * 32u;
                    sk[s] = p < cand_cnt ? smem_buf[p] : 0u;
                }
            }
            __syncthreads();
            out = block_bitonic_sort_asc<256, Threads>(smem_buf, smem_sort1, sk);
        }
        return out + (256u - rem_topk);
    }
}

// =============================================================================
// Zero-GMEM-Read Preordering, Fused Merge-Emit & Common Row Setup
// =============================================================================
template <uint32_t MaxTopK>
__device__ __forceinline__ void emit_preordered_from_packed(
    const uint32_t* __restrict__ smem_packed, int32_t* __restrict__ row_out,
    uint32_t topk, uint32_t nvp, bool latest_is_row_end) {
    if (threadIdx.x >= 32) return;
    const uint32_t lane = threadIdx.x;
    constexpr int kSlots = MaxTopK <= 32 ? 1 : (MaxTopK <= 64 ? 2 : 4);
    uint32_t keys[kSlots];
#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        const uint32_t pos = lane + s * 32u;
        keys[s] = pos < topk ? smem_packed[pos] : 0xffffffffu;
    }

    uint32_t latest = nvp - 1u;
    if (!latest_is_row_end) {
        int max_id = -1;
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            if (keys[s] != 0xffffffffu) max_id = max(max_id, static_cast<int>(0xffffu - (keys[s] & 0xffffu)));
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) max_id = max(max_id, __shfl_xor_sync(0xffffffffu, max_id, d));
        latest = static_cast<uint32_t>(max_id);
    }

    const uint32_t latest_inv = 0xffffu - latest;
#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        if (keys[s] != 0xffffffffu && (keys[s] & 0xffffu) == latest_inv) keys[s] = (0xfffeu << 16) | latest_inv;
    }
    warp_bitonic_sort<kSlots>(keys, lane, true);

#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        const uint32_t pos = lane + s * 32u;
        if (pos < topk) row_out[pos] = (keys[s] == 0xffffffffu) ? -1 : static_cast<int32_t>(0xffffu - (keys[s] & 0xffffu));
    }
}

template <typename ReadFn>
__device__ __forceinline__ uint32_t lower_bound_fn(ReadFn read, uint32_t n, uint32_t v) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (read(mid) < v) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

template <uint32_t MaxTopK, int Threads>
__device__ __forceinline__ void emit_fused_merge(
    const uint32_t* __restrict__ sorted_int, uint32_t* __restrict__ smem_forced,
    int32_t* __restrict__ row_out, uint32_t topk, uint32_t rem_topk,
    uint32_t forced_count, uint32_t nvp, bool force_end_gt0) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u;

    if (forced_count <= 32u) {
        if (tid < 32u) {
            if (!force_end_gt0) {
                uint32_t best = 0xffffffffu;
                constexpr int kScanSlots = (MaxTopK + 31u) / 32u;
#pragma unroll
                for (int s = 0; s < kScanSlots; ++s) {
                    const uint32_t idx = lane + static_cast<uint32_t>(s) * 32u;
                    if (idx < rem_topk) best = min(best, ((sorted_int[idx] & 0xffffu) << 8) | idx);
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, d));
                if (lane == 0u) smem_forced[forced_count] = best & 0xffu;
            }
            if (forced_count > 1u || force_end_gt0) {
                uint32_t fk = (lane < forced_count) ? smem_forced[lane] : 0xffffffffu;
                const uint32_t latest_inv = 0xffffu - (nvp - 1u);
                if (force_end_gt0 && lane < forced_count && (fk & 0xffffu) == latest_inv) fk = (0xfffeu << 16) | latest_inv;
                warp_bitonic_sort<1>(&fk, lane, true);
                if (lane < forced_count) smem_forced[lane] = fk;
            }
        }
        if constexpr (Threads == 32) __syncwarp(); else __syncthreads();

        const uint32_t max_idx = force_end_gt0 ? rem_topk : smem_forced[forced_count];
        if (!force_end_gt0 && forced_count == 0u) {
            for (uint32_t i = tid; i < rem_topk; i += Threads) {
                const uint32_t dst = (i == max_idx) ? (topk - 1u) : (i - (i > max_idx ? 1u : 0u));
                row_out[dst] = static_cast<int32_t>(0xffffu - (sorted_int[i] & 0xffffu));
            }
            return;
        }
        if (!force_end_gt0 && tid == 0u) row_out[topk - 1u] = static_cast<int32_t>(0xffffu - (sorted_int[max_idx] & 0xffffu));

        const uint32_t eff_rem = force_end_gt0 ? rem_topk : (rem_topk - 1u);
        auto read_int = [&](uint32_t idx) { return sorted_int[idx < max_idx ? idx : (idx + 1u)]; };
        auto read_frc = [&](uint32_t idx) { return smem_forced[idx]; };
        for (uint32_t i = tid; i < eff_rem; i += Threads) {
            const uint32_t v = read_int(i);
            row_out[i + lower_bound_fn(read_frc, forced_count, v)] = static_cast<int32_t>(0xffffu - (v & 0xffffu));
        }
        for (uint32_t j = tid; j < forced_count; j += Threads) {
            const uint32_t v = smem_forced[j];
            row_out[j + lower_bound_fn(read_int, eff_rem, v)] = static_cast<int32_t>(0xffffu - (v & 0xffffu));
        }
        return;
    }

    if constexpr (MaxTopK > 32u) {
        for (uint32_t i = tid; i < rem_topk; i += Threads) smem_forced[forced_count + i] = sorted_int[i];
        if constexpr (Threads == 32) __syncwarp(); else __syncthreads();
        emit_preordered_from_packed<MaxTopK>(smem_forced, row_out, topk, nvp, force_end_gt0);
    }
}

// Common row entry: computes nvp, writes output_length, handles nvp <= topk and rem_topk == 0.
// Returns true if the row is already complete.
template <uint32_t MaxTopK, int Threads>
__device__ __forceinline__ bool prepare_row(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t row, uint32_t blocks, uint32_t topk, uint32_t force_begin, uint32_t force_end,
    uint32_t valid_capacity, uint32_t* __restrict__ smem_packed, uint32_t* __restrict__ zero_scalar,
    uint32_t& nvp, const uint16_t*& row_in, int32_t*& row_out) {
    const uint32_t tid = threadIdx.x;
    nvp = load_row_nvp(valid, row, blocks, valid_capacity);
    if (tid == 0u) {
        if (output_length) output_length[row] = static_cast<int32_t>(min(nvp, topk));
        if (zero_scalar) *zero_scalar = 0u;
    }
    row_out = out + static_cast<size_t>(row) * topk;
    if (nvp <= topk) {
        for (uint32_t i = tid; i < topk; i += Threads) row_out[i] = i < nvp ? static_cast<int32_t>(i) : -1;
        return true;
    }
    row_in = in + static_cast<size_t>(row) * blocks;
    load_forced_window<Threads>(row_in, smem_packed, force_begin, force_end, nvp, tid);
    if (topk == force_begin + force_end) {
        if constexpr (Threads == 32) __syncwarp(); else __syncthreads();
        emit_preordered_from_packed<MaxTopK>(smem_packed, row_out, topk, nvp, force_end > 0u);
        return true;
    }
    return false;
}

__device__ __forceinline__ uint4 load_span_vec_keys(const RowSpan& sp, int vec_idx) {
    const int first_rel = vec_idx * 8 - sp.lead;
    if (first_rel >= 0 && first_rel + 8 <= sp.int_len) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(sp.aligned_base) + vec_idx);
        return make_uint4(fp16_order_key2(raw.x), fp16_order_key2(raw.y), fp16_order_key2(raw.z), fp16_order_key2(raw.w));
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rel = first_rel + j;
        if (rel >= 0 && rel < sp.int_len) w[j >> 1] |= fp16_order_key(__ldg(sp.int_ptr + rel)) << ((j & 1) * 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int Threads>
__device__ __forceinline__ void emit_ordered_ties(
    const RowSpan& sp, int num_chunks, uint32_t key_eq,
    uint32_t* __restrict__ smem_packed, uint32_t packed_base, uint32_t eq_quota,
    uint32_t* __restrict__ smem_warp_cnt) {
    constexpr int kNumWarps = Threads / 32;
    const uint32_t tid = threadIdx.x;
    uint32_t eq_emitted = 0u;
    for (int c = 0; c < num_chunks && eq_emitted < eq_quota; ++c) {
        const int vec_idx = c * Threads + static_cast<int>(tid);
        uint32_t eq_mask = 0u, my_eq = 0u;
        if (vec_idx < sp.total_vecs) {
            const uint4 v = load_span_vec_keys(sp, vec_idx);
            const int first_rel = vec_idx * 8 - sp.lead;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rel = first_rel + j;
                if (static_cast<uint32_t>(rel) < static_cast<uint32_t>(sp.int_len) && extract_u16(v, j) == key_eq) {
                    eq_mask |= (1u << j); ++my_eq;
                }
            }
        }
        if (__syncthreads_or(my_eq > 0u)) {
            const auto pref = block_prefix<kNumWarps>(smem_warp_cnt, my_eq);
            if (my_eq > 0u && eq_emitted + pref.exclusive < eq_quota) {
                const int first_rel = vec_idx * 8 - sp.lead;
                uint32_t rank = eq_emitted + pref.exclusive;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((eq_mask & (1u << j)) && rank < eq_quota) {
                        smem_packed[packed_base + rank] = pack_key_id(key_eq, static_cast<uint32_t>(sp.int_begin + first_rel + j));
                        ++rank;
                    }
                }
            }
            eq_emitted += pref.total;
        }
    }
}

// =============================================================================
// Identity & Direct 1-Warp Short-Row Kernels (cap <= 256)
// =============================================================================
__global__ void topk_fp16_identity_kernel(
    int32_t* __restrict__ out, const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk, uint32_t valid_capacity) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t nvp = load_row_nvp(valid, row, blocks, valid_capacity);
    const uint32_t count = min(nvp, topk);
    if (threadIdx.x == 0 && output_length) output_length[row] = static_cast<int32_t>(count);
    int32_t* row_out = out + static_cast<size_t>(row) * topk;
    for (uint32_t i = threadIdx.x; i < topk; i += blockDim.x) row_out[i] = i < count ? static_cast<int32_t>(i) : -1;
}

template <uint32_t MaxTopK>
__global__ void __launch_bounds__(32, 32)
topk_fp16_short_1warp_kernel(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk,
    uint32_t force_begin, uint32_t force_end, uint32_t valid_capacity) {
    static_assert(MaxTopK <= kMaxTopkFp16);
    __shared__ uint32_t smem_packed[MaxTopK];
    const uint32_t row = blockIdx.x;
    if (row >= rows || topk == 0u) return;

    uint32_t nvp; const uint16_t* row_in; int32_t* row_out;
    if (prepare_row<MaxTopK, 32>(in, out, valid, output_length, row, blocks, topk, force_begin, force_end,
                                 valid_capacity, smem_packed, nullptr, nvp, row_in, row_out)) return;
    const uint32_t lane = threadIdx.x, forced_count = force_begin + force_end, rem_topk = topk - forced_count;
    const uint32_t int_begin = force_begin, int_len = (nvp - force_end) - force_begin;
    auto solve = [&]<int Slots>() {
        uint32_t ck[Slots];
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            const uint32_t rel = lane + s * 32u;
            ck[s] = rel < int_len ? pack_key_id(fp16_order_key(__ldg(row_in + int_begin + rel)), int_begin + rel) : 0u;
        }
        warp_bitonic_sort<Slots>(ck, lane, true);
        const uint32_t start = static_cast<uint32_t>(Slots * 32) - rem_topk;
#pragma unroll
        for (int s = 0; s < Slots; ++s) if (lane + s * 32u >= start) smem_packed[forced_count + (lane + s * 32u - start)] = ck[s];
    };
    if (int_len <= 128u) solve.template operator()<4>(); else solve.template operator()<8>();
    __syncwarp();
    emit_preordered_from_packed<MaxTopK>(smem_packed, row_out, topk, nvp, force_end > 0u);
}

// =============================================================================
// Register-Cached 1-Pass Exact Kernel (256 < cap <= 3064, pigeonhole-guaranteed 0 fixup)
// =============================================================================
template <uint32_t MaxTopK, int Threads, int Vecs>
__global__ void __launch_bounds__(Threads, Threads == 64 ? 16 : 8)
topk_fp16_regcache_kernel(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk,
    uint32_t force_begin, uint32_t force_end, uint32_t valid_capacity) {
    static_assert(MaxTopK <= kMaxTopkFp16 && (Threads == 64 || Threads == 128));
    constexpr bool kUse128 = (Threads == 128 && Vecs == 3 && MaxTopK <= 32) || (Threads == 64 && Vecs == 2 && MaxTopK <= 64);
    constexpr int kSlotsN = kUse128 ? 128 : 256;
    constexpr int kTopPerThread = kSlotsN / Threads;
    constexpr uint32_t kBufCap = (Vecs == 3) ? 768u : 512u;

    __shared__ alignas(16) uint32_t buf0[kBufCap];
    __shared__ alignas(16) uint32_t buf1[256];
    __shared__ uint32_t smem_packed[MaxTopK];
    __shared__ uint32_t smem_cnt;
    __shared__ uint32_t smem_warp_cnt[Threads / 32];

    const uint32_t row = blockIdx.x;
    if (row >= rows || topk == 0u) return;
    uint32_t nvp; const uint16_t* row_in; int32_t* row_out;
    if (prepare_row<MaxTopK, Threads>(in, out, valid, output_length, row, blocks, topk, force_begin, force_end,
                                      valid_capacity, smem_packed, &smem_cnt, nvp, row_in, row_out)) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t forced_count = force_begin + force_end, rem_topk = topk - forced_count;
    const RowSpan sp = make_row_span(row_in, force_begin, nvp - force_end);

    uint4 rvec[Vecs];
    uint32_t topv[kTopPerThread];
#pragma unroll
    for (int s = 0; s < kTopPerThread; ++s) topv[s] = 0u;

#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int vi = v * Threads + static_cast<int>(tid);
        const int first_rel = vi * 8 - sp.lead;
        if (vi < sp.total_vecs && first_rel >= 0 && first_rel + 8 <= sp.int_len) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(sp.aligned_base) + vi);
            rvec[v] = raw;
            const uint32_t k0 = fp16_order_key2(raw.x), k1 = fp16_order_key2(raw.y);
            const uint32_t k2 = fp16_order_key2(raw.z), k3 = fp16_order_key2(raw.w);
            const uint32_t m0 = max(k0 & 0xffffu, k0 >> 16), m1 = max(k1 & 0xffffu, k1 >> 16);
            const uint32_t m2 = max(k2 & 0xffffu, k2 >> 16), m3 = max(k3 & 0xffffu, k3 >> 16);
            if constexpr (Threads == 64 && Vecs == 2) {
                if constexpr (kUse128) topv[v] = max(max(m0, m1), max(m2, m3));
                else { topv[v * 2] = max(m0, m1); topv[v * 2 + 1] = max(m2, m3); }
            } else if constexpr (kTopPerThread == 1) {
                topv[0] = max(topv[0], max(max(m0, m1), max(m2, m3)));
            } else if constexpr (kTopPerThread == 2) {
                topv[0] = max(topv[0], max(m0, m1)); topv[1] = max(topv[1], max(m2, m3));
            } else {
                topv[0] = max(topv[0], m0); topv[1] = max(topv[1], m1);
                topv[2] = max(topv[2], m2); topv[3] = max(topv[3], m3);
            }
        } else if (vi < sp.total_vecs) {
            uint16_t tmp[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rel = first_rel + j;
                if (rel >= 0 && rel < sp.int_len) {
                    const uint16_t b = __ldg(sp.int_ptr + rel);
                    tmp[j] = b;
                    const uint32_t k = fp16_order_key(b);
                    const int slot = (Threads == 64 && Vecs == 2)
                        ? (kUse128 ? v : (v * 2 + (j >> 2)))
                        : ((kTopPerThread == 1) ? 0 : ((kTopPerThread == 4) ? (j >> 1) : (j >> 2)));
                    topv[slot] = max(topv[slot], k);
                } else {
                    tmp[j] = 0xfc00u;
                }
            }
            rvec[v] = make_uint4(
                static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
                static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16),
                static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16),
                static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16));
        } else {
            rvec[v] = make_uint4(kPadNegInf, kPadNegInf, kPadNegInf, kPadNegInf);
        }
    }

    const uint32_t* sorted_topv = block_bitonic_sort_asc<kSlotsN, Threads>(buf0, buf1, topv);
    const uint32_t lb = sorted_topv[static_cast<uint32_t>(kSlotsN) - rem_topk];
    __syncthreads();

    const uint32_t lb_bits = key_to_fp16_bits((lb == 0x7fffu) ? 0x7ffeu : lb);
    const uint32_t thresh_x2 = lb_bits | (lb_bits << 16);

#pragma unroll
    for (int vbase = 0; vbase < Vecs; vbase += 4) {
        uint32_t hmask = 0u;
#pragma unroll
        for (int dv = 0; dv < 4; ++dv) {
            const int v = vbase + dv;
            if (v < Vecs) {
                const int vi = v * Threads + static_cast<int>(tid);
                uint32_t h = (vi < sp.total_vecs) ? ((lb == 0u) ? 0xffu : gt_mask_u4_f16x2(rvec[v], thresh_x2)) : 0u;
                const int first_rel = vi * 8 - sp.lead;
                if (h != 0u && (first_rel < 0 || first_rel + 8 > sp.int_len || lb == 0x7fffu)) {
                    uint32_t clean = 0u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if ((h & (1u << j)) && static_cast<uint32_t>(first_rel + j) < static_cast<uint32_t>(sp.int_len) &&
                            fp16_order_key(extract_u16(rvec[v], j)) > lb) clean |= (1u << j);
                    }
                    h = clean;
                }
                hmask |= (h << (dv * 8));
            }
        }
        if (__ballot_sync(0xffffffffu, hmask != 0u) != 0u) {
            const uint32_t my_cnt = __popc(hmask);
            const uint32_t pref_exc = warp_level_exclusive_prefix_sum(my_cnt);
            const uint32_t warp_tot = __reduce_add_sync(0xffffffffu, my_cnt);
            uint32_t base_pos = 0u;
            if (lane == 0u) base_pos = atomicAdd(&smem_cnt, warp_tot);
            base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            uint32_t pos = base_pos + pref_exc;
            while (hmask) {
                const uint32_t bit = __ffs(hmask) - 1u;
                hmask &= (hmask - 1u);
                const int v = vbase + static_cast<int>(bit >> 3);
                const uint32_t j = bit & 7u;
                const int rel = (v * Threads + static_cast<int>(tid)) * 8 - sp.lead + static_cast<int>(j);
                const uint32_t k = fp16_order_key(extract_u16(select_u4<Vecs>(rvec, static_cast<uint32_t>(v)), j));
                if (pos < kBufCap) buf0[pos] = pack_key_id(k, static_cast<uint32_t>(sp.int_begin + rel));
                ++pos;
            }
        }
    }
    __syncthreads();

    const uint32_t gt_cnt = min(smem_cnt, kBufCap);
    if (gt_cnt >= rem_topk) {
        const uint32_t* sorted_int_out = sort_candidates_block<Threads>(buf0, buf1, gt_cnt, rem_topk);
        emit_fused_merge<MaxTopK, Threads>(sorted_int_out, smem_packed, row_out, topk, rem_topk, forced_count, nvp, force_end > 0u);
    } else {
        for (uint32_t i = tid; i < gt_cnt; i += Threads) smem_packed[forced_count + i] = buf0[i];
        emit_ordered_ties<Threads>(sp, Vecs, lb, smem_packed, forced_count + gt_cnt, rem_topk - gt_cnt, smem_warp_cnt);
        __syncthreads();
        emit_preordered_from_packed<MaxTopK>(smem_packed, row_out, topk, nvp, force_end > 0u);
    }
}

// =============================================================================
// Shared 1-Pass Sampled Selector (used by 32t 1-warp, 64t/128t sampled, and 256t decode)
// =============================================================================
template <int SampleCount, typename ReadSampleFn>
__device__ __forceinline__ void estimate_sample_pivot(
    const RowSpan& sp, uint32_t rem_topk, ReadSampleFn read_sample, uint32_t& piv_key, uint32_t& max_sample) {
    constexpr uint32_t kGroups = SampleCount / 8u;
    max_sample = read_sample(static_cast<uint32_t>(SampleCount - 1)) >> 16;
    const float fpc = sqrtf(1.0f - min(0.80f, static_cast<float>(SampleCount * 8u) / static_cast<float>(sp.int_len)));
    const uint32_t target_cand = (rem_topk <= 48u)
        ? (rem_topk + max(48u, static_cast<uint32_t>(76.0f * fpc + 0.5f)))
        : min(296u, rem_topk + max(72u, static_cast<uint32_t>(168.0f * fpc + 0.5f)));
    const float q = 1.0f - min(0.95f, static_cast<float>(target_cand) / static_cast<float>(sp.int_len));
    const float q4 = (q * q) * (q * q);
    const uint32_t srank = min(static_cast<uint32_t>(SampleCount - 1),
                               max(3u, static_cast<uint32_t>(static_cast<float>(SampleCount) * (1.0f - q4 * q4) + 0.5f)));
    piv_key = read_sample(static_cast<uint32_t>(SampleCount) - srank) >> 16;

    if (piv_key < max_sample && sp.num_full >= SampleCount && srank >= 6u &&
        (read_sample(static_cast<uint32_t>(SampleCount) - (srank >> 1)) & 0xffffu) > piv_key) {
        const uint32_t gspan = max(1u, static_cast<uint32_t>(sp.int_len) / (kGroups - 1u));
        const uint32_t min_corr = (rem_topk <= 48u)
            ? ((rem_topk + 7u) / 8u + 1u) : (((rem_topk + 16u + gspan - 1u) / gspan) * 8u + 2u);
        const uint32_t cs = max(min_corr, (srank + 3u) >> 2);
        if (cs < srank) {
            const uint32_t cp = read_sample(static_cast<uint32_t>(SampleCount) - cs) >> 16;
            if (cp > piv_key && cp < max_sample &&
                (read_sample(static_cast<uint32_t>(SampleCount) - cs + 1u) & 0xffffu) >= cp) piv_key = cp;
        }
    }
}

template <int Threads, int Depth>
__device__ __forceinline__ void prefetch_full_vecs(const RowSpan& sp, int vbase, bool all_full, uint4 (&pref)[Depth]) {
#pragma unroll
    for (int d = 0; d < Depth; ++d) {
        const int vi = vbase + d * Threads + static_cast<int>(threadIdx.x);
        pref[d] = (all_full || vi < sp.last_full)
            ? __ldg(reinterpret_cast<const uint4*>(sp.aligned_base) + vi)
            : make_uint4(kPadNegInf, kPadNegInf, kPadNegInf, kPadNegInf);
    }
}

template <int Threads, int Depth, int SampleCount>
__device__ __forceinline__ const uint32_t* sampled_select_fast_pass(
    const RowSpan& sp, uint32_t rem_topk,
    uint32_t* __restrict__ smem_buf, uint32_t* __restrict__ smem_sort1,
    uint32_t* __restrict__ smem_warp_cnt, uint32_t* __restrict__ smem_cnt_ptr) {
    constexpr int kNumWarps = Threads / 32;
    constexpr uint32_t kGroups = SampleCount / 8u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;

    uint32_t piv_key, max_sample;
    const uint32_t span = static_cast<uint32_t>(sp.num_full - 8);
    auto sample_one = [&](uint32_t s) -> uint32_t {
        const int sv = sp.first_full + static_cast<int>(((s >> 3) * span) / (kGroups - 1u)) + static_cast<int>(s & 7u);
        return sample_max_min_key(__ldg(reinterpret_cast<const uint4*>(sp.aligned_base) + sv));
    };
    if constexpr (Threads == 32) {
        static_assert(SampleCount == 128);
        uint32_t sk[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) sk[s] = sample_one(lane * 4u + static_cast<uint32_t>(s));
        warp_bitonic_sort<4>(sk, lane, true);
        auto read_sk = [&](uint32_t spos) -> uint32_t {
            const uint32_t slot = spos >> 5;
            const uint32_t pk = (slot == 0u) ? sk[0] : ((slot == 1u) ? sk[1] : ((slot == 2u) ? sk[2] : sk[3]));
            return __shfl_sync(0xffffffffu, pk, spos & 31u);
        };
        estimate_sample_pivot<128>(sp, rem_topk, read_sk, piv_key, max_sample);
    } else {
        constexpr int kS = SampleCount / Threads;
        uint32_t sk[kS];
#pragma unroll
        for (int s = 0; s < kS; ++s) sk[s] = sample_one(tid + static_cast<uint32_t>(s * Threads));
        const uint32_t* sorted_samples = block_bitonic_sort_asc<SampleCount, Threads>(smem_buf, smem_sort1, sk);
        estimate_sample_pivot<SampleCount>(sp, rem_topk, [&](uint32_t i) { return sorted_samples[i]; }, piv_key, max_sample);
        if constexpr (Threads == 256) __syncthreads();
    }

    // Path A: tie-heavy / constant / quantized rows (piv_key >= max_sample).
    if (piv_key >= max_sample) {
        const uint32_t max_bits = key_to_fp16_bits(max_sample), max_x2 = max_bits | (max_bits << 16);
        uint32_t any_gt = 0u, eq_collected = 0u;
        auto store_eq = [&](uint32_t rank, uint32_t id) {
            const uint32_t packed = pack_key_id(max_sample, id);
            smem_buf[(Threads == 32) ? (rem_topk - 1u - rank) : rank] = packed;
        };
        auto scan_scalar_edge = [&](int base_rel, uint32_t n) {
            if (n == 0u) return;
            if (tid < 32u) {
                bool is_eq = false;
                if (lane < n && base_rel + static_cast<int>(lane) < sp.int_len) {
                    const uint32_t k = fp16_order_key(__ldg(sp.int_ptr + base_rel + lane));
                    if (k > max_sample) any_gt = 1u; else if (k == max_sample) is_eq = true;
                }
                if (eq_collected < rem_topk) {
                    const uint32_t em = __ballot_sync(0xffffffffu, is_eq);
                    if (em) {
                        const uint32_t r = eq_collected + __popc(em & ((1u << lane) - 1u));
                        if (is_eq && r < rem_topk) store_eq(r, static_cast<uint32_t>(sp.int_begin + base_rel) + lane);
                        const uint32_t got = min(rem_topk, eq_collected + static_cast<uint32_t>(__popc(em)));
                        if constexpr (Threads == 32) eq_collected = got; else if (lane == 0u) *smem_cnt_ptr = got;
                    } else if constexpr (Threads > 32) { if (lane == 0u) *smem_cnt_ptr = eq_collected; }
                } else if constexpr (Threads > 32) { if (lane == 0u) *smem_cnt_ptr = eq_collected; }
            }
            if constexpr (Threads > 32) { __syncthreads(); eq_collected = *smem_cnt_ptr; }
        };

        if (sp.lead > 0) scan_scalar_edge(0, static_cast<uint32_t>(8 - sp.lead));
        for (int vbase = sp.first_full; vbase < sp.last_full; vbase += Depth * Threads) {
            uint4 pref[Depth];
            prefetch_full_vecs<Threads, Depth>(sp, vbase, (vbase + Depth * Threads) <= sp.last_full, pref);
            if (max_sample == 0x7fffu) {
#pragma unroll
                for (int d = 0; d < Depth; ++d) any_gt |= (~(pref[d].x & pref[d].y & pref[d].z & pref[d].w)) & 0x80008000u;
            } else {
#pragma unroll
                for (int d = 0; d < Depth; ++d) any_gt |= gt_mask_u4_f16x2(pref[d], max_x2);
            }
            if (eq_collected < rem_topk) {
#pragma unroll
                for (int d = 0; d < Depth; ++d) {
                    if (eq_collected < rem_topk) {
                        const int vi = vbase + d * Threads + static_cast<int>(tid);
                        uint32_t eq_mask = 0u, my_eq = 0u;
                        if (vi < sp.last_full) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) if (sanitize_fp16_bits(extract_u16(pref[d], j)) == max_bits) { eq_mask |= (1u << j); ++my_eq; }
                        }
                        const bool has_any = (Threads == 32) ? (__ballot_sync(0xffffffffu, my_eq > 0u) != 0u) : __syncthreads_or(my_eq > 0u);
                        if (has_any) {
                            uint32_t exc, tot;
                            if constexpr (Threads == 32) {
                                exc = warp_level_exclusive_prefix_sum(my_eq);
                                tot = __reduce_add_sync(0xffffffffu, my_eq);
                            } else {
                                const auto pr = block_prefix<kNumWarps>(smem_warp_cnt, my_eq);
                                exc = pr.exclusive; tot = pr.total;
                            }
                            if (my_eq > 0u && eq_collected + exc < rem_topk) {
                                const int first_rel = vi * 8 - sp.lead;
                                uint32_t rank = eq_collected + exc;
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    if ((eq_mask & (1u << j)) && rank < rem_topk) {
                                        store_eq(rank, static_cast<uint32_t>(sp.int_begin + first_rel + j));
                                        ++rank;
                                    }
                                }
                            }
                            eq_collected += tot;
                            if constexpr (Threads > 32) __syncthreads();
                        }
                    }
                }
            }
        }
        const int tail_rel = max(0, sp.last_full * 8 - sp.lead);
        if (tail_rel < sp.int_len) scan_scalar_edge(tail_rel, static_cast<uint32_t>(sp.int_len - tail_rel));

        if constexpr (Threads == 32) {
            if (__ballot_sync(0xffffffffu, any_gt != 0u) == 0u && eq_collected >= rem_topk) { __syncwarp(); return smem_buf; }
        } else if (!__syncthreads_or(any_gt != 0u) && eq_collected >= rem_topk) {
            for (uint32_t i = tid; i < rem_topk; i += Threads) smem_sort1[rem_topk - 1u - i] = smem_buf[i];
            __syncthreads();
            return smem_sort1;
        }
        return nullptr;
    }

    // Path B: streaming pivot filter + candidate folding sort.
    if (piv_key == 0x7fffu) piv_key = 0x7ffeu;
    const uint32_t piv_bits = key_to_fp16_bits(piv_key), thresh_x2 = piv_bits | (piv_bits << 16);
    uint32_t warp_cand_cnt = 0u;

    for (int vbase = sp.first_full; vbase < sp.last_full; vbase += Depth * Threads) {
        const bool all_full = (vbase + Depth * Threads) <= sp.last_full;
        uint4 pref[Depth];
        prefetch_full_vecs<Threads, Depth>(sp, vbase, all_full, pref);
        uint32_t hmask = 0u;
#pragma unroll
        for (int d = 0; d < Depth; ++d) {
            uint32_t h = gt_mask_u4_f16x2(pref[d], thresh_x2);
            if (!all_full && (vbase + d * Threads + static_cast<int>(tid)) >= sp.last_full) h = 0u;
            hmask |= (h << (d * 8));
        }
        if (__ballot_sync(0xffffffffu, hmask != 0u) != 0u) {
            const uint32_t my_cnt = __popc(hmask);
            const uint32_t pref_exc = warp_level_exclusive_prefix_sum(my_cnt);
            const uint32_t warp_tot = __reduce_add_sync(0xffffffffu, my_cnt);
            uint32_t base_pos = warp_cand_cnt;
            if constexpr (Threads > 32) {
                if (lane == 0u) base_pos = atomicAdd(smem_cnt_ptr, warp_tot);
                base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            }
            uint32_t pos = base_pos + pref_exc;
            while (hmask) {
                const uint32_t bit = __ffs(hmask) - 1u;
                hmask &= (hmask - 1u);
                const uint32_t d = bit >> 3, j = bit & 7u;
                const uint32_t id = static_cast<uint32_t>(
                    sp.int_begin + (vbase + static_cast<int>(d) * Threads + static_cast<int>(tid)) * 8 - sp.lead + static_cast<int>(j));
                if (pos < kCandCap) smem_buf[pos] = pack_key_id(fp16_order_key(extract_u16(select_u4<Depth>(pref, d), j)), id);
                ++pos;
            }
            if constexpr (Threads == 32) { warp_cand_cnt += warp_tot; if (warp_cand_cnt > kCandCap) return nullptr; }
        }
    }

    if (tid < 32u) {
        uint32_t my_hit = 0u, my_val = 0u;
        const int tail_rel = max(0, sp.last_full * 8 - sp.lead);
        const uint32_t tail_n = (tail_rel < sp.int_len) ? static_cast<uint32_t>(sp.int_len - tail_rel) : 0u;
        int rel = -1;
        if (sp.lead > 0 && lane < static_cast<uint32_t>(8 - sp.lead) && static_cast<int>(lane) < sp.int_len) rel = static_cast<int>(lane);
        else if (lane >= 8u && lane < 8u + tail_n) rel = tail_rel + static_cast<int>(lane - 8u);
        if (rel >= 0) {
            const uint32_t k = fp16_order_key(__ldg(sp.int_ptr + rel));
            if (k > piv_key) { my_hit = 1u; my_val = pack_key_id(k, static_cast<uint32_t>(sp.int_begin + rel)); }
        }
        const uint32_t m = __ballot_sync(0xffffffffu, my_hit != 0u);
        if (m) {
            uint32_t base_pos = warp_cand_cnt;
            if constexpr (Threads > 32) {
                if (lane == 0u) base_pos = atomicAdd(smem_cnt_ptr, __popc(m));
                base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            }
            const uint32_t pos = base_pos + __popc(m & ((1u << lane) - 1u));
            if (my_hit && pos < kCandCap) smem_buf[pos] = my_val;
            if constexpr (Threads == 32) warp_cand_cnt += __popc(m);
        }
    }
    if constexpr (Threads > 32) __syncthreads();

    const uint32_t cand_cnt = (Threads == 32) ? warp_cand_cnt : *smem_cnt_ptr;
    return (cand_cnt >= rem_topk && cand_cnt <= kCandCap)
        ? sort_candidates_block<Threads>(smem_buf, smem_sort1, cand_cnt, rem_topk) : nullptr;
}

// =============================================================================
// 1-Warp (32t) & Multi-Warp (64t/128t) Pure Sampled 1-Pass Kernels
// =============================================================================
template <uint32_t MaxTopK, int Depth = 4>
__global__ void __launch_bounds__(32, 24)
topk_fp16_1warp_kernel(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk,
    uint32_t force_begin, uint32_t force_end, uint32_t valid_capacity) {
    static_assert(MaxTopK <= kMaxTopkFp16);
    __shared__ alignas(16) uint32_t smem_buf[kCandCap];
    __shared__ uint32_t smem_packed[MaxTopK];
    const uint32_t row = blockIdx.x;
    if (row >= rows || topk == 0u) return;

    uint32_t nvp; const uint16_t* row_in; int32_t* row_out;
    if (prepare_row<MaxTopK, 32>(in, out, valid, output_length, row, blocks, topk, force_begin, force_end,
                                 valid_capacity, smem_packed, nullptr, nvp, row_in, row_out)) return;
    __syncwarp();
    const uint32_t forced_count = force_begin + force_end, rem_topk = topk - forced_count;
    const RowSpan sp = make_row_span(row_in, force_begin, nvp - force_end);
    if (sp.num_full >= 16) {
        const uint32_t* sorted_int_out = sampled_select_fast_pass<32, Depth, 128>(sp, rem_topk, smem_buf, nullptr, nullptr, nullptr);
        if (sorted_int_out != nullptr) {
            emit_fused_merge<MaxTopK, 32>(sorted_int_out, smem_packed, row_out, topk, rem_topk, forced_count, nvp, force_end > 0u);
            return;
        }
    }
    if (threadIdx.x == 0u) row_out[0] = kTopkFp16FixupSentinel;
}

template <uint32_t MaxTopK, int Threads, int Depth, int SampleCount>
__global__ void __launch_bounds__(Threads, Threads <= 64 ? 16 : 8)
topk_fp16_sampled_kernel(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk,
    uint32_t force_begin, uint32_t force_end, uint32_t valid_capacity) {
    static_assert(MaxTopK <= kMaxTopkFp16 && (Threads == 64 || Threads == 128));
    __shared__ alignas(16) uint32_t smem_buf[kCandCap];
    __shared__ alignas(16) uint32_t smem_sort1[256];
    __shared__ uint32_t smem_packed[MaxTopK];
    __shared__ uint32_t smem_warp_cnt[Threads / 32];
    __shared__ uint32_t smem_cnt;
    const uint32_t row = blockIdx.x;
    if (row >= rows || topk == 0u) return;

    uint32_t nvp; const uint16_t* row_in; int32_t* row_out;
    if (prepare_row<MaxTopK, Threads>(in, out, valid, output_length, row, blocks, topk, force_begin, force_end,
                                      valid_capacity, smem_packed, &smem_cnt, nvp, row_in, row_out)) return;
    const uint32_t forced_count = force_begin + force_end, rem_topk = topk - forced_count;
    const RowSpan sp = make_row_span(row_in, force_begin, nvp - force_end);
    if (sp.num_full >= SampleCount / 8) {
        const uint32_t* sorted_int_out = sampled_select_fast_pass<Threads, Depth, SampleCount>(
            sp, rem_topk, smem_buf, smem_sort1, smem_warp_cnt, &smem_cnt);
        if (sorted_int_out != nullptr) {
            emit_fused_merge<MaxTopK, Threads>(sorted_int_out, smem_packed, row_out, topk, rem_topk, forced_count, nvp, force_end > 0u);
            return;
        }
    }
    if (threadIdx.x == 0u) row_out[0] = kTopkFp16FixupSentinel;
}

// =============================================================================
// Exact 2-Pass Radix Row Solver, Single-Launch Decode & Persistent Fixup Kernels
// =============================================================================
union ExactFallbackWorkspace {
    struct { alignas(16) uint32_t buf[kCandCap]; alignas(16) uint32_t sort1[256]; } fast;
    struct { alignas(16) uint32_t hist[4][256];  alignas(16) uint32_t merged[256]; } fb;
};

template <int Threads>
__device__ __forceinline__ void fallback_merge_scan(
    uint32_t (&hist)[4][256], uint32_t (&merged)[256], uint32_t target,
    uint32_t& out_piv, uint32_t& out_gt, uint32_t& out_cnt) {
    for (int b = threadIdx.x; b < 256; b += Threads) merged[b] = hist[0][b] + hist[1][b] + hist[2][b] + hist[3][b];
    __syncthreads();
    if (threadIdx.x < 32) {
        const uint32_t lane = threadIdx.x;
        const uint4 v0 = *reinterpret_cast<const uint4*>(&merged[lane * 8]);
        const uint4 v1 = *reinterpret_cast<const uint4*>(&merged[lane * 8 + 4]);
        const uint32_t c[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint32_t suf = warp_level_exclusive_suffix_sum((c[0] + c[1] + c[2] + c[3]) + (c[4] + c[5] + c[6] + c[7]));
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            if (suf < target && target <= suf + c[j]) { out_piv = lane * 8u + static_cast<uint32_t>(j); out_gt = suf; out_cnt = c[j]; }
            suf += c[j];
        }
    }
    __syncthreads();
}

template <uint32_t MaxTopK, int Threads>
__device__ __forceinline__ void topk_fp16_exact_row_solve_inline(
    const uint16_t* __restrict__ row_in, int32_t* __restrict__ row_out,
    uint32_t nvp, uint32_t topk, uint32_t force_begin, uint32_t force_end,
    ExactFallbackWorkspace& smem_work, uint32_t* __restrict__ smem_warp_cnt,
    uint32_t* __restrict__ smem_packed, uint32_t (&smem_scalars)[8]) {
    static_assert(Threads == 128 || Threads == 256);
    const uint32_t tid = threadIdx.x, forced_count = force_begin + force_end, rem_topk = topk - forced_count;

    __syncthreads();
    if (tid == 0u) {
        smem_scalars[1] = forced_count;
#pragma unroll
        for (int i = 2; i < 8; ++i) smem_scalars[i] = 0u;
    }
    load_forced_window<Threads>(row_in, smem_packed, force_begin, force_end, nvp, tid);
    __syncthreads();
    if (rem_topk == 0u) {
        emit_preordered_from_packed<MaxTopK>(smem_packed, row_out, topk, nvp, force_end > 0u);
        return;
    }

    const RowSpan sp = make_row_span(row_in, force_begin, nvp - force_end);

    uint32_t* my_h = smem_work.fb.hist[tid & 3u];
    uint4* hist_u4 = reinterpret_cast<uint4*>(&smem_work.fb.hist[0][0]);
    auto run_hist_pass = [&](bool pass_lo, uint32_t piv_hi, uint32_t target, uint32_t& out_piv, uint32_t& out_gt, uint32_t& out_cnt) {
        for (int i = static_cast<int>(tid); i < 256; i += Threads) hist_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        for (int vi = static_cast<int>(tid); vi < sp.total_vecs; vi += Threads) {
            const uint4 v = load_span_vec_keys(sp, vi);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t k0 = w[i] & 0xffffu, k1 = w[i] >> 16;
                if (!pass_lo) {
                    if (k0 != 0u) atomicAdd(my_h + (k0 >> 8), 1u);
                    if (k1 != 0u) atomicAdd(my_h + (k1 >> 8), 1u);
                } else {
                    if (k0 != 0u && (k0 >> 8) == piv_hi) atomicAdd(my_h + (k0 & 0xffu), 1u);
                    if (k1 != 0u && (k1 >> 8) == piv_hi) atomicAdd(my_h + (k1 & 0xffu), 1u);
                }
            }
        }
        __syncthreads();
        fallback_merge_scan<Threads>(smem_work.fb.hist, smem_work.fb.merged, target, out_piv, out_gt, out_cnt);
    };

    run_hist_pass(false, 0u, rem_topk, smem_scalars[2], smem_scalars[3], smem_scalars[4]);
    const uint32_t piv_hi = smem_scalars[2], rem_after_hi = rem_topk - smem_scalars[3];
    run_hist_pass(true, piv_hi, rem_after_hi, smem_scalars[5], smem_scalars[6], smem_scalars[7]);
    const uint32_t threshold_key = (piv_hi << 8) | smem_scalars[5];
    const uint32_t eq_quota = rem_after_hi - smem_scalars[6];
    const bool need_ordered_ties = (eq_quota < smem_scalars[7]);

    for (int vi = static_cast<int>(tid); vi < sp.total_vecs; vi += Threads) {
        const uint4 v = load_span_vec_keys(sp, vi);
        const int first_rel = vi * 8 - sp.lead;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t k = extract_u16(v, j);
            const int rel = first_rel + j;
            if ((need_ordered_ties ? (k > threshold_key) : (k >= threshold_key)) &&
                static_cast<uint32_t>(rel) < static_cast<uint32_t>(sp.int_len)) {
                const uint32_t pos = atomicAdd(&smem_scalars[1], 1u);
                if (pos < topk) smem_packed[pos] = pack_key_id(k, static_cast<uint32_t>(sp.int_begin + rel));
            }
        }
    }
    if (need_ordered_ties) {
        __syncthreads();
        const uint32_t packed_base = min(smem_scalars[1], topk);
        const uint32_t rem_eq = min(eq_quota, topk - packed_base);
        emit_ordered_ties<Threads>(sp, (sp.total_vecs + Threads - 1) / Threads,
                                   threshold_key, smem_packed, packed_base, rem_eq, smem_warp_cnt);
    }
    __syncthreads();
    emit_preordered_from_packed<MaxTopK>(smem_packed, row_out, topk, nvp, force_end > 0u);
}

template <uint32_t MaxTopK, int Depth = 4>
__global__ void __launch_bounds__(256, 1)
topk_fp16_decode_single_kernel(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk,
    uint32_t force_begin, uint32_t force_end, uint32_t valid_capacity) {
    static_assert(MaxTopK <= kMaxTopkFp16);
    __shared__ ExactFallbackWorkspace smem_work;
    __shared__ uint32_t smem_packed[MaxTopK];
    __shared__ uint32_t smem_warp_cnt[8];
    __shared__ uint32_t smem_scalars[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows || topk == 0u) return;

    uint32_t nvp; const uint16_t* row_in; int32_t* row_out;
    if (prepare_row<MaxTopK, 256>(in, out, valid, output_length, row, blocks, topk, force_begin, force_end,
                                  valid_capacity, smem_packed, &smem_scalars[0], nvp, row_in, row_out)) return;
    const uint32_t forced_count = force_begin + force_end, rem_topk = topk - forced_count;
    const RowSpan sp = make_row_span(row_in, force_begin, nvp - force_end);
    if (sp.num_full >= 32) {
        const uint32_t* sorted_int_out = sampled_select_fast_pass<256, Depth, 256>(
            sp, rem_topk, smem_work.fast.buf, smem_work.fast.sort1, smem_warp_cnt, &smem_scalars[0]);
        if (sorted_int_out != nullptr) {
            emit_fused_merge<MaxTopK, 256>(sorted_int_out, smem_packed, row_out, topk, rem_topk, forced_count, nvp, force_end > 0u);
            return;
        }
    }
    topk_fp16_exact_row_solve_inline<MaxTopK, 256>(
        row_in, row_out, nvp, topk, force_begin, force_end, smem_work, smem_warp_cnt, smem_packed, smem_scalars);
}

template <uint32_t MaxTopK, int Threads>
__global__ void __launch_bounds__(Threads, 256 / Threads)
topk_fp16_persistent_fixup_kernel(
    const uint16_t* __restrict__ in, int32_t* __restrict__ out,
    const int32_t* __restrict__ valid, int32_t* __restrict__ output_length,
    uint32_t rows, uint32_t blocks, uint32_t topk,
    uint32_t force_begin, uint32_t force_end, uint32_t valid_capacity) {
    static_assert(MaxTopK <= kMaxTopkFp16 && (Threads == 128 || Threads == 256));
    if (topk == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    bool any_miss = false;
    for (uint32_t r = blockIdx.x + lane * gridDim.x; r < rows; r += gridDim.x * 32u) {
        if (out[static_cast<size_t>(r) * topk] == kTopkFp16FixupSentinel) any_miss = true;
    }
    if (__ballot_sync(0xffffffffu, any_miss) == 0u) return;

    __shared__ ExactFallbackWorkspace smem_work;
    __shared__ uint32_t smem_warp_cnt[Threads / 32];
    __shared__ uint32_t smem_packed[MaxTopK];
    __shared__ uint32_t smem_scalars[8];

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        int32_t* row_out = out + static_cast<size_t>(row) * topk;
        if (row_out[0] != kTopkFp16FixupSentinel) continue;
        if (tid == 0u) {
            const uint32_t nvp = load_row_nvp(valid, row, blocks, valid_capacity);
            smem_scalars[0] = nvp;
            if (output_length) output_length[row] = static_cast<int32_t>(min(nvp, topk));
        }
        __syncthreads();
        const uint32_t nvp = smem_scalars[0];
        if (nvp <= topk) {
            for (uint32_t i = tid; i < topk; i += Threads) row_out[i] = i < nvp ? static_cast<int32_t>(i) : -1;
            __syncthreads();
            continue;
        }
        topk_fp16_exact_row_solve_inline<MaxTopK, Threads>(
            in + static_cast<size_t>(row) * blocks, row_out, nvp, topk, force_begin, force_end,
            smem_work, smem_warp_cnt, smem_packed, smem_scalars);
        __syncthreads();
    }
}

}  // namespace topk_select_fp16
