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
    const uint32_t end = resolve_row_length(args, row);
    write_short_row_warp<int32_t, true, true>(args, row, end);
}

__global__ __launch_bounds__(256) void short_identity_cta(TopkSelectArgs args) {
    const uint32_t row = blockIdx.x;
    const uint32_t end = resolve_row_length(args, row);
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* output = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    if (!topk_decode_skip_short_nan(args)) {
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
            write_nan_sentinel_cta<int32_t>(args, output);
            return;
        }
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

template<uint32_t WARPS>
__device__ __forceinline__ void warp_scan_pair(
    uint32_t v, uint32_t warp, uint32_t lane, uint32_t& excl, uint32_t& tot) {
    excl = __reduce_add_sync(0xffffffffu, lane < warp ? v : 0u);
    tot = __reduce_add_sync(0xffffffffu, v);
}

__device__ __forceinline__ uint32_t retain_lowest_bits(uint32_t mask, uint32_t count) {
    uint32_t retained = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        retained |= mask & (0u - mask);
        mask &= mask - 1u;
    }
    return retained;
}

template<uint32_t THREADS, bool NEED_BM>
struct BoundedEmitScratch {
    static constexpr uint32_t WARPS = THREADS / 32u;
    struct {
        alignas(16) uint32_t a[NEED_BM ? THREADS : 1u];
        alignas(16) uint32_t b[NEED_BM ? THREADS : 1u];
        uint32_t ws0[NEED_BM ? WARPS : 1u];
    } bm;
};

struct BoundedBodyPolicy {
    uint32_t capacity = 8192;
    uint32_t threads = 256;
    bool skip_long = false;
    bool pipeline = false;
    bool merge_partial = false;
    bool write_partial = false;
    bool single_tail = false;
    bool raw_low_wave = false;
    bool det_mode = true;
    bool coalesced_w1 = true;
    bool ext_smem = false;
    bool ext_bm = false;
    bool has_pre_len = false;
};

// Decomposed post-selection tie-break and output emission helpers for bounded_topk_body.
// Zero internal __shared__ arrays; all state is passed by value/reference from the caller CTA.
template<typename Index, BoundedBodyPolicy P, bool PACKED_COLUMNS, bool PACKED_PAIRS>
struct BoundedEmitStage {
    static constexpr uint32_t CAPACITY = P.capacity;
    static constexpr uint32_t THREADS = P.threads;
    static constexpr bool PIPELINE = P.pipeline;
    static constexpr bool MERGE_PARTIAL = P.merge_partial;
    static constexpr bool WRITE_PARTIAL = P.write_partial;
    static constexpr bool SINGLE_TAIL = P.single_tail;
    static constexpr bool RAW_LOW_WAVE = P.raw_low_wave;
    static constexpr bool DET_MODE = P.det_mode;
    static constexpr bool EXT_BM = P.ext_bm;
    static constexpr uint32_t WARPS = THREADS / 32u;
    static constexpr uint32_t ITEMS = CAPACITY / THREADS;
    static constexpr uint32_t GROUP_WIDTH = PACKED_COLUMNS ? 4u : (PACKED_PAIRS ? 2u : 1u);
    static constexpr uint32_t NUM_STRIPES = (ITEMS + GROUP_WIDTH - 1u) / GROUP_WIDTH + (SINGLE_TAIL ? 1u : 0u);
    static constexpr bool COALESCED_STRIPE_WRITE =
        WARPS > 1 && RAW_LOW_WAVE && PACKED_COLUMNS && CAPACITY == 4096 && THREADS == 128 &&
        !WRITE_PARTIAL && !MERGE_PARTIAL;
    static constexpr bool COALESCED_W1 =
        P.coalesced_w1 && WARPS == 1 && GROUP_WIDTH == 4u && NUM_STRIPES == 8u && !WRITE_PARTIAL && !MERGE_PARTIAL;
    static constexpr bool STRIPED_BM_ELIGIBLE =
        DET_MODE && EXT_BM && GROUP_WIDTH == 1u && !PACKED_COLUMNS && !PACKED_PAIRS && !SINGLE_TAIL &&
        !WRITE_PARTIAL && !MERGE_PARTIAL && WARPS > 1u && (ITEMS == 16u || ITEMS == 32u);
    static constexpr uint64_t invalid = uint32_t(INT_MAX);
    using RankMask = std::conditional_t<SINGLE_TAIL, uint64_t, uint32_t>;

    const TopkSelectArgs& args;
    RowShared<WARPS, PIPELINE>& smem;
    BoundedEmitScratch<THREADS, EXT_BM>* ext_det;
    const uint32_t* input;
    Index* output;
    const uint64_t* partial;
    uint64_t* partial_out;
    uint32_t first;
    uint32_t length;
    uint32_t partial_len;
    int offset;
    uint32_t tid;
    uint32_t warp;
    uint32_t lane;
    RankMask greater;
    RankMask equal;
    uint32_t gt;
    uint32_t eq;
    uint32_t radix_needed;
    uint32_t radix_total_eq;
    uint32_t sbuf = 0u;

    __device__ __forceinline__ uint32_t column(uint32_t item) const {
        if constexpr (SINGLE_TAIL) {
            if (item == ITEMS) return CAPACITY + tid;
        }
        if constexpr (PACKED_COLUMNS) return (item / 4 * THREADS + tid) * 4 + item % 4;
        if constexpr (PACKED_PAIRS) return (item / 2 * THREADS + tid) * 2 + (item & 1u);
        return item * THREADS + tid;
    }

    __device__ __forceinline__ void emit_item(uint32_t pos, uint32_t i) const {
        if constexpr (WRITE_PARTIAL)
            partial_out[pos] = (uint64_t(canonical_key_from_bits(input[i])) << 32) | (first + i);
        else if constexpr (MERGE_PARTIAL)
            output[pos] = Index(uint32_t(partial[i])) + offset;
        else
            output[pos] = Index(i) + offset;
    }

    __device__ __forceinline__ void pad_partial(uint32_t out_base) const {
        if constexpr (WRITE_PARTIAL) {
            for (uint32_t p = out_base + tid; p < args.topk; p += THREADS) partial_out[p] = invalid;
        }
    }

    __device__ __forceinline__ void emit_group_bits(uint32_t cur, uint32_t pos, uint32_t stripe) const {
        if constexpr (WARPS == 1u) {
            while (cur) {
                const uint32_t e = __ffs(cur) - 1u;
                cur &= cur - 1u;
                emit_item(pos++, column(stripe * GROUP_WIDTH + e));
            }
        } else {
            if constexpr (SINGLE_TAIL) {
                if (stripe == ITEMS / GROUP_WIDTH) {
                    if (cur & 1u) emit_item(pos, CAPACITY + tid);
                    return;
                }
            }
            const uint32_t col_base = (stripe * THREADS + tid) * GROUP_WIDTH;
            while (cur) {
                const uint32_t e = __ffs(cur) - 1u;
                cur &= cur - 1u;
                emit_item(pos++, col_base + e);
            }
        }
    }

    __device__ __forceinline__ void unpack_packed_quad(
        uint32_t v, uint32_t lpre, uint32_t (&pre)[4], uint32_t (&tot)[4]) const {
        uint32_t wp02, pt02, wp13, pt13;
        warp_scan_pair<WARPS>(v & 0x00ff00ffu, warp, lane, wp02, pt02);
        warp_scan_pair<WARPS>((v >> 8) & 0x00ff00ffu, warp, lane, wp13, pt13);
        pre[0] = (wp02 & 65535u) + (lpre & 255u);
        pre[1] = (wp13 & 65535u) + ((lpre >> 8) & 255u);
        pre[2] = (wp02 >> 16)    + ((lpre >> 16) & 255u);
        pre[3] = (wp13 >> 16)    + (lpre >> 24);
        tot[0] = pt02 & 65535u;
        tot[1] = pt13 & 65535u;
        tot[2] = pt02 >> 16;
        tot[3] = pt13 >> 16;
    }

    __device__ __forceinline__ uint32_t pack4_popc(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) const {
        return uint32_t(__popc(m0)) | (uint32_t(__popc(m1)) << 8) |
               (uint32_t(__popc(m2)) << 16) | (uint32_t(__popc(m3)) << 24);
    }

    __device__ __forceinline__ void emit_bm_word(uint32_t m, uint32_t c, uint32_t pos, uint32_t col_base) const {
        if constexpr (WARPS >= 16u) {
            constexpr uint32_t HEAVY_THR = (WARPS >= 32u) ? 6u : 20u;
            uint32_t heavy = __ballot_sync(0xffffffffu, c > HEAVY_THR);
            if (heavy) {
                const uint32_t lm = (1u << lane) - 1u;
                while (heavy) {
                    const uint32_t src = uint32_t(__ffs(heavy) - 1);
                    heavy &= heavy - 1u;
                    const uint32_t sm = __shfl_sync(0xffffffffu, m, src);
                    const uint32_t spos = __shfl_sync(0xffffffffu, pos, src);
                    const uint32_t scol = __shfl_sync(0xffffffffu, col_base, src);
                    if ((sm >> lane) & 1u) {
                        output[spos + uint32_t(__popc(sm & lm))] = Index(scol + lane) + offset;
                    }
                }
                if (c > HEAVY_THR) m = 0u;
            }
        }
        while (m) {
            const uint32_t bit = uint32_t(__ffs(m) - 1);
            m &= m - 1u;
            output[pos++] = Index(col_base + bit) + offset;
        }
    }

    __device__ __forceinline__ void read_adaptive_bm_single(
        const uint32_t* bm, uint32_t active_stripes, uint32_t nwords, uint32_t& m, uint32_t& col_base) const {
        if (active_stripes <= 8u) {
            const uint32_t n8 = nwords << 2;
            m = tid < n8 ? uint32_t(reinterpret_cast<const uint8_t*>(bm)[tid]) : 0u;
            col_base = tid << 3;
        } else if (active_stripes <= 16u) {
            const uint32_t n16 = nwords << 1;
            m = tid < n16 ? uint32_t(reinterpret_cast<const uint16_t*>(bm)[tid]) : 0u;
            col_base = tid << 4;
        } else {
            m = tid < nwords ? bm[tid] : 0u;
            col_base = tid << 5;
        }
    }

    __device__ __forceinline__ void emit_selected_stripes(RankMask selected) {
        uint32_t out_base = 0u;
        if constexpr (STRIPED_BM_ELIGIBLE) {
            // 2-barrier adaptive ballot-bitmap emit: 8-bit/16-bit sub-words when active_stripes<=8/16.
            constexpr uint32_t NWORDS = ITEMS * WARPS;
            static_assert(NWORDS <= THREADS);
            const uint32_t active_stripes = min(uint32_t(ITEMS), (length + THREADS - 1u) / THREADS);
            const uint32_t nwords = active_stripes * WARPS;
            uint32_t* bm_sel = ext_det->bm.a;
            uint32_t* bm_sel_ws = ext_det->bm.ws0;
            uint32_t my_b = 0u;
            #pragma unroll 1
            for (uint32_t j = 0u; j < active_stripes; ++j) {
                const uint32_t b = __ballot_sync(0xffffffffu, ((selected >> j) & RankMask(1)) != 0);
                my_b = (lane == j) ? b : my_b;
            }
            if (lane < active_stripes) bm_sel[lane * WARPS + warp] = my_b;
            __syncthreads();
            uint32_t m, col_base;
            read_adaptive_bm_single(bm_sel, active_stripes, nwords, m, col_base);
            const uint32_t c = uint32_t(__popc(m));
            const uint32_t inc = warp_level_inclusive_prefix_sum(c);
            if (lane == 31u) bm_sel_ws[warp] = inc;
            __syncthreads();
            const uint32_t wv = lane < WARPS ? bm_sel_ws[lane] : 0u;
            const uint32_t pos = __reduce_add_sync(0xffffffffu, lane < warp ? wv : 0u) + inc - c;
            emit_bm_word(m, c, pos, col_base);
            return;
        }
        if constexpr (GROUP_WIDTH == 1u && NUM_STRIPES >= 8u && WARPS > 1u) {
            const uint32_t lower_mask = (1u << lane) - 1u;
            const uint32_t active_stripes = min(uint32_t(NUM_STRIPES), (length + THREADS - 1u) / THREADS);
            auto emit_quad = [&](uint32_t base_s, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t v_pack) {
                uint32_t wp[4], pt[4];
                unpack_packed_quad(v_pack, 0u, wp, pt);
                const uint32_t ms[4] = {m0, m1, m2, m3};
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t st = base_s + k;
                    if (st < NUM_STRIPES) {
                        if ((ms[k] >> lane) & 1u)
                            emit_item(out_base + wp[k] + uint32_t(__popc(ms[k] & lower_mask)), column(st));
                        out_base += pt[k];
                    }
                }
            };
            #pragma unroll 1
            for (uint32_t s = 0u; s < active_stripes && out_base < args.topk; s += 8u) {
                uint32_t m[8];
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k)
                    m[k] = __ballot_sync(0xffffffffu, (s + k < NUM_STRIPES) && (((selected >> (s + k)) & RankMask(1)) != 0));
                const uint32_t pack0123 = pack4_popc(m[0], m[1], m[2], m[3]);
                const uint32_t pack4567 = pack4_popc(m[4], m[5], m[6], m[7]);
                if (lane == 0u) {
                    if (sbuf == 0u) { smem.counts[0][warp] = pack0123; smem.counts_one[0][warp] = pack4567; }
                    else            { smem.minima[warp]    = pack0123; smem.maxima[warp]        = pack4567; }
                }
                __syncthreads();
                const uint32_t v0123 = lane < WARPS ? (sbuf == 0u ? smem.counts[0][lane] : smem.minima[lane]) : 0u;
                const uint32_t v4567 = lane < WARPS ? (sbuf == 0u ? smem.counts_one[0][lane] : smem.maxima[lane]) : 0u;
                sbuf ^= 1u;
                emit_quad(s,      m[0], m[1], m[2], m[3], v0123);
                emit_quad(s + 4u, m[4], m[5], m[6], m[7], v4567);
            }
            pad_partial(out_base);
            return;
        }
        if constexpr (GROUP_WIDTH > 1u && NUM_STRIPES >= 4u && WARPS > 1u) {
            static_assert(GROUP_WIDTH <= 4u);
            const uint32_t mask_bits = (1u << GROUP_WIDTH) - 1u;
            const uint32_t eff_len = MERGE_PARTIAL ? partial_len : length;
            if (NUM_STRIPES == 4u || (NUM_STRIPES == 8u && !WRITE_PARTIAL && !MERGE_PARTIAL && eff_len <= 4u * GROUP_WIDTH * THREADS)) {
                uint32_t m[4];
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
                    m[k] = uint32_t((selected >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                const uint32_t p0123 = pack4_popc(m[0], m[1], m[2], m[3]);
                const uint32_t inc0123 = warp_level_inclusive_prefix_sum(p0123);
                if (lane == 31u) {
                    if (sbuf == 0u) smem.counts[0][warp] = inc0123;
                    else            smem.minima[warp]    = inc0123;
                }
                __syncthreads();
                const uint32_t v0123 = lane < WARPS ? (sbuf == 0u ? smem.counts[0][lane] : smem.minima[lane]) : 0u;
                sbuf ^= 1u;
                uint32_t pre[4], tot[4];
                unpack_packed_quad(v0123, inc0123 - p0123, pre, tot);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (tot[k] > 0u) {
                        emit_group_bits(m[k], out_base + pre[k], k);
                        out_base += tot[k];
                    }
                }
                pad_partial(out_base);
                return;
            }
            for (uint32_t s = 0u; s < NUM_STRIPES && out_base < args.topk; s += 8u) {
                uint32_t m[8];
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    m[k] = (s + k < NUM_STRIPES)
                        ? uint32_t((selected >> ((s + k) * GROUP_WIDTH)) & RankMask(mask_bits))
                        : 0u;
                }
                const uint32_t p0123 = pack4_popc(m[0], m[1], m[2], m[3]);
                const uint32_t p4567 = pack4_popc(m[4], m[5], m[6], m[7]);
                const uint32_t inc0123 = warp_level_inclusive_prefix_sum(p0123);
                const uint32_t inc4567 = warp_level_inclusive_prefix_sum(p4567);
                if (lane == 31u) {
                    if (sbuf == 0u) { smem.counts[0][warp] = inc0123; smem.counts_one[0][warp] = inc4567; }
                    else            { smem.minima[warp]    = inc0123; smem.maxima[warp]        = inc4567; }
                }
                __syncthreads();
                const uint32_t v0123 = lane < WARPS ? (sbuf == 0u ? smem.counts[0][lane] : smem.minima[lane]) : 0u;
                const uint32_t v4567 = lane < WARPS ? (sbuf == 0u ? smem.counts_one[0][lane] : smem.maxima[lane]) : 0u;
                sbuf ^= 1u;
                uint32_t pre0[4], tot0[4], pre1[4], tot1[4];
                unpack_packed_quad(v0123, inc0123 - p0123, pre0, tot0);
                unpack_packed_quad(v4567, inc4567 - p4567, pre1, tot1);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (s + k < NUM_STRIPES && tot0[k] > 0u) {
                        emit_group_bits(m[k], out_base + pre0[k], s + k);
                        out_base += tot0[k];
                    }
                }
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (s + 4u + k < NUM_STRIPES && tot1[k] > 0u) {
                        emit_group_bits(m[4u + k], out_base + pre1[k], s + 4u + k);
                        out_base += tot1[k];
                    }
                }
            }
            pad_partial(out_base);
            return;
        }
        for (uint32_t s = 0u; s < NUM_STRIPES; s += 2u) {
            const uint32_t mask_bits = (1u << GROUP_WIDTH) - 1u;
            const uint32_t m0 = uint32_t((selected >> (s * GROUP_WIDTH)) & RankMask(mask_bits));
            const uint32_t m1 = (s + 1u < NUM_STRIPES)
                ? uint32_t((selected >> ((s + 1u) * GROUP_WIDTH)) & RankMask(mask_bits))
                : 0u;
            const uint32_t p_sel = (__popc(m1) << 16) | __popc(m0);
            const uint32_t w_sel = __reduce_add_sync(0xffffffffu, p_sel);
            if (lane == 0) smem.counts[0][warp] = w_sel;
            const uint32_t l_pre = warp_level_exclusive_prefix_sum(p_sel);
            __syncthreads();
            const uint32_t wl = lane < WARPS ? smem.counts[0][lane] : 0u;
            const uint32_t pre = l_pre + __reduce_add_sync(0xffffffffu, lane < warp ? wl : 0u);
            const uint32_t pair_tot = __reduce_add_sync(0xffffffffu, wl);
            __syncthreads();
            emit_group_bits(m0, out_base + (pre & 65535u), s);
            out_base += pair_tot & 65535u;
            if (s + 1u < NUM_STRIPES) {
                emit_group_bits(m1, out_base + (pre >> 16), s + 1u);
                out_base += pair_tot >> 16;
            }
        }
        pad_partial(out_base);
    }

    __device__ __forceinline__ void emit_w1_coalesced_stripes(RankMask selected) {
        uint32_t out_base = 0u;
        #pragma unroll 1
        for (uint32_t s = 0u; s < 8u; ++s) {
            uint32_t cur = uint32_t((selected >> (s * 4u)) & RankMask(15u));
            const uint32_t cnt = uint32_t(__popc(cur));
            const uint32_t inc = warp_level_inclusive_prefix_sum(cnt);
            const uint32_t tot = __shfl_sync(0xffffffffu, inc, 31);
            if (tot) {
                emit_group_bits(cur, out_base + (inc - cnt), s);
                out_base += tot;
            }
        }
    }

    __device__ __forceinline__ void emit_increase_pipeline() {
        // Dedicated 1-barrier ordered `increase` path (Stage-1/Stage-2 split-merge AND bounded_topk/k512_medium
        // with PACKED_COLUMNS=true): `select_digit` already provides exact `(needed, total_eq)`.
        const uint32_t needed = radix_needed;
        const uint32_t total_eq = radix_total_eq;
        constexpr bool UNIFIED_SPLIT_EMIT = WRITE_PARTIAL || MERGE_PARTIAL;
        if (UNIFIED_SPLIT_EMIT || (total_eq > needed && needed > 0u)) {
            const RankMask eq_eff = (UNIFIED_SPLIT_EMIT && needed == 0u) ? RankMask(0) : equal;
            uint32_t out_base = 0u, rem_eq = needed;
            static_assert(GROUP_WIDTH <= 4u);
            const uint32_t mask_bits = (1u << GROUP_WIDTH) - 1u;
            const uint32_t eff_len = MERGE_PARTIAL ? partial_len : length;
            auto emit_tied_stripe = [&](uint32_t k, uint32_t mgk, uint32_t mek,
                                        uint32_t bgtk, uint32_t tgtk, uint32_t beqk, uint32_t reqk) {
                const uint32_t prev_rem = rem_eq;
                const uint32_t te = reqk < prev_rem ? reqk : prev_rem;
                const uint32_t st_tot = tgtk + te;
                if (st_tot > 0u) {
                    uint32_t ke = 0u, eq_off = 0u;
                    if (te > 0u) {
                        if (prev_rem >= reqk) {
                            ke = mek;
                            eq_off = beqk;
                        } else {
                            const uint32_t d = beqk < prev_rem ? (prev_rem - beqk) : 0u;
                            uint32_t tm = mek;
                            const uint32_t m1 = tm & (0u - tm); tm &= tm - 1u;
                            const uint32_t m2 = m1 | (tm & (0u - tm)); tm &= tm - 1u;
                            const uint32_t m3 = m2 | (tm & (0u - tm));
                            ke = (d >= 4u) ? mek : ((d == 3u) ? m3 : ((d == 2u) ? m2 : ((d == 1u) ? m1 : 0u)));
                            eq_off = beqk < prev_rem ? beqk : prev_rem;
                        }
                    }
                    emit_group_bits(mgk | ke, out_base + bgtk + eq_off, k);
                    rem_eq = prev_rem - te;
                    out_base += st_tot;
                }
            };
            constexpr bool USE_4_6_SHORTCUTS = !WRITE_PARTIAL && !MERGE_PARTIAL;
            if (NUM_STRIPES == 4u || (USE_4_6_SHORTCUTS && eff_len <= 4u * GROUP_WIDTH * THREADS)) {
                uint32_t mg[4], me[4];
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    mg[k] = uint32_t((greater >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                    me[k] = uint32_t((eq_eff  >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                }
                const uint32_t pgt0 = pack4_popc(mg[0], mg[1], mg[2], mg[3]);
                const uint32_t peq0 = pack4_popc(me[0], me[1], me[2], me[3]);
                const uint32_t igt0 = warp_level_inclusive_prefix_sum(pgt0);
                const uint32_t ieq0 = warp_level_inclusive_prefix_sum(peq0);
                if (lane == 31u) { smem.counts[0][warp] = igt0; smem.minima[warp] = ieq0; }
                __syncthreads();
                uint32_t b_gt[4], t_gt[4], b_eq[4], r_eq[4];
                unpack_packed_quad(lane < WARPS ? smem.counts[0][lane] : 0u, igt0 - pgt0, b_gt, t_gt);
                unpack_packed_quad(lane < WARPS ? smem.minima[lane]    : 0u, ieq0 - peq0, b_eq, r_eq);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
                    emit_tied_stripe(k, mg[k], me[k], b_gt[k], t_gt[k], b_eq[k], r_eq[k]);
            } else if (USE_4_6_SHORTCUTS && eff_len <= 6u * GROUP_WIDTH * THREADS) {
                uint32_t mg[6], me[6];
                #pragma unroll
                for (uint32_t k = 0u; k < 6u; ++k) {
                    mg[k] = uint32_t((greater >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                    me[k] = uint32_t((equal   >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                }
                const uint32_t pgt0 = pack4_popc(mg[0], mg[1], mg[2], mg[3]);
                const uint32_t peq0 = pack4_popc(me[0], me[1], me[2], me[3]);
                const uint32_t pge4 = pack4_popc(mg[4], mg[5], me[4], me[5]);
                const uint32_t igt0 = warp_level_inclusive_prefix_sum(pgt0);
                const uint32_t ieq0 = warp_level_inclusive_prefix_sum(peq0);
                const uint32_t ige4 = warp_level_inclusive_prefix_sum(pge4);
                if (lane == 31u) {
                    smem.counts[0][warp] = igt0;
                    smem.minima[warp] = ieq0;
                    smem.counts_one[0][warp] = ige4;
                }
                __syncthreads();
                uint32_t b_gt[4], t_gt[4], b_eq[4], r_eq[4], b_45[4], t_45[4];
                unpack_packed_quad(lane < WARPS ? smem.counts[0][lane]     : 0u, igt0 - pgt0, b_gt, t_gt);
                unpack_packed_quad(lane < WARPS ? smem.minima[lane]        : 0u, ieq0 - peq0, b_eq, r_eq);
                unpack_packed_quad(lane < WARPS ? smem.counts_one[0][lane] : 0u, ige4 - pge4, b_45, t_45);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
                    emit_tied_stripe(k, mg[k], me[k], b_gt[k], t_gt[k], b_eq[k], r_eq[k]);
                emit_tied_stripe(4u, mg[4], me[4], b_45[0], t_45[0], b_45[2], t_45[2]);
                emit_tied_stripe(5u, mg[5], me[5], b_45[1], t_45[1], b_45[3], t_45[3]);
            } else {
                uint32_t mg[8], me[8];
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    mg[k] = uint32_t((greater >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                    me[k] = uint32_t((eq_eff  >> (k * GROUP_WIDTH)) & RankMask(mask_bits));
                }
                const uint32_t pgt0 = pack4_popc(mg[0], mg[1], mg[2], mg[3]);
                const uint32_t pgt1 = pack4_popc(mg[4], mg[5], mg[6], mg[7]);
                const uint32_t peq0 = pack4_popc(me[0], me[1], me[2], me[3]);
                const uint32_t peq1 = pack4_popc(me[4], me[5], me[6], me[7]);
                const uint32_t igt0 = warp_level_inclusive_prefix_sum(pgt0);
                const uint32_t igt1 = warp_level_inclusive_prefix_sum(pgt1);
                const uint32_t ieq0 = warp_level_inclusive_prefix_sum(peq0);
                const uint32_t ieq1 = warp_level_inclusive_prefix_sum(peq1);
                if (lane == 31u) {
                    smem.counts[0][warp]     = igt0;
                    smem.counts_one[0][warp] = igt1;
                    smem.minima[warp]        = ieq0;
                    smem.maxima[warp]        = ieq1;
                }
                __syncthreads();
                uint32_t bg0[4], tg0[4], bg1[4], tg1[4], be0[4], re0[4], be1[4], re1[4];
                unpack_packed_quad(lane < WARPS ? smem.counts[0][lane]     : 0u, igt0 - pgt0, bg0, tg0);
                unpack_packed_quad(lane < WARPS ? smem.counts_one[0][lane] : 0u, igt1 - pgt1, bg1, tg1);
                unpack_packed_quad(lane < WARPS ? smem.minima[lane]        : 0u, ieq0 - peq0, be0, re0);
                unpack_packed_quad(lane < WARPS ? smem.maxima[lane]        : 0u, ieq1 - peq1, be1, re1);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
                    emit_tied_stripe(k,      mg[k],      me[k],      bg0[k], tg0[k], be0[k], re0[k]);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
                    emit_tied_stripe(4u + k, mg[4u + k], me[4u + k], bg1[k], tg1[k], be1[k], re1[k]);
            }
            pad_partial(out_base);
            return;
        }
        if constexpr (!UNIFIED_SPLIT_EMIT) {
            emit_selected_stripes(greater | (needed ? equal : RankMask(0)));
        }
    }

    __device__ __forceinline__ void emit_increase_striped_bm() {
        // Dedicated zero-packed-barrier ordered `increase` path for striped GROUP_WIDTH=1 tiles (e.g. 32768/1024).
        const uint32_t needed = radix_needed;
        const uint32_t total_eq = radix_total_eq;
        if (total_eq > needed && needed > 0u) {
            constexpr uint32_t NWORDS = ITEMS * WARPS;
            static_assert(NWORDS <= THREADS);
            const uint32_t active_stripes = min(uint32_t(ITEMS), (length + THREADS - 1u) / THREADS);
            const uint32_t nwords = active_stripes * WARPS;
            uint32_t* bm_gt = ext_det->bm.a;
            uint32_t* bm_eq = ext_det->bm.b;
            uint32_t* bm_ws1 = ext_det->bm.ws0;
            uint32_t my_gb = 0u, my_eb = 0u;
            #pragma unroll 1
            for (uint32_t j = 0u; j < active_stripes; ++j) {
                const uint32_t gb = __ballot_sync(0xffffffffu, ((greater >> j) & RankMask(1)) != 0);
                const uint32_t eb = __ballot_sync(0xffffffffu, ((equal >> j) & RankMask(1)) != 0);
                my_gb = (lane == j) ? gb : my_gb;
                my_eb = (lane == j) ? eb : my_eb;
            }
            if (lane < active_stripes) {
                bm_gt[lane * WARPS + warp] = my_gb;
                bm_eq[lane * WARPS + warp] = my_eb;
            }
            __syncthreads();
            uint32_t mg, me, col_base;
            read_adaptive_bm_single(bm_gt, active_stripes, nwords, mg, col_base);
            read_adaptive_bm_single(bm_eq, active_stripes, nwords, me, col_base);
            const uint32_t cg = uint32_t(__popc(mg));
            const uint32_t ce = uint32_t(__popc(me));
            const uint32_t pack = (cg << 16) | ce;
            const uint32_t inc_p = warp_level_inclusive_prefix_sum(pack);
            if (lane == 31u) bm_ws1[warp] = inc_p;
            __syncthreads();
            const uint32_t wv = lane < WARPS ? bm_ws1[lane] : 0u;
            const uint32_t pre_p = __reduce_add_sync(0xffffffffu, lane < warp ? wv : 0u) + inc_p - pack;
            const uint32_t gt_before = pre_p >> 16;
            const uint32_t eq_before = pre_p & 65535u;
            const uint32_t q = eq_before < needed ? min(ce, needed - eq_before) : 0u;
            const uint32_t keep_e = (q == 0u) ? 0u : ((q < ce) ? retain_lowest_bits(me, q) : me);
            const uint32_t pos = gt_before + (eq_before < needed ? eq_before : needed);
            emit_bm_word(mg | keep_e, cg + q, pos, col_base);
            return;
        }
        emit_selected_stripes(greater | (needed ? equal : RankMask(0)));
    }

    __device__ __forceinline__ void emit_increase() {
        constexpr uint32_t mask_bits = (1u << GROUP_WIDTH) - 1u;
        if constexpr (WARPS == 1) {
            static_assert(GROUP_WIDTH > 1u);
            const uint32_t total_gt = __reduce_add_sync(0xffffffffu, gt);
            const uint32_t total_eq = __reduce_add_sync(0xffffffffu, eq);
            uint32_t rem_ties = args.topk - total_gt;
            uint32_t out_base = 0u;
            if (total_eq <= rem_ties) {
                const RankMask selected = greater | (rem_ties ? equal : RankMask(0));
                if constexpr (COALESCED_W1) {
                    emit_w1_coalesced_stripes(selected);
                } else {
                    #pragma unroll
                    for (uint32_t s = 0u; s < NUM_STRIPES; ++s) {
                        const uint32_t cur = uint32_t((selected >> (s * GROUP_WIDTH)) & RankMask(mask_bits));
                        const uint32_t cnt = uint32_t(__popc(cur));
                        const uint32_t tot = __reduce_add_sync(0xffffffffu, cnt);
                        if (tot) {
                            emit_group_bits(cur, out_base + warp_level_exclusive_prefix_sum(cnt), s);
                            out_base += tot;
                        }
                    }
                }
            } else {
                for (uint32_t s = 0u; s < NUM_STRIPES && out_base < args.topk; ++s) {
                    const uint32_t mg = uint32_t((greater >> (s * GROUP_WIDTH)) & RankMask(mask_bits));
                    const uint32_t me = rem_ties ? uint32_t((equal >> (s * GROUP_WIDTH)) & RankMask(mask_bits)) : 0u;
                    const uint32_t pge = (uint32_t(__popc(mg)) << 16) | uint32_t(__popc(me));
                    const uint32_t rtot = __reduce_add_sync(0xffffffffu, pge);
                    if (rtot) {
                        const uint32_t pre = warp_level_exclusive_prefix_sum(pge);
                        const uint32_t bg = pre >> 16, be = pre & 65535u;
                        const uint32_t q = be < rem_ties ? min(uint32_t(__popc(me)), rem_ties - be) : 0u;
                        emit_group_bits(mg | retain_lowest_bits(me, q),
                                        out_base + bg + (be < rem_ties ? be : rem_ties), s);
                        const uint32_t r_eq = rtot & 65535u;
                        const uint32_t te = r_eq < rem_ties ? r_eq : rem_ties;
                        rem_ties -= te;
                        out_base += (rtot >> 16) + te;
                    }
                }
            }
            return;
        } else {
            const uint32_t warp_tot = __reduce_add_sync(0xffffffffu, (gt << 16) | eq);
            if (lane == 0) smem.counts[0][warp] = warp_tot;
            __syncthreads();
            const uint32_t lane_tot = lane < WARPS ? smem.counts[0][lane] : 0u;
            const uint32_t total = __reduce_add_sync(0xffffffffu, lane_tot);
            const uint32_t needed = args.topk - (total >> 16);
            const uint32_t total_eq = total & 65535u;
            sbuf = 1u;

            if (total_eq > needed && needed > 0u) {
                uint32_t out_base = 0u, rem_eq = needed;
                static_assert(GROUP_WIDTH <= 4u);
                for (uint32_t s = 0u; s < NUM_STRIPES && out_base < args.topk; s += 4u) {
                    uint32_t mg[4], me[4];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (s + k < NUM_STRIPES) {
                            mg[k] = uint32_t((greater >> ((s + k) * GROUP_WIDTH)) & RankMask(mask_bits));
                            me[k] = uint32_t((equal   >> ((s + k) * GROUP_WIDTH)) & RankMask(mask_bits));
                        } else {
                            mg[k] = 0u; me[k] = 0u;
                        }
                    }
                    const uint32_t pgt = pack4_popc(mg[0], mg[1], mg[2], mg[3]);
                    const uint32_t peq = pack4_popc(me[0], me[1], me[2], me[3]);
                    const uint32_t igt = warp_level_inclusive_prefix_sum(pgt);
                    const uint32_t ieq = warp_level_inclusive_prefix_sum(peq);
                    if (lane == 31u) {
                        if (sbuf == 0u) { smem.counts[0][warp] = igt; smem.counts_one[0][warp] = ieq; }
                        else            { smem.minima[warp]    = igt; smem.maxima[warp]        = ieq; }
                    }
                    __syncthreads();
                    const uint32_t vgt = lane < WARPS ? (sbuf == 0u ? smem.counts[0][lane] : smem.minima[lane]) : 0u;
                    const uint32_t veq = lane < WARPS ? (sbuf == 0u ? smem.counts_one[0][lane] : smem.maxima[lane]) : 0u;
                    sbuf ^= 1u;
                    uint32_t b_gt[4], t_gt[4], b_eq[4], r_eq[4];
                    unpack_packed_quad(vgt, igt - pgt, b_gt, t_gt);
                    unpack_packed_quad(veq, ieq - peq, b_eq, r_eq);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (s + k < NUM_STRIPES) {
                            const uint32_t q = b_eq[k] < rem_eq ? min(uint32_t(__popc(me[k])), rem_eq - b_eq[k]) : 0u;
                            emit_group_bits(mg[k] | retain_lowest_bits(me[k], q),
                                            out_base + b_gt[k] + (b_eq[k] < rem_eq ? b_eq[k] : rem_eq), s + k);
                            const uint32_t te = r_eq[k] < rem_eq ? r_eq[k] : rem_eq;
                            rem_eq -= te;
                            out_base += t_gt[k] + te;
                        }
                    }
                }
                pad_partial(out_base);
                return;
            }
            emit_selected_stripes(greater | (needed ? equal : RankMask(0)));
        }
    }

    __device__ __forceinline__ void emit_fast() {
        if constexpr (COALESCED_STRIPE_WRITE) {
            if (args.topk >= 16u * THREADS) {
                const uint32_t warp_total = __reduce_add_sync(0xffffffffu, (gt << 16) | eq);
                if (lane == 0) smem.counts[0][warp] = warp_total;
                __syncthreads();
                const uint32_t lane_total = lane < WARPS ? smem.counts[0][lane] : 0u;
                const uint32_t total = __reduce_add_sync(0xffffffffu, lane_total);
                const uint32_t needed = args.topk - (total >> 16);
                const uint32_t total_eq = total & 65535u;
                RankMask ties = equal;
                if (needed == 0u) {
                    ties = 0;
                } else if (total_eq > needed) {
                    const uint32_t eq_before = warp_level_exclusive_prefix_sum(eq) +
                        __reduce_add_sync(0xffffffffu, lane < warp ? (lane_total & 65535u) : 0u);
                    const uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0u;
                    if (eq > quota) {
                        RankMask retained = 0;
                        for (uint32_t j = 0u; j < quota; ++j) {
                            retained |= ties & (0u - ties);
                            ties &= ties - 1;
                        }
                        ties = retained;
                    }
                }
                __syncthreads();
                emit_selected_stripes(greater | ties);
                return;
            }
        }
        const uint32_t packed = (gt << 16) | eq;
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
        const uint32_t needed = args.topk - (total >> 16);
        const uint32_t eq_before = preceding & 65535;
        const uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0;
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
        if constexpr (COALESCED_W1) {
            emit_w1_coalesced_stripes(selected);
            return;
        }
        while (selected) {
            const uint32_t j = rank_mask_first(selected);
            selected &= selected - 1;
            emit_item(out++, column(j));
        }
    }

    __device__ __forceinline__ void dispatch() {
        if constexpr (DET_MODE && PIPELINE && GROUP_WIDTH > 1u && (NUM_STRIPES == 4u || NUM_STRIPES == 8u) && WARPS > 1u) {
            emit_increase_pipeline();
        } else if constexpr (STRIPED_BM_ELIGIBLE) {
            emit_increase_striped_bm();
        } else if constexpr (DET_MODE) {
            emit_increase();
        } else {
            emit_fast();
        }
    }
};

template<typename Index, BoundedBodyPolicy P>
__device__ __forceinline__ void bounded_topk_body(
    TopkSelectArgs args, uint32_t block = blockIdx.x,
    RowLengthWindow window = RowLengthWindow::all(),
    uint32_t pre_len = UINT32_MAX,
    RowShared<P.threads / 32, P.pipeline>* ext_smem = nullptr,
    BoundedEmitScratch<P.threads, P.ext_bm>* ext_det = nullptr) {
    constexpr uint32_t CAPACITY = P.capacity;
    constexpr uint32_t THREADS = P.threads;
    constexpr bool SKIP_LONG = P.skip_long;
    constexpr bool PIPELINE = P.pipeline;
    constexpr bool MERGE_PARTIAL = P.merge_partial;
    constexpr bool WRITE_PARTIAL = P.write_partial;
    constexpr bool SINGLE_TAIL = P.single_tail;
    constexpr bool RAW_LOW_WAVE = P.raw_low_wave;
    constexpr bool DET_MODE = P.det_mode;
    constexpr uint32_t WARPS = THREADS / 32;
    constexpr uint32_t ITEMS = CAPACITY / THREADS;
    static_assert(ITEMS <= 32 && ITEMS >= 16 && (ITEMS % 16 == 0 || WARPS == 1));
    static_assert(!(MERGE_PARTIAL && WRITE_PARTIAL));
    static_assert(!SINGLE_TAIL || (CAPACITY == 8192 && THREADS == 256 &&
                                  !PIPELINE && !MERGE_PARTIAL && !WRITE_PARTIAL));
    static_assert(WARPS > 1 || (SKIP_LONG && !PIPELINE && !MERGE_PARTIAL && !WRITE_PARTIAL && !SINGLE_TAIL));
    using RankMask = std::conditional_t<SINGLE_TAIL, uint64_t, uint32_t>;
    __shared__ std::conditional_t<P.ext_smem, uint32_t, RowShared<WARPS, PIPELINE>> local_smem;
    auto& smem = [&]() -> RowShared<WARPS, PIPELINE>& {
        if constexpr (P.ext_smem) return *ext_smem;
        else return local_smem;
    }();
    const uint32_t row = WRITE_PARTIAL ? block / args.ppu_split_count : block;
    const uint32_t tid = WARPS == 1 ? threadIdx.x & 31u : threadIdx.x;
    const uint32_t warp = tid / 32, lane = tid & 31u;
    uint32_t end = pre_len;
    if constexpr (!P.has_pre_len) {
        if (end == UINT32_MAX) end = resolve_row_length(args, row);
    }
    if (!window.contains(end)) return;
    uint32_t length = end, first = 0;
    uint64_t* partial_out = nullptr;
    if constexpr (WRITE_PARTIAL) {
        if (length <= args.topk && __builtin_expect(topk_decode_skip_short_nan(args), 0)) return;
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
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    const uint64_t* partial = nullptr;
    uint32_t partial_len = CAPACITY;
    if constexpr (MERGE_PARTIAL) {
        partial_len = args.ppu_split_count * args.topk;
        partial = static_cast<const uint64_t*>(args.ppu_workspace) + uint64_t(row) * partial_len;
    }
    const auto write_nan = [&]() {
        if constexpr (WARPS == 1) write_nan_sentinel_warp<Index, DET_MODE>(args, output, lane);
        else write_nan_sentinel_cta<Index>(args, output);
    };
    constexpr uint64_t invalid = uint32_t(INT_MAX);
    constexpr uint64_t nan_sentinel = uint64_t(0xffffffffu) << 32;
    if constexpr (WRITE_PARTIAL) {
        if (length <= args.topk) {
            bool have_nan = false;
            for (uint32_t i = tid; i < args.topk; i += THREADS) {
                const uint32_t bits = i < length ? input[i] : 0u;
                have_nan |= i < length && topk_select_common::is_nan_bits(bits);
                partial_out[i] = i < length ? (uint64_t(canonical_key_from_bits(bits)) << 32) | (first + i) : invalid;
            }
            if (__syncthreads_or(have_nan) && tid == 0) partial_out[0] = nan_sentinel;
            return;
        }
    }
    if constexpr (!WRITE_PARTIAL && !MERGE_PARTIAL) {
        if (length <= args.topk) {
            if constexpr (WARPS == 1) {
                write_short_row_warp<Index, false, true, DET_MODE>(args, row, length);
            } else {
                if (__builtin_expect(topk_decode_skip_short_nan(args), 0)) {
                    write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
                } else {
                    bool have_nan = false;
                    for (uint32_t i = tid; i < length; i += THREADS)
                        have_nan |= topk_select_common::is_nan_bits(input[i]);
                    if (__syncthreads_or(have_nan)) write_nan();
                    else write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
                }
            }
            return;
        }
    }
    constexpr bool RANGE_TILE = (CAPACITY == 8192 && THREADS == 256) ||
                                (CAPACITY == 16384 && THREADS == 1024);
    constexpr bool KNOW_KEY_RANGE = PIPELINE && RANGE_TILE && !MERGE_PARTIAL && !WRITE_PARTIAL && !RAW_LOW_WAVE;
    constexpr bool RAW_BITPLANES = !KNOW_KEY_RANGE;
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
    uint32_t keys[32]{};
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
            if ((j & 1u) == 0u) {
                if (i + 1u < partial_len) {
                    if (aligned_pairs) {
                        tile = *reinterpret_cast<const uint4*>(partial + i);
                    } else {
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
                lower = min(lower, i < length ? key : 0xffffffffu);
                upper = max(upper, keys[j]);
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
        if (lane == 0) { smem.minima[warp] = warp_lower; smem.maxima[warp] = warp_upper; }
        __syncthreads();
        lower = __reduce_min_sync(0xffffffffu, lane < WARPS ? smem.minima[lane] : 0xffffffffu);
        upper = __reduce_max_sync(0xffffffffu, lane < WARPS ? smem.maxima[lane] : 0u);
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
    if constexpr (MERGE_PARTIAL) {
        if (length <= args.topk) {
            write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
            return;
        }
    }
    if constexpr (KNOW_KEY_RANGE) {
        if (lower == upper) {
            write_short_indices<Index, THREADS>(output, args.topk, args.topk, offset, args.idx_oob_fill_value);
            return;
        }
    }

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
    int first_bit = !KNOW_KEY_RANGE ? 31 : 31 - __clz(lower ^ upper);
    if constexpr (!RAW_BITPLANES) {
        transpose_radix_keys<CAPACITY >= 8192>(keys);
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
    select_digit<30, WARPS, true, PIPELINE, true, KNOW_KEY_RANGE>(
        keys, smem, first_bit, warp, lane, candidates, accepted, remaining, total_candidates, input, tail_key);
    const uint32_t gt = rank_mask_count(accepted);
    const uint32_t eq = rank_mask_count(candidates);
    const uint32_t radix_needed = remaining;
    const uint32_t radix_total_eq = remaining == 0u ? 0u : total_candidates;
    if constexpr (PIPELINE) __syncthreads();
    BoundedEmitStage<Index, P, PACKED_COLUMNS, PACKED_PAIRS>{
        args, smem, ext_det, input, output, partial, partial_out,
        first, length, partial_len, offset, tid, warp, lane,
        accepted, candidates, gt, eq, radix_needed, radix_total_eq
    }.dispatch();
}

template<typename Index, uint32_t THREADS>
__device__ __forceinline__ bool write_bounded_short_groups(const TopkSelectArgs& args, uint32_t length) {
    constexpr uint32_t ROWS_PER_GROUP = THREADS / 32;
    const uint32_t block = blockIdx.x;
    if (args.end_ptr && length <= args.topk &&
        reinterpret_cast<uintptr_t>(args.output_index) % 16 == 0 &&
        args.stride_output_index_batch % 4 == 0) {
        const uint32_t first = block / ROWS_PER_GROUP * ROWS_PER_GROUP;
        const uint32_t lane = threadIdx.x & 31u, check = first + lane;
        const bool has_long = lane < ROWS_PER_GROUP && check < args.batch_size &&
                              resolve_row_length(args, check) > args.topk;
        if (!__any_sync(0xffffffffu, has_long)) {
            if (block == first) {
                const uint32_t row = first + threadIdx.x / 32;
                if (row < args.batch_size) {
                    const uint32_t row_len = resolve_row_length(args, row);
                    write_short_row_warp<Index, false, false>(args, row, row_len);
                }
            }
            return true;
        }
    }
    return false;
}

template<typename Index, BoundedRegisterSpec Spec, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(Spec.threads, 2)
void bounded_topk_kernel(TopkSelectArgs args, uint32_t last_length) {
    constexpr auto CAPACITY = Spec.capacity, THREADS = Spec.threads;
    constexpr bool SKIP_LONG = Spec.skip_long, PIPELINE = Spec.pipeline;
    constexpr bool SINGLE_TAIL = Spec.single_tail;
    constexpr bool RAW_LOW_WAVE = Spec.raw_low_wave, GROUP_SHORT = Spec.group_short;
    if constexpr (SINGLE_TAIL) {
        const uint32_t length = resolve_row_length(args, blockIdx.x);
        if (last_length) {
            if (!RowLengthWindow::above(last_length).contains(length)) return;
        } else if (write_bounded_short_groups<Index, THREADS>(args, length)) {
            return;
        }
        if (length <= 8192u) {
            bounded_topk_body<Index, BoundedBodyPolicy{
                .capacity = 8192, .threads = THREADS, .skip_long = true, .pipeline = true,
                .raw_low_wave = true, .det_mode = DET_MODE}>(args, blockIdx.x, RowLengthWindow::all(), length);
        } else {
            bounded_topk_body<Index, BoundedBodyPolicy{
                .capacity = 8192, .threads = THREADS, .skip_long = true, .single_tail = true,
                .raw_low_wave = true, .det_mode = DET_MODE}>(args, blockIdx.x, RowLengthWindow::all(), length);
        }
        return;
    }
    const uint32_t row = blockIdx.x;
    uint32_t cached_len = UINT32_MAX;
    constexpr bool GROUP_ROWS = (RAW_LOW_WAVE && GROUP_SHORT) || (SKIP_LONG && CAPACITY == 8192);
    if constexpr (RAW_LOW_WAVE || SKIP_LONG) {
        cached_len = resolve_row_length(args, row);
        if constexpr (SKIP_LONG) {
            if (!RowLengthWindow::up_to(last_length).contains(cached_len)) return;
        } else if (last_length && cached_len > last_length) {
            return;
        }
        if constexpr (GROUP_ROWS) {
            if (write_bounded_short_groups<Index, THREADS>(args, cached_len)) return;
        }
    }
    constexpr bool KERN_NEED_BM = DET_MODE && !RAW_LOW_WAVE && (THREADS > 32u) &&
                                  ((CAPACITY / THREADS == 16u) || (CAPACITY / THREADS == 32u));
    __shared__ RowShared<THREADS / 32, PIPELINE> shared_row;
    __shared__ BoundedEmitScratch<THREADS, KERN_NEED_BM> shared_det;
    if constexpr (CAPACITY >= 32768 && CAPACITY / THREADS == 32) {
        uint32_t len = cached_len;
        if (len == UINT32_MAX) {
            if constexpr (!DET_MODE) {
                if (__builtin_expect(args.decode_next_n > 1u, 0)) {
                    len = resolve_row_length(args, row);
                } else {
                    const int end = args.end_ptr ? args.end_ptr[row] : int(args.vocab_size);
                    if (__builtin_expect(end <= 0, 0)) {
                        auto* out = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
                        write_short_indices<Index, THREADS>(out, args.topk, 0u, 0, args.idx_oob_fill_value);
                        return;
                    }
                    len = min(uint32_t(end), args.vocab_size);
                }
            } else {
                len = resolve_row_length(args, row);
            }
            cached_len = len;
        }
        if (len <= CAPACITY / 2) {
            bounded_topk_body<Index, BoundedBodyPolicy{
                .capacity = CAPACITY / 2, .threads = THREADS, .skip_long = SKIP_LONG, .pipeline = PIPELINE,
                .raw_low_wave = RAW_LOW_WAVE, .det_mode = DET_MODE, .ext_smem = true, .ext_bm = KERN_NEED_BM}>(
                args, row, RowLengthWindow::all(), cached_len, &shared_row, &shared_det);
            return;
        }
    }
    bounded_topk_body<Index, BoundedBodyPolicy{
        .capacity = CAPACITY, .threads = THREADS, .skip_long = SKIP_LONG, .pipeline = PIPELINE,
        .raw_low_wave = RAW_LOW_WAVE, .det_mode = DET_MODE, .ext_smem = true, .ext_bm = KERN_NEED_BM}>(
        args, row, RowLengthWindow::all(), cached_len, &shared_row, &shared_det);
}

constexpr uint32_t K512_SHORT_SUBSET_CAPACITY = 1024;

template<uint32_t CAPACITY, uint32_t THREADS, bool MERGE, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, (THREADS == 1024 && (MERGE || CAPACITY >= 32768)) ? 1 : 2)
void bounded_split_with_short_rows(TopkSelectArgs args) {
    const uint32_t row = MERGE ? blockIdx.x : blockIdx.x / args.ppu_split_count;
    const uint32_t length = resolve_row_length(args, row);
    if (length <= args.topk) {
        if constexpr (MERGE) {
            if (threadIdx.x < 32) write_short_row_warp<int32_t, false, false>(args, row, length);
        }
        return;
    }
    __shared__ RowShared<THREADS / 32, true> shared_row;
    __shared__ BoundedEmitScratch<THREADS, false> shared_det;
    bounded_topk_body<int32_t, BoundedBodyPolicy{
        .capacity = CAPACITY, .threads = THREADS, .pipeline = true,
        .merge_partial = MERGE, .write_partial = !MERGE,
        .det_mode = DET_MODE, .ext_smem = true, .has_pre_len = true}>(
        args, blockIdx.x, RowLengthWindow::all(), length, &shared_row, &shared_det);
}

template<bool DET_MODE = true, bool COALESCED_W1_ENABLE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(256, 2)
void bounded_k512_short_subset(TopkSelectArgs args, uint32_t split) {
    const uint32_t warp_id = threadIdx.x / 32;
    const uint32_t row = blockIdx.x * K512_SHORT_ROWS_PER_CTA + warp_id;
    if (row >= args.batch_size) return;
    const uint32_t len = resolve_row_length<DET_MODE>(args, row);
    if (RowLengthWindow::up_to(split).contains(len))
        bounded_topk_body<int32_t, BoundedBodyPolicy{
            .capacity = K512_SHORT_SUBSET_CAPACITY, .threads = 32, .skip_long = true,
            .raw_low_wave = DET_MODE, .det_mode = DET_MODE, .coalesced_w1 = COALESCED_W1_ENABLE}>(
            args, row, RowLengthWindow::all(), len);
}

template<bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(512, 2)
void bounded_k512_medium_rows(TopkSelectArgs args, uint32_t bounds) {
    const auto window = RowLengthWindow::unpack_short(bounds);
    const uint32_t len = resolve_row_length(args, blockIdx.x);
    if (!window.contains(len)) return;
    if (window.min_inclusive <= args.topk && write_bounded_short_groups<int32_t, 512>(args, len)) return;
    __shared__ RowShared<512 / 32, true> shared_row;
    __shared__ BoundedEmitScratch<512, false> shared_det;
    if (len <= 8192u) {
        bounded_topk_body<int32_t, BoundedBodyPolicy{
            .capacity = 8192, .threads = 512, .skip_long = true, .pipeline = true,
            .raw_low_wave = true, .det_mode = DET_MODE, .ext_smem = true}>(
            args, blockIdx.x, RowLengthWindow::all(), len, &shared_row, &shared_det);
    } else {
        bounded_topk_body<int32_t, BoundedBodyPolicy{
            .capacity = 16384, .threads = 512, .skip_long = true, .pipeline = true,
            .raw_low_wave = true, .det_mode = DET_MODE, .ext_smem = true}>(
            args, blockIdx.x, RowLengthWindow::all(), len, &shared_row, &shared_det);
    }
}

}  // namespace

}  // namespace topk_select_fp32
